"""Build a static firmware fixture and run raw-image hooks at their mapped VAs."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import shlex
import subprocess
import sys
import xml.etree.ElementTree as ET

from elftools.elf.elffile import ELFFile
import pytest
import yaml

from binary.permissions import PermissionRange
import codezip
import gpu
from gpu import backend as cuda_backend, vulkan
import recr
from recr import main
from recompiler import compaction_cache, riscv
from recompiler.placement import Object, Relocation, Section, Symbol
from recompiler.raw import read_raw_input
from test.test_recr import _apply_patchstream
from test.test_recr_riscv import RISCV64_CC, _qemu_command
from test.test_recr_x86 import run_x86


FIXTURES = Path(__file__).resolve().parent / "fixtures"
HOOK = FIXTURES / "recr_raw.re.c"


def _isolate_compaction_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(compaction_cache, "_directory", lambda uid: tmp_path / f"codezip-recr-{uid}")


@dataclass
class Firmware:
    wrapper: Path
    binary: Path
    manifest: Path
    layout: dict
    sections: list[tuple[int, int, int]]
    isa: str
    compiler: list[str]

    def run(self, image: Path, executable: Path) -> int:
        wrapper = bytearray(self.wrapper.read_bytes())
        data = image.read_bytes()
        for binary_offset, elf_offset, length in self.sections:
            wrapper[elf_offset:elf_offset + length] = data[binary_offset:binary_offset + length]
        executable.write_bytes(wrapper)
        executable.chmod(0o755)
        if self.isa == "x86":
            return run_x86(executable)
        command = _qemu_command(executable, 64) if self.isa == "riscv64" else [executable]
        return subprocess.run(command).returncode


@pytest.fixture(params=["x86_64", "riscv64", "x86"])
def firmware(request: pytest.FixtureRequest, tmp_path: Path) -> Firmware:
    isa = request.param
    compiler = RISCV64_CC if isa == "riscv64" else ["gcc"]
    arch = (
        ["-march=rv64ic", "-mabi=lp64", "-Wl,--no-relax"] if isa == "riscv64" else ["-m32" if isa == "x86" else "-m64"]
    )
    wrapper = tmp_path / "runner.elf"
    subprocess.run([
        *compiler, *arch, "-nostdlib", "-static", "-no-pie", "-Wl,--build-id=none",
        "-Wl,-Ttext=0x400000,--section-start=.spare=0x410000,-Tdata=0x420000",
        FIXTURES / "recr_raw.S", "-o", wrapper,
    ], check=True, capture_output=True)
    binary = tmp_path / "firmware.bin"
    metadata = tmp_path / "config"
    metadata.mkdir()
    manifest = metadata / "firmware.yaml"
    layout = {"binary": "../firmware.bin", "isa": isa, "regions": [], "functions": {}}
    if isa == "riscv64":
        layout["riscv"] = {"march": "rv64ic", "abi": "lp64"}
    data = bytearray(b"firmware header\xff\x00")
    sections = []
    with wrapper.open("rb") as stream:
        elf = ELFFile(stream)
        # File order differs from virtual order. Bytes between mappings are opaque.
        for name, permissions in ((".data", "rw"), (".spare", "rwx"), (".text", None)):
            section = elf.get_section_by_name(name)
            offset = len(data)
            region = dict(start_address=section["sh_addr"], file_offset=offset, length=section["sh_size"])
            if permissions:
                region["permissions"] = permissions
            layout["regions"].append(region)
            sections.append((offset, section["sh_offset"], section["sh_size"]))
            data.extend(section.data())
            data.extend(b"\xfa unmapped \x17")
        symtab = elf.get_section_by_name(".symtab")
        for name in ("_start", "transform", "transform_thunk", "dispatched", "spare"):
            symbol, = symtab.get_symbol_by_name(name)
            layout["functions"][name] = dict(start_address=symbol["st_value"], length=symbol["st_size"])
        counter, = symtab.get_symbol_by_name("counter")
        layout["symbols"] = {"counter": {"address": counter["st_value"], "declaration": "extern int counter;"}}
    layout["functions"]["transform"]["declaration"] = "extern int transform(int value);"
    layout["entry_points"] = [layout["functions"]["_start"]["start_address"]]
    binary.write_bytes(data)
    manifest.write_text(yaml.safe_dump(layout), encoding="utf-8")
    return Firmware(wrapper, binary, manifest, layout, sections, isa, compiler)


def test_built_static_raw_fixture_runs(firmware: Firmware, tmp_path: Path) -> None:
    assert firmware.run(firmware.binary, tmp_path / "original") == 14


def test_raw_assembly_helper_first(firmware: Firmware, tmp_path: Path) -> None:
    hook, helper, output = (tmp_path / name for name in ("hook.re.c", "helper.re.s", "patched"))
    hook.write_text("extern int delta(void);\nint @transform(int x) { return transform(x) + delta(); }")
    load = {
        "riscv64": "la a0, amount\n lw a0, 0(a0)",
        "x86_64": "mov amount(%rip), %eax",
        "x86": "mov amount, %eax",
    }[firmware.isa]
    (tmp_path / "delta.inc").write_text(".section .rodata\n.balign 4\namount: .long 5\n")
    helper.write_text(f"""
        .include "delta.inc"
        .text
        .globl delta
    delta:
        {load}
        ret
        .section .note.GNU-stack,"",@progbits
    """)
    assert main([
        str(firmware.manifest), str(helper), str(hook), "--cc", shlex.join(firmware.compiler),
        "-o", str(output), "--", "-I", str(tmp_path),
    ]) == 0
    assert firmware.run(output, tmp_path / "runner") == 19


@pytest.mark.parametrize("firmware", ["x86_64"], indirect=True)
@pytest.mark.parametrize(("name", "driver"), [("CUDA", cuda_backend), ("Vulkan", vulkan)])
def test_required_backend_checks_availability_even_with_saved_compaction(
    name, driver, firmware: Firmware, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys,
) -> None:
    _isolate_compaction_cache(tmp_path, monkeypatch)
    monkeypatch.setattr(codezip, "prepare_cuda", lambda: None)

    def unavailable():
        raise gpu.BackendError(f"test {name} device unavailable")

    monkeypatch.setattr(driver, "library", unavailable)
    output, receipt, patch = (tmp_path / name for name in ("output", "receipt", "patch"))
    args = [str(firmware.manifest), str(HOOK), "-o", str(output), "-r", str(receipt), "-p", str(patch)]
    assert main([*args, f"--{name.lower()}"]) == 1
    assert f"--{name.lower()} requires {name}. test {name} device unavailable" in capsys.readouterr().err
    assert not any(path.exists() for path in (output, receipt, patch))

    assert main(args) == 0
    expected = [path.read_bytes() for path in (output, receipt, patch)]

    def unexpected_compaction(*args, **kwargs):
        pytest.fail("expected saved raw compaction")

    monkeypatch.setattr(codezip, "run_pipeline", unexpected_compaction)
    assert main([*args, f"--{name.lower()}"]) == 1
    assert f"--{name.lower()} requires {name}. test {name} device unavailable" in capsys.readouterr().err
    assert [path.read_bytes() for path in (output, receipt, patch)] == expected

    monkeypatch.setattr(driver, "library", object)
    assert main([*args, f"--{name.lower()}"]) == 0
    assert [path.read_bytes() for path in (output, receipt, patch)] == expected


@pytest.mark.parametrize("firmware", ["riscv64"], indirect=True)
@pytest.mark.parametrize(("name", "driver"), [("CUDA", cuda_backend), ("Vulkan", vulkan)])
def test_required_backend_reports_failed_scan_instead_of_resuming_on_cpu(
    name, driver, firmware: Firmware, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys,
) -> None:
    _isolate_compaction_cache(tmp_path, monkeypatch)
    monkeypatch.setattr(codezip, "prepare_cuda", lambda: None)
    monkeypatch.setattr(driver, "library", object)

    class FailingDevice:
        @classmethod
        def from_nonoverlapping_image(cls, binary, tables):
            return cls()

        def scan_pointers(self, start, count, entries, *, pointer_size):
            raise gpu.BackendError(f"{name} pointer scan failed in test")

    monkeypatch.setattr(gpu, "Device", FailingDevice)
    output, receipt, patch = (tmp_path / part for part in ("output", "receipt", "patch"))
    for path in (output, receipt, patch):
        path.write_bytes(b"original")
    args = [str(firmware.manifest), str(HOOK), "-o", str(output), "-r", str(receipt), "-p", str(patch)]
    assert main([*args, f"--{name.lower()}"]) == 1
    assert f"{name} pointer scan failed in test" in capsys.readouterr().err
    assert all(path.read_bytes() == b"original" for path in (output, receipt, patch))
    assert gpu.backend_name() == "cuda"
    assert main(args) == 0
    assert all(path.read_bytes() != b"original" for path in (output, receipt, patch))


@pytest.mark.parametrize("firmware", ["x86_64"], indirect=True)
def test_vulkan_requires_compaction_and_excludes_cuda(
    firmware: Firmware, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    output, receipt = tmp_path / "output", tmp_path / "receipt"
    output.write_bytes(b"existing image")
    receipt.write_bytes(b"existing receipt")
    args = [str(firmware.manifest), str(HOOK), "-o", str(output), "-r", str(receipt), "--vulkan"]
    assert main([*args, "--codezipless"]) == 1
    assert "--codezipless cannot be combined with --vulkan" in capsys.readouterr().err
    with pytest.raises(SystemExit) as error:
        main([*args, "--cuda"])
    assert error.value.code == 2
    message = capsys.readouterr().err
    assert "--cuda" in message and "--vulkan" in message
    assert output.read_bytes() == b"existing image"
    assert receipt.read_bytes() == b"existing receipt"


@pytest.mark.parametrize("firmware", ["x86_64"], indirect=True)
def test_cold_cache_leaves_saved_compaction_and_tables_untouched(firmware, tmp_path, monkeypatch):
    saved = tmp_path / "saved-caches"
    saved.mkdir()
    monkeypatch.setenv("TMPDIR", str(saved))
    output, receipt = tmp_path / "hooked.bin", tmp_path / "receipt.yaml"
    command = [
        sys.executable, recr.__file__, str(firmware.manifest), str(HOOK),
        "--cc", shlex.join(firmware.compiler), "-o", str(output), "-r", str(receipt),
    ]
    subprocess.run(command, check=True, capture_output=True)
    expected = output.read_bytes(), receipt.read_bytes()
    compaction, = saved.glob("codezip-recr-*/*.json")
    invalid = b"{}"
    compaction.write_bytes(sha256(invalid).hexdigest().encode() + b"\n" + invalid)
    files = sorted(path for path in saved.rglob("*") if path.is_file())
    assert any(path.suffix == ".json" for path in files)
    assert any(path.suffix == ".pickle" for path in files)
    before = {path: (path.stat().st_mtime_ns, path.read_bytes()) for path in files}

    output.unlink()
    receipt.unlink()
    subprocess.run([*command, "--cold-cache"], check=True, capture_output=True)
    assert (output.read_bytes(), receipt.read_bytes()) == expected
    assert sorted(path for path in saved.rglob("*") if path.is_file()) == files
    assert {path: (path.stat().st_mtime_ns, path.read_bytes()) for path in files} == before


@pytest.mark.parametrize("firmware", ["riscv64"], indirect=True)
def test_recr_forces_riscv_hook_with_unresolved_local_flow(
    firmware: Firmware, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    transform = firmware.layout["functions"]["transform"]
    entry = transform["start_address"]
    text = firmware.layout["regions"][-1]
    offset = text["file_offset"] + entry - text["start_address"]
    # Return through a1 so the decoder sees an indirect branch. The jump is
    # beyond the four bytes moved to the trampoline.
    code = bytes.fromhex("0d05 0100 8685 8285")  # c.addi a0,3; c.nop; c.mv a1,ra; c.jr a1
    assert len(code) == transform["length"]
    data = bytearray(firmware.binary.read_bytes())
    data[offset:offset + len(code)] = code
    firmware.binary.write_bytes(data)
    assert firmware.run(firmware.binary, tmp_path / "original") == 14

    source, output, receipt = (tmp_path / name for name in ("hook.re.c", "output", "receipt"))
    output.write_bytes(b"existing image")
    receipt.write_bytes(b"existing receipt")
    args = [
        str(firmware.manifest), str(source), "--cc", shlex.join(firmware.compiler),
        "-o", str(output), "-r", str(receipt),
    ]
    hook = HOOK.read_text()
    source.write_text(hook)
    assert main(args) == 1
    diagnostic = capsys.readouterr().err
    assert f"has unresolved local control flow from {entry + 6:#x}" in diagnostic
    assert "@@transform" in diagnostic and "risky" in diagnostic
    assert output.read_bytes() == b"existing image"
    assert receipt.read_bytes() == b"existing receipt"

    source.write_text(hook.replace("@transform", "@@transform"))
    assert main(args) == 0
    assert firmware.run(output, tmp_path / "hooked") == 24
    assert output.read_bytes()[offset + 4:offset + len(code)] == code[4:]


def test_recr_places_hook_within_import_range(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    import unicorn
    from unicorn.x86_const import UC_X86_REG_EAX, UC_X86_REG_RIP, UC_X86_REG_RSP

    image, manifest, source, output, receipt = (
        tmp_path / name for name in ("image.bin", "image.yaml", "hook.re.c", "out", "receipt")
    )
    helper, spare, entry = 0x10000000, 0x8fffff00, 0x90100000
    image.write_bytes(bytes.fromhex("b807000000 c3 b82a000000 c3") + b"\x90" * 511 + b"\xc3")
    layout = {
        "binary": image.name, "isa": "x86_64",
        "regions": [
            dict(start_address=entry, file_offset=0, length=6, permissions="rx"),
            dict(start_address=helper, file_offset=6, length=6, permissions="rx"),
            dict(start_address=spare, file_offset=12, length=512, permissions="rx"),
        ],
        "functions": {
            "helper": dict(start_address=helper, length=6, declaration="int helper(void);"),
            "spare": dict(start_address=spare, length=512),
            "transform": dict(start_address=entry, length=6, declaration="int transform(void);"),
        },
    }
    manifest.write_text(yaml.safe_dump(layout))
    source.write_text("int @transform(void) { return helper() + 1; }")
    args = [
        str(manifest), str(source), "-o", str(output), "-r", str(receipt),
        "--", "-O2", "-falign-functions=16", "-fcf-protection=none",
    ]
    # Only the lower part of spare can reach helper. Keep the closest aligned start.
    expected = 0x8ffffff0
    assert main(["--plan", *args]) == 0
    section, = [s for s in json.loads(capsys.readouterr().out)["sections"] if s["permissions"] == "rx"]
    placement, = section["placements"]
    assert placement["address"] == expected
    assert main(args) == 0
    patched = output.read_bytes()
    assert len(patched) == image.stat().st_size and patched[6:12] == image.read_bytes()[6:12]
    assert patched[0] == 0xe9 and entry + 5 + int.from_bytes(patched[1:5], "little", signed=True) == expected
    start = 12 + expected - spare
    code = patched[start:start + placement["size"]]
    call = code.index(b"\xe8")
    assert expected + call + 5 + int.from_bytes(code[call + 1:call + 5], "little", signed=True) == helper

    cpu = unicorn.Uc(unicorn.UC_ARCH_X86, unicorn.UC_MODE_64)
    for region in layout["regions"]:
        address, offset = region["start_address"], region["file_offset"]
        cpu.mem_map(address & ~0xfff, 0x2000)
        cpu.mem_write(address, patched[offset:offset + region["length"]])
    cpu.mem_map(0x1000, 0x1000)
    cpu.reg_write(UC_X86_REG_RSP, 0x1ff8)
    cpu.mem_write(0x1ff8, (0x1000).to_bytes(8, "little"))
    cpu.emu_start(entry, 0x1000, count=32)
    assert cpu.reg_read(UC_X86_REG_RIP) == 0x1000
    assert cpu.reg_read(UC_X86_REG_EAX) == 43
    previous = patched, receipt.read_bytes()
    capsys.readouterr()

    # Moving the first available byte past that start rules out every aligned placement.
    layout["regions"][2]["start_address"] = layout["functions"]["spare"]["start_address"] = expected + 1
    manifest.write_text(yaml.safe_dump(layout))
    assert main(args) == 1
    diagnostic = capsys.readouterr().err
    assert "R_X86_64_PLT32" in diagnostic and "helper" in diagnostic and "signed 32-bit" in diagnostic
    assert (output.read_bytes(), receipt.read_bytes()) == previous


@pytest.mark.parametrize("firmware", ["riscv64"], indirect=True)
def test_recr_places_riscv_hook_and_trampoline_in_reach(firmware: Firmware, tmp_path: Path) -> None:
    far = 0x900000
    data = bytes.fromhex("13000000") * 7 + bytes.fromhex("67800000")
    offset = firmware.binary.stat().st_size
    with firmware.binary.open("ab") as image:
        image.write(data)
    firmware.layout["regions"].append(dict(start_address=far, file_offset=offset, length=len(data), permissions="rx"))
    firmware.layout["functions"]["far_spare"] = dict(start_address=far, length=len(data))
    firmware.manifest.write_text(yaml.safe_dump(firmware.layout), encoding="utf-8")

    output = tmp_path / "hooked.bin"
    receipt = tmp_path / "receipt.yaml"
    assert main([
        str(firmware.manifest), str(HOOK), "--cc", shlex.join(firmware.compiler), "-o", str(output), "-r", str(receipt),
    ]) == 0
    assert firmware.run(output, tmp_path / "hooked") == 24
    assert output.read_bytes()[offset:] == b"\xff" * len(data)
    assert any(item["address"] == far for item in yaml.safe_load(receipt.read_text())["freed"])


@pytest.mark.parametrize("early", [False, True], ids=["after-xrefs", "before-compaction"])
def test_recr_reports_each_failed_trampoline(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, early: bool,
) -> None:
    _isolate_compaction_cache(tmp_path, monkeypatch)
    image, manifest, source = (tmp_path / name for name in ("image.bin", "image.yaml", "hooks.re.c"))
    output, receipt, stream = (tmp_path / name for name in ("output", "receipt", "patchstream"))
    base = 0x400000
    ret = bytes.fromhex("67 80 00 00")
    auipc = bytes.fromhex("97 97 2e 00")
    nop = bytes.fromhex("13 00 00 00")
    data = auipc + ret + nop + ret + auipc + ret + nop * 31 + ret
    # This range looks promising before xref recovery, which finds the pointer
    # to it in the read-only region and keeps it out of the receipt.
    retained = nop * 7 + ret
    pointer = (base + 0x1000).to_bytes(8, "little")
    image.write_bytes(data + retained + pointer)
    manifest.write_text(yaml.safe_dump({
        "binary": image.name,
        "isa": "riscv64",
        "riscv": {"march": "rv64ic", "abi": "lp64"},
        "entry_points": [base + 0x1000] if early else [],
        "regions": [
            dict(start_address=base, file_offset=0, length=len(data), permissions="rx"),
            dict(start_address=base + 0x1000, file_offset=len(data), length=len(retained), permissions="rx"),
            dict(start_address=base + 0x2000, file_offset=len(data) + len(retained), length=8, permissions="r"),
        ],
        "functions": {
            "core_4": dict(start_address=base, length=8, declaration="void core_4(void);"),
            "valid": dict(start_address=base + 8, length=8, declaration="void valid(void);"),
            "core_2": dict(start_address=base + 16, length=8, declaration="void core_2(void);"),
            "spare": dict(start_address=base + 24, length=128),
            "retained": dict(start_address=base + 0x1000, length=len(retained)),
        },
    }))
    source.write_text("".join(f"void @{name}(void) {{ {name}(); }}\n" for name in ("core_4", "valid", "core_2")))
    for destination in (output, receipt, stream):
        destination.write_bytes(b"previous contents")

    if early:
        def unexpected_compaction(*args, **kwargs):
            pytest.fail("impossible trampoline placement should fail before compaction")

        monkeypatch.setattr(codezip, "run_pipeline", unexpected_compaction)

    assert main([
        str(manifest), str(source), "--cc", shlex.join(RISCV64_CC),
        "-o", str(output), "-r", str(receipt), "-p", str(stream),
    ]) == 1

    errors = capsys.readouterr().err.splitlines()
    assert len(errors) == 2
    for error, name in zip(errors, ("core_4", "core_2")):
        if early:
            assert f"no possible trampoline placement for hook {name!r} before compaction" in error
            assert "congruent to" in error
        else:
            assert f"no encodable trampoline placement for hook {name!r}" in error
            assert f"cannot relocate entry instruction of {name!r}" in error
            assert "It must be a multiple of 0x1000" in error
    for destination in (output, receipt, stream):
        assert destination.read_bytes() == b"previous contents"


def test_recr_reports_invalid_hooks_before_compiling(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    image, manifest, source = (tmp_path / name for name in ("image.bin", "image.yaml", "hooks.re.c"))
    output, receipt = tmp_path / "output", tmp_path / "receipt"
    data = bytes.fromhex("b8 00 00 00 00 c3 c3 b8 00 00 00 00")
    image.write_bytes(data)
    manifest.write_text(yaml.safe_dump({
        "binary": image.name,
        "isa": "x86_64",
        "regions": [dict(start_address=0x400000, file_offset=0, length=len(data))],
        "functions": {
            "untyped": dict(start_address=0x400000, length=6),
            "tiny": dict(start_address=0x400006, length=1, declaration="void tiny(void);"),
            "truncated": dict(start_address=0x400007, length=4, declaration="int truncated(void);"),
        },
    }))
    source.write_text(
        "void @absent(void) {}\nint @untyped(void) { return 0; }\n"
        "void @@tiny(void) {}\nint @@truncated(void) { return 0; }\n"
    )
    output.write_bytes(b"previous output")
    receipt.write_bytes(b"previous receipt")

    def unexpected_compiler(*args, **kwargs):
        pytest.fail("hook validation should fail before compilation")

    monkeypatch.setattr(recr, "compile_unit", unexpected_compiler)
    assert main([str(manifest), str(source), "-o", str(output), "-r", str(receipt)]) == 1
    diagnostics = capsys.readouterr().err
    assert "hook 'absent' must match exactly one original function" in diagnostics
    assert "raw manifest has no declaration for hook 'untyped'" in diagnostics
    assert "hook 'tiny' at 0x400006 has no 5-byte entry window" in diagnostics
    assert "cannot uplift function truncated: instruction at 0x400007 extends past the function end" in diagnostics
    assert output.read_bytes() == b"previous output"
    assert receipt.read_bytes() == b"previous receipt"


def test_recr_reports_import_and_relocation_errors_before_compaction(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    image, manifest, source = (tmp_path / name for name in ("image.bin", "image.yaml", "extension.re.c"))
    output, receipt = tmp_path / "output", tmp_path / "receipt"
    image.write_bytes(bytes.fromhex("67 80 00 00"))
    manifest.write_text(yaml.safe_dump({
        "binary": image.name,
        "isa": "riscv64",
        "riscv": {"march": "rv64i", "abi": "lp64"},
        "regions": [dict(start_address=0x400000, file_offset=0, length=4)],
    }))
    source.write_text("int marker;\n")
    output.write_bytes(b"previous output")
    receipt.write_bytes(b"previous receipt")

    unresolved = Symbol("missing", "SHN_UNDEF", 0)
    oversized = Symbol("oversized", "SHN_ABS", 0x100000000)
    section = Section(".text", bytes(32), 6, 4, [
        Relocation(0, riscv.ABS64, unresolved, 0),
        Relocation(8, riscv.ABS64, Symbol("other_missing", "SHN_UNDEF", 0), 0),
        Relocation(16, riscv.PCREL_LO12_I, Symbol("", 1, 16), 0),
        Relocation(20, 255, oversized, 0),
        Relocation(24, riscv.ABS32, oversized, 0),
        Relocation(28, riscv.HI20, oversized, 0),
    ])
    extension = Object({1: section}, {})

    def unexpected_compaction(*args, **kwargs):
        pytest.fail("fixed relocation failures should be reported before compaction")

    monkeypatch.setattr(Object, "read", lambda *_: extension)
    monkeypatch.setattr(codezip, "run_pipeline", unexpected_compaction)
    assert main([
        str(manifest), str(source), "--cc", shlex.join(RISCV64_CC),
        "-o", str(output), "-r", str(receipt),
    ]) == 1
    diagnostics = capsys.readouterr().err
    assert "undefined exported symbol 'missing'" in diagnostics
    assert "undefined exported symbol 'other_missing'" in diagnostics
    assert "missing its R_RISCV_PCREL_HI20 anchor at .text+0x10" in diagnostics
    assert "unsupported RISC-V relocation 255" in diagnostics
    assert "R_RISCV_32 at .text+0x18 for symbol 'oversized' resolves to 0x100000000" in diagnostics
    assert "R_RISCV_HI20 at .text+0x1c for symbol 'oversized' resolves to 0x100000000" in diagnostics
    assert output.read_bytes() == b"previous output"
    assert receipt.read_bytes() == b"previous receipt"


@pytest.mark.parametrize("failure", ["unreachable", "overrun", "fallthrough", "decode"])
def test_recr_classifies_uplift_failures(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch, failure: str,
) -> None:
    _isolate_compaction_cache(tmp_path, monkeypatch)
    image = tmp_path / "original.bin"
    manifest = tmp_path / "original.yaml"
    hook = tmp_path / "change.re.c"
    output = tmp_path / "result.bin"
    receipt = tmp_path / "receipt.yaml"
    base = 0x400000
    bad, neighbor = 0x40, 0x60
    data = bytearray(b"\xcc" * 0x200)
    data[:6] = bytes.fromhex("b8 07 00 00 00 c3")
    data[0x100:0x180] = b"\x90" * 0x7f + b"\xc3"
    if failure == "unreachable":
        data[bad:bad + 4] = bytes.fromhex("eb 02 90 90")
        # The only reachable branch into neighbor targets its second instruction.
        disp = neighbor + 1 - (bad + 9)
        data[bad + 4:bad + 9] = b"\xe9" + disp.to_bytes(4, "little", signed=True)
        data[neighbor:neighbor + 4] = bytes.fromhex("90 90 90 c3")
        length = 9
        reason = "2 decoded instruction(s) are unreachable"
    elif failure == "overrun":
        neighbor = bad + 2
        data[bad:neighbor + 4] = bytes.fromhex("b8 90 90 90 90 c3")
        length = 2
        reason = "extends past the function end"
    elif failure == "fallthrough":
        neighbor, length = bad + 1, 1
        data[bad:neighbor + 4] = bytes.fromhex("90 90 90 90 c3")
        reason = f"instruction at {base + bad:#x} falls through to {base + neighbor:#x}"
    else:
        bad, length = len(data) - 1, 1
        data[bad] = 0x0f
        data[neighbor:neighbor + 4] = bytes.fromhex("90 90 90 c3")
        reason = "failed to decode instruction"
    image.write_bytes(data)
    manifest.write_text(yaml.safe_dump({
        "binary": image.name,
        "isa": "x86_64",
        "regions": [dict(start_address=base, file_offset=0, length=len(data), permissions="rx")],
        "functions": {
            "transform": dict(start_address=base, length=6, declaration="int transform(void);"),
            "bad": dict(start_address=base + bad, length=length),
            "neighbor": dict(start_address=base + neighbor, length=4),
            "spare": dict(start_address=base + 0x100, length=0x80),
        },
    }))
    hook.write_text("int @transform(void) { return 17; }\n")
    args = [str(manifest), str(hook), "-o", str(output), "-r", str(receipt), "--cc", "gcc"]
    assert main(args) == (1 if failure == "decode" else 0)
    stderr = capsys.readouterr().err
    if failure == "decode":
        assert reason in stderr
        assert "failed to uplift bad" in stderr
        assert f"[{base + bad:#x}, {base + bad + length:#x}) using x86_64" in stderr
        assert "Available bytes are 0f" in stderr
        assert not output.exists()
        assert not receipt.exists()
        return

    assert reason not in stderr
    assert main([*args, "-Winvalid-function-extent"]) == 0
    stderr = capsys.readouterr().err
    assert reason in stderr
    assert "recr: warning: cannot uplift function bad:" in stderr
    assert "[-Winvalid-function-extent]" in stderr
    rewritten = output.read_bytes()
    assert rewritten[bad:bad + length] == data[bad:bad + length]
    assert rewritten[neighbor:neighbor + 4] == data[neighbor:neighbor + 4]
    assert rewritten[:6] != data[:6]
    previous_receipt = receipt.read_bytes()

    def unexpected_compaction(*args, **kwargs):
        pytest.fail("expected to reuse compaction and replay its extent warnings")

    monkeypatch.setattr(codezip, "run_pipeline", unexpected_compaction)
    assert main([*args, "-Winvalid-function-extent", "-Werror"]) == 1
    assert "recr: error: cannot uplift function bad:" in capsys.readouterr().err
    assert output.read_bytes() == rewritten
    assert receipt.read_bytes() == previous_receipt

    assert main([*args, "-Werror", "-Winvalid-function-extent", "-Wno-invalid-function-extent"]) == 0
    assert reason not in capsys.readouterr().err
    assert output.read_bytes() == rewritten
    assert receipt.read_bytes() == previous_receipt


@pytest.mark.parametrize("case", ["unused-tail", "used-tail", "used-gap", "retained-tail"])
def test_recr_reuses_raw_compaction_across_hook_edits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], case: str,
) -> None:
    _isolate_compaction_cache(tmp_path, monkeypatch)
    image, manifest, hook = (tmp_path / name for name in ("image.bin", "image.yaml", "hook.re.c"))
    output, receipt = tmp_path / "output", tmp_path / "receipt.yaml"
    base = 0x400000
    data = bytearray(b"\xcc" * 0x210)
    data[:6] = bytes.fromhex("b8 07 00 00 00 c3")
    data[0x100:0x180] = b"\x90" * 0x7f + b"\xc3"
    functions = {
        "transform": dict(start_address=base, length=6, declaration="int transform(void);"),
        "spare": dict(start_address=base + 0x100, length=0x80),
    }
    uses_space = case != "unused-tail"
    if case == "used-gap":
        # The six-byte extension fits exactly between the JMP and CALL EDX.
        body = bytes.fromhex("b801000000 b902000000 83c002")
        sequence = body + bytes.fromhex("ffd2 c3")
        shared = body + b"\xc3"
    else:
        sequence = bytes.fromhex("8b07 0306 0fafc0 8902 31c9 c3" if uses_space else "8b07 0306 0fafc0 8902 c3")
        shared = sequence
    for index in range(3):
        start = 0x20 + 0x20 * index
        data[start:start + len(sequence)] = sequence
        functions[f"retained_{index}"] = dict(start_address=base + start, length=len(sequence))
        if case == "retained-tail":
            # A direct call can follow an entry jump. A possible data
            # reference to the first byte rules out replacing that byte.
            pc = 0x200 + 5 * index
            data[pc:pc + 5] = b"\xe8" + (start - pc - 5).to_bytes(4, "little", signed=True)
        else:
            data[0x200 + 4 * index:0x204 + 4 * index] = (base + start).to_bytes(4, "little")
    image.write_bytes(data)
    layout = {
        "binary": image.name, "isa": "x86" if case == "used-gap" else "x86_64", "functions": functions,
        "regions": [dict(start_address=base, file_offset=0, length=len(data), permissions="rwx")],
    }
    manifest.write_text(yaml.safe_dump(layout))
    hook.write_text("int @transform(void) { return 17; }\n")
    args = [str(manifest), str(hook), "--cc", "gcc", "-o", str(output), "-r", str(receipt), "-fcf-protection=none"]
    run_pipeline = codezip.run_pipeline
    compactions = 0

    def count_compaction(*args, **kwargs):
        nonlocal compactions
        compactions += 1
        return run_pipeline(*args, **kwargs)

    monkeypatch.setattr(codezip, "run_pipeline", count_compaction)
    assert main(args) == 0
    full_summary = json.loads(capsys.readouterr().err.splitlines()[-1])
    assert compactions == 1
    initial_output, initial_receipt = output.read_bytes(), receipt.read_bytes()
    if case == "retained-tail":
        assert initial_output[0x20:0x22] == bytes.fromhex("eb1e")
        assert initial_output[0x40:0x40 + len(sequence)] == sequence
    else:
        assert initial_output[0x20] == 0xe8
    patch = tmp_path / "stream"
    assert main([*args, "-p", str(patch)]) == 0
    patch_summary = json.loads(capsys.readouterr().err.splitlines()[-1])
    assert set(full_summary) == {"rwx"}
    assert patch_summary == full_summary  # Neither build needs an original trampoline.
    assert compactions == 1
    replay = _apply_patchstream(read_raw_input(manifest).binary, patch.read_bytes(), "I" if case == "used-gap" else "Q")
    assert output.read_bytes() == replay
    minimal_receipt = yaml.safe_load(receipt.read_text())
    assert minimal_receipt["freed"] == []
    modified = {item["address"] for item in minimal_receipt["modified"]}
    assert (base + 0x20 in modified) == uses_space
    assert base + 0x40 not in modified
    assert base + 0x60 not in modified
    assert replay[0] == 0xe9
    for start in (0x20, 0x40, 0x60):
        expected = initial_output[start:start + len(sequence)] if uses_space and start == 0x20 else sequence
        if case == "retained-tail" and start == 0x20:
            # The jump and extension are live. Replay leaves unused bytes intact.
            expected = bytes.fromhex("eb1e b811000000 c3") + sequence[8:]
        assert replay[start:start + len(sequence)] == expected
    if case != "retained-tail":
        assert replay[0x100:0x100 + len(shared)] == (shared if uses_space else data[0x100:0x100 + len(shared)])
    if case == "used-gap":
        assert replay[0x25:0x30] == bytes.fromhex("eb06 b811000000 c3 ffd2 c3")

    hook.write_text("int @transform(void) { return 18; }\n")
    assert main(args) == 0
    assert compactions == 1
    edited_output = output.read_bytes()
    assert edited_output != initial_output
    assert receipt.read_bytes() == initial_receipt

    entry, = tmp_path.glob("codezip-recr-*/*.json")
    entry.write_bytes(b"incomplete")
    assert main(args) == 0
    assert compactions == 2
    assert output.read_bytes() == edited_output

    layout["entry_points"] = [functions["retained_0"]["start_address"]]
    manifest.write_text(yaml.safe_dump(layout))
    assert main(args) == 0
    assert compactions == 3
    assert output.read_bytes()[0x20:0x20 + len(sequence)] == sequence

    data[-1] = 0x42
    image.write_bytes(data)
    assert main(args) == 0
    assert compactions == 4
    assert output.read_bytes()[-1] == 0x42


def test_recr_invalidates_raw_compaction_when_switch_case_is_added(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    _isolate_compaction_cache(tmp_path, monkeypatch)
    image, manifest, xml, rec, output, receipt = (
        tmp_path / name for name in ("image.bin", "image.yaml", "image.xml", "empty.re.c", "output", "receipt.yaml")
    )
    base = 0x400000
    contents = bytes.fromhex("c3 cc 90 c3")
    image.write_bytes(contents)
    manifest.write_text(yaml.safe_dump({
        "binary": image.name,
        "regions": [dict(start_address=base, file_offset=0, length=len(contents), permissions="rx")],
    }))
    rec.write_text("")
    root = ET.Element("PROGRAM")
    ET.SubElement(root, "PROCESSOR", LANGUAGE_PROVIDER="x86:LE:64:default:gcc")
    functions = ET.SubElement(root, "FUNCTIONS")
    fragment = ET.SubElement(functions, "FUNCTION", NAME="fragment", ENTRY_POINT="400002")
    ET.SubElement(fragment, "ADDRESS_RANGE", START="400002", END="400003")
    export = ET.ElementTree(root)
    export.write(xml)
    args = [str(manifest), str(xml), str(rec), "-o", str(output), "-r", str(receipt)]

    assert main(args) == 0
    assert output.read_bytes() == bytes.fromhex("c3 cc ff ff")
    assert json.loads(capsys.readouterr().err.splitlines()[-1]) == {"rx": {"freed": 2, "used": 0}}

    case = ET.SubElement(functions, "FUNCTION", NAME="switchD_ram:400000::caseD_f", ENTRY_POINT="ram:400003")
    ET.SubElement(case, "ADDRESS_RANGE", START="ram:400003", END="ram:400003")
    export.write(xml)

    assert main(args) == 0
    assert output.read_bytes() == contents
    assert yaml.safe_load(receipt.read_text()) == {"freed": []}
    assert json.loads(capsys.readouterr().err.splitlines()[-1]) == {}


@pytest.mark.parametrize(("address", "operand", "expected"), [
    pytest.param(0xffffffffffffe000, "data", "37 e5 ff ff 13 05 05 00", id="unsigned"),
    pytest.param(0, "data-8192", "37 e5 ff ff 13 05 05 00", id="signed"),
    pytest.param(0xffffffff7ffff800, "data", "37 05 00 80 13 05 05 80", id="lowest"),
    pytest.param(0xffffffffffffffff, "data", "37 05 00 00 13 05 f5 ff", id="round-to-zero"),
    pytest.param(0xffffffff7ffff7ff, "data", None, id="below-range"),
    pytest.param(0xffffffffffffffff, "data+1", None, id="overflow"),
    pytest.param(0xffffffffffffe000, None, None, id="pc-relative"),
])
def test_recr_rv64_high_addresses(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], address: int, operand: str | None, expected: str | None,
) -> None:
    image, manifest, source = (tmp_path / name for name in ("image.bin", "raw.yaml", "extension.re.c"))
    output, receipt = tmp_path / "output", tmp_path / "receipt"
    image.write_bytes(bytes(8))
    manifest.write_text(yaml.safe_dump({
        "binary": image.name, "isa": "riscv64", "riscv": {"march": "rv64i", "abi": "lp64"},
        "regions": [dict(start_address=0x400000, file_offset=0, length=8, permissions="rx")],
        "freed": [dict(address=0x400000, length=8, permissions="rx")],
        "symbols": {"data": dict(address=address)},
    }))
    if operand is None:
        source.write_text('__asm__("auipc a0,%pcrel_hi(data)");\n')
    else:
        source.write_text(f'__asm__("lui a0,%hi({operand}); addi a0,a0,%lo({operand})");\n')
    output.write_bytes(b"previous output")
    receipt.write_bytes(b"previous receipt")
    result = main([
        str(manifest), str(source), "--cc", shlex.join(RISCV64_CC), "--codezipless",
        "-o", str(output), "-r", str(receipt),
    ])
    diagnostic = capsys.readouterr().err
    if expected is not None:
        assert result == 0, diagnostic
        assert output.read_bytes() == bytes.fromhex(expected)
    else:
        assert result == 1
        assert ("Rounded AUIPC displacement" if operand is None else "Rounded LUI immediate") in diagnostic
        assert output.read_bytes() == b"previous output"
        assert receipt.read_bytes() == b"previous receipt"


def test_recr_checks_fixed_riscv_hi20_before_compaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    _isolate_compaction_cache(tmp_path, monkeypatch)
    image, manifest, hook = (tmp_path / name for name in ("image.bin", "image.yaml", "hook.re.c"))
    output, receipt = tmp_path / "output", tmp_path / "receipt.yaml"
    base = 0x400000
    data = bytes.fromhex("1b 05 15 00 67 80 00 00") + bytes(8)
    data += bytes.fromhex("13 00 00 00") * 63 + bytes.fromhex("67 80 00 00")
    image.write_bytes(data)
    layout = {
        "binary": image.name, "isa": "riscv64", "riscv": {"march": "rv64i", "abi": "lp64"},
        "functions": {
            "transform": dict(start_address=base, length=8, declaration="int transform(int value);"),
            "spare": dict(start_address=base + 16, length=256),
        },
        "regions": [
            dict(start_address=base, file_offset=0, length=len(data), permissions="rx"),
            dict(start_address=0x7ffff7fc, length=8, permissions="rw"),
        ],
        "symbols": {"counter": dict(address=0x7ffff7fc, declaration="extern volatile int counter;")},
    }
    manifest.write_text(yaml.safe_dump(layout))
    hook.write_text("int @transform(int value) { return value + counter; }\n")
    args = [str(manifest), str(hook), "--cc", shlex.join(RISCV64_CC), "-o", str(output), "-r", str(receipt)]
    assert main(args) == 0
    original_output, original_receipt = output.read_bytes(), receipt.read_bytes()
    layout["symbols"]["counter"]["address"] += 4
    manifest.write_text(yaml.safe_dump(layout))

    def unexpected_compaction(*args, **kwargs):
        pytest.fail("an unencodable fixed relocation should fail before compaction")

    with monkeypatch.context() as patch:
        patch.setattr(codezip, "run_pipeline", unexpected_compaction)
        assert main([*args, "--verbose"]) == 1
    diagnostic = capsys.readouterr().err
    assert "R_RISCV_HI20 at .text.__recr_hook_transform+" in diagnostic
    assert "symbol 'counter' resolves to 0x7ffff800" in diagnostic
    assert "Rounded LUI immediate +0x80000000 does not fit" in diagnostic
    assert "[-0x80000000, +0x7ffff000]" in diagnostic
    assert "-- -mcmodel=medany" in diagnostic
    assert output.read_bytes() == original_output
    assert receipt.read_bytes() == original_receipt
    assert main([*args, "--", "-mcmodel=medany"]) == 0

    layout["regions"][1]["start_address"] = 0xb0200c44
    layout["symbols"]["counter"]["address"] = 0xb0200c44
    layout["symbols"]["other"] = dict(address=0xb0200c48, declaration="extern volatile int other;")
    manifest.write_text(yaml.safe_dump(layout))
    hook.write_text("int @transform(int value) { return value + counter + other; }\n")
    medany_output, medany_receipt = output.read_bytes(), receipt.read_bytes()
    assert main([*args, "--", "-mcmodel=medany"]) == 1
    diagnostic = capsys.readouterr().err
    assert "R_RISCV_PCREL_HI20 at .text.__recr_hook_transform+" in diagnostic
    assert "for symbol 'counter' failed. cannot reach 0xb0200c44 from 0x" in diagnostic
    assert "for symbol 'other' failed. cannot reach 0xb0200c48 from 0x" in diagnostic
    assert "Rounded AUIPC displacement" in diagnostic
    assert output.read_bytes() == medany_output
    assert receipt.read_bytes() == medany_receipt


@pytest.mark.parametrize("with_ghidra_export", [False, True], ids=["yaml-functions", "ghidra-functions"])
@pytest.mark.parametrize(("warning_flags", "warns"), [
    ([], False),
    (["-Wall", "-Werror=unused-variable"], True),
    (["-Wall", "-Werror", "-Wno-function-outside-executable-range", "-Wno-skip-short-functions"], False),
    (["-Wno-skip-short-functions", "-Wno-function-outside-executable-range", "-Werror", "-Wall"], False),
], ids=["default", "all", "suppress-after", "suppress-before"])
def test_recr_hooks_static_raw_image(
    firmware: Firmware, tmp_path: Path, capsys: pytest.CaptureFixture[str], with_ghidra_export: bool,
    warning_flags: list[str], warns: bool,
) -> None:
    receipt = tmp_path / "receipt.yaml"
    before = firmware.binary.read_bytes()
    text = firmware.layout["regions"][-1]
    ignored = {
        "unmapped": {"start_address": 0x500000, "length": 4, "declaration": "invalid declaration"},
        "in_data": {"start_address": firmware.layout["regions"][0]["start_address"], "length": 4},
        "crosses_text_end": {"start_address": text["start_address"] + 2, "length": text["length"]},
    }
    short_length = 1 if firmware.isa == "riscv64" else 0
    # Ghidra represents extents as inclusive address ranges.
    has_short_record = short_length > 0 or not with_ghidra_export
    if has_short_record:
        firmware.layout["functions"]["short"] = {"start_address": text["start_address"] + 4, "length": short_length}
    firmware.layout["functions"].update(ignored)
    export_args = []
    if with_ghidra_export:
        export = tmp_path / "firmware.xml"
        _write_ghidra_export(firmware, export, transform_name="main_app::transform")
        export_args.append(str(export))
        manifest = {key: value for key, value in firmware.layout.items() if key not in {"isa", "functions", "symbols"}}
    else:
        manifest = firmware.layout
    firmware.manifest.write_text(yaml.safe_dump(manifest), encoding="utf-8")
    assert main([
        str(firmware.manifest), *export_args, str(HOOK), "--cc", shlex.join(firmware.compiler), "-r", str(receipt),
        *warning_flags,
    ]) == 0
    stderr = capsys.readouterr().err
    assert stderr.count("[-Wfunction-outside-executable-range]") == (len(ignored) if warns else 0)
    assert ("[-Wskip-short-functions]" in stderr) == (warns and has_short_record)
    for name in ignored:
        assert (f"warning: skipping raw function {name!r}" in stderr) == warns
    output = firmware.binary.with_suffix(".bin.recr")
    assert firmware.run(output, tmp_path / "hooked") == 24
    assert firmware.binary.read_bytes() == before
    after = output.read_bytes()
    assert len(after) == len(before)
    patched = yaml.safe_load(receipt.read_text(encoding="utf-8"))
    assert patched["freed"]
    assert all(item["permissions"] == "rwx" for item in patched["freed"])
    described = set()
    for item in patched["freed"] + patched["modified"]:
        start, length = item["address"], item["length"]
        region, = [
            r for r in firmware.layout["regions"]
            if r["start_address"] <= start and start + length <= r["start_address"] + r["length"]
        ]
        offset = start - region["start_address"] + region["file_offset"]
        described.update(range(offset, offset + length))
    assert {i for i, (old, new) in enumerate(zip(before, after)) if old != new} <= described
    entries = {name: record["start_address"] for name, record in firmware.layout["functions"].items()}
    modified = {item["address"] for item in patched["modified"]}
    assert {entries["transform"], entries["spare"]} <= modified
    assert {entries["_start"], entries["dispatched"]}.isdisjoint(modified)


def test_recr_patchstream_hooks_raw_image(firmware: Firmware, tmp_path: Path) -> None:
    output = firmware.binary.with_suffix(".bin.recr")
    patch = tmp_path / "firmware.patch"
    args = [str(firmware.manifest), str(HOOK), "--cc", shlex.join(firmware.compiler)]
    before = firmware.binary.read_bytes()
    assert main([*args, "-p", str(patch)]) == 0
    raw = read_raw_input(firmware.manifest)
    replay = _apply_patchstream(raw.binary, patch.read_bytes(), "I" if firmware.isa == "x86" else "Q")
    assert replay == output.read_bytes()
    assert firmware.run(output, tmp_path / "hooked") == 24
    assert firmware.binary.read_bytes() == before


@pytest.mark.parametrize("with_ghidra_export", [False, True], ids=["manifest", "ghidra"])
@pytest.mark.parametrize("codezipless", [False, True], ids=["compaction", "codezipless"])
def test_recr_uses_manifest_space(
    firmware: Firmware, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_ghidra_export: bool,
    codezipless: bool, capsys: pytest.CaptureFixture[str],
) -> None:
    def unexpected_compaction(*args, **kwargs):
        pytest.fail("codezipless should skip compaction and its cache")

    if codezipless:
        monkeypatch.setattr(codezip, "run_pipeline", unexpected_compaction)
        monkeypatch.setattr(recr.compaction_cache, "entry_path", unexpected_compaction)
    spare = firmware.layout["functions"]["spare"]
    start, length = spare["start_address"], spare["length"]
    layout = {
        **firmware.layout,
        "freed": [
            {"address": start + 4, "length": 4, "permissions": "rw"},
            {"address": start + 8, "length": length - 24, "permissions": "rx"},
            {"address": start + length - 16, "length": 8, "permissions": "none"},
            {"address": start + length - 8, "length": 8, "permissions": "rx"},
        ],
    }
    export = None
    if with_ghidra_export:
        export = tmp_path / "functions.xml"
        _write_ghidra_export(firmware, export)
        del layout["functions"]
        del layout["symbols"]
    firmware.manifest.write_text(yaml.safe_dump(layout))
    output, receipt, patch = (tmp_path / name for name in ("output", "receipt", "patch"))
    args = [
        str(firmware.manifest), *([str(export)] if export else []), str(HOOK),
        *(["--codezipless"] if codezipless else []),
        "--cc", shlex.join(firmware.compiler), "-o", str(output), "-r", str(receipt),
    ]
    raw = read_raw_input(firmware.manifest, export, codezipless=codezipless)
    assert raw.freed == [
        PermissionRange(start + 4, start + 8, 6),
        PermissionRange(start + 8, start + length - 16, 5),
        PermissionRange(start + length - 16, start + length - 8, 0),
        PermissionRange(start + length - 8, start + length, 5),
    ]
    before = firmware.binary.read_bytes()
    assert main(args) == 0
    summary = json.loads(capsys.readouterr().err.splitlines()[-1])
    assert firmware.run(output, tmp_path / "hooked") == 24
    after = output.read_bytes()
    record = yaml.safe_load(receipt.read_text())
    assert record["freed"]
    remaining_rx = sum(item["length"] for item in record["freed"] if item["permissions"] == "rx")
    assert summary == {
        "none": {"freed": 8, "used": 0},
        "rw": {"freed": 4, "used": 4},
        "rx": {"freed": length - 16, "used": length - 16 - remaining_rx},
    }
    for item in record["freed"]:
        address, size = item["address"], item["length"]
        assert item["permissions"] in ("none", "rx")
        assert start + 8 <= address < address + size <= start + length
        offset = raw.binary.virtual_to_file(address)
        assert after[offset:offset + size] == before[offset:offset + size]
    data_offset = raw.binary.virtual_to_file(start + 4)
    assert after[data_offset - 4:data_offset] == before[data_offset - 4:data_offset]
    assert after[data_offset:data_offset + 4] == b"\x02\x00\x00\x00"
    replay = bytearray(before)
    hook = firmware.layout["functions"]["transform"]["start_address"]
    for item in record["modified"]:
        address, size = item["address"], item["length"]
        assert address == hook or start + 4 <= address < address + size <= start + length
        offset = raw.binary.virtual_to_file(address)
        replay[offset:offset + size] = after[offset:offset + size]
    assert replay == after

    assert main([*args, "-p", str(patch)]) == 0
    assert json.loads(capsys.readouterr().err.splitlines()[-1]) == summary
    assert _apply_patchstream(raw.binary, patch.read_bytes(), "I" if firmware.isa == "x86" else "Q") == output.read_bytes() == after
    assert yaml.safe_load(receipt.read_text())["freed"] == []
    assert firmware.binary.read_bytes() == before


def test_recr_combines_manifest_and_compacted_space(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    _isolate_compaction_cache(tmp_path, monkeypatch)
    image, manifest, rec, output, receipt = (tmp_path / name for name in ("raw", "raw.yaml", "hooks.re.c", "output", "receipt"))
    base = 0x400000
    data = bytearray(b"\xcc" * 0x210)
    data[:6] = bytes.fromhex("b807000000 c3")
    data[0x100:0x180] = b"\x90" * 0x7f + b"\xc3"
    repeated = bytes.fromhex("8b07 0306 0fafc0 8902 31c9 c3")
    functions = {
        "transform": dict(start_address=base, length=6, declaration="int transform(void);"),
        "spare": dict(start_address=base + 0x100, length=0x80),
    }
    for index in range(3):
        start = 0x20 + 0x20 * index
        data[start:start + len(repeated)] = repeated
        functions[f"retained_{index}"] = dict(start_address=base + start, length=len(repeated))
        data[0x200 + 4 * index:0x204 + 4 * index] = (base + start).to_bytes(4, "little")
    image.write_bytes(data)
    layout = {
        "binary": image.name, "isa": "x86_64", "functions": functions,
        "regions": [
            dict(start_address=base, file_offset=0, length=0x200, permissions="rx"),
            dict(start_address=base + 0x200, file_offset=0x200, length=0x10, permissions="rw"),
        ],
    }
    manifest.write_text(yaml.safe_dump(layout))
    rec.write_text("int @transform(void) { return 17; }\n")
    args = [str(manifest), str(rec), "-o", str(output), "-r", str(receipt), "-fcf-protection=none"]
    assert main(args) == 0
    assert output.read_bytes()[0x20] == 0xe8
    capsys.readouterr()

    layout["freed"] = [
        dict(address=base + 0x22, length=1, permissions="none"),
        dict(address=base + 0xff, length=1, permissions="none"),
        dict(address=base + 0x20c, length=4, permissions="rw"),
    ]
    manifest.write_text(yaml.safe_dump(layout))
    rec.write_text("volatile int result = 17; int @transform(void) { return result; }\n")
    assert main(args) == 0
    summary = json.loads(capsys.readouterr().err.splitlines()[-1])
    assert summary["none"] == {"freed": 2, "used": 0}
    assert summary["rw"] == {"freed": 4, "used": 4}
    assert summary["rx"]["freed"] >= 0x80
    assert summary["rx"]["used"] > 0
    after = output.read_bytes()
    assert after[0x20:0x20 + len(repeated)] == repeated
    assert after[0x20c:] == (17).to_bytes(4, "little")
    receipt_data = yaml.safe_load(receipt.read_text())
    assert {"address": base + 0x22, "length": 1, "permissions": "none"} in receipt_data["freed"]
    assert all(not base + 0x20 <= item["address"] < base + 0x20 + len(repeated) for item in receipt_data["modified"])
    assert image.read_bytes() == data


def test_recr_excludes_function_extents_containing_declared_free_bytes(tmp_path: Path) -> None:
    image, manifest, rec, output = (tmp_path / name for name in ("raw", "raw.yaml", "empty.re.c", "output"))
    base = 0x400000
    # The jump in the oversized extent targets the second instruction of callee.
    data = bytes.fromhex("90 c3 e9 fa ff ff ff cc 0f")
    image.write_bytes(data)
    manifest.write_text(yaml.safe_dump({
        "binary": image.name, "isa": "x86_64",
        "regions": [dict(start_address=base, file_offset=0, length=len(data))],
        "functions": {
            "callee": dict(start_address=base, length=2),
            "oversized": dict(start_address=base + 2, length=7),
        },
        "freed": [dict(address=base + 7, length=2, permissions="rx")],
    }))
    rec.write_text("")
    assert main([str(manifest), str(rec), "-o", str(output), "-Winvalid-function-extent", "-Werror"]) == 0
    assert output.read_bytes() == data


@pytest.mark.parametrize("firmware", ["x86_64"], indirect=True)
@pytest.mark.parametrize(("case", "diagnostic"), [
    ("missing", "requires a 'freed' list"),
    ("empty", "insufficient cleared executable space"),
    ("zero", "length must be an integer greater than or equal to 1"),
    ("overlap", "freed ranges overlap"),
    ("outside", "must fit in one file-backed region"),
    ("entry", "overlaps a declared entry point or symbol"),
    ("hook", "overlaps protected function 'transform'"),
    ("missing-permissions", "permissions must be"),
    ("invalid-permissions", "permissions must be"),
    ("overstated", "exceed the backing region's rx permissions"),
    ("no-write", "needs rw permissions"),
    ("no-execute", "needs rx permissions"),
])
def test_recr_rejects_unusable_manifest_space(
    firmware: Firmware, tmp_path: Path, capsys: pytest.CaptureFixture[str], case: str, diagnostic: str,
) -> None:
    spare = firmware.layout["functions"]["spare"]
    start, length = spare["start_address"], spare["length"]
    hook = firmware.layout["functions"]["transform"]["start_address"]
    ranges = {
        "empty": [],
        "zero": [(start, 0, "rwx")],
        "overlap": [(start, length, "rwx"), (start + 1, 1, "rx")],
        "outside": [(start, length + 1, "rwx")],
        "entry": [(firmware.layout["entry_points"][0], 1, "rx")],
        "hook": [(hook + 1, 1, "rx")],
        "missing-permissions": [(start, length, None)],
        "invalid-permissions": [(start, length, "rxw")],
        "overstated": [(hook + 1, 1, "rwx")],
        "no-write": [(start, length, "rx")],
        "no-execute": [(start, length, "rw")],
    }
    if case != "missing":
        firmware.layout["freed"] = [
            {"address": address, "length": size, **({"permissions": flags} if flags is not None else {})}
            for address, size, flags in ranges[case]
        ]
        firmware.manifest.write_text(yaml.safe_dump(firmware.layout))
    output, receipt, patch = (tmp_path / name for name in ("output", "receipt", "patch"))
    for path in (output, receipt, patch):
        path.write_bytes(b"previous")
    modes = [["--codezipless"]]
    if case not in {"missing", "empty", "no-write", "no-execute"}:
        modes.append([])
    for options in modes:
        assert main([
            str(firmware.manifest), str(HOOK), *options, "-o", str(output), "-r", str(receipt), "-p", str(patch),
        ]) == 1
        assert diagnostic in capsys.readouterr().err
        assert all(path.read_bytes() == b"previous" for path in (output, receipt, patch))


def _write_ghidra_export(firmware: Firmware, output: Path, *, transform_name: str = "transform") -> None:
    root = ET.Element("PROGRAM")
    language = {
        "riscv64": "RISCV:LE:64:default:gcc", "x86_64": "x86:LE:64:default:gcc",
        "x86": "x86:LE:32:default:gcc",
    }[firmware.isa]
    ET.SubElement(root, "PROCESSOR", LANGUAGE_PROVIDER=language)
    functions = ET.SubElement(root, "FUNCTIONS")
    for name, record in firmware.layout["functions"].items():
        start, length = record["start_address"], record["length"]
        export_name = transform_name if name == "transform" else name
        function = ET.SubElement(functions, "FUNCTION", NAME=export_name, ENTRY_POINT=f"{start:x}")
        ET.SubElement(function, "ADDRESS_RANGE", START=f"{start:x}", END=f"{start + length - 1:x}")
        if name == "transform":
            ET.SubElement(function, "RETURN_TYPE", DATATYPE="int")
            ET.SubElement(function, "TYPEINFO_CMT").text = f"int {export_name}(int value)"
    counter_address = firmware.layout["symbols"]["counter"]["address"]
    counter = f"{counter_address:x}"
    ET.SubElement(ET.SubElement(root, "DATA"), "DEFINED_DATA", ADDRESS=counter, DATATYPE="int")
    ET.SubElement(ET.SubElement(root, "SYMBOL_TABLE"), "SYMBOL", NAME="counter", ADDRESS=counter)
    markup = ET.SubElement(root, "MARKUP")
    entry = firmware.layout["functions"]["_start"]["start_address"]
    transform = firmware.layout["functions"]["transform"]["start_address"]
    thunk = firmware.layout["functions"]["transform_thunk"]["start_address"]
    dispatched = firmware.layout["functions"]["dispatched"]["start_address"]
    ET.SubElement(markup, "MEMORY_REFERENCE", ADDRESS=f"ram:{entry:x}", TO_ADDRESS=f"ram:{thunk:x}")
    ET.SubElement(markup, "MEMORY_REFERENCE", ADDRESS=f"ram:{thunk:x}", TO_ADDRESS=f"ram:{transform:x}")
    # The dispatch pointer follows the four-byte counter in the assembly fixture.
    ET.SubElement(markup, "MEMORY_REFERENCE", ADDRESS=f"ram:{counter_address + 4:x}", TO_ADDRESS=f"ram:{dispatched:x}")
    ET.ElementTree(root).write(output)


def test_raw_input_reads_ghidra_functions_and_types_from_one_parse(firmware, tmp_path, monkeypatch):
    export = tmp_path / "firmware.xml"
    _write_ghidra_export(firmware, export)
    manifest = firmware.layout.copy()
    manifest.pop("functions")
    firmware.manifest.write_text(yaml.safe_dump(manifest))
    parse = ET.parse
    reads = []

    def record(source, *args, **kwargs):
        reads.append(Path(source))
        return parse(source, *args, **kwargs)

    monkeypatch.setattr(ET, "parse", record)
    raw = read_raw_input(firmware.manifest, export)
    transform = firmware.layout["functions"]["transform"]["start_address"]
    assert raw.exports.function_declarations["transform", transform] == "extern int transform(int);"
    assert reads == [export]


def test_recr_imports_strings_and_runtime_only_data(
    firmware: Firmware, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    with firmware.wrapper.open("rb") as stream:
        elf = ELFFile(stream)
        bss = elf.get_section_by_name(".bss")
        assert bss["sh_type"] == "SHT_NOBITS"
        runtime_start = bss["sh_addr"]
        symtab = elf.get_section_by_name(".symtab")
        message, = symtab.get_symbol_by_name("notify_format")
        counter, = symtab.get_symbol_by_name("runtime_counter")
        assert counter["st_value"] == runtime_start
        runtime_size = counter["st_size"]
        message_address = message["st_value"]
    runtime_end = runtime_start + runtime_size
    export = tmp_path / "firmware.xml"
    _write_ghidra_export(firmware, export)
    xml = ET.parse(export)
    for name, address, datatype in (
        ("notify_format", message_address, "string"),
        ("runtime_counter", runtime_start, "int"),
        ("past_runtime_region", runtime_end, "int"),
    ):
        ET.SubElement(xml.find("DATA"), "DEFINED_DATA", ADDRESS=f"ram:{address:x}", DATATYPE=datatype, SIZE="0x4")
        ET.SubElement(xml.find("SYMBOL_TABLE"), "SYMBOL", NAME=name, ADDRESS=f"ram:{address:x}")
    phantom = ET.SubElement(xml.find("FUNCTIONS"), "FUNCTION", NAME="runtime_function", ENTRY_POINT=f"{runtime_start:x}")
    ET.SubElement(phantom, "ADDRESS_RANGE", START=f"{runtime_start:x}", END=f"{runtime_end - 1:x}")
    xml.write(export)
    manifest = {key: value for key, value in firmware.layout.items() if key not in {"functions", "symbols"}}
    # Even an executable region cannot provide code or free space without backing bytes.
    manifest["regions"] = [
        *manifest["regions"], {"start_address": runtime_start, "length": runtime_size, "permissions": "rwx"},
    ]
    firmware.manifest.write_text(yaml.safe_dump(manifest), encoding="utf-8")
    raw = read_raw_input(firmware.manifest, export, warn=lambda message, option: None)
    assert raw.exports.address("runtime_counter") == runtime_start
    assert raw.exports.declarations["runtime_counter"] == "extern int runtime_counter;"
    assert "past_runtime_region" not in raw.exports.addresses
    assert (runtime_start, runtime_size) not in raw.binary.mapped_ranges()
    assert not raw.binary.permissions_for([(runtime_start, runtime_end)])
    original = firmware.binary.read_bytes()
    with pytest.raises(ValueError, match="not mapped"):
        raw.binary.write(runtime_start, b"\xff" * runtime_size)
    assert raw.binary.image_bytes() == original

    hook = tmp_path / "hook.re.c"
    hook.write_text('''int @transform(int value) {
        return transform(value) + runtime_counter + (notify_format[0] == 'Z' ? 40 : 0);
    }
    ''', encoding="utf-8")
    output, receipt = tmp_path / "output", tmp_path / "receipt.yaml"
    assert main([
        str(firmware.manifest), str(export), str(hook), "--cc", shlex.join(firmware.compiler),
        "-o", str(output), "-r", str(receipt), "-Wfunction-outside-executable-range",
    ]) == 0
    warning = capsys.readouterr().err
    assert "recr: warning: skipping raw function 'runtime_function'" in warning
    assert "[-Wfunction-outside-executable-range]" in warning
    assert firmware.run(output, tmp_path / "hooked") == 65
    assert firmware.binary.read_bytes() == original
    assert len(output.read_bytes()) == len(original)
    ranges = yaml.safe_load(receipt.read_text(encoding="utf-8"))
    for item in ranges["freed"] + ranges["modified"]:
        start = item["address"]
        assert start >= runtime_end or start + item["length"] <= runtime_start


@pytest.mark.parametrize(("flags", "level", "typed"), [
    pytest.param([], None, True, id="default"),
    pytest.param(["-Wignoring-thunk-function"], "warning", True, id="enabled"),
    pytest.param(["-Wignoring-thunk-function"], "warning", False, id="untyped"),
    pytest.param(["-Wall", "-Werror"], "error", True, id="fatal"),
    pytest.param(["-Wall", "-Werror", "-Wno-ignoring-thunk-function"], None, True, id="suppressed"),
])
def test_recr_hooks_the_longer_duplicate(
    firmware: Firmware, tmp_path: Path, capsys: pytest.CaptureFixture[str], flags: list[str], level: str | None,
    typed: bool,
) -> None:
    export = tmp_path / "firmware.xml"
    qualified = "main_app::transform"
    _write_ghidra_export(firmware, export, transform_name=qualified)
    xml = ET.parse(export)
    datatypes = ET.Element("DATATYPES")
    xml.getroot().insert(1, datatypes)
    shared_definition = ET.SubElement(datatypes, "FUNCTION_DEF", NAME=qualified)
    ET.SubElement(shared_definition, "RETURN_TYPE", DATATYPE="void")
    short_node = xml.find("./FUNCTIONS/FUNCTION[@NAME='transform_thunk']")
    short_node.set("NAME", qualified)
    ET.SubElement(short_node, "RETURN_TYPE", DATATYPE="void")
    ET.SubElement(short_node, "TYPEINFO_CMT").text = f"void {qualified}(void)"
    if not typed:
        implementation = xml.find(f"./FUNCTIONS/FUNCTION[@NAME='{qualified}']")
        implementation.remove(implementation.find("RETURN_TYPE"))
        implementation.remove(implementation.find("TYPEINFO_CMT"))
    xml.write(export)
    manifest = {key: value for key, value in firmware.layout.items() if key not in {"functions", "symbols"}}
    firmware.manifest.write_text(yaml.safe_dump(manifest), encoding="utf-8")
    longer = firmware.layout["functions"]["transform"]
    shorter = firmware.layout["functions"]["transform_thunk"]
    assert shorter["length"] < 8 <= longer["length"]
    output, receipt = tmp_path / "output", tmp_path / "receipt.yaml"
    output.write_bytes(b"previous output")
    receipt.write_bytes(b"previous receipt")

    result = main([
        str(firmware.manifest), str(export), str(HOOK), "--cc", shlex.join(firmware.compiler),
        "-o", str(output), "-r", str(receipt), *flags,
    ])
    stderr = capsys.readouterr().err
    if level is not None:
        assert f"recr: {level}: ignoring presumed thunk {qualified!r} at {shorter['start_address']:#x}" in stderr
        assert f"Choosing {qualified!r} at {longer['start_address']:#x}" in stderr
        option = "-Werror=ignoring-thunk-function" if level == "error" else "-Wignoring-thunk-function"
        assert f"[{option}]" in stderr
    else:
        assert "[-Wignoring-thunk-function]" not in stderr
    if not typed:
        assert f"Ghidra XML export has no usable prototype for {qualified!r} at {longer['start_address']:#x}" in stderr
        assert "Commit Params/Return" in stderr and "[-Wmissing-prototype]" in stderr
    if level == "error":
        assert result == 1
        assert output.read_bytes() == b"previous output"
        assert receipt.read_bytes() == b"previous receipt"
        return

    assert result == 0
    assert firmware.run(output, tmp_path / "hooked") == 24
    text = firmware.layout["regions"][-1]
    offset = text["file_offset"] + shorter["start_address"] - text["start_address"]
    end = offset + shorter["length"]
    assert output.read_bytes()[offset:end] == firmware.binary.read_bytes()[offset:end]
    modified = yaml.safe_load(receipt.read_text(encoding="utf-8"))["modified"]
    assert any(region["address"] == longer["start_address"] for region in modified)


@pytest.mark.parametrize(("declaration", "diagnostic"), [
    pytest.param(None, "raw manifest has no declaration for hook 'transform'", id="missing"),
    pytest.param("extern int transform();", "function declaration isn't a prototype", id="no-prototype"),
])
def test_recr_requires_a_manifest_hook_prototype(
    firmware: Firmware, tmp_path: Path, capsys: pytest.CaptureFixture[str],
    declaration: str | None, diagnostic: str,
) -> None:
    transform = firmware.layout["functions"]["transform"]
    if declaration is None:
        del transform["declaration"]
    else:
        transform["declaration"] = declaration
    firmware.manifest.write_text(yaml.safe_dump(firmware.layout), encoding="utf-8")
    output, receipt = tmp_path / "output", tmp_path / "receipt"
    output.write_bytes(b"previous output")
    receipt.write_bytes(b"previous receipt")

    assert main([
        str(firmware.manifest), str(HOOK), "--cc", shlex.join(firmware.compiler),
        "-o", str(output), "-r", str(receipt),
    ]) == 1

    assert diagnostic in capsys.readouterr().err
    assert output.read_bytes() == b"previous output"
    assert receipt.read_bytes() == b"previous receipt"


@pytest.mark.parametrize("codezipless", [False, True], ids=["compaction", "codezipless"])
def test_recr_requires_force_for_a_hook_whose_extent_falls_through(
    firmware: Firmware, tmp_path: Path, capsys: pytest.CaptureFixture[str], codezipless: bool,
) -> None:
    functions = firmware.layout["functions"]
    transform = functions["transform"]
    return_size = 2 if firmware.isa == "riscv64" else 1
    transform["length"] -= return_size
    end = transform["start_address"] + transform["length"]
    functions["transform_return"] = dict(start_address=end, length=return_size)
    if codezipless:
        spare = functions["spare"]
        firmware.layout["freed"] = [dict(address=spare["start_address"], length=spare["length"], permissions="rwx")]
    firmware.manifest.write_text(yaml.safe_dump(firmware.layout))
    source, output, receipt = (tmp_path / name for name in ("hook.re.c", "output", "receipt"))
    source.write_text(HOOK.read_text())
    output.write_bytes(b"previous output")
    receipt.write_bytes(b"previous receipt")

    args = [
        str(firmware.manifest), str(source), "--cc", shlex.join(firmware.compiler),
        "-o", str(output), "-r", str(receipt), *(["--codezipless"] if codezipless else []),
    ]
    assert main([*args, "-Wno-invalid-function-extent"]) == 1

    diagnostic = capsys.readouterr().err
    assert "recr: error: cannot uplift function transform" in diagnostic
    assert f"falls through to {end:#x} outside the declared extent" in diagnostic
    assert "Use @@transform to override this check" in diagnostic
    assert output.read_bytes() == b"previous output"
    assert receipt.read_bytes() == b"previous receipt"

    source.write_text(HOOK.read_text().replace("@transform", "@@transform"))
    assert main([*args, "-Werror=invalid-function-extent"]) == 0
    assert firmware.run(output, tmp_path / "hooked") == 24

    if codezipless:
        previous = output.read_bytes(), receipt.read_bytes()
        firmware.layout["freed"].append(dict(address=end, length=return_size, permissions="rx"))
        firmware.manifest.write_text(yaml.safe_dump(firmware.layout))
        assert main(args) == 1
        assert "overlaps protected function 'transform_return'" in capsys.readouterr().err
        assert (output.read_bytes(), receipt.read_bytes()) == previous


@pytest.mark.parametrize("malformed", [False, True], ids=["inside-entry-window", "malformed-address"])
def test_recr_rejects_unsafe_ghidra_reference(
    firmware: Firmware, tmp_path: Path, capsys: pytest.CaptureFixture[str], malformed: bool,
) -> None:
    export = tmp_path / "firmware.xml"
    _write_ghidra_export(firmware, export)
    xml = ET.parse(export)
    entry = firmware.layout["functions"]["_start"]["start_address"]
    transform = firmware.layout["functions"]["transform"]["start_address"]
    destination = "ram:not-hex" if malformed else f"ram:{transform + 2:x}"
    ET.SubElement(xml.getroot().find("MARKUP"), "MEMORY_REFERENCE", ADDRESS=f"ram:{entry:x}", TO_ADDRESS=destination)
    xml.write(export)
    manifest = {key: value for key, value in firmware.layout.items() if key not in {"functions", "symbols"}}
    firmware.manifest.write_text(yaml.safe_dump(manifest), encoding="utf-8")
    output, receipt = tmp_path / "output", tmp_path / "receipt.yaml"
    output.write_bytes(b"previous output")
    receipt.write_bytes(b"previous receipt")

    assert main([
        str(firmware.manifest), str(export), str(HOOK), "--cc", shlex.join(firmware.compiler),
        "-o", str(output), "-r", str(receipt),
    ]) == 1
    diagnostic = capsys.readouterr().err
    if malformed:
        assert f"invalid TO_ADDRESS {destination!r} for the MEMORY_REFERENCE at 'ram:{entry:x}'" in diagnostic
        assert str(export) in diagnostic
    else:
        assert "hook 'transform' has a reference into its entry window" in diagnostic
        assert f"at {transform + 2:#x}" in diagnostic
        source = tmp_path / "forced.re.c"
        source.write_text(HOOK.read_text().replace("@transform", "@@transform"))
        assert main([
            str(firmware.manifest), str(export), str(source), "--cc", shlex.join(firmware.compiler),
            "-o", str(output), "-r", str(receipt),
        ]) == 1
        assert capsys.readouterr().err == diagnostic
    assert output.read_bytes() == b"previous output"
    assert receipt.read_bytes() == b"previous receipt"


@pytest.mark.parametrize(("regions", "reason"), [
    ([], "nonempty list"),
    ([{"start_address": 0x1000, "file_offset": 1, "length": 8}], "past the end of the file"),
    ([{"start_address": 0x1000, "file_offset": 0, "length": True}], "region 1 length"),
    ([{"start_address": 0x1000, "file_offset": 0, "length": 4},
      {"start_address": 0x1002, "file_offset": 4, "length": 4}], "overlap in virtual address space"),
    ([{"start_address": 0x1000, "file_offset": 0, "length": 4},
      {"start_address": 0x1003, "length": 4, "permissions": "rw"}], "overlap in virtual address space"),
    ([{"start_address": 0x1000, "file_offset": 0, "length": 4},
      {"start_address": 0x3000, "file_offset": 2, "length": 4}], "overlap in the file"),
])
def test_recr_rejects_invalid_raw_mappings(tmp_path: Path, capsys, regions: list[dict], reason: str) -> None:
    binary, manifest, output, receipt = (tmp_path / name for name in ("image.bin", "image.yml", "output", "receipt"))
    binary.write_bytes(b"12345678")
    document = {"binary": binary.name, "isa": "x86_64", "regions": regions}
    manifest.write_text(yaml.safe_dump(document), encoding="utf-8")
    output.write_bytes(b"previous output")
    receipt.write_bytes(b"previous receipt")
    assert main([str(manifest), str(HOOK), "-o", str(output), "-r", str(receipt)]) == 1
    diagnostic = capsys.readouterr().err
    assert reason in diagnostic
    assert str(manifest) in diagnostic
    assert output.read_bytes() == b"previous output"
    assert receipt.read_bytes() == b"previous receipt"


@pytest.mark.parametrize(("metadata", "reason"), [
    ({"functions": {"transform": {"start_address": 0x1000, "length": 2, "file_offset": 1}}},
     "file_offset disagrees"),
    ({"functions": {"first": {"start_address": 0x1000, "length": 4},
                    "second": {"start_address": 0x1002, "length": 4}}},
     "overlaps another function"),
    ({"entry_points": [0x3000]}, "outside mapped executable memory"),
    ({"isa": "riscv32", "riscv": {"march": "rv32i", "abi": "lp64"}}, "riscv.abi"),
    ({"isa": "riscv32", "riscv": {"march": "rv32i", "abi": "ilp32"},
      "functions": {"misaligned": {"start_address": 0x1000, "length": 5}}}, "misaligned for the target ISA"),
])
def test_recr_rejects_invalid_raw_metadata(tmp_path: Path, capsys, metadata: dict, reason: str) -> None:
    binary, manifest = tmp_path / "image.bin", tmp_path / "image.yaml"
    binary.write_bytes(b"12345678")
    document = {
        "binary": binary.name, "isa": "x86_64",
        "regions": [{"start_address": 0x1000, "file_offset": 0, "length": 8}],
        **metadata,
    }
    manifest.write_text(yaml.safe_dump(document), encoding="utf-8")
    assert main([str(manifest), str(HOOK)]) == 1
    assert reason in capsys.readouterr().err
    assert not binary.with_suffix(".bin.recr").exists()


@pytest.mark.parametrize(("metadata", "suppression", "diagnostic"), [
    ({"functions": {"outside": {"start_address": 0x1002, "length": 8}}},
     "-Wno-skip-short-functions", "error: skipping raw function 'outside'"),
    ({"isa": "riscv32", "riscv": {"march": "rv32i", "abi": "ilp32"},
      "functions": {"short": {"start_address": 0x1002, "length": 3}}},
     "-Wno-function-outside-executable-range",
     "error: skipping raw function 'short' at 0x1002: length 3 is below the target alignment of 4 bytes"),
], ids=["outside-executable-range", "short-function"])
def test_recr_treats_raw_function_warning_as_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], metadata: dict, suppression: str, diagnostic: str,
) -> None:
    binary, manifest, output, receipt = (tmp_path / name for name in ("image.bin", "image.yaml", "output", "receipt"))
    binary.write_bytes(b"12345678")
    manifest.write_text(yaml.safe_dump({
        "binary": binary.name, "isa": "x86_64",
        "regions": [{"start_address": 0x1000, "file_offset": 0, "length": 8}],
        **metadata,
    }), encoding="utf-8")
    output.write_bytes(b"previous output")
    assert main([str(manifest), str(HOOK), "-Wall", "-Werror", suppression, "-o", str(output), "-r", str(receipt)]) == 1
    assert diagnostic in capsys.readouterr().err
    assert output.read_bytes() == b"previous output"
    assert not receipt.exists()


def test_raw_input_retains_function_at_alignment(tmp_path: Path) -> None:
    binary, manifest = tmp_path / "image.bin", tmp_path / "image.yaml"
    binary.write_bytes(bytes.fromhex("67800000"))
    manifest.write_text(yaml.safe_dump({
        "binary": binary.name, "isa": "riscv32", "riscv": {"march": "rv32i", "abi": "ilp32"},
        "regions": [{"start_address": 0x1000, "file_offset": 0, "length": 4}],
        "functions": {"exact": {"start_address": 0x1000, "length": 4}},
    }), encoding="utf-8")
    function, = read_raw_input(manifest).parsed.functions
    assert (function.name, function.length, function.file_offset) == ("exact", 4, 0)


def test_recr_treats_ghidra_warning_as_error(
    firmware: Firmware, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    export = tmp_path / "firmware.xml"
    _write_ghidra_export(firmware, export)
    xml = ET.parse(export)
    ET.SubElement(xml.getroot().find("FUNCTIONS"), "FUNCTION", NAME="missing_range", ENTRY_POINT="500000")
    xml.write(export)
    manifest = {key: value for key, value in firmware.layout.items() if key not in {"functions", "symbols"}}
    firmware.manifest.write_text(yaml.safe_dump(manifest), encoding="utf-8")
    output, receipt = tmp_path / "output", tmp_path / "receipt.yaml"
    args = [
        str(firmware.manifest), str(export), str(HOOK), "--cc", shlex.join(firmware.compiler),
        "-o", str(output), "-r", str(receipt), "-Werror",
    ]
    assert main(args) == 0
    assert "missing_range" not in capsys.readouterr().err
    previous_output, previous_receipt = output.read_bytes(), receipt.read_bytes()

    assert main([*args, "-Wghidra-invalid-address-range"]) == 1
    error = capsys.readouterr().err
    assert "recr: error: skipping function missing_range: no ADDRESS_RANGE" in error
    assert "[-Werror=ghidra-invalid-address-range]" in error
    assert output.read_bytes() == previous_output
    assert receipt.read_bytes() == previous_receipt

    assert main([*args, "-Wghidra-invalid-address-range", "-Wno-ghidra-invalid-address-range"]) == 0
    assert "missing_range" not in capsys.readouterr().err


def _x86_hook_site(tmp_path: Path) -> tuple[Path, Path, Path, list[str]]:
    image, manifest, source = (tmp_path / name for name in ("image.bin", "raw.yaml", "hook.re.c"))
    output, receipt = tmp_path / "output", tmp_path / "receipt"
    base = 0x400000
    manifest.write_text(yaml.safe_dump({
        "binary": image.name, "isa": "x86_64",
        "regions": [dict(start_address=base, file_offset=0, length=544, permissions="rx")],
        "functions": {"value": dict(start_address=base, length=6, declaration="long value(void);")},
        "freed": [dict(address=base + 32, length=512, permissions="rx")],
    }))
    source.write_text("long @value(void) { return value() + 1; }")
    args = [str(manifest), str(source), "--codezipless", "-o", str(output), "-r", str(receipt)]
    return image, output, receipt, args


@pytest.mark.parametrize("raw", ["0f05", "0f0b", "cd80"])
def test_x86_trampoline_observable_pc(tmp_path: Path, capsys: pytest.CaptureFixture[str], raw: str) -> None:
    """SDM SYSCALL, UD2 and INT. RCX or the saved trap frame exposes RIP."""
    image, output, receipt, args = _x86_hook_site(tmp_path)
    # A matching byte pattern in MOV's immediate cannot observe RIP.
    image.write_bytes(bytes.fromhex(f"b8 {raw} 0000 c3").ljust(544, b"\x00"))
    assert main(args) == 0
    previous = output.read_bytes(), receipt.read_bytes()
    capsys.readouterr()
    image.write_bytes(bytes.fromhex(f"{raw} 909090 c3").ljust(544, b"\x00"))
    assert main(args) == 1
    assert "cannot move" in capsys.readouterr().err
    assert (output.read_bytes(), receipt.read_bytes()) == previous


def test_x87_trampoline_observed_by_xsave(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """SDM vol. 1 §§8.1.8 and 13.5.1, instruction pointer in XSAVE component 0."""
    image, output, receipt, args = _x86_hook_site(tmp_path)
    # FLD1 records its PC. FNSTSW is a control instruction and can move.
    fld = bytes.fromhex("d9e8 909090 c3")
    observer = bytes.fromhex("b801000000 31d2 480fae27 c3")
    image.write_bytes(fld.ljust(544, b"\x00"))
    assert main(args) == 0
    image.write_bytes((bytes.fromhex("dfe0 909090 c3") + observer).ljust(544, b"\x00"))
    assert main(args) == 0
    previous = output.read_bytes(), receipt.read_bytes()
    capsys.readouterr()
    image.write_bytes((fld + observer).ljust(544, b"\x00"))
    assert main(args) == 1
    assert "FPU state save can observe" in capsys.readouterr().err
    assert (output.read_bytes(), receipt.read_bytes()) == previous


def test_eip_relative_lea_trampoline(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    image, manifest, source = (tmp_path / name for name in ("image.bin", "raw.yaml", "hook.re.c"))
    output, receipt = tmp_path / "output", tmp_path / "receipt"
    base = 0x400000
    manifest.write_text(yaml.safe_dump({
        "binary": image.name, "isa": "x86_64",
        "regions": [dict(start_address=base, file_offset=0, length=521, permissions="rx")],
        "functions": {"value": dict(start_address=base, length=9, declaration="long value(void);")},
        "freed": [dict(address=base + 9, length=512, permissions="rx")],
    }))
    source.write_text("long @value(void) { return value() + 1; }")
    args = [str(manifest), str(source), "--codezipless", "-o", str(output), "-r", str(receipt)]
    # The same ModRM uses RIP with a segment prefix and EIP with addr32.
    body = bytes.fromhex("488d0555000000 c3") + bytes(512)
    image.write_bytes(b"\x64" + body)
    assert main(args) == 0
    image.write_bytes(b"\x67" + body)
    assert main(args) == 0
    patched = output.read_bytes()
    at = patched.index(bytes.fromhex("67488d05"), 9)
    assert (base + at + 8 + int.from_bytes(patched[at + 4:at + 8], "little")) % 2**32 == base + 8 + 0x55
    previous = output.read_bytes(), receipt.read_bytes()
    capsys.readouterr()
    # A RIP-relative operand already at -2**31 cannot move forward.
    image.write_bytes(bytes.fromhex("64488d0500000080 c3") + bytes(512))
    assert main(args) == 1
    assert "cannot relocate entry instruction" in capsys.readouterr().err
    assert (output.read_bytes(), receipt.read_bytes()) == previous


@pytest.mark.parametrize("link", ["-pie", "-no-pie"])
def test_raw_elf_pie_relocations(tmp_path: Path, capsys: pytest.CaptureFixture[str], link: str) -> None:
    image = tmp_path / "program"
    subprocess.run([
        "gcc", "-nostdlib", link, "-x", "assembler", "-", "-o", image,
    ], input=".text\n.globl _start\n_start: .fill 7,1,0x90\nret\n.space 512\n", text=True, check=True)
    with image.open("rb") as stream:
        elf = ELFFile(stream)
        assert elf.header.e_type == ("ET_DYN" if link == "-pie" else "ET_EXEC")
        text = elf.get_section_by_name(".text")
        base = text["sh_addr"]
        region = dict(start_address=base, file_offset=text["sh_offset"], length=text["sh_size"])
    manifest, source = tmp_path / "raw.yaml", tmp_path / "hook.re.c"
    manifest.write_text(yaml.safe_dump({
        "binary": image.name, "isa": "x86_64", "regions": [region],
        "functions": {"message": dict(start_address=base, length=8, declaration="const char *message(void);")},
        "freed": [dict(address=base + 8, length=512, permissions="rx")],
    }))
    source.write_text('const char *@message(void) { return "hello"; }')
    output, receipt = tmp_path / "output", tmp_path / "receipt"
    args = [str(manifest), str(source), "--codezipless", "-o", str(output), "-r", str(receipt)]
    assert main(args) == 0
    diagnostic = capsys.readouterr().err
    if link == "-no-pie":
        assert "raw-pie" not in diagnostic
        return
    assert "[-Wraw-pie]" in diagnostic
    assert "load-time relocation" in diagnostic and "-fPIE" in diagnostic
    output.write_bytes(b"old image")
    receipt.write_bytes(b"old receipt")
    assert main([*args, "-Werror=raw-pie"]) == 1
    assert "[-Werror=raw-pie]" in capsys.readouterr().err
    assert output.read_bytes() == b"old image"
    assert receipt.read_bytes() == b"old receipt"
    assert main([*args, "-Wno-raw-pie"]) == 0
    assert "raw-pie" not in capsys.readouterr().err
    assert main([*args, "-Werror", "--", "-fPIE"]) == 0
    assert "raw-pie" not in capsys.readouterr().err
    assert main([*args, "--", "-fPIE", "-fno-pie"]) == 0
    assert "[-Wraw-pie]" in capsys.readouterr().err
    # A pointer initializer still needs a load-time fixup even with -fPIE.
    source.write_text('static const char *volatile text = "hello"; const char *@message(void) { return text; }')
    assert main([*args, "-Werror=raw-pie", "--", "-fPIE"]) == 1
    assert "[-Werror=raw-pie]" in capsys.readouterr().err
    source.write_text("const char *@message(void) { return 0; }")
    assert main([*args, "-Werror"]) == 0
    assert "raw-pie" not in capsys.readouterr().err


def test_signed_immediate_replacement_boundary(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    image, manifest, source, output, receipt = (
        tmp_path / name for name in ("image.bin", "image.yaml", "hook.re.c", "out", "receipt")
    )
    base = 0xFFFFFFFF81000000
    body = b"\x90" * 63 + b"\xc3"
    manifest.write_text(yaml.safe_dump({
        "binary": image.name, "isa": "x86_64",
        "regions": [dict(start_address=base, file_offset=0, length=68, permissions="rx")],
        "functions": {"original": dict(start_address=base, length=64, declaration="int original(void);")},
    }))
    source.write_text("int @original(void) { return 17; }")
    args = [str(manifest), str(source), "-o", str(output), "-r", str(receipt), "-Werror=replacement-reference"]
    image.write_bytes(body + bytes.fromhex("40000081"))
    assert main(args) == 0
    previous = output.read_bytes(), receipt.read_bytes()
    capsys.readouterr()
    image.write_bytes(body + bytes.fromhex("3f000081"))
    assert main(args) == 1
    error = capsys.readouterr().err
    assert "[-Werror=replacement-reference]" in error
    assert "pointer (0xffffffff81000040 -> 0xffffffff8100003f)" in error
    assert (output.read_bytes(), receipt.read_bytes()) == previous


@pytest.mark.parametrize("keep", ["none", "import", "symbol", "pointer", "branch", "address", "unaligned", "entry"])
def test_replacement_can_use_its_own_body(tmp_path: Path, capsys: pytest.CaptureFixture[str], keep: str) -> None:
    image, manifest, source = (tmp_path / name for name in ("image.bin", "image.yaml", "hook.re.c"))
    output, receipt = tmp_path / "output", tmp_path / "receipt"
    base = 0x400000
    # ENDBR64 and a ten-byte movabs. Only five bytes of the mov are needed for the jump.
    body = bytes.fromhex("f30f1efa 48b8 0100000000000000") + b"\x90" * 49 + b"\xc3"
    pointer = base + 14 if keep == "pointer" else base
    extra = pointer.to_bytes(8, "little")
    functions = {"original": dict(start_address=base, length=len(body), declaration="int original(void);")}
    if keep == "address":
        extra = b"\x48\x8d\x05" + (14 - len(body) - 7).to_bytes(4, "little", signed=True) + b"\xc3"
        functions["caller"] = dict(start_address=base + len(body), length=len(extra))
    if keep in ("branch", "unaligned", "entry"):
        # 0xeb is either a real JMP or part of MOV EAX,imm32. Both scan as a jump into the body.
        prefix = b"\xb8" if keep == "unaligned" else b""
        target = 0 if keep == "entry" else 14
        extra = prefix + bytes([0xeb, (target - len(body) - len(prefix) - 2) & 255])
        if prefix:
            extra += b"\x00\x00\xc3"
        functions["caller"] = dict(start_address=base + len(body), length=len(extra))
    image.write_bytes(body + extra)
    manifest.write_text(yaml.safe_dump({
        "binary": image.name, "isa": "x86_64",
        "regions": [dict(start_address=base, file_offset=0, length=image.stat().st_size, permissions="rx")],
        "functions": functions, "entry_points": [base + len(body)] if "caller" in functions else [],
        "symbols": {"other": dict(address=base + 14)} if keep == "symbol" else {},
    }))
    expr = "original() + 1" if keep == "import" else "17"
    source.write_text(f"int @original(void) {{ return {expr}; }}")
    output.write_bytes(b"old image")
    receipt.write_bytes(b"old receipt")
    args = [str(manifest), str(source), "-o", str(output), "-r", str(receipt), "-fcf-protection=none"]
    uncertain = keep in ("pointer", "unaligned")
    if uncertain:
        assert main([*args, "-Werror=replacement-reference"]) == 1
        assert "[-Werror=replacement-reference]" in capsys.readouterr().err
        assert (output.read_bytes(), receipt.read_bytes()) == (b"old image", b"old receipt")
    result = main(args)
    diagnostic = capsys.readouterr().err
    if keep in ("import", "symbol", "branch", "address"):
        assert result == 1
        assert ("no possible trampoline" if keep == "import" else "reference into replacement body") in diagnostic
        if keep != "import":
            assert "0x40000e" in diagnostic
        assert output.read_bytes() == b"old image"
        assert receipt.read_bytes() == b"old receipt"
        return
    assert result == 0
    assert ("[-Wreplacement-reference]" in diagnostic) == uncertain
    if uncertain:
        assert "0x40000e" in diagnostic
        assert main([*args, "-Wno-replacement-reference", "-Werror"]) == 0
        assert "replacement-reference" not in capsys.readouterr().err
    patched = output.read_bytes()
    assert patched[:5] == body[:4] + b"\xe9"
    assert patched[9:15] == bytes.fromhex("b811000000c3")
    assert patched[15:64] == b"\xff" * 49
    assert patched[64:] == image.read_bytes()[64:]
    assert yaml.safe_load(receipt.read_text())["freed"] == [
        dict(address=base + 15, length=49, permissions="rx"),
    ]


@pytest.mark.parametrize("firmware", ["x86_64"], indirect=True)
def test_replacement_supplies_space_for_another_hooks_original(firmware: Firmware, tmp_path: Path) -> None:
    spare = firmware.layout["functions"]["spare"]
    spare["declaration"] = "int spare(int);"
    firmware.manifest.write_text(yaml.safe_dump(firmware.layout))
    source, output, patch = (tmp_path / name for name in ("mixed.re.c", "output", "patch"))
    source.write_text(
        "int @spare(int value) { return transform(value); }\n"
        "int @transform(int value) { return transform(value) + 1; }\n"
    )
    args = [str(firmware.manifest), str(source), "-o", str(output)]
    assert main(args) == 0
    assert firmware.run(output, tmp_path / "full") == 15
    assert main([*args, "-p", str(patch)]) == 0
    assert _apply_patchstream(read_raw_input(firmware.manifest).binary, patch.read_bytes(), "Q") == output.read_bytes()
    assert firmware.run(output, tmp_path / "minimal") == 15
