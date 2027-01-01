"""Check MIPS Vulkan flows against Volume II and compare rewrites and fallback with scalar scans."""

from __future__ import annotations

import shlex
from unittest.mock import patch

import pytest

import gpu
import recr
from binary.raw import RawBinary, Region
from ir import Address, AddressKind, Function, InstructionType
from isa import create_isa
from isa.isa import DecodedFlow, ISA
from optimizers import outliner
from test.gpu.flow_cases import mips_words, transfer_references, word_range
from test.gpu.test_gpu_decode import _ImageBinary, _compare_builds
from test.isa.mips_cases import MANUAL, available, cases, fp_cases
from test.isa.test_mips_manual import _expected_flow
from test.isa.test_mips_slots import EXCEPTIONS, TRANSFERS, exception_flow
from test.mips_toolchain import TARGETS, assemble, compiler, run
from test.test_recr_mips import firmware
from test.test_unwind import _unwind_firmware
from uplifter import Uplifter


@pytest.fixture
def vulkan(gpu_backend: str) -> None:
    if gpu_backend != "vulkan":
        pytest.skip("MIPS device scans require Vulkan")


@pytest.mark.parametrize("mode", ["raw", "elf", "unwind"])
def test_mips_vulkan_build(vulkan, firmware, mode, tmp_path, monkeypatch) -> None:
    name, elf, xml, manifest, _, _ = firmware
    if mode == "unwind":
        _, elf, xml, _, _, _ = _unwind_firmware(tmp_path, name)
    hook = tmp_path / "test.re.c"
    hook.write_text("int @transform(int value) { return transform(value) + 7; }")
    args = [str(elf), str(xml)] if mode != "raw" else [str(manifest)]
    args.extend([str(hook), "--cc", shlex.join(compiler(name))])
    output = _compare_builds(args, "vulkan", tmp_path, monkeypatch)
    if mode != "raw":
        assert run(name, output) == 26


@pytest.mark.parametrize("name,release,fr", [
    (name, release, fr) for name in TARGETS for release, fr in ((1, None), (2, None), (2, 0), (2, 1))
    if fr is None or "32" in name
])
def test_mips_vulkan_manual(vulkan, name: str, release: int, fr: int | None) -> None:
    isa = create_isa(name, march=f"{name[:6]}r{release}", fr=fr)
    base = 0x400000
    bits = 64 if "64" in name else 32
    order = "little" if name.endswith("le") else "big"
    data = bytearray()
    words = []
    for i, row in enumerate(MANUAL):
        pc = base + i * 8
        data.extend(row.word.to_bytes(4, order) + bytes(4))
        words.append(_expected_flow(row, pc) if available(row, bits, release, fr) else None)
        # Vol II pp. 192 / 275. The zero slot is independently a NOP,
        # even when the preceding instruction is unsupported on O32.
        words.append(DecodedFlow(pc + 4, 4, InstructionType.NOP, (Address.absolute(pc + 8),)))
    # Vol II MFC0, DMFC0, MTC0, DMTC0. None of the rd/sel pairs
    # specify a control transfer. Only N64 has the doubleword opcodes.
    for opcode in (0x40020000, 0x40220000, 0x40820000, 0x40a20000):
        for rd in range(32):
            for sel in range(8):
                pc = base + len(data)
                data.extend((opcode | rd << 11 | sel).to_bytes(4, order))
                flow = DecodedFlow(pc, 4, InstructionType.ARITHMETIC, (Address.absolute(pc + 4),))
                words.append(None if bits == 32 and opcode in (0x40220000, 0x40a20000) else flow)
    for slot in EXCEPTIONS:
        for transfer in TRANSFERS:
            pc = base + len(data)
            data.extend(transfer.word.to_bytes(4, order))
            data.extend((slot.word | 0x03ffffc0).to_bytes(4, order))
            flow = exception_flow(transfer, pc) if available(transfer, bits, release, fr) else None
            words.extend((flow, _expected_flow(slot, pc + 4)))
        # BNEL zero,zero annuls the slot but an independent entry still sees it.
        pc = base + len(data)
        data.extend((0x54000003).to_bytes(4, order) + slot.word.to_bytes(4, order))
        targets = (Address.absolute(pc + 16), Address.absolute(pc + 8))
        words.append(DecodedFlow(pc, 8, InstructionType.BRANCH, targets))
        words.append(_expected_flow(slot, pc + 4))
    image = _ImageBinary(bytes(data), base)
    end = base + len(data)
    expected = word_range(words)
    assert list(ISA.decode_range(isa, image, base, end)) == expected
    transfers = [flow for flow in words
                 if flow and flow.type not in (InstructionType.ARITHMETIC, InstructionType.NOP)]
    with patch.object(gpu, "available", lambda: False):
        assert list(isa.decode_control_flow_range(image, base, end)) == transfers
    with gpu.require_backend("vulkan"):
        assert list(isa.decode_range(image, base, end)) == expected
    with gpu.require_backend("vulkan"):
        assert list(isa.decode_control_flow_range(image, base, end)) == transfers

    # Request BC2 destinations in isolation as well as the full target set.
    branches = [base + 8*i for i, row in enumerate(MANUAL) if row.mnemonic.startswith("bc2")]
    targets = {a.value for f in transfers for a in f.flows_to if a.kind is AddressKind.ABSOLUTE}
    references = transfer_references(transfers)
    assert all((pc, pc + 16) in references for pc in branches)
    for selected in (targets, {pc + 16 for pc in branches}):
        wanted = [hit for hit in references if hit[1] in selected]
        with patch.object(gpu, "available", lambda: False):
            assert list(isa.iter_control_flow_references(image, base, end, selected)) == wanted
        with gpu.require_backend("vulkan"):
            assert list(isa.iter_control_flow_references(image, base, end, selected)) == wanted


@pytest.mark.parametrize("name", TARGETS)
def test_mips_vulkan_flow_corpus(vulkan, name, tmp_path, monkeypatch) -> None:
    isa = create_isa(name)
    wide = "64" in name
    order = "little" if name.endswith("le") else "big"
    lines = [line for line, _, _ in (*cases(wide), *fp_cases(wide))]
    source = "\n".join(lines)
    source += "\nbc1tl $fcc7,.+16\nadd.d $f0,$f2,$f4\nbc1f .-8\nmov.s $f0,$f2"
    data = assemble(tmp_path, name, source)
    words = [0x10008000, 0, 0x14807fff, 0x24840001, 0x0c000040, 0, 0x03e00008,
             0, 0x0320f809, 0, 0x04110001, 0, 0x03e00008, 0x08000040, 0x74000001,
             0x0000000c, 0x18010000, 0, 0x08000040]
    base = 0x1ffffff00 if wide else 0xfffff00
    raw_pc = base + len(data)
    data += b"".join(w.to_bytes(4, order) for w in words) + b"!"
    image = _ImageBinary(data, base)
    start, end = base + 1, base + len(data)
    monkeypatch.setattr(isa, "_RANGE_CHUNK", 31)
    expected = word_range(mips_words(base, lines)) + [None]
    assert list(ISA.decode_range(isa, image, base, end)) == expected
    flows = [f for f in expected[1:] if f and f.type not in (InstructionType.ARITHMETIC, InstructionType.NOP)]
    references = transfer_references(flows)
    # Unlifted words can still reference code when the slot cannot be
    # decoded. Include J, JALX and the last J with its incomplete slot.
    for offset, index in ((52, 0x40), (56, 1), (72, 0x40)):
        pc = raw_pc + offset
        references.append((pc, ((pc + 4) & ~0x0fffffff) + 4 * index))
    targets = {a.value for f in flows for a in f.flows_to if a.kind is AddressKind.ABSOLUTE}
    targets.update(target for _, target in references)
    with patch.object(gpu, "available", lambda: False):
        assert list(isa.decode_control_flow_range(image, start, end)) == flows
    for first in (base, start):
        with gpu.require_backend("vulkan"):
            assert list(isa.decode_range(image, first, end)) == expected[first - base:]
    with gpu.require_backend("vulkan"):
        assert list(isa.decode_control_flow_range(image, start, end)) == flows
    for target in targets:
        wanted = [hit for hit in references if hit[1] == target]
        with patch.object(gpu, "available", lambda: False):
            assert list(isa.iter_control_flow_references(image, start, end, {target})) == wanted
        with gpu.require_backend("vulkan"):
            assert list(isa.iter_control_flow_references(image, start, end, {target})) == wanted


@pytest.mark.parametrize("name", TARGETS)
def test_mips_vulkan_mappings(vulkan, name, tmp_path, monkeypatch) -> None:
    isa = create_isa(name)
    monkeypatch.setattr(isa, "_RANGE_CHUNK", 5)
    base = 0x400000
    wide = 0xfedcba9800002000
    raw = wide.to_bytes(8, isa.byteorder)
    first = int.from_bytes(raw[:4], isa.byteorder)
    path = tmp_path / "split"
    path.write_bytes((0x08100008).to_bytes(4, isa.byteorder) + b"!" + raw + bytes(8))
    image = RawBinary(path, [
        Region(base, 0, 2, 5), Region(base + 2, 2, 5, 5), Region(base + 7, 7, 6, 5),
        Region(base + 16, 13, 8, 5),
    ])
    end = base + 24
    with gpu.require_backend("vulkan"):
        assert list(isa.iter_control_flow_references(image, base, base + 1, {base + 32})) == [(base, base + 32)]
    targets = {wide, first, 0}
    expected = sorted(ISA.iter_pointer_references(isa, image, base, end, targets))
    assert (base + 5, first) in expected and ((base + 5, wide) in expected) == (isa.bits == 64)
    with gpu.require_backend("vulkan"):
        assert list(isa.iter_pointer_references(image, base, end, targets)) == expected
    assert list(isa.decode_range(image, base, end)) == list(ISA.decode_range(isa, image, base, end))
    previous = isa.device(image)
    image.write(base + 5, b"\x01")
    with gpu.require_backend("vulkan"):
        assert list(isa.iter_pointer_references(image, base + 5, base + 6, targets)) == []
    assert isa.device(image) is not previous


@pytest.mark.parametrize("name", TARGETS)
def test_mips_vulkan_outline(vulkan, name, tmp_path, monkeypatch) -> None:
    body = "\n".join(f"addiu $2,$2,{i}" for i in range(1, 9))
    site = assemble(tmp_path, name, f"move $8,$ra\n{body}\nmove $ra,$8\njr $ra\nnop")
    image = _ImageBinary(site * 3, 0x400000)
    up = Uplifter(name, image)
    for i in range(3):
        offset = i * len(site)
        up.uplift_function(Function(str(i), offset, image.base + offset, len(site)))
    index = outliner._build_instruction_index(list(up.function_map.values()), up.isa)
    with patch.object(gpu, "available", lambda: False):
        expected = list(outliner._find_indexed_matches(index, up.isa))
    assert expected
    original = gpu.OutlineMatcher.intersections
    launches = []

    def record(self, anchors, call_length):
        launches.append(call_length)
        return original(self, anchors, call_length)

    monkeypatch.setattr(outliner, "_GPU_MIN_SIGNATURES", 1)
    monkeypatch.setattr(gpu.OutlineMatcher, "intersections", record)
    with gpu.use_backend("vulkan", required=True):
        assert list(outliner._find_indexed_matches(index, up.isa)) == expected
    assert launches and set(launches) == {8}


@pytest.mark.parametrize("firmware", ["mips64"], indirect=True)
def test_mips_vulkan_required_failure(vulkan, firmware, tmp_path, monkeypatch, capsys) -> None:
    name, elf, xml, _, _, _ = firmware
    source, output, receipt = (tmp_path / part for part in ("test.re.c", "out", "receipt.yaml"))
    source.write_text("int @transform(int value) { return value + 1; }")
    output.write_bytes(b"existing image")
    receipt.write_bytes(b"existing receipt")

    def fail(*args, **kwargs):
        raise gpu.BackendError("injected MIPS pointer failure")

    monkeypatch.setattr(gpu.Device, "scan_pointers", fail)
    assert recr.main([str(elf), str(xml), str(source), "--cc", shlex.join(compiler(name)), "--vulkan",
                      "-o", str(output), "-r", str(receipt)]) == 1
    assert "injected MIPS pointer failure" in capsys.readouterr().err
    assert output.read_bytes() == b"existing image"
    assert receipt.read_bytes() == b"existing receipt"


def test_mips_jalx_scan(vulkan):
    isa = create_isa("mips64le")
    pc = 0x1fffffffc
    image = _ImageBinary((0x74010001).to_bytes(4, "little") + bytes(4), pc)
    target = 0x200040004
    with patch.object(gpu, "available", lambda: False):
        assert list(isa.iter_control_flow_references(image, pc, pc+4, {target})) == [(pc, target)]
    with gpu.require_backend("vulkan"):
        assert list(isa.iter_control_flow_references(image, pc, pc+4, {target})) == [(pc, target)]


def test_scan_fallback(vulkan, monkeypatch):
    isa = create_isa("mips32")
    image = _ImageBinary(bytes.fromhex("1000000100000000") * 3)
    monkeypatch.setattr(isa, "_RANGE_CHUNK", 8)
    scan = gpu.Device.scan_mips_flow_candidates
    calls = []

    def fail_second(device, start, *args, **kwargs):
        calls.append(start)
        if start == 8:
            raise gpu.BackendError("scan failed")
        return scan(device, start, *args, **kwargs)

    monkeypatch.setattr(gpu.Device, "scan_mips_flow_candidates", fail_second)
    assert list(isa.iter_control_flow_references(image, 0, 24, {8, 16, 24})) == [(0, 8), (8, 16), (16, 24)]
    assert calls == [0, 8]
    with pytest.raises(gpu.BackendError, match="scan failed"), gpu.require_backend("vulkan"):
        list(isa.iter_control_flow_references(image, 0, 24, {8, 16, 24}))
