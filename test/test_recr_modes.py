"""Check dry-run placement and reusable C declarations."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess

import pytest
import yaml

import recr
from recompiler import inspection
from recompiler.compiler import HOOK_PREFIX, _split_flags, compile_rec, discover_hooks
from recompiler.exports import Exports
from recompiler.placement import Object, Relocation, Section, Symbol, validate_relocations
from recompiler.raw import read_raw_input
from recompiler.target import AARCH64, X86_64, Target


@pytest.fixture
def firmware(tmp_path: Path) -> Path:
    (tmp_path / "image.bin").write_bytes((b"\x90" * 63 + b"\xc3") * 2 + b"\xff" * 128)
    path = tmp_path / "image.yaml"
    path.write_text(yaml.safe_dump({
        "binary": "image.bin", "isa": "x86_64",
        "regions": [dict(start_address=0x400000, file_offset=0, length=256)],
        "functions": {
            "original": dict(start_address=0x400000, length=64, declaration="extern int original(int);"),
            "spare": dict(start_address=0x400040, length=64, declaration="extern int spare(int);"),
        },
        "symbols": {"counter": dict(address=0x40003f, declaration="extern const int counter;")},
        "freed": [dict(address=0x400080, length=128, permissions="rx")],
    }))
    return path


def test_multiple_raw_units(firmware: Path, tmp_path: Path, capsys) -> None:
    first, second, header, output = (tmp_path / name for name in ("a.re.c", "b.re.c", "api.h", "out"))
    first.write_text("int @original(int x) { return spare(x); }")
    second.write_text("int delta(void); int @spare(int x) { return x + delta(); }")
    helper, obj = tmp_path / "helper.c", tmp_path / "helper.o"
    helper.write_text("int delta(void) { return 5; }")
    subprocess.run(["gcc", "-c", helper, "-o", obj], check=True)
    args = [str(firmware), str(first), str(second)]
    assert recr.main(["--template", *args, "sp*", "-o", str(header)]) == 0
    assert "spare(" in header.read_text() and "original(" not in header.read_text()
    args.extend(["--codezipless", "--", str(obj)])
    assert recr.main(["--plan", *args]) == 0
    report = json.loads(capsys.readouterr().out)
    assert [h["name"] for h in report["hooks"]] == ["original", "spare"]
    assert list(report["trampolines"]) == ["spare"]
    assert recr.main(["-o", str(output), *args]) == 0
    assert output.read_bytes()[::64][:2] == b"\xe9\xe9"


@pytest.mark.parametrize("code, diagnostic", [
    ("int @original(int x) { return x; }", "multiple definitions"),
    ("int @@original(int);", "cannot mix @original and @@original"),
    ("int @spare(int); int @@spare(int);", "cannot mix @spare and @@spare"),
    ("long @original(int);", "conflicting types"),
    ("int @spare(int x) { return unknown; }", "unknown"),
    ("int @spare(int);", "must define a function body"),
])
def test_multiple_unit_errors(firmware: Path, tmp_path: Path, capsys, code: str, diagnostic: str) -> None:
    first, second, output, receipt = (tmp_path / name for name in ("a.re.c", "b.re.c", "out", "receipt"))
    first.write_text("int @original(int x) { return x; }")
    second.write_text(code)
    output.write_bytes(b"old binary")
    receipt.write_bytes(b"old receipt")
    args = [str(firmware), str(first), str(second), "--codezipless", "-o", str(output), "-r", str(receipt)]
    assert recr.main(args) == 1
    error = capsys.readouterr().err
    assert diagnostic in error and str(second) in error
    if diagnostic.startswith(("multiple", "cannot mix @original")):
        assert str(first) in error
    assert (output.read_bytes(), receipt.read_bytes()) == (b"old binary", b"old receipt")


@pytest.mark.parametrize("option", ["-o", "-r", "-p", "--yolopatchstream", "receipt-link"])
def test_multiple_unit_outputs(firmware: Path, tmp_path: Path, capsys, option: str) -> None:
    first, second = tmp_path / "a.re.c", tmp_path / "b.re.c"
    first.write_text("int @original(int x) { return x; }")
    second.write_text("int extra;")
    destination = second
    if option == "receipt-link":
        option, destination = "-r", tmp_path / "receipt"
        destination.hardlink_to(second)
    assert recr.main([str(firmware), str(first), str(second), "--codezipless", option, str(destination)]) == 1
    assert "separate path" in capsys.readouterr().err
    assert second.read_text() == "int extra;"


@pytest.mark.parametrize(("directive", "flags"), [(".error", []), (".warning", ["-Werror"])])
def test_assembly_helper_diagnostics(firmware: Path, tmp_path: Path, capsys, directive: str, flags: list[str]) -> None:
    hook, helper, output, receipt = (tmp_path / name for name in ("hook.re.c", "helper.re.s", "out", "receipt"))
    hook.write_text("int @original(int x) { return x; }")
    helper.write_text(f'{directive} "bad assembly helper"\n')
    output.write_bytes(b"old binary")
    receipt.write_bytes(b"old receipt")
    args = [str(firmware), str(hook), str(helper), "--codezipless", "-o", str(output), "-r", str(receipt)]
    assert recr.main([*args, *flags]) == 1
    error = capsys.readouterr().err
    assert f"failed to assemble {helper}" in error and "bad assembly helper" in error
    assert (output.read_bytes(), receipt.read_bytes()) == (b"old binary", b"old receipt")
    if directive == ".warning":
        assert recr.main(["--plan", *args]) == 0
        result = capsys.readouterr()
        assert json.loads(result.out)["success"] and "bad assembly helper" in result.err


def test_assembly_helper_in_metadata_modes(firmware: Path, tmp_path: Path, capsys) -> None:
    hook, helper, header = (tmp_path / name for name in ("hook.re.c", "helper.re.s", "api.h"))
    hook.write_text("int @original(int x) { return x; }")
    helper.write_text('.error "do not assemble when generating a header"\n')
    args = [str(firmware), str(helper), str(hook)]
    assert recr.main(["--template", *args, "original", "-o", str(header)]) == 0
    assert "original(int)" in header.read_text()
    assert recr.main(["--template", *args, "-o", str(helper)]) == 1
    assert "separate path" in capsys.readouterr().err
    assert recr.main(["--inspect", str(firmware), str(helper)]) == 1
    assert "Omit hook source" in capsys.readouterr().err


def test_multiple_unit_definition_change(firmware: Path, tmp_path: Path, capsys, monkeypatch) -> None:
    first, second, header = (tmp_path / name for name in ("a.re.c", "b.re.c", "body.h"))
    first.write_text("int @original(int);")
    second.write_text('#include "body.h"\n')
    header.write_text("int @original(int x) { return x; }")
    discover = recr.discover_unit

    def remove_body(path, *args):
        scan = discover(path, *args)
        if path == second:
            header.write_text("int @original(int);")
        return scan

    monkeypatch.setattr(recr, "discover_unit", remove_body)
    assert recr.main([str(firmware), str(first), str(second), "--codezipless"]) == 1
    assert f"hook declarations changed during preprocessing of {second}" in capsys.readouterr().err
    assert not (tmp_path / "image.bin.recr").exists()


def test_macro_hook_from_header(firmware: Path, tmp_path: Path, capsys) -> None:
    source, header = tmp_path / "hook.re.c", tmp_path / "hook.h"
    source.write_text('#include "hook.h"\nint @original(int x) { return x; }\n')
    header.write_text(
        "#warning check-preprocessing\n"
        "#if FORCE\n#define DECLARE(name) int @@name(int)\n"
        "#else\n#define DECLARE(name) int @name(int)\n#endif\nDECLARE(original);\n"
    )
    args = ["--plan", str(firmware), str(source), "--codezipless"]
    assert recr.main([*args, "--", "-DFORCE=0"]) == 0
    result = capsys.readouterr()
    assert result.err.count("warning: #warning check-preprocessing") == 1
    assert json.loads(result.out)["success"]
    assert recr.main([*args, "--", "-DFORCE=1"]) == 1
    assert "cannot mix @original and @@original" in capsys.readouterr().err


@pytest.mark.parametrize("option,value", [
    ("-I", "include.lib"), ("-D", "MODULE=foo.o"), ("-U", "NAME"),
    ("-include", "header.a"), ("-isystem", "system.obj"), ("-iquote", "quote.lib"),
    ("-Xclang", "-load"), ("-isystem-after", "include.lib"), ("-iwithsysroot", "root.a"),
    ("-F", "framework.o"), ("-iframework", "framework.lib"), ("-iframeworkwithsysroot", "system.a"),
    ("-resource-dir", "resources.obj"), ("-ivfsoverlay", "overlay.o"), ("-working-directory", "work.lib"),
])
def test_split_link_flags(option: str, value: str) -> None:
    flags = _split_flags([option, value, "helper.o"])
    assert flags.preprocess == [option, value]
    if option in ("-Xclang", "-resource-dir", "-ivfsoverlay", "-working-directory"):
        assert flags.compile == [option, value]
    else:
        assert flags.compile == []
    assert flags.link == ["helper.o"]


def test_split_joined_flags_and_link_inputs() -> None:
    flags = ["helper.o", "-Iinclude.lib", "other.OBJ", "archive.a", "-DMODULE=foo.o", "library.lib",
             "-L", "directory.lib", "-l", "foo", "-Xlinker", "helper.o", "-Wl,--gc-sections", "-lbar", "-Llib"]
    stages = _split_flags(flags)
    assert stages.preprocess == ["-Iinclude.lib", "-DMODULE=foo.o"]
    assert stages.compile == []
    assert stages.link == ["helper.o", "other.OBJ", "archive.a", "library.lib", "-L", "directory.lib",
                          "-l", "foo", "-Xlinker", "helper.o", "-Wl,--gc-sections", "-lbar", "-Llib"]


def test_preprocessing_keeps_option_values_that_look_like_dump_flags() -> None:
    flags = _split_flags(["-I", "-dI", "-dM"])
    assert flags.preprocess == ["-I", "-dI"]
    assert flags.compile == ["-dM"]
    assert flags.link == []


def test_driver_options_reach_the_linker() -> None:
    shared = ["--sysroot", "sdk.lib", "-Btools", "-m32", "--specs=nano.specs"]
    flags = _split_flags([*shared, "-Os", "-fuse-ld=bfd", "-I", "headers.o", "-Wl,--warn-common"])
    assert flags.preprocess == [*shared, "-Os", "-I", "headers.o"]
    assert flags.compile == [*shared, "-Os"]
    assert flags.link == [*shared, "-fuse-ld=bfd", "-Wl,--warn-common"]


def test_assembler_flags() -> None:
    options = ["-target", "x86_64-w64-windows-gnu", "-m64", "-I", "inc.o", "-Iinc", "-Wa,-L", "-Xassembler", "-g"]
    options.extend(["-fPIC", "-fno-pie"])
    flags = _split_flags([*options, "-DVALUE=5", "-include", "header.h", "-std=gnu17", "extra.o"], separate_linker=True)
    assert flags.assemble == options
    assert flags.link == ["extra.o"]


def test_missing_assembly_option_value(firmware: Path, tmp_path: Path, capsys) -> None:
    source = tmp_path / "helper.re.s"
    source.write_text(".text\nret\n")
    assert recr.main(["--plan", str(firmware), str(source), "--codezipless", "-Werror", "--", "-include"]) == 1
    assert "missing argument for -include" in capsys.readouterr().err


def test_compile_uses_default_text_for_import_diagnostics() -> None:
    flags = _split_flags(["-fdiagnostics-format=sarif-stderr", "-Wall"])
    assert flags.compile == ["-Wall"]


def test_linker_keeps_explicit_roots(tmp_path: Path) -> None:
    source = tmp_path / "hook.re.c"
    text = "int extra(void) { return 1; } int @original(int x) { return x; }"
    source.write_text(text)
    obj = compile_rec(source, text, ("original",), {"original": "extern int original(int);"},
                      ["-uextra"], "gcc", tmp_path, X86_64)
    assert "extra" in Object.read(obj, X86_64).symbols
    assert _split_flags(["-undef"]).preprocess == ["-undef"]


def test_cfg_linker_uses_only_link_inputs() -> None:
    clang = ["-target", "x86_64-w64-windows-gnu", "-mllvm", "option.o", "-m64"]
    flags = _split_flags([*clang, "-Llib", "helper.o"], separate_linker=True)
    assert flags.preprocess == flags.compile == clang
    assert flags.link == ["-Llib", "helper.o"]


@pytest.mark.parametrize("option", ["-I", "-D", "-U", "-include", "-isystem", "-iquote", "-Xclang",
                                    "-l", "-L", "-Xlinker"])
def test_missing_flag_argument(firmware: Path, tmp_path: Path, capsys, option: str) -> None:
    source = tmp_path / "hook.re.c"
    source.write_text("int @original(int x) { return x; }")
    args = ["--plan", str(firmware), str(source), "--codezipless", "-Werror", "--", option]
    assert recr.main(args) == 1
    assert f"missing argument for {option}" in capsys.readouterr().err


def test_cfg_preprocessing_flags(tmp_path: Path) -> None:
    compiler = os.environ.get("RECR_CFG_CC", "clang --target=x86_64-w64-windows-gnu")
    target = replace(X86_64, pe_image_base=0x180000000, position_independent=True, guard_cf=True)
    if not shutil.which(shlex.split(compiler)[0]) or not shutil.which(target.compiler):
        pytest.skip("requires Windows-targeted Clang and MinGW-w64")
    include = tmp_path / "include.lib"
    include.mkdir()
    (include / "hook.h").write_text("#ifdef MODULE\n#define HOOK @original\n#endif\n")
    source = tmp_path / "hook.re.c"
    text = '#include <hook.h>\nint HOOK(int x) { return x; }\n'
    source.write_text(text)
    deps = tmp_path / "hook.d"
    flags = ["-I", str(include), "-DMODULE=foo.o", "-Werror", "-MMD", "-MP", "-MF", str(deps)]
    hooks, forced = discover_hooks(source, text, flags, compiler, tmp_path, target)
    assert hooks == ("original",) and not forced
    obj = compile_rec(source, text, hooks, {"original": "extern int original(int);"},
                      flags, compiler, tmp_path, target)
    assert HOOK_PREFIX + "original" in Object.read(obj, target).symbols
    assert "hook.h" in deps.read_text()


def test_missing_cfg_linker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    compiler = os.environ.get("RECR_CFG_CC", "clang --target=x86_64-w64-windows-gnu")
    if not shutil.which(shlex.split(compiler)[0]):
        pytest.skip("requires Windows-targeted Clang")
    target = replace(X86_64, pe_image_base=0x180000000, position_independent=True, guard_cf=True)
    monkeypatch.setattr(Target, "compiler", str(tmp_path / "missing-mingw"))
    source = tmp_path / "hook.re.c"
    source.write_text("int value(void) { return 17; }")
    with pytest.raises(ValueError, match="MinGW linker driver .*missing-mingw.* was not found"):
        compile_rec(source, source.read_text(), (), {}, [], compiler, tmp_path, target)


def test_preprocessing_flags(firmware: Path, tmp_path: Path) -> None:
    include = tmp_path / "include.lib"
    include.mkdir()
    source, header = tmp_path / "hook.re.c", include / "hook.h"
    source.write_text("int HOOK(int x) { return x; }\n")
    header.write_text("#define UNUSED @@original\n#define HOOK @original\n")
    args = ["--plan", str(firmware), str(source), "--codezipless", "-Werror"]
    flags = ["--", "-I", str(include), "-include", "hook.h"]
    assert recr.main([*args, "--cc", os.environ.get("ZIG", "zig") + " cc -target x86_64-linux-musl", *flags]) == 0
    assert recr.main([*args, *flags, "-g3"]) == 0


@pytest.mark.parametrize("changed", ["@@original", "@spare"])
def test_hook_change_after_discovery(firmware: Path, tmp_path: Path, capsys, monkeypatch, changed: str) -> None:
    source, header = tmp_path / "hook.re.c", tmp_path / "hook.h"
    source.write_text('#include "hook.h"\nint HOOK(int x) { return x; }\n')
    header.write_text("#define HOOK @original\n")
    discover = recr.discover_unit

    def change_header(*args):
        result = discover(*args)
        header.write_text(f"#define HOOK {changed}\n")
        return result

    monkeypatch.setattr(recr, "discover_unit", change_header)
    output, receipt = tmp_path / "out", tmp_path / "receipt"
    output.write_bytes(b"old image")
    receipt.write_bytes(b"old receipt")
    assert recr.main([str(firmware), str(source), "--codezipless", "-o", str(output), "-r", str(receipt)]) == 1
    assert "hook declarations changed during preprocessing" in capsys.readouterr().err
    assert output.read_bytes() == b"old image" and receipt.read_bytes() == b"old receipt"


def test_header(firmware: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    header = tmp_path / "image.h"
    args = ["--template", str(firmware), "-o", str(header)]
    assert recr.main(args) == 0
    assert "extern const int counter;" in header.read_text()
    assert "extern int spare(int);" in header.read_text()
    assert recr.main([*args, "original", "counter"]) == 0
    contents = header.read_text()
    assert "spare" not in contents and "original(int)" in contents and "counter;" in contents
    include = '#include "image.h"\n' * 2
    subprocess.run(["gcc", "-x", "c", "-fsyntax-only", "-"], input=include + "int f(void){return original(counter);}",
                   text=True, cwd=tmp_path, check=True)
    source = tmp_path / "hooks.re.c"
    source.write_text(include + "int @original(int x) { return original(x) + 1; }")
    assert recr.main([str(firmware), str(source), "--codezipless"]) == 0
    assert recr.main([*args, "missing"]) == 1
    assert "missing" in capsys.readouterr().err
    assert header.read_text() == contents


@pytest.mark.parametrize("filters", [[], ["a_*", "z_value", "*copy"]])
def test_template_declaration_order(firmware: Path, tmp_path: Path, filters: list[str]) -> None:
    doc = yaml.safe_load(firmware.read_text())
    doc["symbols"] = {
        "z_value": dict(address=0x400030, declaration="extern int z_value;"),
        "a_copy": dict(address=0x400034, declaration="extern char a_copy[sizeof(z_value)];"),
    }
    firmware.write_text(yaml.safe_dump(doc, sort_keys=False))
    header = tmp_path / "image.h"
    assert recr.main(["--template", str(firmware), *filters, "-o", str(header)]) == 0
    contents = header.read_text()
    assert contents.count("extern char a_copy") == 1
    assert ("original(" in contents) == (not filters)
    subprocess.run(["gcc", "-Werror", "-x", "c", "-fsyntax-only", "-"], text=True, check=True,
                   cwd=tmp_path, input='#include "image.h"\n_Static_assert(sizeof(a_copy) == sizeof(int), "size");')


@pytest.mark.parametrize("bad", ["-o", "-r", "-p", "--yolopatchstream"])
def test_output_directory_preserves_other_files(firmware: Path, tmp_path: Path, capsys, bad: str) -> None:
    source = tmp_path / "extra.re.c"
    source.write_text("int extra(void) { return 3; }")
    args = [str(firmware), str(source), "--codezipless"]
    paths = {flag: tmp_path / flag.lstrip("-") for flag in ("-o", "-r", "-p", "--yolopatchstream")}
    for flag, path in paths.items():
        args.extend([flag, str(path)])
        if flag == bad:
            path.mkdir()
        else:
            path.write_text(flag)
    assert recr.main(args) == 1
    assert all(path.read_bytes() == flag.encode() for flag, path in paths.items() if flag != bad)
    error = capsys.readouterr().err
    assert str(paths[bad]) in error and "is a directory" in error


@pytest.mark.parametrize("bad", [
    "default", "missing", "symlink", "directory-link", "patch-dir-link", "fifo", "sticky", "sticky-link",
])
def test_output_preflight_before_input_processing(
    firmware: Path, tmp_path: Path, capsys, monkeypatch: pytest.MonkeyPatch, bad: str,
) -> None:
    args = [str(firmware), str(tmp_path / "extra.re.c")]
    path = tmp_path / "image.bin.recr"
    if bad == "default":
        path.mkdir()
    elif bad == "missing":
        path = tmp_path / "missing" / "patch"
        args.extend(["-p", str(path)])
    elif bad == "patch-dir-link":
        path = tmp_path / "patch"
        path.symlink_to(tmp_path)
        args.extend(["-p", str(path)])
    elif bad in ("symlink", "directory-link"):
        path = tmp_path / "receipt"
        path.symlink_to("missing/../receipt.yaml" if bad == "symlink" else "absent/")
        args.extend(["-r", str(path)])
    elif bad == "fifo":
        os.mkfifo(path)
    else:
        if bad == "sticky-link":
            path.symlink_to("absent")
        else:
            path.touch()
        tmp_path.chmod(0o1700)
        monkeypatch.setattr(os, "geteuid", lambda: path.lstat().st_uid + 1)
    monkeypatch.setattr(recr, "read_raw_input", lambda *a, **kw: pytest.fail("started processing the input"))
    assert recr.main(args) == 1
    assert str(path) in capsys.readouterr().err


def test_output_replaces_patch_link_and_follows_receipt_link(firmware: Path, tmp_path: Path) -> None:
    source = tmp_path / "extra.re.c"
    source.write_text("int extra(void) { return 3; }")
    patch, receipt = tmp_path / "patch", tmp_path / "receipt"
    patch.symlink_to("old.patch")
    receipt.symlink_to("new.yaml")
    assert recr.main([str(firmware), str(source), "--codezipless", "-p", str(patch), "-r", str(receipt)]) == 0
    assert patch.is_file() and not patch.is_symlink() and not (tmp_path / "old.patch").exists()
    assert receipt.is_symlink() and yaml.safe_load((tmp_path / "new.yaml").read_text())["modified"]


@pytest.mark.parametrize("flag", ["-o", "-r", "-p", "--yolopatchstream"])
def test_output_permissions(
    firmware: Path, tmp_path: Path, capsys, monkeypatch: pytest.MonkeyPatch, flag: str,
) -> None:
    path = tmp_path / "dest" / "output"
    path.parent.mkdir()
    path.write_bytes(b"before")
    # Model access denial even when running pytest as root.
    denied = path if flag == "-r" else path.parent
    access = os.access
    monkeypatch.setattr(os, "access", lambda p, mode: False if p == denied and mode & os.W_OK else access(p, mode))
    monkeypatch.setattr(recr, "read_raw_input", lambda *a, **kw: pytest.fail("started processing the input"))
    assert recr.main([str(firmware), str(tmp_path / "extra.re.c"), flag, str(path)]) == 1
    assert str(path) in capsys.readouterr().err
    assert path.read_bytes() == b"before"


@pytest.mark.parametrize("mode", ["--plan", "--requirements"])
def test_reports_do_not_require_writable_outputs(firmware: Path, tmp_path: Path, mode: str) -> None:
    source = tmp_path / "extra.re.c"
    source.write_text("int extra(void) { return 3; }")
    assert recr.main([mode, str(firmware), str(source), "--codezipless", "-p", str(tmp_path)]) == 0


@pytest.mark.parametrize("size", [128, 1])
def test_plan(firmware: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], size: int) -> None:
    doc = yaml.safe_load(firmware.read_text())
    doc["freed"][0]["length"] = size
    firmware.write_text(yaml.safe_dump(doc))
    source = tmp_path / "hook.re.c"
    source.write_text("int @original(int n) { return original(n) + 1; }")
    args = [str(firmware), str(source), "--codezipless"]
    paths = []
    for option in ("-o", "-r", "-p", "--yolopatchstream"):
        path = tmp_path / option.lstrip("-")
        args.extend([option, str(path)])
        paths.append(path)
        path.write_bytes(b"before")
    status = recr.main(["--plan", *args])
    out = capsys.readouterr()
    assert all(p.read_bytes() == b"before" for p in paths)
    report = json.loads(out.out)
    assert report["space"]["rx"]["largest"] == size
    assert report["trampolines"]["original"]["size"] > 1
    assert report["sections"][0]["size"] > 0
    hook, = report["hooks"]
    assert hook["entry"] == hook["patch_address"] == 0x400000
    assert hook["name"] == "original" and hook["state"] == "x86_64" and hook["calls_original"]
    assert status == recr.main(args)
    if size == 1:
        assert status == 1 and "trampoline" in out.err
        assert not report["success"]
        assert all(p.read_bytes() == b"before" for p in paths)
    else:
        assert status == 0 and report["success"]
        totals = json.loads(capsys.readouterr().err.splitlines()[-1])
        assert report["space"]["rx"]["used"] == totals["rx"]["used"]
        assert report["trampolines"]["original"]["address"] >= 0x400080


def test_plan_replacement(firmware: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    source = tmp_path / "hooks.re.c"
    source.write_text("int @spare(int n) { return n + 1; }")
    assert recr.main(["--plan", str(firmware), str(source)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["replacements"]["spare"] == {"address": 0x400045, "size": 59}
    assert result["trampolines"] == {}
    assert result["hooks"][0]["calls_original"] is False
    assert not (tmp_path / "image.bin.recr").exists()


@pytest.mark.parametrize("options", [[], ["--codezipless"]])
def test_requirements_without_space(
    firmware: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], options: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    doc = yaml.safe_load(firmware.read_text())
    del doc["freed"]
    firmware.write_text(yaml.safe_dump(doc))
    source = tmp_path / "hooks.re.c"
    source.write_text("""
        volatile unsigned int counts[20] __attribute__((aligned(32)));
        const unsigned char labels[16] = {1, 2, 3};
        int @original(int n) { return original(n) + ++counts[n & 15] + labels[n & 15]; }
    """)
    args = [str(firmware), str(source), *options]
    outputs = []
    for option in ("-o", "-r", "-p", "--yolopatchstream"):
        path = tmp_path / option.lstrip("-")
        path.write_bytes(b"before")
        outputs.append(path)
        args.extend([option, str(path)])
    monkeypatch.setattr(recr, "place", lambda *a, **kw: pytest.fail("unexpected placement"))
    monkeypatch.setattr(recr, "_compact", lambda *a, **kw: pytest.fail("unexpected compaction"))
    assert recr.main(["--requirements", *args]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["success"] and "space" not in report and "replacements" not in report
    assert all("placements" not in s for s in report["sections"])
    totals = report["requirements"]
    assert set(totals) == {"r", "rx", "rw"}
    assert totals["rw"] == {"size": 80, "alignment": 32, "largest": 80}
    assert totals["r"]["size"] == totals["r"]["largest"] == 16
    trampoline = report["trampolines"]["original"]
    assert trampoline["size"] == 10 and "address" not in trampoline
    assert trampoline["bounds"][0] == 0 and trampoline["residue"] == 0
    code = [s["size"] for s in report["sections"] if s["permissions"] == "rx"]
    assert totals["rx"]["size"] == sum(code) + 10
    assert totals["rx"]["largest"] == max(*code, 10)
    if options:
        assert recr.main(["--plan", *args]) == 1
        assert "requires a 'freed' list" in capsys.readouterr().err
    assert all(path.read_bytes() == b"before" for path in outputs)


def test_requirements_modes(firmware: Path, tmp_path: Path) -> None:
    for mode in ("--template", "--plan"):
        with pytest.raises(SystemExit) as error:
            recr.main(["--requirements", mode, str(firmware), str(tmp_path / "a.re.c")])
        assert error.value.code == 2


def test_header_filter(firmware: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    args = ["--template", str(firmware), "*rig*", "orig?nal"]
    assert recr.main(args) == 0
    text = (tmp_path / "image.bin.h").read_text()
    assert text.count("original(") == 1 and "spare" not in text and "counter;" not in text
    assert recr.main([*args, "-r", "receipt"]) == 1
    assert "only writes a C header" in capsys.readouterr().err
    with pytest.raises(SystemExit) as error:
        recr.main([*args, "--plan"])
    assert error.value.code == 2


def test_template_invalid_flag(firmware: Path, capsys) -> None:
    with pytest.raises(SystemExit) as error:
        recr.main(["--template", str(firmware), "--unknown"])
    assert error.value.code == 2
    assert "unknown options" in capsys.readouterr().err


def test_template_missing_manifest_declarations(firmware: Path, capsys) -> None:
    doc = yaml.safe_load(firmware.read_text())
    del doc["symbols"]["counter"]["declaration"]
    del doc["functions"]["spare"]["declaration"]
    firmware.write_text(yaml.safe_dump(doc))
    assert recr.main(["--template", str(firmware), "original", "spare", "count*", "unknown"]) == 1
    message = capsys.readouterr().err
    assert "'spare' at 0x400040" in message and "'counter' at 0x40003f" in message
    assert "'declaration' field" in message and "'unknown'" in message and "Ghidra" not in message
    assert not (firmware.parent / "image.bin.h").exists()


def test_template_limits_broad_filter_diagnostics(firmware: Path, capsys) -> None:
    doc = yaml.safe_load(firmware.read_text())
    doc["symbols"] = {f"value{i}": {"address": 0x400000 + i} for i in reversed(range(7))}
    firmware.write_text(yaml.safe_dump(doc))
    assert recr.main(["--template", str(firmware), "value*", "value*", "value6"]) == 1
    error = capsys.readouterr().err
    assert error.count("Additional matches omitted (2)") == 1
    assert "'value4' at 0x400004" in error and "value5" not in error
    assert "'value6' at 0x400006" in error


def test_template_unavailable_xml_symbols(firmware: Path, tmp_path: Path, capsys) -> None:
    doc = yaml.safe_load(firmware.read_text())
    del doc["functions"]
    doc["symbols"]["untyped"] = {"address": 0x40003e}
    firmware.write_text(yaml.safe_dump(doc))
    xml = tmp_path / "export.xml"
    xml.write_text("""<PROGRAM>
      <PROCESSOR LANGUAGE_PROVIDER="x86:LE:64:default:gcc" />
      <FUNCTIONS>
        <FUNCTION NAME="app::odd" ENTRY_POINT="400000">
          <ADDRESS_RANGE START="400000" END="40003f" />
          <TYPEINFO_CMT>Unknown odd(void)</TYPEINFO_CMT>
        </FUNCTION>
        <FUNCTION NAME="plain" ENTRY_POINT="400040">
          <ADDRESS_RANGE START="400040" END="40007f" />
        </FUNCTION>
      </FUNCTIONS>
    </PROGRAM>""")
    args = ["--template", str(firmware), str(xml)]
    assert recr.main([*args, "o*", "plain", "untyped"]) == 1
    message = capsys.readouterr().err
    assert "Unknown odd(void)" in message and "0x400000" in message
    assert "'plain' at 0x400040" in message and "Commit Params/Return" in message
    assert message.count("extern declaration") == 1 and "prototype on @plain" in message
    assert "manifest has no declaration for 'untyped' at 0x40003e" in message
    assert recr.main(["--inspect", "--json", str(firmware), str(xml), "odd", "plain", "untyped"]) == 0
    odd, plain, untyped = json.loads(capsys.readouterr().out)["entries"]
    assert odd["prototype"] == "unsupported" and odd["hook"] is None
    assert odd["normal_error"]["reason"] == "unsupported-prototype"
    assert plain["prototype"] == "missing" and plain["hook"] == "@"
    assert untyped["kind"] == "symbol" and "manifest" in untyped["import_error"]
    assert recr.main([*args, "*"]) == 0
    assert "counter" in (tmp_path / "image.bin.h").read_text()


def test_split_xml_function_with_label(firmware: Path, tmp_path: Path, capsys) -> None:
    doc = yaml.safe_load(firmware.read_text())
    del doc["functions"]
    firmware.write_text(yaml.safe_dump(doc))
    xml = tmp_path / "export.xml"
    xml.write_text("""<PROGRAM>
      <PROCESSOR LANGUAGE_PROVIDER="x86:LE:64:default:gcc" />
      <FUNCTIONS>
        <FUNCTION NAME="app::other" ENTRY_POINT="400040">
          <ADDRESS_RANGE START="400010" END="400014" />
          <ADDRESS_RANGE START="400040" END="40007f" />
          <TYPEINFO_CMT>int other(void)</TYPEINFO_CMT>
        </FUNCTION>
      </FUNCTIONS>
      <SYMBOL_TABLE><SYMBOL NAME="other" ADDRESS="400040" SOURCE_TYPE="IMPORTED" /></SYMBOL_TABLE>
    </PROGRAM>""")
    exports = read_raw_input(firmware, xml).exports
    assert exports.address("other") == 0x400040
    assert ("other", 0x400040) in exports.function_declarations
    assert recr.main(["--template", str(firmware), str(xml), "other"]) == 0
    assert "extern int other(void);" in (tmp_path / "image.bin.h").read_text()


@pytest.mark.parametrize(("target", "kind"), [(X86_64, 1), (AARCH64, 257)])
def test_pie_pointer_table_diagnostics(target: Target, kind: int) -> None:
    strings = Section(".rodata.strings", b"a\0b\0", 2, 1)
    table = Section(".data.rel.ro.names", bytes(16), 3, 8, [
        Relocation(i * 8, kind, Symbol("", 1, 0), i * 2) for i in range(2)
    ])
    extension = Object({1: strings, 2: table}, {})
    assert validate_relocations(extension, {}, target) == []
    errors = validate_relocations(extension, {}, replace(target, position_independent=True))
    assert len(errors) == 2
    for i, error in enumerate(errors):
        assert f".data.rel.ro.names+{i * 8:#x}" in error and ".rodata.strings" in error
        assert "requires a load-time relocation" in error
    assert " ".join(errors).count("static pointer initializers") == 1


def test_template_manifest_requires_its_own_declaration(firmware: Path, tmp_path: Path, capsys) -> None:
    source = tmp_path / "hooks.re.c"
    source.write_text("long @original(long x) { return x; }")
    header = tmp_path / "image.h"
    args = ["--template", str(firmware), str(source), "original", "-o", str(header)]
    assert recr.main(args) == 0
    contents = header.read_text()
    assert "extern int original(int);" in contents and "spare" not in contents
    doc = yaml.safe_load(firmware.read_text())
    del doc["functions"]["original"]["declaration"]
    firmware.write_text(yaml.safe_dump(doc))
    assert recr.main(args) == 1
    assert "raw manifest has no declaration" in capsys.readouterr().err
    assert header.read_text() == contents


@pytest.mark.parametrize("mode", ["--plan", "--requirements"])
def test_plan_compiler_failure(firmware: Path, tmp_path: Path, capsys, mode: str) -> None:
    source = tmp_path / "hooks.re.c"
    source.write_text("int @original(int x) { return x; }")
    assert recr.main([mode, str(firmware), str(source), "--cc", "sh -c 'echo compiler-message && exit 1'"]) == 1
    output = capsys.readouterr()
    assert not json.loads(output.out)["success"]
    assert "compiler-message" in output.err


def test_inspect_mixed_queries() -> None:
    exports = Exports(
        {}, {"multi": {32, 16}, "__imp_alias": {16}, "0": {32}, "zero": {0}},
        {"alias": "extern int alias;", "unplaced": "extern int unplaced;"}, [], set(),
    )
    report = inspection.Inspection("image", "export")
    queries = ["multi", "0X10", "alias", "16", "0X10", "17", "0", "unplaced", "m?lt[i]", "Multi"]
    inspection.select_entries(report, exports, queries, bias=100, manifest_symbols=frozenset())
    assert [(row.query, row.name, row.address) for row in report.entries] == [
        ("multi", "multi", 16), ("multi", "multi", 32),
        ("0X10", "__imp_alias", 16), ("0X10", "alias", 16), ("0X10", "multi", 16),
        ("alias", "alias", 16),
        ("16", "__imp_alias", 16), ("16", "alias", 16), ("16", "multi", 16),
        ("17", "", None), ("0", "zero", 0), ("unplaced", "unplaced", None),
        ("m?lt[i]", "multi", 16), ("m?lt[i]", "multi", 32), ("Multi", "", None),
    ]
    assert report.entries[3].ghidra_address == 116
    assert report.entries[3].declaration == "extern int alias;"


def test_inspect_addresses_avoid_quadratic_scan() -> None:
    visits = 0

    class Addresses(set[int]):
        def __contains__(self, value: object) -> bool:
            nonlocal visits
            visits += 1
            return super().__contains__(value)

        def __iter__(self) -> Iterator[int]:
            nonlocal visits
            visits += 1
            return super().__iter__()

    count = 256
    addresses = {f"x{i}": Addresses([i]) for i in range(count)}
    exports = Exports({}, addresses, {}, [], set())
    report = inspection.Inspection("image", "export")
    queries = [hex(i) for i in range(count * 2)]
    inspection.select_entries(report, exports, queries, bias=None, manifest_symbols=frozenset())
    assert [row.address for row in report.entries] == [*range(count), *([None] * count)]
    assert visits <= 2 * count


def test_inspect_exact_names_skip_glob_matching(monkeypatch) -> None:
    def unexpected(name: str, query: str) -> bool:
        pytest.fail(f"matched exact query {query!r} against {name!r} as a glob")

    monkeypatch.setattr(inspection, "fnmatchcase", unexpected)
    addresses = {f"x{i}": {i} for i in range(256)}
    exports = Exports({}, addresses, {}, [], set())
    report = inspection.Inspection("image", "export")
    inspection.select_entries(report, exports, [*addresses, "missing"], bias=None, manifest_symbols=frozenset())
    assert [row.name for row in report.entries] == [*addresses, ""]


@pytest.mark.parametrize(("binary", "queries"), [
    ("trail", []),
    ("trail", ["*"]),
    ("trail", ["0x120000444"]),
    ("trail", ["summarize", "format", "run", "spare"]),
    ("program.exe", ["main"]),
])
def test_inspect_missing_export(binary: str, queries: list[str], capsys) -> None:
    assert recr.main(["--inspect", binary, *queries, "--json"]) == 1
    result = capsys.readouterr()
    assert not result.out
    assert "--inspect requires analysis metadata for ELF and PE inputs" in result.err
    assert "recr --inspect INPUT EXPORT SYMBOL ..." in result.err
    assert "recr --inspect ./program program.gbf main" in result.err
    assert "recr --docs headless" in result.err and "recr --docs project" in result.err


@pytest.mark.parametrize("export", [
    "program.gbf", "program.xml", "program@saved.gpr", "program@saved.rep", "program@saved",
])
def test_inspect_export_needs_query(export: str, capsys) -> None:
    assert recr.main(["--inspect", "program", export]) == 1
    assert "--inspect requires one or more symbol names" in capsys.readouterr().err


def test_inspect_read_only(firmware: Path, capsys, monkeypatch) -> None:
    def unexpected(*args, **kwargs):
        pytest.fail("inspection attempted compilation, compaction or placement")

    for name in ("discover_unit", "compile_unit", "link_extension", "_compact", "place"):
        monkeypatch.setattr(recr, name, unexpected)
    directory = firmware.parent
    (directory / "image.bin.recr").write_bytes(b"existing")
    before = {p: p.read_bytes() for p in directory.iterdir()}
    args = ["--inspect", str(firmware), "orig*", "0x400001", "counter", "unknown", "0x400040"]
    assert recr.main(args) == 0
    text = capsys.readouterr()
    assert "original" in text.out and "extern const int counter;" in text.out and not text.err
    assert "No matching export" in text.out and "--plan" in text.out
    assert recr.main([*args, "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    first, interior, counter, missing, last = report["entries"]
    assert first["name"] == "original" and first["hook"] == "@" and first["ghidra_address"] is None
    assert first["window"] == [0x400000, 0x400005] and first["ranges"] == [[0x400000, 0x400040]]
    assert interior["kind"] == "interior" and interior["query"] == "0x400001"
    assert interior["owner"] == "original" and interior["offset"] == 1
    assert interior["instruction_boundary"] is True and interior["hook"] is None
    assert missing["kind"] == "absent"
    assert counter["kind"] == "symbol" and counter["hook"] is None
    assert last["name"] == "spare" and last["hook"] == "@"
    assert {p: p.read_bytes() for p in directory.iterdir()} == before


def test_inspect_instruction_boundaries(firmware: Path, capsys, monkeypatch) -> None:
    image = firmware.with_name("image.bin")
    # The immediate of mov eax, 0x90909090 also decodes as four standalone NOPs.
    image.write_bytes(b"\x90\xb8" + image.read_bytes()[2:])
    args = ["--inspect", str(firmware), "0x400001", str(0x400002), "0x400006", "0x40003f", "0x400080"]
    assert recr.main(args) == 0
    text = capsys.readouterr().out
    assert "original+0x1" in text and "not an instruction boundary" in text and "--plan" in text

    lifted = []
    uplift = recr.Uplifter.uplift_function

    def track(self, function, **kwargs):
        lifted.append(function.name)
        uplift(self, function, **kwargs)

    monkeypatch.setattr(recr.Uplifter, "uplift_function", track)
    assert recr.main([*args, "--json"]) == 0
    first, middle, next_start, label, end = json.loads(capsys.readouterr().out)["entries"]
    assert lifted == ["original"]
    for row, offset, boundary in ((first, 1, True), (middle, 2, False), (next_start, 6, True)):
        assert row["kind"] == "interior" and row["owner"] == "original"
        assert row["offset"] == offset and row["address"] == 0x400000 + offset
        assert row["ghidra_address"] is None and row["instruction_boundary"] is boundary
        assert row["hook"] is row["window"] is row["target"] is None
    assert label["kind"] == "symbol" and label["name"] == "counter"
    assert end["kind"] == "absent"


def test_inspect_incomplete_instruction(firmware: Path, capsys) -> None:
    image = firmware.with_name("image.bin")
    image.write_bytes(b"\x90" * 63 + b"\xb8" + image.read_bytes()[64:])
    assert recr.main(["--inspect", str(firmware), "0x400001", "0x400041", "--json"]) == 0
    bad, good = json.loads(capsys.readouterr().out)["entries"]
    assert bad["owner"] == "original" and bad["instruction_boundary"] is None
    assert "extends past" in bad["boundary_error"]
    assert good["owner"] == "spare" and good["instruction_boundary"] is True


def test_inspect_boundaries_before_fallthrough(firmware: Path, capsys) -> None:
    image = firmware.with_name("image.bin")
    image.write_bytes(b"\x90\xb8" + b"\x90" * 62 + image.read_bytes()[64:])
    assert recr.main(["--inspect", str(firmware), "0x400001", "0x400002", "0x400006", "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)["entries"]
    assert [row["instruction_boundary"] for row in rows] == [True, False, True]
    assert all(row["hook"] is None for row in rows)
    patch = firmware.with_name("check.re.s")
    patch.write_text("""@{0x400001} -> check
.section .text.check,"ax",@progbits
.global check
.type check, @function
check:
    jmp __recr_resume_check
.size check, .-check
""")
    assert recr.main(["--plan", str(firmware), str(patch), "--codezipless"]) == 1
    assert "falls through" in capsys.readouterr().err


@pytest.mark.parametrize("name", ["calc@8", "read.xml", "state.gbf", "folder.xml", "entry@~no_such_recr_user"])
def test_inspect_raw_symbol_like_export(firmware: Path, name: str, capsys, monkeypatch) -> None:
    monkeypatch.chdir(firmware.parent)
    Path("folder.xml").mkdir()
    doc = yaml.safe_load(firmware.read_text())
    doc["symbols"][name] = {"address": 0x400010}
    firmware.write_text(yaml.safe_dump(doc))

    assert recr.main(["--inspect", "--json", str(firmware), name]) == 0
    entry, = json.loads(capsys.readouterr().out)["entries"]
    assert (entry["name"], entry["address"]) == (name, 0x400010)


@pytest.mark.parametrize("name", ["read.xml", "state.gbf", "sample@work.gpr", "sample@work.rep", "sample@work"])
def test_inspect_raw_existing_export_needs_query(firmware: Path, name: str, capsys, monkeypatch) -> None:
    monkeypatch.chdir(firmware.parent)
    if name.endswith(".gpr"):
        Path("work.gpr").touch()
    elif "@" in name:
        data = Path("work.rep/idata")
        data.mkdir(parents=True)
        (data / "~index.dat").touch()
    else:
        Path(name).touch()
    assert recr.main(["--inspect", str(firmware), name]) == 1
    assert "--inspect requires one or more symbol names" in capsys.readouterr().err


def test_template_raw_filter_like_export(firmware: Path, capsys, monkeypatch) -> None:
    monkeypatch.chdir(firmware.parent)
    assert recr.main(["--template", str(firmware), "missing.gbf", "original"]) == 1
    assert "no usable import declaration matches 'missing.gbf'" in capsys.readouterr().err
    assert not (firmware.parent / "image.bin.h").exists()


def test_inspect_glob_limit(firmware: Path, capsys, monkeypatch) -> None:
    def unexpected(*args, **kwargs):
        pytest.fail("a symbol-only query should not initialize the uplifter")

    monkeypatch.setattr(recr, "Uplifter", unexpected)
    doc = yaml.safe_load(firmware.read_text())
    doc["symbols"] = {f"x{i:02}": {"address": 0x400000 + i} for i in reversed(range(51))}
    firmware.write_text(yaml.safe_dump(doc))
    assert recr.main(["--inspect", "--json", str(firmware), "x*", "x50"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["omitted"] == {"x*": 1}
    assert [e["name"] for e in report["entries"]] == [f"x{i:02}" for i in range(51)]
    assert report["entries"][-1]["query"] == "x50"


@pytest.mark.parametrize("flag", ["-r", "-o", "-p", "--yolopatchstream", "--hook-entry"])
def test_inspect_rejects_output_options(firmware: Path, flag: str, capsys) -> None:
    path = firmware.parent / "existing"
    path.write_bytes(b"old")
    value = "original=0x400000" if flag == "--hook-entry" else str(path)
    assert recr.main(["--inspect", str(firmware), "original", flag, value]) == 1
    assert "read-only" in capsys.readouterr().err and path.read_bytes() == b"old"


def test_inspect_arguments(firmware: Path, capsys) -> None:
    args = ["--inspect", str(firmware)]
    for extra in ([], ["hooks.re.c"]):
        assert recr.main([*args, *extra]) == 1
        assert "symbol names" in capsys.readouterr().err
    for extra in (["--plan"], ["--template"], ["--", "-Os"], ["--cc", "gcc"], ["--unknown"]):
        with pytest.raises(SystemExit) as error:
            recr.main([*args, "original", *extra])
        assert error.value.code == 2
    with pytest.raises(SystemExit) as error:
        recr.main(["--json", str(firmware), "hooks.re.c"])
    assert error.value.code == 2
