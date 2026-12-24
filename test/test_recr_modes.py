"""Check dry-run placement and reusable C declarations."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

import pytest
import yaml

import recr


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
    assert not (tmp_path / "image.bin.recr").exists()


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


def test_plan_compiler_failure(firmware: Path, tmp_path: Path, capsys) -> None:
    source = tmp_path / "hooks.re.c"
    source.write_text("int @original(int x) { return x; }")
    assert recr.main(["--plan", str(firmware), str(source), "--cc", "sh -c 'echo compiler-message && exit 1'"]) == 1
    output = capsys.readouterr()
    assert not json.loads(output.out)["success"]
    assert "compiler-message" in output.err
