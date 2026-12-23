"""Check reusable C declarations."""

from __future__ import annotations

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


def test_header_filter(firmware: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    args = ["--template", str(firmware), "*rig*", "orig?nal"]
    assert recr.main(args) == 0
    text = (tmp_path / "image.bin.h").read_text()
    assert text.count("original(") == 1 and "spare" not in text and "counter;" not in text
    assert recr.main([*args, "-r", "receipt"]) == 1
    assert "only writes a C header" in capsys.readouterr().err


def test_template_invalid_flag(firmware: Path, capsys) -> None:
    with pytest.raises(SystemExit) as error:
        recr.main(["--template", str(firmware), "--unknown"])
    assert error.value.code == 2
    assert "unknown options" in capsys.readouterr().err
