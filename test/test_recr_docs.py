"""Check discovery and offline access to recr's packaged FAQ."""

from __future__ import annotations

from pathlib import Path

import pytest

import recr


@pytest.mark.parametrize(("option", "expected"), [
    ("--help", "--docs"),
    ("--docs", "int @min_int"),
    ("--docs", "Use only the actual XML exported by Ghidra"),
    ("--docs", "No manual freed range is needed"),
    ("--docs", "-Werror=replacement-reference"),
    ("--docs", "-Werror=raw-pie"),
])
def test_recr_docs(option: str, expected: str, capsys: pytest.CaptureFixture[str],
                   monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as exit_info:
        recr.main([option])
    assert exit_info.value.code == 0
    output = capsys.readouterr()
    assert expected in output.out
    assert ".re.c" in output.out
    assert ".rec " not in output.out
    assert not output.err
    assert not list(tmp_path.iterdir())
