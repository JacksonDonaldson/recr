"""Check discovery and offline access to recr's packaged guide."""

from __future__ import annotations

from pathlib import Path
import re

import pytest

import recr


def _show(capsys: pytest.CaptureFixture[str], *args: str) -> str:
    with pytest.raises(SystemExit) as result:
        recr.main(list(args))
    assert result.value.code == 0
    output = capsys.readouterr()
    assert not output.err
    return output.out


def test_offline_index_and_all_pages(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GHIDRA_HOME", raising=False)
    monkeypatch.setenv("PATH", "")
    help_text = _show(capsys, "--help")
    assert ".re.s" in help_text
    for option in ("--docs", "--extract-gbf", "--inspect", "--template", "--requirements", "--plan"):
        assert option in help_text
    assert "OUTPUT.gbf" in _show(capsys, "--extract-gbf", "--help")
    index = _show(capsys, "--docs")
    assert "recr --docs all" in index and ".re.c" in index
    assert "\n## " not in index
    pages = _show(capsys, "--docs", "all")
    titles = re.findall(r"^## (.+)$", pages, re.MULTILINE)
    assert titles
    for number, title in enumerate(titles, 1):
        assert f"{number}. {title}" in index
        page = _show(capsys, "--docs", str(number))
        assert page == _show(capsys, "--docs", title)
        assert page.startswith(f"## {title}\n") and page in pages
        assert page.count("\n## ") == 0
        assert page.split("\n\n")[1] in index
    for option in ("--extract-gbf", "-Werror=replacement-reference", "-Werror=raw-pie", "-Werror=missing-prototype"):
        assert option in pages
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("words", [
    ["ghidra"], ["GHIDRA", "XML"], ["ghidra-xml"], ["xml"], ["ghidra xml"], ["ghidra xm"], ["ghirda"],
])
def test_page_lookup(words: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    page = _show(capsys, "--docs", *words)
    assert page.startswith("## Ghidra XML\n")


@pytest.mark.parametrize(("query", "title"), [
    ("plan", "Build plans"),
    ("inspect", "Inspect symbols"),
    ("requirements", "Storage requirements"),
    ("assembly", "Compilers and targets"),
    ("assembly patches", "Compilers and targets"),
    ("raw", "Raw firmware"),
    ("raw-arm", "ARM workflow"),
    ("thumb", "ARM workflow"),
    ("template", "Template headers"),
    ("project", "Saved projects and databases"),
    ("ghidra project", "Saved projects and databases"),
    ("gbf", "Saved projects and databases"),
    ("extract-gbf", "Saved projects and databases"),
    ("snapshot", "Saved projects and databases"),
    ("makefile", "Testing and reproducible builds"),
    ("mcp", "MCP for agents"),
    ("ghidra mcp", "MCP for agents"),
    ("pie", "ELF and PIE"),
    ("elf", "ELF and PIE"),
    ("imports", "Prototypes and imports"),
    ("structs", "Prototypes and imports"),
    ("troubleshooting", "Troubleshooting"),
    ("tramp", "Space and trampolines"),
    ("quickstart", "Getting started"),
    ("patchstream", "Receipts and patch streams"),
    ("hook", "Writing hooks"),
    ("diagnostics", "Warnings"),
])
def test_related_terms(query: str, title: str, capsys: pytest.CaptureFixture[str]) -> None:
    assert _show(capsys, "--docs", query).startswith(f"## {title}\n")


@pytest.mark.parametrize("page", ["0", "-1", "999", "", "zzzzzzzz", "and"])
def test_unknown_page(page: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as result:
        recr.main(["--docs", page])
    assert result.value.code == 2
    output = capsys.readouterr()
    assert not output.out
    assert "recr --docs" in output.err


def test_missing_export_points_to_guide(capsys: pytest.CaptureFixture[str]) -> None:
    assert recr.main(["foo", "hooks.re.c"]) == 1
    error = capsys.readouterr().err
    assert ".gbf" in error
    assert "recr --docs project" in error and "recr --docs ghidra" in error
