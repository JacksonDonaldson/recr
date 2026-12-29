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
    assert "recr --inspect INPUT EXPORT SYMBOL ..." in help_text
    assert "recr --inspect MANIFEST.yaml [EXPORT] SYMBOL ..." in help_text
    for option in ("--docs", "--extract-gbf", "--inspect", "--template", "--requirements", "--plan"):
        assert option in help_text
    assert "OUTPUT.gbf" in _show(capsys, "--extract-gbf", "--help")
    index = _show(capsys, "--docs")
    assert "recr --docs all" in index and ".re.c" in index
    assert "recr --docs 3 6 9 21" in index
    assert "\n## " not in index
    pages = _show(capsys, "--docs", "all")
    titles = re.findall(r"^## (.+)$", pages, re.MULTILINE)
    assert titles
    for number, title in enumerate(titles, 1):
        assert f"{number}. {title}" in index
        page = _show(capsys, "--docs", str(number))
        assert page == _show(capsys, "--docs", title)
        assert page == _show(capsys, "--docs", *title.split())
        assert page.startswith(f"## {title}\n") and page in pages
        assert page.count("\n## ") == 0
        assert page.split("\n\n")[1] in index
    for option in ("--extract-gbf", "-Werror=replacement-reference", "-Werror=raw-pie", "-Werror=missing-prototype"):
        assert option in pages
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("words", [
    ["ghidra"], ["GHIDRA", "XML"], ["ghidra-xml"], ["xml"], ["ghidra xml"], ["ghidra xm"], ["ghirda"],
    ["ghirda", "xml"],
])
def test_page_lookup(words: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    page = _show(capsys, "--docs", *words)
    assert page == _show(capsys, "--docs", "2")


@pytest.mark.parametrize(("selectors", "numbers"), [
    (["3", "6", "9", "21"], [3, 6, 9, 21]),
    (["inspect", "plan"], [18, 16]),
    (["template", "headless", "windows", "pie"], [15, 1, 7, 6]),
    (["assembly", "2", "Build plans", "21"], [21, 2, 16, 21]),
    (["GHIDRA", "XML", "raw", "arm", "ghirda"], [2, 20, 2]),
    (["patch", "streams", "reproducible", "builds"], [12, 13]),
    (["plan", "plan", "1", "1"], [16, 16, 1, 1]),
])
def test_multiple_pages_in_order(
    selectors: list[str], numbers: list[int], capsys: pytest.CaptureFixture[str],
) -> None:
    expected = "\n".join(_show(capsys, "--docs", str(number)) for number in numbers)
    assert _show(capsys, "--docs", *selectors) == expected


@pytest.mark.parametrize("invalid", ["0", "999", "zzzzzzzz", "and", "all"])
def test_invalid_selection_prints_no_pages(invalid: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as result:
        recr.main(["--docs", "inspect", invalid, "21"])
    assert result.value.code == 2
    output = capsys.readouterr()
    assert not output.out
    assert f"unknown or ambiguous page {invalid!r}" in output.err


def test_direct_assembly_guide(capsys: pytest.CaptureFixture[str]) -> None:
    index = _show(capsys, "--docs")
    assert "20. ARM workflow" in index and "21. Direct assembly patches" in index
    page = _show(capsys, "--docs", "assembly")
    assert page == _show(capsys, "--docs", "21")
    assert "#### A patch inside a function" in page
    assert ".option pic0" in page and "### Reports and tests" in page
    assert page in _show(capsys, "--docs", "all")
    assert "recr --docs assembly" in _show(capsys, "--docs", "compilers")


@pytest.mark.parametrize(("query", "title"), [
    ("plan", "Build plans"),
    ("inspect", "Inspect symbols"),
    ("requirements", "Storage requirements"),
    ("assembly", "Direct assembly patches"),
    ("assembly patches", "Direct assembly patches"),
    ("asm", "Direct assembly patches"),
    (".re.s", "Direct assembly patches"),
    ("compilers", "Compilers and targets"),
    ("headless", "Getting started"),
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
    assert ".gbf" in error and "recr --docs headless" in error
    assert "recr --docs project" in error and "recr --docs ghidra" in error
