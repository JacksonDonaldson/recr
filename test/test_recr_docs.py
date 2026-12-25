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
    assert "--docs" in help_text
    index = _show(capsys, "--docs")
    assert "recr --docs all" in index and ".re.c" in index
    assert "int @min_int" not in index
    pages = _show(capsys, "--docs", "all")
    titles = re.findall(r"^## (.+)$", pages, re.MULTILINE)
    assert titles[1] == "Ghidra XML"
    for number, title in enumerate(titles, 1):
        assert f"{number}. {title}" in index
        page = _show(capsys, "--docs", str(number))
        assert page == _show(capsys, "--docs", title)
        assert page.startswith(f"## {title}\n") and page in pages
        assert page.count("\n## ") == 0
        assert page.split("\n\n")[1] in index
    for expected in ("int @min_int", "Use only the actual XML exported by Ghidra",
                     "No manual freed range is needed", "-Werror=replacement-reference",
                     "-Werror=raw-pie", "Commit Params/Return"):
        assert expected in pages
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("words", [
    ["ghidra"], ["GHIDRA", "XML"], ["ghidra-xml"], ["xml"], ["ghidra xml"], ["ghidra xm"], ["ghirda"],
])
def test_page_lookup(words: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    page = _show(capsys, "--docs", *words)
    assert page.startswith("## Ghidra XML\n")
    assert page == _show(capsys, "--docs", "2")


@pytest.mark.parametrize(("query", "title"), [
    ("plan", "Build plans"),
    ("inspect", "Inspect symbols"),
    ("template", "Template headers"),
    ("project", "Saved projects and databases"),
    ("ghidra project", "Saved projects and databases"),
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


def test_reproducible_build_workflow(capsys: pytest.CaptureFixture[str]) -> None:
    help_text = " ".join(_show(capsys, "--help").split())
    assert ".gbf for reproducible builds" in help_text
    assert "PROGRAM@PROJECT.gpr for the latest save" in help_text
    assert ".gbf for reproducible builds" in _show(capsys, "--docs")
    quickstart = _show(capsys, "--docs", "quickstart")
    assert "recr --extract-gbf program@analysis.gpr program.gbf" in quickstart
    for prefix in ("recr --inspect", "recr --template", "recr --plan", "recr"):
        assert f"{prefix} ./program program.gbf" in quickstart
    assert "--inspect INPUT [EXPORT] SYMBOL ... [--json]" in help_text
    assert "recr --inspect ./program program.gbf 0x4ae0" in _show(capsys, "--docs", "inspect")
    tracking = _show(capsys, "--docs", "makefile")
    assert "version control" in tracking and "SHA-256" in tracking
    assert "recr --docs project" in _show(capsys, "--docs", "xml")


def test_snapshot_workflow(capsys: pytest.CaptureFixture[str]) -> None:
    assert "--extract-gbf" in _show(capsys, "--help")
    assert "OUTPUT.gbf" in _show(capsys, "--extract-gbf", "--help")
    assert "--extract-gbf" in _show(capsys, "--docs")
    page = _show(capsys, "--docs", "gbf")
    assert page == _show(capsys, "--docs", "extract-gbf") == _show(capsys, "--docs", "snapshot")
    assert "recr --extract-gbf bin/program@analysis.gpr program.gbf" in page
    assert "recr ./program program.gbf hooks.re.c" in page


def test_agent_analysis_workflow(capsys: pytest.CaptureFixture[str]) -> None:
    page = _show(capsys, "--docs", "mcp")
    assert page == _show(capsys, "--docs", "ghidra", "mcp")
    assert "bethington/ghidra-mcp" in page
    assert "save_program" in page and "recr --extract-gbf" in page
    for topic in ("quickstart", "xml", "project"):
        assert "recr --docs mcp" in _show(capsys, "--docs", topic)


def test_pie_address_guidance(capsys: pytest.CaptureFixture[str]) -> None:
    page = _show(capsys, "--docs", "pie")
    assert page == _show(capsys, "--docs", "elf")
    assert "0x104ae0" in page and "0x4ae0" in page and "load bias" in page
    assert "extern int adjustment;" in page and "target(n, unused) + adjustment" in page
    assert "requires a load-time relocation" in page
    assert "recr --docs pie" in _show(capsys, "--docs", "troubleshooting")


def test_template_source_workflow(capsys: pytest.CaptureFixture[str]) -> None:
    assert "[hooks.re.c] [SYMBOL ...]" in _show(capsys, "--help")
    page = _show(capsys, "--docs", "template")
    assert "extern int min_int(int, int);" in page and "Omit that name from the template filters" in page
    assert "recr --template ./program program.gbf hooks.re.c min_int -o selected.h" in page
    assert "extern int min_int(int a, int b);" in page
    assert "Commit Params/Return" in page and "Decompiler Parameter ID" in page
    assert "-Werror=missing-prototype" in page


def test_split_entry_guidance(capsys: pytest.CaptureFixture[str]) -> None:
    page = _show(capsys, "--docs", "imports")
    assert "recr resolves the call to 0x92d0" in page and "function pointer" in page
    help_text = _show(capsys, "--docs", "troubleshooting")
    assert "Use `@@`" in help_text and "start of any body range" in help_text
    assert "jump pushes no return" in help_text and "`abort` **No Return**" in help_text


def test_missing_export_points_to_guide(capsys: pytest.CaptureFixture[str]) -> None:
    assert recr.main(["foo", "hooks.re.c"]) == 1
    error = capsys.readouterr().err
    assert ".gbf" in error and "(preferred)" not in error
    assert "recr --docs project" in error and "recr --docs ghidra" in error
