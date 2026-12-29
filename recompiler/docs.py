"""Select pages from the packaged Markdown guide."""

from __future__ import annotations

from difflib import SequenceMatcher
from importlib.resources import files
import re


_ALIASES = {
    "Getting started": ("quickstart", "setup"),
    "Ghidra XML": ("export",),
    "MCP for agents": ("ghidra mcp",),
    "Saved projects and databases": (
        "gbf", "extract gbf", "snapshot", "repository", "gpr", "ghidra project", "ghidra database",
    ),
    "Build plans": ("plan", "dry run"),
    "Compilers and targets": ("assembly", "asm", "assembly patches", "direct assembly patches"),
    "ARM workflow": ("raw arm", "mixed arm", "armv7a", "thumb"),
    "Template headers": ("template", "declarations"),
    "Prototypes and imports": ("structs", "struct fields"),
    "Writing hooks": ("examples",),
    "Space and trampolines": ("placement", "compaction", "replacement"),
    "Troubleshooting": ("errors", "rejections"),
    "Warnings": ("diagnostics",),
    "Testing and reproducible builds": ("makefile",),
}


def _words(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.casefold()))


def _score(query: str, title: str) -> float:
    normalized = _words(title)
    if query == normalized:
        return 1.0
    if query in normalized.split():
        return 0.98
    candidates = [normalized, *normalized.split(), *_ALIASES.get(title, ())]
    if len(query) >= 3 and any(candidate.startswith(query) for candidate in candidates):
        return 0.95
    return max(SequenceMatcher(None, query, candidate).ratio() for candidate in candidates)


def documentation(words: list[str]) -> str:
    guide = files("recompiler").joinpath("faq.md").read_text(encoding="utf-8")
    heading, *pages = guide.rstrip().split("\n## ")
    if not words:
        lines = [
            heading.strip(), "",
            "Use recr --docs NUMBER or recr --docs NAME (for example, recr --docs project).",
            "Use recr --docs all for the complete guide.", "",
        ]
        for number, page in enumerate(pages, 1):
            title, summary, _ = page.split("\n\n", 2)
            lines.append(f"{number:2}. {title} — {summary}")
        return "\n".join(lines) + "\n"

    name = " ".join(words).strip()
    if name.casefold() == "all":
        return guide
    query = _words(name)
    scores = [
        1.0 if name == str(number) else _score(query, page.splitlines()[0])
        for number, page in enumerate(pages, 1)
    ]
    best = max(scores)
    if best < 0.6 or scores.count(best) != 1:
        raise ValueError(f"unknown or ambiguous page {name!r}. Run recr --docs to list pages 1–{len(pages)}")
    return "## " + pages[scores.index(best)].rstrip() + "\n"
