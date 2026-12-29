"""Select pages from the packaged Markdown guide."""

from __future__ import annotations

from difflib import SequenceMatcher
from importlib.resources import files
import re


_ALIASES = {
    "Getting started": ("quickstart", "setup", "headless", "analyzeheadless"),
    "Ghidra XML": ("export",),
    "MCP for agents": ("ghidra mcp",),
    "Saved projects and databases": (
        "gbf", "extract gbf", "snapshot", "repository", "gpr", "ghidra project", "ghidra database",
    ),
    "Build plans": ("plan", "dry run"),
    "Direct assembly patches": ("asm", "assembly patches", "re s"),
    "Receipts and patch streams": ("patchstream", "patchstreams"),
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


def _matches_phrase(query: str, phrases: list[str], *, fuzzy: bool) -> bool:
    # A query can start at any word in a title, e.g. "patch streams".
    if any(f" {query}" in f" {phrase}" for phrase in phrases):
        return True
    return fuzzy and any(
        query.count(" ") == phrase.count(" ") and SequenceMatcher(None, query, phrase).ratio() >= 0.9
        for phrase in phrases
    )


def _selectors(words: list[str], titles: list[str]) -> list[str]:
    """Keep unquoted titles and aliases such as 'Ghidra XML' and 'raw arm' together."""
    phrases = [_words(title) for title in titles]
    phrases.extend(alias for title in titles for alias in _ALIASES.get(title, ()))
    known = set(phrases) | {word for phrase in phrases for word in phrase.split()}
    names: list[str] = []
    for word in words:
        part = _words(word)
        if names and part and not part.isdecimal():
            previous = _words(names[-1])
            # Don't mistake two known selectors like "windows pie" for a typo in "Windows PE".
            fuzzy = previous not in known or part not in known
            if _matches_phrase(f"{previous} {part}", phrases, fuzzy=fuzzy):
                names[-1] += " " + word
                continue
        names.append(word.strip())
    return names


def _page_index(name: str, titles: list[str]) -> int:
    query = _words(name)
    scores = [
        1.0 if name == str(number) else _score(query, title)
        for number, title in enumerate(titles, 1)
    ]
    best = max(scores)
    if best < 0.6 or scores.count(best) != 1:
        raise ValueError(f"unknown or ambiguous page {name!r}. Run recr --docs to list pages 1–{len(titles)}")
    return scores.index(best)


def documentation(words: list[str]) -> str:
    package = files("recompiler")
    guide = package.joinpath("faq.md").read_text(encoding="utf-8")
    # Nest the standalone guide as one final page to preserve existing page numbers.
    assembly = package.joinpath("assembly_patches.md").read_text(encoding="utf-8")
    guide = guide.rstrip() + "\n\n" + re.sub(r"^#(?=#* )", "##", assembly, flags=re.MULTILINE)
    heading, *pages = guide.rstrip().split("\n## ")
    if not words:
        lines = [
            heading.strip(), "",
            "Choose one or more pages by number or name, in order.",
            'Try recr --docs 3 6 9 21 or recr --docs project "Build plans" assembly.',
            "Use recr --docs all for the complete guide.", "",
        ]
        for number, page in enumerate(pages, 1):
            title, summary, _ = page.split("\n\n", 2)
            lines.append(f"{number:2}. {title} — {summary}")
        return "\n".join(lines) + "\n"

    if len(words) == 1 and words[0].strip().casefold() == "all":
        return guide
    titles = [page.partition("\n")[0] for page in pages]
    selected = (_page_index(name, titles) for name in _selectors(words, titles))
    return "\n\n".join("## " + pages[index].rstrip() for index in selected) + "\n"
