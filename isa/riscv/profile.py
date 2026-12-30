"""RISC-V extension selection for ELF attributes and raw architecture strings."""

from __future__ import annotations

import re


_IMPLIES = {
    "g": "i m a f d zicsr zifencei", "m": "zmmul", "a": "zaamo zalrsc",
    "b": "zba zbb zbs", "q": "d", "d": "f", "f": "zicsr",
    "zfh": "zfhmin", "zfhmin": "f", "zfa": "f", "zfbfmin": "f",
    "zdinx": "zfinx", "zhinx": "zhinxmin", "zhinxmin": "zfinx", "zfinx": "zicsr",
    "v": "zve64d", "zve64d": "zve64f d", "zve64f": "zve64x zve32f",
    "zve64x": "zve32x", "zve32f": "zve32x f", "zve32x": "zicsr",
    "zvfh": "zvfhmin zfhmin", "zvfhmin": "zve32f",
    # Vector crypto §31.2. An individual extension can imply an integer
    # element width even if its own opcodes are outside our coverage.
    "zvbb": "zvkb", "zvkb": "zve32x", "zvbc": "zve64x", "zvknhb": "zve64x",
    "zvkg": "zve32x", "zvkned": "zve32x", "zvknha": "zve32x",
    "zvksed": "zve32x", "zvksh": "zve32x", "zvkt": "zve32x",
    # §§31.2.9–14. Each composite also includes the Zvkb subset.
    "zvkn": "zvkb zve64x", "zvknc": "zvkn", "zvkng": "zvkn",
    "zvks": "zvkb", "zvksc": "zvks zve64x", "zvksg": "zvks",
    "zvfbfmin": "zve32f", "zvfbfwma": "zvfbfmin zfbfmin",
    "c": "zca", "zce": "zca zcb zcmp zcmt", "zcb": "zca", "zcd": "zca d",
    "zcf": "zca f", "zcmp": "zca", "zcmt": "zca zicsr", "zclsd": "zca zilsd",
    "zcmop": "zca", "zicfiss": "zimop zicsr", "zicfilp": "zicsr",
    "zabha": "zaamo", "zacas": "zaamo", "zawrs": "zalrsc", "zicntr": "zicsr",
}


def extensions(xlen: int, march: str | None) -> frozenset[str]:
    if march is None:
        # Unattributed images historically use C.FSDSP, C.FLW and C.FSW.
        march = f"rv{xlen}gchvb_zbc"
    march = march.lower()
    if not march.startswith(f"rv{xlen}") or march[4:5] not in ("i", "g", "e"):
        raise ValueError(f"expected an RV{xlen} architecture string, received {march!r}")
    if march[4] == "e":
        raise ValueError(f"unsupported embedded RISC-V architecture {march!r}")
    # Versions can also occur between grouped single-letter extensions.
    names = {
        re.sub(r"[0-9]+(?:p[0-9]+)?$", "", token)
        for token in re.findall(r"[zsx][a-z0-9]+|[a-z](?:[0-9]+(?:p[0-9]+)?)?", march[4:])
    }
    pending = list(names)
    while pending:
        for dependency in _IMPLIES.get(pending.pop(), "").split():
            if dependency not in names:
                names.add(dependency)
                pending.append(dependency)
    if "c" in names and "d" in names:
        names.add("zcd")
    if xlen == 32 and names & {"c", "zce"} and "f" in names:
        names.add("zcf")
    if (("zcd" in names and names & {"zcmp", "zcmt"})
            or {"zcf", "zclsd"} <= names or {"f", "zfinx"} <= names
            or (xlen == 64 and names & {"zilsd", "zcf"})):
        raise ValueError(f"incompatible RISC-V extensions in {march!r}")
    return frozenset(names)
