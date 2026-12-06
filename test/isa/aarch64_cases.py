"""Assembly and expected state for the A64 instruction-form inventory."""

from __future__ import annotations

from collections.abc import Iterator


StateCase = tuple[str, str, str]

# The matrices enumerate integer data processing, memory addressing, and
# Advanced SIMD structure, lane, and broadcast variants. Other families,
# including scalar FP and system instructions, have hand-written cases.
# SVE and SME have no IR state model and are excluded from the valid corpus.
# PC-relative forms have their own inventory and assembler checks.


def _data_processing() -> Iterator[StateCase]:
    for width, maximum in (("w", 31), ("x", 63)):
        for opcode in ("add", "sub", "adds", "subs", "and", "ands", "bic", "bics", "orr", "orn", "eor", "eon"):
            shifts = ("lsl", "lsr", "asr") if opcode.startswith(("add", "sub")) else ("lsl", "lsr", "asr", "ror")
            writes = "x0 nzcv" if opcode.endswith("s") else "x0"
            for shift in shifts:
                for amount in (1, maximum):
                    yield f"{opcode} {width}0, {width}1, {width}2, {shift} #{amount}", "x1 x2", writes
        for opcode in ("add", "sub", "adds", "subs"):
            writes = "x0 nzcv" if opcode.endswith("s") else "x0"
            for immediate in ("#4095", "#4095, lsl #12"):
                yield f"{opcode} {width}0, {width}1, {immediate}", "x1", writes
            for extension in ("uxtb", "uxth", "uxtw", "uxtx", "sxtb", "sxth", "sxtw", "sxtx"):
                operand = width if extension.endswith("x") else "w"
                yield f"{opcode} {width}0, {width}1, {operand}2, {extension} #4", "x1 x2", writes
        for opcode in ("and", "ands", "orr", "eor"):
            writes = "x0 nzcv" if opcode == "ands" else "x0"
            mask = "0xff00ff00" if width == "w" else "0xff00ff00ff00ff00"
            for immediate in ("0x1", mask):
                yield f"{opcode} {width}0, {width}1, #{immediate}", "x1", writes
        for opcode in ("sbfm", "ubfm", "bfm"):
            reads = "x0 x1" if opcode == "bfm" else "x1"
            for first, last in ((1, maximum - 1), (maximum, 1)):
                yield f"{opcode} {width}0, {width}1, #{first}, #{last}", reads, "x0"


def _transfer(opcode: str, register: str, state: str, address: str,
              address_reads: str = "x5", writeback: str = "") -> StateCase:
    assembly = f"{opcode} {register}, {address}"
    if opcode.startswith("ld"):
        return assembly, f"{address_reads} mem", f"{state} {writeback}"
    return assembly, f"{address_reads} {state}", f"mem {writeback}"


def _single_transfers() -> Iterator[StateCase]:
    # Each row selects the architectural transfer size and destination width.
    forms = (
        ("b", "w", 0), ("h", "w", 1), ("", "w", 2), ("", "x", 3),
        ("sb", "w", 0), ("sb", "x", 0), ("sh", "w", 1), ("sh", "x", 1), ("sw", "x", 2),
        ("", "b", 0), ("", "h", 1), ("", "s", 2), ("", "d", 3), ("", "q", 4),
    )
    for suffix, width, scale in forms:
        vector = width in "bhsdq"
        state = "v7" if vector else "x7"
        directions = ("ld",) if suffix.startswith("s") else ("ld", "st")
        for direction in directions:
            opcode = f"{direction}r{suffix}"
            modes = (
                (f"[x5, #{4095 << scale}]", "x5", ""),
                ("[x5, #-256]!", "x5", "x5"),
                ("[x5], #255", "x5", "x5"),
                (f"[x5, x6, lsl #{scale}]", "x5 x6", ""),
                (f"[x5, w6, uxtw #{scale}]", "x5 x6", ""),
                (f"[x5, w6, sxtw #{scale}]", "x5 x6", ""),
                (f"[x5, x6, sxtx #{scale}]", "x5 x6", ""),
            )
            for address, reads, writeback in modes:
                yield _transfer(opcode, f"{width}7", state, address, reads, writeback)
            yield _transfer(f"{direction}ur{suffix}", f"{width}7", state, "[x5, #-256]")
            if not vector:
                yield _transfer(f"{direction}tr{suffix}", f"{width}7", state, "[x5, #-256]")


def _pair_transfers() -> Iterator[StateCase]:
    for width, scale in (("w", 2), ("x", 3), ("s", 2), ("d", 3), ("q", 4), ("sw", 2)):
        state = "v7 v8" if width in ("s", "d", "q") else "x7 x8"
        registers = f"{width}7, {width}8" if width != "sw" else "x7, x8"
        for direction in (("ld",) if width == "sw" else ("ld", "st")):
            opcode = f"{direction}p" if width != "sw" else "ldpsw"
            minimum, maximum = -64 << scale, 63 << scale
            for offset in (minimum, maximum):
                yield _transfer(opcode, registers, state, f"[x5, #{offset}]")
            yield _transfer(opcode, registers, state, f"[x5, #{minimum}]!", writeback="x5")
            yield _transfer(opcode, registers, state, f"[x5], #{maximum}", writeback="x5")
            if width != "sw":
                yield _transfer(f"{direction}np", registers, state, f"[x5, #{minimum}]")


def _exclusive_transfers() -> Iterator[StateCase]:
    for suffix, width in (("b", "w"), ("h", "w"), ("", "w"), ("", "x")):
        for load, store in (("ldxr", "stxr"), ("ldaxr", "stlxr")):
            yield f"{load}{suffix} {width}1, [x5]", "x5 mem", "x1 reservation"
            yield f"{store}{suffix} w0, {width}1, [x5]", "x1 x5 reservation", "x0 mem reservation"
    for width in ("w", "x"):
        for load, store in (("ldxp", "stxp"), ("ldaxp", "stlxp")):
            yield f"{load} {width}1, {width}2, [x5]", "x5 mem", "x1 x2 reservation"
            yield f"{store} w0, {width}1, {width}2, [x5]", "x1 x2 x5 reservation", "x0 mem reservation"


def _atomic_transfers() -> Iterator[StateCase]:
    operations = ("add", "clr", "eor", "set", "smax", "smin", "umax", "umin")
    for suffix, width in (("b", "w"), ("h", "w"), ("", "w"), ("", "x")):
        for ordering in ("", "a", "l", "al"):
            for opcode in ("swp", *(f"ld{op}" for op in operations)):
                yield f"{opcode}{ordering}{suffix} {width}1, {width}0, [x5]", "x1 x5 mem", "x0 mem"
            yield f"cas{ordering}{suffix} {width}0, {width}1, [x5]", "x0 x1 x5 mem", "x0 mem"
        for ordering in ("", "l"):
            for operation in operations:
                yield f"st{operation}{ordering}{suffix} {width}1, [x5]", "x1 x5 mem", "mem"
    for width in ("w", "x"):
        for ordering in ("", "a", "l", "al"):
            yield f"casp{ordering} {width}0, {width}1, {width}2, {width}3, [x5]", "x0 x1 x2 x3 x5 mem", "x0 x1 mem"


def _structure_modes(byte_count: int) -> tuple[tuple[str, str, str], ...]:
    return (
        ("[x5]", "x5", ""),
        (f"[x5], #{byte_count}", "x5", "x5"),
        ("[x5], x6", "x5 x6", "x5"),
    )


def _vector_list(count: int, arrangement: str) -> str:
    return "{" + ", ".join(f"v{i}.{arrangement}" for i in range(count)) + "}"


def _vector_structures() -> Iterator[StateCase]:
    for count in (1, 2, 3, 4):
        state = " ".join(f"v{i}" for i in range(count))
        arrangements = (("8b", 8), ("16b", 16), ("4h", 8), ("8h", 16),
                        ("2s", 8), ("4s", 16), ("1d", 8), ("2d", 16))
        for lanes, size in arrangements:
            registers = _vector_list(count, lanes)
            operations = (1,) if count == 1 or lanes == "1d" else (1, count)
            for operation in operations:
                for opcode in (f"ld{operation}", f"st{operation}"):
                    for address, reads, writeback in _structure_modes(count * size):
                        yield _transfer(opcode, registers, state, address, reads, writeback)


def _vector_lanes() -> Iterator[StateCase]:
    for count in (1, 2, 3, 4):
        state = " ".join(f"v{i}" for i in range(count))
        for element, size in (("b", 1), ("h", 2), ("s", 4), ("d", 8)):
            for address, reads, writeback in _structure_modes(count * size):
                for index in (0, 16 // size - 1):
                    lane = f"{_vector_list(count, element)}[{index}]"
                    # Loading one lane preserves the rest of each vector register.
                    yield _transfer(f"ld{count}", lane, state, address, f"{reads} {state}", writeback)
                    yield _transfer(f"st{count}", lane, state, address, reads, writeback)
                for vector_size in (8, 16):
                    registers = _vector_list(count, f"{vector_size // size}{element}")
                    yield _transfer(f"ld{count}r", registers, state, address, reads, writeback)


FORM_CASES: dict[str, tuple[StateCase, ...]] = {
    "data processing": tuple(_data_processing()),
    "single transfers": tuple(_single_transfers()),
    "pair transfers": tuple(_pair_transfers()),
    "exclusive transfers": tuple(_exclusive_transfers()),
    "atomic transfers": tuple(_atomic_transfers()),
    "vector structures": tuple(_vector_structures()),
    "vector lanes and broadcasts": tuple(_vector_lanes()),
}
