"""Independent VMX, SMX, SGX, CET, MOVDIRI, TDX and AMX expectations.

The opcode rows follow Intel SDM 325462-090US volumes 1–3 and
TDX 343754-002 chapter 2. AMX uses palette 1 and the exception
conditions in SDM vol. 2A Table 1-67.
"""

from __future__ import annotations

from collections.abc import Iterator

from ir import InstructionType as Kind
from test.isa.intel_operands import native, tracked
from test.isa.manual_cases import Expectation


TILES = {f"TMM{i}" for i in range(8)}
CONFIG = "TILECFG"
ALL_TILES = {CONFIG, *TILES}
# SDM vol. 2. The first operand is also the accumulator. ModR/M.r/m
# supplies source 1, the complemented VEX.vvvv field supplies source 2.
DOT_PRODUCTS = {
    "TDPBF16PS": "6a5c", "TDPFP16PS": "6b5c",
    "TDPBSSD": "6b5e", "TDPBSUD": "6a5e", "TDPBUSD": "695e", "TDPBUUD": "685e",
}


def state_names(names: set[str]) -> str:
    return ",".join(sorted(names)) or "-"


def vmx_forms(bits: int) -> Iterator[tuple[str, Expectation]]:
    """Intel SDM 326019-079US §§26.5.6 and 31, and volume 2D GETSEC."""
    alu = Kind.ARITHMETIC
    opaque = state_names(set(tracked(bits)))
    ax, bx, cx = (native(bits, reg) for reg in ("AX", "BX", "CX"))
    # Leave actual VM entries, VM exits and SMX transitions opaque. The
    # instruction has a normal continuation on failure or for other leaves.
    for name, opcode, reason in (
        ("GETSEC", "0f37", "EAX can select ENTERACCS or SENTER and change the execution context"),
        ("VMCALL", "0f01c1", "a VM exit saves the guest instruction pointer"),
        ("VMLAUNCH", "0f01c2", "VM entry loads the guest state and instruction pointer"),
        ("VMRESUME", "0f01c3", "VM entry resumes the guest at its saved instruction pointer"),
    ):
        yield name, Expectation(bytes.fromhex(opcode), alu, "+", "fixed", opaque, opaque, reason)
    yield "VMFUNC", Expectation(
        bytes.fromhex("0f01d4"), alu, "+", "fixed", state_names({ax, cx, "ram"}), "-",
        "EPTP switching changes the translation used for the next instruction fetch",
    )
    yield "VMXOFF", Expectation(bytes.fromhex("0f01c4"), alu, "+", "=", opaque, opaque)
    # VMREAD uses r/m as the destination and reg as the VMCS field.
    # VMWRITE takes both operands as inputs. Section 31.2 defines the
    # arithmetic status flags on both VMsucceed and VMfail.
    yield f"VMREAD {cx},{ax}", Expectation(bytes.fromhex("0f78c1"), alu, "+", "=", ax, f"{cx},flags")
    yield f"VMWRITE {ax},{cx}", Expectation(bytes.fromhex("0f79c1"), alu, "+", "=", f"{ax},{cx}", "flags")
    for relative in (False, True) if bits == 64 else (False,):
        base = set() if relative else {bx}
        # The VMXON and VMCS regions are addressed indirectly by physical
        # pointers. Include the explicit m64 read alongside opaque effects.
        for form, opcode, modrm, reads, writes in (
            ("INVEPT {reg},{mem}", "660f3880", 0, {ax, "ram"}, {"flags"}),
            ("INVVPID {reg},{mem}", "660f3881", 0, {ax, "ram"}, {"flags"}),
            ("VMCLEAR {mem}", "660fc7", 6, None, None),
            ("VMPTRLD {mem}", "0fc7", 6, None, None),
            ("VMPTRST {mem}", "0fc7", 7, set(), {"ram", "flags"}),
            ("VMREAD {mem},{reg}", "0f78", 0, {ax}, {"ram", "flags"}),
            ("VMWRITE {reg},{mem}", "0f79", 0, {ax, "ram"}, {"flags"}),
            ("VMXON {mem}", "f30fc7", 6, None, None),
        ):
            head = bytes.fromhex(opcode) + bytes([(modrm << 3) | (5 if relative else 3)])
            data = head + (bytes.fromhex("40000000") if relative else b"")
            moved = head.hex() + "20000000" if relative else "="
            mem = f"[rel $+{64 + len(data)}]" if relative else f"[{bx}]"
            yield form.format(reg=ax, mem=mem), Expectation(
                data, alu, "+", moved, opaque + ",ram" if reads is None else state_names(reads | base),
                opaque if writes is None else state_names(writes),
            )


def invalid_vmx_forms(bits: int) -> Iterator[bytes]:
    """SDM vol. 3C §31.3. NP excludes 66/F2/F3. Descriptors require memory."""
    for _, case in vmx_forms(bits):
        yield b"\xf0" + case.data
    for prefix in ("66", "6666", "f2", "f3"):
        yield bytes.fromhex(prefix + "0f01d4")
        for op in ("78", "79"):
            # F2/66 may select AMD INSERTQ/EXTRQ, which require registers.
            yield bytes.fromhex(prefix + "0f" + op + "03")
        yield bytes.fromhex(prefix + "0fc73b")
    yield bytes.fromhex("f20fc733")
    # A mandatory prefix cannot carry a second, conflicting selector.
    for prefix in ("66f3", "f366", "66f2", "f266"):
        yield bytes.fromhex(prefix + "0fc733")
        for opcode in ("80", "81"):
            yield bytes.fromhex(prefix + "0f38" + opcode + "03")
    for opcode in ("80", "81"):
        for prefix in ("", "f2", "f3"):
            yield bytes.fromhex(prefix + "0f38" + opcode + "03")
        for rm in range(8):
            yield bytes.fromhex("660f38" + opcode) + bytes([0xc0 | rm])


def tdx_forms(bits: int) -> Iterator[tuple[str, Expectation]]:
    """Intel TDX CPU architectural extensions 343754-002, chapter 2."""
    opaque = ",".join(sorted(tracked(bits)))
    for name, selector in (("TDCALL", 0xcc), ("SEAMRET", 0xcd), ("SEAMOPS", 0xce), ("SEAMCALL", 0xcf)):
        if bits == 32 and name != "TDCALL":
            continue
        data = bytes((0x66, 0xf, 1, selector))
        # Match the VMX trap model. The saved exit PC or a VM-entry
        # context switch pins the transfer. SEAMOPS executes locally.
        transfer = name != "SEAMOPS"
        yield name, Expectation(
            data, Kind.ARITHMETIC, "+", "fixed" if transfer else "=", opaque, opaque,
            "TDX chapter 2, VM exit or VM entry through the SEAM transfer VMCS" if transfer else "",
        )


def extensions(bits: int) -> Iterator[tuple[str, Expectation]]:
    alu = Kind.ARITHMETIC
    # Leaf selection is dynamic. Unknown EAX requires the union of possible
    # context effects, including restored enclave state on ERESUME.
    opaque = ",".join(sorted(tracked(bits)))
    yield "ENCLS", Expectation(bytes.fromhex("0f01cf"), alu, "+", "=", opaque, opaque)
    yield "ENCLV", Expectation(bytes.fromhex("0f01c0"), alu, "+", "=", opaque, opaque)
    yield "ENCLU", Expectation(
        bytes.fromhex("0f01d7"), Kind.BRANCH, "?,+", "fixed", opaque, opaque,
        "SDM vol. 3 EENTER can expose the following instruction address in RCX",
    )
    ax, bx = native(bits, "AX"), native(bits, "BX")
    # CET disabled makes this a NOP. Both the old destination and SSP
    # are possible sources. CR4.CET selects the behavior.
    yield "RDSSPD EAX", Expectation(
        bytes.fromhex("f30f1ec8"), alu, "+", "=", state_names({"CR4", ax, "SSP"}), ax,
    )
    yield f"MOVDIRI [{bx}],EAX", Expectation(
        bytes.fromhex("0f38f903"), alu, "+", "=", state_names({ax, bx}), "ram",
    )
    # SDM vol. 2 INCSSPD/Q checks CR4.CET, reads the first shadow
    # stack element and, given a nonzero count, the last element.
    yield "INCSSPD EAX", Expectation(
        bytes.fromhex("f30faee8"), alu, "+", "=", state_names({ax, "CR4", "SSP", "ram"}), "SSP",
    )
    # SDM vol. 2. RSTORSSP replaces a restore token with the old SSP.
    # SAVEPREVSSP pops it and, in IA-32, can also read an alignment hole.
    yield f"RSTORSSP [{ax}]", Expectation(
        bytes.fromhex("f30f0128"), alu, "+", "=", state_names({ax, "CR4", "SSP", "ram"}), "SSP,flags,ram",
    )
    yield "SAVEPREVSSP", Expectation(
        bytes.fromhex("f30f01ea"), alu, "+", "=", "CR4,SSP,flags,ram" + (",ram" if bits == 32 else ""), "SSP,ram,ram",
    )
    yield "SETSSBSY", Expectation(bytes.fromhex("f30f01e8"), alu, "+", "=", "CR4,IA32_PL0_SSP,ram", "SSP,ram")
    yield f"CLRSSBSY [{native(bits, 'DI')}]", Expectation(
        bytes.fromhex("f30fae37"), alu, "+", "=", state_names({native(bits, "DI"), "CR4", "ram"}), "SSP,flags,ram",
    )
    for name, opcode in (("WRSSD", "0f38f6"), ("WRUSSD", "660f38f5")):
        yield f"{name} [{bx}],EAX", Expectation(
            bytes.fromhex(opcode + "03"), alu, "+", "=", state_names({"CR4", ax, bx}), "ram",
        )
    if bits == 32:
        return
    yield "RDSSPQ R8", Expectation(bytes.fromhex("f3490f1ec8"), alu, "+", "=", "CR4,R8,SSP", "R8")
    yield "INCSSPQ R8", Expectation(bytes.fromhex("f3490faee8"), alu, "+", "=", "CR4,R8,SSP,ram", "SSP")
    yield "WRSSQ [R9],R10", Expectation(bytes.fromhex("4d0f38f611"), alu, "+", "=", "CR4,R10,R9", "ram")
    yield "WRUSSQ [R9],R10", Expectation(bytes.fromhex("664d0f38f511"), alu, "+", "=", "CR4,R10,R9", "ram")
    yield "MOVDIRI [R9],R10", Expectation(bytes.fromhex("4d0f38f911"), alu, "+", "=", "R10,R9", "ram")
    # LDTILECFG zeroes all tile data for both initial and active palettes.
    yield "LDTILECFG [RAX]", Expectation(bytes.fromhex("c4e2784900"), alu, "+", "=", "RAX,ram", state_names(ALL_TILES))
    yield "STTILECFG [RAX]", Expectation(bytes.fromhex("c4e2794900"), alu, "+", "=", "RAX,TILECFG", "ram")
    yield "TILERELEASE", Expectation(bytes.fromhex("c4e27849c0"), alu, "+", "=", "-", state_names(ALL_TILES))
    yield "TILEZERO TMM1", Expectation(bytes.fromhex("c4e27b49c8"), alu, "+", "=", CONFIG, "TILECFG,TMM1")
    # A restarted load preserves already loaded rows. All three transfers
    # use the SIB index as a stride and clear TILECFG.start_row on success.
    for name, pp in (("TILELOADD", "7b"), ("TILELOADDT1", "79")):
        yield name + " TMM1,[RAX+RCX]", Expectation(
            bytes.fromhex("c4e2" + pp + "4b0c08"), alu, "+", "=", "RAX,RCX,TILECFG,TMM1,ram", "TILECFG,TMM1",
        )
    yield "TILESTORED [RAX+RCX],TMM1", Expectation(
        bytes.fromhex("c4e27a4b0c08"), alu, "+", "=", "RAX,RCX,TILECFG,TMM1", "TILECFG,ram",
    )
    for name, operation in DOT_PRODUCTS.items():
        yield name + " TMM0,TMM1,TMM2", Expectation(
            bytes.fromhex("c4e2" + operation + "c1"), alu, "+", "=", "TILECFG,TMM0,TMM1,TMM2", "TILECFG,TMM0",
        )


# SDM vol. 2A §2.2.1.6. These forms all end with a 32-bit displacement.
# Assemble the same absolute address at the original and the new PC.
RELATIVE = (
    ("MOVDIRI [rel $+{delta}],R8D", "440f38f905", "R8", "ram"),
    ("MOVDIRI [rel $+{delta}],RCX", "480f38f90d", "RCX", "ram"),
    ("LDTILECFG [rel $+{delta}]", "c4e2784905", "ram", state_names(ALL_TILES)),
    ("STTILECFG [rel $+{delta}]", "c4e2794905", CONFIG, "ram"),
    ("WRSSQ [rel $+{delta}],RCX", "480f38f60d", "CR4,RCX", "ram"),
    ("WRUSSD [rel $+{delta}],ECX", "660f38f50d", "CR4,RCX", "ram"),
    ("RSTORSSP [rel $+{delta}]", "f30f012d", "CR4,SSP,ram", "SSP,flags,ram"),
    ("CLRSSBSY [rel $+{delta}]", "f30fae35", "CR4,ram", "SSP,flags,ram"),
)


def relative_forms() -> Iterator[tuple[str, Expectation]]:
    for label, head, reads, writes in RELATIVE:
        yield label.format(delta=0x40 + len(bytes.fromhex(head)) + 4), Expectation(
            bytes.fromhex(head + "40000000"), Kind.ARITHMETIC, "+", head + "20000000", reads, writes,
        )


def invalid_forms(bits: int) -> Iterator[bytes]:
    # MOV to CS is illegal for every addressing mode. CMPXCHG8B/16B
    # accept only memory, including when prefixed with LOCK.
    for n in range(8):
        for prefix in (["", "66", "67", "48", "6649"] if bits == 64 else ["", "66", "67"]):
            for mod in range(4):
                yield bytes.fromhex(prefix) + bytes((0x8e, (mod << 6) | 8 | n)) + bytes(5)
                # Both directions reserve selectors 6 and 7.
                for opcode in (0x8c, 0x8e):
                    for reserved in (6, 7):
                        yield bytes.fromhex(prefix) + bytes((opcode, (mod << 6) | (reserved << 3) | n)) + bytes(5)
            yield bytes.fromhex(prefix + "0fc7") + bytes((0xc8 | n,))
        yield bytes.fromhex("f00fc7") + bytes((0xc8 | n,))
        yield bytes.fromhex("0f38f9") + bytes((0xc0 | n,))
        for rex in (("", "48") if bits == 64 else ("",)):
            yield bytes.fromhex(rex + "0f38f6") + bytes((0xc0 | n,))
            yield bytes.fromhex("66" + rex + "0f38f5") + bytes((0xc0 | n,))
            for mod in range(3):
                yield bytes.fromhex("f3" + rex + "0fae") + bytes(((mod << 6) | 0x28 | n,)) + bytes(5)
    for raw in ("f20f38f603", "f2660f38f503", "f3660f38f503"):
        yield bytes.fromhex(raw)
    for op in ("0f01cf", "0f01d7", "0f01c0", "0f38f903"):
        for prefix in ("f0", "66", "f2", "f3"):
            if op == "0f01cf" and prefix == "66" and bits == 64:
                continue  # SEAMCALL
            yield bytes.fromhex(prefix + op)
    # Ghidra toggles the operand-size context for each 66H. Two such
    # prefixes still preclude an NP opcode.
    for op in ("0f01d7", "0f01c0", "0f38f903"):
        yield bytes.fromhex("6666" + op)
    for _, case in tdx_forms(bits):
        for prefix in ("f0", "f2", "f3"):
            yield bytes.fromhex(prefix) + case.data
    yield bytes.fromhex("f0f30f1ec8")
    if bits == 32:
        yield from (case.data for name, case in tdx_forms(64) if name != "TDCALL")
        # The E2 byte rules out the legacy LES interpretation of C4.
        yield from (case.data for _, case in extensions(64) if case.data[0] == 0xc4)
        return
    for _, case in extensions(64):
        data = case.data
        if data[0] != 0xc4:
            continue
        for prefix in ("f0", "66", "f2", "f3", "6666", "48"):
            yield bytes.fromhex(prefix) + data
        for bit in (4, 0x80):  # L=1 or W=1
            yield data[:2] + bytes((data[2] | bit,)) + data[3:]
        if data[3] in (0x49, 0x4b):  # reserved VEX.vvvv
            yield data[:2] + bytes((data[2] ^ 8,)) + data[3:]
    for raw in (
        "c4e2784908", "c4e2794908", "c4e27949c0", "c4e27b4900", "c4e27b49c1",
        "c4e27b4b00", "c4e2794b00", "c4e27a4b00", "c4e27b4bcc", "c4e27a4bcc",
        "c4e26a5c01", "c4e26b5e01",  # memory dot products
        "c4627b49c0", "c4627b4b0c08", "c4626a5cc1", "c4c26a5cc1", "c4e22a5cc1",
    ):
        yield bytes.fromhex(raw)
