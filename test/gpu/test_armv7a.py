"""Exercise the A32 and Thumb device paths for ARMv7-A extensions and invalid transfers."""

from __future__ import annotations

from itertools import chain

import pytest

import gpu
from ir import InstructionType as Kind
from isa import create_isa
from test.gpu.test_gpu_decode import _ImageBinary
from test.gpu.test_manual_flows import _check
from test.isa.armv7a_cp14 import cp14_forms
from test.isa.armv7a_manual import PROFILES, cp15_forms, fp_legacy_forms, fp_pc_forms, neon_forms, thumbee_transitions
from test.isa.armv7a_system import immediate_returns, register_returns, system_forms
from test.isa.manual_cases import BASE, Expectation


@pytest.mark.parametrize("profile", PROFILES)
def test_a_profile_system_and_simd(gpu_backend: str, profile: str) -> None:
    forms = chain(system_forms(profile), cp14_forms(profile), cp15_forms(profile), neon_forms(profile),
                  fp_legacy_forms(profile))
    rows = [(f"{section} {source}", case) for section, source, case in forms]
    if profile == "armv7a":
        # Static returns include absolute results, tested at their original PCs below.
        rows = [(label, case) for label, case in rows if case.kind != Kind.RET or case.targets in ("+", "-")]
        rows.extend((f"{section} {source}", case) for section, source, case in fp_pc_forms())
        for source, raw, moved, reads, writes in (
            ("str r0,[pc,#8]", "08008fe5", "18000fe5", "pc,r0", "mem"),
            ("strd r2,r3,[pc,#8]", "f820cfe1", "f8214fe1", "pc,r2,r3", "mem"),
            ("vstr d2,[pc,#8]", "022b8fed", "062b0fed", "d2,fpscr,pc", "fpscr,mem"),
        ):
            rows.append((source, Expectation(bytes.fromhex(raw), Kind.PC_RELATIVE, "+", moved, reads, writes)))
    else:
        rows.extend(thumbee_transitions())
    _check(create_isa(profile), gpu_backend, rows, 4)


@pytest.mark.parametrize("pc", [BASE + 2, 0xFFFFFFFC])
def test_thumbee_transfer(gpu_backend: str, pc: int) -> None:
    target = (pc + 4) & 0xFFFFFFFF
    for name, case in thumbee_transitions():
        image = _ImageBinary(case.data, pc)
        isa = create_isa("armv7a_thumb")
        with gpu.require_backend(gpu_backend):
            flow, = isa.decode_range(image, pc, pc + 1)
            assert flow is not None and flow.type == case.kind
        with gpu.require_backend(gpu_backend):
            refs = list(isa.iter_control_flow_references(image, pc, pc + 1, {target, pc + 4}))
            assert refs == ([(pc, target)] if name == "enterx" else [])
        for profile in ("cortex_m3", "cortex_m4", "cortex_m7", "cortex_m33"):
            isa = create_isa(profile)
            with gpu.require_backend(gpu_backend):
                assert list(isa.decode_range(image, pc, pc + 1)) == [None]
            with gpu.require_backend(gpu_backend):
                assert not list(isa.iter_control_flow_references(image, pc, pc + 1, {target}))


def test_thumb_wrapped_continuation(gpu_backend: str) -> None:
    isa = create_isa("armv7a_thumb")
    for raw, target in (("00f002e8", 4), ("00f000e8", 0), ("00f002f8", 4), ("00f000f8", 0), ("9847", None)):
        data = bytes.fromhex(raw)
        pc = (1 << 32) - len(data)
        image = _ImageBinary(data, pc)
        with gpu.require_backend(gpu_backend):
            refs = list(isa.iter_control_flow_references(image, pc, pc + 1, {0, 4}))
            assert refs == ([(pc, target)] if target is not None else [])


@pytest.mark.parametrize("register", [False, True], ids=["A1", "A2"])
def test_static_return_candidates(gpu_backend: str, register: bool) -> None:
    """B9.3.20 A1 and A2 have one result per incoming carry and multiple possible restored modes."""
    isa = create_isa("armv7a")
    for label, _, case in register_returns() if register else immediate_returns():
        for move in ((0,) if case.relocation == "fixed" else (0, case.move)):
            data = case.data if move == 0 or case.relocation == "=" else bytes.fromhex(case.relocation)
            pc = BASE + move
            image = _ImageBinary(data, pc)
            targets = [BASE + int(t) for t in case.targets.split(",") if t not in ("+", "-")]
            with gpu.require_backend(gpu_backend):
                flow, = isa.decode_control_flow_range(image, pc, pc + 1)
                assert flow.type == Kind.RET and flow.flows_to == case.flows(pc), label
            # The reference scan needs its own dispatch, even for one word.
            with gpu.require_backend(gpu_backend):
                # Query without predicate fallthrough to exercise the explicit candidate path.
                found = list(isa.iter_control_flow_references(image, pc, pc + 1, set(targets) or {0, BASE}))
                assert found == [(pc, target) for target in targets], label
    raw = bytes.fromhex("10f09fe2 10f01fe3 10f0bfe3 10f0ffe3")
    if register:
        raw = bytes.fromhex("0ff0b0e1 0ff01fe1 0ff0bfe1 0ff0f1e1")
    image = _ImageBinary(raw, BASE)
    with gpu.require_backend(gpu_backend):
        assert list(isa.decode_range(image, BASE, BASE + 16))[4::4] == [None] * 3
    with gpu.require_backend(gpu_backend):
        assert not list(isa.iter_control_flow_references(
            image, BASE, BASE + 16, {BASE + 25, BASE + 26, 16, 0xFFFFFFEC, 0xFFFFFFEE,
                                    BASE + 16, 0xFFBFFFE8, 0xFFBFFFEA},
        ))


@pytest.mark.parametrize("profile", (*PROFILES, "cortex_m3", "cortex_m4", "cortex_m7", "cortex_m33"))
def test_invalid_transfers(gpu_backend: str, profile: str) -> None:
    raw = bytes.fromhex("000abff8 ff20e2e1 102f14ee 0ff242f4 d420cfe0 b420dfe0 010abdf8 080bbfec 102b52ec"
                        if profile == "armv7a"
                        else "43f8043f 53f8043f bfe900c0 42f90ff2 ffe80123 13f804ff f0f70180 9fec080b 52ec102a")
    isa = create_isa(profile)
    image = _ImageBinary(raw * 512, BASE)
    end = BASE + len(raw) * 512
    with gpu.require_backend(gpu_backend):
        flows = list(isa.decode_range(image, BASE, end))
        assert all(flow is None for flow in flows[::4])
        assert not any((flow.address - BASE) % 4 == 0 for flow in isa.decode_control_flow_range(image, BASE, end))


def test_adr_pc_candidates(gpu_backend: str) -> None:
    """A8.8.12. ARM and Thumb targets, rotated operands, predicates and invalid state bits."""
    isa = create_isa("armv7a")
    words = (0xE28FF010, 0x128FF013, 0xE24FF001, 0xE28FF402, 0xE28FF002, 0xF28FF010, 0xE28F0010)
    raw = b"".join(word.to_bytes(4, "little") for word in words)
    image = _ImageBinary(raw.ljust(4096, b"\xff"), BASE)
    cases = {
        BASE + 24: BASE, BASE + 30: BASE + 4, BASE + 8: BASE + 4,
        BASE + 14: BASE + 8, BASE + 20 + 0x02000000: BASE + 12,
    }
    for target, source in cases.items():
        with gpu.require_backend(gpu_backend):
            assert list(isa.iter_control_flow_references(image, BASE, BASE + len(raw), {target})) == [(source, target)]
    with gpu.require_backend(gpu_backend):
        assert not list(isa.iter_control_flow_references(
            image, BASE, BASE + len(raw), {BASE + n for n in (25, 26, 31, 44, 48)},
        ))
    with gpu.require_backend(gpu_backend):
        decoded = list(isa.decode_range(image, BASE, BASE + len(raw)))
        assert decoded[16] is None
        for target, source in cases.items():
            assert target in {dest.value for dest in decoded[source - BASE].flows_to}
