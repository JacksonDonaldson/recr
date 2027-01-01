"""Check A32 ALUWritePC through device flow decoding and filtered reference scans."""

from __future__ import annotations

from struct import iter_unpack

import gpu
from ir import Address, InstructionType as Kind
from isa import create_isa
from test.gpu.test_gpu_decode import _ImageBinary


def test_alu_write_pc_device(gpu_backend: str) -> None:
    isa = create_isa("armv7a")
    cases = [
        (0xE1A0F08F, (0x2010,)), (0xE1A0F00F, (0x100C,)), (0xE3A0F00D, (12,)),
        (0xE2CFF000, (0x1012, 0x1014)), (0x138FF003, (0x101A, 0x1014)),
        (0xE1A0F0AF, ()), (0xE3A0F00E, ()), (0xE02FF00F, (0,)),
        (0xE1A0F06F, (0x814, 0x80000814)), (0xE1A0F00E, ()),
        (0xE12FFF1F, (0x1030,)), (0x112FFF1F, (0x1034, 0x1030)),
    ]
    raw = b"".join(word.to_bytes(4, "little") for word, _ in cases)
    image = _ImageBinary(raw, 0x1000)
    end = 0x1000 + len(raw) - 3
    with gpu.require_backend(gpu_backend):
        decoded = list(isa.decode_range(image, 0x1000, end))
    expected = []
    for i, (word, targets) in enumerate(cases):
        pc = 0x1000 + 4 * i
        flow = decoded[4 * i]
        if word == 0xE1A0F00E:
            assert flow is not None and flow.type is Kind.RET
            continue
        if not targets:
            assert flow is None
            continue
        assert flow is not None and flow.type is Kind.BRANCH
        assert flow.flows_to == tuple(map(Address.absolute, targets))
        expected.extend((pc, target) for target in targets)
    for choices in ({0, 12, 14, 0x2010, 0x1012, 0x101A, 0x814, 0x80000814}, {0x1014}, {t for _, t in expected}):
        with gpu.require_backend(gpu_backend):
            actual = list(isa.iter_control_flow_references(image, 0x1000, end, choices))
        assert actual == [pair for pair in expected if pair[1] in choices]


def test_arm_profile_boundaries_on_device(gpu_backend: str) -> None:
    cases = (
        ("armv7a_thumb", "7847 7847 6de90201 0deb011d", (Kind.BRANCH, None, Kind.ARITHMETIC, None)),
        ("cortex_m33", "7fe97fe9 7de90201 0deb011d 02eb0100 02eb0180",
         (Kind.NOP, Kind.ARITHMETIC, None, Kind.ARITHMETIC, None)),
        ("aarch64", "011003d5 211003d5 50000054 41008091 620820d9 7f4203d5 1f4001d5 bf4200d5",
         (None,) * 7 + (Kind.ARITHMETIC,)),
    )
    for name, data, kinds in cases:
        raw = bytes.fromhex(data)
        image = _ImageBinary(raw, 0x1000)
        isa = create_isa(name)
        with gpu.require_backend(gpu_backend):
            flows = list(isa.decode_range(image, 0x1000, 0x1000 + len(raw)))
        if name in ("armv7a_thumb", "aarch64"):
            with gpu.require_backend(gpu_backend):
                if name == "armv7a_thumb":
                    assert list(isa.iter_control_flow_references(image, 0x1000, 0x1004, {0x1004, 0x1006})) == [
                        (0x1000, 0x1004)]
                else:
                    assert not list(isa.iter_control_flow_references(image, 0x1000, 0x1014, {0x100c, 0x1010}))
        offsets = (0, 2, 4, 8) if name == "armv7a_thumb" else range(0, len(raw), 4)
        assert tuple(flows[i].type if flows[i] else None for i in offsets) == kinds


def test_thumb_mov_pc_device(gpu_backend: str) -> None:
    for name in ("cortex_m3", "armv7a_thumb"):
        isa = create_isa(name)
        image = _ImageBinary(bytes.fromhex("ff46 ff46 ff44"), 0x1000)
        with gpu.require_backend(gpu_backend):
            # A deferred instruction would also decode correctly on the CPU.
            rows = isa.device(image).decode_thumb(0x1000, 2)
            assert list(iter_unpack("<III", rows)) == [(0x46ff, 0x302, 0x1004), (0x46ff, 0x302, 0x1006)]
        with gpu.require_backend(gpu_backend):
            decoded = list(isa.decode_range(image, 0x1000, 0x1006))
        assert decoded[4] is None
        for pc in (0x1000, 0x1002):
            assert decoded[pc - 0x1000].flows_to == (Address.absolute(pc + 4),)
            with gpu.require_backend(gpu_backend):
                assert list(isa.iter_control_flow_references(image, 0x1000, 0x1006, {pc + 4})) == [(pc, pc + 4)]
