"""Check A32 ALUWritePC through device flow decoding and filtered reference scans."""

from __future__ import annotations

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
