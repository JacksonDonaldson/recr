"""Reserved and unpredictable ARMv7-M encodings from Arm DDI 0403E A5/A7."""

import pytest

from ir import Function
from isa import create_isa
from test.isa.test_cortex_m3 import Image
from uplifter import FunctionExtentError, Uplifter


@pytest.mark.parametrize(("encoding", "reason"), [
    ("00b4", "empty PUSH list"),
    ("00bc", "empty POP list"),
    ("00c0", "empty STM list"),
    ("00c8", "empty LDM list"),
    ("00b6", "unallocated miscellaneous encoding"),
    ("58b6", "SETEND is unavailable in M-profile"),
    ("60b6", "CPSIE with no mask"),
    ("64b6", "CPSIE with A-profile interrupt mask"),
    ("ecbf", "ITE AL with a contradictory ELSE condition"),
    ("f8bf", "IT with reserved condition"),
    ("8147", "nonzero reserved low bits of BLX register"),
    ("f847", "BLX PC"),
    ("ff46", "MOV PC,PC"),
    ("ff44", "ADD PC,PC"),
    ("80ba", "unallocated REV-family encoding"),
    ("41f2342d", "MOVW SP"),
    ("41f2342f", "MOVW PC"),
    ("c4f2342d", "MOVT SP"),
    ("42e80011", "STREX status aliases its value"),
    ("42e80012", "STREX status aliases its base"),
    ("c2e8411f", "STREXB status aliases its value"),
    ("c2e8421f", "STREXB status aliases its base"),
    ("5fe9ff88", "LDRD aliases both destinations"),
    ("b9e80007", "wide LDM writes back to a register in the list"),
    ("b9e80001", "wide LDM with a single register"),
    ("29e90053", "wide STM writes back to a register in the list"),
    ("29e90001", "wide STM with a single register"),
    ("69f30218", "BFI most-significant bit below its least-significant bit"),
    ("c9f31f78", "UBFX extends past bit 31"),
    ("eff3ff88", "MRS reads a reserved special register"),
    ("88f3ff88", "MSR writes a reserved special register"),
    ("dfe80ff0", "TBB uses PC as its index"),
    ("b9f808f0", "PLDW requires an architecture extension"),
    ("7fe97fe9", "SG requires Armv8-M"),
    ("ffffffff", "unallocated 32-bit encoding"),
], ids=lambda value: str(value))
def test_armv7m_rejects_invalid_operands_and_reserved_encodings(encoding, reason):
    isa = create_isa("cortex_m3")
    image = Image(bytes.fromhex(encoding))
    for decode in (isa.disassemble, isa.decode_flows):
        with pytest.raises(ValueError, match="invalid|ARM state"):
            decode(image, image.base)


def test_all_thumb32_first_parcels_require_a_second_halfword():
    isa = create_isa("cortex_m3")
    # A5.1.1 reserves first-halfword prefixes 11101, 11110, and 11111.
    for first in range(0xE800, 0x10000):
        for tail in (b"", b"\xff"):
            image = Image(first.to_bytes(2, "little") + tail)
            with pytest.raises(ValueError):
                isa.disassemble(image, image.base)
            with pytest.raises(ValueError):
                isa.decode_flows(image, image.base)


@pytest.mark.parametrize(("encoding", "diagnostic"), [
    ("04bf08bf7047", "nested Thumb IT"),
    ("04bf70477047", "control transfer before the final"),
    ("08bf00b17047", "conditional branch inside a Thumb IT"),
    ("08bf00d07047", "conditional branch inside a Thumb IT"),
    ("01bf7047", "control transfer before the final"),
    ("04bf0120", "ends inside a Thumb IT"),
])
def test_invalid_it_sequences_are_rejected_uplifting(encoding, diagnostic):
    image = Image(bytes.fromhex(encoding))
    with pytest.raises(FunctionExtentError, match=diagnostic):
        Uplifter("cortex_m3", image).uplift_function(Function("malformed", 0, image.base, len(image.data)))
