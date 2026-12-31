"""Check RISC-V vector profile boundaries and reserved overlaps on Vulkan."""

from __future__ import annotations

import pytest

import gpu
from ir import Address, InstructionType
from isa import create_isa
from isa.isa import DecodedFlow
from test.gpu.test_gpu_decode import _ImageBinary, vulkan_kernels
from test.isa.riscv_listing import (
    VECTOR_FP_PROFILES, ZVE_PROFILES, ZVKB_COMPOSITES, ZV_COMPOSITES, ZV_CRYPTO, vector_fp_cases, zve_cases,
)
from test.isa.riscv_manual import vector_crypto_cases


def _check_flows(bits: int, arch: str, kernels: list[str], rows: list[tuple[str, bool]]) -> None:
    isa = create_isa(f"riscv{bits}", march=f"rv{bits}{arch}")
    data = b"".join(bytes.fromhex(raw) for raw, _ in rows)
    base = 0x1000
    with gpu.require_backend("vulkan"):
        flows = list(isa.decode_range(_ImageBinary(data, base), base, base + len(data)))
    assert kernels == ["decodeRiscv"]
    for i, ((raw, legal), actual) in enumerate(zip(rows, flows[::4], strict=True)):
        pc = base + i * 4
        expected = DecodedFlow(pc, 4, InstructionType.ARITHMETIC, (Address.absolute(pc + 4),))
        assert actual == (expected if legal else None), raw


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("extension", [*ZV_CRYPTO, *ZV_COMPOSITES, "zvkt"])
def test_riscv_vector_crypto(bits: int, extension: str, vulkan_kernels: list[str]) -> None:
    rows = [(raw.hex(), legal) for _, raw, legal in vector_crypto_cases(extension)]
    rows.extend((
        ("772480a5", False),  # VAESDM.VS requires vm=1
        ("772480a6", False),  # VAESDM.VS v8,v8
        ("772484b7", False),  # VSHA2MS.VV v8,v24,v8
        ("772480ae", False),  # VSM3C.VI v8,v8,0
    ))
    _check_flows(bits, f"i_{extension}1p0", vulkan_kernels, rows)


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("extensions,width", ZVE_PROFILES)
def test_riscv_vector_integer_dependencies(
    bits: int, extensions: str, width: int, vulkan_kernels: list[str],
) -> None:
    rows = [(raw.hex(), legal) for _, raw, legal in zve_cases(bits, extensions, width)]
    versioned = "_".join(name + "1p0" for name in extensions.split("_"))
    _check_flows(bits, f"i2p1_{versioned}", vulkan_kernels, rows)


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("arch", VECTOR_FP_PROFILES)
def test_riscv_vector_fp_widths(bits: int, arch: str, vulkan_kernels: list[str]) -> None:
    rows = [("57048803", True)]  # All profiles include integer VADD.VV.
    rows.extend((raw.hex(), legal) for _, raw, legal in vector_fp_cases(arch))
    _check_flows(bits, arch, vulkan_kernels, rows)


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("arch,wide", [
    ("gcv", True), ("gcv_zvkb", True), ("gcv_zvbb", True),
    ("i_zvkb", False), ("i_zvbb", False),
    *((f"i_{extension}1p0", wide) for extension, wide in ZVKB_COMPOSITES),
])
def test_riscv_vector_profiles(bits: int, arch: str, wide: bool, vulkan_kernels: list[str]) -> None:
    # V §5.2 permits a narrow source at the high end of a wider group.
    # Check the same mask, register and shift bits under each profile.
    rows = [
        ("5720324a", True), ("5720024a", False),  # VZEXT.VF4 v0,v3 or v0
        ("5724814b", wide), ("57a4814b", wide),   # VZEXT.VF8 and VSEXT.VF8
        ("572496c2", True), ("572486c2", False),  # VWADDU.VV with vs2=v9 or v8
        ("572488d7", True), ("57248cd7", False),  # VWADD.WV with two input widths
        ("57048807", arch != "gcv"),              # VANDN.VV v8,v24,v16
        ("57b48f55", arch != "gcv"),              # VROR.VI v8,v24,63,v0.t
        ("57b48fd5", "zvbb" in arch),             # VWSLL.VI v8,v24,31,v0.t
        ("578484d7", "zvbb" in arch),             # VWSLL.VV v8,v24,v9
        ("570484d7", False), ("570480d5", False),  # VWSLL.VV overlaps vd or the mask
    ]
    _check_flows(bits, arch, vulkan_kernels, rows)
