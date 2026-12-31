"""Device scans for x86 system and vector extensions and reserved fields."""

from __future__ import annotations

import pytest

import gpu
from isa import create_isa
from test.gpu.test_gpu_decode import _ImageBinary
from test.gpu.test_manual_flows import _check
from test.isa.intel_encodings import TARGETS
from test.isa.intel_extensions import extensions, invalid_forms, invalid_vmx_forms, relative_forms, tdx_forms, vmx_forms
from test.isa.intel_vector_system import invalid_fields, reserved_vex, system_cases, vector_cases
from test.isa.manual_cases import BASE


@pytest.mark.parametrize("bits", TARGETS)
def test_extension_flows(gpu_backend: str, bits: int) -> None:
    valid = [*extensions(bits), *tdx_forms(bits), *vmx_forms(bits), *system_cases(bits), *vector_cases(bits)]
    if bits == 64:
        valid.extend(relative_forms())
    _check(create_isa(TARGETS[bits]), gpu_backend, valid, 16)


@pytest.mark.parametrize("bits", TARGETS)
def test_invalid_extension_flows(gpu_backend: str, bits: int) -> None:
    isa = create_isa(TARGETS[bits])
    rows = [*invalid_forms(bits), *invalid_vmx_forms(bits), *invalid_fields(bits), *reserved_vex(bits)]
    if bits == 64:
        rows.extend(bytes.fromhex(raw) for raw in ("c4e26a5cc0", "c4e2725cc1", "c4e27a5cc1"))
    data = b"".join(raw.ljust(16, b"\x90") for raw in rows)
    with gpu.require_backend(gpu_backend):
        flows = list(isa.decode_range(_ImageBinary(data, BASE), BASE, BASE + len(data)))
    for raw, flow in zip(rows, flows[::16], strict=True):
        assert flow is None, raw.hex()
