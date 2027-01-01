"""Check Vulkan flows against the Power ISA and compare rewrites and fallback with scalar scans."""

from __future__ import annotations

import shlex
from unittest.mock import patch

import pytest

import gpu
import recr
from binary.raw import RawBinary, Region
from ir import Address, AddressKind, Function, InstructionType
from isa import create_isa
from isa.isa import DecodedFlow, ISA
from optimizers import outliner
from test.gpu.flow_cases import powerpc_words, transfer_references, word_range
from test.gpu.test_gpu_decode import _ImageBinary, _compare_builds
from test.isa.test_powerpc import cases
from test.optimizers.test_powerpc_outliner import _BODY
from test.powerpc_toolchain import TARGETS, assemble, compiler, run
from test.test_recr_powerpc import firmware
from uplifter import Uplifter


@pytest.fixture
def vulkan(gpu_backend: str) -> None:
    if gpu_backend != "vulkan":
        pytest.skip("PowerPC device scans require Vulkan")


@pytest.mark.parametrize("mode", ["raw", "elf"])
def test_powerpc_vulkan_build(vulkan, firmware, mode, tmp_path, monkeypatch) -> None:
    name, elf, xml, manifest, _, _ = firmware
    hook = tmp_path / "test.re.c"
    hook.write_text("int @transform(int value) { return transform(value) + 7; }")
    args = [str(elf), str(xml)] if mode == "elf" else [str(manifest)]
    args.extend([str(hook), "--cc", shlex.join(compiler(name))])
    output = _compare_builds(args, "vulkan", tmp_path, monkeypatch)
    if mode == "elf":
        assert run(name, output) == 25


@pytest.mark.parametrize("name", TARGETS)
def test_powerpc_vulkan_flow_corpus(vulkan, name, tmp_path, monkeypatch) -> None:
    isa = create_isa(name)
    bits = 32 if name == "ppc32" else 64
    order = "little" if name.endswith("le") else "big"
    lines = [asm for asm, _, _ in cases(bits == 64)]
    assembly = "\n".join(lines)
    # Include prefixed forms, ADDPCIS, BCTAR, SCV and interrupt returns
    # before the assembler corpus, with the prefix on an aligned boundary.
    prefix = b"".join(w.to_bytes(4, order) for w in (
        0x06100000, 0x38800010, 0x07000000, 0, 0x4C864284, 0x4C860460, 0x4C860461,
        0x4C000124, 0x4C000024, 0x4C000224, 0x4C000264, 0x4C0000A4, 0x44000001, 0x7C8645E4, 0x7C864564,
    ))
    code = prefix + assemble(tmp_path, name, assembly + """
        bl .+4
        b .-33554432
        b .+33554428
        bc 12,2,.-32768
        bc 12,2,.+32764
        bla 256
        bca 12,2,256
        bcl 16,0,.-4
        bclr 12,2
        bcctr 12,2
        blr
        blrl
        bctrl
        sc
        tw 4,3,4
        twi 4,3,4
        .long 0x08830004, 0x7c832088
        .long 0x4bfffffe, 0x4182fffe, 0x4c000420, 0x4e80e020, 0
        .long 0x7c000424, 0x7c41003c, 0x4e800c20
    """)
    base = 0x1010000 if bits == 32 else 0x1fffffc00
    image = _ImageBinary(code + b"\x48\0\0", base)
    start, end = base - 1, base + len(image.data)
    monkeypatch.setattr(isa, "_RANGE_CHUNK", 127)
    expected = [None] + word_range(powerpc_words(bits, base, lines)) + [None] * 3
    assert list(ISA.decode_range(isa, image, start, end)) == expected
    flows = [flow for flow in expected if flow and flow.type not in (InstructionType.ARITHMETIC, InstructionType.NOP)]
    references = transfer_references(flows)
    targets = {dest.value for flow in flows for dest in flow.flows_to if dest.kind is AddressKind.ABSOLUTE}
    with patch.object(gpu, "available", lambda: False):
        assert list(isa.decode_control_flow_range(image, start, end)) == flows
    with gpu.require_backend("vulkan"):
        assert list(isa.decode_range(image, start, end)) == expected
    with gpu.require_backend("vulkan"):
        assert list(isa.decode_control_flow_range(image, start, end)) == flows
    # Check branch destinations in isolation so the continuation cannot
    # hide a missed target (or vice versa).
    for selected in (targets, {256}, {(1 << bits) - 4}, {flow.address + 4 for flow in flows},
                     {flow.flows_to[0].value for flow in flows
                      if flow.type is InstructionType.BRANCH and flow.flows_to[0].kind is AddressKind.ABSOLUTE}):
        wanted = [hit for hit in references if hit[1] in selected]
        assert wanted
        with patch.object(gpu, "available", lambda: False):
            assert list(isa.iter_control_flow_references(image, start, end, selected)) == wanted
        with gpu.require_backend("vulkan"):
            assert list(isa.iter_control_flow_references(image, start, end, selected)) == wanted


@pytest.mark.parametrize("word,destinations", [
    (0x48000008, (4,)),     # B .+8
    (0x48000001, (0,)),     # BL .+0 also calls the source itself.
    (0x41820008, (4, 0)),   # BEQ .+8 and its continuation
    (0x4e800421, (0,)),     # BCTRL
    (0x44000002, (0,)),     # SC
])
def test_powerpc_vulkan_wrap(vulkan, word: int, destinations: tuple[int, ...]) -> None:
    # Power ISA v3.1C Book I branch and system call instructions. The
    # wrapped continuation is a reference outside the linear scan range.
    isa = create_isa("ppc32")
    base = 0xfffffffc
    image = _ImageBinary(word.to_bytes(4, "big") * 2, base)
    expected = [(base, target) for target in destinations]
    with patch.object(gpu, "available", lambda: False):
        assert list(isa.iter_control_flow_references(image, base, base + 8, {0, 4})) == expected
    for target in (0, 4):
        with gpu.require_backend("vulkan"):
            actual = list(isa.iter_control_flow_references(image, base, base + 8, {target}))
            assert actual == [hit for hit in expected if hit[1] == target]


@pytest.mark.parametrize("name", TARGETS)
def test_powerpc_vulkan_mappings(vulkan, name, tmp_path, monkeypatch) -> None:
    isa = create_isa(name)
    monkeypatch.setattr(isa, "_RANGE_CHUNK", 5)
    base = 0x400000
    wide = 0xfedcba9800002000
    raw = wide.to_bytes(8, isa.byteorder)
    first = int.from_bytes(raw[:4], isa.byteorder)
    path = tmp_path / "split"
    path.write_bytes((0x48000020).to_bytes(4, isa.byteorder) + b"!" + raw + bytes(8))
    image = RawBinary(path, [
        Region(base, 0, 2, 5), Region(base + 2, 2, 5, 5), Region(base + 7, 7, 6, 5),
        Region(base + 16, 13, 8, 5),
    ])
    end = base + 24
    with gpu.require_backend("vulkan"):
        assert list(isa.iter_control_flow_references(image, base, base + 1, {base + 32})) == [(base, base + 32)]
    targets = {wide, first, 0}
    expected = sorted(ISA.iter_pointer_references(isa, image, base, end, targets))
    assert (base + 5, first) in expected and ((base + 5, wide) in expected) == (isa.bits == 64)
    with gpu.require_backend("vulkan"):
        assert list(isa.iter_pointer_references(image, base, end, targets)) == expected
    assert list(isa.decode_range(image, base, end)) == list(ISA.decode_range(isa, image, base, end))
    previous = isa.device(image)
    image.write(base + 5, b"\x01")
    with gpu.require_backend("vulkan"):
        assert list(isa.iter_pointer_references(image, base + 5, base + 6, targets)) == []
    assert isa.device(image) is not previous


@pytest.mark.parametrize("method,scan", [
    ("iter_pointer_references", "scan_pointers"),
    ("iter_control_flow_references", "scan_ppc_flow_candidates"),
    ("decode_control_flow_range", "decode_ppc"),
])
def test_powerpc_vulkan_resume(vulkan, method, scan, monkeypatch) -> None:
    isa = create_isa("ppc64")
    image = _ImageBinary(bytes.fromhex("48000004") * 8)
    monkeypatch.setattr(isa, "_RANGE_CHUNK", 5)
    args = (image, 0, 32)
    if method.startswith("iter_"):
        args += ({0x48000004, *range(4, 33, 4)},)
    read = getattr(isa, method)
    # Book I B with LI=1, AA=LK=0. Each branch explicitly targets
    # the following word, even when it is just beyond the image.
    if method == "decode_control_flow_range":
        expected = [DecodedFlow(pc, 4, InstructionType.BRANCH, (Address.absolute(pc + 4),))
                    for pc in range(0, 32, 4)]
    else:
        expected = [(pc, 0x48000004 if method == "iter_pointer_references" else pc + 4)
                    for pc in range(0, 32, 4)]
    with patch.object(gpu, "available", lambda: False):
        assert list(read(*args)) == expected
    original = getattr(gpu.Device, scan)
    calls = []

    def fail_second(self, *args, **kwargs):
        calls.append(args[0])
        if len(calls) == 2:
            raise gpu.BackendError("injected PowerPC scan failure")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(gpu.Device, scan, fail_second)
    assert list(read(*args)) == expected
    assert len(calls) == 2
    calls.clear()
    with pytest.raises(gpu.BackendError, match="injected PowerPC scan failure"):
        with gpu.require_backend("vulkan"):
            list(read(*args))


@pytest.mark.parametrize("name", TARGETS)
def test_powerpc_vulkan_outline(vulkan, name, tmp_path, monkeypatch) -> None:
    site = assemble(tmp_path, name, "mflr 0\n" + _BODY + "\nmtlr 0\nblr")
    image = _ImageBinary(site * 3, 0x400000)
    up = Uplifter(name, image)
    for i in range(3):
        offset = i * len(site)
        up.uplift_function(Function(str(i), offset, image.base + offset, len(site)))
    index = outliner._build_instruction_index(list(up.function_map.values()), up.isa)
    with patch.object(gpu, "available", lambda: False):
        expected = list(outliner._find_indexed_matches(index, up.isa))
    assert expected
    original = gpu.OutlineMatcher.intersections
    launches = []

    def record(self, anchors, call_length):
        launches.append(call_length)
        return original(self, anchors, call_length)

    monkeypatch.setattr(outliner, "_GPU_MIN_SIGNATURES", 1)
    monkeypatch.setattr(gpu.OutlineMatcher, "intersections", record)
    with gpu.use_backend("vulkan", required=True):
        assert list(outliner._find_indexed_matches(index, up.isa)) == expected
    assert launches and set(launches) == {4}


@pytest.mark.parametrize("name", TARGETS)
def test_powerpc_vulkan_address_pairs(vulkan, name, tmp_path, monkeypatch) -> None:
    isa = create_isa(name)
    monkeypatch.setattr(isa, "_RANGE_CHUNK", 4)
    base = 0x400000
    pair = assemble(tmp_path, name, "lis 3,0x40\naddi 3,3,32")
    path = tmp_path / "pairs"
    path.write_bytes(pair * 2)
    image = RawBinary(path, [
        Region(base, 0, 4, 5), Region(base + 4, 4, 8, 5), Region(base + 16, 12, 4, 5),
    ])
    with gpu.require_backend("vulkan"):
        assert list(isa.iter_address_references(image, base, base + 4, {base + 32})) == [(base, base + 32)]
        assert list(isa.iter_address_references(image, base, base + 20, {base + 32})) == [(base + 4, base + 32)]


@pytest.mark.parametrize("firmware", ["ppc64"], indirect=True)
def test_powerpc_vulkan_required_failure(vulkan, firmware, tmp_path, monkeypatch, capsys) -> None:
    name, elf, xml, _, _, _ = firmware
    source, output, receipt = (tmp_path / part for part in ("test.re.c", "out", "receipt.yaml"))
    source.write_text("int @transform(int value) { return value + 1; }")
    output.write_bytes(b"existing image")
    receipt.write_bytes(b"existing receipt")

    def fail(*args, **kwargs):
        raise gpu.BackendError("injected PowerPC pointer failure")

    monkeypatch.setattr(gpu.Device, "scan_pointers", fail)
    assert recr.main([str(elf), str(xml), str(source), "--cc", shlex.join(compiler(name)), "--vulkan",
                      "-o", str(output), "-r", str(receipt)]) == 1
    assert "injected PowerPC pointer failure" in capsys.readouterr().err
    assert output.read_bytes() == b"existing image"
    assert receipt.read_bytes() == b"existing receipt"


def test_powerpc_vulkan_truncated_reads(vulkan) -> None:
    isa = create_isa("ppc64")
    image = _ImageBinary(bytes.fromhex("11223344480000"))
    with gpu.require_backend("vulkan"):
        assert list(isa.iter_pointer_references(image, 0, 7, {0x1122334448000000, 0x48000000})) == []
    with gpu.require_backend("vulkan"):
        assert list(isa.iter_control_flow_references(image, 4, 7, {4})) == []
    with gpu.require_backend("vulkan"):
        assert list(isa.decode_range(image, 4, 7)) == [None] * 3


def test_powerpc_vulkan_alignment(vulkan) -> None:
    image = _ImageBinary(bytes.fromhex("4800000448000004"))
    device = create_isa("ppc32").device(image)
    assert device is not None
    with pytest.raises(gpu.BackendError, match="word-aligned"):
        device.decode_ppc(1, 1, big_endian=True)
    with pytest.raises(gpu.BackendError, match="did not run"):
        with gpu.require_backend("vulkan"):
            assert device.decode_ppc(0, 0, big_endian=True) == b""
            assert device.scan_ppc_flow_candidates(1, 3, {8}, 4, big_endian=True) == []
    with gpu.require_backend("vulkan"):
        assert device.scan_ppc_flow_candidates(1, 4, {8}, 4, big_endian=True) == [(4, 0x48000004)]


def test_powerpc_vulkan_overlap(vulkan, monkeypatch) -> None:
    image = _ImageBinary(bytes.fromhex("4800000448000004"))
    monkeypatch.setattr(image, "mapped_segments", lambda: [(0, 0, 5, 5), (4, 4, 4, 4)])
    isa = create_isa("ppc32")
    assert list(isa.iter_control_flow_references(image, 0, 8, {4, 8})) == [(0, 4), (4, 8)]
    with pytest.raises(gpu.BackendError, match="overlapping image mappings"):
        with gpu.require_backend("vulkan"):
            list(isa.iter_control_flow_references(image, 0, 8, {4, 8}))


def test_powerpc_vulkan_prefixed_wrap(vulkan) -> None:
    isa = create_isa("ppc32")
    base = 0xfffffff8
    image = _ImageBinary(bytes.fromhex("0610000038800010"), base)
    with patch.object(gpu, "available", lambda: False):
        scalar = list(isa.iter_control_flow_references(image, base, base + 8, {0}))
    assert scalar == [(base, 0)]
    with gpu.require_backend("vulkan"):
        assert list(isa.iter_control_flow_references(image, base, base + 8, {0})) == scalar
