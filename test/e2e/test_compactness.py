"""Check compactness thresholds and when verified results may raise them."""

from __future__ import annotations

import json
from pathlib import Path

from elftools.elf.elffile import ELFFile
import pytest

from isa import ISA_REGISTRY
from arm_pcre2 import PROFILES
import run_e2e
from test import mips_toolchain, powerpc_toolchain
from test.e2e import audit_outlining, compactness


@pytest.fixture
def minima(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "compactness.json"
    path.write_text("{}\n")
    monkeypatch.setattr(compactness, "MINIMA", path)
    return path


def test_committed_minima_cover_all_workloads() -> None:
    floors = json.loads(compactness.MINIMA.read_text())
    expected = {f"{name}/outline" for name in ISA_REGISTRY}
    expected.update(f"{name}/routes" for name in (*powerpc_toolchain.TARGETS, *mips_toolchain.TARGETS))
    expected.update(f"{name}/{binary}" for name in run_e2e.ARCHES for binary in run_e2e.BINARIES)
    expected.update(f"{name}/pcre2-firmware" for name in PROFILES)
    assert expected <= floors.keys()
    for key in expected:
        assert floors[key]
        for build, minimum in floors[key].items():
            assert len(bytes.fromhex(build)) == 32
            assert type(minimum) is int and minimum > 0


def test_input_id_ignores_debug_paths_but_separates_code(
    sample_elf: Path, tmp_path: Path, minima: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    original = compactness.input_id(sample_elf)
    with sample_elf.open("rb") as stream:
        elf = ELFFile(stream)
        debug = elf.get_section_by_name(".debug_info")["sh_offset"]
        text = elf.get_section_by_name(".text")["sh_offset"]
    binary = tmp_path / "other"
    contents = bytearray(sample_elf.read_bytes())
    contents[debug] ^= 1
    binary.write_bytes(contents)
    assert compactness.input_id(binary) == original
    contents[text] ^= 1
    binary.write_bytes(contents)
    other = compactness.input_id(binary)
    assert other != original

    key = "x86_64/pcre2test"
    minima.write_text(json.dumps({key: {original: 80}}))
    compactness.check_compactness({key: (binary, 50)}, raise_minima=False)
    assert "new build" in capsys.readouterr().err
    assert json.loads(minima.read_text()) == {key: {original: 80}}
    compactness.check_compactness({key: (binary, 50)}, raise_minima=True)
    assert json.loads(minima.read_text()) == {key: {original: 80, other: 50}}


def test_audit_warns_then_raises_only_selected_minima(
    sample_elf: Path, minima: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    build = compactness.input_id(sample_elf)
    floors = {"ppc32/outline": {build: 40}, "ppc64/outline": {build: 45}}
    minima.write_text(json.dumps(floors))
    monkeypatch.setattr(audit_outlining, "BUILD", minima.parent)
    for arch in ("ppc32", "ppc64"):
        directory = minima.parent / arch
        directory.mkdir()
        (directory / "original").write_bytes(sample_elf.read_bytes())

    def audit(arch: str) -> list[dict]:
        return [dict(family="small", unsafe=False, window_checks={}, net_bytes=value)
                for value in (20, 21)]

    monkeypatch.setattr(audit_outlining, "audit", audit)
    audit_outlining.main(["ppc32"])
    warning = capsys.readouterr().err
    assert "WARNING: ppc32/outline freed 41 bytes (+1)" in warning
    assert "Raise the minimum from 40 to 41 with --raise-minima" in warning
    assert json.loads(minima.read_text()) == floors

    with pytest.raises(SystemExit, match="ppc64/outline freed 41 bytes, minimum 45"):
        audit_outlining.main(["ppc32", "ppc64", "--raise-minima"])
    assert json.loads(minima.read_text()) == floors
    audit_outlining.main(["ppc32", "--raise-minima"])
    floors["ppc32/outline"][build] = 41
    assert json.loads(minima.read_text()) == floors
    audit_outlining.main(["ppc32"])
    assert not capsys.readouterr().err


@pytest.mark.parametrize("update", [False, True])
def test_pcre2_regression_cannot_be_offset_by_another_binary(
    minima: Path, sample_elf: Path, update: bool,
) -> None:
    build = compactness.input_id(sample_elf)
    floors = {f"x86/{name}": {build: 10} for name in run_e2e.BINARIES}
    minima.write_text(json.dumps(floors))
    before = minima.read_bytes()
    with pytest.raises(SystemExit, match="x86/pcre2grep freed 9 bytes, minimum 10"):
        compactness.check_compactness({
            "x86/pcre2test": (sample_elf, 20),
            "x86/pcre2grep": (sample_elf, 9),
        }, raise_minima=update)
    assert minima.read_bytes() == before


def test_pcre2_updates_both_minima_only_after_checking_the_rewrite(
    minima: Path, sample_elf: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(SystemExit) as error:
        run_e2e.main(["--baseline-only", "--raise-minima"])
    assert error.value.code == 2

    monkeypatch.setattr(run_e2e, "BUILD_ROOT", minima.parent)
    for name in ("_check_tools", "_checkout", "_build", "_run_check"):
        monkeypatch.setattr(run_e2e, name, lambda *args: None)
    monkeypatch.setattr(run_e2e, "_grep_corpus_baseline", lambda *_: (None, None))
    xml = Path(__file__).parents[1] / "fixtures/sample_ghidra.xml"
    monkeypatch.setattr(run_e2e, "_ghidra_export", lambda *args, **kwargs: xml)
    savings = {"pcre2test": 50, "pcre2grep": 30}
    monkeypatch.setattr(run_e2e, "_codezip_all", lambda *_, vulkan: {
        name: dict(freed_bytes=count, freed_ranges=1, mapped_bytes=100) for name, count in savings.items()
    })
    source = run_e2e._layout("x86_64").source
    source.mkdir(parents=True)
    for name in savings:
        (source / name).write_bytes(sample_elf.read_bytes())

    def fail_check(*args: object) -> None:
        raise SystemExit("incorrect output")

    monkeypatch.setattr(run_e2e, "_post_codezip_check", fail_check)
    with pytest.raises(SystemExit, match="incorrect output"):
        run_e2e.main(["--raise-minima"])
    assert minima.read_text() == "{}\n"

    monkeypatch.setattr(run_e2e, "_post_codezip_check", lambda *_: None)
    assert run_e2e.main(["--raise-minima"]) == 0
    build = compactness.input_id(sample_elf)
    assert json.loads(minima.read_text()) == {
        f"x86_64/{name}": {build: count} for name, count in savings.items()
    }
