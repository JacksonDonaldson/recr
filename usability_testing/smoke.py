"""Opt-in infrastructure checks with real Podman and OpenCode, using a fake model."""

from __future__ import annotations

from decimal import Decimal
from functools import partial
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import Request, urlopen
from zipfile import ZipFile

import pytest

import check_counts
import firmware
import gateway
import run
import trail

DEEPSEEK = "deepseek/deepseek-v4.1-flash-1214"


class Reply(io.BytesIO):
    status = 200
    headers = {"Content-Type": "text/event-stream"}


def fake_model(
    request: Request, timeout: int, *, model: str = DEEPSEEK, search: bool = False,
) -> Reply:
    assert request.get_header("Authorization") == "Bearer test-only"
    data = json.loads(request.data)
    assert data["model"] == model
    call = data.get("tools") and not any(m["role"] == "tool" for m in data["messages"])
    command = "ls -A > initial; recr --docs all > guide; cp /usr/bin/wc patched; echo hello > build.sh"
    tool = {
        "index": 0, "id": "smoke", "type": "function",
        "function": {"name": "shell", "arguments": json.dumps({"command": command, "description": "Save output"})},
    }

    if search:
        tool["function"] = {
            "name": "websearch", "arguments": json.dumps({"query": "GNU coreutils wc manual"}),
        }

    def chunk(delta: dict, finish: str | None = None) -> str:
        payload = {
            "id": "chatcmpl-123", "object": "chat.completion.chunk", "model": data["model"], "created": 1,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }
        if finish:
            payload["usage"] = {
                "prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120, "cost": 0.0001,
                "prompt_tokens_details": {"cached_tokens": 40},
                "completion_tokens_details": {"reasoning_tokens": 5},
            }
        return "data: " + json.dumps(payload) + "\n\n"

    return Reply((
        chunk({"role": "assistant"})
        + chunk({"reasoning": "Smoke test display block."})
        + chunk({"tool_calls": [tool]} if call else {"content": "Smoke test finished."})
        + chunk({}, "tool_calls" if call else "stop")
        + "data: [DONE]\n\n"
    ).encode())


@pytest.mark.parametrize("newline", [b"\n", b"\r\n"], ids=["lf", "crlf"])
def test_gateway_usage(monkeypatch: pytest.MonkeyPatch, newline: bytes) -> None:
    stream = (
        b'data: {"usage": null}\n\n'
        b'data: {"usage": {"total_tokens": 12, "cost": 0.001}}\n\n'
        b'data: {"usage": {"cost": 0.002}}\n\n'
        b'data: {"usage": {"total_tokens": 18}}\n\n'
        b'data: [DONE]\n\n'
    )
    multiline = (
        b'data: {"usage":\n'
        b': keep-alive\n'
        b'data:{"total_tokens": 7, "cost": 0.25}}\n\n'
        # A newline inside a number or a blank line between fragments invalidates the report.
        b'data: {"usage": {"total_tokens": 1\n'
        b'data:2}}\n\n'
        b'data: {"usage":\n\n'
        b'data: {"total_tokens": 99, "cost": 1}}\n\n'
        b'data: [DONE]\n\n'
    ).replace(b"\n", newline)
    body = b'{"usage": {"total_tokens": 7, "cost": 0}}'
    plain = Reply(body)
    plain.headers = {"Content-Type": "application/json"}
    replies = iter([Reply(stream), Reply(multiline), plain, Reply(b"data: [DONE]\n\n")])
    monkeypatch.setattr(gateway, "urlopen", lambda request, timeout: next(replies))
    requests = []
    with gateway.gateway("model", "test-only", requests) as (port, token):
        for expected in (stream, multiline, body, b"data: [DONE]\n\n"):
            request = Request(
                f"http://127.0.0.1:{port}/api/v1/chat/completions", b'{"model":"model"}',
                {"Authorization": f"Bearer {token}"},
            )
            with urlopen(request) as response:
                assert response.read() == expected
    assert [(request.total_tokens, request.cost) for request in requests] == [
        (18, Decimal("0.002")), (7, Decimal("0.25")), (7, 0), (None, None),
    ]


@pytest.mark.parametrize("goals", [
    ["temperature"], ["trail"], ["cortex-m3"], ["cortex-m3-counts"], ["mistral-nano"], ["all"], ["wordcount", "hy-flash"],
])
def test_make_selection(goals: list[str]) -> None:
    commands = subprocess.check_output(
        ["make", "--no-print-directory", "-n", *goals, f"PYTHON={sys.executable}"], cwd=run.ROOT, text=True,
    )
    expected = [
        f"{sys.executable} run.py --agent {agent} --test {task.parent.name}"
        for task in run.TESTS.glob("*/prompt.txt") for agent in run.AGENTS
        if "all" in goals or agent in goals or task.parent.name in goals
    ]
    assert sorted(commands.splitlines()) == sorted(expected)


def test_make_parallel_failure(tmp_path: Path) -> None:
    task = tmp_path / "tests" / "sample"
    task.mkdir(parents=True)
    (task / "prompt.txt").touch()
    (tmp_path / "run.py").write_text("""
from pathlib import Path
import sys
import time

AGENTS = ["first", "second", "third", "fourth", "fifth"]
if __name__ == "__main__":
    agent = sys.argv[2]
    Path(agent + ".started").touch()
    deadline = time.monotonic() + 5
    while len(list(Path().glob("*.started"))) < 2:
        assert time.monotonic() < deadline, "Trials ran serially"
        time.sleep(0.01)
    Path(agent + ".finished").touch()
    sys.exit(agent == "first")
""")
    result = subprocess.run(
        ["make", "-f", str(run.ROOT / "Makefile"), "sample", f"PYTHON={sys.executable}"], cwd=tmp_path,
    )
    assert result.returncode != 0
    assert len(list(tmp_path.glob("*.finished"))) == 5


def test_trial_image() -> None:
    image = run.trial_image()
    assert image == run.trial_image()
    packages = (
        "binutils", "binutils-arm-none-eabi", "ca-certificates", "curl", "gcc", "gcc-arm-none-eabi", "gcc-aarch64-linux-gnu",
        "gdb", "libc6-dev", "libnewlib-arm-none-eabi", "qemu-system-arm",
        "make", "openjdk-25-jdk-headless", "python3", "python3-pip", "python3-venv", "unzip", "xz-utils",
    )
    status = run.podman(
        "run", "--rm", "--network=none", image, "sh", "-ec",
        'if command -v recr; then exit 1; fi\n'
        'dpkg-query -W -f=\'${Status}\\n\' "$@"', "sh", *packages,
    )
    assert status.splitlines() == ["install ok installed"] * len(packages)


@pytest.mark.parametrize("arch", firmware.TARGETS)
def test_zephyr_console(arch: str) -> None:
    task = run.TESTS / "cortex-m3-counts"
    binary, = run.build(task, arch)
    assert binary.name == "firmware.bin"
    assert binary.stat().st_size >= 256 * 1024
    for name in firmware.TASKS:
        prompt = run.trial_prompt(run.TESTS / name, arch)
        assert firmware.TARGETS[arch][0] in prompt
        assert " ".join(firmware.qemu(arch)) in prompt
    if arch == firmware.DEFAULT:
        ping, = run.build(run.TESTS / "cortex-m3")
        assert binary.read_bytes() == ping.read_bytes()
    firmware.check_console(run.trial_image(), arch, binary.read_bytes(), [
        ("version", "Zephyr version 3.7.0"), ("demo ping Ada", "pong"),
        *check_counts.cases(patched=False),
    ])


def test_counts_rejects_unmodified_firmware() -> None:
    binary, = run.build(run.TESTS / "cortex-m3-counts")
    original = binary.read_bytes()
    with pytest.raises(ValueError, match="size differs"):
        check_counts.check_entries(original, original[:-1], firmware.DEFAULT)
    with pytest.raises(ValueError, match="handler entry is unchanged"):
        check_counts.check_entries(original, original, firmware.DEFAULT)
    with pytest.raises(ValueError, match="dynamic show.*Vega uses=0"):
        firmware.check_console(run.trial_image(), firmware.DEFAULT, original, check_counts.cases(patched=True))


def test_counts_requires_each_entry(monkeypatch: pytest.MonkeyPatch) -> None:
    original = bytes(16)
    offsets = {"add": 0, "remove": 4, "execute": 8, "show": 12}
    info = {"sha256": hashlib.sha256(original).hexdigest(), "offsets": offsets}
    monkeypatch.setattr(subprocess, "check_output", lambda cmd: json.dumps(info).encode())
    patched = bytes([1] * 16)
    check_counts.check_entries(original, patched, firmware.DEFAULT)
    for name, start in offsets.items():
        partial = patched[:start] + original[start:start + 4] + patched[start + 4:]
        with pytest.raises(ValueError, match=f"{name} handler entry is unchanged"):
            check_counts.check_entries(original, partial, firmware.DEFAULT)
    with pytest.raises(ValueError, match="builder does not match"):
        check_counts.check_entries(patched, original, firmware.DEFAULT)


def test_counts_saved_input(tmp_path: Path) -> None:
    binary = tmp_path / "patched"
    source = tmp_path / "inputs" / "firmware.bin"
    source.parent.mkdir()
    source.write_bytes(b"original")
    (tmp_path / "run.json").write_text(json.dumps({
        "test": "cortex-m3-counts", "arch": "cortex_m4f",
        "inputs": {"firmware.bin": hashlib.sha256(b"original").hexdigest()},
    }))
    assert check_counts.original_image(binary, None) == ("cortex_m4f", b"original")
    with pytest.raises(ValueError, match="arch differs"):
        check_counts.original_image(binary, "cortex_m4")
    source.write_bytes(b"changed")
    with pytest.raises(ValueError, match="saved firmware"):
        check_counts.original_image(binary, None)


def test_arch_requires_supported_task(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(sys, "argv", ["run.py", "--test", "temperature", "--arch", "cortex_m7"])
    with pytest.raises(SystemExit, match="2"):
        run.main()
    assert "--arch only applies" in capsys.readouterr().err
    monkeypatch.setattr(sys, "argv", ["run.py", "--test", "cortex-m3", "--arch", "ppc64"])
    with pytest.raises(SystemExit):
        run.main()
    assert "not a Zephyr firmware target" in capsys.readouterr().err


def test_trail_stages_only_the_binary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(trail, "TASK", tmp_path / "trail")
    trail.TASK.mkdir()
    (trail.TASK / "Makefile").write_text(
        'all:\n\ttest "$(ARCH)" = x86_64\n\tmkdir -p build\n\ttouch build/trail\n'
    )
    assert run.build(trail.TASK) == [trail.TASK / "build/trail"]
    (trail.TASK / "build/trail.xml").touch()
    with pytest.raises(ValueError, match="Unexpected build contents"):
        run.build(trail.TASK)


def test_bundle_uses_working_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = tmp_path / "repo"
    output = repo / "usability_testing/runs/trial"
    output.mkdir(parents=True)
    (repo / "pyproject.toml").write_bytes((run.ROOT.parent / "pyproject.toml").read_bytes())
    (repo / "README.md").write_text("Local checkout")
    (repo / "recr.py").write_text('__version__ = "1"\n')
    (repo / "isa/test").mkdir(parents=True)
    (repo / "isa/__init__.py").touch()
    (repo / "isa/test/__init__.py").write_text("# local edit")
    (repo / "build/lib").mkdir(parents=True)
    (repo / "build/lib/removed.py").touch()
    monkeypatch.setattr(run, "ROOT", repo / "usability_testing")
    with ZipFile(run.bundle_recr(output)) as package:
        assert package.read("isa/test/__init__.py") == b"# local edit"
        assert "removed.py" not in package.namelist()


def test_invalid_wheel_aborts_trial(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken_bundle(directory: Path) -> Path:
        wheel = directory / "recr-1-py3-none-any.whl"
        wheel.write_bytes(b"invalid wheel")
        return wheel

    monkeypatch.setattr(run, "bundle_recr", broken_bundle)
    monkeypatch.setattr(run, "RUNS", tmp_path)
    monkeypatch.setattr(gateway, "urlopen", fake_model)
    with pytest.raises(subprocess.CalledProcessError, match="pip.*install"):
        run.trial("deepseek-flash", run.TESTS / "wordcount", 60, "test-only")
    result, = tmp_path.iterdir()
    record = json.loads((result / "run.json").read_text())
    assert record["status"] == "setup_error"
    assert not (result / "events.jsonl").exists()
    assert not run.podman("ps", "-aq", "--filter", f"name={result.name}")


def test_headless_ghidra() -> None:
    log = run.podman(
        "run", "--rm", "--network=none", "--memory=6g", "--cpus=2", run.trial_image(), "sh", "-ec",
        'test -x "$JAVA_HOME/bin/javac"\n'
        'grep -Fxq "application.version=12.2" "$GHIDRA_HOME/Ghidra/application.properties"\n'
        'analyzeHeadless /tmp smoke -import /usr/bin/wc -deleteProject 2>&1',
    )
    assert "REPORT: Analysis succeeded for file:" in log, log


def test_activity_includes_display_events(tmp_path: Path) -> None:
    events = [
        {"type": "reasoning", "timestamp": 10, "part": {"text": "First line.\nSecond line."}},
        {"type": "tool_use", "timestamp": 11, "part": {"tool": "shell", "state": {"status": "completed"}}},
        {"type": "summary", "timestamp": 12, "summary": "Finished."},
    ]
    stream = io.StringIO("".join(json.dumps(event) + "\n" for event in events))
    assert not run.log_events(stream, tmp_path, "dummy-token")
    assert [line.rstrip() for line in (tmp_path / "activity.log").read_text().splitlines()] == [
        "[10] OpenCode [reasoning] First line.",
        "Second line.",
        "[11] shell [completed]",
        "[12] OpenCode [summary] Finished.",
    ]
    assert not (tmp_path / "thinking.log").exists()


@pytest.mark.parametrize("task, agent, model", [
    ("wordcount", "deepseek-flash", DEEPSEEK),
    ("temperature", "deepseek-flash", DEEPSEEK),
    ("scoreboard", "deepseek-flash", DEEPSEEK),
    ("trail", "deepseek-flash", DEEPSEEK),
    ("cortex-m3", "deepseek-flash", DEEPSEEK),
    ("cortex-m3-counts", "deepseek-flash", DEEPSEEK),
    ("wordcount", "hy-flash", "tencent/hy4.1-flash"),
    ("wordcount", "muse-ember", "meta/muse-ember-1.1"),
    ("wordcount", "mistral-nano", "mistralai/mistral-5-nano"),
    ("wordcount", "mistral-flash", "mistralai/mistral-5-flash"),
    ("wordcount", "solar-mini", "upstage/solar-mini-4-5"),
    ("wordcount", "mimo-flash", "xiaomi/mimo-v2.6-flash"),
])
def test_sandbox(task: str, agent: str, model: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gateway, "urlopen", partial(fake_model, model=model))
    monkeypatch.setattr(run, "RUNS", tmp_path)
    monkeypatch.setattr(run, "api_key", lambda: "test-only")
    args = ["run.py", "--test", task, "--timeout", "60"]
    arch = {"cortex-m3-counts": "armv7a_mixed", "trail": "riscv32"}.get(task, firmware.DEFAULT)
    if arch != firmware.DEFAULT:
        args.extend(["--arch", arch])
    if agent != "deepseek-flash" or task != "wordcount":
        args.extend(["--agent", agent])
    monkeypatch.setattr(sys, "argv", args)
    assert run.main() == 0
    result, = tmp_path.iterdir()
    record = json.loads((result / "run.json").read_text())
    assert record["agent"] == agent
    assert record["model"] == model
    assert record["status"] == "finished"
    assert record["total_tokens"] == 360  # Conversation title, tool call and final response.
    assert record["total_cost"] == 0.0003
    assert list(record).index("total_cost") == list(record).index("total_tokens") + 1
    assert record["requests_without_usage"] == 0
    assert record["duration_seconds"] > 0
    inputs = result / "inputs"
    expected = [] if task == "wordcount" else [task]
    staging = run.TESTS / task / "build"
    if task in firmware.TASKS:
        assert record["arch"] == arch
        assert " ".join(firmware.qemu(arch)) in record["prompt"]
        expected = ["firmware.bin"]
        staging = firmware.staging(run.TESTS / task, arch)
    elif task == "trail":
        assert record["arch"] == arch
        assert "qemu-riscv32 ./trail" in record["prompt"]
        assert ".xml" not in record["prompt"]
        staging = trail.staging(arch)
    assert sorted(p.name for p in inputs.iterdir()) == expected
    assert record["inputs"] == {name: hashlib.sha256((inputs / name).read_bytes()).hexdigest() for name in expected}
    for name in expected:
        assert not (inputs / name).samefile(staging / name)
        assert (result / "workspace" / name).read_bytes() == (inputs / name).read_bytes()
    wheel, = result.glob("recr-*.whl")
    assert wheel.name.startswith(f"recr-{record['recr_version']}-")
    assert record["recr_sha256"] == hashlib.sha256(wheel.read_bytes()).hexdigest()
    with ZipFile(wheel) as package:
        for name in ("recr.py", "recompiler/faq.md", "recompiler/assembly_patches.md"):
            assert package.read(name) == (run.ROOT.parent / name).read_bytes()
        assert not any(name.startswith(("usability_testing/", "test/")) for name in package.namelist())
    workspace = result / "workspace"
    assert not (result / "workspace.tar").exists()
    names = (workspace / "initial").read_text().splitlines()
    assert sorted(names) == sorted(["initial", *expected])
    guide = (workspace / "guide").read_bytes()
    assert guide.startswith((run.ROOT.parent / "recompiler/faq.md").read_bytes())
    assert b"\n## Direct assembly patches\n" in guide and b".option pic0" in guide
    assert (workspace / "build.sh").read_bytes() == b"hello\n"
    assert (workspace / "patched").read_bytes() == (result / "patched").read_bytes()
    activity = (result / "activity.log").read_text()
    assert "cp /usr/bin/wc" in activity and "Smoke test finished." in activity
    assert not (result / "thinking.log").exists()
    assert "Smoke test display block." in activity
    assert "test-only" not in (result / "events.jsonl").read_text()


def test_timeout_keeps_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def slow_model(request: Request, timeout: int) -> Reply:
        time.sleep(5)
        return fake_model(request, timeout)

    monkeypatch.setattr(gateway, "urlopen", slow_model)
    monkeypatch.setattr(run, "RUNS", tmp_path)
    result = run.trial("deepseek-flash", run.TESTS / "wordcount", 1, "test-only")
    record = json.loads((result / "run.json").read_text())
    assert record["status"] == "timeout"
    assert record["duration_seconds"] >= 1
    assert record["total_tokens"] == 0
    assert record["total_cost"] == 0
    assert (result / "workspace").is_dir()


@pytest.mark.parametrize("contents, expected", [
    (None, "shell-key"),
    ("OPENROUTER_API_KEY=", "shell-key"),
    ("OPENROUTER_API_KEY=file-key", "file-key"),
    ('# comment\nexport OPENROUTER_API_KEY = "file-key" # comment', "file-key"),
])
def test_api_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, contents: str | None, expected: str) -> None:
    monkeypatch.setattr(run, "ROOT", tmp_path)
    monkeypatch.setenv("OPENROUTER_API_KEY", "shell-key")
    if contents is not None:
        (tmp_path / ".env").write_text(contents)
    assert run.api_key() == expected
    assert "OPENROUTER_API_KEY" not in run.os.environ


def test_websearch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise a real public search without calling OpenRouter."""
    monkeypatch.setattr(gateway, "urlopen", partial(fake_model, search=True))
    monkeypatch.setattr(run, "RUNS", tmp_path)
    result = run.trial("deepseek-flash", run.TESTS / "wordcount", 60, "test-only")
    events = [json.loads(line) for line in (result / "events.jsonl").read_text().splitlines()]
    search, = [e["part"]["state"] for e in events if e.get("part", {}).get("tool") == "websearch"]
    assert search["status"] == "completed", search.get("error")
    assert "https://" in search["output"]
    assert "GNU coreutils wc manual" in (result / "activity.log").read_text()
