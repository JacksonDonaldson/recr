"""Run one ungraded recr usability trial in rootless Podman."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from threading import Timer
from time import monotonic
from typing import TextIO
from urllib.request import urlretrieve
import uuid

import firmware
import trail
from gateway import RequestUsage, gateway

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
TESTS = ROOT / "tests"
AGENTS = {
    "deepseek-flash": "deepseek/deepseek-v4.1-flash-1214",
    "hy-flash": "tencent/hy4.1-flash",
    "muse-ember": "meta/muse-ember-1.1",
    "mistral-nano": "mistralai/mistral-5-nano",
    "mistral-flash": "mistralai/mistral-5-flash",
    "solar-mini": "upstage/solar-mini-4-5",
    "mimo-flash": "xiaomi/mimo-v2.6-flash",
}
VERSION = "2.5.1"
DIGEST = "44fb9fb3de611c98ea42a1f5b5fc016952044f69afafd392b86f867b64291def"
HANDOFF = (
    "Use the local build of recr already on PATH.\n"
    "Leave the patched executable at ./patched and a build script or Makefile so I can redo it."
)


def client() -> Path:
    cache = ROOT / ".cache"
    cache.mkdir(exist_ok=True)
    binary = cache / f"opencode-{VERSION}"
    if not binary.exists():
        with TemporaryDirectory(dir=cache) as tmp:
            archive = Path(tmp) / "opencode.tar.gz"
            urlretrieve(f"https://github.com/anomalyco/opencode/releases/download/v{VERSION}/opencode-linux-x64.tar.gz",
                        archive)
            if hashlib.sha256(archive.read_bytes()).hexdigest() != DIGEST:
                raise ValueError("OpenCode archive checksum mismatch")
            target = Path(tmp) / "opencode"
            with tarfile.open(archive) as package, target.open("wb") as out:
                shutil.copyfileobj(package.extractfile("opencode"), out)
            target.chmod(0o755)
            target.replace(binary)
    return binary


def podman(*args: str) -> str:
    return subprocess.check_output(["podman", *args], text=True).strip()


def trial_image() -> str:
    """Reuse cached tool layers and pin this trial to the resulting image ID."""
    return podman(
        "build", "--quiet", "--layers", "--pull=missing", "--target", "trial", "--tag", "localhost/recr-usability",
        str(ROOT / "image"),
    )


def bundle_recr(run: Path) -> Path:
    """Build the working tree with fresh setuptools output, even for same-version edits."""
    repo = ROOT.parent
    exclude = shutil.ignore_patterns(".*", "*.egg-info", "build", "dist", "venv", "test", "usability_testing")

    def ignore(directory: str, names: list[str]) -> set[str]:
        skipped = {"__pycache__"}
        if Path(directory) == repo:
            skipped.update(exclude(directory, names))
        return skipped

    with TemporaryDirectory(dir=run) as tmp:
        source = shutil.copytree(repo, Path(tmp) / "source", symlinks=True, ignore=ignore)
        subprocess.run(
            [sys.executable, "-m", "pip", "--disable-pip-version-check", "wheel",
             "--quiet", "--no-deps", "--wheel-dir", str(run), "."],
            cwd=source, check=True,
        )
    wheel, = run.glob("recr-*.whl")
    return wheel


def install_recr(container: str, wheel: Path) -> str:
    guest = f"/tmp/{wheel.name}"
    podman("cp", str(wheel), f"{container}:{guest}")
    podman("exec", container, "python3", "-m", "venv", "/opt/recr")
    podman("exec", container, "/opt/recr/bin/pip", "install", "--quiet", guest)
    podman("exec", container, "ln", "-s", "/opt/recr/bin/recr", "/usr/local/bin/recr")
    return podman("exec", container, "recr", "--version")


def default_arch(task: Path) -> str:
    return trail.DEFAULT if task.name == "trail" else firmware.DEFAULT


def build(task: Path, arch: str | None = None, *, builder: str | None = None) -> list[Path]:
    arch = arch or default_arch(task)
    arm = task.name in firmware.TASKS
    options = []
    if arm:
        staging = firmware.staging(task, arch)
        options.append(f"ARCH={arch}")
    elif task.name == "trail":
        staging = trail.staging(arch)
        options.append(f"ARCH={arch}")
        if builder:
            options.append(f"IMAGE={builder}")
    else:
        staging = task / "build"
    subprocess.run(["make", "-C", str(task), *options], check=True)
    inputs = sorted(staging.iterdir())
    filename = "firmware.bin" if arm else task.name
    expected = [] if task.name == "wordcount" else [staging / filename]
    if inputs != expected or any(p.is_symlink() or not p.is_file() for p in inputs):
        raise ValueError(f"Unexpected build contents in {staging}")
    return inputs


def collect(container: str, run: Path) -> None:
    workspace = run / "workspace"
    workspace.mkdir()
    podman("cp", f"{container}:/work/.", str(workspace))
    patched = workspace / "patched"
    if not patched.is_symlink() and patched.is_file():
        shutil.copyfile(patched, run / "patched")


def log_events(lines: TextIO, run: Path, token: str) -> bool:
    """Record OpenCode's public events and a readable timeline of the attempt."""
    failed = False
    with (
        (run / "events.jsonl").open("w") as events,
        (run / "activity.log").open("w") as activity,
    ):
        for line in lines:
            try:
                event = json.loads(line.replace(token, "[redacted]"))
            except json.JSONDecodeError:
                continue
            kind = event.get("type")
            if kind not in {"text", "tool_use", "step_start", "step_finish", "error", "summary", "reasoning"}:
                continue
            failed |= kind == "error"
            part = event.get("part", {})
            part.pop("providerMetadata", None)
            print(json.dumps(event, ensure_ascii=False), file=events, flush=True)
            if kind == "tool_use":
                state = part.get("state", {})
                args = state.get("input", {})
                detail = args.get("query") or args.get("description") or state.get("title") or ""
                message = f"{part.get('tool')} [{state.get('status')}] {detail}"
                if state.get("error"):
                    message += f"\n{state['error']}"
                if args.get("command"):
                    message += f"\n$ {args['command']}"
            elif kind == "error":
                message = str(event.get("error"))
            elif kind in ("reasoning", "summary"):
                message = part.get("text") or event.get("summary", "")
                if not message:
                    continue
                message = f"OpenCode [{kind}] {message}"
            elif kind == "text":
                message = part.get("text", "")
            else:
                continue
            print(f"[{event.get('timestamp')}] {message}", file=activity, flush=True)
    return failed


def execute(container: str, run: Path, model: str, prompt: str, timeout: int, port: int, token: str) -> str:
    config = {
        "providers": {"openrouter": {
            "settings": {"baseURL": f"http://127.0.0.1:{port}/api/v1"},
            "models": {model: {}},
        }},
        # Fresh, unattended sessions cannot answer the provider selection prompt.
        "websearch": {"provider": "tinyfish"},
        "permissions": [{"action": "websearch", "resource": "*", "effect": "allow"}],
    }
    cmd = [
        "podman", "exec", "-w", "/work", "-e", f"OPENROUTER_API_KEY={token}",
        "-e", f"OPENCODE_CONFIG_CONTENT={json.dumps(config)}", container,
        "/opencode", "run", "--standalone", "--auto", "--thinking", "--format", "json",
        "--model", f"openrouter/{model}", prompt,
    ]
    timed_out = False

    def stop() -> None:
        nonlocal timed_out
        timed_out = True
        podman("kill", container)

    timer = Timer(timeout, stop)
    timer.start()
    try:
        with (run / "stderr.log").open("w") as stderr:
            with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=stderr, text=True, errors="replace") as proc:
                failed = log_events(proc.stdout, run, token)
                failed |= proc.wait() != 0
    finally:
        timer.cancel()
        timer.join()
    if timed_out:
        return "timeout"
    return "error" if failed else "finished"


def trial_prompt(task: Path, arch: str) -> str:
    prompt = (task / "prompt.txt").read_text().strip()
    if task.name in firmware.TASKS:
        prompt = prompt.format(cpu=firmware.TARGETS[arch][0], qemu=shlex.join(firmware.qemu(arch)))
    elif task.name == "trail":
        prompt = prompt.format(arch=arch, command=shlex.join(trail.TARGETS[arch].command("trail")))
    return prompt + "\n" + HANDOFF


def trial(agent: str, task: Path, timeout: int, key: str, *, arch: str | None = None) -> Path:
    if podman("info", "--format", "{{.Host.Security.Rootless}}") != "true":
        raise RuntimeError("Use rootless Podman")
    model = AGENTS[agent]
    arch = arch or default_arch(task)
    prompt = trial_prompt(task, arch)
    # Parallel trials share the staged executables, client download and image tag.
    cache = ROOT / ".cache"
    cache.mkdir(exist_ok=True)
    with (cache / "setup.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        builder = trail.image() if task.name == "trail" else None
        staged = build(task, arch, builder=builder)
        executable = client()
        image = builder or trial_image()
        now = datetime.now(timezone.utc)
        started = monotonic()
        name = f"{now:%Y%m%dT%H%M%SZ}-{agent}-{task.name}-{uuid.uuid4().hex[:8]}"
        run = RUNS / name
        run.mkdir(parents=True, mode=0o700)
        # A forced rebuild in the next trial can replace the staged files.
        (run / "inputs").mkdir()
        inputs = [Path(shutil.copy2(path, run / "inputs")) for path in staged]
    print(run, flush=True)
    record = {
        "test": task.name, "agent": agent, "model": model, "opencode": VERSION, "image": image,
        "prompt": prompt, "started": now.isoformat(), "timeout_seconds": timeout,
        "inputs": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
        "status": "setup_error",
    }
    if task.name in firmware.TASKS or task.name == "trail":
        record["arch"] = arch
    manifest = run / "run.json"
    manifest.write_text(json.dumps(record, indent=2))
    requests: list[RequestUsage] = []
    try:
        wheel = bundle_recr(run)
        record["recr_sha256"] = hashlib.sha256(wheel.read_bytes()).hexdigest()
        with gateway(model, key, requests) as (port, token):
            container = podman(
                "create", "--name", name, "--security-opt=no-new-privileges",
                "--network", f"pasta:-T,{port}", "--memory=6g", "--cpus=2", "--pids-limit=512",
                image, "sleep", "infinity",
            )
            try:
                podman("start", container)
                record["recr_version"] = install_recr(container, wheel)
                podman("exec", container, "mkdir", "/work")
                podman("cp", str(executable), f"{container}:/opencode")
                for path in inputs:
                    podman("cp", str(path), f"{container}:/work/{path.name}")
                record["status"] = "interrupted"
                try:
                    record["status"] = execute(container, run, model, prompt, timeout, port, token)
                finally:
                    podman("stop", "-t", "0", container)
                    collect(container, run)
            finally:
                podman("rm", "-f", container)
    finally:
        record["ended"] = datetime.now(timezone.utc).isoformat()
        record["duration_seconds"] = monotonic() - started
        counts = [request.total_tokens for request in requests]
        record["total_tokens"] = sum(count for count in counts if count is not None)
        record["total_cost"] = float(sum(request.cost for request in requests if request.cost is not None))
        record["requests_without_usage"] = counts.count(None)
        record["output_saved"] = (run / "patched").is_file()
        manifest.write_text(json.dumps(record, indent=2) + "\n")
    return run


def api_key() -> str:
    # Keep any inherited key out of child processes.
    fallback = os.environ.pop("OPENROUTER_API_KEY", "").strip()
    path = ROOT / ".env"
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            name, _, value = line.partition("=")
            if name.strip().removeprefix("export ").strip() == "OPENROUTER_API_KEY":
                fields = shlex.split(value, comments=True)
                if len(fields) > 1:
                    raise ValueError("Expected a single OPENROUTER_API_KEY value in .env")
                return (fields[0].strip() if fields else "") or fallback
    return fallback


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent", choices=AGENTS, default="deepseek-flash")
    parser.add_argument("--test", choices=sorted(p.parent.name for p in TESTS.glob("*/prompt.txt")), required=True)
    parser.add_argument("--arch", choices=sorted(firmware.TARGETS.keys() | trail.TARGETS.keys()),
                        help="trail (default x86_64) or Zephyr firmware (default cortex_m3) target")
    parser.add_argument("--timeout", type=int, default=1800, metavar="SECONDS")
    args = parser.parse_args()
    if args.arch and args.test in firmware.TASKS and args.arch not in firmware.TARGETS:
        parser.error(f"{args.arch} is not a Zephyr firmware target")
    if args.arch and args.test not in firmware.TASKS and args.test != "trail":
        parser.error("--arch only applies to trail and the Zephyr firmware trials")
    if args.timeout < 1:
        parser.error("--timeout must be positive")
    try:
        key = api_key()
    except ValueError as exc:
        parser.error(f"Invalid usability_testing/.env: {exc}")
    if not key:
        parser.error("set OPENROUTER_API_KEY in usability_testing/.env or the host environment")
    run = trial(args.agent, TESTS / args.test, args.timeout, key, arch=args.arch)
    return int(json.loads((run / "run.json").read_text())["status"] != "finished")


if __name__ == "__main__":
    raise SystemExit(main())
