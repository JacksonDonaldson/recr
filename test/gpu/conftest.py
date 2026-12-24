"""Run the same parity checks on each requested compute backend."""

from __future__ import annotations

from collections.abc import Iterator
import shutil

import pytest

import gpu


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--gpu-backend", choices=("cuda", "vulkan"), action="append",
        help="select a backend for GPU parity tests (repeat for both)",
    )


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    if "gpu_backend" in metafunc.fixturenames:
        names = metafunc.config.getoption("gpu_backend") or ["cuda" if shutil.which("nvcc") else "vulkan"]
        metafunc.parametrize("gpu_backend", names, indirect=True)


@pytest.fixture
def gpu_backend(request: pytest.FixtureRequest) -> Iterator[str]:
    with gpu.use_backend(request.param):
        if gpu.device_name() is None:
            pytest.fail(f"{request.param} backend unavailable: {gpu.build_error()}", pytrace=False)
        yield request.param
