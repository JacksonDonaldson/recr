"""Run the CPU reference build for the recr accelerator comparisons."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cache
import codezip
import gpu
import recr


if __name__ == "__main__":
    # Replaying a logged command without the runner's environment must
    # restart this wrapper so the child also disables CUDA.
    if "--cold-cache" in sys.argv and os.environ.get("_RECR_COLD_CACHE") != "1":
        with cache.cold_environment() as env:
            raise SystemExit(subprocess.run([sys.executable, *sys.argv], env=env).returncode)

    # Disallow cached raw compaction and CUDA even on CUDA-equipped hosts.
    cache.PERSISTENT = False
    codezip.prepare_cuda = lambda: None
    gpu.available = lambda: False
    raise SystemExit(recr.main())
