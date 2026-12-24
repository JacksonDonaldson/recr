"""Run the CPU reference build for the recr accelerator comparisons."""

from __future__ import annotations

from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cache
import codezip
import gpu
import recr


if __name__ == "__main__":
    # Disallow cached raw compaction and CUDA even on CUDA-equipped hosts.
    with (
        patch.object(cache, "PERSISTENT", False),
        patch.object(codezip, "prepare_cuda", lambda: None),
        patch.object(gpu, "available", lambda: False),
    ):
        raise SystemExit(recr.main())
