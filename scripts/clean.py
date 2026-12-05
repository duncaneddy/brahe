#!/usr/bin/env python3
"""Remove Python build artifacts. Backs `just clean`, which runs `cargo clean` first.

Deletes the dist/build/tool cache directories, every __pycache__ directory
outside .venv, and the compiled extension module in brahe/ (.so on Linux and
macOS, .pyd on Windows).
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIRS = ("dist", "build", ".ruff_cache", ".mypy_cache", ".pytest_cache")
SKIP_TOP_LEVEL = {".venv", ".git"}


def main() -> int:
    for name in CACHE_DIRS:
        shutil.rmtree(ROOT / name, ignore_errors=True)

    for dirpath, dirnames, _ in os.walk(ROOT):
        if Path(dirpath) == ROOT:
            dirnames[:] = [d for d in dirnames if d not in SKIP_TOP_LEVEL]
        if "__pycache__" in dirnames:
            shutil.rmtree(Path(dirpath) / "__pycache__", ignore_errors=True)
            dirnames.remove("__pycache__")

    for pattern in ("*.so", "*.pyd"):
        for path in (ROOT / "brahe").glob(pattern):
            path.unlink()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
