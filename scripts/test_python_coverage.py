#!/usr/bin/env python3
"""Run the Python tests with combined Python + Rust coverage.

Backs `just test-python` and mirrors the coverage job in
.github/workflows/test_python.yml: instrument the Rust extension with
cargo-llvm-cov, rebuild it with maturin, run pytest --cov, then write the Rust
coverage reports.

Every step after `cargo llvm-cov show-env` must run in the environment it
prints. A justfile recipe can only do that with shell-specific syntax (`eval`
in sh, `Invoke-Expression` in PowerShell), so the steps live here and run the
same way on Linux, macOS and Windows.

Extra arguments are passed through to pytest.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run(cmd: list[str], env: dict[str, str] | None = None) -> None:
    subprocess.run(cmd, check=True, env=env, cwd=ROOT)


def unquote(value: str) -> str:
    """Undo the quoting cargo-llvm-cov applies to `show-env` values."""
    if len(value) >= 2 and value[0] == value[-1] == "'":
        return value[1:-1].replace("'\\''", "'")
    if len(value) >= 2 and value[0] == value[-1] == '"':
        return value[1:-1].replace('\\"', '"')
    return value


def llvm_cov_env() -> dict[str, str]:
    """Parse the `export KEY=value` lines printed by `cargo llvm-cov show-env`."""
    out = subprocess.run(
        ["cargo", "llvm-cov", "show-env", "--export-prefix"],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        cwd=ROOT,
    ).stdout
    env: dict[str, str] = {}
    for line in out.splitlines():
        line = line.strip()
        line = line.removeprefix("export ")
        key, sep, value = line.partition("=")
        if sep and key:
            env[key] = unquote(value)
    return env


def main(pytest_args: list[str]) -> int:
    run(["cargo", "llvm-cov", "clean", "--workspace"])
    env = {**os.environ, **llvm_cov_env()}
    run(["uv", "pip", "install", "maturin", "--quiet"], env)
    run(
        [
            "uv",
            "run",
            "maturin",
            "develop",
            "--uv",
            "--features",
            "pyo3/extension-module",
        ],
        env,
    )
    run(
        [
            sys.executable,
            "-m",
            "pytest",
            "tests/",
            "-n",
            "auto",
            "--dist",
            "loadscope",
            "--cov=brahe",
            "--cov-report=html",
            "--cov-report=xml:python-coverage.xml",
            "--cov-report=term",
            *pytest_args,
        ],
        env,
    )
    run(
        [
            "cargo",
            "llvm-cov",
            "report",
            "--lcov",
            "--output-path",
            "python-rust-coverage.lcov",
        ],
        env,
    )
    run(["cargo", "llvm-cov", "report", "--html"], env)
    print()
    print("Coverage reports:")
    print("  Python HTML:  htmlcov/index.html")
    print("  Python XML:   python-coverage.xml")
    print("  Rust HTML:    target/llvm-cov/html/index.html")
    print("  Rust LCOV:    python-rust-coverage.lcov")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except subprocess.CalledProcessError as exc:
        sys.exit(exc.returncode)
