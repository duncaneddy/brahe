#!/usr/bin/env python3
"""Regenerate the CHANGELOG.md entry for an upcoming release.

Backs `just generate-changelog`. Fills in the defaults, then runs
scripts/generate_release_notes.py:

- version: the first `version = "..."` line in Cargo.toml
- previous tag: `git describe --tags --abbrev=0`
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def cargo_version() -> str:
    for line in (ROOT / "Cargo.toml").read_text(encoding="utf-8").splitlines():
        if line.startswith("version = "):
            return re.sub(r'version = "(.*)"', r"\1", line)
    raise SystemExit("error: could not find a version line in Cargo.toml")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--version", default="", help="release version (default: from Cargo.toml)"
    )
    parser.add_argument(
        "--prev-tag", default="", help="previous release tag (default: latest git tag)"
    )
    args = parser.parse_args()

    version = args.version
    if not version:
        version = cargo_version()
        print(f"Using version from Cargo.toml: {version}")

    prev_tag = args.prev_tag
    if not prev_tag:
        prev_tag = subprocess.run(
            ["git", "describe", "--tags", "--abbrev=0"],
            check=True,
            stdout=subprocess.PIPE,
            text=True,
            cwd=ROOT,
        ).stdout.strip()
        print(f"Using previous tag from git: {prev_tag}")

    if shutil.which("gh") is None:
        print("error: gh CLI is required (https://cli.github.com/)", file=sys.stderr)
        return 1

    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "generate_release_notes.py"),
            "--version",
            version,
            "--prev-tag",
            prev_tag,
            "--changelog",
            "CHANGELOG.md",
        ],
        check=True,
        cwd=ROOT,
    )
    print(f"CHANGELOG.md updated for v{version}. Review the diff, then commit and tag.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except subprocess.CalledProcessError as exc:
        sys.exit(exc.returncode)
