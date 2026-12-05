#!/usr/bin/env python3
"""Set the workspace version in Cargo.toml and mirror it into CITATION.cff.

Backs `just set-version`, which refreshes Cargo.lock afterwards. Cargo.toml's
[workspace.package] version is the single source of truth: the brahe and
brahe-py crates inherit it via `version.workspace = true`.

Both files are checked before either is written, and their line endings are
preserved.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def substitute(path: Path, pattern: str, repl: str, flags: int, what: str) -> bytes:
    """Return the file's new contents with the first match of pattern replaced."""
    raw = path.read_bytes().decode("utf-8")
    newline = "\r\n" if "\r\n" in raw else "\n"
    text = raw.replace("\r\n", "\n")
    new, count = re.subn(pattern, repl, text, count=1, flags=flags)
    if count == 0:
        raise SystemExit(f"error: could not find {what} in {path.name}")
    return new.replace("\n", newline).encode("utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", help="new version, MAJOR.MINOR.PATCH")
    version = parser.parse_args().version

    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version):
        print(
            f"error: version must be MAJOR.MINOR.PATCH (got '{version}')",
            file=sys.stderr,
        )
        return 1

    cargo = ROOT / "Cargo.toml"
    citation = ROOT / "CITATION.cff"
    updates = {
        cargo: substitute(
            cargo,
            r'(\[workspace\.package\][^\[]*?\nversion = )"[^"]+"',
            rf'\g<1>"{version}"',
            re.DOTALL,
            "[workspace.package] version",
        ),
        citation: substitute(
            citation,
            r'(?m)^version: ".*"$',
            f'version: "{version}"',
            0,
            "version field",
        ),
    }
    for path, contents in updates.items():
        path.write_bytes(contents)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
