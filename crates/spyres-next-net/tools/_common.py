"""Shared paths and the write-or-check step of the generators (#2228)."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
FROZEN = ROOT / "crates" / "spyres-net" / "src"
SRC = ROOT / "crates" / "spyres-next-net" / "src"


def formatted(text: str) -> str:
    """Formats Rust source as `cargo fmt` does, so both checks agree."""
    cmd = ["rustfmt", "--edition", "2021", "--config-path", str(ROOT), "--emit", "stdout"]
    return subprocess.run(cmd, input=text, capture_output=True, text=True, check=True).stdout


def emit(out: Path, text: str, check: bool) -> int:
    """Writes `text` to `out`, or with `check` compares it byte for byte.

    Returns the process exit status (1 when the check finds a difference).
    """
    if check:
        if out.read_bytes() != text.encode():
            print(f"{out.relative_to(ROOT)} differs from the generator output", file=sys.stderr)
            return 1
        return 0
    out.write_bytes(text.encode())
    return 0


def main(out: Path, generate, doc: str) -> None:
    """Command line: write the file, or `--check` it."""
    import argparse

    ap = argparse.ArgumentParser(description=doc)
    ap.add_argument("--check", action="store_true", help="compare with the committed file instead of writing it")
    sys.exit(emit(out, formatted(generate()), ap.parse_args().check))
