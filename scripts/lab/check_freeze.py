#!/usr/bin/env python3
"""Freeze guard for the `lab/v030` branch (`#2211`, rules file section 4).

The frozen `mesa-26.4.1` engine crates may change only on `main`, through
merged `frozen-fix` commits. On the lab branch they must therefore equal
the merge base with `main`: any commit on the lab side that touches a
frozen crate is an error. Run before every lab merge.

Usage:
    python scripts/lab/check_freeze.py [--main origin/main] [--head HEAD]

Exit status 0 when no frozen crate differs, 1 otherwise.
"""

from __future__ import annotations

import argparse
import pathlib
import re
import subprocess
import sys

RULES = pathlib.Path(".claude/rules/verification-and-governance.md")


def frozen_crates(rules_text: str) -> list[str]:
    """Return the frozen crate names listed in the rules file.

    Args:
        rules_text: Contents of the verification-and-governance rules file.

    Returns:
        Crate names from the "Frozen crates" bullet, in listed order.

    Raises:
        ValueError: If the bullet is missing or lists no crates.
    """
    for line in rules_text.splitlines():
        if line.startswith("- **Frozen crates**"):
            head = line.split("Their sources", 1)[0]
            names = re.findall(r"`(spyres-[a-z0-9-]+)`", head)
            if names:
                return names
    raise ValueError("no 'Frozen crates' bullet with crate names found")


def git(*args: str) -> str:
    """Run git and return stripped stdout, raising on failure."""
    out = subprocess.run(
        ["git", *args], check=True, capture_output=True, text=True
    )
    return out.stdout.strip()


def main() -> int:
    """Compare frozen crates between the merge base and the lab head."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--main", default="origin/main")
    ap.add_argument("--head", default="HEAD")
    args = ap.parse_args()
    crates = frozen_crates(RULES.read_text("utf-8"))
    base = git("merge-base", args.main, args.head)
    paths = [f"crates/{c}" for c in crates]
    changed = git("diff", "--name-only", base, args.head, "--", *paths)
    # Uncommitted edits and untracked files count too.
    worktree = git("diff", "--name-only", "HEAD", "--", *paths)
    untracked = git("ls-files", "--others", "--exclude-standard", "--", *paths)
    texts = (changed, worktree, untracked)
    bad = sorted({p for text in texts for p in text.splitlines()})
    if bad:
        print(
            f"freeze guard: {len(bad)} frozen-crate path(s) differ from "
            f"the merge base {base[:9]}:"
        )
        for p in bad:
            print(f"  {p}")
        return 1
    print(
        f"freeze guard: {len(crates)} frozen crates match the merge base "
        f"{base[:9]}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
