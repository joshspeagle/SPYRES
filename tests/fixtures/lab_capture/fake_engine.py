# SPDX-License-Identifier: GPL-3.0-or-later
"""Stand-in for the frozen engine's ``spyres`` command in capture tests.

Answers ``--version`` and ``trace star <case> --out DIR ...`` the way the
real command does for the capture's purposes: it reads the step-dump
switches from the environment, appends a synthetic dump of the window to
``SPYRES_STEPDUMP``, writes ``DIR/LOGS/history.data`` up to the window's
last model, and with ``--keep-artifacts`` a ``final.mod``.
"""

from __future__ import annotations

import os
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import synthetic


def _profiles_enabled(argv: list[str]) -> bool:
    if "--mesa-dir" not in argv:
        return False
    mesa_dir = pathlib.Path(argv[argv.index("--mesa-dir") + 1])
    case_dir = mesa_dir / argv[1] / "test_suite" / argv[2]
    if not case_dir.is_dir():
        return False
    pat = re.compile(r"^\s*profile_interval\s*=\s*1\s*(?:!.*)?$", re.MULTILINE)
    for p in case_dir.glob("inlist*"):
        if p.is_file() and pat.search(
            p.read_text(encoding="utf-8", errors="replace")
        ):
            return True
    return False


def main(argv: list[str]) -> int:
    """Runs the stand-in; returns the exit status."""
    if argv == ["--version"]:
        print("0.2.0 (upstream: synthetic)")
        return 0
    if len(argv) < 3 or argv[0] != "trace" or "--out" not in argv:
        print(f"fake engine: unsupported arguments {argv}", file=sys.stderr)
        return 2
    out = pathlib.Path(argv[argv.index("--out") + 1])
    first = int(os.environ["SPYRES_STEPDUMP_FIRST"])
    steps = int(os.environ["SPYRES_STEPDUMP_STEPS"])
    models = list(range(first, first + steps))
    lines = synthetic.dump_lines(
        models,
        every_call=bool(os.environ.get("SPYRES_STEPDUMP_EVERY_CALL")),
        jacobian=bool(os.environ.get("SPYRES_STEPDUMP_XTRA_JAC_ZONES")),
        retry_model=models[-1] if len(models) > 1 else None,
    )
    with open(os.environ["SPYRES_STEPDUMP"], "a", encoding="ascii") as fh:
        fh.write("\n".join(lines) + "\n")
    (out / "LOGS").mkdir(parents=True, exist_ok=True)
    surf_omega = float(os.environ.get("SPYRES_FAKE_SURF_AVG_OMEGA", "0.0"))
    profiles_on = _profiles_enabled(argv)
    has_flag = "--write-profiles" in argv
    if profiles_on and not has_flag:
        print(
            "fake engine: profiled run missing --write-profiles",
            file=sys.stderr,
        )
        return 2
    if not profiles_on and has_flag:
        print(
            "fake engine: baseline run got --write-profiles",
            file=sys.stderr,
        )
        return 2
    hist_text = synthetic.history_text(models[-1], surf_avg_omega=surf_omega)
    if profiles_on and os.environ.get("SPYRES_FAKE_PROFILE_MUTATES_HISTORY"):
        hist_text += "! mutated by profile run\n"
    (out / "LOGS" / "history.data").write_text(hist_text, encoding="ascii")
    if profiles_on:
        (out / "LOGS" / "profiles.index").write_text(
            f"   1\n   {models[-1]}   1   1\n",
            encoding="ascii",
        )
        (out / "LOGS" / "profile1.data").write_text(
            f"   1\nmodel_number\n{models[-1]}\n",
            encoding="ascii",
        )
    if "--keep-artifacts" in argv:
        (out / "final.mod").write_text("synthetic final model\n")
    print(f"fake engine traced {argv[2]} models {first}-{models[-1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
