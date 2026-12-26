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
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import synthetic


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
    (out / "LOGS" / "history.data").write_text(
        synthetic.history_text(models[-1], surf_avg_omega=surf_omega),
        encoding="ascii",
    )
    if "--keep-artifacts" in argv:
        (out / "final.mod").write_text("synthetic final model\n")
    print(f"fake engine traced {argv[2]} models {first}-{models[-1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
