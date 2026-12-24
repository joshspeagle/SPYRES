# SPDX-License-Identifier: GPL-3.0-or-later
"""A stand-in for the frozen engine in the profile tests (``#2215``).

Called like ``spyres trace``: ``fake_engine.py <suite> <case> --out DIR
[--max-steps N] ...``. It writes ``DIR/LOGS/history.data`` (or
``DIR/binary_history.data`` for the binary suite) in MESA layout one row
per step, ``FAKE_STEP_S`` seconds apart (default 0), for ``FAKE_STEPS``
steps (default 5, or ``--max-steps``), then prints a ``show_times`` table.
It records its arguments in ``DIR/argv.json``.
"""

from __future__ import annotations

import json
import os
import pathlib
import sys
import time


def main(argv: list[str]) -> int:
    suite = argv[0]
    out = pathlib.Path(argv[argv.index("--out") + 1])
    steps = int(os.environ.get("FAKE_STEPS", "5"))
    if "--max-steps" in argv:
        steps = int(argv[argv.index("--max-steps") + 1])
    pause = float(os.environ.get("FAKE_STEP_S", "0"))
    out.mkdir(parents=True, exist_ok=True)
    (out / "argv.json").write_text(json.dumps(argv))
    if suite == "binary":
        path = out / "binary_history.data"
    else:
        (out / "LOGS").mkdir(exist_ok=True)
        path = out / "LOGS" / "history.data"
    with path.open("w") as fh:
        fh.write("1 2\nversion_number date\n1 x\n\n")
        fh.write("1 2 3\nmodel_number num_zones num_iters\n")
        fh.flush()
        for model in range(1, steps + 1):
            fh.write(f"{model} 100 {2 + model % 3}\n")
            fh.flush()
            time.sleep(pause)
    print(f"{'nz':>50}{100:>18}")
    print(f"{'total':>50}{2.0:9.3f}{1.0:9.3f}")
    print(f"{'eos':>50}{1.5:9.3f}{0.75:9.3f}")
    print(f"{'matrix':>50}{0.5:9.3f}{0.25:9.3f}")
    return int(os.environ.get("FAKE_EXIT", "0"))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
