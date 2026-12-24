# SPDX-License-Identifier: GPL-3.0-or-later
"""A stand-in for the frozen engine in the timing-harness tests (``#2214``).

Called as ``fake_engine.py <suite> <case> --out DIR [--max-steps N] ...``
like ``spyres trace``. It sleeps, spins and allocates for a set time and
size, records the thread variables it was given in ``DIR/env.json``,
writes ``DIR/LOGS/history.data`` in MESA layout, and prints a
``show_times`` table and the run summary line. Behaviour is set by
environment variables:

- ``FAKE_SLEEP_S`` (default 0.15) and ``FAKE_SPIN_S`` (default 0.05): wall
  time spent sleeping and spinning (s);
- ``FAKE_ALLOC_MIB`` (default 40): memory written and held (MiB);
- ``FAKE_STEPS`` (default 5, or ``--max-steps``): history rows;
- ``FAKE_EXIT`` (default 0): exit status.
"""

from __future__ import annotations

import json
import os
import pathlib
import sys
import time

THREAD_VARS = (
    "RAYON_NUM_THREADS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def main(argv: list[str]) -> int:
    suite, case = argv[0], argv[1]
    out = pathlib.Path(argv[argv.index("--out") + 1])
    steps = int(os.environ.get("FAKE_STEPS", "5"))
    if "--max-steps" in argv:
        steps = int(argv[argv.index("--max-steps") + 1])
    held = b"\x01" * (int(os.environ.get("FAKE_ALLOC_MIB", "40")) << 20)
    time.sleep(float(os.environ.get("FAKE_SLEEP_S", "0.15")))
    t_end = time.perf_counter() + float(os.environ.get("FAKE_SPIN_S", "0.05"))
    spins = 0
    while time.perf_counter() < t_end:
        spins += 1
    (out / "env.json").write_text(
        json.dumps(
            {
                "argv": argv,
                "suite": suite,
                "case": case,
                "threads": {v: os.environ.get(v) for v in THREAD_VARS},
            }
        )
    )
    logs = out / "LOGS"
    logs.mkdir()
    names = [
        "model_number",
        "num_zones",
        "star_age",
        "num_retries",
        "num_iters",
    ]
    lines = [
        "  1  2",
        "  version_number  compiler",
        '  "r26.4.1"  "fake"',
        "",
        "  " + "  ".join(str(i + 1) for i in range(len(names))),
        "  " + "  ".join(names),
    ]
    for k in range(1, steps + 1):
        # zones 100 + k, iterations k + 2, one retry at step 2.
        retries = 0 if k < 2 else 1
        lines.append(
            f"  {k}  {100 + k}  {k:.16E}".replace("E", "D")
            + f"  {retries}  {k + 2}"
        )
    (logs / "history.data").write_text("\n".join(lines) + "\n")
    print("some engine chatter 12")
    print(f"{'nz':>50}{100 + steps:>18}")
    print(f"{'total_num_solver_iterations':>50}{42:>18}")
    print(f"{'basic.net species':>50}{8:>18}")
    print()
    print(f"{'threads':>50}{int(os.environ.get('OMP_NUM_THREADS', '0')):>18}")
    print()
    print()
    for name, s in (("total", 1.5), ("net", 1.0), ("eos", 0.4), ("mlt", 0.1)):
        print(f"{name:>50}{s:9.3f}{s / 1.5:9.3f}")
        if name == "total":
            print()
    print()
    print(
        f"{'runtime (minutes), retries, steps':>50}{0.01:12.2f}{1:10d}"
        f"{steps:10d}"
    )
    sys.stdout.flush()
    del held
    return int(os.environ.get("FAKE_EXIT", "0"))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
