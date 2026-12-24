# SPDX-License-Identifier: GPL-3.0-or-later
"""Timing harness for the ``v0.3.0`` lab (``I0.4``, ``#2214``).

The frozen ``mesa-26.4.1`` engine is measured from outside only: it runs
as a child process (``spyres trace`` by default, or the command in
``--engine-cmd`` or ``$SPYRES_LAB_ENGINE_CMD``) with every thread variable
pinned to 1 or 4, after a machine-load check, and the harness records wall
and CPU time and peak RSS (:mod:`~spyres.lab.timing.measure`), the
engine's own ``show_times`` timers and history-column totals
(:mod:`~spyres.lab.timing.outputs`), ledger rows per run
(:mod:`~spyres.lab.timing.harness`) and a JSON and Markdown record
(:mod:`~spyres.lab.timing.record`). Run it as
``python -m spyres.lab.timing <suite> <case> --out-root DIR``.

The new ``spyres`` engine is timed in process with native counters by
``spyres-lab time`` (crate ``spyres-next-lab``).
"""

from __future__ import annotations
