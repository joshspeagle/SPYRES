# SPDX-License-Identifier: GPL-3.0-or-later
"""Sampling profiles of the frozen engine for the ``v0.3.0`` lab (``I0.5``).

The frozen ``mesa-26.4.1`` engine is measured from outside only: ``samply``
samples it as a child process, from the start of a run or over a model
window it attaches to (:mod:`~spyres.lab.profile.runner`). The saved
profile is symbolicated through ``samply``'s own symbol server
(:mod:`~spyres.lab.profile.samply`) and folded into component buckets by a
symbol-to-component map (:mod:`~spyres.lab.profile.buckets`,
``benchmarks/v030/profile_map.toml``) whose buckets follow the engine's
``show_times`` timers. Each run writes ledger rows
(``spyres-exp-ledger/1``). Run it as
``python -m spyres.lab.profile run <suite> <case> --out-root DIR``
(:mod:`~spyres.lab.profile.cli`); ``#2215``.
"""

from __future__ import annotations
