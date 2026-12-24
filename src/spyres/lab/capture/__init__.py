# SPDX-License-Identifier: GPL-3.0-or-later
"""Capture of frozen-engine states for replay in the ``spyres`` engine.

``I0.9`` (``#2219``): runs the frozen ``mesa-26.4.1`` engine with its
existing diagnostic switches (the solver step dump, its Jacobian extra and
the history file), collects the outputs into a local snapshot directory and
writes a ``spyres-capture/1`` manifest with the SHA-256 of every file
(``docs/design/capture-v1.md``). The Rust crate ``spyres-next-capture``
loads snapshots into the new engine's ``State`` and block-tridiagonal
layout.

Modules: :mod:`~spyres.lab.capture.recipe` (targets and windows),
:mod:`~spyres.lab.capture.plan` (engine runs and switches),
:mod:`~spyres.lab.capture.runner` (execution and assembly),
:mod:`~spyres.lab.capture.stepdump` (streaming scan and filter),
:mod:`~spyres.lab.capture.manifest` (the manifest) and
:mod:`~spyres.lab.capture.cli` (``python -m spyres.lab.capture``).
"""

from __future__ import annotations
