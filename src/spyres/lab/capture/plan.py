# SPDX-License-Identifier: GPL-3.0-or-later
"""Planning of frozen-engine capture runs (``#2219``).

Each recipe window becomes one ``spyres trace`` run of the frozen engine
with the step-dump switches set so that the dump opens at the window's
first model, covers its models, and stops the run once the window is
complete. Every switch used here exists in the frozen code:
``SPYRES_STEPDUMP`` and its ``_FIRST``, ``_STEPS``, ``_STAGE``,
``_OCCURRENCE``, ``_NSTARS`` and ``_EVERY_CALL`` selectors are read in
``spyres-star/src/io/stepdump.rs``, and ``SPYRES_STEPDUMP_XTRA_JAC_ZONES``
in ``spyres-star/src/solver/henyey.rs``.

With ``SPYRES_STEPDUMP_STAGE`` set, the frozen step loop stops after the
window (``stop_after_window`` in ``stage_stepper.rs``), so a window late in
a part costs the steps up to it and no more.
"""

from __future__ import annotations

import dataclasses
import os
import pathlib
import shlex

from spyres.lab.capture.recipe import Target, Window

ENGINE_CMD_ENV = "SPYRES_LAB_ENGINE_CMD"
"""Environment variable with the frozen engine's command (shell words)."""

CAPTURE_DIR_ENV = "SPYRES_LAB_CAPTURE_DIR"
"""Environment variable with the root of local snapshot directories."""

DEFAULT_ENGINE_CMD = "spyres"
"""Engine command when neither ``--engine-cmd`` nor the variable is set."""

DEFAULT_CAPTURE_DIR = ".spyres-lab/captures"
"""Snapshot root (relative to the working directory) by default; the
repository's ``.gitignore`` excludes ``.spyres-lab/``."""

STEPDUMP_RAW = "stepdump.raw.txt"
"""Name of the engine's unfiltered dump inside a snapshot directory."""

STEPDUMP = "stepdump.txt"
"""Name of the step dump the manifest lists."""

TRACE_DIR = "trace"
"""Subdirectory receiving the ``spyres trace`` output."""


@dataclasses.dataclass(frozen=True)
class Run:
    """One planned frozen-engine run.

    Attributes:
        target: The recipe target.
        window: The window.
        snapshot_dir: Directory the snapshot is written to.
        argv: Full command line.
        env: Variables added to the environment.
    """

    target: Target
    window: Window
    snapshot_dir: pathlib.Path
    argv: tuple[str, ...]
    env: dict[str, str]

    def describe(self) -> str:
        """Returns a shell-like rendering of the run for ``plan`` output."""
        env = " ".join(f"{k}={shlex.quote(v)}" for k, v in self.env.items())
        cmd = " ".join(shlex.quote(a) for a in self.argv)
        return f"{env} {cmd}"


def engine_command(flag: str | None) -> list[str]:
    """Resolves the engine command.

    Args:
        flag: ``--engine-cmd`` value, or ``None``.

    Returns:
        The command split into words: the flag, else
        :data:`ENGINE_CMD_ENV`, else :data:`DEFAULT_ENGINE_CMD`.

    Raises:
        ValueError: If the resolved command is empty.
    """
    raw = flag if flag is not None else os.environ.get(ENGINE_CMD_ENV)
    words = shlex.split(raw if raw else DEFAULT_ENGINE_CMD)
    if not words:
        raise ValueError("empty engine command")
    return words


def capture_root(flag: str | None) -> pathlib.Path:
    """Resolves the snapshot root: flag, else variable, else default."""
    raw = flag if flag is not None else os.environ.get(CAPTURE_DIR_ENV)
    return pathlib.Path(raw if raw else DEFAULT_CAPTURE_DIR)


def snapshot_dir(
    root: pathlib.Path, target: Target, window: Window
) -> pathlib.Path:
    """Snapshot directory of a window: ``root/suite/case/p<part>_<label>``."""
    return root / target.suite / target.case / f"p{target.part}_{window.label}"


def stepdump_env(
    target: Target, window: Window, dump_path: pathlib.Path
) -> dict[str, str]:
    """The step-dump switches for a window.

    Args:
        target: The target.
        window: The window.
        dump_path: File the engine appends the dump to.

    Returns:
        Variable to value, in a fixed order.
    """
    env = {
        "SPYRES_STEPDUMP": str(dump_path),
        "SPYRES_STEPDUMP_FIRST": str(window.first),
        "SPYRES_STEPDUMP_STEPS": str(len(window.models)),
    }
    if not window.until_termination:
        stage_sel = 1 if target.single_stage else target.part
        env["SPYRES_STEPDUMP_STAGE"] = str(stage_sel)
    env["SPYRES_STEPDUMP_OCCURRENCE"] = str(window.occurrence)
    env["SPYRES_STEPDUMP_NSTARS"] = str(target.nstars)
    if window.every_call:
        env["SPYRES_STEPDUMP_EVERY_CALL"] = "1"
    if window.jacobian_zones:
        env["SPYRES_STEPDUMP_XTRA_JAC_ZONES"] = window.jacobian_zones
    return env


def plan_run(
    target: Target,
    window: Window,
    root: pathlib.Path,
    engine_cmd: list[str],
    *,
    mesa_dir: str | None = None,
    timeout_sec: float | None = None,
    max_rss_gb: float | None = None,
) -> Run:
    """Plans the run of one window.

    Args:
        target: The target.
        window: One of its windows.
        root: Snapshot root.
        engine_cmd: Engine command words.
        mesa_dir: ``--mesa-dir`` passed to ``spyres trace``, if any.
        timeout_sec: ``--timeout-sec`` passed through, if any.
        max_rss_gb: ``--max-rss-gb`` passed through, if any.

    Returns:
        The run.
    """
    sdir = snapshot_dir(root, target, window)
    argv = [
        *engine_cmd,
        "trace",
        target.suite,
        target.case,
        "--out",
        str(sdir / TRACE_DIR),
        "--numerics-mode",
        "strict",
    ]
    if target.full_stages:
        argv.append("--full-stages")
    if target.single_stage:
        argv += ["--stage-inlist", target.part_inlist]
    if window.artifacts:
        argv.append("--keep-artifacts")
    if mesa_dir is not None:
        argv += ["--mesa-dir", mesa_dir]
    if timeout_sec is not None:
        argv += ["--timeout-sec", str(timeout_sec)]
    if max_rss_gb is not None:
        argv += ["--max-rss-gb", str(max_rss_gb)]
    return Run(
        target=target,
        window=window,
        snapshot_dir=sdir,
        argv=tuple(argv),
        env=stepdump_env(target, window, sdir / STEPDUMP_RAW),
    )
