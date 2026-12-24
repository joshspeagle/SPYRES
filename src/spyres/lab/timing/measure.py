# SPDX-License-Identifier: GPL-3.0-or-later
"""Measure an engine run from outside the process (``I0.4``, ``#2214``).

The frozen ``mesa-26.4.1`` engine may not carry added counters, so it is
timed as a child process:

- **Wall time**: ``time.perf_counter`` just before the child is started and
  just after ``os.wait4`` reaps it (s).
- **User and system CPU time**: the ``rusage`` that ``os.wait4`` returns
  for that one child. On Linux it covers the child and every descendant
  the child itself waited for. Per-child ``wait4`` is used rather than
  ``getrusage(RUSAGE_CHILDREN)``, whose totals and peak never reset
  between repeats.
- **Peak RSS** (KiB): ``ru_maxrss`` of the same ``rusage`` is the peak
  RSS of the largest single process in the child's tree, but Linux folds
  in the address space the child had before ``exec``, which is the
  harness's own (``fork`` copies it and ``vfork`` shares it). So
  ``ru_maxrss`` is exact only when it exceeds the harness's own peak
  (``VmHWM``) at launch, which holds for the frozen engine (gigabytes
  against tens of megabytes). Otherwise the peak is the largest ``VmHWM``
  sampled from ``/proc`` over the tree, a lower bound that misses growth
  in the last sampling interval. ``peak_rss_source`` says which was used.
- **Tree RSS**: the sampler thread also sums ``VmRSS`` over the child's
  process tree every ``sample_interval_s`` (KiB). It is a lower bound on
  the true peak of the tree (short spikes fall between samples) and a
  cross-check for engines that fan out into worker processes.

The child runs in its own session, so a timeout kills the whole process
group.
"""

from __future__ import annotations

import dataclasses
import os
import pathlib
import signal
import subprocess
import threading
import time
from collections.abc import Mapping, Sequence

#: Thread-count variables pinned for every timed run: the frozen engine's
#: rayon pool and its OpenMP-style counter (``OMP_NUM_THREADS``), plus the
#: BLAS and numerical-library caps.
THREAD_VARS = (
    "RAYON_NUM_THREADS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)

_PROC = pathlib.Path("/proc")


def pinned_env(
    threads: int, base: Mapping[str, str] | None = None
) -> dict[str, str]:
    """Return an environment with every thread variable set to ``threads``.

    Args:
        threads: Thread count (positive).
        base: Environment to start from; defaults to ``os.environ``.

    Returns:
        A new environment dictionary.

    Raises:
        ValueError: If ``threads`` is not positive.
    """
    if threads < 1:
        raise ValueError(f"thread count must be positive, got {threads}")
    env = dict(os.environ if base is None else base)
    for var in THREAD_VARS:
        env[var] = str(threads)
    return env


@dataclasses.dataclass(frozen=True)
class Measurement:
    """What one child run measured from outside.

    Attributes:
        wall_s: Wall time (s).
        user_s: User CPU time of the child tree (s).
        sys_s: System CPU time of the child tree (s).
        peak_rss_kib: Peak RSS of the largest process in the child tree
            (KiB); see the module notes.
        peak_rss_source: ``"rusage"`` when ``peak_rss_kib`` is the exact
            ``ru_maxrss``, ``"sampled"`` when it is the sampled ``VmHWM``.
        rusage_maxrss_kib: ``ru_maxrss`` as reported (KiB).
        launcher_peak_rss_kib: The harness's own ``VmHWM`` at launch (KiB),
            or None when ``/proc`` is unavailable.
        tree_peak_rss_kib: Largest sampled sum of ``VmRSS`` over the tree
            (KiB), or None when ``/proc`` is unavailable.
        returncode: Exit code, or minus the signal number.
        timed_out: Whether the harness killed the run at its timeout.
    """

    wall_s: float
    user_s: float
    sys_s: float
    peak_rss_kib: int
    peak_rss_source: str
    rusage_maxrss_kib: int
    launcher_peak_rss_kib: int | None
    tree_peak_rss_kib: int | None
    returncode: int
    timed_out: bool

    @property
    def cpu_s(self) -> float:
        """User plus system CPU time (s)."""
        return self.user_s + self.sys_s

    @property
    def exit_status(self) -> str:
        """The ledger ``exit_status``: ok, failed, timeout or killed."""
        if self.timed_out:
            return "timeout"
        if self.returncode < 0:
            return "killed"
        return "ok" if self.returncode == 0 else "failed"


def _children(pid: int, proc: pathlib.Path) -> list[int]:
    """Return the direct children of ``pid`` (all threads' lists)."""
    kids: list[int] = []
    try:
        tasks = list((proc / str(pid) / "task").iterdir())
    except OSError:
        return kids
    for task in tasks:
        try:
            kids.extend(int(k) for k in (task / "children").read_text().split())
        except (OSError, ValueError):
            continue
    return kids


def status_kib(pid: int | str, key: str, proc: pathlib.Path = _PROC) -> int:
    """Return a ``kB`` field of ``/proc/<pid>/status`` (KiB), else 0.

    Args:
        pid: Process id, or ``"self"``.
        key: Field name, such as ``VmRSS`` or ``VmHWM``.
        proc: The ``/proc`` root.

    Returns:
        The value; 0 when the process or the field is gone.
    """
    try:
        text = (proc / str(pid) / "status").read_text()
    except OSError:
        return 0
    for line in text.splitlines():
        if line.startswith(f"{key}:"):
            return int(line.split()[1])
    return 0


def tree_rss_kib(pid: int, proc: pathlib.Path = _PROC) -> tuple[int, int]:
    """Return the RSS of ``pid`` and its descendants (KiB).

    Args:
        pid: Root process id.
        proc: The ``/proc`` root.

    Returns:
        ``(sum of VmRSS, largest VmHWM)`` over the tree; processes that
        vanish while reading count as zero.
    """
    total, hwm, stack, seen = 0, 0, [pid], set()
    while stack:
        p = stack.pop()
        if p in seen:
            continue
        seen.add(p)
        total += status_kib(p, "VmRSS", proc)
        hwm = max(hwm, status_kib(p, "VmHWM", proc))
        stack.extend(_children(p, proc))
    return total, hwm


def run_measured(
    argv: Sequence[str],
    *,
    env: Mapping[str, str],
    cwd: pathlib.Path,
    stdout_path: pathlib.Path,
    stderr_path: pathlib.Path,
    timeout_s: float | None = None,
    sample_interval_s: float = 0.1,
) -> Measurement:
    """Run ``argv`` to completion and measure it from outside.

    Args:
        argv: Command and arguments.
        env: Child environment (see :func:`pinned_env`).
        cwd: Child working directory.
        stdout_path: File receiving the child's standard output.
        stderr_path: File receiving the child's standard error.
        timeout_s: Wall-clock limit (s); the process group is killed when
            it is reached. None for no limit.
        sample_interval_s: Tree-RSS sampling period (s).

    Returns:
        The measurement.

    Raises:
        OSError: If the command cannot be started.
    """
    have_proc = _PROC.is_dir()
    launcher_hwm = status_kib("self", "VmHWM") if have_proc else None
    peak = [0, 0]
    timed_out = threading.Event()
    done = threading.Event()
    with stdout_path.open("wb") as out, stderr_path.open("wb") as err:
        t0 = time.perf_counter()
        child = subprocess.Popen(
            list(argv),
            cwd=cwd,
            env=dict(env),
            stdout=out,
            stderr=err,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )

        def sample() -> None:
            while not done.wait(sample_interval_s):
                if have_proc:
                    rss, hwm = tree_rss_kib(child.pid)
                    peak[0] = max(peak[0], rss)
                    peak[1] = max(peak[1], hwm)
                if timeout_s is not None and (
                    time.perf_counter() - t0 > timeout_s
                ):
                    timed_out.set()
                    try:
                        os.killpg(child.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    return

        sampler = threading.Thread(target=sample, daemon=True)
        sampler.start()
        _, status, usage = os.wait4(child.pid, 0)
        wall = time.perf_counter() - t0
        done.set()
        sampler.join()
    child.returncode = os.waitstatus_to_exitcode(status)
    maxrss = int(usage.ru_maxrss)
    exact = launcher_hwm is None or maxrss > launcher_hwm
    return Measurement(
        wall_s=wall,
        user_s=usage.ru_utime,
        sys_s=usage.ru_stime,
        peak_rss_kib=maxrss if exact else peak[1],
        peak_rss_source="rusage" if exact else "sampled",
        rusage_maxrss_kib=maxrss,
        launcher_peak_rss_kib=launcher_hwm,
        tree_peak_rss_kib=peak[0] if have_proc else None,
        returncode=child.returncode,
        timed_out=timed_out.is_set(),
    )


__all__ = [
    "THREAD_VARS",
    "Measurement",
    "pinned_env",
    "run_measured",
    "status_kib",
    "tree_rss_kib",
]
