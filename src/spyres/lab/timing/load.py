# SPDX-License-Identifier: GPL-3.0-or-later
"""Machine-load check before timing (``I0.4``, ``#2214``).

A speed claim needs a quiet machine (``docs/design/spyres-engine-v030.md``,
section 5.4). Before each timed run the harness takes a
:class:`LoadSnapshot`:

- the load averages (``os.getloadavg``);
- free memory, ``MemAvailable`` of ``/proc/meminfo`` (MiB);
- the CPU use of every other process, measured over ``sample_s`` seconds
  from the ``utime + stime`` ticks of ``/proc/<pid>/stat``, in cores (CPU
  seconds per wall second), with the heaviest processes named.

:func:`assess` turns a snapshot into the reasons the machine is busy under
:class:`LoadLimits`; an empty list means quiet. The load average lags by
about a minute, so the sampled CPU use of other processes is the primary
test and the load average a second one.
"""

from __future__ import annotations

import dataclasses
import os
import pathlib
import time
from collections.abc import Iterable

_PROC = pathlib.Path("/proc")


@dataclasses.dataclass(frozen=True)
class ProcessLoad:
    """CPU use of one process over the sampling interval.

    Attributes:
        pid: Process id.
        name: Command name (``comm``).
        cpu_cores: CPU seconds per wall second over the interval (cores).
    """

    pid: int
    name: str
    cpu_cores: float


@dataclasses.dataclass(frozen=True)
class LoadSnapshot:
    """Machine load just before a timed run.

    Attributes:
        loadavg: 1-, 5- and 15-minute load averages.
        cpu_count: CPUs this process may run on.
        mem_available_mib: ``MemAvailable`` (MiB), or None if unknown.
        other_cpu_cores: Summed CPU use of all other processes (cores).
        heavy: Processes using at least ``LoadLimits.heavy_cores``, heaviest
            first.
        sample_s: Length of the CPU sampling interval (s).
    """

    loadavg: tuple[float, float, float]
    cpu_count: int
    mem_available_mib: float | None
    other_cpu_cores: float
    heavy: tuple[ProcessLoad, ...]
    sample_s: float

    def to_json(self) -> dict[str, object]:
        """Return the snapshot as a JSON-ready dictionary."""
        return {
            "loadavg": list(self.loadavg),
            "cpu_count": self.cpu_count,
            "mem_available_mib": self.mem_available_mib,
            "other_cpu_cores": self.other_cpu_cores,
            "heavy": [dataclasses.asdict(p) for p in self.heavy],
            "sample_s": self.sample_s,
        }


@dataclasses.dataclass(frozen=True)
class LoadLimits:
    """Thresholds above which the machine counts as busy.

    Attributes:
        max_other_cores: Most CPU use by other processes (cores).
        max_load_per_cpu: Most 1-minute load average per CPU.
        min_available_gib: Least ``MemAvailable`` (GiB); the frozen engine
            peaks at 2 to 4 GB on the canaries.
        heavy_cores: CPU use (cores) from which a process is named.
    """

    max_other_cores: float = 1.0
    max_load_per_cpu: float = 0.5
    min_available_gib: float = 6.0
    heavy_cores: float = 0.5


def assess(snap: LoadSnapshot, limits: LoadLimits) -> list[str]:
    """Return the reasons the machine is busy; empty when quiet.

    Args:
        snap: The load snapshot.
        limits: The thresholds.

    Returns:
        One human-readable reason per threshold exceeded.
    """
    reasons = []
    if snap.other_cpu_cores > limits.max_other_cores:
        names = ", ".join(
            f"{p.name}[{p.pid}] {p.cpu_cores:.2f}" for p in snap.heavy[:5]
        )
        reasons.append(
            f"other processes use {snap.other_cpu_cores:.2f} cores "
            f"(limit {limits.max_other_cores:.2f})"
            + (f": {names}" if names else "")
        )
    max_load = limits.max_load_per_cpu * snap.cpu_count
    if snap.loadavg[0] > max_load:
        reasons.append(
            f"1-minute load average {snap.loadavg[0]:.2f} "
            f"(limit {max_load:.2f})"
        )
    min_mib = limits.min_available_gib * 1024.0
    if snap.mem_available_mib is not None and snap.mem_available_mib < min_mib:
        reasons.append(
            f"available memory {snap.mem_available_mib / 1024.0:.1f} GiB "
            f"(limit {limits.min_available_gib:.1f} GiB)"
        )
    return reasons


def _cpu_ticks(proc: pathlib.Path) -> dict[int, tuple[str, int]]:
    """Return ``{pid: (comm, utime + stime ticks)}`` for every process."""
    out: dict[int, tuple[str, int]] = {}
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            text = (entry / "stat").read_text()
        except OSError:
            continue
        # comm is in parentheses and may hold spaces; fields follow it.
        lpar, rpar = text.find("("), text.rfind(")")
        if lpar < 0 or rpar < 0:
            continue
        fields = text[rpar + 2 :].split()
        # fields[0] is state (field 3); utime and stime are fields 14, 15.
        try:
            ticks = int(fields[11]) + int(fields[12])
        except (IndexError, ValueError):
            continue
        out[int(entry.name)] = (text[lpar + 1 : rpar], ticks)
    return out


def _mem_available_mib(proc: pathlib.Path) -> float | None:
    try:
        text = (proc / "meminfo").read_text()
    except OSError:
        return None
    for line in text.splitlines():
        if line.startswith("MemAvailable:"):
            return float(line.split()[1]) / 1024.0
    return None


def probe_load(
    sample_s: float = 1.0,
    *,
    limits: LoadLimits | None = None,
    exclude: Iterable[int] = (),
    proc: pathlib.Path = _PROC,
) -> LoadSnapshot:
    """Measure the machine load.

    Args:
        sample_s: CPU sampling interval (s).
        limits: Thresholds; only ``heavy_cores`` is used here.
        exclude: Process ids left out of the CPU sum (this process is
            always left out).
        proc: The ``/proc`` root (a fake tree in tests).

    Returns:
        The snapshot. Without ``/proc`` the CPU use reads as zero.
    """
    limits = limits or LoadLimits()
    skip = {os.getpid(), *exclude}
    hz = float(os.sysconf("SC_CLK_TCK"))
    have_proc = proc.is_dir()
    before = _cpu_ticks(proc) if have_proc else {}
    t0 = time.monotonic()
    time.sleep(sample_s)
    after = _cpu_ticks(proc) if have_proc else {}
    dt = max(time.monotonic() - t0, 1e-9)
    loads = []
    for pid, (name, ticks) in after.items():
        if pid in skip or pid not in before:
            continue
        cores = (ticks - before[pid][1]) / hz / dt
        if cores > 0.0:
            loads.append(ProcessLoad(pid, name, cores))
    loads.sort(key=lambda p: -p.cpu_cores)
    try:
        cpu_count = len(os.sched_getaffinity(0))
    except AttributeError:  # pragma: no cover - non-Linux
        cpu_count = os.cpu_count() or 1
    la = os.getloadavg()
    return LoadSnapshot(
        loadavg=(la[0], la[1], la[2]),
        cpu_count=cpu_count,
        mem_available_mib=_mem_available_mib(proc),
        other_cpu_cores=sum(p.cpu_cores for p in loads),
        heavy=tuple(p for p in loads if p.cpu_cores >= limits.heavy_cores),
        sample_s=dt,
    )


__all__ = [
    "LoadLimits",
    "LoadSnapshot",
    "ProcessLoad",
    "assess",
    "probe_load",
]
