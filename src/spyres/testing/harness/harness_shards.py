# SPDX-License-Identifier: GPL-3.0-or-later
"""Split a harness campaign into shards and merge the shard reports.

A full strict campaign runs every manifest case once. Strict mode is
bit-identical across machines and thread counts, so the cases can run on
several machines at once and the per-case results can be combined into one
case table and one baseline candidate afterwards. Only the outcomes cut off
by a time or memory budget depend on the machine.

Each shard writes the usual ``--json-out`` report with a ``run`` block that
records the shard, the run settings and the plan of every shard;
:func:`merge_shard_payloads` checks that the shards agree on the settings and
reports the cases of a shard that sent no report, or of cases a shard never
started, as untested (``#640``).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import Any

from spyres.testing.harness import case_manifest

__all__ = [
    "PER_SHARD_KEYS",
    "RUN_SETTING_KEYS",
    "SOLO_SHARD_SEC",
    "MergedShards",
    "merge_shard_payloads",
    "parse_shard",
    "plan_shards",
    "shard_entries",
]

#: A case whose weight (its MESA 26.4.1 wall time, ``s``) exceeds this runs
#: on a shard of its own (``#640``).
SOLO_SHARD_SEC = 3600.0

#: Keys of a report's ``run`` block that must agree across shards.
RUN_SETTING_KEYS: tuple[str, ...] = (
    "numerics_mode",
    "max_steps",
    "allow_unsupported_controls",
    "via_config",
    "timeout_sec",
    "short_budget_sec",
    "max_rss_gb",
    "budget_from_baseline",
    "case_budgets",
    "mesa_step_factor",
    "early_stop_on_divergence",
    "stop_on_excess_steps",
    "enforce_step_counts",
    "compare_artifacts",
    "photo_restart_check",
    "photo_restart_only",
    "strict_headers",
    "step_cap_factor",
    "no_reference_timeout_sec",
    "rust_extras",
    "shard_plan",
)

#: Keys of a report's ``run`` block that each shard sets for itself and that
#: are kept per shard: every runner (and a retry) computes its own deadline
#: from its own setup time (``#640``).
PER_SHARD_KEYS: tuple[str, ...] = ("deadline_sec",)


def parse_shard(raw: str) -> tuple[int, int]:
    """Parse a ``"I/N"`` shard specification.

    Args:
        raw: Shard text, with ``1 <= I <= N``.

    Returns:
        ``(index, count)`` with a 1-based ``index``.

    Raises:
        ValueError: If ``raw`` is not of the form ``I/N`` with
            ``1 <= I <= N``.
    """
    parts = raw.split("/")
    if len(parts) != 2 or not all(p.strip().isdigit() for p in parts):
        raise ValueError(f"shard must be 'I/N', got {raw!r}")
    index, count = int(parts[0]), int(parts[1])
    if not 1 <= index <= count:
        raise ValueError(f"shard index must satisfy 1 <= I <= N, got {raw!r}")
    return index, count


def plan_shards(
    entries: list[case_manifest.CaseManifestEntry],
    count: int,
    costly: frozenset[tuple[str, str]] = frozenset(),
    weights: Mapping[tuple[str, str], float] | None = None,
    solo_sec: float | None = None,
) -> list[list[case_manifest.CaseManifestEntry]]:
    """Assign every entry to a shard.

    With ``weights`` the entries are packed by weight. When ``solo_sec`` is
    given, each entry heavier than it gets a shard of its own, heaviest
    first on the lowest shard indices. The remaining entries are packed
    heaviest first, each onto the remaining shard with the smallest total so
    far (lowest index on a tie), which keeps the heaviest shard close to the
    mean. An entry without a weight counts as the largest weight of the
    entries that share shards, so an unlisted case is never assumed cheap.

    Without ``weights`` the entries are ordered with the ``costly`` cases
    (those expected to run to their time or memory budget) first, each group
    in its input order, and dealt round-robin to the shards, so every shard
    gets a near-equal share of the costly cases. Either way the assignment
    depends only on the inputs.

    Args:
        entries: Selected entries in manifest order.
        count: Number of shards.
        costly: ``(suite, case)`` keys dealt out first (ignored when
            ``weights`` is given).
        weights: Optional cost per ``(suite, case)``, such as MESA's wall
            time in seconds (``s``).
        solo_sec: Weight above which an entry runs alone (needs
            ``weights``).

    Returns:
        ``count`` lists, the entries of shards ``1..count`` in manifest
        order.

    Raises:
        ValueError: If ``count < 1`` or the solo entries leave no shard for
            the others.
    """
    if count < 1:
        raise ValueError(f"shard count must be at least 1, got {count}")
    slot_of: dict[tuple[str, str], int] = {}
    if weights:
        # An unlisted entry counts as the heaviest entry that shares shards,
        # so it is never assumed cheap and never given a shard of its own.
        heaviest = max(
            (w for w in weights.values() if solo_sec is None or w <= solo_sec),
            default=max(weights.values()),
        )
        cost = {e.key: weights.get(e.key, heaviest) for e in entries}
        by_cost = sorted(entries, key=lambda e: (-cost[e.key], e.key))
        solo = [
            e
            for e in by_cost
            if solo_sec is not None and cost[e.key] > solo_sec
        ]
        solo_keys = {e.key for e in solo}
        rest = [e for e in by_cost if e.key not in solo_keys]
        if len(solo) > count or (rest and len(solo) == count):
            raise ValueError(
                f"{len(solo)} cases need a shard of their own and "
                f"{len(rest)} others remain, but there are only {count} "
                "shards"
            )
        for slot, e in enumerate(solo):
            slot_of[e.key] = slot
        load = [0.0] * count
        free = range(len(solo), count)
        for e in rest:
            slot = min(free, key=lambda i: (load[i], i))
            load[slot] += cost[e.key]
            slot_of[e.key] = slot
    else:
        ordered = [e for e in entries if e.key in costly] + [
            e for e in entries if e.key not in costly
        ]
        for pos, e in enumerate(ordered):
            slot_of[e.key] = pos % count
    return [[e for e in entries if slot_of[e.key] == i] for i in range(count)]


def shard_entries(
    entries: list[case_manifest.CaseManifestEntry],
    index: int,
    count: int,
    costly: frozenset[tuple[str, str]] = frozenset(),
    weights: Mapping[tuple[str, str], float] | None = None,
    solo_sec: float | None = None,
) -> list[case_manifest.CaseManifestEntry]:
    """Select the entries one shard runs (see :func:`plan_shards`).

    Args:
        entries: Selected entries in manifest order.
        index: 1-based shard index.
        count: Number of shards.
        costly: ``(suite, case)`` keys dealt out first (without weights).
        weights: Optional cost per ``(suite, case)`` in seconds (``s``).
        solo_sec: Weight above which an entry runs alone.

    Returns:
        The entries of shard ``index``, in manifest order.
    """
    return plan_shards(entries, count, costly, weights, solo_sec)[index - 1]


@dataclasses.dataclass(frozen=True)
class MergedShards:
    """Case rows and run settings combined from shard reports.

    Attributes:
        rows: Executed case rows keyed by ``(suite, case)``.
        settings: The run settings shared by every shard.
        short_budget_cases: ``(suite, case)`` keys run with the short budget.
        budgeted_cases: ``(suite, case)`` keys that ran with a wall-time
            budget derived from the baseline (``--budget-from-baseline``).
        untested: ``(suite, case)`` keys that no shard measured: the cases
            of a shard that sent no report (from the shard plan the other
            shards recorded) and the cases a shard did not start before its
            deadline.
        missing_shards: 1-based indices of the shards that sent no report.
        per_shard: ``{key: {shard index: value}}`` for each key of
            :data:`PER_SHARD_KEYS`.
        problems: Reasons the shards do not form one campaign (repeated
            shards or cases, or a missing shard whose cases are unknown
            because the reports carry no shard plan); empty when they do.
    """

    rows: dict[tuple[str, str], dict[str, Any]]
    settings: dict[str, Any]
    short_budget_cases: frozenset[tuple[str, str]]
    budgeted_cases: frozenset[tuple[str, str]]
    untested: frozenset[tuple[str, str]]
    missing_shards: tuple[int, ...]
    per_shard: dict[str, dict[int, Any]]
    problems: tuple[str, ...]


def _label_key(label: str) -> tuple[str, str]:
    suite, _, case = label.partition("/")
    return suite, case


def merge_shard_payloads(payloads: list[dict[str, Any]]) -> MergedShards:
    """Combine the ``--json-out`` reports of the shards of one campaign.

    Args:
        payloads: Parsed shard reports, each with a ``run`` block.

    A missing shard, or a selected case that a shard did not run, no
    longer makes the campaign incomplete: those cases are untested and the
    rest are judged (``#640``).

    Returns:
        The combined rows and settings, the untested cases and any problems.

    Raises:
        ValueError: If there are no payloads, a payload has no ``run`` block
            or shard, or the shards disagree on a run setting or on the
            shard count.
    """
    if not payloads:
        raise ValueError("no shard reports to merge")
    runs: list[dict[str, Any]] = []
    for pos, payload in enumerate(payloads):
        run = payload.get("run")
        if not isinstance(run, dict) or not run.get("shard"):
            raise ValueError(f"report {pos} has no 'run.shard' block")
        if not isinstance(run.get("compare_artifacts"), bool):
            raise ValueError(
                f"report {pos} missing boolean 'run.compare_artifacts'"
            )
        runs.append(run)
    settings = {k: runs[0].get(k) for k in RUN_SETTING_KEYS}
    for run in runs[1:]:
        for key in RUN_SETTING_KEYS:
            if run.get(key) != settings[key]:
                raise ValueError(
                    f"shards disagree on {key}: {settings[key]!r} vs "
                    f"{run.get(key)!r}"
                )
    counts = {int(run["shard"][1]) for run in runs}
    if len(counts) != 1:
        raise ValueError(f"shards disagree on the shard count: {counts}")
    (count,) = counts
    problems: list[str] = []
    untested: set[tuple[str, str]] = set()
    seen = [int(run["shard"][0]) for run in runs]
    missing = sorted(set(range(1, count + 1)) - set(seen))
    plan = settings.get("shard_plan")
    if missing and isinstance(plan, list) and len(plan) == count:
        for idx in missing:
            untested.update(_label_key(c) for c in plan[idx - 1])
    elif missing:
        problems.append(
            f"missing shards {missing} of {count}, and the reports carry no "
            "shard plan naming their cases"
        )
    repeated = sorted({i for i in seen if seen.count(i) > 1})
    if repeated:
        problems.append(f"repeated shards {repeated}")

    rows: dict[tuple[str, str], dict[str, Any]] = {}
    short: set[tuple[str, str]] = set()
    budgeted: set[tuple[str, str]] = set()
    for payload, run in zip(payloads, runs, strict=True):
        short.update(_label_key(c) for c in run.get("short_budget_cases", ()))
        budgeted.update(_label_key(c) for c in run.get("budgeted_cases", ()))
        for row in payload.get("cases", ()):
            if not row.get("executed"):
                continue
            row_key = (str(row["suite"]), str(row["case"]))
            if row_key in rows:
                problems.append(f"case {row_key[0]}/{row_key[1]} in two shards")
            rows[row_key] = row
        for label in run.get("selected_cases", ()):
            if _label_key(label) not in rows:
                untested.add(_label_key(label))
    return MergedShards(
        rows=rows,
        settings=settings,
        short_budget_cases=frozenset(short),
        budgeted_cases=frozenset(budgeted),
        untested=frozenset(untested - set(rows)),
        missing_shards=tuple(missing),
        per_shard={
            key: {int(run["shard"][0]): run.get(key) for run in runs}
            for key in PER_SHARD_KEYS
        },
        problems=tuple(problems),
    )
