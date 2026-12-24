#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Compare direct, ``--via-config``, and ``--rust-extras`` acceptance runs.

Checks the three ``v0.2.0`` acceptance campaign dispatches (``#1844``) against
one candidate SHA without importing ``spyres._rust``:

1. Identical candidate commit SHA across all three dispatches (from explicit
   CLI flags or ``run.{head_sha,git_sha,commit,sha}`` in ``case_table.json``).
2. Exact executed case count (default ``106``) and identical ``(suite, case)``
   key sets across all three runs.
3. Identical per-case ``verdict``, ``bit_identical``, ``steps``,
   ``stage_steps``, ``observed_termination``, and ``artifacts_comparison``
   counts (requiring ``status == "ok"`` and zero differing/missing/extra files).
4. Photo-restart agreement on ``direct`` and ``via_config`` (both passing at
   least and exactly ``expected_photo_restarts``, default ``67``, with zero
   failures and matching per-case status/model/step fields), while confirming
   ``rust_extras`` omits photo restarts as designed.
5. Valid ``run_record.json`` provenance on every executed case in all three
   modes (via :mod:`spyres.testing.harness.run_record_gate`), zero errors,
   consistent ``extras.language`` transitions (``python`` -> ``rust``,
   ``none`` -> ``none``), matching control provenance (below), and optional
   static ``FrozenControls`` write scanning.

Provenance is compared like with like (``#2234``). The modes load settings
differently: direct mode records one ``InlistAssignment`` per inlist write
(superseded writes included, with file, line and include chain) plus
``MesaDefault`` resets at stage boundaries, while ``--via-config`` records
one event per converted key, often of kind ``StageDefault``, labelled with
the config stage name. So for each control:

- ``effective_value`` must be equal in both modes (booleans never equal
  numbers; ``1`` equals ``1.0`` because the converter writes real controls as
  TOML floats);
- runtime events (every event that is not a static load, i.e. not
  ``InlistAssignment``/``StageDefault``/``MesaDefault`` without a
  ``model_number``) must match exactly in kind, stage, model number, value,
  value bits and site;
- a control recorded in direct mode must be recorded in the other mode,
  except in ``via_config`` for the keys in :data:`CONVERTER_CONSUMED_KEYS`,
  which the converter turns into the config's own structure instead of
  control values;
- a control recorded only in the other mode fails, except in ``via_config``
  when all its events are static loads (the converter writes some defaults
  as explicit assignments).

Ignored: the order, count, kind, source file/line/include chain, stage label
and sequence number of static load events, and the ``__freeze_initial__``
pseudo-key, whose value names each mode's input file.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib
import sys
from collections.abc import Mapping, Sequence
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SRC_DIR = REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from spyres.testing.harness import run_record_gate, stage_resets  # noqa: E402

_MODES: tuple[str, ...] = ("direct", "via_config", "rust_extras")
_SHA_RUN_KEYS: tuple[str, ...] = ("head_sha", "git_sha", "commit", "sha")


@dataclasses.dataclass(frozen=True)
class ModeInputs:
    """Paths and optional SHA override for one campaign dispatch mode."""

    mode: str
    table_path: pathlib.Path
    shards_dir: pathlib.Path
    sha_override: str | None = None


@dataclasses.dataclass(frozen=True)
class ComparisonResult:
    """Structured result emitted by :func:`compare_acceptance_campaigns`."""

    candidate_sha: str | None
    expected_cases: int
    expected_photo_restarts: int
    checked_cases: int
    mode_shas: dict[str, str]
    photo_restart_counts: dict[str, int | None]
    static_check_ran: bool
    mismatches: tuple[str, ...]

    @property
    def ok(self) -> bool:
        """Return ``True`` when zero mismatches were found."""
        return not self.mismatches

    def to_dict(self) -> dict[str, Any]:
        """Serialize comparison result deterministically for JSON output."""
        return {
            "ok": self.ok,
            "candidate_sha": self.candidate_sha,
            "expected_cases": self.expected_cases,
            "expected_photo_restarts": self.expected_photo_restarts,
            "checked_cases": self.checked_cases,
            "mode_shas": dict(self.mode_shas),
            "photo_restart_counts": dict(self.photo_restart_counts),
            "static_check_ran": self.static_check_ran,
            "mismatches": list(self.mismatches),
        }


def _extract_run_sha(
    table: Mapping[str, Any],
    mode: str,
    override: str | None,
    mismatches: list[str],
) -> str:
    run_block = table.get("run")
    embedded = ""
    if isinstance(run_block, Mapping):
        for key in _SHA_RUN_KEYS:
            val = run_block.get(key)
            if isinstance(val, str) and val.strip():
                embedded = val.strip()
                break
    cli_sha = override.strip() if isinstance(override, str) else ""
    if cli_sha and embedded and cli_sha != embedded:
        mismatches.append(
            f"{mode}: CLI SHA {cli_sha!r} != embedded run SHA {embedded!r}"
        )
    resolved = cli_sha or embedded
    if not resolved:
        mismatches.append(
            f"{mode}: missing candidate SHA (provide --"
            f"{mode.replace('_', '-')}-sha or embed run.head_sha)"
        )
    return resolved


def _load_executed_rows(
    table: Mapping[str, Any],
    mode: str,
    mismatches: list[str],
) -> dict[tuple[str, str], Mapping[str, Any]]:
    raw_cases = table.get("cases")
    if not isinstance(raw_cases, list):
        mismatches.append(f"{mode}: case_table.json missing 'cases' list")
        return {}
    rows: dict[tuple[str, str], Mapping[str, Any]] = {}
    for row in raw_cases:
        if not isinstance(row, Mapping) or not row.get("executed"):
            continue
        suite = str(row.get("suite", "")).strip()
        case = str(row.get("case", "")).strip()
        if not suite or not case:
            mismatches.append(f"{mode}: executed row missing suite/case")
            continue
        key = (suite, case)
        if key in rows:
            mismatches.append(f"{mode}: duplicate executed case {suite}/{case}")
            continue
        rows[key] = row
    return rows


def _artifact_signature(
    row: Mapping[str, Any],
) -> tuple[bool, tuple[Any, ...], str]:
    ac = row.get("artifacts_comparison")
    if not isinstance(ac, Mapping):
        return False, (), "missing artifacts_comparison"
    status = ac.get("status")
    diff = ac.get("differing_files")
    miss = ac.get("missing_run_files")
    extra = ac.get("extra_run_files")
    ref_n = ac.get("total_ref_files")
    run_n = ac.get("total_run_files")
    ident_n = ac.get("identical_files")
    sig = (status, ref_n, run_n, ident_n, diff, miss, extra)
    if (
        status != "ok"
        or diff != 0
        or miss != 0
        or extra != 0
        or ac.get("byte_identical") is False
    ):
        return False, sig, f"artifacts_comparison={sig!r}"
    return True, sig, ""


def _photo_restart_signature(
    row: Mapping[str, Any],
) -> tuple[str, int | None, int | None]:
    pr = row.get("photo_restart")
    if not isinstance(pr, Mapping):
        return "", None, None
    status = str(pr.get("status", "")).strip()
    raw_mnum = pr.get("photo_model_number")
    mnum = (
        int(raw_mnum)
        if isinstance(raw_mnum, int) and not isinstance(raw_mnum, bool)
        else None
    )
    raw_steps = pr.get("steps_taken")
    steps = (
        int(raw_steps)
        if isinstance(raw_steps, int) and not isinstance(raw_steps, bool)
        else None
    )
    return status, mnum, steps


def _same_value(a: Any, b: Any) -> bool:
    """Typed JSON equality: numbers compare by value, booleans only to
    booleans (so ``True`` never equals ``1``)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    return bool(a == b)


@dataclasses.dataclass(frozen=True)
class _ProvenanceView:
    """What two modes' run records must agree on for one case."""

    effective: dict[str, Any]
    runtime: dict[str, list[tuple[Any, ...]]]
    static_only: frozenset[str]


def _provenance_view(provenance: Mapping[str, Any]) -> _ProvenanceView:
    """Split a provenance map into effective values and runtime events.

    Pseudo-keys containing ``__`` (the ``__freeze_initial__`` baseline marker,
    which names the mode's input file) are skipped. Static load events
    (:data:`stage_resets.STATIC_LOAD_KINDS` with no ``model_number``) differ
    by mode in source, stage label, kind and count, so only their outcome,
    ``effective_value``, is kept. Every other event is a write the engine
    made while running and is kept as ``(kind, stage_id, model_number,
    value, value_bits, site_id)``.
    """
    effective: dict[str, Any] = {}
    runtime: dict[str, list[tuple[Any, ...]]] = {}
    static_only: set[str] = set()
    for key in sorted(provenance):
        entry = provenance[key]
        if "__" in str(key) or not isinstance(entry, Mapping):
            continue
        effective[str(key)] = entry.get("effective_value")
        events: list[tuple[Any, ...]] = []
        raw_hist = entry.get("history")
        for ev in raw_hist if isinstance(raw_hist, list) else []:
            if not isinstance(ev, Mapping):
                continue
            if (
                ev.get("kind") in stage_resets.STATIC_LOAD_KINDS
                and ev.get("model_number") is None
            ):
                continue
            events.append(
                (
                    ev.get("kind"),
                    ev.get("stage_id"),
                    ev.get("model_number"),
                    ev.get("value"),
                    ev.get("value_bits"),
                    ev.get("site_id"),
                )
            )
        if events:
            runtime[str(key)] = events
        else:
            static_only.add(str(key))
    return _ProvenanceView(effective, runtime, frozenset(static_only))


CONVERTER_CONSUMED_KEYS: frozenset[str] = frozenset(
    {"binary_job.inlist_names(1)", "binary_job.inlist_names(2)"}
)
"""Controls a direct run records that a ``via_config`` run cannot.

``spyres convert`` turns ``&binary_job inlist_names`` into the
``[binary.star1]`` and ``[binary.star2]`` tables of the config
(``spyres.migrate.convert``, ``flatten_inlist_names``), so the config run
has no such control. The inlists they name are still read in both modes, and
their controls are compared. Every other direct-mode control, including the
input files the converter moves to ``[inputs]`` (re-injected as
``config_v1:inputs`` events), must appear in both records; the static check
``scripts/ci/check_static_provenance.py`` confirms this list is complete for
all 106 manifest cases.
"""


def _provenance_mismatches(
    direct: _ProvenanceView,
    other: _ProvenanceView,
    *,
    other_is_via_config: bool,
) -> list[str]:
    """Compare two modes' provenance views; return the differing keys.

    A key fails when (1) both modes record it with different effective
    values, (2) its runtime events differ, (3) direct records it and the
    other mode does not, unless ``other_is_via_config`` and the key is in
    :data:`CONVERTER_CONSUMED_KEYS`, or (4) the other mode records it and
    direct does not, unless ``other_is_via_config`` and it carries only
    static load events (the converter writes some defaults out as explicit
    assignments, for example re-injected ``[inputs]`` file names).
    """
    bad: set[str] = set()
    for key in direct.effective.keys() & other.effective.keys():
        if not _same_value(direct.effective[key], other.effective[key]):
            bad.add(key)
    for key in direct.runtime.keys() | other.runtime.keys():
        if direct.runtime.get(key, []) != other.runtime.get(key, []):
            bad.add(key)
    missing = direct.effective.keys() - other.effective.keys()
    extra = other.effective.keys() - direct.effective.keys()
    if other_is_via_config:
        missing = missing - CONVERTER_CONSUMED_KEYS
        extra = extra - other.static_only
    bad.update(missing)
    bad.update(extra)
    return sorted(bad)


def _normalize_internal_notes(
    notes: Sequence[Mapping[str, Any]],
) -> list[tuple[Any, Any, Any]]:
    normalized: list[tuple[Any, Any, Any]] = []
    for note in notes:
        details = note.get("details")
        if isinstance(details, Mapping):
            normalized.append(
                (
                    details.get("site_id"),
                    details.get("key"),
                    details.get("count"),
                )
            )
        else:
            normalized.append((note.get("rule"), note.get("message"), None))
    return sorted(normalized, key=repr)


def _check_mode_run_records(
    mode: str,
    shards_dir: pathlib.Path,
    expected_keys: list[tuple[str, str]],
    mismatches: list[str],
) -> dict[tuple[str, str], Mapping[str, Any]]:
    discovered, dup_problems = run_record_gate.discover_shard_run_records(
        shards_dir
    )
    for prob in dup_problems:
        mismatches.append(f"{mode}: {prob}")
    loaded: dict[tuple[str, str], Mapping[str, Any]] = {}
    for key in expected_keys:
        label = f"{key[0]}/{key[1]}"
        found = discovered.get(key)
        if found is None:
            mismatches.append(f"{mode}: {label}: missing run_record.json")
            continue
        _attempt, rr_path = found
        try:
            payload = json.loads(rr_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            mismatches.append(
                f"{mode}: {label}: failed to parse run_record.json: {exc}"
            )
            continue
        errs, _stats = run_record_gate.validate_run_record(
            payload, label=f"{mode}:{label}"
        )
        for err in errs:
            mismatches.append(err)
        if errs:
            continue
        if payload.get("strict_numerics") is not True:
            mismatches.append(f"{mode}: {label}: strict_numerics is not true")
        if mode == "rust_extras":
            extras = payload.get("extras")
            if not isinstance(extras, Mapping) or extras.get(
                "language"
            ) not in (
                "rust",
                "none",
            ):
                mismatches.append(
                    f"{mode}: {label}: expected extras.language in "
                    f"('rust', 'none'), got {extras!r}"
                )
        loaded[key] = payload
    return loaded


def _compare_case_tables(
    tables: Mapping[str, Mapping[str, Any]],
    rows_by_mode: Mapping[str, Mapping[tuple[str, str], Mapping[str, Any]]],
    keys: list[tuple[str, str]],
    *,
    expected_photo_restarts: int,
    mismatches: list[str],
) -> dict[str, int | None]:
    direct_rows = rows_by_mode["direct"]
    pr_counts: dict[str, int | None] = {}

    for mode in ("direct", "via_config"):
        summary = tables[mode].get("summary")
        pr_sum = (
            summary.get("photo_restart_summary")
            if isinstance(summary, Mapping)
            else None
        )
        row_passes = sum(
            1
            for k in keys
            if _photo_restart_signature(rows_by_mode[mode][k])[0] == "pass"
        )
        pr_counts[mode] = row_passes
        if not isinstance(pr_sum, Mapping):
            mismatches.append(f"{mode}: missing summary.photo_restart_summary")
        else:
            sum_passed = pr_sum.get("passed")
            sum_failed = pr_sum.get("failed", 0)
            if sum_passed != expected_photo_restarts:
                mismatches.append(
                    f"{mode}: summary.photo_restart_summary.passed="
                    f"{sum_passed!r} != {expected_photo_restarts}"
                )
            if sum_failed != 0:
                mismatches.append(
                    f"{mode}: summary.photo_restart_summary.failed="
                    f"{sum_failed!r} != 0"
                )
        if row_passes != expected_photo_restarts:
            mismatches.append(
                f"{mode}: photo_restart pass rows ({row_passes}) != "
                f"{expected_photo_restarts}"
            )

    rx_run = tables["rust_extras"].get("run")
    if (
        isinstance(rx_run, Mapping)
        and rx_run.get("photo_restart_check") is True
    ):
        mismatches.append(
            "rust_extras: run.photo_restart_check must be false/absent"
        )
    rx_pr_rows = [
        k
        for k in keys
        if isinstance(
            rows_by_mode["rust_extras"][k].get("photo_restart"), Mapping
        )
    ]
    if rx_pr_rows:
        mismatches.append(
            f"rust_extras: unexpected photo_restart entries on "
            f"{len(rx_pr_rows)} case(s)"
        )
    pr_counts["rust_extras"] = None

    for key in keys:
        label = f"{key[0]}/{key[1]}"
        d_row = direct_rows[key]
        d_ok, d_art_sig, d_art_err = _artifact_signature(d_row)
        if not d_ok:
            mismatches.append(f"direct: {label}: {d_art_err}")
        d_pr_sig = _photo_restart_signature(d_row)

        for mode in ("via_config", "rust_extras"):
            m_row = rows_by_mode[mode][key]
            for field in (
                "verdict",
                "bit_identical",
                "steps",
                "stage_steps",
                "observed_termination",
            ):
                if d_row.get(field) != m_row.get(field):
                    mismatches.append(
                        f"{mode}: {label}: {field} {m_row.get(field)!r} != "
                        f"direct {d_row.get(field)!r}"
                    )
            m_ok, m_art_sig, m_art_err = _artifact_signature(m_row)
            if not m_ok:
                mismatches.append(f"{mode}: {label}: {m_art_err}")
            elif d_ok and m_art_sig != d_art_sig:
                mismatches.append(
                    f"{mode}: {label}: artifacts {m_art_sig!r} != "
                    f"direct {d_art_sig!r}"
                )
            if mode == "via_config":
                m_pr_sig = _photo_restart_signature(m_row)
                if m_pr_sig != d_pr_sig:
                    mismatches.append(
                        f"via_config: {label}: photo_restart {m_pr_sig!r} != "
                        f"direct {d_pr_sig!r}"
                    )
    return pr_counts


def _compare_run_records(
    records_by_mode: Mapping[str, Mapping[tuple[str, str], Mapping[str, Any]]],
    keys: list[tuple[str, str]],
    mismatches: list[str],
) -> None:
    for key in keys:
        if any(key not in records_by_mode[m] for m in _MODES):
            continue
        label = f"{key[0]}/{key[1]}"
        d_rec = records_by_mode["direct"][key]
        d_prov = _provenance_view(d_rec["provenance"])
        d_ov_len = len(d_rec["runtime_overrides"])
        d_notes = _normalize_internal_notes(d_rec["internal_write_notes"])
        d_extras = d_rec.get("extras")
        d_lang = (
            d_extras.get("language") if isinstance(d_extras, Mapping) else None
        )
        for mode in ("via_config", "rust_extras"):
            m_rec = records_by_mode[mode][key]
            diff_keys = _provenance_mismatches(
                d_prov,
                _provenance_view(m_rec["provenance"]),
                other_is_via_config=mode == "via_config",
            )
            if diff_keys:
                sample = ", ".join(diff_keys[:5])
                mismatches.append(
                    f"{mode}: {label}: provenance mismatch on "
                    f"{len(diff_keys)} key(s) ({sample})"
                )
            m_ov_len = len(m_rec["runtime_overrides"])
            if m_ov_len != d_ov_len:
                mismatches.append(
                    f"{mode}: {label}: runtime_overrides count {m_ov_len} != "
                    f"direct {d_ov_len}"
                )
            m_notes = _normalize_internal_notes(m_rec["internal_write_notes"])
            if m_notes != d_notes:
                mismatches.append(
                    f"{mode}: {label}: internal_write_notes differ from direct"
                )
            m_extras = m_rec.get("extras")
            m_lang = (
                m_extras.get("language")
                if isinstance(m_extras, Mapping)
                else None
            )
            if mode == "via_config" and d_lang is not None and m_lang != d_lang:
                mismatches.append(
                    f"via_config: {label}: extras.language {m_lang!r} != "
                    f"direct {d_lang!r}"
                )
            if mode == "rust_extras" and d_lang is not None:
                want_lang = "none" if d_lang == "none" else "rust"
                if m_lang != want_lang:
                    mismatches.append(
                        f"rust_extras: {label}: extras.language {m_lang!r} != "
                        f"expected {want_lang!r} (direct={d_lang!r})"
                    )


def compare_acceptance_campaigns(
    inputs: Sequence[ModeInputs],
    *,
    expected_cases: int = 106,
    expected_photo_restarts: int = 67,
    check_static_writes: bool = False,
    repo_root: pathlib.Path | None = None,
) -> ComparisonResult:
    """Compare ``direct``, ``via_config``, and ``rust_extras`` campaign runs."""
    by_mode = {item.mode: item for item in inputs}
    missing_modes = [m for m in _MODES if m not in by_mode]
    if missing_modes:
        raise ValueError(f"missing required mode(s): {missing_modes}")

    mismatches: list[str] = []
    tables: dict[str, Mapping[str, Any]] = {}
    mode_shas: dict[str, str] = {}
    rows_by_mode: dict[str, Mapping[tuple[str, str], Mapping[str, Any]]] = {}

    for mode in _MODES:
        item = by_mode[mode]
        payload = json.loads(item.table_path.read_text(encoding="utf-8"))
        if not isinstance(payload, Mapping):
            mismatches.append(f"{mode}: case_table.json root must be an object")
            tables[mode] = {}
            rows_by_mode[mode] = {}
            continue
        tables[mode] = payload
        mode_shas[mode] = _extract_run_sha(
            payload, mode, item.sha_override, mismatches
        )
        rows_by_mode[mode] = _load_executed_rows(payload, mode, mismatches)

    distinct_shas = sorted({s for s in mode_shas.values() if s})
    candidate_sha = distinct_shas[0] if len(distinct_shas) == 1 else None
    if len(distinct_shas) > 1:
        mismatches.append(f"candidate SHA mismatch across modes: {mode_shas}")

    all_key_sets = {m: set(rows_by_mode[m].keys()) for m in _MODES}
    for mode in _MODES:
        if len(all_key_sets[mode]) != expected_cases:
            mismatches.append(
                f"{mode}: executed case count ({len(all_key_sets[mode])}) != "
                f"expected ({expected_cases})"
            )
    direct_keys = all_key_sets["direct"]
    for mode in ("via_config", "rust_extras"):
        missing = sorted(direct_keys - all_key_sets[mode])
        extra = sorted(all_key_sets[mode] - direct_keys)
        if missing:
            mismatches.append(
                f"{mode}: missing {len(missing)} case(s) vs direct: "
                f"{missing[:5]}"
            )
        if extra:
            mismatches.append(
                f"{mode}: extra {len(extra)} case(s) vs direct: {extra[:5]}"
            )

    common_keys = sorted(set.intersection(*all_key_sets.values()))
    pr_counts: dict[str, int | None] = {m: None for m in _MODES}
    if common_keys:
        pr_counts = _compare_case_tables(
            tables,
            rows_by_mode,
            common_keys,
            expected_photo_restarts=expected_photo_restarts,
            mismatches=mismatches,
        )
        records_by_mode = {
            mode: _check_mode_run_records(
                mode, by_mode[mode].shards_dir, common_keys, mismatches
            )
            for mode in _MODES
        }
        _compare_run_records(records_by_mode, common_keys, mismatches)

    if check_static_writes:
        root = repo_root if repo_root is not None else REPO_ROOT
        for violation in run_record_gate.check_zero_unrecorded_writes(root):
            mismatches.append(f"static_unrecorded_write: {violation}")

    return ComparisonResult(
        candidate_sha=candidate_sha,
        expected_cases=expected_cases,
        expected_photo_restarts=expected_photo_restarts,
        checked_cases=len(common_keys),
        mode_shas=mode_shas,
        photo_restart_counts=pr_counts,
        static_check_ran=check_static_writes,
        mismatches=tuple(mismatches),
    )


def render_markdown_summary(result: ComparisonResult) -> str:
    """Format a concise Markdown summary of the three-mode comparison."""
    status = "PASS" if result.ok else "FAIL"
    lines = [
        f"## Acceptance Campaign Comparison: {status}",
        "",
        f"- **Candidate SHA**: `{result.candidate_sha or 'mismatch/missing'}`",
        f"- **Cases checked / expected**: "
        f"`{result.checked_cases}` / `{result.expected_cases}`",
        f"- **Photo restarts (expected `{result.expected_photo_restarts}`)**: "
        f"`direct={result.photo_restart_counts.get('direct')}`, "
        f"`via_config={result.photo_restart_counts.get('via_config')}`, "
        f"`rust_extras={result.photo_restart_counts.get('rust_extras')}`",
        f"- **Static unrecorded-write check**: "
        f"`{'ran' if result.static_check_ran else 'skipped'}`",
        f"- **Mismatches**: `{len(result.mismatches)}`",
    ]
    if result.mismatches:
        lines.extend(["", "### Mismatches", ""])
        lines.extend(f"- `{item}`" for item in result.mismatches)
    return "\n".join(lines) + "\n"


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python scripts/ci/compare_acceptance_campaigns.py",
        description=(
            "Compare direct, --via-config, and --rust-extras acceptance "
            "campaigns on one candidate SHA (#1844)."
        ),
    )
    for mode in _MODES:
        flag = mode.replace("_", "-")
        parser.add_argument(f"--{flag}-table", required=True)
        parser.add_argument(f"--{flag}-shards", required=True)
        parser.add_argument(f"--{flag}-sha", default=None)
    parser.add_argument("--expected-cases", type=int, default=106)
    parser.add_argument("--expected-photo-restarts", type=int, default=67)
    parser.add_argument("--check-static-writes", action="store_true")
    parser.add_argument("--repo-root", default=None)
    parser.add_argument("--json-out", default=None)
    parser.add_argument("--markdown-out", default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning ``0`` on clean match, ``1`` on any mismatch."""
    ns = _build_arg_parser().parse_args(argv)
    inputs = [
        ModeInputs(
            mode=mode,
            table_path=pathlib.Path(getattr(ns, f"{mode}_table")).resolve(),
            shards_dir=pathlib.Path(getattr(ns, f"{mode}_shards")).resolve(),
            sha_override=getattr(ns, f"{mode}_sha"),
        )
        for mode in _MODES
    ]
    root = pathlib.Path(ns.repo_root).resolve() if ns.repo_root else REPO_ROOT
    result = compare_acceptance_campaigns(
        inputs,
        expected_cases=ns.expected_cases,
        expected_photo_restarts=ns.expected_photo_restarts,
        check_static_writes=bool(ns.check_static_writes),
        repo_root=root,
    )
    md = render_markdown_summary(result)
    print(md, end="")
    if ns.markdown_out:
        out_md = pathlib.Path(ns.markdown_out)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md, encoding="utf-8")
    if ns.json_out:
        out_json = pathlib.Path(ns.json_out)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(
            json.dumps(result.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return 0 if result.ok else 1


if __name__ == "__main__":
    sys.exit(main())
