# SPDX-License-Identifier: GPL-3.0-or-later
"""Governed verdict evaluation and full-history checking for ``#143``."""

from __future__ import annotations

import dataclasses
import pathlib

from spyres.data import fetch
from spyres.testing.compare import (
    artifact_compare,
    declared_artifacts,
    history_compare,
    history_types,
)
from spyres.testing.compare.history import case_diff as _hist_case_diff
from spyres.testing.compare.history import types as _hist_types
from spyres.testing.harness import (
    _reference_paths,
    _step_gate,
    _verdict_types,
    case_manifest,
)


def _infer_run_case_dir(history_path: pathlib.Path) -> pathlib.Path:
    if history_path.parent.name.startswith("LOGS"):
        return history_path.parent.parent
    return history_path.parent


def _resolve_astero_tracks_dir(
    spec: case_manifest.CaseManifestEntry,
    ref_case_dir: pathlib.Path,
    base: pathlib.Path,
) -> pathlib.Path | None:
    if not spec.track_reference_dir:
        return None
    if (ref_case_dir / "tracks").is_dir():
        return None
    norm = spec.track_reference_dir.replace("\\", "/")
    if norm.startswith("runs/"):
        for cand in (
            base / spec.track_reference_dir,
            fetch.resolve_mesa_histories_dir() / spec.track_reference_dir,
        ):
            if cand.is_dir():
                return cand
    return None


def _evaluate_full_history_comparison(
    spec: case_manifest.CaseManifestEntry,
    outcome: _verdict_types.TraceRunOutcome,
    base: pathlib.Path,
    ref_file: pathlib.Path | None,
    stage_ok: bool,
    *,
    max_steps: int | None,
    exact_row_match: bool,
    precomputed_full_comparison: (_hist_types.FullHistoryComparison | None),
    preserve_legacy_verdict: str | None,
    full_stages: bool = False,
    ref_case_dir_override: pathlib.Path | None = None,
) -> _hist_types.FullHistoryComparison | None:
    if precomputed_full_comparison is not None:
        return precomputed_full_comparison
    if preserve_legacy_verdict is not None:
        return None
    if (
        spec.reference_status == "mesa_26_4_1_artifact"
        or spec.artifact is not None
        or not _step_gate.has_history_reference(spec)
        or not stage_ok
        or outcome.history_path is None
    ):
        return None

    run_file = outcome.history_path
    norm_ref = spec.reference_path.replace("\\", "/")
    is_runs_ref = norm_ref.startswith("runs/")
    is_runs_layout = (
        run_file.name == "binary_history.data"
        or run_file.parent.name.startswith("LOGS")
    )

    if ref_file is None:
        if ref_case_dir_override is not None:
            ref_file = ref_case_dir_override / "LOGS" / "history.data"
        elif full_stages and spec.full_chain_bundle:
            ref_case_dir_override = (
                _reference_paths.resolve_full_chain_reference_dir(
                    spec.full_chain_bundle, root_dir=base
                )
            )
            ref_file = ref_case_dir_override / "LOGS" / "history.data"
        else:
            ref_file = _reference_paths.resolve_reference_history_path(
                spec.reference_path, root_dir=base
            )

    if is_runs_ref and is_runs_layout:
        ref_case_dir = (
            ref_case_dir_override
            if ref_case_dir_override is not None
            else _reference_paths._infer_ref_case_dir(
                ref_file, spec.suite, spec.case
            )
        )
        run_case_dir = _infer_run_case_dir(run_file)
        if (
            spec.suite == "astero"
            and spec.track_reference_dir.replace("\\", "/").startswith("runs/")
            and not (ref_case_dir / "tracks").is_dir()
        ):
            missing_dir = ref_case_dir / "tracks"
            return _hist_types.FullHistoryComparison(
                suite=spec.suite,
                case=spec.case,
                status="error",
                bit_identical=False,
                byte_identical=False,
                judged_part=None,
                identical_rows=0,
                total_ref_rows=0,
                total_run_rows=0,
                compared_rows=0,
                identical_cols=0,
                total_ref_cols=0,
                total_run_cols=0,
                columns_only_in_ref=(),
                columns_only_in_run=(),
                first_diff=_hist_types.FirstDiff(
                    part="tracks",
                    kind="missing_ref_file",
                    model_number=None,
                    row_index=-1,
                    run_row_index=None,
                    column="",
                    ref_value=str(missing_dir),
                    run_value=None,
                    abs_diff=None,
                    rel_diff=None,
                    ulp_diff=None,
                ),
                max_abs_diff_per_col={},
                max_rel_diff_per_col={},
                max_ulp_diff_per_col={},
                differing_columns=(),
                parts=(),
                error=f"missing full astero tracks directory: {missing_dir}",
            )
        tdir = _resolve_astero_tracks_dir(spec, ref_case_dir, base)
        comp = _hist_case_diff.compare_case_runs(
            ref_case_dir,
            run_case_dir,
            suite=spec.suite,
            case=spec.case,
            astero_tracks_dir=tdir,
            include_astero_tracks=True,
            prefix_only=max_steps is not None,
            exact_row_match=exact_row_match,
        )
        if spec.suite == "star" and spec.case != "twin_studies":
            is_multi = outcome.stages_total > 1 or len(outcome.stage_steps) > 1
            has_sl = any(
                p.part == "stage_logs" or p.part.startswith("stage_logs/")
                for p in comp.parts
            )
            distinct_logs = (
                sum(
                    1
                    for p in comp.parts
                    if p.part.startswith("LOGS")
                    and p.part.endswith("/history.data")
                )
                > 1
            )
            if is_multi and not has_sl and not distinct_logs:
                err_msg = (
                    "stage_logs directory missing on both ref and run sides "
                    "for multi-part shared-LOGS star case"
                )
                sl_diff = _hist_types.FirstDiff(
                    part="stage_logs",
                    kind="missing_ref_file",
                    model_number=None,
                    row_index=-1,
                    run_row_index=None,
                    column="",
                    ref_value=str(ref_case_dir / "stage_logs"),
                    run_value=None,
                    abs_diff=None,
                    rel_diff=None,
                    ulp_diff=None,
                )
                sl_part = _hist_types.PartComparison(
                    part="stage_logs",
                    ref_path=str(ref_case_dir / "stage_logs"),
                    run_path=str(run_case_dir / "stage_logs"),
                    reference_kind="full",
                    status="error",
                    bit_identical=False,
                    byte_identical=False,
                    ref_rows=0,
                    run_rows=0,
                    compared_rows=0,
                    identical_rows=0,
                    ref_columns=(),
                    run_columns=(),
                    columns_only_in_ref=(),
                    columns_only_in_run=(),
                    shared_cols=0,
                    identical_cols=0,
                    first_diff=sl_diff,
                    max_abs_diff_per_col={},
                    max_rel_diff_per_col={},
                    max_ulp_diff_per_col={},
                    error=err_msg,
                )
                return dataclasses.replace(
                    comp,
                    status="error",
                    bit_identical=False,
                    first_diff=comp.first_diff or sl_diff,
                    parts=(*comp.parts, sl_part),
                    error="; ".join(filter(None, [comp.error, err_msg])),
                )
        return comp

    if is_runs_ref:
        err_msg = (
            f"runs/ reference {norm_ref!r} requires a runs-layout output "
            f"(LOGS*/history.data or binary_history.data), "
            f"got {run_file.name!r}"
        )
        return _hist_types.FullHistoryComparison(
            suite=spec.suite,
            case=spec.case,
            status="error",
            bit_identical=False,
            byte_identical=False,
            judged_part=None,
            identical_rows=0,
            total_ref_rows=0,
            total_run_rows=0,
            compared_rows=0,
            identical_cols=0,
            total_ref_cols=0,
            total_run_cols=0,
            columns_only_in_ref=(),
            columns_only_in_run=(),
            first_diff=_hist_types.FirstDiff(
                part=run_file.name,
                kind="missing_run_dir",
                model_number=None,
                row_index=-1,
                run_row_index=None,
                column="",
                ref_value=norm_ref,
                run_value=str(run_file),
                abs_diff=None,
                rel_diff=None,
                ulp_diff=None,
            ),
            max_abs_diff_per_col={},
            max_rel_diff_per_col={},
            max_ulp_diff_per_col={},
            differing_columns=(),
            parts=(),
            error=err_msg,
        )

    part_pairs: list[tuple[str, pathlib.Path, pathlib.Path]] = []
    if spec.track_reference_dir:
        try:
            ref_tracks = _reference_paths.resolve_track_reference_paths(
                spec.track_reference_dir, root_dir=base
            )
        except (FileNotFoundError, ValueError):
            ref_tracks = ()
        run_tracks = outcome.track_history_paths
        run_dir_fallback = run_file.parent
        for idx, ref_tp in enumerate(ref_tracks, start=1):
            label = _reference_paths.track_key(idx)
            run_tp = (
                run_tracks[idx - 1]
                if idx - 1 < len(run_tracks)
                else run_dir_fallback / f"sample_{idx:04d}_history.data"
            )
            part_pairs.append((label, ref_tp, run_tp))
    else:
        primary_part = (
            "binary_history.data" if spec.suite == "binary" else ref_file.name
        )
        part_pairs.append((primary_part, ref_file, run_file))
        if spec.suite == "binary":
            comp_refs = (
                _reference_paths.resolve_binary_component_reference_paths(
                    spec.case, root_dir=base
                )
            )
            for cname in sorted(comp_refs):
                run_cpath = run_file.parent / cname / "history.data"
                if (
                    run_cpath.is_file()
                    or run_file.name == "binary_history.data"
                ):
                    part_pairs.append(
                        (f"{cname}/history.data", comp_refs[cname], run_cpath)
                    )

    return _hist_case_diff.compare_case_runs(
        None,
        run_file.parent,
        suite=spec.suite,
        case=spec.case,
        part_pairs=part_pairs,
        include_astero_tracks=True,
        prefix_only=max_steps is not None,
        exact_row_match=exact_row_match,
    )


def evaluate_case_record(
    spec: case_manifest.CaseManifestEntry,
    known_gaps: dict[tuple[str, str], case_manifest.KnownGapSpec],
    outcome: _verdict_types.TraceRunOutcome | None,
    *,
    max_steps: int | None = None,
    root_dir: pathlib.Path | None = None,
    precomputed_comparison: history_types.HistoryComparison | None = None,
    precomputed_component_comparisons: (
        dict[str, history_types.HistoryComparison] | None
    ) = None,
    precomputed_has_component_error: bool = False,
    precomputed_mesa_stats: history_types.HistoryRunStats | None = None,
    enforce_step_counts: bool = False,
    artifact_comparison: artifact_compare.ArtifactComparison | None = None,
    precomputed_full_comparison: (
        _hist_types.FullHistoryComparison | None
    ) = None,
    artifacts_comparison: (
        declared_artifacts.CaseArtifactsComparison | None
    ) = None,
    enforce_artifacts: bool = False,
    preserve_legacy_verdict: str | None = None,
    respect_intervals: bool = True,
    full_stages: bool = False,
) -> _verdict_types.CaseHarnessRecord:
    """Combine manifest metadata, run outcome, and comparison into a verdict.

    With ``enforce_step_counts`` a run that would pass but ends a stage at
    another model number than MESA, reports another number of stages, or
    has no per-stage counts on either side is ``fail (step count)``
    (``#546``, :func:`enforced_step_difference`). Without it the
    difference is only reported (``#554``).

    An ``astero`` search case with a manifest ``track_reference_dir`` is
    compared track by track (:func:`compare_search_tracks`, ``#430``): the
    per-track comparisons go to ``component_comparisons`` and the first
    track's comparison is the record's primary ``comparison``.

    A case with ``reference_status = "mesa_26_4_1_artifact"`` (``#606``)
    takes no evolution steps. It passes only when ``artifact_comparison``
    (the run's file against the committed `MESA` file) is within every
    declared tolerance, the run took exactly ``artifact.required_steps``
    steps, and it ended with the required termination. Failures use the
    ordinary wording and the first field out of tolerance goes in the
    error message. For other statuses the comparison is only attached to
    the record.
    """
    gap = known_gaps.get(spec.key)
    history_gap = (
        None
        if (gap is not None and gap.gap_kind in ("artifact", "photo_restart"))
        else gap
    )
    gap_issue = gap.issue if gap is not None else ""
    gap_reason = gap.reason if gap is not None else ""
    base = case_manifest.repo_root() if root_dir is None else root_dir
    mesa_stats = precomputed_mesa_stats

    if outcome is None:
        if mesa_stats is None:
            mesa_stats = _reference_paths.extract_reference_run_stats(
                spec, root_dir=base
            )
        mesa_total_steps, mesa_total_retries = (
            _reference_paths.extract_reference_total_counts(
                spec,
                root_dir=base,
                mesa_stats=mesa_stats,
                mesa_stages=_step_gate._mesa_stage_steps(spec.key),
            )
        )
        if spec.reference_status == "no_reference_yet":
            verdict = "no reference yet"
        elif spec.reference_status == "interim_0b2e6bb":
            verdict = "interim reference (not run)"
        else:
            verdict = "not run"

        return _verdict_types.CaseHarnessRecord(
            suite=spec.suite,
            case=spec.case,
            reference_status=spec.reference_status,
            reference_path=spec.reference_path,
            required_termination=spec.required_termination,
            verdict=verdict,
            executed=False,
            run_status="not_run",
            observed_termination="",
            termination_matches=False,
            steps=0,
            retries=0,
            wall_time_sec=0.0,
            peak_rss_gb=0.0,
            known_gap_issue=gap_issue,
            known_gap_reason=gap_reason,
            comparison=None,
            mesa_steps=mesa_stats.steps,
            mesa_retries=mesa_stats.retries,
            mesa_total_steps=mesa_total_steps,
            mesa_total_retries=mesa_total_retries,
            mesa_iters=mesa_stats.iters_sum,
            mesa_mean_iters=mesa_stats.mean_iters,
            mesa_iters_rows=mesa_stats.iters_rows,
        )

    term_ok = case_manifest.termination_matches(
        spec.required_termination, outcome.termination_code
    )
    # The history of a multi-stage run that did not reach its final stage is
    # that of an earlier stage; the reference is the final stage's, so the
    # two are not compared (no column verdict either way).
    stage_ok = outcome.final_stage_reached
    comp: history_types.HistoryComparison | None = (
        history_compare.re_evaluate_comparison(precomputed_comparison, spec)
        if precomputed_comparison is not None and stage_ok
        else None
    )
    comp_err = _step_gate._sanitize_error_message(outcome.error_message)
    if not stage_ok and _step_gate.has_history_reference(spec):
        where = (
            f"ended in stage {outcome.stage_reached} of {outcome.stages_total}"
            if outcome.stage_reached is not None
            else f"stage not established ({outcome.stages_total} stages)"
        )
        note = (
            f"run {where}; history not compared with the final-stage "
            "MESA reference"
        )
        if note not in comp_err:
            comp_err = "; ".join(filter(None, [comp_err, note]))
    run_iters = outcome.iters
    run_mean_iters = outcome.mean_iters
    run_final_steps: int | None = None
    ref_file: pathlib.Path | None = None
    full_chain_dir: pathlib.Path | None = None
    if (
        full_stages
        and spec.full_chain_bundle
        and stage_ok
        and _step_gate.has_history_reference(spec)
    ):
        full_chain_dir = _reference_paths.resolve_full_chain_reference_dir(
            spec.full_chain_bundle, root_dir=base
        )
        ref_file = full_chain_dir / "LOGS" / "history.data"

    if comp is None and _step_gate.has_history_reference(spec) and stage_ok:
        if ref_file is None:
            ref_file = _reference_paths.resolve_reference_history_path(
                spec.reference_path, root_dir=base
            )
        ref_tbl = history_types.load_run_history(ref_file)
        expected_ver = fetch.load_upstream_reference().version_number
        if (
            spec.reference_status == "mesa_26_4_1"
            and not ref_tbl.provenance_comment
            and ref_tbl.mesa_version_number != expected_ver
        ):
            raise ValueError(
                f"{spec.reference_path}: expected MESA version_number "
                f"{expected_ver!r}, got {ref_tbl.mesa_version_number!r}"
            )
        if spec.independent_var not in ref_tbl.columns:
            raise KeyError(
                f"{spec.reference_path}: missing independent_var "
                f"{spec.independent_var!r}"
            )
        if mesa_stats is None:
            mesa_stats = _reference_paths.extract_reference_run_stats(
                spec, root_dir=base, ref_tbl=ref_tbl
            )
        ref_tbl = _reference_paths._augment_ref_columns(
            ref_tbl, spec, expected_ver, base
        )
        # An astero search case with per-track references is compared track
        # by track below: its LOGS/history.data holds a different track than
        # the reference at reference_path (#430).
        if outcome.history_path is not None and not spec.track_reference_dir:
            try:
                run_tbl = history_types.load_run_history(outcome.history_path)
                if run_iters is None or run_final_steps is None:
                    r_stats = history_types.extract_history_run_stats(
                        run_tbl, spec.suite
                    )
                    if run_iters is None:
                        run_iters = r_stats.iters_sum
                        run_mean_iters = r_stats.mean_iters
                    if run_final_steps is None:
                        run_final_steps = r_stats.steps
                comp = history_compare.compare_histories(ref_tbl, run_tbl, spec)
            except (OSError, ValueError, KeyError) as err:
                err_s = _step_gate._sanitize_error_message(str(err))
                comp_err = f"{comp_err}; compare error: {err_s}".strip("; ")
    elif mesa_stats is None:
        mesa_stats = _reference_paths.extract_reference_run_stats(
            spec, root_dir=base
        )
    if (
        (run_iters is None or (run_final_steps is None and stage_ok))
        and outcome.history_path is not None
        and outcome.history_path.is_file()
    ):
        try:
            r_tbl = history_types.load_run_history(outcome.history_path)
            r_stats = history_types.extract_history_run_stats(r_tbl, spec.suite)
            if run_iters is None:
                run_iters = r_stats.iters_sum
                run_mean_iters = r_stats.mean_iters
            if stage_ok and run_final_steps is None:
                run_final_steps = r_stats.steps
        except (OSError, ValueError):
            pass

    comp_map: dict[str, history_types.HistoryComparison] = {}
    has_comp_err = precomputed_has_component_error
    if precomputed_component_comparisons is not None:
        track_mode = bool(spec.track_reference_dir)
        comp_map = {
            cname: history_compare.re_evaluate_comparison(
                ccomp,
                spec if track_mode else spec.component_spec(cname),
                component=cname,
            )
            for cname, ccomp in precomputed_component_comparisons.items()
        }
    elif (
        spec.track_reference_dir
        and spec.reference_status == "mesa_26_4_1"
        and precomputed_comparison is None
        and (outcome.track_history_paths or outcome.history_path is not None)
    ):
        comp_map, track_errors = _reference_paths.compare_search_tracks(
            spec,
            _reference_paths.resolve_track_reference_paths(
                spec.track_reference_dir, root_dir=base
            ),
            outcome.track_history_paths,
            run_complete=outcome.status == "ok" and max_steps is None,
            expected_version=fetch.load_upstream_reference().version_number,
        )
        if track_errors:
            comp_err = "; ".join([comp_err, *track_errors]).strip("; ")
            has_comp_err = True
        comp = comp_map.get(_reference_paths.track_key(1)) or comp_map.get(
            _reference_paths.track_key(1, prefix=True)
        )
    elif (
        spec.suite == "binary"
        and _step_gate.has_history_reference(spec)
        and outcome.history_path is not None
    ):
        expected_ver_c = fetch.load_upstream_reference().version_number
        comp_refs = _reference_paths.resolve_binary_component_reference_paths(
            spec.case, root_dir=base
        )
        for cname, ref_cpath in comp_refs.items():
            cspec = spec.component_spec(cname, str(ref_cpath))
            ref_ctbl = history_types.load_history_file(ref_cpath)
            if (
                spec.reference_status == "mesa_26_4_1"
                and not ref_ctbl.provenance_comment
                and ref_ctbl.mesa_version_number != expected_ver_c
            ):
                raise ValueError(
                    f"{spec.case}/{cname}: expected MESA version_number "
                    f"{expected_ver_c!r}, got {ref_ctbl.mesa_version_number!r}"
                )
            if cspec.independent_var not in ref_ctbl.columns:
                raise KeyError(
                    f"{spec.case}/{cname}: missing independent_var "
                    f"{cspec.independent_var!r}"
                )
            run_cpath = outcome.history_path.parent / cname / "history.data"
            if run_cpath.is_file():
                try:
                    run_ctbl = history_types.load_history_file(run_cpath)
                    comp_map[cname] = history_compare.compare_histories(
                        ref_ctbl, run_ctbl, cspec
                    )
                except (OSError, ValueError, KeyError) as err:
                    err_s = _step_gate._sanitize_error_message(str(err))
                    comp_err = (
                        f"{comp_err}; {cname} compare error: {err_s}".strip(
                            "; "
                        )
                    )
                    has_comp_err = True
            elif outcome.history_path.name == "binary_history.data":
                comp_err = f"{comp_err}; missing {cname}/history.data".strip(
                    "; "
                )
                has_comp_err = True

    # A run that continued past unsupported controls (#147 opt-out) did not
    # do what the inlist asks. Its numbers are diagnostic and it can never
    # satisfy the tolerance condition of any verdict.
    if spec.reference_status == "mesa_26_4_1_artifact" and spec.artifact:
        # Both sides take zero steps (#546): a different count, or
        # a missing or differing file, is a failure with its own message.
        steps_ok = outcome.steps == spec.artifact.required_steps
        art_notes = []
        if not steps_ok:
            art_notes.append(
                f"run took {outcome.steps} steps, MESA "
                f"{spec.artifact.required_steps}"
            )
        if artifact_comparison is None:
            art_notes.append("artifact not compared")
        elif not artifact_comparison.ok:
            art_notes.append(artifact_comparison.message)
        # A stored row re-judged at merge already carries these notes in
        # its error message; append each note once so merging is idempotent.
        # A note can itself contain "; ", so match it as a delimited run.
        padded = f"; {comp_err}; "
        art_notes = [n for n in art_notes if f"; {n}; " not in padded]
        if art_notes:
            comp_err = "; ".join(filter(None, [comp_err, *art_notes]))
        tol_ok = (
            artifact_comparison is not None
            and artifact_comparison.ok
            and steps_ok
            and not outcome.controls_ignored
        )
    else:
        tol_ok = (
            comp is not None
            and comp.within_final_tolerances
            and comp.within_track_tolerances
            and not has_comp_err
            and all(
                c.within_final_tolerances and c.within_track_tolerances
                for c in comp_map.values()
            )
            and not outcome.controls_ignored
        )
    smoke_note = " (controls ignored)" if outcome.controls_ignored else ""
    run_stages = outcome.stage_steps
    mesa_stages = _step_gate._mesa_stage_steps(spec.key)
    if (
        not run_stages
        and spec.suite != "star"
        and len(mesa_stages) == 1
        and outcome.history_path is not None
    ):
        # Binary and astero reports carry no per-stage model numbers; a
        # single-stage MESA run is compared by total steps. For a binary
        # run that is the binary model number at termination, which is
        # what mesa_stage_steps.json records for binaries: star 1's count,
        # which MESA's binary suite prints
        # (binary/job/binary_test_suite_extras.inc:126-127), stops early
        # when star 1 becomes a point mass (binary/double_bh: 888 of 1022;
        # #693).
        run_stages = (outcome.steps,)
    step_diff = (
        _step_gate.first_step_difference(run_stages, mesa_stages)
        if outcome.status == "ok" and max_steps is None
        else ""
    )
    if enforce_step_counts:
        # A stored row carries the step notes of the MESA table it was
        # judged against; drop them so it is judged against the current one.
        comp_err = _step_gate._drop_step_notes(comp_err)
    if enforce_step_counts and step_diff and step_diff not in comp_err:
        comp_err = "; ".join(filter(None, [comp_err, step_diff]))
    # The enforced gate fails closed: missing stage counts or a different
    # number of stages cannot pass. An artifact case has its own exact step
    # check (``artifact.required_steps``).
    step_gate = (
        _step_gate.enforced_step_difference(run_stages, mesa_stages)
        if enforce_step_counts
        and outcome.status == "ok"
        and max_steps is None
        and spec.reference_status == "mesa_26_4_1"
        else ""
    )
    is_undeclared = False
    is_stale_gap = False

    full_comp = _evaluate_full_history_comparison(
        spec,
        outcome,
        base,
        ref_file,
        stage_ok,
        max_steps=max_steps,
        exact_row_match=respect_intervals,
        precomputed_full_comparison=precomputed_full_comparison,
        preserve_legacy_verdict=preserve_legacy_verdict,
        full_stages=full_stages,
        ref_case_dir_override=full_chain_dir,
    )

    if max_steps is not None:
        mode_note = (
            f" (numerics_mode={outcome.numerics_mode})"
            if outcome.numerics_mode != "strict"
            else ""
        )
        if outcome.status == "ok":
            verdict = f"smoke: {outcome.steps} steps{mode_note}{smoke_note}"
        else:
            verdict = (
                f"smoke: {outcome.status} ({outcome.steps} steps)"
                f"{mode_note}{smoke_note}"
            )
    elif spec.reference_status == "no_reference_yet":
        verdict = "no reference yet"
    elif spec.reference_status == "interim_0b2e6bb":
        if outcome.numerics_mode != "strict":
            verdict = f"diagnostic (numerics_mode={outcome.numerics_mode})"
            is_undeclared = True
        elif outcome.status in ("timeout", "oom_killed"):
            verdict = f"interim reference ({outcome.status})"
        elif outcome.status != "ok" or comp is None:
            verdict = "interim reference (run failed)"
        elif not term_ok:
            verdict = "interim reference (wrong termination)"
        elif tol_ok:
            verdict = "interim reference (within tol)"
        else:
            verdict = "interim reference (outside tol)"
        if outcome.numerics_mode != "strict":
            pass
        elif verdict == "interim reference (within tol)":
            is_stale_gap = history_gap is not None
        else:
            is_undeclared = history_gap is None
    elif outcome.numerics_mode != "strict":
        # #143: non-strict runs can never pass and are recorded as
        # diagnostic.
        verdict = f"diagnostic (numerics_mode={outcome.numerics_mode})"
        is_undeclared = True
    else:
        has_missing_stage_logs = full_comp is not None and (
            (
                full_comp.first_diff is not None
                and full_comp.first_diff.kind == "asymmetric_stage_logs"
            )
            or any(
                p.part == "stage_logs"
                or (
                    p.first_diff is not None
                    and p.first_diff.kind == "asymmetric_stage_logs"
                )
                for p in full_comp.parts
            )
        )
        if outcome.status == "ok" and term_ok and tol_ok:
            if spec.uses_pulsation_scaffolding:
                verdict = f"scaffolding ({spec.scaffolding_issue})"
            elif spec.uses_library_extras or spec.extras_status == "unported":
                # A case whose upstream extras logic is not executed did not
                # run what upstream runs, so it cannot count as passing.
                if history_gap is not None:
                    verdict = f"declared gap ({history_gap.issue})"
                else:
                    verdict = "fail (undeclared)"
                    is_undeclared = True
            elif step_gate:
                # Within every tolerance but another step count than MESA,
                # or no per-stage counts to compare (#546): not a
                # pass.
                if step_gate not in comp_err:
                    comp_err = "; ".join(filter(None, [comp_err, step_gate]))
                if history_gap is not None:
                    verdict = f"declared gap ({history_gap.issue})"
                else:
                    verdict = "fail (step count)"
                    is_undeclared = True
            elif preserve_legacy_verdict in (
                "pass",
                "unmeasured (pre-strict)",
            ):
                # Stored pre-#143 baseline rows lacking bit-identity
                # evidence cannot count as passes (#143).
                verdict = "unmeasured (pre-strict)"
                is_stale_gap = False
            else:
                if (
                    spec.reference_status == "mesa_26_4_1_artifact"
                    and spec.artifact
                ):
                    strict_identical = (
                        artifact_comparison is not None
                        and artifact_comparison.ok
                        and artifact_comparison.byte_identical
                    )
                    full_io_error = False
                else:
                    strict_identical = (
                        full_comp is not None
                        and full_comp.status == "bit_identical"
                        and full_comp.bit_identical
                        and all(
                            p.reference_kind != "thinned_track"
                            for p in full_comp.parts
                        )
                    )
                    full_io_error = full_comp is not None and (
                        full_comp.status in ("error", "no_history")
                        or has_missing_stage_logs
                    )

                strict_step_diff = (
                    _step_gate.enforced_step_difference(run_stages, mesa_stages)
                    if (
                        strict_identical
                        and not has_missing_stage_logs
                        and max_steps is None
                        and spec.reference_status == "mesa_26_4_1"
                    )
                    else ""
                )
                if strict_step_diff:
                    if strict_step_diff not in comp_err:
                        comp_err = "; ".join(
                            filter(None, [comp_err, strict_step_diff])
                        )
                    if history_gap is not None:
                        verdict = f"declared gap ({history_gap.issue})"
                    else:
                        verdict = "fail (step count)"
                        is_undeclared = True
                elif strict_identical and not has_missing_stage_logs:
                    verdict = (
                        "pass" if enforce_artifacts else "pass (history only)"
                    )
                    is_stale_gap = history_gap is not None
                elif full_io_error:
                    if full_comp is not None and full_comp.error:
                        err_s = _step_gate._sanitize_error_message(
                            full_comp.error
                        )
                        if err_s and err_s not in comp_err:
                            comp_err = "; ".join(
                                filter(None, [comp_err, err_s])
                            )
                    elif (
                        full_comp is not None
                        and full_comp.status == "no_history"
                        and "no history comparison rows" not in comp_err
                    ):
                        comp_err = "; ".join(
                            filter(
                                None, [comp_err, "no history comparison rows"]
                            )
                        )
                    if has_missing_stage_logs:
                        # A multi-part shared-LOGS case lacking stage_logs/ on
                        # either side must fail explicitly (never 'diverged' or
                        # pass).
                        verdict = "fail (missing stage_logs)"
                        is_undeclared = True
                    elif history_gap is not None:
                        verdict = f"declared gap ({history_gap.issue})"
                    else:
                        verdict = "fail (undeclared)"
                        is_undeclared = True
                else:
                    if (
                        full_comp is not None
                        and full_comp.error
                        and spec.reference_status != "mesa_26_4_1_artifact"
                    ):
                        err_s = _step_gate._sanitize_error_message(
                            full_comp.error
                        )
                        if err_s and err_s not in comp_err:
                            comp_err = "; ".join(
                                filter(None, [comp_err, err_s])
                            )
                    if (
                        spec.reference_status == "mesa_26_4_1_artifact"
                        and artifact_comparison is not None
                        and not artifact_comparison.byte_identical
                        and artifact_comparison.message
                        and artifact_comparison.message not in comp_err
                    ):
                        comp_err = "; ".join(
                            filter(
                                None, [comp_err, artifact_comparison.message]
                            )
                        )
                    if history_gap is not None:
                        verdict = f"tolerance pass ({history_gap.issue})"
                        is_stale_gap = False
                    else:
                        verdict = "fail (not bit-identical)"
                        is_undeclared = True
        elif has_missing_stage_logs:
            if full_comp is not None and full_comp.error:
                err_s = _step_gate._sanitize_error_message(full_comp.error)
                if err_s and err_s not in comp_err:
                    comp_err = "; ".join(filter(None, [comp_err, err_s]))
            verdict = "fail (missing stage_logs)"
            is_undeclared = True
        elif history_gap is not None:
            verdict = f"declared gap ({history_gap.issue})"
        elif outcome.status in ("timeout", "oom_killed"):
            # A run cut off by its time or memory budget is inconclusive: it
            # never counts as passing, and the baseline gate checks it as a
            # prefix of the committed row (#447).
            verdict = f"inconclusive ({outcome.status})"
        elif outcome.status == "diverged":
            # Stopped by --early-stop-on-divergence: a tracked column was
            # already out of its along-track tolerance, so the case cannot
            # pass (#554). The column and age are in the message.
            verdict = "fail (early stop)"
            is_undeclared = True
        elif outcome.status == "step_overrun":
            # Stopped by the step cap: the run passed 1.5 x MESA's step
            # count, so it cannot take MESA's step count (#546) and
            # fails outright rather than being inconclusive (#640).
            verdict = "fail (step overrun)"
            is_undeclared = True
        else:
            verdict = "fail (undeclared)"
            is_undeclared = True

    if enforce_artifacts:
        if artifacts_comparison is None:
            if verdict == "pass" or verdict.startswith("tolerance pass"):
                comp_err = "; ".join(
                    filter(
                        None,
                        [comp_err, "artifact: missing artifacts_comparison"],
                    )
                )
                verdict = "fail (artifact)"
                is_undeclared = True
                is_stale_gap = False
        else:
            artifact_missing_ref = artifacts_comparison.status == "no_reference"
            artifact_failed = (
                not artifacts_comparison.ok
            ) or artifact_missing_ref
            if artifact_failed:
                art_err = artifacts_comparison.first_failure_summary()
                if not art_err and artifact_missing_ref:
                    art_err = (
                        "no reference artifacts "
                        f"({artifacts_comparison.total_run_files} run files)"
                    )
                if art_err and art_err not in comp_err:
                    comp_err = "; ".join(
                        filter(None, [comp_err, f"artifact: {art_err}"])
                    )
                if verdict == "pass" or verdict.startswith("tolerance pass"):
                    if gap is not None and gap.gap_kind == "artifact":
                        verdict = f"declared gap ({gap.issue})"
                        is_undeclared = False
                        is_stale_gap = False
                        gap_issue = gap.issue
                        gap_reason = gap.reason
                    else:
                        verdict = "fail (artifact)"
                        is_undeclared = True
                        is_stale_gap = False
            elif (
                gap is not None
                and gap.gap_kind == "artifact"
                and (verdict == "pass" or verdict.startswith("tolerance pass"))
            ):
                is_stale_gap = True
                gap_issue = gap.issue
                gap_reason = gap.reason

    mesa_total_steps, mesa_total_retries = (
        _reference_paths.extract_reference_total_counts(
            spec,
            root_dir=base,
            ref_file=ref_file,
            mesa_stats=mesa_stats,
            mesa_stages=mesa_stages,
        )
    )
    total_counts = (mesa_total_steps, mesa_total_retries)

    return _verdict_types.CaseHarnessRecord(
        suite=spec.suite,
        case=spec.case,
        reference_status=spec.reference_status,
        reference_path=spec.reference_path,
        required_termination=spec.required_termination,
        verdict=verdict,
        executed=True,
        run_status=outcome.status,
        observed_termination=outcome.termination_code,
        termination_matches=term_ok,
        steps=outcome.steps,
        retries=(
            outcome.star1_retries
            if spec.suite == "binary" and outcome.star1_retries is not None
            else outcome.retries
        ),
        wall_time_sec=outcome.wall_time_sec,
        peak_rss_gb=outcome.peak_rss_gb,
        known_gap_issue=gap_issue,
        known_gap_reason=gap_reason,
        comparison=comp,
        error_message=comp_err,
        is_undeclared_failure=is_undeclared,
        is_stale_known_gap=is_stale_gap,
        controls_ignored=outcome.controls_ignored,
        n_controls_ignored=outcome.n_controls_ignored,
        strict_rejection=_step_gate._sanitize_error_message(
            outcome.strict_rejection
        ),
        extras_unported_issue=(
            spec.extras_issue if spec.extras_status == "unported" else ""
        ),
        component_comparisons=comp_map,
        has_component_error=has_comp_err,
        iters=run_iters,
        mean_iters=run_mean_iters,
        stage_steps=run_stages,
        mesa_stage_steps=mesa_stages,
        stages_total=outcome.stages_total,
        stage_reached=outcome.stage_reached,
        star1_final_model_number=outcome.star1_final_model_number,
        artifact_comparison=artifact_comparison,
        stage_counters=outcome.stage_counters,
        mesa_steps=mesa_stats.steps if mesa_stats is not None else None,
        final_stage_steps=run_final_steps,
        mesa_retries=mesa_stats.retries if mesa_stats is not None else None,
        mesa_total_steps=total_counts[0],
        mesa_total_retries=total_counts[1],
        mesa_iters=mesa_stats.iters_sum if mesa_stats is not None else None,
        mesa_mean_iters=(
            mesa_stats.mean_iters if mesa_stats is not None else None
        ),
        mesa_iters_rows=(
            mesa_stats.iters_rows if mesa_stats is not None else 0
        ),
        full_comparison=full_comp,
        artifacts_comparison=artifacts_comparison,
        numerics_mode=outcome.numerics_mode,
        rates_cache_state=outcome.rates_cache_state,
        extras_language=outcome.extras_language,
        extras_handler=outcome.extras_handler,
    )
