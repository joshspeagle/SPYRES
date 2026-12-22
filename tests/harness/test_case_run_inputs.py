# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests of the input validation behind the ``case-run`` workflow."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import types

import pytest
import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
KNOWN = {("star", "1.3M_ms_high_Z"), ("star", "ns_h"), ("binary", "x")}


def _load() -> types.ModuleType:
    path = REPO_ROOT / "scripts" / "ci" / "case_run_inputs.py"
    spec = importlib.util.spec_from_file_location("case_run_inputs", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cri = _load()


def test_parse_cases_valid_list_keeps_order_and_drops_duplicates() -> None:
    got = cri.parse_cases("star/ns_h  binary/x star/ns_h", KNOWN)
    assert got == [("star", "ns_h"), ("binary", "x")]


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "   ",
        "ns_h",
        "star/unknown",
        "star/ns_h;id",
        "star/$(id)",
        "../star/ns_h",
        "star/ns_h/extra",
    ],
)
def test_parse_cases_rejects_malformed_or_unknown_tokens(raw: str) -> None:
    with pytest.raises(cri.InputError):
        cri.parse_cases(raw, KNOWN)


def test_parse_cases_rejects_more_than_sixteen_cases() -> None:
    known = {("star", f"c{i}") for i in range(17)}
    raw = " ".join(f"star/c{i}" for i in range(17))
    with pytest.raises(cri.InputError, match="at most 16"):
        cri.parse_cases(raw, known)
    assert len(cri.parse_cases(" ".join(raw.split()[:16]), known)) == 16


def _env(**over: str) -> dict[str, str]:
    env = {
        "CASES": "star/1.3M_ms_high_Z",
        "MODE": "harness",
        "WINDOW": "",
        "TIMEOUT_SEC": "3000",
        "MAX_RSS_GB": "5.5",
    }
    env.update(over)
    return env


def test_plan_builds_matrix_and_timeout_with_45_minute_headroom() -> None:
    out = cri.plan(_env(CASES="star/1.3M_ms_high_Z"), REPO_ROOT)
    assert json.loads(out["matrix"]) == {
        "include": [
            {
                "suite": "star",
                "case": "1.3M_ms_high_Z",
                "id": "star-1.3M_ms_high_Z",
                "timeout_sec": 3000,
                "job_minutes": 95,
            }
        ]
    }
    assert out["job_minutes"] == "95"
    assert out["compare_artifacts"] == "true"
    assert out["artifacts_run_id"] == ""


def test_plan_without_timeout_uses_the_per_case_budget() -> None:
    out = cri.plan(
        _env(CASES="star/ns_h star/1.3M_ms_high_Z", TIMEOUT_SEC=""), REPO_ROOT
    )
    rows = json.loads(out["matrix"])["include"]
    budgets = cri.case_budget_table(REPO_ROOT)
    assert [r["timeout_sec"] for r in rows] == [
        budgets[("star", "ns_h")],
        budgets[("star", "1.3M_ms_high_Z")],
    ]
    assert rows[0]["timeout_sec"] != rows[1]["timeout_sec"]
    assert out["job_minutes"] == str(max(r["job_minutes"] for r in rows))


def test_plan_allows_19800_seconds_within_the_355_minute_job_limit() -> None:
    assert cri.MAX_TIMEOUT_SEC == 19800
    out = cri.plan(_env(TIMEOUT_SEC="19800"), REPO_ROOT)
    row = json.loads(out["matrix"])["include"][0]
    assert row["timeout_sec"] == 19800
    # 330 minutes of run plus 25 of headroom fill the 355-minute job.
    assert row["job_minutes"] == cri.MAX_JOB_MIN == 355
    out = cri.plan(_env(TIMEOUT_SEC="17100"), REPO_ROOT)
    row = json.loads(out["matrix"])["include"][0]
    assert row["job_minutes"] == 285 + cri.HEADROOM_MIN


@pytest.mark.parametrize(
    "over",
    [
        {"MODE": "bogus"},
        {"TIMEOUT_SEC": "0"},
        {"TIMEOUT_SEC": "abc"},
        {"TIMEOUT_SEC": "99999"},
        {"TIMEOUT_SEC": "19801"},
        {"MAX_RSS_GB": "nan"},
        {"MAX_RSS_GB": "64"},
        {"WINDOW": "w1"},
        {"MODE": "compare", "WINDOW": "w1;rm"},
        {"RESPECT_INTERVALS": "yes"},
        {"RESPECT_INTERVALS": "true;rm"},
        {"COMPARE_ARTIFACTS": "yes"},
        {"COMPARE_ARTIFACTS": "true", "ARTIFACTS_RUN_ID": "12;rm"},
        {"COMPARE_ARTIFACTS": "true", "ARTIFACTS_RUN_ID": "0"},
        {"COMPARE_ARTIFACTS": "false", "ARTIFACTS_RUN_ID": "123"},
        {"MODE": "trace", "COMPARE_ARTIFACTS": "true", "ARTIFACTS_RUN_ID": "1"},
        {
            "MODE": "compare",
            "COMPARE_ARTIFACTS": "true",
            "ARTIFACTS_RUN_ID": "1",
        },
        {
            "MODE": "determinism",
            "COMPARE_ARTIFACTS": "true",
            "ARTIFACTS_RUN_ID": "1",
        },
    ],
)
def test_plan_rejects_invalid_inputs(over: dict[str, str]) -> None:
    with pytest.raises(cri.InputError):
        cri.plan(_env(**over), REPO_ROOT)


def test_plan_compare_artifacts_supports_bundle_default_and_run_id_override(
    tmp_path: pathlib.Path,
) -> None:
    """Harness mode defaults to mesa_artifacts and allows run-id override."""
    out_default = cri.plan(_env(COMPARE_ARTIFACTS="true"), REPO_ROOT)
    assert out_default["compare_artifacts"] == "true"
    assert out_default["artifacts_run_id"] == ""

    out_override = cri.plan(
        _env(COMPARE_ARTIFACTS="true", ARTIFACTS_RUN_ID="48300000000"),
        REPO_ROOT,
    )
    assert out_override["compare_artifacts"] == "true"
    assert out_override["artifacts_run_id"] == "48300000000"

    out_off = cri.plan(_env(COMPARE_ARTIFACTS="false"), REPO_ROOT)
    assert out_off["compare_artifacts"] == "false"
    assert out_off["artifacts_run_id"] == ""

    # Non-harness modes ignore the workflow default compare_artifacts=true.
    for mode in ("trace", "compare", "determinism"):
        out_mode = cri.plan(
            _env(MODE=mode, COMPARE_ARTIFACTS="true"), REPO_ROOT
        )
        assert out_mode["compare_artifacts"] == "false"
        assert out_mode["artifacts_run_id"] == ""

    # Missing mesa_artifacts declaration fails closed without artifacts_run_id.
    mini = tmp_path / "repo"
    (mini / "benchmarks" / "history_harness").mkdir(parents=True)
    (mini / "src" / "spyres" / "data").mkdir(parents=True)
    (mini / "benchmarks" / "history_harness" / "case_manifest.toml").write_text(
        '[[cases]]\nsuite = "star"\ncase = "1.3M_ms_high_Z"\n',
        encoding="utf-8",
    )
    (mini / "src" / "spyres" / "data" / "bundles.toml").write_text(
        '[[bundles]]\nname = "mesa_histories"\n',
        encoding="utf-8",
    )
    with pytest.raises(cri.InputError, match="mesa_artifacts"):
        cri.plan(_env(COMPARE_ARTIFACTS="true"), mini)


@pytest.mark.parametrize("mode", ["trace", "harness", "compare"])
@pytest.mark.parametrize("ri", ["", "true", "false", "TRUE"])
def test_plan_accepts_valid_respect_intervals_across_modes(
    mode: str, ri: str
) -> None:
    out = cri.plan(_env(MODE=mode, RESPECT_INTERVALS=ri), REPO_ROOT)
    rows = json.loads(out["matrix"])["include"]
    assert len(rows) == 1


def test_resolve_dump_finds_first_window_dump(tmp_path: pathlib.Path) -> None:
    dump = tmp_path / "mesa_stepdumps" / "star" / "ns_h.stepdump"
    dump.parent.mkdir(parents=True)
    dump.write_text("#steps_per_star: 3\n")
    got = cri.resolve_dump(tmp_path, "star", "ns_h", "", KNOWN)
    assert got == dump


def test_resolve_dump_reports_missing_dump_and_unknown_case(
    tmp_path: pathlib.Path,
) -> None:
    with pytest.raises(cri.InputError, match="no MESA step dump"):
        cri.resolve_dump(tmp_path, "star", "ns_h", "", KNOWN)
    with pytest.raises(cri.InputError, match="manifest"):
        cri.resolve_dump(tmp_path, "star", "nope", "", KNOWN)


def test_window_trace_args_read_stage_and_occurrence_from_the_id() -> None:
    assert cri.window_trace_args("ns_h_s2_k1_m90_n12") == ["--stage", "2"]
    assert cri.window_trace_args("wd_stable_h_burn_s1_k2_m70_n12") == [
        "--occurrence",
        "2",
    ]
    assert cri.window_trace_args("make_planets_s3_k2_m9_n3") == [
        "--stage",
        "3",
        "--occurrence",
        "2",
    ]


def test_window_trace_args_default_window_selects_nothing() -> None:
    assert cri.window_trace_args("") == []
    assert cri.window_trace_args("x_s1_k1_m1_n3") == []


def test_window_trace_args_reject_an_id_without_window_fields() -> None:
    with pytest.raises(cri.InputError):
        cri.window_trace_args("ns_h_window")


def test_plan_determinism_budgets_two_runs_per_repeat() -> None:
    out = cri.plan(
        _env(MODE="determinism", TIMEOUT_SEC="360", REPEAT="20"), REPO_ROOT
    )
    row = json.loads(out["matrix"])["include"][0]
    assert row["timeout_sec"] == 360
    # 40 runs of 360 s are 240 minutes, plus the headroom.
    assert row["job_minutes"] == 240 + cri.HEADROOM_MIN


@pytest.mark.parametrize(
    "over",
    [
        {"MODE": "harness", "REPEAT": "2"},
        {"MODE": "determinism", "REPEAT": "0"},
        {"MODE": "determinism", "REPEAT": "51"},
        {"MODE": "determinism", "REPEAT": "2;rm"},
        {"MODE": "determinism", "REPEAT": "30", "TIMEOUT_SEC": "360"},
    ],
)
def test_plan_rejects_bad_repeat(over: dict[str, str]) -> None:
    with pytest.raises(cri.InputError):
        cri.plan(_env(**over), REPO_ROOT)


def test_plan_photo_restart_check_harness_only() -> None:
    out_on = cri.plan(_env(PHOTO_RESTART_CHECK="true"), REPO_ROOT)
    assert out_on["photo_restart_check"] == "true"
    out_off = cri.plan(_env(PHOTO_RESTART_CHECK="false"), REPO_ROOT)
    assert out_off["photo_restart_check"] == "false"
    with pytest.raises(cri.InputError, match="harness"):
        cri.plan(_env(MODE="trace", PHOTO_RESTART_CHECK="true"), REPO_ROOT)


def test_plan_via_config_harness_only() -> None:
    out_default = cri.plan(_env(), REPO_ROOT)
    assert out_default["via_config"] == "false"
    out_on = cri.plan(_env(VIA_CONFIG="true"), REPO_ROOT)
    assert out_on["via_config"] == "true"
    out_off = cri.plan(_env(VIA_CONFIG="false"), REPO_ROOT)
    assert out_off["via_config"] == "false"
    with pytest.raises(cri.InputError, match="bad via_config"):
        cri.plan(_env(VIA_CONFIG="yes"), REPO_ROOT)
    with pytest.raises(cri.InputError, match="harness"):
        cri.plan(_env(MODE="trace", VIA_CONFIG="true"), REPO_ROOT)


def test_plan_rust_extras_harness_only_and_validates_booleans() -> None:
    out_default = cri.plan(_env(), REPO_ROOT)
    assert out_default["rust_extras"] == "false"
    out_on = cri.plan(_env(RUST_EXTRAS="true"), REPO_ROOT)
    assert out_on["rust_extras"] == "true"
    out_off = cri.plan(_env(RUST_EXTRAS="false"), REPO_ROOT)
    assert out_off["rust_extras"] == "false"
    with pytest.raises(cri.InputError, match="bad rust_extras"):
        cri.plan(_env(RUST_EXTRAS="maybe"), REPO_ROOT)
    for mode in ("trace", "compare", "determinism"):
        with pytest.raises(cri.InputError, match="harness"):
            cri.plan(_env(MODE=mode, RUST_EXTRAS="true"), REPO_ROOT)
    with pytest.raises(cri.InputError, match="cannot be combined"):
        cri.plan(_env(VIA_CONFIG="true", RUST_EXTRAS="true"), REPO_ROOT)


def test_plan_spyres_run_harness_only_and_mutually_exclusive() -> None:
    """``spyres_run`` is harness-only and excludes other execution modes."""
    out_default = cri.plan(_env(), REPO_ROOT)
    assert out_default["spyres_run"] == "false"
    out_on = cri.plan(_env(SPYRES_RUN="true"), REPO_ROOT)
    assert out_on["spyres_run"] == "true"
    out_off = cri.plan(_env(SPYRES_RUN="false"), REPO_ROOT)
    assert out_off["spyres_run"] == "false"
    with pytest.raises(cri.InputError, match="bad spyres_run"):
        cri.plan(_env(SPYRES_RUN="maybe"), REPO_ROOT)
    for mode in ("trace", "compare", "determinism"):
        with pytest.raises(cri.InputError, match="harness"):
            cri.plan(_env(MODE=mode, SPYRES_RUN="true"), REPO_ROOT)
    with pytest.raises(cri.InputError, match="cannot be combined"):
        cri.plan(_env(SPYRES_RUN="true", VIA_CONFIG="true"), REPO_ROOT)
    with pytest.raises(cri.InputError, match="cannot be combined"):
        cri.plan(_env(SPYRES_RUN="true", RUST_EXTRAS="true"), REPO_ROOT)


def test_case_run_workflow_declares_spyres_run_input() -> None:
    """``case-run.yml`` parses cleanly and wires ``spyres_run`` end to end."""
    wf_path = REPO_ROOT / ".github" / "workflows" / "case-run.yml"
    wf = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
    # PyYAML 1.1 parses top-level `on` as boolean True.
    triggers = wf.get("on", wf.get(True))
    sr_input = triggers["workflow_dispatch"]["inputs"]["spyres_run"]
    assert sr_input["type"] == "boolean"
    assert sr_input["default"] is False
    plan_job = wf["jobs"]["plan"]
    assert plan_job["outputs"]["spyres_run"] == (
        "${{ steps.plan.outputs.spyres_run }}"
    )
    plan_step = next(s for s in plan_job["steps"] if s.get("id") == "plan")
    assert plan_step["env"]["SPYRES_RUN"] == "${{ inputs.spyres_run }}"
    run_step = next(
        s for s in wf["jobs"]["case"]["steps"] if s.get("id") == "run"
    )
    assert (
        run_step["env"]["SPYRES_RUN"] == "${{ needs.plan.outputs.spyres_run }}"
    )
    assert "scripts/ci/check_spyres_run_case.py" in run_step["run"]
    assert 'if [ "$SPYRES_RUN" = "true" ]; then' in run_step["run"]


def test_case_run_workflow_checks_verdict_before_exit() -> None:
    """``case-run.yml`` runs ``check-verdict`` and keeps uploads running."""
    wf_path = REPO_ROOT / ".github" / "workflows" / "case-run.yml"
    wf = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
    steps = wf["jobs"]["case"]["steps"]
    run_step = next(s for s in steps if s.get("id") == "run")
    script = run_step["run"]
    verdict_pos = script.index("case_run_inputs.py check-verdict")
    summary_pos = script.index('"$GITHUB_STEP_SUMMARY"')
    exit_file_pos = script.index('echo "$STATUS" > "$OUT_DIR/exit_status.txt"')
    exit_pos = script.index('exit "$STATUS"')
    assert verdict_pos < summary_pos < exit_file_pos < exit_pos
    assert (
        'if [ "$COMPARE_ARTIFACTS" != "true" ] && '
        '[ "$SPYRES_RUN" != "true" ]; then'
    ) in script
    assert "VERDICT_ARGS+=(--allow-history-only)" in script
    assert 'if [ "$STATUS" -eq 0 ] && [ "$VERDICT_STATUS" -ne 0 ]; then' in (
        script
    )
    upload_step = next(
        s for s in steps if s.get("name") == "Upload case outputs"
    )
    assert upload_step["if"] == "always()"


def _write_case_table(
    path: pathlib.Path, cases: list[dict[str, object]]
) -> pathlib.Path:
    path.write_text(json.dumps({"cases": cases}), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("verdict", "allow_hist", "expected"),
    [
        ("pass", False, True),
        ("tolerance pass (#123)", False, True),
        ("declared gap (#456)", False, True),
        ("pass (history only)", False, False),
        ("pass (history only)", True, True),
        ("fail (undeclared)", False, False),
        ("fail (artifact)", False, False),
        ("fail (step count)", False, False),
        ("fail (not bit-identical)", False, False),
        ("fail (missing stage_logs)", False, False),
        ("fail (early stop)", False, False),
        ("fail (step overrun)", False, False),
        ("inconclusive (timeout)", False, False),
        ("inconclusive (oom_killed)", False, False),
        ("diagnostic (numerics_mode=fast)", False, False),
        ("scaffolding (#789)", False, False),
        ("unmeasured (pre-strict)", False, False),
        ("no reference yet", False, False),
        ("not run", False, False),
        ("smoke: 5 steps", False, False),
        ("interim reference (within tol)", False, False),
        ("tolerance pass ()", False, False),
        ("declared gap ()", False, False),
        ("pass extra", False, False),
    ],
)
def test_check_verdict_classifies_harness_verdicts(
    tmp_path: pathlib.Path,
    verdict: str,
    allow_hist: bool,
    expected: bool,
) -> None:
    """``check-verdict`` accepts only ``pass`` and declared verdicts."""
    tbl = _write_case_table(
        tmp_path / "case_table.json",
        [
            {
                "suite": "star",
                "case": "T_tau_gradr",
                "verdict": verdict,
                "steps_pair": "50 (50)",
                "artifacts_comparison": {
                    "status": "ok",
                    "identical_files": 46,
                    "total_ref_files": 46,
                    "differing_files": 0,
                    "missing_run_files": 0,
                    "extra_run_files": 0,
                },
            }
        ],
    )
    summary_file = tmp_path / "summary.md"
    args = ["check-verdict", "--case-table", str(tbl)]
    args += ["--summary-out", str(summary_file)]
    if allow_hist:
        args.append("--allow-history-only")
    rc = cri.main(args)
    assert rc == (0 if expected else 1)
    text = summary_file.read_text(encoding="utf-8")
    assert text == (
        f"- star/T_tau_gradr: verdict={verdict} | steps=50 (50) "
        "| artifacts=46/46 identical\n"
    )


def test_check_verdict_formats_artifact_diffs_and_absent_counts(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Summary lines report artifact mismatches and ``n/a`` when absent."""
    tbl = _write_case_table(
        tmp_path / "case_table.json",
        [
            {
                "suite": "astero",
                "case": "surface_effects",
                "verdict": "fail (artifact)",
                "steps_pair": "1 (1)",
                "artifacts_comparison": {
                    "status": "differs",
                    "identical_files": 2,
                    "total_ref_files": 13,
                    "differing_files": 1,
                    "missing_run_files": 9,
                    "extra_run_files": 1,
                },
            },
            {
                "suite": "binary",
                "case": "jdot_gr_check",
                "verdict": "declared gap (#999)",
                "steps": 231,
            },
            {
                "suite": "star",
                "case": "no_art_ref",
                "verdict": "pass",
                "steps_pair": "10 (10)",
                "artifacts_comparison": {
                    "status": "no_reference",
                    "total_run_files": 2,
                },
            },
        ],
    )
    rc = cri.main(["check-verdict", "--case-table", str(tbl)])
    assert rc == 1
    out = capsys.readouterr().out.splitlines()
    assert out == [
        "- astero/surface_effects: verdict=fail (artifact) | steps=1 (1) "
        "| artifacts=2/13 identical (diff=1 miss=9 extra=1)",
        "- binary/jdot_gr_check: verdict=declared gap (#999) | steps=231 "
        "| artifacts=n/a",
        "- star/no_art_ref: verdict=pass | steps=10 (10) "
        "| artifacts=no_ref (run=2)",
    ]


@pytest.mark.parametrize(
    "kind", ["missing", "malformed", "not_object", "empty_cases", "bad_row"]
)
def test_check_verdict_fails_on_missing_empty_or_malformed_table(
    tmp_path: pathlib.Path,
    kind: str,
) -> None:
    """Missing, unparseable, empty, or malformed tables exit ``1``."""
    tbl = tmp_path / "case_table.json"
    if kind == "malformed":
        tbl.write_text("{not json", encoding="utf-8")
    elif kind == "not_object":
        tbl.write_text("[]", encoding="utf-8")
    elif kind == "empty_cases":
        tbl.write_text('{"cases": []}', encoding="utf-8")
    elif kind == "bad_row":
        tbl.write_text('{"cases": [{"suite": "star"}]}', encoding="utf-8")
    summary_file = tmp_path / "summary.md"
    rc = cri.main(
        [
            "check-verdict",
            "--case-table",
            str(tbl),
            "--summary-out",
            str(summary_file),
        ]
    )
    assert rc == 1
    assert "verdict check failed" in summary_file.read_text(encoding="utf-8")
