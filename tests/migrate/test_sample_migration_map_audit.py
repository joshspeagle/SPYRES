# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit and live-map tests for ``scripts/audit/sample_migration_map_audit``."""

from __future__ import annotations

import importlib.util
import json
import math
import pathlib
import sys
from typing import Any

import pytest

pytestmark = pytest.mark.invariant

REPO_ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parents[2]
SCRIPT_PATH: pathlib.Path = (
    REPO_ROOT / "scripts" / "audit" / "sample_migration_map_audit.py"
)


def _load_sampler() -> Any:
    mod_name = "_spyres_sample_migration_map_audit_test"
    spec = importlib.util.spec_from_file_location(mod_name, SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(mod_name, None)
    return mod


def _make_valid_results_payload(plan: Any) -> dict[str, Any]:
    rows = []
    for row in plan.rows:
        rows.append(
            {
                "kind": row.kind,
                "module": row.module,
                "key": row.key,
                "mesa_source": row.mesa_source,
                "verdict": "agree",
                "upstream_ref": f"{row.mesa_source}",
                "spyres_ref": row.rust_target or "mock_target",
                "notes": "Synthetic test verdict.",
            }
        )
    return {"results": rows}


def test_allocation_formula_and_determinism_on_live_map() -> None:
    """Two draws return identical 166 unique rows covering all 42 strata."""
    sampler = _load_sampler()
    candidates = sampler.collect_ported_candidates(
        REPO_ROOT, git_rev="0c3b28acf"
    )
    plan_a = sampler.draw_stratified_sample(
        candidates, seed=20060200, base_sha="0c3b28acf"
    )
    plan_b = sampler.draw_stratified_sample(
        candidates, seed=20060200, base_sha="0c3b28acf"
    )

    assert plan_a.rows == plan_b.rows
    assert plan_a.strata == plan_b.strata
    assert plan_a.population_size == 10533
    assert plan_a.sample_size == 166
    assert len(plan_a.strata) == 42
    assert len({row.sort_key for row in plan_a.rows}) == 166

    by_kind_n: dict[str, int] = {}
    for st in plan_a.strata:
        expected_n = min(
            st.population, max(2, round(0.3 * math.sqrt(st.population)))
        )
        assert st.sample == expected_n
        assert st.sample >= min(2, st.population)
        by_kind_n[st.kind] = by_kind_n.get(st.kind, 0) + st.sample

    assert by_kind_n == {
        "column": 20,
        "control": 25,
        "field": 14,
        "hook": 9,
        "internal_write": 10,
        "routine": 88,
    }


def test_check_and_render_results_fail_closed(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``--check`` rejects missing, duplicate, bad verdict, and empty refs."""
    sampler = _load_sampler()
    candidates = sampler.collect_ported_candidates(
        REPO_ROOT, git_rev="0c3b28acf"
    )
    plan = sampler.draw_stratified_sample(
        candidates, seed=20060200, base_sha="0c3b28acf"
    )

    good_payload = _make_valid_results_payload(plan)
    good_path = tmp_path / "good.json"
    good_path.write_text(json.dumps(good_payload), encoding="utf-8")
    assert (
        sampler.main(["--base-sha", "0c3b28acf", "--check", str(good_path)])
        == 0
    )
    assert "166 / 10533" in capsys.readouterr().out

    assert (
        sampler.main(
            ["--base-sha", "0c3b28acf", "--render-results", str(good_path)]
        )
        == 0
    )
    rendered = capsys.readouterr().out
    assert "`agree` = 166" in rendered
    assert "`partial check` = 0" in rendered
    assert "- **Reading depth:**" in rendered
    assert (
        "| `agree` | `partial check` | `departure` | `map_inaccuracy` |"
        in rendered
    )
    assert "### Summary by Stratum" in rendered

    # partial_check passes --check and renders as `partial check`.
    partial_rows = [dict(r) for r in good_payload["results"]]
    partial_rows[0]["verdict"] = "partial_check"
    partial_path = tmp_path / "partial.json"
    partial_path.write_text(
        json.dumps({"results": partial_rows}), encoding="utf-8"
    )
    assert (
        sampler.main(["--base-sha", "0c3b28acf", "--check", str(partial_path)])
        == 0
    )
    assert "166 / 10533" in capsys.readouterr().out
    assert (
        sampler.main(
            ["--base-sha", "0c3b28acf", "--render-results", str(partial_path)]
        )
        == 0
    )
    partial_rendered = capsys.readouterr().out
    assert "`agree` = 165" in partial_rendered
    assert "`partial check` = 1" in partial_rendered
    assert "| `partial check` |" in partial_rendered
    assert "- **Reading depth:**" in partial_rendered
    assert "(`1`)" in partial_rendered

    # Missing one row fails closed.
    missing_payload = {"results": good_payload["results"][:-1]}
    missing_path = tmp_path / "missing.json"
    missing_path.write_text(json.dumps(missing_payload), encoding="utf-8")
    assert (
        sampler.main(["--base-sha", "0c3b28acf", "--check", str(missing_path)])
        == 1
    )
    assert "missing result" in capsys.readouterr().err

    # Duplicate row fails closed.
    dup_rows = [*good_payload["results"], good_payload["results"][0]]
    dup_path = tmp_path / "dup.json"
    dup_path.write_text(json.dumps({"results": dup_rows}), encoding="utf-8")
    assert (
        sampler.main(["--base-sha", "0c3b28acf", "--check", str(dup_path)]) == 1
    )
    assert "duplicate result" in capsys.readouterr().err

    # Invalid verdict fails closed.
    bad_verdict_rows = [dict(r) for r in good_payload["results"]]
    bad_verdict_rows[0]["verdict"] = "maybe"
    bad_verdict_path = tmp_path / "bad_verdict.json"
    bad_verdict_path.write_text(
        json.dumps({"results": bad_verdict_rows}), encoding="utf-8"
    )
    assert (
        sampler.main(
            ["--base-sha", "0c3b28acf", "--check", str(bad_verdict_path)]
        )
        == 1
    )
    assert "invalid verdict" in capsys.readouterr().err

    # Missing citation fails closed.
    no_ref_rows = [dict(r) for r in good_payload["results"]]
    no_ref_rows[0]["spyres_ref"] = "   "
    no_ref_path = tmp_path / "no_ref.json"
    no_ref_path.write_text(
        json.dumps({"results": no_ref_rows}), encoding="utf-8"
    )
    assert (
        sampler.main(["--base-sha", "0c3b28acf", "--check", str(no_ref_path)])
        == 1
    )
    assert "spyres_ref" in capsys.readouterr().err

    # Committed V2-R8 audit results pass against the archived base commit.
    audit_json = REPO_ROOT / "notes" / "audit" / "v2_r8_ported_rows_audit.json"
    assert (
        sampler.main(["--base-sha", "0c3b28acf", "--check", str(audit_json)])
        == 0
    )
    assert "166 / 10533" in capsys.readouterr().out

    # Invalid git_rev fails closed without falling back to the working tree.
    with pytest.raises(RuntimeError, match="git archive"):
        sampler.collect_ported_candidates(
            REPO_ROOT, git_rev="0000000000000000000000000000000000000000"
        )
