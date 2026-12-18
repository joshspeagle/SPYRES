# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit tests for `scripts/check_strict_determinism.py`."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import sys
from typing import Any

import pytest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SCRIPT_PATH = _REPO_ROOT / "scripts" / "check_strict_determinism.py"


def _load_script_module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "check_strict_determinism", _SCRIPT_PATH
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_default_cases_and_uncapped_trace_commands() -> None:
    """Default determinism check covers uncapped star and binary cases."""
    mod = _load_script_module()
    assert mod._DEFAULT_STEPS is None
    assert mod._DEFAULT_CASES == (
        ("star", "1.3M_ms_high_Z"),
        ("binary", "jdot_gr_check"),
    )

    uncapped_cmd = mod._build_trace_command(
        "star", "1.3M_ms_high_Z", pathlib.Path("out"), None
    )
    assert "--max-steps" not in uncapped_cmd
    assert "--allow-unsupported-controls" in uncapped_cmd
    assert "--extras-factory" in uncapped_cmd
    assert "tests.case_extras:resolve_case_extras" in uncapped_cmd

    capped_cmd = mod._build_trace_command(
        "binary", "jdot_gr_check", pathlib.Path("out"), 5
    )
    assert "--extras-factory" in capped_cmd
    assert "tests.case_extras:resolve_case_extras" in capped_cmd
    assert capped_cmd[-5:] == [
        "--numerics-mode",
        "strict",
        "--allow-unsupported-controls",
        "--max-steps",
        "5",
    ]


def test_collect_history_digests_supports_star_and_binary(
    tmp_path: pathlib.Path,
) -> None:
    """Collect strict history.data and binary_history.data digests cleanly."""
    mod = _load_script_module()

    star_dir = tmp_path / "star_out"
    (star_dir / "LOGS").mkdir(parents=True)
    (star_dir / "LOGS" / "history.data").write_text(
        "1 2 3 4\n"
        "version compiler math_backend date\n"
        '"r26.4.1" "rustc" "strict" "20261217"\n',
        encoding="utf-8",
    )
    star_files = mod._collect_history_digests(star_dir, "star")
    assert list(star_files) == ["LOGS/history.data"]
    assert star_files["LOGS/history.data"]["raw_date"] == "20261217"

    bin_dir = tmp_path / "bin_out"
    (bin_dir / "LOGS1").mkdir(parents=True)
    (bin_dir / "binary_history.data").write_text(
        '1 2 3\nversion age date\n"r26.4.1" 1.0 "20261217"\n',
        encoding="utf-8",
    )
    (bin_dir / "LOGS1" / "history.data").write_text(
        "1 2 3 4\n"
        "version compiler math_backend date\n"
        '"r26.4.1" "rustc" "strict" "20261217"\n',
        encoding="utf-8",
    )
    bin_files = mod._collect_history_digests(bin_dir, "binary")
    assert list(bin_files) == ["LOGS1/history.data", "binary_history.data"]
    assert bin_files["binary_history.data"]["raw_date"] == "20261217"

    (star_dir / "LOGS" / "history.data").write_text(
        "1 2 3 4\n"
        "version compiler math_backend date\n"
        '"r26.4.1" "rustc" "fast" "20261217"\n',
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="strict"):
        mod._collect_history_digests(star_dir, "star")


def _format_padded_header(
    items: list[tuple[str, str]],
    col_names: list[str],
    row: list[str],
    *,
    width: int = 40,
) -> str:
    idx_line = "".join(f"{i:>{width}d} " for i in range(1, len(items) + 1))
    name_line = "".join(f"{k:>{width}s} " for k, _ in items)
    val_line = "".join(f"{v:>{width}s} " for _, v in items)
    c_idx = "".join(f"{i:>{width}d} " for i in range(1, len(col_names) + 1))
    c_name = "".join(f"{c:>{width}s} " for c in col_names)
    d_line = "".join(f"{x:>{width}s} " for x in row)
    return "\n".join(
        [idx_line, name_line, val_line, "", c_idx, c_name, d_line, ""]
    )


def test_collect_history_digests_masks_header_date_for_star_and_binary(
    tmp_path: pathlib.Path,
) -> None:
    """Files differing only in header date yield equal normalized digests."""
    mod = _load_script_module()

    def write_pair(
        root: pathlib.Path, run_date: str, row_val: str = "1.0"
    ) -> dict[str, dict[str, Any]]:
        (root / "LOGS1").mkdir(parents=True, exist_ok=True)
        hist_hdr = _format_padded_header(
            [
                ("version_number", '"r26.4.1"'),
                ("compiler", '"rustc"'),
                ("math_backend", '"strict"'),
                ("date", f'"{run_date}"'),
                ("burn_min1", "5.0000000000000000e+01"),
            ],
            ["model_number", "star_age"],
            ["1", row_val],
        )
        bin_hdr = _format_padded_header(
            [
                ("version_number", '"r26.4.1"'),
                ("compiler", '"rustc"'),
                ("math_backend", '"strict"'),
                ("date", f'"{run_date}"'),
            ],
            ["model_number", "age"],
            ["1", row_val],
        )
        (root / "LOGS1" / "history.data").write_text(hist_hdr, encoding="utf-8")
        (root / "binary_history.data").write_text(bin_hdr, encoding="utf-8")
        digests: dict[str, dict[str, Any]] = mod._collect_history_digests(
            root, "binary"
        )
        return digests

    files_d1 = write_pair(tmp_path / "d1", "20261217")
    files_d2 = write_pair(tmp_path / "d2", "20261218")
    files_diff_data = write_pair(tmp_path / "d3", "20261218", row_val="2.0")

    assert mod._comparable_files(files_d1) == mod._comparable_files(files_d2)
    assert files_d1["LOGS1/history.data"]["raw_date"] == "20261217"
    assert files_d2["LOGS1/history.data"]["raw_date"] == "20261218"
    assert files_d2["binary_history.data"]["raw_date"] == "20261218"
    assert (
        files_d1["LOGS1/history.data"]["sha256"]
        == files_d2["LOGS1/history.data"]["sha256"]
    )
    assert (
        files_d1["binary_history.data"]["sha256"]
        == files_d2["binary_history.data"]["sha256"]
    )
    assert (
        files_d2["LOGS1/history.data"]["sha256"]
        != files_diff_data["LOGS1/history.data"]["sha256"]
    )


def test_collect_history_digests_fails_closed_on_missing_or_malformed_date(
    tmp_path: pathlib.Path,
) -> None:
    """Missing, duplicate, unquoted, or misaligned date headers fail closed."""
    mod = _load_script_module()

    cases = [
        (
            "missing_date",
            '1 2\nversion math_backend\n"r26.4.1" "strict"\n',
            "missing required 'date' column",
        ),
        (
            "duplicate_date",
            '1 2 3\nmath_backend date date\n"strict" "20261217" "20261218"\n',
            "duplicate 'date' columns",
        ),
        (
            "unquoted_date",
            '1 2 3\nmath_backend date age\n"strict" 20261217 1.0\n',
            "non-empty quoted token",
        ),
        (
            "empty_date",
            '1 2\nmath_backend date\n"strict" ""\n',
            "non-empty quoted token",
        ),
        (
            "count_mismatch",
            '1 2 3\nmath_backend date age\n"strict" "20261217"\n',
            "column/value count mismatch",
        ),
    ]
    for name, content, pattern in cases:
        star_dir = tmp_path / name
        (star_dir / "LOGS").mkdir(parents=True)
        (star_dir / "LOGS" / "history.data").write_text(
            content, encoding="utf-8"
        )
        with pytest.raises(RuntimeError, match=pattern):
            mod._collect_history_digests(star_dir, "star")

    bin_dir = tmp_path / "bin_missing_date"
    (bin_dir / "LOGS1").mkdir(parents=True)
    (bin_dir / "binary_history.data").write_text(
        '1 2\nversion age\n"r26.4.1" 1.0\n', encoding="utf-8"
    )
    (bin_dir / "LOGS1" / "history.data").write_text(
        '1 2\nmath_backend date\n"strict" "20261217"\n', encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="missing required 'date' column"):
        mod._collect_history_digests(bin_dir, "binary")


def _make_cross_arch_record(
    os_name: str, arch: str, bin_sha: str
) -> dict[str, Any]:
    sha_a = "a" * 64
    sha_b = "b" * 64
    return {
        "os": os_name,
        "arch": arch,
        "numerics_mode": "strict",
        "math_vector_count": 474_062,
        "math_vectors_sha256": sha_a,
        "evolution_suite": "star",
        "evolution_case": "1.3M_ms_high_Z",
        "evolution_max_steps": None,
        "history_bytes": 1000,
        "history_1t_sha256": sha_b,
        "history_4t_sha256": sha_b,
        "thread_1_vs_4_byte_identical": True,
        "cases": [
            {
                "suite": "star",
                "case": "1.3M_ms_high_Z",
                "max_steps": None,
                "history_bytes": 1000,
                "history_1t_sha256": sha_b,
                "history_4t_sha256": sha_b,
                "history_files": {
                    "LOGS/history.data": {"bytes": 1000, "sha256": sha_b}
                },
                "thread_1_vs_4_byte_identical": True,
            },
            {
                "suite": "binary",
                "case": "jdot_gr_check",
                "max_steps": None,
                "history_bytes": 500,
                "history_1t_sha256": bin_sha,
                "history_4t_sha256": bin_sha,
                "history_files": {
                    "binary_history.data": {"bytes": 500, "sha256": bin_sha}
                },
                "thread_1_vs_4_byte_identical": True,
            },
        ],
    }


def test_compare_jsons_detects_cross_arch_case_mismatch(
    tmp_path: pathlib.Path,
) -> None:
    """Compare uncapped multi-case JSON records across x86_64 and aarch64."""
    mod = _load_script_module()
    sha_c = "c" * 64
    p1 = tmp_path / "x86.json"
    p2 = tmp_path / "arm.json"
    p3 = tmp_path / "arm_bad.json"
    p1.write_text(
        json.dumps(_make_cross_arch_record("Linux", "x86_64", sha_c)),
        encoding="utf-8",
    )
    p2.write_text(
        json.dumps(_make_cross_arch_record("macOS", "arm64", sha_c)),
        encoding="utf-8",
    )
    p3.write_text(
        json.dumps(_make_cross_arch_record("macOS", "arm64", "d" * 64)),
        encoding="utf-8",
    )

    assert mod._compare_jsons([p1, p2]) == 0
    assert mod._compare_jsons([p1, p3]) == 1


def test_trace_summary_parsing_and_step_validation() -> None:
    """Steps and termination are read from the trace summary line."""
    mod = _load_script_module()
    out = (
        "warning: something\n"
        "suite=star case=demo status=ok term=log_L_upper_limit steps=346 "
        "retries=0 wall_s=1.0 peak_rss_gb=1.0 history=/x/history.data\n"
    )
    assert mod._parse_trace_summary(out) == ("log_L_upper_limit", 346)
    with pytest.raises(RuntimeError, match="no trace summary line"):
        mod._parse_trace_summary("nothing useful\n")

    good = {
        "history_bytes": 10,
        "history_1t_sha256": "a" * 64,
        "history_4t_sha256": "a" * 64,
        "thread_1_vs_4_byte_identical": True,
        "steps": 5,
    }
    assert mod._validate_digest_pair(good, "x") == []
    errs = mod._validate_digest_pair({**good, "steps": 0}, "x")
    assert any("steps must be > 0" in e for e in errs)


def test_stress_case_records_thread_and_repeat_mismatches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stress mode compares every run with the first and keeps going."""
    mod = _load_script_module()
    good = {"LOGS/history.data": {"bytes": 10, "sha256": "a" * 64}}
    bad = {"LOGS/history.data": {"bytes": 10, "sha256": "b" * 64}}
    calls: list[tuple[int, int]] = []

    def fake_run(
        suite: str,
        case: str,
        max_steps: int | None,
        threads: int,
        keep_dir: pathlib.Path | None = None,
    ) -> tuple[str, int, dict[str, dict[str, Any]], str, int]:
        calls.append((len(calls) // 2 + 1, threads))
        # Run 2 with 4 threads differs; run 3 with 1 thread fails.
        if calls[-1] == (2, 4):
            return "y" * 64, 10, bad, "max_age", 219
        if calls[-1] == (3, 1):
            raise RuntimeError("trace failed")
        return "x" * 64, 10, good, "max_age", 219

    monkeypatch.setattr(mod, "_run_strict_evolution", fake_run)
    rec = mod._stress_case("star", "1.3M_ms_high_Z", None, 3, None)
    assert [(r["repeat"], r["threads"]) for r in rec["runs"]] == [
        (1, 1),
        (1, 4),
        (2, 1),
        (2, 4),
        (3, 1),
        (3, 4),
    ]
    assert rec["mismatches"] == 2
    assert rec["runs"][3]["identical_to_first"] is False
    differing = rec["runs"][3]["files_differing_from_first"]
    assert differing == ["LOGS/history.data"]
    assert rec["runs"][4]["error"] == "trace failed"
    assert rec["runs"][5]["identical_to_first"] is True


def test_measure_case_and_compare_jsons_pass_across_utc_midnight(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """1t/4t and --compare tolerate different raw header dates."""
    mod = _load_script_module()

    def make_case_summary(
        os_name: str,
        arch: str,
        d1: str,
        d4: str,
        sha: str = "b" * 64,
    ) -> dict[str, Any]:
        def fake_run(
            suite: str,
            case: str,
            max_steps: int | None,
            threads: int,
            keep_dir: pathlib.Path | None = None,
        ) -> tuple[str, int, dict[str, dict[str, Any]], str, int]:
            raw_d = d1 if threads == 1 else d4
            files = {
                "LOGS/history.data": {
                    "bytes": 1000,
                    "sha256": sha,
                    "raw_date": raw_d,
                }
            }
            return sha, 1000, files, "max_age", 219

        monkeypatch.setattr(mod, "_run_strict_evolution", fake_run)
        rec = mod._measure_case("star", "1.3M_ms_high_Z", None)
        assert rec["thread_1_vs_4_byte_identical"] is True
        assert rec["history_files"]["LOGS/history.data"]["raw_date"] == d1
        assert rec["history_4t_raw_dates"] == {"LOGS/history.data": d4}
        return {
            "os": os_name,
            "arch": arch,
            "numerics_mode": "strict",
            "math_vector_count": 474_062,
            "math_vectors_sha256": "a" * 64,
            "evolution_suite": rec["suite"],
            "evolution_case": rec["case"],
            "evolution_max_steps": rec["max_steps"],
            "history_bytes": rec["history_bytes"],
            "history_1t_sha256": rec["history_1t_sha256"],
            "history_4t_sha256": rec["history_4t_sha256"],
            "thread_1_vs_4_byte_identical": True,
            "cases": [rec],
        }

    p_x86 = tmp_path / "linux.json"
    p_arm = tmp_path / "macos.json"
    p_arm_bad = tmp_path / "macos_bad.json"
    p_x86.write_text(
        json.dumps(
            make_case_summary("Linux", "x86_64", "20261217", "20261218")
        ),
        encoding="utf-8",
    )
    p_arm.write_text(
        json.dumps(make_case_summary("macOS", "arm64", "20261218", "20261218")),
        encoding="utf-8",
    )
    p_arm_bad.write_text(
        json.dumps(
            make_case_summary(
                "macOS", "arm64", "20261218", "20261218", sha="c" * 64
            )
        ),
        encoding="utf-8",
    )
    assert mod._compare_jsons([p_x86, p_arm]) == 0
    assert mod._compare_jsons([p_x86, p_arm_bad]) == 1


def test_stress_case_passes_across_utc_midnight_repeats(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--repeat treats normalized digests across UTC dates as identical."""
    mod = _load_script_module()
    dates = iter(["20261217", "20261217", "20261218", "20261218"])

    def fake_run(
        suite: str,
        case: str,
        max_steps: int | None,
        threads: int,
        keep_dir: pathlib.Path | None = None,
    ) -> tuple[str, int, dict[str, dict[str, Any]], str, int]:
        files = {
            "LOGS/history.data": {
                "bytes": 1000,
                "sha256": "a" * 64,
                "raw_date": next(dates),
            }
        }
        return "x" * 64, 1000, files, "max_age", 219

    monkeypatch.setattr(mod, "_run_strict_evolution", fake_run)
    rec = mod._stress_case("star", "1.3M_ms_high_Z", None, 2, None)
    assert rec["mismatches"] == 0
    assert [r["raw_dates"]["LOGS/history.data"] for r in rec["runs"]] == [
        "20261217",
        "20261217",
        "20261218",
        "20261218",
    ]
    assert all(r["files_differing_from_first"] == [] for r in rec["runs"])
