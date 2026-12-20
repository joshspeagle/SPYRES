# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit and CLI tests verifying wheel decoupling and user-dir support."""

from __future__ import annotations

import os
import pathlib
import struct
import subprocess
import sys
import tomllib
from typing import Any

import matplotlib
import pytest

from spyres import cli
from spyres.testing.compare import (
    declared_artifacts,
    history_compare,
    history_types,
    reference_output,
)
from spyres.testing.harness import (
    _trace_types,
    harness_runner,
)

matplotlib.use("Agg")

pytestmark = pytest.mark.invariant

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def _write_sample_mod(
    path: pathlib.Path,
    *,
    teff_or_val: float = 1.0,
    date_tok: str = '"20260101"',
) -> None:
    text = (
        f"! test mod date={date_tok}\n"
        " 17 ! version\n"
        f" teff {teff_or_val:.16e}\n"
        " n_shells 1\n"
        " 1  0.0000000000000000D+00\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _write_sample_profile(
    path: pathlib.Path,
    *,
    date_val: str = '"20260101"',
    log_t0: float = 4.2,
) -> None:
    hdr_cols = [
        "model_number",
        "num_zones",
        "star_age",
        "date",
        "compiler",
        "build",
    ]
    hdr_vals = ["5", "2", "1.0000000000000000e+06", date_val, '"gcc"', '"1"']
    lines = [
        " ".join(f"{i:24d}" for i in range(1, len(hdr_cols) + 1)),
        " ".join(f"{k:>24s}" for k in hdr_cols),
        " ".join(f"{v:>24s}" for v in hdr_vals),
        "",
        " ".join(f"{i:24d}" for i in range(1, 4)),
        " ".join(f"{c:>24s}" for c in ("zone", "logT", "logRho")),
        f"{1:24d} {log_t0:24.16e} {-5.0:24.16e}",
        f"{2:24d} {7.1:24.16e} {1.8:24.16e}",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_sample_history(
    path: pathlib.Path,
    rows: list[tuple[int, float, float, float, float, float]],
    *,
    date_val: str = '"20260101"',
) -> None:
    hdr_cols = [
        "version_number",
        "date",
        "compiler",
        "build",
        "math_backend",
    ]
    hdr_vals = ['"SPYRES"', date_val, '"rustc"', '"1"', '"strict"']
    cols = (
        "model_number",
        "star_age",
        "log_L",
        "log_Teff",
        "log_center_T",
        "log_center_Rho",
    )
    lines = [
        " ".join(f"{i:24d}" for i in range(1, len(hdr_cols) + 1)),
        " ".join(f"{k:>24s}" for k in hdr_cols),
        " ".join(f"{v:>24s}" for v in hdr_vals),
        "",
        " ".join(f"{i:24d}" for i in range(1, len(cols) + 1)),
        " ".join(f"{c:>24s}" for c in cols),
    ]
    for mnum, age, log_l, log_teff, log_tc, log_rhoc in rows:
        lines.append(
            f"{mnum:24d} {age:24.16e} {log_l:24.16e} "
            f"{log_teff:24.16e} {log_tc:24.16e} {log_rhoc:24.16e}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_star_photo(
    path: pathlib.Path, *, model_number: int, time_sec: float
) -> None:
    def _rec(payload: bytes) -> bytes:
        hdr = struct.pack("<i", len(payload))
        return hdr + payload + hdr

    rec1 = struct.pack("<i", 2)
    rec2 = struct.pack("<i", 1)
    rec3 = bytearray(148)
    struct.pack_into("<i", rec3, 80, model_number)
    struct.pack_into("<d", rec3, 140, time_sec)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_rec(rec1) + _rec(rec2) + _rec(bytes(rec3)))


def test_pyproject_defines_dev_extra_and_wheel_excludes() -> None:
    """Verify `[dev]` extra and maturin wheel exclusions match contract."""
    data = tomllib.loads(
        (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    )
    opt_deps = data["project"]["optional-dependencies"]
    assert "dev" in opt_deps
    excludes = data["tool"]["maturin"]["exclude"]
    excluded_paths = {
        entry["path"] if isinstance(entry, dict) else entry
        for entry in excludes
    }
    for required_exclude in (
        "src/spyres/bench/**",
        "src/spyres/testing/dashboard/**",
        "src/spyres/testing/inventory/**",
        "src/spyres/testing/probes/**",
        "src/spyres/testing/harness/case_manifest.py",
        "src/spyres/testing/harness/_verdict_types.py",
        "src/spyres/testing/harness/cli/harness.py",
        "src/spyres/testing/harness/cli/common.py",
        "src/spyres/testing/harness/cli/merge.py",
    ):
        assert required_exclude in excluded_paths

    for must_keep in (
        "src/spyres/testing/harness/_stage_logs_runner.py",
        "src/spyres/testing/harness/_trace_types.py",
        "src/spyres/testing/harness/_restart_cli.py",
        "src/spyres/testing/harness/runner_paths.py",
        "src/spyres/testing/harness/harness_runner.py",
        "src/spyres/testing/harness/photo_restart.py",
        "src/spyres/testing/harness/cli/trace.py",
        "src/spyres/testing/compare/_artifacts_cli.py",
    ):
        assert must_keep not in excluded_paths


def test_runtime_cli_and_plotting_succeed_with_dev_modules_blocked(
    tmp_path: pathlib.Path,
) -> None:
    """Block dev modules and verify runtime CLI and imports succeed."""
    env = dict(os.environ, PYTHONPATH=str(REPO_ROOT / "src"))
    env.setdefault("JAX_PLATFORMS", "cpu")
    env.pop("MESA_DIR", None)
    script = f"""
import io, sys
from contextlib import redirect_stderr
for mod in (
    "spyres.bench",
    "spyres.testing.dashboard",
    "spyres.testing.dashboard.dashboard",
    "spyres.testing.inventory",
    "spyres.testing.probes",
    "spyres.testing.harness._case_verdict",
    "spyres.testing.harness._reference_paths",
    "spyres.testing.harness._step_gate",
    "spyres.testing.harness._verdict_types",
    "spyres.testing.harness.case_manifest",
    "spyres.testing.harness.early_stop",
    "spyres.testing.harness.report_inventory",
    "spyres.testing.harness.testhub_counters",
    "spyres.testing.harness.trace_bisect",
    "spyres.testing.harness.cli.common",
    "spyres.testing.harness.cli.harness",
    "spyres.testing.harness.cli.merge",
):
    sys.modules[mod] = None

import spyres
from spyres import cli
from spyres.plotting import cli as plot_cli
from spyres.plotting.compare import case as plot_compare
from spyres.plotting.pgbinary import panels as pgbin_panels
from spyres.testing.compare import (
    _artifacts_cli,
    declared_artifacts,
    history_compare,
)
from spyres.testing.compare.history import cli as hist_cli
from spyres.testing.harness import (
    _restart_cli,
    _stage_logs_runner,
    _trace_types,
    harness_runner,
    photo_restart,
    runner_paths,
)
from spyres.testing.harness.cli import trace as trace_cli

assert plot_cli is not None
assert plot_compare is not None and pgbin_panels is not None
assert declared_artifacts is not None and history_compare is not None
assert _stage_logs_runner is not None and harness_runner is not None
assert photo_restart is not None and runner_paths is not None

for cmd, expected_frag in (
    (["dashboard", "check"], "[dev]"),
    (["harness", "run"], "[dev]"),
    (
        ["trace", "bisect", "star/ns_h", "--work-dir", {str(tmp_path)!r}],
        "[dev]",
    ),
    (["diff", "history", "--batch-dir", {str(tmp_path)!r}], "[dev]"),
):
    err_buf = io.StringIO()
    with redirect_stderr(err_buf):
        rc = cli.main(cmd)
    assert rc == 1, (cmd, rc, err_buf.getvalue())
    assert expected_frag in err_buf.getvalue(), (cmd, err_buf.getvalue())
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + "\n" + proc.stdout


def test_parse_golden_text_calls_rust_directly() -> None:
    """parse_golden_text calls spyres._rust.parse_golden_text directly."""
    records = reference_output.parse_golden_text("test1 T\n  f(1) 1.0D+00\n")
    assert len(records) == 1
    assert records[0].section == "test1 T"
    assert records[0].label == "f(1)"
    assert float(records[0].values[0]) == 1.0


def test_probes_require_dev_probes_raises_import_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing dev-probes bindings raise ImportError naming dev-probes."""
    import types

    import spyres
    from spyres.testing import probes
    from spyres.testing.probes import module_hex_gate

    empty_rust = types.SimpleNamespace()
    with pytest.raises(ImportError, match="dev-probes"):
        probes.require_dev_probes(empty_rust)

    partial_rust = types.SimpleNamespace(
        **{name: object() for name in probes.DEV_PROBE_SYMBOLS[:-1]}
    )
    with pytest.raises(ImportError, match=probes.DEV_PROBE_SYMBOLS[-1]):
        probes.require_dev_probes(partial_rust)

    full_rust = types.SimpleNamespace(
        **{name: object() for name in probes.DEV_PROBE_SYMBOLS}
    )
    probes.require_dev_probes(full_rust)

    monkeypatch.setattr(spyres, "_rust", empty_rust)
    monkeypatch.setitem(sys.modules, "spyres._rust", empty_rust)
    with pytest.raises(ImportError, match="dev-probes"):
        module_hex_gate._get_module_probes()


def test_compare_run_artifacts_and_diff_artifacts_cli(
    tmp_path: pathlib.Path,
) -> None:
    """compare_run_artifacts and spyres diff artifacts compare user dirs."""
    ref_dir = tmp_path / "ref_run"
    run_dir = tmp_path / "cand_run"
    _write_sample_mod(ref_dir / "final.mod", teff_or_val=1.0)
    _write_sample_mod(run_dir / "final.mod", teff_or_val=1.0)
    _write_sample_profile(
        ref_dir / "LOGS" / "profile1.data", date_val='"20260101"'
    )
    _write_sample_profile(
        run_dir / "LOGS" / "profile1.data", date_val='"20260102"'
    )
    _write_star_photo(ref_dir / "photos" / "x005", model_number=5, time_sec=1e7)
    _write_star_photo(run_dir / "photos" / "x005", model_number=5, time_sec=1e7)

    comp = declared_artifacts.compare_run_artifacts(ref_dir, run_dir)
    assert comp.ok
    assert (
        cli.main(
            ["diff", "artifacts", "--ref", str(ref_dir), "--run", str(run_dir)]
        )
        == 0
    )
    assert (
        cli.main(
            [
                "diff",
                "artifacts",
                "--ref",
                str(ref_dir),
                "--run",
                str(run_dir),
                "--strict-headers",
            ]
        )
        == 2
    )

    _write_sample_profile(
        run_dir / "LOGS" / "profile1.data", date_val='"20260101"', log_t0=4.5
    )
    assert (
        cli.main(
            ["diff", "artifacts", "--ref", str(ref_dir), "--run", str(run_dir)]
        )
        == 2
    )
    assert (
        cli.main(
            [
                "diff",
                "artifacts",
                "--ref",
                str(tmp_path / "missing_ref"),
                "--run",
                str(run_dir),
            ]
        )
        == 1
    )


def test_diff_restart_cli_with_synthetic_photo_and_logs(
    tmp_path: pathlib.Path,
) -> None:
    """spyres diff restart compares final .mod and post-photo history rows."""
    photo_p = tmp_path / "photos" / "x003"
    _write_star_photo(photo_p, model_number=3, time_sec=3.0e12)

    ref_mod = tmp_path / "ref" / "final.mod"
    run_mod = tmp_path / "restart" / "final.mod"
    _write_sample_mod(ref_mod, teff_or_val=1.0)
    _write_sample_mod(run_mod, teff_or_val=1.0)

    ref_rows = [
        (1, 1.0e5, 0.1, 3.7, 6.8, 1.2),
        (2, 2.0e5, 0.2, 3.75, 6.9, 1.3),
        (3, 3.0e5, 0.3, 3.8, 7.0, 1.4),
        (4, 4.0e5, 0.4, 3.82, 7.05, 1.45),
        (5, 5.0e5, 0.5, 3.84, 7.1, 1.5),
    ]
    ref_hist = tmp_path / "ref" / "LOGS" / "history.data"
    run_hist = tmp_path / "restart" / "LOGS" / "history.data"
    _write_sample_history(ref_hist, ref_rows)
    _write_sample_history(run_hist, ref_rows[3:])

    json_out = tmp_path / "restart.json"
    rc_ok = cli.main(
        [
            "diff",
            "restart",
            "--ref-model",
            str(ref_mod),
            "--run-model",
            str(run_mod),
            "--ref-history",
            str(ref_hist),
            "--run-history",
            str(run_hist),
            "--photo",
            str(photo_p),
            "--json-out",
            str(json_out),
        ]
    )
    assert rc_ok == 0
    assert '"remaining_rows": 2' in json_out.read_text(encoding="utf-8")

    # Mutated model fails with exit code 2
    _write_sample_mod(run_mod, teff_or_val=2.0)
    assert (
        cli.main(
            [
                "diff",
                "restart",
                "--ref-model",
                str(ref_mod),
                "--run-model",
                str(run_mod),
                "--ref-history",
                str(ref_hist),
                "--run-history",
                str(run_hist),
                "--photo",
                "3",
            ]
        )
        == 2
    )
    # Mutated post-photo history fails with exit code 2
    _write_sample_mod(run_mod, teff_or_val=1.0)
    mut_rows = [ref_rows[3], (5, 5.5e5, 0.5, 3.84, 7.1, 1.5)]
    _write_sample_history(run_hist, mut_rows)
    assert (
        cli.main(
            [
                "diff",
                "restart",
                "--ref-model",
                str(ref_mod),
                "--run-model",
                str(run_mod),
                "--ref-history",
                str(ref_hist),
                "--run-history",
                str(run_hist),
                "--photo",
                "3",
            ]
        )
        == 2
    )
    assert (
        cli.main(
            [
                "diff",
                "restart",
                "--ref-model",
                str(tmp_path / "missing.mod"),
                "--run-model",
                str(run_mod),
                "--ref-history",
                str(ref_hist),
                "--run-history",
                str(run_hist),
                "--photo",
                "3",
            ]
        )
        == 1
    )


def test_plotting_and_history_compare_without_case_manifest(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TrackToleranceSpec and plotting work when case_manifest is absent."""
    monkeypatch.setitem(
        sys.modules, "spyres.testing.harness.case_manifest", None
    )
    rows = [
        (1, 1.0e5, 0.1, 3.7, 6.8, 1.2),
        (2, 2.0e5, 0.2, 3.75, 6.9, 1.3),
        (3, 3.0e5, 0.3, 3.8, 7.0, 1.4),
    ]
    ref_hist = tmp_path / "ref_hist.data"
    run_hist = tmp_path / "run_hist.data"
    _write_sample_history(ref_hist, rows, date_val='"20260101"')
    _write_sample_history(run_hist, rows, date_val='"20260102"')

    ref_tbl = history_types.load_history_file(ref_hist)
    run_tbl = history_types.load_history_file(run_hist)
    spec = history_compare.TrackToleranceSpec(
        independent_var="star_age",
        final_tolerances={"log_L": 1.0e-8},
        track_tolerances={"log_L": 1.0e-8},
        suite="star",
        case="user_star",
    )
    comp = history_compare.compare_histories(ref_tbl, run_tbl, spec)
    assert comp.within_final_tolerances
    assert comp.within_track_tolerances

    assert (
        cli.main(
            [
                "diff",
                "history",
                "--ref",
                str(ref_hist),
                "--run",
                str(run_hist),
            ]
        )
        == 0
    )

    out_png = tmp_path / "cmp.png"
    assert (
        cli.main(
            [
                "plot",
                "compare",
                "user_star",
                "--suite",
                "star",
                "--spyres-history",
                str(run_hist),
                "--mesa-history",
                str(ref_hist),
                "--out",
                str(out_png),
            ]
        )
        == 0
    )
    assert out_png.is_file() and out_png.stat().st_size > 5_000


def test_trace_cli_user_dir_and_photo_restart_dispatch(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """spyres trace runs arbitrary user dirs and --photo without manifest."""
    monkeypatch.setitem(
        sys.modules, "spyres.testing.harness.case_manifest", None
    )
    case_dir = tmp_path / "my_user_star"
    case_dir.mkdir()
    (case_dir / "inlist").write_text("&star_job\n/\n", encoding="utf-8")
    photo_p = tmp_path / "photos" / "x003"
    _write_star_photo(photo_p, model_number=3, time_sec=3.0e12)

    seen_calls: list[dict[str, Any]] = []

    def _fake_trace(
        suite: str,
        resolved_dir: pathlib.Path,
        out_dir: pathlib.Path,
        **kwargs: Any,
    ) -> _trace_types.TraceRunOutcome:
        seen_calls.append(
            {
                "kind": "trace",
                "suite": suite,
                "case_dir": resolved_dir,
                "out_dir": out_dir,
                **kwargs,
            }
        )
        return _trace_types.TraceRunOutcome(
            suite=suite,
            case=resolved_dir.name,
            status="ok",
            termination_code="max_steps_cap",
            steps=5,
            retries=0,
            wall_time_sec=0.1,
            peak_rss_gb=0.1,
            history_path=out_dir / "LOGS" / "history.data",
            numerics_mode="strict",
        )

    def _fake_photo_restart(
        suite: str,
        resolved_dir: pathlib.Path,
        photo_path: pathlib.Path,
        out_dir: pathlib.Path,
        **kwargs: Any,
    ) -> _trace_types.TraceRunOutcome:
        seen_calls.append(
            {
                "kind": "photo_restart",
                "suite": suite,
                "case_dir": resolved_dir,
                "photo_path": photo_path,
                "out_dir": out_dir,
                **kwargs,
            }
        )
        return _trace_types.TraceRunOutcome(
            suite=suite,
            case=resolved_dir.name,
            status="ok",
            termination_code="max_model_number",
            steps=2,
            retries=0,
            wall_time_sec=0.1,
            peak_rss_gb=0.1,
            history_path=out_dir / "LOGS" / "history.data",
            numerics_mode="strict",
        )

    monkeypatch.setattr(harness_runner, "run_traced_case", _fake_trace)
    monkeypatch.setattr(
        harness_runner, "run_traced_photo_restart", _fake_photo_restart
    )

    rc_trace = cli.main(
        [
            "trace",
            "star",
            str(case_dir),
            "--out",
            str(tmp_path / "run_out"),
            "--max-steps",
            "5",
            "--respect-intervals",
            "--write-profiles",
        ]
    )
    assert rc_trace == 0
    assert seen_calls[0]["kind"] == "trace"
    assert seen_calls[0]["keep_artifacts"] is True
    assert seen_calls[0]["write_profiles"] is True

    rc_photo = cli.main(
        [
            "trace",
            "star",
            str(case_dir),
            "--photo",
            str(photo_p),
            "--final-model",
            "custom.mod",
            "--out",
            str(tmp_path / "restart_out"),
            "--max-steps",
            "2",
        ]
    )
    assert rc_photo == 0
    assert seen_calls[1]["kind"] == "photo_restart"
    assert seen_calls[1]["photo_path"] == photo_p
    assert seen_calls[1]["final_model"] == "custom.mod"

    with pytest.raises(SystemExit):
        cli.main(
            [
                "trace",
                "astero",
                str(case_dir),
                "--photo",
                str(photo_p),
                "--out",
                str(tmp_path / "bad_astero"),
            ]
        )
