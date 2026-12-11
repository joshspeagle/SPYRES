# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests of the mesa-histories-v4 check of MESA artifact captures (#1024)."""

from __future__ import annotations

import importlib.util
import pathlib
import sys
import types

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def _load() -> types.ModuleType:
    path = (
        REPO_ROOT / "scripts" / "mesa_reference" / "capture_mesa_artifacts.py"
    )
    spec = importlib.util.spec_from_file_location(
        "capture_mesa_artifacts", path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["capture_mesa_artifacts"] = module
    spec.loader.exec_module(module)
    return module


cma = _load()

_HISTORY_REF = (
    "  1  2  3\n"
    "  version_number  date  initial_mass\n"
    '  "r26.4.1"  "20261115"  1.0\n'
    "\n"
    "  1  2\n"
    "  model_number  star_age\n"
    "  1  1.5E-02\n"
)


def _identity(raw: bytes) -> bytes:
    return raw


def _write(root: pathlib.Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _pair(
    tmp_path: pathlib.Path,
) -> tuple[pathlib.Path, pathlib.Path]:
    v4 = tmp_path / "v4"
    run = tmp_path / "run"
    for root in (v4, run):
        _write(root, "final.mod", "model 1\n")
        _write(root, "LOGS/history.data", _HISTORY_REF)
    for name in ("out.txt", "mk.log", "testhub.yml", "command.txt"):
        _write(v4, name, "reference run record\n")
    _write(v4, "inlists/inlist", "&star_job /\n")
    _write(v4, "pulse_tap/models/x.mod", "instrumented\n")
    _write(v4, "stage_logs/stages.tsv", "part\n")
    return v4, run


def test_identical_outputs_pass_and_v4_metadata_is_not_compared(
    tmp_path: pathlib.Path,
) -> None:
    v4, run = _pair(tmp_path)
    assert cma.check_against_v4(run, v4, _identity) == (2, [])


def test_history_differing_only_in_date_header_passes(
    tmp_path: pathlib.Path,
) -> None:
    v4, run = _pair(tmp_path)
    _write(
        run, "LOGS/history.data", _HISTORY_REF.replace("20261115", "20261210")
    )
    assert cma.check_against_v4(run, v4, _identity) == (2, [])


def test_history_with_different_header_scalar_fails(
    tmp_path: pathlib.Path,
) -> None:
    v4, run = _pair(tmp_path)
    _write(run, "LOGS/history.data", _HISTORY_REF.replace("  1.0\n", "  1.1\n"))
    assert cma.check_against_v4(run, v4, _identity) == (
        2,
        ["differs LOGS/history.data"],
    )


def test_mod_with_one_different_value_fails(tmp_path: pathlib.Path) -> None:
    v4, run = _pair(tmp_path)
    _write(run, "final.mod", "model 2\n")
    assert cma.check_against_v4(run, v4, _identity) == (
        2,
        ["differs final.mod"],
    )


def test_output_missing_from_the_run_fails(tmp_path: pathlib.Path) -> None:
    v4, run = _pair(tmp_path)
    (run / "final.mod").unlink()
    assert cma.check_against_v4(run, v4, _identity) == (
        2,
        ["missing final.mod"],
    )


def test_run_text_is_sanitized_before_comparison(
    tmp_path: pathlib.Path,
) -> None:
    v4, run = _pair(tmp_path)
    _write(run, "final.mod", "model 1 HOSTPATH\n")
    _write(v4, "final.mod", "model 1 <path>\n")

    def scrub(raw: bytes) -> bytes:
        return raw.replace(b"HOSTPATH", b"<path>")

    assert cma.check_against_v4(run, v4, scrub) == (2, [])


def test_astero_output_differing_only_in_provenance_values_passes(
    tmp_path: pathlib.Path,
) -> None:
    """Any file in the profile layout gets the provenance skip, not only
    history.data (astero outputs/sample_NNNN.profile, *_results.data)."""
    v4, run = _pair(tmp_path)
    _write(v4, "outputs/sample_0001.profile", _HISTORY_REF)
    _write(
        run,
        "outputs/sample_0001.profile",
        _HISTORY_REF.replace("20261115", "20261210"),
    )
    assert cma.check_against_v4(run, v4, _identity) == (3, [])


def test_astero_search_tracks_from_the_tap_are_not_compared(
    tmp_path: pathlib.Path,
) -> None:
    v4, run = _pair(tmp_path)
    _write(v4, "tracks/track_0001.data", _HISTORY_REF)
    _write(v4, "tracks/tracks.tsv", "track\n")
    assert cma.check_against_v4(run, v4, _identity) == (2, [])
