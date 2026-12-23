# SPDX-License-Identifier: GPL-3.0-or-later
"""End-to-end acceptance test for built SPYRES wheels on user MESA runs."""

from __future__ import annotations

import ast
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tomllib
import zipfile

import pytest

pytestmark = pytest.mark.invariant

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def _load_dev_probe_symbols() -> tuple[str, ...]:
    """Read ``DEV_PROBE_SYMBOLS`` from source without importing ``spyres``."""
    probes_init = (
        REPO_ROOT / "src" / "spyres" / "testing" / "probes" / "__init__.py"
    )
    tree = ast.parse(probes_init.read_text(encoding="utf-8"))
    for node in tree.body:
        target_name: str | None = None
        value_node: ast.expr | None = None
        if isinstance(node, ast.AnnAssign) and isinstance(
            node.target, ast.Name
        ):
            target_name = node.target.id
            value_node = node.value
        elif isinstance(node, ast.Assign) and len(node.targets) == 1:
            if isinstance(node.targets[0], ast.Name):
                target_name = node.targets[0].id
                value_node = node.value
        if target_name == "DEV_PROBE_SYMBOLS" and value_node is not None:
            raw = ast.literal_eval(value_node)
            assert isinstance(raw, tuple) and raw, raw
            assert all(isinstance(s, str) for s in raw), raw
            return raw
    raise AssertionError(f"DEV_PROBE_SYMBOLS not found in {probes_init}")


_USER_INLIST = """&star_job
    show_log_description_at_start = .false.
    create_pre_main_sequence_model = .true.
    save_model_when_terminate = .true.
    save_model_filename = 'final.mod'
/ ! end of star_job namelist

&eos
/ ! end of eos namelist

&kap
    Zbase = 0.02d0
/ ! end of kap namelist

&controls
    initial_mass = 1.0d0
    initial_z = 0.02d0
    max_model_number = 5
    photo_interval = 2
    photo_directory = 'photos'
    profile_interval = 2
    history_interval = 1
/ ! end of controls namelist
"""

_USER_RN = "#!/bin/bash\ndo_one inlist final.mod\n"


def _resolve_data_dir() -> pathlib.Path:
    """Resolve the SPYRES data bundle directory without importing ``spyres``."""
    env_dir = os.environ.get("SPYRES_DATA_DIR", "").strip()
    if env_dir:
        return pathlib.Path(env_dir).expanduser().resolve()
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    cache_root = (
        pathlib.Path(xdg).expanduser()
        if xdg
        else pathlib.Path.home() / ".cache"
    )
    return (cache_root / "spyres" / "data").resolve()


def _resolve_wheel_path() -> pathlib.Path:
    """Return the prebuilt wheel at ``SPYRES_WHEEL_PATH`` or fail loudly."""
    raw = os.environ.get("SPYRES_WHEEL_PATH", "").strip()
    if not raw:
        raise RuntimeError(
            "SPYRES_WHEEL_PATH is required; build once with "
            "'maturin build --release --out dist' and set SPYRES_WHEEL_PATH "
            "(plus optional SPYRES_WHEEL_VENV to a pip-installed venv)."
        )
    whl = pathlib.Path(raw).expanduser().resolve()
    assert whl.is_file() and whl.suffix == ".whl", (
        f"SPYRES_WHEEL_PATH is not an existing .whl file: {whl}"
    )
    return whl


def _resolve_installed_venv(
    whl_path: pathlib.Path,
    tmp_path: pathlib.Path,
) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    """Return ``(venv_dir, python_bin, spyres_bin)`` from a real pip install."""
    raw_venv = os.environ.get("SPYRES_WHEEL_VENV", "").strip()
    if raw_venv:
        venv_dir = pathlib.Path(raw_venv).expanduser().resolve()
        assert venv_dir.is_dir(), (
            f"SPYRES_WHEEL_VENV does not exist: {venv_dir}"
        )
        v_py = venv_dir / "bin" / "python"
        spyres_bin = venv_dir / "bin" / "spyres"
        assert v_py.is_file(), f"Missing venv python: {v_py}"
        assert spyres_bin.is_file(), f"Missing console script: {spyres_bin}"
        return venv_dir, v_py, spyres_bin

    venv_dir = (tmp_path / "wheel-venv").resolve()
    mk_venv = subprocess.run(
        [sys.executable, "-m", "venv", str(venv_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert mk_venv.returncode == 0, mk_venv.stdout + "\n" + mk_venv.stderr
    v_py = venv_dir / "bin" / "python"
    pip_res = subprocess.run(
        [str(v_py), "-m", "pip", "install", str(whl_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert pip_res.returncode == 0, pip_res.stdout + "\n" + pip_res.stderr
    spyres_bin = venv_dir / "bin" / "spyres"
    assert spyres_bin.is_file(), (
        "pip install did not create [project.scripts] entry point: "
        f"{spyres_bin}"
    )
    return venv_dir, v_py, spyres_bin


def _verify_wheel_contents(whl_path: pathlib.Path) -> None:
    """Assert wheel uses cp312-abi3, drops [dev] entries, and keeps runtime."""
    assert "-cp312-abi3-" in whl_path.name, (
        f"Expected a cp312-abi3 limited-API wheel, got {whl_path.name}"
    )
    with zipfile.ZipFile(whl_path) as zf:
        packaged = set(zf.namelist())
    assert any(n.endswith("spyres/_rust.abi3.so") for n in packaged), (
        "Expected limited-API spyres/_rust.abi3.so extension inside wheel"
    )

    pyproject = tomllib.loads(
        (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    )
    excludes = pyproject["tool"]["maturin"]["exclude"]
    for entry in excludes:
        raw_pat = entry["path"] if isinstance(entry, dict) else str(entry)
        rel_pat = raw_pat.removeprefix("src/")
        if rel_pat.endswith("/**"):
            prefix = rel_pat[:-2]
            assert not any(n.startswith(prefix) for n in packaged), (
                f"excluded [dev] tree leaked into wheel: {raw_pat}"
            )
        else:
            assert rel_pat not in packaged, (
                f"excluded [dev] file leaked into wheel: {raw_pat}"
            )

    for required_member in (
        "spyres/testing/compare/_artifacts_cli.py",
        "spyres/testing/compare/reference_output.py",
        "spyres/testing/harness/_restart_cli.py",
        "spyres/testing/harness/_stage_logs_runner.py",
        "spyres/testing/harness/_trace_types.py",
        "spyres/testing/harness/cli/trace.py",
    ):
        assert required_member in packaged, (
            f"required runtime member missing from wheel: {required_member}"
        )


def _mutate_first_history_row(hist_path: pathlib.Path) -> None:
    """Perturb ``star_age`` (or column 2) in the first data row."""
    lines = hist_path.read_text(encoding="utf-8").splitlines()
    cols = lines[5].split()
    col_idx = cols.index("star_age") if "star_age" in cols else 1
    row0 = lines[6].split()
    val = float(row0[col_idx])
    new_val = val * 1.05 if val != 0.0 else 1.0
    row0[col_idx] = f"{new_val:.16e}"
    lines[6] = " ".join(f"{tok:>24s}" for tok in row0)
    hist_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _mutate_mod_scalar(mod_path: pathlib.Path) -> None:
    """Perturb ``Teff`` or ``star_age`` in a MESA ``.mod`` file."""
    lines = mod_path.read_text(encoding="utf-8").splitlines()
    mutated = False
    for idx, line in enumerate(lines):
        if line.strip().startswith(("Teff", "teff", "star_age")):
            key, val = line.split(None, 1)
            old_val = float(val.replace("D", "E"))
            new_val = old_val * 1.05 if old_val != 0.0 else 1.0
            lines[idx] = f"{key} {new_val:.16E}".replace("E", "D")
            mutated = True
            break
    assert mutated, f"no mutable scalar found in {mod_path}"
    mod_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_built_wheel_runs_user_mesa_directory_without_dev_extra(
    tmp_path: pathlib.Path,
) -> None:
    """Exercise trace, diff, restart, and plot in a pip-installed wheel."""
    whl_path = _resolve_wheel_path()
    _verify_wheel_contents(whl_path)

    venv_dir, v_py, spyres_bin = _resolve_installed_venv(whl_path, tmp_path)
    data_dir = _resolve_data_dir()
    assert data_dir.is_dir(), (
        f"Missing SPYRES_DATA_DIR ({data_dir}); run 'spyres data fetch' first."
    )

    work = tmp_path / "work"
    work.mkdir()
    (work / "home").mkdir()
    (work / "rates_cache").mkdir()
    clean_env = {
        "PATH": f"{venv_dir / 'bin'}:{os.environ.get('PATH', '/usr/bin:/bin')}",
        "HOME": str(work / "home"),
        "SPYRES_DATA_DIR": str(data_dir),
        "SPYRES_RATES_CACHE": str(work / "rates_cache"),
        "JAX_PLATFORMS": "cpu",
        "OMP_NUM_THREADS": "4",
        "OPENBLAS_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
        "RAYON_NUM_THREADS": "4",
        "MPLBACKEND": "Agg",
    }

    def run_cmd(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            cmd,
            cwd=work,
            env=clean_env,
            capture_output=True,
            text=True,
            check=False,
        )

    imp = run_cmd(
        [
            str(v_py),
            "-c",
            "import spyres, spyres._rust, spyres.star, spyres.binary, "
            "spyres.astero\n"
            "from spyres.testing.compare import reference_output\n"
            "assert reference_output.is_fortran_float_token('1.0D+00')\n"
            "assert reference_output.parse_fortran_float('1.0D+00') == 1.0\n"
            "recs = reference_output.parse_golden_text("
            "'t T\\n  f(1) 1.0D+00\\n')\n"
            "assert len(recs) == 1 and float(recs[0].values[0]) == 1.0\n"
            "print(spyres.__file__)\n"
            "print(spyres._rust.__file__)\n",
        ]
    )
    assert imp.returncode == 0, imp.stderr
    for line in imp.stdout.strip().splitlines():
        assert str(venv_dir) in str(pathlib.Path(line.strip()).resolve()), line

    dev_probe_syms = _load_dev_probe_symbols()
    probe_chk = run_cmd(
        [
            str(v_py),
            "-c",
            "import json, sys, spyres._rust\n"
            "leaked = [s for s in json.loads(sys.argv[1]) "
            "if hasattr(spyres._rust, s)]\n"
            "assert not leaked, "
            "f'dev-probes symbols in default wheel: {leaked}'\n",
            json.dumps(list(dev_probe_syms)),
        ]
    )
    assert probe_chk.returncode == 0, probe_chk.stderr

    # Confirm [test] and [dev] extras are absent from the installed wheel venv.
    for absent_mod in (
        "pytest",
        "spyres.bench",
        "spyres.testing.dashboard",
        "spyres.testing.inventory",
        "spyres.testing.probes",
        "spyres.testing.harness.case_manifest",
        "spyres.testing.harness.cli.harness",
    ):
        abs_res = run_cmd([str(v_py), "-c", f"import {absent_mod}"])
        assert abs_res.returncode != 0, (
            f"unexpected module present in clean wheel venv: {absent_mod}"
        )

    ver_res = run_cmd([str(spyres_bin), "--version"])
    assert ver_res.returncode == 0, ver_res.stderr

    for bad_cmd in (
        [str(spyres_bin), "dashboard", "check"],
        [str(spyres_bin), "harness", "run"],
        [str(spyres_bin), "trace", "bisect", "star/ns_h", "--work-dir", "."],
        [str(spyres_bin), "diff", "history", "--batch-dir", "."],
    ):
        bad_res = run_cmd(bad_cmd)
        assert bad_res.returncode != 0, bad_cmd
        assert "Traceback" not in bad_res.stderr, bad_res.stderr
        assert "[dev]" in bad_res.stderr, bad_res.stderr

    for dname in ("user_ref_case", "user_run_case"):
        cdir = work / dname
        cdir.mkdir()
        (cdir / "inlist").write_text(_USER_INLIST, encoding="utf-8")
        (cdir / "rn").write_text(_USER_RN, encoding="utf-8")

    ref_out = work / "ref_out"
    run_out = work / "run_out"
    for cname, odir in (("user_ref_case", ref_out), ("user_run_case", run_out)):
        tr = run_cmd(
            [
                str(spyres_bin),
                "trace",
                "star",
                str(work / cname),
                "--out",
                str(odir),
                "--max-steps",
                "5",
                "--respect-intervals",
                "--write-profiles",
            ]
        )
        assert tr.returncode == 0, tr.stdout + "\n" + tr.stderr
        assert (odir / "LOGS" / "history.data").is_file()
        assert list((odir / "LOGS").glob("profile*.data"))
        assert list((odir / "photos").iterdir())
        assert (odir / "final.mod").is_file()

    assert (
        run_cmd(
            [
                str(spyres_bin),
                "diff",
                "history",
                "--ref",
                str(ref_out),
                "--run",
                str(run_out),
            ]
        ).returncode
        == 0
    )
    assert (
        run_cmd(
            [
                str(spyres_bin),
                "diff",
                "mod",
                str(ref_out / "final.mod"),
                str(run_out / "final.mod"),
            ]
        ).returncode
        == 0
    )
    assert (
        run_cmd(
            [
                str(spyres_bin),
                "diff",
                "artifacts",
                "--ref",
                str(ref_out),
                "--run",
                str(run_out),
            ]
        ).returncode
        == 0
    )

    photos = sorted(p for p in (run_out / "photos").iterdir() if p.is_file())
    photo_pick = photos[0]
    restart_out = work / "restart_out"
    rr = run_cmd(
        [
            str(spyres_bin),
            "trace",
            "star",
            str(work / "user_run_case"),
            "--photo",
            str(photo_pick),
            "--out",
            str(restart_out),
            "--max-steps",
            "5",
        ]
    )
    assert rr.returncode == 0, rr.stdout + "\n" + rr.stderr
    assert (
        run_cmd(
            [
                str(spyres_bin),
                "diff",
                "restart",
                "--ref-model",
                str(ref_out / "final.mod"),
                "--run-model",
                str(restart_out / "final.mod"),
                "--ref-history",
                str(ref_out / "LOGS" / "history.data"),
                "--run-history",
                str(restart_out / "LOGS" / "history.data"),
                "--photo",
                str(photo_pick),
            ]
        ).returncode
        == 0
    )

    # Negative restart tests: mutated .mod or post-photo history -> exit 2.
    restart_mut_mod = work / "restart_mut_mod"
    shutil.copytree(restart_out, restart_mut_mod)
    _mutate_mod_scalar(restart_mut_mod / "final.mod")
    assert (
        run_cmd(
            [
                str(spyres_bin),
                "diff",
                "restart",
                "--ref-model",
                str(ref_out / "final.mod"),
                "--run-model",
                str(restart_mut_mod / "final.mod"),
                "--ref-history",
                str(ref_out / "LOGS" / "history.data"),
                "--run-history",
                str(restart_out / "LOGS" / "history.data"),
                "--photo",
                str(photo_pick),
            ]
        ).returncode
        == 2
    )

    restart_mut_hist = work / "restart_mut_hist"
    shutil.copytree(restart_out, restart_mut_hist)
    _mutate_first_history_row(restart_mut_hist / "LOGS" / "history.data")
    assert (
        run_cmd(
            [
                str(spyres_bin),
                "diff",
                "restart",
                "--ref-model",
                str(ref_out / "final.mod"),
                "--run-model",
                str(restart_out / "final.mod"),
                "--ref-history",
                str(ref_out / "LOGS" / "history.data"),
                "--run-history",
                str(restart_mut_hist / "LOGS" / "history.data"),
                "--photo",
                str(photo_pick),
            ]
        ).returncode
        == 2
    )

    plot_png = work / "user_track.png"
    rp = run_cmd(
        [
            str(spyres_bin),
            "plot",
            "track",
            str(run_out / "LOGS" / "history.data"),
            "--preset",
            "hr",
            "--out",
            str(plot_png),
        ]
    )
    assert rp.returncode == 0, rp.stderr
    assert plot_png.is_file() and plot_png.stat().st_size > 5_000

    cmp_png = work / "user_cmp.png"
    rcmp = run_cmd(
        [
            str(spyres_bin),
            "plot",
            "compare",
            "user_run",
            "--suite",
            "star",
            "--spyres-history",
            str(run_out / "LOGS" / "history.data"),
            "--mesa-history",
            str(ref_out / "LOGS" / "history.data"),
            "--out",
            str(cmp_png),
        ]
    )
    assert rcmp.returncode == 0, rcmp.stderr
    assert cmp_png.is_file() and cmp_png.stat().st_size > 5_000

    hdr_mut = work / "hdr_mut"
    shutil.copytree(run_out, hdr_mut)
    p_hdr = next((hdr_mut / "LOGS").glob("profile*.data"))
    pl = p_hdr.read_text(encoding="utf-8").splitlines(keepends=True)
    cols = pl[1].split()
    vals = pl[2].split()
    if "date" in cols:
        old_date = vals[cols.index("date")]
        new_date = '"19991231"' if old_date != '"19991231"' else '"20000101"'
        pl[2] = pl[2].replace(old_date, new_date, 1)
        p_hdr.write_text("".join(pl), encoding="utf-8")
        assert (
            run_cmd(
                [
                    str(spyres_bin),
                    "diff",
                    "artifacts",
                    "--ref",
                    str(ref_out),
                    "--run",
                    str(hdr_mut),
                ]
            ).returncode
            == 0
        )
        assert (
            run_cmd(
                [
                    str(spyres_bin),
                    "diff",
                    "artifacts",
                    "--ref",
                    str(ref_out),
                    "--run",
                    str(hdr_mut),
                    "--strict-headers",
                ]
            ).returncode
            == 2
        )

    mut_dir = work / "mut_out"
    shutil.copytree(run_out, mut_dir)
    _mutate_first_history_row(mut_dir / "LOGS" / "history.data")
    assert (
        run_cmd(
            [
                str(spyres_bin),
                "diff",
                "history",
                "--ref",
                str(ref_out),
                "--run",
                str(mut_dir),
            ]
        ).returncode
        == 2
    )

    _mutate_mod_scalar(mut_dir / "final.mod")
    assert (
        run_cmd(
            [
                str(spyres_bin),
                "diff",
                "mod",
                str(ref_out / "final.mod"),
                str(mut_dir / "final.mod"),
            ]
        ).returncode
        == 2
    )
    assert (
        run_cmd(
            [
                str(spyres_bin),
                "diff",
                "artifacts",
                "--ref",
                str(ref_out),
                "--run",
                str(mut_dir),
            ]
        ).returncode
        == 2
    )
