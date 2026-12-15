# SPDX-License-Identifier: GPL-3.0-or-later
"""End-to-end acceptance test for built SPYRES wheels on user MESA runs."""

from __future__ import annotations

import importlib.metadata
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tomllib
import venv
import zipfile

import pytest

from spyres.data import fetch

pytestmark = pytest.mark.invariant

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]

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


def _resolve_or_build_wheel(dist_dir: pathlib.Path) -> pathlib.Path:
    """Return prebuilt ``SPYRES_WHEEL_PATH`` or build one into ``dist_dir``."""
    override = os.environ.get("SPYRES_WHEEL_PATH", "").strip()
    if override:
        whl = pathlib.Path(override)
        assert whl.is_file(), f"SPYRES_WHEEL_PATH does not exist: {whl}"
        return whl

    dist_dir.mkdir(parents=True, exist_ok=True)
    target_dir = REPO_ROOT / "target"
    profile = "dev"
    if (target_dir / "ci" / "lib_rust.so").is_file():
        profile = "ci"
    elif (target_dir / "release" / "lib_rust.so").is_file():
        profile = "release"

    env = os.environ.copy()
    env.setdefault("CARGO_BUILD_JOBS", "4")
    env["CARGO_TARGET_DIR"] = str(target_dir)

    maturin_bin = shutil.which("maturin") or str(
        pathlib.Path(sys.executable).with_name("maturin")
    )
    if pathlib.Path(maturin_bin).is_file():
        cmd = [
            maturin_bin,
            "build",
            "--profile",
            profile,
            "--interpreter",
            sys.executable,
            "--out",
            str(dist_dir),
        ]
    else:
        env["MATURIN_PEP517_ARGS"] = f"--profile={profile}"
        cmd = [
            sys.executable,
            "-m",
            "pip",
            "wheel",
            "--no-build-isolation",
            "--no-deps",
            "-w",
            str(dist_dir),
            str(REPO_ROOT),
        ]
    res = subprocess.run(
        cmd,
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stdout + "\n" + res.stderr
    wheels = list(dist_dir.glob("*.whl"))
    assert len(wheels) == 1, wheels
    return wheels[0]


def _install_wheel_isolated(
    whl_path: pathlib.Path,
    venv_dir: pathlib.Path,
) -> tuple[pathlib.Path, pathlib.Path]:
    """Install ``whl_path`` cleanly with only runtime deps and no checkout."""
    venv.create(venv_dir, with_pip=False, symlinks=True)
    v_py = venv_dir / "bin" / "python"
    v_sp = next((venv_dir / "lib").glob("python*/site-packages"))
    host_sp = pathlib.Path(next(p for p in sys.path if "site-packages" in p))

    pyproject = tomllib.loads(
        (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    )
    visited: set[str] = set()
    queue: list[str] = []
    for raw_req in pyproject["project"]["dependencies"]:
        name_part = raw_req.split(";")[0].strip()
        if (
            ";" in raw_req
            and "python_version <" in raw_req
            and sys.version_info >= (3, 14)
        ):
            continue
        pkg = re.split(r"[<>=!~ \[]", name_part, maxsplit=1)[0].strip().lower()
        queue.append(pkg.replace("_", "-"))

    runtime_entries: set[str] = set()
    while queue:
        pkg = queue.pop(0)
        if pkg in visited or pkg == "spyres":
            continue
        visited.add(pkg)
        try:
            dist = importlib.metadata.distribution(pkg)
        except importlib.metadata.PackageNotFoundError:
            continue
        for rel in dist.files or ():
            top = rel.parts[0]
            if top not in ("..", "__pycache__") and not top.endswith(
                ".dist-info"
            ):
                runtime_entries.add(top)
        dist_path = getattr(dist, "_path", None)
        if dist_path is not None:
            runtime_entries.add(pathlib.Path(dist_path).name)
        for req in dist.requires or ():
            if ";" in req and "extra ==" in req:
                continue
            dep = re.split(r"[<>=!~ ;\[@]", req, maxsplit=1)[0].strip().lower()
            dep = dep.replace("_", "-")
            if dep and dep not in visited:
                queue.append(dep)

    for entry_name in sorted(runtime_entries):
        src_item = host_sp / entry_name
        dst_item = v_sp / entry_name
        if src_item.exists() and not dst_item.exists():
            dst_item.symlink_to(src_item)

    with zipfile.ZipFile(whl_path) as zf:
        zf.extractall(v_sp)

    spyres_bin = venv_dir / "bin" / "spyres"
    spyres_bin.write_text(
        f"#!{v_py}\nimport sys\nfrom spyres.cli import main\n"
        "sys.exit(main())\n",
        encoding="utf-8",
    )
    spyres_bin.chmod(0o755)
    return v_py, spyres_bin


def test_built_wheel_runs_user_mesa_directory_without_dev_extra(
    tmp_path: pathlib.Path,
) -> None:
    """Exercise trace, diff, restart, and plot in an isolated wheel venv."""
    whl = _resolve_or_build_wheel(tmp_path / "dist")

    with zipfile.ZipFile(whl) as zf:
        packaged = set(zf.namelist())
    for forbidden_prefix in (
        "spyres/bench/",
        "spyres/testing/dashboard/",
        "spyres/testing/inventory/",
        "spyres/testing/probes/",
        "spyres/testing/harness/case_manifest.py",
        "spyres/testing/harness/_verdict_types.py",
        "spyres/testing/harness/cli/harness.py",
        "spyres/testing/harness/cli/common.py",
        "spyres/testing/harness/cli/merge.py",
    ):
        assert not any(
            name.startswith(forbidden_prefix) for name in packaged
        ), f"dev artifact leaked into built wheel: {forbidden_prefix}"
    for required_member in (
        "spyres/testing/harness/_stage_logs_runner.py",
        "spyres/testing/harness/_trace_types.py",
        "spyres/testing/harness/_restart_cli.py",
        "spyres/testing/harness/cli/trace.py",
        "spyres/testing/compare/_artifacts_cli.py",
    ):
        assert required_member in packaged

    venv_dir = tmp_path / "venv"
    v_py, spyres_bin = _install_wheel_isolated(whl, venv_dir)

    work = tmp_path / "work"
    work.mkdir()
    (work / "home").mkdir()
    (work / "rates_cache").mkdir()
    clean_env = {
        "PATH": f"{venv_dir / 'bin'}:{os.environ.get('PATH', '/usr/bin:/bin')}",
        "HOME": str(work / "home"),
        "SPYRES_DATA_DIR": str(fetch.resolve_data_dir()),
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
            "import spyres, spyres.star, spyres.binary, spyres.astero; "
            "print(spyres.__file__)",
        ]
    )
    assert imp.returncode == 0, imp.stderr
    assert str(venv_dir) in imp.stdout

    dev_imp = run_cmd([str(v_py), "-c", "import spyres.testing.dashboard"])
    assert dev_imp.returncode != 0

    for bad_cmd in (
        [str(spyres_bin), "dashboard", "check"],
        [str(spyres_bin), "harness", "run"],
    ):
        bad_res = run_cmd(bad_cmd)
        assert bad_res.returncode != 0
        assert "Traceback" not in bad_res.stderr
        assert "[dev]" in bad_res.stderr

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
    hist_lines = (mut_dir / "LOGS" / "history.data").read_text().splitlines()
    row0 = hist_lines[6].split()
    row0[1] = f"{float(row0[1]) * 1.05:.16e}"
    hist_lines[6] = " ".join(f"{tok:>24s}" for tok in row0)
    (mut_dir / "LOGS" / "history.data").write_text(
        "\n".join(hist_lines) + "\n", encoding="utf-8"
    )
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

    mod_lines = (mut_dir / "final.mod").read_text().splitlines()
    for idx, ln in enumerate(mod_lines):
        if ln.strip().startswith(("Teff", "star_age")):
            k, v = ln.split(None, 1)
            new_v = float(v.replace("D", "E")) * 1.05
            mod_lines[idx] = f"{k} {new_v:.16E}".replace("E", "D")
            break
    (mut_dir / "final.mod").write_text(
        "\n".join(mod_lines) + "\n", encoding="utf-8"
    )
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
