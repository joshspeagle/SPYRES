# SPDX-License-Identifier: GPL-3.0-or-later
"""Hermetic unit tests for ``scripts/data/verify_generated.py``."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import pathlib
import stat
import subprocess
import sys
import types
from typing import Any

import pytest

pytestmark = pytest.mark.invariant

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_VERIFIER_PATH = _REPO_ROOT / "scripts" / "data" / "verify_generated.py"
_SYNTH_HOST_LDD = "ldd (Ubuntu GLIBC 2.39-0ubuntu8.8) 2.39"
_CRLIBM_TABLE_FILES = (
    "asincos.rs",
    "atan.rs",
    "atan_acc.rs",
    "csh.rs",
    "exp.rs",
    "expm1.rs",
    "log.rs",
    "log1p.rs",
    "mod.rs",
    "pow.rs",
    "rem_pio2.rs",
    "scs.rs",
    "trig.rs",
    "trig_acc.rs",
    "trigpi.rs",
)

_EXPECTED_RUST_FILES = {
    "crates/spyres-autodiff/src/order2_gen.rs",
    "crates/spyres-autodiff/src/order3_gen.rs",
    "crates/spyres-autodiff/src/overloads_gen.rs",
    "crates/spyres-turb/src/tdc_gen.rs",
    "crates/spyres-replay-state/src/generated.rs",
    "crates/spyres-utils/src/fortran_write_cases.rs",
    "crates/spyres-gyre/src/quadmath_data.rs",
    "crates/spyres-math/src/glibc_exp_pow_data.rs",
    "crates/spyres-math/src/glibc_log_data.rs",
    "crates/spyres-math/src/glibc_trig_data.rs",
    *(
        f"crates/spyres-math/src/crlibm/tables/{fname}"
        for fname in _CRLIBM_TABLE_FILES
    ),
}


def _load_verifier() -> types.ModuleType:
    """Dynamically load ``scripts/data/verify_generated.py``."""
    spec = importlib.util.spec_from_file_location(
        "_test_verify_generated_mod", _VERIFIER_PATH
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load {_VERIFIER_PATH}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _write(path: pathlib.Path, content: str | bytes) -> pathlib.Path:
    """Create parent directories and write UTF-8 text or raw bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content, encoding="utf-8")
    return path


def _fmt_rust(source: str, repo_root: pathlib.Path) -> str:
    """Format a Rust snippet with ``rustfmt`` for ``repo_root``."""
    proc = subprocess.run(
        [
            "rustfmt",
            "--edition",
            "2021",
            "--config-path",
            str(repo_root / "rustfmt.toml"),
            "--emit",
            "stdout",
        ],
        input=source,
        text=True,
        capture_output=True,
        check=True,
    )
    return proc.stdout


def _setup_autodiff_targets(repo: pathlib.Path) -> None:
    """Create synthetic ``translate_mesa_dual.py`` and autodiff/TDC files."""
    script_lines = [
        "import argparse, pathlib",
        "p = argparse.ArgumentParser()",
        "p.add_argument('--mesa-dir', required=True)",
        "p.add_argument('--tag', default='')",
        "p.add_argument('--out', required=True)",
        "p.add_argument('--module', default='')",
        "p.add_argument('--rust-type', default='')",
        "p.add_argument('--emit-overloads', action='store_true')",
        "p.add_argument('--modules', nargs='*', default=[])",
        "p.add_argument('--tdc', action='store_true')",
        "a = p.parse_args()",
        (
            "k = 'overloads' if a.emit_overloads else "
            "('tdc' if a.tdc else a.rust_type)"
        ),
        "txt = f'// @generated\\npub const KIND: &str = \"{k}:{a.tag}\";\\n'",
        "pathlib.Path(a.out).write_text(txt, encoding='utf-8')",
    ]
    _write(
        repo / "scripts/autodiff/translate_mesa_dual.py",
        "\n".join(script_lines) + "\n",
    )
    rust_outputs = {
        "crates/spyres-autodiff/src/order2_gen.rs": (
            "AutoDiffReal2VarOrder2:26.4.1"
        ),
        "crates/spyres-autodiff/src/order3_gen.rs": (
            "AutoDiffReal2VarOrder3:26.4.1"
        ),
        "crates/spyres-autodiff/src/overloads_gen.rs": "overloads:26.4.1",
        "crates/spyres-turb/src/tdc_gen.rs": "tdc:26.4.1",
    }
    for rel, val in rust_outputs.items():
        raw = f'// @generated\npub const KIND: &str = "{val}";\n'
        _write(repo / rel, _fmt_rust(raw, repo))


def _setup_replay_and_write_cases(
    repo: pathlib.Path, tmp_path: pathlib.Path
) -> dict[str, pathlib.Path]:
    """Create synthetic replay-state and Fortran write-case generators."""
    _write(
        repo / "benchmarks/fortran_mesa/replay/state_rust_map.py",
        (
            "def build(spec, repo):\n"
            "    n = spec.get('name', 'default')\n"
            "    return f'// @generated\\npub fn replay_marker() "
            '-> &\\x27static str {{ "{n}" }}\\n\', {}\n'
        ),
    )
    spec_path = _write(tmp_path / "state_spec.json", json.dumps({"name": "v1"}))
    _write(
        repo / "crates/spyres-replay-state/src/generated.rs",
        _fmt_rust(
            '// @generated\npub fn replay_marker() -> &\'static str { "v1" }\n',
            repo,
        ),
    )
    _write(
        repo
        / "benchmarks/fortran_mesa/fortran_format_oracle/gen_write_cases.py",
        (
            "import pathlib\n"
            "RS = pathlib.Path('unused')\n"
            "def write_rust():\n"
            "    RS.write_text("
            "'// @generated\\npub const FMT_CASE: i32 = 7;\\n', "
            "encoding='utf-8')\n"
        ),
    )
    _write(
        repo / "crates/spyres-utils/src/fortran_write_cases.rs",
        _fmt_rust("// @generated\npub const FMT_CASE: i32 = 7;\n", repo),
    )
    return {"state_spec": spec_path}


def _setup_quadmath_rust(
    repo: pathlib.Path, tmp_path: pathlib.Path
) -> pathlib.Path:
    """Create synthetic ``quadmath_data.rs`` and its GCC source marker."""
    gcc_dir = tmp_path / "gcc_src"
    _write(gcc_dir / "MARKER.txt", "gcc\n")
    quad_text = (
        "// Generated by gen_quadmath_data.py\npub const QUAD: i32 = 1;\n"
    )
    _write(
        repo / "crates/spyres-gyre/tests/data/gcc_15_2_0/gen_quadmath_data.py",
        f"print({quad_text!r}, end='')\n",
    )
    _write(
        repo / "crates/spyres-gyre/src/quadmath_data.rs",
        _fmt_rust(quad_text, repo),
    )
    return gcc_dir


def _setup_external_math_rust(
    repo: pathlib.Path, tmp_path: pathlib.Path
) -> dict[str, pathlib.Path]:
    """Create synthetic quadmath and glibc Rust data generators."""
    gcc_dir = _setup_quadmath_rust(repo, tmp_path)
    glibc_dir = tmp_path / "glibc_src"
    _write(glibc_dir / "sysdeps/ieee754/dbl-64/e_log_data.c", "/* log */\n")
    src_sha = hashlib.sha256(b"/* glibc upstream source */\n").hexdigest()
    gdata = "crates/spyres-math/tests/data/glibc_2_39"
    stubs = (
        (
            "gen_glibc_exp_pow_tables.py",
            "glibc_exp_pow_data.rs",
            "pub const EXP: i32 = 2;",
        ),
        (
            "gen_glibc_log_table.py",
            "glibc_log_data.rs",
            f"// e_log_data.c SHA-256 {src_sha}\npub const LOG: i32 = 3;",
        ),
        (
            "gen_glibc_trig_tables.py",
            "glibc_trig_data.rs",
            f"// s_sincosf_data.h SHA-256 {src_sha}\npub const TRIG: i32 = 4;",
        ),
    )
    for gen_name, rs_name, body in stubs:
        rust_text = f"// Generated from glibc\n{body}\n"
        _write(repo / f"{gdata}/{gen_name}", f"print({rust_text!r}, end='')\n")
        _write(
            repo / f"crates/spyres-math/src/{rs_name}",
            _fmt_rust(rust_text, repo),
        )
    return {
        "gcc": gcc_dir,
        "glibc": glibc_dir,
        "src_sha": pathlib.Path(src_sha),
    }


def _setup_synthetic_mesa_tables(
    repo: pathlib.Path, mesa_dir: pathlib.Path
) -> None:
    """Create synthetic MESA nets, ionization, and namelist table fixtures."""
    _write(mesa_dir / "net_source.txt", "net=basic\n")
    _write(
        repo / "scripts/data/build_physics_bundles.py",
        (
            "import hashlib, pathlib\n"
            "def build_nets_bin(mesa_dir, out_path):\n"
            "    data = b'NETS:' + (mesa_dir / 'net_source.txt').read_bytes()\n"
            "    pathlib.Path(out_path).write_bytes(data)\n"
            "    return hashlib.sha256(data).hexdigest()\n"
        ),
    )
    _write(repo / "crates/spyres-net/data/nets.bin", b"NETS:net=basic\n")
    _write(
        repo / "crates/spyres-ionization/data/ion_tables_full.bin", b"ION_V1"
    )
    _write(
        repo / "crates/spyres-ionization/data/ion_tables_full.toml",
        'z1_suffix = "_z1"\n',
    )
    _write(
        repo / "scripts/data/build_ion_tables.py",
        (
            "import argparse, pathlib, sys\n"
            "p = argparse.ArgumentParser()\n"
            "p.add_argument('--mesa-dir', required=True)\n"
            "p.add_argument('--z1-suffix', default='')\n"
            "p.add_argument('--out', required=True)\n"
            "p.add_argument('--manifest-out', required=True)\n"
            "p.add_argument('--check', action='store_true')\n"
            "a = p.parse_args()\n"
            "ok = pathlib.Path(a.out).read_bytes() == b'ION_V1' "
            "and a.z1_suffix == '_z1'\n"
            "sys.exit(0 if ok else 1)\n"
        ),
    )


def _setup_synthetic_namelist_and_binary128(repo: pathlib.Path) -> None:
    """Create synthetic namelist keys and binary128 vector fixtures."""
    nl_bytes = b"[controls]\nteff = 5000\n"
    _write(
        repo / "crates/spyres-schema/data/mesa_26_4_1_namelist_keys.txt",
        nl_bytes,
    )
    _write(
        repo / "scripts/data/build_namelist_keys.py",
        (
            "import argparse, pathlib, sys\n"
            "p = argparse.ArgumentParser()\n"
            "p.add_argument('--mesa-dir', required=True)\n"
            "p.add_argument('--out', required=True)\n"
            "p.add_argument('--check', action='store_true')\n"
            "a = p.parse_args()\n"
            "ok = pathlib.Path(a.out).read_bytes() "
            "== b'[controls]\\nteff = 5000\\n'\n"
            "sys.exit(0 if ok else 1)\n"
        ),
    )
    vec_tsv = "fn\tx\ty\nexp_q\t0x1\t0x2\n"
    _write(
        repo / "crates/spyres-math/tests/data/binary128_vectors.tsv", vec_tsv
    )
    _write(
        repo / "crates/spyres-math/tests/data/gen_binary128_vectors.py",
        f"import sys\nsys.stdout.write({vec_tsv!r})\n",
    )


def _setup_synthetic_glibc(
    repo: pathlib.Path,
    sdk_root: pathlib.Path,
    src_sha: str,
    rel_dir: str = "crates/spyres-math/tests/data/glibc_2_39",
) -> None:
    """Create synthetic ``glibc_*`` vectors, C driver, TSVs, and SDK script."""
    gdir = repo / rel_dir
    _write(
        gdir / "SOURCES.tsv",
        f"sysdeps/ieee754/dbl-64/e_log_data.c\t1\t{src_sha}\n"
        f"sysdeps/ieee754/flt-32/s_sincosf_data.h\t1\t{src_sha}\n",
    )
    vec_text = (
        "# generator: gen_glibc_log_vectors.c\n"
        f"# host: {_SYNTH_HOST_LDD}\n"
        "# glibc_version: 2.39\n"
        "# seed: 0x1234\n"
        "# count: 2\n"
        "# chunk: 2\n"
        "# explicit_stream: 1\n\n"
        "[ln:explicit]\n0x1\t0x2\n"
        "[ln:digest]\n0xabcd\n"
    )
    vec_path = _write(gdir / "glibc_log_vectors.txt", vec_text)
    vec_sha = hashlib.sha256(vec_path.read_bytes()).hexdigest()
    _write(gdir / "SHA256SUMS.tsv", f"{vec_sha}\tglibc_log_vectors.txt\n")
    _write(
        gdir / "gen_glibc_log_vectors.c",
        (
            "#define SEED UINT64_C(0x1234)\n"
            "#define COUNT 2\n"
            "#define CHUNK 2\n"
            "#define EXPLICIT 1\n"
            'if (strcmp(gnu_get_libc_version(), "2.39") != 0) return 2;\n'
        ),
    )
    sdk_bin = _write(
        sdk_root / "bin/mesasdk_version",
        "#!/bin/sh\necho x86_64-linux-26.6.1\n",
    )
    sdk_bin.chmod(sdk_bin.stat().st_mode | stat.S_IXUSR)


def _setup_synthetic_new_targets(
    repo: pathlib.Path, mesa_dir: pathlib.Path
) -> None:
    """Create synthetic fixtures/ledgers for HDF5, rates, audit, and bins."""
    h5_specs = (
        (
            "GMP_r_c14_wk-minus_n14.digest.txt",
            "star/test_suite/custom_rates/tables_hashimoto/"
            "GMP_r_c14_wk-minus_n14.h5",
        ),
        (
            "GMP_r_n14_wk_c14.digest.txt",
            "star/test_suite/custom_rates/tables_hashimoto/GMP_r_n14_wk_c14.h5",
        ),
        (
            "S13_r_be7_wk_li7.digest.txt",
            "data/rates_data/rate_tables/S13_r_be7_wk_li7.h5",
        ),
    )
    for digest_name, src_rel in h5_specs:
        payload = f"h5:{digest_name}\n".encode()
        _write(mesa_dir / src_rel, payload)
        sha = hashlib.sha256(payload).hexdigest()
        _write(
            repo / f"crates/spyres-rates/tests/data/hdf5_min/{digest_name}",
            "# Generated by scripts/data/make_hdf5_digest_fixtures.py\n"
            f"# sha256 {sha}\n",
        )
    _write(
        repo / "scripts/data/make_hdf5_digest_fixtures.py",
        (
            "import hashlib, pathlib, sys\n"
            "out_dir, mesa_dir = pathlib.Path(sys.argv[1]), "
            "pathlib.Path(sys.argv[2])\n"
            "for rel in sys.argv[3:]:\n"
            "    src = mesa_dir / rel\n"
            "    sha = hashlib.sha256(src.read_bytes()).hexdigest()\n"
            "    out = out_dir / (src.stem + '.digest.txt')\n"
            "    out.write_text("
            "'# Generated by scripts/data/make_hdf5_digest_fixtures.py\\n'"
            " + f'# sha256 {sha}\\n', encoding='utf-8')\n"
        ),
    )
    rates_files = {
        "weak_info.list": b"weak_info=1\n",
        "skip_warnings.list": b"skip=0\n",
        "rate_tables/weak_rate_list.txt": b"S13_r_be7_wk_li7.h5\n",
        "rate_tables/S13_r_be7_wk_li7.h5": b"h5:S13_r_be7_wk_li7.digest.txt\n",
        "weakreactions.tables": b"RATES_V1\n",
    }
    for rel, content in rates_files.items():
        _write(mesa_dir / f"data/rates_data/{rel}", content)
        _write(
            repo
            / f"crates/spyres-rates/tests/data/rates_state/rates_data/{rel}",
            content,
        )
    _write(
        repo / "scripts/data/make_rates_state_fixture.py",
        (
            "import argparse, pathlib, shutil\n"
            "p = argparse.ArgumentParser()\n"
            "p.add_argument('--mesa-dir', required=True)\n"
            "a = p.parse_args()\n"
            "src = pathlib.Path(a.mesa_dir) / 'data' / 'rates_data'\n"
            "out = pathlib.Path("
            "'crates/spyres-rates/tests/data/rates_state/rates_data')\n"
            "(out / 'rate_tables').mkdir(parents=True, exist_ok=True)\n"
            "for r in ('weak_info.list', 'skip_warnings.list', "
            "'rate_tables/weak_rate_list.txt', "
            "'rate_tables/S13_r_be7_wk_li7.h5', 'weakreactions.tables'):\n"
            "    shutil.copyfile(src / r, out / r)\n"
        ),
    )
    _write(
        repo / "benchmarks/history_harness/mesa_terminations.toml",
        "# Generated by scripts/audit/mesa_terminations.py\n"
        "[expected]\nok = 1\n",
    )
    _write(
        repo / "scripts/audit/mesa_terminations.py",
        (
            "import argparse, pathlib, sys\n"
            "p = argparse.ArgumentParser()\n"
            "p.add_argument('--repo-root', required=True)\n"
            "p.add_argument('--check', action='store_true')\n"
            "a = p.parse_args()\n"
            "txt = (pathlib.Path(a.repo_root) / "
            "'benchmarks/history_harness/mesa_terminations.toml')"
            ".read_text(encoding='utf-8')\n"
            "ok = '[expected]\\nok = 1\\n' in txt\n"
            "if ok:\n"
            "    print('manifest terminations agree')\n"
            "sys.exit(0 if ok else 1)\n"
        ),
    )
    _write(
        repo / "benchmarks/history_harness/extras_routines.toml",
        "# GENERATED by scripts/audit/render_extras_routines.py\n"
        '[[cases]]\nsuite = "star"\ncase = "stub"\n',
    )
    _write(
        repo / "scripts/audit/render_extras_routines.py",
        (
            "import argparse, pathlib, sys\n"
            "p = argparse.ArgumentParser()\n"
            "p.add_argument('--repo-root', required=True)\n"
            "p.add_argument('--mesa-dir', required=True)\n"
            "p.add_argument('--check', action='store_true')\n"
            "a = p.parse_args()\n"
            "exp = '# GENERATED by scripts/audit/render_extras_routines.py\\n'"
            ' + \'[[cases]]\\nsuite = "star"\\ncase = "stub"\\n\'\n'
            "cur = (pathlib.Path(a.repo_root) / "
            "'benchmarks/history_harness/extras_routines.toml')"
            ".read_text(encoding='utf-8')\n"
            "if cur != exp:\n"
            "    sys.stderr.write('STALE: extras_routines.toml\\n')\n"
            "    sys.exit(1)\n"
            "print('OK: extras_routines.toml matches')\n"
        ),
    )
    _write(
        repo / "benchmarks/migration_map/internal_writes.toml",
        '[[internal_writes]]\nsite_id = "demo:key:l1"\n',
    )
    _write(
        repo / "scripts/audit/extract_internal_writes.py",
        (
            "import argparse, pathlib, sys\n"
            "p = argparse.ArgumentParser()\n"
            "p.add_argument('--mesa-dir', required=True)\n"
            "p.add_argument('--keys-file', required=True)\n"
            "p.add_argument('--catalogue', required=True)\n"
            "p.add_argument('--check', action='store_true')\n"
            "a = p.parse_args()\n"
            "exp = '[[internal_writes]]\\nsite_id = \"demo:key:l1\"\\n'\n"
            "cur = pathlib.Path(a.catalogue).read_text(encoding='utf-8')\n"
            "if cur != exp:\n"
            "    sys.stderr.write('MISSING: demo:key:l1\\n')\n"
            "    sys.exit(1)\n"
            "print('Extracted 1 internal write site(s); catalogue has 1; "
            "missing=0, spurious=0.')\n"
        ),
    )
    _write(
        mesa_dir / "auto_diff/make/auto_diff_real_1var_order1_module.o",
        b"\x7fELF",
    )
    _write(
        repo / "scripts/autodiff/minmax_operand_order.py",
        (
            "import argparse, sys\n"
            "p = argparse.ArgumentParser()\n"
            "p.add_argument('--mesa-dir', required=True)\n"
            "p.parse_args()\n"
            "sys.stdout.write('== auto_diff_real_1var_order1\\n"
            "table agrees with the objects\\n')\n"
        ),
    )
    _write(
        repo / "benchmarks/fortran_mesa/autodiff_support_int/"
        "int_minmax_operand_order.txt",
        "# Output of scripts/autodiff/minmax_operand_order.py\n"
        "== auto_diff_real_1var_order1\n"
        "table agrees with the objects\n",
    )
    bin_assets = {
        "crates/spyres-atm/data/atm_tables.bin": b"FATM0001stub",
        "crates/spyres-chem/data/nuclides_full.bin": b"FMCHM001stub",
        "crates/spyres-star/data/zams_z2m2_y28_subset.bin": b"MZAMstub",
        "crates/spyres-rates/tests/data/rates_state/mesa_cache/"
        "jina_reaclib.bin": b"JINA",
        "crates/spyres-rates/tests/data/rates_state/mesa_cache/"
        "weakreactions.bin": b"WEAK",
    }
    for rel, raw in bin_assets.items():
        _write(repo / rel, raw)


def _setup_crlibm_tables(repo: pathlib.Path) -> None:
    """Create synthetic ``gen_crlibm_tables.py`` and generated table modules."""
    file_map = {
        fname: (f'// @generated\npub(crate) const TAG: &str = "{fname}";\n')
        for fname in _CRLIBM_TABLE_FILES
    }
    _write(
        repo / "crates/spyres-math/scripts/gen_crlibm_tables.py",
        (
            "import pathlib\n"
            "CSRC_DIR = pathlib.Path('unused_csrc')\n"
            "TABLES_DIR = pathlib.Path('unused_tables')\n"
            f"_FILES = {file_map!r}\n"
            "def build_all():\n"
            "    return dict(_FILES), {}\n"
        ),
    )
    for fname, content in file_map.items():
        _write(repo / f"crates/spyres-math/src/crlibm/tables/{fname}", content)


def _create_synthetic_repo(tmp_path: pathlib.Path) -> dict[str, pathlib.Path]:
    """Assemble a full synthetic repository under ``tmp_path``."""
    repo = tmp_path / "repo"
    mesa_dir = tmp_path / "mesa"
    sdk_root = tmp_path / "sdk"
    _write(repo / "rustfmt.toml", 'max_width = 80\nedition = "2021"\n')
    _write(
        repo / "src/spyres/data/bundles.toml",
        (
            "[upstream_reference]\n"
            'git_tag = "26.4.1"\n'
            'sdk_version = "x86_64-linux-26.6.1"\n'
        ),
    )
    _setup_autodiff_targets(repo)
    _setup_crlibm_tables(repo)
    paths = _setup_replay_and_write_cases(repo, tmp_path)
    ext = _setup_external_math_rust(repo, tmp_path)
    _setup_synthetic_mesa_tables(repo, mesa_dir)
    _setup_synthetic_namelist_and_binary128(repo)
    _setup_synthetic_glibc(repo, sdk_root, ext["src_sha"].name)
    _setup_synthetic_new_targets(repo, mesa_dir)
    return {
        "repo": repo,
        "mesa": mesa_dir,
        "sdk": sdk_root,
        "state_spec": paths["state_spec"],
        "gcc": ext["gcc"],
        "glibc": ext["glibc"],
    }


def _full_cfg(
    mod: types.ModuleType, env: dict[str, pathlib.Path], **kw: Any
) -> Any:
    """Build a ``VerifyConfig`` wired to every synthetic fixture directory."""
    return mod.VerifyConfig(
        repo_root=env["repo"],
        mesa_dir=kw.get("mesa_dir", env["mesa"]),
        state_spec=kw.get("state_spec", env["state_spec"]),
        gcc_dir=kw.get("gcc_dir", env["gcc"]),
        glibc_dir=kw.get("glibc_dir", env["glibc"]),
        mesasdk_root=kw.get("mesasdk_root", env["sdk"]),
        sdk_glibc=kw.get("sdk_glibc"),
        skip_mesa_tables=kw.get("skip_mesa_tables", False),
        strict=kw.get("strict"),
        strict_glibc=kw.get("strict_glibc", False),
        strict_warnings=kw.get("strict_warnings", False),
        host_ldd_output=kw.get("host_ldd_output", _SYNTH_HOST_LDD),
    )


def test_discover_generated_rust_files_and_unregistered_drift(
    tmp_path: pathlib.Path,
) -> None:
    """Discover committed generated files and detect unregistered ones."""
    mod = _load_verifier()
    discovered = set(mod.discover_generated_rust_files(_REPO_ROOT))
    assert _EXPECTED_RUST_FILES.issubset(discovered)
    assert all("/tests/" not in rel for rel in discovered)

    env = _create_synthetic_repo(tmp_path)
    _write(
        env["repo"] / "crates/spyres-foo/tests/test_gen.rs", "// @generated\n"
    )
    _write(
        env["repo"] / "crates/spyres-foo/target/debug/out.rs", "// @generated\n"
    )
    unreg = "crates/spyres-foo/src/extra_gen.rs"
    _write(env["repo"] / unreg, "// @generated\npub const X: i32 = 1;\n")

    report = mod.run_verification(_full_cfg(mod, env))
    assert unreg in report["discovered_generated_rust"]
    assert (
        "crates/spyres-foo/tests/test_gen.rs"
        in report["discovered_generated_rust"]
    )
    assert (
        "crates/spyres-foo/target/debug/out.rs"
        not in report["discovered_generated_rust"]
    )
    by_id = {r["target_id"]: r for r in report["checks"]}
    unreg_key = f"unregistered:{unreg}"
    assert by_id[unreg_key]["status"] == "DRIFT"
    assert by_id[unreg_key]["path"] == unreg
    assert (
        by_id["unregistered:crates/spyres-foo/tests/test_gen.rs"]["status"]
        == "DRIFT"
    )
    assert report["exit_code"] == 1


def test_clean_match_and_json_out_preserves_files(
    tmp_path: pathlib.Path,
) -> None:
    """Clean synthetic repo exits 0 via CLI and keeps files untouched."""
    mod = _load_verifier()
    env = _create_synthetic_repo(tmp_path)
    watched = [env["repo"] / rel for rel in _EXPECTED_RUST_FILES]
    watched.append(env["repo"] / "crates/spyres-net/data/nets.bin")
    before = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in watched}
    json_out = tmp_path / "out/report.json"

    exit_code = mod.main(
        [
            "--repo-root",
            str(env["repo"]),
            "--mesa-dir",
            str(env["mesa"]),
            "--state-spec",
            str(env["state_spec"]),
            "--gcc-dir",
            str(env["gcc"]),
            "--glibc-dir",
            str(env["glibc"]),
            "--mesasdk-root",
            str(env["sdk"]),
            "--sdk-glibc",
            "2.39",
            "--json-out",
            str(json_out),
        ]
    )
    assert exit_code == 0
    report = json.loads(json_out.read_text(encoding="utf-8"))
    assert report["overall_status"] == "PASS"
    assert len(report["checks"]) == 37
    by_id = {r["target_id"]: r for r in report["checks"]}
    assert by_id["glibc_provenance"]["status"] == "provenance"
    assert all(
        r["status"] == "PASS"
        for r in report["checks"]
        if r["target_id"] != "glibc_provenance"
    )
    for path, (mtime_ns, content) in before.items():
        assert path.stat().st_mtime_ns == mtime_ns
        assert path.read_bytes() == content


@pytest.mark.parametrize(
    ("rel_path", "target_id", "mutated"),
    [
        (
            "crates/spyres-autodiff/src/order2_gen.rs",
            "autodiff_order2",
            b'// @generated\npub const KIND: &str = "drifted";\n',
        ),
        (
            "crates/spyres-turb/src/tdc_gen.rs",
            "turb_tdc",
            b'// @generated\npub const KIND: &str = "drifted";\n',
        ),
        (
            "crates/spyres-replay-state/src/generated.rs",
            "replay_state",
            (
                b"// @generated\n"
                b'pub fn replay_marker() -> &\'static str { "old" }\n'
            ),
        ),
        (
            "crates/spyres-utils/src/fortran_write_cases.rs",
            "fortran_write_cases",
            b"// @generated\npub const FMT_CASE: i32 = 999;\n",
        ),
        (
            "crates/spyres-net/data/nets.bin",
            "nets_bin",
            b"CORRUPTED_NETS",
        ),
        (
            "crates/spyres-ionization/data/ion_tables_full.bin",
            "ion_tables",
            b"CORRUPTED_ION",
        ),
        (
            "crates/spyres-schema/data/mesa_26_4_1_namelist_keys.txt",
            "namelist_keys",
            b"[controls]\nwrong_key = 1\n",
        ),
        (
            "crates/spyres-math/tests/data/binary128_vectors.tsv",
            "binary128_vectors",
            b"fn\tx\ty\nexp_q\t0x1\t0x999\n",
        ),
        (
            "crates/spyres-rates/tests/data/hdf5_min/"
            "GMP_r_n14_wk_c14.digest.txt",
            "hdf5_min_digests",
            b"# stale digest\n",
        ),
        (
            "crates/spyres-rates/tests/data/rates_state/rates_data/"
            "weakreactions.tables",
            "rates_state_fixture",
            b"CORRUPTED_RATES\n",
        ),
        (
            "benchmarks/history_harness/mesa_terminations.toml",
            "mesa_terminations",
            b"# Generated by scripts/audit/mesa_terminations.py\n"
            b"[expected]\nok = 0\n",
        ),
        (
            "benchmarks/history_harness/extras_routines.toml",
            "extras_routines",
            b"# GENERATED by scripts/audit/render_extras_routines.py\n"
            b"[[cases]]\n",
        ),
        (
            "benchmarks/migration_map/internal_writes.toml",
            "internal_writes",
            b'[[internal_writes]]\nsite_id = "demo:drifted:l2"\n',
        ),
        (
            "benchmarks/fortran_mesa/autodiff_support_int/"
            "int_minmax_operand_order.txt",
            "autodiff_minmax_order",
            b"# Output of scripts/autodiff/minmax_operand_order.py\ndrift\n",
        ),
        (
            "crates/spyres-atm/data/atm_tables.bin",
            "binary_assets",
            b"BAD_MAGIC",
        ),
    ],
)
def test_detects_synthetic_drift_without_mutating_repo(
    tmp_path: pathlib.Path, rel_path: str, target_id: str, mutated: bytes
) -> None:
    """Mutating any committed generated target triggers exit 1."""
    mod = _load_verifier()
    env = _create_synthetic_repo(tmp_path)
    target = _write(env["repo"] / rel_path, mutated)

    report = mod.run_verification(_full_cfg(mod, env))
    by_id = {r["target_id"]: r for r in report["checks"]}
    assert report["exit_code"] == 1
    assert report["overall_status"] == "DRIFT"
    assert by_id[target_id]["status"] == "DRIFT"
    assert target.read_bytes() == mutated


def test_skip_mesa_tables_and_ignores_ambient_mesa_dir(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Strict defaults ON with ``--mesa-dir``; opt-out/non-strict allow skip."""
    mod = _load_verifier()
    env = _create_synthetic_repo(tmp_path)
    monkeypatch.setenv("MESA_DIR", str(env["mesa"]))

    report_skip_strict = mod.run_verification(
        _full_cfg(mod, env, skip_mesa_tables=True)
    )
    assert report_skip_strict["strict"] is True
    assert report_skip_strict["exit_code"] == 1
    assert report_skip_strict["overall_status"] == "SKIP"

    report_skip = mod.run_verification(
        _full_cfg(mod, env, skip_mesa_tables=True, strict=False)
    )
    by_id_skip = {r["target_id"]: r for r in report_skip["checks"]}
    assert report_skip["exit_code"] == 0
    for tid in ("nets_bin", "ion_tables", "namelist_keys"):
        assert by_id_skip[tid]["status"] == "SKIP"
    assert by_id_skip["autodiff_order2"]["status"] == "PASS"

    json_out = tmp_path / "no_mesa.json"
    exit_code = mod.main(
        ["--repo-root", str(env["repo"]), "--json-out", str(json_out)]
    )
    assert exit_code == 0
    report_no_mesa = json.loads(json_out.read_text(encoding="utf-8"))
    assert report_no_mesa["strict"] is False
    by_id_none = {r["target_id"]: r for r in report_no_mesa["checks"]}
    for tid in (
        "autodiff_order2",
        "turb_tdc",
        "nets_bin",
        "ion_tables",
        "hdf5_min_digests",
        "rates_state_fixture",
        "extras_routines",
        "internal_writes",
        "autodiff_minmax_order",
    ):
        assert by_id_none[tid]["status"] == "SKIP"

    strict_code = mod.main(["--repo-root", str(env["repo"]), "--strict"])
    assert strict_code == 1


def test_targets_filter_and_invalid_target(tmp_path: pathlib.Path) -> None:
    """``--targets`` selects subsets cleanly and rejects unknown targets."""
    mod = _load_verifier()
    env = _create_synthetic_repo(tmp_path)

    report = mod.run_verification(_full_cfg(mod, env), targets=["glibc"])
    assert [r["target_id"] for r in report["checks"]] == ["glibc_provenance"]
    assert report["checks"][0]["status"] == "provenance"
    assert report["overall_status"] == "provenance"
    assert report["exit_code"] == 0

    bad_code = mod.main(
        ["--repo-root", str(env["repo"]), "--targets", "not_a_real_target"]
    )
    assert bad_code == 2


def test_glibc_provenance_host_match_and_strict(
    tmp_path: pathlib.Path,
) -> None:
    """Verify host ldd provenance, WARN, and ``--strict-glibc`` DRIFT."""
    mod = _load_verifier()
    env = _create_synthetic_repo(tmp_path)

    assert (
        mod.verify_glibc_provenance(_full_cfg(mod, env)).status == "provenance"
    )
    assert (
        mod.verify_glibc_provenance(
            _full_cfg(mod, env, host_ldd_output="ldd (GNU libc) 2.40")
        ).status
        == "WARN"
    )
    assert (
        mod.verify_glibc_provenance(
            _full_cfg(mod, env, host_ldd_output="")
        ).status
        == "WARN"
    )
    assert (
        mod.verify_glibc_provenance(
            _full_cfg(
                mod,
                env,
                host_ldd_output="ldd (GNU libc) 2.40",
                strict_glibc=True,
            )
        ).status
        == "DRIFT"
    )


def test_glibc_provenance_sdk_and_macro_drift(tmp_path: pathlib.Path) -> None:
    """Verify SDK glibc, MESA SDK version, and C macro mismatch DRIFT."""
    mod = _load_verifier()
    env = _create_synthetic_repo(tmp_path)

    assert (
        mod.verify_glibc_provenance(
            _full_cfg(mod, env, sdk_glibc="2.38")
        ).status
        == "DRIFT"
    )
    sdk_bad = tmp_path / "sdk_bad"
    bad_bin = _write(
        sdk_bad / "bin/mesasdk_version", "#!/bin/sh\necho x86_64-linux-99.1\n"
    )
    bad_bin.chmod(bad_bin.stat().st_mode | stat.S_IXUSR)
    assert (
        mod.verify_glibc_provenance(
            _full_cfg(mod, env, mesasdk_root=sdk_bad)
        ).status
        == "DRIFT"
    )
    c_path = (
        env["repo"]
        / "crates/spyres-math/tests/data/glibc_2_39/gen_glibc_log_vectors.c"
    )
    c_path.write_text("#define SEED 0x9999\n", encoding="utf-8")
    assert mod.verify_glibc_provenance(_full_cfg(mod, env)).status == "DRIFT"


def test_glibc_benchmarks_dir_discovery_and_sources_hash_drift(
    tmp_path: pathlib.Path,
) -> None:
    """Verify ``benchmarks/fortran_mesa/glibc_*`` discovery and hash drift."""
    mod = _load_verifier()
    env = _create_synthetic_repo(tmp_path)
    gdir = env["repo"] / "crates/spyres-math/tests/data/glibc_2_39"
    bench_gdir = env["repo"] / "benchmarks/fortran_mesa/glibc_2_39"
    gdir.rename(bench_gdir)

    assert (
        mod.verify_glibc_provenance(_full_cfg(mod, env)).status == "provenance"
    )

    (bench_gdir / "SOURCES.tsv").write_text(
        f"sysdeps/ieee754/dbl-64/e_log_data.c\t1\t{'0' * 64}\n",
        encoding="utf-8",
    )
    res = mod.verify_glibc_provenance(_full_cfg(mod, env))
    assert res.status == "DRIFT"


def test_live_repo_skip_mesa_tables(tmp_path: pathlib.Path) -> None:
    """Live ``--skip-mesa-tables`` and targeted strict checks match repo."""
    mod = _load_verifier()
    json_out = tmp_path / "live.json"
    mod.main(
        [
            "--repo-root",
            str(_REPO_ROOT),
            "--skip-mesa-tables",
            "--allow-skips",
            "--json-out",
            str(json_out),
        ]
    )
    report = json.loads(json_out.read_text(encoding="utf-8"))
    by_id = {r["target_id"]: r for r in report["checks"]}
    assert _EXPECTED_RUST_FILES.issubset(
        set(report["discovered_generated_rust"])
    )
    assert "benchmarks/history_harness/mesa_terminations.toml" in set(
        report["discovered_generated_non_rust"]
    )
    assert by_id["fortran_write_cases"]["status"] == "PASS"
    for fname in _CRLIBM_TABLE_FILES:
        tid = f"crlibm_table_{fname.removesuffix('.rs')}"
        assert by_id[tid]["status"] == "PASS"
    assert by_id["binary128_vectors"]["status"] == "PASS"
    assert by_id["mesa_terminations"]["status"] == "PASS"
    assert by_id["binary_assets"]["status"] == "PASS"
    assert by_id["replay_state"]["status"] in {"DRIFT", "SKIP"}
    assert by_id["glibc_provenance"]["status"] in {"provenance", "WARN"}
    for tid in ("nets_bin", "ion_tables", "namelist_keys"):
        assert by_id[tid]["status"] == "SKIP"
    assert by_id["internal_writes"]["status"] == "SKIP"
    assert report["summary"]["ERROR"] == 0
    assert not any(tid.startswith("unregistered:") for tid in by_id)

    clean_out = tmp_path / "live_clean.json"
    clean_code = mod.main(
        [
            "--repo-root",
            str(_REPO_ROOT),
            "--strict",
            "--targets",
            "crlibm_tables",
            "fortran_write_cases",
            "binary128_vectors",
            "mesa_terminations",
            "binary_assets",
            "--json-out",
            str(clean_out),
        ]
    )
    assert clean_code == 0


def test_strict_mode_cli_and_requested_target_skip_failure(
    tmp_path: pathlib.Path,
) -> None:
    """Strict mode flags, opt-out flags, and explicit ``--target`` skips."""
    mod = _load_verifier()
    env = _create_synthetic_repo(tmp_path)

    assert (
        mod.main(
            [
                "--repo-root",
                str(env["repo"]),
                "--mesa-dir",
                str(env["mesa"]),
                "--skip-mesa-tables",
            ]
        )
        == 1
    )
    assert (
        mod.main(
            [
                "--repo-root",
                str(env["repo"]),
                "--mesa-dir",
                str(env["mesa"]),
                "--skip-mesa-tables",
                "--allow-skips",
            ]
        )
        == 0
    )
    assert (
        mod.main(
            [
                "--repo-root",
                str(env["repo"]),
                "--mesa-dir",
                str(env["mesa"]),
                "--skip-mesa-tables",
                "--non-strict",
            ]
        )
        == 0
    )
    assert (
        mod.main(
            [
                "--repo-root",
                str(env["repo"]),
                "--allow-skips",
                "--target",
                "autodiff_order2",
            ]
        )
        == 1
    )
    assert (
        mod.main(
            [
                "--repo-root",
                str(env["repo"]),
                "--allow-skips",
                "--targets",
                "nets_bin",
            ]
        )
        == 1
    )
    warn_report = mod.run_verification(
        _full_cfg(mod, env, host_ldd_output=""), targets=["glibc"]
    )
    assert warn_report["checks"][0]["status"] == "WARN"
    assert warn_report["exit_code"] == 1


def test_missing_target_and_generator_never_dropped(
    tmp_path: pathlib.Path,
) -> None:
    """Deleting both target and generator records DRIFT, never silent drop."""
    mod = _load_verifier()
    env = _create_synthetic_repo(tmp_path)
    repo = env["repo"]

    for rel in (
        "crates/spyres-autodiff/src/order2_gen.rs",
        "scripts/autodiff/translate_mesa_dual.py",
        "crates/spyres-net/data/nets.bin",
        "scripts/data/build_physics_bundles.py",
        "crates/spyres-math/tests/data/binary128_vectors.tsv",
        "crates/spyres-math/tests/data/gen_binary128_vectors.py",
        "benchmarks/history_harness/mesa_terminations.toml",
        "scripts/audit/mesa_terminations.py",
    ):
        (repo / rel).unlink()

    report_no_mesa = mod.run_verification(
        mod.VerifyConfig(repo_root=repo, strict=False)
    )
    by_id = {r["target_id"]: r for r in report_no_mesa["checks"]}
    assert report_no_mesa["exit_code"] == 1
    for tid in (
        "autodiff_order2",
        "nets_bin",
        "binary128_vectors",
        "mesa_terminations",
    ):
        assert by_id[tid]["status"] == "DRIFT"
        assert by_id[tid]["details"]["missing_targets"]
        assert by_id[tid]["details"]["missing_generators"]


def test_replay_state_star_model_leaf_drift_without_state_spec(
    tmp_path: pathlib.Path,
) -> None:
    """``replay_state`` emits DRIFT when ``StarModel`` leaves differ."""
    mod = _load_verifier()
    env = _create_synthetic_repo(tmp_path)
    repo = env["repo"]
    _write(repo / "crates/spyres-star/src/lib.rs", "pub struct StarModel {}\n")
    _write(
        repo / "benchmarks/fortran_mesa/replay/state_rust_map.py",
        (
            "def _body(val):\n"
            "    return (\n"
            "        '// @generated\\n'\n"
            "        'pub fn poison_all(m: &mut i32) { let _ = m; }\\n'\n"
            "        'pub fn visit_reals(m: &i32, mut f: impl FnMut(&i32)) "
            "{ f(m); }\\n'\n"
            "        'pub fn visit_reals_mut(m: &mut i32, "
            "mut f: impl FnMut(&mut i32)) { f(m); }\\n'\n"
            "    )\n"
            "def build(spec, repo):\n"
            "    return _body(spec), {}\n"
        ),
    )
    _write(
        repo / "crates/spyres-replay-state/src/generated.rs",
        _fmt_rust(
            "// @generated\n"
            "pub fn poison_all(m: &mut i32) { let _ = m; }\n"
            "pub fn visit_reals(m: &i32, mut f: impl FnMut(&i32)) {}\n"
            "pub fn visit_reals_mut(m: &mut i32, "
            "mut f: impl FnMut(&mut i32)) {}\n",
            repo,
        ),
    )
    report = mod.run_verification(
        mod.VerifyConfig(repo_root=repo, state_spec=None, strict=False),
        targets=["replay_state"],
    )
    res = report["checks"][0]
    assert report["exit_code"] == 1
    assert res["status"] == "DRIFT"
    assert "visit_reals" in res["details"]["differing_star_model_functions"]


def test_non_rust_discovery_and_unregistered_drift(
    tmp_path: pathlib.Path,
) -> None:
    """Discover non-Rust generated artifacts and flag unregistered ones."""
    mod = _load_verifier()
    discovered = set(mod.discover_generated_non_rust_files(_REPO_ROOT))
    assert "crates/spyres-net/data/nets.bin" in discovered
    assert "benchmarks/history_harness/mesa_terminations.toml" in discovered
    assert "docs/benchmarks/known-gaps.md" in discovered
    assert not any(path.endswith("README.md") for path in discovered)

    env = _create_synthetic_repo(tmp_path)
    repo = env["repo"]
    _write(repo / "crates/spyres-net/data/untracked.bin", b"EXTRA")
    _write(
        repo / "benchmarks/history_harness/untracked_audit.toml",
        "# @generated\nx = 1\n",
    )
    _write(repo / "docs/README.md", "# @generated ignored readme\n")

    report = mod.run_verification(_full_cfg(mod, env))
    by_id = {r["target_id"]: r for r in report["checks"]}
    assert report["exit_code"] == 1
    assert (
        by_id["unregistered:crates/spyres-net/data/untracked.bin"]["status"]
        == "DRIFT"
    )
    assert (
        by_id["unregistered:benchmarks/history_harness/untracked_audit.toml"][
            "status"
        ]
        == "DRIFT"
    )
    assert "unregistered:docs/README.md" not in by_id


def test_extras_routines_missing_rust_module_skips_cleanly(
    tmp_path: pathlib.Path,
) -> None:
    """Missing ``spyres._rust`` classifies ``extras_routines`` as SKIP."""
    mod = _load_verifier()
    env = _create_synthetic_repo(tmp_path)
    _write(
        env["repo"] / "scripts/audit/render_extras_routines.py",
        (
            "import sys\n"
            'sys.stderr.write("ModuleNotFoundError: '
            "No module named 'spyres._rust'\\n\")\n"
            "sys.exit(1)\n"
        ),
    )
    report_non_strict = mod.run_verification(_full_cfg(mod, env, strict=False))
    by_id = {r["target_id"]: r for r in report_non_strict["checks"]}
    assert by_id["extras_routines"]["status"] == "SKIP"
    assert report_non_strict["exit_code"] == 0

    report_strict = mod.run_verification(_full_cfg(mod, env, strict=True))
    assert report_strict["exit_code"] == 1


def test_generator_error_records_error_without_aborting(
    tmp_path: pathlib.Path,
) -> None:
    """Failing generator subprocess records ERROR and finishes all checks."""
    mod = _load_verifier()
    env = _create_synthetic_repo(tmp_path)
    _write(
        env["repo"] / "crates/spyres-math/tests/data/gen_binary128_vectors.py",
        "import sys\nsys.stderr.write('boom\\n')\nsys.exit(3)\n",
    )
    json_out = tmp_path / "error_report.json"
    exit_code = mod.main(
        [
            "--repo-root",
            str(env["repo"]),
            "--mesa-dir",
            str(env["mesa"]),
            "--state-spec",
            str(env["state_spec"]),
            "--gcc-dir",
            str(env["gcc"]),
            "--glibc-dir",
            str(env["glibc"]),
            "--mesasdk-root",
            str(env["sdk"]),
            "--sdk-glibc",
            "2.39",
            "--json-out",
            str(json_out),
        ]
    )
    assert exit_code == 1
    report = json.loads(json_out.read_text(encoding="utf-8"))
    by_id = {r["target_id"]: r for r in report["checks"]}
    assert report["overall_status"] == "ERROR"
    assert by_id["binary128_vectors"]["status"] == "ERROR"
    assert "boom" in by_id["binary128_vectors"]["details"]["stderr"]
    assert by_id["fortran_write_cases"]["status"] == "PASS"


def test_exclude_flag_and_aliases(tmp_path: pathlib.Path) -> None:
    """``--exclude`` filters aliases cleanly and populates report metadata."""
    mod = _load_verifier()
    env = _create_synthetic_repo(tmp_path)
    json_out = tmp_path / "exclude_report.json"

    exit_code = mod.main(
        [
            "--repo-root",
            str(env["repo"]),
            "--mesa-dir",
            str(env["mesa"]),
            "--state-spec",
            str(env["state_spec"]),
            "--gcc-dir",
            str(env["gcc"]),
            "--glibc-dir",
            str(env["glibc"]),
            "--sdk-glibc",
            "2.39",
            "--strict",
            "--exclude",
            "autodiff",
            "glibc",
            "--exclude",
            "tables,hdf5_min_digests",
            "--json-out",
            str(json_out),
        ]
    )
    assert exit_code == 0
    report = json.loads(json_out.read_text(encoding="utf-8"))
    by_id = {r["target_id"]: r for r in report["checks"]}
    excluded = set(report["excluded_targets"])
    assert {
        "autodiff_order2",
        "autodiff_order3",
        "autodiff_overloads",
        "turb_tdc",
        "glibc_provenance",
        "nets_bin",
        "ion_tables",
        "namelist_keys",
        "hdf5_min_digests",
    }.issubset(excluded)
    assert not (excluded & set(by_id))
    assert by_id["fortran_write_cases"]["status"] == "PASS"
    assert by_id["binary128_vectors"]["status"] == "PASS"


def test_unknown_exclude_and_exclude_all_fail_closed(
    tmp_path: pathlib.Path,
) -> None:
    """Unknown ``--exclude`` tokens exit 2 and ``--exclude all`` fails."""
    mod = _load_verifier()
    env = _create_synthetic_repo(tmp_path)

    assert (
        mod.main(
            [
                "--repo-root",
                str(env["repo"]),
                "--exclude",
                "nonexistent_target",
            ]
        )
        == 2
    )
    assert (
        mod.main(
            [
                "--repo-root",
                str(env["repo"]),
                "--strict",
                "--exclude",
                "all",
            ]
        )
        == 1
    )


def test_exclude_keeps_unregistered_discovery(
    tmp_path: pathlib.Path,
) -> None:
    """``--exclude`` still flags unregistered generated files as DRIFT."""
    mod = _load_verifier()
    env = _create_synthetic_repo(tmp_path)
    repo = env["repo"]
    _write(repo / "crates/spyres-math/src/extra_gen.rs", "// @generated\n")
    _write(
        repo / "benchmarks/history_harness/untracked_excl.toml",
        "# @generated\nx = 1\n",
    )

    report = mod.run_verification(
        _full_cfg(mod, env, sdk_glibc="2.39"),
        exclude=["rust", "non_rust"],
    )
    by_id = {r["target_id"]: r for r in report["checks"]}
    assert report["exit_code"] == 1
    assert (
        by_id["unregistered:crates/spyres-math/src/extra_gen.rs"]["status"]
        == "DRIFT"
    )
    assert (
        by_id["unregistered:benchmarks/history_harness/untracked_excl.toml"][
            "status"
        ]
        == "DRIFT"
    )


def test_live_repo_ci_exclude_invocation(tmp_path: pathlib.Path) -> None:
    """Live CI ``--exclude`` command checks all hermetic targets + crlibm."""
    mod = _load_verifier()
    json_out = tmp_path / "live_ci_exclude.json"

    exit_code = mod.main(
        [
            "--repo-root",
            str(_REPO_ROOT),
            "--strict",
            "--sdk-glibc",
            "2.39",
            "--exclude",
            "autodiff",
            "mesa-tables",
            "hdf5_min_digests",
            "rates_state_fixture",
            "extras_routines",
            "internal_writes",
            "autodiff_minmax_order",
            "--exclude",
            "gyre_quadmath",
            "--exclude",
            "glibc_exp_pow_data",
            "glibc_log_data",
            "glibc_trig_data",
            "--exclude",
            "replay_state",
            "--json-out",
            str(json_out),
        ]
    )
    assert exit_code == 0
    report = json.loads(json_out.read_text(encoding="utf-8"))
    by_id = {r["target_id"]: r for r in report["checks"]}
    assert report["summary"]["PASS"] == 19
    assert report["summary"]["provenance"] == 1
    assert report["summary"]["WARN"] == 0
    assert report["summary"]["SKIP"] == 0
    assert report["summary"]["DRIFT"] == 0
    assert report["summary"]["ERROR"] == 0
    for tid in mod._CRLIBM_TARGET_IDS:
        assert by_id[tid]["status"] == "PASS"
