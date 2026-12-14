"""Capture IEEE-754 hex patterns and FP compiler flags for MESA module tests.

Uses the external ``LD_PRELOAD`` library ``libgfortran_hex_tap.so`` (built from
``scripts/mesa_reference/gfortran_hex_tap.c``) to intercept ``libgfortran``
floating-point write transfers in memory prior to decimal formatting across MESA
module ``test/`` suites (plus recording ``sample``, which has no ``test/``
directory), without modifying any file inside ``$MESA_DIR``. Also extracts
DWARF ``DW_AT_producer`` strings and Makefile flags to document every compiler
and linker setting affecting floating-point evaluation.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import struct
import subprocess
import sys
import time
from collections.abc import Sequence
from typing import Any

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import _release_config  # noqa: E402

DEFAULT_CONFIG = _release_config.load_config()
ROOT_DIR = _release_config.default_ground_truth_root(DEFAULT_CONFIG)
MESA_DIR = _release_config.default_mesa_dir(DEFAULT_CONFIG)
MESASDK_ROOT = _release_config.default_mesasdk_root(DEFAULT_CONFIG)
ENV_SCRIPT = SCRIPT_DIR / "env_mesa.sh"
HEX_TAP_SRC = SCRIPT_DIR / "gfortran_hex_tap.c"
HEX_TAP_SO = ROOT_DIR / "build/libgfortran_hex_tap.so"
OUT_ROOT = ROOT_DIR / "module_tests"

MODULES_IN_INSTALL_ORDER = [
    "const",
    "utils",
    "math",
    "mtx",
    "auto_diff",
    "forum",
    "num",
    "interp_1d",
    "interp_2d",
    "chem",
    "colors",
    "eos",
    "kap",
    "rates",
    "neu",
    "net",
    "ionization",
    "atm",
    "turb",
    "sample",
    "star_data",
    "gyre",
    "adipls",
    "star",
    "binary",
    "astero",
]


def run_with_mesa_env(
    cmd: str,
    cwd: pathlib.Path,
    extra_env: dict[str, str] | None = None,
    *,
    mesa_dir: pathlib.Path | None = None,
    mesasdk_root: pathlib.Path | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a bash snippet after sourcing ``env_mesa.sh``.

    Args:
        cmd: Shell command string to execute.
        cwd: Working directory for command execution.
        extra_env: Optional additional environment overrides.
        mesa_dir: Optional explicit ``MESA_DIR`` override.
        mesasdk_root: Optional explicit ``MESASDK_ROOT`` override.

    Returns:
        Completed subprocess status and captured stdio.
    """
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    if mesa_dir is not None:
        env["MESA_DIR"] = str(mesa_dir)
    if mesasdk_root is not None:
        env["MESASDK_ROOT"] = str(mesasdk_root)
    if extra_env:
        env.update(extra_env)
    full_cmd = f"set -eu; source {ENV_SCRIPT}; {cmd}"
    return subprocess.run(
        ["bash", "-c", full_cmd],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
    )


def extract_dwarf_producers(binary_paths: list[pathlib.Path]) -> list[str]:
    """Extract unique DWARF ``DW_AT_producer`` strings from binaries."""
    producers: set[str] = set()
    for bp in binary_paths:
        if not bp.exists():
            continue
        p = subprocess.run(
            ["readelf", "--debug-dump=info", str(bp)],
            capture_output=True,
            text=True,
            errors="replace",
        )
        for ln in p.stdout.splitlines():
            if "DW_AT_producer" in ln:
                val = ln.split(":", 2)[-1].strip()
                producers.add(val)
    return sorted(producers)


def extract_fp_compiler_flags(
    *,
    mesa_dir: pathlib.Path | None = None,
    mesasdk_root: pathlib.Path | None = None,
    root_dir: pathlib.Path | None = None,
    sdk_version: str | None = None,
    compiler: str | None = None,
) -> dict[str, Any]:
    """Collect global and per-module floating-point compiler and math settings.

    Args:
        mesa_dir: Unpacked built MESA directory (defaults to ``MESA_DIR``).
        mesasdk_root: MESA SDK directory (defaults to ``MESASDK_ROOT``).
        root_dir: Ground-truth root directory (defaults to ``ROOT_DIR``).
        sdk_version: MESA SDK identifier (defaults to canonical config).
        compiler: Compiler description (defaults to canonical config).

    Returns:
        Structured dictionary of compiler, optimizer, and per-module DWARF
        floating-point settings.
    """
    eff_mesa = mesa_dir if mesa_dir is not None else MESA_DIR
    eff_sdk = mesasdk_root if mesasdk_root is not None else MESASDK_ROOT
    eff_root = root_dir if root_dir is not None else ROOT_DIR
    eff_sdk_ver = sdk_version or DEFAULT_CONFIG.sdk_short_version
    eff_compiler = compiler or DEFAULT_CONFIG.upstream.compiler
    if eff_compiler.startswith("gfortran "):
        compiler_exec_label = (
            f"GNU Fortran GCC {eff_compiler.removeprefix('gfortran ')}"
        )
    else:
        compiler_exec_label = eff_compiler
    p_ver = run_with_mesa_env(
        "gfortran.exec -v 2>&1 && echo '---OPT---' && "
        "gfortran.exec -Q --help=optimizers -O2 -ftree-vectorize "
        "-fprotect-parens -fno-sign-zero -march=x86-64 -mtune=generic",
        eff_root,
        mesa_dir=eff_mesa,
        mesasdk_root=eff_sdk,
    )
    ver_part, _, opt_part = p_ver.stdout.partition("---OPT---")

    fp_optimizer_states: dict[str, str] = {}
    for ln in opt_part.splitlines():
        s = ln.strip()
        if any(
            k in s
            for k in (
                "fp-contract",
                "fast-math",
                "unsafe-math",
                "associative-math",
                "reciprocal-math",
                "finite-math",
                "signaling-nans",
                "signed-zeros",
                "trapping-math",
                "rounding-math",
                "protect-parens",
                "tree-vectorize",
                "cx-fortran-rules",
                "cx-limited-range",
            )
        ):
            parts = s.split()
            if len(parts) >= 2:
                fp_optimizer_states[parts[0]] = parts[-1]

    # Inspect ISA target flags (-mfma, -msse2, -mavx, -mfpmath)
    p_target = run_with_mesa_env(
        "gfortran.exec -Q --help=target -O2 -march=x86-64 -mtune=generic",
        eff_root,
        mesa_dir=eff_mesa,
        mesasdk_root=eff_sdk,
    )
    isa_states: dict[str, str] = {}
    for ln in p_target.stdout.splitlines():
        s = ln.strip()
        if any(
            s.startswith(prefix)
            for prefix in (
                "-march=",
                "-mtune=",
                "-mfpmath=",
                "-msse",
                "-mavx",
                "-mfma",
                "-m80387",
            )
        ):
            parts = s.split()
            if len(parts) >= 2:
                isa_states[parts[0]] = " ".join(parts[1:])

    per_module: dict[str, Any] = {}
    for mod in MODULES_IN_INSTALL_ORDER:
        lib_candidates = list((eff_mesa / "lib").glob(f"lib{mod}*.a"))
        if mod == "gyre":
            lib_candidates.extend((eff_mesa / "lib").glob("libgyre*.a"))
        test_exe = (
            eff_mesa / mod / "test" / ("star" if mod == "star" else "tester")
        )
        if mod == "forum":
            test_exe = eff_mesa / "forum/forum/bin/test_order"
        producers = extract_dwarf_producers([*lib_candidates, test_exe])

        makefile_notes: list[str] = []
        for mf in (
            eff_mesa / mod / "make/makefile",
            eff_mesa / mod / "Makefile",
            eff_mesa / "adipls/adipack.c/adipls/Makefile",
            eff_mesa / "gyre/gyre/src/build/Make.inc",
        ):
            if mf.exists() and (
                mod in str(mf.relative_to(eff_mesa)).split("/")[0]
            ):
                txt = mf.read_text(encoding="utf-8", errors="replace")
                for ln in txt.splitlines():
                    if any(
                        tok in ln
                        for tok in (
                            "COMPILE",
                            "FFLAGS",
                            "FCFLAGS",
                            "-O",
                            "ffp",
                            "fma",
                            "crmath",
                        )
                    ) and not ln.strip().startswith("#"):
                        makefile_notes.append(
                            f"{mf.relative_to(eff_mesa)}: {ln.strip()}"
                        )

        per_module[mod] = {
            "dwarf_producers": producers,
            "makefile_compile_lines": makefile_notes[:15],
        }

    return {
        "compiler_executable": (
            f"gfortran (MESA SDK {eff_sdk_ver} wrapper -> gfortran.exec, "
            f"{compiler_exec_label})"
        ),
        "compiler_verbose_config": ver_part.strip(),
        "architecture_and_fma_policy": {
            "arch": "x86_64",
            "effective_march": "-march=x86-64 -mtune=generic",
            "hardware_fp_unit": (
                "-mfpmath=sse (64-bit SSE2 IEEE-754 registers, no x87 80-bit "
                "excess precision)"
            ),
            "fma_instructions_enabled": False,
            "note": (
                "Although GCC defaults to -ffp-contract=fast when not "
                "overridden on x86_64, -march=x86-64 disables FMA3/FMA4/AVX2 "
                "instruction generation (-mfma [disabled]), so fused "
                "multiply-add contraction is not emitted in generated code."
            ),
            "isa_target_flags": isa_states,
        },
        "global_mesa_fortran_fp_flags": {
            "optimization": (
                "-O2 -ftree-vectorize (COMPILE_TO_TEST / COMPILE_TO_DEPLOY) "
                "or -O (COMPILE_NO_OPT for namelist I/O)"
            ),
            "parentheses_protection": (
                "-fprotect-parens (prevents algebraic reassociation across "
                "parentheses)"
            ),
            "signed_zero": (
                "-fno-sign-zero (treats -0.0 as unsigned in SIGN and "
                "formatted output)"
            ),
            "range_and_nan_init": (
                "-fno-range-check -finit-real=snan (SKIP_NAN_TRAPS=YES, "
                "no -ffpe-trap by default)"
            ),
            "standard": (
                "-std=f2008 (filtered out on legacy F77/extension files)"
            ),
            "openmp": "-fopenmp",
            "math_slot": (
                "MESASDK_MATH_SLOT=crmath (links libcrmath.so + libcrlibm.so.0 "
                "for correctly rounded 0.5-ULP transcendentals, plus "
                "math-slots/crmath BLAS/LAPACK)"
            ),
            "effective_gcc_fp_optimizer_flags": fp_optimizer_states,
        },
        "per_module": per_module,
    }


def write_history_exact_hex(
    hist_path: pathlib.Path, out_tsv: pathlib.Path
) -> int:
    """Convert float64 cells of ``star/test/LOGS/history.data`` to hex."""
    lines = hist_path.read_text(encoding="utf-8").splitlines()
    if len(lines) < 7:
        return 0
    col_names = lines[5].split()
    count = 0
    with out_tsv.open("w", encoding="utf-8") as fh:
        fh.write(
            "row_idx\tcol_idx\tcolumn\tdecimal_str\thex_float\traw_bits_hex\n"
        )
        for r_idx, ln in enumerate(lines[6:], 1):
            toks = ln.split()
            if not toks:
                continue
            for c_idx, (cname, tok) in enumerate(
                zip(col_names, toks, strict=False), 1
            ):
                val = float(tok.replace("D", "E").replace("d", "e"))
                bits = struct.unpack(">Q", struct.pack(">d", val))[0]
                fh.write(
                    f"{r_idx}\t{c_idx}\t{cname}\t{tok}\t"
                    f"{val.hex()}\t0x{bits:016x}\n"
                )
                count += 1
    return count


def run_module_test(
    mod: str,
    *,
    mesa_dir: pathlib.Path | None = None,
    mesasdk_root: pathlib.Path | None = None,
    root_dir: pathlib.Path | None = None,
    out_root: pathlib.Path | None = None,
    hex_tap_so: pathlib.Path | None = None,
    mesa_release: str | None = None,
) -> dict[str, Any]:
    """Run ``<mod>/test`` in a temporary directory with hex tap preload.

    Args:
        mod: MESA module directory name.
        mesa_dir: Built MESA tree root (defaults to ``MESA_DIR``).
        mesasdk_root: MESA SDK root (defaults to ``MESASDK_ROOT``).
        root_dir: Ground-truth staging root (defaults to ``ROOT_DIR``).
        out_root: Module hex output directory (defaults to ``OUT_ROOT``).
        hex_tap_so: Path to compiled ``libgfortran_hex_tap.so``.
        mesa_release: MESA release string for reporting.

    Returns:
        Summary dictionary for the module's test and captured values.
    """
    eff_mesa = mesa_dir if mesa_dir is not None else MESA_DIR
    eff_sdk = mesasdk_root if mesasdk_root is not None else MESASDK_ROOT
    eff_root = root_dir if root_dir is not None else ROOT_DIR
    eff_out = out_root if out_root is not None else OUT_ROOT
    eff_so = hex_tap_so if hex_tap_so is not None else HEX_TAP_SO
    eff_rel = mesa_release or DEFAULT_CONFIG.mesa_release

    mod_out = eff_out / mod
    mod_out.mkdir(parents=True, exist_ok=True)

    src_test_dir = eff_mesa / mod / "test"
    if not src_test_dir.is_dir():
        return {
            "module": mod,
            "has_test_dir": False,
            "check_passed": True,
            "note": (
                f"Package has no test/ directory in upstream MESA {eff_rel} "
                "(library client example only)."
            ),
            "exact_values_captured": 0,
        }

    tmp_test_dir = eff_mesa / mod / "_hex_test_tmp"
    if tmp_test_dir.exists():
        shutil.rmtree(tmp_test_dir)
    shutil.copytree(src_test_dir, tmp_test_dir, symlinks=True)

    exact_tsv = mod_out / "exact_tested_values.tsv"
    if exact_tsv.exists():
        exact_tsv.unlink()
    stdout_save = mod_out / "test_output_actual.txt"

    t0 = time.monotonic()
    try:
        if mod == "adipls":
            cmd = (
                'DIR=$(pwd); aprgdir="$DIR/../adipack.c"; export aprgdir; '
                'export PATH="$aprgdir/bin:$PATH"; '
                "fgong-amdl.d Gemma.fgong amdl.mesa > .list && "
                "scan-amdl.d amdl.mesa >> .list && "
                "adipls.c.d adipls.c.in >> .list && "
                f'HEX_TAP_UNIT=10 HEX_TAP_OUT="{exact_tsv}" '
                f'LD_PRELOAD="{eff_so}" '
                "set-obs.d 16 mesa >> .list && "
                "mv obs.mesa obs.txt && "
                "ndiff -quiet -relerr 1e-9 obs.txt obs.test.txt"
            )
            res = run_with_mesa_env(
                cmd, tmp_test_dir, mesa_dir=eff_mesa, mesasdk_root=eff_sdk
            )
            if (tmp_test_dir / "obs.txt").exists():
                shutil.copyfile(tmp_test_dir / "obs.txt", stdout_save)
            check_ok = res.returncode == 0
            err_msg = res.stderr.strip()
        elif mod == "star":
            cmd = (
                "rm -f restart_photo && "
                f'HEX_TAP_UNIT=6 HEX_TAP_OUT="{exact_tsv}" '
                f'LD_PRELOAD="{eff_so}" ./star > log && '
                "grep 'stop because star_age >= max_age' log > tmp.txt && "
                "diff tmp.txt test_output"
            )
            res = run_with_mesa_env(
                cmd, tmp_test_dir, mesa_dir=eff_mesa, mesasdk_root=eff_sdk
            )
            if (tmp_test_dir / "log").exists():
                shutil.copyfile(tmp_test_dir / "log", stdout_save)
            hist_p = tmp_test_dir / "LOGS/history.data"
            extra_hist_cells = 0
            if hist_p.exists():
                shutil.copyfile(hist_p, mod_out / "history.data")
                extra_hist_cells = write_history_exact_hex(
                    hist_p, mod_out / "history_exact_hex.tsv"
                )
            check_ok = res.returncode == 0
            err_msg = res.stderr.strip()
        elif mod == "gyre":
            cmd = (
                f'HEX_TAP_UNIT=6 HEX_TAP_OUT="{exact_tsv}" '
                f'LD_PRELOAD="{eff_so}" ./rn > tmp.txt 2>&1 && '
                "ndiff -quiet -relerr 1.0e-6 tmp.txt test_output"
            )
            res = run_with_mesa_env(
                cmd, tmp_test_dir, mesa_dir=eff_mesa, mesasdk_root=eff_sdk
            )
            if (tmp_test_dir / "tmp.txt").exists():
                shutil.copyfile(tmp_test_dir / "tmp.txt", stdout_save)
            check_ok = res.returncode == 0
            err_msg = res.stderr.strip()
        elif mod == "math":
            cmd = (
                f'HEX_TAP_UNIT=6 HEX_TAP_OUT="{exact_tsv}" '
                f'LD_PRELOAD="{eff_so}" ./rn > tmp.txt 2>&1 && '
                'backend=$(head -n 1 tmp.txt | tr -d "[:space:]") && '
                'diff -b tmp.txt "test_output.${backend}"'
            )
            res = run_with_mesa_env(
                cmd, tmp_test_dir, mesa_dir=eff_mesa, mesasdk_root=eff_sdk
            )
            if (tmp_test_dir / "tmp.txt").exists():
                shutil.copyfile(tmp_test_dir / "tmp.txt", stdout_save)
            check_ok = res.returncode == 0
            err_msg = res.stderr.strip()
        else:
            cmd = (
                f'HEX_TAP_UNIT=6 HEX_TAP_OUT="{exact_tsv}" '
                f'LD_PRELOAD="{eff_so}" ./rn > tmp.txt 2>&1 && '
                "diff -b tmp.txt test_output"
            )
            res = run_with_mesa_env(
                cmd, tmp_test_dir, mesa_dir=eff_mesa, mesasdk_root=eff_sdk
            )
            if (tmp_test_dir / "tmp.txt").exists():
                shutil.copyfile(tmp_test_dir / "tmp.txt", stdout_save)
            check_ok = res.returncode == 0
            err_msg = res.stderr.strip()
    finally:
        shutil.rmtree(tmp_test_dir, ignore_errors=True)

    wall_s = time.monotonic() - t0
    n_vals = 0
    if exact_tsv.exists():
        with exact_tsv.open(encoding="utf-8") as fh:
            n_vals = max(0, sum(1 for _ in fh) - 1)

    info: dict[str, Any] = {
        "module": mod,
        "has_test_dir": True,
        "check_passed": check_ok,
        "wall_seconds": round(wall_s, 3),
        "exact_values_captured": n_vals,
        "exact_values_file": str(exact_tsv.relative_to(eff_root))
        if exact_tsv.exists()
        else None,
        "test_output_file": str(stdout_save.relative_to(eff_root))
        if stdout_save.exists()
        else None,
    }
    if mod == "star" and (mod_out / "history_exact_hex.tsv").exists():
        info["star_history_hex_file"] = str(
            (mod_out / "history_exact_hex.tsv").relative_to(eff_root)
        )
        info["star_history_hex_cells"] = extra_hist_cells
    if not check_ok:
        info["error"] = err_msg or res.stdout[-500:]
    return info


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for module hex test capture.

    Args:
        argv: Optional argument sequence for programmatic invocation.

    Returns:
        Parsed CLI namespace.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Capture IEEE-754 hex outputs and FP compiler settings across "
            "MESA module test suites."
        ),
    )
    _release_config.add_release_args(parser)
    parser.add_argument(
        "--mesa-dir",
        type=pathlib.Path,
        default=None,
        help="Built MESA root directory (default from env or release config).",
    )
    parser.add_argument(
        "--mesasdk-root",
        type=pathlib.Path,
        default=None,
        help="MESA SDK root directory (default from env or release config).",
    )
    parser.add_argument(
        "--ground-truth-root",
        type=pathlib.Path,
        default=None,
        help="Ground-truth staging root (default from env or release config).",
    )
    parser.add_argument(
        "--out-root",
        type=pathlib.Path,
        default=None,
        help="Output directory (default: <ground-truth-root>/module_tests).",
    )
    parser.add_argument(
        "--modules",
        nargs="+",
        default=None,
        help="Subset of MESA modules to run (default: all install modules).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Build the LD_PRELOAD hex tap library and capture module test outputs.

    Args:
        argv: Optional argument sequence for programmatic invocation.
    """
    args = parse_args(argv)
    cfg = _release_config.config_from_args(args)
    root_dir = (
        args.ground_truth_root
        if args.ground_truth_root is not None
        else _release_config.default_ground_truth_root(cfg)
    )
    mesa_dir = (
        args.mesa_dir
        if args.mesa_dir is not None
        else _release_config.default_mesa_dir(cfg)
    )
    mesasdk_root = (
        args.mesasdk_root
        if args.mesasdk_root is not None
        else _release_config.default_mesasdk_root(cfg)
    )
    out_root = (
        args.out_root
        if args.out_root is not None
        else root_dir / "module_tests"
    )
    hex_tap_so = root_dir / "build/libgfortran_hex_tap.so"
    selected_modules = (
        list(args.modules)
        if args.modules is not None
        else list(MODULES_IN_INSTALL_ORDER)
    )
    unknown = [m for m in selected_modules if m not in MODULES_IN_INSTALL_ORDER]
    if unknown:
        raise ValueError(f"Unknown MESA module(s): {', '.join(unknown)}")

    out_root.mkdir(parents=True, exist_ok=True)
    hex_tap_so.parent.mkdir(parents=True, exist_ok=True)

    # Compile libgfortran_hex_tap.so
    comp = run_with_mesa_env(
        (
            f'gcc -O2 -fPIC -shared "{HEX_TAP_SRC}" '
            f'-o "{hex_tap_so}" -ldl -lquadmath -lpthread'
        ),
        root_dir,
        mesa_dir=mesa_dir,
        mesasdk_root=mesasdk_root,
    )
    if comp.returncode != 0:
        raise RuntimeError(
            f"Failed to compile libgfortran_hex_tap.so: {comp.stderr}"
        )

    fp_flags = extract_fp_compiler_flags(
        mesa_dir=mesa_dir,
        mesasdk_root=mesasdk_root,
        root_dir=root_dir,
        sdk_version=cfg.sdk_short_version,
        compiler=cfg.upstream.compiler,
    )
    (out_root / "compiler_fp_flags.json").write_text(
        json.dumps(fp_flags, indent=2) + "\n", encoding="utf-8"
    )

    # Write concise human-readable Markdown summary of FP compiler flags
    md_compiler = (
        f"GNU Fortran (GCC) {cfg.upstream.compiler.removeprefix('gfortran ')}"
        if cfg.upstream.compiler.startswith("gfortran ")
        else cfg.upstream.compiler
    )
    md_lines = [
        (
            f"# MESA {cfg.mesa_release} Floating-Point Compiler "
            "& Math-Library Flags"
        ),
        "",
        (
            f"- **Compiler**: MESA SDK `x86_64-linux-{cfg.sdk_short_version}` "
            f"`gfortran` (`{md_compiler}`)"
        ),
        (
            "- **Target ISA & FP Unit**: `-march=x86-64 -mtune=generic "
            "-mfpmath=sse` (SSE2 64-bit IEEE-754 registers; `-mfma` disabled, "
            "so zero hardware FMA contraction instructions are emitted)"
        ),
        (
            "- **Optimization**: `-O2 -ftree-vectorize` "
            "(`COMPILE_TO_TEST` / `COMPILE_TO_DEPLOY`), "
            "`-O` (`COMPILE_NO_OPT` on namelist I/O)"
        ),
        (
            "- **Parentheses & Reassociation**: `-fprotect-parens` "
            "(`-fno-associative-math`, `-fno-unsafe-math-optimizations`, "
            "`-fno-fast-math`)"
        ),
        (
            "- **Signed Zero & NaN Initialization**: `-fno-sign-zero "
            "-fno-range-check -finit-real=snan` (`SKIP_NAN_TRAPS=YES`)"
        ),
        (
            "- **Math Backend**: `MESASDK_MATH_SLOT=crmath` "
            "(`MATH_BACKEND = 'CRMATH'`, linking `libcrmath.so` + "
            "`libcrlibm.so.0` correctly rounded 0.5-ULP elementary functions "
            "and `math-slots/crmath` BLAS/LAPACK)"
        ),
        "",
        "## Per-Module DWARF `DW_AT_producer` Strings",
        "",
    ]
    for mod, mdata in fp_flags["per_module"].items():
        prods = mdata["dwarf_producers"]
        md_lines.append(f"### `{mod}`")
        if prods:
            for pr in prods:
                md_lines.append(f"- `{pr}`")
        else:
            for ml in mdata["makefile_compile_lines"][:4]:
                md_lines.append(f"- `{ml}`")
        md_lines.append("")
    (out_root / "compiler_fp_flags.md").write_text(
        "\n".join(md_lines) + "\n", encoding="utf-8"
    )

    results: list[dict[str, Any]] = []
    for mod in selected_modules:
        r = run_module_test(
            mod,
            mesa_dir=mesa_dir,
            mesasdk_root=mesasdk_root,
            root_dir=root_dir,
            out_root=out_root,
            hex_tap_so=hex_tap_so,
            mesa_release=cfg.mesa_release,
        )
        results.append(r)
        print(
            f"[module_hex] {mod:12s}: passed={r['check_passed']} "
            f"exact_values={r['exact_values_captured']}",
            flush=True,
        )

    summary = {
        "mesa_release": cfg.mesa_release,
        "sdk_version": cfg.sdk_short_version,
        "total_packages_in_install": len(MODULES_IN_INSTALL_ORDER),
        "packages_with_test_dir": sum(1 for r in results if r["has_test_dir"]),
        "all_checks_passed": all(r["check_passed"] for r in results),
        "total_exact_values_captured": sum(
            r["exact_values_captured"] for r in results
        ),
        "modules": results,
    }
    (out_root / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Completed: {summary['packages_with_test_dir']}/"
        f"{summary['total_packages_in_install']} module tests run, "
        f"all_passed={summary['all_checks_passed']}, "
        f"total_exact_values={summary['total_exact_values_captured']}"
    )


if __name__ == "__main__":
    main()
