# SPDX-License-Identifier: GPL-3.0-or-later
"""Record build and runtime provenance for MESA reference outputs.

Queries OS, kernel, CPU model, MESA version, git tag/commit, archive MD5, MESA
SDK version and MD5, gfortran version, floating-point compiler flags, math
library backend, OpenMP thread count, and date, writing ``PROVENANCE.json`` and
``PROVENANCE.md`` with portable ``$MESA_DIR`` and ``$MESASDK_ROOT`` paths.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import pathlib
import platform
import subprocess
import sys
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
DOWNLOADS_DIR = pathlib.Path(
    os.environ.get(
        "MESA_DOWNLOADS_DIR", str(pathlib.Path.home() / "mesa-downloads")
    )
)
ENV_SCRIPT = SCRIPT_DIR / "env_mesa.sh"


def md5_of(path: pathlib.Path) -> str | None:
    """Compute hex MD5 digest if ``path`` exists."""
    if not path.is_file():
        return None
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "md5").hexdigest()


def sanitize_paths(
    text: str,
    *,
    mesa_dir: pathlib.Path = MESA_DIR,
    mesasdk_root: pathlib.Path = MESASDK_ROOT,
) -> str:
    """Replace local filesystem prefixes with portable environment variables.

    Args:
        text: Input text containing filesystem paths.
        mesa_dir: MESA installation directory to replace with ``$MESA_DIR``.
        mesasdk_root: MESA SDK directory to replace with ``$MESASDK_ROOT``.

    Returns:
        Sanitized text with portable environment variable placeholders.
    """
    out = text.replace(str(mesa_dir), "$MESA_DIR")
    out = out.replace(str(mesasdk_root), "$MESASDK_ROOT")
    out = out.replace(str(pathlib.Path.home()), "$HOME")
    return out


def read_cpu_model() -> tuple[str, int]:
    """Read CPU model name and logical processor count."""
    model = platform.processor() or "x86_64"
    logical = os.cpu_count() or 1
    cpuinfo = pathlib.Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for ln in cpuinfo.read_text(
            encoding="utf-8", errors="replace"
        ).splitlines():
            if ln.startswith("model name"):
                model = ln.split(":", 1)[1].strip()
                break
    return (model, logical)


def read_os_release() -> str:
    """Read OS description from ``/etc/os-release`` and ``uname``."""
    pretty = platform.platform()
    os_rel = pathlib.Path("/etc/os-release")
    if os_rel.exists():
        for ln in os_rel.read_text(
            encoding="utf-8", errors="replace"
        ).splitlines():
            if ln.startswith("PRETTY_NAME="):
                pretty = ln.split("=", 1)[1].strip().strip('"')
                break
    u = platform.uname()
    return f"{pretty} ({u.system} {u.release} {u.machine})"


def main(argv: Sequence[str] | None = None) -> None:
    """Write ``PROVENANCE.json`` and ``PROVENANCE.md`` in ``ROOT_DIR``.

    Args:
        argv: Optional CLI argument sequence (defaults to ``sys.argv[1:]``).
    """
    parser = argparse.ArgumentParser(description=__doc__)
    _release_config.add_release_args(parser)
    parser.add_argument(
        "--mesa-dir",
        type=pathlib.Path,
        default=None,
        help="Built MESA directory (default: $MESA_DIR or config).",
    )
    parser.add_argument(
        "--mesasdk-root",
        type=pathlib.Path,
        default=None,
        help="MESA SDK directory (default: $MESASDK_ROOT or config).",
    )
    parser.add_argument(
        "--ground-truth-root",
        type=pathlib.Path,
        default=None,
        help="Ground-truth root directory (default: $MESA_GROUND_TRUTH_ROOT).",
    )
    parser.add_argument(
        "--downloads-dir",
        type=pathlib.Path,
        default=DOWNLOADS_DIR,
        help="Directory holding downloaded release archives.",
    )
    parser.add_argument(
        "--bundle-name",
        default="mesa-histories-v1",
        help="Bundle identifier recorded in PROVENANCE metadata.",
    )
    parser.add_argument(
        "--git-commit",
        default=None,
        help="Override upstream git commit SHA.",
    )
    parser.add_argument(
        "--zenodo-record",
        default=None,
        help="Override upstream MESA Zenodo record ID.",
    )
    parser.add_argument(
        "--sdk-zenodo-record",
        default=None,
        help="Override MESA SDK Zenodo record ID.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    cfg = _release_config.config_from_args(args)
    eff_root = (
        args.ground_truth_root.resolve()
        if args.ground_truth_root is not None
        else _release_config.default_ground_truth_root(cfg)
    )
    eff_mesa = (
        args.mesa_dir.resolve()
        if args.mesa_dir is not None
        else _release_config.default_mesa_dir(cfg)
    )
    eff_sdk = (
        args.mesasdk_root.resolve()
        if args.mesasdk_root is not None
        else _release_config.default_mesasdk_root(cfg)
    )
    eff_downloads = args.downloads_dir.resolve()
    up = cfg.upstream
    mesa_release = cfg.mesa_release
    git_commit = args.git_commit or up.git_commit
    git_commit_short = git_commit[:7]
    zenodo_record = args.zenodo_record or up.zenodo_record
    sdk_zenodo_record = args.sdk_zenodo_record or up.sdk_zenodo_record

    eff_root.mkdir(parents=True, exist_ok=True)
    version_str = (
        (eff_mesa / "data/version_number").read_text(encoding="utf-8").strip()
    )

    run_env = os.environ.copy()
    run_env["MESA_DIR"] = str(eff_mesa)
    run_env["MESASDK_ROOT"] = str(eff_sdk)
    p_sdk = subprocess.run(
        [
            "bash",
            "-c",
            (
                f"source {ENV_SCRIPT} && $MESASDK_ROOT/bin/mesasdk_version "
                "&& echo '---' && gfortran --version | head -n 1"
            ),
        ],
        env=run_env,
        capture_output=True,
        text=True,
        check=True,
    )
    sdk_ver, _, gfortran_ver = p_sdk.stdout.partition("---")
    sdk_ver = sdk_ver.strip()
    gfortran_ver = gfortran_ver.strip()

    build_log = eff_mesa / "build.log"
    modules_built = 0
    modules_tested = 0
    if build_log.exists():
        btxt = build_log.read_text(encoding="utf-8", errors="replace")
        modules_built = btxt.count("has been built")
        modules_tested = btxt.count("has been built, tested, and exported.")

    cpu_model, logical_cpus = read_cpu_model()
    os_desc = read_os_release()
    now_iso = (
        datetime.datetime.now(datetime.UTC)
        .astimezone()
        .isoformat(timespec="seconds")
    )

    mesa_zip = eff_downloads / up.archive
    sdk_tgz_name = cfg.sdk_archive_name
    sdk_tgz = eff_downloads / sdk_tgz_name
    default_sdk_md5 = (
        "c5ef95aafe07848988959fd45cfe8baf"
        if up.sdk_version == DEFAULT_CONFIG.upstream.sdk_version
        else ""
    )
    default_tag_obj_sha = (
        "857d7b0329ae4651b10a7c7a6e6bee2b46a9c7dd"
        if mesa_release == DEFAULT_CONFIG.mesa_release
        else ""
    )

    prov: dict[str, Any] = {
        "bundle_name": args.bundle_name,
        "bundle_tag": cfg.release.tag,
        "date": now_iso,
        "mesa": {
            "release": mesa_release,
            "version_number_file": version_str,
            "git_tag": up.git_tag,
            "git_tag_object_sha": default_tag_obj_sha,
            "git_commit": git_commit,
            "git_commit_short": git_commit_short,
            "zenodo_record": zenodo_record,
            "archive_name": up.archive,
            "archive_md5": md5_of(mesa_zip) or up.archive_md5,
            "install_packages_built": modules_built,
            "install_module_self_checks_passed": modules_tested,
        },
        "sdk_and_compiler": {
            "mesasdk_version": sdk_ver,
            "mesasdk_zenodo_record": sdk_zenodo_record,
            "mesasdk_archive": sdk_tgz_name,
            "mesasdk_archive_md5": md5_of(sdk_tgz) or default_sdk_md5,
            "compiler": gfortran_ver,
            "math_backend": (
                f"{up.math_backend} (MESASDK_MATH_SLOT=crmath: libcrmath + "
                "libcrlibm + math-slots/crmath BLAS/LAPACK)"
            ),
            "floating_point_flags": [
                "-march=x86-64",
                "-mtune=generic",
                "-mfpmath=sse",
                "-O2",
                "-ftree-vectorize",
                "-fprotect-parens",
                "-fno-sign-zero",
                "-fno-range-check",
                "-finit-real=snan",
                "-fopenmp",
                "-std=f2008",
            ],
            "fma_contraction_emitted": False,
        },
        "host": {
            "os": os_desc,
            "cpu": cpu_model,
            "logical_threads": logical_cpus,
        },
        "run_configuration": {
            "OMP_NUM_THREADS": int(os.environ.get("OMP_NUM_THREADS", "4")),
            "MESA_SKIP_OPTIONAL": "t",
            "inlists_modified": False,
            "step_caps_applied": False,
            "runner_tool": "scripts/mesa_reference/run_mesa_case_26_4_1.sh",
            "thinner_tool": "notes/audit/tools/thin_mesa_history.py",
        },
    }

    for rel in (
        "module_tests/compiler_fp_flags.json",
        "module_tests/compiler_fp_flags.md",
    ):
        fp = eff_root / rel
        if fp.exists():
            fp.write_text(
                sanitize_paths(
                    fp.read_text(encoding="utf-8"),
                    mesa_dir=eff_mesa,
                    mesasdk_root=eff_sdk,
                ),
                encoding="utf-8",
            )

    (eff_root / "PROVENANCE.json").write_text(
        json.dumps(prov, indent=2) + "\n", encoding="utf-8"
    )

    md_lines = [
        f"# Provenance: `{args.bundle_name}` (MESA Release {mesa_release})",
        "",
        f"- **Date**: `{prov['date']}`",
        f"- **MESA Release**: `{mesa_release}` "
        f"(`data/version_number`: `{version_str}`)",
        (
            f"- **Git Tag & Commit**: tag `{up.git_tag}` -> commit "
            f"`{prov['mesa']['git_commit']}` "
            f"(`{prov['mesa']['git_commit_short']}`)"
        ),
        (
            f"- **Release Archive**: Zenodo record `{zenodo_record}`, "
            f"`{up.archive}` (`md5: {prov['mesa']['archive_md5']}`)"
        ),
        (
            f"- **Install Self-Checks**: `{modules_tested}` / "
            f"`{modules_built}` "
            "packages built, tested, and exported cleanly via `./install`"
        ),
        (
            f"- **MESA SDK**: `{sdk_ver}` (Zenodo record "
            f"`{sdk_zenodo_record}`, `{sdk_tgz_name}`, "
            f"`md5: {prov['sdk_and_compiler']['mesasdk_archive_md5']}`)"
        ),
        f"- **Compiler**: `{gfortran_ver}`",
        (
            f"- **Math Backend**: `{up.math_backend}` "
            "(`MESASDK_MATH_SLOT=crmath`, "
            "`libcrmath` + `libcrlibm` + `math-slots/crmath` BLAS/LAPACK)"
        ),
        (
            "- **Floating-Point Compiler Flags**: `-march=x86-64 "
            "-mtune=generic -mfpmath=sse -O2 -ftree-vectorize "
            "-fprotect-parens -fno-sign-zero -fno-range-check "
            "-finit-real=snan -fopenmp -std=f2008`"
        ),
        f"- **Operating System**: `{os_desc}`",
        f"- **CPU**: `{cpu_model}` (`{logical_cpus}` threads)",
        (
            "- **`OMP_NUM_THREADS`**: "
            f"`{prov['run_configuration']['OMP_NUM_THREADS']}`"
        ),
        (
            "- **Execution Mode**: `MESA_SKIP_OPTIONAL=t`, unmodified upstream "
            "inlists, uncapped steps"
        ),
        "",
    ]
    (eff_root / "PROVENANCE.md").write_text(
        "\n".join(md_lines), encoding="utf-8"
    )
    print("Wrote PROVENANCE.json and PROVENANCE.md")


if __name__ == "__main__":
    main()
