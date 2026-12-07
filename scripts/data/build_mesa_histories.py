#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Build MESA 26.4.1 history and module-hex bundles and SHA-256 manifests.

Produces:
1. 6-line-header thinned MESA ``26.4.1`` histories for all finished cases (each
   preserving MESA's ``version_number "r26.4.1"``, ``compiler``, ``build``,
   ``MESA_SDK_version``, ``math_backend``, and ``date`` header), committing
   files ``<= --repo-max-kb`` into
   ``benchmarks/history_harness/reference_histories/<suite>/<case>.data``.
2. ``mesa-histories-v3.tar.zst`` (``--archive-name``) containing all 102
   thinned histories, all full histories, ``.mod`` outputs, ``34,393``
   GYRE/ADIPLS oscillation modes and saved pulsation models, flagged
   incomplete/skipped case records, provenance, and ``SHA256SUMS.tsv``.
3. ``mesa-module-hex-v1.tar.zst`` containing all 25 module ``test/`` exact
   IEEE-754 hexadecimal / raw ``u64`` reference outputs, compiler FP flags, and
   ``SHA256SUMS.tsv``.
4. Per-file SHA-256 manifests under ``src/spyres/data/bundle_hashes/`` for
   every ``data-v1`` bundle (`#141`, `#164`).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import pathlib
import re
import tarfile
from collections.abc import Sequence
from typing import BinaryIO, cast

CANONICAL_MTIME = 1776902400  # 2026-04-23T00:00:00Z

STAR_KEEP_COLUMNS: tuple[str, ...] = (
    "model_number",
    "num_zones",
    "star_age",
    "log_dt",
    "star_mass",
    "log_LH",
    "log_LHe",
    "log_L",
    "log_Teff",
    "log_R",
    "log_g",
    "log_cntr_T",
    "log_cntr_Rho",
    "log_center_T",
    "log_center_Rho",
    "center_h1",
    "center_he4",
    "center_c12",
    "he_core_mass",
    "co_core_mass",
    "mass_conv_core",
    "num_retries",
    "num_iters",
    "rsp_phase",
    "rsp_num_periods",
    "rsp_DeltaMag",
    "rsp_DeltaR",
    "rsp_period_in_days",
    "v_surf_km_s",
)

BINARY_KEEP_COLUMNS: tuple[str, ...] = (
    "model_number",
    "age",
    "period_days",
    "binary_separation",
    "v_orb_1",
    "v_orb_2",
    "eccentricity",
    "rl_1",
    "rl_2",
    "rl_relative_overflow_1",
    "rl_relative_overflow_2",
    "star_1_mass",
    "star_2_mass",
    "lg_mtransfer_rate",
    "lg_mstar_dot_1",
    "lg_mstar_dot_2",
    "lg_system_mdot_1",
    "lg_system_mdot_2",
    "xfer_fraction",
    "J_orb",
    "J_spin_1",
    "J_spin_2",
    "J_total",
    "jdot",
    "jdot_mb",
    "jdot_gr",
    "jdot_ml",
    "jdot_ls",
    "num_tries",
)

FORBIDDEN_SUBSTRINGS: tuple[bytes, ...] = (
    b"/home/",
    b"/mnt/",
    b"/tmp/",
    b"microsoft-standard",
    b"file://",
)

_PATH_SUBS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"/" + r"home/[^/\s\"']+/mesa-26\.04\.1"), "$MESA_DIR"),
    (re.compile(r"/" + r"home/[^/\s\"']+/mesasdk-26\.6\.1"), "$MESASDK_ROOT"),
    (
        re.compile(r"/" + r"home/[^/\s\"']+/mesa-ground-truth-26\.4\.1"),
        "$MESA_GROUND_TRUTH",
    ),
    (re.compile(r"/" + r"home/[^/\s\"']+"), "$HOME"),
    (re.compile(r"/" + r"mnt/[^\s\"']+"), "$WORKSPACE"),
    (re.compile(r"/" + r"tmp/[^\s\"']+"), "$TMPDIR/work"),
    (
        re.compile(r"Linux [^\s)\"']*microsoft-standard-[A-Za-z0-9]+"),
        "Linux",
    ),
)


def _open_zstd_writer(path: pathlib.Path, level: int = 10) -> BinaryIO:
    try:
        from compression import zstd as std_zstd

        return cast(BinaryIO, std_zstd.open(path, "wb", level=level))
    except ImportError:
        import zstandard

        fh = path.open("wb")
        cctx = zstandard.ZstdCompressor(level=level, threads=4)
        return cast(BinaryIO, cctx.stream_writer(fh, closefd=True))


def sanitize_text_bytes(raw: bytes) -> bytes:
    """Scrub host-specific paths and kernel strings from UTF-8 text payloads."""
    txt = raw.decode("utf-8", errors="replace")
    for pat, repl in _PATH_SUBS:
        txt = pat.sub(repl, txt)
    out = txt.encode("utf-8")
    for needle in FORBIDDEN_SUBSTRINGS:
        if needle in out:
            raise ValueError(f"Sanitization failed for {needle!r}")
    return out


MAP_HISTORY_NAME = "map_history.data"
HISTORIES_ARCHIVE = "mesa-histories-v3.tar.zst"


def history_source_files(
    cdir: pathlib.Path, final_rel: str, suite: str
) -> list[pathlib.Path]:
    """Return the history files MESA wrote for the final stage, in order.

    RSP runs with ``RSP_write_map`` switch ``star_history_name`` to
    ``RSP_map_history_filename`` when the map period starts
    (``star/private/rsp.f90:510,534-535``), so later models are in
    ``map_history.data`` beside ``history.data``.

    Args:
        cdir: Directory of one stored MESA run.
        final_rel: Path of the final stage's history file relative to ``cdir``.
        suite: Suite name.

    Returns:
        ``[history.data]`` or ``[history.data, map_history.data]``.
    """
    first = cdir / final_rel
    paths = [first]
    map_path = first.parent / MAP_HISTORY_NAME
    if suite == "star" and map_path.is_file():
        paths.append(map_path)
    return paths


def _split_history(path: pathlib.Path) -> tuple[list[str], list[str]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) < 7:
        raise ValueError(f"{path}: fewer than 7 lines ({len(lines)})")
    if '"r26.4.1"' not in lines[2]:
        raise ValueError(f"{path}: missing r26.4.1 in header: {lines[2]}")
    return lines[:6], [ln for ln in lines[6:] if ln.split()]


def thin_history_preserving_mesa_header(
    src_path: pathlib.Path | Sequence[pathlib.Path],
    suite: str,
) -> bytes:
    """Thin one history, or several in model order, keeping MESA's header.

    When MESA wrote the history to more than one file (``#143``) the
    files are concatenated. Their six header lines must be identical and the
    model numbers must increase across each boundary; nothing is invented.

    Args:
        src_path: One history path, or the ordered paths of one run.
        suite: Suite name.

    Returns:
        UTF-8 bytes of the thinned file with MESA's six header lines.

    Raises:
        ValueError: If a header differs between files, the model numbers do
            not increase across a boundary, or no column is kept.
    """
    paths = [src_path] if isinstance(src_path, pathlib.Path) else list(src_path)
    header, rows = _split_history(paths[0])
    for extra in paths[1:]:
        hdr_x, rows_x = _split_history(extra)
        if hdr_x != header:
            raise ValueError(
                f"{extra}: header differs from {paths[0]}; columns not merged"
            )
        if (
            rows
            and rows_x
            and int(rows_x[0].split()[0]) <= int(rows[-1].split()[0])
        ):
            raise ValueError(
                f"{extra}: first model {rows_x[0].split()[0]} does not follow "
                f"model {rows[-1].split()[0]} of {paths[0]}"
            )
        rows = rows + rows_x
    lines = header + rows

    col_names = lines[5].split()
    keep_set = (
        frozenset(BINARY_KEEP_COLUMNS)
        if suite == "binary"
        else frozenset(STAR_KEEP_COLUMNS)
    )
    kept_indices = [i for i, name in enumerate(col_names) if name in keep_set]
    if not kept_indices:
        raise ValueError(f"{paths[0]}: zero kept columns from {col_names}")

    kept_names = [col_names[i] for i in kept_indices]
    out_lines: list[str] = [
        lines[0],
        lines[1],
        lines[2],
        lines[3],
        " ".join(f"{idx:24d}" for idx in range(1, len(kept_names) + 1)),
        " ".join(f"{name:>24s}" for name in kept_names),
    ]
    for raw in lines[6:]:
        cols = raw.split()
        out_lines.append(" ".join(f"{cols[i]:>24s}" for i in kept_indices))
    return ("\n".join(out_lines) + "\n").encode("utf-8")


def _add_member(
    tf: tarfile.TarFile,
    relpath: str,
    payload: bytes,
    is_binary: bool = False,
) -> tuple[str, int]:
    if not is_binary:
        for needle in FORBIDDEN_SUBSTRINGS:
            if needle in payload:
                raise ValueError(
                    f"Forbidden substring {needle!r} in member {relpath}"
                )
    sha = hashlib.sha256(payload).hexdigest()
    info = tarfile.TarInfo(name=relpath)
    info.size = len(payload)
    info.mtime = CANONICAL_MTIME
    info.mode = 0o644
    info.uid = 0
    info.gid = 0
    info.uname = "root"
    info.gname = "root"
    tf.addfile(info, io.BytesIO(payload))
    return sha, len(payload)


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def build_histories_and_repo_refs(
    gt_dir: pathlib.Path,
    staging_dir: pathlib.Path,
    repo_root: pathlib.Path,
    repo_max_kb: int = 150,
    archive_name: str = HISTORIES_ARCHIVE,
) -> None:
    """Retired legacy archive builder; see ``assemble_mesa_bundle.py``."""
    del gt_dir, staging_dir, repo_root, repo_max_kb, archive_name
    raise RuntimeError(
        "build_histories_and_repo_refs and thinned repository .data "
        "references are retired under #143; build "
        "mesa-histories-v4.tar.zst via "
        "scripts/mesa_reference/assemble_mesa_bundle.py instead."
    )


def build_module_hex_bundle(
    gt_dir: pathlib.Path,
    staging_dir: pathlib.Path,
    repo_root: pathlib.Path,
) -> None:
    """Build ``mesa-module-hex-v1.tar.zst`` and its SHA-256 manifest."""
    mod_root = gt_dir / "module_tests"
    out_arc = staging_dir / "mesa-module-hex-v1.tar.zst"
    manifest_out = (
        repo_root
        / "src"
        / "spyres"
        / "data"
        / "bundle_hashes"
        / "mesa_module_hex.sha256.tsv"
    )
    rows: list[str] = []
    unpacked_bytes = 0

    with _open_zstd_writer(out_arc, level=10) as zout:
        with tarfile.open(fileobj=zout, mode="w|") as tf:
            for fp in sorted(mod_root.rglob("*")):
                if not fp.is_file():
                    continue
                rel = fp.relative_to(mod_root).as_posix()
                payload = sanitize_text_bytes(fp.read_bytes())
                sha, sz = _add_member(tf, rel, payload)
                rows.append(f"{sha}\t{sz}\t{rel}")
                unpacked_bytes += sz

            sums_payload = (
                "# sha256\tsize_bytes\trelpath\n" + "\n".join(rows) + "\n"
            ).encode("utf-8")
            sha_s, sz_s = _add_member(tf, "SHA256SUMS.tsv", sums_payload)
            unpacked_bytes += sz_s

    manifest_out.write_text(
        "# sha256\tsize_bytes\trelpath\n"
        + "\n".join(rows)
        + f"\n{sha_s}\t{sz_s}\tSHA256SUMS.tsv\n",
        encoding="utf-8",
    )
    arc_sha = _sha256_file(out_arc)
    arc_sz = out_arc.stat().st_size
    print(f"Built {out_arc.name}:")
    print(f"  archive files:       {len(rows) + 1}")
    print(f"  archive_size_bytes:  {arc_sz}")
    print(f"  archive_sha256:      {arc_sha}")
    print(f"  unpacked_size_bytes: {unpacked_bytes}")


def write_existing_physics_bundle_manifests(
    data_dir: pathlib.Path,
    repo_root: pathlib.Path,
) -> None:
    """Write per-file SHA-256 manifests for unpacked physics data bundles."""
    hashes_dir = repo_root / "src" / "spyres" / "data" / "bundle_hashes"
    hashes_dir.mkdir(parents=True, exist_ok=True)

    single_bundles = (
        ("helm_full", "helm_table_full.bin"),
        ("kap_full", "kap_full/kap_tables_full.bin"),
    )
    for bname, rel in single_bundles:
        fp = data_dir / rel
        sha = _sha256_file(fp)
        sz = fp.stat().st_size
        (hashes_dir / f"{bname}.sha256.tsv").write_text(
            f"# sha256\tsize_bytes\trelpath\n{sha}\t{sz}\t{rel}\n",
            encoding="utf-8",
        )

    eos_dir = data_dir / "eos_4d_raw"
    prefixes = (
        ("eos_opal_scvh", "mesa-eosDT_"),
        ("eos_cms", "mesa-CMS_"),
        ("eos_free_eos", "mesa-FreeEOS_"),
    )
    for bname, pref in prefixes:
        matched = sorted(eos_dir.glob(f"{pref}*.raw"))
        if not matched:
            raise FileNotFoundError(f"No {pref}*.raw files in {eos_dir}")
        b_rows = []
        for fp in matched:
            rel = f"eos_4d_raw/{fp.name}"
            b_rows.append(f"{_sha256_file(fp)}\t{fp.stat().st_size}\t{rel}")
        (hashes_dir / f"{bname}.sha256.tsv").write_text(
            "# sha256\tsize_bytes\trelpath\n" + "\n".join(b_rows) + "\n",
            encoding="utf-8",
        )
    print("Wrote physics per-file SHA-256 manifests in", hashes_dir.name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ground-truth-dir", type=pathlib.Path, required=True)
    parser.add_argument("--staging-dir", type=pathlib.Path, required=True)
    parser.add_argument("--repo-root", type=pathlib.Path, required=True)
    parser.add_argument("--data-dir", type=pathlib.Path, default=None)
    parser.add_argument("--repo-max-kb", type=int, default=150)
    parser.add_argument(
        "--only",
        choices=("all", "histories"),
        default="all",
        help="build only the histories bundle, leaving every other bundle "
        "and manifest untouched",
    )
    parser.add_argument("--archive-name", default=HISTORIES_ARCHIVE)
    args = parser.parse_args()

    gt = args.ground_truth_dir.resolve()
    stg = args.staging_dir.resolve()
    repo = args.repo_root.resolve()

    build_histories_and_repo_refs(
        gt,
        stg,
        repo,
        repo_max_kb=args.repo_max_kb,
        archive_name=args.archive_name,
    )
    if args.only == "histories":
        return
    if args.data_dir is None:
        parser.error("--data-dir is required unless --only histories")
    ddir = args.data_dir.resolve()
    build_module_hex_bundle(gt, stg, repo)
    write_existing_physics_bundle_manifests(ddir, repo)


if __name__ == "__main__":
    main()
