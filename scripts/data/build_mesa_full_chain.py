#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Build a ``mesa-<name>-full-chain-<version>.tar.zst`` full-chain bundle.

Packs the outputs of one full-chain MESA ``26.4.1`` run of a ``star`` test
case (``MESA_SKIP_OPTIONAL`` unset, every part run from upstream's own
inlists):

* Single-model provenance mode (``--regenerated <model.mod>``, ``#866``):
  packs the run's top files, last-part ``LOGS/history.data`` and profiles,
  and saved ``*.mod`` files.
* Multi-stage full-chain reference mode (``--multi-stage``, or auto-detected
  when ``--regenerated`` is omitted and ``stage_logs/part_*`` exists,
  ``#2210``): packs the top files, root ``LOGS/history.data`` (final part),
  deduplicated ``LOGS/profile*.data`` + ``LOGS/profiles.index``,
  ``stage_logs/stages.raw.tsv`` and every ``stage_logs/part_*/history.data``,
  all non-``standard_`` root ``*.mod`` files, and any binary boundary photos
  under ``stage_logs/photos_boundary/`` (re-rooted at ``photos_boundary/``).

Text members are scrubbed of host paths with the histories builder's
sanitizer; a member that still holds one is an error. Binary boundary photos
are stored verbatim (never text-sanitized). Members are sorted and written
with a fixed mtime and root ownership, so the archive is reproducible from
the same run.

Usage::

    python scripts/data/build_mesa_full_chain.py --run-dir <dir> \\
        --case make_pre_ccsn_13bvn --regenerated after_si_burn.mod \\
        --out mesa-13bvn-full-chain-v1.tar.zst [--manifest-out <tsv>]

    python scripts/data/build_mesa_full_chain.py --run-dir <dir> \\
        --case 12M_pre_ms_to_core_collapse --multi-stage \\
        --out mesa-12m-full-chain-v1.tar.zst [--manifest-out <tsv>]

Prints the archive SHA-256 and sizes for ``bundles.toml``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import sys
import tarfile
from collections.abc import Mapping
from typing import Any

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "data"))

import build_mesa_histories as bmh  # noqa: E402

_TOP_FILES = ("out.txt", "testhub.yml", "mk.log", "run.env", "timings.txt")
_INLIST_RE = re.compile(r"^\s*- inlist:\s*(\S+)\s*$")
_FIELD_RE = re.compile(r"^\s+(\w+):\s+(\S+)\s*$")
_TERM_RE = re.compile(r"termination code:\s*(\S+)")
_MESA_COMMIT = "c8c202662922a22b3efefa824473ad615c623afd"
_DEFAULT_SDK = "x86_64-linux-26.6.1"
_DEFAULT_COMPILER = "gfortran 15.2.0"
_DEFAULT_MATH_BACKEND = "CRMATH"
_DEFAULT_OMP_THREADS = "4"
_RECONSTRUCTED_RUN_ENV_HEADER = (
    "# reconstructed by build_mesa_full_chain.py; not recorded at run time"
)


def parse_testhub(text: str) -> list[dict[str, Any]]:
    """Return one counter block per inlist of a MESA ``testhub.yml``.

    Args:
        text: Contents of ``testhub.yml``.

    Returns:
        Blocks in file order, each with ``inlist`` and its numeric fields.
    """
    blocks: list[dict[str, Any]] = []
    for line in text.splitlines():
        m = _INLIST_RE.match(line)
        if m:
            blocks.append({"inlist": m.group(1)})
            continue
        f = _FIELD_RE.match(line)
        if f and blocks:
            raw = f.group(2).replace("D", "E")
            val: Any = int(raw) if re.fullmatch(r"-?\d+", raw) else float(raw)
            blocks[-1][f.group(1)] = val
    return blocks


def _resolve_aux_file(
    run_dir: pathlib.Path,
    logs_dir: pathlib.Path,
    names: tuple[str, ...],
) -> pathlib.Path | None:
    """Locate an auxiliary file in ``logs_dir``, ``run_dir``, or parent."""
    roots = [logs_dir, run_dir]
    if run_dir.parent != run_dir:
        roots.append(run_dir.parent)
    for root in roots:
        for name in names:
            cand = root / name
            if cand.is_file():
                return cand
    return None


def _synthesize_run_env(
    *,
    mesasdk_version: str,
    omp_threads: str,
) -> bytes:
    """Return clean host-path-free reconstructed ``run.env`` text bytes."""
    lines = [
        _RECONSTRUCTED_RUN_ENV_HEADER,
        "# source: history.data header (version_number) -> MESA_RELEASE",
        "# source: history.data header (MESA_SDK_version) -> MESASDK_VERSION",
        "# source: history.data header (compiler, build) -> COMPILER",
        "# source: history.data header (math_backend) -> MATH_BACKEND",
        "# source: CLI --omp-threads (run configuration) -> OMP_NUM_THREADS",
        "MESA_RELEASE=26.4.1",
        f"MESASDK_VERSION={mesasdk_version}",
        f"OMP_NUM_THREADS={omp_threads}",
        f"COMPILER={_DEFAULT_COMPILER}",
        f"MATH_BACKEND={_DEFAULT_MATH_BACKEND}",
    ]
    return ("\n".join(lines) + "\n").encode("utf-8")


def _count_history_rows(payload: bytes) -> tuple[int, int | None]:
    """Return ``(row_count, last_model_number)`` from a MESA history payload."""
    lines = payload.decode("utf-8", errors="replace").splitlines()
    data = [ln for ln in lines[6:] if ln.strip()]
    if not data:
        return 0, None
    first_tok = data[-1].split()[0]
    last_model: int | None = None
    if re.fullmatch(r"-?\d+", first_tok):
        last_model = int(first_tok)
    return len(data), last_model


def _parse_stages_raw(text: str) -> list[dict[str, Any]]:
    """Parse tab-separated ``stage_logs/stages.raw.tsv`` rows."""
    rows: list[dict[str, Any]] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        cols = line.split("\t")
        if len(cols) < 5:
            continue
        entry: dict[str, Any] = {
            "part_number": int(cols[0]),
            "inlist": cols[1],
            "logs_dir": cols[2],
            "out_mod": cols[3],
            "part_dir": cols[4],
        }
        if len(cols) >= 6 and re.fullmatch(r"\d+", cols[5].strip()):
            entry["wall_s"] = int(cols[5].strip())
        rows.append(entry)
    return rows


def _parse_termination_codes(out_text: str) -> list[str]:
    """Extract ordered ``termination code: <code>`` values from ``out.txt``."""
    return _TERM_RE.findall(out_text)


def members(
    run_dir: pathlib.Path,
    *,
    multi_stage: bool = False,
    logs_dir: pathlib.Path | None = None,
    omp_threads: str = _DEFAULT_OMP_THREADS,
    mesasdk_version: str = _DEFAULT_SDK,
) -> list[tuple[str, bytes, bool]]:
    """Return ``(relpath, payload, is_binary)`` for every packed file.

    Args:
        run_dir: Directory of the full-chain MESA run.
        multi_stage: When True, include ``stage_logs/part_*/history.data``,
            ``stage_logs/stages.raw.tsv``, and binary
            ``stage_logs/photos_boundary/`` entries (re-rooted at
            ``photos_boundary/``), and synthesize ``run.env`` / fall back to
            ``time.txt`` when absent.
        logs_dir: Optional directory containing ``out.txt``, ``mk.log``,
            ``run.env``, and ``timings.txt`` / ``time.txt``.
        omp_threads: Default ``OMP_NUM_THREADS`` when synthesizing ``run.env``.
        mesasdk_version: Default ``MESASDK_VERSION`` when synthesizing
            ``run.env``.

    Returns:
        Members sorted by relative path.

    Raises:
        FileNotFoundError: If a required file is missing.
    """
    out: list[tuple[str, bytes, bool]] = []
    aux_dir = run_dir if logs_dir is None else logs_dir
    if not multi_stage:
        for name in _TOP_FILES:
            path = aux_dir / name
            if not path.is_file():
                raise FileNotFoundError(f"missing {path}")
            out.append(
                (name, bmh.sanitize_text_bytes(path.read_bytes()), False)
            )
    else:
        for name in ("out.txt", "testhub.yml", "mk.log"):
            resolved = _resolve_aux_file(run_dir, aux_dir, (name,))
            if resolved is None:
                raise FileNotFoundError(f"missing {name} near {run_dir}")
            out.append(
                (name, bmh.sanitize_text_bytes(resolved.read_bytes()), False)
            )
        timings = _resolve_aux_file(
            run_dir, aux_dir, ("timings.txt", "time.txt")
        )
        if timings is None:
            raise FileNotFoundError(
                f"missing timings.txt or time.txt near {run_dir}"
            )
        out.append(
            (
                "timings.txt",
                bmh.sanitize_text_bytes(timings.read_bytes()),
                False,
            )
        )
        run_env = _resolve_aux_file(run_dir, aux_dir, ("run.env",))
        if run_env is not None:
            env_bytes = bmh.sanitize_text_bytes(run_env.read_bytes())
        else:
            env_bytes = bmh.sanitize_text_bytes(
                _synthesize_run_env(
                    mesasdk_version=mesasdk_version,
                    omp_threads=omp_threads,
                )
            )
        out.append(("run.env", env_bytes, False))

    logs = run_dir / "LOGS"
    for path in [*sorted(logs.glob("*.data")), logs / "profiles.index"]:
        if path.name == "pgstar.dat" or not path.is_file():
            continue
        rel = f"LOGS/{path.name}"
        out.append((rel, bmh.sanitize_text_bytes(path.read_bytes()), False))

    for path in sorted(run_dir.glob("*.mod")):
        if path.name.startswith("standard_"):
            continue
        out.append((path.name, path.read_bytes(), False))

    if multi_stage:
        stage_root = run_dir / "stage_logs"
        if not stage_root.is_dir():
            raise FileNotFoundError(f"missing {stage_root}")
        for tsv_name in ("stages.raw.tsv", "stages.tsv"):
            tsv = stage_root / tsv_name
            if tsv.is_file():
                out.append(
                    (
                        f"stage_logs/{tsv_name}",
                        bmh.sanitize_text_bytes(tsv.read_bytes()),
                        False,
                    )
                )
        part_histories = sorted(stage_root.glob("part_*/history.data"))
        if not part_histories:
            raise FileNotFoundError(
                f"no stage_logs/part_*/history.data under {stage_root}"
            )
        for hist in part_histories:
            rel = hist.relative_to(run_dir).as_posix()
            out.append((rel, bmh.sanitize_text_bytes(hist.read_bytes()), False))

        photo_root = stage_root / "photos_boundary"
        if photo_root.is_dir():
            for pfile in sorted(
                p for p in photo_root.rglob("*") if p.is_file()
            ):
                sub = pfile.relative_to(photo_root).as_posix()
                rel = f"photos_boundary/{sub}"
                out.append((rel, pfile.read_bytes(), True))

    return sorted(out)


def _enrich_parts(
    testhub_parts: list[dict[str, Any]],
    by_name: Mapping[str, bytes],
    term_codes: list[str],
) -> list[dict[str, Any]]:
    """Combine ``testhub.yml``, ``stages.raw.tsv``, histories, and models."""
    stage_rows = (
        _parse_stages_raw(by_name["stage_logs/stages.raw.tsv"].decode("utf-8"))
        if "stage_logs/stages.raw.tsv" in by_name
        else []
    )
    stage_by_inlist = {r["inlist"]: r for r in stage_rows}
    enriched: list[dict[str, Any]] = []
    for idx, block in enumerate(testhub_parts, start=1):
        rec = dict(block)
        inlist = str(block["inlist"])
        srow = stage_by_inlist.get(inlist)
        if srow is not None:
            rec["part_number"] = srow["part_number"]
            if "wall_s" in srow:
                rec["wall_s"] = srow["wall_s"]
            part_dir = str(srow["part_dir"])
            hist_rel = f"{part_dir}/history.data"
            if hist_rel in by_name:
                n_rows, last_model = _count_history_rows(by_name[hist_rel])
                rec["rows"] = n_rows
                rec["last_model"] = last_model
                rec["history_relpath"] = hist_rel
                rec["history_sha256"] = hashlib.sha256(
                    by_name[hist_rel]
                ).hexdigest()
            out_mod = str(srow["out_mod"])
            if out_mod in by_name:
                rec["out_mod"] = out_mod
                rec["out_mod_sha256"] = hashlib.sha256(
                    by_name[out_mod]
                ).hexdigest()
        else:
            rec["part_number"] = idx
        if idx - 1 < len(term_codes):
            rec["termination_code"] = term_codes[idx - 1]
        enriched.append(rec)
    return enriched


def build_bundle(
    *,
    run_dir: pathlib.Path,
    case: str,
    out: pathlib.Path,
    regenerated: str | None = None,
    multi_stage: bool | None = None,
    logs_dir: pathlib.Path | None = None,
    manifest_out: pathlib.Path | None = None,
    omp_threads: str = _DEFAULT_OMP_THREADS,
    mesasdk_version: str = _DEFAULT_SDK,
    part6_note: str | None = None,
    purpose: str | None = None,
    zstd_level: int = 19,
) -> dict[str, Any]:
    """Assemble a ``mesa-*-full-chain-*.tar.zst`` archive and manifest.

    Args:
        run_dir: Full-chain MESA run directory.
        case: Upstream ``star`` test-suite case name.
        out: Destination ``.tar.zst`` archive path.
        regenerated: Saved model filename for ``#866`` provenance mode.
        multi_stage: Explicit multi-stage mode toggle (auto-detected when
            ``None``).
        logs_dir: Optional directory for auxiliary log files.
        manifest_out: Optional SHA-256 TSV manifest destination.
        omp_threads: Default thread count for synthesized ``run.env``.
        mesasdk_version: Default SDK version for synthesized ``run.env``.
        part6_note: Optional override for ``part6_difference_note``.
        purpose: Optional override for ``PROVENANCE.json`` ``purpose``.
        zstd_level: Zstandard compression level.

    Returns:
        Summary dict containing ``archive``, ``archive_sha256``,
        ``archive_size_bytes``, ``unpacked_size_bytes``, ``members``, and
        ``provenance``.
    """
    resolved_run = run_dir.resolve()
    if multi_stage is None:
        multi_stage = regenerated is None and any(
            (resolved_run / "stage_logs").glob("part_*")
        )
    bundle = out.name.removesuffix(".tar.zst")
    root = re.sub(r"-v\d+$", "", bundle).replace("-", "_")
    packed = members(
        resolved_run,
        multi_stage=multi_stage,
        logs_dir=logs_dir.resolve() if logs_dir is not None else None,
        omp_threads=omp_threads,
        mesasdk_version=mesasdk_version,
    )
    by_name = {rel: payload for rel, payload, _ in packed}
    if regenerated is not None and regenerated not in by_name:
        raise ValueError(f"{regenerated} is not among the run's models")

    aux_resolved = logs_dir.resolve() if logs_dir is not None else resolved_run
    run_env_reconstructed = (
        _resolve_aux_file(resolved_run, aux_resolved, ("run.env",)) is None
        if multi_stage
        else False
    )
    env = dict(
        line.split("=", 1)
        for line in by_name["run.env"].decode("utf-8").splitlines()
        if "=" in line and not line.lstrip().startswith("#")
    )
    testhub_parts = parse_testhub(by_name["testhub.yml"].decode("utf-8"))
    if multi_stage:
        term_codes = _parse_termination_codes(
            by_name["out.txt"].decode("utf-8", errors="replace")
        )
        parts_meta = _enrich_parts(testhub_parts, by_name, term_codes)
        boundary_photos = [
            {
                "relpath": rel,
                "size_bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
            for rel, payload, is_bin in packed
            if is_bin and rel.startswith("photos_boundary/")
        ]
        default_purpose = (
            f"full-chain MESA 26.4.1 reference histories, profiles, saved "
            f"part models, and boundary photos for star/{case} (#2210); "
            f"on-demand harness reference for --full-stages"
        )
        default_p6_note = (
            "Part 6 in this bundle starts from this chain's own Part 5 "
            "output lgTmax.mod (model_number=2445, MESA 26.4.1), whereas "
            "mesa-histories-v4's runs/star/12M_pre_ms_to_core_collapse/LOGS/"
            "history.data starts from the shipped standard_lgTmax.mod "
            "('c9ff9db', model_number=2591); the two differ and neither "
            "replaces the other."
        )
        provenance: dict[str, Any] = {
            "bundle": bundle,
            "case": f"star/{case}",
            "purpose": purpose or default_purpose,
            "mesa_release": "26.4.1",
            "mesa_git_commit": _MESA_COMMIT,
            "mesasdk_version": env.get("MESASDK_VERSION", mesasdk_version),
            "compiler": env.get("COMPILER", _DEFAULT_COMPILER),
            "math_backend": env.get("MATH_BACKEND", _DEFAULT_MATH_BACKEND),
            "omp_num_threads": env.get("OMP_NUM_THREADS", omp_threads),
            "run_env_reconstructed": run_env_reconstructed,
            "run_configuration": (
                "upstream case directory unmodified, built with make -C make, "
                "run with unmodified ./rn (non-invasive stage_logs capture "
                "wrapper on do_one); MESA_SKIP_OPTIONAL, MESA_FPE_CHECKS_ON, "
                "and MESA_TEST_SUITE_RESOLUTION_FACTOR unset"
            ),
            "recipe": (
                "OUT=<dir> CAPTURE_STAGE_LOGS=1 "
                "scripts/mesa_reference/run_mesa_case_26_4_1.sh "
                f"star {case} full"
            ),
            "parts": parts_meta,
            "boundary_photos": boundary_photos,
            "part6_difference_note": part6_note or default_p6_note,
        }
        if regenerated is not None:
            provenance["regenerated_model"] = {
                "file": regenerated,
                "sha256": hashlib.sha256(by_name[regenerated]).hexdigest(),
            }
    else:
        assert regenerated is not None
        provenance = {
            "bundle": bundle,
            "case": f"star/{case}",
            "purpose": (
                purpose
                or "provenance of a part model regenerated by MESA 26.4.1 "
                "that replaces a shipped standard_*.mod in the harness "
                "(#866); the harness never fetches this bundle"
            ),
            "mesa_release": "26.4.1",
            "mesa_git_commit": _MESA_COMMIT,
            "mesasdk_version": env.get("MESASDK_VERSION", ""),
            "compiler": _DEFAULT_COMPILER,
            "omp_num_threads": env.get("OMP_NUM_THREADS", ""),
            "run_env_reconstructed": False,
            "run_configuration": (
                "upstream case directory unmodified, built with make -C make, "
                "run with upstream ./rn; MESA_SKIP_OPTIONAL, "
                "MESA_FPE_CHECKS_ON and MESA_TEST_SUITE_RESOLUTION_FACTOR unset"
            ),
            "recipe": (
                "OUT=<dir> scripts/mesa_reference/run_mesa_case_26_4_1.sh "
                f"star {case} full"
            ),
            "regenerated_model": {
                "file": regenerated,
                "sha256": hashlib.sha256(by_name[regenerated]).hexdigest(),
            },
            "history_note": (
                "LOGS/history.data holds the last part only: upstream's rn "
                "gives do_one no LOGS directory, so each part overwrote it; "
                "out.txt has every part's terminal output"
            ),
            "parts": testhub_parts,
        }

    doc = bmh.sanitize_text_bytes(
        (json.dumps(provenance, indent=2) + "\n").encode("utf-8")
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    rows: list[tuple[str, int, str]] = []
    with bmh._open_zstd_writer(out, level=zstd_level) as zfh:
        with tarfile.open(
            fileobj=zfh, mode="w|", format=tarfile.PAX_FORMAT
        ) as tf:
            rel = f"{root}/PROVENANCE.json"
            rows.append((*bmh._add_member(tf, rel, doc), rel))
            for name, payload, is_bin in packed:
                rel = f"{root}/{name}"
                rows.append(
                    (*bmh._add_member(tf, rel, payload, is_binary=is_bin), rel)
                )

    if manifest_out is not None:
        manifest_out.parent.mkdir(parents=True, exist_ok=True)
        manifest_out.write_text(
            "# sha256\tsize_bytes\trelpath\n"
            + "\n".join(f"{s}\t{n}\t{r}" for s, n, r in rows)
            + "\n",
            encoding="utf-8",
        )
    return {
        "archive": out.name,
        "archive_sha256": bmh._sha256_file(out),
        "archive_size_bytes": out.stat().st_size,
        "unpacked_size_bytes": sum(n for _, n, _ in rows),
        "members": len(rows),
        "provenance": provenance,
    }


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=pathlib.Path, required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--regenerated", default=None)
    parser.add_argument("--multi-stage", action="store_true")
    parser.add_argument("--logs-dir", type=pathlib.Path, default=None)
    parser.add_argument("--omp-threads", default=_DEFAULT_OMP_THREADS)
    parser.add_argument("--mesasdk-version", default=_DEFAULT_SDK)
    parser.add_argument("--part6-note", default=None)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--manifest-out", type=pathlib.Path, default=None)
    args = parser.parse_args()

    result = build_bundle(
        run_dir=args.run_dir,
        case=args.case,
        out=args.out,
        regenerated=args.regenerated,
        multi_stage=True if args.multi_stage else None,
        logs_dir=args.logs_dir,
        manifest_out=args.manifest_out,
        omp_threads=args.omp_threads,
        mesasdk_version=args.mesasdk_version,
        part6_note=args.part6_note,
    )
    print(f"archive:             {result['archive']}")
    print(f"archive_sha256:      {result['archive_sha256']}")
    print(f"archive_size_bytes:  {result['archive_size_bytes']}")
    print(f"unpacked_size_bytes: {result['unpacked_size_bytes']}")
    print(f"members:             {result['members']}")


if __name__ == "__main__":
    main()
