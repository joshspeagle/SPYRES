#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Build the MESA 26.4.1 declared non-history artifacts bundle (``#1735``).

Packages per-case MESA ``26.4.1`` artifact captures staged under
``<stage-dir>/runs/<suite>/<case>/`` into a deterministic
``mesa-artifacts-<version>.tar.zst`` archive with root ``PROVENANCE.json``,
root ``SHA256SUMS.tsv``, and per-file SHA-256 manifest
``src/spyres/data/bundle_hashes/mesa_artifacts.sha256.tsv``.

Fail-closed validation rules:
- Every staged case must belong to
  ``benchmarks/history_harness/case_manifest.toml``.
- Every staged case must carry a valid ``artifacts_manifest.json`` with
  ``status == "ok"`` and ``ref_matched is True`` (unless ``--allow-unmatched``
  is explicitly passed, in which case ``ref_matched != True`` entries are
  flagged in ``PROVENANCE.json``).
- Every file listed in ``artifacts_manifest.json["files"]`` must exist on disk
  with matching byte length and SHA-256, and must classify as a declared
  non-history artifact via ``declared_artifacts.classify_artifact_kind``.
- Only declared non-history artifacts plus sanitized ``artifacts_manifest.json``
  are archived under ``runs/<suite>/<case>/``; histories, ``tracks/``,
  ``pulse_tap/``, ``inlists/``, ``out.txt``, ``mk.log``, and ``testhub.yml``
  are never included.
- Binary artifacts (Fortran photos and unformatted files) are copied verbatim;
  all UTF-8 text and JSON metadata are sanitized against machine paths and
  checked for forbidden substrings.
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import hashlib
import importlib.util
import io
import json
import pathlib
import sys
import tarfile
import tomllib
import types
from collections.abc import Mapping
from typing import Any, BinaryIO, cast

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from spyres.testing.compare import declared_artifacts  # noqa: E402

CANONICAL_MTIME = 1776902400  # 2026-04-23T00:00:00Z
FORBIDDEN_SUBSTRINGS: tuple[bytes, ...] = (
    b"/" + b"home/",
    b"/" + b"mnt/",
    b"/" + b"tmp/",
    b"microsoft-standard",
    b"file://",
)
DEFAULT_MANIFEST_REL = pathlib.Path(
    "src/spyres/data/bundle_hashes/mesa_artifacts.sha256.tsv"
)


@dataclasses.dataclass(frozen=True)
class StagedCaseArtifacts:
    """Validated non-history artifacts staged for one MESA case."""

    suite: str
    case: str
    case_dir: pathlib.Path
    manifest: dict[str, Any]
    artifact_files: tuple[tuple[str, str, pathlib.Path], ...]
    counts_by_kind: dict[str, int]
    total_bytes: int
    ref_matched: bool
    ref_reason: str | None
    source_run_id: int | None = None
    source_head_sha: str | None = None

    @property
    def label(self) -> str:
        """Return canonical ``<suite>/<case>`` identifier."""
        return f"{self.suite}/{self.case}"


@dataclasses.dataclass(frozen=True)
class BundleBuildResult:
    """Metrics returned after building ``mesa-artifacts-<version>.tar.zst``."""

    archive_path: pathlib.Path
    manifest_path: pathlib.Path
    archive_sha256: str
    archive_size_bytes: int
    unpacked_size_bytes: int
    member_count: int
    cases_included: int
    cases_expected: int
    missing_cases: tuple[str, ...]
    unmatched_cases: tuple[dict[str, Any], ...]
    counts_by_kind: dict[str, int]
    bytes_by_kind: dict[str, int]


def _load_build_mesa_histories(repo_root: pathlib.Path) -> types.ModuleType:
    """Load ``scripts/data/build_mesa_histories.py`` for canonical helpers."""
    mod_name = "_spyres_bmh_artifacts"
    existing = sys.modules.get(mod_name)
    if existing is not None:
        return existing
    path = repo_root / "scripts" / "data" / "build_mesa_histories.py"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


def _open_zstd_writer(
    path: pathlib.Path,
    *,
    level: int = 10,
    threads: int = 4,
) -> BinaryIO:
    """Open a streaming zstd writer using stdlib ``compression.zstd``."""
    try:
        from compression import zstd as std_zstd

        options: dict[Any, int] = {
            std_zstd.CompressionParameter.compression_level: level,
        }
        if threads > 1:
            options[std_zstd.CompressionParameter.nb_workers] = threads
        return cast(BinaryIO, std_zstd.open(path, "wb", options=options))
    except ImportError:
        import zstandard

        fh = path.open("wb")
        cctx = zstandard.ZstdCompressor(level=level, threads=threads)
        return cast(BinaryIO, cctx.stream_writer(fh, closefd=True))


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def is_binary_artifact(relpath: str, raw: bytes) -> bool:
    """Return True when ``relpath`` / ``raw`` must be copied verbatim."""
    if declared_artifacts.classify_artifact_kind(relpath) == "photo":
        return True
    if b"\x00" in raw:
        return True
    try:
        raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        return True
    return False


def _add_tar_member(
    tf: tarfile.TarFile,
    relpath: str,
    payload: bytes,
    *,
    is_binary: bool = False,
) -> tuple[str, int]:
    if not is_binary:
        for needle in FORBIDDEN_SUBSTRINGS:
            if needle in payload:
                raise ValueError(
                    f"Forbidden substring {needle!r} in member {relpath}"
                )
    sha = _sha256_bytes(payload)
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


def _load_manifest_cases(repo_root: pathlib.Path) -> list[tuple[str, str]]:
    manifest_path = (
        repo_root / "benchmarks" / "history_harness" / "case_manifest.toml"
    )
    raw = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
    return [(str(c["suite"]), str(c["case"])) for c in raw["cases"]]


def _load_download_provenance(
    download_report: pathlib.Path | None,
) -> dict[str, tuple[int | None, str | None]]:
    """Map ``<suite>/<case>`` to ``(run_id, run_head_sha)`` when present."""
    if download_report is None or not download_report.is_file():
        return {}
    raw = json.loads(download_report.read_text(encoding="utf-8"))
    out: dict[str, tuple[int | None, str | None]] = {}
    for bucket in ("ok", "ok_unmatched"):
        for item in raw.get(bucket, ()):
            if not isinstance(item, Mapping):
                continue
            label = str(item.get("case", "")).strip()
            if not label:
                continue
            run_id_raw = item.get("run_id")
            run_id = int(run_id_raw) if run_id_raw is not None else None
            head_raw = item.get("run_head_sha")
            head_sha = str(head_raw).strip() if head_raw else None
            out[label] = (run_id, head_sha)
    return out


def collect_staged_cases(
    stage_dir: pathlib.Path,
    *,
    repo_root: pathlib.Path = REPO_ROOT,
    download_report: pathlib.Path | None = None,
    allow_unmatched: bool = False,
) -> tuple[
    list[StagedCaseArtifacts], tuple[str, ...], tuple[dict[str, Any], ...]
]:
    """Validate and collect staged per-case artifact directories.

    Args:
        stage_dir: Directory containing ``runs/<suite>/<case>/`` captures.
        repo_root: Repository root containing ``case_manifest.toml``.
        download_report: Optional ``download_report.json`` supplying CI run IDs.
        allow_unmatched: If ``True``, permit ``ref_matched != True`` cases
            whose ``rn_exit_code == 0`` and flag them in ``PROVENANCE.json``;
            otherwise fail closed on any ``ref_matched != True`` case.

    Returns:
        Tuple ``(selected_cases, missing_case_labels, unmatched_case_records)``.

    Raises:
        FileNotFoundError: If ``<stage_dir>/runs`` does not exist.
        ValueError: On unknown cases, missing or invalid
            ``artifacts_manifest.json``, non-ok status, ``ref_matched != True``
            without ``allow_unmatched``, or any manifest/disk file or SHA-256
            mismatch.
    """
    runs_dir = stage_dir / "runs"
    if not runs_dir.is_dir():
        raise FileNotFoundError(f"missing staged runs directory: {runs_dir}")

    expected_cases = _load_manifest_cases(repo_root)
    expected_set = set(expected_cases)
    dl_meta = _load_download_provenance(download_report)

    discovered_dirs: dict[tuple[str, str], pathlib.Path] = {}
    for suite_dir in sorted(runs_dir.iterdir()):
        if not suite_dir.is_dir():
            continue
        for case_dir in sorted(suite_dir.iterdir()):
            if not case_dir.is_dir():
                continue
            key = (suite_dir.name, case_dir.name)
            if key not in expected_set:
                raise ValueError(
                    f"staged directory runs/{key[0]}/{key[1]} is not in "
                    "case_manifest.toml"
                )
            discovered_dirs[key] = case_dir

    if not discovered_dirs:
        raise ValueError(f"no staged case directories found under {runs_dir}")

    selected: list[StagedCaseArtifacts] = []
    unmatched_records: list[dict[str, Any]] = []

    for suite, case in sorted(discovered_dirs):
        case_dir = discovered_dirs[(suite, case)]
        label = f"{suite}/{case}"
        mf_path = case_dir / "artifacts_manifest.json"
        if not mf_path.is_file():
            raise ValueError(f"{label}: missing artifacts_manifest.json")
        try:
            mf = json.loads(mf_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"{label}: invalid artifacts_manifest.json: {exc}"
            ) from exc
        if not isinstance(mf, dict):
            raise ValueError(
                f"{label}: artifacts_manifest.json root must be an object"
            )
        if mf.get("suite") != suite or mf.get("case") != case:
            raise ValueError(
                f"{label}: artifacts_manifest.json suite/case mismatch "
                f"({mf.get('suite')!r}/{mf.get('case')!r})"
            )

        status = mf.get("status")
        ref_matched = mf.get("ref_matched")
        ref_reason = (
            str(mf["ref_reason"]) if mf.get("ref_reason") is not None else None
        )
        rn_exit = mf.get("rn_exit_code")
        if status != "ok":
            if allow_unmatched and status == "ref_mismatch" and rn_exit == 0:
                pass
            else:
                raise ValueError(
                    f"{label}: artifacts_manifest.json status={status!r} "
                    f"(expected 'ok'; ref_matched={ref_matched!r}, "
                    f"ref_reason={ref_reason!r})"
                )
        if ref_matched is not True:
            if not allow_unmatched:
                raise ValueError(
                    f"{label}: artifacts_manifest.json ref_matched="
                    f"{ref_matched!r} (ref_reason={ref_reason!r}); pass "
                    "--allow-unmatched only after review"
                )
            unmatched_records.append(
                {
                    "case": label,
                    "status": status,
                    "ref_matched": ref_matched,
                    "ref_reason": ref_reason,
                    "v4_mismatches": list(mf.get("v4_mismatches") or ()),
                }
            )

        raw_files = mf.get("files")
        if not isinstance(raw_files, dict):
            raise ValueError(
                f"{label}: artifacts_manifest.json 'files' must be an object"
            )

        disk_artifacts: dict[str, tuple[str, pathlib.Path]] = {}
        for fp in sorted(case_dir.rglob("*")):
            if not fp.is_file():
                continue
            rel = fp.relative_to(case_dir).as_posix()
            kind = declared_artifacts.classify_artifact_kind(rel)
            if kind is None:
                continue
            disk_artifacts[rel] = (kind, fp)

        mf_keys = set(raw_files)
        disk_keys = set(disk_artifacts)
        if mf_keys != disk_keys:
            missing_on_disk = sorted(mf_keys - disk_keys)
            extra_on_disk = sorted(disk_keys - mf_keys)
            raise ValueError(
                f"{label}: manifest/disk artifact mismatch "
                f"(missing_on_disk={missing_on_disk[:5]}, "
                f"extra_on_disk={extra_on_disk[:5]})"
            )

        case_files: list[tuple[str, str, pathlib.Path]] = []
        counts_by_kind: collections.Counter[str] = collections.Counter()
        total_bytes = 0
        for rel in sorted(disk_artifacts):
            art_kind, fp = disk_artifacts[rel]
            entry = raw_files[rel]
            if not isinstance(entry, Mapping):
                raise ValueError(f"{label}/{rel}: invalid manifest file entry")
            exp_kind = str(entry.get("kind", ""))
            if exp_kind != art_kind:
                raise ValueError(
                    f"{label}/{rel}: manifest kind {exp_kind!r} != "
                    f"classified {art_kind!r}"
                )
            exp_bytes = int(entry.get("bytes", -1))
            exp_sha = str(entry.get("sha256", "")).lower()
            actual_bytes = fp.stat().st_size
            if actual_bytes != exp_bytes:
                raise ValueError(
                    f"{label}/{rel}: byte size {actual_bytes} != manifest "
                    f"{exp_bytes}"
                )
            actual_sha = _sha256_file(fp)
            if actual_sha != exp_sha:
                raise ValueError(
                    f"{label}/{rel}: sha256 {actual_sha} != manifest {exp_sha}"
                )
            case_files.append((rel, art_kind, fp))
            counts_by_kind[art_kind] += 1
            total_bytes += actual_bytes

        run_id, head_sha = dl_meta.get(label, (None, None))
        selected.append(
            StagedCaseArtifacts(
                suite=suite,
                case=case,
                case_dir=case_dir,
                manifest=dict(mf),
                artifact_files=tuple(case_files),
                counts_by_kind=dict(sorted(counts_by_kind.items())),
                total_bytes=total_bytes,
                ref_matched=bool(ref_matched is True),
                ref_reason=ref_reason,
                source_run_id=run_id,
                source_head_sha=head_sha,
            )
        )

    missing_cases = tuple(
        f"{s}/{c}" for s, c in sorted(expected_set - set(discovered_dirs))
    )
    return selected, missing_cases, tuple(unmatched_records)


def _load_upstream_reference_dict(repo_root: pathlib.Path) -> dict[str, Any]:
    bundles_path = repo_root / "src" / "spyres" / "data" / "bundles.toml"
    raw = tomllib.loads(bundles_path.read_text(encoding="utf-8"))
    ref = raw.get("upstream_reference", {})
    return dict(ref) if isinstance(ref, Mapping) else {}


def build_artifacts_bundle(
    stage_dir: pathlib.Path,
    out_archive: pathlib.Path,
    manifest_out: pathlib.Path,
    *,
    repo_root: pathlib.Path = REPO_ROOT,
    download_report: pathlib.Path | None = None,
    missing_case_notes: Mapping[str, tuple[str, str]] | None = None,
    version: str = "v1",
    level: int = 10,
    threads: int = 4,
    allow_unmatched: bool = False,
) -> BundleBuildResult:
    """Build deterministic ``mesa-artifacts-<version>.tar.zst`` and manifest."""
    bmh = _load_build_mesa_histories(repo_root)
    selected, missing_cases, unmatched_cases = collect_staged_cases(
        stage_dir,
        repo_root=repo_root,
        download_report=download_report,
        allow_unmatched=allow_unmatched,
    )
    expected_total = len(_load_manifest_cases(repo_root))

    counts_by_kind: collections.Counter[str] = collections.Counter()
    bytes_by_kind: collections.Counter[str] = collections.Counter()
    cases_prov: dict[str, dict[str, Any]] = {}

    for item in selected:
        for kind, cnt in item.counts_by_kind.items():
            counts_by_kind[kind] += cnt
        for _, kind, fp in item.artifact_files:
            bytes_by_kind[kind] += fp.stat().st_size
        entry_prov: dict[str, Any] = {
            "status": item.manifest.get("status"),
            "ref_matched": item.ref_matched,
            "ref_reason": item.ref_reason,
            "counts_by_kind": item.counts_by_kind,
            "files_count": len(item.artifact_files),
            "bytes": item.total_bytes,
            "threads": item.manifest.get("threads"),
            "stage_steps": item.manifest.get("stage_steps"),
            "stage_codes": item.manifest.get("stage_codes"),
            "regenerated_inputs": item.manifest.get("regenerated_inputs", []),
        }
        if item.source_run_id is not None:
            entry_prov["source_run_id"] = item.source_run_id
        if item.source_head_sha is not None:
            entry_prov["source_head_sha"] = item.source_head_sha
        cases_prov[item.label] = entry_prov

    notes_map = missing_case_notes or {}
    missing_cases_prov: dict[str, dict[str, str]] = {}
    for label in missing_cases:
        issue, reason = notes_map.get(
            label, ("#1024", "reference artifacts not staged")
        )
        missing_cases_prov[label] = {"issue": issue, "reason": reason}

    upstream_ref = _load_upstream_reference_dict(repo_root)
    prov_doc: dict[str, Any] = {
        "bundle": f"mesa-artifacts-{version}",
        "issue": "#1735",
        "builder": "scripts/data/build_mesa_artifacts.py",
        "upstream_reference": upstream_ref,
        "cases_expected": expected_total,
        "cases_included": len(selected),
        "missing_cases": missing_cases_prov,
        "unmatched_cases": list(unmatched_cases),
        "total_artifact_files": sum(counts_by_kind.values()),
        "total_artifact_bytes": sum(bytes_by_kind.values()),
        "counts_by_kind": dict(sorted(counts_by_kind.items())),
        "bytes_by_kind": dict(sorted(bytes_by_kind.items())),
        "cases": cases_prov,
    }
    prov_bytes = cast(
        bytes,
        bmh.sanitize_text_bytes(
            (json.dumps(prov_doc, indent=2, sort_keys=True) + "\n").encode(
                "utf-8"
            )
        ),
    )

    out_archive.parent.mkdir(parents=True, exist_ok=True)
    manifest_out.parent.mkdir(parents=True, exist_ok=True)

    rows: list[str] = []
    unpacked_bytes = 0
    with _open_zstd_writer(out_archive, level=level, threads=threads) as zout:
        with tarfile.open(fileobj=zout, mode="w|") as tf:
            sha_p, sz_p = _add_tar_member(
                tf, "PROVENANCE.json", prov_bytes, is_binary=False
            )
            rows.append(f"{sha_p}\t{sz_p}\tPROVENANCE.json")
            unpacked_bytes += sz_p

            for item in selected:
                prefix = f"runs/{item.suite}/{item.case}"
                # Prepare sanitized artifact files first so manifest reflects
                # the exact archived byte lengths and digests.
                archived_files: list[tuple[str, bytes, bool]] = []
                sanitized_mf = dict(item.manifest)
                sanitized_files_map: dict[str, dict[str, Any]] = {}
                for rel, kind, fp in item.artifact_files:
                    raw = fp.read_bytes()
                    is_bin = is_binary_artifact(rel, raw)
                    payload = (
                        raw
                        if is_bin
                        else cast(bytes, bmh.sanitize_text_bytes(raw))
                    )
                    archived_files.append((rel, payload, is_bin))
                    sanitized_files_map[rel] = {
                        "bytes": len(payload),
                        "kind": kind,
                        "sha256": _sha256_bytes(payload),
                    }
                sanitized_mf["files"] = sanitized_files_map
                mf_bytes = cast(
                    bytes,
                    bmh.sanitize_text_bytes(
                        (
                            json.dumps(sanitized_mf, indent=2, sort_keys=True)
                            + "\n"
                        ).encode("utf-8")
                    ),
                )
                mf_rel = f"{prefix}/artifacts_manifest.json"
                sha_m, sz_m = _add_tar_member(
                    tf, mf_rel, mf_bytes, is_binary=False
                )
                rows.append(f"{sha_m}\t{sz_m}\t{mf_rel}")
                unpacked_bytes += sz_m

                for rel, payload, is_bin in archived_files:
                    mem_rel = f"{prefix}/{rel}"
                    sha_f, sz_f = _add_tar_member(
                        tf, mem_rel, payload, is_binary=is_bin
                    )
                    rows.append(f"{sha_f}\t{sz_f}\t{mem_rel}")
                    unpacked_bytes += sz_f

            sums_payload = (
                "# sha256\tsize_bytes\trelpath\n" + "\n".join(rows) + "\n"
            ).encode("utf-8")
            sha_s, sz_s = _add_tar_member(
                tf, "SHA256SUMS.tsv", sums_payload, is_binary=False
            )
            unpacked_bytes += sz_s

    manifest_out.write_text(
        "# sha256\tsize_bytes\trelpath\n"
        + "\n".join(rows)
        + f"\n{sha_s}\t{sz_s}\tSHA256SUMS.tsv\n",
        encoding="utf-8",
    )
    arc_sha = _sha256_file(out_archive)
    arc_sz = out_archive.stat().st_size
    return BundleBuildResult(
        archive_path=out_archive,
        manifest_path=manifest_out,
        archive_sha256=arc_sha,
        archive_size_bytes=arc_sz,
        unpacked_size_bytes=unpacked_bytes,
        member_count=len(rows) + 1,
        cases_included=len(selected),
        cases_expected=expected_total,
        missing_cases=missing_cases,
        unmatched_cases=unmatched_cases,
        counts_by_kind=dict(sorted(counts_by_kind.items())),
        bytes_by_kind=dict(sorted(bytes_by_kind.items())),
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for building ``mesa-artifacts-<version>.tar.zst``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage-dir",
        type=pathlib.Path,
        required=True,
        help="Staging root holding runs/<suite>/<case>/ artifact captures.",
    )
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        required=True,
        help="Output .tar.zst archive path.",
    )
    parser.add_argument(
        "--manifest-out",
        type=pathlib.Path,
        default=REPO_ROOT / DEFAULT_MANIFEST_REL,
        help="Output per-file SHA-256 TSV path.",
    )
    parser.add_argument(
        "--repo-root",
        type=pathlib.Path,
        default=REPO_ROOT,
        help="Repository root containing case_manifest.toml and bundles.toml.",
    )
    parser.add_argument(
        "--download-report",
        type=pathlib.Path,
        default=None,
        help="Optional download_report.json to embed source run IDs.",
    )
    parser.add_argument("--version", default="v1")
    parser.add_argument("--level", type=int, default=10)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--missing-case-note",
        action="append",
        default=[],
        metavar="SUITE/CASE=#ISSUE:REASON",
        help="Optional tracking issue and reason for a missing manifest case.",
    )
    parser.add_argument(
        "--allow-unmatched",
        action="store_true",
        help="Allow ref_matched != True cases (flagged in PROVENANCE.json).",
    )
    ns = parser.parse_args(argv)

    missing_notes: dict[str, tuple[str, str]] = {}
    for raw_note in ns.missing_case_note:
        case_part, sep, rest = raw_note.partition("=")
        if not sep:
            parser.error(
                f"invalid --missing-case-note {raw_note!r}; expected "
                "SUITE/CASE=#ISSUE:REASON"
            )
        issue_part, _, reason_part = rest.partition(":")
        missing_notes[case_part.strip()] = (
            issue_part.strip() or "#1024",
            reason_part.strip() or "reference artifacts not staged",
        )

    res = build_artifacts_bundle(
        ns.stage_dir.resolve(),
        ns.out.resolve(),
        ns.manifest_out.resolve(),
        repo_root=ns.repo_root.resolve(),
        download_report=(
            ns.download_report.resolve()
            if ns.download_report is not None
            else None
        ),
        missing_case_notes=missing_notes,
        version=ns.version,
        level=ns.level,
        threads=ns.threads,
        allow_unmatched=bool(ns.allow_unmatched),
    )
    print(f"Built {res.archive_path.name}:")
    print(f"  cases_included:      {res.cases_included}/{res.cases_expected}")
    print(f"  missing_cases:       {list(res.missing_cases)}")
    print(f"  unmatched_cases:     {len(res.unmatched_cases)}")
    print(f"  member_count:        {res.member_count}")
    print(f"  counts_by_kind:      {res.counts_by_kind}")
    print(f"  archive_size_bytes:  {res.archive_size_bytes}")
    print(f"  archive_sha256:      {res.archive_sha256}")
    print(f"  unpacked_size_bytes: {res.unpacked_size_bytes}")
    print(f"  manifest_out:        {res.manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
