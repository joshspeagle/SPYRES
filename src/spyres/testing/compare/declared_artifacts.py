# SPDX-License-Identifier: GPL-3.0-or-later
"""Byte-for-byte comparison of declared MESA non-history artifacts (``#1024``).

Compares every non-history artifact written by a test-suite case (saved
models ``.mod``, radial profiles ``profile*.data`` / ``profiles.index``,
restart photos ``photos*/*``, RSP maps ``map.data``, asteroseismic outputs,
and extras outputs) byte for byte against the MESA ``26.4.1`` reference.

Any byte difference or missing run file on a declared reference artifact is a
failure, with two declared exceptions, each reported per file. The values
of the provenance header fields (``DEFAULT_IGNORED_HEADER_KEYS``, the set the
history comparison ignores) are skipped field by field: every other header
token and the layout of the line are still compared byte for byte, and
``ignored_header_keys=()`` (``--strict-headers``) compares them too. Words
declared in ``artifact_masks.toml`` (:mod:`artifact_masks`) are skipped. A
file that matches only with these skips counts as identical, with category
``identical_with_skips``. Remaining discrepancies are categorized for
diagnosis (such as ``metadata_header_only``, ``format_mismatch``, or
``data_differs``).
"""

from __future__ import annotations

import collections
import dataclasses
import hashlib
import pathlib
import re
from collections.abc import Collection, Mapping, Sequence
from typing import Any, Literal

from spyres.testing.compare import artifact_masks as _masks
from spyres.testing.compare.history.types import DEFAULT_IGNORED_HEADER_KEYS
from spyres.testing.compare.mod import diff as _mod_diff
from spyres.testing.compare.mod import parser as _mod_parser
from spyres.testing.compare.mod import types as _mod_types

ArtifactKind = Literal[
    "mod",
    "profile",
    "photo",
    "rsp_map",
    "astero_output",
    "extras_output",
]

VALID_ARTIFACT_KINDS: tuple[str, ...] = (
    "mod",
    "profile",
    "photo",
    "rsp_map",
    "astero_output",
    "extras_output",
)

_EXCLUDED_EXACT_NAMES: frozenset[str] = frozenset(
    {
        "case_result.json",
        "run_record.json",
        "command.txt",
        "out.txt",
        "mk.log",
        "testhub.yml",
        "PROVENANCE.toml",
        "PROVENANCE.json",
        "PROVENANCE.md",
        "models_stdout.txt",
        "artifacts_manifest.json",
        "SHA256SUMS.tsv",
        "rn",
        ".rn_stage_capture",
        "inlist",
    }
)
_EXCLUDED_TOP_DIRS: frozenset[str] = frozenset(
    {
        "inlists",
        "tracks",
        "pulse_tap",
        "docs",
        "pgstar_out",
        ".mesa_temp_cache",
    }
)
# Header values that differ between two runs of the same physics (provenance
# of the build and the date). One set for history, profile and any other
# declared artifact in the same layout, so a change to what counts as
# provenance changes every comparator at once.
_VOLATILE_PROFILE_HEADER_KEYS: frozenset[str] = DEFAULT_IGNORED_HEADER_KEYS
_PHOTO_MAGIC_PREFIXES: tuple[bytes, ...] = (b"FMPHOTO2", b"FMBINPH")
# A header value: a quoted string (which may hold blanks) or a bare token.
_HEADER_TOKEN_RE = re.compile(r'"[^"]*"|\'[^\']*\'|\S+')


def classify_artifact_kind(relpath: str) -> ArtifactKind | None:
    """Classify a relative case output path by artifact kind, or ``None``.

    Returns ``None`` for reference metadata, inlist snapshots, history logs,
    ``stage_logs/*.tsv`` / history files, ``tracks/``, and ``pulse_tap/``.
    """
    norm = relpath.replace("\\", "/").lstrip("./")
    if not norm:
        return None
    posix = pathlib.PurePosixPath(norm)
    parts = posix.parts
    if not parts or parts[0] in _EXCLUDED_TOP_DIRS:
        return None
    name = posix.name
    if len(parts) == 1 and name in _EXCLUDED_EXACT_NAMES:
        return None
    if name in (
        "PROVENANCE.toml",
        "artifacts_manifest.json",
        "models_stdout.txt",
        "pgstar.dat",
    ):
        return None
    if posix.suffix.lower() in (".ps", ".png"):
        return None

    top = parts[0] if len(parts) > 1 else ""
    if top == "stage_logs" and (
        name
        in (
            "stages.tsv",
            ".stage_logs_dirs.tsv",
            "history.data",
            "map_history.data",
            "run_record.json",
        )
    ):
        return None
    if (top == "" or top.startswith("LOGS")) and name in (
        "history.data",
        "map_history.data",
    ):
        return None
    if norm == "binary_history.data":
        return None

    if name.endswith(".mod"):
        return "mod"
    if (top.startswith("LOGS") or top == "stage_logs") and (
        name == "profiles.index"
        or (name.startswith("profile") and name.endswith(".data"))
        or ("prof" in name and name.endswith(".data"))
    ):
        return "profile"
    if top in ("photos", "photos1", "photos2") or name.endswith(".photo"):
        return "photo"
    if name == "map.data" and (
        top == "" or top.startswith("LOGS") or top == "stage_logs"
    ):
        return "rsp_map"
    if top == "outputs":
        return "astero_output"
    return "extras_output"


def _scan_case_dir(
    root: pathlib.Path,
) -> dict[str, tuple[ArtifactKind, pathlib.Path]]:
    found: dict[str, tuple[ArtifactKind, pathlib.Path]] = {}
    if not root.is_dir():
        return found
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        kind = classify_artifact_kind(rel)
        if kind is not None:
            found[rel] = (kind, path)
    return found


def discover_reference_artifacts(
    suite: str,
    case: str,
    ref_roots: Sequence[pathlib.Path],
) -> dict[str, tuple[ArtifactKind, pathlib.Path]]:
    """Discover reference non-history artifacts across ordered ``ref_roots``.

    Earlier roots take precedence on colliding relative paths so an explicit
    complete capture directory overlays partial reference bundles cleanly.
    """
    merged: dict[str, tuple[ArtifactKind, pathlib.Path]] = {}
    for root in ref_roots:
        for cand in (root / "runs" / suite / case, root / suite / case):
            if not cand.is_dir():
                continue
            for rel, item in _scan_case_dir(cand).items():
                merged.setdefault(rel, item)
    return merged


def has_reference_manifest(
    suite: str,
    case: str,
    ref_roots: Sequence[pathlib.Path],
) -> bool:
    """Return whether any reference root holds ``artifacts_manifest.json``."""
    for root in ref_roots:
        for cand in (root / "runs" / suite / case, root / suite / case):
            if (cand / "artifacts_manifest.json").is_file():
                return True
    return False


def discover_run_artifacts(
    run_case_dir: pathlib.Path,
) -> dict[str, tuple[ArtifactKind, pathlib.Path]]:
    """Discover non-history artifacts produced under ``run_case_dir``."""
    return _scan_case_dir(run_case_dir)


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _first_diff_location(
    ref_bytes: bytes,
    run_bytes: bytes,
) -> tuple[int | None, int | None]:
    if ref_bytes == run_bytes:
        return None, None
    limit = min(len(ref_bytes), len(run_bytes))
    diff_idx = limit
    for idx in range(limit):
        if ref_bytes[idx] != run_bytes[idx]:
            diff_idx = idx
            break
    prefix = ref_bytes[:diff_idx]
    if b"\x00" in prefix:
        return diff_idx, None
    return diff_idx, prefix.count(b"\n") + 1


def _strip_mod_metadata_lines(text: str) -> str:
    kept: list[str] = []
    for line in text.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("!"):
            continue
        if stripped.startswith("year_month_day_when_created"):
            continue
        kept.append(line)
    return "\n".join(kept)


def _mod_diff_detail(ref_bytes: bytes, run_bytes: bytes) -> str:
    try:
        m_ref = _mod_parser.parse_mod(
            ref_bytes.decode("utf-8", errors="strict"), raw_bytes=ref_bytes
        )
        m_run = _mod_parser.parse_mod(
            run_bytes.decode("utf-8", errors="strict"), raw_bytes=run_bytes
        )
        comp = _mod_diff.compare_mods(m_ref, m_run)
    except (UnicodeDecodeError, _mod_types.ModParseError) as exc:
        return f"mod parse failed: {exc}"
    if comp.values_bit_identical:
        return "values_bit_identical=True (formatting/header differs)"
    parts: list[str] = []
    if comp.file_type_flag_diffs:
        parts.append(f"flags={','.join(comp.file_type_flag_diffs)}")
    if comp.header_diff.value_diffs:
        first_h = comp.header_diff.value_diffs[0]
        parts.append(f"hdr:{first_h.key}(ulp={first_h.ulps})")
    if comp.zones_diff.first_diff is not None:
        zd = comp.zones_diff.first_diff
        parts.append(f"zone{zd.zone}:{zd.column}(ulp={zd.ulps})")
    elif comp.zones_diff.has_structural_diff:
        parts.append(f"nz:{comp.zones_diff.nz_a}vs{comp.zones_diff.nz_b}")
    if (
        not parts
        and comp.previous_diff.present_a != comp.previous_diff.present_b
    ):
        parts.append("previous_model_presence_differs")
    return "; ".join(parts) if parts else "values_bit_identical=False"


def _is_profile_metadata_only(ref_text: str, run_text: str) -> bool:
    ref_lines = ref_text.splitlines()
    run_lines = run_text.splitlines()
    if len(ref_lines) < 7 or len(run_lines) < 7:
        return False
    if ref_lines[0] != run_lines[0] or ref_lines[3:] != run_lines[3:]:
        return False
    rk = ref_lines[1].split()
    rv = ref_lines[2].split()
    uk = run_lines[1].split()
    uv = run_lines[2].split()
    if len(rk) != len(rv) or len(uk) != len(uv) or rk != uk:
        return False
    for key, val_r, val_u in zip(rk, rv, uv, strict=True):
        if key in _VOLATILE_PROFILE_HEADER_KEYS:
            continue
        if val_r != val_u:
            return False
    return True


def _header_fields(line: str) -> list[str] | None:
    """Split a header value line into fields, each with its leading blanks.

    Concatenating the fields gives the line back, so comparing fields
    compares the layout too. ``None`` when the line has trailing text after
    its last token that is not blank.
    """
    fields: list[str] = []
    pos = 0
    for match in _HEADER_TOKEN_RE.finditer(line):
        fields.append(line[pos : match.end()])
        pos = match.end()
    if line[pos:].strip():
        return None
    if fields:
        fields[-1] += line[pos:]
    return fields


def provenance_skips(
    ref_bytes: bytes,
    run_bytes: bytes,
    ignored_keys: Collection[str],
) -> tuple[str, ...] | None:
    """Return the header fields whose values alone make two files differ.

    A line that differs must be a header value line: the line before it is
    identical in both files and names its fields. Within it, a field named
    in ``ignored_keys`` may hold a different value of the same width
    (MESA's fixed-width layout); every other field, and every other line,
    must match byte for byte.

    Returns:
        The skipped field names, sorted, or ``None`` when the files differ
        anywhere else (or are not text).
    """
    if not ignored_keys:
        return None
    try:
        ref_lines = ref_bytes.decode("utf-8", errors="strict").split("\n")
        run_lines = run_bytes.decode("utf-8", errors="strict").split("\n")
    except UnicodeDecodeError:
        return None
    if len(ref_lines) != len(run_lines):
        return None
    skipped: set[str] = set()
    for idx, (ref_line, run_line) in enumerate(
        zip(ref_lines, run_lines, strict=True)
    ):
        if ref_line == run_line:
            continue
        if idx == 0 or ref_lines[idx - 1] != run_lines[idx - 1]:
            return None
        names = ref_lines[idx - 1].split()
        ref_fields = _header_fields(ref_line)
        run_fields = _header_fields(run_line)
        if (
            ref_fields is None
            or run_fields is None
            or not len(names) == len(ref_fields) == len(run_fields)
        ):
            return None
        for name, ref_f, run_f in zip(
            names, ref_fields, run_fields, strict=True
        ):
            if ref_f == run_f:
                continue
            if name not in ignored_keys or len(ref_f) != len(run_f):
                return None
            skipped.add(name)
    return tuple(sorted(skipped)) if skipped else None


def _categorize_file_diff(
    kind: ArtifactKind,
    ref_bytes: bytes,
    run_bytes: bytes,
    *,
    relpath: str = "",
    masks: Sequence[_masks.ArtifactMask] = (),
    case: str | None = None,
) -> tuple[str, str]:
    if kind == "photo":
        if run_bytes.startswith(_PHOTO_MAGIC_PREFIXES) and not (
            ref_bytes.startswith(_PHOTO_MAGIC_PREFIXES)
        ):
            return (
                "format_mismatch",
                "SPYRES FMPHOTO2 binary vs MESA unformatted Fortran photo",
            )
        return "data_differs", ""

    if kind == "mod":
        try:
            ref_text = ref_bytes.decode("utf-8", errors="strict")
            run_text = run_bytes.decode("utf-8", errors="strict")
        except UnicodeDecodeError:
            return "data_differs", "non-utf8 .mod payload"
        if _strip_mod_metadata_lines(ref_text) == _strip_mod_metadata_lines(
            run_text
        ):
            return (
                "metadata_header_only",
                "only header comments or creation date differ",
            )
        return "data_differs", _mod_diff_detail(ref_bytes, run_bytes)

    cmp_run_bytes = run_bytes
    if relpath and masks:
        applied = _masks.apply_text_table_masks(
            relpath, ref_bytes, run_bytes, masks, case=case
        )
        if applied is not None:
            cmp_run_bytes = applied[0]

    # Profiles, and any other declared artifact written in MESA's profile or
    # history layout (column numbers, header names, header values, blank,
    # column numbers, column names, rows), such as an extras
    # final_profile.data: only the provenance header values may differ.
    try:
        ref_text = ref_bytes.decode("utf-8", errors="strict")
        run_text = cmp_run_bytes.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        detail = "non-utf8 profile payload" if kind == "profile" else ""
        return "data_differs", detail
    if _is_profile_metadata_only(ref_text, run_text):
        return (
            "metadata_header_only",
            "only compiler/SDK/math_backend/date header metadata differs",
        )
    return "data_differs", ""


@dataclasses.dataclass(frozen=True)
class FileArtifactComparison:
    """Comparison outcome for a single declared non-history artifact file."""

    relpath: str
    kind: ArtifactKind
    status: Literal[
        "identical", "differs", "missing_run_file", "extra_run_file"
    ]
    diff_category: str
    byte_identical: bool
    ref_bytes: int | None = None
    run_bytes: int | None = None
    ref_sha256: str | None = None
    run_sha256: str | None = None
    first_diff_byte: int | None = None
    first_diff_line: int | None = None
    detail: str = ""
    skipped: tuple[str, ...] = ()
    stale_masks: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize this file comparison entry into JSON types."""
        return {
            "relpath": self.relpath,
            "kind": self.kind,
            "status": self.status,
            "diff_category": self.diff_category,
            "byte_identical": self.byte_identical,
            "ref_bytes": self.ref_bytes,
            "run_bytes": self.run_bytes,
            "ref_sha256": self.ref_sha256,
            "run_sha256": self.run_sha256,
            "first_diff_byte": self.first_diff_byte,
            "first_diff_line": self.first_diff_line,
            "detail": self.detail,
            "skipped": list(self.skipped),
            "stale_masks": list(self.stale_masks),
        }


@dataclasses.dataclass(frozen=True)
class CaseArtifactsComparison:
    """Aggregated non-history byte comparisons for one test-suite case.

    ``byte_identical`` is ``True`` when every declared artifact matched,
    counting files identical only with the declared skips; those files are
    listed by :attr:`skipped_files` and in the case table.
    """

    suite: str
    case: str
    status: Literal["ok", "differs", "no_reference"]
    byte_identical: bool
    total_ref_files: int
    total_run_files: int
    identical_files: int
    differing_files: int
    missing_run_files: int
    extra_run_files: int
    covered_kinds: tuple[str, ...]
    files: tuple[FileArtifactComparison, ...]
    unreferenced_run_files: tuple[FileArtifactComparison, ...] = ()
    counts_by_kind: dict[str, dict[str, int]] = dataclasses.field(
        default_factory=dict
    )
    error: str = ""
    skipped_file_count: int | None = None
    applied_skips: tuple[str, ...] = ()
    stale_masks: tuple[str, ...] = ()
    slimmed: bool = False

    @property
    def skipped_files(self) -> tuple[FileArtifactComparison, ...]:
        """Files that matched only with provenance fields or masks skipped."""
        return tuple(f for f in self.files if f.skipped)

    @property
    def identical_with_skips_count(self) -> int:
        """Count of files identical only with provenance or mask skips."""
        if self.skipped_file_count is not None:
            return self.skipped_file_count
        return len(self.skipped_files)

    @property
    def effective_applied_skips(self) -> tuple[str, ...]:
        """Sorted skip tags applied on files identical under skips."""
        if self.applied_skips or self.slimmed:
            return self.applied_skips
        return tuple(sorted({s for f in self.skipped_files for s in f.skipped}))

    @property
    def ok(self) -> bool:
        """Return True iff every declared artifact matched.

        A file matches when it is byte-identical or identical with the
        declared skips (provenance header values, ``artifact_masks.toml``).
        """
        return (
            self.status == "ok"
            and self.differing_files == 0
            and self.missing_run_files == 0
            and self.extra_run_files == 0
        )

    def first_failure_summary(self) -> str:
        """Return a concise one-line description of the first mismatch."""
        for fcomp in self.files:
            if fcomp.status != "identical":
                loc = (
                    f" @ byte {fcomp.first_diff_byte}"
                    if fcomp.first_diff_byte is not None
                    else ""
                )
                extra = f" ({fcomp.detail})" if fcomp.detail else ""
                return (
                    f"{fcomp.relpath} [{fcomp.kind}]: "
                    f"{fcomp.diff_category}{loc}{extra}"
                )
        return self.error

    def to_dict(self) -> dict[str, Any]:
        """Serialize this case artifact comparison into JSON types."""
        out: dict[str, Any] = {
            "suite": self.suite,
            "case": self.case,
            "status": self.status,
            "byte_identical": self.byte_identical,
            "total_ref_files": self.total_ref_files,
            "total_run_files": self.total_run_files,
            "identical_files": self.identical_files,
            "differing_files": self.differing_files,
            "missing_run_files": self.missing_run_files,
            "extra_run_files": self.extra_run_files,
            "covered_kinds": list(self.covered_kinds),
            "counts_by_kind": self.counts_by_kind,
            "files": [f.to_dict() for f in self.files],
            "unreferenced_run_files": [
                f.to_dict() for f in self.unreferenced_run_files
            ],
            "error": self.error,
            "stale_masks": list(self.stale_masks),
        }
        if self.slimmed:
            out["slimmed"] = True
        if self.skipped_file_count is not None:
            out["skipped_file_count"] = self.skipped_file_count
        if self.applied_skips:
            out["applied_skips"] = list(self.applied_skips)
        return out


def slim_comparison(comp: CaseArtifactsComparison) -> CaseArtifactsComparison:
    """Return a copy omitting identical per-file entries for baseline JSON."""
    kept = tuple(f for f in comp.files if f.status != "identical")
    return dataclasses.replace(
        comp,
        files=kept,
        skipped_file_count=comp.identical_with_skips_count,
        applied_skips=comp.effective_applied_skips,
        slimmed=True,
    )


def _match_with_skips(
    rel: str,
    kind: ArtifactKind,
    ref_raw: bytes,
    run_raw: bytes,
    ignored_header_keys: Collection[str],
    masks: Sequence[_masks.ArtifactMask],
    *,
    case: str | None = None,
) -> tuple[tuple[str, ...], str]:
    """Return the declared skips under which two differing files match.

    Composes ``mesa_text_table`` cell masks with ``provenance_skips`` so
    tables differing only in masked body cells and ignored header provenance
    pass and record both skip classes.

    Returns:
        ``(skips, detail)``: each skip is ``provenance:<field>`` or
        ``mask:<id>``, and ``detail`` also gives the number of masked
        words or cells that differed. Empty skips mean the files differ
        even with every declared skip.
    """
    patched_run = run_raw
    text_hidden: dict[str, int] = {}
    applied = _masks.apply_text_table_masks(
        rel, ref_raw, run_raw, masks, case=case
    )
    if applied is not None:
        patched_run, text_hidden = applied
        if patched_run == ref_raw and text_hidden:
            return (
                tuple(f"mask:{mid}" for mid in text_hidden),
                "skipped "
                + ", ".join(
                    f"mask:{mid} ({n} cells)" for mid, n in text_hidden.items()
                ),
            )
    if not text_hidden:
        hidden = _masks.equal_under_masks(
            rel, ref_raw, run_raw, masks, case=case
        )
        if hidden:
            return (
                tuple(f"mask:{mid}" for mid in hidden),
                "skipped "
                + ", ".join(
                    f"mask:{mid} ({n} words)" for mid, n in hidden.items()
                ),
            )
    if kind in ("photo", "mod"):
        return (), ""
    fields = provenance_skips(ref_raw, patched_run, ignored_header_keys)
    if not fields:
        return (), ""
    skips = tuple(
        [
            *(f"mask:{mid}" for mid in text_hidden),
            *(f"provenance:{name}" for name in fields),
        ]
    )
    parts = [
        *(f"mask:{mid} ({n} cells)" for mid, n in text_hidden.items()),
        *(f"provenance:{name}" for name in fields),
    ]
    return skips, "skipped " + ", ".join(parts)


def _compare_artifact_maps(
    suite: str,
    case: str,
    ref_map: Mapping[str, tuple[ArtifactKind, pathlib.Path]],
    run_map: Mapping[str, tuple[ArtifactKind, pathlib.Path]],
    *,
    ref_manifest: bool,
    no_ref_if_empty: bool,
    ignored_header_keys: Collection[str],
    masks: Sequence[_masks.ArtifactMask],
) -> CaseArtifactsComparison:
    covered_kinds = tuple(sorted({kind for kind, _ in ref_map.values()}))
    covered_set = set(covered_kinds)

    files: list[FileArtifactComparison] = []
    unref: list[FileArtifactComparison] = []
    used_case_masks: set[str] = set()
    stale_candidate_masks: set[str] = set()
    blocked_stale_masks: set[str] = set()
    case_key = f"{suite}/{case}"
    kind_counts: dict[str, dict[str, int]] = collections.defaultdict(
        lambda: {
            "ref_files": 0,
            "identical": 0,
            "differs": 0,
            "missing_run_file": 0,
            "extra_run_file": 0,
            "unreferenced_run_file": 0,
        }
    )

    for rel in sorted(ref_map):
        kind, ref_path = ref_map[rel]
        ref_raw = ref_path.read_bytes()
        ref_sha = _sha256_hex(ref_raw)
        kind_counts[kind]["ref_files"] += 1

        if rel not in run_map:
            if masks:
                blocked_stale_masks.update(
                    m.mask_id for m in masks if m.applies_to(rel, case=case_key)
                )
            kind_counts[kind]["missing_run_file"] += 1
            files.append(
                FileArtifactComparison(
                    relpath=rel,
                    kind=kind,
                    status="missing_run_file",
                    diff_category="missing_run_file",
                    byte_identical=False,
                    ref_bytes=len(ref_raw),
                    ref_sha256=ref_sha,
                )
            )
            continue

        _, run_path = run_map[rel]
        run_raw = run_path.read_bytes()
        run_sha = _sha256_hex(run_raw)
        applicable = (
            set(
                _masks.applicable_masks(
                    rel, ref_raw, run_raw, masks, case=case_key
                )
            )
            if masks
            else set()
        )
        if ref_raw == run_raw:
            file_stale = tuple(sorted(applicable))
            stale_candidate_masks.update(applicable)
            kind_counts[kind]["identical"] += 1
            files.append(
                FileArtifactComparison(
                    relpath=rel,
                    kind=kind,
                    status="identical",
                    diff_category="identical",
                    byte_identical=True,
                    ref_bytes=len(ref_raw),
                    run_bytes=len(run_raw),
                    ref_sha256=ref_sha,
                    run_sha256=run_sha,
                    stale_masks=file_stale,
                )
            )
            continue

        off, line_no = _first_diff_location(ref_raw, run_raw)
        skips, skip_detail = _match_with_skips(
            rel,
            kind,
            ref_raw,
            run_raw,
            ignored_header_keys,
            masks,
            case=case_key,
        )
        if skips:
            used_file_masks = {
                s.removeprefix("mask:") for s in skips if s.startswith("mask:")
            }
            used_case_masks.update(used_file_masks)
            file_stale = tuple(sorted(applicable - used_file_masks))
            stale_candidate_masks.update(file_stale)
            kind_counts[kind]["identical"] += 1
            files.append(
                FileArtifactComparison(
                    relpath=rel,
                    kind=kind,
                    status="identical",
                    diff_category="identical_with_skips",
                    byte_identical=False,
                    ref_bytes=len(ref_raw),
                    run_bytes=len(run_raw),
                    ref_sha256=ref_sha,
                    run_sha256=run_sha,
                    first_diff_byte=off,
                    first_diff_line=line_no,
                    detail=skip_detail,
                    skipped=skips,
                    stale_masks=file_stale,
                )
            )
            continue
        blocked_stale_masks.update(applicable)
        diff_cat, detail = _categorize_file_diff(
            kind,
            ref_raw,
            run_raw,
            relpath=rel,
            masks=masks,
            case=case_key,
        )
        kind_counts[kind]["differs"] += 1
        files.append(
            FileArtifactComparison(
                relpath=rel,
                kind=kind,
                status="differs",
                diff_category=diff_cat,
                byte_identical=False,
                ref_bytes=len(ref_raw),
                run_bytes=len(run_raw),
                ref_sha256=ref_sha,
                run_sha256=run_sha,
                first_diff_byte=off,
                first_diff_line=line_no,
                detail=detail,
            )
        )

    for rel in sorted(run_map):
        if rel in ref_map:
            continue
        kind, run_path = run_map[rel]
        run_raw = run_path.read_bytes()
        entry = FileArtifactComparison(
            relpath=rel,
            kind=kind,
            status="extra_run_file",
            diff_category="extra_run_file",
            byte_identical=False,
            run_bytes=len(run_raw),
            run_sha256=_sha256_hex(run_raw),
        )
        if ref_manifest or kind in covered_set:
            kind_counts[kind]["extra_run_file"] += 1
            files.append(entry)
        else:
            kind_counts[kind]["unreferenced_run_file"] += 1
            unref.append(entry)

    identical_n = sum(1 for f in files if f.status == "identical")
    differ_n = sum(1 for f in files if f.status == "differs")
    missing_n = sum(1 for f in files if f.status == "missing_run_file")
    extra_n = sum(1 for f in files if f.status == "extra_run_file")

    if no_ref_if_empty and not ref_manifest and not ref_map:
        status: Literal["ok", "differs", "no_reference"] = "no_reference"
        byte_ident = False
    elif differ_n == 0 and missing_n == 0 and extra_n == 0:
        status = "ok"
        byte_ident = True
    else:
        status = "differs"
        byte_ident = False

    err = ""
    if status == "differs":
        for f in files:
            if f.status != "identical":
                err = f"{f.relpath}: {f.diff_category}"
                if f.detail:
                    err += f" ({f.detail})"
                break

    case_stale = tuple(
        sorted(stale_candidate_masks - used_case_masks - blocked_stale_masks)
    )
    return CaseArtifactsComparison(
        suite=suite,
        case=case,
        status=status,
        byte_identical=byte_ident,
        total_ref_files=len(ref_map),
        total_run_files=len(run_map),
        identical_files=identical_n,
        differing_files=differ_n,
        missing_run_files=missing_n,
        extra_run_files=extra_n,
        covered_kinds=covered_kinds,
        files=tuple(files),
        unreferenced_run_files=tuple(unref),
        counts_by_kind=dict(sorted(kind_counts.items())),
        error=err,
        stale_masks=case_stale,
    )


def compare_case_artifacts(
    suite: str,
    case: str,
    ref_roots: Sequence[pathlib.Path],
    run_case_dir: pathlib.Path,
    *,
    ignored_header_keys: Collection[str] = _VOLATILE_PROFILE_HEADER_KEYS,
    masks: Sequence[_masks.ArtifactMask] = (),
) -> CaseArtifactsComparison:
    """Compare all non-history artifacts of ``suite/case`` byte for byte.

    Artifacts written by SPYRES whose kind has zero reference files in
    ``ref_roots`` are recorded in ``unreferenced_run_files`` rather than
    ``extra_run_files`` so incomplete reference bundles remain clearly
    separated from true extra-file mismatches.

    Args:
        suite: Test-suite name.
        case: Case name.
        ref_roots: Directories searched for the MESA reference artifacts.
        run_case_dir: The SPYRES run's case output directory.
        ignored_header_keys: Header fields whose values are skipped (the
            history comparison's provenance set); ``()`` compares every
            header value (``--strict-headers``).
        masks: Declared word masks (``artifact_masks.toml``).

    Returns:
        The per-file and per-case comparison.
    """
    ref_map = discover_reference_artifacts(suite, case, ref_roots)
    ref_manifest = has_reference_manifest(suite, case, ref_roots)
    run_map = discover_run_artifacts(run_case_dir)
    return _compare_artifact_maps(
        suite,
        case,
        ref_map,
        run_map,
        ref_manifest=ref_manifest,
        no_ref_if_empty=True,
        ignored_header_keys=ignored_header_keys,
        masks=masks,
    )


def compare_run_artifacts(
    ref_dir: pathlib.Path | str,
    run_dir: pathlib.Path | str,
    *,
    ignored_header_keys: Collection[str] = _VOLATILE_PROFILE_HEADER_KEYS,
    masks: Sequence[_masks.ArtifactMask] = (),
    suite: str = "user",
    case: str = "run",
) -> CaseArtifactsComparison:
    """Compare all non-history artifacts between two arbitrary run dirs.

    Unlike :func:`compare_case_artifacts`, this compares ``ref_dir`` and
    ``run_dir`` directly via ``_scan_case_dir`` without requiring a
    ``runs/<suite>/<case>`` directory layout or repository manifest.

    Args:
        ref_dir: Reference run output directory.
        run_dir: Candidate run output directory.
        ignored_header_keys: Header provenance keys ignored in text profile
            tables unless empty (``--strict-headers``).
        masks: Optional declared masks (default ``()``).
        suite: Optional suite label stored on the returned record.
        case: Optional case label stored on the returned record.

    Returns:
        The per-file and overall :class:`CaseArtifactsComparison`.

    Raises:
        FileNotFoundError: If ``ref_dir`` or ``run_dir`` is not a directory.
    """
    ref_root = pathlib.Path(ref_dir)
    run_root = pathlib.Path(run_dir)
    if not ref_root.is_dir():
        raise FileNotFoundError(
            f"missing reference artifacts directory: {ref_root}"
        )
    if not run_root.is_dir():
        raise FileNotFoundError(f"missing run artifacts directory: {run_root}")
    ref_map = _scan_case_dir(ref_root)
    run_map = _scan_case_dir(run_root)
    return _compare_artifact_maps(
        suite,
        case,
        ref_map,
        run_map,
        ref_manifest=True,
        no_ref_if_empty=False,
        ignored_header_keys=ignored_header_keys,
        masks=masks,
    )


def comparison_from_dict(raw: Mapping[str, Any]) -> CaseArtifactsComparison:
    """Rehydrate a :class:`CaseArtifactsComparison` from JSON data."""

    def _parse_files(
        items: Sequence[Mapping[str, Any]],
    ) -> tuple[FileArtifactComparison, ...]:
        out: list[FileArtifactComparison] = []
        for item in items:
            out.append(
                FileArtifactComparison(
                    relpath=str(item["relpath"]),
                    kind=item["kind"],
                    status=item["status"],
                    diff_category=str(item["diff_category"]),
                    byte_identical=bool(item["byte_identical"]),
                    ref_bytes=(
                        int(item["ref_bytes"])
                        if item.get("ref_bytes") is not None
                        else None
                    ),
                    run_bytes=(
                        int(item["run_bytes"])
                        if item.get("run_bytes") is not None
                        else None
                    ),
                    ref_sha256=(
                        str(item["ref_sha256"])
                        if item.get("ref_sha256") is not None
                        else None
                    ),
                    run_sha256=(
                        str(item["run_sha256"])
                        if item.get("run_sha256") is not None
                        else None
                    ),
                    first_diff_byte=(
                        int(item["first_diff_byte"])
                        if item.get("first_diff_byte") is not None
                        else None
                    ),
                    first_diff_line=(
                        int(item["first_diff_line"])
                        if item.get("first_diff_line") is not None
                        else None
                    ),
                    detail=str(item.get("detail", "")),
                    skipped=tuple(str(s) for s in item.get("skipped", ())),
                    stale_masks=tuple(
                        str(s) for s in item.get("stale_masks", ())
                    ),
                )
            )
        return tuple(out)

    raw_skip_cnt = raw.get("skipped_file_count")
    return CaseArtifactsComparison(
        suite=str(raw["suite"]),
        case=str(raw["case"]),
        status=raw["status"],
        byte_identical=bool(raw["byte_identical"]),
        total_ref_files=int(raw["total_ref_files"]),
        total_run_files=int(raw["total_run_files"]),
        identical_files=int(raw["identical_files"]),
        differing_files=int(raw["differing_files"]),
        missing_run_files=int(raw["missing_run_files"]),
        extra_run_files=int(raw["extra_run_files"]),
        covered_kinds=tuple(str(k) for k in raw.get("covered_kinds", ())),
        files=_parse_files(raw.get("files", ())),
        unreferenced_run_files=_parse_files(
            raw.get("unreferenced_run_files", ())
        ),
        counts_by_kind={
            str(k): {str(sk): int(sv) for sk, sv in v.items()}
            for k, v in dict(raw.get("counts_by_kind", {})).items()
        },
        error=str(raw.get("error", "")),
        skipped_file_count=(
            int(raw_skip_cnt) if raw_skip_cnt is not None else None
        ),
        applied_skips=tuple(str(s) for s in raw.get("applied_skips", ())),
        stale_masks=tuple(str(s) for s in raw.get("stale_masks", ())),
        slimmed=bool(raw.get("slimmed", False)),
    )


def aggregate_artifact_counts(
    comparisons: Sequence[CaseArtifactsComparison],
) -> dict[str, Any]:
    """Summarize case and file discrepancy counts across ``comparisons``."""
    cases_ok = sum(1 for c in comparisons if c.status == "ok")
    cases_diff = sum(1 for c in comparisons if c.status == "differs")
    cases_noref = sum(1 for c in comparisons if c.status == "no_reference")

    by_kind: dict[str, dict[str, Any]] = {}
    for comp in comparisons:
        kind_has_ref: set[str] = set()
        kind_differs: set[str] = set()
        kind_cats: dict[str, collections.Counter[str]] = (
            collections.defaultdict(collections.Counter)
        )
        for f in comp.files:
            entry = by_kind.setdefault(
                f.kind,
                {
                    "cases_with_ref": 0,
                    "cases_differing": 0,
                    "ref_files": 0,
                    "identical": 0,
                    "differs": 0,
                    "missing_run_file": 0,
                    "extra_run_file": 0,
                    "unreferenced_run_file": 0,
                    "categories": collections.Counter(),
                },
            )
            if f.status != "extra_run_file":
                kind_has_ref.add(f.kind)
            if f.status != "identical":
                kind_differs.add(f.kind)
                kind_cats[f.kind][f.diff_category] += 1
        for k, counts in comp.counts_by_kind.items():
            entry = by_kind.setdefault(
                k,
                {
                    "cases_with_ref": 0,
                    "cases_differing": 0,
                    "ref_files": 0,
                    "identical": 0,
                    "differs": 0,
                    "missing_run_file": 0,
                    "extra_run_file": 0,
                    "unreferenced_run_file": 0,
                    "categories": collections.Counter(),
                },
            )
            for field in (
                "ref_files",
                "identical",
                "differs",
                "missing_run_file",
                "extra_run_file",
                "unreferenced_run_file",
            ):
                entry[field] += int(counts.get(field, 0))
            if int(counts.get("ref_files", 0)) > 0:
                kind_has_ref.add(k)
            if any(
                int(counts.get(fld, 0)) > 0
                for fld in ("differs", "missing_run_file", "extra_run_file")
            ):
                kind_differs.add(k)
            entry["categories"].update(kind_cats.get(k, {}))
        for k in kind_has_ref:
            by_kind[k]["cases_with_ref"] += 1
        for k in kind_differs:
            by_kind[k]["cases_differing"] += 1

    serial_by_kind = {
        k: {
            **{fk: fv for fk, fv in v.items() if fk != "categories"},
            "categories": dict(sorted(v["categories"].items())),
        }
        for k, v in sorted(by_kind.items())
    }
    used_masks = {
        s.removeprefix("mask:")
        for c in comparisons
        for s in c.effective_applied_skips
        if s.startswith("mask:")
    }
    stale_by_case = {
        f"{c.suite}/{c.case}": remaining
        for c in comparisons
        if (remaining := [m for m in c.stale_masks if m not in used_masks])
    }
    stale_masks = sorted(
        {m for c in comparisons for m in c.stale_masks} - used_masks
    )
    return {
        "cases_checked": len(comparisons),
        "cases_ok": cases_ok,
        "cases_differing": cases_diff,
        "cases_no_reference": cases_noref,
        "files_total_ref": sum(c.total_ref_files for c in comparisons),
        "files_identical": sum(c.identical_files for c in comparisons),
        "files_identical_with_skips": sum(
            c.identical_with_skips_count for c in comparisons
        ),
        "files_differing": sum(c.differing_files for c in comparisons),
        "files_missing_run": sum(c.missing_run_files for c in comparisons),
        "files_extra_run": sum(c.extra_run_files for c in comparisons),
        "files_unreferenced_run": sum(
            len(c.unreferenced_run_files) for c in comparisons
        ),
        "stale_masks": stale_masks,
        "stale_masks_by_case": stale_by_case,
        "by_kind": serial_by_kind,
    }
