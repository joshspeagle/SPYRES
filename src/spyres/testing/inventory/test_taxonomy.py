# SPDX-License-Identifier: GPL-3.0-or-later
"""W4 test-suite verification, summary reporting, and CLI entrypoint."""

from __future__ import annotations

import argparse
import pathlib
import sys
from typing import Any

from spyres.testing.inventory import (
    _oracle_provenance,
    _routine_call_gate,
    port_manifest,
    taxonomy_scan,
    taxonomy_types,
)


def _collect_manifest_routine_meta(
    manifest: port_manifest.PortManifest,
) -> dict[str, tuple[str, str, str]]:
    """Return ``{"<upstream>::<routine>": (module, upstream, rust_target)}``."""
    routine_meta: dict[str, tuple[str, str, str]] = {}
    for entry in manifest.entries:
        for upstream_routine, rust_symbol in entry.routine_map:
            rid = f"{entry.upstream_path}::{upstream_routine}"
            routine_meta[rid] = (entry.module, upstream_routine, rust_symbol)
    return routine_meta


def _scan_rust_stripped(text: str) -> str:
    """Strip Rust comments and string literals for symbol inspection."""
    return taxonomy_scan._scan_rust_code(text, strip_strings=True)


def _verify_routine_claims(
    rec: taxonomy_types.TestFileRecord,
    full_path: pathlib.Path,
    repo_root: pathlib.Path,
    routine_meta: dict[str, tuple[str, str, str]],
    source_cache: dict[str, dict[str, _routine_call_gate.RustSymbolInfo]],
) -> list[str]:
    """Verify each `routine_map` claim against real call sites and imports."""
    errs: list[str] = []
    rust_ev: _routine_call_gate.RustCallEvidence | None = None
    py_ev: _routine_call_gate.PythonCallEvidence | None = None
    if full_path.is_file():
        if rec.language == "rust":
            code = taxonomy_scan._read_non_comment_code(
                full_path,
                strip_strings=True,
                strip_test_fn_names=True,
                include_rust_common=False,
            )
            rust_ev = _routine_call_gate.extract_rust_evidence(code)
        elif rec.language == "python":
            py_ev = _routine_call_gate.extract_python_evidence(full_path)
            if not py_ev.imports_rust:
                errs.append(
                    f"{rec.path}: Python test claiming Rust routines must "
                    "import `spyres._rust`"
                )

    for routine_id in rec.oracle_routines:
        meta = routine_meta.get(routine_id)
        if meta is None:
            errs.append(
                f"{rec.path}: routine {routine_id!r} not in "
                "port_manifest.toml routine_map"
            )
            continue
        allowed = _routine_call_gate.parse_target_symbols(meta[2])
        if rec.language == "rust" and rust_ev is not None:
            missing_crate, matched = (
                _routine_call_gate.check_rust_routine_claim(
                    rust_ev,
                    repo_root,
                    meta[0],
                    meta[2],
                    _scan_rust_stripped,
                    source_cache,
                )
            )
            if missing_crate is not None:
                errs.append(
                    f"{rec.path}: listed routine {routine_id!r} "
                    f"targets crate {missing_crate!r}, which is "
                    "not referenced in test code"
                )
            if not matched:
                errs.append(
                    f"{rec.path}: listed routine {routine_id!r} "
                    f"(expected call to one of {sorted(allowed)}) not "
                    "called in non-comment test code"
                )
        elif rec.language == "python" and py_ev is not None:
            if not (py_ev.called_syms & allowed):
                errs.append(
                    f"{rec.path}: listed routine {routine_id!r} "
                    f"(expected call to one of {sorted(allowed)}) not "
                    "called in non-comment test code"
                )
    return errs


def _has_restricted_oracle_token(rel_path: str) -> bool:
    """Return ``True`` if basename contains a restricted oracle word."""
    name_lower = pathlib.PurePosixPath(rel_path).name.lower()
    return any(
        tok in name_lower for tok in taxonomy_types.RESTRICTED_ORACLE_TOKENS
    )


def verify_test_taxonomy(
    repo_root: pathlib.Path,
    taxonomy_path: pathlib.Path | None = None,
    manifest_path: pathlib.Path | None = None,
) -> list[str]:
    """Verify bijection, provenance, mislabel tracking, and routine symbols.

    Args:
        repo_root: Repository root path.
        taxonomy_path: Override path to ``test_taxonomy.toml``.
        manifest_path: Override path to ``port_manifest.toml``.

    Returns:
        List of human-readable verification errors (empty when clean).
    """
    tax_p = taxonomy_path or (repo_root / taxonomy_types.DEFAULT_TAXONOMY_REL)
    if not taxonomy_types.has_test_taxonomy(tax_p):
        return [f"Missing test taxonomy manifest: {tax_p}"]

    taxonomy = taxonomy_types.load_test_taxonomy(tax_p)
    errors: list[str] = []

    if taxonomy.schema_version != 1:
        errors.append(
            f"{tax_p}: unsupported schema_version={taxonomy.schema_version}"
        )

    man_p = manifest_path or (
        repo_root / "benchmarks" / "dashboard" / "port_manifest.toml"
    )
    routine_meta: dict[str, tuple[str, str, str]] = {}
    if port_manifest.has_port_manifest(man_p):
        manifest = port_manifest.load_port_manifest(man_p)
        routine_meta = _collect_manifest_routine_meta(manifest)

    discovered = set(taxonomy_scan.discover_test_files(repo_root))
    seen: dict[str, int] = {}
    source_cache: dict[str, dict[str, _routine_call_gate.RustSymbolInfo]] = {}

    for rec in taxonomy.entries:
        seen[rec.path] = seen.get(rec.path, 0) + 1
        if rec.language not in taxonomy_types.VALID_LANGUAGES:
            errors.append(f"{rec.path}: invalid language {rec.language!r}")
        expected_lang: taxonomy_types.TestLanguage | None = None
        if rec.path.startswith("crates/") and rec.path.endswith(".rs"):
            expected_lang = "rust"
        elif rec.path.startswith("tests/") and rec.path.endswith(".py"):
            expected_lang = "python"
        if expected_lang is not None and rec.language != expected_lang:
            errors.append(
                f"{rec.path}: language {rec.language!r} mismatches path"
            )
        if rec.module not in taxonomy_types.VALID_MODULES:
            errors.append(f"{rec.path}: unknown module {rec.module!r}")
        if rec.kind not in taxonomy_types.VALID_KINDS:
            errors.append(f"{rec.path}: invalid kind {rec.kind!r}")

        full_path = repo_root / rec.path
        if rec.path in discovered and full_path.is_file():
            inline_kind, inline_err = taxonomy_scan.detect_inline_test_kind(
                full_path
            )
            if inline_err:
                errors.append(f"{rec.path}: {inline_err}")
            elif inline_kind is not None and inline_kind != rec.kind:
                errors.append(
                    f"{rec.path}: inline marker {inline_kind!r} disagrees "
                    f"with taxonomy kind {rec.kind!r}"
                )

            if rec.kind == "oracle":
                errors.extend(
                    taxonomy_scan.validate_oracle_provenance(
                        repo_root, rec, full_path
                    )
                )
                for oracle in rec.oracles:
                    errors.extend(
                        _oracle_provenance.structural_errors(rec.path, oracle)
                    )
            elif rec.oracles:
                errors.append(
                    f"{rec.path}: kind={rec.kind!r} cannot claim "
                    "oracle routines"
                )
        if rec.routines:
            errors.append(
                f"{rec.path}: the top-level `routines` list is retired; "
                "claim routines through [[tests.oracles]] entries that "
                "name their MESA reference (DECISIONS #80)"
            )
        if rec.kind == "oracle" or not _has_restricted_oracle_token(rec.path):
            if rec.mislabel_reason.strip():
                errors.append(
                    f"{rec.path}: unexpected mislabel_reason on non-mislabeled "
                    f"entry ({rec.kind!r})"
                )
        elif rec.path not in taxonomy_types.PARSER_UNIT_ALLOWLIST:
            if (
                not rec.mislabel_reason.strip()
                or not taxonomy_scan._ISSUE_RE.search(rec.mislabel_reason)
            ):
                errors.append(
                    f"{rec.path}: non-oracle filename uses restricted oracle "
                    "vocabulary and requires mislabel_reason citing #<issue>"
                )

        if routine_meta and rec.oracle_routines:
            errors.extend(
                _verify_routine_claims(
                    rec, full_path, repo_root, routine_meta, source_cache
                )
            )

    for dup_path, count in sorted(seen.items()):
        if count > 1:
            errors.append(f"{dup_path}: duplicate entry ({count}x)")

    manifest_paths = set(seen)
    for missing in sorted(discovered - manifest_paths):
        errors.append(
            f"{missing}: missing from {taxonomy_types.DEFAULT_TAXONOMY_REL} "
            "-- add a [[tests]] entry (oracle/invariant/regression) "
            "per DECISIONS #72"
        )
    for stale in sorted(manifest_paths - discovered):
        errors.append(
            f"{stale}: present in {taxonomy_types.DEFAULT_TAXONOMY_REL} "
            "but missing on disk -- remove or update its [[tests]] entry "
            "per DECISIONS #72"
        )

    return errors


def summarize_test_taxonomy(
    repo_root: pathlib.Path,
    taxonomy: taxonomy_types.TestTaxonomy,
    manifest: port_manifest.PortManifest | None = None,
) -> dict[str, Any]:
    """Compute file-level classification and listed routine oracle counts."""
    routine_meta: dict[str, tuple[str, str, str]] = {}
    if manifest is not None:
        routine_meta = _collect_manifest_routine_meta(manifest)

    by_kind_files: dict[str, int] = {k: 0 for k in taxonomy_types.VALID_KINDS}
    by_lang_files: dict[str, int] = {
        lang: 0 for lang in taxonomy_types.VALID_LANGUAGES
    }
    by_lang_tests: dict[str, int] = {
        lang: 0 for lang in taxonomy_types.VALID_LANGUAGES
    }
    mod_stats: dict[str, dict[str, Any]] = {
        mod: {
            "module": mod,
            "oracle_files": 0,
            "invariant_files": 0,
            "regression_files": 0,
            "total_files": 0,
            "total_tests": 0,
            "mislabeled_files": 0,
            "mapped_routines": 0,
            "listed_oracle_routines": 0,
            "listed_oracle_routines_pct": 0.0,
        }
        for mod in taxonomy_types.VALID_MODULES
    }
    listed_oracle_routines: set[str] = set()
    mislabeled: list[dict[str, str]] = []
    total_tests = 0

    for _rid, meta in routine_meta.items():
        mod = meta[0]
        if mod in mod_stats:
            mod_stats[mod]["mapped_routines"] += 1

    for rec in taxonomy.entries:
        full_path = repo_root / rec.path
        n_tests = (
            taxonomy_scan.count_tests_in_file(full_path)
            if full_path.is_file()
            else 0
        )
        total_tests += n_tests
        if rec.kind in by_kind_files:
            by_kind_files[rec.kind] += 1
        if rec.language in by_lang_files:
            by_lang_files[rec.language] += 1
            by_lang_tests[rec.language] += n_tests
        if rec.module in mod_stats:
            ms = mod_stats[rec.module]
            ms["total_files"] += 1
            ms["total_tests"] += n_tests
            ms[f"{rec.kind}_files"] += 1
            if rec.mislabel_reason.strip():
                ms["mislabeled_files"] += 1
        if rec.mislabel_reason.strip():
            mislabeled.append(
                {
                    "path": rec.path,
                    "kind": rec.kind,
                    "module": rec.module,
                    "mislabel_reason": rec.mislabel_reason,
                }
            )
        if rec.kind == "oracle":
            for rid in rec.oracle_routines:
                if not routine_meta or rid in routine_meta:
                    listed_oracle_routines.add(rid)

    for rid in listed_oracle_routines:
        cov_meta = routine_meta.get(rid)
        cov_mod = cov_meta[0] if cov_meta else None
        if cov_mod and cov_mod in mod_stats:
            mod_stats[cov_mod]["listed_oracle_routines"] += 1

    by_module: list[dict[str, Any]] = []
    for mod in taxonomy_types.VALID_MODULES:
        ms = mod_stats[mod]
        mapped = int(ms["mapped_routines"])
        listed = int(ms["listed_oracle_routines"])
        ms["listed_oracle_routines_pct"] = (
            round(100.0 * listed / mapped, 1) if mapped > 0 else 0.0
        )
        if int(ms["total_files"]) > 0 or mapped > 0:
            by_module.append(ms)

    mapped_total = len(routine_meta)
    listed_total = len(listed_oracle_routines)
    listed_pct = (
        round(100.0 * listed_total / mapped_total, 1)
        if mapped_total > 0
        else 0.0
    )

    return {
        "total_files": len(taxonomy.entries),
        "total_tests": total_tests,
        "by_kind": {
            k: {"files": by_kind_files[k]} for k in taxonomy_types.VALID_KINDS
        },
        "by_language": {
            lang: {"files": by_lang_files[lang], "tests": by_lang_tests[lang]}
            for lang in taxonomy_types.VALID_LANGUAGES
        },
        "mislabeled_count": len(mislabeled),
        "mislabeled_files": sorted(mislabeled, key=lambda x: x["path"]),
        "mapped_routines_total": mapped_total,
        "listed_oracle_routines_total": listed_total,
        "listed_oracle_routines_pct": listed_pct,
        "listed_oracle_routine_ids": sorted(listed_oracle_routines),
        "by_module": by_module,
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Verify W4 test-suite taxonomy and report file-level counts."
        )
    )
    parser.add_argument(
        "--repo-root",
        type=pathlib.Path,
        default=pathlib.Path("."),
        help="Repository root directory.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Fail non-zero if taxonomy verification finds any error.",
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Print test taxonomy file counts and listed routine summary.",
    )
    parser.add_argument(
        "--json-out",
        type=pathlib.Path,
        default=None,
        help="Optional JSON output path for the summary.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for W4 test-taxonomy verification and reporting."""
    args = _parse_args(argv)
    repo_root = args.repo_root.resolve()
    tax_path = repo_root / taxonomy_types.DEFAULT_TAXONOMY_REL
    man_path = repo_root / "benchmarks" / "dashboard" / "port_manifest.toml"

    errors: list[str] = []
    if args.check or not args.summary:
        errors = verify_test_taxonomy(repo_root, tax_path, man_path)
        if errors:
            for err in errors:
                print(f"ERROR: {err}", file=sys.stderr)
            if args.check:
                return 1

    if args.summary or args.json_out is not None:
        taxonomy = taxonomy_types.load_test_taxonomy(tax_path)
        manifest = (
            port_manifest.load_port_manifest(man_path)
            if port_manifest.has_port_manifest(man_path)
            else None
        )
        summary = summarize_test_taxonomy(repo_root, taxonomy, manifest)
        if args.json_out is not None:
            import json

            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(
                json.dumps(summary, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        if args.summary:
            bk = summary["by_kind"]
            print(
                f"Test taxonomy: {bk['oracle']['files']} oracle files, "
                f"{bk['invariant']['files']} invariant files, "
                f"{bk['regression']['files']} regression files "
                f"(out of {summary['total_files']} test files totaling "
                f"{summary['total_tests']:,} test functions); "
                f"mislabeled={summary['mislabeled_count']}; "
                f"routines with a listed oracle test="
                f"{summary['listed_oracle_routines_total']}/"
                f"{summary['mapped_routines_total']} "
                f"({summary['listed_oracle_routines_pct']:.1f}%)"
            )
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
