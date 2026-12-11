# SPDX-License-Identifier: GPL-3.0-or-later
"""Progress dashboard generator, manifest gate, and CLI (`#174`, `#1179`).

Orchestrates collection across ``benchmarks/dashboard/port_manifest.toml``,
repository source counts, ``benchmarks/history_harness/``, control defaults,
``cargo llvm-cov`` and ``pytest --cov`` summaries, ``#[ignore]``/``xfail``
annotations, GitHub issue/PR snapshots, and merge history, and renders the
documentation-site files: ``benchmarks/progress-dashboard.md``, the
``dashboard.json`` data file, shields.io badge endpoints, and the status
summary on the site's home page. These are generated when the site is built
(``scripts/docs/mkdocs_hooks.py``) and are not committed.

The merge-by-merge headline history lives on the ``dashboard-data`` branch
(``history.tsv``), which only the post-merge workflow writes, so pull
requests never touch it.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
from typing import Any

from spyres.data import fetch
from spyres.testing.dashboard import (
    _collect,
    _coverage,
    _github,
    _overview,
    _render,
)
from spyres.testing.harness import case_manifest
from spyres.testing.inventory import port_manifest, routine_gate, test_taxonomy

HISTORY_BRANCH = "dashboard-data"
HISTORY_FILE = "history.tsv"
LOCAL_HISTORY_REL = pathlib.PurePosixPath("benchmarks/dashboard/history.tsv")

HISTORY_HEADER = (
    "date_utc\tcommit\tevent\tengine_ported_pct\tall_mesa_checked_pct\t"
    "cases_passing\trust_cov_pct\tpython_cov_pct\tclosed_140\ttotal_140\t"
    "deferred_169"
)


def load_history_tsv(history_path: pathlib.Path) -> list[dict[str, str]]:
    """Read merge-by-merge headline rows from ``history.tsv``.

    Args:
        history_path: Path to ``benchmarks/dashboard/history.tsv``.

    Returns:
        Ordered list of row dictionaries keyed by ``HISTORY_HEADER`` columns.
    """
    if not history_path.is_file():
        return []
    return parse_history_tsv(history_path.read_text(encoding="utf-8"))


def parse_history_tsv(text: str) -> list[dict[str, str]]:
    """Parse headline history rows from ``history.tsv`` text.

    Args:
        text: File contents; ``#`` lines are comments.

    Returns:
        Ordered list of row dictionaries keyed by ``HISTORY_HEADER`` columns.
    """
    lines = [
        ln for ln in text.splitlines() if ln.strip() and not ln.startswith("#")
    ]
    if not lines:
        return []
    cols = lines[0].split("\t")
    return [
        dict(zip(cols, vals, strict=True))
        for raw in lines[1:]
        if len(vals := raw.split("\t")) == len(cols)
    ]


def load_published_history(repo_root: pathlib.Path) -> list[dict[str, str]]:
    """Read the headline history for a site build.

    A local ``benchmarks/dashboard/history.tsv`` (git-ignored) takes
    precedence, so a contributor can preview edits; otherwise the file is
    read from ``origin/dashboard-data``.

    Args:
        repo_root: Repository checkout root directory.

    Returns:
        Ordered history rows.

    Raises:
        FileNotFoundError: If neither source is available, so a site is
            never published with an empty history.
    """
    local = repo_root / LOCAL_HISTORY_REL
    if local.is_file():
        return load_history_tsv(local)
    ref = f"origin/{HISTORY_BRANCH}:{HISTORY_FILE}"
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "show", ref],
        check=False,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise FileNotFoundError(
            f"Cannot read {ref} ({proc.stderr.strip()}); run "
            f"`git fetch origin {HISTORY_BRANCH}` before building the site."
        )
    return parse_history_tsv(proc.stdout)


def build_dashboard_data(
    repo_root: pathlib.Path,
    mesa_dir: pathlib.Path | None = None,
    manifest: port_manifest.PortManifest | None = None,
    history: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Assemble the complete dashboard data dictionary from repository files.

    Args:
        repo_root: Root directory of the ``SPYRES`` repository checkout.
        mesa_dir: Optional MESA 26.4.1 ``mesa_test_inputs`` directory.
        manifest: Optional pre-loaded ``PortManifest`` instance.
        history: Headline history rows; defaults to the git-ignored local
            ``benchmarks/dashboard/history.tsv`` (empty when absent). Site
            builds pass `load_published_history`.

    Returns:
        JSON-serializable dictionary backing all Markdown and JSON outputs.
    """
    dash_dir = repo_root / "benchmarks" / "dashboard"
    loaded_manifest = (
        manifest
        if manifest is not None
        else port_manifest.load_port_manifest_from_repo(repo_root)
    )
    cov_data: dict[str, Any] = json.loads(
        (dash_dir / "coverage_summary.json").read_text(encoding="utf-8")
    )
    gh_data: dict[str, Any] = json.loads(
        (dash_dir / "github_snapshot.json").read_text(encoding="utf-8")
    )
    return {
        "schema_version": 1,
        "upstream_reference": {
            "version": loaded_manifest.upstream_version,
            "commit": loaded_manifest.upstream_commit,
            "archive_md5": loaded_manifest.archive_md5,
        },
        "module_coverage": _collect.collect_module_coverage(
            loaded_manifest, repo_root
        ),
        "numerics": _collect.collect_numerics_and_module_verification(
            repo_root
        ),
        "harness": _collect.collect_harness_summary(repo_root),
        "controls": _collect.collect_controls_summary(repo_root, mesa_dir),
        "coverage": cov_data,
        "skips": _collect.collect_ignored_and_skipped_tests(repo_root),
        "test_taxonomy": _collect.collect_test_taxonomy(
            repo_root, loaded_manifest
        ),
        "github": gh_data,
        "history": (
            history
            if history is not None
            else load_history_tsv(repo_root / LOCAL_HISTORY_REL)
        ),
    }


PROGRESS_PAGE_URI = "benchmarks/progress-dashboard.md"
DASHBOARD_JSON_URI = "benchmarks/dashboard.json"


def render_site_files(data: dict[str, Any]) -> dict[str, str]:
    """Render the generated documentation-site files.

    Args:
        data: ``build_dashboard_data`` dictionary.

    Returns:
        Mapping from site source path (relative to ``docs/``) to UTF-8
        contents: the progress page, ``dashboard.json``, and one shields.io
        endpoint file ``badges/<slug>.json`` per headline badge.
    """
    files = {
        PROGRESS_PAGE_URI: _render.render_docs_page(data),
        DASHBOARD_JSON_URI: json.dumps(data, indent=2) + "\n",
    }
    head = _render.summarize_headline(data)
    for slug, payload in _overview.badge_endpoints(data, head).items():
        files[f"badges/{slug}.json"] = json.dumps(payload, indent=2) + "\n"
    return files


def render_index_summary(index_text: str, data: dict[str, Any]) -> str:
    """Fill the status summary block of the site's home page.

    Args:
        index_text: Markdown of ``docs/index.md`` with the summary markers.
        data: ``build_dashboard_data`` dictionary.

    Returns:
        ``index_text`` with the marked block replaced by the live summary.
    """
    return _render.replace_marked_block(
        index_text,
        _render.render_docs_index_summary(data),
        _render.BEGIN_SUMMARY_MARKER,
        _render.END_SUMMARY_MARKER,
    )


def _git_show_text(repo_root: pathlib.Path, rev_path: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "show", rev_path],
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout


def _load_git_base_manifest(
    repo_root: pathlib.Path, base_ref: str
) -> tuple[port_manifest.PortManifest, frozenset[str]]:
    """Load base-ref ``port_manifest`` and changed paths vs ``base_ref``."""
    import tomllib

    mb_proc = subprocess.run(
        ["git", "-C", str(repo_root), "merge-base", base_ref, "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    merge_base = mb_proc.stdout.strip()
    diff_proc = subprocess.run(
        ["git", "-C", str(repo_root), "diff", "--name-only", merge_base],
        check=True,
        capture_output=True,
        text=True,
    )
    changed = frozenset(
        ln.strip() for ln in diff_proc.stdout.splitlines() if ln.strip()
    )
    tree_proc = subprocess.run(
        [
            "git",
            "-C",
            str(repo_root),
            "ls-tree",
            "-r",
            "-z",
            "--name-only",
            merge_base,
            "--",
            "benchmarks/dashboard/port_manifest",
        ],
        check=True,
        capture_output=True,
    )
    tree_paths = sorted(
        tok.decode("utf-8") for tok in tree_proc.stdout.split(b"\x00") if tok
    )
    if tree_paths:
        meta: dict[str, Any] | None = None
        entries: list[port_manifest.PortManifestEntry] = []
        seen: set[str] = set()
        for rel in tree_paths:
            if not rel.endswith(".toml"):
                raise ValueError(
                    f"{base_ref}:{rel}: unexpected non-TOML entry in "
                    "port_manifest/"
                )
            blob = _git_show_text(repo_root, f"{merge_base}:{rel}")
            if rel.endswith("/_metadata.toml"):
                raw_meta = tomllib.loads(blob)
                meta_tbl = raw_meta.get("metadata")
                if not isinstance(meta_tbl, dict):
                    raise ValueError(
                        f"{base_ref}:{rel}: missing [metadata] table"
                    )
                meta = meta_tbl
                continue
            # Translate pre-L28 base-ref blobs only during git-base diffing.
            blob = blob.replace(
                'status = "ported_unverified"',
                'status = "ported_unchecked"',
            )
            parsed = port_manifest.parse_port_manifest_entries_text(
                blob, f"{base_ref}:{rel}"
            )
            for entry in parsed:
                if entry.upstream_path in seen:
                    raise ValueError(
                        f"{base_ref}:{rel}: duplicate upstream_path "
                        f"{entry.upstream_path!r}"
                    )
                seen.add(entry.upstream_path)
                entries.append(entry)
        if meta is None or not entries:
            raise ValueError(
                f"{base_ref} ({merge_base}): incomplete benchmarks/dashboard/"
                "port_manifest/ tree"
            )
        entries.sort(key=lambda e: e.upstream_path)
        return (
            port_manifest.PortManifest(
                schema_version=int(meta.get("schema_version", 1)),
                upstream_version=str(meta.get("upstream_version", "")),
                upstream_commit=str(meta.get("upstream_commit", "")),
                archive_md5=str(meta.get("archive_md5", "")),
                entries=tuple(entries),
            ),
            changed,
        )

    show_proc = subprocess.run(
        [
            "git",
            "-C",
            str(repo_root),
            "show",
            f"{merge_base}:benchmarks/dashboard/port_manifest.toml",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if show_proc.returncode != 0:
        raise FileNotFoundError(
            f"{base_ref} ({merge_base}): missing both "
            "benchmarks/dashboard/port_manifest/ and "
            "benchmarks/dashboard/port_manifest.toml"
        )
    # Translate pre-L28 base-ref blobs only during git-base diffing; live
    # manifests strictly require ported_unchecked (PortStatus enforces it).
    base_text = show_proc.stdout.replace(
        'status = "ported_unverified"',
        'status = "ported_unchecked"',
    )
    base_m = port_manifest.parse_port_manifest_text(
        base_text, f"{base_ref}:benchmarks/dashboard/port_manifest.toml"
    )
    return base_m, changed


def verify_all_dashboard_invariants(
    repo_root: pathlib.Path,
    mesa_dir: pathlib.Path | None = None,
    base_ref: str | None = None,
) -> list[str]:
    """Run manifest, skip-link, taxonomy and routine-map checks.

    The dashboard is also rendered, so a rendering failure is reported; its
    output is not committed and so is not compared with anything
    (`#1179`).

    Args:
        repo_root: Repository checkout root directory.
        mesa_dir: Optional MESA 26.4.1 ``mesa_test_inputs`` directory.
        base_ref: Optional git base ref (e.g. ``origin/main``) for PR status
            promotion checks.

    Returns:
        List of validation error messages (empty when all checks pass).
    """
    dash_dir = repo_root / "benchmarks" / "dashboard"
    manifest = port_manifest.load_port_manifest_from_repo(repo_root)
    base_m: port_manifest.PortManifest | None = None
    changed: frozenset[str] | None = None
    if base_ref:
        base_m, changed = _load_git_base_manifest(repo_root, base_ref)

    errors = port_manifest.verify_port_manifest(
        manifest=manifest,
        repo_root=repo_root,
        mesa_dir=mesa_dir,
        baseline_harness_json=(
            repo_root
            / "benchmarks"
            / "history_harness"
            / "baseline_run_26_4_1.json"
        ),
        base_manifest=base_m,
        changed_paths=changed,
    )

    data = build_dashboard_data(repo_root, mesa_dir, manifest=manifest)
    render_site_files(data)

    for loc in data["skips"]["unlinked_locations"]:
        errors.append(f"{loc}: #[ignore]/xfail/skip lacks an #<issue> link")
    errors.extend(
        test_taxonomy.verify_test_taxonomy(
            repo_root,
            taxonomy_path=dash_dir / "test_taxonomy",
            manifest_path=dash_dir / "port_manifest",
        )
    )
    errors.extend(
        routine_gate.verify_routine_map(repo_root, manifest, mesa_dir)
    )
    return errors


def record_history_entry(
    repo_root: pathlib.Path,
    mesa_dir: pathlib.Path | None,
    date_utc: str,
    commit_short: str,
    event_label: str,
    history_path: pathlib.Path,
) -> None:
    """Append or update one merge headline line in ``history.tsv``.

    Args:
        repo_root: Repository checkout root directory.
        mesa_dir: Optional MESA 26.4.1 ``mesa_test_inputs`` directory.
        date_utc: ISO date ``YYYY-MM-DD`` in UTC.
        commit_short: Short git commit SHA.
        event_label: Short merge event label (e.g. ``PR #200 (#174)``).
        history_path: ``history.tsv`` to update, normally in a checkout of
            the ``dashboard-data`` branch.
    """
    data = build_dashboard_data(repo_root, mesa_dir)
    head = _render.summarize_headline(data)
    cov = data["coverage"]
    new_row = {
        "date_utc": date_utc,
        "commit": commit_short,
        "event": event_label,
        # Column names predate the routine table (#174); the values are now
        # the headline routine-line shares over the v0.1.0-scope modules.
        "engine_ported_pct": f"{head['in_scope_tot']['pct_full']:.1f}",
        "all_mesa_checked_pct": (
            f"{head['in_scope_tot']['pct_oracle_exact']:.1f}"
        ),
        "cases_passing": str(head["hh_tot"]["passing"]),
        "rust_cov_pct": f"{cov['rust']['overall']['percent']:.1f}",
        "python_cov_pct": f"{cov['python']['overall']['percent']:.1f}",
        "closed_140": str(head["closed_140"]),
        "total_140": str(head["total_140"]),
        "deferred_169": str(head["deferred_169_count"]),
    }

    existing = [
        r
        for r in load_history_tsv(history_path)
        if r.get("commit") != commit_short
    ]
    existing.append(new_row)
    cols = HISTORY_HEADER.split("\t")
    out_lines = [
        "# SPDX-License-Identifier: GPL-3.0-or-later",
        "# Headline progress history across merges to main (#174).",
        HISTORY_HEADER,
        *("\t".join(r[c] for c in cols) for r in existing),
    ]
    history_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")


def _resolve_mesa_dir(
    override: str | None, allow_missing: bool = False
) -> pathlib.Path | None:
    if override:
        resolved = pathlib.Path(override).resolve()
        if not resolved.is_dir():
            raise FileNotFoundError(
                f"--mesa-dir does not exist or is not a directory: {resolved}"
            )
        return resolved
    try:
        return fetch.resolve_mesa_test_inputs_dir()
    except FileNotFoundError:
        if allow_missing:
            return None
        raise


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="spyres dashboard",
        description="Generate and validate the progress dashboard (#174).",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)
    for cmd_name, help_txt in (
        ("render", "Write the site's dashboard files under docs/ to preview."),
        ("check", "Validate the port manifest and render the dashboard."),
        ("verify-manifest", "Validate port_manifest.toml schema and evidence."),
    ):
        p = sub.add_parser(cmd_name, help=help_txt)
        p.add_argument("--repo-root", type=pathlib.Path, default=None)
        p.add_argument("--mesa-dir", type=str, default=None)
        p.add_argument("--allow-missing-mesa-dir", action="store_true")
        if cmd_name in {"check", "verify-manifest"}:
            p.add_argument("--base-ref", type=str, default=None)

    p_gh = sub.add_parser(
        "sync-github", help="Refresh github_snapshot.json from the GitHub API."
    )
    p_gh.add_argument("--repo-root", type=pathlib.Path, default=None)
    p_gh.add_argument("--repo", type=str, default="joshspeagle/SPYRES")

    p_cov = sub.add_parser(
        "collect-coverage",
        help="Combine llvm-cov and pytest --cov JSON into summary.",
    )
    p_cov.add_argument("--repo-root", type=pathlib.Path, default=None)
    p_cov.add_argument("--rust-json", type=pathlib.Path, required=True)
    p_cov.add_argument("--python-json", type=pathlib.Path, required=True)
    p_cov.add_argument("--measured-commit", type=str, default=None)
    p_cov.add_argument("--measured-at-utc", type=str, default=None)

    p_hist = sub.add_parser(
        "record-history",
        help="Append or update a merge headline entry in history.tsv.",
    )
    p_hist.add_argument(
        "--history-file",
        type=pathlib.Path,
        required=True,
        help="history.tsv to update (a dashboard-data branch checkout).",
    )
    p_hist.add_argument("--repo-root", type=pathlib.Path, default=None)
    p_hist.add_argument("--mesa-dir", type=str, default=None)
    p_hist.add_argument("--allow-missing-mesa-dir", action="store_true")
    p_hist.add_argument("--date-utc", type=str, required=True)
    p_hist.add_argument("--commit", type=str, required=True)
    p_hist.add_argument("--event", type=str, required=True)
    return parser


def dashboard_main(argv: list[str] | None = None) -> int:
    """CLI entry point for ``spyres dashboard`` subcommands.

    Args:
        argv: Optional list of CLI arguments following ``dashboard``.

    Returns:
        Process exit code (``0`` on success, ``1`` on check failure).
    """
    ns = _build_cli_parser().parse_args(argv)
    repo_root = (
        ns.repo_root.resolve()
        if getattr(ns, "repo_root", None) is not None
        else case_manifest.repo_root()
    )

    if ns.subcommand == "sync-github":
        snap = repo_root / "benchmarks" / "dashboard" / "github_snapshot.json"
        _github.sync_github_snapshot(snap, repo=str(ns.repo))
        print(f"Updated {snap.relative_to(repo_root)}")
        return 0

    if ns.subcommand == "collect-coverage":
        out = repo_root / "benchmarks" / "dashboard" / "coverage_summary.json"
        _coverage.write_coverage_summary(
            ns.rust_json.resolve(),
            ns.python_json.resolve(),
            out,
            measured_at_utc=ns.measured_at_utc,
            measured_commit=ns.measured_commit,
        )
        print(f"Updated {out.relative_to(repo_root)}")
        return 0

    try:
        mesa_dir = _resolve_mesa_dir(
            getattr(ns, "mesa_dir", None),
            allow_missing=bool(getattr(ns, "allow_missing_mesa_dir", False)),
        )
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if ns.subcommand == "record-history":
        record_history_entry(
            repo_root,
            mesa_dir,
            ns.date_utc,
            ns.commit,
            ns.event,
            ns.history_file.resolve(),
        )
        print(f"Updated {ns.history_file}")
        return 0

    if ns.subcommand == "render":
        # Preview copies only; these paths are git-ignored (#1179).
        data = build_dashboard_data(repo_root, mesa_dir)
        for uri, text in render_site_files(data).items():
            path = repo_root / "docs" / uri
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
            print(f"Wrote {path.relative_to(repo_root)}")
        return 0

    if ns.subcommand == "verify-manifest":
        manifest = port_manifest.load_port_manifest_from_repo(repo_root)
        base_m, changed = (
            _load_git_base_manifest(repo_root, ns.base_ref)
            if ns.base_ref
            else (None, None)
        )
        errs = port_manifest.verify_port_manifest(
            manifest=manifest,
            repo_root=repo_root,
            mesa_dir=mesa_dir,
            baseline_harness_json=(
                repo_root
                / "benchmarks"
                / "history_harness"
                / "baseline_run_26_4_1.json"
            ),
            base_manifest=base_m,
            changed_paths=changed,
        )
        if errs:
            for e in errs:
                print(f"ERROR: {e}", file=sys.stderr)
            return 1
        print(
            f"Verified {len(manifest.entries)} port manifest entries cleanly."
        )
        return 0

    if ns.subcommand == "check":
        errs = verify_all_dashboard_invariants(
            repo_root=repo_root,
            mesa_dir=mesa_dir,
            base_ref=ns.base_ref,
        )
        if errs:
            for e in errs:
                print(f"ERROR: {e}", file=sys.stderr)
            return 1
        print("Port manifest is valid and the dashboard renders.")
        return 0

    return 2
