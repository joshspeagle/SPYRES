# SPDX-License-Identifier: GPL-3.0-or-later
"""Automated verification of public documentation, links, API directives, and
executable Python code blocks (`tests/dashboard_docs/test_docs_snippets.py`).
"""

from __future__ import annotations

import functools
import importlib
import importlib.util
import pathlib
import re
import sys
import textwrap
import tomllib
from typing import Any

import matplotlib
import matplotlib.pyplot as plt

from spyres.data import fetch

matplotlib.use("Agg")

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
DOCS_DIR = REPO_ROOT / "docs"
HOOKS_PATH = REPO_ROOT / "scripts" / "docs" / "mkdocs_hooks.py"


def _load_hooks() -> Any:
    spec = importlib.util.spec_from_file_location("mkdocs_hooks", HOOKS_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@functools.cache
def _generated_docs() -> dict[str, str]:
    """Site files the MkDocs hook generates at build time (`#1179`)."""
    files, _data = _load_hooks().render_generated_docs(REPO_ROOT)
    return dict(files)


EXPECTED_API_PAGES: tuple[str, ...] = (
    "index.md",
    "star.md",
    "binary.md",
    "astero.md",
    "eos.md",
    "opacity-atm-colors.md",
    "nuclear.md",
    "numerics.md",
    "io-plotting.md",
    "internal-testing-bench.md",
)

INTERNAL_REEXPORTED_HELPERS: frozenset[str] = frozenset(
    {
        "spyres.bench.bicub_fast",
        "spyres.bench.tdc_fast",
        "spyres.bench.tridiag_fast",
    }
)

# Experimental JAX and PCR submodules frozen pre-v0.5.0 (#166) and omitted
# from CPU user-facing API reference pages until autodiff parity work resumes.
DEFERRED_EXPERIMENTAL_SUBMODULES: frozenset[str] = frozenset(
    {
        "spyres.astero.jax_kernels",
        "spyres.binary.jax_jdot_tides",
        "spyres.binary.jax_kernels",
        "spyres.binary.jax_orbit_mdot",
        "spyres.kap.jax_co_lowt",
        "spyres.kap.jax_interp",
        "spyres.kap.jax_kernels",
        "spyres.kap.tables_co_lowt_jax",
        "spyres.kap.tables_jax",
        "spyres.mtx.pcr",
        "spyres.rates.jax_kernels",
        "spyres.rates.jax_screening",
        "spyres.star.jax_diffusion_rot",
        "spyres.star.jax_evolve",
        "spyres.star.jax_hydro_pulse",
        "spyres.star.jax_kernels",
        "spyres.star.jax_rsp",
        "spyres.star.jax_winds_mix",
    }
)


def _iter_user_facing_doc_files() -> list[pathlib.Path]:
    """Return user-facing markdown files across the documentation tree.

    Returns:
        Ordered list of user-facing markdown documentation paths.
    """
    files: list[pathlib.Path] = [
        DOCS_DIR / "index.md",
    ]
    for subdir in (
        "start",
        "concepts",
        "guides",
        "how-it-works",
        "reference/api",
        "benchmarks",
        "reference",
    ):
        files.extend(sorted((DOCS_DIR / subdir).glob("*.md")))
    return files


def test_mkdocs_nav_files_and_internal_links_resolve() -> None:
    """Every nav entry in mkdocs.yml and relative link in docs/ must resolve."""
    mkdocs_path = REPO_ROOT / "mkdocs.yml"
    mkdocs_text = mkdocs_path.read_text(encoding="utf-8")
    assert "\nnav:\n" in mkdocs_text
    nav_section = mkdocs_text.split("\nnav:\n", 1)[1]
    nav_entries = re.findall(
        r":\s+([a-zA-Z0-9_./-]+\.md)\s*$", nav_section, flags=re.MULTILINE
    )
    assert len(nav_entries) >= 53

    generated = _generated_docs()
    for ledger_uri in (
        "benchmarks/routine-table.md",
        "benchmarks/routine-table.json",
        "benchmarks/oracle-provenance.md",
        "benchmarks/oracle-provenance.json",
        "benchmarks/python-inventory.md",
        "benchmarks/python-inventory.json",
    ):
        assert generated.get(ledger_uri, "").strip(), ledger_uri
        assert ledger_uri in nav_entries or ledger_uri.endswith(".json")
    for rel_md in nav_entries:
        target_md = DOCS_DIR / rel_md
        assert target_md.is_file() or rel_md in generated, (
            f"Missing mkdocs.yml nav file: {rel_md}"
        )

    link_pattern = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
    fence_pattern = re.compile(r"```.*?```", flags=re.DOTALL)

    for md_path in sorted(DOCS_DIR.rglob("*.md")):
        raw_text = md_path.read_text(encoding="utf-8")
        prose_text = fence_pattern.sub("", raw_text)
        for match in link_pattern.findall(prose_text):
            target = match.strip().split()[0].split("#")[0]
            if not target or target.startswith(
                ("http://", "https://", "mailto:", "/")
            ):
                continue
            resolved = (md_path.parent / target).resolve()
            in_generated = (
                resolved.is_relative_to(DOCS_DIR)
                and resolved.relative_to(DOCS_DIR).as_posix() in generated
            )
            assert resolved.exists() or in_generated, (
                f"Broken relative link in {md_path.relative_to(REPO_ROOT)}: "
                f"{target!r}"
            )


def test_api_reference_covers_all_public_submodules() -> None:
    """All 10 API pages and ::: directives must import and cover src/."""
    api_dir = DOCS_DIR / "reference" / "api"
    for page_name in EXPECTED_API_PAGES:
        assert (api_dir / page_name).is_file(), f"Missing API page: {page_name}"

    directive_re = re.compile(
        r"^:::\s+(spyres[a-zA-Z0-9_.]*)", flags=re.MULTILINE
    )
    documented_modules: set[str] = set()
    for api_md in sorted(api_dir.glob("*.md")):
        text = api_md.read_text(encoding="utf-8")
        directives = directive_re.findall(text)
        assert directives, f"No ::: directives found in {api_md.name}"
        for mod_path in directives:
            mod = importlib.import_module(mod_path)
            assert mod is not None
            documented_modules.add(mod_path)

    src_pkg_root = REPO_ROOT / "src" / "spyres"
    for init_path in sorted(src_pkg_root.glob("*/__init__.py")):
        pkg_name = f"spyres.{init_path.parent.name}"
        assert any(
            mod == pkg_name or mod.startswith(f"{pkg_name}.")
            for mod in documented_modules
        ), (
            f"Public subpackage {pkg_name} has no ::: directive in "
            "docs/reference/api/*.md"
        )

    for py_path in sorted(src_pkg_root.rglob("*.py")):
        if py_path.name == "__init__.py" or py_path.name.startswith("_"):
            continue
        rel_parts = py_path.relative_to(REPO_ROOT / "src").with_suffix("").parts
        mod_name = ".".join(rel_parts)
        if (
            mod_name in INTERNAL_REEXPORTED_HELPERS
            or mod_name in DEFERRED_EXPERIMENTAL_SUBMODULES
        ):
            continue
        assert mod_name in documented_modules, (
            f"Public submodule {mod_name} is missing a '::: {mod_name}' "
            f"directive in docs/reference/api/*.md"
        )


def test_public_docs_prose_and_path_hygiene() -> None:
    """Docs, notes, and rules contain zero bad paths, GFM alerts, or em-dash."""
    forbidden_paths: tuple[str, ...] = (
        "/" + "home/",
        "/" + "mnt/d/",
        "/" + "tmp/",
        "." + "venvs/",
        "file" + "://",
        "speagle" + "-desktop",
    )
    claude_md = REPO_ROOT / "CLAUDE.md"
    agents_claude_md = REPO_ROOT / ".agents" / "rules" / "CLAUDE.md"
    claude_upkeep = REPO_ROOT / ".claude" / "rules" / "docs-upkeep.md"
    agents_upkeep = REPO_ROOT / ".agents" / "rules" / "docs-upkeep.md"
    claude_gov = (
        REPO_ROOT / ".claude" / "rules" / "verification-and-governance.md"
    )
    agents_gov = (
        REPO_ROOT / ".agents" / "rules" / "verification-and-governance.md"
    )
    rule_files: tuple[pathlib.Path, ...] = (
        claude_md,
        agents_claude_md,
        claude_upkeep,
        agents_upkeep,
        claude_gov,
        agents_gov,
    )
    for canonical, link in (
        (claude_md, agents_claude_md),
        (claude_upkeep, agents_upkeep),
        (claude_gov, agents_gov),
    ):
        assert link.is_symlink() and link.resolve() == canonical.resolve(), (
            f"{link.relative_to(REPO_ROOT)} must be a symlink to "
            f"{canonical.relative_to(REPO_ROOT)}; recreate the link with "
            "ln -s instead of copying the file"
        )
        assert canonical.read_text(encoding="utf-8") == link.read_text(
            encoding="utf-8"
        )

    root_prose_files: tuple[pathlib.Path, ...] = (
        REPO_ROOT / "README.md",
        REPO_ROOT / "CHANGELOG.md",
    )
    doc_files = sorted(DOCS_DIR.rglob("*.md"))
    gfm_alert_re = re.compile(
        r"^\s*>\s*\[!(?:NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]",
        flags=re.MULTILINE,
    )
    em_dash = "\u2014"
    all_checked_files = [*doc_files, *rule_files, *root_prose_files]
    for path in all_checked_files:
        assert path.is_file(), f"Expected file missing: {path}"
        text = path.read_text(encoding="utf-8")
        rel = path.relative_to(REPO_ROOT)
        for token in forbidden_paths:
            assert token not in text, (
                f"Forbidden machine-specific token {token!r} found in {rel}"
            )
        assert em_dash not in text, f"Prose em-dash found in {rel}"
    for doc_path in doc_files:
        doc_rel = doc_path.relative_to(REPO_ROOT)
        doc_text = doc_path.read_text(encoding="utf-8")
        assert not gfm_alert_re.search(doc_text), (
            f"Raw GFM alert callout found in {doc_rel}; use MkDocs `!!!` syntax"
        )


def test_docs_writing_structural_gates() -> None:
    """Enforce zero code in concepts, zero DECISIONS tags, and zero-copy."""
    py_fence_re = re.compile(r"^[ \t]*```python\b", flags=re.MULTILINE)
    concepts_dir = DOCS_DIR / "concepts"
    assert concepts_dir.is_dir()
    for concept_path in sorted(concepts_dir.glob("*.md")):
        text = concept_path.read_text(encoding="utf-8")
        assert not py_fence_re.search(text), (
            f"Concept page must stay code-free: "
            f"{concept_path.relative_to(REPO_ROOT)}"
        )

    decisions_re = re.compile(r"DECISIONS?\s*#\d+")
    no_decisions_paths: list[pathlib.Path] = [
        DOCS_DIR / "index.md",
        DOCS_DIR / "writing.md",
        *sorted((DOCS_DIR / "start").glob("*.md")),
        *sorted(concepts_dir.glob("*.md")),
        *sorted((DOCS_DIR / "guides").glob("*.md")),
        *sorted((DOCS_DIR / "how-it-works").glob("*.md")),
        *sorted((DOCS_DIR / "reference").glob("*.md")),
        *sorted((DOCS_DIR / "reference" / "api").glob("*.md")),
        *(
            DOCS_DIR / "benchmarks" / name
            for name in (
                "tolerance-and-discrepancy-ledger.md",
                "mesa_paper_figures.md",
            )
        ),
    ]
    for path in no_decisions_paths:
        assert path.is_file(), f"Missing doc path: {path}"
        text = path.read_text(encoding="utf-8")
        assert not decisions_re.search(text), (
            f"User-facing doc leaks DECISIONS reference: "
            f"{path.relative_to(REPO_ROOT)}"
        )
    # The scorecard page was never in this gate; the other generated pages
    # are rendered in memory by mkdocs_hooks (`#1179`, `#1279`).
    gated = (
        "benchmarks/progress-dashboard.md",
        "benchmarks/case-status-history.md",
        "benchmarks/coverage-map.md",
    )
    for uri in gated:
        text = _generated_docs()[uri]
        assert not decisions_re.search(text), (
            f"Generated site page leaks DECISIONS reference: {uri}"
        )
        assert "\u2014" not in text, f"Prose em-dash in generated page {uri}"

    zero_copy_re = re.compile(r"zero-copy", flags=re.IGNORECASE)
    for path in [REPO_ROOT / "README.md", *sorted(DOCS_DIR.rglob("*.md"))]:
        text = path.read_text(encoding="utf-8")
        assert not zero_copy_re.search(text), (
            f"Legacy zero-copy phrasing found in {path.relative_to(REPO_ROOT)}"
        )


def test_executable_python_snippets_in_docs() -> None:
    """Every fenced python snippet in user-facing docs must execute cleanly."""
    code_re = re.compile(
        r"^[ \t]*```python\n(.*?)^[ \t]*```", flags=re.MULTILINE | re.DOTALL
    )
    executed_count = 0

    sources: list[tuple[str, str]] = [
        (
            md_path.relative_to(REPO_ROOT).as_posix(),
            md_path.read_text(encoding="utf-8"),
        )
        for md_path in _iter_user_facing_doc_files()
    ]
    for uri, gen_text in sorted(_generated_docs().items()):
        if uri.endswith(".md"):
            sources.append((f"docs/{uri}", gen_text))

    for rel_str, text in sources:
        blocks = code_re.findall(text)
        if not blocks:
            continue
        namespace: dict[str, object] = {"__name__": "__main__"}
        for idx, raw_code in enumerate(blocks, start=1):
            code = textwrap.dedent(raw_code)
            compiled = compile(code, f"{rel_str}#block{idx}", "exec")
            exec(compiled, namespace)
            plt.close("all")
            executed_count += 1

    assert executed_count >= 48


def test_upstream_mesa_26_4_1_citations_and_defaults_diff_resolve() -> None:
    """Every upstream file:line citation and defaults diff must match 26.4.1."""
    import importlib.util

    mesa_root = fetch.resolve_mesa_test_inputs_dir()
    assert (mesa_root / "star" / "private").is_dir()

    by_basename: dict[str, list[pathlib.Path]] = {}
    for up_path in sorted(mesa_root.rglob("*")):
        if (
            up_path.is_file()
            and up_path.suffix in {".f90", ".f", ".inc", ".dek", ".defaults"}
            and "test_suite" not in up_path.parts
        ):
            by_basename.setdefault(up_path.name, []).append(up_path)

    line_count_cache: dict[pathlib.Path, int] = {}

    def _num_lines(target: pathlib.Path) -> int:
        if target not in line_count_cache:
            line_count_cache[target] = len(
                target.read_text(
                    encoding="utf-8", errors="replace"
                ).splitlines()
            )
        return line_count_cache[target]

    colon_re = re.compile(
        r"\b([A-Za-z0-9_./-]+\.(?:f90|f|inc|dek|defaults|fypp)"
        r"|[A-Za-z0-9_]+/test/test_output):"
        r"(\d+(?:[-\u2013]\d+)?(?:\s*,\s*\d+(?:[-\u2013]\d+)?)*)"
    )
    prose_re = re.compile(
        r"`?([A-Za-z0-9_./-]+\.(?:f90|f|inc|dek|defaults|fypp))`?\s+lines?\s+"
        r"(\d+)(?:(?:\s*(?:[-\u2013]|to)\s*)(\d+))?"
    )
    range_item_re = re.compile(r"^(\d+)(?:[-\u2013](\d+))?$")

    frozen_jax_dirs = {"star", "binary", "astero"}
    non_frozen_py = [
        p
        for p in sorted((REPO_ROOT / "src" / "spyres").rglob("*.py"))
        if p.relative_to(REPO_ROOT / "src" / "spyres").parts[0]
        not in frozen_jax_dirs
    ]
    scan_paths: list[pathlib.Path] = [
        REPO_ROOT / "CLAUDE.md",
        REPO_ROOT / "notes" / "SCOPE.md",
        REPO_ROOT / "notes" / "audit" / "defaults_diff_26_4_1.md",
        *sorted((REPO_ROOT / ".claude" / "rules").glob("*.md")),
        *sorted(DOCS_DIR.rglob("*.md")),
        *sorted((REPO_ROOT / "crates").rglob("*.rs")),
        *non_frozen_py,
        *sorted((REPO_ROOT / "tests").rglob("*.py")),
    ]

    # Bundled MESA SDK 26.6.1 CRMATH 1.2 Fortran source line counts (#165).
    sdk_crmath_lines: dict[str, int] = {
        "crmath.f90": 861,
        "crmath_r_dp.f90": 424,
        "crmath_c_dp.f90": 254,
    }

    # Reference LAPACK/BLAS 3.12.0 sources cited by spyres-gyre (#170):
    # basename -> line count, from the committed manifest.
    lapack_manifest = (
        REPO_ROOT
        / "benchmarks"
        / "fortran_mesa"
        / "gyre_g2_vectors"
        / "lapack_3_12_0_sources.tsv"
    )
    lapack_lines: dict[str, int] = {}
    for row in lapack_manifest.read_text(encoding="utf-8").splitlines():
        if not row or row.startswith("#"):
            continue
        base, n_lines, sha256 = row.split("\t")
        assert re.fullmatch(r"[0-9a-f]{64}", sha256), row
        assert base not in by_basename, (
            f"LAPACK manifest basename {base!r} collides with a MESA file"
        )
        lapack_lines[base] = int(n_lines)
    assert lapack_lines
    # Bare basenames, or the netlib source directories they live in.
    lapack_dirs = {"", "SRC", "BLAS/SRC", "INSTALL"}

    # GYRE 8.1 sources (#170): MESA 26.4.1 ships GYRE as gyre/gyre-8.1.tar.gz,
    # so its files are resolved through the committed manifest of that
    # tarball (path relative to gyre-8.1/ -> line count).
    gyre_manifest = (
        REPO_ROOT
        / "crates"
        / "spyres-gyre"
        / "tests"
        / "data"
        / "gyre_8_1"
        / "SOURCES.tsv"
    )
    gyre_lines: dict[str, int] = {}
    for row in gyre_manifest.read_text(encoding="utf-8").splitlines():
        if not row or row.startswith("#"):
            continue
        path, n_lines, sha256 = row.split("\t")
        assert re.fullmatch(r"[0-9a-f]{64}", sha256), row
        gyre_lines[path] = int(n_lines)
    assert gyre_lines

    def _resolve_gyre(raw_fp: str) -> list[str]:
        # `gyre/gyre/src/a/b.fypp`, `src/a/b.fypp`, `a/b.fypp` or `b.fypp`:
        # the cited path must be a unique path suffix of a manifest entry.
        rel = raw_fp.removeprefix("gyre/gyre/")
        return [
            key for key in gyre_lines if key == rel or key.endswith("/" + rel)
        ]

    def _resolve_target_lines(
        raw_fp: str, rel_src: pathlib.Path, lno: int, cite_tok: str
    ) -> tuple[str, int]:
        if (
            raw_fp.endswith(".fypp")
            or raw_fp.startswith("gyre/gyre/")
            or (
                "/" not in raw_fp
                and raw_fp not in by_basename
                and raw_fp not in sdk_crmath_lines
                and raw_fp not in lapack_lines
                and _resolve_gyre(raw_fp)
            )
        ):
            keys = _resolve_gyre(raw_fp)
            assert len(keys) == 1, (
                f"{rel_src}:{lno}: GYRE 8.1 citation {cite_tok!r} matches "
                f"{keys} in the GYRE source manifest (need exactly one)"
            )
            return f"gyre-8.1/{keys[0]}", gyre_lines[keys[0]]
        if raw_fp in sdk_crmath_lines:
            return f"mesasdk/crmath-1.2/{raw_fp}", sdk_crmath_lines[raw_fp]
        lapack_dir, _, lapack_base = raw_fp.rpartition("/")
        if lapack_base in lapack_lines and lapack_dir in lapack_dirs:
            return f"lapack-3.12.0/{raw_fp}", lapack_lines[lapack_base]
        if "/" in raw_fp:
            cand = mesa_root / raw_fp
            assert cand.is_file(), (
                f"{rel_src}:{lno}: upstream MESA 26.4.1 file not found "
                f"for citation {cite_tok!r}"
            )
            return str(cand.relative_to(mesa_root)), _num_lines(cand)
        cands = by_basename.get(raw_fp, [])
        assert cands, (
            f"{rel_src}:{lno}: upstream MESA 26.4.1 file not found "
            f"for citation {cite_tok!r}"
        )
        assert len(cands) == 1, (
            f"{rel_src}:{lno}: ambiguous bare basename {raw_fp!r} in "
            f"{cite_tok!r}; matches "
            f"{[str(p.relative_to(mesa_root)) for p in cands]}"
        )
        return str(cands[0].relative_to(mesa_root)), _num_lines(cands[0])

    checked = 0
    for src_path in scan_paths:
        rel_src = src_path.relative_to(REPO_ROOT)
        for lno, line in enumerate(
            src_path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            for match in colon_re.finditer(line):
                raw_fp = match.group(1)
                target_label, n_max = _resolve_target_lines(
                    raw_fp, rel_src, lno, match.group(0)
                )
                for part in match.group(2).split(","):
                    rm = range_item_re.match(part.strip())
                    assert rm is not None
                    lo = int(rm.group(1))
                    hi = int(rm.group(2)) if rm.group(2) else lo
                    assert 1 <= lo <= hi <= n_max, (
                        f"{rel_src}:{lno}: citation {match.group(0)!r} out of "
                        f"bounds (1..={n_max}) in {target_label}"
                    )
                    checked += 1
            for match in prose_re.finditer(line):
                raw_fp = match.group(1)
                target_label, n_max = _resolve_target_lines(
                    raw_fp, rel_src, lno, match.group(0)
                )
                lo = int(match.group(2))
                hi = int(match.group(3)) if match.group(3) else lo
                assert 1 <= lo <= hi <= n_max, (
                    f"{rel_src}:{lno}: citation {match.group(0)!r} out of "
                    f"bounds (1..={n_max}) in {target_label}"
                )
                checked += 1

    assert checked >= 1100

    # Verify generated defaults_diff_26_4_1.md is up to date in-process.
    spec = importlib.util.spec_from_file_location(
        "diff_mesa_defaults",
        REPO_ROOT / "scripts" / "audit" / "diff_mesa_defaults.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["diff_mesa_defaults"] = mod
    spec.loader.exec_module(mod)
    expected_md = mod.generate_markdown(mesa_root)
    actual_md = (
        REPO_ROOT / "notes" / "audit" / "defaults_diff_26_4_1.md"
    ).read_text(encoding="utf-8")
    assert actual_md == expected_md


def test_glibc_2_39_citations_resolve_against_sources_manifest() -> None:
    """Check `sysdeps/...` and `math/...` glibc 2.39 line citations (#198).

    `crates/spyres-math/src/glibc.rs` transcribes glibc 2.39 and cites it
    as `<path>:<lines>` with paths relative to the glibc source tree. Every
    such citation must name a file listed, with its line count and SHA-256,
    in `crates/spyres-math/tests/data/glibc_2_39/SOURCES.tsv`, and stay
    within that file's lines.
    """
    manifest = (
        REPO_ROOT
        / "crates"
        / "spyres-math"
        / "tests"
        / "data"
        / "glibc_2_39"
        / "SOURCES.tsv"
    )
    glibc_lines: dict[str, int] = {}
    for row in manifest.read_text(encoding="utf-8").splitlines():
        if not row or row.startswith("#"):
            continue
        path, n_lines, sha256 = row.split("\t")
        assert re.fullmatch(r"[0-9a-f]{64}", sha256), row
        glibc_lines[path] = int(n_lines)
    assert glibc_lines

    cite_re = re.compile(
        r"\b(?<!libquadmath/)((?:math|sysdeps)/[A-Za-z0-9_./-]+\.[ch]"
        r"|sysdeps/[A-Za-z0-9_./-]+/Makefile):"
        r"(\d+)(?:[-\u2013](\d+))?"
    )
    scan_paths = [
        *sorted((REPO_ROOT / "crates").rglob("*.rs")),
    ]
    checked = 0
    for src_path in scan_paths:
        rel_src = src_path.relative_to(REPO_ROOT)
        for lno, line in enumerate(
            src_path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            for match in cite_re.finditer(line):
                path = match.group(1)
                assert path in glibc_lines, (
                    f"{rel_src}:{lno}: glibc citation {match.group(0)!r} "
                    "names a file missing from SOURCES.tsv"
                )
                lo = int(match.group(2))
                hi = int(match.group(3)) if match.group(3) else lo
                assert 1 <= lo <= hi <= glibc_lines[path], (
                    f"{rel_src}:{lno}: glibc citation {match.group(0)!r} out "
                    f"of bounds (1..={glibc_lines[path]})"
                )
                checked += 1
    assert checked >= 20


def test_gcc_15_2_0_citations_resolve_against_sources_manifest() -> None:
    """Check `libquadmath/...` and `libgfortran/...` GCC 15.2.0 citations.

    `crates/spyres-gyre/src/quadmath.rs` transcribes libquadmath and
    libgfortran routines of GCC 15.2.0 (the GCC of MESA SDK 26.6.1) and
    cites them as `<path>:<lines>` with paths relative to the GCC source
    tree. Every such citation must name a file listed, with its line count
    and SHA-256, in `crates/spyres-gyre/tests/data/gcc_15_2_0/SOURCES.tsv`,
    and stay within that file's lines.
    """
    manifest = (
        REPO_ROOT
        / "crates"
        / "spyres-gyre"
        / "tests"
        / "data"
        / "gcc_15_2_0"
        / "SOURCES.tsv"
    )
    gcc_lines: dict[str, int] = {}
    for row in manifest.read_text(encoding="utf-8").splitlines():
        if not row or row.startswith("#"):
            continue
        path, n_lines, sha256 = row.split("\t")
        assert re.fullmatch(r"[0-9a-f]{64}", sha256), row
        gcc_lines[path] = int(n_lines)
    assert gcc_lines

    cite_re = re.compile(
        r"\b((?:libquadmath|libgfortran)/[A-Za-z0-9_./-]+\.[ch]):"
        r"(\d+)(?:[-\u2013](\d+))?"
    )
    checked = 0
    for src_path in sorted((REPO_ROOT / "crates").rglob("*.rs")):
        rel_src = src_path.relative_to(REPO_ROOT)
        for lno, line in enumerate(
            src_path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            for match in cite_re.finditer(line):
                path = match.group(1)
                assert path in gcc_lines, (
                    f"{rel_src}:{lno}: GCC citation {match.group(0)!r} "
                    "names a file missing from SOURCES.tsv"
                )
                lo = int(match.group(2))
                hi = int(match.group(3)) if match.group(3) else lo
                assert 1 <= lo <= hi <= gcc_lines[path], (
                    f"{rel_src}:{lno}: GCC citation {match.group(0)!r} out "
                    f"of bounds (1..={gcc_lines[path]})"
                )
                checked += 1
    assert checked >= 10


def test_install_md_mesa_artifacts_matches_bundles_manifest() -> None:
    """`docs/start/install.md` `mesa_artifacts` sizes match `bundles.toml`."""
    bundles_toml = tomllib.loads(
        (REPO_ROOT / "src" / "spyres" / "data" / "bundles.toml").read_text(
            encoding="utf-8"
        )
    )
    artifacts = next(
        b for b in bundles_toml["bundles"] if b["name"] == "mesa_artifacts"
    )
    case_match = re.search(
        r"all (\d+) test-suite cases", str(artifacts["description"])
    )
    assert case_match is not None
    case_count = case_match.group(1)
    comp_gb = f"{int(artifacts['archive_size_bytes']) / 1e9:.2f} GB compressed"
    unpacked_gb = (
        f"{int(artifacts['unpacked_size_bytes']) / 1e9:.2f} GB unpacked"
    )

    install_text = (DOCS_DIR / "start" / "install.md").read_text(
        encoding="utf-8"
    )
    artifact_lines = [
        line
        for line in install_text.splitlines()
        if "(`mesa_artifacts`)" in line
    ]
    assert len(artifact_lines) == 1
    line = artifact_lines[0]
    assert f"all {case_count} cases" in line
    assert comp_gb in line
    assert unpacked_gb in line


def test_scripts_readme_omits_deleted_scripts_and_names_live_tools() -> None:
    """`scripts/README.md` omits deleted scripts and names live CLI/hooks."""
    readme = (REPO_ROOT / "scripts" / "README.md").read_text(encoding="utf-8")
    for deleted in (
        "collect_github_snapshot.py",
        "github_issue_sync.py",
        "render_readme.py",
        "mesa_papers_common.py",
        "mesa_papers_",
    ):
        assert deleted not in readme
    for live in (
        "spyres dashboard sync-github",
        "mkdocs_hooks.py",
        "scripts/docs/figures/",
    ):
        assert live in readme
