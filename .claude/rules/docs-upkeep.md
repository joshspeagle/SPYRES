---
paths:
  - "crates/**/*.rs"
  - "src/spyres/**/*.py"
  - "src/spyres/_rust.pyi"
  - "docs/**/*.md"
  - "mkdocs.yml"
---

# Mandatory Documentation Upkeep Rule (`docs-upkeep`)

Whenever you add, rename, or modify any public Rust item (`crates/spyres-*`), Python/PyO3 module (`src/spyres/*` or `src/spyres/_rust.pyi`), namelist control, benchmark kernel, or numerical tolerance, you **must** update the corresponding public documentation pages in `docs/` in the **same pull request** and verify that `pytest tests/dashboard_docs/test_docs_snippets.py` and `mkdocs build --strict` pass with zero warnings.

---

## 1. Code-to-Documentation Mapping Table

Every Cargo crate and Python subpackage maps to specific concept explainers, user guides, domain API reference pages, and benchmark/reference ledgers:

| Rust Crates (`crates/`) | Python Subpackages (`src/spyres/`) | Background & Physics (`docs/concepts/`, `docs/how-it-works/`) | User Guides (`docs/guides/`) | API Reference (`docs/reference/api/`) | Benchmarks & Reference (`docs/benchmarks/`, `docs/reference/`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `spyres-py` (dispatch) | `spyres`, `spyres._dispatch` | `how-it-works/architecture.md` | `guides/performance-and-numerics.md` | `reference/api/index.md` | `reference/defaults.md`, `reference/rust-crates.md` |
| `spyres-schema`, `spyres-data` | `schema`, `data`, `plotting` | `how-it-works/architecture.md` | `guides/inlists-and-models.md`, `guides/plotting.md` | `reference/api/io-plotting.md` | `benchmarks/tolerance-and-discrepancy-ledger.md`, `reference/rust-crates.md` |
| `spyres-testing`, `spyres-bench`, `spyres-replay` | `testing`, `bench` | `how-it-works/architecture.md`, `how-it-works/validation.md` | `guides/troubleshooting.md`, `guides/performance-and-numerics.md` | `reference/api/internal-testing-bench.md` | `benchmarks/overview.md`, `benchmarks/kernel-scorecards.md`, `reference/rust-crates.md` |
| `spyres-const`, `spyres-crlibm-sys`, `spyres-math`, `spyres-utils`, `spyres-autodiff` | `constants`, `math`, `utils`, `auto_diff` | `how-it-works/architecture.md` | `guides/performance-and-numerics.md` | `reference/api/numerics.md` | `benchmarks/overview.md`, `benchmarks/kernel-scorecards.md`, `reference/notation.md`, `reference/rust-crates.md` |
| `spyres-interp1d`, `spyres-interp2d`, `spyres-mtx`, `spyres-num` | `interp_1d`, `interp_2d`, `mtx`, `num` | `how-it-works/solvers-and-remeshing.md` | `guides/performance-and-numerics.md` | `reference/api/numerics.md` | `benchmarks/overview.md`, `benchmarks/kernel-scorecards.md`, `benchmarks/tolerance-and-discrepancy-ledger.md`, `reference/rust-crates.md` |
| `spyres-turb` | `turb` | `concepts/mixing-and-rotation.md` | `guides/performance-and-numerics.md` | `reference/api/numerics.md` | `benchmarks/overview.md`, `benchmarks/kernel-scorecards.md`, `reference/bibliography.md`, `reference/rust-crates.md` |
| `spyres-chem`, `spyres-ionization`, `spyres-neu`, `spyres-rates`, `spyres-net` | `chem`, `ionization`, `neu`, `rates`, `net` | `concepts/nuclear-burning.md` | `guides/performance-and-numerics.md` | `reference/api/nuclear.md` | `benchmarks/overview.md`, `benchmarks/kernel-scorecards.md`, `reference/bibliography.md`, `reference/rust-crates.md` |
| `spyres-eos` | `eos` | `concepts/equations-of-state.md` | `guides/performance-and-numerics.md` | `reference/api/eos.md` | `benchmarks/overview.md`, `benchmarks/kernel-scorecards.md`, `benchmarks/tolerance-and-discrepancy-ledger.md`, `reference/rust-crates.md` |
| `spyres-kap`, `spyres-atm`, `spyres-colors` | `kap`, `atm`, `colors` | `concepts/opacities-and-atmospheres.md` | `guides/plotting.md` | `reference/api/opacity-atm-colors.md` | `benchmarks/overview.md`, `benchmarks/kernel-scorecards.md`, `reference/bibliography.md`, `reference/rust-crates.md` |
| `spyres-star` | `star` | `concepts/stellar-structure.md`, `concepts/mixing-and-rotation.md`, `concepts/asteroseismology.md` | `guides/inlists-and-models.md`, `guides/custom-physics-hooks.md` | `reference/api/star.md` | `benchmarks/overview.md`, `benchmarks/kernel-scorecards.md`, `reference/glossary.md`, `reference/notation.md`, `reference/rust-crates.md` |
| `spyres-binary` | `binary` | `concepts/binaries.md` | `guides/custom-physics-hooks.md` | `reference/api/binary.md` | `benchmarks/overview.md`, `benchmarks/kernel-scorecards.md`, `reference/bibliography.md`, `reference/rust-crates.md` |
| `spyres-astero` | `astero` | `concepts/asteroseismology.md` | `guides/inlists-and-models.md` | `reference/api/astero.md` | `benchmarks/overview.md`, `benchmarks/kernel-scorecards.md`, `reference/bibliography.md`, `reference/rust-crates.md` |
| `spyres-gyre` | (none yet; wired through `astero` in G3, `#170`) | `concepts/asteroseismology.md` | `guides/inlists-and-models.md` | `reference/api/astero.md` | `benchmarks/overview.md`, `reference/bibliography.md`, `reference/rust-crates.md` |
| `spyres-adipls` | (wired through `astero` in A3, `#171`) | `concepts/asteroseismology.md` | `guides/inlists-and-models.md` | `reference/api/astero.md` | `benchmarks/overview.md`, `reference/bibliography.md`, `reference/rust-crates.md` |

---

## 2. Mandatory Pre-Merge Documentation Upkeep Checklist

Before opening or merging any pull request that touches code or documentation:

1. **Synchronize Concept, Guide & API Pages**:
   - Any pull request adding, renaming, or modifying a public class, function, method, control parameter, return tuple, array shape, CGS/solar unit, or physical formula in `crates/spyres-*` or `src/spyres/*` must update the mapped `docs/concepts/*.md`, `docs/how-it-works/*.md`, `docs/guides/*.md`, `docs/reference/api/*.md`, `docs/reference/glossary.md`, `docs/reference/notation.md`, and `docs/reference/rust-crates.md` pages in the **same pull request**.
   - Never hand-edit script-generated benchmark pages (`docs/benchmarks/{overview,kernel-scorecards,evolution-profiling,pgstar-coverage,known-gaps}.md`); update the generator scripts under `scripts/docs/`, `scripts/audit/`, or `spyres dashboard` / `spyres harness` and regenerate with `--check`. The progress dashboard, module scorecard, port coverage map, per-case status history, routine port table, oracle provenance report, Python & JAX inventory, and the home-page status summary are not committed: `scripts/docs/mkdocs_hooks.py` renders them during every site build (`DECISIONS #107`, `#1279`).
2. **Register New Python Submodules in `docs/reference/api/*.md`**:
   - Because `src/spyres/<pkg>/__init__.py` uses Google-style attribute re-exports (`Symbol = submod.Symbol`), `mkdocstrings` (`griffe`) renders classes and functions from explicit submodule directives (`::: spyres.<pkg>.<submod>`). Any pull request adding a new public submodule `src/spyres/<pkg>/<submod>.py` must add `::: spyres.<pkg>.<submod>` to its mapped `docs/reference/api/*.md` page.
3. **Record Numerical Tolerances, Known Gaps & Upstream Discrepancies Accurately**:
   - Any pull request documenting a numerical tolerance ruling or an upstream Fortran MESA convention discrepancy must cite an upstream `<module>/private/<file>.f90:<line>` that resolves at the pinned release and record it in `notes/decisions/<issue>.md` (following `notes/decisions/README.md`; `notes/DECISIONS.md` is frozen at `#1`–`#112`, `#145`, `#1279`).
   - Never write `"verified"`, `"parity"`, `"golden"`, `"green"`, or `"complete"` in `docs/` about anything not measured against real MESA `26.4.1`, and never hand-type status scorecards (all progress and case tables are script-generated under `#143` and `#174`). Self-generated `SPYRES` benchmark numbers must be labelled `"regression snapshots"`, never `"golden"` or `"Fortran MESA"` (`#146`).
   - Any validation figure in `docs/` must be produced by running the `SPYRES` code under test and overplotting an independent reference; conceptual illustrations must carry `"schematic"` in the caption and must never appear in a verified-values table (`#142`, `#173`).
4. **Preserve Domain Framing & Public-Facing Prose Hygiene**:
   - User-facing documentation (`docs/index.md`, `docs/start/`, `docs/concepts/`, `docs/guides/`, `docs/how-it-works/`, `docs/benchmarks/`, `docs/reference/`, including `docs/reference/api/`) must organize content by astrophysical and numerical domain rather than historical porting wave labels (`notes/archive/design/`), and must contain zero prose em-dashes and zero machine-specific filesystem paths.
5. **Pass the Automated Snippet & Strict MkDocs Gates**:
   - Both the automated documentation test suite and the strict MkDocs site build must pass before merging; PR CI runs both (`DECISIONS #112`), and they can be run locally with:
     ```bash
     pytest tests/dashboard_docs/test_docs_snippets.py -v
     mkdocs build --strict
     ```
