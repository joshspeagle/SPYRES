---
paths:
  - "crates/**/*.rs"
  - "src/spyres/**/*.py"
  - "src/spyres/_rust.pyi"
  - "docs/**/*.md"
  - "mkdocs.yml"
  - "benchmarks/migration_map/**/*.toml"
---

# Mandatory Documentation Upkeep Rule (`docs-upkeep`)

Whenever you add, rename, or modify any public Rust item (`crates/spyres-*`, including `crates/spyres-next-*` once on `main`), Python/PyO3 module (`src/spyres/*` or `src/spyres/_rust.pyi`), namelist control, run setting (physics, arithmetic, backend, speed preset, accuracy, fidelity), benchmark kernel, numerical tolerance, or `spyres`-engine band or science-target spec, you **must** update the corresponding public documentation pages in `docs/` in the **same pull request** and verify that `pytest tests/dashboard_docs/test_docs_snippets.py` and `mkdocs build --strict` pass with zero warnings. On `lab/v030` this applies at graduation: a crate's docs land in the pull request that brings it to `main`.

---

## 1. Code-to-Documentation Mapping Table

Every Cargo crate and Python subpackage maps to specific concept explainers, user guides, domain API reference pages, and benchmark/reference ledgers:

| Rust Crates (`crates/`) | Python Subpackages (`src/spyres/`) | Background & Physics (`docs/concepts/`, `docs/how-it-works/`) | User Guides (`docs/guides/`) | API Reference (`docs/reference/api/`) | Benchmarks & Reference (`docs/benchmarks/`, `docs/reference/`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `spyres-py` (dispatch) | `spyres`, `spyres._dispatch` | `how-it-works/architecture.md` | `guides/performance-and-numerics.md` | `reference/api/index.md` | `reference/defaults.md`, `reference/rust-crates.md` |
| `spyres-schema`, `spyres-data` | `schema`, `data`, `plotting`, `migrate` | `how-it-works/architecture.md` | `guides/inlists-and-models.md`, `guides/plotting.md` | `reference/api/io-plotting.md` | `benchmarks/tolerance-and-discrepancy-ledger.md`, `reference/rust-crates.md` |
| (Python front end, `#2003`) | `extras` | `how-it-works/architecture.md` | `guides/custom-physics-hooks.md` | `reference/api/extras.md` | `design/python-extras-api.md`, `reference/rust-extras-api.md` |
| `spyres-testing`, `spyres-bench`, `spyres-replay` | `testing`, `bench` | `how-it-works/architecture.md`, `how-it-works/validation.md` | `guides/troubleshooting.md`, `guides/performance-and-numerics.md` | `reference/api/internal-testing-bench.md` | `reference/rust-crates.md` |
| `spyres-const`, `spyres-crlibm-sys`, `spyres-math`, `spyres-utils`, `spyres-autodiff` | `constants`, `math`, `utils`, `auto_diff` | `how-it-works/architecture.md` | `guides/performance-and-numerics.md` | `reference/api/numerics.md` | `reference/notation.md`, `reference/rust-crates.md` |
| `spyres-interp1d`, `spyres-interp2d`, `spyres-mtx`, `spyres-num` | `interp_1d`, `interp_2d`, `mtx`, `num` | `how-it-works/solvers-and-remeshing.md` | `guides/performance-and-numerics.md` | `reference/api/numerics.md` | `benchmarks/tolerance-and-discrepancy-ledger.md`, `reference/rust-crates.md` |
| `spyres-turb` | `turb` | `concepts/mixing-and-rotation.md` | `guides/performance-and-numerics.md` | `reference/api/numerics.md` | `reference/bibliography.md`, `reference/rust-crates.md` |
| `spyres-chem`, `spyres-ionization`, `spyres-neu`, `spyres-rates`, `spyres-net` | `chem`, `ionization`, `neu`, `rates`, `net` | `concepts/nuclear-burning.md` | `guides/performance-and-numerics.md` | `reference/api/nuclear.md` | `reference/bibliography.md`, `reference/rust-crates.md` |
| `spyres-eos` | `eos` | `concepts/equations-of-state.md` | `guides/performance-and-numerics.md` | `reference/api/eos.md` | `benchmarks/tolerance-and-discrepancy-ledger.md`, `reference/rust-crates.md` |
| `spyres-kap`, `spyres-atm`, `spyres-colors` | `kap`, `atm`, `colors` | `concepts/opacities-and-atmospheres.md` | `guides/plotting.md` | `reference/api/opacity-atm-colors.md` | `reference/bibliography.md`, `reference/rust-crates.md` |
| `spyres-star` | `star` | `concepts/stellar-structure.md`, `concepts/mixing-and-rotation.md`, `concepts/asteroseismology.md` | `guides/inlists-and-models.md`, `guides/custom-physics-hooks.md` | `reference/api/star.md` | `reference/glossary.md`, `reference/notation.md`, `reference/rust-crates.md` |
| `spyres-binary` | `binary` | `concepts/binaries.md` | `guides/custom-physics-hooks.md` | `reference/api/binary.md` | `reference/bibliography.md`, `reference/rust-crates.md` |
| `spyres-astero` | `astero` | `concepts/asteroseismology.md` | `guides/inlists-and-models.md` | `reference/api/astero.md` | `reference/bibliography.md`, `reference/rust-crates.md` |
| `spyres-gyre` | (none yet; wired through `astero` in G3, `#170`) | `concepts/asteroseismology.md` | `guides/inlists-and-models.md` | `reference/api/astero.md` | `reference/bibliography.md`, `reference/rust-crates.md` |
| `spyres-adipls` | (wired through `astero` in A3, `#171`) | `concepts/asteroseismology.md` | `guides/inlists-and-models.md` | `reference/api/astero.md` | `reference/bibliography.md`, `reference/rust-crates.md` |
| `spyres-stella` | (none yet; wired through no Python package yet, `#172`) | `how-it-works/architecture.md` | `guides/performance-and-numerics.md` | `reference/api/index.md` | `reference/rust-crates.md` |
| `spyres-next-num`, `spyres-next-linalg` | (none yet; tooling only until `v0.4.0`) | `how-it-works/spyres-engine.md` | `guides/performance-and-numerics.md` | `reference/api/index.md` | `design/spyres-engine-v030.md`, `reference/rust-crates.md` |
| `spyres-next-state`, `spyres-next-engine`, `spyres-next-integrate`, `spyres-next-mesh` | (none) | `how-it-works/spyres-engine.md`, `how-it-works/solvers-and-remeshing.md` | `guides/performance-and-numerics.md`, `guides/inlists-and-models.md` | `reference/api/index.md` | `design/spyres-engine-v030.md`, `reference/defaults.md`, `reference/rust-crates.md` |
| `spyres-next-micro`, `spyres-next-burn` | (none) | `concepts/nuclear-burning.md`, `concepts/equations-of-state.md` | `guides/performance-and-numerics.md` | `reference/api/index.md` | `design/spyres-engine-v030.md`, `reference/rust-crates.md` |
| `spyres-next-phys`, `spyres-next-transport` | (none) | `concepts/stellar-structure.md`, `concepts/mixing-and-rotation.md` | `guides/performance-and-numerics.md` | `reference/api/index.md` | `design/spyres-engine-v030.md`, `reference/rust-crates.md` |
| `spyres-next-binary` | (none) | `concepts/binaries.md` | `guides/performance-and-numerics.md` | `reference/api/index.md` | `design/spyres-engine-v030.md`, `reference/rust-crates.md` |
| `spyres-next-gpu-sys`, `spyres-next-gpu` (lab only; no release without approval) | (none yet; lab only) | (none) | (none) | `reference/api/index.md` | `design/spyres-engine-v030.md` |
| (Python lab tooling: scorer, ladder, ledger, timing, capture and profiles, not a mirror of engine functions; `benchmarks/v030/`) | `lab` | `how-it-works/validation.md` | `guides/performance-and-numerics.md` | `reference/api/internal-testing-bench.md` | `design/spyres-engine-v030.md`, `benchmarks/tolerance-and-discrepancy-ledger.md` |

---

## 2. Mandatory Pre-Merge Documentation Upkeep Checklist

Before opening or merging any pull request that touches code or documentation:

1. **Synchronize Concept, Guide & API Pages**:
   - Any pull request adding, renaming, or modifying a public class, function, method, control parameter, return tuple, array shape, CGS/solar unit, or physical formula in `crates/spyres-*` or `src/spyres/*` must update the mapped `docs/concepts/*.md`, `docs/how-it-works/*.md`, `docs/guides/*.md`, `docs/reference/api/*.md`, `docs/reference/glossary.md`, `docs/reference/notation.md`, and `docs/reference/rust-crates.md` pages in the **same pull request**.
   - Never hand-edit script-generated benchmark pages (`docs/benchmarks/{pgstar-coverage,known-gaps}.md`); update the generator scripts under `scripts/docs/`, `scripts/audit/`, or `spyres dashboard` / `spyres harness` and regenerate with `--check`. The progress dashboard, module scorecard, port coverage map, per-case status history, routine port table, oracle provenance report, Python & JAX inventory, and the home-page status summary are not committed: `scripts/docs/mkdocs_hooks.py` renders them during every site build (`#1179`, `#1279`).
   - Any pull request modifying controls, columns, hooks, fields, routines, departures, speed-preset levels, or `benchmarks/migration_map/` must update the affected `benchmarks/migration_map/*.toml` fragments (including the departure row of any `spyres`-engine behaviour that differs from MESA `26.4.1`, and the documented effect of each fidelity level), pass `spyres map check` and `spyres map regenerate --check --mesa-dir <MESA_DIR>`, and include a `Map-Impact:` trailer in the PR description (`#1838`).
2. **Register New Python Submodules in `docs/reference/api/*.md`**:
   - Because `src/spyres/<pkg>/__init__.py` uses Google-style attribute re-exports (`Symbol = submod.Symbol`), `mkdocstrings` (`griffe`) renders classes and functions from explicit submodule directives (`::: spyres.<pkg>.<submod>`). Any pull request adding a new public submodule `src/spyres/<pkg>/<submod>.py` must add `::: spyres.<pkg>.<submod>` to its mapped `docs/reference/api/*.md` page.
3. **Record Numerical Tolerances, Known Gaps & Upstream Discrepancies Accurately**:
   - Any pull request documenting a numerical tolerance ruling or an upstream Fortran MESA convention discrepancy must cite an upstream `<module>/private/<file>.f90:<line>` that resolves at the pinned release and the GitHub issue that records the ruling (`#145`).
   - Never write `"verified"`, `"parity"`, `"golden"`, `"green"`, or `"complete"` in `docs/` about anything not measured against real MESA `26.4.1`, and never hand-type status scorecards (all progress and case tables are script-generated under `#143` and `#174`). Self-generated `SPYRES` benchmark numbers must be labelled `"regression snapshots"`, never `"golden"` or `"Fortran MESA"` (`#146`). For the `spyres` engine write `"within band on N tier-1 observables"` or `"<x> times cheaper at equal accuracy (full fidelity)"` with a link to the generated scorecard; never `"parity"`, and never a speedup without its accuracy point.
   - Any validation figure in `docs/` must be produced by running the `SPYRES` code under test and overplotting an independent reference; conceptual illustrations must carry `"schematic"` in the caption and must never appear in a verified-values table (`#142`, `#173`).
4. **Preserve Domain Framing & Public-Facing Prose Hygiene**:
   - User-facing documentation (`docs/index.md`, `docs/start/`, `docs/concepts/`, `docs/guides/`, `docs/how-it-works/`, `docs/benchmarks/`, `docs/reference/`, including `docs/reference/api/`) must organize content by astrophysical and numerical domain rather than historical porting wave labels, and must contain zero prose em-dashes and zero machine-specific filesystem paths.
5. **Pass the Automated Snippet & Strict MkDocs Gates**:
   - Both the automated documentation test suite and the strict MkDocs site build must pass before merging; PR CI runs both (`#1280`), and they can be run locally with:
     ```bash
     pytest tests/dashboard_docs/test_docs_snippets.py -v
     mkdocs build --strict
     ```
