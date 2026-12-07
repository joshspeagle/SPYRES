# CLAUDE.md

`SPYRES` ports [MESA (Modules for Experiments in Stellar Astrophysics)](https://github.com/MESAHub/mesa) into a canonical Safe Rust engine (`crates/`, with `#![forbid(unsafe_code)]` across all crates except the sole `crlibm` FFI wrapper crate `spyres-crlibm-sys`, exposed to Python via `PyO3` as `spyres._rust`) with a Python front end and a derived `float64` JAX layer (`src/spyres/`). The target for `v0.1.0` is a complete, verified port of **MESA release `26.4.1`** (git tag `26.4.1`, Zenodo record `19722306`), including the bundled codes required by its test suites.

## Start here

1. **[Issue #140](https://github.com/joshspeagle/SPYRES/issues/140)** (with its plan tracker [`#546`](https://github.com/joshspeagle/SPYRES/issues/546)): the **only** active work tracker (decisions, phases, parallel sets, collision groups, and open work packages). Take work solely from unclaimed sub-issues of `#140`; the earlier epics and tier issues (`#89`, `#91`–`#96`, `#109`, `#110`, `#114`–`#121`, `#137`, `#139`) were closed on 2026-11-16 as superseded by `#140`. GitHub caps a parent issue at 100 sub-issues, so trackers are grouped under three super-trackers: work [`#725`](https://github.com/joshspeagle/SPYRES/issues/725) (holds `#140`), parity [`#726`](https://github.com/joshspeagle/SPYRES/issues/726) (holds `#546` and the `[Parity]` trackers `#722` and [`#1064`](https://github.com/joshspeagle/SPYRES/issues/1064)), and deferred [`#727`](https://github.com/joshspeagle/SPYRES/issues/727) (holds `#169` and its continuation `#728`). New issues go under the current tracker of each kind, as listed in its super-tracker. A continuation tracker is opened when the current one reaches 95 sub-issues.
2. [`notes/SCOPE.md`](notes/SCOPE.md): written scope and the `v0.1.0` definition (`90 star`, `8 binary`, and `8 astero` cases in MESA `26.4.1` running unmodified inlists to upstream's termination with exact per-stage step counts, bit-identical full-history reproduction across every column, row, and part, and byte-equal declared artifacts in strict mode, `#143`, with `"tolerance pass"` cases tracked separately as declared gaps; exact module reference outputs; cross-machine bit-identical strict mode; zero undeclared gaps; zero departures from upstream).
3. [`notes/audit/coverage-map.md`](notes/audit/coverage-map.md): per-file port classification that seeds the port manifest (`scripts/dashboard/build_port_manifest.py`). Findings of the 2026-11-16 audit now live in the GitHub issues under `#140`, and baseline measurements against real Fortran MESA are in `benchmarks/fortran_mesa/` and the generated files in `notes/audit/`.
4. **Decisions**: Record decisions in the maintainers' local decision log; cite the GitHub issue in code and docs.
5. Standing path-scoped rules in [`.claude/rules/verification-and-governance.md`](.claude/rules/verification-and-governance.md) and [`.claude/rules/docs-upkeep.md`](.claude/rules/docs-upkeep.md) (the `.agents/rules/` entries are symlinks to these canonical files).
6. **Local coordination (agents on the shared development machine)**: before claiming work, starting heavy compute, or running a harness campaign, read `.coordination/README.md` in the primary checkout. The directory is git-ignored and is not part of the public repository; it holds the agreed plan, lane ownership, compute slots that every heavy command goes through, and an append-only board for claims and requests between agents. GitHub issues and pull requests remain the durable public record.

*(Note: `docs/benchmarks/` contains unsupported completion and parity claims (`#142`, `#146`). Do not create new hand-written status files; progress is reported only by the generated case table (`notes/audit/case_table.md`) and dashboard (`#174`).)*

## Layout

| Path | Role |
| :--- | :--- |
| `crates/` | Canonical Safe Rust Cargo workspace crates (`#![forbid(unsafe_code)]` across all crates except `spyres-crlibm-sys`, the sole `crlibm` FFI wrapper crate; `#165`) and `spyres-py` (`PyO3` extension bridge) |
| `src/spyres/` | Python front end and derived `float64` JAX layer (`star`, `binary`, and `astero` JAX engine twins are frozen under `#166`) |
| `tests/` | Domain-organized Python `pytest` and `hypothesis` suite (`unit/`, `physics/`, `harness/`, `dashboard_docs/`, `plotting/`, plus `case_extras/` and `fixtures/`; `tests/dashboard_docs/test_docs_snippets.py` checks documentation links, API directives, snippets, and that `.agents/rules/` entries are symlinks to canonical rule files) |
| `benchmarks/` | Benchmark harnesses, including Fortran MESA comparators in `benchmarks/fortran_mesa/` (`#146`) |
| `docs/` | MkDocs Material documentation website (`mkdocs.yml`) |
| `.claude/rules/` | Standing repository rules (`verification-and-governance.md`, `docs-upkeep.md`), linked from `.agents/rules/` by symlinks |
| `notes/` | Written scope (`SCOPE.md`), the generated case table and other generated reports (`audit/`); see `notes/README.md` |

## Architecture, Reference & Numerics Contract (`notes/SCOPE.md`, `#141`, `#165`, `#166`)

1. **Upstream Reference (`#141`, `#143`)**:
   - MESA release `26.4.1` (git tag `26.4.1`, commit `c8c2026`, Zenodo record `19722306`) is the single reference, recorded in `src/spyres/data/bundles.toml`. Bundled test inputs (`mesa-test-inputs-v2.tar.zst`), exact IEEE-754 hexadecimal module test outputs (`mesa-module-hex-v1.tar.zst`), and stored un-thinned reference histories (`mesa-histories-v4.tar.zst`, `runs/` with multi-stage `stage_logs/` and `53`-column `astero` search `tracks/`) all come from MESA `26.4.1` built with MESA SDK `x86_64-linux-26.6.1`. Legacy thinned `.data` excerpts in `benchmarks/history_harness/reference_histories/` (`83` files), bundle `thinned/` directories, and `mesa-astero-tracks-v1.tar.zst` are retired under `#143` and deleted from the repository after migrating Python, manifest, and Rust callers to full references (committed `<case>.testhub.yml` counter files remain). Profiles (`profileN.data`), photos (`photos/`), and final saved models (`.mod`) are not yet compared in the end-to-end history harness (`#1024`).
2. **Parity First, Zero Option Flags & Removal of Existing Departures (`#145`, `#169`)**:
   - Until `v0.1.0`, `SPYRES` reproduces MESA `26.4.1` including its bugs, with no algorithm option flags for alternatives. The only run-level switch is the numerics mode (`strict` or `fast`, `#165`), which changes arithmetic and nothing else.
   - When an upstream bug or clear improvement is identified, open an issue in the deferred register (`#169`, continued by the current deferred tracker listed in `#727`) using the "Deferred" issue template, citing the upstream `file:line` at tag `26.4.1`, mechanism, effect, and proposed change; do not implement it before `v0.1.0`. Label it `deferred` plus exactly one kind label and use the matching title prefix: `upstream-bug` with `[Deferred bug]` (upstream contradicts its own documentation, comments, units, or evident intent) or `enhancement` with `[Deferred enhancement]` (upstream is self-consistent and a different choice would be better). Add `parity-pending` while `SPYRES` code still departs from upstream at that point, naming the package that restores upstream behaviour, and `needs-confirmation` until the upstream lines have been read at the tag. Add the issue's row to the register table of the deferred tracker it is filed under, in the same session, and cite the deferred issue number in a comment at the reproduced line. In-scope port work scheduled after `v0.1.0` (`#172`) is labelled `deferred-scope` and stays under `#140`.
   - **Existing departures are removed, not kept**: code already in the repository that improves on or "fixes" upstream (`#175`–`#178`) must be reverted back to upstream behaviour, with a deferred-register issue (`#727`) recording what was removed.
   - Where upstream reads past the end of an array or reads a variable it has not set, there is no defined behaviour to reproduce: return an explicit error on that path, open a deferred issue in the deferred register (`#727`) for it, and cite the issue at the erroring line (`#169`). The exception is a read of memory that upstream left holding values from earlier work, such as a recycled array (`#796`): when a test case depends on such a read, measure what MESA `26.4.1` actually reads with an instrumented copy of the reference build, reproduce exactly those values, record the emulation in the decision log and a deferred issue, and keep the explicit error wherever the memory is truly uninitialised upstream. If an upstream behaviour cannot be reproduced exactly for any other reason (for example, compiler-specific evaluation), stop and ask the project lead rather than choosing a substitute behaviour.
3. **One Rust Source, Two Numerics Modes & Three Fidelity Levels (`#165`)**:
   - **Strict mode (default)**: correctly rounded elementary functions via `spyres-math` backed by vendored `crlibm 1.0beta4` (`CRMATH 1.2`) in `spyres-crlibm-sys` (the **sole** crate containing `unsafe`, compiled with `#![deny(unsafe_op_in_unsafe_fn)]` and `// SAFETY:` comments on every `extern` call, while every other crate enforces `#![forbid(unsafe_code)]`), no fused multiply-add (`mul_add`), and upstream's exact order of operations (no algebraic rearrangement of formulas on the strict path). Strict mode is the **only** mode judged against MESA.
   - **Fast mode**: platform math, FMA, and vectorization permitted, built from the same Rust physics source (`AtomicU8` run-level mode selector) and validated against strict mode within stated tolerances.
   - **Three numerical fidelity levels**:
     1. *Level 1*: Strict mode is bit-identical across machines and thread counts (hard requirement, tested in CI on `ubuntu-latest` `x86_64` and `macos-latest` `aarch64` runners).
     2. *Level 2*: Strict-mode kernels are bit-identical to MESA wherever operations can be made the same in the same order (hard requirement per kernel, tested against exact hexadecimal MESA outputs).
     3. *Level 3*: Uncapped strict trajectories reproduce MESA `26.4.1`'s full history bit-for-bit across every column, row, part, and non-provenance header scalar, matching exact per-stage step counts, upstream termination, and byte-equal declared artifacts (`#143`); `"tolerance pass"` runs (`#143`, `#969`) are tracked separately under declared gaps and the first differing step/model is driven toward zero.
   - Physics crates must never call platform transcendental methods (`f64::exp`, `ln`, `log10`, `powf`, `powi`, ...) or `mul_add` directly (enforced via workspace `clippy.toml` `disallowed-methods` and `crates/spyres-math/tests/routing_governance.rs`).
4. **Canonical Rust, Python Front End, Derived JAX (`#165`, `#166`)**:
   - Rust (`crates/`) is canonical. JAX (`src/spyres/`) is a derived layer for automatic differentiation and batching, validated against Rust strict mode and **never** treated as an upstream parity oracle (`#166`).
   - The JAX `star`, `binary`, and `astero` engine code is **frozen** until the Rust engine passes the upstream-history harness (`#143`, `#166`); do not edit frozen JAX engine files. A test comparing Rust with JAX that fails because Rust was changed to follow MESA is marked `xfail(strict=True)` citing `#295` and declared in `known_gaps.toml`, with its bound unchanged; do not loosen the bound or adjust the measured value (`#169`). The one exception is a default argument value that mirrors a Rust control default: when the Rust default changes to match MESA `26.4.1`, the same value may be changed in a frozen file in the same pull request, together with any test literal that repeats it. Algorithms, formulas, signatures and anything else in those files stay frozen.
5. **Scope, Test-Driven Port Order, Bundled Codes & Plotting (`notes/SCOPE.md`, `#147`, `#170`–`#173`)**:
   - Port order is derived from what the next test cases need using the per-case unsupported-feature report (`#147`), never from what is easiest to port.
   - Everything MESA ships is in scope: `GYRE` (`#170`) and `ADIPLS` (`#171`) are ported when test cases need them and are required for `v0.1.0` (the existing in-house pulsation solver is scaffolding and no case depending on it counts as passing). `STELLA` (`#172`) and the 32 `star/dev_cases_*` development cases are confirmed for after `v0.1.0`. Python plotting replacing `pgstar` and `pgbinary` is built incrementally alongside the port (`#173`); for `v0.1.0` it broadly reproduces the upstream panels the test inlists enable, and the full plotting revamp is `v0.4.0` (`#804`).
6. **Release Roadmap After `v0.1.0` (`#804`)**:
   - `v0.2.0` is the migration contract, built before any departure from upstream: a searchable map from every MESA `26.4.1` control, column, hook and routine to its SPYRES counterpart; a converter from MESA setups into a versioned intermediate configuration schema that reports a status for every input item; hook and field mapping with generated skeletons for `run_star_extras.f90`; and a procedure for porting later MESA releases. From `v0.2.0` on, every change updates the map and the converter in the same pull request.
   - `v0.3.0` unpins from MESA (simplification, code review, Rust performance; departures recorded in the map and kept only with the project lead's approval), keeping the `v0.2.0` engine frozen and selectable as `mesa-26.4.1` beside the improved `spyres` engine; from then on a run has three settings, physics, arithmetic (`exact` or `fast`) and backend (`rust`, `jax`, `auto`), defaulting to `spyres`, `fast`, `auto` and recorded in every output (`#804`); `v0.4.0` builds the Python front end on the configuration schema with full plotting, and `v0.5.0` adds JAX vectorization and automatic differentiation.
   - Before `v0.1.0`, Python work is limited to what running and testing the cases needs (the PyO3 bridge, the harness and command line, the existing tests). Python mirrors of Rust functions wait for `v0.4.0` and the JAX re-derivation for `v0.5.0`.

## Commands

- **Fetch & Verify Data and Test-Input Bundles**:
  ```bash
  spyres data fetch --include-test-inputs
  spyres data verify --include-test-inputs
  spyres data status
  ```
- **Optional Local Mirror of GitHub Actions CI** (hosted PR CI is the gate, `#1280`):
  ```bash
  bash scripts/verify_ci.sh
  ```
- **Python Unit Suite, Linting, Formatting & Strict Type Checking**:
  ```bash
  pytest
  ruff check src tests scripts/docs scripts/check_strict_determinism.py scripts/mesa_reference/measure_mesa_spread.py
  ruff format --check --line-length 80 src tests scripts/docs scripts/check_strict_determinism.py scripts/mesa_reference/measure_mesa_spread.py
  mypy --strict src tests scripts/docs scripts/check_strict_determinism.py scripts/mesa_reference/measure_mesa_spread.py
  ```
- **Known-Gaps, Module-Hex & Strict-Determinism Gates (`#144`, `#165`)**:
  ```bash
  python -m spyres.testing.harness.known_gaps_gate --fail-on-imperative-skips
  python -m spyres.testing.probes.module_hex_gate --check-summary
  python scripts/check_strict_determinism.py
  ```
- **Rust Workspace Tests, Docs & Clippy Gate**:
  ```bash
  cargo test --workspace --exclude spyres-py --release
  cargo clippy --workspace --all-targets -- -D warnings
  RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --exclude spyres-py
  ```
- **Documentation & Executable Snippet Gate**:
  ```bash
  pytest tests/dashboard_docs/test_docs_snippets.py -v
  mkdocs build --strict
  ```
- **Incremental Case Tracer, Upstream-History Harness & Progress Dashboard (`#143`, `#163`, `#165`, `#174`)**:
  ```bash
  spyres trace star <case> --out <out_dir> [--numerics-mode strict|fast --timeout-sec 600 --max-rss-gb 6.0]
  spyres trace binary <case> --out <out_dir> [--numerics-mode strict|fast --timeout-sec 600 --max-rss-gb 6.0]
  spyres trace astero <case> --out <out_dir> [--numerics-mode strict|fast --timeout-sec 600 --max-rss-gb 6.0]
  spyres harness table --check
  spyres harness run --preset pr-ci --timeout-sec 480 --max-rss-gb 6.0 --markdown-out case_table.md --json-out case_table.json --enforce-step-counts --gate [--numerics-mode strict]
  spyres harness run --preset all --numerics-mode strict --jobs 2 --timeout-sec 600 --max-rss-gb 5.5 --markdown-out case_table.md --json-out case_table.json --enforce-step-counts --gate
  spyres dashboard verify-manifest
  spyres dashboard render
  spyres dashboard check
  ```
  Single cases run on hosted runners without the shared machine's compute slots through `case-run.yml` (modes `harness`, `trace`, `compare`; one job per case, at most 16): `gh workflow run case-run.yml --ref <branch> -f cases="star/high_z star/ns_h" -f mode=compare`.
  Testing is tiered (`#682`, `#143`). Every push runs `ci.yml` (T0). A train pull request (`train-*`) adds macOS bit-identity and the canary: the strict `"pass"` cases projected to finish within 600 s, run uncapped (T1). A train merges on T1 (`#979` and companion `#978`, which adds `--gate` `"lost bit-identity"` enforcement in `baseline_regression.py` and updates `known_gaps.toml`, land in one joint train so `T1` canary selection never drops to zero). The full strict campaign (`campaign.yml`, 16 shards packed by MESA wall time; each case is bounded by a step cap of 1.5 times MESA's steps over the case, a definitive `fail (step overrun)`, instead of a wall-clock budget; cases without a MESA reference run a 30-minute smoke, and cases of a shard that never reported stay `untested` per `#640`, while `inconclusive` (`timeout`/`oom_killed`) on a non-identical case must either carry a declared `[[gaps]]` entry or fail the gate) runs nightly on `main` only when `main` has moved (T2), judging all cases by full-history bit-identity, preserving per-case `LOGS/` outputs (including multi-stage `stage_logs/` snapshots) as shard artifacts, and reporting strict `"pass"` separately from `"tolerance pass"` (with `"unmeasured (pre-strict)"` legacy baseline rows excluded from pass counts). Profiles, photos, and final `.mod` files are not yet compared in the harness (`#1024`). T2 never gates a merge, and the baseline, gap ledger and case table are regenerated from it in a follow-up pull request. Locally, run at most one full SPYRES or MESA campaign at a time with `--jobs 2 --max-rss-gb 5.5 --timeout-sec 600` (local campaign budget, `#382`); running SPYRES and MESA campaigns concurrently exhausts 15 GiB hosts. Reuse the committed `benchmarks/history_harness/baseline_run_26_4_1.json` as the `before` snapshot whenever `main` has zero un-baselined engine commits since the last recorded baseline; when a fresh `before` run is required, build a non-editable wheel from a detached `main` worktree so active development environments are not modified while heavy campaigns stay serialized. Keep CI `timeout-minutes` headroom at `>= 45` minutes for Rust workspace and E2E jobs and `>= 75` minutes for `cargo llvm-cov` so post-step `Swatinem/rust-cache` uploads complete on cold runners.

## How to Pick Up an Audit Package (`#140`)

1. **Read Before Acting**: Read `#140`, `notes/SCOPE.md`, `notes/audit/coverage-map.md`, the target sub-issue, and every issue it links. Because most audit entries came from source reading, verify each cited finding against both `SPYRES` and upstream MESA `26.4.1` before changing code; if a finding does not hold, document why in a comment on the issue.
2. **One Issue, One Branch, One Pull Request**: Claim an unclaimed sub-issue of `#140` in an issue comment, create branch `<issue>-<slug>` from `main`, open an early draft pull request, and post progress comments on the issue so interrupted work survives. Never run packages in the same collision group concurrently (`#147`, `#150`, `#152` on the `star` step driver and solver; `#148`, `#154` on model initialization).
3. **Translate Upstream Faithfully**: Port upstream's algorithm in upstream's order of operations; do not substitute a simpler stand-in routine under the same name, and do not rearrange arithmetic on the strict path. Cite upstream `<module>/private/<file>.f90:<line>` for every behavioural change.
4. **Fail Loudly on Unsupported Inputs (`#147`)**: Unknown controls, unhandled option strings, missing data tables, and unreadable model files must return explicit errors, never silent defaults or synthesized fallbacks.
5. **Bit-Identical Refactors**: Pure structural refactors are allowed only when strict-mode output is bit-identical before and after, verified with the harness.
6. **Closing a Package on Evidence (`#145`)**: A package is closed on evidence, not on a reviewer's sign-off. The authoring agent closes its own package issue once all of the following hold:
   - The pull request is merged.
   - A closing comment on the issue lists every acceptance criterion with a link to its evidence: a CI run, a script-generated artifact committed in the repository (case table, comparison report, reference vectors), or a `file:line`. A statement by the author without such a link is not evidence.
   - Any closing comment or pull-request body that cites `routine_table`, `oracle_provenance`, or `python_inventory` must cite the published docs site ledger pages (`benchmarks/routine-table.md`, `benchmarks/oracle-provenance.md`, `benchmarks/python-inventory.md`), the CI `audit-renders` run artifact, and the local generator command (`python scripts/dashboard/build_routine_table.py` / `python scripts/dashboard/build_python_inventory.py`, `#1279`).
   - Every criterion that concerns agreement with MESA is evidenced by a script-generated comparison against real MESA `26.4.1` output, where the reference file's own header records the MESA version string, compiler and SDK. The agent that has the local MESA `26.4.1` build runs that comparison itself and commits the reference outputs with the recipe that produced them.
   - Any criterion not met is named and moved to a specific open issue in the closing comment.

   If a criterion cannot be evidenced, the package stays open with a comment saying which one and what is needed. The independent review audits closed packages afterwards and reopens any whose evidence does not hold.

## Verification, Expected Values, Pass Criteria & Reporting Rules (`#145`)

- **Lead**: Josh Speagle (`joshspeagle`). Correctness and exact upstream fidelity come first, API clarity and documentation second, and throughput third. Performance is never a merge gate ahead of verified correctness.
- **Definition of Passing (Strict `"pass"` vs. `"tolerance pass"`, `#143`, `#969`)**:
  - An upstream `star`, `binary`, or `astero` test case counts as a strict `"pass"` **only** when:
    1. Upstream's inlists run unmodified in `"strict"` mode (`--numerics-mode strict`), with only the logic present in upstream's own `run_star_extras.f90` or `run_binary_extras.f90`, zero unsupported controls ignored, and zero pulsation scaffolding.
    2. Evolution reaches upstream's own physical or extras termination condition uncapped.
    3. Every stage takes exactly as many steps as MESA `26.4.1`'s own run of that stage (`#546`, enforced by `--enforce-step-counts`; binary cases count binary models, `#693`); a different step count means something departs from upstream.
    4. Every history file across every part (including multi-stage `stage_logs/` snapshots for shared-`LOGS` `star` cases and unthinned `53`-column `astero` search `tracks/`) and all non-provenance header scalars (excluding only `date`, `compiler`, `build`, `MESA_SDK_version`, and `math_backend` unless `--strict-headers` is passed) compare **bit-identical** (`0 ULP` IEEE-754 bits on floats, exact equality on integer/string tokens; every column MESA writes and every row at matching interval cadence, `exact_row_match=True`) to a stored un-thinned real-MESA `26.4.1` run (`mesa-histories-v4`), and any declared artifact file is **byte-identical** (`#143`).
  - A strict, uncapped, non-diagnostic run with exact per-stage step counts and upstream termination that satisfies the manifest history tolerances (`#143`) or artifact format precision (`#606`), **but is not bit-identical across the full history or byte-identical on declared artifacts**, is reported separately as `"tolerance pass (#NNN)"` (summarized as `"tolerance pass"`). `"tolerance pass"` never counts toward strict passes or `v0.1.0` completion and must be declared in `benchmarks/history_harness/known_gaps.toml` linked to an open issue (`#143`).
  - Any uncapped strict run failing bit-identity or artifact byte-identity with no declared gap entry is reported as `"fail (not bit-identical)"` (an undeclared failure), and a multi-stage shared-`LOGS` `star` case missing per-part `stage_logs/` on either side is reported explicitly as `"fail (missing stage_logs)"`. Legacy stored baseline rows written without strict full-history or artifact byte-identity evidence are labeled `"unmeasured (pre-strict)"` and never count toward `"pass"` totals. Any run with a step cap or without a real-MESA `26.4.1` history comparison must be reported strictly as `"smoke: N steps"`. A case whose `26.4.1` reference history is not yet available is reported as `"no reference yet"`, never as passing or failing.
  - A run that continued past unsupported controls (`--allow-unsupported-controls`, `#147`) did not do what the inlist asks. The harness reports it as `"diagnostic (N controls ignored)"` and it never counts as `"pass"` or `"tolerance pass"` (`#147`).
  - Every trajectory-changing pull request must include the script-generated before-and-after case table and trajectory comparison figure (`#143`, `#173`).
  - The harness compares every uncapped strict run with the committed baseline run and `--gate` fails when a case stops taking steps, loses upstream's termination condition, loses bit-identity, or leaves manifest tolerance (`#143`). The baseline is a regression snapshot. A pull request that makes a case worse on purpose updates the baseline with `--update-baseline` and says which cases moved and why.
- **Forbidden Pass-Manufacturing Practices**:
  - Never make a test or case pass by loosening a tolerance (`#145`), changing an expected value, capping step counts, adding `#[ignore]` or `xfail`, clamping physical state, adding convergence fallbacks, or branching on a test-case name or mass range.
  - Library crates (`crates/spyres-*`) must contain **zero** test-case names (`"double_bh"`, `"hb_2M"`, ...) or case-specific parameter overrides, with no exception for files named as harnesses or extras: the existing `tier1_extras.rs` to `tier5_extras.rs` and the case-name branches in `star_job_init.rs` are removed under `#148`. Per-case hooks live in test-side code and port only what upstream's own `run_star_extras.f90` or `run_binary_extras.f90` does.
- **Declared Known-Gaps Merge Gate (Replacing `"All Green Before Merge"`, `#144`)**:
  - Removing fabricated behaviour or placeholder physics is expected to make unfinished cases fail; a failing case due to unported physics is an accurate measurement.
  - Record all unfinished or non-bit-identical history cases (`[[gaps]]`, including `"tolerance pass"` milestones) and code-level test suppressors (`[[test_gaps]]`) in the single declared ledger `benchmarks/history_harness/known_gaps.toml` with an open `#<issue>` link (`#144`, `#969`). CI gates on **zero undeclared failures**, **zero stale gaps** (declared gaps that start passing fail the gate), **zero vacuous skips** (`SPYRES_REQUIRE_ZERO_SKIPS=1` defaults active in every environment so missing inputs fail tests rather than passing), and Level-2 `module_hex` non-regression (`benchmarks/module_hex/known_module_gaps.toml`). Every `#[ignore]` or `xfail(strict=True)` in the repository must carry an open `#<issue>` link and appear bijectively in `benchmarks/history_harness/known_gaps.toml`.
- **Expected Values & Regression Snapshots (`#146`)**:
  - Any commit that modifies a pinned numeric literal in a test, fixture, or manifest must state in the commit body: (a) the old value, (b) the new value, and (c) the independent source of the new value.
  - Self-generated `SPYRES` outputs used for internal regression or cross-backend consistency checks must be named `"regression snapshots"`, stored separately from upstream MESA references, and never labelled `"golden"`, `"reference"`, `"parity"`, or `"Fortran"`.
- **Generated Scorecards & Evidence-Gated Status (`#174`, `#1279`)**:
  - All status tables, case scorecards, and dashboard metrics in `README.md` and `docs/` are generated by script from repository inputs and per-module registry fragments (`benchmarks/dashboard/{port_manifest,test_taxonomy,port_status_na,routine_map_allowlist}/`), never typed by hand; composite TOMLs and generated audit/dashboard renders (`routine_table.*`, `oracle_provenance.*`, `python_inventory.*`, `docs/benchmarks/coverage-map.md`, `docs/benchmarks/module-scorecard.md`, `docs/benchmarks/progress-dashboard.md`) are validated in memory in CI, rendered into the docs site (`benchmarks/{routine-table,oracle-provenance,python-inventory}.{md,json}` via `scripts/docs/mkdocs_hooks.py`), and uploaded as the CI `audit-renders` artifact (`#1179`, `#1279`), not committed.
  - Do not write completion claims into `notes/`. Any milestone marked complete requires evidence generated outside the authoring session (a CI artifact or a verified real-MESA comparison).
  - In the port manifest (`#174`), a file's status may be raised only in a pull request that supplies the required evidence; lowering a status is always permitted.
- **Restricted Vocabulary & Plain Non-Verification Disclosure**:
  - Never write `"verified"`, `"parity"`, `"golden"`, `"green"`, or `"complete"` about anything not measured against real MESA `26.4.1` in that pull request. Every pull request must state plainly what was **not** verified.
  - Keep unconfirmed numerical or physical hypotheses out of rule files until demonstrated against a real-MESA run.
- **Decisions, Commits & GitHub Hygiene**:
  1. Record every non-obvious choice affecting behaviour, public API shape, array indexing, tolerances, defaults, or workflow in the maintainers' local decision log, with rationale and rejected alternatives, and cite the GitHub issue (not a decision number) in code, documentation, commits, and pull requests. Keep each entry to the decision, the reason and the alternatives (about 20 lines; file lists and verification commands belong in the commit body).
  2. Write descriptive multi-line commit bodies stating (a) what changed module by module, (b) the upstream MESA `file:line` reference (plus old/new values and source for any literal change), and (c) the verification commands executed.
  3. Keep all committed files, commits, issues, pull requests, and comments strictly public-facing with zero machine-specific paths, local file URIs, local hostnames, or private environment names.
  4. Preserve native `git config` author/committer settings, include a `Co-Authored-By:` trailer for the active agent, and end agent-authored GitHub issue bodies, PR descriptions, and comments with `---` and an italicized attribution footer naming the agent that performed the work (`_Generated by [Claude Code](https://claude.ai/code)_`, `_Generated by [Antigravity](https://antigravity.google)_`, or `_Generated by [OpenAI Codex](https://openai.com/codex)_`).
  5. Tracking-only pull requests (`notes/`, rule files, issue trackers) may merge immediately to `main` without waiting for code CI once local hygiene checks pass; code pull requests must pass the pre-review checklist, independent review, and GitHub Actions CI (the verification gate, `#1280`) (`gh api .../runs`) on the PR branch and `main` under the **declared-known-gaps merge gate** (`benchmarks/history_harness/known_gaps.toml`, zero undeclared failures, zero stale gaps, and zero vacuous skips).

## Code Structure, Precision & Documentation Standards

- **Upstream Fidelity Outranks File-Length Targets (`#145`)**: Target `<= 400` LOC (`600` LOC ceiling) as an **advisory** guideline for new infrastructure modules, with an explicit exception whenever mirroring an upstream Fortran file or subroutine one-to-one. Never split a cohesive algorithm mid-concept or pack unformatted lines (`#[rustfmt::skip]`) to stay under a line count.
- **Precision & Determinism**: Use `float64` (`f64`, `np.float64`, `jnp.float64`) throughout, and explicit `np.random.default_rng(seed)` or `jax.random.key(seed)` for stochastic tests.
- **Documentation & Prose Style**: Pair physical and statistical intuition with exact technical terminology across docstrings and documentation. Document array shapes and CGS/solar units in Google-style docstrings (`Args:`, `Returns:`, `Raises:`). Avoid prose em-dashes, mannered metaphors, and mid-sentence setup-and-reveal colons.
