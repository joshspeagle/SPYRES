# Rust Extras Build and Loading Model (`v0.2.0`, `#2002`)

- **Status:** Approved (D-3) (`#2002`, tracker `#1809`)
- **Decision Date:** 2026-12-19 (project lead decision recorded in `#2002`)
- **Companions:** [Config Schema v1](config-schema-v1.md) (`#1824`), [Settings & Conflict Contract](settings-contract.md) (`#1810`), [Rust Extras API Reference](../reference/rust-extras-api.md) (`#1833`)
- **Downstream Work:** Trait freeze landed (`#1833`, `examples/extras/`), worked Rust examples (`#1834`), `rust-extras` campaign mode (`#1835`), `spyres run` (`#1828`)

---

## 1. Decision and Rejected Alternatives

`spyres-config/1` binds custom extras hooks by name, such as `handler = "my_project::CoreDragExtras"` (`docs/design/config-schema-v1.md`). The Python wheel ships a precompiled `spyres._rust` extension (`crates/spyres-py`), does not bundle `examples/`, and cannot link test-case handlers into `crates/spyres-*` without violating the repository rule against test-case names in library crates (`#148`).

### Adopted Model (`v0.2.0`)

User Rust extras build as a **user Cargo crate with its own small runner binary**, depending on the `spyres-*` crates by git tag. The `spyres-*` crates are **not** published to crates.io in `v0.2.0`. The licence revisit (`#477`) remains parked until `v0.3.0`.

This model preserves static type checking on `StarExtras`, `BinaryExtras`, and `AsteroCaseHooks`, keeps `#![forbid(unsafe_code)]` intact across every crate outside `spyres-crlibm-sys`, and prevents dynamic ABI mismatches between a wheel and an external compiler toolchain.

### Alternatives Not Taken for `v0.2.0`

| Alternative | Why Not Taken for `v0.2.0` |
|---|---|
| PyO3 plugin `cdylib` generated from a template and loaded by `spyres run` | Requires matching Python ABI, PyO3 version, and Rust build flags across the wheel and plugin, while bypassing static linking against `spyres-*` traits. |
| Fixed C-ABI dynamic plugin (`.so` / `.dylib`) | Requires `unsafe` library loading and FFI shims, conflicting with `#![forbid(unsafe_code)]` across all workspace crates except `spyres-crlibm-sys`. |
| Publish `spyres-*` crates to crates.io now | Blocked on the licence revisit (`#477`), parked for `v0.3.0`. |

---

## 2. User Extras Crate Layout

A user extras project is a standard Cargo binary crate that pins a release tag of `https://github.com/joshspeagle/SPYRES` (for example `v0.2.0` once tagged; the current release tag format is `v0.1.0`). Dependencies use explicit git coordinates rather than crates.io versions:

```toml
# Cargo.toml (user extras project; #1833 merged at c197de63c; illustrative layout pending #1828 and the v0.2.0 tag)
[package]
name = "my_project"
version = "0.1.0"
edition = "2021"
publish = false

[dependencies]
spyres-star = { git = "https://github.com/joshspeagle/SPYRES", tag = "v0.2.0" }
# Add spyres-binary and spyres-astero when those suites are used.
# spyres-binary = { git = "https://github.com/joshspeagle/SPYRES", tag = "v0.2.0" }
# spyres-astero = { git = "https://github.com/joshspeagle/SPYRES", tag = "v0.2.0" }
# Add spyres-runner only when executing staged multi-stage test_suite directories.
# spyres-runner = { git = "https://github.com/joshspeagle/SPYRES", tag = "v0.2.0" }

[lints.rust]
unsafe_code = "forbid"
```

Recommended directory layout:

```text
my_project/
  Cargo.toml
  Cargo.lock          # pins exact resolved commits for reproducibility
  spyres.toml         # spyres-config/1 file naming handler = "my_project::CoreDragExtras"
  src/
    main.rs           # reads spyres.toml, dispatches handler, invokes stage runner
    core_drag.rs      # implements StarExtras (and BinaryExtras / AsteroCaseHooks if needed)
```

### Frozen Crate-Root Entry Points (`#1833`)

The workspace re-exports the hook traits, companion handles, config bundles,
field accessors, and runners at crate roots so downstream crates never depend
on internal module paths (see [Rust Extras API Reference](../reference/rust-extras-api.md)):

- `spyres_star`: `StarExtras`, `DefaultStarExtras`, `ExtrasDirective`, `RspBuildOutcome`, `StarError`, `StarLogsOptions`, `InlistLoadOptions`, `ConfigLoadOptions`, `StarConfigBundle`, `load_star_config`, `run_do_one_stage`, `run_do_one_stage_from_config_stage`, `run_multi_stars_stage_from_config`, companion handle/hook types, and read-only field accessors (`StarModel::get_field`, `StarFieldValue`, `FieldDescriptor`, `FieldLookupError`, `STAR_FIELD_CATALOG`).
- `spyres_binary`: `BinaryExtras`, `BinaryExtrasAction`, `DefaultBinaryExtras`, `BinaryCeOtherHooks`, `BinaryLogsOptions`, `BinaryConfigBundle`, `load_binary_config`, `run_binary_case`, `run_binary_case_from_config_with_logs_and_record`, and read-only field accessors (`BinarySystem::get_field`, `BINARY_FIELD_CATALOG`).
- `spyres_astero`: `AsteroCaseHooks` (aliased as `AsteroExtras`), `AsteroSearchControls`, `AsteroConfigBundle`, `load_astero_config`, `run_star_astero_with_case_hooks`, and `run_star_astero_from_bundle_with_case_hooks`.
- `spyres_runner`: `run_star_config_with_run_record`, `run_binary_config_with_run_record`, `run_astero_config_with_run_record`, and the Layer-4 `run_*_test_suite_case_with_*` staging wrappers.

`examples/extras/` now implements the standalone workspace boundary from Section 3 with `T_tau_gradr` as its first worked example; remaining cases move in `#1834` and `spyres run` lands in `#1828`.

### Runner Binary Contract

The user crate's `src/main.rs` follows four rules:

1. **Read one `spyres-config/1` file:** Parse `spyres.toml` (path passed on the command line), reject unknown schema versions and unknown fields, and resolve relative `[inputs]` paths against the directory containing `spyres.toml`.
2. **Enforce the unported-Fortran gate:** If `[extras]` (or any `[stages.extras]`) carries `status = "unported_fortran_stub"`, exit non-zero before step 1 naming `fortran_source`, `detected_hooks`, and `stub_path` (`docs/design/config-schema-v1.md`).
3. **Select the handler by explicit static dispatch:** Match `extras.handler` against compiled types in `main.rs` (for example `"my_project::CoreDragExtras" => CoreDragExtras::default()`). When `extras.language = "none"`, construct `DefaultStarExtras` or `DefaultBinaryExtras` (or pass `None` for `AsteroCaseHooks`). If `extras.language = "python"` or if `extras.handler` matches no compiled arm, exit non-zero before step 1 printing the requested handler and the list of handlers linked into the binary.
4. **Execute and record provenance:** Run the configured stages through the suite runner matching `run.suite`, propagate `run.arithmetic` (`"strict"` default or `"fast"`) and `run.threads`, and write `LOGS/`, checkpoints, and `run_record.json` matching the [Settings & Conflict Contract](settings-contract.md).

```rust
// Illustrative dispatch shape for src/main.rs (exact config loader lands in #1828 and #1833).
#![forbid(unsafe_code)]

fn dispatch_star_handler(
    handler: &str,
) -> Result<Box<dyn spyres_star::StarExtras>, String> {
    match handler {
        "my_project::CoreDragExtras" => Ok(Box::new(core_drag::CoreDragExtras::default())),
        other => Err(format!(
            "unknown Rust extras handler '{other}'; linked handlers: \
             [my_project::CoreDragExtras]"
        )),
    }
}
```

---

## 3. Layout and CI Build of `examples/extras/`

`examples/extras/` provides the standalone workspace boundary (`#1833`) with `T_tau_gradr` as its initial worked example; `#1834` ports the remaining manifest cases (81 custom-handler cases plus 25 default no-custom cases) into it.

### Standalone Workspace Outside `crates/spyres-*`

`examples/extras/` lives as a **standalone Cargo workspace** (`examples/extras/Cargo.toml` declaring `[workspace]`) outside the root `Cargo.toml` members list:

- **Dependencies:** Path dependencies to `../../crates/spyres-star`, `../../crates/spyres-binary`, `../../crates/spyres-astero`, and `../../crates/spyres-runner` (using local paths inside the monorepo while remaining identical in shape to a git-tag user crate).
- **Safety and packaging:** Sets `publish = false` and `[workspace.lints.rust] unsafe_code = "forbid"`.
- **Binary:** Exposes one runner binary (for example `spyres-examples-extras`) linking the worked-example handlers by explicit static dispatch and accepting case-selection arguments from the history harness (Section 4).
- **Reverse dependency ban:** No `crates/spyres-*/Cargo.toml` may depend on `examples/extras/`.

Keeping `examples/extras/` as a standalone workspace rather than a root workspace member avoids coupling root `cargo clippy --workspace`, `cargo doc --workspace`, `cargo_test_shard.py` workspace shards, and Python sdist packaging to 106 example handlers. The trade-off is a separate `examples/extras/Cargo.lock` and a separate build step in CI; both share the runner's `CARGO_TARGET_DIR` cache key if configured explicitly.

### CI Build Placement

The follow-up PRs (`#1833`, `#1834`, `#1835`) wire `examples/extras/` into CI without editing `crates/spyres-*`:

- **Pull-request CI (`.github/workflows/ci.yml`):** Add a build and lint check running `cargo clippy --manifest-path examples/extras/Cargo.toml --all-targets -- -D warnings`, `RUSTDOCFLAGS="-D warnings" cargo doc --manifest-path examples/extras/Cargo.toml --no-deps`, and `cargo test --manifest-path examples/extras/Cargo.toml --profile ci`. Until `scripts/ci/select_jobs.py` adds a dedicated class for `examples/extras/`, changes under `examples/` classify as `other` and trigger every CI job group conservatively.
- **Hosted campaign (`.github/workflows/campaign.yml` and `.github/workflows/campaign-shard.yml`):** Build the `examples/extras/` runner binary once per shard with `--release` before invoking the harness in `rust-extras` mode (Section 4), reusing the shard's Rust cache.

---

## 4. History Harness Invocation for `rust-extras` Mode (`#1835`)

Today `benchmarks/history_harness/case_manifest.toml` sets `extras_factory = "tests.case_extras:resolve_case_extras"` under `[defaults.<suite>]`. `spyres harness run` loads that Python factory and calls into `spyres._rust` (`trace_binary_case`, `trace_astero_case`, or the star worker subprocess).

In `#1835`, the harness adds a `rust-extras` execution mode alongside the existing Python-handler mode without deleting `tests/case_extras/*.py`:

- **Mode selection (proposed CLI interface for `#1835`):** Add explicit flags on `spyres harness run` to choose Rust extras execution and supply the compiled runner binary path (for example `--extras-mode rust --rust-extras-bin <path>`), defaulting to the existing Python-handler mode so current workflows keep identical behavior.
- **Subprocess invocation:** For each selected case `(suite, case)`, the harness spawns `<rust-extras-bin>` in place of the Python worker and skips importing `tests.case_extras`.
- **Proposed per-case inputs:** The harness passes a JSON request or explicit CLI flags specifying:
  - `suite` (`star`, `binary`, or `astero`) and `case` name;
  - staged `case_dir` and `output_dir`;
  - execution controls matching `spyres harness run`: `max_steps`, `skip_optional`, `respect_intervals`, `write_profiles`, `is_logs_dir`, `numerics_mode`, and `allow_unsupported_controls`;
  - photo-restart target arguments when `--photo-restart-check` or `--photo-restart-only` is active;
  - isolated environment variables including `SPYRES_RATES_CACHE`, `RAYON_NUM_THREADS`, `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, and `MKL_NUM_THREADS`.
- **Outputs:** The binary writes the standard MESA-format outputs into `output_dir` (`LOGS/`, `LOGS1/`, `LOGS2/`, `binary_history.data`, astero tracks/results, final `.mod`, photos, and declared artifacts) and emits one structured JSON result file recording termination code, per-stage step counts, Newton and retry counts, elapsed wall time, and any error string.
- **Fail-closed error handling:** If the binary is missing, exits non-zero, omits the JSON result file, or does not recognize `(suite, case)`, the harness records the case as failed. It never falls back to `tests.case_extras`.
- **Comparison and merge:** The harness feeds the outputs through the same history, declared-artifact, step-count, and photo-restart comparators used for the Python-handler campaign, merges shards with `spyres harness merge`, and checks the `rust-extras` report against both MESA `26.4.1` references and the Python-handler campaign report (`106/106` cases and `67/67` restarts as targeted in `#1835`).

---

## 5. Behavior of `spyres run` When a Rust Handler Is Missing (`#1828`)

The published Python wheel contains only `spyres._rust` and cannot dynamically load external Rust crates. When `spyres run <config_or_work_dir>` (`#1828`) parses a `spyres-config/1` file:

1. **Unported-Fortran gate runs first:** If `[extras]` or any `[stages.extras]` has `status = "unported_fortran_stub"`, abort before step 1 with the message required by `docs/design/config-schema-v1.md` §6 (`fortran_source`, `detected_hooks`, `stub_path`).
2. **Missing Rust handler aborts before step 1:** If `language = "rust"` and `handler` is set (and `status` is active or omitted), `spyres run` fails immediately with a non-zero exit code. It never falls back to `DefaultStarExtras`, `DefaultBinaryExtras`, Python hooks, or a no-op run.
3. **Required diagnostic fields:** The error message prints:
   - the config file path and table name (`[extras]` or `[[stages]][i].extras`);
   - the requested `handler` identifier (for example `my_project::CoreDragExtras`);
   - the reason (`spyres._rust` does not load external Rust crates dynamically);
   - the explicit build and run step: build the user extras Cargo crate (`cargo build --release`) and execute its runner binary against the same `spyres.toml`, or change `language = "python"` only when supplying a Python handler.
4. **Symmetric check in Rust runner binaries:** A compiled Rust runner binary that receives `language = "python"`, or a `language = "rust"` `handler` absent from its static dispatch table, likewise aborts before step 1 naming the config location, requested handler, and linked handlers.

---

## 6. CI Check for Zero Test-Case Names Under `crates/spyres-*`

Repository governance (`#148`) forbids test-case names and case-specific parameter overrides inside library crates (`crates/spyres-*`). The follow-up implementation PR adds an automated check (for example under `scripts/audit/` or `scripts/ci/`) wired into the `docs` job in `.github/workflows/ci.yml` so it runs on every pull request regardless of path selection.

### Inputs

- All non-test Rust source files under `crates/spyres-*/src/**/*.rs`, excluding `src/unit_tests/`, `*_tests.rs`, and `#[cfg(test)]` items.
- All `crates/spyres-*/Cargo.toml` manifests.
- The 106 `(suite, case)` entries loaded from `benchmarks/history_harness/case_manifest.toml` (`90 star`, `8 binary`, `8 astero`).
- An explicit, reviewed allowlist of exact collisions where an upstream MESA namelist control shares a string with a test-case name, cross-checked against `crates/spyres-schema/data/mesa_26_4_1_namelist_keys.txt`.

### Matching Rules

1. **String-literal scan (non-comment code):** Strip line (`//`, `///`, `//!`) and block (`/* ... */`) comments so upstream provenance citations in comments do not trigger false positives. Parse standard (`"..."`) and raw (`r#"..."#`) string literals and fail on any literal that:
   - equals `<case>` for any manifest entry (unless allowlisted as a genuine MESA control name);
   - equals `<suite>/<case>` for any manifest entry;
   - contains `test_suite/<case>`.
2. **Exact-token matching avoids substring noise:** Matching whole quoted literals rather than arbitrary identifier substrings prevents false positives on genuine MESA controls and API names (for example `magnetic_braking_gamma`, `use_other_accreted_material_j`, and `astero_gyre_get_modes`).
3. **Current known collisions:** Scanning the repository at commit `ee20ec329` shows exact non-test string-literal hits only on two genuine MESA control names (`"evolve_both_stars"` in `binary_job` and `"accreted_material_j"` in `controls`), confirming the allowlist stays small and auditable. (Two additional hits live in `crates/spyres-runner/src/astero_tests.rs`, which is a unit-test file excluded above.)
4. **Dependency-boundary check:** Fail if any `crates/spyres-*/Cargo.toml` references `examples/extras` in `[dependencies]`, `[build-dependencies]`, or `[dev-dependencies]`.
5. **Anti-staleness:** Fail if any allowlist entry matches zero files, so retired exceptions cannot linger.

### Failure Behavior and Self-Test

- On any violation, exit non-zero printing `<path>:<line>`, the offending literal or dependency entry, the matched manifest `(suite, case)`, and the remediation (`move per-case handler code to examples/extras/ or tests/case_extras/`).
- Include a unit test asserting that a synthetic forbidden literal fails, a synthetic `examples/extras` dependency fails, an allowed colliding MESA control name passes, and a stale allowlist entry fails.

---

## 7. Open Implementation Tasks

| Issue | Scope | Dependency on This Note |
|---|---|---|
| `#1833` | Freeze `StarExtras`, `BinaryExtras`, and `AsteroCaseHooks` traits, accessor API, and create `examples/extras/` standalone workspace | Uses Section 2 and Section 3 |
| `#1834` | Port all 81 custom-handler cases (and confirm 25 default no-custom cases) into `examples/extras/` | Uses Section 3 |
| `#1835` | Add `rust-extras` subprocess mode to the history harness and `campaign.yml` / `campaign-shard.yml` | Uses Section 4 |
| `#1828` | Implement `spyres run` with explicit refusal for unlinked Rust handlers | Uses Section 5 |
| `#477` | Revisit crate licence and crates.io publication (parked for `v0.3.0`) | Referenced in Section 1 |
