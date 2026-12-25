# Repository Scripts Index

Developer, release-bundle, CI, documentation, and reference-MESA scripts live
under `scripts/`, organized by domain.

## Top-Level Entry Points

- `scripts/verify_ci.sh`: Clean-room local verification script mirroring CI
  checks (`cargo clippy`, `cargo doc`, `cargo test`, `maturin develop`, `ruff`,
  `mypy --strict`, generated-page `--check` gates, `mkdocs build --strict`,
  and `pytest`).
- `scripts/check_strict_determinism.py`: Cross-machine and 1-vs-4-thread
  strict determinism digest generator and comparator (`#165`).

## Subdirectories

### `scripts/data/` (Release `data-v1` Bundles & Committed Crate Fixtures)

Every script below remains a canonical producer of either a published `data-v1`
release asset in `src/spyres/data/bundles.toml` (with its SHA-256 manifest in
`src/spyres/data/bundle_hashes/`) or committed crate data/fixtures:

| Script | Canonical Output / Bundle (`bundles.toml`) | Notes |
| :--- | :--- | :--- |
| `build_ion_tables.py` | `crates/spyres-ionization/data/ion_tables_full.{bin,toml}` | Embedded `FMION001` ionization table (`Makefile` `data-ionization`) |
| `build_mesa_adipls_captures.py` | `mesa-adipls-captures-v1.tar.zst` (`mesa_adipls_captures`) | Writes `bundle_hashes/mesa_adipls_captures.sha256.tsv` |
| `build_mesa_artifacts.py` | `mesa-artifacts-v2.tar.zst` (`mesa_artifacts`) | Writes `bundle_hashes/mesa_artifacts.sha256.tsv` (`#1024`, `#1735`, `#1742`, `#1756`) |
| `build_mesa_field_types.py` | `tests/fixtures/mesa_field_types_26_4_1.tsv` | Parses `star_data/public/*.inc` and `binary/public/*.inc` for field types, ranks, shapes, and SHA-256 provenance (`#2245`; supports `--check`) |
| `build_mesa_full_chain.py` | `mesa-13bvn-full-chain-v1.tar.zst` (`mesa_13bvn_full_chain`), `mesa-12m-full-chain-v1.tar.zst` (`mesa_12m_full_chain`) | `on_demand = true` full-chain provenance & multi-stage reference bundles (`#866`, `#2210`) |
| `build_mesa_histories.py` | `mesa-module-hex-v1.tar.zst` (`mesa_module_hex`) + shared tar/sanitization helpers | `Makefile` `data-histories`; history archive assembly moved to `scripts/mesa_reference/assemble_mesa_bundle.py`, while `build_mesa_histories.py` provides canonical `sanitize_text_bytes`, `thin_history_preserving_mesa_header`, tar helpers, and `mesa_module_hex` packaging |
| `build_mesa_replay.py` | `mesa-replay-v1.tar.zst` (`mesa_replay`) | `on_demand = true` routine record/replay bundle (`#552`) |
| `build_mesa_stella.py` | `mesa-stella-v1.tar.zst` (`mesa_stella`) | `on_demand = true` per-program STELLA `ccsn_IIp` reference outputs (`#172`); writes `bundle_hashes/mesa_stella.sha256.tsv` |
| `build_mesa_stepdump_windows.py` | `mesa-stepdump-windows-v1.tar.zst` (`mesa_stepdump_windows`) | `on_demand = true` mid-run step-dump windows (`#608`) |
| `build_mesa_stepdumps.py` | `mesa-stepdumps-v3.tar.zst` (`mesa_stepdumps`) | Writes `bundle_hashes/mesa_stepdumps.sha256.tsv` (`#372`) |
| `build_mesa_test_inputs.py` | `mesa-test-inputs-v2.tar.zst` (`mesa_test_inputs`) | `Makefile` `data-test-inputs`; writes `bundle_hashes/mesa_test_inputs.sha256.tsv` |
| `build_namelist_keys.py` | `crates/spyres-schema/data/mesa_26_4_1_namelist_keys.txt` | Upstream MESA `26.4.1` bare control key inventory |
| `build_physics_bundles.py` | `crates/spyres-net/data/nets.bin`, `helm_full`, `kap_full`, `eos_opal_scvh`, `eos_free_eos`, `eos_cms` | `Makefile` `data-nets`, `data-physics` |
| `build_rates_data_bundle.py` | `rates_data_raw_v1.tar.zst` (`rates_data`) | Writes `bundle_hashes/rates_data.sha256.tsv` |
| `build_roche_data.py` | `roche-data-v1.tar.zst` (`roche_data`) | Writes `bundle_hashes/roche_data.sha256.tsv` (`#1841`) |
| `make_hdf5_digest_fixtures.py` | `crates/spyres-rates/tests/data/hdf5_min/*.digest.txt` | Digest fixtures for `GMP_r_n14_wk_c14.h5`, `GMP_r_c14_wk-minus_n14.h5`, and `S13_r_be7_wk_li7.h5` |
| `make_hdf5_fixtures.py` | `crates/spyres-hdf5/tests/data/` | HDF5 format feature fixtures for `spyres-hdf5` |
| `make_rates_state_fixture.py` | `crates/spyres-rates/tests/data/rates_state/rates_data/` | Compact `weakreactions.tables` and rates test fixture |

### `scripts/mesa_reference/` (Upstream MESA `26.4.1` Build & Capture)

- `build_mesa_26_4_1.sh`, `env_mesa.sh`, `run_mesa_case_26_4_1.sh`,
  `run_all_cases.py`, `capture_gap_cases.py`, `capture_mesa_artifacts.py`,
  `run_module_hex_tests.py`, `reproduce_all.sh`: Build MESA `26.4.1` cleanly
  with MESA SDK `26.6.1`, run test-suite cases and module hex taps, and stage
  raw captures.
- `assemble_mesa_bundle.py`, `generate_summary_and_archive.py`,
  `write_provenance.py`, `extract_artifact_reference.py`,
  `extract_stage_steps.py`, `extract_testhub.py`, `measure_mesa_spread.py`,
  `gen_rsp_and_star_test_fixtures.py`, `objvar_probe.py`,
  `pulse_tap_{adipls,gyre}.f90`, `pulse_tap_wrap.c`, `gfortran_hex_tap.c`,
  `stage_logs_helper.sh`: Bundle assembly, metadata extraction, and linker tap
  utilities.

### `scripts/audit/` (Generated Audit Reports & Tables)

- `capture_text_table_uninit_evidence.py`, `case_timings.py`, `case_budgets.py`,
  `check_extras_analyzer_agreement.py`, `check_no_crate_case_names.py`,
  `classify_unwired_routines.py`,
  `compare_twin_studies_rates_cache.py`, `count_migration_map.py`,
  `diff_mesa_defaults.py`, `extract_internal_writes.py`, `gyre_call_graph.py`,
  `mesa_terminations.py`, `na_reasons_audit.py`, `pgstar_inventory.py`,
  `render_extras_status.py`,
  `render_extras_routines.py`, `render_unported_branches.py`,
  `report_unsupported_controls.py`, `sample_migration_map_audit.py`,
  `triage_settings_conflicts.py`, `verify_routine_evidence_cov.py`,
  `generate_fast_vs_strict_report.py`,
  `gyre_adipls_measurement.py`, `run_evolution_profile_26_4_1.py`,
  `_mesa_profile_helpers.py`:
  Deterministic audit and `--check` verification scripts backing `notes/audit/`
  and `benchmarks/history_harness/`.

### `scripts/dashboard/` & `scripts/docs/` (Scorecards, Brand, Figures, & MkDocs)

- `scripts/dashboard/`: `_seed_mappings.py`, `apply_routine_map_proposal.py`,
  `build_port_manifest.py`, `build_routine_inventory.py`,
  `build_routine_table.py`, `build_python_inventory.py`,
  `case_coverage_plan.py`, `merge_lcov.py`, `run_coverage.sh`. Live GitHub
  issue/PR syncing and manifest validation run through
  `spyres dashboard sync-github` and `spyres dashboard check`
  (`src/spyres/testing/dashboard/`), while site status pages render at MkDocs
  build time via `scripts/docs/mkdocs_hooks.py`.
- `scripts/docs/`: `_common.py`, `mkdocs_hooks.py`, `brand.py`,
  `check_api_coverage.py`, `raw_benchmarks.py`,
  `render_coverage_map_page.py`, `render_known_gaps_page.py`,
  `render_migration_map_pages.py`, `render_module_scorecard.py`,
  `render_pgstar_coverage.py`, `render_case_status_history.py`, and
  `scripts/docs/figures/`
  (`_brand_style.py`, `build_docs_figures.py`, `wave{2,3a,3b,4,5}.py`).

### `scripts/ci/`, `scripts/autodiff/`, & `scripts/windows/`

- `scripts/ci/`: `check_freeze.py`, `frozen_fixes.toml`, `check_map_impact.py`, `select_jobs.py`, `cargo_test_shard.py`, `case_run_inputs.py`,
  `compare_acceptance_campaigns.py`, `ladder_overlay.py`, `pytest_shard.py`, `merge_baseline_candidate.py`,
  `mesa_overlay_inputs.py`, `mesa_overlay_runner.sh`, `overlay_runs.py`, and duration JSONs
  (`cargo_test_durations.json`, `pytest_durations.json`).
- `scripts/autodiff/`: `translate_mesa_dual.py` and `minmax_operand_order.py`.
- `scripts/windows/`: `#684` window planner (`plan_windows.py`), window inlist
  constructor (`make_window_inlist.py`), `README.md`, and the verified Rule 5
  `run_star_extras.f90` saved-state inventory (`extras_state_cases.txt`,
  produced by `python scripts/windows/make_window_inlist.py extras-state`).
