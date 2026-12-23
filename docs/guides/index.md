# Guides

These guides show how to translate common MESA `26.4.1` workflows into Python and `spyres` CLI commands. Each guide covers practical CPU execution, data formats, plotting, or discrepancy isolation.

For initial setup, start with [Install](../start/install.md) and [Quickstart](../start/quickstart.md). For background equations and code organization, see [Concepts](../concepts/index.md) and [Architecture](../how-it-works/architecture.md).

## Choose a Guide

| Task | Guide | Primary Tools |
| :--- | :--- | :--- |
| Migrate a MESA `26.4.1` work dir to `spyres-config/1`, reports, and stubs | [Migrating from MESA](migrating-from-mesa.md) | `spyres map lookup`, `spyres convert`, `spyres extras skeleton`, `spyres.migrate.policy` |
| Load `inlist` chains, run `./rn` stages, and manage outputs | [Inlists, Models, and Data](inlists-and-models.md) | `parse_inlist_bundle`, `run_test_suite_case`, `spyres trace`, `spyres data` |
| Replace `run_star_extras.f90` or call microphysics kernels | [Custom Physics Hooks](custom-physics-hooks.md) | `evolve_step`, `step_struct_burn_mix`, `BinarySystem`, `eos`, `net`, `turb` |
| Run the four-stage `STELLA` supernova light-curve pipeline in Rust | [STELLA Supernova Light Curves](stella.md) | `spyres-stella`, `run_eve2`, `run_xronfict_all`, `run_xstella6_mesa` (plus `run_stella_extras` in `#2193`) |
| Render HR, Kippenhahn, asteroseismic, and `PGSTAR` figures | [Plotting and Diagnostics](plotting.md) | `spyres.plotting`, `spyres.colors`, `spyres plot` |
| Switch `"strict"`/`"fast"` arithmetic and tune CPU threads | [Performance and Numerics](performance-and-numerics.md) | `numerics_mode_context`, `*_zones`, `solve_block_tridiagonal`, `RAYON_NUM_THREADS` |
| Localize trajectory drift, solver shifts, or kernel bit diffs | [Troubleshooting](troubleshooting.md) | `spyres trace --compare`, `spyres trace bisect`, `spyres-replay`, oracles |

## Related References

- **Parameters and conventions:** [Defaults](../reference/defaults.md), [Warnings](../reference/warnings.md), [Notation](../reference/notation.md), and [Glossary](../reference/glossary.md).
- **Settings and configuration contract:** [Settings & Conflict Contract](../design/settings-contract.md).
- **Acceptance criteria and benchmarks:** [Validation](../how-it-works/validation.md), [Known Gaps](../benchmarks/known-gaps.md), and [Case Status History](../benchmarks/case-status-history.md).
- **Module signatures:** [API Reference](../reference/api/index.md).
