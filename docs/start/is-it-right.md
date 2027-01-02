# Is SPYRES Right for Your Work?

The released engine targets exact agreement with MESA release `26.4.1` across the 106 core test-suite cases. Check the live status pages below to confirm what the release supports before choosing it for a science run or pipeline.

## When SPYRES Fits Right Now

- **You want Python access to MESA microphysics**: Evaluate `eos`, `kap`, `rates`, `net`, and `neu` directly on NumPy arrays. Also call `turb`, `atm`, `ionization`, `chem`, and `colors` with analytical derivatives.
- **You need bit-identical CPU reproducibility**: Run in default `"strict"` mode using `crlibm` math without fused multiply-add differences across machines and thread counts.
- **You want to run core MESA `26.4.1` cases without `gfortran`**: Parse `&star_job`, `&controls`, and `&binary_controls` inlists and load `.mod` files. Export `LOGS/history.data` or pulsation files directly from Python.
- **You want headless diagnostic plotting**: Generate `matplotlib` HR, Kippenhahn, $T_c$ vs. $\rho_c$, propagation, echelle, separation-ratio, and binary plots in scripts without X11 `PGSTAR`.

## When to Wait for the New Engine

The `spyres` engine is in development for `v0.3.0` and is not released. It aims for MESA's physics with better accuracy, robustness and speed. Until its release, use the `mesa-26.4.1` engine.

## What Remains Outside the Released Scope

- **Unsupported upstream controls fail loudly**: By default, `inlist` loading rejects controls whose upstream routines are not yet ported unless you pass `allow_unsupported_controls=True` for diagnostics. See [Defaults Reference](../reference/defaults.md) and [Inlists & Models](../guides/inlists-and-models.md).
- **Profiles, photos, and final saved models**: The 106-case harness compares declared non-history outputs (`profile*.data`, `.photo`, `.mod`, RSP `map.data`, and extras/astero files) byte-for-byte against `mesa_artifacts`. Live pass counts and declared artifact gaps are tracked in [Declared Known Gaps](../benchmarks/known-gaps.md), [Progress Dashboard](../benchmarks/progress-dashboard.md), and `notes/audit/case_table.md`.
- **Interactive migration tooling and Python or JAX layers**: The migration map and setup converter of `v0.2.0` flag custom `run_star_extras.f90`/`run_binary_extras.f90` logic and generate Rust and Python skeletons rather than translating Fortran hooks automatically. High-level experiment APIs target `v0.4.0`, and JAX engine re-derivation targets `v0.5.0`.

## Where Current Status Lives

Read the automatically updated tables before relying on a specific physics option or test case:

- [Progress Dashboard](../benchmarks/progress-dashboard.md): Per-module line progress, test counts, and open package tracking.
- [Coverage Map](../benchmarks/coverage-map.md): Routine-level evidence across all 26 MESA modules.
- [Declared Known Gaps](../benchmarks/known-gaps.md): Exact list of unresolved 106-case differences and active limitations.
- [Tolerance & Discrepancy Ledger](../benchmarks/tolerance-and-discrepancy-ledger.md): Known floating-point conventions and numerical differences under review.
