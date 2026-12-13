# Defaults & Configuration

`SPYRES` preserves MESA `26.4.1` physics and solver defaults while adding explicit controls for arithmetic mode, input validation, data directories, and CPU threads. For runtime errors and diagnostic warnings, see [Warnings & Diagnostics](warnings.md) and [Troubleshooting](../guides/troubleshooting.md).

---

## 1. Arithmetic Mode Defaults (`NumericsMode`)

All Rust physics crates call `spyres-math` (`#165`) and support two run-level arithmetic modes built from the same Rust physics source.

| Setting | Default | Behavior & Verification Scope |
| :--- | :--- | :--- |
| `"strict"` | Yes | Calls `crlibm 1.0beta4` (`CRMATH 1.2`) without fused multiply-add contraction. Preserves upstream evaluation order across CPUs and threads, and is the sole mode compared against MESA `26.4.1`. |
| `"fast"` | No | Uses platform `std` `f64` intrinsics and hardware `mul_add`. Outputs depend on hardware and are validated only against `"strict"`. |

Select or scope a mode using `spyres.get_numerics_mode()`, `spyres.set_numerics_mode(mode)`, `spyres.numerics_mode_context(mode)`, `SPYRES_NUMERICS_MODE`, or CLI flag `--numerics-mode {strict,fast}`.

---

## 2. Linear Solvers & Automatic Differentiation

In `spyres.mtx.solve_block_tridiagonal`, `method` defaults to `"thomas"`. In `StarModel` (`solve_henyey`, `step_struct_burn_mix`, `evolve_step`, `evolve`), `use_bcyclic` defaults to `True`.

- **`method="thomas"`**: Sequential $\mathcal{O}(N_{\mathrm{zones}} m^3)$ Gaussian elimination with partial pivoting. Choose `"thomas"` for small grids ($N_{\mathrm{zones}} \lesssim 256$) or single-thread runs.
- **`method="bcyclic"`**: Parallel odd-even cyclic reduction (Hirshman et al. 2010) across `rayon` threads. Choose `"bcyclic"` when scaling across multiple CPU cores ($N_{\mathrm{zones}} \ge 512$).

```python
import numpy as np
import spyres.mtx as mtx

# Solve a 4-zone, 2x2 block-tridiagonal system on CPU with parallel bcyclic
nz, m = 4, 2
sub = np.zeros((nz, m, m), dtype=np.float64)
diag = np.broadcast_to(np.eye(m, dtype=np.float64) * 2.0, (nz, m, m)).copy()
sup = np.zeros((nz, m, m), dtype=np.float64)
rhs = np.ones((nz, m), dtype=np.float64)

sol = mtx.solve_block_tridiagonal(sub, diag, sup, rhs, method="bcyclic")
print("bcyclic solution norm:", float(np.linalg.norm(sol)))
```

Single-zone Safe Rust microphysics kernels propagate exact forward-mode dual and hyperdual derivatives (`DualOrder1`, `AutoDiffReal2VarOrder2`, `AutoDiffReal2VarOrder3`). Root-finding wrappers such as `eos_pt_get` and Kuhfuss `TDC` (`set_tdc`) also return analytical Implicit Function Theorem tangents (`AutoDiffRealTdc`).

---

## 3. Fortran MESA Input Compatibility

`StarModel.from_mod_file` reads MESA ASCII `.mod` files. It converts `1`-based Fortran zone ordering and `D` exponents directly into `0`-based C-contiguous arrays.

`star.parse_inlist_bundle` resolves `read_extra_star_job_inlist*`, `read_extra_controls_inlist*`, and `&pgstar` namelist chains recursively. By default, `allow_unsupported_controls=False` rejects unknown or unported control keys. See [Inlists & Models](../guides/inlists-and-models.md) for input workflows.

---

## 4. Environment Variables for Data, Caches, and Threads

| Environment Variable | Default | Purpose |
| :--- | :--- | :--- |
| `SPYRES_NUMERICS_MODE` | `"strict"` | Sets initial process `NumericsMode` (`"strict"` or `"fast"`) when importing `spyres`. |
| `SPYRES_DATA_DIR` | `~/.cache/spyres/data` | Locates downloaded physics tables and optional test bundles. |
| `SPYRES_CACHE_DIR` | `~/.cache/spyres/derived` | Stores derived EOS slice caches under a `v1/` subdirectory. Must not overlap `SPYRES_DATA_DIR`. |
| `SPYRES_DISABLE_RUNTIME_CACHE` | Unset (`False`) | Disables writing derived runtime slice caches when enabled, and with them the persisted rate-table cache. |
| `SPYRES_RATES_CACHE` | Unset | Rate-table cache a `star`, `binary` or `astero` run reads and writes, matching MESA's `rates_cache_dir` (`#1656`). Unset or empty defaults to `$SPYRES_CACHE_DIR/v1/rates_cache/<key>` (keyed on the `rates_data` bundle and table generator source, or `off` when `SPYRES_DISABLE_RUNTIME_CACHE` is set). Set to `off` to disable disk rate-table caching (`rates_use_cache = .false.`, building every table fresh), or set to a directory path to pin an isolated cache (as CI and the harness do). |
| `SPYRES_RATES_CACHE_REPORT` | Unset | Optional JSONL file path where each `do_one` run appends one summary object recording the cache path, cache reads, and tables created (`SPYRES_RATES_CACHE_SEED` can supply an optional read-only warm seed directory for the harness). |
| `SPYRES_REQUIRE_ZERO_SKIPS` | Enabled (`True`) | Fails tests loudly when required local bundles are missing. |

When running concurrent workers or reproducible multi-core benchmarks, cap Safe Rust `rayon` and BLAS/OpenMP threads before starting Python:

```bash
export RAYON_NUM_THREADS=4
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
```
