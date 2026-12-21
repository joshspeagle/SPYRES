# Performance and Numerics

`SPYRES` runs stellar physics and evolution kernels in Safe Rust on the CPU, exposed through C-contiguous `numpy.float64` bindings (`spyres._rust`).

| Mode | Math Implementation | Validated Against | Device |
| :--- | :--- | :--- | :--- |
| **`"strict"`** *(default)* | Vendored `crlibm 1.0beta4`, no FMA contraction | MESA `26.4.1` and across CPU architectures | CPU |
| **`"fast"`** | Hardware `std` `f64` intrinsics and `mul_add` | Rust `"strict"` only | CPU |

## Switch `"strict"` and `"fast"` Numerics Modes

All physics crates call `spyres-math` and support two arithmetic modes built from the same Rust source:

- **`"strict"` (default):** Preserves upstream operation order and avoids fused multiply-add contraction (`a * b + c`). Results are bit-identical across `x86_64`, `aarch64`, and differing `rayon` thread counts, and this is the only mode compared against MESA `26.4.1`.
- **`"fast"`:** Uses platform `std` `f64` math and hardware `mul_add`. Results depend on host hardware and are checked only against `"strict"`.

Inspect or switch modes in Python (`spyres.get_numerics_mode`, `spyres.set_numerics_mode`, `spyres.numerics_mode_context`) or on the CLI (`--numerics-mode`). The active mode applies process-wide and is tagged in `LOGS/` headers, `.mod` files, and `.photo` buffers.

```python
import spyres
from spyres import eos

# 1. Default "strict" mode (vendored crlibm, no FMA contraction)
assert spyres.get_numerics_mode() == "strict"
out_strict, _, _ = eos.eval_helm_eos(1.0e7, 1.0e2, 1.3, 1.1, backend="rust")

# 2. Switch transiently to "fast" mode (hardware std intrinsics + FMA)
with spyres.numerics_mode_context("fast"):
    out_fast, _, _ = eos.eval_helm_eos(1.0e7, 1.0e2, 1.3, 1.1, backend="rust")

print(
    f"Rust strict vs fast ln(P_gas) agreement: "
    f"|diff| = {abs(float(out_strict.res[0]) - float(out_fast.res[0])):.2e}"
)
```

For live progress metrics and documented numerical tolerances, see the [Progress Dashboard](../benchmarks/progress-dashboard.md) and [Tolerance & Discrepancy Ledger](../benchmarks/tolerance-and-discrepancy-ledger.md).

## Evaluate Multi-Zone Arrays and Cap CPU Threads

Zone-vectorized functions (`eos.eval_helm_eos_zones`, `eos.eval_skye_eos_zones`, `eos.eval_pc_eos_zones`, `kap.kap_get_zones`, `chem.get_composition_info_zones`, `colors.eval_colors_zones`) accept 1D or 2D NumPy arrays. Passing `parallel=True` releases the Python GIL and distributes zones across the Rust `rayon` thread pool.

Before running concurrent worker processes, cap Rust and BLAS/OpenMP thread pools in the shell:

```bash
export RAYON_NUM_THREADS=4
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
```

```python
import numpy as np
from spyres import chem, eos

nz = 1024
temps = np.geomspace(1.0e5, 5.0e7, nz, dtype=np.float64)
rhos = np.geomspace(1.0e-3, 1.0e3, nz, dtype=np.float64)
abars = np.full(nz, 1.30, dtype=np.float64)
zbars = np.full(nz, 1.10, dtype=np.float64)

helm_zones = eos.eval_helm_eos_zones(
    temps, rhos, abars, zbars, parallel=True, backend="rust"
)

t_skye = np.full(nz, 1.0e7, dtype=np.float64)
rho_skye = np.geomspace(1.0e4, 1.0e7, nz, dtype=np.float64)
abar_skye = np.full(nz, 13.714285714285714, dtype=np.float64)
zbar_skye = np.full(nz, 6.857142857142857, dtype=np.float64)
xa_skye = np.tile(np.array([0.50, 0.50], dtype=np.float64), (nz, 1))
skye_zones = eos.eval_skye_eos_zones(
    rho_skye,
    t_skye,
    abar_skye,
    zbar_skye,
    xa_skye,
    z=(6, 8),
    acmi=np.array([12.0, 15.99491461957], dtype=np.float64),
    a=np.array([12.0, 16.0], dtype=np.float64),
    backend="rust",
)

isos = ("h1", "he4", "c12", "o16")
x_grid = np.tile(np.array([0.70, 0.28, 0.008, 0.012], dtype=np.float64), (nz, 1))
comp_zones = chem.get_composition_info_zones(isos, x_grid, backend="rust")
print(
    f"Evaluated {nz} zones: helm shape={helm_zones.res.shape}, "
    f"skye shape={skye_zones.res.shape}, mean abar={float(np.mean(comp_zones[:, 3])):.4f}"
)
```

## Choose Block-Tridiagonal Solvers and Analytical Tangents

Inverting the block-tridiagonal Henyey Jacobian is the main linear-algebra step in 1D stellar evolution. `spyres.mtx` provides two Safe Rust CPU solvers:

| Solver | Entry Point | Algorithm | Recommended Grid Size |
| :--- | :--- | :--- | :--- |
| **`method="thomas"`** | `mtx.solve_block_tridiagonal(..., method="thomas")` | Sequential Gaussian elimination with partial pivoting | Small grids ($N_{\mathrm{zones}} \lesssim 256$) or single-core runs |
| **`method="bcyclic"`** | `mtx.solve_block_tridiagonal(..., method="bcyclic")` | Hirshman et al. (2010) parallel cyclic reduction on `rayon` | Stellar grids ($N_{\mathrm{zones}} \ge 512$) across multiple CPU cores |

Single-zone Safe Rust microphysics kernels propagate exact forward-mode dual numbers or implicit-function tangents (for example in `eos.eos_pt_get`). In time-dependent convection (`turb.set_tdc`), nested dual types carry derivatives through the Newton iteration just as MESA `26.4.1` does. See [Solvers and Remeshing](../how-it-works/solvers-and-remeshing.md) and [Numerics API](../reference/api/numerics.md).

```python
import numpy as np
from spyres import interp_1d, mtx

# 1. Monotonic 1D Steffen cubic spline evaluation
x_knots = np.linspace(0.0, 1.0, 11, dtype=np.float64)
y_knots = np.where(x_knots >= 0.5, 1.0, 0.0)
coeffs = interp_1d.interp_pm(x_knots, y_knots)
vals, slopes = interp_1d.interp_values_and_slopes(
    x_knots, coeffs, np.array([0.25, 0.50, 0.75])
)

# 2. Compare CPU sequential Thomas and parallel bcyclic block-tridiagonal solves
nz_blk, nb = 128, 5
lblk = np.broadcast_to(-0.25 * np.eye(nb), (nz_blk, nb, nb)).copy()
dblk = np.broadcast_to(2.50 * np.eye(nb), (nz_blk, nb, nb)).copy()
ublk = np.broadcast_to(-0.25 * np.eye(nb), (nz_blk, nb, nb)).copy()
rhs = np.ones((nz_blk, nb), dtype=np.float64)

x_thomas = mtx.solve_block_tridiagonal(lblk, dblk, ublk, rhs, method="thomas")
x_bcyclic = mtx.solve_block_tridiagonal(
    lblk, dblk, ublk, rhs, method="bcyclic", parallel=True
)
assert np.allclose(x_thomas, x_bcyclic)
print(f"Max |Thomas - bcyclic| = {np.max(np.abs(x_thomas - x_bcyclic)):.2e}")
```

You can also extract the assembled Henyey Jacobian directly from a `StarModel` and solve one linearized Newton step on CPU:

```python
import numpy as np
from spyres import mtx, star

star_model = star.StarModel.from_zams(initial_mass=4.0, initial_z=0.02)
reports = star_model.evolve(
    max_steps=20,
    do_remesh=False,
    op_split_burn=False,
    use_bcyclic=True,
    max_age=1.0e5,
)
row = star_model.history_row()
eq_sys = star_model.eval_equations(include_chem=False)
dx = mtx.solve_block_tridiagonal(
    eq_sys.lblk, eq_sys.dblk, eq_sys.ublk, eq_sys.equ, method="bcyclic"
)
assert dx.shape == np.asarray(eq_sys.equ).shape
print(f"Age = {row.star_age:.2e} yr, steps = {len(reports)}, dx shape = {dx.shape}")
```
