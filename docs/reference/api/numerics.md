# Foundational Numerics & Convection (`constants`, `math`, `utils`, `auto_diff`, `interp_1d`, `interp_2d`, `mtx`, `num`, `turb`)

This reference page covers the nine foundational numerical, spline interpolation, linear algebra, nonlinear solver, and convective mixing subpackages in `SPYRES`.

For architectural details on dispatch, dual-number automatic differentiation, and block-tridiagonal solvers (`thomas` vs. `bcyclic`), see [Engine Architecture & Splines](../../how-it-works/architecture.md) and [Mixing & Rotation](../../concepts/mixing-and-rotation.md).

---

## Quick Usage Example

```python
import spyres.turb as turb
from spyres import constants

# Evaluate Cox (1968) Mixing-Length Theory (MLT) on CPU in Safe Rust
params = turb.MltParams.cox(mixing_length_alpha=2.0)
inp = turb.MltInputs(
    chi_t=1.0,
    chi_rho=1.0,
    cp=2.0e8,
    grav=2.7e4,
    lambda_=1.5e9,
    rho=1.0e-5,
    p=1.0e8,
    t=1.0e5,
    opacity=1.0,
    gradr=0.45,
    grada=0.40,
    gradl=0.40,
)
out = turb.set_mlt(params, inp, backend="rust")
print(f"MSUN={constants.MSUN:.6e} g, grad_T={out.grad_t:.6f}, v_conv={out.conv_vel:.3e} cm/s")
```

---

## Physical & Astronomical Constants (`spyres.constants`)

CODATA physical constants and IAU/MESA solar reference quantities in CGS units (`MSUN`, `RSUN`, `LSUN`, `SECYER`, `SECDAY`, `STANDARD_CGRAV`, `CLIGHT`, `KERG`, `CRAD`, `AVO`, `ME`, `MP`, `PLANCK_H`, `EV2ERG`). In Safe Rust, the corresponding crate is `spyres_const`.

::: spyres.constants

---

## Numerics Modes (`strict` vs. `fast`) & `CRMATH` Elementary Intrinsics (`spyres.math`)

`spyres.math` (backed in Rust by `crates/spyres-math` and `crates/spyres-crlibm-sys`) provides the single arithmetic layer called by all physics crates. Two run-level numerics modes are compiled from the same Rust physics source and selected via `spyres.set_numerics_mode`, `spyres.numerics_mode_context`, or `--numerics-mode {strict,fast}` on the CLI:

- **`"strict"` (default)**: Evaluates vendored `crlibm 1.0beta4` (`CRMATH 1.2` from MESA SDK `26.6.1`, encapsulated in `spyres-crlibm-sys`, the sole workspace crate permitted to use `unsafe` FFI under `#![deny(unsafe_op_in_unsafe_fn)]`). Its contract matches `"correctly rounded toward zero as CRMATH does it"` (`*_rz`, with `*_rd` for `exp`, `acos`, and `acospi`, plus `*_rn` on `atan2` and `intrinsic_{log,log10,exp,pow}` for upstream platform-`libm` call sites), uses explicit multiplication chains for `pow2` through `pow8` and `pow_i_`/`pow_r_`/`exp10_`, and computes `a * b + c` without fused multiply-add contraction. `"strict"` is the **only** mode judged against MESA `26.4.1`, across three verification levels:
  1. **Level 1**: `"strict"` mode is bit-identical across machines (`x86_64` and `aarch64`) and thread counts (`1` vs. `4` `rayon` threads), enforced in CI.
  2. **Level 2**: `"strict"` kernels are bit-identical to MESA `26.4.1` against exact hexadecimal reference outputs wherever operations and evaluation order match (`474,062` tested inputs across `47` math sections in `mesa_26_4_1_vectors.rs`).
  3. **Level 3**: Uncapped evolutionary trajectories in `"strict"` mode reproduce real MESA `26.4.1` full histories bit-for-bit across every column, row, part, and non-provenance header scalar with exact per-stage step counts, upstream termination, and byte-equal declared artifacts, while manifest tolerances track the separate `"tolerance pass"` milestone (`notes/audit/case_table.md`).
- **`"fast"`**: Evaluates platform `std` `f64` intrinsics with hardware `mul_add` permitted. `"fast"` results are hardware-dependent, are checked exclusively against `"strict"` (`notes/audit/fast_vs_strict.md`), and are never compared against MESA.

Upstream `real(qp)` (IEEE-754 `binary128` under `gfortran` on `x86_64`) is represented in Rust by `spyres_math::Quad`, a software `binary128` type with round-to-nearest-even `+`, `-`, `*`, `/`, integer powers, comparisons, and conversions to and from `f64`. It uses integer arithmetic only, so it gives the same bits in both numerics modes and on every machine. It is checked against test vectors computed with exact rational arithmetic, which checks the arithmetic rather than comparing with MESA. It has no Python binding. Upstream's compensated-summation type built on it, `accurate_real` (`num/public/accurate_sum.f90`), is `spyres_num::AccurateReal`. Both support mass-change bookkeeping (`mass_utils.f90`) and mass-change heating (`eps_mdot.f90`), plus cell-specific kinetic and potential energy in `star` (`crates/spyres-star/src/cell_energy.rs`, after `cell_specific_KE_qp`, `cell_specific_PE_qp` and `get_dke_dt_dpe_dt` in `star/private/star_utils.f90:2147-2370`).

```python
import spyres
from spyres import _rust

assert spyres.get_numerics_mode() == "strict"
strict_val = _rust.exp10(1.25)

with spyres.numerics_mode_context("fast") as active_mode:
    assert active_mode == "fast"
    fast_val = _rust.exp10(1.25)

assert spyres.get_numerics_mode() == "strict"
print(f"exp10(1.25): strict={strict_val:.16e}, |fast - strict|={abs(fast_val - strict_val):.2e}")
```

::: spyres.math.intrinsics

::: spyres.math.trig

---

- **`NumericsMode`** (`Literal["strict", "fast"]`): Type alias of the two run-level arithmetic modes.
- **`get_numerics_mode`** (`() -> NumericsMode`): Returns the active Rust arithmetic mode (`"strict"` or `"fast"`, default `"strict"`).
- **`set_numerics_mode`** (`(mode: NumericsMode | str) -> None`): Sets the process-wide Rust arithmetic mode; raises `ValueError` unless `mode` is `"strict"` or `"fast"`.
- **`numerics_mode_context`** (`(mode: NumericsMode | str) -> Iterator[NumericsMode]`): Context manager that temporarily switches the Rust arithmetic mode and restores the previous mode on exit.

## Array, Checkpoint Codec, Timing & Thread-Pool Utilities (`spyres.utils`)

Floating-point finiteness guards (`is_bad`), array helpers, Safe Rust persistent worker-pool utilities, and the deterministic IEEE-754 little-endian `serde` binary codec (`spyres_utils::bin_codec` with shared 13-byte `NumericsMode` wire framing for `StarModel` and `BinarySystem` checkpoints).

::: spyres.utils

---

## Forward-Mode Dual & Hyperdual Numbers (`spyres.auto_diff`)

First-order (`AutoDiffRealOrder1`) and second-order (`AutoDiffRealOrder2`) forward-mode automatic differentiation types mirroring `crates/spyres-autodiff` (`DualOrder1<N>`, `DualOrder2<N>`, `StarAdOrder1`).

::: spyres.auto_diff.base

::: spyres.auto_diff.order1

::: spyres.auto_diff.order2

::: spyres.auto_diff.kernels

---

## 1D Monotonic & Piecewise-Cubic Interpolation (`spyres.interp_1d`)

Steffen (1990) piecewise-monotonic (`interp_pm`) and Huynh (1993) monotonicity-preserving (`interp_mp`) 1D cubic Hermite splines and conservative Lagrangian remeshing integrators.

::: spyres.interp_1d.pm

::: spyres.interp_1d.mp

::: spyres.interp_1d.eval

::: spyres.interp_1d.remesh

---

## 2D Bicubic & Akima Surface Interpolation (`spyres.interp_2d`)

2D bicubic Hermite splines (`interp_mkbicub_db`, `interp_evbicub_db`) and Akima bivariate surface interpolators used across EOS, opacity, ionization, and atmosphere tables.

::: spyres.interp_2d.bicub

::: spyres.interp_2d.bicub_eval

::: spyres.interp_2d.akima

::: spyres.interp_2d.akima_pd

::: spyres.interp_2d.bipm

::: spyres.interp_2d.renka790

::: spyres.interp_2d.spline1d

---

## Dense, Banded & Block-Tridiagonal Linear Solvers (`spyres.mtx`)

Dense LU with partial pivoting, banded Gaussian elimination, sequential block-Thomas (`solve_block_tridiagonal`), and Hirshman et al. (2010) parallel odd-even block cyclic reduction (`solve_block_tridiag_bcyclic`) on CPU.

::: spyres.mtx.dense

::: spyres.mtx.band

::: spyres.mtx.block_tridiag

::: spyres.mtx.sparse

---

## Nonlinear Root Finders, Search, Quadrature & Stiff ODE Integrators (`spyres.num`)

Brent's method (`safe_root_with_brackets`), monotonic search (`binary_search` and signed `1`-based `binary_search_1based` returning `-1`, `0`, or `1..=n`), 1D/multi-D Newton-Raphson, adaptive Simpson quadrature, explicit Runge-Kutta (`rk4`, `dopri5`), and L-stable stiff Rosenbrock (`rodas4`, `ros3p`) integrators.

::: spyres.num.brent

::: spyres.num.root

::: spyres.num.newton

::: spyres.num.quadrature

::: spyres.num.rk

::: spyres.num.rosenbrock

::: spyres.num.search

::: spyres.num.simplex

::: spyres.num.newuoa

::: spyres.num.bobyqa

---

## Turbulent Convection & Mixing (`spyres.turb`)

Local Mixing Length Theory (`set_mlt`, Cox & Giuli 1968, Henyey 1965, Mihalas 1978), implicit Kuhfuss (1986) Time-Dependent Convection (`set_tdc`, carrying partial derivatives through the Newton iteration on `AutoDiffRealTdc` in Safe Rust, matching `turb/private/tdc.f90:253-345`), Langer (1983) semiconvection (`set_semiconvection`), and Kippenhahn (1980) / Brown (2013) thermohaline mixing (`set_thermohaline`).

::: spyres.turb.types

::: spyres.turb.mlt

::: spyres.turb.tdc

::: spyres.turb.tdc_dual

::: spyres.turb.tdc_search

::: spyres.turb.tdc_support

::: spyres.turb.semiconvection

::: spyres.turb.thermohaline

---

## Compiled Rust Extension Bridge (`spyres._rust`)

Low-level Safe Rust PyO3 bindings exposed via `spyres._rust` for constants, utilities, elementary math, automatic differentiation, splines, linear solvers, and convection (`_ArrF64` denotes a `float64` NumPy `ndarray`).

### `tier_a_data` and `tier_a_parse`

- **`const_probe_values`** (`() -> list[float]`): Returns the 23 CGS constants of `spyres-const` printed by upstream `const/test`, in order: `pi`, `ln10`, `boltz_sigma`, `boltz_sigma*4`, `boltz_sigma*4/clight`, `boltz_sigma/clight`, `crad`, `secyer`, `Msun`, `Rsun`, `Lsun`, `ly`, `m_earth`, `au`, `amu`, `mn`, `mp`, `me`, `planck_h`, `qe`, `avo`, `clight`, and `kerg`.
- **`is_fortran_float_token`** (`(token: str) -> bool`): Returns `True` if `token` is a Fortran floating-point literal (standard IEEE literals, `D`/`d` exponents, or exponent-less `1.0-10` notation).
- **`parse_fortran_float`** (`(token: str) -> float`): Parses a Fortran or IEEE-754 floating-point literal into `f64`, raising `ValueError` on invalid input.
- **`parse_golden_text`** (`(text: str) -> list[tuple[int, str, str, list[int], _ArrF64]]`): Parses MESA `test_output` text via `spyres_utils::parse_output_text` into `(line_number, section, label, indices, values)` records, raising `ValueError` on non-finite tokens.

### `math_solvers`, `math_hex_probe`, and `math_vec_audit`

- **`crmath_cos`** (`(x: float) -> float`): Evaluates $\cos(x)$ using `spyres_math::cos` (`crmath` in `strict` mode).
- **`crmath_exp`** (`(x: float) -> float`): Evaluates $\exp(x)$ using `spyres_math::exp` (`crmath` in `strict` mode).
- **`crmath_sin`** (`(x: float) -> float`): Evaluates $\sin(x)$ using `spyres_math::sin` (`crmath` in `strict` mode).
- **`exp10_array`** (`(xs: _ArrF64) -> _ArrF64`): Evaluates `exp10` elementwise over a 1D C-contiguous `f64` array.
- **`safe_log_array`** (`(xs: _ArrF64) -> _ArrF64`): Evaluates `safe_log` elementwise over a 1D C-contiguous `f64` array.
- **`safe_log10_array`** (`(xs: _ArrF64) -> _ArrF64`): Evaluates `safe_log10` elementwise over a 1D C-contiguous `f64` array.
- **`safe_sqrt_array`** (`(xs: _ArrF64) -> _ArrF64`): Evaluates `safe_sqrt` elementwise over a 1D C-contiguous `f64` array.
- **`eval_autodiff_order2_zone`** (`(x: float, y: float) -> list[float]`): Evaluates `f(x, y) = exp(0.1*x*y) + x^1.5 / (y + 2)` in `AutoDiffReal2VarOrder2`, returning `[val, df_dx, df_dy, d2f_dx2, d2f_dxdy, d2f_dy2]`.
- **`eval_autodiff_order2_batch`** (`(x: _ArrF64, y: _ArrF64, parallel: bool = False) -> _ArrF64`): Evaluates `eval_autodiff_order2_zone` across 1D arrays `x, y` of shape `(nz,)`, dispatching across the persistent 4-thread `rayon` pool when `parallel=True` and `nz >= 64`.
- **`solve_block_tridiag_bcyclic`** (`(nvar: int, nz: int, lblk: _ArrF64, dblk: _ArrF64, ublk: _ArrF64, rhs: _ArrF64, parallel: bool = False) -> _ArrF64`): Solves a block-tridiagonal system $A x = b$ via Hirshman et al. (2010) odd-even block cyclic reduction (`bcyclic`); `parallel=True` runs the level reductions in the persistent 4-thread `rayon` pool.
- **`mtx_solve_dense`** (`(n: int, a_flat: _ArrF64, b: _ArrF64) -> _ArrF64`): Solves a dense $n \times n$ linear system $A x = b$ via pure Rust LU.
- **`math_test_suite_eval`** (`(x: float) -> list[tuple[str, float]]`): Evaluates 33 `spyres_math` scalar and integer/real-power functions at `x`, returning `(name, value)` pairs.
- **`auto_diff_test_suite_values`** (`() -> list[float]`): Computes the `auto_diff` 1-variable, 2-variable, and `AutoDiffRealStarOrder1` probe vector (`387` `f64` outputs).
- **`strict_math_vectors_sha256`** (`(vec_path: str) -> tuple[int, str]`): Evaluates all inputs in `vec_path` under `NumericsMode::Strict` and returns `(vector_count, sha256_hex)` over canonicalized `(section, output_u64_be)` records.
- **`compare_fast_vs_strict_vectors`** (`(vec_path: str) -> list[tuple[str, int, int, int, int, float, float]]`): Evaluates all inputs in `vec_path` under `NumericsMode::Fast` against `NumericsMode::Strict`, returning `(section, total, finite_pairs, nonfinite_mismatch_count, max_ulp, max_abs, max_rel)` in section order.
- **`measure_dispatch_overhead_ns`** (`(n_iters: int) -> tuple[float, float, float, float]`): Measures `(strict_exp_ns, fast_exp_ns, strict_fma_ns, fast_fma_ns)` over `n_iters` black-boxed calls.

### `interp_2d`

- **`interp_evbicub_batch`** (`(x_q: _ArrF64, y_q: _ArrF64, x: _ArrF64, y: _ArrF64, coeffs_flat: _ArrF64, parallel: bool = False) -> _ArrF64`): Evaluates a 2D bicubic spline over 1D query arrays `x_q, y_q` of shape `(nz,)`, returning a `(nz, 6)` array and dispatching across the persistent 4-thread `rayon` pool when `parallel=True` and `nz >= 64`.

### `turb_py`

- **`set_mlt_f64`** (`(option: str, mixing_length_alpha: float, henyey_y_param: float, henyey_nu_param: float, chi_t: float, chi_rho: float, cp: float, grav: float, lambda_mlt: float, rho: float, p: float, t: float, opacity: float, gradr: float, grada: float, gradl: float) -> tuple[list[float], int]`): Evaluates `set_mlt` in `f64` at a single zone across all 6 geometric MLT prescriptions (`"Cox"`, `"TDC"`, `"Henyey"`, `"ML1"`, `"ML2"`, `"Mihalas"`) with local CGS inputs, dimensionless $\alpha$, and Henyey $(y, \nu)$ parameters, returning `([gamma, grad_t, y_face, conv_vel, d], mixing_type_code)`.
- **`set_mlt_batch`** (`(s_frac: _ArrF64, parallel: bool = False) -> _ArrF64`): Evaluates Cox (1968) MLT with `DualOrder1<6>` sensitivities across `s_frac`, dispatching across the persistent 4-thread `rayon` worker pool when `parallel=True` and `nz >= 64`.
- **`turb_set_tdc_f64`** (`(params: Sequence[float], include_mlt_corr_to_tdc: bool, use_tdc_enthalpy_flux_limiter: bool, inputs: Sequence[float]) -> tuple[float, float, float, float, float, int]`): Evaluates Time-Dependent Convection (`set_TDC` in `turb/public/turb.f90`) at one point with CGS `params` (`conv_vel_start`, `mixing_length_alpha`, `tdc_alpha_d`, `tdc_alpha_r`, `tdc_alpha_pt`, `tdc_alpha_c`, `tdc_alpha_s`, `dt`, `cgrav`, `m`, `scale`, `max_conv_vel`) and `inputs` (`chi_t`, `chi_rho`, `gradr`, `r`, `p`, `t`, `rho`, `dv`, `cp`, `opacity`, `scale_height`, `gradl`, `grada`, `eq_div_w`, `grav`, `energy`), returning `(gamma, grad_t, y_face, conv_vel, d, num_iters)`.
- **`set_tdc_batch`** (`(s_frac: _ArrF64, parallel: bool = False) -> _ArrF64`): Evaluates Kuhfuss (1986) TDC with `DualOrder1<6>` sensitivities across `s_frac`, dispatching across the persistent 4-thread `rayon` worker pool when `parallel=True` and `nz >= 32`.
