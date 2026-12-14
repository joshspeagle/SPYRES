// SPDX-License-Identifier: GPL-3.0-or-later
//! Canonical `f64` mathematical intrinsics and numerics-mode dispatch (`math`,
//! `#165`).
//!
//! # Contract of the `Strict` and `Fast` Backends
//!
//! All `SPYRES` physics crates call elementary and power functions exclusively
//! through this crate from a single Rust source (`#165`):
//!
//! - **[`NumericsMode::Strict`] (default)**: *Correctly rounded toward zero as
//!   `CRMATH` does it.* Specifically, `strict` mode evaluates the pure-Rust INRIA
//!   `crlibm 1.0beta4` routines called by MESA `26.4.1`'s `CRMATH 1.2` module
//!   (`math/public/math_lib_crmath.f90`, `crmath_r_dp.f90`), using `*_rz`
//!   entry points everywhere except `exp`, `acos`, and `acospi` (which call
//!   `*_rd`), and evaluates every `CRMATH` and `math_lib` composite (`pow`,
//!   `powi`, `exp10`, `safe_log`, `safe_log10`, `safe_sqrt`, `powm1`, `pow2`
//!   through `pow8`, `tanh`, `acosh`, `asinh`, `atanh`, `atan2`, and `hypot`) in
//!   upstream's exact IEEE-754 operation order with no fused multiply-add
//!   contraction (`fma(a, b, c) = a * b + c`). For the 7 upstream MESA `26.4.1`
//!   Fortran files that omit `use math_lib` and invoke compiler intrinsics
//!   directly (`#196`, `#198`, `#165`), [`atan2`] and
//!   [`intrinsic_log`], [`intrinsic_log10`], [`intrinsic_exp`], and
//!   [`intrinsic_pow`] route through `crlibm`'s round-to-nearest (`*_rn`) entry
//!   points, except that the `#198` `log`, `log10`, `exp`, `pow` and `#823`
//!   `cabs`/`hypot` sites call [`libm_log`], [`libm_log10`], [`libm_exp`],
//!   [`libm_pow`] and [`libm_hypot`], a deterministic transcription of the
//!   reference build's glibc 2.39 ([`glibc`], `#198`, until `v0.2.0`). This
//!   implementation is `#![forbid(unsafe_code)]` in pure Rust and is verified
//!   bit for bit against the test-only C oracle `spyres-crlibm-sys` and
//!   independent 120-digit `mpmath` oracles.
//! - **[`NumericsMode::Fast`]**: Evaluates Rust `std` `f64` intrinsics and
//!   permits hardware fused multiply-add via [`fma`] (`a.mul_add(b, c)`). `Fast`
//!   mode is hardware-dependent and is validated against `Strict` mode, never
//!   against MESA.

#![forbid(unsafe_code)]

#[doc(hidden)]
pub mod crlibm;
mod fast_ops;
pub mod glibc;
mod glibc_exp_pow_data;
mod glibc_log_data;
mod glibc_trig_data;
pub mod intrinsic;
pub mod io;
pub mod mode;
pub mod pre_z;
pub mod quad;
pub mod scalar_ops;
mod sse_ops;
pub mod trig;
pub mod vector_eval;

pub use io::{double_to_str, heaviside, sgn, str_to_double, str_to_vector};
pub use mode::{
    numerics_mode, set_numerics_mode, with_numerics_mode, NumericsMode,
    ParseNumericsModeError,
};
pub use pre_z::{pre_z, PrecompInt, MAX_PRECOMP_INTS};
pub use quad::Quad;
pub use scalar_ops::{
    exp, exp10, expm1, fma, hypot, intrinsic_exp, intrinsic_log,
    intrinsic_log10, intrinsic_pow, libm_atan, libm_atan2, libm_cexp,
    libm_clog, libm_cos, libm_cpow, libm_exp, libm_hypot, libm_log, libm_log10,
    libm_log1p, libm_pow, libm_sin, libm_sincos, libm_tan, log, log10, log1p,
    log2, log_strict, math_init, pow, pow2, pow3, pow4, pow5, pow6, pow7, pow8,
    pow_strict, powi, powi_f90, powi_strict, powm1, safe_log, safe_log10,
    safe_sqrt, try_powi, try_powi_strict, MATH_BACKEND, SAFE_LOG_BAD_RETURN,
    SAFE_LOG_FLOOR,
};
pub use sse_ops::{
    f_add_mesa, f_div_mesa, f_max_mesa, f_min_mesa, f_mul_mesa, f_sqrt_mesa,
    f_sub_mesa,
};
pub use trig::{
    acos, acosh, acospi, asin, asinh, asinpi, atan, atan2, atanh, atanpi, cos,
    cosh, cospi, sin, sin_cos, sinh, sinpi, tan, tanh, tanpi,
};
