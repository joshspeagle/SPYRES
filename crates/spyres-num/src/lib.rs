//! Root-finding, optimization, quadrature, ODE/DAE, and Newton solvers (`num`).
//!
//! Ports upstream MESA `num` (`num_def.f90`, `num_lib.f90`, `mod_brent.f90`,
//! `mod_root.f90`, `mod_simplex.f90`, `mod_random.f90`, `mod_integrate.f90`,
//! `mod_dopri5.f`, `mod_dop853.f`, `mod_rosenbrock.f`, and `mod_newton.f90`)
//! into Safe Rust in `f64` precision. Includes implicit forward-mode
//! differentiation (`safe_root_dual`) and fixes the upstream
//! `find_max_quadratic` concavity check bug (`y2 < max(y1, y3)`).
//!
//! # Module Organization
//!
//! - [`accurate_sum`]: Neumaier compensated summation in `real(qp)`
//!   (`accurate_real`, `num/public/accurate_sum.f90`).
//! - [`search`]: Knuth `two_sum`, Neumaier compensated summation, monotonic
//!   `binary_search`, index permutation `qsort_index`, and quadratic
//!   interpolation/extrema solvers (`find0`, `find0_quadratic`,
//!   `find_max_quadratic`).
//! - [`quadrature`]: Re-exports Ridders Neville-tableau numerical
//!   differentiation (`dfridr`) and adaptive Simpson 3/8 quadrature
//!   (`integrate`, `integrator`, `simp38`) from [`num_lib_port`].
//! - [`brent`]: Brent (1973) derivative-free root-finding (`brent_safe_zero`,
//!   `eval_brent_safe_zero`).
//! - [`mod_brent`]: Univariate local/global minimization (`brent_local_min`,
//!   `brent_global_min`, `eval_local_min`, `eval_global_min`).
//! - [`root`]: Safeguarded Newton-Raphson + secant/bisection root-finding
//!   (`safe_root_with_brackets`, `safe_root_with_guess`) and implicit dual
//!   differentiation (`safe_root_dual`).
//! - [`mod_simplex`]: Nelder-Mead (`1965`) downhill simplex optimization
//!   (`do_simplex`) and [`mod_random`], the `r8_uniform_01` uniform PRNG.
//! - [`rk`], [`dop853`](mod@dop853), and `rk_tableau`: Adaptive explicit
//!   Runge-Kutta integrators (`dopri5`, `dop853`) with Shampine 4th-order
//!   dense output (`dense_eval`); single-step `rk2` and `rk4` are in
//!   [`num_lib_port`].
//! - [`rosenbrock`] and `rosenbrock_coeffs`: L-stable Rosenbrock-Wanner stiff
//!   ODE integrators across all 7 MESA stage families (`Ros2`, `Rose2`,
//!   `Ros3p`, `Ros3pl`, `Rodas3`, `Rodas4`, `Rodasp`).
//! - [`newton`]: Damped Newton-Raphson solver for dense, banded, and
//!   block-tridiagonal Jacobians (`newton_solve_dense`, `newton_solve_banded`,
//!   `newton_solve_block_tridiagonal`).

#![forbid(unsafe_code)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::float_cmp,
    clippy::if_not_else,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]

pub mod accurate_sum;
pub mod accurate_sum_order1;
pub mod brent;
pub mod dense_output;
pub mod dop853;
pub mod mod_bobyqa;
pub mod mod_brent;
pub mod mod_dc_decsol;
pub mod mod_dop853;
pub mod mod_dopri5;
pub mod mod_newton;
pub mod mod_random;
pub mod mod_rosenbrock;
pub mod mod_simplex;
pub mod newton;
pub mod newuoa;
pub mod num_def;
pub mod num_lib_port;
pub mod qsort;
pub mod quadrature;
pub mod rk;
mod rk_tableau;
pub mod root;
pub mod ros_coeffs;
pub mod rosenbrock;
mod rosenbrock_coeffs;
pub mod search;
pub mod solout_root;

#[cfg(test)]
mod unit_tests;

pub use accurate_sum::{neumaier_sum_qp, AccurateReal};
pub use brent::{brent_safe_zero, eval_brent_safe_zero};
pub use dop853::dop853;
pub use mod_bobyqa::{bobyqa_port, do_bobyqa, DoBobyqaResult};
pub use mod_brent::{
    brent_global_min, brent_local_min, eval_global_min, eval_local_min,
};
pub use mod_random::{get_seed, get_seed_for_random, r8_uniform_01};
pub use mod_simplex::{
    do_simplex, nm_simplex_entry, simplex_info_str, SimplexOp, SimplexResult,
    SimplexSetup,
};
pub use newton::{
    newton_solve_banded, newton_solve_block_tridiagonal, newton_solve_dense,
    NewtonConfig, NewtonResult,
};
pub use newuoa::{
    newuoa, newuoa_with_workspace, newuoa_workspace_len, NewuoaResult,
};
pub use num_lib_port::{
    dfridr, i4_uniform, integrate, integrator, linear_interp, perm_uniform,
    rk2, rk4, simp38,
};
pub use rk::{dopri5, DopriResult};
pub use root::{
    look_for_brackets, safe_root_dual, safe_root_with_brackets,
    safe_root_with_guess, safe_root_without_brackets,
};
pub use rosenbrock::{
    rosenbrock_banded, rosenbrock_banded_autonomous, rosenbrock_dae_diag,
    rosenbrock_dense, rosenbrock_dense_autonomous, RosenbrockResult,
};
pub use rosenbrock_coeffs::RosenbrockVariant;
pub use search::{
    binary_search, binary_search_1based, find0, find_max_quadratic,
    neumaier_sum, qsort_index, two_sum,
};

use std::fmt;

/// Error conditions returned by `spyres-num` numerical solvers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NumError {
    /// Input slices or bounds do not satisfy required preconditions.
    InvalidParameter(&'static str),
    /// An input argument or function evaluation produced `NaN` or $\pm\infty$.
    NonFiniteValue(&'static str),
    /// Root bracketing failed on the given interval or search range.
    BracketingFailed(&'static str),
    /// Iterative solver exceeded its maximum iteration or step budget.
    ConvergenceFailed(&'static str),
    /// Underlying linear algebra factorization or solve failed.
    LinearSolveFailed(&'static str),
}

impl fmt::Display for NumError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParameter(msg) => {
                write!(f, "invalid parameter: {msg}")
            }
            Self::NonFiniteValue(msg) => write!(f, "non-finite value: {msg}"),
            Self::BracketingFailed(msg) => {
                write!(f, "bracketing failed: {msg}")
            }
            Self::ConvergenceFailed(msg) => {
                write!(f, "convergence failed: {msg}")
            }
            Self::LinearSolveFailed(msg) => {
                write!(f, "linear solve failed: {msg}")
            }
        }
    }
}

impl std::error::Error for NumError {}
