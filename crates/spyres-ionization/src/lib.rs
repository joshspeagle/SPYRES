//! Safe Rust ionic charge tables, 4D $(Z, X, \log Q, \log T)$ partial-pressure
//! and neutral-fraction interpolators, and Dupuis/Paquette diffusion charges
//! (`spyres-ionization`).
//!
//! Part of the Wave 2b (`ionization`) microphysics layer in `SPYRES`.
//! Verified against 100% of upstream MESA `ionization/test/test_output`
//! (`test_fe56_in_he4` and `do_test_eval_ionization`) and `mod_typical_charge`.
//! Enforces `#![forbid(unsafe_code)]` and IEEE-754 `f64` precision.
//!
//! Corresponds to upstream MESA `ionization` (`ionization_def.f90`,
//! `ionization_lib.f90`, `mod_ionization.f90`, `ion_tables_load.f90`,
//! `ion_tables_eval.f90`) and `star/private/mod_typical_charge.f90`:
//! - **Fe56 in He4 (`fe56_he4`)**: 2D not-a-knot bicubic spline over the
//!   $105 \times 30$ Thomas-Fermi-Dirac-Hubbard $(\log_{10} n_e, \log_{10} T)$
//!   grid (`eval_charge_of_fe56_in_he4`, `Fe56He4Table`).
//! - **4D Ionization Tables (`ion_table`, `ion_table_load`)**: 3-stage
//!   interpolator in $(Z, X, \log Q, \log T)$ over 28 output quantities
//!   (`logPgas`, `logpp_H..Fe`, `Z_H..Fe`, `fneut_H..Fe`), monomorphized over
//!   [`IonScalar`] (`f64` and [`DualOrder1<N>`]) and `rayon` parallel zones.
//! - **Diffusion Typical Charge (`typical_charge`)**: Paquette et al. (1986,
//!   Eq. 20) + Dupuis et al. (1992, Eq. 3) continuum depression (`chi_info`,
//!   `chi_effective`) and Allen (1973) ionization potentials (`Z = 1..=30`,
//!   `get_typical_charge`, `eval_typical_charge`).
//!
//! # Index and Memory-Order Contract
//! - Output channel indices (`ION_ILOG_PGAS = 1 .. ION_IFNEUT_FE = 28`)
//!   preserve 1-based MESA constants in `ionization_def.f90`, while 0-based
//!   Rust slices `[f64; 28]` index channels `0..28`.
//! - Multi-zone output arrays use row-major `(n_zones, 28)` layout.

#![forbid(unsafe_code)]
#![allow(
    clippy::approx_constant,
    clippy::doc_markdown,
    clippy::excessive_precision,
    clippy::similar_names,
    clippy::unreadable_literal
)]

pub mod fe56_he4;
pub mod fe56_he4_data_a;
pub mod fe56_he4_data_b;
pub mod fe56_he4_data_c;
pub mod ion_ascii;
pub mod ion_cache;
pub mod ion_table;
pub mod ion_table_load;
pub mod potentials_data;
pub mod typical_charge;
pub mod unwired_api;

use std::error::Error;
use std::fmt::{self, Debug, Display};
use std::ops::{Add, Div, Mul, Neg, Sub};
use std::path::Path;

pub use spyres_autodiff::DualOrder1;
use spyres_math::{cospi, log10, pow};

pub use fe56_he4::{
    eval_charge_of_fe56_in_he4, load_fe56_he4_table_summary,
    open_fe56_he4_file, parse_float_tokens, Fe56He4Summary, Fe56He4Table,
    PARALLEL_ZONE_THRESHOLD,
};
pub use fe56_he4_data_a::{
    LOG_NE_FE56_HE4, LOG_T_FE56_HE4, NUM_LOG_NE_FE56_HE4, NUM_LOG_T_FE56_HE4,
};
pub use ion_ascii::{
    build_table_splines, check_for_error_in_ion_data,
    check_ion_interpolation_data, get_ion_table_filenames, ion_read_sizes,
    ion_table_filename, load1_ion_failed, load1_ion_table,
    request_user_to_reinstall, IonAsciiHeader,
};
pub use ion_cache::read_ion_cache;
pub use ion_table::eval_ionization;
pub use ion_table_load::{
    do_read_ion_tables, init_ion_tables, load_ion_table, read_one_ion_table,
    IonTableGrid, IonTablesConfig,
};
pub use potentials_data::{IONIZATION_POTENTIALS, MAX_TYPICAL_CHARGE_Z};
pub use typical_charge::{
    chi_effective, chi_info, eval_typical_charge, get_typical_charge,
    ionization_potential,
};

/// Number of output quantities returned by [`eval_ionization`] (`28`).
pub const NUM_ION_VALS: usize = 28;

/// Number of metallicity grid tables `ion_Zs` (`5`).
pub const NUM_ION_ZS: usize = 5;

/// Number of hydrogen mass-fraction grid tables `ion_Xs` (`6`).
pub const NUM_ION_XS: usize = 6;

/// Tabulated metallicity grid $Z \in \{0.00, 0.02, 0.04, 0.20, 1.00\}$.
pub const ION_ZS: [f64; NUM_ION_ZS] = [0.00, 0.02, 0.04, 0.20, 1.00];

/// Number of valid $X$ tables for each $Z$ in [`ION_ZS`].
pub const NUM_ION_XS_FOR_Z: [usize; NUM_ION_ZS] = [6, 5, 5, 5, 1];

/// Tabulated hydrogen mass-fraction grid $X \in \{0.0, 0.2, 0.4, 0.6, 0.8,
/// 1.0\}$.
pub const ION_XS: [f64; NUM_ION_XS] = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0];

/// Ordered names of the 28 ionization output channels (`ion_result_names`).
pub const ION_RESULT_NAMES: [&str; NUM_ION_VALS] = [
    "logPgas", "logpp_H", "logpp_He", "logpp_C", "logpp_N", "logpp_O",
    "logpp_Ne", "logpp_Mg", "logpp_Si", "logpp_Fe", "Z_H", "Z_He", "Z_C",
    "Z_N", "Z_O", "Z_Ne", "Z_Mg", "Z_Si", "Z_Fe", "fneut_H", "fneut_He",
    "fneut_C", "fneut_N", "fneut_O", "fneut_Ne", "fneut_Mg", "fneut_Si",
    "fneut_Fe",
];

/// Errors returned by [`spyres_ionization`](crate) routines.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IonError {
    /// Invalid input parameter or out-of-domain coordinate.
    InvalidInput {
        /// Calling routine context.
        context: &'static str,
        /// Diagnostic description.
        detail: String,
    },
    /// 2D bicubic spline setup or evaluation error.
    Interp(String),
    /// Malformed ASCII ionization table file.
    TableParse {
        /// File path or table identifier.
        path: String,
        /// Parse failure detail.
        detail: String,
    },
    /// I/O error reading an external table file.
    Io(String),
}

impl Display for IonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput { context, detail } => {
                write!(f, "{context}: {detail}")
            }
            Self::Interp(msg) => write!(f, "interpolation error: {msg}"),
            Self::TableParse { path, detail } => {
                write!(f, "failed to parse {path}: {detail}")
            }
            Self::Io(msg) => write!(f, "I/O error: {msg}"),
        }
    }
}

impl Error for IonError {}

impl IonError {
    /// Returns the MESA `ierr` error code corresponding to this error.
    #[must_use]
    pub fn mesa_ierr(&self) -> i32 {
        match self {
            IonError::InvalidInput { detail, .. } => {
                if detail.starts_with("either T") {
                    -2
                } else if detail.starts_with("either Rho") {
                    -3
                } else {
                    -1
                }
            }
            IonError::Interp { .. } => 1,
            _ => -1,
        }
    }
}

/// Converts a finite `f64` via IEEE/x86 `cvttsd2si` truncation into `i32`,
/// returning `i32::MIN` for non-finite or out-of-range inputs (`#108`).
#[allow(clippy::cast_possible_truncation)]
pub(crate) fn fortran_cvttsd2si(pos: f64) -> i32 {
    if !pos.is_finite() {
        return i32::MIN;
    }
    let truncated = pos.trunc();
    if (-2_147_483_648.0..2_147_483_648.0).contains(&truncated) {
        truncated as i32
    } else {
        i32::MIN
    }
}

/// Matches gfortran `floor(pos)` (`cvttsd2si` + `sbb $0` on borrow/unordered).
pub(crate) fn fortran_floor_i32(pos: f64) -> i32 {
    let raw = fortran_cvttsd2si(pos);
    if !pos.is_finite() || raw == i32::MIN || pos < f64::from(raw) {
        raw.wrapping_sub(1)
    } else {
        raw
    }
}

/// Trait abstracting over primal IEEE-754 scalars (`f64`) and first-order
/// forward-mode dual numbers ([`DualOrder1<N>`]) for ionization kernels.
pub trait IonScalar:
    Copy
    + Clone
    + Debug
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
    /// Embed a constant `f64` scalar with zero derivatives.
    #[must_use]
    fn from_f64(v: f64) -> Self;

    /// Extract the primal `f64` value.
    #[must_use]
    fn val(self) -> f64;

    /// Square root $\sqrt{x}$.
    #[must_use]
    fn sqrt(self) -> Self;

    /// Base-10 logarithm $\log_{10}(x)$.
    #[must_use]
    fn log10(self) -> Self;

    /// Real power $x^p$.
    #[must_use]
    fn powf(self, p: f64) -> Self;

    /// Half-period cosine $\cos(\pi x)$.
    #[must_use]
    fn cospi(self) -> Self;

    /// Strictly IEEE-ordered addition matching x86 MESA SSE NaN propagation.
    #[must_use]
    #[inline]
    fn add_strict(self, rhs: Self) -> Self {
        self + rhs
    }

    /// Strictly IEEE-ordered subtraction matching x86 MESA SSE NaN propagation.
    #[must_use]
    #[inline]
    fn sub_strict(self, rhs: Self) -> Self {
        self - rhs
    }

    /// Strictly IEEE-ordered multiplication matching x86 MESA SSE NaN propagation.
    #[must_use]
    #[inline]
    fn mul_strict(self, rhs: Self) -> Self {
        self * rhs
    }

    /// Strictly IEEE-ordered division matching x86 MESA SSE NaN propagation.
    #[must_use]
    #[inline]
    fn div_strict(self, rhs: Self) -> Self {
        self / rhs
    }
}

/// Scalar implementation of [`IonScalar`] for native 64-bit IEEE-754 floats.
impl IonScalar for f64 {
    /// Wrap a constant `f64` scalar.
    #[inline]
    fn from_f64(v: f64) -> Self {
        v
    }

    /// Return the primal `f64` value.
    #[inline]
    fn val(self) -> f64 {
        self
    }

    /// Compute the IEEE-754 square root $\sqrt{x}$.
    #[inline]
    fn sqrt(self) -> Self {
        spyres_math::f_sqrt_mesa(self)
    }

    /// Compute the base-10 logarithm $\log_{10}(x)$.
    #[inline]
    fn log10(self) -> Self {
        log10(self)
    }

    /// Compute the real power $x^p$.
    #[inline]
    fn powf(self, p: f64) -> Self {
        pow(self, p)
    }

    /// Compute the half-period cosine $\cos(\pi x)$.
    #[inline]
    fn cospi(self) -> Self {
        cospi(self)
    }

    #[inline]
    fn add_strict(self, rhs: Self) -> Self {
        spyres_math::f_add_mesa(self, rhs)
    }

    #[inline]
    fn sub_strict(self, rhs: Self) -> Self {
        spyres_math::f_sub_mesa(self, rhs)
    }

    #[inline]
    fn mul_strict(self, rhs: Self) -> Self {
        spyres_math::f_mul_mesa(self, rhs)
    }

    #[inline]
    fn div_strict(self, rhs: Self) -> Self {
        spyres_math::f_div_mesa(self, rhs)
    }
}

/// Forward-mode automatic differentiation implementation of [`IonScalar`] for
/// [`DualOrder1<N>`].
impl<const N: usize> IonScalar for DualOrder1<N> {
    /// Embed a constant `f64` with zero derivative tangents.
    #[inline]
    fn from_f64(v: f64) -> Self {
        Self::constant(v)
    }

    /// Extract the primal `f64` value.
    #[inline]
    fn val(self) -> f64 {
        self.val
    }

    /// Propagate first-order derivatives through $\sqrt{x}$.
    #[inline]
    fn sqrt(self) -> Self {
        Self::sqrt(self)
    }

    /// Propagate first-order derivatives through $\log_{10}(x)$.
    #[inline]
    fn log10(self) -> Self {
        Self::log10(self)
    }

    /// Propagate first-order derivatives through $x^p$.
    #[inline]
    fn powf(self, p: f64) -> Self {
        Self::powf(self, p)
    }

    /// Propagate first-order derivatives through $\cos(\pi x)$.
    #[inline]
    fn cospi(self) -> Self {
        Self::cospi(self)
    }
}

/// Initialized ionization table state returned by [`ionization_init`]
/// (`ionization/public/ionization_lib.f90:30-44`).
#[derive(Debug, Clone)]
pub struct IonizationTables {
    /// Loaded 4D $(Z, X, \log Q, \log T)$ ionization spline grid.
    pub ion_grid: IonTableGrid,
    /// Loaded $105 \times 30$ ${}^{56}\mathrm{Fe}$-in-${}^4\mathrm{He}$ spline table.
    pub fe56_he4: Fe56He4Table,
}

/// Initializes ionization and ${}^{56}\mathrm{Fe}$-in-${}^4\mathrm{He}$ spline
/// tables from `data_dir` (`ionization_init` in
/// `ionization/public/ionization_lib.f90:30-44`).
///
/// Configures `file_prefix` (e.g. `"ion"`), `z1_suffix` (e.g. `""` or
/// `"_CO_1"`), and per-table Fortran unformatted `.bin` caching via
/// `cache_dir` (defaulting to `data_dir/cache` when `None`) and `use_cache`.
///
/// # Errors
/// Returns [`IonError`] if any ionization or Fe56-in-He4 table cannot be
/// opened, validated, or fitted.
pub fn ionization_init(
    data_dir: &Path,
    file_prefix: &str,
    z1_suffix: &str,
    cache_dir: Option<&Path>,
    use_cache: bool,
) -> Result<IonizationTables, IonError> {
    let config = init_ion_tables(
        data_dir,
        file_prefix,
        z1_suffix,
        cache_dir,
        use_cache,
    )?;
    let ion_grid = load_ion_table(&config)?;
    let fe56_he4 = Fe56He4Table::from_data_dir(data_dir)?;
    Ok(IonizationTables { ion_grid, fe56_he4 })
}

#[cfg(test)]
mod unit_tests;
