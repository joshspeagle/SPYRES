//! Safe Rust chemical element tables, nuclide catalogs, solar abundance scales,
//! reaction $Q$-values, and composition moments (`spyres-chem`).
//!
//! Part of the Wave 2a (`chem`) microphysics layer in `SPYRES`.
//! Verified against 100% of upstream MESA `chem/test/test_output`
//! (`o16`, `AG89`, `Lodders 2003`, `composition_info`, `reaction_Qtotal`).
//! Enforces `#![forbid(unsafe_code)]` and IEEE-754 `f64` precision.
//!
//! Corresponds to upstream MESA `chem` (`chem_def.f90`, `chem_lib.f90`,
//! `chem_isos_io.f90`, and `lodders_mod.f90`):
//! - **Tier A (Static Catalogs & Queries)**: Periodic table symbols ($Z \in
//!   [0, 112]$), 24 nuclear reaction categories, 286 Anders & Grevesse (1989)
//!   and Lodders (2003) solar isotopes, 10 solar elemental abundance scales
//!   (`AG89` through `AAG21`), and [`NuclideCatalog`] (all 7,856 built-in
//!   nuclides from MESA `isotopes.data` with 24-point partition functions
//!   `pfcn[24]` + ASCII `isotopes.data` parser).
//! - **Tier B (Differentiable Kernels)**: [`get_composition_info`],
//!   [`eval_composition_moments_generic`] (monomorphized over `f64` and
//!   [`DualOrder1<N>`]), and multi-zone `rayon`-parallel
//!   [`get_composition_info_zones`].
//!
//! # Index and Memory-Order Contract
//! - Element IDs (`0` for `neut`, `e_h = 1 .. e_cn = 112`) and nuclide IDs
//!   (`chem_id >= 1`, starting at `1` for `neut`) preserve upstream MESA
//!   integer identifiers (`chem_def.f90` / `isotopes.data`).
//! - Solar metal mass-fraction arrays (`[f64; 112]`) use 0-based index `z - 1`
//!   for atomic number $Z \in [1, 112]$.
//! - Multi-zone abundance buffers (`x_zones`) use row-major `(n_zones,
//!   n_species)` layout.
//!
//! # Modules
//! - [`elements`]: Periodic table symbols, full names, dominant isotopes,
//!   nuclear reaction categories (`1..=24`), and partition function grid.
//! - [`solar_ag89`] / [`solar_ag89_data`]: Anders & Grevesse (1989) and
//!   Lodders (2003) 286-isotope solar catalog and beta-decay mapping.
//! - [`solar_scales`] / [`solar_scales_data`]: 10 solar elemental abundance
//!   scales (`AG89`, `GN93`, `GS98`, `L03`, `AGS05`, `AGSS09`, `L09`,
//!   `A09_Prz`, `MB22`, `AAG21`) and `[M/H]` conversion.
//! - [`nuclides`]: 7,856-nuclide built-in catalog, `isotopes.data` parser,
//!   and nuclear reaction $Q$-value evaluation (`reaction_Qtotal`).
//! - [`composition`]: Composition moments and analytical partial derivatives.

#![forbid(unsafe_code)]
#![allow(
    clippy::approx_constant,
    clippy::doc_markdown,
    clippy::excessive_precision,
    clippy::similar_names,
    clippy::unreadable_literal
)]

pub mod composition;
pub mod elements;
pub mod nuclides;
pub mod solar_ag89;
pub mod solar_ag89_data;
pub mod solar_scales;
pub mod solar_scales_data;

use std::error::Error;
use std::fmt::{self, Debug, Display};
use std::ops::{Add, Div, Mul, Sub};

pub use spyres_autodiff::DualOrder1;

pub use composition::{
    eval_composition_moments_generic, get_composition_info,
    get_composition_info_from_props, get_composition_info_zones,
    CompositionMoments, CompositionResult, SpeciesProps,
    PARALLEL_ZONE_THRESHOLD,
};
pub use elements::{
    category_id, category_name, chem_get_element_id, element_long_name,
    element_main_iso_name, element_name, generate_long_nuclide_names,
    generate_nuclide_names, generate_nuclide_names_fortran,
    generate_nuclide_names_fortran_signed, get_partition_fcn_indx,
    rates_category_id, try_generate_long_nuclide_names,
    try_generate_nuclide_names, CATEGORY_NAME, EL_LONG_NAME, EL_NAME,
    MAIN_ISO_NAME, MAX_EL_Z, NPART, NUM_CATEGORIES, NUM_CHEM_ELEMENTS, T_PART,
};
pub use nuclides::{
    builtin_nuclide_rows, generate_nuclide_set, get_nuclide_index_in_set,
    NuclideCatalog, NuclideEntry, NuclideSetEntry, DEL_MN, DEL_MP,
};
pub use solar_ag89::{
    ag89_yesol, ag89_zsol, chem_get_solar, chem_xsol, get_stable_mass_frac,
    lodders03_element_atom_percent, Lodders03Entry, Lodders03Table,
};
pub use solar_ag89_data::{Ag89Row, AG89_TABLE, SOLSIZ};
pub use solar_scales::{
    chem_m_div_h, chem_m_div_h_by_id, element_atomic_weights,
    solar_cno_fraction, solar_element_zfrac, try_element_atomic_weights,
    try_solar_cno_fraction, try_solar_element_zfrac, SolarScale,
};

/// Errors returned by [`spyres_chem`](crate) routines.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChemError {
    /// Invalid input parameter or unknown nuclide/scale identifier.
    InvalidInput {
        /// Calling routine context.
        context: &'static str,
        /// Diagnostic description.
        detail: String,
    },
    /// Malformed `isotopes.data` or `lodders03.data` table entry.
    TableParse {
        /// File or table identifier.
        path: String,
        /// Parse failure detail.
        detail: String,
    },
    /// I/O error reading an external table file.
    Io(String),
}

impl Display for ChemError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput { context, detail } => {
                write!(f, "{context}: {detail}")
            }
            Self::TableParse { path, detail } => {
                write!(f, "failed to parse {path}: {detail}")
            }
            Self::Io(msg) => write!(f, "I/O error: {msg}"),
        }
    }
}

impl Error for ChemError {}

/// Trait abstracting over primal IEEE-754 scalars (`f64`) and first-order
/// forward-mode dual numbers ([`DualOrder1<N>`]) for composition kernels.
pub trait ChemScalar:
    Copy
    + Clone
    + Debug
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
{
    /// Embed a constant `f64` scalar with zero derivatives.
    #[must_use]
    fn from_f64(v: f64) -> Self;

    /// Extract the primal `f64` value.
    #[must_use]
    fn val(self) -> f64;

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

impl ChemScalar for f64 {
    #[inline]
    fn from_f64(v: f64) -> Self {
        v
    }

    #[inline]
    fn val(self) -> f64 {
        self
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

impl<const N: usize> ChemScalar for DualOrder1<N> {
    #[inline]
    fn from_f64(v: f64) -> Self {
        Self::constant(v)
    }

    #[inline]
    fn val(self) -> f64 {
        self.val
    }
}

#[cfg(test)]
mod unit_tests;
