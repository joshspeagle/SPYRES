// SPDX-License-Identifier: GPL-3.0-only
//! GYRE's system-matrix factory (`gyre/gyre/src/matrix/sysmtx_factory_m.fypp`)
//! and the polymorphic `class(sysmtx_rt)` / `class(sysmtx_ct)` it returns,
//! as an enum over the block-bidiagonal and banded implementations.

use crate::band_sysmtx::BandSysmtx;
use crate::scalar::Scalar;
use crate::sysmtx::BlockSysmtx;
use crate::GyreError;

/// `class(sysmtx_rt)` (`T = f64`) or `class(sysmtx_ct)` (`T = Cplx`).
#[derive(Debug, Clone)]
pub enum Sysmtx<T: Scalar> {
    /// `block_sysmtx_rt` / `block_sysmtx_ct` (`matrix_type = 'BLOCK'`).
    Block(BlockSysmtx<T>),
    /// `band_sysmtx_rt` / `band_sysmtx_ct` (`matrix_type = 'BAND'`).
    Band(BandSysmtx<T>),
}

/// `sysmtx_${S}$_(n, n_e, n_i, n_o, np)`
/// (`gyre/gyre/src/matrix/sysmtx_factory_m.fypp:59-81`).
///
/// # Errors
///
/// [`GyreError::Abort`] for an unknown `matrix_type` (`'invalid
/// matrix_type'`).
pub fn sysmtx<T: Scalar>(
    n: usize,
    n_e: usize,
    n_i: usize,
    n_o: usize,
    matrix_type: &str,
) -> Result<Sysmtx<T>, GyreError> {
    match matrix_type {
        "BAND" => Ok(Sysmtx::Band(BandSysmtx::new(n, n_e, n_i, n_o))),
        "BLOCK" => Ok(Sysmtx::Block(BlockSysmtx::new(n, n_e, n_i, n_o))),
        _ => Err(GyreError::Abort("invalid matrix_type")),
    }
}

impl<T: Scalar> Sysmtx<T> {
    /// `set_B_i(B, scl)`.
    pub fn set_b_i(&mut self, b: &[T], scl: &[T]) {
        match self {
            Self::Block(sm) => sm.set_b_i(b, scl),
            Self::Band(sm) => sm.set_b_i(b, scl),
        }
    }

    /// `set_B_o(B, scl)`.
    pub fn set_b_o(&mut self, b: &[T], scl: &[T]) {
        match self {
            Self::Block(sm) => sm.set_b_o(b, scl),
            Self::Band(sm) => sm.set_b_o(b, scl),
        }
    }

    /// `set_E(k, E_l, E_r, scl)` with a 0-based `k`.
    pub fn set_e(&mut self, k: usize, e_l: &[T], e_r: &[T], scl: T::Ext) {
        match self {
            Self::Block(sm) => sm.set_e(k, e_l, e_r, scl),
            Self::Band(sm) => sm.set_e(k, e_l, e_r, scl),
        }
    }

    /// `factor()`.
    ///
    /// # Errors
    ///
    /// LAPACK errors.
    pub fn factor(&mut self) -> Result<(), GyreError> {
        match self {
            Self::Block(sm) => sm.factor(),
            Self::Band(sm) => sm.factor(),
        }
    }

    /// `det()`.
    ///
    /// # Errors
    ///
    /// LAPACK errors.
    pub fn det(&self) -> Result<T::Ext, GyreError> {
        match self {
            Self::Block(sm) => sm.det(),
            Self::Band(sm) => sm.det(),
        }
    }

    /// `soln_vec_hom()`.
    ///
    /// # Errors
    ///
    /// LAPACK errors and undefined upstream paths.
    pub fn soln_vec_hom(&self) -> Result<Vec<T>, GyreError> {
        match self {
            Self::Block(sm) => sm.soln_vec_hom(),
            Self::Band(sm) => sm.soln_vec_hom(),
        }
    }

    /// `soln_vec_inhom(v_i, v_o)`.
    ///
    /// # Errors
    ///
    /// LAPACK errors.
    pub fn soln_vec_inhom(
        &self,
        v_i: &[T],
        v_o: &[T],
    ) -> Result<Vec<T>, GyreError> {
        match self {
            Self::Block(sm) => sm.soln_vec_inhom(v_i, v_o),
            Self::Band(sm) => sm.soln_vec_inhom(v_i, v_o),
        }
    }

    /// `resd_vec_hom(u)`.
    #[must_use]
    pub fn resd_vec_hom(&self, u: &[T]) -> Vec<T> {
        match self {
            Self::Block(sm) => sm.resd_vec_hom(u),
            Self::Band(sm) => sm.resd_vec_hom(u),
        }
    }

    /// `resd_vec_inhom(u, v_i, v_o)`.
    #[must_use]
    pub fn resd_vec_inhom(&self, u: &[T], v_i: &[T], v_o: &[T]) -> Vec<T> {
        match self {
            Self::Block(sm) => sm.resd_vec_inhom(u, v_i, v_o),
            Self::Band(sm) => sm.resd_vec_inhom(u, v_i, v_o),
        }
    }
}
