// SPDX-License-Identifier: GPL-3.0-only
//! Nonadiabatic boundary value problem (`nad_bvp_m`) and `Wave` reconstruction.

use crate::context::{Context, StateC};
use crate::ext_complex::ExtC;
use crate::fcomplex::Cplx;
use crate::grid::Grid;
use crate::mode::Wave;
use crate::par::{ModePar, NumPar, OscPar};
use crate::rad::GyreTap;
use crate::sysmtx_factory::{sysmtx, Sysmtx};
use crate::GyreError;

use super::bound::NadBound;
use super::diff::NadDiff;
use super::trans::NadTrans;
use super::{state_c, N_E};

/// `nad_bvp_t` (`nad_bvp_m.fypp:81-129`) over `bvp_ct` (`bvp_m.fypp`).
#[derive(Debug, Clone)]
pub struct NadBvp<'a> {
    /// The context.
    pub cx: &'a Context<'a>,
    /// The grid.
    pub gr: Grid,
    bd: NadBound,
    df: Vec<NadDiff>,
    /// `tr`, the stencilled variables transformation.
    pub tr: NadTrans,
    /// The system matrix.
    pub sm: Sysmtx<Cplx>,
    factored: bool,
    /// `md_p`.
    pub md_p: ModePar,
    /// `nm_p`.
    pub nm_p: NumPar,
    /// `os_p`.
    pub os_p: OscPar,
}

impl<'a> NadBvp<'a> {
    /// `nad_bvp_t(cx, gr, md_p, nm_p, os_p)`.
    ///
    /// # Errors
    ///
    /// Component errors.
    pub fn new(
        cx: &'a Context<'a>,
        gr: &Grid,
        md_p: &ModePar,
        nm_p: &NumPar,
        os_p: &OscPar,
    ) -> Result<Self, GyreError> {
        let bd = NadBound::new(cx, md_p, os_p)?;
        let mut df = Vec::with_capacity(gr.n() - 1);
        for j in 0..gr.n() - 1 {
            df.push(NadDiff::new(
                cx,
                gr.pt[j],
                gr.pt[j + 1],
                md_p,
                nm_p,
                os_p,
            )?);
        }
        // `sysmtx_c_(...)` (`gyre/gyre/src/matrix/sysmtx_factory_m.fypp:59-81`)
        let sm = sysmtx(
            gr.n() - 1,
            N_E,
            NadBound::N_I,
            NadBound::N_O,
            &nm_p.matrix_type,
        )?;
        // bp%tr = nad_trans_t(...); call bp%tr%stencil(gr%pt)
        let mut tr = NadTrans::new(md_p, os_p)?;
        tr.stencil(cx, &gr.pt)?;
        Ok(Self {
            cx,
            gr: gr.clone(),
            bd,
            df,
            tr,
            sm,
            factored: false,
            md_p: md_p.clone(),
            nm_p: nm_p.clone(),
            os_p: os_p.clone(),
        })
    }

    /// Number of grid points.
    #[must_use]
    pub fn n(&self) -> usize {
        self.df.len() + 1
    }

    /// `build(st)` (`bvp_m.fypp:133-173`).
    ///
    /// # Errors
    ///
    /// Component errors.
    pub fn build(
        &mut self,
        omega: Cplx,
        mode_build: bool,
        tap: &mut dyn GyreTap,
    ) -> Result<(), GyreError> {
        self.build_st(&state_c(omega), mode_build, tap)
    }

    /// [`Self::build`] with the full state `st`.
    ///
    /// # Errors
    ///
    /// Component errors.
    pub fn build_st(
        &mut self,
        st: &StateC,
        mode_build: bool,
        tap: &mut dyn GyreTap,
    ) -> Result<(), GyreError> {
        let omega = st.omega;
        let (b_i, scl_i) = self.bd.build_i_st(self.cx, st)?;
        self.sm.set_b_i(&b_i, &scl_i);
        let (b_o, scl_o) = self.bd.build_o_st(self.cx, st)?;
        self.sm.set_b_o(&b_o, &scl_o);
        tap.build_c(self.n(), mode_build, omega, &b_i, &b_o);
        for j in 0..self.n() - 1 {
            let (e_l, e_r, scl) = self.df[j].build_st(self.cx, st)?;
            self.sm.set_e(j, &e_l, &e_r, scl);
            tap.block_c(j + 1, &e_l, &e_r, scl);
        }
        self.factored = false;
        Ok(())
    }

    /// `factor()`.
    ///
    /// # Errors
    ///
    /// LAPACK errors.
    pub fn factor(&mut self) -> Result<(), GyreError> {
        self.sm.factor()?;
        self.factored = true;
        Ok(())
    }

    /// `det()`.
    ///
    /// # Errors
    ///
    /// Unfactored matrix (`ASSERT`); LAPACK errors.
    pub fn det(&self) -> Result<ExtC, GyreError> {
        if !self.factored {
            return Err(GyreError::Assert("matrix has not been factorized"));
        }
        self.sm.det()
    }

    /// `soln_vec_hom()`: `y(6, n)` column-major.
    ///
    /// # Errors
    ///
    /// LAPACK errors.
    pub fn soln_vec_hom(&self) -> Result<Vec<Cplx>, GyreError> {
        self.sm.soln_vec_hom()
    }

    /// `soln_vec_inhom(z_i, z_o)` (`gyre/gyre/src/bvp/bvp_m.fypp:237-261`):
    /// `y(6, n)` column-major.
    ///
    /// # Errors
    ///
    /// LAPACK errors.
    pub fn soln_vec_inhom(
        &self,
        z_i: &[Cplx],
        z_o: &[Cplx],
    ) -> Result<Vec<Cplx>, GyreError> {
        self.sm.soln_vec_inhom(z_i, z_o)
    }

    /// `resd_vec_hom(y)` (`gyre/gyre/src/bvp/bvp_m.fypp:265-291`).
    #[must_use]
    pub fn resd_vec_hom(&self, y: &[Cplx]) -> Vec<Cplx> {
        self.sm.resd_vec_hom(y)
    }

    /// `resd_vec_inhom(y, z_i, z_o)` (`gyre/gyre/src/bvp/bvp_m.fypp:295-326`).
    #[must_use]
    pub fn resd_vec_inhom(
        &self,
        y: &[Cplx],
        z_i: &[Cplx],
        z_o: &[Cplx],
    ) -> Vec<Cplx> {
        self.sm.resd_vec_inhom(y, z_i, z_o)
    }
}

/// `wave_t(bp, st, id)` for the nonadiabatic BVP (`wave_t_hom_` and
/// `wave_t_y_`, `nad_bvp_m.fypp:133-229`), including the variables
/// transformation back to GYRE's canonical form (`nad_trans_m.fypp:287-333`).
///
/// # Errors
///
/// Component errors.
pub fn nad_wave_hom<'a>(
    bp: &mut NadBvp<'a>,
    omega: Cplx,
    id: i32,
    tap: &mut dyn GyreTap,
) -> Result<Wave<'a>, GyreError> {
    nad_wave_hom_st(bp, &state_c(omega), id, tap)
}

/// [`nad_wave_hom`] with the full state `st` (preserving `st.omega_r` across
/// proximity searches).
///
/// # Errors
///
/// Component errors.
pub fn nad_wave_hom_st<'a>(
    bp: &mut NadBvp<'a>,
    st: &StateC,
    id: i32,
    tap: &mut dyn GyreTap,
) -> Result<Wave<'a>, GyreError> {
    bp.build_st(st, true, tap)?;
    bp.factor()?;
    let y = bp.soln_vec_hom()?;
    nad_wave_canonical(bp, st, y, id)
}

/// `wave_t(bp, st, z_i, z_o, id)` for the nonadiabatic BVP
/// (`wave_t_inhom_`, `gyre/gyre/src/nad/nad_bvp_m.fypp:167-202`).
///
/// # Errors
///
/// Component errors.
///
/// # Panics
///
/// When `z_i` or `z_o` has the wrong length (`CHECK_BOUNDS`).
pub fn nad_wave_inhom<'a>(
    bp: &mut NadBvp<'a>,
    st: &StateC,
    z_i: &[Cplx],
    z_o: &[Cplx],
    id: i32,
    tap: &mut dyn GyreTap,
) -> Result<Wave<'a>, GyreError> {
    assert_eq!(z_i.len(), NadBound::N_I, "CHECK_BOUNDS(SIZE(z_i), n_i)");
    assert_eq!(z_o.len(), NadBound::N_O, "CHECK_BOUNDS(SIZE(z_o), n_o)");
    bp.build_st(st, true, tap)?;
    bp.factor()?;
    let y = bp.soln_vec_inhom(z_i, z_o)?;
    nad_wave_canonical(bp, st, y, id)
}

/// Conversion to canonical form and `wave_t_y_`
/// (`gyre/gyre/src/nad/nad_bvp_m.fypp:206-229`).
fn nad_wave_canonical<'a>(
    bp: &NadBvp<'a>,
    st: &StateC,
    mut y: Vec<Cplx>,
    id: i32,
) -> Result<Wave<'a>, GyreError> {
    // Convert to canonical form (nad_bvp_m.fypp:150-153)
    for j in 0..bp.n() {
        let yj = bp.tr.trans_vars_st(
            bp.cx,
            std::array::from_fn(|r| y[6 * j + r]),
            j,
            st,
            false,
        )?;
        y[6 * j..6 * j + 6].copy_from_slice(&yj);
    }
    let discrim = bp.det()?;
    Wave::new_with_state(
        *st, false, y, discrim, bp.cx, &bp.gr, &bp.md_p, &bp.nm_p, &bp.os_p, id,
    )
}
