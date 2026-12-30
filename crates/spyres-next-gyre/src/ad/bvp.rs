// SPDX-License-Identifier: GPL-3.0-only
//! Adiabatic boundary value problem (`ad_bvp_m`) and `Wave` reconstruction.

use crate::context::{Context, StateC};
use crate::ext_complex::ExtC;
use crate::ext_real::ExtR;
use crate::fcomplex::Cplx;
use crate::grid::Grid;
use crate::mode::Wave;
use crate::par::{ModePar, NumPar, OscPar};
use crate::qad_eval::QadEval;
use crate::rad::GyreTap;
use crate::sysmtx_factory::{sysmtx, Sysmtx};
use crate::GyreError;

use super::bound::AdBound;
use super::diff::AdDiff;
use super::trans::AdTrans;
use super::N_E;

/// `ad_bvp_t` (`ad/ad_bvp_m.fypp:84-139`) over `bvp_rt` (`bvp_m.fypp`).
#[derive(Debug, Clone)]
pub struct AdBvp<'a> {
    /// The context.
    pub cx: &'a Context<'a>,
    /// The grid.
    pub gr: Grid,
    bd: AdBound,
    df: Vec<AdDiff>,
    /// Variable transform on the full grid.
    pub tr: AdTrans,
    /// The system matrix.
    pub sm: Sysmtx<f64>,
    factored: bool,
    /// The quasi-adiabatic evaluator `qe`, set when `quasiad_eigfuncs`.
    pub qe: Option<QadEval>,
    /// `md_p`.
    pub md_p: ModePar,
    /// `nm_p`.
    pub nm_p: NumPar,
    /// `os_p`.
    pub os_p: OscPar,
}

impl<'a> AdBvp<'a> {
    /// `ad_bvp_t(cx, gr, md_p, nm_p, os_p)`.
    ///
    /// # Errors
    ///
    /// [`GyreError::Abort`] for an invalid `matrix_type`; component and
    /// quasi-adiabatic evaluator construction errors.
    pub fn new(
        cx: &'a Context<'a>,
        gr: &Grid,
        md_p: &ModePar,
        nm_p: &NumPar,
        os_p: &OscPar,
    ) -> Result<Self, GyreError> {
        let bd = AdBound::new(cx, md_p, os_p)?;
        let mut df = Vec::with_capacity(gr.n() - 1);
        for j in 0..gr.n() - 1 {
            df.push(AdDiff::new(cx, gr.pt[j], gr.pt[j + 1], md_p, nm_p, os_p)?);
        }
        // `sysmtx_r_(...)` (`gyre/gyre/src/matrix/sysmtx_factory_m.fypp:59-81`)
        let sm = sysmtx(
            gr.n() - 1,
            N_E,
            AdBound::N_I,
            AdBound::N_O,
            &nm_p.matrix_type,
        )?;
        let mut tr = AdTrans::new(md_p, os_p)?;
        tr.stencil(cx, &gr.pt)?;
        // `gyre/gyre/src/ad/ad_bvp_m.fypp:125-129`
        let qe = if os_p.quasiad_eigfuncs {
            let mut qad_os_p = os_p.clone();
            qad_os_p.variables_set = "GYRE".into();
            Some(QadEval::new(cx, gr, md_p, &qad_os_p)?)
        } else {
            None
        };
        Ok(Self {
            cx,
            gr: gr.clone(),
            bd,
            df,
            tr,
            sm,
            factored: false,
            qe,
            md_p: md_p.clone(),
            nm_p: nm_p.clone(),
            os_p: os_p.clone(),
        })
    }

    /// Number of grid points `n`.
    #[must_use]
    pub fn n(&self) -> usize {
        self.df.len() + 1
    }

    /// `build(st)` (`bvp_m.fypp:133-173`).
    ///
    /// # Errors
    ///
    /// Component build errors.
    pub fn build(
        &mut self,
        omega: f64,
        mode_build: bool,
        tap: &mut dyn GyreTap,
    ) -> Result<(), GyreError> {
        let (b_i, scl_i) = self.bd.build_i(self.cx, omega)?;
        self.sm.set_b_i(&b_i, &scl_i);
        let (b_o, scl_o) = self.bd.build_o(self.cx, omega)?;
        self.sm.set_b_o(&b_o, &scl_o);
        tap.build_ad(self.n(), mode_build, omega, &b_i, &b_o);
        for j in 0..self.n() - 1 {
            let (e_l, e_r, scl) = self.df[j].build(self.cx, omega)?;
            self.sm.set_e(j, &e_l, &e_r, scl);
            tap.block_ad(j + 1, &e_l, &e_r, scl);
        }
        self.factored = false;
        Ok(())
    }

    /// `factor()` (`bvp_m.fypp:177-191`).
    ///
    /// # Errors
    ///
    /// LAPACK errors.
    pub fn factor(&mut self) -> Result<(), GyreError> {
        self.sm.factor()?;
        self.factored = true;
        Ok(())
    }

    /// `det()` (`bvp_m.fypp:195-210`).
    ///
    /// # Errors
    ///
    /// Unfactored matrix (`ASSERT`), LAPACK errors.
    pub fn det(&self) -> Result<ExtR, GyreError> {
        if !self.factored {
            return Err(GyreError::Assert("matrix has not been factorized"));
        }
        self.sm.det()
    }

    /// `soln_vec_hom()` (`bvp_m.fypp:214-233`): `y(4, n)` column-major.
    ///
    /// # Errors
    ///
    /// LAPACK errors.
    pub fn soln_vec_hom(&self) -> Result<Vec<f64>, GyreError> {
        self.sm.soln_vec_hom()
    }

    /// `soln_vec_inhom(z_i, z_o)` (`gyre/gyre/src/bvp/bvp_m.fypp:237-261`):
    /// `y(4, n)` column-major. `ASSERT_DEBUG(factored)` is compiled out.
    ///
    /// # Errors
    ///
    /// LAPACK errors.
    pub fn soln_vec_inhom(
        &self,
        z_i: &[f64],
        z_o: &[f64],
    ) -> Result<Vec<f64>, GyreError> {
        self.sm.soln_vec_inhom(z_i, z_o)
    }

    /// `resd_vec_hom(y)` (`gyre/gyre/src/bvp/bvp_m.fypp:265-291`).
    #[must_use]
    pub fn resd_vec_hom(&self, y: &[f64]) -> Vec<f64> {
        self.sm.resd_vec_hom(y)
    }

    /// `resd_vec_inhom(y, z_i, z_o)` (`gyre/gyre/src/bvp/bvp_m.fypp:295-326`).
    #[must_use]
    pub fn resd_vec_inhom(
        &self,
        y: &[f64],
        z_i: &[f64],
        z_o: &[f64],
    ) -> Vec<f64> {
        self.sm.resd_vec_inhom(y, z_i, z_o)
    }
}

/// `wave_t(bp, st, id)` for the adiabatic BVP (`wave_t_hom_`,
/// `gyre/gyre/src/ad/ad_bvp_m.fypp:143-175`).
///
/// # Errors
///
/// BVP and wave construction errors.
pub fn ad_wave_hom<'a>(
    bp: &mut AdBvp<'a>,
    omega: f64,
    id: i32,
    tap: &mut dyn GyreTap,
) -> Result<Wave<'a>, GyreError> {
    bp.build(omega, true, tap)?;
    bp.factor()?;
    let y = bp.soln_vec_hom()?;
    ad_wave_canonical(bp, omega, &y, id)
}

/// `wave_t(bp, st, z_i, z_o, id)` for the adiabatic BVP (`wave_t_inhom_`,
/// `gyre/gyre/src/ad/ad_bvp_m.fypp:179-216`).
///
/// # Errors
///
/// BVP and wave construction errors.
///
/// # Panics
///
/// When `z_i` or `z_o` has the wrong length (`CHECK_BOUNDS`).
pub fn ad_wave_inhom<'a>(
    bp: &mut AdBvp<'a>,
    omega: f64,
    z_i: &[f64],
    z_o: &[f64],
    id: i32,
    tap: &mut dyn GyreTap,
) -> Result<Wave<'a>, GyreError> {
    assert_eq!(z_i.len(), AdBound::N_I, "CHECK_BOUNDS(SIZE(z_i), n_i)");
    assert_eq!(z_o.len(), AdBound::N_O, "CHECK_BOUNDS(SIZE(z_o), n_o)");
    bp.build(omega, true, tap)?;
    bp.factor()?;
    let y = bp.soln_vec_inhom(z_i, z_o)?;
    ad_wave_canonical(bp, omega, &y, id)
}

/// The shared tail of `wave_t_hom_`/`wave_t_inhom_`: conversion to
/// canonical form (`trans_vars(..., from=.FALSE.)`) and `wave_t_y_`.
fn ad_wave_canonical<'a>(
    bp: &AdBvp<'a>,
    omega: f64,
    y: &[f64],
    id: i32,
) -> Result<Wave<'a>, GyreError> {
    let n = bp.n();
    let mut y_can = vec![0.0; 4 * n];
    for j in 0..n {
        let yj = bp.tr.trans_vars_to(
            bp.cx,
            [y[4 * j], y[4 * j + 1], y[4 * j + 2], y[4 * j + 3]],
            j,
            omega,
        )?;
        y_can[4 * j..4 * j + 4].copy_from_slice(&yj);
    }
    ad_wave_y(bp, omega, &y_can, id)
}

/// `wave_t_y_(bp, st, y, id)` (`gyre/gyre/src/ad/ad_bvp_m.fypp:220-260`).
///
/// # Errors
///
/// Quasi-adiabatic evaluation and wave construction errors.
///
/// # Panics
///
/// When `y` is not `4 n` long (`CHECK_BOUNDS`).
pub fn ad_wave_y<'a>(
    bp: &AdBvp<'a>,
    omega: f64,
    y: &[f64],
    id: i32,
) -> Result<Wave<'a>, GyreError> {
    let n = bp.n();
    assert_eq!(y.len(), 4 * n, "CHECK_BOUNDS(SHAPE(y), (n_e, n))");
    // :235: st_c = state_ct(CMPLX(st%omega, KIND=RD), st%omega)
    let st_c = StateC {
        omega: Cplx::from_real(omega),
        omega_r: omega,
    };
    let y_c = if let Some(qe) = &bp.qe {
        // :241
        qe.y_qad(bp.cx, &st_c, y)?
    } else {
        // :245-246
        let mut y_c = vec![Cplx::from_real(0.0); 6 * n];
        for j in 0..n {
            for r in 0..4 {
                y_c[6 * j + r] = Cplx::from_real(y[4 * j + r]);
            }
        }
        y_c
    };
    let discrim = ExtC::from_extr(bp.det()?);
    Wave::new(
        st_c.omega, y_c, discrim, bp.cx, &bp.gr, &bp.md_p, &bp.nm_p, &bp.os_p,
        id,
    )
}
