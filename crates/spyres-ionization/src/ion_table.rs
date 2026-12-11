//! Four-dimensional $(Z, X, \log Q, \log T)$ 3-stage ionization table
//! evaluator (`ion_tables_eval.f90`).
//!
//! Evaluates the 28 ionization output channels (`logPgas`, `logpp_H..Fe`,
//! `Z_H..Fe`, `fneut_H..Fe`) on an [`IonTableGrid`] in three stages:
//! 1. **Stage 1 ($(\log Q, \log T)$ bicubic spline)**: Evaluates precomputed
//!    not-a-knot bicubic splines (`Do_ion_Interpolations`) with silent boundary
//!    clamping (`Locate_logQ`, `Locate_logT` with $+10^{-4}$ index bias).
//! 2. **Stage 2 ($X$ interpolation)**: 3-point quadratic Lagrange near edges
//!    (`ix_hi - ix_lo == 2`) or 4-point blended quadratic-cubic on interior
//!    intervals (`Get_ion_for_X`).
//! 3. **Stage 3 ($Z$ interpolation)**: 3-point quadratic Lagrange on $Z \in
//!    [0, 0.04]$ (`ion_Zs(1..3)`) or cosine-smoothed `0.5 * (1 - cos(pi *
//!    alfa))` blending on $Z \in (0.04, 1.0]$ (`Get_ion_ZResults`).
//!
//! # Output Channel Ordering (`[T; 28]`)
//! - `0`: `logPgas` ($\log_{10} P_{\mathrm{gas}}$ in $\mathrm{dyn\,cm^{-2}}$).
//! - `1..10`: `logpp_H..Fe` (log partial pressures for H, He, C, N, O, Ne,
//!   Mg, Si, Fe).
//! - `10..19`: `Z_H..Fe` (mean ionic charges for H, He, C, N, O, Ne, Mg,
//!   Si, Fe).
//! - `19..28`: `fneut_H..Fe` (neutral fractions for H, He, C, N, O, Ne,
//!   Mg, Si, Fe).

use rayon::prelude::*;
use spyres_const::ONE_SIXTH;
use spyres_utils::is_bad;

use crate::fe56_he4::PARALLEL_ZONE_THRESHOLD;
use crate::ion_table_load::{locate_axis, resolve_pair, IonTableGrid};
use crate::{
    IonError, IonScalar, ION_XS, ION_ZS, NUM_ION_VALS, NUM_ION_XS_FOR_Z,
};

/// Precomputed Stage 1 $(\log Q, \log T)$ bicubic cell indices and basis
/// weights shared across all $(Z, X)$ tables for a single stellar zone.
#[derive(Clone, Copy)]
pub struct QtBasis<T: IonScalar> {
    /// Flat base offsets `(idx00, idx01, idx10, idx11)` into each channel's
    /// spline array.
    pub idx: [usize; 4],
    /// Linear and cubic basis weights `(xp, xpi, cx, cxi)` along $\log Q$.
    pub qx: [T; 4],
    /// Linear and cubic basis weights `(yp, ypi, cy, cyi)` along $\log_{10} T$.
    pub ty: [T; 4],
    /// Scaled step factors `(hx^2 / 6, hy^2 / 6, hx^2 hy^2 / 36)`.
    pub scales: [T; 3],
}

impl IonTableGrid {
    /// Evaluate all 28 ionization channels generically over `T: IonScalar`
    /// (`f64` or `DualOrder1<N>`) at $(Z, X, \log_{10}\rho, \log_{10} T)$.
    ///
    /// Implements `Get_ion_ZResults` in `ion_tables_eval.f90`:
    /// - For $Z < 10^{-6}$, returns the $Z = 0$ slice (`iz = 0`).
    /// - For $Z \in [10^{-6}, 0.04]$, evaluates the 3-point uniform quadratic
    ///   Lagrange interpolant across `iz = 0, 1, 2` ($Z = 0.00, 0.02, 0.04$).
    /// - For $Z \in (0.04, 0.20]$ and $Z \in (0.20, 1.00 - 10^{-6}]$, blends
    ///   adjacent $Z$ slices via cosine weights $\alpha = \tfrac{1}{2}[1 -
    ///   \cos(\pi \Delta Z)]$.
    /// - For $Z > 1.00 - 10^{-6}$, returns the pure-metal slice (`iz = 4`).
    ///
    /// # Errors
    /// Returns [`IonError::InvalidInput`] if `x` is `NaN` on any evaluated
    /// $Z$ slice with `num_ion_Xs_for_Z > 1` (matching `Get_ion_for_X` at
    /// `ion_tables_eval.f90:260-292`).
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    pub fn eval_generic<T: IonScalar>(
        &self,
        z_in: T,
        x_in: T,
        log10_rho: T,
        log10_t: T,
    ) -> Result<[T; NUM_ION_VALS], IonError> {
        let zero = T::from_f64(0.0);
        let x = if x_in.val() < 1.0e-20 { zero } else { x_in };
        let z = if z_in.val() < 1.0e-20 { zero } else { z_in };
        let qt = self.prepare_qt_basis(log10_rho, log10_t);
        let tiny = 1.0e-6;

        if z.val() < tiny {
            return self.eval_for_x(0, x, &qt);
        }
        if z.val() > ION_ZS[2] {
            if z.val() <= ION_ZS[3] {
                return self.interp2_z(2, 3, z, x, &qt);
            } else if z.val() <= ION_ZS[4] - tiny {
                return self.interp2_z(3, 4, z, x, &qt);
            }
            return self.eval_for_x(4, x, &qt);
        }

        let r0 = self.eval_for_x(0, x, &qt)?;
        let r1 = self.eval_for_x(1, x, &qt)?;
        let r2 = self.eval_for_x(2, x, &qt)?;
        // A `NaN` `Z` reaches this branch and the full 3-point sum, with no
        // early return (`ion_tables_eval.f90:171-204`): every `c(j)` becomes
        // `Z`'s quiet `NaN`, and a `NaN` table value in `res_zx(:,2)` wins
        // over it (`ion_tables_eval.o:0x1260-0x132d`, #1606).
        Ok(quad_3pt(
            T::from_f64(ION_ZS[1] - ION_ZS[0]),
            z,
            &r0,
            &r1,
            &r2,
        ))
    }

    /// Cosine-smoothed 2-point interpolation in $Z$ (`do_interp2`).
    ///
    /// Computes the $C^1$-smooth transition weight
    /// $\alpha = \tfrac{1}{2}[1 - \cos(\pi (Z - Z_1) / (Z_2 - Z_1))]$ and
    /// blends $(1 - \alpha) \mathbf{r}(Z_1) + \alpha \mathbf{r}(Z_2) + 0$.
    ///
    /// # Errors
    /// Returns [`IonError::InvalidInput`] if `x` is `NaN` when either
    /// bracketed $Z$ slice has `num_ion_Xs_for_Z > 1`
    /// (`ion_tables_eval.f90:260-292`).
    pub fn interp2_z<T: IonScalar>(
        &self,
        iz1: usize,
        iz2: usize,
        z: T,
        x: T,
        qt: &QtBasis<T>,
    ) -> Result<[T; NUM_ION_VALS], IonError> {
        let z1 = T::from_f64(ION_ZS[iz1]);
        let z2 = T::from_f64(ION_ZS[iz2]);
        let zero = T::from_f64(0.0);
        let one = T::from_f64(1.0);
        let half = T::from_f64(0.5);
        // `do_interp2` operand order (`ion_tables_eval.o:0xf40-0xf7e, 0xfee`,
        // #1606).
        let raw_alfa = z.sub_strict(z1).div_strict(z2.sub_strict(z1));
        let alfa = one.sub_strict(raw_alfa.cospi()).mul_strict(half);
        let beta = one.sub_strict(alfa);
        let r1 = self.eval_for_x(iz1, x, qt)?;
        let r2 = self.eval_for_x(iz2, x, qt)?;
        let mut out = [zero; NUM_ION_VALS];
        for k in 0..NUM_ION_VALS {
            out[k] = (beta * r1[k] + alfa * r2[k]) + zero;
            if out[k].val().is_nan() {
                out[k] = interp2_z_nan_bits(alfa, beta, r1[k], r2[k]);
            }
        }
        Ok(out)
    }

    /// Checked Stage 2 interpolation in $X$ at fixed `iz` (`Get_ion_for_X`).
    ///
    /// # Errors
    /// Returns [`IonError::InvalidInput`] if `x` is `NaN` when
    /// `NUM_ION_XS_FOR_Z[iz] > 1` (upstream `Get_ion_for_X` selects
    /// `XTable(1)` whenever `num_Xs == 1` even for `NaN` `X`, and otherwise
    /// hits `ix_hi = -1` and aborts at `ion_tables_eval.f90:260-292`).
    pub fn try_eval_for_x(
        &self,
        iz: usize,
        x: f64,
        qt: &QtBasis<f64>,
    ) -> Result<[f64; NUM_ION_VALS], IonError> {
        self.eval_for_x(iz, x, qt)
    }

    /// Stage 2 interpolation in $X$ at fixed `iz` (`Get_ion_for_X`).
    ///
    /// Uses a 3-point uniform quadratic Lagrange polynomial near the low-$X$
    /// (`X <= 0.2`) and high-$X$ (`X >= X[num_xs - 2]`) boundaries, and a
    /// 4-point blended quadratic-cubic stencil across interior intervals.
    fn eval_for_x<T: IonScalar>(
        &self,
        iz: usize,
        x: T,
        qt: &QtBasis<T>,
    ) -> Result<[T; NUM_ION_VALS], IonError> {
        let num_xs = NUM_ION_XS_FOR_Z[iz];
        if x.val() < 1.0e-6 || num_xs == 1 {
            return Ok(self.eval_xtable(0, iz, qt));
        }
        if x.val().is_nan() {
            return Err(IonError::InvalidInput {
                context: "Get_ion_for_X",
                detail: "X must not be NaN when num_Xs > 1 \
                         (ion_tables_eval.f90:260-292)"
                    .to_string(),
            });
        }
        let (ix_lo, ix_hi) = if x.val() <= ION_XS[1] {
            (0, 2)
        } else if x.val() >= ION_XS[num_xs - 2] {
            (num_xs - 3, num_xs - 1)
        } else {
            let mut bracket = (0, 3);
            for (ix, &x_grid) in
                ION_XS.iter().enumerate().take(num_xs - 1).skip(2)
            {
                if x.val() <= x_grid {
                    bracket = (ix - 2, ix + 1);
                    break;
                }
            }
            bracket
        };

        let dx = T::from_f64(ION_XS[1] - ION_XS[0]);
        if ix_hi - ix_lo == 2 {
            let r0 = self.eval_xtable(ix_lo, iz, qt);
            let r1 = self.eval_xtable(ix_lo + 1, iz, qt);
            let r2 = self.eval_xtable(ix_lo + 2, iz, qt);
            return Ok(quad_3pt(
                dx,
                x - T::from_f64(ION_XS[ix_lo]),
                &r0,
                &r1,
                &r2,
            ));
        }
        let r0 = self.eval_xtable(ix_lo, iz, qt);
        let r1 = self.eval_xtable(ix_lo + 1, iz, qt);
        let r2 = self.eval_xtable(ix_lo + 2, iz, qt);
        let r3 = self.eval_xtable(ix_lo + 3, iz, qt);
        let u = (x - T::from_f64(ION_XS[ix_lo + 1])) / dx;
        let zero = T::from_f64(0.0);
        let one = T::from_f64(1.0);
        let half = T::from_f64(0.5);
        let two = T::from_f64(2.0);
        let three_u = T::from_f64(3.0) * u;
        let u1 = u - one;
        let u2 = u * u;
        let c1 = -(((u * u1) * u1) * half);
        let c2 = ((three_u - T::from_f64(5.0)) * u2 + two) * half;
        let c3 = ((T::from_f64(4.0) - three_u) * u2 + u) * half;
        let c4 = (u2 * u1) * half;
        let mut out = [zero; NUM_ION_VALS];
        for k in 0..NUM_ION_VALS {
            out[k] = ((c2 * r1[k] + c1 * r0[k]) + c3 * r2[k]) + c4 * r3[k];
            if out[k].val().is_nan() {
                out[k] = for_x_4pt_nan_bits(
                    [c1, c2, c3, c4],
                    [r0[k], r1[k], r2[k], r3[k]],
                );
            }
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn qt_basis_from_cell<T: IonScalar>(
        &self,
        iq: usize,
        jt: usize,
        q0: f64,
        qc: T,
        q1: f64,
        t0: f64,
        tc: T,
        t1: f64,
    ) -> QtBasis<T> {
        // Match `z36th = 1d0/36d0` and left-to-right `z36th * hx2 * hy2`
        // multiplication order in `ionization/private/ion_tables_eval.f90:460,
        // 512-514` (differs by 1 ULP from `hx2 * hy2 * (sixth * sixth)`).
        const Z36TH: f64 = 1.0 / 36.0;
        let one = T::from_f64(1.0);
        let (hx, hy) = (q1 - q0, t1 - t0);
        let (hx2, hy2) = (hx * hx, hy * hy);
        let xp = (qc - T::from_f64(q0)) * T::from_f64(1.0 / hx);
        let xpi = one - xp;
        let yp = (tc - T::from_f64(t0)) * T::from_f64(1.0 / hy);
        let ypi = one - yp;
        let nt = self.num_log_ts;
        QtBasis {
            idx: [
                (iq * nt + jt) * 4,
                (iq * nt + jt + 1) * 4,
                ((iq + 1) * nt + jt) * 4,
                ((iq + 1) * nt + jt + 1) * 4,
            ],
            qx: [xp, xpi, xp * (xp * xp - one), xpi * (xpi * xpi - one)],
            ty: [yp, ypi, yp * (yp * yp - one), ypi * (ypi * ypi - one)],
            scales: [
                T::from_f64(ONE_SIXTH * hx2),
                T::from_f64(ONE_SIXTH * hy2),
                T::from_f64(Z36TH * hx2 * hy2),
            ],
        }
    }

    /// Precompute the $(\log Q, \log T)$ cell indices and cubic basis weights.
    #[must_use]
    pub fn prepare_qt_basis<T: IonScalar>(
        &self,
        log10_rho: T,
        log10_t: T,
    ) -> QtBasis<T> {
        let raw_q = log10_rho - T::from_f64(2.0) * log10_t + T::from_f64(12.0);
        let (iq, q0, q1, qc) =
            locate_axis(raw_q, self.log_q_min, self.del_log_q, self.num_log_qs);
        let (jt, t0, t1, tc) = locate_axis(
            log10_t,
            self.log_t_min,
            self.del_log_t,
            self.num_log_ts,
        );
        self.qt_basis_from_cell(iq, jt, q0, qc, q1, t0, tc, t1)
    }

    /// Directly evaluate Stage 1 bicubic splines for cell `(iq, jt)` with
    /// explicit cell bounds `(q0, q, q1, t0, t, t1)` (`Do_ion_Interpolations`).
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn do_ion_interpolations<T: IonScalar>(
        &self,
        iz: usize,
        ix: usize,
        iq: usize,
        jt: usize,
        q0: f64,
        q: T,
        q1: f64,
        t0: f64,
        t: T,
        t1: f64,
    ) -> [T; NUM_ION_VALS] {
        let qt = self.qt_basis_from_cell(iq, jt, q0, q, q1, t0, t, t1);
        self.eval_xtable(ix, iz, &qt)
    }

    /// Stage 1 bicubic spline evaluation in $(\log Q, \log T)$ at fixed `(ix,
    /// iz)` using precomputed [`QtBasis`] (`Get_ion_XTable_Results`).
    #[must_use]
    pub fn eval_xtable<T: IonScalar>(
        &self,
        ix: usize,
        iz: usize,
        qt: &QtBasis<T>,
    ) -> [T; NUM_ION_VALS] {
        let [idx00, idx01, idx10, idx11] = qt.idx;
        let [xp, xpi, cx, cxi] = qt.qx;
        let [yp, ypi, cy, cyi] = qt.ty;
        let [sixth_hx2, sixth_hy2, z36th] = qt.scales;
        let tbl_zx = &self.coeffs[iz][ix];
        let mut out = [T::from_f64(0.0); NUM_ION_VALS];

        for k in 0..NUM_ION_VALS {
            let fin = &tbl_zx[k];
            let f00 = |c: usize| T::from_f64(fin[idx00 + c]);
            let f01 = |c: usize| T::from_f64(fin[idx01 + c]);
            let f10 = |c: usize| T::from_f64(fin[idx10 + c]);
            let f11 = |c: usize| T::from_f64(fin[idx11 + c]);
            out[k] = xpi * (ypi * f00(0) + yp * f01(0))
                + xp * (ypi * f10(0) + yp * f11(0))
                + sixth_hx2
                    * (cxi * (ypi * f00(1) + yp * f01(1))
                        + cx * (ypi * f10(1) + yp * f11(1)))
                + sixth_hy2
                    * (xpi * (cyi * f00(2) + cy * f01(2))
                        + xp * (cyi * f10(2) + cy * f11(2)))
                + z36th
                    * (cxi * (cyi * f00(3) + cy * f01(3))
                        + cx * (cyi * f10(3) + cy * f11(3)));
            if out[k].val().is_nan() {
                let f = |idx: usize, c: usize| T::from_f64(fin[idx + c]);
                out[k] = xtable_channel_nan_bits(
                    qt,
                    [f(idx00, 0), f(idx01, 0), f(idx10, 0), f(idx11, 0)],
                    [f(idx00, 1), f(idx01, 1), f(idx10, 1), f(idx11, 1)],
                    [f(idx00, 2), f(idx01, 2), f(idx10, 2), f(idx11, 2)],
                    [f(idx00, 3), f(idx01, 3), f(idx10, 3), f(idx11, 3)],
                );
            }
        }
        out
    }

    /// Guard against non-finite grid axes before evaluation derives
    /// `(log Q, log T)` cell indices (`Locate_logQ`/`Locate_logT`
    /// `int(...)` in `ion_tables_eval.f90:387,420`; `#169`, `#1242`).
    ///
    /// # Errors
    /// Returns [`IonError::InvalidInput`] if grid origin bounds or steps are
    /// non-finite or non-positive.
    pub fn validate_eval_axes(
        &self,
        context: &'static str,
    ) -> Result<(), IonError> {
        if is_bad(self.log_q_min)
            || is_bad(self.del_log_q)
            || is_bad(self.log_t_min)
            || is_bad(self.del_log_t)
            || self.del_log_q <= 0.0
            || self.del_log_t <= 0.0
        {
            return Err(IonError::InvalidInput {
                context,
                detail: format!(
                    "ionization grid axes must be finite with positive steps \
                     (logQ_min={}, del_logQ={}, logT_min={}, del_logT={}, #1242)",
                    self.log_q_min,
                    self.del_log_q,
                    self.log_t_min,
                    self.del_log_t,
                ),
            });
        }
        Ok(())
    }

    /// Evaluate `eval_ionization` at $(Z, X, \rho, \log_{10}\rho, T,
    /// \log_{10} T)$, matching `Get_ion_Results` in `ion_tables_eval.f90`.
    ///
    /// # Errors
    /// Returns [`IonError::InvalidInput`] if inputs are non-finite or
    /// non-positive, or if table axes are non-finite at evaluation (`#1242`).
    pub fn eval(
        &self,
        z: f64,
        x: f64,
        rho: Option<f64>,
        log10_rho: Option<f64>,
        t: Option<f64>,
        log10_t: Option<f64>,
    ) -> Result<[f64; NUM_ION_VALS], IonError> {
        self.validate_eval_axes("eval_ionization")?;
        if is_bad(z) || is_bad(x) {
            return Err(IonError::InvalidInput {
                context: "eval_ionization",
                detail: "Z and X must be finite".to_string(),
            });
        }
        let (t_val, lt_val) = resolve_pair(t, log10_t, "T")?;
        if t_val <= 0.0 {
            return Err(IonError::InvalidInput {
                context: "eval_ionization",
                detail: "T must be positive".to_string(),
            });
        }
        let (rho_val, lrho_val) = resolve_pair(rho, log10_rho, "Rho")?;
        if rho_val <= 0.0 || is_bad(t_val) || is_bad(rho_val) {
            return Err(IonError::InvalidInput {
                context: "eval_ionization",
                detail: "Rho and T must be positive and finite".to_string(),
            });
        }
        self.eval_generic(z, x, lrho_val, lt_val)
    }

    /// Evaluate `eval_ionization` across `n_zones` stellar zones, parallelizing
    /// over `rayon` when `n_zones >= 64`.
    ///
    /// # Errors
    /// Returns [`IonError::InvalidInput`] if input slice lengths differ,
    /// axes are non-finite, or any zone triggers `Get_ion_for_X` `NaN` `X`
    /// rejection (`ion_tables_eval.f90:260-292`).
    pub fn eval_zones(
        &self,
        z: &[f64],
        x: &[f64],
        log10_rho: &[f64],
        log10_t: &[f64],
    ) -> Result<Vec<[f64; NUM_ION_VALS]>, IonError> {
        self.validate_eval_axes("IonTableGrid::eval_zones")?;
        let n = z.len();
        if x.len() != n || log10_rho.len() != n || log10_t.len() != n {
            return Err(IonError::InvalidInput {
                context: "IonTableGrid::eval_zones",
                detail: "z, x, log10_rho, and log10_t must have equal length"
                    .to_string(),
            });
        }
        let eval_k =
            |k: usize| self.eval_generic(z[k], x[k], log10_rho[k], log10_t[k]);
        if n >= PARALLEL_ZONE_THRESHOLD {
            (0..n).into_par_iter().map(eval_k).collect()
        } else {
            (0..n).map(eval_k).collect()
        }
    }
}

/// Evaluate `eval_ionization` using [`IonTableGrid::builtin_checked`].
///
/// # Errors
/// Returns [`IonError`] if table/cache loading fails or inputs are invalid.
pub fn eval_ionization(
    z: f64,
    x: f64,
    rho: Option<f64>,
    log10_rho: Option<f64>,
    t: Option<f64>,
    log10_t: Option<f64>,
) -> Result<[f64; NUM_ION_VALS], IonError> {
    IonTableGrid::builtin_checked()?.eval(z, x, rho, log10_rho, t, log10_t)
}

/// Recompute one `do_interp2` channel whose native result is `NaN` with the
/// x86 NaN rules (#1606): `res = c(1)*res_zx(:,1) + c(2)*res_zx(:,2) +
/// c(3)*res_zx(:,3)` with `c = (beta, alfa, 0)` and `res_zx(:,3) = 0`
/// (`ion_tables_eval.f90:204, 224-227`), compiled with the table value as
/// destination of each product and the second product as destination of the
/// first sum (`ion_tables_eval.o` `get_ion_zresults` 0x1318-0x132d).
#[cold]
#[inline(never)]
fn interp2_z_nan_bits<T: IonScalar>(alfa: T, beta: T, r1: T, r2: T) -> T {
    let zero = T::from_f64(0.0);
    r2.mul_strict(alfa) // :131c
        .add_strict(r1.mul_strict(beta)) // :1318, :1320
        .add_strict(zero.mul_strict(zero)) // :1329, :132d
}

/// Recompute one 4-point `Get_ion_for_X` channel whose native result is
/// `NaN` with the x86 NaN rules (#1606): `c(1)*r1 + c(2)*r2 + c(3)*r3 +
/// c(4)*r4` (`ion_tables_eval.f90:335-336`), compiled with the table value
/// as destination of each product and `r2*c(2)` as destination of the first
/// sum (`ion_tables_eval.o` `get_ion_for_x` 0xbac-0xbd4).
#[cold]
#[inline(never)]
fn for_x_4pt_nan_bits<T: IonScalar>(c: [T; 4], r: [T; 4]) -> T {
    r[1].mul_strict(c[1]) // :bb0
        .add_strict(r[0].mul_strict(c[0])) // :bac, :bb4
        .add_strict(r[2].mul_strict(c[2])) // :bc0, :bc4
        .add_strict(r[3].mul_strict(c[3])) // :bd0, :bd4
}

/// Recompute one `Do_ion_Interpolations` channel whose native result is
/// `NaN` with the x86 NaN rules (#1606). Only a `NaN` result can differ
/// between hosts, so the hot loop stays native.
///
/// Corners are `[(i, j), (i, jp1), (ip1, j), (ip1, jp1)]`; `f1..f4` are
/// `fin(1..4, k, ., .)`. The operand order (`dst` first) is the packed loop
/// of `ion_tables_eval.o` `do_ion_interpolations` (0x190-0x306).
#[cold]
#[inline(never)]
fn xtable_channel_nan_bits<T: IonScalar>(
    qt: &QtBasis<T>,
    f1: [T; 4],
    f2: [T; 4],
    f3: [T; 4],
    f4: [T; 4],
) -> T {
    let [xp, xpi, cx, cxi] = qt.qx;
    let [yp, ypi, cy, cyi] = qt.ty;
    let [sixth_hx2, sixth_hy2, z36th] = qt.scales;
    // `add(mul(f(.,jp1), w_hi), mul(f(.,j), w_lo))` per x corner.
    let pair = |f: [T; 4], w_hi: T, w_lo: T| {
        (
            f[1].mul_strict(w_hi).add_strict(f[0].mul_strict(w_lo)),
            f[3].mul_strict(w_hi).add_strict(f[2].mul_strict(w_lo)),
        )
    };
    let (s_i, s_ip) = pair(f1, yp, ypi); // :1cd-:232, :1ff-:21b
    let t1 = s_i.mul_strict(xpi).add_strict(s_ip.mul_strict(xp)); // :245, :22e, :24f
    let (u_i, u_ip) = pair(f2, yp, ypi); // :1b4-:1eb
    let t2 = u_ip
        .mul_strict(cx)
        .add_strict(u_i.mul_strict(cxi))
        .mul_strict(sixth_hx2); // :1e6, :1fa, :203, :216
    let (v_i, v_ip) = pair(f3, cy, cyi); // :24a-:28f
    let t3 = v_ip
        .mul_strict(xp)
        .add_strict(v_i.mul_strict(xpi))
        .mul_strict(sixth_hy2); // :28b, :2a4, :2a9, :2c1
    let (w_i, w_ip) = pair(f4, cy, cyi); // :2a0-:2f3
    let t4 = w_i
        .mul_strict(cxi)
        .add_strict(w_ip.mul_strict(cx))
        .mul_strict(z36th); // :2ee, :2f8, :2fd, :301
    t1.add_strict(t2).add_strict(t3).add_strict(t4) // :25f, :2c6, :306
}

/// Evaluate a 3-point uniform-grid quadratic Lagrange polynomial across 28
/// channels.
#[must_use]
pub fn quad_3pt<T: IonScalar>(
    dh: T,
    delta: T,
    r0: &[T; NUM_ION_VALS],
    r1: &[T; NUM_ION_VALS],
    r2: &[T; NUM_ION_VALS],
) -> [T; NUM_ION_VALS] {
    // No early return for a `NaN` `delta` (`ion_tables_eval.f90:198-204,
    // 311-315`): the routed coefficients carry `delta`'s quiet `NaN` and the
    // sum below picks the x86 winner, a `NaN` `r1` (second table) over
    // `c(2)` (#1606).
    let two = T::from_f64(2.0);
    let three = T::from_f64(3.0);
    let denom = two.mul_strict(dh).mul_strict(dh);
    let c1 = two
        .mul_strict(dh)
        .mul_strict(dh)
        .sub_strict(three.mul_strict(dh).mul_strict(delta))
        .add_strict(delta.mul_strict(delta))
        .div_strict(denom);
    let c2 = two
        .mul_strict(two.mul_strict(dh).sub_strict(delta))
        .mul_strict(delta)
        .div_strict(denom);
    let c3 = delta.mul_strict(delta.sub_strict(dh)).div_strict(denom);
    // `res = c(1)*r1 + c(2)*r2 + c(3)*r3`, compiled with the table value as
    // destination of each product and `r2*c(2)` as destination of the first
    // sum, in both `get_ion_for_x` (`ion_tables_eval.o:0xd18-0xd2d`) and
    // `get_ion_zresults` (`:0x1318-0x132d`) (#1606).
    let mut out = [T::from_f64(0.0); NUM_ION_VALS];
    for k in 0..NUM_ION_VALS {
        out[k] = r1[k]
            .mul_strict(c2)
            .add_strict(r0[k].mul_strict(c1))
            .add_strict(r2[k].mul_strict(c3));
    }
    out
}

#[cfg(test)]
mod nan_bit_tests {
    use super::{
        for_x_4pt_nan_bits, interp2_z_nan_bits, quad_3pt, NUM_ION_VALS,
    };

    const X86_DEFAULT_NAN: u64 = 0xFFF8_0000_0000_0000;
    const NAN_A: u64 = 0x7FF8_0000_0000_00A1;
    const NAN_B: u64 = 0xFFF8_0000_0000_00B2;

    /// `0 * Inf` in a weighted sum is a created `NaN` with the x86 default
    /// bits, and two table `NaN`s meeting keep the one in the destination
    /// operand of the compiled sum (#1606).
    #[test]
    fn x_and_z_blends_select_x86_nan_bits() {
        let inf = f64::INFINITY;
        let a = f64::from_bits(NAN_A);
        let b = f64::from_bits(NAN_B);
        let created =
            for_x_4pt_nan_bits([0.0, 1.0, 0.0, 0.0], [inf, 1.0, 0.0, 0.0]);
        assert_eq!(created.to_bits(), X86_DEFAULT_NAN);
        // `r2*c(2)` is the destination of the first sum.
        let met = for_x_4pt_nan_bits([0.5, 0.5, 0.0, 0.0], [a, b, 0.0, 0.0]);
        assert_eq!(met.to_bits(), NAN_B);
        assert_eq!(
            interp2_z_nan_bits(1.0, 0.0, inf, 1.0).to_bits(),
            X86_DEFAULT_NAN
        );
        assert_eq!(interp2_z_nan_bits(0.5, 0.5, a, b).to_bits(), NAN_B);

        let mut r0 = [1.0; NUM_ION_VALS];
        let mut r1 = [1.0; NUM_ION_VALS];
        let r2 = [1.0; NUM_ION_VALS];
        r0[0] = a;
        r1[0] = b;
        r0[1] = inf;
        // `delta = 2*dh` makes `c(1) = 0`: `Inf * 0` is created.
        let out = quad_3pt(0.2, 0.4, &r0, &r1, &r2);
        assert_eq!(out[0].to_bits(), NAN_B);
        assert_eq!(out[1].to_bits(), X86_DEFAULT_NAN);

        // A `NaN` `delta` (signalling payload) makes every coefficient its
        // quiet `NaN`; only a `NaN` in the second table wins over it.
        let delta = f64::from_bits(0x7FF4_0000_0000_00C3);
        let out = quad_3pt(0.2, delta, &r0, &r1, &r2);
        assert_eq!(out[0].to_bits(), NAN_B);
        assert_eq!(out[1].to_bits(), 0x7FFC_0000_0000_00C3);
        assert_eq!(out[2].to_bits(), 0x7FFC_0000_0000_00C3);
    }
}
