// SPDX-License-Identifier: GPL-3.0-or-later
//! 3D/4D Spectral Energy Distribution (SED) interpolation kernels
//! (`colors/private/hermite_interp.f90`, `linear_interp.f90`,
//! `knn_interp.f90`).
//!
//! Implements the three 3D stellar atmosphere SED interpolators supported by
//! upstream MESA `colors`:
//! 1. **Cubic Hermite tensor interpolation (`eval_sed_hermite_generic`)**:
//!    Evaluates the 8-vertex tensor product of the 1D cubic Hermite value
//!    ($h_{00}, h_{01}$) and tangent ($h_{10}, h_{11}$) polynomials using
//!    centered/one-sided finite-difference slopes along $(T_{\mathrm{eff}},
//!    \log g, [\mathrm{M/H}])$. Generic over [`RealScalar`] (`f64` and
//!    `DualOrder1<N>`) for exact forward-mode automatic differentiation.
//! 2. **Log-fallback trilinear interpolation (`eval_sed_trilinear`)**:
//!    Floors the 8 cell corners at $10^{-10}$, blends in $\ln F_\lambda$ space
//!    whenever the linear blend exceeds $10^{-10}$, and falls back to the
//!    nearest grid node if any non-finite value occurs.
//! 3. **4-nearest-neighbor inverse-distance interpolation (`eval_sed_knn`)**:
//!    Normalizes $(T_{\mathrm{eff}}, \log g, [\mathrm{M/H}])$ to $[0, 1]^3$,
//!    locates the 4 globally closest grid nodes, and blends their SEDs with
//!    inverse-distance weights $w_k \propto 1 / \max(d_k, 10^{-10})$.

use spyres_math::{f_add_mesa, f_mul_mesa, f_sub_mesa};

use crate::sed_cube::SedCube;
use crate::types::{ColorsError, RealScalar, SedInterpMethod};
use crate::utils::{
    find_containing_cell, find_interval_ge2, find_nearest_point, is_dummy_axis,
    mesa_max, mesa_min, nan_skipping_min_max, MESA_X86_RUNTIME_NAN,
};

fn grid_cell_index(
    idx: isize,
    len: usize,
    context: &'static str,
) -> Result<usize, ColorsError> {
    let u = usize::try_from(idx).map_err(|_| ColorsError::InvalidData {
        context,
        detail: format!("negative interval index {idx} for axis length {len}"),
    })?;
    if u + 1 >= len {
        return Err(ColorsError::InvalidArrayLength {
            context,
            got: len,
            expected: u + 2,
        });
    }
    Ok(u)
}

/// Cubic Hermite value basis $h_{00}(t) = 2t^3 - 3t^2 + 1$ at the left knot
/// ($h_{00}(0) = 1$, $h_{00}(1) = 0$, $h_{00}'(0) = h_{00}'(1) = 0$).
#[inline]
#[must_use]
pub fn h00<T: RealScalar>(t: T) -> T {
    // The four bases are inlined in `hermite_interp.o`
    // (`hermite_interp_vector` 0x352-0x3f3, `hermite_tensor_interp3d`
    // 0x261f-0x2673): `t2 = t*t`, `t3 = t*t2`, `2*x` as `x + x`, and `3*t2`
    // as `t2*3`, destination first (#1606).
    let (t2, t3) = hermite_powers(t);
    t3.add_strict(t3)
        .sub_strict(t2.mul_strict(T::from_f64(3.0)))
        .add_strict(T::one())
}

/// `(t*t, t*(t*t))` in the reference object's operand order (#1606).
#[inline]
fn hermite_powers<T: RealScalar>(t: T) -> (T, T) {
    let t2 = t.mul_strict(t);
    (t2, t.mul_strict(t2))
}

/// Cubic Hermite tangent basis $h_{10}(t) = t^3 - 2t^2 + t$ at the left knot
/// ($h_{10}(0) = h_{10}(1) = 0$, $h_{10}'(0) = 1$, $h_{10}'(1) = 0$).
#[inline]
#[must_use]
pub fn h10<T: RealScalar>(t: T) -> T {
    // `hermite_interp.o:0x3db-0x3f3` (#1606).
    let (t2, t3) = hermite_powers(t);
    t3.sub_strict(t2.add_strict(t2)).add_strict(t)
}

/// Cubic Hermite value basis $h_{01}(t) = -2t^3 + 3t^2$ at the right knot
/// ($h_{01}(0) = 0$, $h_{01}(1) = 1$, $h_{01}'(0) = h_{01}'(1) = 0$).
#[inline]
#[must_use]
pub fn h01<T: RealScalar>(t: T) -> T {
    // `-2*t3 + 3*t2` compiled as `3*t2 - 2*t3` (`hermite_interp.o:0x3cb`,
    // #1606).
    let (t2, t3) = hermite_powers(t);
    t2.mul_strict(T::from_f64(3.0))
        .sub_strict(t3.add_strict(t3))
}

/// Cubic Hermite tangent basis $h_{11}(t) = t^3 - t^2$ at the right knot
/// ($h_{11}(0) = h_{11}(1) = 0$, $h_{11}'(0) = 0$, $h_{11}'(1) = 1$).
#[inline]
#[must_use]
pub fn h11<T: RealScalar>(t: T) -> T {
    // `hermite_interp.o:0x3eb` (#1606).
    let (t2, t3) = hermite_powers(t);
    t3.sub_strict(t2)
}

/// Inserts candidate `(dist2, idx)` into the sorted top-4 nearest-neighbor
/// buffers `(best_d2, best_idx)` in ascending order of squared distance.
#[inline]
fn insert_top4(
    best_d2: &mut [f64; 4],
    best_idx: &mut [(usize, usize, usize); 4],
    dist2: f64,
    idx: (usize, usize, usize),
) {
    for k in 0..4 {
        if dist2 < best_d2[k] {
            for s in ((k + 1)..4).rev() {
                best_d2[s] = best_d2[s - 1];
                best_idx[s] = best_idx[s - 1];
            }
            best_d2[k] = dist2;
            best_idx[k] = idx;
            break;
        }
    }
}

impl SedCube {
    /// Dispatches 3D SED interpolation across [`SedInterpMethod`] (`Hermite`,
    /// `Linear`, or `Knn`) and applies geometric dilution $(R / d)^2$.
    ///
    /// # Arguments
    /// * `teff` - Effective temperature $T_{\mathrm{eff}}$ in $\mathrm{K}$.
    /// * `log_g` - Surface gravity $\log_{10}(g / \mathrm{cm\,s^{-2}})$.
    /// * `metallicity` - Metallicity $[\mathrm{M/H}]$ in dex.
    /// * `r` - Stellar photospheric radius $R$ in $\mathrm{cm}$.
    /// * `d` - Observer distance $d$ in $\mathrm{cm}$.
    /// * `method` - Interpolation algorithm selector.
    ///
    /// # Errors
    /// Returns [`ColorsError`] if `method` is [`SedInterpMethod::Linear`] on an
    /// axis with fewer than 2 points (`linear_interp.f90:211-219`).
    pub fn eval_sed(
        &self,
        teff: f64,
        log_g: f64,
        metallicity: f64,
        r: f64,
        d: f64,
        method: SedInterpMethod,
    ) -> Result<Vec<f64>, ColorsError> {
        match method {
            SedInterpMethod::Hermite => Ok(self.eval_sed_hermite_generic(
                teff,
                log_g,
                metallicity,
                r,
                d,
            )),
            SedInterpMethod::Linear => {
                self.eval_sed_trilinear(teff, log_g, metallicity, r, d)
            }
            SedInterpMethod::Knn => {
                Ok(self.eval_sed_knn(teff, log_g, metallicity, r, d))
            }
        }
    }

    /// Evaluates the diluted observed SED $F_\lambda(\lambda) =
    /// F_{\mathrm{surf}}(\lambda)\,(R / d)^2$ using 3D cubic Hermite tensor
    /// interpolation over $(T_{\mathrm{eff}}, \log g, [\mathrm{M/H}])$
    /// (`hermite_interp.f90:construct_sed_hermite`).
    ///
    /// Generic over [`RealScalar`] (`f64` and `DualOrder1<N>`), propagating
    /// exact analytical derivatives through both the cubic Hermite basis
    /// weights and the geometric dilution factor $(R / d)^2$.
    ///
    /// # Arguments
    /// * `teff` - Effective temperature $T_{\mathrm{eff}}$ in $\mathrm{K}$.
    /// * `log_g` - Surface gravity $\log_{10}(g / \mathrm{cm\,s^{-2}})$.
    /// * `metallicity` - Metallicity $[\mathrm{M/H}]$ in dex.
    /// * `r` - Stellar photospheric radius $R$ in $\mathrm{cm}$.
    /// * `d` - Observer distance $d$ in $\mathrm{cm}$.
    #[must_use]
    pub fn eval_sed_hermite_generic<T: RealScalar>(
        &self,
        teff: T,
        log_g: T,
        metallicity: T,
        r: T,
        d: T,
    ) -> Vec<T> {
        let mut result = vec![T::zero(); self.wavelengths.len()];
        self.eval_sed_hermite_into(teff, log_g, metallicity, r, d, &mut result);
        result
    }

    /// Evaluates the diluted 3D cubic Hermite SED directly into `result`
    /// without heap allocation (`hermite_interp.f90:hermite_interp_vector`).
    pub fn eval_sed_hermite_into<T: RealScalar>(
        &self,
        teff: T,
        log_g: T,
        metallicity: T,
        r: T,
        d: T,
        result: &mut [T],
    ) {
        let nlam = self.wavelengths.len();
        result[..nlam].fill(T::zero());
        let (nx, ny, nz) = (
            self.teff_grid.len(),
            self.logg_grid.len(),
            self.meta_grid.len(),
        );
        // Match `colors/private/hermite_interp.f90:203-213`: whenever any
        // axis has fewer than 2 points (`nx < 2 || ny < 2 || nz < 2`), `i >= n`
        // triggers nearest-point lookup across all wavelengths.
        if nx < 2 || ny < 2 || nz < 2 {
            let (ni, nj, nk) = find_nearest_point(
                teff.val(),
                log_g.val(),
                metallicity.val(),
                &self.teff_grid,
                &self.logg_grid,
                &self.meta_grid,
            );
            let sed = self.sed_at(ni, nj, nk);
            // `dilute_flux` (`colors_utils.o:0x833b-0x836b`, #1606).
            let ratio = r.div_strict(d);
            let scale = ratio.mul_strict(ratio);
            for (dst, &src) in result[..nlam].iter_mut().zip(sed.iter()) {
                let prod = T::from_f64(src).mul_strict(scale);
                *dst = if !src.is_nan()
                    && !scale.val().is_nan()
                    && prod.val().is_nan()
                {
                    T::from_f64(MESA_X86_RUNTIME_NAN)
                } else {
                    prod
                };
            }
            return;
        }
        let (ix, hx, hxd, dx) = Self::axis_hermite_basis(&self.teff_grid, teff);
        let (iy, hy, hyd, dy) =
            Self::axis_hermite_basis(&self.logg_grid, log_g);
        let (iz, hz, hzd, dz) =
            Self::axis_hermite_basis(&self.meta_grid, metallicity);
        // MESA `hermite_interp_vector` (`hermite_interp.f90:231-240`) always
        // traverses the 2x2x2 cell whenever `nx, ny, nz >= 2`, including dummy
        // 2-point axes (`[0.0, 0.0]`), rather than collapsing to `k = 0..1`.
        let (dx_t, dy_t, dz_t) =
            (T::from_f64(dx), T::from_f64(dy), T::from_f64(dz));

        for kz in 0..2 {
            let (wz, wzd, k) = (hz[kz], hzd[kz], iz + kz);
            let (km, kp, span_z) = Self::diff_stencil(k, nz, &self.meta_grid);
            for ky in 0..2 {
                let (wy, wyd, j) = (hy[ky], hyd[ky], iy + ky);
                let (jm, jp, span_y) =
                    Self::diff_stencil(j, ny, &self.logg_grid);
                for kx in 0..2 {
                    let (wx, wxd, i) = (hx[kx], hxd[kx], ix + kx);
                    let (im, ip, span_x) =
                        Self::diff_stencil(i, nx, &self.teff_grid);

                    // `hermite_interp.o:0x823-0x8dd`, destination first:
                    // `wx*wy` is compiled as `wy*wx` (#1606).
                    let w_val = wy.mul_strict(wx).mul_strict(wz);
                    let w_dx =
                        wxd.mul_strict(wy).mul_strict(wz).mul_strict(dx_t);
                    let w_dy =
                        wx.mul_strict(wyd).mul_strict(wz).mul_strict(dy_t);
                    let w_dz =
                        wy.mul_strict(wx).mul_strict(wzd).mul_strict(dz_t);

                    let f_ijk = self.sed_at(i, j, k);
                    let (f_xm, f_xp) =
                        (self.sed_at(im, j, k), self.sed_at(ip, j, k));
                    let (f_ym, f_yp) =
                        (self.sed_at(i, jm, k), self.sed_at(i, jp, k));
                    let (f_zm, f_zp) =
                        (self.sed_at(i, j, km), self.sed_at(i, j, kp));

                    for lam in 0..nlam {
                        let df_dx =
                            hermite_fd_slope(f_xm[lam], f_xp[lam], span_x);
                        let df_dy =
                            hermite_fd_slope(f_ym[lam], f_yp[lam], span_y);
                        let df_dz =
                            hermite_fd_slope(f_zm[lam], f_zp[lam], span_z);
                        // x86 operand order (`hermite_interp.o:0x975-0x99e`,
                        // destination first): `val * w`, then
                        // `(val * w) + result`, each slope times its weight,
                        // and the running sum plus each slope term (#1606).
                        let term_x = mul_nan_x86(T::from_f64(df_dx), w_dx);
                        let term_y = mul_nan_x86(T::from_f64(df_dy), w_dy);
                        let term_z = mul_nan_x86(T::from_f64(df_dz), w_dz);
                        result[lam] =
                            mul_nan_x86(T::from_f64(f_ijk[lam]), w_val)
                                .add_strict(result[lam])
                                .add_strict(term_x)
                                .add_strict(term_y)
                                .add_strict(term_z);
                    }
                }
            }
        }

        // `dilute_flux` (`colors_utils.o:0x833b-0x836b`, #1606).
        let ratio = r.div_strict(d);
        let scale = ratio.mul_strict(ratio);
        for v in &mut result[..nlam] {
            let next = v.mul_strict(scale);
            *v = if !v.val().is_nan()
                && !scale.val().is_nan()
                && next.val().is_nan()
            {
                // `#1148`: `0 * Inf` dilution generates `-qNaN`.
                T::from_f64(MESA_X86_RUNTIME_NAN)
            } else {
                next
            };
        }
    }

    /// Computes `(idx0, [h00, h01], [h10, h11], dx)` along `grid`.
    #[inline]
    fn axis_hermite_basis<T: RealScalar>(
        grid: &[f64],
        val: T,
    ) -> (usize, [T; 2], [T; 2], f64) {
        if grid.len() < 2 || is_dummy_axis(grid) {
            return (0, [T::one(), T::zero()], [T::zero(), T::zero()], 0.0);
        }
        let (idx, t) = find_interval_ge2(grid, val);
        let dx = f_sub_mesa(grid[idx + 1], grid[idx]);
        (idx, [h00(t), h01(t)], [h10(t), h11(t)], dx)
    }

    /// Returns `(i_minus, i_plus, grid[i_plus] - grid[i_minus])` for
    /// 1D finite-difference slope evaluation at grid node `i`
    /// (`hermite_interp.f90:compute_derivatives_at_point_4d`).
    #[inline]
    fn diff_stencil(i: usize, n: usize, grid: &[f64]) -> (usize, usize, f64) {
        let (im, ip) = if n <= 1 {
            return (0, 0, 0.0);
        } else if i > 0 && i + 1 < n {
            (i - 1, i + 1)
        } else if i == 0 {
            (0, 1)
        } else {
            (i - 1, i)
        };
        (im, ip, f_sub_mesa(grid[ip], grid[im]))
    }

    /// Evaluates the diluted observed SED using log-fallback 3D trilinear
    /// interpolation (`linear_interp.f90:trilinear_interp_vector`).
    ///
    /// Clamps all 8 cell corner fluxes to `1.0e-10`, evaluates the trilinear
    /// blend in $\ln F_\lambda$ space when positive, and falls back to the
    /// nearest grid node if any non-finite value occurs.
    ///
    /// # Errors
    /// Returns [`ColorsError::InvalidArrayLength`] if any coordinate axis has
    /// fewer than 2 grid points, where upstream Fortran reads `f_values_4d(i+1)`
    /// out of bounds (`colors/private/linear_interp.f90:211-219`, `#1288`).
    pub fn eval_sed_trilinear(
        &self,
        teff: f64,
        log_g: f64,
        metallicity: f64,
        r: f64,
        d: f64,
    ) -> Result<Vec<f64>, ColorsError> {
        const TINY: f64 = 1.0e-10;
        let (nt, ng, nm) = (
            self.teff_grid.len(),
            self.logg_grid.len(),
            self.meta_grid.len(),
        );
        if nt < 2 || ng < 2 || nm < 2 {
            return Err(ColorsError::InvalidArrayLength {
                context: "SedCube::eval_sed_trilinear (colors/private/linear_interp.f90:211-219; #1288)",
                got: nt.min(ng).min(nm),
                expected: 2,
            });
        }
        let nlam = self.wavelengths.len();
        let ((ix, tx_raw), (iy, ty_raw), (iz, tz_raw)) = find_containing_cell(
            teff,
            log_g,
            metallicity,
            &self.teff_grid,
            &self.logg_grid,
            &self.meta_grid,
        )?;
        // Hardware x86-64 SSE2 `minsd`/`maxsd` semantics (`linear_interp.o:0x3ec`,
        // `#1148`): `max(0.0, min(1.0, t))` evaluates `NaN -> 1.0`.
        let tx = mesa_max(0.0, mesa_min(1.0, tx_raw));
        let ty = mesa_max(0.0, mesa_min(1.0, ty_raw));
        let tz = mesa_max(0.0, mesa_min(1.0, tz_raw));

        let ix = grid_cell_index(ix, nt, "SedCube::eval_sed_trilinear (teff)")?;
        let iy = grid_cell_index(iy, ng, "SedCube::eval_sed_trilinear (logg)")?;
        let iz = grid_cell_index(iz, nm, "SedCube::eval_sed_trilinear (meta)")?;
        let (ix1, iy1, iz1) = (ix + 1, iy + 1, iz + 1);
        let rows = [
            self.sed_at(ix, iy, iz),
            self.sed_at(ix, iy, iz1),
            self.sed_at(ix, iy1, iz),
            self.sed_at(ix, iy1, iz1),
            self.sed_at(ix1, iy, iz),
            self.sed_at(ix1, iy, iz1),
            self.sed_at(ix1, iy1, iz),
            self.sed_at(ix1, iy1, iz1),
        ];

        let scale = (r / d) * (r / d);
        let mut interp = vec![0.0_f64; nlam];
        for lam in 0..nlam {
            // `linear_interp.o:0x4c9` (`#1148`): `max(TINY, corner)`
            // returns `TINY` (`1e-10`) on `NaN` corners.
            let corners = rows.map(|row| mesa_max(TINY, row[lam]));
            let mut val = trilinear_cell_blend(corners, tx, ty, tz, TINY);
            if val.is_nan() || val <= 0.0 {
                let (nx, ny, nz) = find_nearest_point(
                    teff,
                    log_g,
                    metallicity,
                    &self.teff_grid,
                    &self.logg_grid,
                    &self.meta_grid,
                );
                val = mesa_max(TINY, self.sed_at(nx, ny, nz)[lam]);
            }
            interp[lam] = val * scale;
        }
        Ok(interp)
    }

    /// Evaluates the diluted observed SED using 4-nearest-neighbor
    /// inverse-distance-weighted interpolation (`knn_interp.f90:63,91-104,183-276`).
    ///
    /// Normalizes $(T_{\mathrm{eff}}, \log g, [\mathrm{M/H}])$ to $[0, 1]^3$
    /// via direct division, locates the 4 globally closest grid nodes, blends
    /// their surface SEDs with weights $w_k \propto 1 / d_k$ (replacing only
    /// exact $d_k = 0$ with $10^{-10}$), and applies $(R / d)^2$ dilution.
    ///
    /// # Arguments
    /// * `teff` - Effective temperature $T_{\mathrm{eff}}$ in $\mathrm{K}$.
    /// * `log_g` - Surface gravity $\log_{10}(g / \mathrm{cm\,s^{-2}})$.
    /// * `metallicity` - Metallicity $[\mathrm{M/H}]$ in dex.
    /// * `r` - Stellar photospheric radius $R$ in $\mathrm{cm}$.
    /// * `d` - Observer distance $d$ in $\mathrm{cm}$.
    #[must_use]
    pub fn eval_sed_knn(
        &self,
        teff: f64,
        log_g: f64,
        metallicity: f64,
        r: f64,
        d: f64,
    ) -> Vec<f64> {
        let norm_axis = |grid: &[f64]| -> (bool, f64, f64) {
            if is_dummy_axis(grid) {
                return (false, 0.0, 0.0);
            }
            let (min_v, max_v) = nan_skipping_min_max(grid);
            (true, min_v, max_v - min_v)
        };
        let norm_coord = |active: bool, min_v: f64, span: f64, v: f64| -> f64 {
            if active && span > 0.0 {
                (v - min_v) / span
            } else {
                0.0
            }
        };
        let (use_t, t_min, t_span) = norm_axis(&self.teff_grid);
        let (use_g, g_min, g_span) = norm_axis(&self.logg_grid);
        let (use_m, m_min, m_span) = norm_axis(&self.meta_grid);
        let nt_v = norm_coord(use_t, t_min, t_span, teff);
        let ng_v = norm_coord(use_g, g_min, g_span, log_g);
        let nm_v = norm_coord(use_m, m_min, m_span, metallicity);

        let dg_sq: Vec<f64> = self
            .logg_grid
            .iter()
            .map(|&gv| {
                if use_g {
                    let sg = norm_coord(true, g_min, g_span, gv);
                    spyres_math::pow2(sg - ng_v)
                } else {
                    0.0
                }
            })
            .collect();
        let dm_sq: Vec<f64> = self
            .meta_grid
            .iter()
            .map(|&mv| {
                if use_m {
                    let sm = norm_coord(true, m_min, m_span, mv);
                    spyres_math::pow2(sm - nm_v)
                } else {
                    0.0
                }
            })
            .collect();

        let mut best_d2 = [f64::MAX; 4];
        let mut best_idx = [(0usize, 0usize, 0usize); 4];
        for (it, &tv) in self.teff_grid.iter().enumerate() {
            let dt = if use_t {
                let st = norm_coord(true, t_min, t_span, tv);
                spyres_math::pow2(st - nt_v)
            } else {
                0.0
            };
            for (ig, &dg) in dg_sq.iter().enumerate() {
                let dt_dg = dt + dg;
                for (im, &dm) in dm_sq.iter().enumerate() {
                    let idx = (it, ig, im);
                    insert_top4(&mut best_d2, &mut best_idx, dt_dg + dm, idx);
                }
            }
        }

        let inv_w = best_d2.map(|d2| {
            let dist = spyres_math::f_sqrt_mesa(d2);
            let d_safe = if dist == 0.0 { 1.0e-10 } else { dist };
            spyres_math::f_div_mesa(1.0, d_safe)
        });
        let w_sum: f64 = inv_w.iter().sum();
        let weights = inv_w.map(|w| spyres_math::f_div_mesa(w, w_sum));
        let nlam = self.wavelengths.len();
        let mut interp = vec![0.0_f64; nlam];
        for (&(it, ig, im), &wk) in best_idx.iter().zip(weights.iter()) {
            let sed = self.sed_at(it, ig, im);
            for (dst, &src) in interp.iter_mut().zip(sed.iter()) {
                *dst = spyres_math::f_add_mesa(
                    *dst,
                    spyres_math::f_mul_mesa(wk, src),
                );
            }
        }
        let ratio = spyres_math::f_div_mesa(r, d);
        let scale = spyres_math::f_mul_mesa(ratio, ratio);
        for v in &mut interp {
            *v = spyres_math::f_mul_mesa(*v, scale);
        }
        interp
    }
}

#[inline]
fn hermite_fd_slope(fm: f64, fp: f64, span: f64) -> f64 {
    let slope = spyres_math::f_div_mesa(spyres_math::f_sub_mesa(fp, fm), span);
    if !fm.is_nan() && !fp.is_nan() && slope.is_nan() {
        // `#1148`: degenerate `0.0 / 0.0` yields x86 SSE2 `-qNaN`.
        MESA_X86_RUNTIME_NAN
    } else {
        slope
    }
}

/// `dst * src` with `dst` as the x86 destination operand.
#[inline]
fn mul_nan_x86<T: RealScalar>(dst: T, src: T) -> T {
    let prod = dst.mul_strict(src);
    if !dst.val().is_nan() && !src.val().is_nan() && prod.val().is_nan() {
        // `#1148`: `0.0 * +-Inf` yields x86 SSE2 `-qNaN`.
        T::from_f64(MESA_X86_RUNTIME_NAN)
    } else {
        prod
    }
}

#[inline]
fn trilinear_cell_blend(
    corners: [f64; 8],
    tx: f64,
    ty: f64,
    tz: f64,
    tiny: f64,
) -> f64 {
    let blend = |v: [f64; 8]| {
        let c00 = v[0] * (1.0 - tx) + v[4] * tx;
        let c01 = v[1] * (1.0 - tx) + v[5] * tx;
        let c10 = v[2] * (1.0 - tx) + v[6] * tx;
        let c11 = v[3] * (1.0 - tx) + v[7] * tx;
        let c0 = c00 * (1.0 - ty) + c10 * ty;
        let c1 = c01 * (1.0 - ty) + c11 * ty;
        c0 * (1.0 - tz) + c1 * tz
    };
    let mut val = blend(corners);
    if val > tiny {
        // `colors/private/linear_interp.f90:237-240,249` omits `use math_lib`.
        let log_v = blend(corners.map(spyres_math::libm_log));
        if !log_v.is_nan() {
            val = spyres_math::libm_exp(log_v);
        }
    }
    val
}

/// Scalar 3D cubic Hermite tensor interpolation over row-major `(ix, iy, iz)`
/// table `f_values` (`(ix * ny + iy) * nz + iz`) matching
/// `colors/private/hermite_interp.f90:306-414`.
///
/// # Errors
/// Returns [`ColorsError::InvalidArrayLength`] if `f_values.len() != nx * ny *
/// nz` or any axis is empty (`#169`, `#1288`).
pub fn hermite_tensor_interp3d(
    x_val: f64,
    y_val: f64,
    z_val: f64,
    x_grid: &[f64],
    y_grid: &[f64],
    z_grid: &[f64],
    f_values: &[f64],
) -> Result<f64, ColorsError> {
    let (nx, ny, nz) = (x_grid.len(), y_grid.len(), z_grid.len());
    let expected = nx.saturating_mul(ny).saturating_mul(nz);
    if nx == 0 || ny == 0 || nz == 0 || f_values.len() != expected {
        return Err(ColorsError::InvalidArrayLength {
            context: "hermite_tensor_interp3d",
            got: f_values.len(),
            expected: expected.max(1),
        });
    }
    let idx3 = |i: usize, j: usize, k: usize| (i * ny + j) * nz + k;
    if nx < 2 || ny < 2 || nz < 2 {
        let (ni, nj, nk) =
            find_nearest_point(x_val, y_val, z_val, x_grid, y_grid, z_grid);
        return Ok(f_values[idx3(ni, nj, nk)]);
    }
    let ((ix, tx), (iy, ty), (iz, tz)) =
        find_containing_cell(x_val, y_val, z_val, x_grid, y_grid, z_grid)?;
    let ix = grid_cell_index(ix, nx, "hermite_tensor_interp3d (x)")?;
    let iy = grid_cell_index(iy, ny, "hermite_tensor_interp3d (y)")?;
    let iz = grid_cell_index(iz, nz, "hermite_tensor_interp3d (z)")?;
    let dx = f_sub_mesa(x_grid[ix + 1], x_grid[ix]);
    let dy = f_sub_mesa(y_grid[iy + 1], y_grid[iy]);
    let dz = f_sub_mesa(z_grid[iz + 1], z_grid[iz]);
    let hx = [h00(tx), h01(tx)];
    let hxd = [h10(tx), h11(tx)];
    let hy = [h00(ty), h01(ty)];
    let hyd = [h10(ty), h11(ty)];
    let hz = [h00(tz), h01(tz)];
    let hzd = [h10(tz), h11(tz)];

    let mut f_sum = 0.0_f64;
    for kz in 0..2 {
        let k = iz + kz;
        let (km, kp, span_z) = SedCube::diff_stencil(k, nz, z_grid);
        for ky in 0..2 {
            let j = iy + ky;
            let (jm, jp, span_y) = SedCube::diff_stencil(j, ny, y_grid);
            for kx in 0..2 {
                let i = ix + kx;
                let (im, ip, span_x) = SedCube::diff_stencil(i, nx, x_grid);
                let val = f_values[idx3(i, j, k)];
                let df_dx = hermite_fd_slope(
                    f_values[idx3(im, j, k)],
                    f_values[idx3(ip, j, k)],
                    span_x,
                );
                let df_dy = hermite_fd_slope(
                    f_values[idx3(i, jm, k)],
                    f_values[idx3(i, jp, k)],
                    span_y,
                );
                let df_dz = hermite_fd_slope(
                    f_values[idx3(i, j, km)],
                    f_values[idx3(i, j, kp)],
                    span_z,
                );
                // x86 operand order (`hermite_interp.o:0x2765-0x27fd`,
                // destination first): weights multiply left to right and
                // then by the value or slope; the first and last sums keep
                // `f_sum` as destination, the middle two the new term (#1606).
                let w_v = f_mul_mesa(f_mul_mesa(hx[kx], hy[ky]), hz[kz]);
                let w_x = f_mul_mesa(
                    f_mul_mesa(f_mul_mesa(hxd[kx], hy[ky]), hz[kz]),
                    dx,
                );
                let w_y = f_mul_mesa(
                    f_mul_mesa(f_mul_mesa(hx[kx], hyd[ky]), hz[kz]),
                    dy,
                );
                let w_z = f_mul_mesa(
                    f_mul_mesa(f_mul_mesa(hx[kx], hy[ky]), hzd[kz]),
                    dz,
                );
                f_sum = f_add_mesa(f_sum, f_mul_mesa(w_v, val));
                f_sum = f_add_mesa(mul_nan_x86(w_x, df_dx), f_sum);
                f_sum = f_add_mesa(mul_nan_x86(w_y, df_dy), f_sum);
                f_sum = f_add_mesa(f_sum, mul_nan_x86(w_z, df_dz));
            }
        }
    }
    Ok(f_sum)
}

/// Scalar 3D log-fallback trilinear interpolation matching
/// `colors/private/linear_interp.f90:267-340`.
///
/// Expects row-major `(ix * ny + iy) * nz + iz` storage in `f_values`.
///
/// # Errors
/// Returns [`ColorsError::InvalidArrayLength`] if `f_values.len() != nx * ny *
/// nz` or any axis has fewer than 2 points (`#169`, `#1288`).
pub fn trilinear_interp(
    x_val: f64,
    y_val: f64,
    z_val: f64,
    x_grid: &[f64],
    y_grid: &[f64],
    z_grid: &[f64],
    f_values: &[f64],
) -> Result<f64, ColorsError> {
    const TINY: f64 = 1.0e-10;
    let (nx, ny, nz) = (x_grid.len(), y_grid.len(), z_grid.len());
    let expected = nx.saturating_mul(ny).saturating_mul(nz);
    if nx < 2 || ny < 2 || nz < 2 || f_values.len() != expected {
        return Err(ColorsError::InvalidArrayLength {
            context: "trilinear_interp",
            got: f_values.len(),
            expected: expected.max(8),
        });
    }
    let idx3 = |i: usize, j: usize, k: usize| (i * ny + j) * nz + k;
    let ((ix, tx_raw), (iy, ty_raw), (iz, tz_raw)) =
        find_containing_cell(x_val, y_val, z_val, x_grid, y_grid, z_grid)?;
    let ix = grid_cell_index(ix, nx, "trilinear_interp (x)")?;
    let iy = grid_cell_index(iy, ny, "trilinear_interp (y)")?;
    let iz = grid_cell_index(iz, nz, "trilinear_interp (z)")?;
    let tx = mesa_max(0.0, mesa_min(1.0, tx_raw));
    let ty = mesa_max(0.0, mesa_min(1.0, ty_raw));
    let tz = mesa_max(0.0, mesa_min(1.0, tz_raw));
    let corners = [
        mesa_max(TINY, f_values[idx3(ix, iy, iz)]),
        mesa_max(TINY, f_values[idx3(ix, iy, iz + 1)]),
        mesa_max(TINY, f_values[idx3(ix, iy + 1, iz)]),
        mesa_max(TINY, f_values[idx3(ix, iy + 1, iz + 1)]),
        mesa_max(TINY, f_values[idx3(ix + 1, iy, iz)]),
        mesa_max(TINY, f_values[idx3(ix + 1, iy, iz + 1)]),
        mesa_max(TINY, f_values[idx3(ix + 1, iy + 1, iz)]),
        mesa_max(TINY, f_values[idx3(ix + 1, iy + 1, iz + 1)]),
    ];
    let mut val = trilinear_cell_blend(corners, tx, ty, tz, TINY);
    if val.is_nan() || val <= 0.0 {
        let (ni, nj, nk) =
            find_nearest_point(x_val, y_val, z_val, x_grid, y_grid, z_grid);
        val = mesa_max(TINY, f_values[idx3(ni, nj, nk)]);
    }
    Ok(val)
}

#[cfg(test)]
mod nan_bit_tests {
    use super::{h00, h01, h10, h11};

    /// `t = +Inf` makes `2*t3 - 3*t2` (and its mirror in `h01`) an
    /// `Inf - Inf`, a created `NaN` with the x86 default bits on every host;
    /// `h10` and `h11` subtract `Inf - Inf` as well (#1606).
    #[test]
    fn hermite_bases_at_infinite_t_give_x86_default_nan() {
        let inf = f64::INFINITY;
        for v in [h00(inf), h01(inf), h10(inf), h11(inf)] {
            assert_eq!(v.to_bits(), 0xFFF8_0000_0000_0000);
        }
    }
}
