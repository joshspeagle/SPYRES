// SPDX-License-Identifier: GPL-3.0-or-later
//! The outer part of MESA's pulsation data with the atmosphere added
//! (`get_fgong_data`, `star/private/pulse_fgong.f90:44-210`, with
//! `add_atmosphere`): the `T(tau)` atmosphere built from the outer optical
//! depth `atm_build_tau_outer` down to the surface face
//! (`build_T_tau`, `star/private/atm_support.f90:1030-1110`;
//! `build_T_tau_uniform`, `atm/private/atm_t_tau_uniform.f90:244-563`;
//! `build_T_tau_varying`, `atm/private/atm_t_tau_varying.f90:490-822`),
//! then the model's faces from the second inward, with their values
//! interpolated to the faces as MESA's `pulse_utils` does
//! (`eval_face`, `eval_face_rho`, `star/private/pulse_utils.f90:126-170,
//! 301-336`).
//!
//! Only the columns a case reads are formed: radius, temperature,
//! pressure, density and opacity (FGONG variables 1, 3, 4, 5 and 8), and
//! `Teff` (global 14). The centre point (`add_center_point_to_pulse_data`),
//! double points (`add_double_points_to_pulse_data`) and the other FGONG
//! columns are not formed, and no file is written.
//!
//! Differences from MESA: the atmosphere's integration is this crate's
//! Dormand-Prince 5(4) with MESA's tolerances, first step and largest step,
//! but its own step-size control, so the layers sit at nearby, not equal,
//! optical depths; `dq` is the cell mass (the face interpolations use only
//! its ratios).

use spyres_next_engine::state::State;
use spyres_next_num::{Exact, MathPolicy, Real};

use crate::consts::{C_LIGHT, G, PI};
use crate::surface::{SurfaceError, TTau, TTauOpacity};
use crate::surface_solve::{varying_at, AtmMicro, OuterCell};

/// MESA's controls of the built atmosphere (`star/defaults/controls.defaults`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AtmBuild {
    /// `atm_build_tau_outer` (default `1e-3`): the optical depth the
    /// atmosphere starts from.
    pub tau_outer: f64,
    /// `atm_build_dlogtau` (default `0.01`): the largest step in
    /// `log10 tau`.
    pub dlogtau: f64,
    /// `atm_build_errtol` (default `1e-8`): the integration's relative and
    /// absolute tolerance.
    pub errtol: f64,
}

impl Default for AtmBuild {
    fn default() -> Self {
        Self {
            tau_outer: 1e-3,
            dlogtau: 0.01,
            errtol: 1e-8,
        }
    }
}

/// One point of the built atmosphere.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AtmLayer {
    /// Optical depth.
    pub tau: f64,
    /// Height above the surface face (cm): MESA's `atm_delta_r`, `0` at
    /// the surface face, integrated as `d r / d ln tau = -tau / (kap rho)`.
    pub delta_r: f64,
    /// `ln T`.
    pub ln_t: f64,
    /// `ln P`.
    pub ln_p: f64,
    /// `ln rho`.
    pub ln_rho: f64,
    /// Opacity (cm^2 g^-1).
    pub kap: f64,
}

/// One point of the pulsation data (CGS).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PulsePoint {
    /// Radius (cm), FGONG variable 1.
    pub r: f64,
    /// Temperature (K), variable 3.
    pub t: f64,
    /// Pressure (dyn cm^-2), variable 4.
    pub p: f64,
    /// Density (g cm^-3), variable 5.
    pub rho: f64,
    /// Opacity (cm^2 g^-1), variable 8.
    pub kap: f64,
}

/// The pulsation data of a model with its atmosphere, outermost point
/// first.
#[derive(Debug, Clone, PartialEq)]
pub struct PulseAtm {
    /// `Teff` (K), FGONG global 14: MESA's `s% Teff`, at the photosphere.
    pub teff: f64,
    /// The atmosphere's points above the surface face, then the model's
    /// faces from the second inward.
    pub points: Vec<PulsePoint>,
}

/// How a hook asks for the pulsation data of the accepted model
/// ([`crate::hooks::FinishView::pulse`]).
#[derive(Clone, Copy)]
pub struct PulseSource<'a>(
    pub &'a dyn Fn(&AtmBuild) -> Result<PulseAtm, String>,
);

impl core::fmt::Debug for PulseSource<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("PulseSource")
    }
}

impl PulseSource<'_> {
    /// The data with the atmosphere built under `build`.
    ///
    /// # Errors
    /// When the atmosphere cannot be built.
    pub fn get(&self, build: &AtmBuild) -> Result<PulseAtm, String> {
        (self.0)(build)
    }
}

/// The pulsation data of `state` with cell pressures `ln_p` and opacities
/// `kap`, under the `T_tau` boundary `s` with microphysics `micro`.
///
/// # Errors
/// When the atmosphere cannot be built (as [`build_t_tau`]), or the model
/// has fewer than four cells.
pub fn pulse_atm(
    micro: &AtmMicro,
    s: &TTau,
    state: &State,
    (ln_p, kap): (&[f64], &[f64]),
    build: &AtmBuild,
) -> Result<PulseAtm, String> {
    let nz = state.n_zones();
    if nz < 4 {
        return Err(format!("pulsation data needs at least 4 cells, not {nz}"));
    }
    let teff = crate::photosphere::teff::<Exact>(
        state,
        kap,
        (s.tau_factor, s.tau_base),
    );
    let ns = state.x.n_species();
    let xa: Vec<f64> = (0..ns).map(|i| state.x.get(i, 0)).collect();
    let cell = OuterCell {
        xa: &xa,
        ln_rho: state.ln_rho[0],
        ln_t: state.ln_t[0],
        kap_start: kap[0],
    };
    let r1 = Exact::exp(state.ln_r[0]);
    let m1 = crate::rotation::enclosed_masses(state)[0];
    let layers =
        build_t_tau(micro, s, (state.lum[0], r1, teff, m1), &cell, build)
            .map_err(|e| format!("building the atmosphere: {e:?}"))?;
    let mut points: Vec<PulsePoint> = layers
        .iter()
        .take(layers.len().saturating_sub(1))
        .map(|l| PulsePoint {
            r: r1 + l.delta_r,
            t: Exact::exp(l.ln_t),
            p: Exact::exp(l.ln_p),
            rho: Exact::exp(l.ln_rho),
            kap: l.kap,
        })
        .collect();
    points.extend(face_points(state, ln_p, kap));
    Ok(PulseAtm { teff, points })
}

/// The model's faces from the second inward (`store_point_data_env`,
/// `pulse_fgong.f90:376-470`, without `keep_surface_point` and double
/// points).
fn face_points(state: &State, ln_p: &[f64], kap: &[f64]) -> Vec<PulsePoint> {
    let nz = state.n_zones();
    let dq = &state.dm;
    let t: Vec<f64> = state.ln_t.iter().map(|v| Exact::exp(*v)).collect();
    let p: Vec<f64> = ln_p.iter().map(|v| Exact::exp(*v)).collect();
    let r: Vec<f64> = state.ln_r.iter().map(|v| Exact::exp(*v)).collect();
    let rmid = crate::rotation_hook::rmid::<Exact>(&r, state.inner.r);
    (1..nz)
        .map(|i| {
            // `eval_face_rho` at a face between two cells.
            let dm = 0.5 * (state.dm[i] + state.dm[i - 1]);
            let dlnr = (rmid[i - 1] - rmid[i]) / r[i];
            let rho = dm / (4.0 * PI * r[i] * r[i] * r[i] * dlnr);
            PulsePoint {
                r: r[i],
                t: eval_face(dq, &t, i),
                p: eval_face(dq, &p, i),
                rho,
                kap: eval_face(dq, kap, i),
            }
        })
        .collect()
}

/// MESA's `eval_face` (`pulse_utils.f90:126-170`) over one segment of all
/// cells, at face `i` (0-based, `1 <= i < nz`): linear next to the ends,
/// `interp_val_to_pt` (`star_utils.f90:779-811`) inside.
fn eval_face(dq: &[f64], v: &[f64], i: usize) -> f64 {
    let nz = v.len();
    if i == 1 {
        v[0] + dq[0] * (v[1] - v[0]) / (dq[1] + dq[0])
    } else if i == nz - 1 {
        v[i] - dq[i] * (v[i] - v[i - 1]) / (dq[i] + dq[i - 1])
    } else {
        // `interp_4_to_1` with MESA's spacings (`star_utils.f90:791-797`).
        let w_before = 0.5 * (dq[i - 2] + dq[i - 1]);
        let w_here = 0.5 * (dq[i - 1] + dq[i]);
        let w_after = 0.5 * (dq[i] + dq[i + 1]);
        let at_face = 0.5 * dq[i - 2] + dq[i - 1];
        let x = [
            0.0,
            w_before,
            w_before + w_here,
            w_before + w_here + w_after,
        ];
        let f = [v[i - 2], v[i - 1], v[i], v[i + 1]];
        pm_value(&x, &f, at_face)
    }
}

/// The piecewise-monotone cubic of MESA's `interp_pm` through `(x, f)`
/// (`mk_pmcub4`, `interp_1d/private/interp_1d_pm.f90:149-231`) at `at`.
fn pm_value(x: &[f64; 4], f: &[f64; 4], at: f64) -> f64 {
    let d = crate::conv_speed::pm_slopes(x, f);
    let mut j = 0;
    while j + 2 < x.len() && at >= x[j + 1] {
        j += 1;
    }
    let h = x[j + 1] - x[j];
    let s = (f[j + 1] - f[j]) / h;
    let c3 = (3.0 * s - 2.0 * d[j] - d[j + 1]) / h;
    let c4 = (d[j] + d[j + 1] - 2.0 * s) / (h * h);
    let dx = at - x[j];
    f[j] + dx * (d[j] + dx * (c3 + dx * c4))
}

/// The `T(tau)` atmosphere of `s` above the surface face at surface
/// luminosity `lum` (erg s^-1), radius `r` (cm), `Teff = teff` (K) and
/// mass `m` (g), from `build.tau_outer` to the surface face's
/// `tau_factor tau_base`, outermost layer first (`build_T_tau`,
/// `atm_support.f90:1030-1110`). Under `'fixed'` and `'iterated'` the
/// opacity is uniform, the outer cell's or the one `eval_T_tau_uniform`
/// converges to from it, and the pressure follows `P(tau)` analytically;
/// under `'varying'` each layer takes its own opacity and the pressure is
/// integrated in hydrostatic equilibrium from the surface value
/// `eval_T_tau_varying` gives.
///
/// # Errors
/// [`SurfaceError::NonPositive`] for a non-positive `lum`, `r` or `m`;
/// [`SurfaceError::Microphysics`] where the EOS or opacity fails;
/// [`SurfaceError::NotConverged`] when the opacity iteration or the
/// integration does not finish.
#[allow(clippy::too_many_lines)]
pub fn build_t_tau(
    micro: &AtmMicro,
    s: &TTau,
    (lum, r, teff, m): (f64, f64, f64, f64),
    cell: &OuterCell<'_>,
    build: &AtmBuild,
) -> Result<Vec<AtmLayer>, SurfaceError> {
    if !(lum > 0.0 && r > 0.0 && m > 0.0) {
        return Err(SurfaceError::NonPositive);
    }
    let tau_surf = s.tau_surf();
    if build.tau_outer > tau_surf {
        return Ok(Vec::new());
    }
    let g = G * m / (r * r);
    let reference = micro.reference(cell.ln_rho, cell.ln_t, cell.xa)?;
    let ln_t_of = |tau: f64| {
        s.relation
            .ln_t(tau, spyres_next_num::Plain::<Exact>::new(teff))
            .val()
    };
    let mut guess: Option<f64> = None;
    let mut point = |ln_p: f64, ln_t: f64| {
        let gu =
            guess.unwrap_or_else(|| AtmMicro::guess(ln_p, ln_t, reference));
        let pm = micro.at(ln_p, ln_t, cell.xa, gu)?;
        guess = Some(pm.ln_rho);
        Ok::<_, SurfaceError>(pm)
    };
    let (x0, x1) = (Exact::ln(tau_surf), Exact::ln(build.tau_outer));
    let hmax = build.dlogtau * core::f64::consts::LN_10;
    let mut layers = Vec::new();
    match s.opacity {
        TTauOpacity::Fixed | TTauOpacity::Iterated { .. } => {
            let kap = match s.opacity {
                TTauOpacity::Iterated { errtol, max_iters } => uniform_kap(
                    micro,
                    s,
                    (lum, r, teff, m),
                    cell,
                    (errtol, max_iters),
                )?,
                _ => cell.kap_start,
            };
            let pressure_ln = |tau: f64| {
                let p0 = tau * g / kap;
                let pextra = s.pextra_factor * (kap / tau) * (lum / m)
                    / (6.0 * PI * C_LIGHT * G);
                Exact::ln(p0 * (1.0 + pextra))
            };
            let mut f = |x: f64, y: &[f64; 1]| {
                let tau = Exact::exp(x);
                let (ln_t, ln_p) = (ln_t_of(tau), pressure_ln(tau));
                let pm = point(ln_p, ln_t)?;
                let layer = AtmLayer {
                    tau,
                    delta_r: y[0],
                    ln_t,
                    ln_p,
                    ln_rho: pm.ln_rho,
                    kap,
                };
                Ok(([-tau / (kap * Exact::exp(pm.ln_rho))], layer))
            };
            dopri5_path(
                &mut f,
                (x0, x1),
                [0.0],
                (0.5 * hmax, hmax),
                build.errtol,
                &mut layers,
            )?;
        }
        TTauOpacity::Varying { errtol, max_steps } => {
            let (_, ln_p_surf) = varying_at(
                micro,
                s.relation,
                tau_surf,
                (teff, g),
                (errtol, max_steps),
                cell.xa,
                reference,
            )?;
            let mut f = |x: f64, y: &[f64; 2]| {
                let tau = Exact::exp(x);
                let ln_t = ln_t_of(tau);
                let pm = point(y[1], ln_t)?;
                let layer = AtmLayer {
                    tau,
                    delta_r: y[0],
                    ln_t,
                    ln_p: y[1],
                    ln_rho: pm.ln_rho,
                    kap: pm.kap,
                };
                let rho = Exact::exp(pm.ln_rho);
                Ok((
                    [
                        -tau / (pm.kap * rho),
                        tau * g / (pm.kap * Exact::exp(y[1])),
                    ],
                    layer,
                ))
            };
            dopri5_path(
                &mut f,
                (x0, x1),
                [0.0, ln_p_surf],
                (0.5 * hmax, hmax),
                build.errtol,
                &mut layers,
            )?;
        }
    }
    layers.reverse();
    Ok(layers)
}

/// The opacity `eval_T_tau_uniform` converges to under `'iterated'`
/// without partials (`atm_t_tau_uniform.f90:120-176`): from the outer
/// cell's, each try evaluates the EOS and opacity at the atmosphere's
/// `P` and `T`, stops when the change is within `errtol`, and otherwise
/// moves half way. The opacity returned is the last one evaluated.
fn uniform_kap(
    micro: &AtmMicro,
    s: &TTau,
    (lum, r, teff, m): (f64, f64, f64, f64),
    cell: &OuterCell<'_>,
    (errtol, max_iters): (f64, u32),
) -> Result<f64, SurfaceError> {
    let tau = s.tau_surf();
    let g = G * m / (r * r);
    let eval = |kap: f64| {
        let p0 = tau * g / kap;
        let pextra = s.pextra_factor * (kap / tau) * (lum / m)
            / (6.0 * PI * C_LIGHT * G);
        let ln_t = s
            .relation
            .ln_t(tau, spyres_next_num::Plain::<Exact>::new(teff))
            .val();
        (Exact::ln(p0 * (1.0 + pextra)), ln_t)
    };
    let reference = micro.reference(cell.ln_rho, cell.ln_t, cell.xa)?;
    let mut kap = cell.kap_start;
    let (mut ln_p, mut ln_t) = eval(kap);
    let mut guess = AtmMicro::guess(ln_p, ln_t, reference);
    for _ in 0..max_iters {
        let pm = micro.at(ln_p, ln_t, cell.xa, guess)?;
        guess = pm.ln_rho;
        let kap_prev = kap;
        kap = pm.kap;
        if (kap_prev - kap).abs() / (errtol + errtol * kap) < 1.0 {
            return Ok(kap);
        }
        kap = kap_prev + 0.5 * (kap - kap_prev);
        (ln_p, ln_t) = eval(kap);
    }
    if max_iters == 0 {
        Ok(kap)
    } else {
        Err(SurfaceError::NotConverged)
    }
}

/// The Dormand-Prince 5(4) tableau: nodes.
const C: [f64; 7] = [0.0, 0.2, 0.3, 0.8, 8.0 / 9.0, 1.0, 1.0];
/// Stage weights.
const A: [[f64; 6]; 7] = [
    [0.0; 6],
    [0.2, 0.0, 0.0, 0.0, 0.0, 0.0],
    [3.0 / 40.0, 9.0 / 40.0, 0.0, 0.0, 0.0, 0.0],
    [44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0, 0.0, 0.0, 0.0],
    [
        19_372.0 / 6_561.0,
        -25_360.0 / 2_187.0,
        64_448.0 / 6_561.0,
        -212.0 / 729.0,
        0.0,
        0.0,
    ],
    [
        9_017.0 / 3_168.0,
        -355.0 / 33.0,
        46_732.0 / 5_247.0,
        49.0 / 176.0,
        -5_103.0 / 18_656.0,
        0.0,
    ],
    [
        35.0 / 384.0,
        0.0,
        500.0 / 1113.0,
        125.0 / 192.0,
        -2_187.0 / 6_784.0,
        11.0 / 84.0,
    ],
];
/// Fifth-order minus fourth-order weights: the error estimate.
const E: [f64; 7] = [
    71.0 / 57_600.0,
    0.0,
    -71.0 / 16_695.0,
    71.0 / 1920.0,
    -17_253.0 / 339_200.0,
    22.0 / 525.0,
    -1.0 / 40.0,
];

/// An embedded Dormand-Prince 5(4) integration of `y' = f(x, y)` from
/// `x0` to `x1` (either direction), first step `h0` and largest step
/// `hmax` (both magnitudes), relative and absolute tolerance `tol` under
/// the root-mean-square norm, pushing the layer `f` returns at the start
/// and at the end of each accepted step (MESA's `solout` with `iout = 1`).
fn dopri5_path<const N: usize, F>(
    f: &mut F,
    (x0, x1): (f64, f64),
    y0: [f64; N],
    (h0, hmax): (f64, f64),
    tol: f64,
    out: &mut Vec<AtmLayer>,
) -> Result<(), SurfaceError>
where
    F: FnMut(f64, &[f64; N]) -> Result<([f64; N], AtmLayer), SurfaceError>,
{
    const MAX_STEPS: u32 = 100_000;
    let dir = if x1 >= x0 { 1.0 } else { -1.0 };
    let span = (x1 - x0).abs();
    let (mut x, mut y) = (x0, y0);
    let mut h = h0.min(hmax).min(span);
    let mut k = [[0.0; N]; 7];
    let (d0, l0) = f(x, &y)?;
    k[0] = d0;
    out.push(l0);
    let mut steps = 0_u32;
    while dir * (x1 - x) > 0.0 {
        steps += 1;
        if steps > MAX_STEPS {
            return Err(SurfaceError::NotConverged);
        }
        let last = (x + dir * h - x1) * dir >= 0.0;
        if last {
            h = (x1 - x).abs();
        }
        let hs = dir * h;
        let mut layer = l0;
        for i in 1..7 {
            let mut yi = y;
            for (n, v) in yi.iter_mut().enumerate() {
                for j in 0..i {
                    *v += hs * A[i][j] * k[j][n];
                }
            }
            let (d, l) = f(x + C[i] * hs, &yi)?;
            k[i] = d;
            layer = l;
        }
        // The fifth-order solution is the last stage's argument (FSAL).
        let mut y5 = y;
        let mut err2 = 0.0;
        for n in 0..N {
            for j in 0..6 {
                y5[n] += hs * A[6][j] * k[j][n];
            }
            let mut e = 0.0;
            for j in 0..7 {
                e += hs * E[j] * k[j][n];
            }
            let sk = tol + tol * y[n].abs().max(y5[n].abs());
            err2 += (e / sk) * (e / sk);
        }
        #[allow(clippy::cast_precision_loss)]
        let err = Exact::sqrt(err2 / N as f64);
        if !err.is_finite() {
            return Err(SurfaceError::NonFinite);
        }
        if err <= 1.0 {
            x = if last { x1 } else { x + hs };
            y = y5;
            k[0] = k[6];
            out.push(layer);
        }
        let fac = if err == 0.0 {
            10.0
        } else {
            (0.9 * Exact::pow(err, -0.2)).clamp(0.2, 10.0)
        };
        h = (h * fac).min(hmax);
        if h < 1e-14 * x1.abs().max(1.0) {
            return Err(SurfaceError::NotConverged);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{eval_face, pm_value};

    #[test]
    fn the_face_interpolation_is_exact_for_a_straight_line_in_dq() {
        // Values linear in the cell-centre coordinate are reproduced at the
        // faces by every branch of `eval_face`.
        let dq = [1.0, 2.0, 1.5, 0.5, 1.0, 2.0];
        let mut centre = Vec::new();
        let mut acc = 0.0;
        for d in dq {
            centre.push(acc + 0.5 * d);
            acc += d;
        }
        let v: Vec<f64> = centre.iter().map(|c| 3.0 - 0.25 * c).collect();
        let mut face = 0.0;
        for i in 1..dq.len() {
            face += dq[i - 1];
            let want = 3.0 - 0.25 * face;
            assert!((eval_face(&dq, &v, i) - want).abs() < 1e-13, "face {i}");
        }
    }

    #[test]
    fn the_monotone_cubic_passes_through_its_nodes_and_stays_between_them() {
        let x = [0.0, 1.0, 2.5, 3.0];
        let f = [1.0, 2.0, 2.2, 5.0];
        for j in 0..3 {
            assert!((pm_value(&x, &f, x[j]) - f[j]).abs() < 1e-14);
        }
        let mid = pm_value(&x, &f, 1.7);
        assert!(mid > 2.0 && mid < 2.2);
    }
}
