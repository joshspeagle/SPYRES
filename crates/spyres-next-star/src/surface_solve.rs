// SPDX-License-Identifier: GPL-3.0-or-later
//! The `T_tau` atmosphere choices that need the microphysics (`#2225`):
//! `atm_T_tau_opacity = 'iterated'` and `'varying'`.
//!
//! Both evaluate the equation of state and the opacity at points of the
//! atmosphere, with the outer cell's composition, as MESA's `eos_proc` and
//! `kap_proc` do (`star/private/atm_support.f90:1176-1290`): the density
//! at the point's gas pressure `P - a T^4 / 3` (at least 1e-99) and
//! temperature, then the opacity there. The density is found by Newton's
//! method in `ln rho` to `1e-10` in `ln P_gas`
//! ([`crate::predictive_trial::solve_pgas_t`]) where MESA brackets and
//! refines to `1e-11` in `log rho` and `log P_gas`; both are converged far
//! below the opacity tolerance `atm_T_tau_errtol`.
//!
//! - `'iterated'` (`atm/private/atm_t_tau_uniform.f90`, `eval_T_tau_uniform`):
//!   the uniform-opacity atmosphere of [`crate::surface::t_tau_fixed`] at
//!   an opacity under-relaxed by half towards the opacity at its own
//!   surface point until two successive opacities agree to `errtol`, from
//!   the outer cell's opacity at the start of the step (MESA's
//!   `opacity_start(1)`, `atm_support.f90:303-308`: at the first solver
//!   iteration MESA takes `opacity(1)`, which is the same value there).
//!   The partials then carry the opacity's dependence on the final `P`
//!   and `T`, and the outer cell's opacity no longer enters.
//! - `'varying'` (`atm/private/atm_t_tau_varying.f90`): `d ln P / d ln tau
//!   = tau g / (kap P)` integrated inward from `tau_surf * 1e-5`, where
//!   `P = cgas 1e-10 T + a T^4 / 3`, to `tau_surf`, with `T(tau)` from the
//!   relation; if it fails, twice more from ten times the outer depth with
//!   ten times the tolerance. There is no extra radiation pressure term.
//!   The partials are central differences in `ln Teff` with step `1e-4`,
//!   as MESA's, and here also in `ln g` (see [`varying`]).
//!   MESA integrates with `dopri5`; here an embedded Dormand-Prince 5(4)
//!   pair with the usual step control does it to the same tolerances, so
//!   the result agrees to the tolerance, not to the bit.

use std::sync::Arc;

use spyres_next_eos::FastEos;
use spyres_next_micro::{finish_zone, OracleKap};
use spyres_next_num::{Exact, MathPolicy, Plain, Real};

use crate::consts::{AMU, A_RAD, BOLTZM, FOUR_PI, G, SIGMA_SB};
use crate::dual::Dual;
use crate::ledoux_term::I_LN_PGAS;
use crate::predictive_trial::solve_pgas_t;
use crate::surface::{
    t_tau_fixed_cgrav, AtmPoint, SurfaceError, TTau, TTauRelation,
};

/// The opacity and EOS answers at one atmosphere point.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PointMicro {
    pub(crate) ln_rho: f64,
    pub(crate) kap: f64,
    dlnkap_dlnrho: f64,
    dlnkap_dlnt: f64,
    chi_rho: f64,
    chi_t: f64,
}

/// The microphysics of the atmosphere: the star's EOS and opacity at the
/// outer cell's composition.
#[derive(Debug, Clone)]
pub struct AtmMicro {
    eos: Arc<FastEos>,
    kap: OracleKap,
}

impl AtmMicro {
    /// From the star's fast EOS and its opacity.
    #[must_use]
    pub const fn new(eos: Arc<FastEos>, kap: OracleKap) -> Self {
        Self { eos, kap }
    }

    /// The density, EOS and opacity at total pressure `exp(ln_p)` and
    /// temperature `exp(ln_t)` for mass fractions `xa`, from
    /// `ln rho = guess`.
    pub(crate) fn at(
        &self,
        ln_p: f64,
        ln_t: f64,
        xa: &[f64],
        guess: f64,
    ) -> Result<PointMicro, SurfaceError> {
        let t = Exact::exp(ln_t);
        let t2 = t * t;
        let prad = A_RAD * t2 * t2 / 3.0;
        let pgas = (Exact::exp(ln_p) - prad).max(1e-99);
        let (ln_rho, r, _) =
            solve_pgas_t(&self.eos, Exact::ln(pgas), ln_t, xa, guess, 0)
                .map_err(|_| SurfaceError::Microphysics)?;
        let (f, side) = finish_zone(&r, ln_rho, ln_t, xa);
        let k = self
            .kap
            .zone(xa, ln_rho, ln_t, side.lnfree_e, side.eta, 0)
            .map_err(|_| SurfaceError::Microphysics)?;
        // `kap_proc`: a non-positive or bad opacity fails.
        if !(k[0] > 0.0 && k[0].is_finite()) {
            return Err(SurfaceError::Microphysics);
        }
        Ok(PointMicro {
            ln_rho,
            kap: k[0],
            dlnkap_dlnrho: k[1],
            dlnkap_dlnt: k[2],
            chi_rho: f[6][0],
            chi_t: f[7][0],
        })
    }

    /// A first density guess at `ln_p`, `ln_t` from a reference point
    /// (`ln rho`, `ln P_gas`, `ln T`) of the same composition: an ideal gas
    /// at fixed mean molecular weight. Only the start of the iteration.
    pub(crate) fn guess(ln_p: f64, ln_t: f64, reference: [f64; 3]) -> f64 {
        let t = Exact::exp(ln_t);
        let t2 = t * t;
        let pgas = (Exact::exp(ln_p) - A_RAD * t2 * t2 / 3.0).max(1e-99);
        reference[0] + (Exact::ln(pgas) - reference[1]) - (ln_t - reference[2])
    }

    /// `ln rho` and `ln P_gas` of cell values `ln_rho`, `ln_t`, `xa`: the
    /// reference point of [`AtmMicro::guess`].
    pub(crate) fn reference(
        &self,
        ln_rho: f64,
        ln_t: f64,
        xa: &[f64],
    ) -> Result<[f64; 3], SurfaceError> {
        let r = self
            .eos
            .eval_zone(ln_rho, ln_t, xa, 0)
            .map_err(|_| SurfaceError::Microphysics)?;
        Ok([ln_rho, r.res[I_LN_PGAS], ln_t])
    }
}

/// The outer cell, as the atmosphere sees it.
#[derive(Debug, Clone, Copy)]
pub struct OuterCell<'a> {
    /// Mass fractions, in the network's species order.
    pub xa: &'a [f64],
    /// `ln rho`, `ln T` (the first density guess's reference).
    pub ln_rho: f64,
    /// `ln T`.
    pub ln_t: f64,
    /// Opacity at the start of the step (cm^2 g^-1), the `'iterated'`
    /// starting guess.
    pub kap_start: f64,
}

/// MESA's `Teff` at the surface face: the black-body temperature of
/// `max(1, L)` and `r` (`star_utils.f90:1149-1157`).
fn teff_of(lum: f64, r: f64) -> f64 {
    let l = lum.max(1.0);
    Exact::exp(0.25 * Exact::ln(l / (FOUR_PI * SIGMA_SB * r * r)))
}

/// `'iterated'`: the uniform-opacity atmosphere at the opacity of its own
/// surface point (`eval_T_tau_uniform` with `max_iters > 0`) at optical
/// depth `tau`, at surface luminosity `lum`, `ln r = ln_r`, mass `m` and
/// the surface face's gravitational constant `cgrav` ([`crate::cgrav`]),
/// with `Teff` at the photosphere `r phot` (`phot = 1`: the surface face;
/// below `tau_factor` 1 inside the model, [`crate::photosphere`]).
///
/// # Errors
///
/// As [`t_tau_fixed`]; [`SurfaceError::Microphysics`] when the EOS or the
/// opacity fails; [`SurfaceError::NotConverged`] after `max_iters`
/// iterations without convergence.
#[allow(clippy::similar_names)]
#[allow(clippy::too_many_arguments)]
pub fn iterated(
    micro: &AtmMicro,
    s: &TTau,
    tau: f64,
    (errtol, max_iters): (f64, u32),
    lum: f64,
    (ln_r, phot): (f64, f64),
    (m, cgrav): (f64, f64),
    cell: &OuterCell<'_>,
) -> Result<AtmPoint, SurfaceError> {
    type D = Dual<Exact, 3>;
    // Partials in L, ln R and ln kap, as `eval_data` returns them.
    let eval = |kap: f64| {
        t_tau_fixed_cgrav(
            s,
            tau,
            D::var(lum, 0),
            D::var(ln_r, 1).exp(),
            (m, cgrav),
            D::var(Exact::ln(kap), 2).exp(),
            phot,
        )
    };
    let mut kap = cell.kap_start;
    let mut pt = eval(kap)?;
    let reference = micro.reference(cell.ln_rho, cell.ln_t, cell.xa)?;
    let mut guess = AtmMicro::guess(pt.ln_p.v, pt.ln_t.v, reference);
    let mut last = None;
    let mut converged = max_iters == 0;
    for _ in 0..max_iters {
        let pm = micro.at(pt.ln_p.v, pt.ln_t.v, cell.xa, guess)?;
        guess = pm.ln_rho;
        last = Some(pm);
        let kap_prev = kap;
        kap = pm.kap;
        let err = (kap_prev - kap).abs() / (errtol + errtol * kap);
        if err < 1.0 {
            converged = true;
            break;
        }
        // Under-correct.
        kap = kap_prev + 0.5 * (kap - kap_prev);
        pt = eval(kap)?;
    }
    if !converged {
        return Err(SurfaceError::NotConverged);
    }
    let (t, p) = (pt.ln_t, pt.ln_p);
    let (mut ln_t, mut ln_p) = ([t.v, t.d[0], t.d[1]], [p.v, p.d[0], p.d[1]]);
    if let Some(pm) = last {
        // The fix-up for the opacity's dependence on the final P and T.
        let dk_dp = pm.dlnkap_dlnrho / pm.chi_rho;
        let dk_dt = pm.dlnkap_dlnt - pm.dlnkap_dlnrho * pm.chi_t / pm.chi_rho;
        let (pk, tk) = (p.d[2], t.d[2]);
        let den = 1.0 - dk_dp * pk - dk_dt * tk;
        for i in 0..2 {
            let (pi, ti) = (p.d[i], t.d[i]);
            ln_p[i + 1] = (pi + dk_dt * (pk * ti - pi * tk)) / den;
            ln_t[i + 1] = (ti + dk_dp * (tk * pi - ti * pk)) / den;
        }
    }
    finite(AtmPoint {
        lum,
        ln_r,
        ln_t,
        ln_p,
    })
}

fn finite(a: AtmPoint) -> Result<AtmPoint, SurfaceError> {
    if a.ln_t.iter().chain(&a.ln_p).all(|v| v.is_finite()) {
        Ok(a)
    } else {
        Err(SurfaceError::NonFinite)
    }
}

/// `'varying'` at one surface state, before the partials are put
/// together: `ln T`, `ln P`, their central differences in `ln Teff`, and
/// the central difference of `ln P` in `ln g`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VaryingParts {
    /// `ln T_surf`.
    pub ln_t: f64,
    /// `ln P_surf`.
    pub ln_p: f64,
    /// `d ln T / d ln Teff`.
    pub dlnt_dlnteff: f64,
    /// `d ln P / d ln Teff`.
    pub dlnp_dlnteff: f64,
    /// `d ln P / d ln g` (`ln T` does not depend on `g`).
    pub dlnp_dlng: f64,
}

/// `'varying'`: hydrostatic equilibrium through the atmosphere with the
/// opacity of each point (`eval_T_tau_varying`), at surface luminosity
/// `lum`, `ln r = ln_r` and mass `m`, to optical depth `tau`, with `Teff`
/// at the photosphere `r phot` (as [`iterated`]).
///
/// The partials in `ln R` include the dependence through the gravity
/// `g = G M / R^2` (`d ln P / d ln R = -d ln P / d ln Teff / 2 - 2 d ln P
/// / d ln g`), which MESA's leave out (`atm_t_tau_varying.f90:173-185`
/// keep only the `Teff` term): the boundary's Jacobian is then the
/// derivative of its residual. The converged solution is the same; only
/// the Newton iteration differs (`#2225`).
///
/// # Errors
///
/// As [`varying_parts`].
#[allow(clippy::too_many_arguments)]
pub fn varying(
    micro: &AtmMicro,
    s: &TTau,
    tau: f64,
    limits: (f64, u32),
    lum: f64,
    (ln_r, phot): (f64, f64),
    m: f64,
    cell: &OuterCell<'_>,
) -> Result<AtmPoint, SurfaceError> {
    let v = varying_parts(micro, s, tau, limits, lum, (ln_r, phot), m, cell)?;
    // d ln Teff / dL = 1 / (4 L), d ln Teff / d ln R = -1/2,
    // d ln g / d ln R = -2.
    let (dte_dl, dte_dlnr, dg_dlnr) = (0.25 / lum, -0.5, -2.0);
    finite(AtmPoint {
        lum,
        ln_r,
        ln_t: [v.ln_t, v.dlnt_dlnteff * dte_dl, v.dlnt_dlnteff * dte_dlnr],
        ln_p: [
            v.ln_p,
            v.dlnp_dlnteff * dte_dl,
            v.dlnp_dlnteff * dte_dlnr + v.dlnp_dlng * dg_dlnr,
        ],
    })
}

/// The integrations of [`varying`]: at `Teff`, at `ln Teff` plus and minus
/// `1e-4` (MESA's `DLNTEFF`), and at `ln g` plus and minus `1e-4`.
///
/// # Errors
///
/// [`SurfaceError::NonPositive`] when `lum`, `r` or `m` is not positive;
/// [`SurfaceError::Microphysics`] or [`SurfaceError::NotConverged`] when
/// every try of an integration fails.
#[allow(clippy::too_many_arguments)]
pub fn varying_parts(
    micro: &AtmMicro,
    s: &TTau,
    tau: f64,
    (errtol, max_steps): (f64, u32),
    lum: f64,
    (ln_r, phot): (f64, f64),
    m: f64,
    cell: &OuterCell<'_>,
) -> Result<VaryingParts, SurfaceError> {
    const DLNTEFF: f64 = 1e-4;
    const DLNG: f64 = 1e-4;
    let r = Exact::exp(ln_r);
    if !(lum > 0.0 && r > 0.0 && m > 0.0) {
        return Err(SurfaceError::NonPositive);
    }
    let ln_g = Exact::ln(G * m / (r * r));
    let reference = micro.reference(cell.ln_rho, cell.ln_t, cell.xa)?;
    // `phot == 1`: exactly the surface face's (bit for bit).
    #[allow(clippy::float_cmp)]
    let r_phot = if phot == 1.0 { r } else { r * phot };
    let ln_teff = Exact::ln(teff_of(lum, r_phot));
    let run = |lnte: f64, lng: f64| {
        integrate_tries(
            micro,
            s.relation,
            tau,
            Exact::exp(lnte),
            Exact::exp(lng),
            (errtol, max_steps),
            cell.xa,
            reference,
        )
    };
    // Each run gives (ln T, ln P).
    let centre = run(ln_teff, ln_g)?;
    let teff_up = run(ln_teff + DLNTEFF, ln_g)?;
    let teff_down = run(ln_teff - DLNTEFF, ln_g)?;
    let g_up = run(ln_teff, ln_g + DLNG)?;
    let g_down = run(ln_teff, ln_g - DLNG)?;
    let span = (ln_teff + DLNTEFF) - (ln_teff - DLNTEFF);
    let span_g = (ln_g + DLNG) - (ln_g - DLNG);
    Ok(VaryingParts {
        ln_t: centre.0,
        ln_p: centre.1,
        dlnt_dlnteff: (teff_up.0 - teff_down.0) / span,
        dlnp_dlnteff: (teff_up.1 - teff_down.1) / span,
        dlnp_dlng: (g_up.1 - g_down.1) / span_g,
    })
}

/// `(ln T, ln P)` of the `'varying'` atmosphere at optical depth
/// `tau_surf` for `Teff = teff` and surface gravity `g` (cm s^-2), as
/// [`varying`] forms it at its centre, for mass fractions `xa` and the
/// density guess's reference point `reference` ([`AtmMicro::reference`]).
pub(crate) fn varying_at(
    micro: &AtmMicro,
    rel: TTauRelation,
    tau_surf: f64,
    (teff, g): (f64, f64),
    limits: (f64, u32),
    xa: &[f64],
    reference: [f64; 3],
) -> Result<(f64, f64), SurfaceError> {
    integrate_tries(micro, rel, tau_surf, teff, g, limits, xa, reference)
}

/// `eval_data`: up to three tries, each from ten times the outer depth of
/// the last; the second and third with ten times the original tolerance
/// (`atm_t_tau_varying.f90:237-238`).
#[allow(clippy::too_many_arguments)]
fn integrate_tries(
    micro: &AtmMicro,
    rel: TTauRelation,
    tau_surf: f64,
    teff: f64,
    g: f64,
    (errtol, max_steps): (f64, u32),
    xa: &[f64],
    reference: [f64; 3],
) -> Result<(f64, f64), SurfaceError> {
    const TAU_OUTER_FACTOR: f64 = 1e-5;
    const MAX_TRIES: usize = 3;
    const TRY_SCALE: f64 = 10.0;
    let mut tau_outer = tau_surf * TAU_OUTER_FACTOR;
    let mut tol = errtol;
    let mut last = Err(SurfaceError::NotConverged);
    for _ in 0..MAX_TRIES {
        last = integrate(
            micro, rel, tau_outer, tau_surf, teff, g, tol, max_steps, xa,
            reference,
        );
        if last.is_ok() {
            break;
        }
        tau_outer *= TRY_SCALE;
        tol = errtol * TRY_SCALE;
    }
    last
}

/// One try of `eval_data_try`: `ln P` from `tau_outer` to `tau_surf` and
/// `ln T` at `tau_surf`.
#[allow(clippy::too_many_arguments)]
fn integrate(
    micro: &AtmMicro,
    rel: TTauRelation,
    tau_outer: f64,
    tau_surf: f64,
    teff: f64,
    g: f64,
    tol: f64,
    max_steps: u32,
    xa: &[f64],
    reference: [f64; 3],
) -> Result<(f64, f64), SurfaceError> {
    const RHO_OUTER: f64 = 1e-10;
    const DLNTAU_SURF: f64 = 1e-3;
    let cgas = BOLTZM / AMU;
    let ln_t_of =
        |tau: f64| -> f64 { rel.ln_t(tau, Plain::<Exact>::new(teff)).val() };
    let t_outer = Exact::exp(ln_t_of(tau_outer));
    let t2 = t_outer * t_outer;
    let p_outer = cgas * RHO_OUTER * t_outer + A_RAD * t2 * t2 / 3.0;
    let mut guess = None;
    // d ln P / d ln tau = tau g / (kap P).
    let mut rhs = |x: f64, ln_p: f64| -> Result<f64, SurfaceError> {
        let tau = Exact::exp(x);
        let ln_t = ln_t_of(tau);
        let gu =
            guess.unwrap_or_else(|| AtmMicro::guess(ln_p, ln_t, reference));
        let pm = micro.at(ln_p, ln_t, xa, gu)?;
        guess = Some(pm.ln_rho);
        Ok(tau * g / (pm.kap * Exact::exp(ln_p)))
    };
    let (x0, x1) = (Exact::ln(tau_outer), Exact::ln(tau_surf));
    let ln_p = dopri5(
        &mut rhs,
        x0,
        Exact::ln(p_outer),
        x1,
        DLNTAU_SURF,
        tol,
        max_steps,
    )?;
    Ok((ln_t_of(tau_surf), ln_p))
}

/// An embedded Dormand-Prince 5(4) integration of the scalar `y' = f(x,
/// y)` from `x0` to `x1 > x0`, first step `h0`, relative and absolute
/// tolerance `tol`, at most `max_steps` steps (`0`: no limit).
fn dopri5<F>(
    f: &mut F,
    x0: f64,
    y0: f64,
    x1: f64,
    h0: f64,
    tol: f64,
    max_steps: u32,
) -> Result<f64, SurfaceError>
where
    F: FnMut(f64, f64) -> Result<f64, SurfaceError>,
{
    const C: [f64; 7] = [0.0, 0.2, 0.3, 0.8, 8.0 / 9.0, 1.0, 1.0];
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
    // Fifth-order weights minus fourth-order weights: the error estimate.
    const E: [f64; 7] = [
        71.0 / 57_600.0,
        0.0,
        -71.0 / 16_695.0,
        71.0 / 1920.0,
        -17_253.0 / 339_200.0,
        22.0 / 525.0,
        -1.0 / 40.0,
    ];
    let (mut x, mut y, mut h) = (x0, y0, h0.min(x1 - x0));
    let mut k = [0.0; 7];
    k[0] = f(x, y)?;
    let mut steps = 0_u32;
    while x < x1 {
        if max_steps > 0 && steps >= max_steps {
            return Err(SurfaceError::NotConverged);
        }
        steps += 1;
        let last = x + h >= x1;
        if last {
            h = x1 - x;
        }
        for i in 1..7 {
            let mut yi = y;
            for j in 0..i {
                yi += h * A[i][j] * k[j];
            }
            k[i] = f(x + C[i] * h, yi)?;
        }
        // The fifth-order solution is the last stage's argument (FSAL).
        let mut y5 = y;
        for j in 0..6 {
            y5 += h * A[6][j] * k[j];
        }
        let mut e = 0.0;
        for j in 0..7 {
            e += h * E[j] * k[j];
        }
        let sk = tol + tol * y.abs().max(y5.abs());
        let err = (e / sk).abs();
        if !err.is_finite() {
            return Err(SurfaceError::NonFinite);
        }
        if err <= 1.0 {
            x = if last { x1 } else { x + h };
            y = y5;
            k[0] = k[6];
        }
        let fac = if err == 0.0 {
            10.0
        } else {
            (0.9 * Exact::pow(err, -0.2)).clamp(0.2, 10.0)
        };
        h *= fac;
        if h < 1e-14 * x1.abs().max(1.0) {
            return Err(SurfaceError::NotConverged);
        }
    }
    Ok(y)
}

#[cfg(test)]
mod tests {
    use super::{dopri5, SurfaceError};
    use spyres_next_num::{Exact, MathPolicy};

    #[test]
    fn the_integrator_solves_exponential_growth_to_its_tolerance() {
        // y' = y from 0 to 2, y(0) = 1: y(2) = e^2.
        let mut f = |_x: f64, y: f64| -> Result<f64, SurfaceError> { Ok(y) };
        let y = dopri5(&mut f, 0.0, 1.0, 2.0, 1e-3, 1e-10, 0).unwrap();
        let want = Exact::exp(2.0);
        assert!((y / want - 1.0).abs() < 1e-8, "{y} {want}");
    }

    #[test]
    fn the_integrator_stops_at_its_step_limit() {
        let mut f = |_x: f64, y: f64| -> Result<f64, SurfaceError> { Ok(y) };
        assert_eq!(
            dopri5(&mut f, 0.0, 1.0, 20.0, 1e-3, 1e-12, 3),
            Err(SurfaceError::NotConverged)
        );
    }
}
