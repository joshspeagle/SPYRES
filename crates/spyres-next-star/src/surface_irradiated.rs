// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA's irradiated grey atmosphere (`atm_option = 'irradiated_grey'`,
//! Guillot 2010), with `atm_irradiated_opacity = 'fixed'`
//! (`star/private/atm_support.f90:736-888`,
//! `atm/private/atm_irradiated.f90`).
//!
//! The base of the atmosphere sits at the fixed pressure `P_surf`, so
//! `ln P_surf = ln(atm_irradiated_P_surf)` with no partials
//! (`atm_support.f90:830-835`), and its optical depth is
//! `tau = P_surf kap / g`. The temperature there is
//!
//! `T^4 = 3/4 [T_int^4 (tau + 2/3) + T_eq^4 (f_1 + f_2 + 2/3)]`,
//!
//! with `T_int` the black-body temperature of the surface `L` and `r`,
//! `x = (kap_v / kap) tau` (or `kap_v_div_kap_th tau` when that ratio is
//! set), `f_1 = 2 (1 + (x/2 - 1) e^-x) tau / (3x)` and
//! `f_2 = 2x (1 - tau^2/2) E_2(x) / (3 tau)` (`eval_data`,
//! `atm_irradiated.f90`). Under `'fixed'` the opacity is the outer cell's
//! at the start of the step: MESA takes `opacity_start(1)` once the
//! solver has iterated and `opacity(1)` at its first iterate, which is
//! the same state (`atm_support.f90:771-775`); it is a constant of the
//! step here, so the rows carry no opacity partial.
//!
//! MESA then sets `tau_factor = tau / tau_base` (`atm_support.f90:839`),
//! which moves the photosphere only when it falls below 1
//! (`star_utils.f90:1155-1157`); [`tau_factor`] gives it for the record.

use spyres_next_num::Real;

use crate::consts::{FOUR_PI, G, SIGMA_SB};
use crate::surface::{SurfaceError, TTau};

/// The irradiated grey atmosphere's settings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Irradiated {
    /// The surface face's mixing and `tau_base = 2/3`
    /// (`get_atm_tau_base`, `atm_support.f90:201-203`): an Eddington,
    /// `'fixed'` `T_tau` record with `Pextra_factor = 0` (MESA adds no
    /// `Pextra` outside the `fixed_*` options, `hydro_vars.f90:988-990`)
    /// and `tau_factor` 1, which this atmosphere does not read.
    pub base: TTau,
    /// `atm_irradiated_T_eq` (K).
    pub t_eq: f64,
    /// `atm_irradiated_P_surf` (dyn cm^-2).
    pub p_surf: f64,
    /// `atm_irradiated_kap_v` (cm^2 g^-1).
    pub kap_v: f64,
    /// `atm_irradiated_kap_v_div_kap_th`: used for `kap_v / kap` when
    /// positive.
    pub kap_v_div_kap_th: f64,
    /// The boundary takes the outer cell's opacity at the current iterate,
    /// with its partials; `true` by default. Departure from MESA
    /// (#2382): MESA takes the opacity at the start of the step on every
    /// iteration after the first (`opacity_start(1)`,
    /// `atm_support.f90:768-772`), which lags the boundary by a step;
    /// `false` keeps MESA's choice.
    pub kap_at_iterate: bool,
}

impl Irradiated {
    /// One line for the run record.
    #[must_use]
    pub fn describe(&self) -> String {
        format!(
            "irradiated_grey fixed T_eq {} P_surf {} kap_v {} kap_v_div_kap_th {}{}",
            self.t_eq,
            self.p_surf,
            self.kap_v,
            self.kap_v_div_kap_th,
            if self.base.surface_no_mixing {
                " surface_no_mixing"
            } else {
                ""
            }
        ) + if self.kap_at_iterate {
            " (opacity at the iterate, #2382)"
        } else {
            " (opacity at the start of the step, MESA)"
        }
    }
}

/// `E_2(x)` and `dE_2/dx` from MESA's table (`eval_E2`,
/// `atm/private/atm_utils.f90:138-170`), carried to the dual type to
/// first order about `x`.
fn e2<R: Real>(x: R) -> Result<R, SurfaceError> {
    let (v, d) = spyres_atm::utils::eval_e2(x.val())
        .map_err(|_| SurfaceError::NonFinite)?;
    Ok(R::cst(v) + R::cst(d) * (x - R::cst(x.val())))
}

/// The optical depth of the atmosphere's base, `P_surf kap / g`, with
/// `g = G m / r^2` (`eval_Teff_g`, `atm_utils.f90:72-87`).
fn tau_of<R: Real>(s: &Irradiated, kap: R, r: R, m: f64) -> R {
    let c = R::cst;
    let g = c(G * m) / (r * r);
    c(s.p_surf) * kap / g
}

/// `(ln T_surf, ln P_surf)` at the base of the atmosphere for the surface
/// luminosity `lum` (erg s^-1), radius `r` (cm) and mass `m` (g), with
/// `kap` the outer cell's opacity at the start of the step
/// (cm^2 g^-1).
///
/// # Errors
///
/// [`SurfaceError::NonPositive`] when `lum`, `r` or `m` is not positive
/// (`eval_irradiated`, and `L < 0` in `get_irradiated`),
/// [`SurfaceError::NonFinite`] for a non-finite result or an `E_2` the
/// table cannot give.
pub fn irradiated_surface<R: Real>(
    s: &Irradiated,
    kap: f64,
    lum: R,
    r: R,
    m: f64,
) -> Result<(R, R), SurfaceError> {
    irradiated_surface_kap(s, R::cst(kap), lum, r, m)
}

/// [`irradiated_surface`] with the opacity `kap` (cm^2 g^-1) as a value
/// of the dual type: with [`Irradiated::kap_at_iterate`], the outer
/// cell's opacity on the current iterate with its partials.
///
/// # Errors
///
/// As [`irradiated_surface`].
pub fn irradiated_surface_kap<R: Real>(
    s: &Irradiated,
    kap: R,
    lum: R,
    r: R,
    m: f64,
) -> Result<(R, R), SurfaceError> {
    let c = R::cst;
    if !(lum.val() > 0.0 && r.val() > 0.0 && m > 0.0) {
        return Err(SurfaceError::NonPositive);
    }
    // `eval_Teff_g`: T_int = (L / (4 pi R^2 sigma))^(1/4).
    let t_int = (lum / (c(FOUR_PI) * r * r * c(SIGMA_SB))).pow(c(0.25));
    let tau = tau_of(s, kap, r, m);
    let gamma_eff = if s.kap_v_div_kap_th > 0.0 {
        c(s.kap_v_div_kap_th)
    } else {
        c(s.kap_v) / kap
    };
    let x = gamma_eff * tau;
    let e2 = e2(x)?;
    let two_thirds = c(2.0 / 3.0);
    let f_1 = c(2.0) * (c(1.0) + (x / c(2.0) - c(1.0)) * (-x).exp()) * tau
        / (c(3.0) * x);
    let f_2 = c(2.0) * x * (c(1.0) - tau * tau / c(2.0)) * e2 / (c(3.0) * tau);
    let internal_t4 = t_int * t_int * t_int * t_int;
    let irradiation_t4 = s.t_eq * s.t_eq * s.t_eq * s.t_eq;
    let t4 = c(0.75)
        * (internal_t4 * (tau + two_thirds)
            + c(irradiation_t4) * (f_1 + f_2 + two_thirds));
    let ln_t = c(0.25) * t4.ln();
    let ln_p = c(s.p_surf).ln();
    if !(ln_t.val().is_finite() && ln_p.val().is_finite()) {
        return Err(SurfaceError::NonFinite);
    }
    Ok((ln_t, ln_p))
}

/// MESA's `tau_factor` after the atmosphere, `tau / tau_base`
/// (`atm_support.f90:839`), at surface radius `r` (cm) and mass `m` (g)
/// with the start-of-step outer opacity `kap`.
#[must_use]
pub fn tau_factor(s: &Irradiated, kap: f64, r: f64, m: f64) -> f64 {
    type P = spyres_next_num::Plain<spyres_next_num::Exact>;
    tau_of(s, P::cst(kap), P::new(r), m).val() / s.base.tau_base
}

#[cfg(test)]
mod tests {
    use super::{irradiated_surface, tau_factor, Irradiated};
    use crate::consts::{FOUR_PI, G, SIGMA_SB};
    use crate::surface::{TTau, TTauOpacity, TTauRelation};
    use spyres_next_num::{Exact, MathPolicy, Plain, Real};

    type P = Plain<Exact>;

    fn atm(t_eq: f64) -> Irradiated {
        Irradiated {
            base: TTau {
                relation: TTauRelation::Eddington,
                tau_base: TTauRelation::Eddington.tau_base(),
                opacity: TTauOpacity::Fixed,
                pextra_factor: 0.0,
                tau_factor: 1.0,
                surface_no_mixing: false,
            },
            t_eq,
            p_surf: 1e6,
            kap_v: 4e-3,
            kap_v_div_kap_th: 0.0,
            kap_at_iterate: false,
        }
    }

    #[test]
    fn without_irradiation_the_base_follows_the_eddington_relation() {
        // T_eq = 0: T^4 = 3/4 T_int^4 (tau + 2/3) exactly.
        let s = atm(0.0);
        let (lum, r, m, kap) = (3e26, 1e10, 2e30, 1e-2);
        let (ln_t, ln_p) =
            irradiated_surface(&s, kap, P::new(lum), P::new(r), m).unwrap();
        let tau = 1e6 * kap / (G * m / (r * r));
        let t4_int = lum / (FOUR_PI * r * r * SIGMA_SB);
        let want = 0.25 * Exact::ln(0.75 * t4_int * (tau + 2.0 / 3.0));
        assert!((ln_t.val() - want).abs() < 1e-14, "{} {want}", ln_t.val());
        assert_eq!(ln_p.val(), Exact::ln(1e6));
    }

    #[test]
    fn irradiation_raises_the_base_temperature() {
        let (lum, r, m, kap) = (3e26, 1e10, 2e30, 1e-2);
        let cold =
            irradiated_surface(&atm(0.0), kap, P::new(lum), P::new(r), m)
                .unwrap()
                .0
                .val();
        let hot =
            irradiated_surface(&atm(1000.0), kap, P::new(lum), P::new(r), m)
                .unwrap()
                .0
                .val();
        assert!(hot > cold);
    }

    #[test]
    fn non_positive_luminosity_is_refused() {
        let r = irradiated_surface(
            &atm(1000.0),
            1e-2,
            P::new(0.0),
            P::new(1e10),
            2e30,
        );
        assert!(r.is_err());
    }

    /// With the opacity at the iterate (`#2382`) the boundary's partials
    /// in `kap`, `L` and `r` match central finite differences, on both
    /// branches of `gamma` (`kap_v / kap`, and `kap_v_div_kap_th`).
    #[test]
    fn the_partials_of_the_boundary_at_the_iterate_opacity_match_finite_differences(
    ) {
        use crate::dual::Dual;
        type D = Dual<Exact, 3>;
        let m = 1.9e30;
        let x0 = [1e-2, 3e26, 1e10];
        for ratio in [0.0, 0.4] {
            let mut s = atm(1500.0);
            s.kap_v_div_kap_th = ratio;
            s.kap_at_iterate = true;
            let f = |x: [f64; 3]| {
                let (t, p) = super::irradiated_surface_kap(
                    &s,
                    P::new(x[0]),
                    P::new(x[1]),
                    P::new(x[2]),
                    m,
                )
                .unwrap();
                [t.val(), p.val()]
            };
            let (t, p) = super::irradiated_surface_kap(
                &s,
                D::var(x0[0], 0),
                D::var(x0[1], 1),
                D::var(x0[2], 2),
                m,
            )
            .unwrap();
            for i in 0..3 {
                let h = 1e-6 * x0[i];
                let (mut up, mut dn) = (x0, x0);
                up[i] += h;
                dn[i] -= h;
                let (fu, fd) = (f(up), f(dn));
                for (j, d) in [t.d[i], p.d[i]].into_iter().enumerate() {
                    let fdv = (fu[j] - fd[j]) / (2.0 * h);
                    let scale = fdv.abs().max(1e-30 / x0[i]);
                    assert!(
                        (d - fdv).abs() <= 1e-6 * scale,
                        "ratio {ratio} input {i} output {j}: {d:e} vs {fdv:e}"
                    );
                }
            }
            // `ln P_surf` is fixed by `P_surf`: no partials.
            assert_eq!(p.d, [0.0; 3]);
            assert!(t.d[0] != 0.0, "the opacity must enter");
        }
    }

    /// MESA's path (`kap_at_iterate` false) takes the start-of-step
    /// opacity as a constant: at the same opacity value it gives the same
    /// bits as the iterate path, with no partial in the opacity.
    #[test]
    fn the_start_of_step_opacity_gives_the_same_bits_and_no_opacity_partial() {
        use crate::dual::Dual;
        type D = Dual<Exact, 3>;
        let (kap, lum, r, m) = (1e-2, 3e26, 1e10, 1.9e30);
        for ratio in [0.0, 0.4] {
            let mut s = atm(1500.0);
            s.kap_v_div_kap_th = ratio;
            let (t0, p0) =
                irradiated_surface(&s, kap, D::var(lum, 1), D::var(r, 2), m)
                    .unwrap();
            let (t1, p1) = super::irradiated_surface_kap(
                &s,
                D::var(kap, 0),
                D::var(lum, 1),
                D::var(r, 2),
                m,
            )
            .unwrap();
            assert_eq!(t0.v.to_bits(), t1.v.to_bits());
            assert_eq!(p0.v.to_bits(), p1.v.to_bits());
            assert_eq!(t0.d[0], 0.0);
            assert_eq!(t0.d[1].to_bits(), t1.d[1].to_bits());
            assert_eq!(t0.d[2].to_bits(), t1.d[2].to_bits());
        }
    }

    #[test]
    fn tau_factor_is_the_base_optical_depth_over_two_thirds() {
        let (r, m, kap) = (1e10, 2e30, 1e-2);
        let tau = 1e6 * kap / (G * m / (r * r));
        let got = tau_factor(&atm(1000.0), kap, r, m);
        assert!((got - tau * 1.5).abs() < 1e-14 * got);
    }
}
