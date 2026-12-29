// SPDX-License-Identifier: GPL-3.0-or-later
//! `extended_convective_penetration`: Michielsen (2019) step + exponential
//! convective penetration (`other_overshooting_scheme`) and Peclet-number
//! temperature-gradient blend (`other_adjust_mlt_gradT_fraction`).

use std::sync::Arc;

use spyres_next_star::consts::SIGMA_SB;
use spyres_next_star::hooks::{
    ControlDecl, ControlUse, Declaration, OtherGradTFractionRule,
    OtherGradTFractionView, OtherOvershootRule, OtherOvershootView, StarHooks,
};

use crate::CaseValues;

/// Parsed hook state for `extended_convective_penetration`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExtendedConvectivePenetration {
    /// Exponential tail parameter `f2 = x_ctrl(1)` (`src/run_star_extras.f90:268`).
    pub f2: f64,
}

impl ExtendedConvectivePenetration {
    /// Builds the hook from the case's intake values (`x_ctrl(1)`, default `0.0`).
    ///
    /// # Errors
    /// Returns an error if `x_ctrl(1)` cannot be parsed as a finite float.
    pub fn from_values(values: &dyn CaseValues) -> Result<Self, String> {
        let f2 = match values.value("x_ctrl(1)") {
            None => 0.0,
            Some(raw) => {
                let norm = raw.replace(['d', 'D'], "e");
                let v: f64 = norm.trim().parse().map_err(|e| {
                    format!(
                        "extended_convective_penetration: bad x_ctrl(1) = {raw:?}: {e}"
                    )
                })?;
                if !v.is_finite() {
                    return Err(format!(
                        "extended_convective_penetration: non-finite x_ctrl(1) = {raw:?}"
                    ));
                }
                v
            }
        };
        Ok(Self { f2 })
    }
}

/// Evaluates the step + exponential penetration profile from
/// `src/run_star_extras.f90:242-375` (`extended_convective_penetration`).
///
/// # Errors
/// Returns an error for negative `f` or `f2` or non-positive `f0`.
pub fn extended_penetration_profile(
    view: &OtherOvershootView<'_>,
    f2: f64,
) -> Result<(Vec<usize>, Vec<f64>, Vec<f64>), String> {
    let f = view.set.f;
    let f0 = view.set.f0;
    if f < 0.0 || f0 <= 0.0 || f2 < 0.0 {
        return Err(
            "extended_convective_penetration requires f0 > 0, f >= 0, f2 >= 0"
                .to_owned(),
        );
    }
    let nz = view.r.len();
    let faces: Vec<usize> = if view.outward {
        (0..=view.k_ob).rev().collect()
    } else {
        (view.k_ob + 1..nz).collect()
    };
    let r_step = if f > 0.0 { f * view.hp_cb } else { 0.0 };
    let mut ks = Vec::new();
    let mut d = Vec::new();
    let mut vc = Vec::new();
    for k in faces {
        let dr = if view.outward {
            view.r[k] - view.r_ob
        } else {
            view.r_ob - view.r[k]
        };
        let factor = if dr < r_step && f > 0.0 {
            1.0
        } else if f2 > 0.0 {
            (-2.0 * (dr - r_step) / (f2 * view.hp_cb)).exp()
        } else {
            0.0
        };
        let dk = (view.set.d0 + view.set.delta0 * view.d_ob) * factor;
        #[allow(clippy::float_cmp)]
        let vk = if view.d_ob != 0.0 {
            (view.set.d0 / view.d_ob + view.set.delta0) * view.vc_ob * factor
        } else {
            0.0
        };
        ks.push(k);
        d.push(dk);
        vc.push(vk);
        if dk < view.d_min {
            break;
        }
    }
    Ok((ks, d, vc))
}

/// Evaluates the Peclet-number `adjust_mlt_gradT_fraction` profile from
/// `src/run_star_extras.f90:381-438`
/// (`other_adjust_mlt_gradT_fraction_Peclet`).
///
/// # Errors
/// Never fails for well-formed views.
pub fn peclet_gradt_fraction(
    view: &OtherGradTFractionView<'_>,
) -> Result<Vec<f64>, String> {
    let nz = view.d_mix.len();
    let mut out = vec![-1.0; nz];
    if nz == 0 || !view.d_mix[0].is_finite() {
        return Ok(out);
    }
    for k in (0..nz).rev() {
        if view.d_mix[k] <= view.min_d_mix {
            break;
        }
        let t = view.t[k];
        let rho = view.rho[k];
        let r = view.r[k];
        let m = view.m_face[k];
        let kap = view.opacity[k];
        let cp = view.cp[k];
        let p = view.p[k];
        let cond = 16.0 * SIGMA_SB * t * t * t / (3.0 * kap * rho * rho * cp);
        let hp = p
            / (rho * spyres_next_star::cgrav::at(view.cgrav, k) * m / (r * r));
        let pe = view.conv_vel[k] * hp * view.alpha / cond;
        let fraction = if pe >= 100.0 {
            1.0
        } else if pe <= 0.01 || !(pe.is_finite() && pe > 0.0) {
            0.0
        } else {
            (pe.log10() + 2.0) / 4.0
        };
        out[k] = fraction;
    }
    Ok(out)
}

impl StarHooks for ExtendedConvectivePenetration {
    fn declaration(&self) -> &Declaration {
        &DECL
    }

    fn other_overshooting_scheme(&self) -> Option<OtherOvershootRule> {
        let f2 = self.f2;
        Some(Arc::new(move |view| extended_penetration_profile(view, f2)))
    }

    fn other_adjust_mlt_gradt_fraction(
        &self,
    ) -> Option<OtherGradTFractionRule> {
        Some(Arc::new(peclet_gradt_fraction))
    }
}

const CONTROLS: &[ControlDecl] = &[ControlDecl {
    name: "x_ctrl(1)",
    usage: ControlUse::Hook("other_overshooting_scheme"),
    reads: "src/run_star_extras.f90:269",
}];

const DECL: Declaration = Declaration {
    extras_sha256:
        "758242f9b976db1c96b9767bd2fd62fff01de6f99b5e0e8e338ff0b9263eccea",
    controls: CONTROLS,
    redo_or_retry: &[],
    redo: &[],
    other_hooks: &[],
    not_written: &["extras_after_evolve mixing_type, gradT, and Dmix checks \
         (src/run_star_extras.f90:176-205)"],
};

#[cfg(test)]
mod tests {
    use super::{
        extended_penetration_profile, peclet_gradt_fraction,
        OtherGradTFractionView, OtherOvershootView,
    };
    use spyres_next_star::consts::SIGMA_SB;
    use spyres_next_star::overshoot::{
        BdyLoc, OvershootSet, Scheme, ZoneLoc, ZoneType,
    };

    #[test]
    fn step_plus_exp_profile_matches_michielsen_formula() {
        let set = OvershootSet {
            scheme: Scheme::Other,
            zone_type: ZoneType::Any,
            zone_loc: ZoneLoc::Any,
            bdy_loc: BdyLoc::Any,
            f: 0.055,
            f0: 0.005,
            d0: 0.0,
            delta0: 1.0,
        };
        let r_ob = 10.0;
        let hp_cb = 100.0;
        let r_step = set.f * hp_cb; // 5.5
        let f2 = 0.02;
        let view = OtherOvershootView {
            r_cb: 10.5,
            hp_cb,
            k_ob: 3,
            r_ob,
            d_ob: 1.0e12,
            vc_ob: 1.0e4,
            outward: true,
            // Surface-first radii: k=3 (dr=0), k=2 (dr=4 < 5.5 step),
            // k=1 (dr=7.5 -> dr-r_step = 2.0), k=0 (dr=30 -> below d_min).
            r: &[40.0, 17.5, 14.0, 10.0],
            set,
            d_min: 1.0e5,
        };
        let (ks, d, vc) = extended_penetration_profile(&view, f2).expect("ok");
        assert_eq!(ks, vec![3, 2, 1, 0]);
        assert!((d[0] - 1.0e12).abs() <= 1e-3);
        assert!((d[1] - 1.0e12).abs() <= 1e-3);
        let exp_fac = (-2.0 * (7.5 - r_step) / (f2 * hp_cb)).exp();
        assert!((d[2] - 1.0e12 * exp_fac).abs() <= 1e-12 * d[2]);
        assert!((vc[2] - 1.0e4 * exp_fac).abs() <= 1e-12 * vc[2]);
        assert!(d[3] < view.d_min);
    }

    #[test]
    fn peclet_fraction_clamps_and_interpolates_log10() {
        // Choose parameters so `Pe == conv_vel` identically.
        let t = 1.0e7_f64;
        let rho = 1.0_f64;
        let kap = 1.0_f64;
        let cp = 1.0_f64;
        let cond = 16.0 * SIGMA_SB * t * t * t / (3.0 * kap * rho * rho * cp);
        let cgrav = 1.0_f64;
        let r = 1.0_f64;
        let m = 1.0_f64;
        let alpha = 1.0_f64;
        let p = cond; // so Hp * alpha / cond = 1.0
        let view = OtherGradTFractionView {
            // k=0 stops the center-to-surface scan (`d_mix <= min_d_mix`).
            d_mix: &[5.0, 100.0, 100.0, 100.0, 100.0],
            conv_vel: &[1.0e5, 1.0e3, 1.0, 1.0e-3, 10.0],
            t: &[t; 5],
            rho: &[rho; 5],
            p: &[p; 5],
            opacity: &[kap; 5],
            cp: &[cp; 5],
            r: &[r; 5],
            m_face: &[m; 5],
            cgrav: &[cgrav; 5],
            alpha,
            min_d_mix: 10.0,
        };
        let frac = peclet_gradt_fraction(&view).expect("ok");
        assert_eq!(frac[0], -1.0); // stopped before k=0
        assert_eq!(frac[1], 1.0); // Pe = 1000 >= 100
        assert!((frac[2] - 0.5).abs() <= 1e-15); // Pe = 1 -> (0+2)/4 = 0.5
        assert_eq!(frac[3], 0.0); // Pe = 0.001 <= 0.01
        assert!((frac[4] - 0.75).abs() <= 1e-15); // Pe = 10 -> (1+2)/4 = 0.75
    }
}
