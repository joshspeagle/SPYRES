// SPDX-License-Identifier: GPL-3.0-or-later
//! `extended_convective_penetration`: Michielsen (2019) step + exponential
//! convective penetration (`other_overshooting_scheme`) and Peclet-number
//! temperature-gradient blend (`other_adjust_mlt_gradT_fraction`).

use std::sync::Arc;

use spyres_next_star::consts::{M_SUN, SIGMA_SB};
use spyres_next_star::hooks::{
    CheckVerdict, ControlDecl, ControlUse, Declaration, EndView, Ending,
    OtherGradTFractionRule, OtherGradTFractionView, OtherOvershootRule,
    OtherOvershootView, StarHooks,
};
use spyres_next_star::mlt::MixClass;
use spyres_next_star::physics::face_masses;

use crate::CaseValues;

/// Tolerance on `gradT` checks in `extras_after_evolve`
/// (`src/run_star_extras.f90:193-196`).
pub const GRADT_CHECK_TOL: f64 = 1.0e-3;

/// Parsed hook state for `extended_convective_penetration`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExtendedConvectivePenetration {
    /// Exponential tail parameter `f2 = x_ctrl(1)` (`src/run_star_extras.f90:268`).
    pub f2: f64,
    /// `create_pre_main_sequence_model`: `extras_after_evolve` returns early
    /// for pre-MS ZAMS creation (`src/run_star_extras.f90:167`).
    pub is_prems: bool,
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
        let is_prems = values
            .value("create_pre_main_sequence_model")
            .is_some_and(|raw| raw.trim().eq_ignore_ascii_case(".true."));
        Ok(Self { f2, is_prems })
    }
}

fn check_int(
    label: &str,
    val: i32,
    low: i32,
    hi: i32,
    lines: &mut Vec<String>,
    bad: &mut usize,
) {
    let ok = low <= val && val <= hi;
    if !ok {
        *bad += 1;
    }
    let tag = if ok { "GOOD" } else { "BAD" };
    lines.push(format!("{label}: {val} [{low}, {hi}] [{tag}]"));
}

fn check_f64(
    label: &str,
    val: f64,
    low: f64,
    hi: f64,
    lines: &mut Vec<String>,
    bad: &mut usize,
) {
    let ok = val.is_finite() && low <= val && val <= hi;
    if !ok {
        *bad += 1;
    }
    let tag = if ok { "GOOD" } else { "BAD" };
    lines.push(format!("{label}: {val:.6e} [{low:.6e}, {hi:.6e}] [{tag}]"));
}

/// Evaluates all 11 `extras_after_evolve` checks from
/// `src/run_star_extras.f90:169-205`.
///
/// # Errors
/// Returns an error if required end-of-run diagnostics are unavailable or if
/// any check fails (`0 checked` is always an error).
pub fn evaluate_after_evolve(view: &EndView<'_>) -> Result<Ending, String> {
    let Some(diags) = view.end_diags else {
        let msg = "extended_convective_penetration: end_diags unavailable \
                   (0 checked, BAD)";
        return Ok(Ending {
            values: Vec::new(),
            lines: vec![msg.to_owned()],
            verdict: spyres_next_star::hooks::CheckVerdict::Failed,
        });
    };
    let Some(mix_type) = diags.mixing_type.as_deref() else {
        let msg = "extended_convective_penetration: mixing_type unavailable \
                   (0 checked, BAD)";
        return Err(msg.to_owned());
    };
    let Some(md) = diags.mix_diag.as_ref() else {
        let msg = "extended_convective_penetration: mix_diag unavailable \
                   (0 checked, BAD)";
        return Err(msg.to_owned());
    };
    let nz = view.state.n_zones();
    if mix_type.len() != nz
        || md.d_mix.len() != nz
        || md.grad_t.len() != nz
        || md.grad_ad.len() != nz
        || md.grad_rad.len() != nz
        || md.gradt_fraction.len() != nz
    {
        return Err(format!(
            "extended_convective_penetration: end_diag length mismatch \
             (nz={nz}, mix_type={}, d_mix={}, grad_t={}, grad_ad={}, \
             grad_rad={}, frac={})",
            mix_type.len(),
            md.d_mix.len(),
            md.grad_t.len(),
            md.grad_ad.len(),
            md.grad_rad.len(),
            md.gradt_fraction.len()
        ));
    }
    let Some(&k_cb) = md.conv_bdy_loc.first() else {
        return Err(
            "extended_convective_penetration: conv_bdy_loc empty (0 checked, BAD)"
                .to_owned(),
        );
    };
    if k_cb >= nz {
        return Err(format!(
            "extended_convective_penetration: conv_bdy_loc[0]={k_cb} >= nz={nz}"
        ));
    }
    let m_raw = face_masses(&view.state.dm);
    let m_face: Vec<f64> =
        m_raw.iter().map(|&m| view.state.inner.m + m).collect();
    let find_k = |mass_msun: f64| -> Option<usize> {
        let target = mass_msun * M_SUN;
        (0..nz).rev().find(|&k| m_face[k] > target)
    };
    let (Some(k1), Some(k2), Some(k3), Some(k4)) =
        (find_k(0.8), find_k(0.95), find_k(1.1), find_k(1.5))
    else {
        return Err(
            "extended_convective_penetration: could not bracket 0.8/0.95/1.1/1.5 Msun \
             (0 checked, BAD)"
                .to_owned(),
        );
    };
    let mut lines = Vec::new();
    let mut bad = 0_usize;
    let conv = MixClass::Convective as i32;
    let over = MixClass::Overshoot as i32;
    let minm = MixClass::Minimum as i32;
    check_int(
        "mixing type at 0.8 Msun",
        mix_type[k1] as i32,
        conv,
        conv,
        &mut lines,
        &mut bad,
    );
    check_int(
        "mixing type at 0.95 Msun",
        mix_type[k2] as i32,
        over,
        over,
        &mut lines,
        &mut bad,
    );
    check_int(
        "mixing type at 1.1 Msun",
        mix_type[k3] as i32,
        over,
        over,
        &mut lines,
        &mut bad,
    );
    check_int(
        "mixing type at 1.5 Msun",
        mix_type[k4] as i32,
        minm,
        minm,
        &mut lines,
        &mut bad,
    );
    let frac = md.gradt_fraction[k3];
    let gradient = frac * md.grad_ad[k3] + (1.0 - frac) * md.grad_rad[k3];
    check_f64(
        "grada fraction of gradT at 1.1 Msun",
        frac,
        0.1,
        0.9,
        &mut lines,
        &mut bad,
    );
    check_f64(
        "gradT at 0.8 Msun",
        md.grad_t[k1],
        md.grad_ad[k1] - GRADT_CHECK_TOL,
        md.grad_ad[k1] + GRADT_CHECK_TOL,
        &mut lines,
        &mut bad,
    );
    check_f64(
        "gradT at 0.95 Msun",
        md.grad_t[k2],
        md.grad_ad[k2] - GRADT_CHECK_TOL,
        md.grad_ad[k2] + GRADT_CHECK_TOL,
        &mut lines,
        &mut bad,
    );
    check_f64(
        "gradT at 1.1 Msun",
        md.grad_t[k3],
        gradient - GRADT_CHECK_TOL,
        gradient + GRADT_CHECK_TOL,
        &mut lines,
        &mut bad,
    );
    check_f64(
        "gradT at 1.5 Msun",
        md.grad_t[k4],
        md.grad_rad[k4] - GRADT_CHECK_TOL,
        md.grad_rad[k4] + GRADT_CHECK_TOL,
        &mut lines,
        &mut bad,
    );
    let d_cb = md.d_mix[k_cb];
    check_f64(
        "Dmix at 0.95 Msun",
        md.d_mix[k2],
        d_cb * 0.95,
        d_cb * 1.05,
        &mut lines,
        &mut bad,
    );
    check_f64(
        "Dmix at 1.1 Msun",
        md.d_mix[k3],
        1.0e4,
        d_cb * 1.0e-2,
        &mut lines,
        &mut bad,
    );
    let checked = lines.len();
    let summary = format!(
        "extended_convective_penetration: {checked} checked, {bad} bad \
         (k_cb={k_cb}, D_cb={d_cb:.6e})"
    );
    lines.push(summary.clone());
    if bad == 0 {
        lines.push("All values are within tolerances".to_owned());
    }
    for line in &lines {
        eprintln!("{line}");
    }
    Ok(Ending {
        values: vec![
            ("grada_fraction_1.1Msun", frac),
            ("gradT_0.8Msun", md.grad_t[k1]),
            ("gradT_0.95Msun", md.grad_t[k2]),
            ("gradT_1.1Msun", md.grad_t[k3]),
            ("gradT_1.5Msun", md.grad_t[k4]),
            ("Dmix_0.95Msun", md.d_mix[k2]),
            ("Dmix_1.1Msun", md.d_mix[k3]),
            ("Dmix_conv_bdy", d_cb),
        ],
        lines,
        verdict: if bad > 0 {
            CheckVerdict::Failed
        } else {
            CheckVerdict::Passed
        },
    })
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

    fn after_evolve(
        &mut self,
        view: &EndView<'_>,
    ) -> Result<Option<Ending>, String> {
        if self.is_prems {
            return Ok(None);
        }
        if view.stop.starts_with("max_steps ") {
            return Ok(Some(Ending {
                values: Vec::new(),
                lines: vec![
                    "extended_convective_penetration: end checks not reached"
                        .to_owned(),
                ],
                verdict: CheckVerdict::None,
            }));
        }
        evaluate_after_evolve(view).map(Some)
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
    not_written: &[],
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

    #[test]
    fn after_evolve_checks_all_eleven_conditions() {
        use spyres_next_engine::state::{InnerBoundary, SpeciesMajor, State};
        use spyres_next_star::consts::M_SUN;
        use spyres_next_star::hooks::{
            EndDiags, EndMixDiag, EndView, StarHooks,
        };
        use spyres_next_star::mlt::MixClass;
        use spyres_next_star::report::{Report, ReportControls};
        use spyres_next_star::species::Species;

        let sp = Species::of_net_name("basic.net").expect("basic.net");
        let mut x = SpeciesMajor::zeros(sp.names().len(), 5);
        for k in 0..5 {
            x.set(sp.h1, k, 0.7);
            x.set(sp.he4, k, 0.28);
            if let Some(c12) = sp.c12 {
                x.set(c12, k, 0.02);
            }
        }
        // 5 cells (surface k=0..inner k=4) with m_face = [2.0, 1.55, 1.15, 0.97, 0.85] Msun.
        let dm = vec![
            0.45 * M_SUN,
            0.40 * M_SUN,
            0.18 * M_SUN,
            0.12 * M_SUN,
            0.85 * M_SUN,
        ];
        let state = State {
            age: 1.0,
            dt: 1.0,
            model_number: 47,
            ln_r: vec![11.0; 5],
            lum: vec![1.0e36; 5],
            ln_t: vec![17.0; 5],
            ln_rho: vec![0.0; 5],
            u: None,
            vel: None,
            j_rot: None,
            x,
            dm,
            inner: InnerBoundary {
                m: 0.0,
                r: 0.0,
                l: 0.0,
            },
            fields: Vec::new(),
        };
        let report = Report::new(&state, &sp, &[], ReportControls::default());
        let mk_diag = |bad_grad: bool| EndDiags {
            mixing_type: Some(vec![
                MixClass::Minimum,    // k=0 (2.0 Msun)
                MixClass::Minimum,    // k=1 (1.55 Msun -> 1.5)
                MixClass::Overshoot,  // k=2 (1.15 Msun -> 1.1)
                MixClass::Overshoot,  // k=3 (0.97 Msun -> 0.95)
                MixClass::Convective, // k=4 (0.85 Msun -> 0.8)
            ]),
            mix_diag: Some(EndMixDiag {
                d_mix: vec![1.0e1, 1.0e1, 1.0e8, 2.3e13, 3.7e13],
                grad_t: vec![
                    0.0,
                    0.33,
                    if bad_grad { 0.30 } else { 0.365 },
                    0.38,
                    0.38,
                ],
                grad_ad: vec![0.38; 5],
                grad_rad: vec![0.33, 0.33, 0.35, 0.37, 0.39],
                conv_bdy_loc: vec![3],
                gradt_fraction: vec![-1.0, -1.0, 0.5, 1.0, -1.0],
            }),
            ..EndDiags::default()
        };

        let mut prems = super::ExtendedConvectivePenetration {
            f2: 0.02,
            is_prems: true,
        };
        let empty = EndView {
            state: &state,
            species: &sp,
            report: &report,
            stop: "stop_near_zams",
            brunt_n2_comp: None,
            end_diags: None,
        };
        assert!(prems.after_evolve(&empty).expect("prems").is_none());

        let mut hook = super::ExtendedConvectivePenetration {
            f2: 0.02,
            is_prems: false,
        };
        let err_missing = hook
            .after_evolve(&empty)
            .expect("missing diags returns ending")
            .expect("some ending");
        assert_eq!(
            err_missing.verdict,
            spyres_next_star::hooks::CheckVerdict::Failed
        );
        assert!(
            err_missing.lines[0].contains("0 checked, BAD"),
            "{}",
            err_missing.lines[0]
        );

        let ok_diags = mk_diag(false);
        let ok_view = EndView {
            end_diags: Some(&ok_diags),
            ..empty
        };
        let ending = hook
            .after_evolve(&ok_view)
            .expect("ok")
            .expect("some ending");
        assert_eq!(
            ending.verdict,
            spyres_next_star::hooks::CheckVerdict::Passed
        );
        assert!(ending.lines.iter().any(|l| l.contains("11 checked, 0 bad")));
        assert!(ending
            .lines
            .iter()
            .any(|l| l.contains("All values are within tolerances")));

        let bad_diags = mk_diag(true);
        let bad_view = EndView {
            end_diags: Some(&bad_diags),
            ..empty
        };
        let err_bad = hook
            .after_evolve(&bad_view)
            .expect("bad gradT returns ending")
            .expect("some ending");
        assert_eq!(
            err_bad.verdict,
            spyres_next_star::hooks::CheckVerdict::Failed
        );
        assert!(
            err_bad
                .lines
                .iter()
                .any(|l| l.contains("11 checked, 1 bad")),
            "{:?}",
            err_bad.lines
        );

        let early_view = EndView {
            stop: "max_steps 2",
            end_diags: Some(&bad_diags),
            ..empty
        };
        let early = hook
            .after_evolve(&early_view)
            .expect("early stop must skip end checks")
            .expect("some ending");
        assert_eq!(early.verdict, spyres_next_star::hooks::CheckVerdict::None);
        assert_eq!(
            early.lines,
            vec!["extended_convective_penetration: end checks not reached"]
        );
        assert!(early
            .lines
            .iter()
            .all(|l| !l.contains("GOOD") && !l.contains("BAD")));
    }
}
