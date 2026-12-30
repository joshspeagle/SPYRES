// SPDX-License-Identifier: GPL-3.0-or-later
//! Case hooks for `other_physics_hooks`
//! (`star/test_suite/other_physics_hooks/src/run_star_extras.f90` and its four
//! companion `.inc` modules).
//!
//! Companion inlists (`inlist_overshoot_dbl_exp`, `inlist_other_winds`,
//! `inlist_other_timestep_limit`, `inlist_xtrans_mesh_factor`) are read from
//! [`CaseValues::case_dir`] when present; otherwise MESA's test defaults apply.
//!
//! Notes on `src/run_star_extras.f90`:
//! - `my_other_eos_results` (`:282-312`), `my_kap_get` (`:315-352`),
//!   `my_rate_get` (`:375-395`), `my_close_gaps` (`:398-415`), and
//!   `my_other_pressure` (`:418-435`) are no-ops;
//!   `use_other_eos_component = .false.` (`:67`).
//! - `my_screening` (`:70-71, 355-372`) returns `screen = 1` with zero
//!   derivatives, reproduced via [`StarHooks::disable_screening`].
//! - `other_timestep_limit` (`timestep_limit.inc:43-184`) is implemented via
//!   [`crate::other_timestep_limit::eval_other_timestep_limit`] and
//!   [`StarHooks::other_timestep_limit_full`].

use std::path::Path;
use std::sync::Arc;

use spyres_next_star::consts::{G, L_SUN, M_SUN, R_SUN};
use spyres_next_star::hooks::{
    Declaration, OtherDecl, OtherMeshDeltaFactorRule, OtherOvershootRule,
    OtherOvershootView, OtherTimestepFullRule, OtherUse, OtherWindRule,
    StarHooks, StartView,
};
use spyres_next_star::winds::WindStarInputs;

use crate::CaseValues;

/// Declaration for `other_physics_hooks` (`src/run_star_extras.f90`).
pub const OTHER_PHYSICS_HOOKS_DECL: Declaration = Declaration {
    extras_sha256:
        "9e888579d03074a9b2370b6c2867502e162f4c4a6f1a01c92209b4c5d9d9309e",
    controls: &[],
    not_written: &[],
    redo_or_retry: &[],
    redo: &[],
    other_hooks: &[
        OtherDecl {
            name: "use_other_wind",
            usage: OtherUse::Hook("other_wind"),
            reads: "src/other_winds/other_winds_extras_controls.inc:1",
        },
        OtherDecl {
            name: "use_other_timestep_limit",
            usage: OtherUse::Hook("other_timestep_limit"),
            reads: "src/timestep_limit/timestep_limit_extras_controls.inc:2",
        },
        OtherDecl {
            name: "use_other_mesh_functions",
            usage: OtherUse::NotPointed(
                "extras_controls never points other_mesh_functions \
                 (src/run_star_extras.f90:47-93)",
            ),
            reads: "src/run_star_extras.f90:47-93",
        },
        OtherDecl {
            name: "use_other_mesh_delta_coeff_factor",
            usage: OtherUse::Hook("other_mesh_delta_coeff_factor"),
            reads: "src/xtrans_mesh_factor/xtrans_mesh_factor_extras_controls.inc:3",
        },
        OtherDecl {
            name: "use_other_kap",
            usage: OtherUse::Hook("other_kap_noop"),
            reads: "src/run_star_extras.f90:63",
        },
        OtherDecl {
            name: "use_other_eos_results",
            usage: OtherUse::Hook("other_eos_results_noop"),
            reads: "src/run_star_extras.f90:66",
        },
        OtherDecl {
            name: "use_other_screening",
            usage: OtherUse::Hook("disable_screening"),
            reads: "src/run_star_extras.f90:72",
        },
        OtherDecl {
            name: "use_other_rate_get",
            usage: OtherUse::Hook("other_rate_get_noop"),
            reads: "src/run_star_extras.f90:75",
        },
        OtherDecl {
            name: "use_other_close_gaps",
            usage: OtherUse::Hook("other_close_gaps_noop"),
            reads: "src/run_star_extras.f90:78",
        },
        OtherDecl {
            name: "use_other_pressure",
            usage: OtherUse::Hook("other_pressure_noop"),
            reads: "src/run_star_extras.f90:81",
        },
    ],
};

/// Parameters from `inlist_overshoot_dbl_exp`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DblExpOvershootParams {
    /// `overshoot_f2(1)`.
    pub f2: f64,
    /// `overshoot_D2(1)`.
    pub d2: f64,
}

impl Default for DblExpOvershootParams {
    fn default() -> Self {
        Self {
            f2: 0.1,
            d2: 1.0e10,
        }
    }
}

/// Parameters from `inlist_other_winds`.
#[derive(Debug, Clone, PartialEq)]
pub struct OtherWindsParams {
    /// `'Kudritzki'`, `'Grafener'`, or `'Stern51'`.
    pub wind_scheme: String,
    /// `Kudritzki_scaling_factor`.
    pub kudritzki_scaling: f64,
    /// `Grafener_scaling_factor`.
    pub grafener_scaling: f64,
    /// `Stern51_scaling_factor`.
    pub stern51_scaling: f64,
}

impl Default for OtherWindsParams {
    fn default() -> Self {
        Self {
            wind_scheme: String::from("Kudritzki"),
            kudritzki_scaling: 1.0,
            grafener_scaling: 0.0,
            stern51_scaling: 0.0,
        }
    }
}

/// Parameters from `inlist_xtrans_mesh_factor`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct XtransMeshParams {
    /// `xtra_coef_above_xtrans`.
    pub coef_above: f64,
    /// `xtra_coef_below_xtrans`.
    pub coef_below: f64,
    /// `xtra_dist_above_xtrans` (in `Hp`).
    pub dist_above: f64,
    /// `xtra_dist_below_xtrans` (in `Hp`).
    pub dist_below: f64,
}

impl Default for XtransMeshParams {
    fn default() -> Self {
        Self {
            coef_above: 1.0,
            coef_below: 1.0,
            dist_above: 0.2,
            dist_below: 0.2,
        }
    }
}

/// Hook bundle for `other_physics_hooks`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct OtherPhysicsHooks {
    /// Double-exponential overshoot tail parameters.
    pub dbl_exp: DblExpOvershootParams,
    /// Custom wind selection and scaling factors.
    pub winds: OtherWindsParams,
    /// Abundance-transition mesh factor parameters.
    pub xtrans: XtransMeshParams,
    /// Companion `inlist_other_timestep_limit` parameters.
    pub timestep_limit: crate::other_timestep_limit::OtherTimestepLimitControls,
}

impl OtherPhysicsHooks {
    /// Reads companion inlists from `values.case_dir()` when available,
    /// otherwise uses the case's defaults.
    ///
    /// # Errors
    /// When a present companion inlist contains an unparseable value.
    pub fn from_values(values: &dyn CaseValues) -> Result<Self, String> {
        let mut out = Self::default();
        if let Some(dir) = values.case_dir() {
            out.load_companion_inlists(dir)?;
        }
        Ok(out)
    }

    fn load_companion_inlists(&mut self, dir: &Path) -> Result<(), String> {
        let dbl = dir.join("inlist_overshoot_dbl_exp");
        if dbl.is_file() {
            for (k, v) in parse_namelist(
                &std::fs::read_to_string(&dbl)
                    .map_err(|e| format!("read {}: {e}", dbl.display()))?,
            ) {
                match k.as_str() {
                    "overshoot_f2" => {
                        self.dbl_exp.f2 = parse_f64(&k, &v)?;
                    }
                    "overshoot_d2" => {
                        self.dbl_exp.d2 = parse_f64(&k, &v)?;
                    }
                    _ => {}
                }
            }
        }
        let w = dir.join("inlist_other_winds");
        if w.is_file() {
            for (k, v) in parse_namelist(
                &std::fs::read_to_string(&w)
                    .map_err(|e| format!("read {}: {e}", w.display()))?,
            ) {
                match k.as_str() {
                    "wind_scheme" => {
                        self.winds.wind_scheme =
                            v.trim_matches(['\'', '"']).to_owned();
                    }
                    "kudritzki_scaling_factor" => {
                        self.winds.kudritzki_scaling = parse_f64(&k, &v)?;
                    }
                    "grafener_scaling_factor" => {
                        self.winds.grafener_scaling = parse_f64(&k, &v)?;
                    }
                    "stern51_scaling_factor" => {
                        self.winds.stern51_scaling = parse_f64(&k, &v)?;
                    }
                    _ => {}
                }
            }
        }
        let xt = dir.join("inlist_xtrans_mesh_factor");
        if xt.is_file() {
            for (k, v) in parse_namelist(
                &std::fs::read_to_string(&xt)
                    .map_err(|e| format!("read {}: {e}", xt.display()))?,
            ) {
                match k.as_str() {
                    "xtra_coef_above_xtrans" => {
                        self.xtrans.coef_above = parse_f64(&k, &v)?;
                    }
                    "xtra_coef_below_xtrans" => {
                        self.xtrans.coef_below = parse_f64(&k, &v)?;
                    }
                    "xtra_dist_above_xtrans" => {
                        self.xtrans.dist_above = parse_f64(&k, &v)?;
                    }
                    "xtra_dist_below_xtrans" => {
                        self.xtrans.dist_below = parse_f64(&k, &v)?;
                    }
                    _ => {}
                }
            }
        }
        let tl = dir.join("inlist_other_timestep_limit");
        if tl.is_file() {
            for (k, v) in parse_namelist(
                &std::fs::read_to_string(&tl)
                    .map_err(|e| format!("read {}: {e}", tl.display()))?,
            ) {
                match k.as_str() {
                    "delta_lgt_limit" => {
                        self.timestep_limit.delta_lgt_limit =
                            parse_f64(&k, &v)?;
                    }
                    "delta_lgt_hard_limit" => {
                        self.timestep_limit.delta_lgt_hard_limit =
                            parse_f64(&k, &v)?;
                    }
                    "delta_lgt_limit_min_lgt" => {
                        self.timestep_limit.delta_lgt_limit_min_lgt =
                            parse_f64(&k, &v)?;
                    }
                    "rotation_steps_limit" => {
                        self.timestep_limit.rotation_steps_limit = v
                            .trim()
                            .parse::<u64>()
                            .map_err(|e| format!("parse {k}={v:?}: {e}"))?;
                    }
                    "rotation_steps_hard_limit" => {
                        self.timestep_limit.rotation_steps_hard_limit = v
                            .trim()
                            .parse::<u64>()
                            .map_err(|e| format!("parse {k}={v:?}: {e}"))?;
                    }
                    "delta_mdot_atol" => {
                        self.timestep_limit.delta_mdot_atol =
                            parse_f64(&k, &v)?;
                    }
                    "delta_mdot_rtol" => {
                        self.timestep_limit.delta_mdot_rtol =
                            parse_f64(&k, &v)?;
                    }
                    "delta_mdot_limit" => {
                        self.timestep_limit.delta_mdot_limit =
                            parse_f64(&k, &v)?;
                    }
                    "delta_mdot_hard_limit" => {
                        self.timestep_limit.delta_mdot_hard_limit =
                            parse_f64(&k, &v)?;
                    }
                    _ => {}
                }
            }
        }
        Ok(())
    }
}

impl StarHooks for OtherPhysicsHooks {
    fn declaration(&self) -> &Declaration {
        &OTHER_PHYSICS_HOOKS_DECL
    }

    fn extra_namelists(&self) -> &'static [&'static str] {
        &[
            "other_timestep_limit",
            "other_winds",
            "overshoot_dbl_exp",
            "xtrans_mesh_factor",
        ]
    }

    fn disable_screening(&self) -> bool {
        true
    }

    fn other_overshooting_scheme(&self) -> Option<OtherOvershootRule> {
        let p = self.dbl_exp;
        Some(Arc::new(move |view| eval_overshoot_dbl_exp(view, p)))
    }

    fn other_wind(&self) -> Option<OtherWindRule> {
        let w = self.winds.clone();
        Some(Arc::new(move |view| {
            eval_other_wind(view.star, &w).map(Some)
        }))
    }

    fn other_mesh_delta_coeff_factor(
        &self,
    ) -> Option<OtherMeshDeltaFactorRule> {
        let xt = self.xtrans;
        Some(Arc::new(move |view| {
            Ok(eval_xtrans_mesh_factor(
                view.state.model_number,
                view.state,
                view.ln_p,
                view.base_factor,
                xt,
            ))
        }))
    }

    fn other_timestep_limit_full(&self) -> Option<OtherTimestepFullRule> {
        let ctl = self.timestep_limit;
        Some(Arc::new(move |view| {
            Ok(crate::other_timestep_limit::eval_other_timestep_limit(
                &ctl, view,
            ))
        }))
    }

    fn startup(&mut self, _view: &StartView<'_>) -> Result<(), String> {
        Ok(())
    }
}

/// Evaluates Battino et al. (2016) double-exponential overshooting
/// (`src/overshoot_dbl_exp/overshoot_dbl_exp.inc:35-207`).
///
/// # Errors
/// When `f`, `f0`, `f2`, `D2`, or both `D0` and `Delta0` are non-positive.
pub fn eval_overshoot_dbl_exp(
    view: &OtherOvershootView<'_>,
    p: DblExpOvershootParams,
) -> Result<(Vec<usize>, Vec<f64>, Vec<f64>), String> {
    let f = view.set.f;
    let f0 = view.set.f0;
    let f2 = p.f2;
    let d0 = view.set.d0;
    let delta0 = view.set.delta0;
    let d2 = p.d2;
    if !(f > 0.0 && f0 > 0.0 && f2 > 0.0) {
        return Err("overshoot_dbl_exp: must set f, f0, and f2 > 0".to_owned());
    }
    if !(d0 > 0.0 || delta0 > 0.0) {
        return Err("overshoot_dbl_exp: must set D0 or Delta0 > 0".to_owned());
    }
    if !(d2 > 0.0) {
        return Err("overshoot_dbl_exp: must set D2 > 0".to_owned());
    }
    let d_init = d0 + delta0 * view.d_ob;
    let dr2 = if d2 < d_init {
        f * view.hp_cb * (d_init / d2).ln() / 2.0
    } else {
        f64::MAX
    };
    let mut ks = Vec::new();
    let mut ds = Vec::new();
    let mut vcs = Vec::new();
    let nz = view.r.len();
    let walk: Vec<usize> = if view.outward {
        (0..=view.k_ob).rev().collect()
    } else {
        (view.k_ob + 1..nz).collect()
    };
    for k in walk {
        let dr = if view.outward {
            view.r[k] - view.r_ob
        } else {
            view.r_ob - view.r[k]
        };
        let factor = if dr >= dr2 {
            (-2.0 * (dr2 / (f * view.hp_cb) + (dr - dr2) / (f2 * view.hp_cb)))
                .exp()
        } else {
            (-2.0 * dr / (f * view.hp_cb)).exp()
        };
        let d_k = d_init * factor;
        let vc_k = if view.d_ob != 0.0 {
            (d0 / view.d_ob + delta0) * view.vc_ob * factor
        } else {
            0.0
        };
        ks.push(k);
        ds.push(d_k);
        vcs.push(vc_k);
        if d_k < view.d_min {
            break;
        }
    }
    Ok((ks, ds, vcs))
}

/// Evaluates `xtrans_mesh_factor.inc:37-106`.
#[must_use]
pub fn eval_xtrans_mesh_factor(
    model_number: u64,
    state: &spyres_next_engine::state::State,
    ln_p: &[f64],
    base_factor: &[f64],
    xt: XtransMeshParams,
) -> Vec<f64> {
    if !(20..=40).contains(&model_number) {
        return base_factor.to_vec();
    }
    let nz = state.n_zones();
    let mut out = vec![0.75_f64; nz];
    if xt.coef_above >= 1.0 && xt.coef_below >= 1.0 || nz < 2 {
        return out;
    }
    let ns = state.x.n_species();
    let max_sp = |k: usize| -> usize {
        (0..ns)
            .max_by(|&a, &b| state.x.get(a, k).total_cmp(&state.x.get(b, k)))
            .unwrap_or(0)
    };
    let mut m_face = vec![0.0_f64; nz];
    let mut acc = state.dm.iter().sum::<f64>() + state.inner.m;
    for k in 0..nz {
        m_face[k] = acc;
        acc -= state.dm[k];
    }
    let hp_at = |k: usize| -> f64 {
        let r = state.ln_r[k].exp();
        let rho = state.ln_rho[k].exp();
        let grav = G * m_face[k] / (r * r);
        ln_p[k].exp() / (rho * grav)
    };
    if xt.coef_below != 1.0 {
        let mut prev = max_sp(0);
        let mut k = 1;
        while k < nz {
            let jmax = max_sp(k);
            if jmax != prev {
                prev = jmax;
                let r_k = state.ln_r[k].exp();
                let r_extra = (r_k - xt.dist_below * hp_at(k)).max(0.0);
                loop {
                    if state.ln_r[k].exp() < r_extra {
                        break;
                    }
                    if xt.coef_below < out[k] {
                        out[k] = xt.coef_below;
                    }
                    if k + 1 >= nz {
                        break;
                    }
                    k += 1;
                }
            }
            k += 1;
        }
    }
    if xt.coef_above != 1.0 {
        let mut prev = max_sp(nz - 1);
        let mut k = nz - 2;
        loop {
            let jmax = max_sp(k);
            if jmax != prev {
                prev = jmax;
                let r_k = state.ln_r[k].exp();
                let r_extra = (r_k + xt.dist_above * hp_at(k)).max(0.0);
                loop {
                    if state.ln_r[k].exp() > r_extra {
                        break;
                    }
                    if xt.coef_above < out[k] {
                        out[k] = xt.coef_above;
                    }
                    if k == 0 {
                        break;
                    }
                    k -= 1;
                }
            }
            if k == 0 {
                break;
            }
            k -= 1;
        }
    }
    out
}

/// Evaluates `other_winds.inc:35-557` (`Msun yr^-1`).
///
/// # Errors
/// When `wind_scheme` is unknown or `Zbase < 0` for `Stern51`.
pub fn eval_other_wind(
    star: &WindStarInputs,
    p: &OtherWindsParams,
) -> Result<f64, String> {
    let l = star.l_surf;
    let m = star.m_surf;
    let r = star.r_surf;
    let t = star.t_surf;
    let x = star.surface_h1;
    let z = star.z_surf;
    match p.wind_scheme.as_str() {
        "Kudritzki" => {
            let w =
                eval_kuma_wind((l / L_SUN).log10(), t.log10(), m / M_SUN, x);
            Ok(w * p.kudritzki_scaling.max(1.0))
        }
        "Grafener" => {
            let scale = p.grafener_scaling.max(1.0);
            Ok(eval_grafener_wind(l, m, t, x, z) * scale)
        }
        "Stern51" => eval_stern51_wind(star, r),
        other => Err(format!("other_wind: invalid wind_scheme: <{other}>")),
    }
}

fn eval_grafener_wind(l: f64, m: f64, t_surf: f64, x: f64, z: f64) -> f64 {
    const Z_SOLAR: f64 = 0.019;
    let gamma_edd =
        10.0_f64.powf(-4.813) * (1.0 + x) * (l / L_SUN) * (M_SUN / m);
    let lg_z = (z / Z_SOLAR).log10();
    let beta = 1.727 + 0.250 * lg_z;
    let gamma0 = 0.326 - 0.301 * lg_z - 0.045 * lg_z * lg_z;
    if gamma0 > gamma_edd {
        return 0.0;
    }
    let log_mdot = 10.046 - 3.5 * t_surf.log10()
        + beta * (gamma_edd - gamma0).log10()
        + 0.42 * (l / L_SUN).log10()
        - 0.45 * x;
    10.0_f64.powf(log_mdot)
}

fn eval_stern51_wind(star: &WindStarInputs, r: f64) -> Result<f64, String> {
    let zbase = star.z_surf;
    if zbase < 0.0 {
        return Err("must set Zbase to use stern51 wind".to_owned());
    }
    let z_fe = zbase * 0.07;
    let z_cno = star.z_surf - z_fe;
    let xhs = star.surface_h1;
    let xhc = star.center_h1;
    let l = star.l_surf;
    let m = star.m_surf;
    if xhs > 0.3 {
        let znow = (0.02 * (0.5 * (z_fe / 1.32e-3) + 0.5 * (z_cno / 0.01868)))
            .clamp(0.0, 1.0);
        let mut dms = if xhc < 1.0e-6 {
            let log_md = 1.24 * (l / L_SUN).log10()
                + 0.16 * (m / M_SUN).log10()
                + 0.81 * (r / R_SUN).log10()
                - 14.016;
            10.0_f64.powf(log_md)
        } else {
            eval_kuma_wind(
                (l / L_SUN).log10(),
                star.t_surf.log10(),
                m / M_SUN,
                xhs,
            )
        };
        dms *= (znow / 0.02).powf(0.69);
        if xhs <= 0.45 {
            let z_w = zbase.max(1.0e-6);
            let dms2 = wr_hamann(l, xhs, z_w) / 10.0;
            let xxx = (xhs - 0.375) * 12.0;
            let fff = 0.25 * (2.0 - 3.0 * xxx + xxx * xxx * xxx);
            dms = ((1.0 - fff) * dms + fff * dms2).max(dms);
        }
        Ok(dms)
    } else {
        let z_w = zbase.max(1.0e-6);
        let mut dms = wr_hamann(l, xhs, z_w) / 10.0;
        if z_cno >= z_w {
            dms *= 1.0 + 19.0 * (z_cno - z_w) / (1.0 - z_w);
        }
        Ok(dms)
    }
}

fn wr_hamann(xsl: f64, xhs: f64, znow: f64) -> f64 {
    let xlogl = (xsl / L_SUN).log10();
    let logz = (znow.max(1.0e-20) / 0.02).log10();
    let xlogmd = if xlogl > 4.5 {
        1.5 * xlogl - 2.85 * xhs - 11.95 + 0.86 * logz
    } else {
        6.8 * xlogl - 2.85 * xhs - 35.8 + 0.86 * logz
    };
    10.0_f64.powf(xlogmd)
}

fn eval_kuma_wind(xlogl: f64, xlteff: f64, stmass: f64, xsurf: f64) -> f64 {
    let teff = 10.0_f64.powf(xlteff);
    let stlum = 10.0_f64.powf(xlogl);
    let ttt = (teff / 5780.0).powi(4);
    let rst = (stlum / ttt).sqrt();
    let yps = (0.98 - xsurf) / (4.0 * xsurf);
    let xihe = 2.0;
    let sig = sigmae(yps, xihe);
    let ga = gammma(stlum, stmass, sig);
    let vesckm = 617.0 * (stmass * (1.0 - ga) / rst).sqrt();
    let vesc = vesckm * 1.0e5;
    let vsound = 9.085e3
        * ((2.0 + (1.0 + xihe) * yps) / (1.0 + 4.0 * yps) * teff).sqrt();
    let vsquar = (vsound / vesc).powi(2);
    let xk = 0.085;
    let alpha = 0.657;
    let beta = 1.0;
    let delta = 0.095;
    let ucrit = uc(alpha, beta, delta, vsquar);
    let mut xx = xintap(alpha, beta, delta, ucrit);
    let vc = vaucr(vsound, vesc, alpha);
    xx += (1.0 - alpha) * vc * vc / (alpha * vesc * vesc);
    let xmdca = xmdcak(xk, alpha, stlum, stmass, yps, teff);
    xmdfc(alpha, beta, delta, xx, ucrit, rst, vesc, yps, xmdca)
}

fn cf(u: f64, alpha: f64, beta: f64) -> f64 {
    let xl = (beta + 1.0) * u - 1.0;
    let xl = xl * u / beta;
    if xl.abs() <= 1.0e-3 {
        return 1.0;
    }
    (1.0 - (1.0 - xl).powf(1.0 + alpha)) / xl / (1.0 + alpha)
}

fn qq(beta: f64, delta: f64) -> f64 {
    let b = beta.clamp(0.2, 2.5);
    let a = if b >= 1.0 {
        15.0 * (b - 1.0) + 7.5
    } else if b >= 0.7 {
        11.666_67 * (b - 0.7) + 4.0
    } else if b >= 0.5 {
        7.5 * (b - 0.5) + 2.5
    } else {
        5.28 * (b - 0.25) + 1.18
    };
    // Exact upstream formula (`other_winds.inc:401`).
    a.powf(delta - 1.0)
}

fn betcr(alpha: f64, delta: f64) -> f64 {
    if alpha <= 0.7 {
        if delta < 0.03 {
            2.0
        } else if delta < 0.055 {
            1.0
        } else if delta < 0.085 {
            0.7
        } else if delta < 0.095 {
            0.5
        } else {
            0.25
        }
    } else if delta >= 0.03 {
        if delta >= 0.095 {
            0.7
        } else if delta <= 0.055 {
            2.0
        } else {
            1.0
        }
    } else {
        2.0
    }
}

fn phicr(vsquar: f64) -> f64 {
    let vsq = vsquar.sqrt();
    let xl = 0.3 * (0.36 + vsq.log10());
    3.0 * vsq.powf(xl)
}

fn uc(alpha: f64, _beta: f64, delta: f64, vsquar: f64) -> f64 {
    let mut sigma = alpha * alpha * (1.0 - alpha) / vsquar;
    let xphi = phicr(vsquar);
    sigma /= xphi * xphi;
    let bbb = betcr(alpha, delta);
    let q = qq(bbb, delta);
    let xc_shift = -2.0 * q / (sigma * 3.0);
    let hilf = (1.46 / sigma * (alpha + 1.0) * alpha.powf(0.6)).powf(1.0 / 3.0);
    let xc = (hilf + xc_shift).max(1.03);
    1.0 / xc
}

fn vaucr(vsound: f64, vesc: f64, alpha: f64) -> f64 {
    let vsq = vsound * vsound / (vesc * vesc);
    let phi = phicr(vsq);
    let hilf = (phi / (1.0 - alpha)).sqrt();
    let h = 1.0 - (1.0 - alpha).powf(2.0 / alpha);
    vsound * hilf / h
}

fn coeff(alpha: f64, beta: f64) -> (f64, f64, f64, f64) {
    let hilfex = 1.0 / (1.0 - alpha);
    let alaaf = (1.0 / (1.0 + alpha)).powf(hilfex);
    let a0 = (1.0 + beta - alaaf) / beta;
    let a1 = a0 - alaaf;
    let b1 = alpha * hilfex / (2.0 * beta);
    let b2 = b1 * (beta + 1.0);
    (a0, a1, b1, b2)
}

fn xintap(alpha: f64, beta: f64, delta: f64, ucrit: f64) -> f64 {
    let q = qq(beta, delta);
    let (a0, a1, b1, b2) = coeff(alpha, beta);
    let bet1 = 1.0 / (1.0 + beta);
    let bet2 = bet1 * bet1;
    let bet3 = bet2 * bet1;
    let bet4 = bet3 * bet1;
    let bet5 = bet4 * bet1;
    let uc2 = ucrit * ucrit;
    let uc3 = uc2 * ucrit;
    let uc4 = uc3 * ucrit;
    let hilf = 1.0 / (1.0 - alpha);
    let x = a0 * (ucrit - bet1 + hilf * q * (uc3 - bet3) / 3.0)
        - a1 * ((uc2 - bet2) / 2.0 + hilf * q * (uc4 - bet4) / 4.0)
        + bet1
        + b1 * (bet2 / 2.0 + hilf * q * bet4 / 4.0)
        - b2 * (bet3 / 3.0 + hilf * q * bet5 / 5.0)
        + hilf * q * bet3 / 3.0;
    let g = 1.0 / (a0 - a1 * ucrit) * (1.0 / (q * uc2 + 1.0)).powf(hilf);
    let z = g * (1.0 + (2.0 / alpha * (1.0 - 1.0 / g)).sqrt());
    z * x
}

fn sigmae(yps: f64, xihe: f64) -> f64 {
    (1.0 + xihe * yps) / (1.0 + 4.0 * yps) * 0.3978
}

fn gammma(stlum: f64, stmass: f64, sig: f64) -> f64 {
    7.655e-5 * sig * stlum / stmass
}

fn vtherm(t: f64, xmue: f64) -> f64 {
    1.2848e4 * (t / xmue).sqrt()
}

fn xmdcak(
    xk: f64,
    alpha: f64,
    stlum: f64,
    stmass: f64,
    yps: f64,
    teff: f64,
) -> f64 {
    let hilfex = 1.0 / alpha;
    let hilf = (1.2762e23 * xk * stlum * 1.0e-10).powf(hilfex) * alpha
        / vtherm(teff, 1.0);
    let hiover = 1.0e10_f64.powf(hilfex);
    let sig = sigmae(yps, 2.0);
    let ga = gammma(stlum, stmass, sig);
    let hi = (sig * (1.0 - alpha) / (1.6671e27 * stmass * (1.0 - ga)))
        .powf(hilfex * (1.0 - alpha));
    hilf * hi * hiover
}

#[allow(clippy::too_many_arguments)]
fn xmdfc(
    alpha: f64,
    beta: f64,
    delta: f64,
    xint: f64,
    ucrit: f64,
    rst: f64,
    vesc: f64,
    yps: f64,
    xmdcak: f64,
) -> f64 {
    let d =
        3.928_59e1 * (1.0 + 2.0 * yps) / (1.0 + 4.0 * yps) / (rst * rst * vesc)
            * 1.0e-11
            * ((1.0 - alpha) / alpha).sqrt();
    let hiexa = 1.0 / (alpha - delta);
    let a = (d / xint.sqrt()).powf(hiexa * delta);
    let b = (cf(ucrit, alpha, beta) * (1.0 + qq(beta, delta) * ucrit * ucrit))
        .powf(hiexa);
    let c = xmdcak.powf(hiexa * alpha) * 1.586_61e-26;
    a * b * c
}

fn parse_namelist(text: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for line in text.lines() {
        let code = line.split('!').next().unwrap_or("").trim();
        if code.is_empty() || code.starts_with('&') || code.starts_with('/') {
            continue;
        }
        let Some((lhs, rhs)) = code.split_once('=') else {
            continue;
        };
        let key = lhs
            .trim()
            .split('(')
            .next()
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        let val = rhs.trim().trim_end_matches(',').trim().to_owned();
        if !key.is_empty() && !val.is_empty() {
            out.push((key, val));
        }
    }
    out
}

fn parse_f64(key: &str, raw: &str) -> Result<f64, String> {
    let norm = raw.trim().replace(['d', 'D'], "e");
    let v = norm
        .parse::<f64>()
        .map_err(|e| format!("other_physics_hooks: {key} = {raw:?}: {e}"))?;
    if !v.is_finite() {
        return Err(format!("other_physics_hooks: {key} = {v} not finite"));
    }
    Ok(v)
}

#[cfg(test)]
mod tests {
    use super::*;
    use spyres_next_engine::state::{InnerBoundary, SpeciesMajor, State};
    use spyres_next_star::overshoot::{
        BdyLoc, OvershootSet, Scheme, ZoneLoc, ZoneType,
    };

    #[test]
    fn overshoot_dbl_exp_switches_slope_at_dr2_and_stops_below_d_min() {
        let r: Vec<f64> = (0..10).map(|k| 1.0e10 - k as f64 * 1.0e8).collect();
        let set = OvershootSet {
            scheme: Scheme::Other,
            zone_type: ZoneType::Any,
            zone_loc: ZoneLoc::Any,
            bdy_loc: BdyLoc::Bottom,
            f: 0.01,
            f0: 0.004,
            d0: 0.0,
            delta0: 1.0,
        };
        let view = OtherOvershootView {
            r_cb: r[2],
            hp_cb: 1.0e10,
            k_ob: 2,
            r_ob: r[2],
            d_ob: 1.0e12,
            vc_ob: 1.0e5,
            outward: false,
            r: &r,
            set,
            d_min: 1.0e2,
        };
        let p = DblExpOvershootParams {
            f2: 0.1,
            d2: 1.0e10,
        };
        let (ks, ds, vcs) = eval_overshoot_dbl_exp(&view, p).expect("dbl_exp");
        assert!(!ks.is_empty());
        assert_eq!(ks[0], 3);
        assert!(ds[0] > 0.0 && ds[0] < view.d_ob);
        // Second exponential tail is strictly shallower than first slope.
        let single = DblExpOvershootParams {
            f2: 0.01,
            d2: 1.0e10,
        };
        let (_, ds_single, _) =
            eval_overshoot_dbl_exp(&view, single).expect("single");
        assert!(ds.last().unwrap() > ds_single.last().unwrap());
        assert!(vcs[0] > 0.0);
    }

    #[test]
    fn xtrans_mesh_factor_gates_model_number_and_refines_transition() {
        let nz = 5;
        let mut x = SpeciesMajor::zeros(2, nz);
        for k in 0..nz {
            x.set(0, k, if k < 2 { 0.8 } else { 0.2 });
            x.set(1, k, if k < 2 { 0.2 } else { 0.8 });
        }
        let state = State {
            dm: vec![1.0e30; nz],
            ln_rho: vec![0.0; nz],
            ln_t: vec![15.0; nz],
            ln_r: (0..nz).map(|k| (1.0e11 - k as f64 * 1.0e9).ln()).collect(),
            lum: vec![1.0e33; nz],
            vel: None,
            u: None,
            j_rot: None,
            x,
            age: 0.0,
            dt: 1.0,
            model_number: 25,
            inner: InnerBoundary::default(),
            fields: Vec::new(),
        };
        let base = vec![1.0; nz];
        let ln_p = vec![25.0; nz];
        // Outside 20..=40 leaves base unchanged.
        let mut out_state = state.clone();
        out_state.model_number = 10;
        assert_eq!(
            eval_xtrans_mesh_factor(
                10,
                &out_state,
                &ln_p,
                &base,
                XtransMeshParams::default()
            ),
            base
        );
        // Inside 20..=40 with default coef=1 sets uniform 0.75.
        assert_eq!(
            eval_xtrans_mesh_factor(
                25,
                &state,
                &ln_p,
                &base,
                XtransMeshParams::default()
            ),
            vec![0.75; nz]
        );
        // With coef_below < 0.75, transition cell is refined.
        let refined = eval_xtrans_mesh_factor(
            25,
            &state,
            &ln_p,
            &base,
            XtransMeshParams {
                coef_above: 1.0,
                coef_below: 0.25,
                dist_above: 0.2,
                dist_below: 0.2,
            },
        );
        assert!((refined[2] - 0.25).abs() < 1.0e-15);
    }

    #[test]
    fn other_wind_evaluates_kudritzki_and_grafener_and_rejects_unknown() {
        let star = WindStarInputs {
            l_surf: 1.0e5 * L_SUN,
            m_surf: 20.0 * M_SUN,
            r_surf: 10.0 * R_SUN,
            t_surf: 3.0e4,
            cgrav_surf: G,
            surface_h1: 0.7,
            surface_he4: 0.28,
            z_surf: 0.02,
            center_h1: 0.5,
            center_he4: 0.48,
            prev_ledd: 1.0e39,
            starting_t_center: 3.0e7,
            dt: 1.0e10,
            star_mass_msun: 20.0,
            he_core_mass_msun: 0.0,
            co_core_mass_msun: 0.0,
        };
        let w_k = eval_other_wind(&star, &OtherWindsParams::default())
            .expect("kudritzki");
        assert!(w_k > 0.0 && w_k.is_finite());
        let w_g = eval_other_wind(
            &star,
            &OtherWindsParams {
                wind_scheme: String::from("Grafener"),
                grafener_scaling: 1.0,
                ..OtherWindsParams::default()
            },
        )
        .expect("grafener");
        assert!(w_g >= 0.0 && w_g.is_finite());
        assert!(eval_other_wind(
            &star,
            &OtherWindsParams {
                wind_scheme: String::from("Unknown"),
                ..OtherWindsParams::default()
            }
        )
        .is_err());
    }

    #[test]
    fn startup_succeeds_and_wires_other_timestep_limit_full() {
        let mut hooks = OtherPhysicsHooks::default();
        let mut x = SpeciesMajor::zeros(2, 1);
        x.set(0, 0, 0.7);
        x.set(1, 0, 0.3);
        let state = State {
            dm: vec![1.0e30],
            ln_rho: vec![0.0],
            ln_t: vec![15.0],
            ln_r: vec![1.0e11_f64.ln()],
            lum: vec![1.0e33],
            vel: None,
            u: None,
            j_rot: None,
            x,
            age: 0.0,
            dt: 1.0,
            model_number: 1,
            inner: InnerBoundary::default(),
            fields: Vec::new(),
        };
        let species = spyres_next_star::species::Species::new(
            vec!["h1".into(), "he4".into()],
            vec![1.0, 4.0],
            vec![1.0, 2.0],
        )
        .expect("species");
        let report = spyres_next_star::report::Report::new(
            &state,
            &species,
            &[],
            spyres_next_star::report::ReportControls::default(),
        );
        let view = StartView {
            state: &state,
            species: &species,
            report: &report,
        };
        hooks.startup(&view).expect("startup ok");
        assert!(hooks.other_timestep_limit_full().is_some());
    }
}
