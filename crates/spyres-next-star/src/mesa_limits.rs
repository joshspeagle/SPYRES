// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA `26.4.1`'s timestep limits as the step rule (lab, `#2226`).
//!
//! Each limit gives a ratio: the change over the step divided by its limit,
//! set to `0` when at most 1 (`check_change`, `star/private/timestep.f90:
//! 732-766`). The largest ratio goes through MESA's low-pass controller
//! (`filter_dt_next`, `timestep.f90:2362-2424`), then `max_timestep_factor`
//! and `min_timestep_factor` (`timestep.f90:337-360`). The result is pushed
//! as a rail cap: a controller that proposes no step of its own then takes
//! exactly MESA's step, and the engine's own estimates only report or veto.
//!
//! Transcribed limits, with the routine each follows in `timestep.f90`:
//!
//! | control | routine |
//! | :-- | :-- |
//! | `varcontrol_target` | `check_varcontrol_limit` 2244-2291, `eval_varcontrol` 2294-2359 |
//! | `dX_div_X_limit(1:2)` (`h1`, `he4`) | `check_dX` 476-673 |
//! | `delta_dX_div_X_cntr_limit` | `check_dX_div_X_cntr` 1484-1516 |
//! | `delta_lg_XH_cntr_limit` | `check_lg_XH_cntr` 1519-1545 |
//! | `delta_lg_XHe_cntr_limit` | `check_lg_XHe_cntr` 1548-1578 |
//! | `delta_XH_cntr_limit` | `check_XH_cntr` 1728-1751 |
//! | `delta_XHe_cntr_limit` | `check_XHe_cntr` 1754-1777 |
//! | `delta_XC_cntr_limit` | `check_XC_cntr` 1780-1803 |
//! | `delta_XO_cntr_limit` | `check_XO_cntr` 1832-1855 |
//! | `delta_lgT_cntr_limit` | `check_dlgT_cntr_change` 1369-1391 |
//! | `delta_lgRho_cntr_limit` | `check_dlgRho_cntr_change` 1415-1435 |
//!
//! Not transcribed: every other limit of `do_timestep_limits`
//! (`timestep.f90:95-381`) and all hard limits. Several are on by default
//! and did not bind in the frozen runs of the lab cases (`delta_lgP/Rho/T/
//! E/R_limit`, `delta_lgL_limit`, `delta_lgTeff_limit`, `delta_lgL_He_limit`,
//! `delta_lg_XC_cntr_limit`, `delta_XNe/XSi_cntr_limit`,
//! `delta_lg_star_mass_limit`, `dX_nuc_drop_limit`, the energy-conservation
//! limits, the solver, burn and diffusion step-count limits). A case that
//! sets any of them away from its default is refused
//! ([`MesaLimitControls::set`]), never ignored.
//!
//! Two approximations, both named here so that nobody mistakes the rule
//! for an exact copy:
//! 1. `D_mix` (which cells `check_dX` skips, and the mixing boundaries) is
//!    the mixing of the try's split transport stage; MESA uses the new
//!    model's. Boundary positions are face positions (no `cz_bdy_dq`).
//! 2. `L_nuc / L_phot` in `delta_lgT_cntr_limit_only_after_near_zams` is
//!    the previous accepted step's; MESA uses the new model's.

use std::sync::{Arc, Mutex};

use spyres_next_engine::error::ConfigError;
use spyres_next_engine::state::State;
use spyres_next_engine::time::{RailLimit, TimestepLimits};
use spyres_next_engine::Component;
use spyres_next_num::{Exact, MathPolicy};

use crate::species::{C12, H1, HE4, O16};

const LN10: f64 = std::f64::consts::LN_10;
/// `Msun` in MESA `26.4.1` (`const/public/const_def.f90`), g.
const MSUN: f64 = 1.988_409_870_698_051e33;

/// The controls the transcribed limits read, with MESA `26.4.1`'s
/// defaults (`star/defaults/controls.defaults`).
/// Mirrors MESA's controls, several of them logical.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, PartialEq)]
pub struct MesaLimitControls {
    /// `varcontrol_target` (default `1d-3`).
    pub varcontrol_target: f64,
    /// `time_delta_coeff` (default 1): multiplies every change limit.
    pub time_delta_coeff: f64,
    /// `max_timestep_factor` (default 1.2).
    pub max_timestep_factor: f64,
    /// `min_timestep_factor` (default 0.8).
    pub min_timestep_factor: f64,
    /// `use_dt_low_pass_controller` (default true).
    pub use_dt_low_pass_controller: bool,
    /// `max_years_for_timestep` (default 0: none), yr.
    pub max_years_for_timestep: f64,
    /// `dX_div_X_limit(1:2)` for `h1`, `he4` (default 0.9).
    pub dx_div_x_limit: [f64; 2],
    /// `dX_div_X_limit_min_X(1:2)` (default `1d-3`).
    pub dx_div_x_limit_min_x: [f64; 2],
    /// `dX_mix_dist_limit` (default `1d-4`), Msun.
    pub dx_mix_dist_limit: f64,
    /// `delta_dX_div_X_cntr_limit`, `_min`, `_max` (defaults 0.1, -5, 0).
    pub delta_dx_div_x_cntr: (f64, f64, f64),
    /// `delta_dX_div_X_drop_only` (default false).
    pub delta_dx_div_x_drop_only: bool,
    /// `delta_lg_XH_cntr_limit`, `_min`, `_max` (defaults 0.05, -6, 0).
    pub delta_lg_xh_cntr: (f64, f64, f64),
    /// `delta_lg_XH_drop_only` (default false).
    pub delta_lg_xh_drop_only: bool,
    /// `delta_lg_XHe_cntr_limit`, `_min`, `_max` (defaults 0.1, -6, 0).
    pub delta_lg_xhe_cntr: (f64, f64, f64),
    /// `delta_lg_XHe_drop_only` (default false).
    pub delta_lg_xhe_drop_only: bool,
    /// `delta_XH_cntr_limit`, `delta_XHe_cntr_limit`, `delta_XC_cntr_limit`,
    /// `delta_XO_cntr_limit` (defaults 0.01).
    pub delta_x_cntr: [f64; 4],
    /// `delta_XH/XHe/XC/XO_drop_only` (defaults false).
    pub delta_x_drop_only: [bool; 4],
    /// `delta_lgT_cntr_limit` (default 0.01).
    pub delta_lgt_cntr_limit: f64,
    /// `delta_lgT_cntr_limit_only_after_near_zams` (default true).
    pub delta_lgt_cntr_only_after_near_zams: bool,
    /// `Lnuc_div_L_zams_limit` (default 0.9).
    pub lnuc_div_l_zams_limit: f64,
    /// `delta_lgRho_cntr_limit` (default 0.05).
    pub delta_lgrho_cntr_limit: f64,
}

impl Default for MesaLimitControls {
    fn default() -> Self {
        Self {
            varcontrol_target: 1e-3,
            time_delta_coeff: 1.0,
            max_timestep_factor: 1.2,
            min_timestep_factor: 0.8,
            use_dt_low_pass_controller: true,
            max_years_for_timestep: 0.0,
            dx_div_x_limit: [0.9, 0.9],
            dx_div_x_limit_min_x: [1e-3, 1e-3],
            dx_mix_dist_limit: 1e-4,
            delta_dx_div_x_cntr: (0.1, -5.0, 0.0),
            delta_dx_div_x_drop_only: false,
            delta_lg_xh_cntr: (0.05, -6.0, 0.0),
            delta_lg_xh_drop_only: false,
            delta_lg_xhe_cntr: (0.1, -6.0, 0.0),
            delta_lg_xhe_drop_only: false,
            delta_x_cntr: [0.01; 4],
            delta_x_drop_only: [false; 4],
            delta_lgt_cntr_limit: 0.01,
            delta_lgt_cntr_only_after_near_zams: true,
            lnuc_div_l_zams_limit: 0.9,
            delta_lgrho_cntr_limit: 0.05,
        }
    }
}

/// Timestep controls this rule does not transcribe, with MESA `26.4.1`'s
/// defaults: a case may only leave them at these values.
const UNTRANSCRIBED: &[(&str, f64)] = &[
    ("delta_lgp_limit", 1.0),
    ("delta_lgrho_limit", 1.0),
    ("delta_lgt_limit", 0.5),
    ("delta_lge_limit", 0.1),
    ("delta_lgr_limit", 0.5),
    ("delta_lgl_limit", 0.1),
    ("delta_lgteff_limit", 0.01),
    ("delta_lgl_he_limit", 0.025),
    ("delta_lgl_h_limit", -1.0),
    ("delta_lgl_z_limit", -1.0),
    ("delta_lgl_power_photo_limit", -1.0),
    ("delta_lgl_nuc_limit", -1.0),
    ("delta_lgl_nuc_cat_limit", -1.0),
    ("delta_lgt_max_limit", -1.0),
    ("delta_lgt_max_at_high_t_limit", -1.0),
    ("delta_lgp_cntr_limit", -1.0),
    ("delta_ye_hight_limit", 99.0),
    ("delta_log_eps_nuc_limit", -1.0),
    ("dx_nuc_drop_limit", 5e-2),
    ("delta_lg_xc_cntr_limit", 0.1),
    ("delta_lg_xne_cntr_limit", 1e99),
    ("delta_lg_xo_cntr_limit", 1e99),
    ("delta_lg_xsi_cntr_limit", 1e99),
    ("delta_xne_cntr_limit", 0.01),
    ("delta_xsi_cntr_limit", 0.01),
    ("delta_lg_star_mass_limit", 5e-3),
    ("delta_mdot_limit", -1.0),
    ("adjust_j_q_limit", 0.99),
    ("delta_hr_limit", -1.0),
    ("dt_div_dt_cell_collapse_limit", -1.0),
    ("dt_div_min_dr_div_cs_limit", -1.0),
    ("limit_for_rel_error_in_energy_conservation", 1e-4),
    ("hard_limit_for_rel_error_in_energy_conservation", 1e-3),
    ("solver_iters_timestep_limit", 7.0),
    ("burn_steps_limit", 10000.0),
    ("burn_steps_hard_limit", 20000.0),
    ("diffusion_steps_limit", 500.0),
    ("diffusion_steps_hard_limit", 700.0),
    ("diffusion_iters_limit", 600.0),
    ("diffusion_iters_hard_limit", 800.0),
    ("dx_nuc_drop_hard_limit", 1e99),
    ("adjust_j_q_hard_limit", 0.98),
    ("varcontrol_dt_limit_ratio_hard_max", 1e99),
    ("min_logt_for_max_timestep_factor_at_high_t", 1e99),
    ("mix_factor", 1.0),
    ("dxdt_nuc_factor", 1.0),
];

/// Untranscribed logical timestep controls and their defaults.
const UNTRANSCRIBED_FLAGS: &[(&str, bool)] = &[
    ("use_other_timestep_limit", false),
    ("set_min_d_mix", false),
];

fn parse_real(v: &str) -> Option<f64> {
    v.trim()
        .trim_end_matches(',')
        .to_ascii_lowercase()
        .replace('d', "e")
        .parse()
        .ok()
}

fn parse_flag(v: &str) -> Option<bool> {
    match v.trim().trim_end_matches(',').to_ascii_lowercase().as_str() {
        ".true." | "t" | ".t." => Some(true),
        ".false." | "f" | ".f." => Some(false),
        _ => None,
    }
}

impl MesaLimitControls {
    /// Applies one `&controls` entry `name = value` from a case's inlist.
    /// Names this rule does not read are ignored, except the timestep
    /// controls it does not transcribe, which must stay at their defaults.
    ///
    /// # Errors
    ///
    /// [`ConfigError::InvalidSetting`] for an unreadable value, a hard
    /// limit, an untranscribed limit away from its default, or any `dX`
    /// control other than `dX_div_X_limit(1:2)`, `dX_div_X_limit_min_X(1:2)`
    /// and `dX_mix_dist_limit`.
    pub fn set(&mut self, name: &str, value: &str) -> Result<(), ConfigError> {
        let n = name.trim().to_ascii_lowercase();
        let bad = |why: &str| ConfigError::InvalidSetting {
            name: "mesa_timestep_limits",
            value: format!("{n} = {value}: {why}"),
        };
        let real = || parse_real(value).ok_or_else(|| bad("not a real"));
        let flag = || parse_flag(value).ok_or_else(|| bad("not a logical"));
        let c = self;
        match n.as_str() {
            "varcontrol_target" => c.varcontrol_target = real()?,
            "time_delta_coeff" => c.time_delta_coeff = real()?,
            "max_timestep_factor" => c.max_timestep_factor = real()?,
            "min_timestep_factor" => c.min_timestep_factor = real()?,
            "use_dt_low_pass_controller" => {
                c.use_dt_low_pass_controller = flag()?;
            }
            "max_years_for_timestep" => c.max_years_for_timestep = real()?,
            "dx_div_x_limit(1)" => c.dx_div_x_limit[0] = real()?,
            "dx_div_x_limit(2)" => c.dx_div_x_limit[1] = real()?,
            "dx_div_x_limit_min_x(1)" => c.dx_div_x_limit_min_x[0] = real()?,
            "dx_div_x_limit_min_x(2)" => c.dx_div_x_limit_min_x[1] = real()?,
            "dx_mix_dist_limit" => c.dx_mix_dist_limit = real()?,
            "delta_dx_div_x_cntr_limit" => c.delta_dx_div_x_cntr.0 = real()?,
            "delta_dx_div_x_cntr_min" => c.delta_dx_div_x_cntr.1 = real()?,
            "delta_dx_div_x_cntr_max" => c.delta_dx_div_x_cntr.2 = real()?,
            "delta_dx_div_x_drop_only" => c.delta_dx_div_x_drop_only = flag()?,
            "delta_lg_xh_cntr_limit" => c.delta_lg_xh_cntr.0 = real()?,
            "delta_lg_xh_cntr_min" => c.delta_lg_xh_cntr.1 = real()?,
            "delta_lg_xh_cntr_max" => c.delta_lg_xh_cntr.2 = real()?,
            "delta_lg_xh_drop_only" => c.delta_lg_xh_drop_only = flag()?,
            "delta_lg_xhe_cntr_limit" => c.delta_lg_xhe_cntr.0 = real()?,
            "delta_lg_xhe_cntr_min" => c.delta_lg_xhe_cntr.1 = real()?,
            "delta_lg_xhe_cntr_max" => c.delta_lg_xhe_cntr.2 = real()?,
            "delta_lg_xhe_drop_only" => c.delta_lg_xhe_drop_only = flag()?,
            "delta_xh_cntr_limit" => c.delta_x_cntr[0] = real()?,
            "delta_xhe_cntr_limit" => c.delta_x_cntr[1] = real()?,
            "delta_xc_cntr_limit" => c.delta_x_cntr[2] = real()?,
            "delta_xo_cntr_limit" => c.delta_x_cntr[3] = real()?,
            "delta_xh_drop_only" => c.delta_x_drop_only[0] = flag()?,
            "delta_xhe_drop_only" => c.delta_x_drop_only[1] = flag()?,
            "delta_xc_drop_only" => c.delta_x_drop_only[2] = flag()?,
            "delta_xo_drop_only" => c.delta_x_drop_only[3] = flag()?,
            "delta_lgt_cntr_limit" => c.delta_lgt_cntr_limit = real()?,
            "delta_lgt_cntr_limit_only_after_near_zams" => {
                c.delta_lgt_cntr_only_after_near_zams = flag()?;
            }
            "lnuc_div_l_zams_limit" => c.lnuc_div_l_zams_limit = real()?,
            "delta_lgrho_cntr_limit" => c.delta_lgrho_cntr_limit = real()?,
            _ => {
                if let Some((_, d)) =
                    UNTRANSCRIBED.iter().find(|(k, _)| *k == n)
                {
                    #[allow(clippy::float_cmp)]
                    if real()? != *d {
                        return Err(bad("limit not transcribed"));
                    }
                    return Ok(());
                }
                if n.starts_with("dx_") {
                    return Err(bad("dX control not transcribed"));
                }
                if n.contains("hard_limit") && !n.starts_with("hard_limit_for")
                {
                    // Hard limits are off (-1) by default.
                    let v = real()?;
                    #[allow(clippy::float_cmp)]
                    if v != -1.0 {
                        return Err(bad("hard limits are not transcribed"));
                    }
                    return Ok(());
                }
                if let Some((_, d)) =
                    UNTRANSCRIBED_FLAGS.iter().find(|(k, _)| *k == n)
                {
                    if flag()? != *d {
                        return Err(bad("control not transcribed"));
                    }
                }
            }
        }
        Ok(())
    }
}

/// MESA's default limits as a rail cap (lab `#2226`).
#[derive(Debug, Clone, Default)]
pub struct MesaLimits {
    /// Off: no caps (the recipe default).
    pub enabled: bool,
    /// The controls, from the case's inlist.
    pub controls: MesaLimitControls,
    /// Mixed faces of the last split stage (`nz + 1`, surface first).
    pub mixed: Option<Arc<Mutex<Vec<bool>>>>,
    /// `(age, model)` of the last try's start and its `(dt, ratio)`.
    pending: Option<((f64, u64), f64, f64)>,
    /// The last accepted step's `(dt, ratio)` (`dt_old`,
    /// `dt_limit_ratio_old`).
    old: Option<(f64, f64)>,
}

impl Component for MesaLimits {
    fn name(&self) -> &'static str {
        "mesa-limits (lab)"
    }
}

/// `check_change` (`timestep.f90:732-766`) without hard limits: the ratio
/// `|delta| / (lim * coeff)`, `0` when at most 1 or when the limit is off.
#[must_use]
pub fn change(delta: f64, lim: f64, coeff: f64) -> f64 {
    let lim = lim * coeff;
    if lim <= 0.0 {
        return 0.0;
    }
    let r = delta.abs() / lim;
    if r <= 1.0 {
        0.0
    } else {
        r
    }
}

/// `eval_varcontrol` (`timestep.f90:2294-2359`) over `ln rho`, `ln T`,
/// `ln r` (MESA's hydro order, luminosity excluded), cells surface first.
/// The `k = nz-1` term that upstream computes and does not add is left
/// out here too.
#[must_use]
pub fn varcontrol(old: &State, new: &State) -> f64 {
    let nz = old.n_zones();
    if nz < 5 {
        return 0.0;
    }
    let mut sumvar = 0.0;
    let mut sumscales = 0.0;
    let mut nterms = 0usize;
    for (j, (xo, xn)) in [
        (&old.ln_rho, &new.ln_rho),
        (&old.ln_t, &new.ln_t),
        (&old.ln_r, &new.ln_r),
    ]
    .into_iter()
    .enumerate()
    {
        nterms += nz;
        let mut s = 0.0;
        // Fortran k = 3..nz-2 (1-based) is 2..=nz-3 here.
        for k in 2..=nz - 3 {
            let a: f64 = xn[k - 2..=k + 2].iter().sum();
            let b: f64 = xo[k - 2..=k + 2].iter().sum();
            s += (a - b).abs() / 5.0;
        }
        s += ((2.0 * xn[0] + xn[1]) - (2.0 * xo[0] + xo[1])).abs() / 3.0
            + ((2.0 * xn[nz - 1] + xn[nz - 2])
                - (2.0 * xo[nz - 1] + xo[nz - 2]))
                .abs()
                / 3.0;
        let a: f64 = xn[0..3].iter().sum();
        let b: f64 = xo[0..3].iter().sum();
        s += (a - b).abs() / 3.0;
        if j == 0 {
            s /= 3.0;
        }
        sumvar += s;
        sumscales += xo[0].abs().max(1.0);
    }
    #[allow(clippy::cast_precision_loss)]
    let n = nterms as f64;
    sumvar / sumscales / n
}

/// `limiter` inside `filter_dt_next` (`timestep.f90:2416-2421`).
/// Platform `atan` (the math policy has none): it shapes the step size
/// only, never state arithmetic.
#[allow(clippy::disallowed_methods)]
fn limiter(x: f64) -> f64 {
    1.0 + 10.0 * ((x - 1.0) / 10.0).atan()
}

/// `filter_dt_next` with `order = 1` (`timestep.f90:2362-2424`): the next
/// step after a step `dt` whose largest ratio is `ratio`, given the
/// previous step's `(dt_old, ratio_old)` when the low-pass controller is
/// on.
#[must_use]
pub fn filter_dt_next(dt: f64, ratio: f64, old: Option<(f64, f64)>) -> f64 {
    let r = ratio.max(1e-10);
    match old {
        Some((dt_old, r_old)) if r_old > 0.0 && dt_old > 0.0 => {
            let a = limiter(1.0 / r);
            let b = limiter(1.0 / r_old);
            dt * limiter(
                Exact::pow(a, 0.25)
                    * Exact::pow(b, 0.25)
                    * Exact::pow(dt / dt_old, -0.25),
            )
        }
        _ => dt / r,
    }
}

impl MesaLimits {
    /// A rule with the given controls and mixed-face hook.
    #[must_use]
    pub fn new(
        enabled: bool,
        controls: MesaLimitControls,
        mixed: Option<Arc<Mutex<Vec<bool>>>>,
    ) -> Self {
        Self {
            enabled,
            controls,
            mixed,
            ..Self::default()
        }
    }

    /// Every transcribed limit's ratio, named, for the try `start -> end`.
    #[must_use]
    pub fn ratios(
        &self,
        start: &State,
        end: &State,
    ) -> Vec<(&'static str, f64)> {
        let c = &self.controls;
        let k = c.time_delta_coeff;
        let ctr = end.n_zones() - 1;
        let xa = |s: &State, j: usize| s.x.get(j, ctr);
        let vc = varcontrol(start, end) / c.varcontrol_target.max(1e-99);
        let mut out = vec![("varcontrol", vc)];
        let (x_c, x_c0) = (xa(end, H1), xa(start, H1));
        let (y_c, y_c0) = (xa(end, HE4), xa(start, HE4));
        // check_lg_XH_cntr, timestep.f90:1531-1540.
        if x_c >= 1e-10 {
            let (lim, lo, hi) = c.delta_lg_xh_cntr;
            let lg = Exact::log10(x_c);
            let lg0 = Exact::log10(x_c0.max(1e-99));
            if lg <= hi && lg >= lo && !(c.delta_lg_xh_drop_only && lg >= lg0) {
                out.push(("lg_XH_cntr", change(lg - lg0, lim, k)));
            }
        }
        // check_lg_XHe_cntr, timestep.f90:1563-1573.
        if y_c >= x_c.max(1e-10) {
            let (lim, lo, hi) = c.delta_lg_xhe_cntr;
            let lg = Exact::log10(y_c);
            let lg0 = Exact::log10(y_c0.max(1e-99));
            if lg <= hi && lg >= lo && !(c.delta_lg_xhe_drop_only && lg >= lg0)
            {
                out.push(("lg_XHe_cntr", change(lg - lg0, lim, k)));
            }
        }
        // check_XH/XHe/XC/XO_cntr.
        for (i, (name, j)) in [
            ("XH_cntr", H1),
            ("XHe_cntr", HE4),
            ("XC_cntr", C12),
            ("XO_cntr", O16),
        ]
        .into_iter()
        .enumerate()
        {
            let (x, x0) = (xa(end, j), xa(start, j));
            if !(c.delta_x_drop_only[i] && x >= x0) {
                out.push((name, change(x - x0, c.delta_x_cntr[i], k)));
            }
        }
        // check_dX_div_X_cntr, timestep.f90:1494-1512: `_min`/`_max` are
        // compared with X itself upstream.
        let (lim, lo, hi) = c.delta_dx_div_x_cntr;
        let mut mx = -1.0_f64;
        for j in 0..end.x.n_species() {
            let x = xa(end, j);
            if x > hi || x < lo || x <= 0.0 {
                continue;
            }
            let dx = x - xa(start, j);
            if c.delta_dx_div_x_drop_only && dx > 0.0 {
                continue;
            }
            mx = mx.max((dx / x).abs());
        }
        if mx > 0.0 {
            out.push(("dX_div_X_cntr", change(mx, lim, k)));
        }
        // check_dlgRho_cntr_change, timestep.f90:1427.
        out.push((
            "lgRho_cntr",
            change(
                (end.ln_rho[ctr] - start.ln_rho[ctr]) / LN10,
                c.delta_lgrho_cntr_limit,
                k,
            ),
        ));
        // check_dlgT_cntr_change, timestep.f90:1379-1384.
        let skip_t = c.delta_lgt_cntr_only_after_near_zams
            && x_c > 0.1
            && crate::diag::lnuc_div_l() < c.lnuc_div_l_zams_limit;
        if !skip_t {
            out.push((
                "lgT_cntr",
                change(
                    (end.ln_t[ctr] - start.ln_t[ctr]) / LN10,
                    c.delta_lgt_cntr_limit,
                    k,
                ),
            ));
        }
        out.push(("dX_div_X", self.dx_div_x(start, end)));
        out
    }

    /// `check_dX` (`timestep.f90:476-673`) for `dX_div_X_limit(1:2)` on
    /// `h1` and `he4` with the defaults' `dX_decreases_only = .true.`: the
    /// largest relative decrease over cells with `X >= min_X`, skipping
    /// cells with a mixed face and cells within `dX_mix_dist_limit` above a
    /// mixing boundary that has another boundary above it (the
    /// `binary_search` rule, `timestep.f90:546-553`).
    fn dx_div_x(&self, start: &State, end: &State) -> f64 {
        let c = &self.controls;
        let nz = end.n_zones();
        let mixed = self
            .mixed
            .as_ref()
            .and_then(|m| m.lock().ok().map(|v| v.clone()))
            .filter(|v| v.len() == nz + 1)
            .unwrap_or_else(|| vec![false; nz + 1]);
        // Mass inside each face, face f above cell f (surface first).
        let mut m_face = vec![0.0; nz + 1];
        for f in (0..nz).rev() {
            m_face[f] = m_face[f + 1] + end.dm[f];
        }
        // Boundaries from the centre outwards (mix_info.f90:823-850).
        let mut bdy: Vec<f64> = Vec::new();
        let mut inside = mixed[nz - 1];
        for f in (1..nz - 1).rev() {
            if inside != mixed[f] {
                bdy.push(m_face[f]);
                inside = mixed[f];
            }
        }
        let dist = c.dx_mix_dist_limit * MSUN;
        let mut out = 0.0_f64;
        for (s, j) in [H1, HE4].into_iter().enumerate() {
            let lim = c.dx_div_x_limit[s] * c.time_delta_coeff;
            if lim <= 0.0 || c.dx_div_x_limit[s] >= 1.0 {
                continue;
            }
            let mut best = -1.0_f64;
            for i in 0..nz {
                if mixed[i] || mixed[i + 1] {
                    continue;
                }
                let m = m_face[i];
                let n = bdy.len();
                if n > 1 && m >= bdy[0] && m < bdy[n - 1] {
                    let b = bdy.iter().rposition(|q| *q <= m).unwrap_or(0);
                    if m - bdy[b] < dist {
                        continue;
                    }
                }
                let x = end.x.get(j, i);
                if x >= c.dx_div_x_limit_min_x[s] {
                    best = best.max((start.x.get(j, i) - x) / x);
                }
            }
            out = out.max(change(
                best.max(0.0),
                c.dx_div_x_limit[s],
                c.time_delta_coeff,
            ));
        }
        out
    }
}

impl<P: MathPolicy> TimestepLimits<P> for MesaLimits {
    fn limits(
        &mut self,
        start: &State,
        end: &State,
        dt: f64,
        caps: &mut Vec<RailLimit>,
    ) {
        if !self.enabled {
            return;
        }
        // A try from a new start means the last try was accepted: its
        // `(dt, ratio)` become `dt_old`, `dt_limit_ratio_old`
        // (evolve_support.f90:83, 103).
        let key = (start.age, start.model_number);
        if let Some((k, pdt, pr)) = self.pending {
            #[allow(clippy::float_cmp)]
            if k != key {
                self.old = Some((pdt, pr));
            }
        }
        let rs = self.ratios(start, end);
        let (name, raw) = rs.iter().copied().fold(("none", 0.0), |a, b| {
            if b.1 > a.1 {
                b
            } else {
                a
            }
        });
        let r = raw.max(1e-10);
        self.pending = Some((key, dt, r));
        let c = &self.controls;
        let old = self.old.filter(|_| c.use_dt_low_pass_controller);
        let mut next = filter_dt_next(dt, r, old);
        let mut why = name;
        if c.max_timestep_factor > 0.0 && next > c.max_timestep_factor * dt {
            next = c.max_timestep_factor * dt;
            if why == "varcontrol" {
                why = "max_increase";
            }
        }
        if c.min_timestep_factor > 0.0 && next < c.min_timestep_factor * dt {
            next = c.min_timestep_factor * dt;
            if why == "varcontrol" {
                why = "min_decrease";
            }
        }
        if c.max_years_for_timestep > 0.0 {
            next = next.min(c.max_years_for_timestep * crate::consts::YEAR);
        }
        if crate::diag::enabled() {
            let shown: Vec<String> = rs
                .iter()
                .filter(|(_, v)| *v > 0.0)
                .map(|(n, v)| format!("{n}={v:.3}"))
                .collect();
            crate::diag::set(
                "mesa",
                format!(
                    "why {why} next/dt {:.4} {}",
                    next / dt,
                    shown.join(" ")
                ),
            );
        }
        caps.push(RailLimit {
            control: "mesa_timestep_limits",
            max_dt: next,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spyres_next_engine::state::SpeciesMajor;

    fn state(ln_rho: &[f64], ln_t: &[f64], ln_r: &[f64]) -> State {
        let nz = ln_rho.len();
        State {
            dm: vec![1e30; nz],
            ln_rho: ln_rho.to_vec(),
            ln_t: ln_t.to_vec(),
            ln_r: ln_r.to_vec(),
            lum: vec![1e33; nz],
            x: SpeciesMajor::zeros(8, nz),
            ..State::default()
        }
    }

    #[test]
    fn change_is_zero_up_to_the_limit_and_the_ratio_above() {
        assert_eq!(change(0.01, 0.01, 1.0), 0.0);
        assert_eq!(change(-0.03, 0.01, 1.0), 3.0);
        // time_delta_coeff 2 doubles the limit.
        assert_eq!(change(0.03, 0.01, 2.0), 1.5);
        assert_eq!(change(5.0, -1.0, 1.0), 0.0);
    }

    #[test]
    fn varcontrol_matches_the_upstream_sum_on_six_cells() {
        // Only ln T changes, by 0.1 in cell 2 (0-based, surface first).
        // Interior windows k = 2, 3 (0-based) both contain cell 2: 2 x
        // 0.1/5; the surface 3-cell term contains it: 0.1/3; the
        // (2x0 + x1) and centre terms do not. sumterm(lnT) = 0.04 +
        // 0.0333... = 0.0733...; sumscales = max(1,|lnrho_0|=2) + max(1,
        // |lnT_0|=10) + max(1, |lnR_0|=25) = 37; nterms = 18.
        let r = [2.0; 6];
        let t0 = [10.0; 6];
        let mut t1 = t0;
        t1[2] += 0.1;
        let lr = [25.0; 6];
        let a = state(&r, &t0, &lr);
        let b = state(&r, &t1, &lr);
        let want = (0.04 + 0.1 / 3.0) / 37.0 / 18.0;
        assert!((varcontrol(&a, &b) - want).abs() < 1e-15 * want.max(1.0));
    }

    #[test]
    fn varcontrol_divides_the_density_term_by_three() {
        let t = [10.0; 6];
        let lr = [25.0; 6];
        let r0 = [2.0; 6];
        let mut r1 = r0;
        r1[2] += 0.1;
        let want = (0.04 + 0.1 / 3.0) / 3.0 / 37.0 / 18.0;
        let got = varcontrol(&state(&r0, &t, &lr), &state(&r1, &t, &lr));
        assert!((got - want).abs() < 1e-15);
    }

    #[test]
    #[allow(clippy::disallowed_methods)] // reference values only
    fn filter_is_first_order_without_history_and_low_pass_with_it() {
        assert_eq!(filter_dt_next(10.0, 2.0, None), 5.0);
        // ratio 1 now and before, equal steps: limiter(1) = 1 three times.
        assert!(
            (filter_dt_next(10.0, 1.0, Some((10.0, 1.0))) - 10.0).abs() < 1e-14
        );
        // ratio 2, previous ratio 1, equal steps: limiter(0.5) =
        // 1 + 10 atan(-0.05) = 0.500416..., to the 1/4 power = 0.841064...,
        // then limiter of that.
        let a = 1.0 + 10.0 * (-0.05_f64).atan();
        let inner = a.powf(0.25);
        let want = 10.0 * (1.0 + 10.0 * ((inner - 1.0) / 10.0).atan());
        let got = filter_dt_next(10.0, 2.0, Some((10.0, 1.0)));
        assert!((got - want).abs() < 1e-12, "{got} {want}");
    }

    #[test]
    fn centre_hydrogen_limit_fires_on_a_large_log_drop() {
        let v = [1.0; 6];
        let mut a = state(&v, &v, &v);
        let mut b = a.clone();
        a.x.set(H1, 5, 0.5);
        b.x.set(H1, 5, 0.4);
        a.x.set(HE4, 5, 0.48);
        b.x.set(HE4, 5, 0.58);
        let lim = MesaLimits::new(true, MesaLimitControls::default(), None);
        let rs = lim.ratios(&a, &b);
        let get = |n: &str| rs.iter().find(|r| r.0 == n).map(|r| r.1);
        // log10(0.4/0.5) = -0.096_910_013_008_056_4: ratio / 0.05.
        let want = 0.096_910_013_008_056_4 / 0.05;
        assert!((get("lg_XH_cntr").unwrap() - want).abs() < 1e-12);
        // XH and XHe change by 0.1: ratio 10.
        assert!((get("XH_cntr").unwrap() - 10.0).abs() < 1e-12);
        assert!((get("XHe_cntr").unwrap() - 10.0).abs() < 1e-12);
        // XHe >= XH: lg_XHe applies, log10(0.58/0.48) = 0.0822 < 0.1.
        assert_eq!(get("lg_XHe_cntr"), Some(0.0));
    }

    #[test]
    fn controls_take_transcribed_values_and_refuse_the_rest() {
        let mut c = MesaLimitControls::default();
        c.set("delta_XHe_cntr_limit", "0.02d0").unwrap();
        assert_eq!(c.delta_x_cntr[1], 0.02);
        c.set("varcontrol_target", "1d-4").unwrap();
        assert_eq!(c.varcontrol_target, 1e-4);
        c.set("use_dt_low_pass_controller", ".false.").unwrap();
        assert!(!c.use_dt_low_pass_controller);
        // An untranscribed limit at its default is fine; away from it not.
        c.set("delta_lgL_limit", "0.1d0").unwrap();
        assert!(c.set("delta_lgL_limit", "0.05d0").is_err());
        assert!(c.set("delta_XH_cntr_hard_limit", "0.1").is_err());
        assert!(c.set("delta_XH_cntr_hard_limit", "-1").is_ok());
        assert!(c.set("dX_limit(1)", "0.1").is_err());
        assert!(c.set("use_other_timestep_limit", ".true.").is_err());
        // Controls this rule does not read pass.
        c.set("mesh_delta_coeff", "0.5").unwrap();
    }
}
