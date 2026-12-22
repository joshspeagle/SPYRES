// SPDX-License-Identifier: GPL-3.0-or-later
//! Pulsational pair-instability supernova (`ppisn`) Brott wind, `mstar_dot`
//! limiter, Fabry et al. (2022) Roche distortion, escape-velocity opacity
//! override, and 22-column hydro/ejecta history [`StarExtras`] port (`#1834`).
//!
//! Ported from `tests/case_extras/star_ppisn.py`
//! (`star/test_suite/ppisn/src/run_star_extras.f90:38-1381`).

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use spyres_const::{
    AVO, CLIGHT, CRAD, DAYYER, KERG, L_SUN, M_SUN, ONE_SIXTH, PI, RSUN, SECYER,
    STANDARD_CGRAV, TWO_THIRDS,
};
use spyres_math::{exp, exp10, log, log10, pow, safe_log10};
use spyres_star::controls::read_controls::star_read_controls;
use spyres_star::io::profile::columns::resolve_star_profile_columns;
use spyres_star::io::profile::ProfileEvalExtras;
use spyres_star::io::report::summaries::StepReportContext;
use spyres_star::mesh::remove_surface_cut::do_relax_to_star_cut;
use spyres_star::micro::other_hooks::{
    OtherKapGetArgs, OtherKapGetHandle, OtherKapGetHook, OtherKapGetResult,
};
use spyres_star::state::aux_hooks::{
    OtherBeforeStructBurnMix, OtherBeforeStructBurnMixHandle,
};
use spyres_star::state::core_boundaries::{
    compute_power_categories, set_power_info,
};
use spyres_star::state::star_lib::star_write_model;
use spyres_star::state::star_lib_io::star_write_profile_info;
use spyres_star::{
    DefaultStarExtras, ExtrasDirective, StarError, StarExtras, StarModel,
};

const LOG_TERM_POWER: f64 = 5.626;
const CATEGORY_PHOTO_IDX: usize = 20; // `iphoto = 21` (1-based)

const LX_HYDRO_ON: usize = 0;
const LX_HYDRO_HAS_BEEN_ON: usize = 1;
const LX_HAVE_SAVED_GAMMA_PROF: usize = 2;
const LX_HAVE_REACHED_GAMMA_LIMIT: usize = 3;
const LX_HE_ZAMS: usize = 4;

const X_TIME_START_PULSE: usize = 0;
const X_DYN_TIME: usize = 1;
const X_GAMMA_INT_BOUND: usize = 2;
const X_TIME_SINCE_FIRST_GAMMA_ZERO: usize = 3;
const X_STAR_AGE_AT_RELAX: usize = 7;

const IX_STEPS_MET_RELAX_COND: usize = 0;
const IX_NUM_RELAXATIONS: usize = 1;
const IX_STEPS_SINCE_RELAX: usize = 2;
const IX_STEPS_SINCE_HYDRO_ON: usize = 3;

const SOURCE_LABEL: &str = "extras:ppisn";

#[inline]
fn fdiv(num: f64, den: f64) -> f64 {
    if den == 0.0 {
        f64::NAN
    } else {
        num / den
    }
}

/// Evaluates pressure-weighted `<Gamma_1 - 4/3>`
/// (`star/test_suite/ppisn/src/run_star_extras.f90:934-941, 1104-1111`).
#[must_use]
pub fn compute_gamma1_integral(
    pgas: &[f64],
    prad: &[f64],
    dm: &[f64],
    rho: &[f64],
    gamma1: &[f64],
) -> f64 {
    let mut integral_norm = 0.0;
    let mut gamma1_int = 0.0;
    let four_thirds = 4.0 / 3.0;
    for k in 0..dm.len() {
        let p_k = pgas[k] + prad[k];
        integral_norm += p_k * dm[k] / rho[k];
        // Match Fortran left-to-right evaluation.
        gamma1_int += (gamma1[k] - four_thirds) * p_k * dm[k] / rho[k];
    }
    gamma1_int / integral_norm.max(1.0e-99)
}

/// Fabry et al. (2022) Roche geometry factors returned by
/// [`eval_roche_fp_ft`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RocheFpFt {
    /// Pressure correction factor `fp`.
    pub fp: f64,
    /// Temperature correction factor `ft`.
    pub ft: f64,
    /// Derivative `dfp / daw` (zero when `w_div_wc_flag` is `false`).
    pub dfp_daw: f64,
    /// Derivative `dft / daw` (zero when `w_div_wc_flag` is `false`).
    pub dft_daw: f64,
    /// Polar radius in cm.
    pub r_polar: f64,
    /// Equatorial radius in cm.
    pub r_equatorial: f64,
}

/// Evaluates Fabry et al. (2022) Roche geometry factors
/// (`star/test_suite/ppisn/src/run_star_extras.f90:335-406`).
#[must_use]
#[allow(clippy::similar_names)]
pub fn eval_roche_fp_ft(
    aw: f64,
    r: f64,
    q_k: f64,
    u_flag: bool,
    w_div_wc_flag: bool,
) -> RocheFpFt {
    let w = aw;
    let w2 = w * w;
    let w4 = w2 * w2;
    let w6 = w4 * w2;
    let w_pow = pow(w, LOG_TERM_POWER);
    let dw_pow = if w > 0.0 {
        LOG_TERM_POWER * pow(w, LOG_TERM_POWER - 1.0)
    } else {
        0.0
    };
    let one_minus_wpow = 1.0 - w_pow;
    let w_log_term = log(one_minus_wpow);
    let dw_log_term = fdiv(-dw_pow, one_minus_wpow);

    let a_omega = 1.0 + 0.3293 * w4 - 0.4926 * w6 - 0.5560 * w_log_term;
    let da_omega =
        4.0 * 0.3293 * w * w2 - 6.0 * 0.4926 * w * w4 - 0.5560 * dw_log_term;

    let fp_num = 1.0 - TWO_THIRDS * w2 - 0.2133 * w4 - 0.1068 * w6;
    let dfp_num =
        -2.0 * TWO_THIRDS * w - 4.0 * 0.2133 * w * w2 - 6.0 * 0.1068 * w * w4;
    let ft_num = 1.0 - 0.07955 * w4 - 0.2322 * w6;
    let dft_num = -4.0 * 0.07955 * w * w2 - 6.0 * 0.2322 * w * w4;

    let mut fp_val = fp_num / a_omega;
    let dfp_val = (dfp_num * a_omega - fp_num * da_omega) / (a_omega * a_omega);
    let mut ft_val = ft_num / a_omega;
    let dft_val = (dft_num * a_omega - ft_num * da_omega) / (a_omega * a_omega);

    let re_fac = 1.0 + ONE_SIXTH * w2 - 0.005_124 * w4 + 0.06562 * w6;
    let mut r_eq = r * re_fac;
    let mut r_pol = r_eq / (1.0 + 0.5 * w2);
    r_eq = r_eq.max(r);
    r_pol = r_pol.min(r);

    let mut dfp_out = if w_div_wc_flag { dfp_val } else { 0.0 };
    let mut dft_out = if w_div_wc_flag { dft_val } else { 0.0 };
    if u_flag {
        if q_k > 0.999 {
            fp_val = 1.0;
            ft_val = 1.0;
            dfp_out = 0.0;
            dft_out = 0.0;
        } else if q_k > 0.998 {
            let alpha = 1.0 - (q_k - 0.998) / 1.0e-3;
            fp_val = fp_val * alpha + (1.0 - alpha);
            ft_val = ft_val * alpha + (1.0 - alpha);
            dfp_out *= alpha;
            dft_out *= alpha;
        }
    }

    RocheFpFt {
        fp: fp_val,
        ft: ft_val,
        dfp_daw: dfp_out,
        dft_daw: dft_out,
        r_polar: r_pol,
        r_equatorial: r_eq,
    }
}

#[derive(Debug, Clone, Default)]
struct PpisnParams {
    min_gamma_sub_43_for_hydro: f64,
    max_v_for_pulse: f64,
    q_for_dyn_ts: f64,
    num_dyn_ts_for_relax: f64,
    q_for_relax_check: f64,
    max_v_for_relax: f64,
    max_machn_for_relax: f64,
    max_lneu_for_relax: f64,
    max_lnuc_for_relax: f64,
    max_dt_before_pulse: f64,
    max_lneu_for_mass_loss: f64,
    delta_lglnuc_limit: f64,
    max_lphoto_for_lglnuc_limit: f64,
    max_lphoto_for_lglnuc_limit2: f64,
    logt_for_v_flag: f64,
    loglneu_for_v_flag: f64,
    vsurf_for_fixed_bc: f64,
    delta_lgrho_cntr_hard_limit: f64,
    num_steps_before_relax: i64,
    stop_100d_after_pulse: bool,
    in_inlist_pulses: bool,
}

#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)]
struct PpisnShared {
    lx_hydro_on: bool,
    lx_hydro_has_been_on: bool,
    lx_have_saved_gamma_prof: bool,
    lx_have_reached_gamma_limit: bool,
    lx_he_zams: bool,
    x_time_start_pulse: f64,
    x_dyn_time: f64,
    x_gamma_int_bound: f64,
    x_time_since_first_gamma_zero: f64,
    x_star_age_at_relax: f64,
    ix_steps_met_relax_cond: i32,
    ix_num_relaxations: i32,
    ix_steps_since_relax: i32,
    ix_steps_since_hydro_on: i32,
    params: PpisnParams,
    case_dir: Option<PathBuf>,
    output_dir: Option<PathBuf>,
    logs_dir: Option<PathBuf>,
    profile_output: bool,
}

impl Default for PpisnShared {
    fn default() -> Self {
        Self {
            lx_hydro_on: false,
            lx_hydro_has_been_on: false,
            lx_have_saved_gamma_prof: false,
            lx_have_reached_gamma_limit: false,
            lx_he_zams: false,
            x_time_start_pulse: -1.0,
            x_dyn_time: -1.0,
            x_gamma_int_bound: -1.0,
            x_time_since_first_gamma_zero: 0.0,
            x_star_age_at_relax: -1.0,
            ix_steps_met_relax_cond: 0,
            ix_num_relaxations: 0,
            ix_steps_since_relax: 0,
            ix_steps_since_hydro_on: 0,
            params: PpisnParams::default(),
            case_dir: None,
            output_dir: None,
            logs_dir: None,
            profile_output: true,
        }
    }
}

impl PpisnShared {
    fn sync_from_model(&mut self, model: &StarModel) {
        let sh = &model.aux.step_hist;
        self.ix_steps_met_relax_cond = sh.ixtra[IX_STEPS_MET_RELAX_COND];
        self.ix_num_relaxations = sh.ixtra[IX_NUM_RELAXATIONS];
        self.ix_steps_since_relax = sh.ixtra[IX_STEPS_SINCE_RELAX];
        self.ix_steps_since_hydro_on = sh.ixtra[IX_STEPS_SINCE_HYDRO_ON];
        self.x_time_start_pulse = sh.xtra[X_TIME_START_PULSE];
        self.x_dyn_time = sh.xtra[X_DYN_TIME];
        self.x_gamma_int_bound = sh.xtra[X_GAMMA_INT_BOUND];
        self.x_time_since_first_gamma_zero =
            sh.xtra[X_TIME_SINCE_FIRST_GAMMA_ZERO];
        self.x_star_age_at_relax = sh.xtra[X_STAR_AGE_AT_RELAX];
        self.lx_hydro_on = sh.lxtra[LX_HYDRO_ON];
        self.lx_hydro_has_been_on = sh.lxtra[LX_HYDRO_HAS_BEEN_ON];
        self.lx_have_saved_gamma_prof = sh.lxtra[LX_HAVE_SAVED_GAMMA_PROF];
        self.lx_have_reached_gamma_limit =
            sh.lxtra[LX_HAVE_REACHED_GAMMA_LIMIT];
        self.lx_he_zams = sh.lxtra[LX_HE_ZAMS];
    }

    fn write_to_model(&self, model: &mut StarModel) {
        let sh = &mut model.aux.step_hist;
        sh.ixtra[IX_STEPS_MET_RELAX_COND] = self.ix_steps_met_relax_cond;
        sh.ixtra[IX_NUM_RELAXATIONS] = self.ix_num_relaxations;
        sh.ixtra[IX_STEPS_SINCE_RELAX] = self.ix_steps_since_relax;
        sh.ixtra[IX_STEPS_SINCE_HYDRO_ON] = self.ix_steps_since_hydro_on;
        sh.xtra[X_TIME_START_PULSE] = self.x_time_start_pulse;
        sh.xtra[X_DYN_TIME] = self.x_dyn_time;
        sh.xtra[X_GAMMA_INT_BOUND] = self.x_gamma_int_bound;
        sh.xtra[X_TIME_SINCE_FIRST_GAMMA_ZERO] =
            self.x_time_since_first_gamma_zero;
        sh.xtra[X_STAR_AGE_AT_RELAX] = self.x_star_age_at_relax;
        sh.lxtra[LX_HYDRO_ON] = self.lx_hydro_on;
        sh.lxtra[LX_HYDRO_HAS_BEEN_ON] = self.lx_hydro_has_been_on;
        sh.lxtra[LX_HAVE_SAVED_GAMMA_PROF] = self.lx_have_saved_gamma_prof;
        sh.lxtra[LX_HAVE_REACHED_GAMMA_LIMIT] =
            self.lx_have_reached_gamma_limit;
        sh.lxtra[LX_HE_ZAMS] = self.lx_he_zams;
    }

    fn reset_cold(&mut self) {
        self.lx_hydro_on = false;
        self.lx_hydro_has_been_on = false;
        self.lx_have_saved_gamma_prof = false;
        self.lx_have_reached_gamma_limit = false;
        self.lx_he_zams = false;
        self.x_time_start_pulse = -1.0;
        self.x_dyn_time = -1.0;
        self.x_gamma_int_bound = -1.0;
        self.x_time_since_first_gamma_zero = 0.0;
        self.ix_steps_met_relax_cond = 0;
        self.ix_num_relaxations = 0;
        self.ix_steps_since_relax = 0;
        self.ix_steps_since_hydro_on = 0;
        self.x_star_age_at_relax = -1.0;
    }

    fn resolve_logs_path(&self, basename: &str) -> Result<PathBuf, StarError> {
        let base_dir = self
            .output_dir
            .as_deref()
            .or(self.case_dir.as_deref())
            .ok_or_else(|| {
                StarError::InvalidInput(format!(
                    "ppisn: cannot write '{basename}' before \
                     set_staged_case_dir or set_output_dir is called"
                ))
            })?;
        let logs = if let Some(ref custom) = self.logs_dir {
            if custom.is_absolute() {
                custom.clone()
            } else {
                base_dir.join(custom)
            }
        } else {
            base_dir.join("LOGS")
        };
        Ok(logs.join(basename))
    }

    fn require_case_dir(&self) -> Result<&Path, StarError> {
        self.case_dir.as_deref().ok_or_else(|| {
            StarError::InvalidInput(String::from(
                "ppisn: set_staged_case_dir must be called before reading \
                 stage inlists",
            ))
        })
    }

    fn read_stage_controls(
        &self,
        model: &mut StarModel,
        filename: &str,
    ) -> Result<(), StarError> {
        let case_dir = self.require_case_dir()?.to_path_buf();
        star_read_controls(model, &case_dir, filename)
    }

    #[allow(clippy::too_many_lines, clippy::float_cmp)]
    fn extra_history_columns(model: &StarModel) -> Vec<(String, f64)> {
        let nz = model.nz;
        let u_flag = model.controls.u_flag;
        let rot_flag = model.controls.rotation_flag;
        let i_u = model.layout.i_u;
        let nvar = model.layout.nvar_hydro;
        let xh_u = |k: usize| -> f64 {
            i_u.map_or(0.0, |slot| model.xh[k * nvar + slot])
        };
        let (max_vel, min_vel) = if u_flag && nz > 0 && i_u.is_some() {
            let mut mx = f64::NEG_INFINITY;
            let mut mn = f64::INFINITY;
            for k in 0..nz {
                let uk = xh_u(k);
                if uk > mx {
                    mx = uk;
                }
                if uk < mn {
                    mn = uk;
                }
            }
            (mx, mn)
        } else {
            (0.0, 0.0)
        };

        let sh = &model.aux.step_hist;
        let relax_count = sh.ixtra[IX_NUM_RELAXATIONS];
        let gamma_int_bound = sh.xtra[X_GAMMA_INT_BOUND];
        let yr_since_coll = sh.xtra[X_TIME_SINCE_FIRST_GAMMA_ZERO] / SECYER;

        let h1_slot = find_iso_slot(model, "h1");
        let he4_slot = find_iso_slot(model, "he4");
        let species = model.species;

        let mut log_r_098 = -100.0;
        let mut log_r_095 = -100.0;
        let mut log_r_090 = -100.0;
        let mut he_core = -100.0;
        let mut co_core = 0.0;
        let log_r_100 = if nz > 0 {
            log10(model.r[0] / RSUN)
        } else {
            -100.0
        };
        for k in 0..nz {
            let q_k = model.q[k];
            if q_k < 0.98 && log_r_098 == -100.0 {
                log_r_098 = log10(model.r[k] / RSUN);
            } else if q_k < 0.95 && log_r_095 == -100.0 {
                log_r_095 = log10(model.r[k] / RSUN);
            } else if q_k < 0.9 && log_r_090 == -100.0 {
                log_r_090 = log10(model.r[k] / RSUN);
            }
            let x_k = h1_slot.map_or(0.0, |j| model.xa[k * species + j]);
            let y_k = he4_slot.map_or(0.0, |j| model.xa[k * species + j]);
            if he_core < 0.0 && x_k < 0.01 {
                he_core = model.m[k] / M_SUN;
            }
            if co_core <= 0.0 && y_k < 0.01 {
                co_core = model.m[k] / M_SUN;
            }
        }

        let mut k_1 = 1_usize;
        if u_flag && i_u.is_some() {
            let mut k_scan = 0_usize;
            for idx_1 in (1..=nz).rev() {
                let i = idx_1 - 1;
                let v_esc =
                    (2.0 * model.cgrav[i] * model.m[i] / model.r[i]).sqrt();
                if xh_u(i) > v_esc {
                    k_scan = idx_1;
                    break;
                }
            }
            k_1 = if k_scan == 0 { 1 } else { k_scan };
        }

        let (total_j, total_j_bel) = if rot_flag {
            let mut tj = 0.0;
            for i in 0..nz {
                tj += model.dm_bar[i] * model.j_rot[i];
            }
            let mut tjb = 0.0;
            for i in (k_1.saturating_sub(1))..nz {
                tjb += model.dm_bar[i] * model.j_rot[i];
            }
            (tj, tjb)
        } else {
            (0.0, 0.0)
        };

        let k0_idx = k_1.saturating_sub(1).min(nz.saturating_sub(1));
        let (log_r_vesc, m_below_vesc, q_vesc) = if nz > 0 {
            (
                log10(model.r[k0_idx] / RSUN),
                model.m[k0_idx] / M_SUN,
                model.q[k0_idx],
            )
        } else {
            (-100.0, 0.0, 1.0)
        };
        let mut log_r_vesc_098 = -100.0;
        let mut log_r_vesc_095 = -100.0;
        let mut log_r_vesc_090 = -100.0;
        for i in k0_idx..nz {
            let ratio = fdiv(model.q[i], q_vesc);
            if ratio < 0.98 && log_r_vesc_098 == -100.0 {
                log_r_vesc_098 = log10(model.r[i] / RSUN);
            } else if ratio < 0.95 && log_r_vesc_095 == -100.0 {
                log_r_vesc_095 = log10(model.r[i] / RSUN);
            } else if ratio < 0.9 && log_r_vesc_090 == -100.0 {
                log_r_vesc_090 = log10(model.r[i] / RSUN);
            }
        }

        let mut u_ejecta = 0.0;
        let mut t_ejecta = 0.0;
        let mut omega_ejecta = 0.0;
        if k_1 > 1 {
            for i in 0..k_1.min(nz) {
                let dm_i = model.dm[i];
                u_ejecta += dm_i * model.energy[i];
                if u_flag && i_u.is_some() {
                    let u_i = xh_u(i);
                    t_ejecta += 0.5 * dm_i * u_i * u_i;
                }
                omega_ejecta -=
                    model.dm_bar[i] * model.cgrav[i] * model.m[i] / model.r[i];
            }
        }

        vec![
            (String::from("relax_count"), f64::from(relax_count)),
            (String::from("log_R_098"), log_r_098),
            (String::from("log_R_095"), log_r_095),
            (String::from("log_R_090"), log_r_090),
            (String::from("helium_core_mass"), he_core),
            (String::from("co_core_mass"), co_core),
            (String::from("log_R_100"), log_r_100),
            (String::from("log_R_vesc"), log_r_vesc),
            (String::from("log_R_vesc_098"), log_r_vesc_098),
            (String::from("log_R_vesc_095"), log_r_vesc_095),
            (String::from("log_R_vesc_090"), log_r_vesc_090),
            (String::from("M_below_vesc"), m_below_vesc),
            (String::from("u_flag"), if u_flag { 1.0 } else { 0.0 }),
            (String::from("U_ejecta"), u_ejecta),
            (String::from("T_ejecta"), t_ejecta),
            (String::from("Omega_ejecta"), omega_ejecta),
            (String::from("gamma_integral"), gamma_int_bound),
            (String::from("max_velocity"), max_vel),
            (String::from("min_velocity"), min_vel),
            (String::from("yr_since_coll"), yr_since_coll),
            (String::from("total_J"), total_j),
            (String::from("total_J_bel_vesc"), total_j_bel),
        ]
    }

    fn extra_profile_columns(model: &StarModel) -> Vec<(String, Vec<f64>)> {
        let nz = model.nz;
        let u_flag = model.controls.u_flag;
        let rot_flag = model.controls.rotation_flag;
        let mut spin = vec![0.0; nz];
        let mut j_inside = 0.0;
        if rot_flag {
            for k in (0..nz).rev() {
                j_inside += model.j_rot[k] * model.dm_bar[k];
                let m_k = model.m[k];
                spin[k] = fdiv(j_inside * CLIGHT, (m_k * m_k) * STANDARD_CGRAV);
            }
        }
        if !u_flag {
            return vec![(String::from("spin_parameter"), spin)];
        }

        let i_u = model.layout.i_u;
        let nvar = model.layout.nvar_hydro;
        let mut vesc = vec![0.0; nz];
        let mut v_div_vesc = vec![0.0; nz];
        let mut grav_e = vec![0.0; nz];
        let mut kin_e = vec![0.0; nz];
        let mut therm_e = vec![0.0; nz];
        let mut tot_e = vec![0.0; nz];
        let mut vc_col = vec![0.0; nz];
        let gas_fac = TWO_THIRDS * AVO * KERG;
        for k in (0..nz).rev() {
            let c_k = model.cgrav[k];
            let m_k = model.m[k];
            let r_k = model.r[k];
            let u_k = i_u.map_or(0.0, |slot| model.xh[k * nvar + slot]);
            let t_k = model.t[k];
            let rho_k = model.rho[k];
            vesc[k] = (2.0 * c_k * m_k / r_k).sqrt();
            v_div_vesc[k] = fdiv(u_k, vesc[k]);
            grav_e[k] = -c_k * m_k / r_k;
            kin_e[k] = 0.5 * u_k * u_k;
            let t4 = t_k * t_k * t_k * t_k;
            therm_e[k] =
                gas_fac * t_k / (2.0 * model.mu[k] * rho_k) + CRAD * t4 / rho_k;
            tot_e[k] = grav_e[k] + kin_e[k] + therm_e[k];
            vc_col[k] = model.mlt_vc[k];
        }
        vec![
            (String::from("vesc"), vesc),
            (String::from("v_div_vesc"), v_div_vesc),
            (String::from("specific_grav_e"), grav_e),
            (String::from("specific_kin_e"), kin_e),
            (String::from("specific_thermal_e"), therm_e),
            (String::from("total_specific_e"), tot_e),
            (String::from("mlt_vc"), vc_col),
            (String::from("spin_parameter"), spin),
        ]
    }

    fn write_profile_artifact(
        &self,
        model: &StarModel,
        basename: &str,
    ) -> Result<(), StarError> {
        if !self.profile_output {
            return Ok(());
        }
        let path = self.resolve_logs_path(basename)?;
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| {
                StarError::IoError(format!(
                    "ppisn: create '{}': {e}",
                    parent.display()
                ))
            })?;
        }
        let specs =
            resolve_star_profile_columns(model, self.case_dir.as_deref())?;
        let ctx = StepReportContext::compute(model)?;
        let extra_cols = Self::extra_profile_columns(model);
        star_write_profile_info(
            model,
            &path,
            &specs,
            &ctx,
            &[],
            &extra_cols,
            &ProfileEvalExtras::default(),
        )
    }

    fn write_model_artifact(
        &self,
        model: &StarModel,
        basename: &str,
    ) -> Result<(), StarError> {
        let path = self.resolve_logs_path(basename)?;
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| {
                StarError::IoError(format!(
                    "ppisn: create '{}': {e}",
                    parent.display()
                ))
            })?;
        }
        star_write_model(model, &path)
    }

    fn apply_before_struct_burn_mix(
        &self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        let p = self.params.clone();
        let nz = model.nz;
        let vsurf = 1.0e5 * p.vsurf_for_fixed_bc;
        if model.controls.u_flag {
            self.read_stage_controls(model, "inlist_hydro_on")?;
            let max_ts = if self.x_time_start_pulse > 0.0 {
                1.0e99
            } else {
                p.max_dt_before_pulse
            };
            let mut surface_u = 0.0;
            if let Some(i_u) = model.layout.i_u {
                let nvar = model.layout.nvar_hydro;
                for k in 0..nz {
                    let idx = k * nvar + i_u;
                    let clamped = model.xh[idx].min(vsurf);
                    model.xh[idx] = clamped;
                    // Mirror `s% u(k) = s% xh(s% i_u, k)`
                    // (`star/test_suite/ppisn/src/run_star_extras.f90:1262-1263`).
                    model.u[k] = clamped;
                }
                if nz > 0 {
                    surface_u = model.xh[i_u];
                }
            }
            model.apply_extras_controls_diff(SOURCE_LABEL, |c| {
                c.ts_stop.max_timestep = max_ts;
                if surface_u >= vsurf {
                    c.use_fixed_vsurf_outer_bc = true;
                    c.use_momentum_outer_bc = false;
                    c.fixed_vsurf = vsurf;
                } else {
                    c.use_fixed_vsurf_outer_bc = false;
                    c.use_momentum_outer_bc = true;
                }
            });
        } else {
            model.apply_extras_controls_diff(SOURCE_LABEL, |c| {
                c.ts_stop.max_timestep = 1.0e99;
            });
            self.read_stage_controls(model, "inlist_hydro_off")?;
        }

        set_power_info(model)?;
        let powers = compute_power_categories(model)?;
        let power_photo = powers.l_by_category_lsun[CATEGORY_PHOTO_IDX];
        let lg_photo = safe_log10(power_photo.abs());
        let lim = p.delta_lglnuc_limit;
        let lg_neu = safe_log10(powers.power_neutrinos);
        let disable_wind = self.ix_steps_since_relax < 50
            || lg_neu > p.max_lneu_for_mass_loss
            || model.controls.u_flag;
        // Upstream compares T (K) directly against 9.8 (#952); keep exact check.
        let max_t = model
            .t
            .iter()
            .take(nz)
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let steps_since_relax = self.ix_steps_since_relax;

        model.apply_extras_controls_diff(SOURCE_LABEL, |c| {
            if lg_photo > p.max_lphoto_for_lglnuc_limit2 {
                c.ts_stop.delta_lgl_nuc_limit = -1.0;
                c.ts_stop.delta_lgl_nuc_hard_limit = -1.0;
                c.ts_stop.delta_lgl_power_photo_limit = -1.0;
                c.ts_stop.delta_lgl_power_photo_hard_limit = -1.0;
            } else {
                if steps_since_relax == 0
                    || lg_photo > p.max_lphoto_for_lglnuc_limit
                {
                    c.ts_stop.delta_lgl_nuc_limit = -1.0;
                    c.ts_stop.delta_lgl_nuc_hard_limit = -1.0;
                } else {
                    c.ts_stop.delta_lgl_nuc_limit = lim;
                    c.ts_stop.delta_lgl_nuc_hard_limit = 2.0 * lim;
                }
                if lg_photo > p.max_lphoto_for_lglnuc_limit {
                    c.ts_stop.delta_lgl_power_photo_limit = lim;
                    c.ts_stop.delta_lgl_power_photo_hard_limit = 2.0 * lim;
                } else {
                    c.ts_stop.delta_lgl_power_photo_limit = -1.0;
                    c.ts_stop.delta_lgl_power_photo_hard_limit = -1.0;
                }
            }
            c.use_other_wind = !disable_wind;
            c.ts_stop.delta_lgrho_cntr_hard_limit = if max_t > 9.8 {
                -1.0
            } else {
                p.delta_lgrho_cntr_hard_limit
            };
            c.use_other_before_struct_burn_mix = true;
        });
        if disable_wind {
            model.aux.step_hist.was_in_implicit_wind_limit = false;
        }
        Ok(())
    }
}

fn find_iso_slot(model: &StarModel, name: &str) -> Option<usize> {
    model
        .iso_names
        .iter()
        .position(|iso| iso.eq_ignore_ascii_case(name))
}

struct PpisnBeforeStructBurnMix {
    shared: Arc<Mutex<PpisnShared>>,
}

impl OtherBeforeStructBurnMix for PpisnBeforeStructBurnMix {
    fn call(
        &self,
        model: &mut StarModel,
        _dt: f64,
    ) -> Result<ExtrasDirective, StarError> {
        let guard = self.shared.lock().map_err(|_| {
            StarError::InvalidInput(String::from("ppisn: poisoned state mutex"))
        })?;
        guard.apply_before_struct_burn_mix(model)?;
        Ok(ExtrasDirective::KeepGoing)
    }
}

struct PpisnOtherKapGet;

impl OtherKapGetHook for PpisnOtherKapGet {
    fn other_kap_get(
        &self,
        args: &OtherKapGetArgs<'_>,
    ) -> Result<OtherKapGetResult, StarError> {
        let model = args.model;
        // Upstream overrides opacity only in the surface cell (`k == 1`;
        // `star/test_suite/ppisn/src/run_star_extras.f90:462`).
        if args.k == 1 && model.controls.u_flag && model.nz > 0 {
            let (velocity, radius) = if model.aux.solver_iter > 0 {
                let r_start_1 = model.ln_r_start.first().map(|&l| exp(l));
                let u_start_1 = model
                    .layout
                    .i_u
                    .and_then(|slot| model.xh_start.get(slot).copied());
                match (r_start_1, u_start_1) {
                    (Some(r), Some(u)) => (u, r),
                    _ => {
                        return Err(StarError::InvalidInput(String::from(
                            "ppisn other_kap_get: solver_iter > 0 but the star \
                             has no start-of-step state (ln_r_start, xh_start)",
                        )));
                    }
                }
            } else {
                let u_1 = model
                    .layout
                    .i_u
                    .and_then(|slot| model.xh.get(slot).copied())
                    .unwrap_or(0.0);
                (u_1, model.r[0])
            };
            let v_esc = (2.0 * model.cgrav[0] * model.m[0] / radius).sqrt();
            if velocity > v_esc {
                let x_1 = model.xh_mass.first().copied().unwrap_or(0.0);
                let kap = 0.2 * (1.0 + x_1);
                // Upstream leaves `kap_fracs` unset here; caller local holds
                // NaN (#953).
                return Ok(OtherKapGetResult {
                    kap_fracs: [f64::NAN; 4],
                    kap,
                    dlnkap_dlnrho: 0.0,
                    dlnkap_dlnt: 0.0,
                    dlnkap_dxa: vec![0.0; args.xa.len()],
                });
            }
        }
        args.kap_get()
    }
}

/// [`StarExtras`] implementation for `star/ppisn`.
#[derive(Debug, Default)]
pub struct PpisnExtras {
    shared: Arc<Mutex<PpisnShared>>,
}

impl PpisnExtras {
    /// Constructs a fresh `star/ppisn` extras handler.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn lock(
        &self,
    ) -> Result<std::sync::MutexGuard<'_, PpisnShared>, StarError> {
        self.shared.lock().map_err(|_| {
            StarError::InvalidInput(String::from("ppisn: poisoned state mutex"))
        })
    }

    /// Runs `extras_start_step` returning [`StarError`] directly for callers
    /// and tests that want structured error values.
    ///
    /// # Errors
    /// Propagates missing `set_staged_case_dir`, the helium-ZAMS
    /// `relax_uniform_omega(kind_of_relax = 1)` API gap, or `q_for_dyn_ts`
    /// bounds errors (`#169`).
    #[allow(clippy::too_many_lines, clippy::float_cmp)]
    fn run_start_step(
        &mut self,
        model: &mut StarModel,
    ) -> Result<ExtrasDirective, StarError> {
        let mut s = self.lock()?;
        s.sync_from_model(model);
        model.apply_extras_controls_diff(SOURCE_LABEL, |c| {
            c.use_other_before_struct_burn_mix = true;
        });
        set_power_info(model)?;
        let powers = compute_power_categories(model)?;
        let center_he4 = find_iso_slot(model, "he4")
            .and_then(|j| {
                model
                    .nz
                    .checked_sub(1)
                    .map(|k| model.xa[k * model.species + j])
            })
            .unwrap_or(0.0);

        if !s.params.in_inlist_pulses
            && !s.lx_he_zams
            && model.job.change_rotation_flag
            && model.job.new_rotation_flag
            && model.nz > 0
        {
            let lburn_div_lsurf =
                (powers.power_nuc_burn * L_SUN / model.lum[0]).abs();
            if lburn_div_lsurf > 0.0
                && log10(lburn_div_lsurf).abs() < 0.01
                && (model.star_age > 1.0e3 || center_he4 < 0.98)
            {
                return Err(StarError::InvalidInput(String::from(
                    "ppisn extras_start_step: helium-ZAMS \
                     relax_uniform_omega(kind_of_relax = 1) requires \
                     RelaxOmegaKind::NewOmegaDivOmegaCrit, which is \
                     pub(crate) in crates/spyres-star/src/init/relax_driver.rs:\
                     779-882 and not exposed by \
                     spyres_star::relax_uniform_omega",
                )));
            }
        }

        if !s.lx_hydro_has_been_on {
            model.aux.cumulative_energy_error = 0.0;
            model.aux.step_hist.cumulative_extra_heating = 0.0;
        }
        let nz = model.nz;
        let u_flag = model.controls.u_flag;
        let i_u = model.layout.i_u;
        let nvar = model.layout.nvar_hydro;
        let mut k = 0_usize;
        if u_flag && nz > 1 && i_u.is_some() {
            let slot = i_u.unwrap_or(0);
            for kk in (1..nz).rev() {
                let i = kk - 1;
                let v_esc =
                    (2.0 * model.cgrav[i] * model.m[i] / model.r[i]).sqrt();
                if model.xh[i * nvar + slot] > v_esc {
                    k = kk;
                    break;
                }
            }
            if k > 0 && k < nz {
                k += 1;
            }
        }
        s.x_gamma_int_bound = -1.0;
        model.apply_extras_controls_diff(SOURCE_LABEL, |c| {
            c.output.profile_interval = 100;
        });

        let mut just_did_relax = false;
        if u_flag && k > 0 && s.x_time_start_pulse > 0.0 && i_u.is_some() {
            let slot = i_u.unwrap_or(0);
            let mut avg_v_div_vesc = 0.0;
            let mut energy_removed_layers = 0.0;
            for k0 in 1..=k {
                let i = k0 - 1;
                let dm_i = model.dm[i];
                let u_i = model.xh[i * nvar + slot];
                let g_i = model.cgrav[i];
                avg_v_div_vesc +=
                    dm_i * u_i / (2.0 * g_i * model.m[i] / model.r[i]).sqrt();
                energy_removed_layers += 0.5 * dm_i * u_i * u_i
                    - dm_i * g_i * model.m[i] / model.r[i]
                    + model.energy[i] * dm_i;
            }
            if energy_removed_layers > 0.0 {
                for k0 in (k + 1)..=nz {
                    let i = k0 - 1;
                    let u_i = model.xh[i * nvar + slot];
                    let g_i = model.cgrav[i];
                    let denergy = 0.5 * u_i * u_i
                        - g_i * model.m[i] / model.r[i]
                        + model.energy[i];
                    if denergy < 0.0 {
                        k = k0 - 1;
                        break;
                    }
                    energy_removed_layers += denergy * model.dm[i];
                    avg_v_div_vesc += model.dm[i] * u_i
                        / (2.0 * g_i * model.m[i] / model.r[i]).sqrt();
                }
            }
            let _ = avg_v_div_vesc / (model.m[0] - model.m[k - 1]);

            let g_int = compute_gamma1_integral(
                &model.pgas[(k - 1)..nz],
                &model.prad[(k - 1)..nz],
                &model.dm[(k - 1)..nz],
                &model.rho[(k - 1)..nz],
                &model.gamma1[(k - 1)..nz],
            );
            s.x_gamma_int_bound = g_int;

            for k1 in 1..=nz {
                if model.q[k1 - 1] < 0.9 {
                    let u_k1 = model.xh[(k1 - 1) * nvar + slot];
                    let u_0 = model.xh[slot];
                    let interval = if (u_k1 > 5.0e7 && u_0 < 5.0e7)
                        || (s.ix_num_relaxations == 0
                            && g_int < 0.0
                            && u_0 < 5.0e7)
                    {
                        10
                    } else {
                        100
                    };
                    model.apply_extras_controls_diff(SOURCE_LABEL, |c| {
                        c.output.profile_interval = interval;
                    });
                    break;
                }
            }

            let mut k0 = nz + 1;
            for kk in k..=nz {
                if model.q[kk - 1] < s.params.q_for_relax_check * model.q[k - 1]
                {
                    k0 = kk;
                    break;
                }
            }
            let mut max_v = f64::NEG_INFINITY;
            let mut max_mach = f64::NEG_INFINITY;
            for kk in k0..=nz {
                let i = kk - 1;
                let au = model.xh[i * nvar + slot].abs();
                if au > max_v {
                    max_v = au;
                }
                let mc = au / model.csound[i];
                if mc > max_mach {
                    max_mach = mc;
                }
            }

            if model.q[k - 1] > 1.0e-3 {
                let cur_powers = compute_power_categories(model)?;
                let ok = s.lx_hydro_on
                    && s.x_time_start_pulse > 0.0
                    && model.time_sec
                        > s.x_time_start_pulse
                            + s.x_dyn_time * s.params.num_dyn_ts_for_relax
                    && max_v / 1.0e5 < s.params.max_v_for_relax
                    && max_mach < s.params.max_machn_for_relax
                    && g_int > s.params.min_gamma_sub_43_for_hydro
                    && log10(cur_powers.power_neutrinos)
                        < s.params.max_lneu_for_relax
                    && log10(cur_powers.power_nuc_burn)
                        < s.params.max_lnuc_for_relax
                    && energy_removed_layers > 0.0;
                if ok {
                    s.ix_steps_met_relax_cond += 1;
                } else {
                    s.ix_steps_met_relax_cond = 0;
                }
            } else {
                let mut k_esc = 0_usize;
                for kk in (1..=k).rev() {
                    let i = kk - 1;
                    let v_esc =
                        (2.0 * model.cgrav[i] * model.m[i] / model.r[i]).sqrt();
                    if model.xh[i * nvar + slot] < v_esc {
                        k_esc = kk;
                        break;
                    }
                }
                if k_esc == 0 {
                    s.write_to_model(model);
                    s.write_profile_artifact(model, "pisn_prof.data")?;
                    // `star/test_suite/ppisn/src/run_star_extras.f90:1014-1020`
                    // leaves `s% termination_code` unset (`0`), allowing
                    // termination saves.
                    return Ok(ExtrasDirective::Terminate(String::new()));
                }
            }

            if i64::from(s.ix_steps_met_relax_cond)
                >= s.params.num_steps_before_relax
                && model.q[k - 1] > 1.0e-3
            {
                let n = s.ix_num_relaxations + 1;
                s.ix_num_relaxations = n;
                s.x_star_age_at_relax = model.star_age;
                s.write_to_model(model);
                s.write_profile_artifact(
                    model,
                    &format!("prerelax_prof{n:03}.data"),
                )?;
                s.lx_hydro_on = false;
                s.lx_have_saved_gamma_prof = false;
                s.ix_steps_since_relax = 0;
                let saved_max_center_cell_dq =
                    model.controls.mix_wind.max_center_cell_dq;
                let saved_dt = model.dt;
                let saved_dt_next = model.dt_next;
                let new_max_center_dq = model.dq[nz - 1];
                s.write_to_model(model);
                model.apply_extras_controls_diff(SOURCE_LABEL, |c| {
                    c.mix_wind.max_center_cell_dq = new_max_center_dq;
                });
                s.read_stage_controls(model, "inlist_hydro_off")?;
                model.set_u_flag(false)?;
                s.apply_before_struct_burn_mix(model)?;
                let saved_max_years = model.controls.max_years_for_timestep;
                model.apply_extras_controls_diff(SOURCE_LABEL, |c| {
                    c.max_years_for_timestep = 1.0;
                    c.ts_stop.delta_lgl_nuc_limit = -1.0;
                    c.ts_stop.delta_lgl_nuc_hard_limit = -1.0;
                    c.use_other_before_struct_burn_mix = false;
                });
                model.aux.step_hist.timestep_hold = 0;
                let search_dir = s.case_dir.clone();
                do_relax_to_star_cut(
                    model,
                    k,
                    true,
                    true,
                    true,
                    search_dir.as_deref(),
                    &mut DefaultStarExtras,
                )?;
                model.apply_extras_controls_diff(SOURCE_LABEL, |c| {
                    c.max_years_for_timestep = saved_max_years;
                    c.output.photo_interval = 100;
                    c.mix_wind.max_center_cell_dq = saved_max_center_cell_dq;
                });
                model.dt_next = saved_dt_next.min(1.0e2);
                model.dt = saved_dt.min(1.0e2);
                s.ix_steps_met_relax_cond = 0;
                s.write_to_model(model);
                s.write_profile_artifact(
                    model,
                    &format!("postrelax_prof{n:03}.data"),
                )?;
                s.write_model_artifact(
                    model,
                    &format!("postrelax_model{n:03}.mod"),
                )?;
                // Re-enable after saving postrelax artifacts
                // (`star/test_suite/ppisn/src/run_star_extras.f90:1095-1099`).
                model.apply_extras_controls_diff(SOURCE_LABEL, |c| {
                    c.use_other_before_struct_burn_mix = true;
                });
                just_did_relax = true;
            }
        }

        // Refresh `nz` because `do_relax_to_star_cut` shrinks `model.nz`.
        let nz_now = model.nz;
        let gamma1_integral = compute_gamma1_integral(
            &model.pgas[..nz_now],
            &model.prad[..nz_now],
            &model.dm[..nz_now],
            &model.rho[..nz_now],
            &model.gamma1[..nz_now],
        );
        if s.x_gamma_int_bound == -1.0 {
            s.x_gamma_int_bound = gamma1_integral;
        }
        if gamma1_integral < 0.0 && !s.lx_have_saved_gamma_prof {
            s.lx_have_saved_gamma_prof = true;
            s.write_to_model(model);
            let n = s.ix_num_relaxations + 1;
            s.write_profile_artifact(
                model,
                &format!("gamma1_prof{n:03}.data"),
            )?;
        }
        if just_did_relax {
            s.write_to_model(model);
            return Ok(ExtrasDirective::KeepGoing);
        }

        if s.ix_steps_since_relax > 10
            && !s.lx_hydro_on
            && gamma1_integral < s.params.min_gamma_sub_43_for_hydro
        {
            let n = s.ix_num_relaxations + 1;
            s.read_stage_controls(model, "inlist_hydro_on")?;
            s.read_stage_controls(model, "inlist_after_first_pulse")?;
            model.dt_next = model.dt_next.min(1.0e2);
            model.dt = model.dt.min(1.0e2);
            model.aux.step_hist.was_in_implicit_wind_limit = false;
            s.write_profile_artifact(
                model,
                &format!("prehydro_prof{n:03}.data"),
            )?;
            s.write_model_artifact(
                model,
                &format!("prehydro_model{n:03}.mod"),
            )?;
            model.set_v_flag(false)?;
            model.set_u_flag(true)?;
            if let Some(slot) = model.layout.i_u {
                let nvar = model.layout.nvar_hydro;
                for kk in 0..model.nz {
                    model.xh[kk * nvar + slot] = 0.0;
                    // Mirror `xh_u` update (`extras_updates_py.rs:492-495`)
                    // so `model.u` matches `model.xh` before remesh/solve.
                    model.u[kk] = 0.0;
                }
            }
            model.generations = 1;
            s.lx_hydro_on = true;
            s.lx_hydro_has_been_on = true;
            s.x_time_start_pulse = -1.0;
            s.ix_steps_since_hydro_on = 0;
        }

        let mut k0 = model.nz + 1;
        for kk in 1..=model.nz {
            if model.q[kk - 1] < s.params.q_for_relax_check {
                k0 = kk;
                break;
            }
        }
        if s.lx_hydro_on && s.x_time_start_pulse < 0.0 {
            let max_u = if let Some(slot) = model.layout.i_u {
                let nvar = model.layout.nvar_hydro;
                let mut mx = f64::NEG_INFINITY;
                for kk in k0..=model.nz {
                    let v = model.xh[(kk - 1) * nvar + slot].abs();
                    if v > mx {
                        mx = v;
                    }
                }
                mx
            } else {
                f64::NEG_INFINITY
            };
            if max_u / 1.0e5 > s.params.max_v_for_pulse
                || gamma1_integral < 1.0e-3
            {
                let mut core_mass = model.m[0];
                if model.aux.step_hist.co_core_mass > 0.0 {
                    core_mass = model.aux.step_hist.co_core_mass * M_SUN;
                } else if model.aux.step_hist.he_core_mass > 0.0 {
                    core_mass = model.aux.step_hist.he_core_mass * M_SUN;
                }
                let mut kk_dyn = model.nz + 1;
                for kk in 1..=model.nz {
                    if model.m[kk - 1] / core_mass < s.params.q_for_dyn_ts {
                        kk_dyn = kk;
                        break;
                    }
                }
                if kk_dyn > model.nz {
                    return Err(StarError::InvalidInput(String::from(
                        "ppisn extras_start_step: no cell has m/core_mass < \
                         q_for_dyn_ts, and upstream then reads m(nz+1) and \
                         r(nz+1) past the arrays (:1196-1201, #169)",
                    )));
                }
                let r_k = model.r[kk_dyn - 1];
                let tdyn = 1.0
                    / (model.m[kk_dyn - 1]
                        / (4.0 / 3.0 * PI * (r_k * r_k * r_k))
                        * STANDARD_CGRAV)
                        .sqrt();
                s.x_time_start_pulse = model.time_sec;
                s.x_dyn_time = tdyn;
            }
        }

        if model.nz > 0 {
            let t_center = model.t[model.nz - 1];
            let cur_powers = compute_power_categories(model)?;
            if (s.params.logt_for_v_flag < log10(t_center)
                || s.params.loglneu_for_v_flag
                    < safe_log10(cur_powers.power_neutrinos))
                && !model.controls.u_flag
                && !model.controls.v_flag
            {
                model.set_v_flag(true)?;
                model.dt_next = model.dt_next.min(1.0e2);
                model.dt = model.dt.min(1.0e2);
            }
        }

        s.write_to_model(model);
        s.apply_before_struct_burn_mix(model)?;
        Ok(ExtrasDirective::KeepGoing)
    }
}

impl StarExtras for PpisnExtras {
    fn set_staged_case_dir(&mut self, case_dir: &Path) {
        if let Ok(mut s) = self.shared.lock() {
            s.case_dir = Some(case_dir.to_path_buf());
        }
    }

    fn set_output_dir(&mut self, output_dir: Option<&Path>) {
        if let Ok(mut s) = self.shared.lock() {
            s.output_dir = output_dir.map(Path::to_path_buf);
        }
    }

    fn set_logs_dir(&mut self, logs_dir: Option<&Path>) {
        if let Ok(mut s) = self.shared.lock() {
            s.logs_dir = logs_dir.map(Path::to_path_buf);
        }
    }

    fn set_profile_output(&mut self, enabled: bool) {
        if let Ok(mut s) = self.shared.lock() {
            s.profile_output = enabled;
        }
    }

    fn supports_photo_xtra(&self) -> bool {
        true
    }

    fn other_kap_get_handle(&self) -> Option<OtherKapGetHandle> {
        Some(OtherKapGetHandle::new(PpisnOtherKapGet))
    }

    fn other_before_struct_burn_mix_handle(
        &self,
    ) -> Option<OtherBeforeStructBurnMixHandle> {
        Some(OtherBeforeStructBurnMixHandle::new(
            PpisnBeforeStructBurnMix {
                shared: Arc::clone(&self.shared),
            },
        ))
    }

    fn extras_controls(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        let mut s = self.lock()?;
        let x = &model.controls.x_ctrl;
        if x.len() < 17 {
            return Err(StarError::InvalidInput(format!(
                "ppisn extras_controls expects at least 17 x_ctrl entries, \
                 got {}",
                x.len()
            )));
        }
        s.params = PpisnParams {
            min_gamma_sub_43_for_hydro: x[0],
            max_v_for_pulse: x[1],
            q_for_dyn_ts: x[2],
            num_dyn_ts_for_relax: x[3],
            q_for_relax_check: x[4],
            max_v_for_relax: x[5],
            max_machn_for_relax: x[6],
            max_lneu_for_relax: x[7],
            max_lnuc_for_relax: x[8],
            max_dt_before_pulse: x[9],
            max_lneu_for_mass_loss: x[10],
            delta_lglnuc_limit: x[11],
            max_lphoto_for_lglnuc_limit: x[12],
            max_lphoto_for_lglnuc_limit2: x[13],
            logt_for_v_flag: x[14],
            loglneu_for_v_flag: x[15],
            vsurf_for_fixed_bc: x[16],
            delta_lgrho_cntr_hard_limit: model
                .controls
                .ts_stop
                .delta_lgrho_cntr_hard_limit,
            num_steps_before_relax: model
                .controls
                .x_integer_ctrl
                .first()
                .copied()
                .unwrap_or(0),
            stop_100d_after_pulse: model
                .controls
                .x_logical_ctrl
                .first()
                .copied()
                .unwrap_or(false),
            in_inlist_pulses: model
                .controls
                .x_logical_ctrl
                .get(1)
                .copied()
                .unwrap_or(false),
        };
        if model.controls.use_other_eval_fp_ft {
            return Err(StarError::InvalidInput(String::from(
                "ppisn: extras_controls registers s% other_eval_fp_ft => \
                 my_other_eval_fp_ft (:135, 335-406), which spyres-star \
                 StarExtras does not expose (#159)",
            )));
        }
        Ok(())
    }

    fn extras_startup(
        &mut self,
        model: &mut StarModel,
        restart: bool,
    ) -> Result<(), StarError> {
        let mut s = self.lock()?;
        if restart {
            s.sync_from_model(model);
            if s.lx_hydro_on {
                s.read_stage_controls(model, "inlist_hydro_on")?;
                model.set_u_flag(true)?;
            } else if s.lx_hydro_has_been_on {
                s.read_stage_controls(model, "inlist_hydro_off")?;
            }
            if s.lx_hydro_has_been_on {
                s.read_stage_controls(model, "inlist_after_first_pulse")?;
            }
            return Ok(());
        }
        s.reset_cold();
        s.write_to_model(model);
        Ok(())
    }

    fn other_wind(
        &self,
        model: &StarModel,
        l_surf: f64,
        m_surf: f64,
        r_surf: f64,
        t_surf: f64,
    ) -> Result<Option<f64>, StarError> {
        let xs = find_iso_slot(model, "h1")
            .and_then(|j| model.xa.get(j).copied())
            .unwrap_or(0.0);
        let z_div_z_solar = model.controls.zbase / 0.0142;
        let log_z = log10(z_div_z_solar);
        let teff_jump = 1.0e3 * (61.2 + 2.59 * (-13.636 + 0.889 * log_z));

        let alfa = if t_surf > 27500.0 {
            1.0
        } else if t_surf < 22500.0 {
            0.0
        } else {
            let dt_jump = 100.0;
            if t_surf > teff_jump + dt_jump {
                1.0
            } else if t_surf < teff_jump - dt_jump {
                0.0
            } else {
                (t_surf - (teff_jump - dt_jump)) / (2.0 * dt_jump)
            }
        };

        let w1 = if alfa > 0.0 {
            let vinf_div_vesc = 2.6 * pow(z_div_z_solar, 0.13);
            let log_t = log10(t_surf / 4.0e4);
            let log_mdot = -6.697 + 2.194 * log10(l_surf / L_SUN / 1.0e5)
                - 1.313 * log10(m_surf / M_SUN / 30.0)
                - 1.226 * log10(vinf_div_vesc / 2.0)
                + 0.933 * log_t
                - 10.92 * (log_t * log_t)
                + 0.85 * log_z;
            exp10(log_mdot)
        } else {
            0.0
        };

        let w2 = if alfa < 1.0 {
            let vinf_div_vesc = 1.3 * pow(z_div_z_solar, 0.13);
            let log_mdot = -6.688 + 2.210 * log10(l_surf / L_SUN / 1.0e5)
                - 1.339 * log10(m_surf / M_SUN / 30.0)
                - 1.601 * log10(vinf_div_vesc / 2.0)
                + 1.07 * log10(t_surf / 2.0e4)
                + 0.85 * log_z;
            exp10(log_mdot)
        } else {
            0.0
        };

        let vink_wind = alfa * w1 + (1.0 - alfa) * w2;
        let nieu_wind = exp10(
            -14.02
                + 1.24 * log10(l_surf / L_SUN)
                + 0.16 * log10(m_surf / M_SUN)
                + 0.81 * log10(r_surf / RSUN)
                + 0.85 * log_z,
        );
        let hamann_wind = exp10(
            -11.95 + 1.5 * log10(l_surf / L_SUN) - 2.85 * xs + 0.85 * log_z,
        ) / 10.0;

        if t_surf < teff_jump {
            return Ok(Some(vink_wind.max(nieu_wind)));
        }
        let alfa_hi = if xs > 0.7 {
            1.0
        } else if xs > 0.4 {
            (xs - 0.4) / 0.3
        } else {
            0.0
        };
        Ok(Some(alfa_hi * vink_wind + (1.0 - alfa_hi) * hamann_wind))
    }

    fn other_adjust_mdot(
        &mut self,
        model: &mut StarModel,
        current_mdot: f64,
    ) -> Result<Option<f64>, StarError> {
        if model.generations > 2 {
            let mdot_old = model.aux.step_hist.mstar_dot_old;
            if current_mdot.abs() > 1.05 * mdot_old.abs() {
                return Ok(Some(1.05 * mdot_old));
            }
            if current_mdot.abs() < 0.95 * mdot_old.abs() {
                return Ok(Some(0.95 * mdot_old));
            }
        }
        Ok(Some(current_mdot))
    }

    fn extra_history_columns(
        &self,
        model: &StarModel,
    ) -> Result<Vec<(String, f64)>, StarError> {
        let _s = self.lock()?;
        Ok(PpisnShared::extra_history_columns(model))
    }

    fn extra_profile_columns(
        &self,
        model: &StarModel,
    ) -> Result<Vec<(String, Vec<f64>)>, StarError> {
        let _s = self.lock()?;
        Ok(PpisnShared::extra_profile_columns(model))
    }

    fn extras_start_step(&mut self, model: &mut StarModel) -> ExtrasDirective {
        match self.run_start_step(model) {
            Ok(dir) => dir,
            Err(err) => ExtrasDirective::Error(err.to_string()),
        }
    }

    fn extras_finish_step(&mut self, model: &mut StarModel) -> ExtrasDirective {
        let Ok(mut s) = self.lock() else {
            return ExtrasDirective::Error(String::from(
                "ppisn: poisoned state mutex",
            ));
        };
        s.sync_from_model(model);
        if s.lx_have_reached_gamma_limit {
            s.x_time_since_first_gamma_zero += model.dt;
        }
        s.ix_steps_since_relax += 1;
        s.ix_steps_since_hydro_on += 1;
        s.write_to_model(model);
        if s.ix_num_relaxations == 1
            && s.params.stop_100d_after_pulse
            && model.star_age - s.x_star_age_at_relax > 100.0 / DAYYER
        {
            return ExtrasDirective::Terminate(String::from(
                "Successful test: evolved 100 days past first relax",
            ));
        }
        ExtrasDirective::KeepGoing
    }
}
