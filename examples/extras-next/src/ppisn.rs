// SPDX-License-Identifier: GPL-3.0-or-later
//! Case hooks for `ppisn` (`star/test_suite/ppisn/src/run_star_extras.f90`).
//!
//! Wires:
//! - Item 1: `inactive_extras_calls` declares that `star_relax_uniform_omega`
//!   (`:846`) runs only in part 1 (`x_logical_ctrl(2) == .false.`).
//! - `other_wind`: Brott et al. (2011) with Asplund+ (2009) `Z_solar = 0.0142`
//!   (`:171-314`), gated off during `u_flag`, for the first 50 steps after a
//!   relax, or while `log10(L_neu / Lsun) > x_ctrl(11)` (`:1311-1323`).
//! - `other_kap`: outer-cell electron-scattering opacity `0.2 * (1 + X)` when
//!   `u_flag` is on and `u(1) > v_esc` (`:408-493`).
//! - Items 2-7: Riemann hydro pulse switch (`:1134-1175`), per-step limits
//!   and Kelvin-comparison bug reproduction (`:1247-1326`), `u` cap at
//!   `x_ctrl(17)` km/s with `fixed_vsurf` outer BC (`:1260-1272`), pulse onset
//!   and dynamical timescale (`:1187-1209`), end-of-pulse relaxation via
//!   `star_cut_k` (`:960-1075`), post-relax `v_flag` re-enable (`:1212-1220`),
//!   and 100-day post-relax termination (`:1371`).
//!
//! Known upstream notes:
//! - `#952`: `ppisn` reads `Zbase / 0.0142` (`:199`); `StarConfig::zbase` is
//!   passed through `OtherWindView::star.z_surf`.
//! - `:1326` MESA bug: `maxval(s% T(1:s% nz)) > 9.8d0` compares temperature in
//!   Kelvin to `9.8`, so it is always true and `delta_lgRho_cntr_hard_limit`
//!   is always `-1.0` (off). Reproduced here as upstream behaves.
//! - `#2447`: `my_adjust_mdot` (`:316-333`) is kept as a pure helper only;
//!   `use_other_adjust_mdot` is `.false.` in every `ppisn` inlist.

use std::sync::{Arc, Mutex};

use spyres_next_num::Exact;
use spyres_next_num::MathPolicy;
use spyres_next_star::consts::{G, L_SUN, M_SUN, PI, YEAR};
use spyres_next_star::hooks::{
    ControlDecl, ControlUse, Declaration, FinishView, HydroModeEdit, OtherDecl,
    OtherKapRule, OtherUse, OtherWindRule, StarHooks, StepAction, StepEdit,
};
use spyres_next_star::mlt::MltOption;
use spyres_next_star::tdc::TdcControls;

use crate::w2_hooks::eval_brott_wind_with_zsolar;
use crate::CaseValues;

/// Asplund et al. (2009) solar reference metallicity used by `ppisn`
/// (`src/run_star_extras.f90:199`).
pub const PPISN_Z_SOLAR: f64 = 0.0142;

/// Pure kernel matching `ppisn`'s outer-cell electron-scattering opacity
/// override (`other_kap`, `src/run_star_extras.f90:462-476`).
#[must_use]
pub fn ppisn_surface_es_kap(
    k: usize,
    u_flag: bool,
    u_0: f64,
    cgrav_0: f64,
    m_0: f64,
    r_0: f64,
    x_h1_0: f64,
) -> Option<(f64, f64, f64)> {
    if k == 0 && u_flag && r_0 > 0.0 {
        let v_esc = (2.0 * cgrav_0 * m_0 / r_0).sqrt();
        if u_0 > v_esc {
            return Some((0.2 * (1.0 + x_h1_0), 0.0, 0.0));
        }
    }
    None
}

/// Parsed `x_ctrl(1..=17)`, `x_integer_ctrl(1)`, and `x_logical_ctrl(1..=2)`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PpisnParams {
    pub min_gamma_sub_43_for_hydro: f64,
    pub max_v_for_pulse: f64,
    pub q_for_dyn_ts: f64,
    pub num_dyn_ts_for_relax: f64,
    pub q_for_relax_check: f64,
    pub max_v_for_relax: f64,
    pub max_machn_for_relax: f64,
    pub max_lneu_for_relax: f64,
    pub max_lnuc_for_relax: f64,
    pub max_dt_before_pulse: f64,
    pub max_lneu_for_mass_loss: f64,
    pub delta_lg_lnuc_limit: f64,
    pub max_lphoto_for_lg_lnuc_limit: f64,
    pub max_lphoto_for_lg_lnuc_limit2: f64,
    pub log_t_for_v_flag: f64,
    pub log_lneu_for_v_flag: f64,
    pub vsurf_for_fixed_bc: f64,
    pub num_steps_before_relax: u64,
    pub stop_100d_after_pulse: bool,
    pub is_part2_pulses: bool,
}

fn parse_f(
    values: &dyn CaseValues,
    name: &str,
    default: f64,
) -> Result<f64, String> {
    match values.value(name) {
        Some(v) => v
            .trim()
            .replace(['d', 'D'], "e")
            .parse::<f64>()
            .map_err(|e| format!("{name} = {v:?}: {e}")),
        None => Ok(default),
    }
}

fn parse_b(values: &dyn CaseValues, name: &str) -> Result<bool, String> {
    match values.value(name) {
        None => Ok(false),
        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
            ".true." | "true" => Ok(true),
            ".false." | "false" => Ok(false),
            _ => Err(format!("{name} = {raw:?}: expected .true. or .false.")),
        },
    }
}

impl PpisnParams {
    /// Parses `x_ctrl(1..=17)`, `x_integer_ctrl(1)`, and `x_logical_ctrl(1..=2)`
    /// from `values`, falling back to `inlist_ppisn` defaults.
    ///
    /// # Errors
    /// Returns an error if a present value fails to parse.
    pub fn from_values(values: &dyn CaseValues) -> Result<Self, String> {
        let d = Self::default();
        let num_steps_before_relax = match values.value("x_integer_ctrl(1)") {
            Some(v) => v
                .trim()
                .parse::<u64>()
                .map_err(|e| format!("x_integer_ctrl(1) = {v:?}: {e}"))?,
            None => d.num_steps_before_relax,
        };
        Ok(Self {
            min_gamma_sub_43_for_hydro: parse_f(
                values,
                "x_ctrl(1)",
                d.min_gamma_sub_43_for_hydro,
            )?,
            max_v_for_pulse: parse_f(values, "x_ctrl(2)", d.max_v_for_pulse)?,
            q_for_dyn_ts: parse_f(values, "x_ctrl(3)", d.q_for_dyn_ts)?,
            num_dyn_ts_for_relax: parse_f(
                values,
                "x_ctrl(4)",
                d.num_dyn_ts_for_relax,
            )?,
            q_for_relax_check: parse_f(
                values,
                "x_ctrl(5)",
                d.q_for_relax_check,
            )?,
            max_v_for_relax: parse_f(values, "x_ctrl(6)", d.max_v_for_relax)?,
            max_machn_for_relax: parse_f(
                values,
                "x_ctrl(7)",
                d.max_machn_for_relax,
            )?,
            max_lneu_for_relax: parse_f(
                values,
                "x_ctrl(8)",
                d.max_lneu_for_relax,
            )?,
            max_lnuc_for_relax: parse_f(
                values,
                "x_ctrl(9)",
                d.max_lnuc_for_relax,
            )?,
            max_dt_before_pulse: parse_f(
                values,
                "x_ctrl(10)",
                d.max_dt_before_pulse,
            )?,
            max_lneu_for_mass_loss: parse_f(
                values,
                "x_ctrl(11)",
                d.max_lneu_for_mass_loss,
            )?,
            delta_lg_lnuc_limit: parse_f(
                values,
                "x_ctrl(12)",
                d.delta_lg_lnuc_limit,
            )?,
            max_lphoto_for_lg_lnuc_limit: parse_f(
                values,
                "x_ctrl(13)",
                d.max_lphoto_for_lg_lnuc_limit,
            )?,
            max_lphoto_for_lg_lnuc_limit2: parse_f(
                values,
                "x_ctrl(14)",
                d.max_lphoto_for_lg_lnuc_limit2,
            )?,
            log_t_for_v_flag: parse_f(
                values,
                "x_ctrl(15)",
                d.log_t_for_v_flag,
            )?,
            log_lneu_for_v_flag: parse_f(
                values,
                "x_ctrl(16)",
                d.log_lneu_for_v_flag,
            )?,
            vsurf_for_fixed_bc: parse_f(
                values,
                "x_ctrl(17)",
                d.vsurf_for_fixed_bc,
            )?,
            num_steps_before_relax,
            stop_100d_after_pulse: parse_b(values, "x_logical_ctrl(1)")?,
            is_part2_pulses: parse_b(values, "x_logical_ctrl(2)")?,
        })
    }
}

/// Hydro/pulse toggle state matching `ppisn`'s `extras_start_step` and
/// `my_before_struct_burn_mix` (`src/run_star_extras.f90:960-1375`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PpisnHydroState {
    /// `lxtra(lx_hydro_on)`.
    pub hydro_on: bool,
    /// `lxtra(lx_hydro_has_been_on)`.
    pub hydro_has_been_on: bool,
    /// `ixtra(ix_steps_since_relax)`.
    pub steps_since_relax: u64,
    /// `ixtra(ix_num_relaxations)`.
    pub num_relaxations: u64,
    /// `ixtra(ix_steps_met_relax_cond)`.
    pub steps_met_relax_cond: u64,
    /// `xtra(x_time_start_pulse)` (`< 0` before pulse onset).
    pub time_start_pulse: f64,
    /// `xtra(x_dyn_time)` (s).
    pub dyn_time: f64,
    /// `xtra(x_star_age_at_relax)` (yr).
    pub star_age_at_relax: f64,
    /// `ixtra(ix_steps_since_hydro_on)`.
    pub steps_since_hydro_on: u64,
    /// Last accepted `log10(L_neu / Lsun)`.
    pub log_lneu: f64,
    /// Last accepted `v_flag`.
    pub v_flag: bool,
}

/// Whether `ppisn` enables Riemann hydro (`src/run_star_extras.f90:1134-1136`).
#[must_use]
pub fn should_enable_riemann_hydro(
    st: &PpisnHydroState,
    just_did_relax: bool,
    gamma1_integral: f64,
    min_gamma_sub_43_for_hydro: f64,
) -> bool {
    st.steps_since_relax > 10
        && !just_did_relax
        && !st.hydro_on
        && gamma1_integral < min_gamma_sub_43_for_hydro
}

/// Clamps `(dt, dt_next)` to `<= 1e2 s` when Riemann hydro activates
/// (`src/run_star_extras.f90:1145-1146`).
#[must_use]
pub fn clamp_hydro_dt(dt: f64, dt_next: f64) -> (f64, f64) {
    (dt.min(1.0e2), dt_next.min(1.0e2))
}

/// Whether `ppisn` detects pulse onset (`src/run_star_extras.f90:1174`).
#[must_use]
pub fn detect_pulse_onset(
    st: &PpisnHydroState,
    u_inner_to_q: &[f64],
    gamma1_integral: f64,
    max_v_for_pulse_kms: f64,
) -> bool {
    if !st.hydro_on || st.time_start_pulse >= 0.0 {
        return false;
    }
    let max_u_kms = u_inner_to_q
        .iter()
        .map(|v| v.abs() / 1.0e5)
        .fold(0.0_f64, f64::max);
    max_u_kms > max_v_for_pulse_kms || gamma1_integral < 1.0e-3
}

/// Caps every cell velocity `u(k) <= 1e5 * vsurf_for_fixed_bc` (`km s^-1` ->
/// `cm s^-1`), matching `my_before_struct_burn_mix`
/// (`src/run_star_extras.f90:1260-1265`).
pub fn cap_u_velocity_profile(u: &mut [f64], vsurf_for_fixed_bc_kms: f64) {
    let cap = 1.0e5 * vsurf_for_fixed_bc_kms;
    for v in u {
        *v = (*v).min(cap);
    }
}

fn gamma1_weighted_mean(
    dm: &[f64],
    ln_rho: &[f64],
    ln_p: &[f64],
    gamma1: &[f64],
    start: usize,
) -> f64 {
    let mut norm = 0.0;
    let mut sum = 0.0;
    for k in start..dm.len() {
        let w = Exact::exp(ln_p[k] - ln_rho[k]) * dm[k];
        norm += w;
        sum += (gamma1[k] - 4.0 / 3.0) * w;
    }
    sum / norm.max(1.0e-99)
}

/// Hook set for `star/test_suite/ppisn` (items 1-7).
#[derive(Debug, Clone, Default)]
pub struct PpisnHooks {
    params: PpisnParams,
    st: Arc<Mutex<PpisnHydroState>>,
    pisn_terminate: bool,
    relax_100d_terminate: bool,
}

impl PpisnHooks {
    /// Builds [`PpisnHooks`] from the case's inlist values.
    ///
    /// # Errors
    /// Returns an error if any `x_*ctrl` value cannot be parsed.
    pub fn from_values(values: &dyn CaseValues) -> Result<Self, String> {
        let params = PpisnParams::from_values(values)?;
        Ok(Self {
            params,
            st: Arc::new(Mutex::new(PpisnHydroState {
                v_flag: params.is_part2_pulses,
                time_start_pulse: -1.0,
                ..PpisnHydroState::default()
            })),
            pisn_terminate: false,
            relax_100d_terminate: false,
        })
    }
}

impl StarHooks for PpisnHooks {
    fn declaration(&self) -> &Declaration {
        &PPISN_DECL
    }

    fn inactive_extras_calls(&self) -> &'static [&'static str] {
        if self.params.is_part2_pulses {
            // `star_relax_uniform_omega` at `src/run_star_extras.f90:846` is
            // guarded by `.not. x_logical_ctrl(2)` (part 1 only).
            &["relax_uniform_omega"]
        } else {
            &[]
        }
    }

    fn other_wind(&self) -> Option<OtherWindRule> {
        let st = Arc::clone(&self.st);
        let max_lneu = self.params.max_lneu_for_mass_loss;
        Some(Arc::new(move |view| {
            let g = st
                .lock()
                .map_err(|_| "ppisn: wind lock poisoned".to_owned())?;
            // `my_before_struct_burn_mix` (`:1311-1323`): no wind while
            // `u_flag` is on, for 50 steps after relax, or above
            // `max_Lneu_for_mass_loss`.
            if g.hydro_on || g.steps_since_relax < 50 || g.log_lneu > max_lneu {
                return Ok(Some(0.0));
            }
            let s = view.star;
            Ok(Some(eval_brott_wind_with_zsolar(
                false,
                s.l_surf,
                s.m_surf,
                s.r_surf,
                s.t_surf,
                s.surface_h1,
                s.z_surf,
                PPISN_Z_SOLAR,
            )))
        }))
    }

    fn other_kap(&self) -> Option<OtherKapRule> {
        Some(Arc::new(|v| {
            ppisn_surface_es_kap(v.k, v.u_flag, v.u, v.cgrav, v.m, v.r, v.x_h1)
        }))
    }

    fn finish_step(
        &mut self,
        view: &FinishView<'_>,
        _stopping: bool,
    ) -> Result<StepAction, String> {
        let mut g = self
            .st
            .lock()
            .map_err(|_| "ppisn: state lock poisoned".to_owned())?;
        g.steps_since_relax += 1;
        if g.hydro_on {
            g.steps_since_hydro_on += 1;
        }
        g.log_lneu = view.row.log_lneu;
        g.v_flag = view.state.vel.is_some();
        if self.pisn_terminate {
            self.pisn_terminate = false;
            return Ok(StepAction::Terminate(
                "Entire star is expanding above the escape velocity, PISN!"
                    .to_owned(),
            ));
        }
        if self.relax_100d_terminate
            || (g.num_relaxations == 1
                && self.params.stop_100d_after_pulse
                && view.state.age / YEAR - g.star_age_at_relax > 100.0 / 365.25)
        {
            self.relax_100d_terminate = false;
            return Ok(StepAction::Terminate(
                "Successful test: evolved 100 days past first relax".to_owned(),
            ));
        }
        Ok(StepAction::Continue)
    }

    #[allow(clippy::too_many_lines)]
    fn edit_step(&mut self, view: &FinishView<'_>) -> Result<StepEdit, String> {
        if !self.params.is_part2_pulses {
            return Ok(StepEdit::default());
        }
        let s = view.state;
        let nz = s.n_zones();
        if nz == 0 {
            return Ok(StepEdit::default());
        }
        let xmstar: f64 = s.dm.iter().sum();
        let mut m_face = vec![0.0; nz];
        let mut q = vec![0.0; nz];
        let mut acc = 0.0;
        for k in (0..nz).rev() {
            acc += s.dm[k];
            m_face[k] = s.inner.m + acc;
            q[k] = acc / xmstar.max(1.0e-99);
        }
        let gamma1_all = gamma1_weighted_mean(
            &s.dm,
            &s.ln_rho,
            &view.derived.eos.ln_p.val,
            &view.derived.eos.gamma1.val,
            0,
        );
        let mut g = self
            .st
            .lock()
            .map_err(|_| "ppisn: state lock poisoned".to_owned())?;
        g.hydro_on = s.u.is_some();
        g.v_flag = s.vel.is_some();

        // Item 6: end-of-pulse cut/relax check (`:960-1075`).
        if let Some(u) = s.u.as_deref() {
            if g.time_start_pulse > 0.0 {
                let mut k_cut = 0_usize;
                for k in (0..nz.saturating_sub(1)).rev() {
                    let r_k = Exact::exp(s.ln_r[k]);
                    let v_esc = (2.0 * G * m_face[k] / r_k).sqrt();
                    if u[k] > v_esc {
                        k_cut = (k + 1).min(nz - 1);
                        break;
                    }
                }
                if k_cut > 0 {
                    let mut e_rem = 0.0;
                    for k0 in 0..=k_cut {
                        let r_k = Exact::exp(s.ln_r[k0]);
                        let e_k = view.derived.eos.e.val[k0];
                        e_rem += s.dm[k0]
                            * (0.5 * u[k0] * u[k0] - G * m_face[k0] / r_k
                                + e_k);
                    }
                    if e_rem > 0.0 {
                        for k0 in (k_cut + 1)..nz {
                            let r_k = Exact::exp(s.ln_r[k0]);
                            let e_k = view.derived.eos.e.val[k0];
                            let denergy = 0.5 * u[k0] * u[k0]
                                - G * m_face[k0] / r_k
                                + e_k;
                            if denergy < 0.0 {
                                k_cut = k0 - 1;
                                break;
                            }
                            e_rem += denergy * s.dm[k0];
                        }
                    }
                    if q[k_cut] <= 1.0e-3 {
                        let all_esc = (0..=k_cut).all(|k0| {
                            let r_k = Exact::exp(s.ln_r[k0]);
                            u[k0] >= (2.0 * G * m_face[k0] / r_k).sqrt()
                        });
                        if all_esc {
                            self.pisn_terminate = true;
                            return Ok(StepEdit::default());
                        }
                    } else {
                        let g_bound = gamma1_weighted_mean(
                            &s.dm,
                            &s.ln_rho,
                            &view.derived.eos.ln_p.val,
                            &view.derived.eos.gamma1.val,
                            k_cut,
                        );
                        let q_lim = self.params.q_for_relax_check * q[k_cut];
                        let k0 = (k_cut..nz)
                            .find(|&i| q[i] < q_lim)
                            .unwrap_or(nz - 1);
                        let max_v_kms = u[k0..nz]
                            .iter()
                            .map(|v| v.abs() / 1.0e5)
                            .fold(0.0_f64, f64::max);
                        let max_mach = (k0..nz)
                            .map(|i| {
                                let rho = Exact::exp(s.ln_rho[i]);
                                let p =
                                    Exact::exp(view.derived.eos.ln_p.val[i]);
                                let cs = (view.derived.eos.gamma1.val[i] * p
                                    / rho)
                                    .sqrt();
                                u[i].abs() / cs.max(1.0e-99)
                            })
                            .fold(0.0_f64, f64::max);
                        let log_lneu = view.row.log_lneu;
                        let log_lnuc = view.row.log_lnuc;
                        if s.age
                            > g.time_start_pulse
                                + g.dyn_time * self.params.num_dyn_ts_for_relax
                            && max_v_kms < self.params.max_v_for_relax
                            && max_mach < self.params.max_machn_for_relax
                            && g_bound > self.params.min_gamma_sub_43_for_hydro
                            && log_lneu < self.params.max_lneu_for_relax
                            && log_lnuc < self.params.max_lnuc_for_relax
                            && e_rem > 0.0
                        {
                            g.steps_met_relax_cond += 1;
                        } else {
                            g.steps_met_relax_cond = 0;
                        }
                        if g.steps_met_relax_cond
                            >= self.params.num_steps_before_relax
                        {
                            g.num_relaxations += 1;
                            g.star_age_at_relax = s.age / YEAR;
                            g.hydro_on = false;
                            g.steps_since_relax = 0;
                            g.steps_met_relax_cond = 0;
                            g.time_start_pulse = -1.0;
                            return Ok(StepEdit {
                                star_cut_k: Some(k_cut),
                                star_cut_flags: Some((true, true, true)),
                                max_dt: Some(1.0e2),
                                hydro_mode: Some(HydroModeEdit {
                                    u_flag: Some(false),
                                    momentum_outer_bc: Some(false),
                                    fixed_vsurf: Some(None),
                                    use_split_merge_amr: Some(false),
                                    mlt_option: Some(MltOption::Tdc(
                                        TdcControls::mesa(2.0),
                                    )),
                                    max_timestep: Some(1.0e99),
                                    ..HydroModeEdit::default()
                                }),
                                ..StepEdit::default()
                            });
                        }
                    }
                }
            }
        }

        // Item 2: switch to Riemann hydro (`:1134-1175`).
        if should_enable_riemann_hydro(
            &g,
            false,
            gamma1_all,
            self.params.min_gamma_sub_43_for_hydro,
        ) {
            g.hydro_on = true;
            g.hydro_has_been_on = true;
            g.v_flag = false;
            g.time_start_pulse = -1.0;
            g.steps_since_hydro_on = 0;
            let mut next = s.clone();
            next.vel = None;
            next.u = Some(vec![0.0; nz]);
            let (dt, _) = clamp_hydro_dt(next.dt, next.dt);
            next.dt = dt;
            return Ok(StepEdit {
                state: Some(next),
                max_dt: Some(1.0e2),
                hydro_mode: Some(HydroModeEdit {
                    v_flag: Some(false),
                    u_flag: Some(true),
                    dprad_form: Some(true),
                    momentum_outer_bc: Some(true),
                    fixed_vsurf: Some(None),
                    use_split_merge_amr: Some(true),
                    split_merge_amr_dq_min: Some(1.0e-16),
                    mlt_option: Some(MltOption::Radiative),
                    max_years_for_timestep: Some(0.5),
                    max_timestep: Some(self.params.max_dt_before_pulse),
                    // `:1326` MESA bug: maxval(T in K) > 9.8 is always true.
                    lg_rho_cntr_hard_limit: Some(-1.0),
                    ..HydroModeEdit::default()
                }),
                ..StepEdit::default()
            });
        }

        // Item 5: pulse onset and dynamical timescale (`:1187-1209`).
        let mut h_edit = HydroModeEdit::default();
        let mut state_edit: Option<spyres_next_engine::state::State> = None;
        if let Some(u) = s.u.as_deref() {
            if g.time_start_pulse < 0.0 {
                let k0 = (0..nz)
                    .find(|&i| q[i] < self.params.q_for_relax_check)
                    .unwrap_or(nz - 1);
                if detect_pulse_onset(
                    &g,
                    &u[k0..nz],
                    gamma1_all,
                    self.params.max_v_for_pulse,
                ) {
                    let co_core_msun =
                        view.report.co_core_mass().unwrap_or(0.0);
                    let core_m = if co_core_msun > 0.0 {
                        co_core_msun * M_SUN
                    } else if view.row.he_core_mass > 0.0 {
                        view.row.he_core_mass * M_SUN
                    } else {
                        m_face[0]
                    };
                    let k_dyn = (0..nz)
                        .find(|&i| {
                            m_face[i] / core_m.max(1.0e-99)
                                < self.params.q_for_dyn_ts
                        })
                        .unwrap_or(nz - 1);
                    let r_dyn = Exact::exp(s.ln_r[k_dyn]);
                    let rho_dyn = m_face[k_dyn]
                        / (4.0 / 3.0 * PI * r_dyn * r_dyn * r_dyn);
                    g.dyn_time = 1.0 / (rho_dyn * G).sqrt();
                    g.time_start_pulse = s.age;
                }
            }
            // Item 3: max_timestep before/after pulse onset.
            h_edit.max_timestep = Some(if g.time_start_pulse > 0.0 {
                1.0e99
            } else {
                self.params.max_dt_before_pulse
            });
            // Item 4: cap u at 20,000 km/s; switch fixed_vsurf vs momentum BC.
            let cap_cms = 1.0e5 * self.params.vsurf_for_fixed_bc;
            if u.iter().any(|&v| v > cap_cms) {
                let mut next = s.clone();
                if let Some(nu) = next.u.as_mut() {
                    cap_u_velocity_profile(nu, self.params.vsurf_for_fixed_bc);
                }
                state_edit = Some(next);
            }
            if u[0] >= cap_cms {
                h_edit.fixed_vsurf = Some(Some(cap_cms));
                h_edit.momentum_outer_bc = Some(false);
            } else {
                h_edit.fixed_vsurf = Some(None);
                h_edit.momentum_outer_bc = Some(true);
            }
        } else {
            h_edit.max_timestep = Some(1.0e99);
        }

        // Item 3: L_nuc / L_photo limits (`:1285-1308`, `IPHOTO = 20`).
        const IPHOTO: usize = 20;
        let ncat = view.net.eps_cats.len() / nz.max(1);
        let power_photo: f64 = if ncat > IPHOTO {
            (0..nz)
                .map(|k| s.dm[k] * view.net.eps_cats[k * ncat + IPHOTO])
                .sum::<f64>()
                / L_SUN
        } else {
            0.0
        };
        let log_photo = if power_photo.abs() > 0.0 {
            spyres_next_num::Exact::log10(power_photo.abs())
        } else {
            -99.0
        };
        if log_photo > self.params.max_lphoto_for_lg_lnuc_limit2 {
            h_edit.lg_lnuc_limits = Some((-1.0, -1.0));
            h_edit.lg_lphoto_limits = Some((-1.0, -1.0));
        } else {
            if g.steps_since_relax == 0
                || log_photo > self.params.max_lphoto_for_lg_lnuc_limit
            {
                h_edit.lg_lnuc_limits = Some((-1.0, -1.0));
            } else {
                let lim = self.params.delta_lg_lnuc_limit;
                h_edit.lg_lnuc_limits = Some((lim, 2.0 * lim));
            }
            if log_photo > self.params.max_lphoto_for_lg_lnuc_limit {
                let lim = self.params.delta_lg_lnuc_limit;
                h_edit.lg_lphoto_limits = Some((lim, 2.0 * lim));
            } else {
                h_edit.lg_lphoto_limits = Some((-1.0, -1.0));
            }
        }
        // `:1326` MESA bug: maxval(T in K) > 9.8 is always true -> off.
        h_edit.lg_rho_cntr_hard_limit = Some(-1.0);

        // Item 7: re-enable v_flag after relax (`:1212-1220`).
        let mut max_dt = None;
        let log_t_c = s.ln_t[nz - 1] / spyres_next_star::consts::LN10;
        if s.u.is_none()
            && s.vel.is_none()
            && (log_t_c > self.params.log_t_for_v_flag
                || view.row.log_lneu > self.params.log_lneu_for_v_flag)
        {
            g.v_flag = true;
            h_edit.v_flag = Some(true);
            max_dt = Some(1.0e2);
        }

        if state_edit.is_none()
            && max_dt.is_none()
            && h_edit == HydroModeEdit::default()
        {
            return Ok(StepEdit::default());
        }
        Ok(StepEdit {
            state: state_edit,
            max_dt,
            hydro_mode: Some(h_edit),
            ..StepEdit::default()
        })
    }
}

/// Declaration of `star/test_suite/ppisn/src/run_star_extras.f90` at MESA
/// `26.4.1`.
pub const PPISN_DECL: Declaration = Declaration {
    extras_sha256:
        "da109c64ccc990096b6f24860eb5521777851dcc0728a4ca75d599495e829cdb",
    controls: &[
        ControlDecl {
            name: "x_ctrl(1)",
            usage: ControlUse::Hook("edit_step"),
            reads: "src/run_star_extras.f90:139",
        },
        ControlDecl {
            name: "x_ctrl(2)",
            usage: ControlUse::Hook("edit_step"),
            reads: "src/run_star_extras.f90:140",
        },
        ControlDecl {
            name: "x_ctrl(3)",
            usage: ControlUse::Hook("edit_step"),
            reads: "src/run_star_extras.f90:141",
        },
        ControlDecl {
            name: "x_ctrl(4)",
            usage: ControlUse::Hook("edit_step"),
            reads: "src/run_star_extras.f90:142",
        },
        ControlDecl {
            name: "x_ctrl(5)",
            usage: ControlUse::Hook("edit_step"),
            reads: "src/run_star_extras.f90:143",
        },
        ControlDecl {
            name: "x_ctrl(6)",
            usage: ControlUse::Hook("edit_step"),
            reads: "src/run_star_extras.f90:144",
        },
        ControlDecl {
            name: "x_ctrl(7)",
            usage: ControlUse::Hook("edit_step"),
            reads: "src/run_star_extras.f90:145",
        },
        ControlDecl {
            name: "x_ctrl(8)",
            usage: ControlUse::Hook("edit_step"),
            reads: "src/run_star_extras.f90:146",
        },
        ControlDecl {
            name: "x_ctrl(9)",
            usage: ControlUse::Hook("edit_step"),
            reads: "src/run_star_extras.f90:147",
        },
        ControlDecl {
            name: "x_ctrl(10)",
            usage: ControlUse::Hook("edit_step"),
            reads: "src/run_star_extras.f90:150",
        },
        ControlDecl {
            name: "x_ctrl(11)",
            usage: ControlUse::Hook("other_wind"),
            reads: "src/run_star_extras.f90:151",
        },
        ControlDecl {
            name: "x_ctrl(12)",
            usage: ControlUse::Hook("edit_step"),
            reads: "src/run_star_extras.f90:152",
        },
        ControlDecl {
            name: "x_ctrl(13)",
            usage: ControlUse::Hook("edit_step"),
            reads: "src/run_star_extras.f90:153",
        },
        ControlDecl {
            name: "x_ctrl(14)",
            usage: ControlUse::Hook("edit_step"),
            reads: "src/run_star_extras.f90:154",
        },
        ControlDecl {
            name: "x_ctrl(15)",
            usage: ControlUse::Hook("edit_step"),
            reads: "src/run_star_extras.f90:155",
        },
        ControlDecl {
            name: "x_ctrl(16)",
            usage: ControlUse::Hook("edit_step"),
            reads: "src/run_star_extras.f90:156",
        },
        ControlDecl {
            name: "x_ctrl(17)",
            usage: ControlUse::Hook("edit_step"),
            reads: "src/run_star_extras.f90:158",
        },
        ControlDecl {
            name: "x_integer_ctrl(1)",
            usage: ControlUse::Hook("edit_step"),
            reads: "src/run_star_extras.f90:148",
        },
        ControlDecl {
            name: "x_logical_ctrl(1)",
            usage: ControlUse::Hook("finish_step"),
            reads: "src/run_star_extras.f90:157",
        },
        ControlDecl {
            name: "x_logical_ctrl(2)",
            usage: ControlUse::Hook("inactive_extras_calls"),
            reads: "src/run_star_extras.f90:149",
        },
    ],
    redo_or_retry: &[],
    redo: &[],
    other_hooks: &[
        OtherDecl {
            name: "use_other_wind",
            usage: OtherUse::Hook("other_wind"),
            reads: "src/run_star_extras.f90:132,171-314",
        },
        OtherDecl {
            name: "use_other_before_struct_burn_mix",
            usage: OtherUse::Hook("edit_step"),
            reads: "src/run_star_extras.f90:134,833,1332",
        },
        OtherDecl {
            name: "use_other_kap",
            usage: OtherUse::Hook("other_kap"),
            reads: "src/run_star_extras.f90:136,408-493",
        },
    ],
    not_written: &[
        "LOGS/prerelax_prof*.data (src/run_star_extras.f90:1061)",
        "LOGS/postrelax_prof*.data (src/run_star_extras.f90:1114)",
        "LOGS/postrelax_model*.mod (src/run_star_extras.f90:1119)",
        "LOGS/gamma1_prof*.data (src/run_star_extras.f90:1126)",
        "LOGS/prehydro_prof*.data (src/run_star_extras.f90:1150)",
        "LOGS/prehydro_model*.mod (src/run_star_extras.f90:1154)",
        "LOGS/pisn_prof.data (src/run_star_extras.f90:1049)",
    ],
};

#[cfg(test)]
mod tests {
    use super::*;
    use spyres_next_star::consts::{L_SUN, M_SUN, R_SUN};

    #[test]
    fn ppisn_brott_wind_uses_asplund_z_solar_and_mdot_clamp_bounds_change() {
        let w_ppisn = eval_brott_wind_with_zsolar(
            false,
            1.0e5 * L_SUN,
            30.0 * M_SUN,
            10.0 * R_SUN,
            3.5e4,
            0.0,
            0.00142,
            PPISN_Z_SOLAR,
        );
        let w_dbh = eval_brott_wind_with_zsolar(
            false,
            1.0e5 * L_SUN,
            30.0 * M_SUN,
            10.0 * R_SUN,
            3.5e4,
            0.0,
            0.00142,
            0.017,
        );
        assert!(w_ppisn > w_dbh && w_ppisn.is_finite());
        let h = PpisnHooks {
            params: inlist_pulses_params(),
            ..PpisnHooks::default()
        };
        assert!(h.other_wind().is_some());
        assert!(h.other_kap().is_some());
        assert_eq!(h.inactive_extras_calls(), &["relax_uniform_omega"]);
    }

    fn inlist_pulses_params() -> PpisnParams {
        PpisnParams {
            min_gamma_sub_43_for_hydro: 0.01,
            max_v_for_pulse: 50.0,
            q_for_dyn_ts: 0.9,
            num_dyn_ts_for_relax: 50.0,
            q_for_relax_check: 0.99,
            max_v_for_relax: 20.0,
            max_machn_for_relax: 0.5,
            max_lneu_for_relax: 11.0,
            max_lnuc_for_relax: 10.0,
            max_dt_before_pulse: 1.0e4,
            max_lneu_for_mass_loss: 9.0,
            delta_lg_lnuc_limit: 0.025,
            max_lphoto_for_lg_lnuc_limit: 10.0,
            max_lphoto_for_lg_lnuc_limit2: 25.0,
            log_t_for_v_flag: 9.0,
            log_lneu_for_v_flag: 9.0,
            vsurf_for_fixed_bc: 2.0e4,
            num_steps_before_relax: 100,
            stop_100d_after_pulse: true,
            is_part2_pulses: true,
        }
    }

    struct MapValues(Vec<(&'static str, &'static str)>);

    impl CaseValues for MapValues {
        fn value(&self, name: &str) -> Option<String> {
            self.0
                .iter()
                .find(|(k, _)| *k == name)
                .map(|(_, v)| (*v).to_owned())
        }
    }

    #[test]
    fn ppisn_params_default_to_mesa_zeros_and_reject_invalid_bool() {
        let empty = MapValues(Vec::new());
        let p = PpisnParams::from_values(&empty).expect("empty parses");
        assert_eq!(p, PpisnParams::default());
        assert_eq!(p.min_gamma_sub_43_for_hydro, 0.0);
        assert_eq!(p.num_steps_before_relax, 0);
        assert!(!p.stop_100d_after_pulse);
        assert!(!p.is_part2_pulses);

        let bad = MapValues(vec![("x_logical_ctrl(1)", "maybe")]);
        assert!(PpisnParams::from_values(&bad).is_err());
    }

    #[test]
    fn ppisn_surface_es_kap_and_hydro_toggle_helpers() {
        let m = 40.0 * M_SUN;
        let r = 10.0 * R_SUN;
        let g = 6.6743e-8;
        let v_esc = (2.0 * g * m / r).sqrt();
        assert_eq!(
            ppisn_surface_es_kap(0, true, 1.1 * v_esc, g, m, r, 0.0),
            Some((0.2, 0.0, 0.0))
        );
        assert_eq!(
            ppisn_surface_es_kap(0, true, 0.9 * v_esc, g, m, r, 0.0),
            None
        );
        assert_eq!(
            ppisn_surface_es_kap(1, true, 2.0 * v_esc, g, m, r, 0.0),
            None
        );
        let mut st = PpisnHydroState {
            steps_since_relax: 11,
            time_start_pulse: -1.0,
            ..PpisnHydroState::default()
        };
        assert!(should_enable_riemann_hydro(&st, false, -0.05, 0.0));
        assert!(!should_enable_riemann_hydro(&st, true, -0.05, 0.0));
        assert_eq!(clamp_hydro_dt(500.0, 250.0), (100.0, 100.0));
        st.hydro_on = true;
        assert!(detect_pulse_onset(&st, &[1.0e6, 2.0e8], 0.5, 1000.0));
        let mut u = [1.0e8, 3.0e9, -5.0e8];
        cap_u_velocity_profile(&mut u, 2.0e4);
        assert_eq!(u, [1.0e8, 2.0e9, -5.0e8]);
    }
}
