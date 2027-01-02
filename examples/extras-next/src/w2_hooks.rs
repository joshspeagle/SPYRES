// SPDX-License-Identifier: GPL-3.0-or-later
//! Case hooks for `magnetic_braking`, `double_bh`, and `jdot_ls_check`
//! (`#2225`, MESA `26.4.1`).
//!
//! - `magnetic_braking`: explicit wind-confinement magnetic-braking torque
//!   (`other_torque => magnetic_braking`, `src/run_star_extras.f90:46, 60-171`)
//!   with clamped-torque redistribution, plus the spindown timestep limit
//!   (`other_timestep_limit`, `:56, 271-293`) and end check (`:196-200`).
//! - `double_bh`: Brott et al. (2011) wind (`other_wind => brott_wind`,
//!   `binary/test_suite/double_bh/src/run_star_extras.f90:52-205`).
//! - `jdot_ls_check`: declares `use_other_torque = .true.` with no routine
//!   assigned in `extras_controls`, leaving `extra_jdot = 0`.

use std::sync::{Arc, Mutex};

use spyres_next_star::consts::{G, L_SUN, M_SUN, R_SUN};
use spyres_next_star::hooks::{
    CheckVerdict, ControlDecl, ControlUse, Declaration, EndView, Ending,
    FinishView, OtherDecl, OtherTimestepRule, OtherTorqueRule, OtherUse,
    OtherWindRule, StarHooks, StepAction,
};
use spyres_next_star::rotation::total_angular_momentum;

use crate::CaseValues;

const MAGNETIC_BRAKING_SHA256: &str =
    "8611ccc55afbcbc383271f2178251cfbeb4291eb34251b6d43645779359c8d27";
const DOUBLE_BH_SHA256: &str =
    "9b4a352b2ef516d905b4835ef1624c50a9743abe00b990dabd8d238b763b9e20";
const JDOT_LS_CHECK_SHA256: &str =
    "75739c146731d8679819cb2c06186823f80fb8b573281e86635097351ade06b6";

static MAGNETIC_BRAKING_DECL: Declaration = Declaration {
    extras_sha256: MAGNETIC_BRAKING_SHA256,
    controls: &[
        ControlDecl {
            name: "x_ctrl(1)",
            usage: ControlUse::Hook("magnetic_braking"),
            reads: "src/run_star_extras.f90:77",
        },
        ControlDecl {
            name: "x_ctrl(2)",
            usage: ControlUse::Hook("other_timestep_limit"),
            reads: "src/run_star_extras.f90:289",
        },
        ControlDecl {
            name: "x_logical_ctrl(1)",
            usage: ControlUse::OutputOnly("diagnostic torque trace"),
            reads: "src/run_star_extras.f90:122, 164",
        },
    ],
    not_written: &["src/run_star_extras.f90:250-268 (extra profile column)"],
    redo_or_retry: &[],
    redo: &[],
    other_hooks: &[
        OtherDecl {
            name: "use_other_torque",
            usage: OtherUse::Hook("other_torque"),
            reads: "src/run_star_extras.f90:46, 60-171",
        },
        OtherDecl {
            name: "use_other_timestep_limit",
            usage: OtherUse::Hook("other_timestep_limit"),
            reads: "src/run_star_extras.f90:56, 271-293",
        },
    ],
};

static DOUBLE_BH_DECL: Declaration = Declaration {
    extras_sha256: DOUBLE_BH_SHA256,
    controls: &[],
    not_written: &[],
    redo_or_retry: &[],
    redo: &[],
    other_hooks: &[OtherDecl {
        name: "use_other_wind",
        usage: OtherUse::Hook("other_wind"),
        reads: "src/run_star_extras.f90:52, 55-205",
    }],
};

static JDOT_LS_CHECK_DECL: Declaration = Declaration {
    extras_sha256: JDOT_LS_CHECK_SHA256,
    controls: &[],
    not_written: &["src/run_star_extras.f90:82-119 (4 extra history columns)"],
    redo_or_retry: &[],
    redo: &[],
    other_hooks: &[OtherDecl {
        name: "use_other_torque",
        usage: OtherUse::NotPointed(
            "extras_controls never assigns s% other_torque, so MESA leaves \
             extra_jdot = 0",
        ),
        reads: "src/run_star_extras.f90:33-51",
    }],
};

#[derive(Debug, Clone, Copy)]
struct BrakingShared {
    j_tot: f64,
    t_spindown: f64,
    j_start: Option<f64>,
    j_end: f64,
    pending_step_key: Option<(u64, u64)>,
    pending_torque_dt: f64,
    torque_dt_sum: f64,
    torque_calls: u64,
}

impl Default for BrakingShared {
    fn default() -> Self {
        Self {
            j_tot: 0.0,
            t_spindown: 1.0e100,
            j_start: None,
            j_end: 0.0,
            pending_step_key: None,
            pending_torque_dt: 0.0,
            torque_dt_sum: 0.0,
            torque_calls: 0,
        }
    }
}

/// Evaluates the clamped magnetic-braking specific torque profile
/// (`cm^2 s^-2`) and redistributes residual torque to unclamped faces
/// (`magnetic_braking/src/run_star_extras.f90:93-149`).
///
/// Returns `(j_tot, t_spindown)` when braking is active, or `None` when
/// inactive (`mstar_dot == 0`, `j_tot <= 1e50`, or `v_rot_avg_surf <= 0.8e5`).
#[allow(clippy::too_many_arguments)]
pub fn eval_magnetic_braking_torque(
    bfield_g: f64,
    mstar_g: f64,
    r_phot_cm: f64,
    mstar_dot_g_s: f64,
    omega_avg_surf: f64,
    v_rot_avg_surf: f64,
    j_rot: &[f64],
    dm_bar: &[f64],
    dt_s: f64,
    extra_jdot: &mut [f64],
) -> Option<(f64, f64)> {
    let nz = j_rot.len();
    extra_jdot.fill(0.0);
    if nz == 0 || dt_s <= 0.0 {
        return None;
    }
    let j_tot: f64 = j_rot.iter().zip(dm_bar).map(|(j, m)| j * m).sum();
    if mstar_dot_g_s == 0.0 || j_tot <= 1.0e50 || v_rot_avg_surf <= 0.8e5 {
        return None;
    }
    let vinf = 1.92 * (2.0 * G * mstar_g / r_phot_cm).sqrt();
    let eta = (r_phot_cm * bfield_g).powi(2) / (mstar_dot_g_s.abs() * vinf);
    let j_dot = (2.0 / 3.0)
        * mstar_dot_g_s
        * omega_avg_surf
        * r_phot_cm
        * r_phot_cm
        * eta;
    let t_spindown = (j_tot / j_dot).abs();
    #[allow(clippy::cast_precision_loss)]
    let nz_f = nz as f64;
    let mut residual = 0.0_f64;
    let mut clamped = 0_usize;
    for k in 0..nz {
        let cap = (j_rot[k] / dt_s).abs();
        let val = j_dot / (nz_f * dm_bar[k]);
        if val.abs() > cap {
            residual -= (val.abs() - cap) * dm_bar[k];
            extra_jdot[k] = -j_rot[k] / dt_s;
            clamped += 1;
        } else {
            extra_jdot[k] = val;
        }
    }
    if clamped < nz && residual != 0.0 {
        #[allow(clippy::cast_precision_loss)]
        let rem = (nz - clamped) as f64;
        for k in 0..nz {
            let cap = (j_rot[k] / dt_s).abs();
            if extra_jdot[k].abs() < cap {
                extra_jdot[k] += residual / (rem * dm_bar[k]);
            }
        }
    }
    Some((j_tot, t_spindown))
}

/// Hooks for `star/test_suite/magnetic_braking`.
#[derive(Debug, Clone)]
pub struct MagneticBraking {
    /// Surface magnetic field `x_ctrl(1)` (G, default `500.0`).
    pub bfield_g: f64,
    /// Spindown timestep multiplier `x_ctrl(2)` (default `30.0`).
    pub spindown_factor: f64,
    /// Whether `use_other_torque` is enabled (`false` in `inlist_zams` prep).
    pub braking_active: bool,
    /// Whether this part enables rotation (so ending without `j_rot` fails).
    pub rotation_expected: bool,
    shared: Arc<Mutex<BrakingShared>>,
}

impl Default for MagneticBraking {
    fn default() -> Self {
        Self {
            bfield_g: 500.0,
            spindown_factor: 30.0,
            braking_active: true,
            rotation_expected: true,
            shared: Arc::default(),
        }
    }
}

impl MagneticBraking {
    /// Parses `x_ctrl(1)`, `x_ctrl(2)`, `use_other_torque`, and rotation
    /// flags from case values.
    ///
    /// # Errors
    /// Returns an error if a supplied control value cannot be parsed as `f64`.
    pub fn from_values(values: &dyn CaseValues) -> Result<Self, String> {
        let parse_opt = |name: &str, default: f64| -> Result<f64, String> {
            match values.value(name) {
                Some(raw) => raw
                    .replace(['d', 'D'], "e")
                    .parse::<f64>()
                    .map_err(|e| format!("{name} = {raw:?}: {e}")),
                None => Ok(default),
            }
        };
        let is_true = |name: &str| -> bool {
            values.value(name).is_some_and(|raw| {
                let v = raw.trim().to_ascii_lowercase();
                v == ".true." || v == "true" || v == ".t."
            })
        };
        let braking_active =
            values.value("use_other_torque").is_none_or(|raw| {
                let v = raw.trim().to_ascii_lowercase();
                v != ".false." && v != "false" && v != ".f."
            });
        let rotation_expected = braking_active
            || is_true("near_zams_relax_omega_div_omega_crit")
            || is_true("change_rotation_flag");
        Ok(Self {
            bfield_g: parse_opt("x_ctrl(1)", 500.0)?,
            spindown_factor: parse_opt("x_ctrl(2)", 30.0)?,
            braking_active,
            rotation_expected,
            shared: Arc::default(),
        })
    }
}

impl StarHooks for MagneticBraking {
    fn declaration(&self) -> &Declaration {
        &MAGNETIC_BRAKING_DECL
    }

    fn other_torque(&self) -> Option<OtherTorqueRule> {
        let bfield_g = self.bfield_g;
        let shared = Arc::clone(&self.shared);
        Some(Arc::new(move |view, out| {
            let mstar_g: f64 =
                view.state.dm.iter().sum::<f64>() + view.state.inner.m;
            let j_tot_now: f64 =
                view.j_rot.iter().zip(view.dm_bar).map(|(j, m)| j * m).sum();
            let active = eval_magnetic_braking_torque(
                bfield_g,
                mstar_g,
                view.r_phot_cm,
                view.mstar_dot,
                view.omega_avg_surf,
                view.v_rot_avg_surf,
                view.j_rot,
                view.dm_bar,
                view.dt_total,
                out,
            );
            let torque_dt = out
                .iter()
                .zip(view.dm_bar)
                .map(|(jd, m)| jd * m)
                .sum::<f64>()
                * view.dt_total;
            let key = (view.state.age.to_bits(), view.dt_total.to_bits());
            let mut s = shared
                .lock()
                .map_err(|_| "magnetic_braking: poisoned state".to_owned())?;
            s.j_start.get_or_insert(j_tot_now);
            // Sum both `premix_omega` halves of the same try `(age, dt)`;
            // a new step or retried `dt` resets pending torque.
            if s.pending_step_key == Some(key) {
                s.pending_torque_dt += torque_dt;
            } else {
                s.pending_step_key = Some(key);
                s.pending_torque_dt = torque_dt;
            }
            s.torque_calls += 1;
            if let Some((j_tot, t_spindown)) = active {
                s.j_tot = j_tot;
                s.t_spindown = t_spindown;
            }
            Ok(())
        }))
    }

    fn other_timestep_limit(&self) -> Option<OtherTimestepRule> {
        let factor = self.spindown_factor;
        let shared = Arc::clone(&self.shared);
        Some(Arc::new(move |view| {
            if factor <= 0.0 {
                return Ok(None);
            }
            let st = shared
                .lock()
                .map_err(|_| "magnetic_braking: poisoned state".to_owned())?;
            if view.state.j_rot.is_none() {
                // Before near-ZAMS rotation starts, j_rot is not present yet.
                return Ok(None);
            }
            let v_rot = view.v_rot_avg_surf.ok_or_else(|| {
                "magnetic_braking: missing v_rot_avg_surf in timestep limit"
                    .to_owned()
            })?;
            if st.j_tot > 1.0e50 && v_rot > 0.8e5 && st.t_spindown > 0.0 {
                Ok(Some(st.t_spindown / factor))
            } else {
                Ok(None)
            }
        }))
    }

    fn finish_step(
        &mut self,
        view: &FinishView<'_>,
        stopping: bool,
    ) -> Result<StepAction, String> {
        let _ = stopping;
        let mut s = self
            .shared
            .lock()
            .map_err(|_| "magnetic_braking: poisoned state".to_owned())?;
        s.torque_dt_sum += s.pending_torque_dt;
        s.pending_torque_dt = 0.0;
        s.pending_step_key = None;
        s.j_end = total_angular_momentum(view.state);
        Ok(StepAction::Continue)
    }

    fn after_evolve(
        &mut self,
        view: &EndView<'_>,
    ) -> Result<Option<Ending>, String> {
        if self.rotation_expected && view.state.j_rot.is_none() {
            return Err(
                "magnetic_braking: BAD (rotating run ended without j_rot)"
                    .to_owned(),
            );
        }
        if !self.braking_active {
            return Ok(None);
        }
        const V_ROT_LIMIT_CM_S: f64 = 1.0e5;
        if view.state.j_rot.is_none() {
            return Err("magnetic_braking: BAD (missing j_rot at end of run)"
                .to_owned());
        }
        let v_rot = view.end_diags.and_then(|d| d.v_rot_avg_surf).ok_or_else(
            || {
                "magnetic_braking: BAD (missing v_rot_avg_surf at end of run)"
                    .to_owned()
            },
        )?;
        let (j_start, j_end, sum_tdt, torque_calls) = {
            let s = self
                .shared
                .lock()
                .map_err(|_| "magnetic_braking: poisoned state".to_owned())?;
            let j_end = if s.j_end > 0.0 {
                s.j_end
            } else {
                total_angular_momentum(view.state)
            };
            (
                s.j_start.unwrap_or(0.0),
                j_end,
                s.torque_dt_sum,
                s.torque_calls,
            )
        };
        let dj = j_end - j_start;
        let residual = dj - sum_tdt;
        let resid_pct = if dj.abs() > 0.0 {
            100.0 * residual / dj.abs()
        } else {
            0.0
        };
        let j_line = format!(
            "magnetic_braking J_check: J_start={j_start:.6e} J_end={j_end:.6e} \
             dJ={dj:.6e} sum_torque_dt={sum_tdt:.6e} \
             residual={residual:.6e} ({resid_pct:+.3}%, incl. wind loss) \
             calls={torque_calls}"
        );
        let (line, check_verdict) = if view.stop.starts_with("max_steps") {
            (
                format!(
                    "skipped on {}: end check not reached; \
                     surf_avg_v_rot={v_rot:.3e} cm/s (limit < \
                     {V_ROT_LIMIT_CM_S:.3e} cm/s)",
                    view.stop
                ),
                CheckVerdict::None,
            )
        } else if !(v_rot < V_ROT_LIMIT_CM_S) {
            (
                format!(
                    "BAD — Test failed: surf_avg_v_rot={v_rot:.3e} cm/s >= limit \
                     {V_ROT_LIMIT_CM_S:.3e} cm/s (1.0 km/s); {j_line}"
                ),
                CheckVerdict::Failed,
            )
        } else if torque_calls == 0 {
            (
                format!(
                    "BAD — 0 torque calls checked on {}; \
                     surf_avg_v_rot={v_rot:.3e} cm/s (limit < \
                     {V_ROT_LIMIT_CM_S:.3e} cm/s)",
                    view.stop
                ),
                CheckVerdict::Failed,
            )
        } else {
            (
                format!(
                    "GOOD — Test is ok: surf_avg_v_rot={v_rot:.3e} cm/s < limit \
                     {V_ROT_LIMIT_CM_S:.3e} cm/s (1.0 km/s)"
                ),
                CheckVerdict::Passed,
            )
        };
        Ok(Some(Ending {
            values: vec![
                ("surf_avg_v_rot_cm_s", v_rot),
                ("j_start", j_start),
                ("j_end", j_end),
                ("dj", dj),
                ("sum_torque_dt", sum_tdt),
            ],
            lines: vec![j_line, line],
            verdict: check_verdict,
        }))
    }
}

/// Evaluates Brott et al. (2011) mass-loss rate (`Msun yr^-1`) matching
/// `binary/test_suite/double_bh/src/run_star_extras.f90:55-205` (`z_solar =
/// 0.017`).
#[must_use]
pub fn eval_brott_wind(
    ignore_rlof_flag: bool,
    l_surf: f64,
    m_surf: f64,
    r_surf: f64,
    t_surf: f64,
    xs: f64,
    zbase: f64,
) -> f64 {
    eval_brott_wind_with_zsolar(
        ignore_rlof_flag,
        l_surf,
        m_surf,
        r_surf,
        t_surf,
        xs,
        zbase,
        0.017,
    )
}

/// [`eval_brott_wind`] parameterized by solar reference metallicity `z_solar`
/// (e.g. `0.017` for `double_bh`, `0.0142` Asplund+ 2009 for `ppisn`).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn eval_brott_wind_with_zsolar(
    ignore_rlof_flag: bool,
    l_surf: f64,
    m_surf: f64,
    r_surf: f64,
    t_surf: f64,
    xs: f64,
    zbase: f64,
    z_solar: f64,
) -> f64 {
    if ignore_rlof_flag {
        return 0.0;
    }
    let z_div_z_solar = zbase / z_solar;
    if !(z_div_z_solar > 0.0 && l_surf > 0.0 && m_surf > 0.0 && r_surf > 0.0) {
        return 0.0;
    }
    let teff_jump =
        1.0e3 * (61.2 + 2.59 * (-13.636 + 0.889 * z_div_z_solar.log10()));
    let alfa_vink = if t_surf > 27_500.0 {
        1.0
    } else if t_surf < 22_500.0 {
        0.0
    } else {
        let dt = 100.0;
        if t_surf > teff_jump + dt {
            1.0
        } else if t_surf < teff_jump - dt {
            0.0
        } else {
            (t_surf - (teff_jump - dt)) / (2.0 * dt)
        }
    };
    let w1 = if alfa_vink > 0.0 {
        let vinf_div_vesc = 2.6 * z_div_z_solar.powf(0.13);
        let lt = (t_surf / 4.0e4).log10();
        let log_mdot = -6.697 + 2.194 * (l_surf / L_SUN / 1.0e5).log10()
            - 1.313 * (m_surf / M_SUN / 30.0).log10()
            - 1.226 * (vinf_div_vesc / 2.0).log10()
            + 0.933 * lt
            - 10.92 * lt * lt
            + 0.85 * z_div_z_solar.log10();
        10.0_f64.powf(log_mdot)
    } else {
        0.0
    };
    let w2 = if alfa_vink < 1.0 {
        let vinf_div_vesc = 1.3 * z_div_z_solar.powf(0.13);
        let log_mdot = -6.688 + 2.210 * (l_surf / L_SUN / 1.0e5).log10()
            - 1.339 * (m_surf / M_SUN / 30.0).log10()
            - 1.601 * (vinf_div_vesc / 2.0).log10()
            + 1.07 * (t_surf / 2.0e4).log10()
            + 0.85 * z_div_z_solar.log10();
        10.0_f64.powf(log_mdot)
    } else {
        0.0
    };
    let vink_wind = alfa_vink * w1 + (1.0 - alfa_vink) * w2;
    let nieu_wind = 10.0_f64.powf(
        -14.02
            + 1.24 * (l_surf / L_SUN).log10()
            + 0.16 * (m_surf / M_SUN).log10()
            + 0.81 * (r_surf / R_SUN).log10()
            + 0.85 * z_div_z_solar.log10(),
    );
    let hamann_wind = 0.1
        * 10.0_f64.powf(
            -11.95 + 1.5 * (l_surf / L_SUN).log10() - 2.85 * xs
                + 0.85 * z_div_z_solar.log10(),
        );
    if t_surf < teff_jump {
        vink_wind.max(nieu_wind)
    } else {
        let alfa = if xs > 0.7 {
            1.0
        } else if xs > 0.4 {
            (xs - 0.4) / 0.3
        } else {
            0.0
        };
        alfa * vink_wind + (1.0 - alfa) * hamann_wind
    }
}

/// Hooks for `binary/test_suite/double_bh`.
#[derive(Debug, Clone)]
pub struct BrottWind {
    /// Suppress wind when `ignore_rlof_flag` is set (`src/run_star_extras.f90:100`).
    pub ignore_rlof_flag: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// Optional `&kap zbase` override (used in place of `s.z_surf` when set).
    pub zbase: Option<f64>,
}

impl Default for BrottWind {
    fn default() -> Self {
        Self {
            ignore_rlof_flag: std::sync::Arc::new(
                std::sync::atomic::AtomicBool::new(false),
            ),
            zbase: None,
        }
    }
}

impl BrottWind {
    /// Parses optional `&kap zbase` from `values`.
    ///
    /// # Errors
    /// Returns an error if `zbase` is present and cannot be parsed.
    pub fn from_values(values: &dyn CaseValues) -> Result<Self, String> {
        let zbase = match values.value("zbase") {
            Some(v) => Some(
                v.trim()
                    .replace(['d', 'D'], "e")
                    .parse::<f64>()
                    .map_err(|e| format!("zbase = {v:?}: {e}"))?,
            ),
            None => None,
        };
        Ok(Self {
            ignore_rlof_flag: std::sync::Arc::new(
                std::sync::atomic::AtomicBool::new(false),
            ),
            zbase,
        })
    }

    /// Attaches a shared live `ignore_rlof_flag` flag updated by
    /// `DoubleBhExtras`.
    #[must_use]
    pub fn with_ignore_rlof_flag(
        mut self,
        flag: std::sync::Arc<std::sync::atomic::AtomicBool>,
    ) -> Self {
        self.ignore_rlof_flag = flag;
        self
    }
}

impl StarHooks for BrottWind {
    fn declaration(&self) -> &Declaration {
        &DOUBLE_BH_DECL
    }

    fn other_wind(&self) -> Option<OtherWindRule> {
        let ignore = Arc::clone(&self.ignore_rlof_flag);
        let zbase = self.zbase;
        Some(Arc::new(move |view| {
            let s = view.star;
            let z = zbase.filter(|&zv| zv > 0.0).unwrap_or(s.z_surf);
            let flag = ignore.load(std::sync::atomic::Ordering::Relaxed);
            Ok(Some(eval_brott_wind(
                flag,
                s.l_surf,
                s.m_surf,
                s.r_surf,
                s.t_surf,
                s.surface_h1,
                z,
            )))
        }))
    }
}

/// Binary finish-step hook matching `binary/test_suite/double_bh/src/run_binary_extras.f90:161-259`.
#[derive(Debug, Clone)]
pub struct DoubleBhExtras {
    /// Shared `ignore_rlof_flag` also read by [`BrottWind`].
    pub ignore_rlof_flag: Arc<std::sync::atomic::AtomicBool>,
}

impl DoubleBhExtras {
    /// Creates a new [`DoubleBhExtras`] sharing `ignore_rlof_flag`.
    #[must_use]
    pub fn new(ignore_rlof_flag: Arc<std::sync::atomic::AtomicBool>) -> Self {
        Self { ignore_rlof_flag }
    }
}

impl spyres_next_lab::binary_run::BinaryExtrasHook for DoubleBhExtras {
    fn on_init(&mut self, ignore_rlof_flag: bool, _initial_period_s: f64) {
        self.ignore_rlof_flag
            .store(ignore_rlof_flag, std::sync::atomic::Ordering::Relaxed);
    }

    fn finish_step(
        &mut self,
        stars: &[spyres_next_lab::binary_run::BinaryStarSummary; 2],
        ignore_rlof_flag: bool,
        point_mass_i: usize,
        rl_relative_gap: [f64; 2],
        initial_period_s: f64,
        drv: &mut dyn spyres_next_lab::binary_run::BinaryFinishMut,
    ) -> Result<spyres_next_lab::binary_run::BinaryExtrasAction, String> {
        use spyres_next_lab::binary_run::BinaryExtrasAction;
        self.ignore_rlof_flag
            .store(ignore_rlof_flag, std::sync::atomic::Ordering::Relaxed);
        let s1 = &stars[0];
        let s2 = &stars[1];
        let lnuc_over_l = if s1.l_surf_erg_s != 0.0 {
            (s1.l_nuc_erg_s / s1.l_surf_erg_s).abs().log10().abs()
        } else {
            f64::INFINITY
        };
        if ignore_rlof_flag && lnuc_over_l < 0.005 && s1.age_yr > 1.0e2 {
            if rl_relative_gap[0] > 0.320_819_224 {
                return Ok(BinaryExtrasAction::Terminate(
                    "Terminate due to overflow of L2 at ZAMS".to_owned(),
                ));
            }
            if rl_relative_gap[0] > 0.0 {
                eprintln!("model is overflowing at ZAMS");
                drv.set_max_implicit_abs_mdot(1.0e-3);
            } else {
                eprintln!("model is not overflowing at ZAMS");
            }
            drv.set_ignore_rlof_flag(false);
            self.ignore_rlof_flag
                .store(false, std::sync::atomic::Ordering::Relaxed);
            drv.set_terminate_if_l2_overflow(true);
            eprintln!("Engage RLOF!");
        } else if ignore_rlof_flag && (lnuc_over_l > 0.005 || s1.age_yr < 1.0e2)
        {
            drv.set_period_eccentricity(initial_period_s, 0.0)?;
        }

        if s1.center_h1 > 1.0e-3 && (s1.center_he4 - s1.surface_he4) > 0.2 {
            return Ok(BinaryExtrasAction::Terminate(
                "Terminate due to primary not evolving homogeneously"
                    .to_owned(),
            ));
        }
        if s2.center_h1 > 1.0e-3 && (s2.center_he4 - s2.surface_he4) > 0.2 {
            return Ok(BinaryExtrasAction::Terminate(
                "Terminate due to secondary not evolving homogeneously"
                    .to_owned(),
            ));
        }

        if point_mass_i == 0 {
            if s1.center_he4 < 1.0e-5 {
                drv.set_point_mass_i(1)?;
            } else if s2.center_he4 < 1.0e-5 {
                drv.set_point_mass_i(2)?;
            }
        }
        if point_mass_i == 1 && s2.center_he4 < 1.0e-5 {
            return Ok(BinaryExtrasAction::Terminate(
                "Terminate due to helium depletion".to_owned(),
            ));
        }
        if point_mass_i == 2 && s1.center_he4 < 1.0e-5 {
            return Ok(BinaryExtrasAction::Terminate(
                "Terminate due to helium depletion".to_owned(),
            ));
        }
        Ok(BinaryExtrasAction::KeepGoing)
    }
}

/// Declaration hook for `binary/test_suite/jdot_ls_check` (`use_other_torque`
/// is set in `inlist1:39` but never pointed in `extras_controls`).
#[derive(Debug, Clone, Copy, Default)]
pub struct JdotLsCheck;

impl StarHooks for JdotLsCheck {
    fn declaration(&self) -> &Declaration {
        &JDOT_LS_CHECK_DECL
    }
}

#[cfg(test)]
mod tests {
    use spyres_next_star::consts::{L_SUN, M_SUN, R_SUN};
    use spyres_next_star::hooks::{OtherUse, StarHooks};

    use super::{
        eval_brott_wind, eval_magnetic_braking_torque, BrottWind, JdotLsCheck,
        MagneticBraking,
    };

    #[test]
    fn brott_wind_respects_ignore_rlof_and_is_positive_when_active() {
        let off = eval_brott_wind(
            true,
            1.0e5 * L_SUN,
            30.0 * M_SUN,
            10.0 * R_SUN,
            3.5e4,
            0.7,
            0.017,
        );
        assert_eq!(off, 0.0);
        let on = eval_brott_wind(
            false,
            1.0e5 * L_SUN,
            30.0 * M_SUN,
            10.0 * R_SUN,
            3.5e4,
            0.7,
            0.017,
        );
        assert!(on.is_finite() && on > 0.0);
        assert!(BrottWind::default().other_wind().is_some());
    }

    #[test]
    fn magnetic_braking_redistributes_clamped_torque_conservatively() {
        let nz = 4;
        let dm_bar = vec![1.0e32; nz];
        let j_rot = vec![1.0e18, 1.0e22, 1.0e22, 1.0e22];
        let mut out = vec![0.0; nz];
        let res = eval_magnetic_braking_torque(
            500.0,
            10.0 * M_SUN,
            5.0 * R_SUN,
            -1.0e-6 * M_SUN / 3.15576e7,
            1.0e-4,
            1.0e-4 * 5.0 * R_SUN,
            &j_rot,
            &dm_bar,
            1.0e12,
            &mut out,
        );
        assert!(res.is_some());
        assert!((out[0].abs() - (j_rot[0] / 1.0e12).abs()).abs() < 1.0e-6);
        let hooks = MagneticBraking::default();
        assert!(hooks.other_torque().is_some());
        assert!(hooks.other_timestep_limit().is_some());
    }

    #[test]
    fn magnetic_braking_reads_view_mstar_dot_and_fails_bad_end_check() {
        use spyres_next_engine::state::State;
        use spyres_next_star::hooks::{CheckVerdict, EndView, OtherTorqueView};
        use spyres_next_star::report::Report;
        use spyres_next_star::species::Species;

        let sp = Species::new(
            vec!["h1".into(), "he4".into()],
            vec![1.0, 4.0],
            vec![1.0, 2.0],
        )
        .unwrap();
        let mut st = State {
            dm: vec![2.5 * M_SUN; 4],
            ln_r: vec![(5.0 * R_SUN).ln(); 4],
            j_rot: Some(vec![1.0e22; 4]),
            ..State::default()
        };
        let omega = [1.0e-4; 4];
        let i_rot = [1.0e26; 4];
        let dm_bar = [2.5 * M_SUN; 4];
        let mut out = [0.0; 4];
        let mut hooks = MagneticBraking::default();
        let rule = hooks.other_torque().unwrap();
        let view = OtherTorqueView {
            state: &st,
            omega: &omega,
            i_rot: &i_rot,
            j_rot: st.j_rot.as_deref().unwrap(),
            dm_bar: &dm_bar,
            dt_total: 1.0e12,
            mstar_dot: -1.0e-6 * M_SUN / 3.15576e7,
            omega_avg_surf: 1.0e-4,
            v_rot_avg_surf: 1.0e-4 * 5.0 * R_SUN,
            r_phot_cm: 5.0 * R_SUN,
        };
        rule(&view, &mut out).unwrap();
        assert!(out.iter().all(|&v| v < 0.0), "{out:?}");
        let expected_first_tdt =
            out.iter().zip(dm_bar).map(|(jd, m)| jd * m).sum::<f64>()
                * view.dt_total;
        assert!(expected_first_tdt < 0.0);

        // Second `premix_omega` half with zero torque must NOT overwrite the
        // first half's nonzero `pending_torque_dt`.
        let zero_view = OtherTorqueView {
            v_rot_avg_surf: 0.0,
            ..view
        };
        rule(&zero_view, &mut out).unwrap();
        assert!(out.iter().all(|&v| v == 0.0));
        let _ = hooks.finish_step(
            &spyres_next_star::hooks::FinishView {
                state: &st,
                species: &sp,
                derived: &spyres_next_engine::state::Derived::default(),
                net: &spyres_next_engine::micro::NetOut::default(),
                row: &spyres_next_star::run::HistoryRow::default(),
                report: &Report::new(
                    &st,
                    &sp,
                    &[],
                    spyres_next_star::report::ReportControls::default(),
                ),
                pulse: None,
                gyre_aux: None,
                drag_energy_total: None,
            },
            false,
        );

        let fast_diags = spyres_next_star::hooks::EndDiags {
            v_rot_avg_surf: Some(1.0e-4 * 5.0 * R_SUN),
            ..spyres_next_star::hooks::EndDiags::default()
        };
        let slow_diags = spyres_next_star::hooks::EndDiags {
            v_rot_avg_surf: Some(1.0e4),
            ..spyres_next_star::hooks::EndDiags::default()
        };
        let rep = Report::new(
            &st,
            &sp,
            &[],
            spyres_next_star::report::ReportControls::default(),
        );
        let err = hooks
            .after_evolve(&EndView {
                state: &st,
                species: &sp,
                report: &rep,
                stop: "xa_central_lower_limit",
                brunt_n2_comp: None,
                end_diags: Some(&fast_diags),
            })
            .unwrap()
            .unwrap();
        assert_eq!(err.verdict, CheckVerdict::Failed);
        assert!(
            err.lines[1].contains("Test failed")
                && err.lines[1].contains("J_check"),
            "{:?}",
            err.lines
        );

        // No torque check on a non-max_steps stop must fail as BAD.
        let mut cold = MagneticBraking::default();
        st.j_rot = Some(vec![1.0; 4]);
        let rep = Report::new(
            &st,
            &sp,
            &[],
            spyres_next_star::report::ReportControls::default(),
        );
        let bad = cold
            .after_evolve(&EndView {
                state: &st,
                species: &sp,
                report: &rep,
                stop: "xa_central_lower_limit",
                brunt_n2_comp: None,
                end_diags: Some(&slow_diags),
            })
            .unwrap()
            .unwrap();
        assert_eq!(bad.verdict, CheckVerdict::Failed);
        assert!(bad.lines[1].contains("BAD"), "{:?}", bad.lines);

        // Early max_steps stop reports CheckVerdict::None.
        let early = cold
            .after_evolve(&EndView {
                state: &st,
                species: &sp,
                report: &rep,
                stop: "max_steps",
                brunt_n2_comp: None,
                end_diags: Some(&slow_diags),
            })
            .unwrap()
            .unwrap();
        assert_eq!(early.verdict, CheckVerdict::None);

        // Active torque check + v_rot_avg_surf < 1 km/s passes and preserves
        // the first half's accumulated `sum_torque_dt`.
        let ok = hooks
            .after_evolve(&EndView {
                state: &st,
                species: &sp,
                report: &rep,
                stop: "xa_central_lower_limit",
                brunt_n2_comp: None,
                end_diags: Some(&slow_diags),
            })
            .unwrap()
            .unwrap();
        assert_eq!(ok.verdict, CheckVerdict::Passed);
        assert!(ok.lines[0].contains("J_check"), "{:?}", ok.lines);
        let sum_tdt = ok
            .values
            .iter()
            .find(|(k, _)| *k == "sum_torque_dt")
            .unwrap()
            .1;
        assert!(
            (sum_tdt - expected_first_tdt).abs()
                < 1.0e-6 * expected_first_tdt.abs(),
            "sum_tdt={sum_tdt:e} expected={expected_first_tdt:e}"
        );
        assert!(ok.lines[1].contains("GOOD"), "{:?}", ok.lines);
        assert!(ok.lines[1].contains("Test is ok"), "{:?}", ok.lines);

        // Missing j_rot on a rotating run must fail as BAD.
        st.j_rot = None;
        let rep = Report::new(
            &st,
            &sp,
            &[],
            spyres_next_star::report::ReportControls::default(),
        );
        let missing = hooks
            .after_evolve(&EndView {
                state: &st,
                species: &sp,
                report: &rep,
                stop: "xa_central_lower_limit",
                brunt_n2_comp: None,
                end_diags: None,
            })
            .unwrap_err();
        assert!(missing.contains("BAD"), "{missing}");

        // Prep stage (`use_other_torque = .false.`, no rotation) skips end
        // check cleanly.
        let mut prep = MagneticBraking {
            braking_active: false,
            rotation_expected: false,
            ..MagneticBraking::default()
        };
        assert_eq!(
            prep.after_evolve(&EndView {
                state: &st,
                species: &sp,
                report: &rep,
                stop: "Lnuc_div_L_zams_limit",
                brunt_n2_comp: None,
                end_diags: None,
            })
            .unwrap(),
            None
        );

        // Non-braking rotating part ending without j_rot must fail loudly.
        let mut rot_no_brake = MagneticBraking {
            braking_active: false,
            rotation_expected: true,
            ..MagneticBraking::default()
        };
        assert!(rot_no_brake
            .after_evolve(&EndView {
                state: &st,
                species: &sp,
                report: &rep,
                stop: "xa_central_lower_limit",
                brunt_n2_comp: None,
                end_diags: None,
            })
            .is_err());
    }

    #[test]
    fn jdot_ls_check_declares_use_other_torque_not_pointed() {
        let h = JdotLsCheck;
        assert!(h.other_torque().is_none());
        let d = h.declaration();
        assert_eq!(d.other_hooks.len(), 1);
        assert_eq!(d.other_hooks[0].name, "use_other_torque");
        assert!(matches!(d.other_hooks[0].usage, OtherUse::NotPointed(_)));
    }
}
