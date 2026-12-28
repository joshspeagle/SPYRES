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
    ControlDecl, ControlUse, Declaration, EndView, Ending, OtherDecl,
    OtherTimestepRule, OtherTorqueRule, OtherUse, OtherWindRule, StarHooks,
};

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
}

impl Default for BrakingShared {
    fn default() -> Self {
        Self {
            j_tot: 0.0,
            t_spindown: 1.0e100,
        }
    }
}

/// Evaluates the clamped magnetic-braking specific torque profile
/// (`cm^2 s^-2`) and redistributes residual torque to unclamped faces
/// (`magnetic_braking/src/run_star_extras.f90:131-149`).
///
/// Returns `(j_tot, t_spindown)` when braking is active, or `None` when
/// inactive (`mstar_dot == 0`, `j_tot <= 1e50`, or `v_rot <= 0.8e5`).
#[allow(clippy::too_many_arguments)]
pub fn eval_magnetic_braking_torque(
    bfield_g: f64,
    mstar_g: f64,
    r_phot_cm: f64,
    mstar_dot_g_s: f64,
    omega_avg_surf: f64,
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
    let v_rot = omega_avg_surf * r_phot_cm;
    if mstar_dot_g_s == 0.0 || j_tot <= 1.0e50 || v_rot <= 0.8e5 {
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
    /// Current mass-change rate supplied by the runner (`g s^-1`).
    pub mstar_dot_g_s: f64,
    shared: Arc<Mutex<BrakingShared>>,
}

impl Default for MagneticBraking {
    fn default() -> Self {
        Self {
            bfield_g: 500.0,
            spindown_factor: 30.0,
            mstar_dot_g_s: 0.0,
            shared: Arc::default(),
        }
    }
}

impl MagneticBraking {
    /// Parses `x_ctrl(1)` and `x_ctrl(2)` from case values.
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
        Ok(Self {
            bfield_g: parse_opt("x_ctrl(1)", 500.0)?,
            spindown_factor: parse_opt("x_ctrl(2)", 30.0)?,
            mstar_dot_g_s: 0.0,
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
        let mstar_dot_g_s = self.mstar_dot_g_s;
        let shared = Arc::clone(&self.shared);
        Some(Arc::new(move |view, out| {
            let mstar_g: f64 =
                view.state.dm.iter().sum::<f64>() + view.state.inner.m;
            let r_phot_cm = view.state.ln_r[0].exp();
            let omega_surf = view.omega[0];
            if let Some((j_tot, t_spindown)) = eval_magnetic_braking_torque(
                bfield_g,
                mstar_g,
                r_phot_cm,
                mstar_dot_g_s,
                omega_surf,
                view.j_rot,
                view.dm_bar,
                view.dt_total,
                out,
            ) {
                if let Ok(mut s) = shared.lock() {
                    s.j_tot = j_tot;
                    s.t_spindown = t_spindown;
                }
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
            let j_surf = view
                .state
                .j_rot
                .as_deref()
                .and_then(|j| j.first())
                .copied()
                .unwrap_or(0.0);
            let r_surf = view.state.ln_r.first().copied().unwrap_or(0.0).exp();
            let v_rot = if r_surf > 0.0 { j_surf / r_surf } else { 0.0 };
            if st.j_tot > 1.0e50 && v_rot > 0.8e5 && st.t_spindown > 0.0 {
                Ok(Some(st.t_spindown / factor))
            } else {
                Ok(None)
            }
        }))
    }

    fn after_evolve(
        &mut self,
        view: &EndView<'_>,
    ) -> Result<Option<Ending>, String> {
        let r_surf = view.state.ln_r.first().copied().unwrap_or(0.0).exp();
        let j_surf = view
            .state
            .j_rot
            .as_deref()
            .and_then(|j| j.first())
            .copied()
            .unwrap_or(0.0);
        let v_rot = if r_surf > 0.0 { j_surf / r_surf } else { 0.0 };
        let line = if v_rot < 1.0e5 {
            format!("Test is ok: surf_avg_v_rot < 1 km/s ({v_rot:.3e} cm/s)")
        } else {
            format!("Test failed: surf_avg_v_rot > 1 km/s ({v_rot:.3e} cm/s)")
        };
        Ok(Some(Ending {
            values: vec![("surf_avg_v_rot_cm_s", v_rot)],
            lines: vec![line],
        }))
    }
}

/// Evaluates Brott et al. (2011) mass-loss rate (`Msun yr^-1`) matching
/// `binary/test_suite/double_bh/src/run_star_extras.f90:55-205`.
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
    if ignore_rlof_flag {
        return 0.0;
    }
    let z_div_z_solar = zbase / 0.017;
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
#[derive(Debug, Clone, Copy, Default)]
pub struct BrottWind {
    /// Suppress wind when `ignore_rlof_flag` is set (`src/run_star_extras.f90:100`).
    pub ignore_rlof_flag: bool,
}

impl StarHooks for BrottWind {
    fn declaration(&self) -> &Declaration {
        &DOUBLE_BH_DECL
    }

    fn other_wind(&self) -> Option<OtherWindRule> {
        let ignore = self.ignore_rlof_flag;
        Some(Arc::new(move |view| {
            let s = view.star;
            Ok(Some(eval_brott_wind(
                ignore,
                s.l_surf,
                s.m_surf,
                s.r_surf,
                s.t_surf,
                s.surface_h1,
                s.z_surf,
            )))
        }))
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
    fn jdot_ls_check_declares_use_other_torque_not_pointed() {
        let h = JdotLsCheck;
        assert!(h.other_torque().is_none());
        let d = h.declaration();
        assert_eq!(d.other_hooks.len(), 1);
        assert_eq!(d.other_hooks[0].name, "use_other_torque");
        assert!(matches!(d.other_hooks[0].usage, OtherUse::NotPointed(_)));
    }
}
