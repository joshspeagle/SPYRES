// SPDX-License-Identifier: GPL-3.0-or-later
//! Case hooks for `conductive_flame`
//! (`star/test_suite/conductive_flame/src/run_star_extras.f90`):
//! - `build_isothermal_ball` (`:39-148`) via [`StarHooks::start_model`]
//! - `constant_surface_PT` (`:151-180`) via [`StarHooks::other_surface_pt`]
//! - `flame_properties` (`:250-277`)
//! - `extras_finish_step` (`:459-495`) stopping at `flame_position > 0.5 r(1)`
//! - `extras_after_evolve` (`:498-541`) checking flame speed & width within 10%
//!   of `x_ctrl(9)` and `x_ctrl(10)`.

use std::sync::{Arc, Mutex, PoisonError};

use spyres_next_engine::state::{InnerBoundary, SpeciesMajor, State};
use spyres_next_star::consts::{FOUR_PI, M_SUN};
use spyres_next_star::hooks::{
    CheckVerdict, ControlDecl, ControlUse, Declaration, EndView, Ending,
    FinishView, OtherDecl, OtherUse, StarHooks, StepAction,
};
use spyres_next_star::init_mod::{LoadedModel, ModHeader, StartOverrides};
use spyres_next_star::recipe::StarConfig;
use spyres_next_star::species::Species;

use crate::CaseValues;

/// Declaration for `conductive_flame` (`src/run_star_extras.f90`).
pub const CONDUCTIVE_FLAME_DECL: Declaration = Declaration {
    extras_sha256:
        "f44e1b0596b11e3faa48667ee5f6edb532d0385222ebc2e85a3b1cf4fccaddf2",
    controls: &[
        ControlDecl {
            name: "x_integer_ctrl(1)",
            usage: ControlUse::Hook("build_isothermal_ball"),
            reads: "src/run_star_extras.f90:79",
        },
        ControlDecl {
            name: "x_ctrl(1)",
            usage: ControlUse::Hook("build_isothermal_ball"),
            reads: "src/run_star_extras.f90:91,411",
        },
        ControlDecl {
            name: "x_ctrl(2)",
            usage: ControlUse::Hook("build_isothermal_ball"),
            reads: "src/run_star_extras.f90:95,414",
        },
        ControlDecl {
            name: "x_ctrl(3)",
            usage: ControlUse::Hook("build_isothermal_ball"),
            reads: "src/run_star_extras.f90:96,417",
        },
        ControlDecl {
            name: "x_ctrl(4)",
            usage: ControlUse::Hook("build_isothermal_ball"),
            reads: "src/run_star_extras.f90:142,420",
        },
        ControlDecl {
            name: "x_ctrl(5)",
            usage: ControlUse::Hook("build_isothermal_ball"),
            reads: "src/run_star_extras.f90:143,423",
        },
        ControlDecl {
            name: "x_ctrl(6)",
            usage: ControlUse::Hook("build_isothermal_ball"),
            reads: "src/run_star_extras.f90:69",
        },
        ControlDecl {
            name: "x_ctrl(7)",
            usage: ControlUse::Hook("build_isothermal_ball"),
            reads: "src/run_star_extras.f90:70",
        },
        ControlDecl {
            name: "x_ctrl(8)",
            usage: ControlUse::Hook("build_isothermal_ball"),
            reads: "src/run_star_extras.f90:71",
        },
        ControlDecl {
            name: "x_ctrl(9)",
            usage: ControlUse::Hook("extras_after_evolve"),
            reads: "src/run_star_extras.f90:524",
        },
        ControlDecl {
            name: "x_ctrl(10)",
            usage: ControlUse::Hook("extras_after_evolve"),
            reads: "src/run_star_extras.f90:525",
        },
    ],
    not_written: &[
        "extra history columns r_flame and l_flame (src/run_star_extras.f90:323-336)",
        "extra history header items x_ctrl(1..5) (src/run_star_extras.f90:400-427)",
        "extras_photo_read / extras_photo_write (src/run_star_extras.f90:183-196)",
    ],
    redo_or_retry: &[],
    redo: &[],
    other_hooks: &[
        OtherDecl {
            name: "use_other_build_initial_model",
            usage: OtherUse::Hook("start_model"),
            reads: "src/run_star_extras.f90:212",
        },
        OtherDecl {
            name: "use_other_surface_pt",
            usage: OtherUse::Hook("other_surface_pt"),
            reads: "src/run_star_extras.f90:211",
        },
    ],
};

/// Parsed parameters for `build_isothermal_ball` and `extras_after_evolve`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConductiveFlameParams {
    /// `x_integer_ctrl(1)`: number of zones (`nz`).
    pub nz: usize,
    /// `x_ctrl(1)`: total mass (`g`).
    pub mass_g: f64,
    /// `x_ctrl(2)`: initial uniform density (`g cm^-3`).
    pub rho_c: f64,
    /// `x_ctrl(3)`: initial uniform temperature (`K`).
    pub t_c: f64,
    /// `x_ctrl(4)`: heated inner mass fraction (`q < q_heat`).
    pub q_heat: f64,
    /// `x_ctrl(5)`: heated inner temperature (`K`).
    pub t_heat: f64,
    /// `x_ctrl(6)`: `c12` mass fraction.
    pub x_c12: f64,
    /// `x_ctrl(7)`: `o16` mass fraction.
    pub x_o16: f64,
    /// `x_ctrl(8)`: `ne20` mass fraction.
    pub x_ne20: f64,
    /// `x_ctrl(9)`: expected flame speed (`cm s^-1`).
    pub expected_speed: f64,
    /// `x_ctrl(10)`: expected flame width (`cm`).
    pub expected_width: f64,
}

impl Default for ConductiveFlameParams {
    fn default() -> Self {
        Self {
            nz: 300,
            mass_g: 10.0,
            rho_c: 1.0e10,
            t_c: 2.0e8,
            q_heat: 1.0e-4,
            t_heat: 5.0e9,
            x_c12: 0.5,
            x_o16: 0.5,
            x_ne20: 0.0,
            expected_speed: 1.695e7,
            expected_width: 3.072e-5,
        }
    }
}

/// Hook implementation for `conductive_flame`.
#[derive(Debug, Clone)]
pub struct ConductiveFlame {
    /// Parsed inlist controls.
    pub params: ConductiveFlameParams,
    constant_pt: Arc<Mutex<Option<(f64, f64)>>>,
    flame_r0: f64,
    flame_t0: f64,
    last_pos: Option<f64>,
    last_width: Option<f64>,
    last_eps_nuc: Vec<f64>,
}

impl ConductiveFlame {
    /// Constructs [`ConductiveFlame`] from `values` (defaults when unset so
    /// `all_declarations()` succeeds).
    ///
    /// # Errors
    /// When a present control cannot be parsed or fails positivity checks.
    pub fn from_values(values: &dyn CaseValues) -> Result<Self, String> {
        let mut p = ConductiveFlameParams::default();
        if let Some(raw) = values.value("x_integer_ctrl(1)") {
            let n = raw.trim().parse::<usize>().map_err(|e| {
                format!("conductive_flame: x_integer_ctrl(1) = {raw:?}: {e}")
            })?;
            if n < 2 {
                return Err(format!(
                    "conductive_flame: x_integer_ctrl(1) = {n} must be >= 2"
                ));
            }
            p.nz = n;
        }
        let f = |key: &str, cur: f64| -> Result<f64, String> {
            let Some(raw) = values.value(key) else {
                return Ok(cur);
            };
            let norm = raw.trim().replace(['d', 'D'], "e");
            let v = norm.parse::<f64>().map_err(|e| {
                format!("conductive_flame: {key} = {raw:?}: {e}")
            })?;
            if !v.is_finite() {
                return Err(format!(
                    "conductive_flame: {key} = {v} not finite"
                ));
            }
            Ok(v)
        };
        p.mass_g = f("x_ctrl(1)", p.mass_g)?;
        p.rho_c = f("x_ctrl(2)", p.rho_c)?;
        p.t_c = f("x_ctrl(3)", p.t_c)?;
        p.q_heat = f("x_ctrl(4)", p.q_heat)?;
        p.t_heat = f("x_ctrl(5)", p.t_heat)?;
        p.x_c12 = f("x_ctrl(6)", p.x_c12)?;
        p.x_o16 = f("x_ctrl(7)", p.x_o16)?;
        p.x_ne20 = f("x_ctrl(8)", p.x_ne20)?;
        p.expected_speed = f("x_ctrl(9)", p.expected_speed)?;
        p.expected_width = f("x_ctrl(10)", p.expected_width)?;
        if !(p.mass_g > 0.0 && p.rho_c > 0.0 && p.t_c > 0.0 && p.t_heat > 0.0) {
            return Err(
                "conductive_flame: mass_g, rho_c, t_c, t_heat must be > 0"
                    .to_owned(),
            );
        }
        Ok(Self {
            params: p,
            constant_pt: Arc::new(Mutex::new(None)),
            flame_r0: -1.0,
            flame_t0: -1.0,
            last_pos: None,
            last_width: None,
            last_eps_nuc: Vec::new(),
        })
    }
}

/// Builds the isothermal ball state (`src/run_star_extras.f90:39-148`),
/// surface-first.
///
/// # Errors
/// When `c12`, `o16`, or `ne20` is missing from `species` or geometry is
/// non-positive.
pub fn build_isothermal_ball_state(
    p: ConductiveFlameParams,
    species: &Species,
) -> Result<(State, Vec<f64>), String> {
    if !(p.nz >= 2
        && p.mass_g > 0.0
        && p.rho_c > 0.0
        && p.t_c > 0.0
        && p.t_heat > 0.0)
    {
        return Err("build_isothermal_ball: invalid parameters".to_owned());
    }
    let ic12 = species
        .index("c12")
        .ok_or_else(|| "build_isothermal_ball: missing c12".to_owned())?;
    let io16 = species
        .index("o16")
        .ok_or_else(|| "build_isothermal_ball: missing o16".to_owned())?;
    let ine20 = species
        .index("ne20")
        .ok_or_else(|| "build_isothermal_ball: missing ne20".to_owned())?;
    let ns = species.n();
    let mut xa = vec![0.0_f64; ns];
    xa[ic12] = p.x_c12;
    xa[io16] = p.x_o16;
    xa[ine20] = p.x_ne20;
    let nz = p.nz;
    let r0 = (3.0 / FOUR_PI * p.mass_g / p.rho_c).powf(1.0 / 3.0);
    let dr = r0 / nz as f64;
    let ln_rho = vec![p.rho_c.ln(); nz];
    let mut ln_t = vec![p.t_c.ln(); nz];
    let mut ln_r = vec![0.0_f64; nz];
    for (k, v) in ln_r.iter_mut().enumerate() {
        *v = ((nz - k) as f64 * dr).ln();
    }
    let mut dm = vec![0.0_f64; nz];
    let mut q = vec![0.0_f64; nz];
    dm[nz - 1] = FOUR_PI * dr.powi(3) / 3.0 * p.rho_c;
    q[nz - 1] = dm[nz - 1] / p.mass_g;
    for k in (0..nz - 1).rev() {
        let rp = ln_r[k].exp();
        let rm = ln_r[k + 1].exp();
        dm[k] = FOUR_PI * (rp.powi(3) - rm.powi(3)) / 3.0 * p.rho_c;
        q[k] = q[k + 1] + dm[k] / p.mass_g;
    }
    let t_heat_ln = p.t_heat.ln();
    for k in (0..nz).rev() {
        if q[k] < p.q_heat {
            ln_t[k] = t_heat_ln;
        }
    }
    let mut x = SpeciesMajor::zeros(ns, nz);
    for k in 0..nz {
        for (j, &xv) in xa.iter().enumerate() {
            x.set(j, k, xv);
        }
    }
    let state = State {
        dm,
        ln_rho,
        ln_t,
        ln_r,
        lum: vec![0.0; nz],
        vel: None,
        u: None,
        j_rot: None,
        x,
        age: 0.0,
        dt: 1.0e-15,
        model_number: 0,
        inner: InnerBoundary::default(),
        fields: Vec::new(),
    };
    Ok((state, xa))
}

/// Computes `(position, width)` of the flame (`src/run_star_extras.f90:250-277`).
#[must_use]
pub fn flame_properties(r: &[f64], eps_nuc: &[f64]) -> (f64, f64) {
    let nz = r.len().min(eps_nuc.len());
    if nz == 0 {
        return (0.0, 0.0);
    }
    let (kmax, max_eps) = (0..nz)
        .map(|k| (k, eps_nuc[k]))
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap_or((0, 0.0));
    let thresh = 0.1 * max_eps;
    let mut rtop = 0.0_f64;
    for k in (0..=kmax).rev() {
        if eps_nuc[k] < thresh {
            rtop = r[k];
            break;
        }
    }
    let mut rbot = 0.0_f64;
    for k in kmax..nz {
        if eps_nuc[k] < thresh {
            rbot = r[k];
            break;
        }
    }
    (r[kmax], (rtop - rbot).max(0.0))
}

impl StarHooks for ConductiveFlame {
    fn declaration(&self) -> &Declaration {
        &CONDUCTIVE_FLAME_DECL
    }

    fn builds_start_model(&self) -> bool {
        true
    }

    fn start_model(
        &mut self,
        cfg: &StarConfig,
        _overrides: &StartOverrides,
    ) -> Result<Option<LoadedModel>, String> {
        let sp = Species::of_net_in_dir(
            &cfg.net_name,
            cfg.special_rates.dir.as_deref(),
        )
        .map_err(|e| format!("network {}: {e}", cfg.net_name))?;
        let (state, xa) = build_isothermal_ball_state(self.params, &sp)?;
        let ln_p = spyres_next_star::run::eval_ln_pgas(
            cfg,
            self.params.rho_c.ln(),
            self.params.t_c.ln(),
            &xa,
        )?;
        let ln_t = self.params.t_c.ln();
        *self
            .constant_pt
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some((ln_p, ln_t));
        let header = ModHeader {
            m_msun: self.params.mass_g / M_SUN,
            model_number: 0,
            initial_z: cfg.zbase,
            n_shells: self.params.nz,
            net_name: cfg.net_name.clone(),
            species_count: sp.n(),
            xmstar: Some(self.params.mass_g),
            ..ModHeader::default()
        };
        Ok(Some(LoadedModel {
            state,
            header,
            has_mlt_vc: false,
            cumulative_energy_error: 0.0,
            num_retries: 0,
            dt_next: None,
            prev_dt: None,
            prev_mass_g: None,
            prev_n_shells: None,
        }))
    }

    fn other_surface_pt(&self) -> Option<(f64, f64)> {
        *self
            .constant_pt
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    fn finish_step(
        &mut self,
        view: &FinishView<'_>,
        _stopping: bool,
    ) -> Result<StepAction, String> {
        let r: Vec<f64> = view.state.ln_r.iter().map(|v| v.exp()).collect();
        self.last_eps_nuc.clone_from(&view.net.eps_nuc.val);
        let (pos, width) = flame_properties(&r, &self.last_eps_nuc);
        self.last_pos = Some(pos);
        self.last_width = Some(width);
        let r_surf = r.first().copied().unwrap_or(0.0);
        if self.flame_r0 < 0.0 && pos > 0.3 * r_surf {
            self.flame_r0 = pos;
            self.flame_t0 = view.state.age;
        }
        if pos > 0.5 * r_surf {
            return Ok(StepAction::Terminate(
                "flame reached halfway point".to_owned(),
            ));
        }
        Ok(StepAction::Continue)
    }

    fn extra_history_columns(&self) -> Vec<(&'static str, f64)> {
        match (self.last_pos, self.last_width) {
            (Some(r_flame), Some(l_flame)) => {
                vec![("r_flame", r_flame), ("l_flame", l_flame)]
            }
            _ => Vec::new(),
        }
    }

    fn after_evolve(
        &mut self,
        view: &EndView<'_>,
    ) -> Result<Option<Ending>, String> {
        let r: Vec<f64> = view.state.ln_r.iter().map(|v| v.exp()).collect();
        let (pos, width) = flame_properties(&r, &self.last_eps_nuc);
        let dt_s = view.state.age - self.flame_t0;
        let speed = if self.flame_r0 >= 0.0 && dt_s > 0.0 {
            (pos - self.flame_r0) / dt_s
        } else {
            f64::NAN
        };
        let exp_v = self.params.expected_speed;
        let exp_w = self.params.expected_width;
        let (line, verdict) =
            if !speed.is_finite() || (speed - exp_v).abs() > 0.1 * exp_v {
                (
                    format!(
                        "bad value for flame_speed: {speed:e} \
                         (expected {exp_v:e})"
                    ),
                    CheckVerdict::Failed,
                )
            } else if (width - exp_w).abs() > 0.1 * exp_w {
                (
                    format!(
                        "bad value for flame_width: {width:e} \
                         (expected {exp_w:e})"
                    ),
                    CheckVerdict::Failed,
                )
            } else {
                (
                    "all values are within tolerance".to_owned(),
                    CheckVerdict::Passed,
                )
            };
        Ok(Some(Ending {
            values: vec![("flame_speed", speed), ("flame_width", width)],
            lines: vec![line],
            verdict,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_isothermal_ball_conserves_mass_and_heats_inner_q() {
        let sp = Species::of_net_name("approx21.net").expect("approx21.net");
        let p = ConductiveFlameParams::default();
        let (st, xa) = build_isothermal_ball_state(p, &sp).expect("ball");
        assert_eq!(st.n_zones(), p.nz);
        let m_sum: f64 = st.dm.iter().sum();
        assert!((m_sum - p.mass_g).abs() / p.mass_g < 1.0e-12);
        assert!((st.ln_t[0].exp() - p.t_c).abs() / p.t_c < 1.0e-12);
        assert!(
            (st.ln_t[p.nz - 1].exp() - p.t_heat).abs() / p.t_heat < 1.0e-12
        );
        let x_sum: f64 = xa.iter().sum();
        assert!((x_sum - 1.0).abs() < 1.0e-15);
    }

    #[test]
    fn flame_properties_finds_peak_and_tenth_maximum_width() {
        let r = [10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0];
        let eps = [0.0, 0.0, 0.05, 0.5, 1.0, 0.6, 0.05, 0.0, 0.0, 0.0];
        let (pos, width) = flame_properties(&r, &eps);
        assert_eq!(pos, 6.0);
        // Outer drop at k=2 (r=8.0), inner drop at k=6 (r=4.0) -> width = 4.0.
        assert_eq!(width, 4.0);
    }
}
