// SPDX-License-Identifier: GPL-3.0-or-later
//! Case hook for `pisn` (`star/test_suite/pisn/src/run_star_extras.f90`,
//! MESA `26.4.1`).

use spyres_next_num::{Exact, MathPolicy};
use spyres_next_star::consts::G;
use spyres_next_star::hooks::{
    CheckVerdict, ControlDecl, ControlUse, Declaration, EndView, Ending,
    FinishView, StarHooks, StepAction,
};
use spyres_next_star::physics::face_masses;

use crate::CaseValues;

const PISN_CONTROLS: &[ControlDecl] = &[ControlDecl {
    name: "x_integer_ctrl(1)",
    usage: ControlUse::Hook("finish_step, after_evolve"),
    reads: "src/run_star_extras.f90:109, 231, 250, 266",
}];

/// Declaration for `pisn` at MESA `26.4.1`.
pub const PISN_DECL: Declaration = Declaration {
    extras_sha256:
        "9d142d41536a599ca5f116d478b4e73642d33e4da915b44aa6ba0d6332b47f51",
    controls: PISN_CONTROLS,
    redo_or_retry: &[],
    redo: &[],
    other_hooks: &[],
    not_written: &[],
};

/// Pressure-weighted average of `Gamma1 - 4/3`
/// (`src/run_star_extras.f90:157-172`).
#[must_use]
pub fn gamma1_integral(
    gamma1: &[f64],
    peos: &[f64],
    rho: &[f64],
    dm: &[f64],
) -> f64 {
    let mut norm = 0.0_f64;
    let mut acc = 0.0_f64;
    for k in 0..dm.len() {
        let w = peos[k] * dm[k] / rho[k];
        norm += w;
        acc += (gamma1[k] - 4.0 / 3.0) * w;
    }
    acc / norm.max(1.0e-99)
}

/// Total energy (`IE + KE + PE`, erg) of an accepted state.
///
/// MESA's `total_energy` also includes rotational and turbulent kinetic energy;
/// this case runs with neither (no `j_rot`, no turbulent energy field), and we
/// refuse loudly if rotation is ever enabled on the state.
fn total_energy_erg(view: &FinishView<'_>) -> Result<f64, String> {
    let s = view.state;
    if s.j_rot.is_some() {
        return Err(
            "pisn total_energy_erg omits rotational energy; refusing rotating state"
                .to_owned(),
        );
    }
    let nz = s.n_zones();
    let e = &view.derived.eos.e.val;
    let mf = face_masses(&s.dm);
    let mut tot = 0.0_f64;
    for k in 0..nz {
        let dm = s.dm[k];
        let ie = e[k] * dm;
        let ke = if let Some(u) = &s.u {
            0.5 * dm * u[k] * u[k]
        } else if let Some(v) = &s.vel {
            let v0 = v[k];
            let v1 = if k + 1 < nz { v[k + 1] } else { 0.0 };
            0.25 * dm * (v0 * v0 + v1 * v1)
        } else {
            0.0
        };
        let r_out = Exact::exp(s.ln_r[k]);
        let r_in = if k + 1 < nz {
            Exact::exp(s.ln_r[k + 1])
        } else {
            s.inner.r
        };
        let r_c = 0.5 * (r_out + r_in);
        let m_c = s.inner.m + (mf[k] - 0.5 * dm);
        let pe = -G * m_c * dm / r_c;
        tot += ie + ke + pe;
    }
    Ok(tot)
}

/// Hook implementation for `pisn`.
#[derive(Debug, Clone, Copy)]
pub struct Pisn {
    /// Part number (`x_integer_ctrl(1)`).
    pub part: i64,
    /// `Gamma1(nz) - 4/3` when `integral_gamma1` first drops below `0`.
    pub gamma1_cntr_pulse_start: f64,
    /// Last accepted total energy (`IE + KE + PE`, `erg`).
    pub last_total_energy: Option<f64>,
}

impl Pisn {
    /// Builds [`Pisn`] from intake `values`.
    ///
    /// # Errors
    /// Returns an error if `x_integer_ctrl(1)` fails to parse.
    pub fn from_values(values: &dyn CaseValues) -> Result<Self, String> {
        let part = match values.value("x_integer_ctrl(1)") {
            Some(raw) => raw.trim().parse::<i64>().map_err(|e| {
                format!("pisn: bad x_integer_ctrl(1)={raw:?}: {e}")
            })?,
            None => 0,
        };
        Ok(Self {
            part,
            gamma1_cntr_pulse_start: f64::MAX,
            last_total_energy: None,
        })
    }
}

impl StarHooks for Pisn {
    fn declaration(&self) -> &Declaration {
        &PISN_DECL
    }

    fn finish_step(
        &mut self,
        view: &FinishView<'_>,
        _stopping: bool,
    ) -> Result<StepAction, String> {
        if self.part == 7 && self.gamma1_cntr_pulse_start > 1.0e50 {
            let s = view.state;
            let eos = &view.derived.eos;
            let peos: Vec<f64> =
                eos.ln_p.val.iter().map(|&v| Exact::exp(v)).collect();
            let rho: Vec<f64> =
                s.ln_rho.iter().map(|&v| Exact::exp(v)).collect();
            let ig = gamma1_integral(&eos.gamma1.val, &peos, &rho, &s.dm);
            if ig < 0.0 && !eos.gamma1.val.is_empty() {
                self.gamma1_cntr_pulse_start =
                    eos.gamma1.val[eos.gamma1.val.len() - 1] - 4.0 / 3.0;
            }
        }
        let total_e = total_energy_erg(view)?;
        self.last_total_energy = Some(total_e);
        if total_e > 0.0 {
            return Ok(StepAction::Terminate("Star is unbound".to_owned()));
        }
        Ok(StepAction::Continue)
    }

    fn after_evolve(
        &mut self,
        _view: &EndView<'_>,
    ) -> Result<Option<Ending>, String> {
        if self.part != 7 {
            return Ok(None);
        }
        let mut values = Vec::new();
        let mut lines = Vec::new();
        if self.gamma1_cntr_pulse_start < 1.0e50 {
            values.push((
                "gamma1_cntr_pulse_start",
                self.gamma1_cntr_pulse_start,
            ));
            lines.push(format!(
                "gamma1_cntr_pulse_start = {:.6e}",
                self.gamma1_cntr_pulse_start
            ));
        }
        if let Some(e) = self.last_total_energy {
            values.push(("total_energy", e));
            lines.push(format!("total_energy = {e:.6e}"));
        }
        if values.is_empty() {
            return Ok(None);
        }
        Ok(Some(Ending {
            values,
            lines,
            verdict: CheckVerdict::None,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gamma1_integral_matches_pressure_weighted_average() {
        let g = [1.5, 1.2];
        let p = [10.0, 30.0];
        let r = [2.0, 3.0];
        let dm = [4.0, 2.0];
        // weights: 20 and 20 -> simple mean of (g - 4/3)
        let got = gamma1_integral(&g, &p, &r, &dm);
        let want = 0.5 * ((1.5 - 4.0 / 3.0) + (1.2 - 4.0 / 3.0));
        assert!((got - want).abs() <= 1.0e-15);
    }

    #[test]
    fn from_values_parses_part_number() {
        struct One(&'static str);
        impl CaseValues for One {
            fn value(&self, name: &str) -> Option<String> {
                (name == "x_integer_ctrl(1)").then(|| self.0.to_owned())
            }
        }
        let p = Pisn::from_values(&One("7")).expect("parse 7");
        assert_eq!(p.part, 7);
        assert!(p.gamma1_cntr_pulse_start > 1.0e50);
        assert!(Pisn::from_values(&One("bad")).is_err());
    }
}
