// SPDX-License-Identifier: GPL-3.0-or-later
//! `relax_uniform_omega` (`star/private/relax.f90:1233-1390`) as a
//! [`RelaxOp`] (`#2225`, rotation slice S2 step 6b): the rotation of a
//! star turned to a uniform rate over `num_steps_to_relax_rotation`
//! models, with the burn, the composition mixing and the angular-momentum
//! mixing by `D_mix` off.
//!
//! MESA calls it from `star_job` at the start of a run
//! (`relax_omega`, `relax_initial_omega`, `relax_omega_div_omega_crit`,
//! `relax_initial_omega_div_omega_crit`, `relax_surface_rotation_v`,
//! `relax_initial_surface_rotation_v`; `run_star_support.f90:2593-2654`)
//! and after the step on which a non-rotating run first reaches
//! `Lnuc_div_L_zams_limit` (`near_zams_relax_*`, `:1029-1063`). The
//! caller turns rotation on before ([`crate::rotation_relax::set_rotation_flag`]).

use spyres_next_engine::state::State;
use spyres_next_num::{Exact, MathPolicy};

use crate::consts::G;
use crate::recipe::StarConfig;
use crate::relax::{RelaxAction, RelaxControls, RelaxEdit, RelaxOp, RelaxView};
use crate::rotation::{enclosed_masses, RotationControls, RotationInfo};
use crate::rotation_relax::{
    relax_surface_averages, uniform_j_rot, RelaxOmega, RelaxOmegaKind,
};
use crate::rotation_surface::SurfAvgWindow;
use crate::surface::Surface;

/// What the relaxation turns the rotation to (`kind_of_relax`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum OmegaTarget {
    /// `relax_to_new_omega`: `new_omega` (rad s^-1).
    Omega(f64),
    /// `relax_to_new_omega_div_omega_crit`: `new_omega_div_omega_crit`
    /// times the surface average `omega_crit_avg_surf`.
    OmegaDivOmegaCrit(f64),
    /// `relax_to_new_surface_rotation_v`: `new_surface_rotation_v`
    /// (km s^-1) over the photosphere's radius.
    SurfaceV(f64),
}

impl OmegaTarget {
    /// MESA's `target_value` (`rpar(1)`).
    const fn value(self) -> f64 {
        match self {
            Self::Omega(v) | Self::OmegaDivOmegaCrit(v) | Self::SurfaceV(v) => {
                v
            }
        }
    }
}

/// `relax_uniform_omega` with its `num_steps_to_relax_rotation` and
/// `relax_omega_max_yrs_dt`.
#[derive(Debug, Clone, PartialEq)]
pub struct RelaxUniformOmega {
    /// What the rotation is relaxed to.
    pub target: OmegaTarget,
    /// `num_steps_to_relax_rotation` (`star_job.defaults`, `100`); MESA
    /// fails a value `<= 0` (`relax.f90:1278-1282`).
    pub num_steps: i64,
    /// `relax_omega_max_yrs_dt` (`star_job.defaults`, `1d9`): the relax
    /// run's `max_years_for_timestep`.
    pub max_yrs_dt: f64,
    /// The rotation controls `omega` is formed with.
    controls: Option<RotationControls>,
    /// The relaxation's start, set by [`RelaxOp::configure`].
    relax: Option<RelaxOmega>,
    /// How it ended, set on its last model.
    pub outcome: Option<RelaxOmegaOutcome>,
}

/// How a [`RelaxUniformOmega`] ended. MESA ends with
/// `t_relax_finished_okay` both when the surface rate is within `1d-4` of
/// the wanted one and when the relax passes `num_steps + 50` models
/// (`relax.f90:1371-1376`); `converged` tells the two apart.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RelaxOmegaOutcome {
    /// The surface rate reached the wanted one within `1d-4` of it.
    pub converged: bool,
    /// The relax's last model, counted from its own `0`.
    pub model: i64,
    /// `omega(1)` of the last model before the rate is set (rad s^-1).
    pub omega_surf: f64,
    /// `new_omega`, the rate wanted (rad s^-1).
    pub new_omega: f64,
    /// The star's angular momentum after the last `set_uniform_omega`
    /// (g cm^2 s^-1), MESA's `total_angular_momentum`.
    pub j_total: f64,
}

impl RelaxUniformOmega {
    /// A relaxation to `target` over `num_steps` models with steps of at
    /// most `max_yrs_dt` years.
    #[must_use]
    pub const fn new(
        target: OmegaTarget,
        num_steps: i64,
        max_yrs_dt: f64,
    ) -> Self {
        Self {
            target,
            num_steps,
            max_yrs_dt,
            controls: None,
            relax: None,
            outcome: None,
        }
    }

    /// Records the rotation-relax settings consumed by this operation on `rc`
    /// (called against the run's live handle, not `relax`'s fork).
    pub fn record_receipts(&self, rc: &crate::receipts::ReceiptHandle) {
        use crate::receipts::ReceiptValue;
        let at = "crates/spyres-next-star/src/relax_omega.rs:108";
        rc.take(
            "relax_omega_max_yrs_dt",
            ReceiptValue::Float(self.max_yrs_dt),
            "RelaxUniformOmega",
            at,
        );
        match self.target {
            OmegaTarget::Omega(w) => rc.take(
                "new_omega",
                ReceiptValue::Float(w),
                "RelaxUniformOmega",
                at,
            ),
            OmegaTarget::SurfaceV(v) => rc.take(
                "new_surface_rotation_v",
                ReceiptValue::Float(v),
                "RelaxUniformOmega",
                at,
            ),
            OmegaTarget::OmegaDivOmegaCrit(_) => {}
        }
    }
}

/// `omega` (rad s^-1) on each face of `state` under `c`, from its `j_rot`
/// on its own radii (`set_i_rot(s, .false.)`, `omega = j_rot / i_rot`).
fn state_omega(
    state: &State,
    c: &RotationControls,
) -> Result<Vec<f64>, String> {
    let j = state
        .j_rot
        .as_deref()
        .ok_or("relax_uniform_omega: the state carries no j_rot")?;
    let r: Vec<f64> = state.ln_r.iter().map(|&v| Exact::exp(v)).collect();
    Ok(RotationInfo::form::<Exact>(&r, &enclosed_masses(state), j, G, c).omega)
}

impl RelaxOp for RelaxUniformOmega {
    fn name(&self) -> &'static str {
        "relax_uniform_omega"
    }

    fn record_op_receipts(&self, rc: &crate::receipts::ReceiptHandle) {
        self.record_receipts(rc);
    }

    fn skip(&self, start: &State) -> Option<String> {
        // `if (.not. s% rotation_flag) return` (`relax.f90:1261`).
        start.j_rot.as_ref()?;
        // MESA compares every face's `omega` with `target_value` whatever
        // the kind (`:1263-1271`), so only a uniform rate equal to the
        // number given is left as it is.
        let c = self.controls?;
        let omega = state_omega(start, &c).ok()?;
        let t = self.target.value();
        #[allow(clippy::float_cmp)]
        omega
            .iter()
            .all(|&w| w == t)
            .then(|| format!("omega is already {t:e} on every face"))
    }

    fn configure(
        &mut self,
        cfg: &mut StarConfig,
        ctl: &mut RelaxControls,
        start: &State,
    ) -> Result<(), String> {
        if start.j_rot.is_none() {
            return Err("rotation is off; MESA returns without relaxing \
                        (relax.f90:1261), and the caller turns it on first"
                .into());
        }
        if self.num_steps <= 0 {
            return Err(format!(
                "invalid num_steps_to_relax_rotation {} (relax.f90:1278-1282)",
                self.num_steps
            ));
        }
        let Some((rot, _)) = cfg.rotation.as_ref() else {
            return Err("the run has no rotation settings".into());
        };
        let c = rot.controls;
        self.controls = Some(c);
        // `rpar(2) = s% omega(1)`, `ipar(1) = s% model_number`: the relax
        // counts its models from 0 ([`crate::relax::relax`]).
        let start_omega =
            state_omega(start, &c)?.first().copied().unwrap_or(0.0);
        let kind = match self.target {
            OmegaTarget::OmegaDivOmegaCrit(_) => {
                RelaxOmegaKind::OmegaDivOmegaCrit
            }
            OmegaTarget::Omega(_) | OmegaTarget::SurfaceV(_) => {
                RelaxOmegaKind::Omega
            }
        };
        self.relax = Some(RelaxOmega {
            kind,
            target: self.target.value(),
            num_steps: self.num_steps,
            start_model: 0,
            start_omega,
        });
        // `dxdt_nuc_factor = 0` (`:1284`) is `setup_before_relax`'s too;
        // `mix_factor = 0` and `am_D_mix_factor = 0` (`:1286-1289`).
        ctl.mixing = false;
        if let Some(run) = cfg.rotation_run.as_mut() {
            let old_am = run.mix.am_d_mix_factor;
            run.mix.am_d_mix_factor = 0.0;
            if old_am.to_bits() != 0.0_f64.to_bits() {
                if let Some(rc) = &cfg.receipts {
                    rc.record_override(
                        "am_d_mix_factor",
                        crate::receipts::ReceiptValue::Float(old_am),
                        crate::receipts::ReceiptValue::Float(0.0),
                        "relax_uniform_omega zeroes am_D_mix_factor (relax.f90:1286-1289)",
                        concat!(file!(), ":", line!()),
                    );
                }
            }
        } else {
            return Err("the run does not evolve rotation".into());
        }
        // `max_years_for_timestep = relax_omega_max_yrs_dt` (`:1292-1293`);
        // `max_timestep` stays, and the smaller of the two caps the step
        // (`timestep.f90`, [`crate::mesa_limits`]).
        cfg.mesa_controls.max_years_for_timestep = self.max_yrs_dt;
        if self.max_yrs_dt > 0.0 {
            cfg.max_dt_yr = self.max_yrs_dt;
        }
        // `max_model_number = num_steps_to_relax_rotation + 1` (`:1290-1291`)
        // is not read in the relax loop ([`RelaxControls::max_steps`]).
        Ok(())
    }

    fn check(
        &mut self,
        view: &RelaxView<'_>,
        edit: &mut RelaxEdit,
    ) -> Result<RelaxAction, String> {
        let (Some(c), Some(relax)) = (self.controls, self.relax) else {
            return Err("relax_uniform_omega: check before configure".into());
        };
        let s = view.state;
        let omega = state_omega(s, &c)?;
        let omega_surf = omega.first().copied().unwrap_or(0.0);
        let nz = s.n_zones();
        let kap = view.derived.kap.kap.val.get(..nz).ok_or_else(|| {
            "relax_uniform_omega: fewer opacities than cells".to_owned()
        })?;
        // `new_omega` (`:1357-1368`); `RelaxOmega::check` multiplies by
        // `omega_crit` for the `omega_div_omega_crit` kind only.
        let (omega_crit, surface_v_omega) = match self.target {
            OmegaTarget::Omega(_) => (0.0, None),
            OmegaTarget::OmegaDivOmegaCrit(_) => {
                let Surface::TTau(t) = &view.cfg.surface else {
                    return Err(format!(
                        "omega_crit_avg_surf is formed for the T_tau boundary \
                         only; this run has {}",
                        view.cfg.surface.describe()
                    ));
                };
                // `set_i_rot(s, .false.)` then `set_surf_avg_rotation_info`.
                let (avg, _) = relax_surface_averages::<Exact>(
                    s,
                    kap,
                    t.tau_surf(),
                    G,
                    &c,
                    view.cfg.surf_avg_window(),
                )?;
                (avg.omega_crit, None)
            }
            OmegaTarget::SurfaceV(v) => {
                let Surface::TTau(t) = &view.cfg.surface else {
                    return Err(format!(
                        "photosphere_r is formed for the T_tau boundary only; \
                         this run has {}",
                        view.cfg.surface.describe()
                    ));
                };
                let ph = crate::photosphere::phot_profile::<Exact>(
                    s,
                    kap,
                    t.relation,
                    (t.tau_factor, t.tau_base),
                    false,
                )?;
                let r_phot = ph.ratio * Exact::exp(s.ln_r[0]);
                (0.0, Some(v * 1e5 / r_phot))
            }
        };
        #[allow(clippy::cast_possible_wrap)]
        let model = s.model_number as i64;
        let mut step = relax.check(model, omega_surf, omega_crit);
        if let Some(w) = surface_v_omega {
            // `relax_to_new_surface_rotation_v`: the same steps with the
            // rate from the photosphere in place of the target value.
            let r = RelaxOmega { target: w, ..relax };
            step = r.check(model, omega_surf, 0.0);
        }
        // MESA's terminal line (`:1374-1381`), on every model.
        eprintln!(
            "relax_uniform_omega {model}: wanted-current {:e}, current {:e}, \
             wanted {:e}",
            step.new_omega - omega_surf,
            omega_surf,
            step.new_omega
        );
        // `set_uniform_omega(this_step_omega)` (`:1384-1389`), also on the
        // last model.
        let mut next = s.clone();
        next.j_rot =
            Some(uniform_j_rot::<Exact>(s, step.this_step_omega, G, &c));
        if step.last {
            let floor = step.new_omega.abs().max(1e-10);
            self.outcome = Some(RelaxOmegaOutcome {
                converged: (omega_surf - step.new_omega).abs() < 1e-4 * floor,
                model,
                omega_surf,
                new_omega: step.new_omega,
                j_total: crate::rotation::total_angular_momentum(&next),
            });
        }
        edit.state = Some(next);
        Ok(if step.last {
            RelaxAction::Finished
        } else {
            RelaxAction::KeepGoing
        })
    }

    fn missing(&self) -> &[&'static str] {
        // `D_omega = 0` and `am_nu_rot = 0` after the relax (`:1305-1306`):
        // this engine forms both afresh on every step and keeps neither.
        &[]
    }
}
