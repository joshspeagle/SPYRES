//! MESA's relaxes after it builds a pre-main-sequence star
//! (`star/private/init.f90:1077-1110`, `#2225`): the mass moved to
//! `initial_mass` where the builder could not make it, `relax_num_steps`,
//! and `relax_to_radiative_core`, all under the pre-main-sequence outer
//! boundary.

use spyres_next_engine::state::State;
use spyres_next_num::MathPolicy;

use crate::error::ToyError as StarError;
use crate::init_prems::{MAX_MASS_MSUN, MIN_MASS_MSUN};
use crate::recipe::StarConfig;
use crate::relax::{
    relax, RelaxAction, RelaxControls, RelaxEdit, RelaxOp, RelaxOutput,
    RelaxView,
};
use crate::relax_ops::{
    pre_ms_relax_surface, RadiativeCoreControls, RelaxMassScale, RelaxNumSteps,
    RelaxToRadiativeCore,
};

/// The controls of the relaxes after the pre-main-sequence start.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PreMsRelax {
    /// `initial_mass` (Msun).
    pub initial_mass: f64,
    /// `pre_ms_relax_num_steps` (`star_job.defaults:441`, `300`).
    pub relax_num_steps: u64,
    /// `dt_next` of the built star (s), the step of `relax_num_steps`
    /// (`init.f90:1096-1097`).
    pub dt_next: f64,
    /// `pre_ms_relax_to_start_radiative_core` (`star_job.defaults:453`,
    /// `.true.`) with its controls; `None` for `.false.`.
    pub radiative_core: Option<RadiativeCoreControls>,
    /// `dlgm_per_step` (`1d-3`) for `relax_mass_scale`.
    pub dlgm_per_step: f64,
    /// `change_mass_years_for_dt` (`1`, yr) for `relax_mass_scale`.
    pub change_mass_years_for_dt: f64,
}

impl PreMsRelax {
    /// MESA's defaults for a star of `initial_mass` (Msun) built with
    /// first step `dt_next` (s).
    #[must_use]
    pub fn mesa(initial_mass: f64, dt_next: f64) -> Self {
        Self {
            initial_mass,
            relax_num_steps: 300,
            dt_next,
            radiative_core: Some(RadiativeCoreControls::default()),
            dlgm_per_step: 1e-3,
            change_mass_years_for_dt: 1.0,
        }
    }
}

/// What the relaxes produced.
#[derive(Debug, Clone)]
pub struct PreMsRelaxOutput {
    /// The relaxed star, with the age, model number and next step of the
    /// built one.
    pub final_state: State,
    /// Each relax that ran or was skipped, in order.
    pub relaxes: Vec<RelaxOutput>,
}

/// Runs MESA's relaxes after `create_pre_ms_model` on the built star
/// `start` (`init.f90:1077-1110`), under `cfg` with the outer boundary
/// replaced by [`pre_ms_relax_surface`] for all of them
/// (`setup_for_relax_after_create_pre_ms_model`, `:1126-1135`); the
/// caller's `cfg` is the run's after them (`:1137-1142`). The first relax
/// takes no remesh before its first step, as the first model of the run.
/// MESA marks the first model of the run again after the relaxes
/// (`init.f90:1120`), so a caller that evolves the result should set
/// [`StarConfig::first_model_of_run`] for that run.
///
/// The mass step compares MESA's scalar `mstar`, which the builder sets
/// to `initial_mass` clamped to `[0.03, 90]` Msun
/// (`pre_ms_model.f90:75-78`): above 90 Msun it is raised by
/// `relax_mass_scale`. A star below `0.03` Msun is refused before it is
/// built (`init.f90:968-975`), so `do_relax_mass` (`:1079-1085`) is never
/// reached and is not provided here.
///
/// # Errors
/// A requested mass below `0.03` Msun, and any error of the relaxes.
pub fn relax_after_pre_ms<P: MathPolicy>(
    cfg: &StarConfig,
    start: State,
    spec: &PreMsRelax,
) -> Result<PreMsRelaxOutput, StarError> {
    relax_after_pre_ms_observed::<P>(cfg, start, spec, &mut |_, _| {})
}

/// [`relax_after_pre_ms`], with `observe` called on every accepted model
/// of every relax, with the relax's name, before its check.
///
/// # Errors
/// As [`relax_after_pre_ms`].
pub fn relax_after_pre_ms_observed<P: MathPolicy>(
    cfg: &StarConfig,
    start: State,
    spec: &PreMsRelax,
    observe: &mut dyn FnMut(&'static str, &RelaxView<'_>),
) -> Result<PreMsRelaxOutput, StarError> {
    let built = spec.initial_mass.clamp(MIN_MASS_MSUN, MAX_MASS_MSUN);
    if built > spec.initial_mass {
        return Err(StarError::Model(format!(
            "initial_mass {} is below the smallest pre-main-sequence star \
             {MIN_MASS_MSUN} (init.f90:968-975)",
            spec.initial_mass
        )));
    }
    let mut rcfg = cfg.clone();
    rcfg.surface = pre_ms_relax_surface(cfg);
    rcfg.receipts = cfg
        .receipts
        .as_ref()
        .map(crate::receipts::ReceiptHandle::fork_for_relax);
    if let Some(rc) = &rcfg.receipts {
        use crate::receipts::ReceiptValue;
        use crate::surface::Surface;
        let at = "crates/spyres-next-star/src/prems_relax.rs:122";
        let reason =
            "setup_for_relax_after_create_pre_ms_model (init.f90:1126-1135)";
        if cfg.surface.mesa_option() != rcfg.surface.mesa_option() {
            rc.record_override(
                "atm_option",
                ReceiptValue::Str(cfg.surface.mesa_option().to_owned()),
                ReceiptValue::Str(rcfg.surface.mesa_option().to_owned()),
                reason,
                at,
            );
        }
        if let Surface::TTau(new_t) = rcfg.surface {
            if let Some(old_t) = cfg.surface.t_tau() {
                if old_t.relation != new_t.relation {
                    rc.record_override(
                        "atm_t_tau_relation",
                        ReceiptValue::Str(
                            old_t.relation.mesa_name().to_ascii_lowercase(),
                        ),
                        ReceiptValue::Str(
                            new_t.relation.mesa_name().to_ascii_lowercase(),
                        ),
                        reason,
                        at,
                    );
                }
                if old_t.opacity != new_t.opacity {
                    rc.record_override(
                        "atm_t_tau_opacity",
                        ReceiptValue::Str(old_t.opacity.mesa_name().to_owned()),
                        ReceiptValue::Str(new_t.opacity.mesa_name().to_owned()),
                        reason,
                        at,
                    );
                }
            }
        }
    }
    // The built star is the first model of the run
    // (`doing_first_model_of_run`, `init.f90:921`), so MESA does not
    // remesh before the first relax's first step (`evolve.f90:1883`); the
    // flag is cleared after that step (`:2366`) and stays clear through
    // the later relaxes.
    rcfg.first_model_of_run = true;
    // MESA's later relaxes remesh at their first step with the faces of
    // the relax before (`s% mixing_type` is kept): the relaxes share one
    // table for MESA's planner.
    if rcfg.mesa_faces.is_none() {
        rcfg.mesa_faces = Some(crate::remesh::MesaFaces::default());
    }
    let mut relaxes = Vec::new();
    let mut state = start;
    if built < spec.initial_mass {
        let mut op = Observed {
            op: RelaxMassScale::new(
                spec.initial_mass,
                spec.dlgm_per_step,
                spec.change_mass_years_for_dt,
            ),
            observe: &mut *observe,
        };
        let (out, _) = relax::<P>(&rcfg, state, &mut op)?;
        state = out.final_state.clone();
        relaxes.push(out);
        rcfg.first_model_of_run = false;
    }
    let mut op = Observed {
        op: RelaxNumSteps {
            n: spec.relax_num_steps,
            max_dt: spec.dt_next,
        },
        observe: &mut *observe,
    };
    let (out, _) = relax::<P>(&rcfg, state, &mut op)?;
    state = out.final_state.clone();
    relaxes.push(out);
    rcfg.first_model_of_run = false;
    if let Some(c) = spec.radiative_core {
        let mut op = Observed {
            op: RelaxToRadiativeCore::new(c),
            observe: &mut *observe,
        };
        let (out, _) = relax::<P>(&rcfg, state, &mut op)?;
        state = out.final_state.clone();
        relaxes.push(out);
    }
    Ok(PreMsRelaxOutput {
        final_state: state,
        relaxes,
    })
}

/// An operation with an observer of its accepted models.
struct Observed<'f, O> {
    op: O,
    observe: &'f mut dyn FnMut(&'static str, &RelaxView<'_>),
}

impl<O: RelaxOp> RelaxOp for Observed<'_, O> {
    fn name(&self) -> &'static str {
        self.op.name()
    }

    fn skip(&self, start: &State) -> Option<String> {
        self.op.skip(start)
    }

    fn configure(
        &mut self,
        cfg: &mut StarConfig,
        ctl: &mut RelaxControls,
        start: &State,
    ) -> Result<(), String> {
        self.op.configure(cfg, ctl, start)
    }

    fn check(
        &mut self,
        view: &RelaxView<'_>,
        edit: &mut RelaxEdit,
    ) -> Result<RelaxAction, String> {
        (self.observe)(self.op.name(), view);
        self.op.check(view, edit)
    }

    fn finish(&mut self, cfg: &mut StarConfig) -> Result<(), String> {
        self.op.finish(cfg)
    }

    fn missing(&self) -> &[&'static str] {
        self.op.missing()
    }
}
