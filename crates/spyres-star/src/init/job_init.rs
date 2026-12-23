// SPDX-License-Identifier: GPL-3.0-or-later
//! `&star_job` model initialization, network switching, composition/mass/core
//! relaxation, and rotational spin-up handlers (`init_or_update_model_from_bundle`,
//! corresponding to `star/private/init.f90` and `star/private/relax.f90`).

use spyres_const::SECYER;

use super::load_model::{
    do_relax_initial_angular_momentum, do_relax_initial_composition,
    do_relax_initial_entropy, do_relax_mass_to_remove_h_env, finish_load_model,
    load_saved_mod_with_net_hook, prepare_new_model_for_relax,
    relax_after_create_pre_ms_model, write_formats_1,
};
use crate::controls::error_layout::{
    AtmOption, AtmTTauOpacity, AtmTTauRelation,
};
use crate::controls::{StarControls, StarError, StarJobControls, VarLayout};
use crate::hydro::vars::set_hydro_vars;
use crate::init::relax::{
    apply_uniform_rotation, set_uniform_initial_composition,
};
use crate::init::relax_comp::{set_y, set_z};
use crate::init::relax_driver::{
    do_relax_num_steps, do_relax_uniform_omega, RelaxOmegaKind,
};
use crate::init::relax_mass_comp::{
    do_relax_core, do_relax_irradiation, do_relax_m_center, do_relax_mass,
    do_relax_mass_scale, do_relax_tau_factor, do_relax_y, do_relax_z,
};
use crate::inlist::parser::InlistBundle;
use crate::inlist::runner::StarExtras;
use crate::micro::micro::{resolve_model_net, NetSearchDirGuard};
use crate::state::model::StarModel;

/// Outcome of model initialization (`Terminate` stops cleanly at 0 steps).
pub(crate) enum InitModelOutcome {
    Model(Box<StarModel>),
    Terminate(String),
}

/// Initializes a [`StarModel`] from `bundle` (or updates `existing_model`, an
/// in-memory model supplied by an API caller; the `./rn` stage runner never
/// supplies one) and executes all `&star_job` startup and
/// relaxation directives (`star/private/star_job_controls_io.f90` &
/// `star/private/init.f90`).
///
/// # Errors
/// Returns [`StarError`] if model loading, network switching, microphysics
/// evaluation, or an `other_rsp_build_model` termination occurs.
pub fn init_or_update_model_from_bundle(
    bundle: &InlistBundle,
    existing_model: Option<StarModel>,
    extras: &mut dyn StarExtras,
) -> Result<StarModel, StarError> {
    match init_or_update_model_from_bundle_outcome(
        bundle,
        existing_model,
        extras,
    )? {
        InitModelOutcome::Model(m) => Ok(*m),
        InitModelOutcome::Terminate(reason) => Err(StarError::InvalidInput(
            format!("stage terminated during initialization: {reason}"),
        )),
    }
}

std::thread_local! {
    static ACTIVE_EXTRAS_HOOKS: std::cell::RefCell<
        Vec<crate::state::hydro_state::HydroAuxState>,
    > = const { std::cell::RefCell::new(Vec::new()) };
}

/// Scopes the case's `other_*` hooks to every model created on this thread
/// while it is alive, as upstream's procedure pointers are set on the star in
/// `extras_controls` before the model is built or loaded
/// (`star/job/run_star_support.f90:429-459`).
struct ExtrasHooksGuard {
    _private: (),
}

impl ExtrasHooksGuard {
    fn new(hooks: &crate::state::hydro_state::HydroAuxState) -> Self {
        ACTIVE_EXTRAS_HOOKS
            .with(|stack| stack.borrow_mut().push(hooks.clone()));
        Self { _private: () }
    }
}

impl Drop for ExtrasHooksGuard {
    fn drop(&mut self) {
        ACTIVE_EXTRAS_HOOKS.with(|stack| {
            let _ = stack.borrow_mut().pop();
        });
    }
}

/// Installs the hooks of the innermost active [`ExtrasHooksGuard`], if any,
/// on a newly created model.
pub(crate) fn apply_active_extras_hooks(model: &mut StarModel) {
    ACTIVE_EXTRAS_HOOKS.with(|stack| {
        if let Some(hooks) = stack.borrow().last() {
            carry_extras_hooks(hooks, model);
        }
    });
}

/// Rejects `use_other_*` flags whose user hook is required and missing after
/// `extras_controls`.
///
/// Upstream installs a non-failing default routine for some hooks before
/// `extras_controls` (`star/private/init.f90:615-634`), so a flag set without
/// a case hook runs that default. The defaults of `use_other_cgrav` and
/// `use_other_alpha_mlt` (`default_other_cgrav`, `default_other_alpha_mlt`)
/// are reproduced at their call sites in [`crate::hydro::vars`].
/// `use_other_screening` has no default (`other_screening => null()`) and
/// then has no effect upstream; see
/// [`crate::micro::other_hooks::other_screening_for`].
///
/// `use_other_kap`'s default `null_other_kap_get` sets `ierr = -1`,
/// `use_other_eval_i_rot`'s default `null_other_eval_i_rot` stops, and
/// `use_other_eval_fp_ft`'s default `null_other_eval_fp_ft` sets `ierr = -1`
/// (all when active; rotation hooks only fire when `rotation_flag` is set),
/// so a strict run fails explicitly with the upstream detail ahead of the
/// standard unsupported-control text the harness reads (`#147`).
/// `use_other_am_mixing` defaults to `null_other_am_mixing` (`init.f90:604`,
/// `ierr = 0` no-op), so it is accepted without a custom handler. Under
/// `--allow-unsupported-controls` missing required flags are cleared so a
/// diagnostic run continues (`#147`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] in a strict run when a flagged hook
/// lacks an installed handler and upstream's default errors or stops.
fn reject_hook_flags_without_handler(
    shell: &mut StarModel,
    allow_unsupported_controls: bool,
) -> Result<(), StarError> {
    let mut missing_keys = Vec::new();
    let mut details = Vec::new();
    if shell.controls.use_other_kap && shell.aux.other_kap_get.is_none() {
        if allow_unsupported_controls {
            shell.with_internal_controls_diff(
                "run_star_support:reject_null_other_kap",
                "star/job/run_star_support.f90",
                |c| c.use_other_kap = false,
            );
        }
        missing_keys
            .push((String::from("controls"), String::from("use_other_kap")));
        details.push(crate::micro::other_hooks::NULL_OTHER_KAP_GET_ERROR);
    }
    if shell.controls.rotation_flag
        && shell.controls.use_other_eval_i_rot
        && shell.aux.other_eval_i_rot.is_none()
    {
        if allow_unsupported_controls {
            shell.with_internal_controls_diff(
                "run_star_support:reject_null_other_eval_i_rot",
                "star/job/run_star_support.f90",
                |c| c.use_other_eval_i_rot = false,
            );
        }
        missing_keys.push((
            String::from("controls"),
            String::from("use_other_eval_i_rot"),
        ));
        details.push(
            "use_other_eval_i_rot with no other_eval_i_rot installed: \
             null_other_eval_i_rot stops \
             (star/other/other_eval_i_rot.f90:39-40, #1921)",
        );
    }
    if shell.controls.rotation_flag
        && shell.controls.use_other_eval_fp_ft
        && shell.aux.other_eval_fp_ft.is_none()
    {
        if allow_unsupported_controls {
            shell.with_internal_controls_diff(
                "run_star_support:reject_null_other_eval_fp_ft",
                "star/job/run_star_support.f90",
                |c| c.use_other_eval_fp_ft = false,
            );
        }
        missing_keys.push((
            String::from("controls"),
            String::from("use_other_eval_fp_ft"),
        ));
        details.push(
            "use_other_eval_fp_ft with no other_eval_fp_ft installed: \
             null_other_eval_fp_ft returns ierr = -1 \
             (star/other/other_eval_fp_ft.f90:43-45, #1921)",
        );
    }
    if shell.aux.use_other_eos_component && shell.aux.other_eos.is_none() {
        if allow_unsupported_controls {
            shell.aux.use_other_eos_component = false;
        }
        missing_keys.push((
            String::from("eos"),
            String::from("use_other_eos_component"),
        ));
        details.push(
            "use_other_eos_component = .true. requires an other_eos hook \
             (eos/private/eosdt_eval.f90:299, 345)",
        );
    }
    if shell.aux.use_other_eos_results && shell.aux.other_eos.is_none() {
        if allow_unsupported_controls {
            shell.aux.use_other_eos_results = false;
        }
        missing_keys.push((
            String::from("eos"),
            String::from("use_other_eos_results"),
        ));
        details.push(
            "use_other_eos_results = .true. requires an other_eos hook \
             (eos/private/eosdt_eval.f90:256)",
        );
    }
    if shell.aux.use_other_elect_cond_opacity
        && shell.aux.other_kap_hooks.is_none()
    {
        if allow_unsupported_controls {
            shell.aux.use_other_elect_cond_opacity = false;
        }
        missing_keys.push((
            String::from("kap"),
            String::from("use_other_elect_cond_opacity"),
        ));
        details.push(
            "use_other_elect_cond_opacity = .true. requires an other_kap_hooks \
             handler (kap/private/kap_eval.f90:726)",
        );
    }
    if shell.aux.use_other_compton_opacity
        && shell.aux.other_kap_hooks.is_none()
    {
        if allow_unsupported_controls {
            shell.aux.use_other_compton_opacity = false;
        }
        missing_keys.push((
            String::from("kap"),
            String::from("use_other_compton_opacity"),
        ));
        details.push(
            "use_other_compton_opacity = .true. requires an other_kap_hooks \
             handler (kap/private/kap_eval.f90:145)",
        );
    }
    if shell.aux.use_other_radiative_opacity
        && shell.aux.other_kap_hooks.is_none()
    {
        if allow_unsupported_controls {
            shell.aux.use_other_radiative_opacity = false;
        }
        missing_keys.push((
            String::from("kap"),
            String::from("use_other_radiative_opacity"),
        ));
        details.push(
            "use_other_radiative_opacity = .true. requires an other_kap_hooks \
             handler (kap/private/kap_eval.f90:175)",
        );
    }
    if missing_keys.is_empty() {
        return Ok(());
    }
    let report = spyres_schema::ControlValidationReport {
        unsupported_controls: missing_keys,
        ..Default::default()
    };
    report.into_result(allow_unsupported_controls).map_err(|e| {
        StarError::InvalidInput(format!("{}; {e}", details.join("; ")))
    })
}

/// Copies the hooks `extras_controls` installed on the pre-load star onto the
/// loaded model (upstream installs them on the one `s`, so they persist).
/// Covers every hook [`crate::inlist::runner::install_star_aux_hooks`] sets,
/// so a model built during creation or loading calls the same hooks
/// upstream does there (`#1688`).
pub(crate) fn carry_extras_hooks(
    src: &crate::state::hydro_state::HydroAuxState,
    model: &mut StarModel,
) {
    let aux = &mut model.aux;
    if src.other_overshooting_scheme.is_some() {
        aux.other_overshooting_scheme
            .clone_from(&src.other_overshooting_scheme);
    }
    if src.other_adjust_mlt_gradt_fraction.is_some() {
        aux.other_adjust_mlt_gradt_fraction
            .clone_from(&src.other_adjust_mlt_gradt_fraction);
    }
    if src.other_cgrav.is_some() {
        aux.other_cgrav.clone_from(&src.other_cgrav);
    }
    if src.other_j_for_adjust_j_lost.is_some() {
        aux.other_j_for_adjust_j_lost
            .clone_from(&src.other_j_for_adjust_j_lost);
    }
    if src.other_alpha_mlt.is_some() {
        aux.other_alpha_mlt.clone_from(&src.other_alpha_mlt);
    }
    if src.other_eval_i_rot.is_some() {
        aux.other_eval_i_rot.clone_from(&src.other_eval_i_rot);
    }
    if src.other_eval_fp_ft.is_some() {
        aux.other_eval_fp_ft.clone_from(&src.other_eval_fp_ft);
    }
    if src.other_am_mixing.is_some() {
        aux.other_am_mixing.clone_from(&src.other_am_mixing);
    }
    if src.other_opacity_factor.is_some() {
        aux.other_opacity_factor
            .clone_from(&src.other_opacity_factor);
    }
    if src.other_screening.is_some() {
        aux.other_screening.clone_from(&src.other_screening);
    }
    if src.other_rate_get.is_some() {
        aux.other_rate_get.clone_from(&src.other_rate_get);
    }
    if src.other_kap_get.is_some() {
        aux.other_kap_get.clone_from(&src.other_kap_get);
    }
    if src.set_op_mono_factors.is_some() {
        aux.set_op_mono_factors.clone_from(&src.set_op_mono_factors);
    }
    if src.other_mesh_functions.is_some() {
        aux.other_mesh_functions
            .clone_from(&src.other_mesh_functions);
    }
    if src.other_mesh_delta_coeff_factor.is_some() {
        aux.other_mesh_delta_coeff_factor
            .clone_from(&src.other_mesh_delta_coeff_factor);
    }
    if src.other_before_struct_burn_mix.is_some() {
        aux.other_before_struct_burn_mix
            .clone_from(&src.other_before_struct_burn_mix);
    }
    if src.other_after_struct_burn_mix.is_some() {
        aux.other_after_struct_burn_mix
            .clone_from(&src.other_after_struct_burn_mix);
    }
    if src.other_split_burn.is_some() {
        aux.other_split_burn.clone_from(&src.other_split_burn);
    }
    if src.other_accreting_state.is_some() {
        aux.other_accreting_state
            .clone_from(&src.other_accreting_state);
    }
    if src.other_after_set_mixing_info.is_some() {
        aux.other_after_set_mixing_info
            .clone_from(&src.other_after_set_mixing_info);
    }
    if src.other_after_solver_setmatrix.is_some() {
        aux.other_after_solver_setmatrix
            .clone_from(&src.other_after_solver_setmatrix);
    }
    if src.other_brunt.is_some() {
        aux.other_brunt.clone_from(&src.other_brunt);
    }
    if src.other_brunt_smoothing.is_some() {
        aux.other_brunt_smoothing
            .clone_from(&src.other_brunt_smoothing);
    }
    if src.other_close_gaps.is_some() {
        aux.other_close_gaps.clone_from(&src.other_close_gaps);
    }
    if src.other_d_mix.is_some() {
        aux.other_d_mix.clone_from(&src.other_d_mix);
    }
    if src.other_mlt_results.is_some() {
        aux.other_mlt_results.clone_from(&src.other_mlt_results);
    }
    if src.other_momentum.is_some() {
        aux.other_momentum.clone_from(&src.other_momentum);
    }
    if src.other_neu.is_some() {
        aux.other_neu.clone_from(&src.other_neu);
    }
    if src.other_solver_monitor.is_some() {
        aux.other_solver_monitor
            .clone_from(&src.other_solver_monitor);
    }
    if src.other_surface_pt.is_some() {
        aux.other_surface_pt.clone_from(&src.other_surface_pt);
    }
    if src.other_eps_grav.is_some() {
        aux.other_eps_grav.clone_from(&src.other_eps_grav);
    }
    if src.other_astero_freq_corr.is_some() {
        aux.other_astero_freq_corr
            .clone_from(&src.other_astero_freq_corr);
    }
    if src.other_diffusion_factor.is_some() {
        aux.other_diffusion_factor
            .clone_from(&src.other_diffusion_factor);
    }
    if src.other_diffusion.is_some() {
        aux.other_diffusion.clone_from(&src.other_diffusion);
    }
    if src.other_diffusion_coefficients.is_some() {
        aux.other_diffusion_coefficients
            .clone_from(&src.other_diffusion_coefficients);
    }
    if src.other_kap_get_op_mono.is_some() {
        aux.other_kap_get_op_mono
            .clone_from(&src.other_kap_get_op_mono);
    }
    if src.other_net_get.is_some() {
        aux.other_net_get.clone_from(&src.other_net_get);
    }
    if src.other_net_derivs.is_some() {
        aux.other_net_derivs.clone_from(&src.other_net_derivs);
    }
    if src.other_eos.is_some() {
        aux.other_eos.clone_from(&src.other_eos);
    }
    if src.use_other_eos_component {
        aux.use_other_eos_component = true;
    }
    if src.use_other_eos_results {
        aux.use_other_eos_results = true;
    }
    if src.other_kap_hooks.is_some() {
        aux.other_kap_hooks.clone_from(&src.other_kap_hooks);
    }
    if src.use_other_elect_cond_opacity {
        aux.use_other_elect_cond_opacity = true;
    }
    if src.use_other_compton_opacity {
        aux.use_other_compton_opacity = true;
    }
    if src.use_other_radiative_opacity {
        aux.use_other_radiative_opacity = true;
    }
    if src.other_export_pulse_data.is_some() {
        aux.other_export_pulse_data
            .clone_from(&src.other_export_pulse_data);
    }
    if src.other_get_pulse_data.is_some() {
        aux.other_get_pulse_data
            .clone_from(&src.other_get_pulse_data);
    }
    if src.other_edit_pulse_data.is_some() {
        aux.other_edit_pulse_data
            .clone_from(&src.other_edit_pulse_data);
    }
}

/// Inputs for running `set_net` inside a `model_builder` route before full-mesh
/// or abundance arrays are built (`star/private/init.f90:950-959, 991-998`,
/// `read_model.f90:381`, `init_model.f90:193`, `rsp.f90:82-90`).
pub(crate) struct ModelBuilderNetShellSpec<'a> {
    pub(crate) controls: StarControls,
    pub(crate) job: StarJobControls,
    pub(crate) net_name: &'a str,
    pub(crate) pre_species: usize,
    pub(crate) pre_nz: usize,
    pub(crate) masses: (f64, f64, f64),
    pub(crate) eos_config: spyres_eos::EosConfig,
    pub(crate) kap_config: spyres_kap::KapConfig,
    pub(crate) bundle: &'a InlistBundle,
    pub(crate) hooks: &'a crate::state::hydro_state::HydroAuxState,
    pub(crate) rates_run: Option<spyres_net::RatesRun>,
    pub(crate) initial_xtra: Option<([f64; 30], [i32; 30], [bool; 30])>,
}

/// Builds the pre-allocation shell model for a `model_builder` route and
/// invokes `set_net_with_extras` (Call 1 inside `net_tables` at
/// `star/private/net.f90:729`, Call 2 after `set_chem_names` at `:670`).
///
/// # Errors
/// Returns [`StarError`] if network resolution fails, `h1`/`he4` are missing,
/// or `extras.set_rate_factors` fails.
pub(crate) fn run_model_builder_set_net(
    spec: ModelBuilderNetShellSpec<'_>,
    extras: &mut dyn StarExtras,
) -> Result<StarModel, StarError> {
    let net_name = spec.net_name.trim_end();
    let mut job = spec.job;
    job.net_name = net_name.to_string();
    let mut shell = StarModel::new(spec.pre_nz, Vec::new(), job, spec.controls);
    // Match upstream pre-`set_net` scalar state (`species` from `.mod` header
    // or `0` before network setup, `chem_id`/`iso_names` empty until Call 2,
    // masses from header or `initial_mass`, `star/private/init.f90:941`,
    // `read_model.f90:366-381`, `init_model.f90:193-199`).
    shell.species = spec.pre_species;
    (shell.mstar, shell.xmstar, shell.m_center) = spec.masses;
    shell.set_initial_eos_kap(
        "stage_1",
        &spec.bundle.entry_inlist,
        &spec.eos_config,
        spec.kap_config,
    );
    shell.controls_namelist = Some(controls_namelist_from_bundle(spec.bundle));
    if let Some(rr) = spec.rates_run {
        shell.rates_run = rr;
    }
    if let Some((xtra, ixtra, lxtra)) = spec.initial_xtra {
        shell.aux.step_hist.xtra = xtra;
        shell.aux.step_hist.ixtra = ixtra;
        shell.aux.step_hist.lxtra = lxtra;
    }
    carry_extras_hooks(spec.hooks, &mut shell);
    crate::micro::micro::set_net_with_extras(
        &mut shell,
        net_name,
        Some(&spec.bundle.case_dir),
        extras,
    )?;
    Ok(shell)
}

/// Transfers network metadata, stored `rate_factors`, rates cache handle,
/// and user scratch arrays (`xtra`/`ixtra`/`lxtra`) from a
/// [`run_model_builder_set_net`] shell onto `model`.
pub(crate) fn apply_model_builder_net_state(
    model: &mut StarModel,
    net_shell: StarModel,
) {
    model.net_definition = net_shell.net_definition;
    model.aux.rate_factors = net_shell.aux.rate_factors;
    model.aux.net_search_dir = net_shell.aux.net_search_dir;
    model.rates_run = net_shell.rates_run;
    model.aux.step_hist.xtra = net_shell.aux.step_hist.xtra;
    model.aux.step_hist.ixtra = net_shell.aux.step_hist.ixtra;
    model.aux.step_hist.lxtra = net_shell.aux.step_hist.lxtra;
    model.aux.need_to_setvars = net_shell.aux.need_to_setvars;
}

fn reconcile_saved_scaling_factor(
    cur: &mut f64,
    saved: f64,
    job_override: f64,
) {
    if (saved - *cur).abs() > saved * 1.0e-9 && *cur != job_override {
        *cur = saved;
    }
}

fn model_builder_build_net_name(
    controls: &StarControls,
    job: &StarJobControls,
) -> String {
    if job.change_net || job.change_initial_net {
        job.new_net_name.trim_end_matches(' ')
    } else {
        controls.misc.default_net_name.trim_end_matches(' ')
    }
    .to_string()
}

struct BuilderNetCtx<'a> {
    bundle: &'a InlistBundle,
    hooks: &'a crate::state::hydro_state::HydroAuxState,
}

fn load_saved_mod_for_builder(
    model_name: &str,
    controls: &StarControls,
    job: &StarJobControls,
    ctx: &BuilderNetCtx<'_>,
    extras: &mut dyn StarExtras,
) -> Result<StarModel, StarError> {
    let mut net_hook = |mod_controls: &StarControls,
                        mod_job: &StarJobControls,
                        pre_species: usize,
                        pre_mstar: f64,
                        pre_xmstar: f64,
                        pre_m_center: f64| {
        let mod_net = mod_job.net_name.trim_end().to_string();
        run_model_builder_set_net(
            ModelBuilderNetShellSpec {
                controls: mod_controls.clone(),
                job: mod_job.clone(),
                net_name: &mod_net,
                pre_species,
                pre_nz: 0,
                masses: (pre_mstar, pre_xmstar, pre_m_center),
                eos_config: ctx.bundle.eos_config,
                kap_config: ctx.bundle.kap_config.clone(),
                bundle: ctx.bundle,
                hooks: ctx.hooks,
                rates_run: None,
                initial_xtra: None,
            },
            extras,
        )
        .inspect_err(|_| {
            println!(
                " do_read_saved_model failed in set_net for net_name = {mod_net}"
            );
        })
    };
    load_saved_mod_with_net_hook(
        &ctx.bundle.case_dir,
        model_name,
        controls.clone(),
        job.clone(),
        Some(&mut net_hook),
    )
    .map_err(report_failure("load failed in do_read_saved_model"))
}

/// As [`init_or_update_model_from_bundle`], for a model the caller has just
/// read from a ZAMS catalog (a binary component seed). Upstream loads such a
/// model through `model_builder`'s `do_load_zams_model` route, which ends in
/// `finish_load_model` before the `&star_job` controls apply
/// (`star/private/init.f90:1007-1016, 1046`), unlike a model carried over
/// from an earlier stage.
///
/// # Errors
/// As [`init_or_update_model_from_bundle`].
pub fn init_model_from_zams_seed(
    bundle: &InlistBundle,
    seed: StarModel,
    extras: &mut dyn StarExtras,
) -> Result<StarModel, StarError> {
    match init_or_update_model_impl(
        bundle,
        Some(seed),
        extras,
        true,
        None,
        "stage_1",
    )? {
        InitModelOutcome::Model(m) => Ok(*m),
        InitModelOutcome::Terminate(reason) => Err(StarError::InvalidInput(
            format!("stage terminated during initialization: {reason}"),
        )),
    }
}

/// Initializes a binary component star by loading a named MESA restart photo
/// (`1_<photo>` / `2_<photo>`) under `bundle` with `restart = true`.
///
/// # Errors
/// As [`init_or_update_model_from_bundle`].
pub fn init_model_from_restart_photo(
    bundle: &InlistBundle,
    restart_filename: &str,
    extras: &mut dyn StarExtras,
) -> Result<StarModel, StarError> {
    match start_run1_star_outcome(bundle, extras, true, restart_filename)? {
        InitModelOutcome::Model(m) => Ok(*m),
        InitModelOutcome::Terminate(reason) => Err(StarError::InvalidInput(
            format!("restart terminated during initialization: {reason}"),
        )),
    }
}

/// Initializes a [`StarModel`] from `bundle` for a `run1_star` track with
/// explicit `okay_to_restart` and `restart_filename` controls
/// (`star/job/run_star_support.f90:124-160, 433-442`).
///
/// # Errors
/// Returns [`StarError`] if initialization fails or terminates early before
/// evolution starts (matching [`init_or_update_model_from_bundle`]).
pub fn start_run1_star(
    bundle: &InlistBundle,
    extras: &mut dyn StarExtras,
    okay_to_restart: bool,
    restart_filename: &str,
) -> Result<StarModel, StarError> {
    match start_run1_star_outcome(
        bundle,
        extras,
        okay_to_restart,
        restart_filename,
    )? {
        InitModelOutcome::Model(m) => Ok(*m),
        InitModelOutcome::Terminate(reason) => Err(StarError::InvalidInput(
            format!("stage terminated during initialization: {reason}"),
        )),
    }
}

pub(crate) fn init_or_update_model_from_bundle_outcome(
    bundle: &InlistBundle,
    existing_model: Option<StarModel>,
    extras: &mut dyn StarExtras,
) -> Result<InitModelOutcome, StarError> {
    // `run1_star` is called with `okay_to_restart = .true.` and
    // `restart_filename = 'restart_photo'` (`star/job/run_star.f90:37`,
    // `star/job/run_star_support.f90:98`).
    init_or_update_model_impl(
        bundle,
        existing_model,
        extras,
        false,
        Some(crate::init::restart::RESTART_PHOTO_NAME),
        "stage_1",
    )
}

pub(crate) fn init_or_update_model_from_bundle_outcome_with_stage_id(
    bundle: &InlistBundle,
    existing_model: Option<StarModel>,
    extras: &mut dyn StarExtras,
    stage_id: &str,
) -> Result<InitModelOutcome, StarError> {
    init_or_update_model_impl(
        bundle,
        existing_model,
        extras,
        false,
        Some(crate::init::restart::RESTART_PHOTO_NAME),
        stage_id,
    )
}

/// As [`init_or_update_model_from_bundle_outcome`] for a new star of
/// `start_run1_star` with `okay_to_restart` and `restart_filename`
/// (`star/job/run_star_support.f90:124-160, 433-442`), as
/// `do_run_multi_stars` starts its stars (`star/job/multi_stars_extras.inc:
/// 35, 50-53`).
///
/// # Errors
/// As [`init_or_update_model_from_bundle_outcome`].
pub(crate) fn start_run1_star_outcome(
    bundle: &InlistBundle,
    extras: &mut dyn StarExtras,
    okay_to_restart: bool,
    restart_filename: &str,
) -> Result<InitModelOutcome, StarError> {
    init_or_update_model_impl(
        bundle,
        None,
        extras,
        false,
        okay_to_restart.then_some(restart_filename),
        "stage_1",
    )
}

/// Builds the initial `&controls` namelist state from the stage inlist bundle
/// (`star/job/run_star_support.f90:382-383`, `star/public/star_lib.f90:273-279`,
/// `star/private/ctrls_io.f90:595-611`).
pub(crate) fn controls_namelist_from_bundle(
    bundle: &InlistBundle,
) -> crate::controls::read_controls::ControlsNamelist {
    crate::controls::read_controls::ControlsNamelist {
        section: bundle.sections.get("controls").cloned().unwrap_or_default(),
        allow_unsupported_controls: bundle.allow_unsupported_controls,
    }
}

fn init_or_update_model_impl(
    bundle: &InlistBundle,
    existing_model: Option<StarModel>,
    extras: &mut dyn StarExtras,
    existing_is_zams_seed: bool,
    restart_filename: Option<&str>,
    stage_id: &str,
) -> Result<InitModelOutcome, StarError> {
    init_or_update_model_impl_inner(
        bundle,
        existing_model,
        extras,
        existing_is_zams_seed,
        restart_filename,
        stage_id,
    )
}

/// Runs [`model_builder_tail`] with the settings `model_builder` holds
/// around it (`star/private/init.f90:915-922, 1120-1122`):
/// `num_trace_history_values = 0` and `warning_limit_for_max_residual = 1`
/// for the tail, both restored afterwards (`init.f90:915-919, 1121-1122`),
/// and `doing_first_model_of_run = .true.` before and after it.
///
/// # Errors
/// The errors of [`model_builder_tail`].
pub(crate) fn run_model_builder_tail(
    model: &mut StarModel,
    did_create_pre_ms: bool,
    did_create_initial_model: bool,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    hold_model_builder_settings(model, extras, |m, ex| {
        model_builder_tail(m, did_create_pre_ms, did_create_initial_model, ex)
    })
}

/// Runs `body` with the settings `model_builder` holds from before the model
/// is read or built to its end (`star/private/init.f90:915-922,
/// 1120-1122`): `num_trace_history_values = 0` and
/// `warning_limit_for_max_residual = 1`, both restored afterwards,
/// `doing_first_model_of_run = .true.` before and after, and
/// `doing_first_model_after_restart = .false.`.
fn hold_model_builder_settings(
    model: &mut StarModel,
    extras: &mut dyn StarExtras,
    body: impl FnOnce(&mut StarModel, &mut dyn StarExtras) -> Result<(), StarError>,
) -> Result<(), StarError> {
    let saved_trace_vals = model.controls.output.num_trace_history_values;
    // `star/private/init.f90:918-919`.
    let saved_warning_limit = model.controls.warning_limit_for_max_residual;
    model.with_internal_controls_diff(
        "init:hold_model_builder_settings:set",
        "star/private/init.f90:918-919",
        |c| {
            c.output.num_trace_history_values = 0;
            c.warning_limit_for_max_residual = 1.0;
        },
    );
    model.doing_first_model_of_run = true;
    model.doing_first_model_after_restart = false;
    let res = body(model, extras);
    model.doing_first_model_of_run = true;
    model.doing_first_model_after_restart = false;
    // `star/private/init.f90:1122`.
    model.with_internal_controls_diff(
        "init:hold_model_builder_settings:restore",
        "star/private/init.f90:1122",
        |c| {
            c.output.num_trace_history_values = saved_trace_vals;
            c.warning_limit_for_max_residual = saved_warning_limit;
        },
    );
    res
}

/// `write(*,*) msg` (list-directed: one leading blank) before a failed
/// `model_builder` step returns its `ierr` (`star/private/init.f90`).
fn report_failure(msg: &'static str) -> impl FnOnce(StarError) -> StarError {
    move |e| {
        println!(" {msg}");
        e
    }
}

/// `check_initials` (`star/private/init.f90:1144-1159`): terminal warnings
/// when the loaded model's `initial_mass` or `initial_z` differ from the
/// inlist values by more than `1d-3` of them.
pub(super) fn check_initials(
    initial_mass: f64,
    initial_z: f64,
    model: &StarModel,
) {
    let c = &model.controls;
    if (initial_mass - c.initial_mass).abs() > 1.0e-3 * initial_mass
        && initial_mass > 0.0
    {
        write_formats_1("WARNING -- inlist initial_mass ignored", initial_mass);
        write_formats_1("using saved initial_mass instead", c.initial_mass);
        println!();
    }
    if (initial_z - c.initial_z).abs() > 1.0e-3 * initial_z && initial_z > 0.0 {
        write_formats_1("WARNING -- inlist initial_z ignored", initial_z);
        write_formats_1("using saved initial_z instead", c.initial_z);
        println!();
    }
}

/// The tail of `model_builder` after the model is read or built
/// (`star/private/init.f90:1042-1118`), for a non-`RSP` star.
///
/// # Errors
/// Propagates errors from `finish_load_model`, `set_phase_of_evolution` and
/// the relaxes.
/// `model_builder` starts with `if (s% initial_y < 0) s% initial_y =
/// max(0d0, min(1d0, 0.24d0 + 2*initial_z))` from the inlist's `initial_z`,
/// before any model is loaded or built (`star/private/init.f90:891-894`); a
/// loaded `.mod` file does not set `initial_y` (`read_model.f90:283, 366`).
pub(crate) fn model_builder_initial_y(
    controls: &mut crate::controls::StarControls,
) {
    if controls.initial_y < 0.0 {
        // `star/make/init.o:0x804,0x80c` operand order.
        controls.initial_y = spyres_math::f_max_mesa(
            spyres_math::f_min_mesa(0.24 + 2.0 * controls.initial_z, 1.0),
            0.0,
        );
    }
}

/// `do k=1,s% nz; s% extra_heat(k) = 0` (`star/private/init.f90:1042-1044`),
/// on every `model_builder` route before `finish_load_model`. `extra_heat`
/// is an `auto_diff` value, so its partials clear too.
pub(crate) fn zero_extra_heat(model: &mut StarModel) {
    let nz = model.nz;
    let aux = &mut model.aux;
    for v in [
        &mut aux.extra_heat,
        &mut aux.d_extra_heat_dlnd,
        &mut aux.d_extra_heat_dlnt,
    ] {
        v.iter_mut().take(nz).for_each(|x| *x = 0.0);
    }
}

fn model_builder_tail(
    model: &mut StarModel,
    did_create_pre_ms: bool,
    did_create_initial_model: bool,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    zero_extra_heat(model);
    finish_load_model(model, extras)
        .map_err(report_failure("failed in finish_load_model"))?;
    if model.controls.rsp_flag {
        // The same cap and phase, then `rsp_total_energy_integrals`
        // (`init.f90:1052-1063`).
        crate::rsp::driver::model_builder_rsp_tail(model)?;
    } else {
        if model.controls.max_years_for_timestep > 0.0 {
            // `init.f90:1052-1053`, `star/make/init.o:0x695`
            // (`minsd dt_next, secyer*max_years`).
            model.dt_next = spyres_math::f_min_mesa(
                SECYER * model.controls.max_years_for_timestep,
                model.dt_next,
            );
        }
        // `call set_phase_of_evolution(s)` (`init.f90:1054`), with
        // `doing_first_model_of_run = .true.` from `init.f90:921`.
        crate::evolve::core_masses::set_phase_of_evolution_checked(
            model,
            model.doing_first_model_of_run,
        )?;
        // `eval_deltaM_total_energy_integrals(s, 1, s% nz, s% mstar,
        // .false., ...)` (`init.f90:1064-1075`). `SPYRES` keeps
        // `s% total_energy`; the other totals are recomputed where history
        // and profiles read them.
        let (_, (_, _, _, _, _, total_energy)) =
            crate::evolve::support::eval_delta_m_total_energy_integrals(
                model,
                0,
                model.nz,
                model.mstar,
                false,
            );
        model.aux.total_energy = total_energy;
    }
    if did_create_pre_ms {
        relax_after_create_pre_ms_model(model, extras)?;
    } else if did_create_initial_model
        && model.job.initial_model_relax_num_steps > 0
    {
        // `init.f90:1110-1118`.
        let (num_steps, dt_next) =
            (model.job.initial_model_relax_num_steps, model.dt_next);
        do_relax_num_steps(model, num_steps, dt_next, extras)
            .map_err(report_failure("failed in do_relax_num_steps"))?;
    }
    Ok(())
}

/// The checks `do_load1_star` makes before it picks a route
/// (`star/job/run_star_support.f90:1612-1706`), for a star with no model yet.
///
/// A photo restart (`restart_photo` in the case directory, found by
/// `doing_a_restart`, `star/job/run_star_support.f90:433-442`) takes the
/// first route of `do_load1_star` (`:1620-1622`) and is not checked here.
/// `load_saved_photo` takes its own route before these checks
/// (`:1624-1628`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] for the
/// conflicting route flags upstream stops on with `mesa_error`
/// (`run_star_support.f90:1635-1645, 1655-1659`), and for
/// `create_RSP2_model`, whose `model_builder` route stops with
/// `mesa_error('need to add build_rsp2_model')`
/// (`star/private/init.f90:1026-1029`).
fn check_load1_star_dispatch(bundle: &InlistBundle) -> Result<(), StarError> {
    let job = &bundle.job;
    if job.load_saved_model {
        if job.misc.create_merger_model {
            conflict_lines("load_saved_model and create_merger_model set true");
            return Err(StarError::InvalidInput(String::from(
                "you have both load_saved_model and create_merger_model set true \
                 (star/job/run_star_support.f90:1630-1634)",
            )));
        }
        if job.create_pre_ms_model {
            conflict_lines(
                "load_saved_model and create_pre_main_sequence_model set true",
            );
            return Err(StarError::InvalidInput(String::from(
                "you have both load_saved_model and create_pre_main_sequence_model set true \
                 (star/job/run_star_support.f90:1635-1639)",
            )));
        }
        if job.create_initial_model {
            conflict_lines(
                "load_saved_model and create_initial_model set true",
            );
            return Err(StarError::InvalidInput(String::from(
                "you have both load_saved_model and create_initial_model set true \
                 (star/job/run_star_support.f90:1641-1645)",
            )));
        }
        return Ok(());
    }
    if job.create_pre_ms_model {
        if job.create_initial_model {
            // `if (.not. restart) write(*, *) 'create pre-main-sequence
            // model'` comes before the check (`:1654`).
            println!(" create pre-main-sequence model");
            conflict_lines("create_pre_main_sequence_model and create_initial_model set true");
            return Err(StarError::InvalidInput(String::from(
                "you have both create_pre_main_sequence_model and create_initial_model set true \
                 (star/job/run_star_support.f90:1655-1659)",
            )));
        }
        return Ok(());
    }
    if !job.create_rsp_model && bundle.controls.rsp2.create_rsp2_model {
        // `star_create_RSP2_model` (`run_star_support.f90:1673-1676`).
        crate::init::init_extra::create_rsp2_model(&bundle.case_dir)?;
    }
    Ok(())
}

fn init_or_update_model_impl_inner(
    bundle: &InlistBundle,
    mut existing_model: Option<StarModel>,
    extras: &mut dyn StarExtras,
    existing_is_zams_seed: bool,
    restart_filename: Option<&str>,
    stage_id: &str,
) -> Result<InitModelOutcome, StarError> {
    let _net_dir_guard = NetSearchDirGuard::new(&bundle.case_dir);
    // `extras_controls` runs after `star_setup` reads the inlists and before
    // `do_star_job_controls_before` and the model load
    // (`star/job/run_star_support.f90:429-459`): the star has its controls
    // but no model yet, so the hook sees a model with no cells. The controls
    // and `&star_job` values it changes, and the hooks it installs, carry
    // over to the loaded model.
    let (bundle, hooks) = {
        let mut shell = StarModel::new(
            0,
            Vec::new(),
            bundle.job.clone(),
            bundle.controls.clone(),
        );
        shell.set_initial_eos_kap(
            stage_id,
            &bundle.entry_inlist,
            &bundle.eos_config,
            bundle.kap_config.clone(),
        );
        let section_bool = |section: &str, key: &str| -> bool {
            bundle
                .sections
                .get(section)
                .and_then(|s| s.try_get_bool(section, key).ok().flatten())
                .unwrap_or(false)
        };
        shell.aux.use_other_eos_component =
            section_bool("eos", "use_other_eos_component");
        shell.aux.use_other_eos_results =
            section_bool("eos", "use_other_eos_results");
        shell.aux.use_other_elect_cond_opacity =
            section_bool("kap", "use_other_elect_cond_opacity");
        shell.aux.use_other_compton_opacity =
            section_bool("kap", "use_other_compton_opacity");
        shell.aux.use_other_radiative_opacity =
            section_bool("kap", "use_other_radiative_opacity");
        // `star_setup` populates `&controls` namelist state before
        // `extras_controls` (`star/job/run_star_support.f90:382-383, 419-421`,
        // `star/private/ctrls_io.f90:595-611`).
        shell.controls_namelist = Some(controls_namelist_from_bundle(bundle));
        // `add_fpe_checks` and `multiply_tolerances` after `star_setup`
        // (`star/job/run_star_support.f90:386-392, 3612-3677`).
        add_fpe_checks()?;
        crate::init::run_star_support_extra::multiply_tolerances_with_f64(
            &mut shell,
            bundle.resolution_factor,
        )?;
        // Module-level partials self-tests force one thread
        // (`star/job/run_star_support.f90:397-402`). SPYRES's strict mode
        // gives the same result on any thread count, so only the line is
        // written.
        let c = &shell.controls;
        if (c.solver_test_atm_partials
            || c.solver_test_eos_partials
            || c.solver_test_kap_partials
            || c.solver_test_net_partials)
            && c.solver_test_partials_k > 0
            && c.solver_test_partials_dx_0 > 0.0
        {
            println!(
                " Forcing single-thread mode for testing of module-level partials"
            );
        }
        // Blank OP mono data paths take their environment variables after
        // the inlists are read and before `extras_controls`
        // (`star/job/run_star_support.f90:407-417`).
        shell.with_internal_controls_diff(
            "run_star_support:op_mono_env_defaults:l407",
            "star/job/run_star_support.f90:407-417",
            |c| c.op_mono.resolve_environment_defaults(&bundle.case_dir),
        );
        extras.extras_controls(&mut shell)?;
        crate::inlist::runner::install_star_aux_hooks(&*extras, &mut shell);
        reject_hook_flags_without_handler(
            &mut shell,
            bundle.allow_unsupported_controls,
        )?;
        let mut b = bundle.clone();
        b.controls = shell.controls.into_parts().0;
        b.job = shell.job.into_parts().0;
        if let Some(nl) = shell.controls_namelist {
            b.sections.insert(String::from("controls"), nl.section);
        }
        (b, shell.aux)
    };
    let bundle = &bundle;
    let _hooks_guard = ExtrasHooksGuard::new(&hooks);
    // `starlib_init(s, ierr)` fixes `rates_cache_suffix_for_star` once per run
    // before `do_load1_star` (`star/job/run_star_support.f90:371`,
    // `star/public/star_lib.f90:154-171`, `star/private/star_private_def.f90:442`).
    crate::micro::rates_run::current_rates_run()
        .set_cache_suffix_once(&bundle.job.rate_cache_suffix)
        .map_err(|e| StarError::MicrophysicsError(e.to_string()))?;
    if let Some(prev) = existing_model.as_ref() {
        prev.rates_run
            .set_cache_suffix_once(&bundle.job.rate_cache_suffix)
            .map_err(|e| StarError::MicrophysicsError(e.to_string()))?;
    }
    if let Some(mesa_dir) = crate::controls::star_job::resolve_star_mesa_dir(
        &bundle.job.mesa_dir,
        Some(&bundle.case_dir),
    ) {
        let ver_path = mesa_dir.join("data").join("version_number");
        let _ = std::fs::read_to_string(&ver_path).map_err(|e| {
            StarError::IoError(format!(
                "failed to open '{}': {e}",
                ver_path.display()
            ))
        })?;
    }
    // Upstream's `restart` is a photo restart only
    // (`star/job/run_star_support.f90:433-442`). A model passed in by an API
    // caller and a binary seed are not restarts: every `.not. restart`
    // control applies. The `./rn` stage runner passes no model, because each
    // `do_one` is a separate MESA process that reads the `.mod` file the
    // earlier stage saved; it reads a `restart_photo` like any run.
    // `restart_filename` is `None` when the caller does not allow a restart
    // (`okay_to_restart = .false.`).
    let restart_file = restart_filename.map(|name| {
        crate::init::restart::restart_file_name(
            name,
            &bundle.controls.output.photo_directory,
        )
    });
    let restart = existing_model.is_none()
        && restart_file.as_deref().is_some_and(|f| {
            crate::init::init_extra::doing_restart(&bundle.case_dir.join(f))
        });
    // `else if (s% job% load_saved_photo)`: `star_load_restart_photo` on
    // `saved_photo_name`, the second route of `do_load1_star`
    // (`star/job/run_star_support.f90:1624-1628`). `star_load_restart_photo`
    // builds the star with `model_builder`'s `restart` branch
    // (`star/private/init.f90:839-845`), while `do_load1_star`'s own
    // `restart` stays `.false.` for the `&star_job` changes after it.
    // `show_log_description_at_start .and. .not. restart`
    // (`star/job/run_star_support.f90:444-448`).
    if bundle.job.show_log_description_at_start && !restart {
        println!();
        show_log_description();
    }
    let photo_load = existing_model.is_none()
        && !restart
        && bundle.job.misc.load_saved_photo;
    let builder_restart = restart || photo_load;
    if existing_model.is_none() && !builder_restart {
        check_load1_star_dispatch(bundle)?;
    }
    // `do_load1_star` takes the restart route before every build route
    // (`star/job/run_star_support.f90:1620-1628`).
    let rsp_outcome = if builder_restart {
        crate::rsp::driver::InitRspOutcome::NotHandled
    } else {
        crate::rsp::driver::init_rsp_model_from_bundle(
            bundle,
            &mut existing_model,
            &hooks,
            extras,
            stage_id,
        )?
    };
    match rsp_outcome {
        crate::rsp::driver::InitRspOutcome::Model(mut m) => {
            carry_extras_hooks(&hooks, &mut m);
            return Ok(InitModelOutcome::Model(m));
        }
        crate::rsp::driver::InitRspOutcome::Terminate(reason) => {
            return Ok(InitModelOutcome::Terminate(reason));
        }
        crate::rsp::driver::InitRspOutcome::NotHandled => {}
    }
    let mut job = bundle.job.clone();
    let mut controls = bundle.controls.clone();
    model_builder_initial_y(&mut controls);
    let mut initial_y = controls.initial_y;
    // The routes that build a model start from `s% v_flag = u_flag =
    // rotation_flag = D_omega_flag = am_nu_rot_flag = .false.`
    // (`star/private/init.f90:933-940`), whatever flags `controls` carries;
    // the `&star_job` flag changes apply after the model is built, in
    // `do_star_job_controls_after` (`star/job/run_star_support.f90:2056-2136`).
    let mut build_controls = controls.clone();
    build_controls.v_flag = false;
    build_controls.u_flag = false;
    build_controls.rotation_flag = false;
    build_controls.d_omega_flag = false;
    build_controls.am_nu_rot_flag = false;
    // `get_zams_model` relaxes a model taken at the edge of the ZAMS file to
    // the requested mass (`star/private/init_model.f90:118-127`); the relax
    // runs below, once the star has its `&star_job` settings, hooks and
    // `tau_base` (`star/job/run_star_support.f90:429-459, 1546`) and inside
    // the settings `model_builder` holds (`star/private/init.f90:915-922`).
    let builder_net_ctx = BuilderNetCtx {
        bundle,
        hooks: &hooks,
    };
    let mut zams_relax_to_mass: Option<f64> = None;
    let mut did_create_pre_ms = false;
    let mut did_create_initial_model = false;
    let mut did_use_other_build_initial = false;
    let mut did_load_saved_model = false;
    let mut did_merger = false;
    let mut did_load_zams_model =
        existing_is_zams_seed && existing_model.is_some();
    let had_existing_model = existing_model.is_some();
    let mut model = if builder_restart {
        // `star_load_restart_photo(id, restart_filename, ierr)` or, for
        // `load_saved_photo`, on `saved_photo_name`
        // (`star/job/run_star_support.f90:1620-1628`).
        let photo_name = if photo_load {
            let name = job.misc.saved_photo_name.trim_end().to_owned();
            println!("load saved photo {name}");
            println!();
            name
        } else {
            restart_file.clone().unwrap_or_default()
        };
        let mut m = crate::init::restart::load_restart_photo(
            bundle,
            controls.clone(),
            job.clone(),
            &hooks,
            &photo_name,
            extras,
        )?;
        m.aux.loaded_from_saved_photo = photo_load;
        m
    } else if let Some(mut prev) = existing_model {
        // `model_builder` starts with `s% dt = 0` and `s% termination_code =
        // -1` (`star/private/init.f90:896-897`); the routes below build or
        // read a new star, which starts that way.
        prev.dt = 0.0;
        prev.aux.step_hist.termination_code = None;
        prev.doing_first_model_after_restart = false;
        prev.aux.loaded_from_saved_photo = false;
        let pre_species = if existing_is_zams_seed {
            0
        } else {
            prev.species
        };
        let net_name = prev.job.net_name.trim_end().to_string();
        // Carried-over stages stand in for `do_read_saved_model`
        // (`star/private/read_model.f90:307-381`): run `set_net` with the
        // incoming stage's `bundle` `&controls`/`&star_job` overlaid with
        // the saved model's `file_type` flags, `initial_mass`, `initial_z`,
        // `net_name`, and saved scaling factors.
        let mut shell_controls = controls.clone();
        (
            shell_controls.v_flag,
            shell_controls.u_flag,
            shell_controls.rotation_flag,
            shell_controls.rti_flag,
            shell_controls.d_omega_flag,
            shell_controls.am_nu_rot_flag,
            shell_controls.rsp_flag,
            shell_controls.rsp2_flag,
        ) = (
            prev.controls.v_flag,
            prev.controls.u_flag,
            prev.controls.rotation_flag,
            prev.controls.rti_flag,
            prev.controls.d_omega_flag,
            prev.controls.am_nu_rot_flag,
            prev.controls.rsp_flag,
            prev.controls.rsp2_flag,
        );
        shell_controls.initial_mass = prev.controls.initial_mass;
        shell_controls.initial_z = prev.controls.initial_z;
        reconcile_saved_scaling_factor(
            &mut shell_controls.tau_factor,
            prev.controls.tau_factor,
            job.set_to_this_tau_factor,
        );
        reconcile_saved_scaling_factor(
            &mut shell_controls.misc.tsurf_factor,
            prev.controls.misc.tsurf_factor,
            job.set_to_this_tsurf_factor,
        );
        reconcile_saved_scaling_factor(
            &mut shell_controls.opacity_factor,
            prev.controls.opacity_factor,
            job.relax_to_this_opacity_factor,
        );
        let mut shell_job = job.clone();
        shell_job.net_name.clone_from(&net_name);
        let masses = if existing_is_zams_seed {
            let mstar = controls.initial_mass * spyres_const::MSUN;
            (mstar, mstar, 0.0)
        } else {
            (prev.mstar, prev.xmstar, prev.m_center)
        };
        let net_shell = run_model_builder_set_net(
            ModelBuilderNetShellSpec {
                controls: shell_controls,
                job: shell_job,
                net_name: &net_name,
                pre_species,
                pre_nz: 0,
                masses,
                eos_config: bundle.eos_config,
                kap_config: bundle.kap_config.clone(),
                bundle,
                hooks: &hooks,
                rates_run: Some(prev.rates_run.clone()),
                initial_xtra: Some((
                    prev.aux.step_hist.xtra,
                    prev.aux.step_hist.ixtra,
                    prev.aux.step_hist.lxtra,
                )),
            },
            extras,
        )?;
        controls = net_shell.controls.get().clone();
        job = net_shell.job.get().clone();
        initial_y = controls.initial_y;
        prev.with_internal_controls_diff(
            "init:net_shell",
            "star/private/init.f90:950-959",
            |c| *c = controls.clone(),
        );
        prev.with_internal_job_diff(
            "init:net_shell",
            "star/private/init.f90:950-959",
            |j| *j = job.clone(),
        );
        apply_model_builder_net_state(&mut prev, net_shell);
        prev
    } else if job.load_saved_model {
        did_load_saved_model = true;
        // `star/job/run_star_support.f90:1646-1647`.
        println!("load saved model {}", job.saved_model_name.trim_end());
        println!();
        let m = load_saved_mod_for_builder(
            &job.saved_model_name,
            &controls,
            &job,
            &builder_net_ctx,
            extras,
        )?;
        // `call check_initials` (`star/private/init.f90:931`).
        check_initials(controls.initial_mass, controls.initial_z, &m);
        controls = m.controls.get().clone();
        job = m.job.get().clone();
        initial_y = controls.initial_y;
        m
    } else if job.misc.create_merger_model {
        // `create_merger_model` (`star/job/run_star_support.f90:1650-1652,
        // 1708-1801`): the conflicting-option stops (`:1722-1732`), then
        // `star_read_model` on the first star, which is `model_builder`'s
        // saved-model route (`star/private/init.f90:827-836`). The second
        // star and the relaxes follow the builder's tail below.
        if job.create_pre_ms_model {
            println!(
                " you have both load_saved_model and \
                 create_pre_main_sequence_model set true"
            );
            println!(" please pick one and try again");
            return Err(StarError::InvalidInput(String::from(
                "mesa_error: create_merger_model with \
                 create_pre_main_sequence_model \
                 (star/job/run_star_support.f90:1722-1727)",
            )));
        }
        if job.create_initial_model {
            println!(
                " you have both load_saved_model and create_initial_model \
                 set true"
            );
            println!(" please pick one and try again");
            return Err(StarError::InvalidInput(String::from(
                "mesa_error: create_merger_model with create_initial_model \
                 (star/job/run_star_support.f90:1728-1732)",
            )));
        }
        did_load_saved_model = true;
        did_merger = true;
        let m = load_saved_mod_for_builder(
            &job.misc.saved_model_for_merger_1,
            &controls,
            &job,
            &builder_net_ctx,
            extras,
        )?;
        // `call check_initials` (`star/private/init.f90:931`).
        check_initials(controls.initial_mass, controls.initial_z, &m);
        controls = m.controls.get().clone();
        job = m.job.get().clone();
        initial_y = controls.initial_y;
        m
    } else if job.create_pre_ms_model {
        did_create_pre_ms = true;
        // `if (.not. restart) write(*, *) ...` (`:1654`); the restart route
        // was taken above.
        println!(" create pre-main-sequence model");
        // `star/private/init.f90:968-990`: min-mass check before `set_net`
        // (`:991-998`).
        crate::init::pre_ms::check_pre_ms_min_mass(
            build_controls.initial_mass,
        )?;
        let pre_ms_net = model_builder_build_net_name(&build_controls, &job);
        let mstar = build_controls.initial_mass * spyres_const::MSUN;
        let net_shell = run_model_builder_set_net(
            ModelBuilderNetShellSpec {
                controls: build_controls.clone(),
                job: job.clone(),
                net_name: &pre_ms_net,
                pre_species: 0,
                pre_nz: 0,
                masses: (mstar, 0.0, mstar),
                eos_config: bundle.eos_config,
                kap_config: bundle.kap_config.clone(),
                bundle,
                hooks: &hooks,
                rates_run: None,
                initial_xtra: None,
            },
            extras,
        )
        .inspect_err(|_| println!(" failed in set_net"))?;
        controls = net_shell.controls.get().clone();
        job = net_shell.job.get().clone();
        initial_y = controls.initial_y;
        let mut m = crate::init::pre_ms::build_pre_ms_model_with_configs(
            net_shell.controls.get().clone(),
            net_shell.job.get().clone(),
            bundle.eos_config,
            bundle.kap_config.clone(),
            Some(&bundle.case_dir),
        )
        .map_err(report_failure("failed in build_pre_ms_model"))?;
        apply_model_builder_net_state(&mut m, net_shell);
        m
    } else if job.create_initial_model {
        // `do_load1_star` (`star/job/run_star_support.f90:1677-1699`) and
        // `model_builder` (`star/private/init.f90:950-966, 1110-1117`).
        println!(" create initial model");
        if job.create_pre_ms_model {
            return Err(StarError::InvalidInput(String::from(
                "you have both create_initial_model and create_pre_main_sequence_model set true",
            )));
        }
        let init_net = model_builder_build_net_name(&build_controls, &job);
        let mstar = build_controls.initial_mass * spyres_const::MSUN;
        let net_shell = run_model_builder_set_net(
            ModelBuilderNetShellSpec {
                controls: build_controls.clone(),
                job: job.clone(),
                net_name: &init_net,
                pre_species: 0,
                pre_nz: 0,
                masses: (mstar, 0.0, mstar),
                eos_config: bundle.eos_config,
                kap_config: bundle.kap_config.clone(),
                bundle,
                hooks: &hooks,
                rates_run: None,
                initial_xtra: None,
            },
            extras,
        )
        .inspect_err(|_| println!(" failed in set_net"))?;
        controls = net_shell.controls.get().clone();
        job = net_shell.job.get().clone();
        initial_y = controls.initial_y;
        if job.use_other_build_initial_model {
            // `build_initial_model` returns right after the hook
            // (`star/private/create_initial_model.f90:89-92`); `model_builder`
            // then sets `dt_next = 1d-5*secyer` (`init.f90:963-964`) and
            // continues as for the built-in model: `finish_load_model`, the
            // `max_years_for_timestep` cap (`init.f90:1046-1054`) and the
            // `initial_model_relax_num_steps` relax (`init.f90:1110-1118`).
            did_use_other_build_initial = true;
            let mut built = net_shell;
            built.mstar = built.controls.initial_mass * spyres_const::MSUN;
            built.m_center = built.mstar - built.xmstar;
            if !extras.other_build_initial_model(&mut built, bundle)? {
                return Err(StarError::InvalidInput(String::from(
                    "use_other_build_initial_model = .true. requires an other_build_initial_model hook",
                )));
            }
            // `s% dt = 0` from `init.f90:896`; the cap at
            // `max_years_for_timestep` comes in `model_builder_tail`.
            built.dt = 0.0;
            built.dt_next = 1.0e-5 * SECYER;
            built
        } else {
            did_create_initial_model = true;
            let mut m =
                crate::init::create_initial_model::build_initial_model_with_configs(
                    net_shell.controls.get().clone(),
                    net_shell.job.get().clone(),
                    bundle.eos_config,
                    bundle.kap_config.clone(),
                    Some(&bundle.case_dir),
                )
                .map_err(report_failure("failed in build_initial_model"))?;
            apply_model_builder_net_state(&mut m, net_shell);
            m
        }
    } else {
        // `do_load_zams_model` -> `get_zams_model`
        // (`star/private/init.f90:1009-1016`, `init_model.f90:65-133`): the
        // ZAMS file header must match `initial_z` and `initial_y` before
        // `set_net` runs (`read_zams_header`, `init_model.f90:185-199, 304-330`).
        did_load_zams_model = true;
        let catalog = crate::init::zams::resolve_zams_catalog_for_case_dir(
            &build_controls,
            &job,
            Some(&bundle.case_dir),
        )?;
        crate::init::zams::check_zams_header_composition(
            &catalog,
            &build_controls,
        )?;
        let mstar = build_controls.initial_mass * spyres_const::MSUN;
        let net_shell = run_model_builder_set_net(
            ModelBuilderNetShellSpec {
                controls: build_controls.clone(),
                job: job.clone(),
                net_name: catalog.net_name.trim_end(),
                pre_species: 0,
                pre_nz: 0,
                masses: (mstar, mstar, 0.0),
                eos_config: bundle.eos_config,
                kap_config: bundle.kap_config.clone(),
                bundle,
                hooks: &hooks,
                rates_run: None,
                initial_xtra: None,
            },
            extras,
        )
        .inspect_err(|_| println!(" failed in set_net"))?;
        controls = net_shell.controls.get().clone();
        job = net_shell.job.get().clone();
        initial_y = controls.initial_y;
        let init_mass = controls.initial_mass;
        let (mut m, in_range) =
            crate::init::zams::load_zams_model_from_catalog_in_range(
                &catalog,
                net_shell.controls.get().clone(),
                net_shell.job.get().clone(),
            )?;
        apply_model_builder_net_state(&mut m, net_shell);
        if !in_range {
            // `initial_mass` lay outside the file: the model was taken at
            // the edge mass and is relaxed to the requested one below
            // (`star/private/init_model.f90:118-127`).
            zams_relax_to_mass = Some(init_mass);
        }
        m
    };

    if did_load_saved_model {
        // `if (s% dt_next < 0) s% dt_next = yrs_for_init_timestep(s)*secyer`
        // after `do_read_saved_model` (`star/private/init.f90:932`): a
        // `.mod` file without a previous-model block leaves `dt_next = -1`,
        // and a saved `dt_next` of `0` is kept.
        if model.dt_next < 0.0 {
            model.dt_next = crate::init::zams::yrs_for_init_timestep(
                model.controls.initial_mass,
            ) * SECYER;
        }
    } else if had_existing_model && !existing_is_zams_seed {
        // An in-memory model handed over by an API caller stands in for the
        // `.mod` file a stage writes and the next one reads: the writer
        // stores `dt_next_unclipped` (`star/private/write_model.f90:229`),
        // so `dt_next` clipped to `0` by `max_age` is restored, and the
        // reader's fallback applies (`star/private/init.f90:932`).
        if model.dt_next <= 0.0 && model.aux.step_hist.dt_next_unclipped > 0.0 {
            model.dt_next = model.aux.step_hist.dt_next_unclipped;
        }
        model.aux.step_hist.dt_next_unclipped = -1.0;
        if model.dt_next <= 0.0 {
            model.dt_next = crate::init::zams::yrs_for_init_timestep(
                model.controls.initial_mass,
            ) * SECYER;
        }
    }

    // Preserve active model state across stages / `.mod` loads unless overridden
    // (a restart star already has the run's controls and `&star_job` with the
    // photo's values on them, `read_star_photo`, which it keeps).
    let preserved_net = model.job.net_name.clone();
    // The model's own flags, as `read_model.f90:344-353` takes them from
    // the file; the `&star_job` changes are applied below.
    let preserved_flags = (
        model.controls.v_flag,
        model.controls.u_flag,
        model.controls.rotation_flag,
        model.controls.rti_flag,
        model.controls.d_omega_flag,
        model.controls.am_nu_rot_flag,
        model.controls.rsp_flag,
        model.controls.rsp2_flag,
    );
    let preserved_tsurf_factor = model.controls.misc.tsurf_factor;
    let preserved_opacity_factor = model.controls.opacity_factor;
    let (preserved_tau, preserved_m, preserved_z) = (
        model.controls.tau_factor,
        model.controls.initial_mass,
        model.controls.initial_z,
    );

    if builder_restart {
        model.with_internal_eos_config_diff(
            "init:restart_eos_config",
            "star/private/init.f90:839-846",
            |e| *e = bundle.eos_config,
        );
        model.with_internal_kap_config_diff(
            "init:restart_kap_config",
            "star/private/init.f90:839-846",
            |k| k.clone_from(&bundle.kap_config),
        );
    } else {
        let set_tau = job.set_to_this_tau_factor;
        let set_tsurf = job.set_to_this_tsurf_factor;
        let relax_opac = job.relax_to_this_opacity_factor;
        model.freeze_stage_baseline(
            stage_id,
            &bundle.entry_inlist,
            controls,
            job.clone(),
            &bundle.eos_config,
            bundle.kap_config.clone(),
        );
        model.with_internal_job_diff(
            "read_model:net_name",
            "star/private/read_model.f90:381",
            |j| j.net_name = preserved_net,
        );
        model.with_internal_controls_diff(
            "read_model:saved_flags",
            "star/private/read_model.f90:344-353",
            |c| {
                (
                    c.v_flag,
                    c.u_flag,
                    c.rotation_flag,
                    c.rti_flag,
                    c.d_omega_flag,
                    c.am_nu_rot_flag,
                    c.rsp_flag,
                    c.rsp2_flag,
                ) = preserved_flags;
            },
        );
        model.with_internal_controls_diff(
            "read_model:initial_mass_z",
            "star/private/read_model.f90:366",
            |c| {
                c.initial_mass = preserved_m;
                c.initial_z = preserved_z;
            },
        );
        // The model's `tau_factor` (as saved in a `.mod` file) replaces the
        // inlist value unless the inlist just set it
        // (`star/private/read_model.f90:307-315`), and likewise for
        // `Tsurf_factor` (`:317-325`) and `opacity_factor` (`:327-335`).
        model.with_internal_controls_diff(
            "read_model:tau_factor",
            "star/private/read_model.f90:307-315",
            |c| {
                reconcile_saved_scaling_factor(
                    &mut c.tau_factor,
                    preserved_tau,
                    set_tau,
                );
            },
        );
        model.with_internal_controls_diff(
            "read_model:Tsurf_factor",
            "star/private/read_model.f90:323",
            |c| {
                reconcile_saved_scaling_factor(
                    &mut c.misc.tsurf_factor,
                    preserved_tsurf_factor,
                    set_tsurf,
                );
            },
        );
        model.with_internal_controls_diff(
            "read_model:opacity_factor",
            "star/private/read_model.f90:333",
            |c| {
                reconcile_saved_scaling_factor(
                    &mut c.opacity_factor,
                    preserved_opacity_factor,
                    relax_opac,
                );
            },
        );
        model.with_internal_controls_diff(
            "init:initial_y",
            "star/private/init.f90:891-894",
            |c| c.initial_y = initial_y,
        );
    }
    // Preserve `&controls` namelist state across `do_load1_star` (including
    // `star_load_restart_photo`) so `star_read_controls` succeeds inside
    // `do_star_job_controls_after` and `extras_startup`
    // (`star/job/run_star_support.f90:443-447, 459-460, 1620-1628`).
    model.controls_namelist = Some(controls_namelist_from_bundle(bundle));

    // The hooks `extras_controls` installed before the model was built or
    // loaded (`star/job/run_star_support.f90:429-459`); a model built under
    // the guard already has them, a model carried over from an earlier stage
    // takes them here.
    carry_extras_hooks(&hooks, &mut model);

    // `do_star_job_controls_before` sets `s% tau_base` from the atmosphere
    // controls (`star/job/run_star_support.f90:1546`), before the model is
    // loaded; a photo restores its own (`star/private/photo_in.f90:151`).
    // Every non-restart route of `model_builder` already ran `set_net_with_extras`
    // (invoking `set_rate_factors` Call 1 in `net_tables` at `net.f90:729` and
    // Call 2 after `set_chem_names` at `net.f90:670`) at its upstream site
    // (`init.f90:950-959, 991-998`, `read_model.f90:381`, `init_model.f90:193`,
    // `rsp.f90:82-90`); restart already ran `set_net` inside
    // `load_restart_photo`.
    if !builder_restart {
        model.tau_base =
            crate::hydro::brunt_surf::get_atm_tau_base(&model.controls)?;
    }
    if builder_restart {
        crate::init::restart::finish_restart(&mut model, extras)?;
    }

    // Every `model_builder` route ends in the same tail
    // (`star/private/init.f90:1042-1121`): `extra_heat` is cleared,
    // `finish_load_model` runs `set_vars` with `s% dt = 0` (or the saved
    // `dt`), `dt_next` is capped at `max_years_for_timestep`, the phase of
    // evolution and the total-energy integrals are set, and a new pre-MS or
    // initial model is relaxed. `num_trace_history_values` is zero
    // throughout (`init.f90:915-916, 1121`) so those relaxes do not trigger
    // `do_get_data_for_history_columns`. `star_read_model` and `star_load_zams`
    // reach the tail before `do_star_job_controls_after` changes the net
    // (`star/job/run_star_support.f90:1912-1916`); its `set_vars` sets the
    // `mlt_D` that `set_new_abundances` reads in `get_test_lgT`
    // (`star/private/adjust_xyz.f90:617-626`).
    if did_load_saved_model
        || did_load_zams_model
        || did_create_pre_ms
        || did_create_initial_model
        || did_use_other_build_initial
    {
        let did_create_initial =
            did_create_initial_model || did_use_other_build_initial;
        hold_model_builder_settings(&mut model, extras, |m, ex| {
            if did_load_zams_model {
                if let Some(init_mass) = zams_relax_to_mass {
                    crate::init::zams::relax_out_of_range_zams_mass(
                        m, init_mass, ex,
                    )
                    .map_err(report_failure("failed in get_zams_model"))?;
                }
                // `if (s% dt_next <= 0d0) s% dt_next =
                // yrs_for_init_timestep(s)*secyer` (`init.f90:1015-1017`).
                if m.dt_next <= 0.0 {
                    m.dt_next = crate::init::zams::yrs_for_init_timestep(
                        m.controls.initial_mass,
                    ) * SECYER;
                }
            }
            model_builder_tail(m, did_create_pre_ms, did_create_initial, ex)
        })?;
    }
    if did_merger {
        // The rest of `create_merger_model` once `star_read_model` returned
        // (`star/job/run_star_support.f90:1735-1800`).
        crate::init::run_star_support_extra::create_merger_model(
            &mut model,
            &bundle.case_dir,
            &job.misc.saved_model_for_merger_2,
            extras,
        )?;
    }

    do_star_job_controls_after(
        &mut model,
        &job,
        bundle,
        restart,
        did_create_pre_ms,
        extras,
    )?;

    if model.controls.rsp_flag {
        crate::inlist::runner::install_star_aux_hooks(&*extras, &mut model);
        // Upstream MESA keeps a single `s% time` (`star/private/rsp.f90:699`,
        // `star/private/evolve.f90:567`); sync the SPYRES `aux.rsp` clock
        // mirror unconditionally after `do_star_job_controls_after`.
        model.aux.rsp.time_sec = model.time_sec;
        model.aux.rsp.time_old_sec = model.aux.rsp.time_sec;
    } else {
        model.sync_mesh_and_pack()?;
        // `other_cgrav` runs inside the `set_vars` below (`set_cgrav`,
        // `star/private/hydro_vars.f90:525,763-776`) from the installed handle.
        crate::inlist::runner::install_star_aux_hooks(&*extras, &mut model);

        set_hydro_vars(&mut model, false, false)?;
        // Re-applying `report.f90:177, 260, 276-325` here offsets the non-upstream
        // `set_hydro_vars` reset above so `extras_startup` (`run_star_support.f90:
        // 479`) and subsequent history/profile/limit checks see populated report
        // fields (`entropy` in `k_B/baryon`, `center_degeneracy`, `dr_div_csound`,
        // `v_div_csound`).
        crate::io::report::do_report_summaries(&mut model)?;
        if model.controls.rsp2_flag {
            let (e0, _) =
                crate::rsp::driver::rsp_total_energy_integrals(&mut model);
            model.aux.total_energy = e0;
            model.aux.rsp.total_energy_old = e0;
            model.aux.rsp.time_sec = model.time_sec;
            model.aux.rsp.time_old_sec = model.aux.rsp.time_sec;
        }
        model.save_start_values()?;
    }
    model.save_old_values();
    model.m_center_old = model.m_center;
    model.xmstar_old = model.xmstar;
    model.r_center_old = model.r_center;
    model.l_center_old = model.l_center;
    model.v_center_old = model.v_center;
    set_job_cumulative_energy_error(&mut model, &job, restart);
    // The two blank lines after `do_star_job_controls_after`
    // (`star/job/run_star_support.f90:466-467`).
    println!();
    println!();
    extras.extras_startup(&mut model, restart)?;
    if !model.job.net_name.trim().is_empty() {
        // `rates_cache_suffix_for_star` (`star/private/star_private_def.f90:442`).
        model
            .rates_run
            .set_cache_suffix_once(&model.job.rate_cache_suffix)
            .map_err(|e| StarError::MicrophysicsError(e.to_string()))?;
        let _ = resolve_model_net(&model)?;
    }

    Ok(InitModelOutcome::Model(Box::new(model)))
}

/// The `set_cumulative_energy_error` block of `write_start_info`
/// (`star/job/run_star_support.f90:2762-2767`): its line is written in
/// `write_start_info`, and the value is set here, after `save_old_values`,
/// which would otherwise overwrite it.
pub(crate) fn set_job_cumulative_energy_error(
    model: &mut StarModel,
    job: &StarJobControls,
    restart: bool,
) {
    let at_init_step = i64::try_from(model.model_number)
        .is_ok_and(|m| m == job.set_cumulative_energy_error_at_step);
    if job.set_cumulative_energy_error
        || (job.set_initial_cumulative_energy_error && !restart)
        || at_init_step
    {
        model.aux.cumulative_energy_error = job.new_cumulative_energy_error;
        model.aux.step_hist.cumulative_energy_error_old =
            job.new_cumulative_energy_error;
    }
}

/// `do_star_job_controls_after` (`star/job/run_star_support.f90:1895-2670`)
/// and the `write_start_info` and `check_if_want_to_stop_warnings` calls of
/// `before_evolve_loop` that follow it, for every route of `do_load1_star`,
/// the `RSP` routes included (#1716). `did_create_pre_ms` tells whether the
/// star was built on `new_net_name` already.
///
/// # Errors
/// The failures of the `&star_job` changes and relaxes, as upstream's
/// `failed(...)` returns.
#[allow(clippy::too_many_lines)]
pub(crate) fn do_star_job_controls_after(
    model: &mut StarModel,
    job: &StarJobControls,
    bundle: &InlistBundle,
    restart: bool,
    did_create_pre_ms: bool,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    // 1. Reaction network switching (`change_net` / `change_initial_net`)
    // A pre-MS model is already built on `new_net_name` (`pre_ms_change_net`,
    // `star/job/run_star_support.f90:1661-1667`), and `change_net` returns
    // when the new name equals `s% net_name` (`star/private/adjust_xyz.f90:93`).
    let pre_ms_on_new_net = did_create_pre_ms
        && model.job.net_name.trim() == job.new_net_name.trim();
    // `change_net .or. (change_initial_net .and. .not. restart)`
    // (`star/job/run_star_support.f90:1912`).
    if (job.change_net || (job.change_initial_net && !restart))
        && !job.new_net_name.is_empty()
        && !pre_ms_on_new_net
    {
        // `star_change_to_new_net(id, s% job% adjust_abundances_for_new_isos,
        // ...)` (`star/job/run_star_support.f90:1912-1916`).
        crate::micro::micro::change_model_network_with_adjust_and_extras(
            model,
            &job.new_net_name,
            Some(&bundle.case_dir),
            job.adjust_abundances_for_new_isos,
            extras,
        )?;
    }
    // `star_change_to_new_small_net` is `change_small_net`, which calls
    // `do_composition_fixup` as `change_net` does
    // (`star/private/adjust_xyz.f90:62-70`;
    // `star/job/run_star_support.f90:1918-1925`).
    if job.change_small_net || (job.change_initial_small_net && !restart) {
        use spyres_utils::fortran_format::FortranValue::{Int, Str};
        write_list(&[Str(&format!(
            "change small net to {}",
            job.new_small_net_name.trim_end()
        ))])?;
        crate::micro::micro::change_model_network_with_adjust_and_extras(
            model,
            &job.new_small_net_name,
            Some(&bundle.case_dir),
            job.adjust_abundances_for_new_isos,
            extras,
        )?;
        write_list(&[
            Str("number of species"),
            Int(i64::try_from(model.species).unwrap_or(i64::MAX)),
        ])?;
    }

    // `star_set_history_columns` and `star_set_profile_columns`, each after
    // its `read` line (`star/job/run_star_support.f90:1926-1934`): the
    // column lists are read here, so a bad item stops the run at start-up.
    for (file, is_history) in [
        (job.history_columns_file.trim_end(), true),
        (job.profile_columns_file.trim_end(), false),
    ] {
        if !file.is_empty() {
            println!(" read {file}");
        }
        if is_history {
            crate::io::history::parser::resolve_star_history_columns(
                model,
                Some(&bundle.case_dir),
            )?;
        } else {
            crate::io::profile::columns::resolve_star_profile_columns(
                model,
                Some(&bundle.case_dir),
            )?;
        }
    }

    // `model_builder` ends non-restart build/model loads with
    // `doing_first_model_of_run = .true.` (`star/private/init.f90:1120`),
    // while `load_restart_photo` (`restart` and `load_saved_photo`) sets
    // `doing_first_model_of_run = .false.` and
    // `doing_first_model_after_restart = .true.` (`init.f90:900-901`). Every
    // non-restart run starts with fresh history headers (`init.f90:583`).
    if !restart {
        if !model.doing_first_model_after_restart {
            model.doing_first_model_of_run = true;
        }
        model.apply_star_job_controls_diff(
            "star_job:need_to_set_history_names_etc",
            |c| c.output.need_to_set_history_names_etc = true,
        );
        model.aux.step_hist.need_to_update_history_now = false;
    }

    // 2. Age, model number and initial timestep, which upstream sets before
    // the flag changes and relaxes (`star/job/run_star_support.f90:1957-2012`).
    // `set_tau_factor` (`star/job/run_star_support.f90:1949-1953`).
    if job.set_tau_factor || (job.set_initial_tau_factor && !restart) {
        line1("set_tau_factor", job.set_to_this_tau_factor);
        model.apply_star_job_controls_diff("star_job:set_tau_factor", |c| {
            c.tau_factor = job.set_to_this_tau_factor;
        });
    }
    // `set_Tsurf_factor` (`star/job/run_star_support.f90:1955-1959`).
    if job.set_tsurf_factor || (job.set_initial_tsurf_factor && !restart) {
        line1("set_Tsurf_factor", job.set_to_this_tsurf_factor);
        model.apply_star_job_controls_diff("star_job:set_tsurf_factor", |c| {
            c.misc.tsurf_factor = job.set_to_this_tsurf_factor;
        });
    }
    // `star_set_age` (`star/job/run_star_support.f90:1961-1965`):
    // `s% time = age*secyer; s% star_age = age`
    // (`star/private/evolve.f90:2399-2400`).
    if job.set_initial_age && !restart {
        line1("set_initial_age", job.initial_age);
        model.time_sec = job.initial_age * SECYER;
        model.star_age = job.initial_age;
        model.star_age_old = job.initial_age;
    }
    // `set_initial_dt` sets `dt_next` only
    // (`star/job/run_star_support.f90:1967-1975`).
    if job.set_initial_dt && !restart {
        if job.years_for_initial_dt > 0.0 {
            line1("set_initial_dt (years)", job.years_for_initial_dt);
            model.dt_next = job.years_for_initial_dt * SECYER;
        } else if job.seconds_for_initial_dt > 0.0 {
            line1("set_initial_dt (seconds)", job.seconds_for_initial_dt);
            model.dt_next = job.seconds_for_initial_dt;
        }
    }
    // `limit_initial_dt` caps `dt_next` without increasing it
    // (`star/job/run_star_support.f90:1977-1986`).
    if job.limit_initial_dt && !restart {
        if job.years_for_initial_dt > 0.0 {
            line1("limit_initial_dt (years)", job.years_for_initial_dt);
            model.dt_next =
                // MESA 26.4.1 object __run_star_support_MOD_do_star_job_controls_after+0x34b0: `minsd` operand order (#1301).
                spyres_math::f_min_mesa(job.years_for_initial_dt * SECYER, model.dt_next);
        } else if job.seconds_for_initial_dt > 0.0 {
            line1("limit_initial_dt (seconds)", job.seconds_for_initial_dt);
            model.dt_next = model.dt_next.min(job.seconds_for_initial_dt);
        }
    }
    // "enforce max_timestep on first step"
    // (`star/job/run_star_support.f90:1988-2000`).
    let max_timestep = if model.controls.max_years_for_timestep > 0.0 {
        let cap = SECYER * model.controls.max_years_for_timestep;
        if model.controls.ts_stop.max_timestep > 0.0
            && model.controls.ts_stop.max_timestep < cap
        {
            model.controls.ts_stop.max_timestep
        } else {
            cap
        }
    } else {
        model.controls.ts_stop.max_timestep
    };
    if max_timestep > 0.0 && max_timestep < model.dt_next {
        line1("max_timestep (seconds)", max_timestep);
        model.dt_next = max_timestep;
    }
    // `star/job/run_star_support.f90:2002-2006`.
    if job.set_initial_model_number && !restart {
        println!(
            "{}",
            crate::solver::progress::fmt2(
                "set_initial_model_number",
                job.initial_model_number as i64,
                &[],
            )
        );
        model.model_number = job.initial_model_number;
        model.init_model_number = model.model_number as isize;
    } else if !restart {
        model.init_model_number = model.model_number as isize;
    }
    // `star/job/run_star_support.f90:2008-2011`.
    if job.set_initial_number_retries && !restart {
        println!(
            "{}",
            crate::solver::progress::fmt2(
                "set_initial_number_retries",
                job.initial_number_retries as i64,
                &[],
            )
        );
        model.num_retries = job.initial_number_retries;
    }
    apply_steps_to_take_before_terminate(model);
    // `star/job/run_star_support.f90:2021-2025`.
    if job.steps_before_start_timing > 0 {
        let first_mn = i64::try_from(model.model_number)
            .unwrap_or(i64::MAX)
            + job.steps_before_start_timing;
        model.apply_star_job_job_diff(
            "star_job:steps_before_start_timing",
            |j| j.first_model_for_timing = first_mn,
        );
        println!(
            "{}",
            crate::solver::progress::fmt2(
                "steps_before_start_timing",
                job.steps_before_start_timing,
                &[],
            )
        );
    }
    // The `rates_def` weaklib blend settings
    // (`star/job/run_star_support.f90:2027-2049`).
    set_job_weaklib_blend(job)?;

    // 3. The flag changes, in upstream's order
    // (`star/job/run_star_support.f90:2056-2136`): `v_flag`, `u_flag` and
    // `RTI_flag`, then `RSP2_flag` and `RSP_flag`, then `w_div_wc_flag`,
    // `D_omega_flag`, `am_nu_rot_flag` and `rotation_flag`.
    model.layout = VarLayout::from_controls(model.species, &model.controls);
    crate::init::job_flags::do_star_job_v_u_rti_flags(model, restart)?;

    crate::init::job_flags::do_star_job_rsp_flags(model, restart)?;

    crate::init::job_flags::do_star_job_rotation_flags(model, restart);
    crate::hydro::rotation::require_rotation_hooks(model)?;

    model.layout = VarLayout::from_controls(model.species, &model.controls);

    if model.controls.v_flag && model.v.len() != model.nz {
        model.v.resize(model.nz, 0.0);
        model.v_start.resize(model.nz, 0.0);
    }
    if model.controls.u_flag && model.u.len() != model.nz {
        model.u.resize(model.nz, 0.0);
        model.u_start.resize(model.nz, 0.0);
    }
    if model.controls.rti_flag {
        if model.aux.alpha_rti.len() != model.nz {
            model.aux.alpha_rti.resize(model.nz, 0.0);
        }
        // `xh(i_alpha_RTI,:)` holds the values `alpha_rti` was set from
        // (`star/private/set_flags.f90:259` zeroes both when RTI is turned on).
        if model.aux.alpha_rti_xh.len() != model.nz {
            model.aux.alpha_rti_xh.clone_from(&model.aux.alpha_rti);
        }
        if model.aux.alpha_rti_start.len() != model.nz {
            model.aux.alpha_rti_start.resize(model.nz, 0.0);
        }
        if model.aux.alpha_rti_old.len() != model.nz {
            model.aux.alpha_rti_old.resize(model.nz, 0.0);
        }
        if model.aux.alpha_rti_xh_old.len() != model.nz {
            model
                .aux
                .alpha_rti_xh_old
                .clone_from(&model.aux.alpha_rti_old);
        }
    }
    model.layout = VarLayout::from_controls(model.species, &model.controls);

    // Uniform rotation (`star_set_uniform_omega`), after the flag changes and
    // before the composition changes and relaxes, in upstream's order
    // (`star/job/run_star_support.f90:2138-2187`).
    // Each block writes `s% job% new_omega`, which `relax_omega` and the
    // extras read later.
    if model.controls.rotation_flag && job.set_omega {
        let w = model.job.new_omega;
        println!("{}", crate::solver::progress::fmt1("new_omega", &[w]));
        apply_uniform_rotation(model, w);
    }
    if model.controls.rotation_flag && job.set_initial_omega && !restart {
        let w = model.job.new_omega;
        println!("{}", crate::solver::progress::fmt1("new_omega", &[w]));
        apply_uniform_rotation(model, w);
    }
    if model.controls.rotation_flag && job.set_surface_rotation_v {
        let w_new = job.new_surface_rotation_v * 1.0e5 / model.r[0];
        model.apply_star_job_job_diff("star_job:new_omega", |j| {
            j.new_omega = w_new;
        });
        let w = model.job.new_omega;
        println!(
            "{}",
            crate::solver::progress::fmt1(
                "new_surface_rotation_v",
                &[job.new_surface_rotation_v, w]
            )
        );
        apply_uniform_rotation(model, w);
    }
    if model.controls.rotation_flag
        && job.set_initial_surface_rotation_v
        && !restart
    {
        let w_new = job.new_surface_rotation_v * 1.0e5 / model.r[0];
        model.apply_star_job_job_diff("star_job:new_omega", |j| {
            j.new_omega = w_new;
        });
        let w = model.job.new_omega;
        println!(
            "{}",
            crate::solver::progress::fmt2(
                "new_surface_rotation_v",
                model_number_i64(model),
                &[job.new_surface_rotation_v, w],
            )
        );
        apply_uniform_rotation(model, w);
    }
    // `new_omega = new_omega_div_omega_crit*star_surface_omega_crit(id,
    // ierr)`, in two separate blocks (`set_omega_div_omega_crit` and
    // `set_initial_omega_div_omega_crit .and. .not. restart`,
    // `star/job/run_star_support.f90:2166-2184`). When both are set the second
    // block recomputes the surface-averaged critical rate on the rotating
    // model, so they are not merged.
    let set_div_crit = [
        job.set_omega_div_omega_crit,
        job.set_initial_omega_div_omega_crit && !restart,
    ];
    for apply in set_div_crit {
        if model.controls.rotation_flag && apply {
            let omega_crit = crate::io::report::star_surface_omega_crit(model);
            let w_new = job.new_omega_div_omega_crit * omega_crit;
            model.apply_star_job_job_diff("star_job:new_omega", |j| {
                j.new_omega = w_new;
            });
            let w = model.job.new_omega;
            println!(
                "{}",
                crate::solver::progress::fmt2(
                    "new_omega_div_omega_crit",
                    model_number_i64(model),
                    &[job.new_omega_div_omega_crit, w],
                )
            );
            apply_uniform_rotation(model, w);
        }
    }

    // `star/job/run_star_support.f90:2188-2193`.
    if job.set_to_xa_for_accretion
        || (job.set_initial_to_xa_for_accretion && !restart)
    {
        println!(" set_to_xa_for_accretion");
        crate::state::star_lib::change_to_xa_for_accretion(
            model,
            job.set_nzlo,
            job.set_nzhi,
        )?;
    }

    // `star/job/run_star_support.f90:2195-2196`.
    if model.job.first_model_for_timing > 0 {
        println!(
            "{}",
            crate::solver::progress::fmt2(
                "first_model_for_timing",
                model.job.first_model_for_timing,
                &[],
            )
        );
    }

    // 4. Composition and mass, in upstream's order
    // (`star/job/run_star_support.f90:2198-2487`), with `restart = false`.
    let relax_ready = std::cell::Cell::new(did_create_pre_ms);
    let ready_for_relax =
        |m: &mut StarModel, ex: &mut dyn StarExtras| -> Result<(), StarError> {
            if !relax_ready.get() {
                prepare_new_model_for_relax(m, ex)?;
                relax_ready.set(true);
            }
            Ok(())
        };
    if job.set_uniform_initial_composition && !restart {
        write_uniform_initial_composition_lines(job);
        set_uniform_initial_composition(model, job)?;
    }
    if job.relax_initial_composition && !restart {
        ready_for_relax(model, extras)?;
        do_relax_initial_composition(model, job, &bundle.case_dir, extras)?;
    }
    // `star/job/run_star_support.f90:2240-2243`.
    if job.relax_initial_to_xaccrete && !restart {
        ready_for_relax(model, extras)?;
        crate::state::star_lib_ext::star_relax_to_xaccrete(
            model,
            isize::try_from(job.num_steps_to_relax_composition)
                .unwrap_or(isize::MAX),
            extras,
        )?;
    }
    // `star_uniform_xa_from_file` reads `file_for_uniform_xa` relative to
    // the run directory (`star/job/run_star_support.f90:2246-2249`).
    if job.set_uniform_xa_from_file {
        uniform_xa_from_file(model, job, &bundle.case_dir)?;
    }
    if job.relax_initial_angular_momentum && !restart {
        ready_for_relax(model, extras)?;
        do_relax_initial_angular_momentum(
            model,
            job,
            &bundle.case_dir,
            extras,
        )?;
    }
    if job.relax_initial_entropy && !restart {
        ready_for_relax(model, extras)?;
        do_relax_initial_entropy(model, job, &bundle.case_dir, extras)?;
    }
    do_job_mixing(model, job, restart, &bundle.case_dir)?;
    // Change Z before Y, since changing Z can change Y
    // (`star/job/run_star_support.f90:2288-2308`). The `change_*` and
    // `change_initial_*` blocks are separate upstream, so with both set the
    // change is applied twice.
    for apply in [job.change_z, job.change_initial_z && !restart] {
        if apply {
            let nz = model.nz;
            set_z(model, job.new_z, 0, nz - 1)?;
        }
    }
    for apply in [job.change_y, job.change_initial_y && !restart] {
        if apply {
            let nz = model.nz;
            set_y(model, job.new_y, 0, nz - 1)?;
        }
    }
    do_job_abundance_edits(model, job, restart)?;
    // `star/job/run_star_support.f90:2355-2380`.
    if job.set_irradiation || (job.set_initial_irradiation && !restart) {
        // `write(*,2) 'set_irradiation'`: the label alone.
        println!(
            "{}",
            spyres_kap::op_mono::fortran_write::a55("set_irradiation")
        );
        model.apply_star_job_controls_diff(
            "star_job:set_initial_irradiation",
            |c| {
                c.irradiation_flux = job.set_to_this_irrad_flux;
                c.column_depth_for_irradiation =
                    job.column_depth_for_irradiation;
            },
        );
    }
    if job.do_special_test {
        // `star_special_test` is empty (`star/public/star_lib.f90:1650-1657`).
        write_list(&[spyres_utils::fortran_format::FortranValue::Str(
            "do_special_test",
        )])?;
    }
    if job.set_v_center || (job.set_initial_v_center && !restart) {
        line1("set_v_center", job.new_v_center);
        model.v_center = job.new_v_center;
    }
    if job.set_l_center || (job.set_initial_l_center && !restart) {
        line1("set_L_center", job.new_l_center);
        model.l_center = job.new_l_center * spyres_const::L_SUN;
    }
    // `star_relax_Z` / `star_relax_Y` (`star/job/run_star_support.f90:2386-2420`).
    for (wanted, label) in [
        (job.relax_initial_z && !restart, "relax_initial_Z"),
        (job.relax_z, "relax_Z"),
    ] {
        if !wanted {
            continue;
        }
        println!("{}", crate::solver::progress::fmt1(label, &[job.new_z]));
        ready_for_relax(model, extras)?;
        let c = &model.controls;
        let (dlnz, minq, maxq) =
            (c.relax_dlnz, job.relax_z_minq, job.relax_z_maxq);
        do_relax_z(model, job.new_z, dlnz, minq, maxq, extras)?;
        let z = crate::state::star_lib::get_current_z(model)?;
        println!("{}", crate::solver::progress::fmt1("new z", &[z]));
    }
    for (wanted, label) in [
        (job.relax_initial_y && !restart, "relax_initial_Y"),
        (job.relax_y, "relax_Y"),
    ] {
        if !wanted {
            continue;
        }
        println!("{}", crate::solver::progress::fmt1(label, &[job.new_y]));
        ready_for_relax(model, extras)?;
        let c = &model.controls;
        let (dy, minq, maxq) = (c.relax_dy, job.relax_y_minq, job.relax_y_maxq);
        do_relax_y(model, job.new_y, dy, minq, maxq, extras)?;
        let y = crate::state::star_lib::get_current_y(model)?;
        println!("{}", crate::solver::progress::fmt1("new y", &[y]));
    }
    if job.relax_mass {
        println!(
            "{}",
            crate::solver::progress::fmt1("relax_mass", &[job.new_mass])
        );
        ready_for_relax(model, extras)?;
        do_relax_mass(model, job.new_mass, job.lg_max_abs_mdot, extras)?;
    }
    if job.relax_mass_to_remove_h_env {
        println!(
            "{}",
            crate::solver::progress::fmt1(
                "relax_mass_to_remove_H_env_mass",
                &[]
            )
        );
        ready_for_relax(model, extras)?;
        do_relax_mass_to_remove_h_env(model, job, extras)?;
    }
    do_job_factor_relaxes(model, job, restart, extras, &ready_for_relax)?;
    if job.relax_initial_mass && !restart {
        println!(
            "{}",
            crate::solver::progress::fmt1(
                "relax_initial_mass to new_mass",
                &[job.new_mass]
            )
        );
        ready_for_relax(model, extras)?;
        do_relax_mass(model, job.new_mass, job.lg_max_abs_mdot, extras)?;
    }
    if job.relax_initial_mass_to_remove_h_env && !restart {
        println!(
            "{}",
            crate::solver::progress::fmt1(
                "relax_initial_mass_to_remove_H_env",
                &[]
            )
        );
        ready_for_relax(model, extras)?;
        do_relax_mass_to_remove_h_env(model, job, extras)?;
    }
    if job.relax_mass_scale || (job.relax_initial_mass_scale && !restart) {
        println!(
            "{}",
            crate::solver::progress::fmt1("relax_mass_scale", &[job.new_mass])
        );
        ready_for_relax(model, extras)?;
        do_relax_mass_scale(
            model,
            job.new_mass,
            job.dlgm_per_step,
            job.change_mass_years_for_dt,
            extras,
        )?;
    }

    // 5. Inner boundary, `tau_factor` and irradiation relaxes, in upstream's
    // order (`star/job/run_star_support.f90:2489-2567`).
    if job.relax_core || (job.relax_initial_core && !restart) {
        println!(
            "{}",
            crate::solver::progress::fmt1("relax_core", &[job.new_core_mass])
        );
        ready_for_relax(model, extras)?;
        do_relax_core(
            model,
            job.new_core_mass,
            job.dlg_core_mass_per_step,
            job.relax_core_years_for_dt,
            job.core_avg_rho,
            job.core_avg_eps,
            extras,
        )?;
    }
    // `call do_remove_center(id, s, restart, ierr)`
    // (`star/job/run_star_support.f90:2499`), after `relax_core` and before
    // `relax_M_center` (`:2502`).
    if do_remove_center(model, job, restart, extras)? {
        relax_ready.set(false);
    }
    if job.relax_m_center || (job.relax_initial_m_center && !restart) {
        println!(
            "{}",
            crate::solver::progress::fmt1("relax_M_center", &[job.new_mass])
        );
        ready_for_relax(model, extras)?;
        do_relax_m_center(
            model,
            job.new_mass,
            job.dlgm_per_step,
            job.relax_m_center_dt,
            extras,
        )?;
    }
    // `relax_R_center`, `relax_v_center`, `relax_L_center`
    // (`star/job/run_star_support.f90:2510-2532`).
    if job.relax_r_center || (job.relax_initial_r_center && !restart) {
        line1("relax_R_center", job.new_r_center);
        ready_for_relax(model, extras)?;
        crate::init::relax_extra::do_relax_r_center(
            model,
            job.new_r_center,
            job.dlgr_per_step,
            job.relax_r_center_dt,
            extras,
        )?;
    }
    if job.relax_v_center || (job.relax_initial_v_center && !restart) {
        line1("relax_v_center", job.new_v_center);
        ready_for_relax(model, extras)?;
        crate::init::relax_extra::do_relax_v_center(
            model,
            job.new_v_center,
            job.dv_per_step,
            job.relax_v_center_dt,
            extras,
        )?;
    }
    if job.relax_l_center || (job.relax_initial_l_center && !restart) {
        line1("relax_L_center", job.new_l_center);
        ready_for_relax(model, extras)?;
        crate::init::relax_extra::do_relax_l_center(
            model,
            job.new_l_center,
            job.dlgl_per_step,
            job.relax_l_center_dt,
            extras,
        )?;
    }
    // `star/job/run_star_support.f90:2534-2540`.
    if job.relax_tsurf_factor || (job.relax_initial_tsurf_factor && !restart) {
        line1("relax_Tsurf_factor", job.relax_to_this_tsurf_factor);
        ready_for_relax(model, extras)?;
        crate::init::relax_extra::do_relax_tsurf_factor(
            model,
            job.relax_to_this_tsurf_factor,
            job.dlogtsurf_factor,
            extras,
        )?;
    }
    if job.relax_tau_factor || (job.relax_initial_tau_factor && !restart) {
        line1("relax_tau_factor", job.relax_to_this_tau_factor);
        ready_for_relax(model, extras)?;
        do_relax_tau_factor(
            model,
            job.relax_to_this_tau_factor,
            job.dlogtau_factor,
            extras,
        )?;
    }
    // `star/job/run_star_support.f90:2550-2556`; `do_relax_opacity_factor`
    // sets `s% force_opacity_factor` on success (`star/private/relax.f90:1548`).
    if job.relax_opacity_factor
        || (job.relax_initial_opacity_factor && !restart)
    {
        line1("relax_opacity_factor", job.relax_to_this_opacity_factor);
        ready_for_relax(model, extras)?;
        crate::init::relax_extra::do_relax_opacity_factor(
            model,
            job.relax_to_this_opacity_factor,
            job.d_opacity_factor,
            extras,
        )?;
    }
    if job.relax_irradiation || (job.relax_initial_irradiation && !restart) {
        // `star/job/run_star_support.f90:2560-2561`.
        println!(
            "{}",
            crate::solver::progress::fmt2(
                "relax_irradiation -- min steps",
                job.relax_irradiation_min_steps,
                &[],
            )
        );
        println!(
            "{}",
            crate::solver::progress::fmt1(
                "relax_irradiation -- max yrs dt",
                &[job.relax_irradiation_max_yrs_dt],
            )
        );
        ready_for_relax(model, extras)?;
        do_relax_irradiation(
            model,
            job.relax_irradiation_min_steps,
            job.new_irradiation_flux,
            job.column_depth_for_irradiation,
            job.relax_irradiation_max_yrs_dt,
            extras,
        )?;
    }
    // `star/job/run_star_support.f90:2569-2585`.
    if job.relax_mass_change || (job.relax_initial_mass_change && !restart) {
        use spyres_kap::op_mono::fortran_write::a55;
        // `write(*,2)`: `(a55,i12,...)`.
        println!(
            "{}{:>12}",
            a55("relax_mass_change -- min steps"),
            job.relax_mass_change_min_steps
        );
        line1(
            "relax_mass_change -- max yrs dt",
            job.relax_mass_change_max_yrs_dt,
        );
        line1(
            "relax_mass_change -- initial_mass_change",
            job.relax_mass_change_init_mdot,
        );
        line1(
            "relax_mass_change -- final_mass_change",
            job.relax_mass_change_final_mdot,
        );
        ready_for_relax(model, extras)?;
        let min_steps = i32::try_from(job.relax_mass_change_min_steps)
            .map_err(|_| {
                StarError::InvalidInput(String::from(
                    "relax_mass_change_min_steps is not a default integer",
                ))
            })?;
        crate::init::relax_extra::do_relax_mass_change(
            model,
            min_steps,
            job.relax_mass_change_init_mdot,
            job.relax_mass_change_final_mdot,
            job.relax_mass_change_max_yrs_dt,
            extras,
        )?;
    }
    // `call do_remove_initial_surface(id, s, restart, ierr)` then
    // `call do_remove_surface(id, s, ierr)` (`star/job/run_star_support.f90:2587-2591`).
    let surface_removed = do_remove_initial_surface(
        model,
        job,
        restart,
        &bundle.case_dir,
        extras,
    )?;
    if do_remove_surface(model, job, &bundle.case_dir, extras)?
        || surface_removed
    {
        relax_ready.set(false);
    }

    // Rotation relaxes, after `do_remove_surface`
    // (`star/job/run_star_support.f90:2593-2652`).
    {
        let rot = model.controls.rotation_flag;
        let (n, dt_yrs) =
            (job.num_steps_to_relax_rotation, job.relax_omega_max_yrs_dt);
        let relaxes = [
            (job.relax_omega, RelaxOmegaKind::NewOmega),
            (
                job.relax_initial_omega && !restart,
                RelaxOmegaKind::NewOmega,
            ),
            (
                job.relax_omega_div_omega_crit,
                RelaxOmegaKind::NewOmegaDivOmegaCrit,
            ),
            (
                job.relax_initial_omega_div_omega_crit && !restart,
                RelaxOmegaKind::NewOmegaDivOmegaCrit,
            ),
            (
                job.relax_surface_rotation_v,
                RelaxOmegaKind::NewSurfaceRotationV,
            ),
            (
                job.relax_initial_surface_rotation_v && !restart,
                RelaxOmegaKind::NewSurfaceRotationV,
            ),
        ];
        let (fmt1, fmt2) =
            (crate::solver::progress::fmt1, crate::solver::progress::fmt2);
        let v_surf = job.new_surface_rotation_v;
        for (i, (wanted, kind)) in relaxes.into_iter().enumerate() {
            if !(rot && wanted) {
                continue;
            }
            // `s% job% new_omega` as the earlier blocks left it.
            let target = match kind {
                RelaxOmegaKind::NewOmega => model.job.new_omega,
                RelaxOmegaKind::NewOmegaDivOmegaCrit => {
                    job.new_omega_div_omega_crit
                }
                RelaxOmegaKind::NewSurfaceRotationV => v_surf,
            };
            match i {
                0 => println!("{}", fmt1("new_omega", &[model.job.new_omega])),
                5 => {
                    println!("{}", fmt1("new_omega", &[model.job.new_omega]));
                    println!(" call star_relax_uniform_omega");
                }
                _ => {}
            }
            ready_for_relax(model, extras)?;
            do_relax_uniform_omega(model, kind, target, n, dt_yrs, extras)?;
            let mn = model_number_i64(model);
            match i {
                1 => println!("{}", fmt1("new_omega", &[model.job.new_omega])),
                2 | 3 => println!(
                    "{}",
                    fmt2(
                        "new_omega_div_omega_crit",
                        mn,
                        &[job.new_omega_div_omega_crit],
                    )
                ),
                4 => {
                    // `s% job% new_omega = new_surface_rotation_v*1d5/s% r(1)`
                    // after `relax_surface_rotation_v` only (`:2633`).
                    let w_new = v_surf * 1.0e5 / model.r[0];
                    model.apply_star_job_job_diff("star_job:new_omega", |j| {
                        j.new_omega = w_new;
                    });
                    println!(
                        "{}",
                        fmt1(
                            "new_surface_rotation_v",
                            &[v_surf, model.job.new_omega],
                        )
                    );
                }
                5 => println!(
                    "{}",
                    fmt2("new_surface_rotation_v", mn, &[v_surf])
                ),
                _ => {}
            }
        }
    }

    // `set_max_dt_to_frac_lifetime` (`star/job/run_star_support.f90:
    // 2660-2670`): Iben & Laughlin (1989) as quoted in H&K (eqn 2.3).
    if job.set_max_dt_to_frac_lifetime {
        // `s% star_mass`, as `do_report` leaves it (`report.f90:231`).
        let log_m = spyres_math::log10(model.mstar / spyres_const::M_SUN);
        let log_lifetime =
            9.921 - (3.6648 + (1.9697 - 0.9369 * log_m) * log_m) * log_m;
        let max_dt = job.max_frac_of_lifetime_per_step
            * SECYER
            * spyres_math::exp10(log_lifetime);
        if max_dt < model.controls.ts_stop.max_timestep {
            model.apply_star_job_controls_diff(
                "star_job:set_max_dt_to_frac_lifetime",
                |c| c.ts_stop.max_timestep = max_dt,
            );
            write_list(&[
                spyres_utils::fortran_format::FortranValue::Str(
                    "set_max_dt_to_frac_lifetime: lg(maxdt/secyer)",
                ),
                spyres_utils::fortran_format::FortranValue::Real(
                    spyres_math::log10(
                        model.controls.ts_stop.max_timestep / SECYER,
                    ),
                ),
            ])?;
        }
    }

    write_start_info(model, job, restart)?;
    crate::inlist::runner::check_if_want_to_stop_warnings(
        model,
        Some(&bundle.case_dir),
    );
    Ok(())
}

/// The weaklib blocks of `do_star_job_controls_after`
/// (`star/job/run_star_support.f90:2027-2049`): each `&star_job` value that
/// differs from the process-wide `rates_def` setting (by more than `1d-6`
/// for the temperatures) is written and assigned.
///
/// # Errors
/// A `weaklib_blend_hi_Z` other than the current setting: upstream writes
/// the integer through `1pd26.16` (`:2038`), which stops a gfortran run
/// (#1710).
fn set_job_weaklib_blend(job: &StarJobControls) -> Result<(), StarError> {
    let mut b = spyres_rates::weaklib_blend();
    if (job.t9_weaklib_full_off - b.t9_weaklib_full_off).abs() > 1.0e-6 {
        line1("set T9_weaklib_full_off", job.t9_weaklib_full_off);
        b.t9_weaklib_full_off = job.t9_weaklib_full_off;
    }
    if (job.t9_weaklib_full_on - b.t9_weaklib_full_on).abs() > 1.0e-6 {
        line1("set T9_weaklib_full_on", job.t9_weaklib_full_on);
        b.t9_weaklib_full_on = job.t9_weaklib_full_on;
    }
    if job.weaklib_blend_hi_z != b.weaklib_blend_hi_z as i64 {
        // `write(*,1)` of an integer through `1pd26.16` stops the run with
        // "Expected REAL for item 2 in formatted transfer, got INTEGER"
        // (`star/job/run_star_support.f90:2038`, #1710).
        return Err(StarError::InvalidInput(format!(
            "weaklib_blend_hi_Z = {}: MESA 26.4.1 writes it through format 1 \
             (a55,99(1pd26.16)), a gfortran runtime error \
             (star/job/run_star_support.f90:2038, #1710)",
            job.weaklib_blend_hi_z
        )));
    }
    if (job.t9_weaklib_full_off_hi_z - b.t9_weaklib_full_off_hi_z).abs()
        > 1.0e-6
    {
        line1("set T9_weaklib_full_off_hi_Z", job.t9_weaklib_full_off_hi_z);
        b.t9_weaklib_full_off_hi_z = job.t9_weaklib_full_off_hi_z;
    }
    if (job.t9_weaklib_full_on_hi_z - b.t9_weaklib_full_on_hi_z).abs() > 1.0e-6
    {
        line1("set T9_weaklib_full_on_hi_Z", job.t9_weaklib_full_on_hi_z);
        b.t9_weaklib_full_on_hi_z = job.t9_weaklib_full_on_hi_z;
    }
    spyres_rates::set_weaklib_blend(&b);
    Ok(())
}

/// `write(*,1) label, x`, format `(a55,99(1pd26.16))` (`include/formats:1`).
fn line1(label: &str, x: f64) {
    use spyres_kap::op_mono::fortran_write::{a55, d26_16};
    println!("{}{}", a55(label), d26_16(x));
}

/// `relax_dxdt_nuc_factor`, `relax_eps_nuc_factor`, `relax_opacity_max` and
/// `relax_max_surf_dq` with their `initial` forms, after
/// `relax_mass_to_remove_H_env` (`star/job/run_star_support.f90:2435-2465`).
fn do_job_factor_relaxes(
    model: &mut StarModel,
    job: &StarJobControls,
    restart: bool,
    extras: &mut dyn StarExtras,
    ready_for_relax: &dyn Fn(
        &mut StarModel,
        &mut dyn StarExtras,
    ) -> Result<(), StarError>,
) -> Result<(), StarError> {
    use crate::init::relax_extra::{
        do_relax_dxdt_nuc_factor, do_relax_eps_nuc_factor,
        do_relax_max_surf_dq, do_relax_opacity_max,
    };
    type Relax = fn(
        &mut StarModel,
        f64,
        f64,
        &mut dyn StarExtras,
    ) -> Result<(), StarError>;
    let steps: [(bool, &str, f64, f64, Relax); 4] = [
        (
            job.relax_dxdt_nuc_factor
                || (job.relax_initial_dxdt_nuc_factor && !restart),
            "relax_dxdt_nuc_factor",
            job.new_dxdt_nuc_factor,
            job.dxdt_nuc_factor_multiplier,
            do_relax_dxdt_nuc_factor,
        ),
        (
            job.relax_eps_nuc_factor
                || (job.relax_initial_eps_nuc_factor && !restart),
            "relax_eps_nuc_factor",
            job.new_eps_nuc_factor,
            job.eps_nuc_factor_multiplier,
            do_relax_eps_nuc_factor,
        ),
        (
            job.relax_opacity_max
                || (job.relax_initial_opacity_max && !restart),
            "relax_opacity_max",
            job.new_opacity_max,
            job.opacity_max_multiplier,
            do_relax_opacity_max,
        ),
        (
            job.relax_max_surf_dq
                || (job.relax_initial_max_surf_dq && !restart),
            "relax_max_surf_dq",
            job.new_max_surf_dq,
            job.max_surf_dq_multiplier,
            do_relax_max_surf_dq,
        ),
    ];
    for (on, label, new_value, multiplier, relax) in steps {
        if on {
            line1(label, new_value);
            ready_for_relax(model, extras)?;
            relax(model, new_value, multiplier, extras)?;
        }
    }
    Ok(())
}

/// `star_uniform_xa_from_file(id, s% job% file_for_uniform_xa, ierr)`
/// (`star/job/run_star_support.f90:2246-2249, 2284-2287`): the file is
/// opened as `trim(filename)` in the run directory
/// (`star/private/adjust_xyz.f90:735`).
fn uniform_xa_from_file(
    model: &mut StarModel,
    job: &StarJobControls,
    case_dir: &std::path::Path,
) -> Result<(), StarError> {
    let path = case_dir.join(job.file_for_uniform_xa.trim_end());
    crate::init::adjust_xyz_extra::set_uniform_xa_from_file(model, &path)
}

/// `mix_section`, `mix_initial_envelope_down_to_T`, `mix_envelope_down_to_T`
/// and `set_uniform_initial_xa_from_file`, after `relax_initial_entropy`
/// and before `change_Z` (`star/job/run_star_support.f90:2261-2287`).
/// `mix_initial_envelope_down_to_T` is tested twice upstream, the second
/// time without `.not. restart` (`:2269, 2279`), so a fresh run mixes twice.
fn do_job_mixing(
    model: &mut StarModel,
    job: &StarJobControls,
    restart: bool,
    case_dir: &std::path::Path,
) -> Result<(), StarError> {
    use crate::state::star_lib_ext::{
        uniform_mix_envelope_down_to_t, uniform_mix_section,
    };
    if job.mix_section || (job.mix_initial_section && !restart) {
        println!(" mix_section");
        // `nzlo = max(1, nzlo_in)`, `nzhi = min(s% nz, nzhi_in)`
        // (`star/private/adjust_xyz.f90:1389-1390`): a section ending below
        // cell 1 is empty.
        let lo = usize::try_from(job.mix_section_nzlo.max(1)).unwrap_or(1);
        let hi = usize::try_from(job.mix_section_nzhi.max(0)).unwrap_or(0);
        uniform_mix_section(model, lo, hi)?;
    }
    if job.mix_initial_envelope_down_to_t > 0.0 && !restart {
        uniform_mix_envelope_down_to_t(
            model,
            job.mix_initial_envelope_down_to_t,
        )?;
    }
    if job.mix_envelope_down_to_t > 0.0 {
        uniform_mix_envelope_down_to_t(model, job.mix_envelope_down_to_t)?;
    }
    if job.mix_initial_envelope_down_to_t > 0.0 {
        uniform_mix_envelope_down_to_t(
            model,
            job.mix_initial_envelope_down_to_t,
        )?;
    }
    if job.set_uniform_initial_xa_from_file && !restart {
        uniform_xa_from_file(model, job, case_dir)?;
    }
    Ok(())
}

/// The "print out info about selected non-standard parameter settings"
/// block that ends `do_star_job_controls_after`
/// (`star/job/run_star_support.f90:2672-2788`), up to
/// `check_if_want_to_stop_warnings`, which the caller runs next.
///
/// # Errors
/// A failed net lookup, or a reaction or species the tables do not name.
fn write_start_info(
    model: &StarModel,
    job: &StarJobControls,
    restart: bool,
) -> Result<(), StarError> {
    use spyres_kap::op_mono::fortran_write::a55;
    use spyres_utils::fortran_format::FortranValue::{Logical, Str};
    let c = &model.controls;
    write_list(&[Str(&format!("net name {}", model.job.net_name.trim_end()))])?;
    for (flag, name) in [
        (c.do_element_diffusion, "do_element_diffusion"),
        (c.rsp_flag, "RSP_flag"),
        (c.v_flag, "v_flag"),
        (c.u_flag, "u_flag"),
        (c.rotation_flag, "rotation_flag"),
        (c.w_div_wc_flag, "w_div_wc_flag"),
        (c.j_rot_flag, "j_rot_flag"),
    ] {
        if flag {
            write_list(&[Str(name), Logical(flag)])?;
        }
    }
    if c.mix_factor != 1.0 {
        line1("mix_factor", c.mix_factor);
    }
    if (model.tau_base - 2.0 / 3.0).abs() > 1e-4 {
        line1("tau_base", model.tau_base);
    }
    if (c.tau_factor - 1.0).abs() > 1e-4 {
        line1("tau_factor", c.tau_factor);
    }
    if c.eps_grav_factor != 1.0 {
        line1("eps_grav_factor", c.eps_grav_factor);
    }
    if c.mix_wind.eps_mdot_factor != 1.0 {
        line1("eps_mdot_factor", c.mix_wind.eps_mdot_factor);
    }
    if c.dxdt_nuc_factor != 1.0 {
        line1("dxdt_nuc_factor", c.dxdt_nuc_factor);
    }
    // `write(*,1)` with only the label: the record ends at the first
    // `1pd26.16` with no item left.
    if !(c.atm_option == AtmOption::TTau
        && c.atm_t_tau_relation == AtmTTauRelation::Eddington
        && c.atm_t_tau_opacity == AtmTTauOpacity::Fixed)
    {
        println!("{}", a55(&format!("atm_option: {}", c.atm_option.as_str())));
    }
    if model.m_center != 0.0 {
        line1("xmstar/mstar", model.xmstar / model.mstar);
        line1("xmstar (g)", model.xmstar);
        line1("M_center (g)", model.m_center);
        line1("xmstar/Msun", model.xmstar / spyres_const::M_SUN);
        line1("M_center/Msun", model.m_center / spyres_const::M_SUN);
    }
    if (c.v_flag || c.u_flag) && model.v_center != 0.0 {
        line1("v_center (cm/s)", model.v_center);
    }
    if model.r_center != 0.0 {
        line1("R_center (cm)", model.r_center);
        line1("R_center/Rsun", model.r_center / spyres_const::RSUN);
        let r = model.r_center;
        line1(
            "core density",
            model.m_center / (4.0 * spyres_const::PI / 3.0 * r * r * r),
        );
    }
    if model.l_center != 0.0 {
        line1("L_center/Lsun", model.l_center / spyres_const::LSUN);
    }
    if c.opacity_max > 0.0 {
        line1("opacity_max", c.opacity_max);
    }
    if c.opacity_min > 0.0 {
        line1("opacity_min", c.opacity_min);
    }
    if job.show_net_reactions_info || job.list_net_reactions {
        let g = resolve_model_net(model)?;
        if job.show_net_reactions_info {
            println!(" net reactions ");
            show_net_reactions_and_info(&g)?;
        }
        if job.list_net_reactions {
            println!(" net reactions ");
            // `show_net_reactions` (`net/public/net_lib.f90:193-208`).
            for r in &g.reactions {
                if r.id > 0 {
                    println!("{}", r.name.trim_end());
                }
            }
        }
    }
    let at_init_step = i64::try_from(model.model_number)
        .is_ok_and(|m| m == job.set_cumulative_energy_error_at_step);
    if job.set_cumulative_energy_error
        || (job.set_initial_cumulative_energy_error && !restart)
        || at_init_step
    {
        line1(
            "set_cumulative_energy_error",
            job.new_cumulative_energy_error,
        );
    }
    if job.show_net_species_info {
        println!(" species");
        let cat = spyres_chem::NuclideCatalog::builtin_ref();
        for (j, &cid) in model.chem_id.iter().enumerate() {
            let name = cat.get_by_id(cid).map(|n| n.name.as_str()).ok_or_else(
                || {
                    StarError::InvalidInput(format!(
                        "show_net_species_info: no chem_isos entry for chem_id {cid}"
                    ))
                },
            )?;
            // `(i6,3x,a)` of `character(len=iso_name_length)`, 8 wide
            // (`chem/public/chem_def.f90:63`).
            println!("{:>6}   {name:<8}", j + 1);
        }
        println!();
    }
    if job.show_eqns_and_vars_names {
        let (vars, equs) =
            crate::state::star_utils_ext::model_var_and_equ_names(model);
        // `character(len=name_len)`, 80 wide
        // (`star_data/public/star_data_def.inc:358`).
        for (i, (v, e)) in vars.iter().zip(&equs).enumerate() {
            let (v, e) = (format!("{v:<80}"), format!("{e:<80}"));
            write_list(&[
                spyres_utils::fortran_format::FortranValue::Int(
                    i64::try_from(i + 1).unwrap_or(i64::MAX),
                ),
                Str(&v),
                Str(&e),
            ])?;
        }
        println!();
    }
    let k = &model.kap_config;
    write_list(&[Str(&format!("kap_option {}", k.kap_option.prefix()))])?;
    write_list(&[Str(&format!("kap_CO_option {}", k.kap_co_option.prefix()))])?;
    write_list(&[Str(&format!(
        "kap_lowT_option {}",
        k.kap_low_t_option.prefix()
    ))])?;
    println!(
        "{}{:>12}",
        a55("OMP_NUM_THREADS"),
        spyres_utils::utils_extra::utils_omp_get_max_threads()
    );
    Ok(())
}

/// `show_net_reactions_and_info` (`net/public/net_lib.f90:211-258`) on
/// standard output.
///
/// # Errors
/// A reaction whose category has no `category_name`.
fn show_net_reactions_and_info(
    g: &spyres_net::NetGeneralInfo,
) -> Result<(), StarError> {
    use crate::io::terminal::write_line;
    use spyres_utils::fortran_format::FortranValue::{Int, Real, Str};
    let mut out = String::from("\n");
    out.push_str(&write_line(
        "(4x,a30,3a16,4x,a4,4x,a20)",
        &[
            Str("name"),
            Str("Qtotal"),
            Str("Qneu"),
            Str("category"),
            Str("info"),
            Str("source"),
        ],
    )?);
    for (x, r) in g.reactions.iter().enumerate() {
        if r.id == 0 {
            continue;
        }
        let i = i64::try_from(x + 1).unwrap_or(i64::MAX);
        let weak_id = g.weak_reaction_index.get(x).copied().unwrap_or(0);
        let weaklib_reaction = weak_id > 0
            && g.weaklib_ids.get(weak_id - 1).is_some_and(|&w| w > 0);
        let name = r.name.trim_end();
        // `if (reaction_Name(id) == info) info = ''`; `info` is
        // `character(len=maxlen_reaction_Info)`, 72 wide
        // (`rates/public/rates_def.f90:124`).
        let info = if r.info == name { "" } else { r.info.as_str() };
        let info = format!("{info:<72}");
        let cat = spyres_chem::category_name(usize::from(r.category))
            .ok_or_else(|| {
                StarError::InvalidInput(format!(
                    "show_net_reactions_and_info: reaction {name} has no \
                     category_name for category {}",
                    r.category
                ))
            })?;
        let (q, qneu) = (r.std_q, r.std_qneu);
        out.push_str(&if weaklib_reaction {
            write_line(
                "(i4,a30,16x,a7,9x,4x,a10,4x,a66)",
                &[Int(i), Str(name), Str("weaklib"), Str(cat), Str(&info)],
            )?
        } else if qneu != 0.0 {
            write_line(
                "(i4,a30,2f16.6,4x,a10,4x,a66)",
                &[Int(i), Str(name), Real(q), Real(qneu), Str(cat), Str(&info)],
            )?
        } else if q != 0.0 {
            write_line(
                "(i4,a30,f16.6,16x,4x,a10,4x,a66)",
                &[Int(i), Str(name), Real(q), Str(cat), Str(&info)],
            )?
        } else {
            write_line(
                "(i4,a30,16x,16x,4x,a10,4x,a66)",
                &[Int(i), Str(name), Str(cat), Str(&info)],
            )?
        });
    }
    out.push('\n');
    print!("{out}");
    Ok(())
}

/// `write(*, *)` of `items` (list-directed, `-fno-sign-zero`).
fn write_list(
    items: &[spyres_utils::fortran_format::FortranValue<'_>],
) -> Result<(), StarError> {
    let line = spyres_utils::fortran_write::write_list_directed(items, false)
        .map_err(StarError::InvalidInput)?;
    println!("{line}");
    Ok(())
}

/// `get_nuclide_index(chem_name)` (`chem/public/chem_def.f90:2073-2085`):
/// the chem id, or `None` for `nuclide_not_found`, after upstream's two
/// `failed to find` lines (`star/job/run_star_support.f90:2325-2328`).
fn job_chem_id(name: &str) -> Option<usize> {
    let id = spyres_chem::NuclideCatalog::builtin_ref()
        .get_nuclide_index(name.trim_end());
    if id.is_none() {
        println!(" failed to find {}", name.trim_end());
        println!(" check valid chem_isos% names in chem/public/chem_def.f");
    }
    id
}

/// A 1-based cell index that is >= 1 as `usize`.
fn cell_index(k: i64) -> usize {
    usize::try_from(k).unwrap_or(usize::MAX)
}

/// `zero_alpha_RTI`, `set_abundance` and `replace_element`, after
/// `change_Y` and before `set_irradiation`
/// (`star/job/run_star_support.f90:2310-2355`).
///
/// # Errors
/// An unknown `chem_name`, `chem_name1` or `chem_name2` is an error after
/// upstream's `failed to find` lines: upstream goes on with
/// `nuclide_not_found = -1` and reads `s% net_iso(-1)`, outside the array
/// (`star/private/adjust_xyz.f90:1366-1367, 1439`; #169).
fn do_job_abundance_edits(
    model: &mut StarModel,
    job: &StarJobControls,
    restart: bool,
) -> Result<(), StarError> {
    use crate::state::star_lib_ext::{
        replace_element_in_section, set_abundance_in_section,
        star_zero_alpha_rti,
    };
    use spyres_utils::fortran_format::FortranValue::{Int, Real, Str};
    let nz = i64::try_from(model.nz).unwrap_or(i64::MAX);
    let unknown = |name: &str, line: u32| {
        StarError::InvalidInput(format!(
            "chem name '{}' is not a nuclide; upstream then reads \
             s% net_iso(-1), outside the array \
             (star/job/run_star_support.f90:{line}, #169)",
            name.trim_end()
        ))
    };
    if job.zero_alpha_rti || (job.zero_initial_alpha_rti && !restart) {
        star_zero_alpha_rti(model)?;
    }
    if job.set_abundance || (job.set_initial_abundance && !restart) {
        let nzlo = if job.set_abundance_nzlo <= 0 {
            1
        } else {
            job.set_abundance_nzlo
        };
        let nzhi = if job.set_abundance_nzhi <= 0 {
            nz
        } else {
            job.set_abundance_nzhi
        };
        write_list(&[
            Str("set_abundance of "),
            Str(job.chem_name.trim_end()),
            Real(job.new_frac),
            Int(nzlo),
            Int(nzhi),
        ])?;
        let chem_id = job_chem_id(&job.chem_name)
            .ok_or_else(|| unknown(&job.chem_name, 2330))?;
        // `nzlo`, `nzhi` are >= 1 here.
        let (lo, hi) = (cell_index(nzlo), cell_index(nzhi));
        set_abundance_in_section(model, chem_id, job.new_frac, lo, hi)?;
    }
    if job.replace_element || (job.replace_initial_element && !restart) {
        write_list(&[
            Str("replace_element "),
            Str(job.chem_name1.trim_end()),
            Str(" by "),
            Str(job.chem_name2.trim_end()),
        ])?;
        let chem_id1 = job_chem_id(&job.chem_name1);
        let chem_id2 = job_chem_id(&job.chem_name2);
        let nzhi = if job.replace_element_nzhi <= 0 {
            nz
        } else {
            job.replace_element_nzhi
        };
        let nzlo = if job.replace_element_nzlo <= 0 {
            1
        } else {
            job.replace_element_nzlo
        };
        write_list(&[Str("in section"), Int(nzlo), Int(nzhi)])?;
        let chem_id1 =
            chem_id1.ok_or_else(|| unknown(&job.chem_name1, 2352))?;
        let chem_id2 =
            chem_id2.ok_or_else(|| unknown(&job.chem_name2, 2352))?;
        let (lo, hi) = (cell_index(nzlo), cell_index(nzhi));
        replace_element_in_section(model, chem_id1, chem_id2, lo, hi)?;
    }
    Ok(())
}

/// `do_remove_center` (`star/job/run_star_support.f90:3014-3244`): each
/// `remove_center_*` / `remove_initial_center_*` control in upstream order,
/// with its `write(*,1)` or `write(*,2)` line (`include/formats:1-2`). The
/// `initial` forms are skipped on a restart. `remove_fe_core` and
/// `remove_initial_fe_core` (`:3194-3204`) cut at `s% fe_core_k` as the last
/// `do_report` set it (`model.aux.step_hist.fe_core_k`). Returns whether any
/// branch ran.
///
/// # Errors
/// Propagates the removal routines' errors (`failed(...)` returns).
#[allow(clippy::too_many_lines)]
fn do_remove_center(
    model: &mut StarModel,
    job: &StarJobControls,
    restart: bool,
    extras: &mut dyn StarExtras,
) -> Result<bool, StarError> {
    use crate::init::remove_shells_extra as rs;
    use crate::mesh::remove_center as rc;
    use spyres_const::{M_SUN, R_SUN};
    use spyres_kap::op_mono::fortran_write::{a55, d26_16};
    // `write(*, 1) label, x`, format `(a55,99(1pd26.16))`.
    let line1 = |label: &str, x: f64| println!("{}{}", a55(label), d26_16(x));
    // `write(*, 2) label, k`, format `(a55,i12,99(1pd26.16))`.
    let line2 = |label: &str, k: i64| println!("{}{k:>12}", a55(label));
    let surface = |v: &[f64], what: &str| {
        v.first().copied().ok_or_else(|| {
            StarError::InvalidInput(format!(
                "do_remove_center: empty {what} (run_star_support.f90:3036)"
            ))
        })
    };
    let mut ran = false;

    if job.remove_center_by_temperature > 0.0 {
        line1(
            "remove_center_by_temperature",
            job.remove_center_by_temperature,
        );
        rc::do_remove_center_by_temperature(
            model,
            job.remove_center_by_temperature,
            extras,
        )?;
        ran = true;
    }
    if job.remove_initial_center_by_temperature > 0.0 && !restart {
        line1(
            "remove_initial_center_by_temperature",
            job.remove_initial_center_by_temperature,
        );
        rc::do_remove_center_by_temperature(
            model,
            job.remove_initial_center_by_temperature,
            extras,
        )?;
        ran = true;
    }
    let x = job.remove_center_by_radius_cm;
    if x > model.r_center && x < surface(&model.r, "r")? {
        line1("remove_center_by_radius_cm", x);
        rs::do_remove_center_by_radius_cm(model, x, extras)?;
        ran = true;
    }
    let x = job.remove_initial_center_by_radius_cm;
    if x > model.r_center && x < surface(&model.r, "r")? && !restart {
        line1("remove_initial_center_by_radius_cm", x);
        rs::do_remove_center_by_radius_cm(model, x, extras)?;
        ran = true;
    }
    // Mass-fraction branches: `0 < x < 1` (`:3054-3134`).
    let frac = |x: f64| x > 0.0 && x < 1.0;
    let x = job.remove_initial_center_by_he4;
    if frac(x) && !restart {
        line1("remove_initial_center_by_he4", x);
        rs::do_remove_center_by_he4(model, x, extras)?;
        ran = true;
    }
    let x = job.remove_center_by_he4;
    if frac(x) {
        line1("remove_center_by_he4", x);
        rs::do_remove_center_by_he4(model, x, extras)?;
        ran = true;
    }
    let x = job.remove_initial_center_by_c12_o16;
    if frac(x) && !restart {
        line1("remove_initial_center_by_c12_o16", x);
        rs::do_remove_center_by_c12_o16(model, x, extras)?;
        ran = true;
    }
    let x = job.remove_center_by_c12_o16;
    if frac(x) {
        line1("remove_center_by_c12_o16", x);
        rs::do_remove_center_by_c12_o16(model, x, extras)?;
        ran = true;
    }
    let x = job.remove_initial_center_by_si28;
    if frac(x) && !restart {
        line1("remove_initial_center_by_si28", x);
        rs::do_remove_center_by_si28(model, x, extras)?;
        ran = true;
    }
    let x = job.remove_center_by_si28;
    if frac(x) {
        line1("remove_center_by_si28", x);
        rs::do_remove_center_by_si28(model, x, extras)?;
        ran = true;
    }
    let x = job.remove_initial_center_to_reduce_co56_ni56;
    if x > 0.0 && !restart {
        line1("remove_initial_center_to_reduce_co56_ni56", x);
        rs::do_remove_center_to_reduce_co56_ni56(model, x, extras)?;
        ran = true;
    }
    let x = job.remove_center_to_reduce_co56_ni56;
    if x > 0.0 {
        line1("remove_center_to_reduce_co56_ni56", x);
        rs::do_remove_center_to_reduce_co56_ni56(model, x, extras)?;
        ran = true;
    }
    let x = job.remove_initial_center_by_ye;
    if frac(x) && !restart {
        line1("remove_initial_center_by_ye", x);
        rs::do_remove_center_by_ye(model, x, extras)?;
        ran = true;
    }
    let x = job.remove_center_by_ye;
    if frac(x) {
        line1("remove_center_by_ye", x);
        rs::do_remove_center_by_ye(model, x, extras)?;
        ran = true;
    }
    let x = job.remove_initial_center_by_entropy;
    if x > 0.0 && !restart {
        line1("remove_initial_center_by_entropy", x);
        rc::do_remove_center_by_entropy(model, x, extras)?;
        ran = true;
    }
    let x = job.remove_center_by_entropy;
    if x > 0.0 {
        line1("remove_center_by_entropy", x);
        rc::do_remove_center_by_entropy(model, x, extras)?;
        ran = true;
    }
    let x = job.remove_initial_center_by_infall_kms;
    if x != 0.0 && !restart {
        line1("remove_initial_center_by_infall_kms", x);
        rs::do_remove_center_by_infall_kms(model, x, extras)?;
        ran = true;
    }
    let x = job.remove_center_by_infall_kms;
    if x != 0.0 {
        line1("remove_center_by_infall_kms", x);
        rs::do_remove_center_by_infall_kms(model, x, extras)?;
        ran = true;
    }
    // Both branches print the `initial` label (`:3184, :3190`).
    if job.remove_initial_center_at_inner_max_abs_v && !restart {
        println!("{}", a55("remove_initial_center_at_inner_max_abs_v"));
        rs::do_remove_center_at_inner_max_abs_v(model, extras)?;
        ran = true;
    }
    if job.remove_center_at_inner_max_abs_v {
        println!("{}", a55("remove_initial_center_at_inner_max_abs_v"));
        rs::do_remove_center_at_inner_max_abs_v(model, extras)?;
        ran = true;
    }
    // `star_remove_fe_core` at the `s% fe_core_k` that `do_report` set in
    // `finish_load_model`; both branches print the `initial` label
    // (`:3194-3204`).
    if job.remove_initial_fe_core && !restart {
        println!("{}", a55("remove_initial_fe_core"));
        rs::do_remove_fe_core(model, extras)?;
        ran = true;
    }
    if job.remove_fe_core {
        println!("{}", a55("remove_initial_fe_core"));
        rs::do_remove_fe_core(model, extras)?;
        ran = true;
    }
    let x = job.remove_initial_center_by_mass_fraction_q;
    if frac(x) && !restart {
        line1("remove_initial_center_by_mass_fraction_q", x);
        rc::do_remove_inner_fraction_q(model, x, extras)?;
        ran = true;
    }
    let x = job.remove_center_by_mass_fraction_q;
    if frac(x) {
        line1("remove_center_by_mass_fraction_q", x);
        rc::do_remove_inner_fraction_q(model, x, extras)?;
        ran = true;
    }
    let x = job.remove_center_by_delta_mass_gm;
    if x > 0.0 {
        line1("remove_center_by_delta_mass_gm", x);
        rs::do_remove_center_by_mass_gm(model, model.m_center + x, extras)?;
        ran = true;
    }
    let x = job.remove_initial_center_by_delta_mass_gm;
    if x > 0.0 && !restart {
        line1("remove_initial_center_by_delta_mass_gm", x);
        rs::do_remove_center_by_mass_gm(model, model.m_center + x, extras)?;
        ran = true;
    }
    let x = job.remove_center_by_delta_mass_msun;
    if x > 0.0 {
        line1("remove_center_by_delta_mass_Msun", x);
        rs::do_remove_center_by_mass_gm(
            model,
            model.m_center + x * M_SUN,
            extras,
        )?;
        ran = true;
    }
    let x = job.remove_initial_center_by_delta_mass_msun;
    if x > 0.0 && !restart {
        line1("remove_initial_center_by_delta_mass_Msun", x);
        rs::do_remove_center_by_mass_gm(
            model,
            model.m_center + x * M_SUN,
            extras,
        )?;
        ran = true;
    }
    let x = job.remove_center_by_mass_gm;
    if x > model.m_center && x < surface(&model.m, "m")? {
        line1("remove_center_by_mass_gm", x);
        rs::do_remove_center_by_mass_gm(model, x, extras)?;
        ran = true;
    }
    let x = job.remove_initial_center_by_mass_gm;
    if x > model.m_center && x < surface(&model.m, "m")? && !restart {
        line1("remove_initial_center_by_mass_gm", x);
        rs::do_remove_center_by_mass_gm(model, x, extras)?;
        ran = true;
    }
    let x = job.remove_center_by_mass_msun;
    if x > model.m_center / M_SUN && x < surface(&model.m, "m")? / M_SUN {
        line1("remove_center_by_mass_Msun", x);
        rs::do_remove_center_by_mass_gm(model, x * M_SUN, extras)?;
        ran = true;
    }
    let x = job.remove_initial_center_by_mass_msun;
    if x > model.m_center / M_SUN
        && x < surface(&model.m, "m")? / M_SUN
        && !restart
    {
        line1("remove_initial_center_by_mass_Msun", x);
        rs::do_remove_center_by_mass_gm(model, x * M_SUN, extras)?;
        ran = true;
    }
    let x = job.remove_center_by_radius_rsun;
    if x > model.r_center / R_SUN && x < surface(&model.r, "r")? / R_SUN {
        line1("remove_center_by_radius_Rsun", x);
        rs::do_remove_center_by_radius_cm(model, x * R_SUN, extras)?;
        ran = true;
    }
    let x = job.remove_initial_center_by_radius_rsun;
    if x > model.r_center / R_SUN
        && x < surface(&model.r, "r")? / R_SUN
        && !restart
    {
        line1("remove_initial_center_by_radius_Rsun", x);
        rs::do_remove_center_by_radius_cm(model, x * R_SUN, extras)?;
        ran = true;
    }
    let nz = i64::try_from(model.nz).unwrap_or(i64::MAX);
    let k = job.remove_initial_center_at_cell_k;
    if k > 0 && !restart && k <= nz {
        line2("remove_initial_center_at_cell_k", k);
        rs::do_remove_center_at_cell_k(
            model,
            usize::try_from(k).unwrap_or(0),
            extras,
        )?;
        ran = true;
    }
    let nz = i64::try_from(model.nz).unwrap_or(i64::MAX);
    let k = job.remove_center_at_cell_k;
    if k > 0 && k <= nz {
        line2("remove_center_at_cell_k", k);
        rs::do_remove_center_at_cell_k(
            model,
            usize::try_from(k).unwrap_or(0),
            extras,
        )?;
        ran = true;
    }
    Ok(ran)
}

/// Surface value `x(1)` of a zone array, as upstream reads `s% r(1)` and
/// `s% m(1)` in the `remove_*` branch tests.
fn surface_value(v: &[f64], what: &str) -> Result<f64, StarError> {
    v.first().copied().ok_or_else(|| {
        StarError::InvalidInput(format!(
            "remove surface/center test: empty {what} (run_star_support.f90:3375)"
        ))
    })
}

/// `do_remove_initial_surface` (`star/job/run_star_support.f90:3333-3456`):
/// each `remove_initial_surface_*` control in upstream order with its
/// `write(*,1)` / `write(*,2)` line, skipped on a restart. Returns whether
/// any branch ran.
///
/// # Errors
/// Propagates the removal routines' errors (`failed(...)` returns). A
/// positive `remove_initial_surface_by_v_surf_{km_s,div_cs,div_v_escape}`
/// (`:3423-3446`) is an error: upstream writes the real value with format
/// `2`, `(a55,i12,99(1pd26.16))` (`include/formats`), an integer edit
/// descriptor for a real item, which the gfortran runtime rejects before
/// the removal runs (#1697).
pub(crate) fn do_remove_initial_surface(
    model: &mut StarModel,
    job: &StarJobControls,
    restart: bool,
    case_dir: &std::path::Path,
    extras: &mut dyn StarExtras,
) -> Result<bool, StarError> {
    use crate::init::remove_shells_extra as rs;
    use spyres_const::{M_SUN, R_SUN};
    use spyres_kap::op_mono::fortran_write::{a55, d26_16};
    let line1 = |label: &str, x: f64| println!("{}{}", a55(label), d26_16(x));
    let dir = Some(case_dir);
    let mut ran = false;
    if restart {
        return Ok(false);
    }
    let x = job.remove_initial_surface_at_he_core_boundary;
    if x > 0.0 {
        line1("remove_initial_surface_at_he_core_boundary", x);
        rs::do_remove_surface_at_he_core_boundary(model, x, dir, extras)?;
        ran = true;
    }
    let x = job.remove_initial_surface_by_optical_depth;
    if x > 0.0 {
        line1("remove_initial_surface_by_optical_depth", x);
        rs::do_remove_surface_by_optical_depth(model, x, dir, extras)?;
        ran = true;
    }
    let x = job.remove_initial_surface_by_density;
    if x > 0.0 {
        line1("remove_initial_surface_by_density", x);
        rs::do_remove_surface_by_density(model, x, dir, extras)?;
        ran = true;
    }
    let x = job.remove_initial_surface_by_pressure;
    if x > 0.0 {
        line1("remove_initial_surface_by_pressure", x);
        rs::do_remove_surface_by_pressure(model, x, dir, extras)?;
        ran = true;
    }
    let x = job.remove_initial_surface_by_radius_cm;
    if x > model.r_center && x < surface_value(&model.r, "r")? {
        line1("remove_initial_surface_by_radius_cm", x);
        rs::do_remove_surface_by_radius_cm(model, x, dir, extras)?;
        ran = true;
    }
    let x = job.remove_initial_surface_by_mass_fraction_q;
    if x > 0.0 && x < 1.0 {
        line1("remove_initial_surface_by_mass_fraction_q", x);
        rs::do_remove_surface_by_q(model, x, dir, extras)?;
        ran = true;
    }
    let x = job.remove_initial_surface_by_mass_gm;
    if x > model.m_center && x < surface_value(&model.m, "m")? {
        line1("remove_initial_surface_by_mass_gm", x);
        rs::do_remove_surface_by_mass_gm(model, x, dir, extras)?;
        ran = true;
    }
    let x = job.remove_initial_surface_by_radius_rsun;
    if x > model.r_center / R_SUN && x < surface_value(&model.r, "r")? / R_SUN {
        line1("remove_initial_surface_by_radius_Rsun", x);
        rs::do_remove_surface_by_radius_cm(model, x * R_SUN, dir, extras)?;
        ran = true;
    }
    let x = job.remove_initial_surface_by_mass_msun;
    if x > model.m_center / M_SUN && x < surface_value(&model.m, "m")? / M_SUN {
        line1("remove_initial_surface_by_mass_Msun", x);
        rs::do_remove_surface_by_mass_gm(model, x * M_SUN, dir, extras)?;
        ran = true;
    }
    for (label, x, line) in [
        (
            "remove_initial_surface_by_v_surf_km_s",
            job.remove_initial_surface_by_v_surf_km_s,
            3424,
        ),
        (
            "remove_initial_surface_by_v_surf_div_cs",
            job.remove_initial_surface_by_v_surf_div_cs,
            3432,
        ),
        (
            "remove_initial_surface_by_v_surf_div_v_escape",
            job.remove_initial_surface_by_v_surf_div_v_escape,
            3440,
        ),
    ] {
        if x > 0.0 {
            // Upstream `write(*, 2)` passes a real to the `i12` edit
            // descriptor, a gfortran runtime error, so the removal is never
            // reached (#1697).
            return Err(StarError::InvalidInput(format!(
                "{label} = {x}: upstream writes this real with format 2 \
                 (a55,i12,...), which the gfortran runtime rejects \
                 (star/job/run_star_support.f90:{line}, #1697)"
            )));
        }
    }
    let nz = i64::try_from(model.nz).unwrap_or(i64::MAX);
    let k = job.remove_initial_surface_at_cell_k;
    if k > 0 && k <= nz {
        // `write(*, 2)`, format `(a55,i12,99(1pd26.16))`.
        println!("{}{k:>12}", a55("remove_initial_surface_at_cell_k"));
        crate::mesh::remove_surface_cut::remove_surface_at_cell_k(
            model,
            usize::try_from(k).unwrap_or(0),
            dir,
            extras,
        )?;
        ran = true;
    }
    Ok(ran)
}

/// `do_remove_surface` (`star/job/run_star_support.f90:3459-3564`): each
/// `remove_surface_*` control in upstream order. Upstream's `write` lines
/// here are commented out, so nothing is printed. Called at start-up
/// (`:2590`) and before every step (`before_step_loop`, `:591-593`).
/// Returns whether any branch ran.
///
/// # Errors
/// Propagates the removal routines' errors (`failed(...)` returns).
pub(crate) fn do_remove_surface(
    model: &mut StarModel,
    job: &StarJobControls,
    case_dir: &std::path::Path,
    extras: &mut dyn StarExtras,
) -> Result<bool, StarError> {
    use crate::init::remove_shells_extra as rs;
    use spyres_const::{M_SUN, R_SUN};
    let dir = Some(case_dir);
    let mut ran = false;
    let x = job.remove_surface_at_he_core_boundary;
    if x > 0.0 {
        rs::do_remove_surface_at_he_core_boundary(model, x, dir, extras)?;
        ran = true;
    }
    let x = job.remove_surface_by_optical_depth;
    if x > 0.0 {
        rs::do_remove_surface_by_optical_depth(model, x, dir, extras)?;
        ran = true;
    }
    let x = job.remove_surface_by_density;
    if x > 0.0 {
        rs::do_remove_surface_by_density(model, x, dir, extras)?;
        ran = true;
    }
    let x = job.remove_surface_by_pressure;
    if x > 0.0 {
        rs::do_remove_surface_by_pressure(model, x, dir, extras)?;
        ran = true;
    }
    let x = job.remove_surface_by_radius_cm;
    if x > model.r_center && x < surface_value(&model.r, "r")? {
        rs::do_remove_surface_by_radius_cm(model, x, dir, extras)?;
        ran = true;
    }
    let x = job.remove_surface_by_mass_fraction_q;
    if x > 0.0 && x < 1.0 {
        rs::do_remove_surface_by_q(model, x, dir, extras)?;
        ran = true;
    }
    let x = job.remove_surface_by_mass_gm;
    if x > model.m_center && x < surface_value(&model.m, "m")? {
        rs::do_remove_surface_by_mass_gm(model, x, dir, extras)?;
        ran = true;
    }
    let x = job.remove_surface_by_radius_rsun;
    if x > model.r_center / R_SUN && x < surface_value(&model.r, "r")? / R_SUN {
        rs::do_remove_surface_by_radius_cm(model, x * R_SUN, dir, extras)?;
        ran = true;
    }
    let x = job.remove_surface_by_mass_msun;
    if x > model.m_center / M_SUN && x < surface_value(&model.m, "m")? / M_SUN {
        rs::do_remove_surface_by_mass_gm(model, x * M_SUN, dir, extras)?;
        ran = true;
    }
    let x = job.remove_surface_by_v_surf_km_s;
    if x > 0.0 {
        rs::do_remove_surface_by_v_surf_km_s(model, x, dir, extras)?;
        ran = true;
    }
    let x = job.remove_surface_by_v_surf_div_cs;
    if x > 0.0 {
        rs::do_remove_surface_by_v_surf_div_cs(model, x, dir, extras)?;
        ran = true;
    }
    let x = job.remove_surface_by_v_surf_div_v_escape;
    if x > 0.0 {
        rs::do_remove_surface_by_v_surf_div_v_escape(
            model,
            x,
            job.min_q_for_remove_surface_by_v_surf_div_v_escape,
            job.max_q_for_remove_surface_by_v_surf_div_v_escape,
            dir,
            extras,
        )?;
        ran = true;
    }
    let nz = i64::try_from(model.nz).unwrap_or(i64::MAX);
    let k = job.remove_surface_at_cell_k;
    if k > 0 && k <= nz {
        crate::mesh::remove_surface_cut::remove_surface_at_cell_k(
            model,
            usize::try_from(k).unwrap_or(0),
            dir,
            extras,
        )?;
        ran = true;
    }
    Ok(ran)
}

#[cfg(test)]
#[path = "../unit_tests/inline/init_job_init.rs"]
mod tests;

/// `steps_to_take_before_terminate >= 0` sets `max_model_number` from the
/// model number at start-up and writes two format-2 lines
/// (`star/job/run_star_support.f90:2013-2019`).
pub(crate) fn apply_steps_to_take_before_terminate(model: &mut StarModel) {
    let steps = model.job.steps_to_take_before_terminate;
    if steps < 0 {
        return;
    }
    let max_model_number = model.model_number.saturating_add(steps as usize);
    model.apply_star_job_controls_diff(
        "star_job:steps_to_take_before_terminate",
        |c| c.max_model_number = Some(max_model_number),
    );
    println!(
        "{}",
        crate::solver::progress::fmt2(
            "steps_to_take_before_terminate",
            steps as i64,
            &[],
        )
    );
    println!(
        "{}",
        crate::solver::progress::fmt2(
            "max_model_number",
            i64::try_from(max_model_number).unwrap_or(i64::MAX),
            &[],
        )
    );
}

/// `s% model_number` as a default integer for format `2` lines.
fn model_number_i64(model: &StarModel) -> i64 {
    i64::try_from(model.model_number).unwrap_or(i64::MAX)
}

/// The lines `set_uniform_initial_composition` writes before
/// `star_set_standard_composition` (`star/job/run_star_support.f90:2199-2226`).
fn write_uniform_initial_composition_lines(job: &StarJobControls) {
    use crate::solver::progress::{fmt1, fmt2};
    println!();
    println!("{}", fmt1("set_uniform_initial_composition", &[]));
    println!("{}", fmt1("initial_h1", &[job.initial_h1]));
    println!("{}", fmt1("initial_h2", &[job.initial_h2]));
    println!("{}", fmt1("initial_he3", &[job.initial_he3]));
    println!("{}", fmt1("initial_he4", &[job.initial_he4]));
    // `chem/public/chem_def.f90:300-309`.
    let metals = match job.initial_zfracs {
        1 => Some("metals AG89"),
        2 => Some("metals GN93"),
        3 => Some("metals GS98"),
        4 => Some("metals L03"),
        5 => Some("metals AGS05"),
        6 => Some("metals AGSS09"),
        7 => Some("metals L09"),
        8 => Some("metals A09_Prz"),
        9 => Some("metals MB22_photospheric"),
        10 => Some("metals AAG21_photospheric"),
        _ => None,
    };
    match metals {
        Some(m) => println!("{}", fmt1(m, &[])),
        None => println!(
            "{}",
            fmt2(
                "unknown value for initial_zfracs",
                i64::from(job.initial_zfracs),
                &[],
            )
        ),
    }
}

/// The two list-directed lines `do_load1_star` writes before `mesa_error`
/// for conflicting route flags (`star/job/run_star_support.f90:1630-1659`).
fn conflict_lines(flags: &str) {
    println!(" you have both {flags}");
    println!(" please pick one and try again");
}

/// Evaluates [`add_fpe_checks`] against an explicit `MESA_FPE_CHECKS_ON`
/// environment value (`star/job/run_star_support.f90:3612-3632`, verified with
/// MESA SDK `gfortran`: `character(len=1) :: fpe_check` returns `status = -1` for
/// any value longer than 1 byte such as `"10"` or `"1 "`).
fn check_fpe_checks_env_value(value: Option<&str>) -> Result<(), StarError> {
    let Some(value) = value else {
        return Ok(());
    };
    if value.len() > 1 || !value.starts_with('1') {
        return Ok(());
    }
    println!(" FPE checking is on");
    Err(StarError::InvalidInput(String::from(
        "MESA_FPE_CHECKS_ON=1 sets fill_arrays_with_NaNs, which is not ported \
         (star/job/run_star_support.f90:3627-3630, #1704)",
    )))
}

/// `add_fpe_checks` (`star/job/run_star_support.f90:3612-3632`): a
/// `MESA_FPE_CHECKS_ON` of exactly one character `1` writes its line and
/// sets `fill_arrays_with_NaNs`. A longer value (including `"10"` or `"1 "`)
/// does not fit the `character(len=1)` buffer, so `status` is nonzero and
/// nothing happens.
///
/// # Errors
/// [`StarError::InvalidInput`] when the check is switched on:
/// `fill_arrays_with_NaNs` is not ported (#1704).
fn add_fpe_checks() -> Result<(), StarError> {
    check_fpe_checks_env_value(
        std::env::var("MESA_FPE_CHECKS_ON").ok().as_deref(),
    )
}

/// `do_show_log_description` (`star/private/do_one_utils.f90:68-113`).
fn show_log_description() {
    const LINES: &[&str] = &[
        "",
        " The terminal output contains the following information",
        "",
        "      'step' is the number of steps since the start of the run,",
        "      'lg_dt' is log10 timestep in years,",
        "      'age_yr' is the simulated years since the start run,",
        "      'lg_Tcntr' is log10 center temperature (K),",
        "      'lg_Dcntr' is log10 center density (g/cm^3),",
        "      'lg_Tmax' is log10 max temperature (K),",
        "      'Teff' is the surface temperature (K),",
        "      'lg_R' is log10 surface radius (Rsun),",
        "      'lg_L' is log10 surface luminosity (Lsun),",
        "      'lg_LH' is log10 total PP and CNO hydrogen burning power (Lsun),",
        "      'lg_L3a' is log10 total triple-alpha helium burning power (Lsun),",
        "      'lg_gsurf' is log10 surface gravity,",
        "      'lg_Lnuc' is log10 nuclear power (Lsun),",
        "      'lg_Lneu' is log10 total neutrino power (Lsun),",
        "      'lg_Lphoto' is log10 total photodisintegration (Lsun),",
        "      'Mass' is the total stellar baryonic mass (Msun),",
        "      'lg_Mdot' is log10 magnitude of rate of change of mass (Msun/year),",
        "      'lg_Dsurf' is log10 surface density (g/cm^3),",
        "      'H_env' is the amount of mass where H is dominant,",
        "      'He_core' is the largest mass where He is dominant.",
        "      'CO_core' is the largest mass where CO is dominant.",
        "      'H_cntr' is the center H1 mass fraction,",
        "      'He_cntr' is the center He4 mass fraction,",
        "      'C_cntr' is the center C12 mass fraction,",
        "      'N_cntr' is the center N14 mass fraction,",
        "      'O_cntr' is the center O16 mass fraction,",
        "      'Ne_cntr' is the center Ne20 mass fraction,",
        "      'gam_cntr' is the center plasma interaction parameter,",
        "      'eta_cntr' is the center electron degeneracy parameter,",
        "      'zones' is the number of zones in the current model,",
        "      'iters' is the number of solver iterations for the current step,",
        "      'retry' is the number of step retries required during the run,",
        "      'dt_limit' is an indication of what limited the timestep.",
        "",
        " All this and more are saved in the LOGS directory during the run.",
    ];
    for line in LINES {
        println!("{line}");
    }
}
