// SPDX-License-Identifier: GPL-3.0-or-later
//! Static nonlinear Radial Stellar Pulsation (`RSP`) envelope builder
//! (`build_rsp_model` in `star/private/rsp.f90:70-217` and `do_rsp_build` in
//! `star/private/rsp_build.f90:46-298`) and linear non-adiabatic (`LINA`)
//! radial pulsation mode driver (`star/private/rsp_lina.f90`, Issue `#5`).

use std::path::Path;

use spyres_const::SECYER;
use spyres_eos::EosConfig;
use spyres_kap::{KapCoOption, KapConfig, KapLowTOption, KapOption};

use crate::controls::{StarControls, StarError, StarJobControls};
use crate::micro::micro::get_or_load_net;
use crate::rsp::def::{RspDerivedConsts, MAX_RSP_NZN};
use crate::rsp::eos_kap::RspChemCache;
use crate::rsp::grid::{cleanup_for_lina, finish_build_rsp_model, MesaRanmar};
use crate::rsp::lina::{do_lina, RspLinaOutput};
use crate::rsp::lina_io::write_lina_summary;
use crate::rsp::relax_env::relax_env;
use crate::rsp::stah::stah;
use crate::state::model::StarModel;

/// Length of `PERS(15)` in `do_rsp_build` (`star/private/rsp_build.f90:39`).
const PERS_LEN: usize = 15;

/// Linear non-adiabatic (`LINA`) radial pulsation eigenmode returned by
/// [`eval_rsp_lina_modes`] (`star/private/rsp_lina.f90`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RspLinaMode {
    /// Radial overtone index (`0` = fundamental F, `1` = first overtone 1O,
    /// `2` = second overtone 2O).
    pub mode_index: usize,
    /// Linear non-adiabatic period $P_i$ in days.
    pub period_days: f64,
    /// Fractional amplitude growth rate per cycle
    /// $\eta_i = 4\pi\,\omega_{\mathrm{imag}} / \omega_{\mathrm{real}}$.
    pub growth_rate: f64,
}

/// Builds a complete static `RSP` envelope model via `STAH`, optional
/// `RELAX_ENV`, `cleanup_for_LINA`, optional `do_LINA`, velocity kick, and
/// `finish_build_rsp_model` (`star/private/rsp.f90:70-217`, `star/private/rsp_build.f90:46-298`).
///
/// The `RELAX_ENV` random draws start from a freshly initialized generator,
/// as for the first build on a star; see [`do_rsp_build_model_with_rng`].
///
/// `log_dir` is the run's `log_directory`, where `do_LINA` writes its
/// `LINA_*.data` files (`star/private/rsp_lina.f90:1077-1141`,
/// `star/private/rsp_build.f90:234`); `None` writes none.
///
/// # Errors
/// Returns [`StarError`] if network loading, `STAH`, `RELAX_ENV`, or `do_LINA` fails.
pub fn do_rsp_build_model(
    controls: StarControls,
    job: StarJobControls,
    eos_config: EosConfig,
    kap_config: KapConfig,
    log_dir: Option<&Path>,
) -> Result<(StarModel, Option<RspLinaOutput>), StarError> {
    let mut rng = MesaRanmar::new();
    do_rsp_build_model_with_rng(
        controls, job, eos_config, kap_config, log_dir, &mut rng,
    )
}

/// [`do_rsp_build_model`] using caller `bundle`/`hooks` and `extras` during
/// `build_rsp_model`'s network setup (`star/private/rsp.f90:82-90`).
///
/// # Errors
/// As [`do_rsp_build_model`].
pub(crate) fn do_rsp_build_model_with_extras(
    controls: StarControls,
    job: StarJobControls,
    log_dir: Option<&Path>,
    bundle: &crate::inlist::parser::InlistBundle,
    hooks: &crate::state::hydro_state::HydroAuxState,
    extras: &mut dyn crate::inlist::runner::StarExtras,
) -> Result<(StarModel, Option<RspLinaOutput>), StarError> {
    let mut rng = MesaRanmar::new();
    do_rsp_build_model_with_rng_impl(
        controls,
        job,
        &bundle.eos_config,
        bundle.kap_config.clone(),
        log_dir,
        &mut rng,
        Some((bundle, hooks)),
        extras,
    )
}

/// [`do_rsp_build_model`] drawing from, and advancing, the generator `rng`.
///
/// Upstream's random numbers (`rand(s)`, `star/private/star_utils.f90:3507`,
/// used by `RELAX_ENV` to replace a nonpositive `Et`,
/// `star/private/rsp_relax_env.f90:1233`, and by the random velocities,
/// `star/private/rsp.f90:212`) live in `star_info`, so a second
/// `star_do1_rsp_build(s, ierr)` on the same star continues the sequence
/// (`star/test_suite/rsp_check_2nd_crossing/src/run_star_extras.f90:195`).
/// On return `rng` holds the state after every draw this build made, whether
/// the build succeeded or failed: a failed build's draws stay consumed and
/// the case goes on to the next build
/// (`star/test_suite/rsp_check_2nd_crossing/src/run_star_extras.f90:196-200`).
/// [`MesaRanmar::new`] is the initial seed (`init_random`,
/// `star/private/init.f90:773`).
///
/// # Errors
/// As [`do_rsp_build_model`].
pub fn do_rsp_build_model_with_rng(
    controls: StarControls,
    job: StarJobControls,
    eos_config: EosConfig,
    kap_config: KapConfig,
    log_dir: Option<&Path>,
    rng: &mut MesaRanmar,
) -> Result<(StarModel, Option<RspLinaOutput>), StarError> {
    let mut default_extras = crate::inlist::runner::DefaultStarExtras;
    do_rsp_build_model_with_rng_impl(
        controls,
        job,
        &eos_config,
        kap_config,
        log_dir,
        rng,
        None,
        &mut default_extras,
    )
}

#[allow(clippy::too_many_arguments)]
fn do_rsp_build_model_with_rng_impl(
    controls: StarControls,
    job: StarJobControls,
    eos_config: &EosConfig,
    kap_config: KapConfig,
    log_dir: Option<&Path>,
    rng: &mut MesaRanmar,
    bundle_ctx: Option<(
        &crate::inlist::parser::InlistBundle,
        &crate::state::hydro_state::HydroAuxState,
    )>,
    extras: &mut dyn crate::inlist::runner::StarExtras,
) -> Result<(StarModel, Option<RspLinaOutput>), StarError> {
    let mut model = new_rsp_star_with_extras(
        controls, job, eos_config, kap_config, bundle_ctx, extras,
    )?;
    model.aux.rsp.rng = rng.clone();
    let built = do_rsp_build(&mut model, log_dir)
        .and_then(|()| finish_rsp_build_model(&mut model));
    // Draws made from the star's generator stay consumed whether the build
    // succeeded or failed.
    rng.clone_from(&model.aux.rsp.rng);
    built?;
    let lina = model.aux.rsp.build.as_ref().and_then(|b| b.lina.clone());
    Ok((model, lina))
}

/// The `rsp_build` module state one `do_rsp_build` leaves for
/// `finish_build_rsp_model` (`star/private/rsp_build.f90:70-76`,
/// `star/private/rsp.f90:136`): the envelope arrays, `L`, and the `do_LINA`
/// output when it ran.
#[derive(Debug, Clone)]
pub struct RspBuildScratch {
    grid: crate::rsp::grid::RspEnvGrid,
    l_surf: f64,
    /// `do_LINA` periods, growth rates and eigenvectors, if it ran.
    pub lina: Option<RspLinaOutput>,
}

/// The part of `build_rsp_model` before the build itself
/// (`star/private/rsp.f90:70-109`): `nz = RSP_nz`, the network, `tau_factor`,
/// `init_allocate`, `set_RSP_flag`, `init_for_rsp_eos_and_kap` and
/// `rsp_period = 0`.
///
/// # Errors
/// Returns [`StarError`] if the network cannot be loaded, `NZN > MAX_NZN`, or
/// `init_for_rsp_eos_and_kap` fails.
pub fn new_rsp_star(
    controls: StarControls,
    job: StarJobControls,
    eos_config: EosConfig,
    kap_config: KapConfig,
) -> Result<StarModel, StarError> {
    let mut default_extras = crate::inlist::runner::DefaultStarExtras;
    new_rsp_star_with_extras(
        controls,
        job,
        &eos_config,
        kap_config,
        None,
        &mut default_extras,
    )
}

/// [`new_rsp_star`] invoking `extras.set_rate_factors` through `set_net` inside
/// `build_rsp_model` (`star/private/rsp.f90:82-90`) when `bundle_ctx` is given.
///
/// # Errors
/// As [`new_rsp_star`].
pub(crate) fn new_rsp_star_with_extras(
    mut controls: StarControls,
    job: StarJobControls,
    eos_config: &EosConfig,
    kap_config: KapConfig,
    bundle_ctx: Option<(
        &crate::inlist::parser::InlistBundle,
        &crate::state::hydro_state::HydroAuxState,
    )>,
    extras: &mut dyn crate::inlist::runner::StarExtras,
) -> Result<StarModel, StarError> {
    controls.rsp_flag = true;
    controls.v_flag = true;
    // `if (s% job% change_initial_net)` selects `new_net_name`, else
    // `o18_and_ne22.net` (`star/private/rsp.f90:82-86`); `change_net` is not
    // read here, and an empty name is passed on and fails to load.
    let net_name = if job.change_initial_net {
        job.new_net_name.trim()
    } else {
        "o18_and_ne22.net"
    }
    .to_string();
    // `s% nz = s% RSP_nz` (`star/private/rsp.f90:81`); `init_allocate`
    // stops with `mesa_error` when `NZN > MAX_NZN`
    // (`star/private/rsp_def.f90:240-244`).
    let nzn_init = controls.rsp.nz;
    if nzn_init > MAX_RSP_NZN {
        return Err(StarError::InvalidInput(format!(
            "rsp init_allocate: NZN > MAX_NZN ({nzn_init} > {MAX_RSP_NZN})"
        )));
    }
    crate::rsp::def::check_ibotom(&controls.rsp, nzn_init)?;
    let mut model = if let Some((bundle, hooks)) = bundle_ctx {
        let mstar = controls.initial_mass * spyres_const::M_SUN;
        let net_shell = crate::init::job_init::run_model_builder_set_net(
            crate::init::job_init::ModelBuilderNetShellSpec {
                controls,
                job,
                net_name: &net_name,
                pre_species: 0,
                pre_nz: nzn_init,
                masses: (mstar, 0.0, mstar),
                eos_config: *eos_config,
                kap_config: kap_config.clone(),
                bundle,
                hooks,
                rates_run: None,
                initial_xtra: None,
            },
            extras,
        )
        .inspect_err(|_| println!(" failed in do_micro_change_net"))?;
        let mut m = StarModel::new(
            nzn_init,
            net_shell.chem_id.clone(),
            net_shell.job.get().clone(),
            net_shell.controls.get().clone(),
        );
        crate::init::job_init::apply_model_builder_net_state(&mut m, net_shell);
        m
    } else {
        let net = get_or_load_net(&net_name, None)?;
        StarModel::new(nzn_init, net.chem_id.clone(), job, controls)
    };
    // `s% net_name` names the net the species come from; a `.mod` written
    // from this model records it (`star/private/write_model.f90:129`) and
    // `do_read_saved_model` loads it to order the abundance columns
    // (`star/private/read_model.f90:381,405-420`).
    model.with_internal_job_diff(
        "rsp_build:net_name",
        "star/private/rsp_build.f90",
        |j| j.net_name = net_name,
    );
    model.set_initial_eos_kap(
        "stage_1",
        "rsp_build",
        eos_config,
        kap_config,
    );
    // `do_star_job_controls_before` sets `s% tau_base` before the model is
    // built (`star/job/run_star_support.f90:1546`).
    model.tau_base =
        crate::hydro::brunt_surf::get_atm_tau_base(&model.controls)?;
    let tau_factor = if model.controls.rsp.use_atm_grey_with_kap_for_psurf {
        model.controls.rsp.tau_surf_for_atm_grey_with_kap / model.tau_base
    } else {
        model.controls.rsp.surface_tau / model.tau_base
    };
    model.with_internal_controls_diff(
        "rsp_build:tau_factor",
        "star/private/rsp_build.f90",
        |c| c.tau_factor = tau_factor,
    );

    // `init_for_rsp_eos_and_kap` sets the module composition
    // (`star/private/rsp.f90:104`).
    let chem = RspChemCache::from_controls(
        &model.chem_id,
        &model.job,
        &model.controls,
    )?;
    model.aux.rsp.chem = Some(chem);
    model.aux.rsp.period = 0.0;
    Ok(model)
}

/// `do_rsp_build` (`star/private/rsp_build.f90:46-298`) on the star: `STAH`,
/// optional `RELAX_ENV`, `cleanup_for_LINA`, optional `do_LINA`, then
/// `PERIODLIN` and the velocity kick. Random draws come from the star's
/// generator (`rand(s)`, `star/private/star_utils.f90:3507`). The envelope
/// arrays are kept on the star for `finish_build_rsp_model`.
///
/// # Errors
/// Returns [`StarError`] if `STAH`, `RELAX_ENV`, `do_LINA` or writing
/// `LINA_period_growth.data` fails.
pub fn do_rsp_build(
    model: &mut StarModel,
    log_dir: Option<&Path>,
) -> Result<(), StarError> {
    let mut rng = model.aux.rsp.rng.clone();
    let res = do_rsp_build_with_rng(model, log_dir, &mut rng);
    model.aux.rsp.rng = rng;
    res
}

fn do_rsp_build_with_rng(
    model: &mut StarModel,
    log_dir: Option<&Path>,
    rng: &mut MesaRanmar,
) -> Result<(), StarError> {
    let chem = crate::rsp::driver::module_chem(model)?;
    let nzn_init = model.nz;
    let dc_init = RspDerivedConsts::from_config(&model.controls.rsp, nzn_init);
    let mx = model.controls.rsp_mass * dc_init.sunm;
    let l_surf = model.controls.rsp_l * dc_init.sunl;
    let te = model.controls.rsp_teff;
    // `NSTART = 1` (`star/private/rsp.f90:80`) and `TE = s% RSP_Teff`
    // (`star/private/rsp_build.f90:137`).
    model.aux.rsp.nstart = 1;
    model.aux.rsp.te = te;
    let th0 = model.controls.rsp.t_anchor;
    let tin = model.controls.rsp.t_inner;
    let nzt = model.controls.rsp.nz_outer;

    let mut grid = stah(
        model, &chem, &dc_init, mx, l_surf, te, th0, tin, nzt, nzn_init,
    )?;
    let nzn = grid.nzn;
    let dc = RspDerivedConsts::from_config(&model.controls.rsp, nzn);

    if model.controls.rsp.relax_initial_model {
        relax_env(model, &chem, &dc, rng, &mut grid, l_surf, th0, te, nzt)?;
    }

    cleanup_for_lina(model, &dc, &mut grid)?;

    let nmodes = model.controls.rsp.nmodes;
    let lina_opt = if nmodes > 0
        && !model.controls.rsp.use_rsp_new_start_scheme
        && !model.controls.rsp.use_other_rsp_linear_analysis
    {
        let lina = do_lina(model, &chem, &dc, &grid, l_surf, nmodes, log_dir)?;
        // `LINA_period_growth.data` in `log_directory`
        // (`star/private/rsp_build.f90:234-245`), written only here and not
        // from `get_LINA_info`.
        if let Some(dir) = log_dir {
            write_lina_summary(dir, &lina.periods_sec, &lina.growth_rates)?;
        }
        for m in 0..nmodes.min(3) {
            model.aux.rsp.lina_periods[m] = lina.periods_sec[m];
            model.aux.rsp.lina_growth_rates[m] = lina.growth_rates[m];
        }
        model.aux.rsp.have_set_velocities = true;
        Some(lina)
    } else {
        None
    };

    model.aux.rsp.iwork = 0;
    // `TEFF = TE; RSTA = R(NZN)` (`star/private/rsp_build.f90:270-271`).
    model.aux.rsp.teff_rsp = te;
    model.aux.rsp.rsta = grid.r[grid.nzn];
    model.teff = te;
    model.v.fill(0.0);
    model.v_center = 0.0;
    model.aux.rsp.period = model.controls.rsp.default_periodlin;
    // `star/private/rsp_build.f90:281-284`.
    if !model.aux.rsp.period.is_finite() {
        return Err(StarError::InvalidInput(format!(
            "rsp_build read_model: bad rsp_period {}",
            model.aux.rsp.period
        )));
    }

    if !model.controls.rsp.use_rsp_new_start_scheme {
        let mode_idx = model.controls.rsp.mode_for_setting_periodlin;
        // `PERIODLIN=PERS(s% RSP_mode_for_setting_PERIODLIN+1)`
        // (`star/private/rsp_build.f90:289`): `PERS(15)` is zeroed at `:101`
        // and filled for the first `NMODES` modes by `do_LINA`.
        // When `do_LINA` is skipped (`NMODES == 0` or
        // `use_other_RSP_linear_analysis`), `PERS` stays zero
        // (`:101`, `:247-249`), so `PERIODLIN = 0`.
        if mode_idx >= PERS_LEN {
            return Err(StarError::InvalidInput(format!(
                "do_rsp_build: RSP_mode_for_setting_PERIODLIN+1 = {} is past PERS(15) \
                 (out-of-bounds read upstream, #169)",
                mode_idx + 1
            )));
        }
        let p_lin = lina_opt
            .as_ref()
            .and_then(|lo| lo.periods_sec.get(mode_idx).copied())
            .unwrap_or(0.0);
        model.aux.rsp.period_lin = p_lin;
        model.aux.rsp.period = p_lin;
        let amix1 = model.controls.rsp.fraction_1st_overtone;
        let amix2 = model.controls.rsp.fraction_2nd_overtone;
        let kick = 1.0e5 * model.controls.rsp.kick_vsurf_km_per_sec;
        if let Some(ref lo) = lina_opt {
            for i in 1..=nzn {
                let v0 = lo.vel_modes.first().map_or(0.0, |v| v[i]);
                let v1 = lo.vel_modes.get(1).map_or(0.0, |v| v[i]);
                let v2 = lo.vel_modes.get(2).map_or(0.0, |v| v[i]);
                model.v[nzn - i] = kick
                    * ((1.0 - amix1 - amix2) * v0 + amix1 * v1 + amix2 * v2);
            }
            model.aux.rsp.have_set_velocities = true;
        }
    }
    model.aux.rsp.build = Some(Box::new(RspBuildScratch {
        grid,
        l_surf,
        lina: lina_opt,
    }));
    Ok(())
}

/// The rest of `build_rsp_model` after the build
/// (`star/private/rsp.f90:122-136`): random velocities, `rsp_dt`, and
/// `finish_build_rsp_model`. Then `model_builder`'s `do_create_RSP_model`
/// branch and tail (`star/private/init.f90:1018-1025, 1042-1063`):
/// `generations = 1`, `dt_next = 1d-2*secyer` (replaced by `rsp_dt` in
/// `rsp_setup_part1`, `rsp.f90:286-287`), `extra_heat = 0`,
/// `finish_load_model`, the `max_years_for_timestep` cap,
/// `set_phase_of_evolution` and `rsp_total_energy_integrals`.
///
/// # Errors
/// Returns [`StarError`] if no build has run on this star, or a later step
/// fails.
pub fn finish_rsp_build_model(model: &mut StarModel) -> Result<(), StarError> {
    // `star/private/rsp.f90:122-123`.
    if !model.controls.rsp.use_rsp_new_start_scheme {
        crate::rsp::driver::set_random_velocities(model)?;
    }
    // `star/private/rsp.f90:124-130`.
    model.aux.rsp.period_lin = model.aux.rsp.period;
    model.aux.rsp.rsp_dt = if model.aux.rsp.period > 0.0 {
        model.aux.rsp.period
            / (model.controls.rsp_target_steps_per_cycle as f64)
    } else {
        1.0
    };
    model.dt = model.aux.rsp.rsp_dt;
    model.dt_next = model.aux.rsp.rsp_dt;
    // `star/private/rsp.f90:131-134`: a bad `dt` returns from
    // `build_rsp_model` with `ierr = 0` before `finish_build_rsp_model`.
    if model.dt.is_finite() {
        finish_build_from_scratch(model)?;
    }
    // `star/private/init.f90:1024-1025, 1042-1044`.
    model.generations = 1;
    model.dt_next = 1.0e-2 * SECYER;
    crate::init::job_init::zero_extra_heat(model);
    crate::rsp::driver::rsp_setup_model(model, true, false)?;
    model.mstar_start = model.mstar;
    model.mstar_old = model.mstar;
    model.save_start_values()?;
    model.lum_start.fill(0.0);
    Ok(())
}

/// `set_build_vars` and `finish_build_rsp_model` from the arrays the last
/// `do_rsp_build` on this star left.
fn finish_build_from_scratch(model: &mut StarModel) -> Result<(), StarError> {
    let scratch = model.aux.rsp.build.take().ok_or_else(|| {
        StarError::InvalidInput(String::from(
            "finish_build_rsp_model: no do_rsp_build has run on this star \
             (star/private/rsp.f90:136)",
        ))
    })?;
    let chem = crate::rsp::driver::module_chem(model)?;
    let dc = RspDerivedConsts::from_config(&model.controls.rsp, model.nz);
    let res = finish_build_rsp_model(
        model,
        &chem,
        &dc,
        &scratch.grid,
        scratch.l_surf,
    );
    model.aux.rsp.build = Some(scratch);
    res
}

/// `do1_rsp_build` (`star/private/rsp.f90:39-67`, `star_do1_rsp_build` in
/// `star/public/star_lib.f90:3177-3184`), which an `other_rsp_build_model`
/// hook may call repeatedly on its star: `init_for_rsp_eos_and_kap`,
/// `rsp_period = 0`, `do_rsp_build`, zero velocities,
/// `finish_build_rsp_model`, `set_vars(s, 0d0)` and `set_Teff`.
///
/// # Errors
/// Returns [`StarError`] from any of those steps; on a `set_vars` failure
/// `doing_finish_load_model` stays set, as upstream leaves it (`:61-63`).
pub fn do1_rsp_build(
    model: &mut StarModel,
    log_dir: Option<&Path>,
) -> Result<(), StarError> {
    // `init_def(s)` (`star/private/rsp.f90:49`): the derived constants are
    // evaluated where they are used ([`RspDerivedConsts`]); its state changes
    // are `writing_map = .false.` and creating `log_directory`
    // (`star/private/rsp_def.f90:182-184`).
    model.aux.rsp.writing_map = false;
    if let Some(dir) = log_dir {
        std::fs::create_dir_all(dir).map_err(|e| {
            StarError::IoError(format!(
                "init_def: cannot create log_directory {}: {e}",
                dir.display()
            ))
        })?;
    }
    let chem = RspChemCache::from_controls(
        &model.chem_id,
        &model.job,
        &model.controls,
    )?;
    model.aux.rsp.chem = Some(chem);
    model.aux.rsp.period = 0.0;
    do_rsp_build(model, log_dir)?;
    // `star/private/rsp.f90:53-56`.
    model.v[..model.nz].fill(0.0);
    finish_build_from_scratch(model)?;
    // `star/private/rsp.f90:60-63`: `set_vars(s, 0d0, ierr)`.
    model.aux.doing_finish_load_model = true;
    let saved_dt = model.dt;
    model.dt = 0.0;
    let res = crate::hydro::vars::set_vars(model);
    model.dt = saved_dt;
    res?;
    model.aux.doing_finish_load_model = false;
    // `set_Teff` (`:64`, `star/private/hydro_vars.f90:370-385`).
    crate::hydro::brunt_surf::set_teff(model)
}

/// Evaluates the linear non-adiabatic (`LINA`) radial pulsation periods $P_i$
/// (days) and $\kappa$-mechanism growth rates $\eta_i$ for a stellar envelope
/// with $(M/M_\odot, L/L_\odot, T_{\mathrm{eff}}, X, Z)$ by running `STAH` +
/// `RELAX_ENV` + `do_LINA` (`star/private/rsp_lina.f90`).
///
/// # Errors
/// Returns [`StarError`] if static envelope construction or `do_LINA` fails.
pub fn eval_rsp_lina_modes(
    m_msun: f64,
    l_lsun: f64,
    teff_k: f64,
    x_h: f64,
    z_metal: f64,
    n_modes: usize,
) -> Result<Vec<RspLinaMode>, StarError> {
    let count = n_modes.clamp(1, 15);
    let mut controls = StarControls {
        rsp_mass: m_msun,
        rsp_l: l_lsun,
        rsp_teff: teff_k,
        rsp_x: x_h,
        rsp_z: z_metal,
        zbase: z_metal,
        ..Default::default()
    };
    controls.rsp.nmodes = count;
    let job = StarJobControls {
        create_rsp_model: true,
        initial_zfracs: 6,
        ..Default::default()
    };
    let eos_config = EosConfig::default();
    let kap_config = KapConfig {
        kap_option: KapOption::A09,
        kap_co_option: KapCoOption::A09Co,
        kap_low_t_option: KapLowTOption::LowTFa05A09p,
        zbase: z_metal,
        ..Default::default()
    };

    let (_model, lina_opt) =
        do_rsp_build_model(controls, job, eos_config, kap_config, None)?;
    let lina = lina_opt.ok_or_else(|| {
        StarError::InvalidInput(String::from("do_LINA produced no output"))
    })?;
    let mut modes = Vec::with_capacity(count);
    for idx in 0..count {
        modes.push(RspLinaMode {
            mode_index: idx,
            period_days: lina.periods_sec[idx] / 86_400.0,
            growth_rate: lina.growth_rates[idx],
        });
    }
    Ok(modes)
}

/// Builds a static `RSP` envelope [`StarModel`] from `controls` and `job`
/// using default `A09` opacities (`create_RSP_model = .true.`).
///
/// # Errors
/// Returns [`StarError`] if `do_rsp_build_model` fails to converge.
pub fn build_rsp_envelope_model(
    mut controls: StarControls,
    job: StarJobControls,
) -> Result<StarModel, StarError> {
    if controls.zbase < 0.0 {
        controls.zbase = controls.rsp_z;
    }
    let kap = KapConfig {
        kap_option: KapOption::A09,
        kap_co_option: KapCoOption::A09Co,
        kap_low_t_option: KapLowTOption::LowTFa05A09p,
        zbase: controls.zbase,
        ..KapConfig::default()
    };
    do_rsp_build_model(controls, job, EosConfig::default(), kap, None)
        .map(|(m, _)| m)
}
