// SPDX-License-Identifier: GPL-3.0-or-later
//! Top-level `RSP` setup (`rsp_setup_model`, `init_rsp_model_from_bundle`) and
//! nonlinear `HYD` timestep driver (`rsp_one_step`, `do1_step`,
//! `get_LINA_info` in `star/private/rsp.f90:204-857`).

use std::fs::{self, OpenOptions};
use std::io::Write as _;
use std::path::{Path, PathBuf};

use spyres_autodiff::{f_max_mesa, f_min_mesa};
use spyres_const::{CLIGHT, CRAD, PI, SECYER};

use crate::controls::{
    AtmOption, AtmTTauOpacity, AtmTTauRelation, StarError, StarJobControls,
};
use crate::init::load_model::resolve_model_path;
use crate::inlist::parser::InlistBundle;
use crate::inlist::runner::{DefaultStarExtras, RspBuildOutcome, StarExtras};
use crate::io::model_io::read_mod_str_with_net_hook;
use crate::io::rsp_map::{
    format_rsp_map_header, format_rsp_map_rows, parse_rsp_map_columns,
    resolve_rsp_map_column_names,
};
use crate::rsp::build::{
    do_rsp_build_model_with_extras, finish_rsp_build_model,
    new_rsp_star_with_extras,
};
use crate::rsp::def::RspDerivedConsts;
use crate::rsp::eos_kap::{get_surf_p_t_kap, RspChemCache};
use crate::rsp::eqns::RspHydBand;
use crate::rsp::grid::{
    copy_from_xh_to_rsp, copy_results, finish_after_build_model,
    set_star_vars_rsp, RspEnvGrid,
};
use crate::rsp::hyd::{calculate_energies, hyd, init_hyd, rsp_set_teff};
use crate::rsp::hyd_work::RspHydWork;
use crate::rsp::lina::do_lina;
use crate::rsp::stats::{
    calculate_work_integrals, gather_pulse_statistics, get_grpdv,
};
use crate::state::model::StarModel;

/// `do_star_job_controls_after` on an `RSP` star
/// (`star/job/run_star_support.f90:463`), which every route of
/// `do_load1_star` reaches (#1716). The `RSP` step works on its own copy of
/// `s% time` (`aux.rsp.time_sec`, copied back to `time_sec` after each
/// step), so a `set_initial_age` there is carried into that copy.
pub(crate) fn rsp_star_job_controls_after(
    model: &mut StarModel,
    bundle: &InlistBundle,
    restart: bool,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    let time_before = model.time_sec;
    crate::init::job_init::do_star_job_controls_after(
        model,
        &bundle.job,
        bundle,
        restart,
        false,
        extras,
    )?;
    if model.time_sec.to_bits() != time_before.to_bits() {
        model.aux.rsp.time_sec = model.time_sec;
        model.aux.rsp.time_old_sec = model.time_sec;
    }
    Ok(())
}

/// The end of `before_evolve_loop` for an `RSP` star once
/// `do_star_job_controls_after` has run: the `set_cumulative_energy_error`
/// value (`star/job/run_star_support.f90:2762-2767`), the two blank lines
/// (`:466-467`) and `extras_startup` (`:479`).
fn rsp_finish_before_evolve(
    model: &mut StarModel,
    job: &StarJobControls,
    restart: bool,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    crate::init::job_init::set_job_cumulative_energy_error(model, job, restart);
    println!();
    println!();
    extras.extras_startup(model, restart)
}

/// Outcome from `init_rsp_model_from_bundle` (`None` falls through to
/// non-`RSP` ZAMS/pre-MS/saved-model initialization).
pub(crate) enum InitRspOutcome {
    NotHandled,
    Model(Box<StarModel>),
    Terminate(String),
}

/// Handles `create_RSP_model`, multi-stage `RSP` continuation, and `RSP_flag`
/// `.mod` loading for [`crate::init::job_init::init_or_update_model_from_bundle_outcome`].
pub(crate) fn init_rsp_model_from_bundle(
    bundle: &InlistBundle,
    existing_model: &mut Option<StarModel>,
    hooks: &crate::state::hydro_state::HydroAuxState,
    extras: &mut dyn StarExtras,
    stage_id: &str,
) -> Result<InitRspOutcome, StarError> {
    let job = &bundle.job;
    // `model_builder`'s `initial_y` default (`star/private/init.f90:891-894`)
    // comes before both of its RSP routes.
    let mut builder_controls = bundle.controls.clone();
    crate::init::job_init::model_builder_initial_y(&mut builder_controls);
    let controls = &builder_controls;

    // `do_load1_star` takes `load_saved_model` and
    // `create_pre_main_sequence_model` ahead of `create_RSP_model`
    // (`star/job/run_star_support.f90:1629-1671`).
    if job.create_rsp_model && !job.load_saved_model && !job.create_pre_ms_model
    {
        // `if (.not. restart) write(*, *) 'create initial RSP model'`
        // (`star/job/run_star_support.f90:1670`); no restart reaches here.
        println!(" create initial RSP model");
        let mut model = if controls.rsp.use_other_rsp_build_model {
            // `build_rsp_model` (`star/private/rsp.f90:70-136`): the star is
            // set up, the hook builds on it (typically through
            // `star_do1_rsp_build`), and the build is finished.
            let mut model = new_rsp_star_with_extras(
                controls.clone(),
                job.clone(),
                &bundle.eos_config,
                bundle.kap_config.clone(),
                Some((bundle, hooks)),
                extras,
            )?;
            match extras.other_rsp_build_model(&mut model, bundle)? {
                Some(RspBuildOutcome::Built) => {}
                Some(RspBuildOutcome::Terminate(reason)) => {
                    return Ok(InitRspOutcome::Terminate(reason));
                }
                None => {
                    return Err(
                        match crate::rsp::unwired::null_other_rsp_build_model(0)
                        {
                            Err(err) => err,
                            Ok(()) => StarError::InvalidInput(String::from(
                                "no implementation for other_rsp_build_model",
                            )),
                        },
                    );
                }
            }
            finish_rsp_build_model(&mut model)?;
            model
        } else {
            let (m, _) = do_rsp_build_model_with_extras(
                controls.clone(),
                job.clone(),
                // `do_LINA` writes into `s% log_directory`
                // (`star/private/rsp_build.f90:234`, `star/private/rsp_lina.f90:1077`).
                Some(
                    &bundle.case_dir.join(controls.output.log_directory.trim()),
                ),
                bundle,
                hooks,
                extras,
            )?;
            m
        };
        // Preserve `&controls` namelist state from `star_setup` before
        // `do_star_job_controls_after` and `extras_startup`
        // (`star/job/run_star_support.f90:382-383, 446-447, 459-460`,
        // `star/private/ctrls_io.f90:595-611`).
        model.controls_namelist =
            Some(crate::init::job_init::controls_namelist_from_bundle(bundle));
        rsp_star_job_controls_after(&mut model, bundle, false, extras)?;
        model.save_old_values();
        crate::inlist::runner::install_star_aux_hooks(&*extras, &mut model);
        rsp_finish_before_evolve(&mut model, job, false, extras)?;
        return Ok(InitRspOutcome::Model(Box::new(model)));
    }

    if !job.load_saved_model
        && existing_model.as_ref().is_some_and(|p| p.controls.rsp_flag)
    {
        let keep_rsp = (!controls.rsp2.change_rsp_flag
            || controls.rsp2.new_rsp_flag)
            && !(controls.rsp2.change_rsp2_flag && controls.rsp2.new_rsp2_flag);
        if keep_rsp {
            let mut prev = existing_model.take().expect("checked Some");
            let prev_tau = prev.controls.tau_factor;
            let prev_net = prev.job.net_name.clone();
            prev.doing_first_model_after_restart = false;
            prev.aux.loaded_from_saved_photo = false;
            prev.freeze_stage_baseline(
                stage_id,
                &bundle.entry_inlist,
                controls.clone(),
                job.clone(),
                &bundle.eos_config,
                bundle.kap_config.clone(),
            );
            prev.with_internal_job_diff(
                "read_model:net_name",
                "star/private/read_model.f90:381",
                |j| j.net_name = prev_net,
            );
            prev.with_internal_controls_diff(
                "rsp:keep_rsp_flags",
                "star/private/rsp.f90:247-250",
                |c| {
                    c.rsp_flag = true;
                    c.v_flag = true;
                },
            );
            if !job.set_tau_factor && !job.set_initial_tau_factor {
                prev.with_internal_controls_diff(
                    "read_model:tau_factor",
                    "star/private/read_model.f90:307-315",
                    |c| c.tau_factor = prev_tau,
                );
            }
            // Preserve `&controls` namelist state from `star_setup` before
            // `do_star_job_controls_after` and `extras_startup`
            // (`star/job/run_star_support.f90:382-383, 446-447, 459-460`,
            // `star/private/ctrls_io.f90:595-611`).
            prev.controls_namelist = Some(
                crate::init::job_init::controls_namelist_from_bundle(bundle),
            );
            rsp_star_job_controls_after(&mut prev, bundle, false, extras)?;
            crate::inlist::runner::install_star_aux_hooks(&*extras, &mut prev);
            rsp_finish_before_evolve(&mut prev, job, false, extras)?;
            return Ok(InitRspOutcome::Model(Box::new(prev)));
        }
    }

    if job.load_saved_model {
        let trimmed = job.saved_model_name.trim();
        if trimmed.is_empty() {
            return Err(StarError::InvalidInput(String::from(
                "load_saved_model = true requires a non-empty load_model_filename",
            )));
        }
        let mod_path = resolve_model_path(&bundle.case_dir, trimmed)
            .ok_or_else(|| {
                StarError::IoError(format!(
                    "missing saved model '{trimmed}' in '{}'",
                    bundle.case_dir.display()
                ))
            })?;
        let text = fs::read_to_string(&mod_path).map_err(|e| {
            StarError::IoError(format!(
                "failed to read saved model {}: {e}",
                mod_path.display()
            ))
        })?;
        let mut net_hook = |mod_controls: &crate::controls::StarControls,
                            mod_job: &StarJobControls,
                            pre_species: usize,
                            pre_mstar: f64,
                            pre_xmstar: f64,
                            pre_m_center: f64| {
            let mod_net = mod_job.net_name.trim_end().to_string();
            let net_shell = crate::init::job_init::run_model_builder_set_net(
                crate::init::job_init::ModelBuilderNetShellSpec {
                    controls: mod_controls.clone(),
                    job: mod_job.clone(),
                    net_name: &mod_net,
                    pre_species,
                    pre_nz: 0,
                    masses: (pre_mstar, pre_xmstar, pre_m_center),
                    eos_config: bundle.eos_config,
                    kap_config: bundle.kap_config.clone(),
                    bundle,
                    hooks,
                    rates_run: None,
                    initial_xtra: None,
                },
                extras,
            )
            .inspect_err(|_| {
                println!(
                    " do_read_saved_model failed in set_net for net_name = {mod_net}"
                );
            })?;
            Ok(net_shell)
        };
        let mut m = read_mod_str_with_net_hook(
            &text,
            controls.clone(),
            job.clone(),
            Some(&bundle.case_dir),
            Some(&mut net_hook),
            true,
        )?;
        if m.controls.rsp_flag {
            // `if (s% dt_next < 0) s% dt_next = yrs_for_init_timestep(s)*secyer`
            // after `do_read_saved_model`, before `finish_load_model` runs
            // `rsp_setup_part1` (`star/private/init.f90:932, 1046`).
            if m.dt_next < 0.0 {
                m.dt_next = crate::init::zams::yrs_for_init_timestep(
                    m.controls.initial_mass,
                ) * SECYER;
            }
            // `do_star_job_controls_before` sets `s% tau_base` before the
            // load (`star/job/run_star_support.f90:1546`).
            m.tau_base =
                crate::hydro::brunt_surf::get_atm_tau_base(&m.controls)?;
            m.freeze_stage_baseline(
                stage_id,
                &bundle.entry_inlist,
                m.controls.get().clone(),
                m.job.get().clone(),
                &bundle.eos_config,
                bundle.kap_config.clone(),
            );
            m.with_internal_controls_diff(
                "rsp:v_flag",
                "star/private/rsp.f90",
                |c| c.v_flag = true,
            );
            crate::inlist::runner::install_star_aux_hooks(&*extras, &mut m);
            // `star/private/init.f90:1042-1044`.
            crate::init::job_init::zero_extra_heat(&mut m);
            rsp_setup_model(&mut m, false, false)?;
            // `do_star_job_controls_after` follows `model_builder`, whose
            // `finish_load_model` ran the `RSP` set-up above; preserve
            // `&controls` namelist state before `do_star_job_controls_after`
            // and `extras_startup` (`star/job/run_star_support.f90:382-383,
            // 446-447, 459-460`, `star/private/ctrls_io.f90:595-611`).
            m.controls_namelist = Some(
                crate::init::job_init::controls_namelist_from_bundle(bundle),
            );
            rsp_star_job_controls_after(&mut m, bundle, false, extras)?;
            m.save_old_values();
            rsp_finish_before_evolve(&mut m, job, false, extras)?;
            return Ok(InitRspOutcome::Model(Box::new(m)));
        }
    }

    Ok(InitRspOutcome::NotHandled)
}

fn set_rsp_xyz_from_surface(model: &mut StarModel) -> Result<(), StarError> {
    // `star/private/rsp.f90:259`: `call get_XYZ(s, s% xa(:,1), s% RSP_X, Y, s% RSP_Z)`
    // (`star/private/star_utils.f90:2029-2043`).
    if model.nz == 0 || model.species == 0 {
        return Err(StarError::InvalidInput(format!(
            "set_rsp_xyz_from_surface: expected nz > 0 and species > 0 (got nz={}, species={})",
            model.nz, model.species
        )));
    }
    let catalog = spyres_chem::NuclideCatalog::builtin_ref();
    let xa0 = model.cell_xa(0);
    let (mut x, mut y) = (0.0_f64, 0.0_f64);
    for (&cid, &x_val) in model.chem_id.iter().zip(xa0.iter()) {
        if let Some(iso) = catalog.get_by_id(cid) {
            match iso.name.as_str() {
                "h1" | "h2" => x += x_val,
                "he3" | "he4" => y += x_val,
                _ => {}
            }
        }
    }
    let x = f_min_mesa(f_max_mesa(x, 0.0), 1.0);
    let y = f_min_mesa(f_max_mesa(y, 0.0), 1.0);
    let rsp_z = f_min_mesa(f_max_mesa(1.0 - (x + y), 0.0), 1.0);
    model.with_internal_controls_diff(
        "rsp:rsp_x_z",
        "star/private/rsp.f90",
        |c| {
            c.rsp_x = x;
            c.rsp_z = rsp_z;
        },
    );
    Ok(())
}

/// The module composition of `rsp_eval_eos_and_kap` (`xa`, `X`, `Z`, ...,
/// `star/private/rsp_def.f90:36-46`) that every RSP evaluation reads.
///
/// # Errors
/// [`StarError::InvalidInput`] if `init_for_rsp_eos_and_kap` has not run
/// for this model (no build, load setup or photo carried it).
pub(crate) fn module_chem(
    model: &StarModel,
) -> Result<RspChemCache, StarError> {
    model.aux.rsp.chem.clone().ok_or_else(|| {
        StarError::InvalidInput(String::from(
            "RSP module composition unset: init_for_rsp_eos_and_kap has not \
             run for this model (star/private/rsp_eval_eos_and_kap.f90:54-139)",
        ))
    })
}

/// Completes `rsp_setup_part1`, `begin_calculation`, and `rsp_setup_part2`
/// for a freshly built, loaded `.mod`, or restarted `.photo` `RSP` model
/// (`star/private/rsp.f90:220-334, 817-857`): `rsp_finish_load_model`,
/// then, for a built or loaded model, `model_builder_rsp_tail`. A restart
/// takes `model_builder`'s restart branch, which caps `dt_next` and returns
/// (`star/private/init.f90:899-911`).
///
/// # Errors
/// As `rsp_finish_load_model` and `model_builder_rsp_tail`.
pub fn rsp_setup_model(
    model: &mut StarModel,
    build_flag: bool,
    restart_flag: bool,
) -> Result<(), StarError> {
    rsp_finish_load_model(model, build_flag, restart_flag)?;
    if restart_flag {
        // `star/private/init.f90:910-911`.
        if model.controls.max_years_for_timestep > 0.0 {
            model.dt_next = f_min_mesa(
                model.dt_next,
                SECYER * model.controls.max_years_for_timestep,
            );
        }
    } else {
        model_builder_rsp_tail(model)?;
    }
    Ok(())
}

/// `finish_load_model` for an `RSP` star (`star/private/read_model.f90:69-205`
/// with `RSP_setup_part1` and `RSP_setup_part2`, `star/private/rsp.f90:
/// 220-334`). `build_flag` is `s% job% create_RSP_model`, which selects
/// `rsp_setup_part1`'s branch (`rsp.f90:256`); `restart_flag` is
/// `finish_load_model`'s `restart`.
///
/// # Errors
/// The `rsp_setup_part1` option check, `set_vars`, `get_surf_P_T_kap` and the
/// photo restore.
pub(crate) fn rsp_finish_load_model(
    model: &mut StarModel,
    build_flag: bool,
    restart_flag: bool,
) -> Result<(), StarError> {
    let nz = model.nz;
    finish_load_model_rsp_pre(model, restart_flag)?;
    // `star/private/rsp.f90:239-250`: checked before the restart branch.
    if model.controls.rsp.use_atm_grey_with_kap_for_psurf
        && (model.controls.atm_option != AtmOption::TTau
            || model.controls.atm_t_tau_relation != AtmTTauRelation::Eddington
            || model.controls.atm_t_tau_opacity != AtmTTauOpacity::Iterated)
    {
        return Err(StarError::InvalidInput(String::from(
            "rsp_setup_part1: when RSP_use_atm_grey_with_kap_for_Psurf, must set \
             atm_option = 'T_tau', atm_T_tau_relation = 'Eddington', \
             atm_T_tau_opacity = 'iterated'",
        )));
    }
    if restart_flag {
        // Restart branch of `rsp_setup_part1` (`star/private/rsp.f90:247-250,
        // 296`): the module composition came back with the photo
        // (`restart_rsp_eos_and_kap`), and `rsp_photo_in` stopped map
        // writing (`star/private/rsp_def.f90:433-436`).
        model.aux.rsp.nstart = 2;
        let next_tau = model.aux.rsp.rsp_tau_factor;
    model.with_internal_controls_diff(
        "rsp:tau_factor",
        "star/private/rsp.f90:247-315",
        |c| c.tau_factor = next_tau,
    );
        model.aux.rsp.writing_map = false;
        // The `photo_*` arrays `rsp_photo_in` read (a MESA photo), or, for
        // an in-process snapshot, the state it was taken from.
        let photo = match model.aux.rsp.photo.take() {
            Some(p) => RspPhotoArrays::from_photo_in(p),
            None => RspPhotoArrays::take(model),
        };
        finish_load_model_rsp_set_vars(model)?;
        // `set_vars` sets `s% csound_face` via `micro.f90:94-100`, and
        // `finish_rsp_photo_in` (`star/private/rsp_def.f90:452-482`) restores
        // `photo_csound` into `s% csound` without overwriting `s% csound_face`,
        // so `do_report` (`report.f90:316`) divides by `set_vars`'s
        // `csound_face`.
        let mut csound_face = Vec::with_capacity(nz);
        for k in 0..nz {
            csound_face.push(if k == 0 {
                model.csound[0]
            } else {
                model.face_value_alfa_beta(&model.csound, k)
            });
        }
        // `RSP_setup_part2` with `restart`: `finish_rsp_photo_in`
        // (`star/private/rsp.f90:306-309`).
        photo.restore(model)?;
        finish_load_model_rsp_tail(model, Some(&csound_face))?;
        // Upstream `rsp` steps read `s% time` (`model.time_sec`); sync
        // `RspState`'s copies after photo restore (`rsp_finish_load_model`
        // `.mod` branch :412-413).
        model.aux.rsp.time_sec = model.time_sec;
        model.aux.rsp.time_old_sec = model.time_old_sec;
        return Ok(());
    }

    if !build_flag {
        // `init_allocate(s, s% nz)` (`star/private/rsp.f90:258`).
        crate::rsp::def::check_ibotom(&model.controls.rsp, nz)?;
        set_rsp_xyz_from_surface(model)?;
    }
    // `prev_cycle_run_num_steps = run_num_iters_prev_period =
    // run_num_retries_prev_period = 0; NSTART = 1` (`rsp.f90:252-255`).
    model.aux.rsp.prev_period_counts = [0; 3];
    model.aux.rsp.nstart = 1;
    let dc = RspDerivedConsts::from_config(&model.controls.rsp, nz);
    // A built model keeps the composition `do_rsp_build` set; a loaded one
    // runs `init_for_rsp_eos_and_kap` (`star/private/rsp.f90:259-260`).
    let chem = if build_flag {
        module_chem(model)?
    } else {
        let chem = RspChemCache::from_controls(
            &model.chem_id,
            &model.job,
            &model.controls,
        )?;
        model.aux.rsp.chem = Some(chem.clone());
        chem
    };

    if build_flag {
        model.aux.rsp.rsp_tau_factor = model.controls.tau_factor;
        model.dt_next = model.aux.rsp.rsp_dt;
        model.dt = model.aux.rsp.rsp_dt;
    } else {
        model.aux.rsp.iwork = 0;
        // `ELSTA = s% L(1); RSTA = s% r(1)` (`rsp.f90:263-264`).
        model.aux.rsp.elsta = model.lum[0];
        model.aux.rsp.rsta = model.r[0];
        model.aux.rsp.time_sec = model.time_sec;
        model.aux.rsp.time_old_sec = model.time_old_sec;
        // `star/private/rsp.f90:265-270`.
        model.aux.rsp.rsp_dt = model.dt_next;
        if model.controls.ts_stop.max_timestep > 0.0
            && model.aux.rsp.rsp_dt > model.controls.ts_stop.max_timestep
        {
            model.aux.rsp.rsp_dt = model.controls.ts_stop.max_timestep;
        }
        model.aux.rsp.rsp_tau_factor = model.controls.tau_factor;
        model.aux.rsp.period = model.aux.rsp.rsp_dt
            * (model.controls.rsp_target_steps_per_cycle as f64);
        model.aux.rsp.have_set_velocities = true;
        copy_from_xh_to_rsp(model, &dc)?;
        model.lum_start.fill(0.0);
        model.aux.rsp.psurf_from_atm =
            if model.controls.rsp.use_atm_grey_with_kap_for_psurf {
                let (_ts, ps, _ks, _ta) = get_surf_p_t_kap(
                    model,
                    &chem,
                    model.m[0],
                    model.r[0],
                    model.lum[0],
                    model.controls.rsp.tau_surf_for_atm_grey_with_kap,
                    1.0e-2,
                )?;
                ps
            } else if model.controls.rsp.use_prad_for_psurf {
                CRAD * spyres_math::powi_f90(model.t[0], 4) / 3.0
            } else {
                0.0
            };
    }

    model.aux.rsp.min_dr_div_cs = 1.0e99;
    model.aux.rsp.min_rad_diff_time = 1.0e99;

    {
        let rsp = &mut model.aux.rsp;
        rsp.first = 0;
        rsp.tt1 = 0.0;
        rsp.id_step = 0;
        rsp.inside = 1;
        rsp.ekmax = -10.0e50;
        rsp.ekmin = 10.0e50;
        rsp.ekmaxl = rsp.ekmax;
        rsp.ekdel = rsp.ekmax - rsp.ekmin;
        rsp.lmin = 10.0e10;
        rsp.lmax = -10.0e10;
        rsp.rmax = -dc.sunr;
        rsp.rmin = dc.sunr;
        rsp.vmax = 0.0;
        rsp.grekm = 0.0;
        rsp.grekm_avg_abs = 0.0;
        rsp.grpdv = 0.0;
        rsp.delta_r = 0.0;
        rsp.delta_mag = 0.0;
        rsp.e0 = 0.0;
        rsp.num_periods = 0;
    }
    set_star_vars_rsp(model, &dc)?;
    let mut wk = RspHydWork::from_model(model);
    let mut band = RspHydBand::new(nz);
    init_hyd(model, &chem, &dc, &mut wk, &mut band)?;
    let _rad = calculate_energies(model, &dc, &wk);
    model.aux.rsp.e0 = model.aux.rsp.ede_start;
    calculate_work_integrals(model, &dc, None)?;
    let next_tau = model.aux.rsp.rsp_tau_factor;
    model.with_internal_controls_diff(
        "rsp:tau_factor",
        "star/private/rsp.f90:247-315",
        |c| c.tau_factor = next_tau,
    );

    finish_load_model_rsp_set_vars(model)?;

    finish_after_build_model(model);
    copy_results(model, &dc)?;
    // `call set_Teff(s, ierr)` (`star/private/rsp.f90:317`): with `RSP_flag`,
    // `set_Teff_info_for_eqns` sets `T_surf = T(1)`, `P_surf = Peos(1)` and
    // `Teff` from `set_phot_info` (`star/private/hydro_vars.f90:412-433`).
    crate::hydro::brunt_surf::eval_surf_bc(model)?;
    // `TEFF = s% Teff` (`rsp.f90:323`).
    model.aux.rsp.teff_rsp = model.teff;
    // `star/private/rsp.f90:322-326` (no guard on the step count).
    if model.aux.rsp.period > 0.0 {
        model.aux.rsp.rsp_dt = model.aux.rsp.period
            / (model.controls.rsp_target_steps_per_cycle as f64);
        model.dt_next =
            model.aux.rsp.rsp_dt * model.controls.rsp.initial_dt_factor;
        model.dt = model.dt_next;
    }
    if model.controls.rsp.use_other_rsp_build_model
        && model.controls.rsp.set_psurf_to_multiple_of_initial_p1 > 0.0
    {
        let peos1 = model.pgas[0] + model.prad[0];
        let next_psurf =
            peos1 * model.controls.rsp.set_psurf_to_multiple_of_initial_p1;
        model.with_internal_controls_diff(
            "rsp:psurf",
            "star/private/rsp.f90",
            |c| c.rsp.psurf = next_psurf,
        );
    }

    finish_load_model_rsp_tail(model, None)
}

/// The part of `model_builder` after `finish_load_model` for a built or
/// loaded `RSP` star (`star/private/init.f90:1052-1063`): the
/// `max_years_for_timestep` cap, `set_phase_of_evolution`, and
/// `rsp_total_energy_integrals` into `s% total_energy`, for built and loaded
/// models alike. `calculate_energies` also moves `EDE_start` and the
/// `EKMAX`/`EKMIN` extremes (`star/private/rsp_step.f90:568-571`), so the call
/// is made even where the total is already known.
///
/// # Errors
/// `set_phase_of_evolution`'s checks.
pub(crate) fn model_builder_rsp_tail(
    model: &mut StarModel,
) -> Result<(), StarError> {
    // `star/private/init.f90:1052-1053`: caps `dt_next` only. The reference
    // object computes `secyer*max_years` first and then `minsd dt_next` into
    // it (`star/make/init.o:0x8f0`), so a NaN `dt_next` comes through.
    if model.controls.max_years_for_timestep > 0.0 {
        model.dt_next = f_min_mesa(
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
    // `if (s% RSP_flag) call rsp_total_energy_integrals(...)`
    // (`init.f90:1056-1063`).
    let (etot, _) = rsp_total_energy_integrals(model);
    model.aux.total_energy = etot;
    model.aux.rsp.total_energy_old = etot;
    model.aux.step_hist.total_energy_old = etot;
    Ok(())
}

/// Evaluates `(total_energy, total_radiation)` on `model` (`star/private/rsp.f90:943-960`).
#[must_use]
pub fn rsp_total_energy_integrals(model: &mut StarModel) -> (f64, f64) {
    let dc = RspDerivedConsts::from_config(&model.controls.rsp, model.nz);
    let wk = RspHydWork::from_model(model);
    let total_radiation = calculate_energies(model, &dc, &wk);
    (model.aux.rsp.etot, total_radiation)
}

/// Executes one complete `RSP` nonlinear timestep with no custom hooks
/// (`rsp_one_step` in `star/private/rsp.f90:405-496`).
///
/// # Errors
/// Returns [`StarError`] if linear analysis, hydro iteration, or a required
/// `other_*` hook fails.
pub fn rsp_one_step(
    model: &mut StarModel,
    log_dir: Option<&Path>,
) -> Result<(usize, usize), StarError> {
    let mut extras = DefaultStarExtras;
    rsp_one_step_with_extras(model, log_dir, &mut extras)
}

/// Executes one complete `RSP` nonlinear timestep with [`StarExtras`] hooks
/// (`rsp_one_step` in `star/private/rsp.f90:405-496`).
///
/// # Errors
/// Returns [`StarError`] if linear analysis, hydro iteration, or a required
/// `other_rsp_linear_analysis` hook fails.
pub fn rsp_one_step_with_extras(
    model: &mut StarModel,
    log_dir: Option<&Path>,
    extras: &mut dyn StarExtras,
) -> Result<(usize, usize), StarError> {
    let nz = model.nz;
    let dc = RspDerivedConsts::from_config(&model.controls.rsp, nz);
    let chem = module_chem(model)?;

    model.aux.rsp.just_set_velocities = false;
    if !model.aux.rsp.have_set_velocities {
        // `star/private/rsp.f90:432-433` (the `hse_err` scan above it only prints).
        model.aux.step_hist.need_to_save_profiles_now = true;
        model.aux.rsp.just_set_velocities = true;
        if model.controls.rsp.use_other_rsp_linear_analysis {
            // `star/private/rsp.f90:441-457`: `gradT_sub_grada`, `gradT`,
            // `abar`, `zbar`, `X`, `Z` and `xa` from the module composition
            // before `do_brunt_N2` (upstream sets no `Y` here).
            for k in 0..nz {
                let yf = model.aux.rsp.y_face_rsp[k];
                model.aux.mixing.gradt_sub_grada[k] = yf;
                if k > 0 {
                    model.gradt[k] =
                        yf + 0.5 * (model.grada[k - 1] + model.grada[k]);
                }
                model.abar[k] = chem.abar;
                model.zbar[k] = chem.zbar;
                model.xh_mass[k] = chem.x;
                model.z_mass[k] = chem.z;
                model.cell_xa_mut(k).copy_from_slice(&chem.xa);
            }
            model.gradt[0] = model.gradt[1];
            model.with_internal_controls_diff(
                "rsp:calculate_brunt_n2",
                "star/private/rsp.f90",
                |c| c.calculate_brunt_n2 = true,
            );
            crate::hydro::brunt_surf::do_brunt_n2(model)?;
            if !extras.other_rsp_linear_analysis(model, &chem, log_dir)? {
                crate::rsp::unwired::null_other_rsp_linear_analysis(0, false)?;
            }
            model.aux.rsp.have_set_velocities = true;
        } else {
            get_lina_info(model, &chem, &dc, log_dir)?;
        }
        // `star/private/rsp.f90:470-472`.
        model.aux.rsp.period_lin = model.aux.rsp.period;
        model.aux.rsp.rsp_dt = model.aux.rsp.period
            / (model.controls.rsp_target_steps_per_cycle as f64);
        model.dt = model.aux.rsp.rsp_dt;
        // `star/private/rsp.f90:473-475`: only the `_old` value is reset.
        model.aux.step_hist.cumulative_energy_error_old = 0.0;
        model.aux.rsp.time_sec = 0.0;
        model.aux.rsp.time_old_sec = 0.0;
        // `star/private/rsp.f90:477`.
        model.aux.step_hist.need_to_save_profiles_now = true;
        set_random_velocities(model)?;
    }

    // `s% do_history_file = s% RSP_have_set_velocities` (`star/private/rsp.f90:483`).
    let have_vel = model.aux.rsp.have_set_velocities;
    model.with_internal_controls_diff(
        "rsp:do_history_file:l483",
        "star/private/rsp.f90:483",
        |c| c.output.do_history_file = have_vel,
    );
    if model.controls.rsp.max_dt > 0.0 && model.dt > model.controls.rsp.max_dt {
        model.dt = model.controls.rsp.max_dt;
    }

    let counts = do1_step(model, &chem, &dc, log_dir)?;
    copy_results(model, &dc)?;
    rsp_set_teff(model);
    Ok(counts)
}

fn do1_step(
    model: &mut StarModel,
    chem: &RspChemCache,
    dc: &RspDerivedConsts,
    log_dir: Option<&Path>,
) -> Result<(usize, usize), StarError> {
    let nz = model.nz;
    model.aux.rsp.id_step += 1;

    // `star/private/rsp.f90:650-654`: `s% max_timestep_factor` and
    // `s% max_timestep` are the general `&controls` values.
    let mut target_dt = f_min_mesa(
        model.aux.rsp.period
            / (model.controls.rsp_target_steps_per_cycle as f64),
        model.dt * model.controls.ts_stop.max_timestep_factor,
    );
    if model.controls.rsp.max_dt > 0.0 {
        target_dt = f_min_mesa(target_dt, model.controls.rsp.max_dt);
    }
    if model.controls.ts_stop.max_timestep > 0.0 {
        target_dt = f_min_mesa(target_dt, model.controls.ts_stop.max_timestep);
    }
    model.dt = target_dt;
    // `star/private/rsp.f90:657-664`: `is_bad(s% dt)` -> `mesa_error('do1_step 1')`.
    if spyres_utils::is_bad(model.dt) {
        return Err(StarError::InvalidInput(format!(
            "RSP do1_step 1: bad dt={} (rsp_period={}, RSP_target_steps_per_cycle={})",
            model.dt,
            model.aux.rsp.period,
            model.controls.rsp_target_steps_per_cycle
        )));
    }

    let max_dt = model.aux.rsp.min_dr_div_cs
        * model.controls.rsp.max_dt_times_min_dr_div_cs;
    if model.dt > max_dt {
        // `star/private/rsp.f90:681`.
        if model.controls.stop_for_bad_nums {
            return Err(StarError::InvalidInput(format!(
                "RSP do1_step 1: dt={} exceeds RSP_max_dt_times_min_dr_div_cs limit {max_dt} \
                 with stop_for_bad_nums",
                model.dt
            )));
        }
        model.dt = max_dt;
    }
    // `star/private/rsp.f90:685`: only `s% force_timestep` overrides.
    if model.controls.ts_stop.force_timestep > 0.0 {
        model.dt = model.controls.ts_stop.force_timestep;
    }
    // `star/private/rsp.f90:687`.
    if spyres_utils::is_bad(model.dt) || model.dt <= 0.0 {
        return Err(StarError::InvalidInput(format!(
            "RSP do1_step non-positive dt={}",
            model.dt
        )));
    }

    let mut wk = RspHydWork::from_model(model);
    let mut band = RspHydBand::new(nz);
    let counts = hyd(model, chem, dc, &mut wk, &mut band)?;

    model.aux.rsp.time_sec = model.aux.rsp.time_old_sec + model.dt;
    model.aux.rsp.rsp_dt = model.dt;

    let mut min_dr_cs = 1.0e99_f64;
    // `i_min_dr_div_cs = -1` (`rsp.f90:704`).
    let mut i_min_dr = -1_i32;
    let mut r_00 = model.r_center;
    for i in 1..=nz {
        let k0 = nz - i;
        let r_in = r_00;
        r_00 = model.r[k0];
        if model.v[k0].abs() / model.csound[k0]
            < model.controls.rsp.v_div_cs_threshold_for_dt_limit
        {
            continue;
        }
        let dr_cs = (r_00 - r_in) / model.csound[k0];
        if dr_cs < min_dr_cs {
            min_dr_cs = dr_cs;
            i_min_dr = i32::try_from(i).unwrap_or(i32::MAX);
        }
    }
    model.aux.rsp.min_dr_div_cs = min_dr_cs;
    model.aux.rsp.i_min_dr_div_cs = i_min_dr;

    model.aux.rsp.min_rad_diff_time = 1.0e99;
    model.aux.rsp.i_min_rad_diff_time = -1;
    if model.controls.rsp.max_dt_times_min_rad_diff_time > 0.0 {
        let mut min_dt = 1.0e99_f64;
        // `k_min_dt = -1` (`rsp.f90:741`).
        let mut k_min_dt = -1_i64;
        for k0 in 0..nz {
            // `star/private/rsp.f90:739`: `l = s% V(k)/s% opacity(k)`. Fortran
            // is case-insensitive, so `s% V` is the velocity `s% v`, not the
            // specific volume `s% Vol` the comment intends (#169).
            let mfp = model.v[k0] / model.opacity[k0];
            let diff = CLIGHT * mfp / 3.0;
            let dr = if k0 + 1 < nz {
                model.r[k0] - model.r[k0 + 1]
            } else {
                model.r[k0] - model.r_center
            };
            let dt_cell =
                dr * dr / diff * (1.0 + model.pgas[k0] / model.prad[k0]);
            if dt_cell < min_dt {
                min_dt = dt_cell;
                k_min_dt = (k0 + 1) as i64;
            }
        }
        model.aux.rsp.min_rad_diff_time = min_dt;
        // `i_min_rad_diff_time = NZN-k_min_dt+1` (`rsp.f90:758`).
        model.aux.rsp.i_min_rad_diff_time =
            i32::try_from(nz as i64 - k_min_dt + 1).unwrap_or(i32::MAX);
    }

    calculate_work_integrals(model, dc, log_dir)?;
    let _rad = calculate_energies(model, dc, &wk);
    gather_pulse_statistics(model, dc)?;
    if model.controls.rsp_max_num_periods >= 0
        && (model.aux.rsp.num_periods as isize)
            >= model.controls.rsp_max_num_periods
    {
        get_grpdv(model, dc);
    }
    Ok(counts)
}

fn get_lina_info(
    model: &mut StarModel,
    chem: &RspChemCache,
    dc: &RspDerivedConsts,
    log_dir: Option<&Path>,
) -> Result<(), StarError> {
    if model.controls.rsp.kick_vsurf_km_per_sec == 0.0 {
        return Ok(());
    }
    let nzn = model.nz;
    let mut grid = RspEnvGrid::new(nzn);
    grid.m[0] = model.m_center;
    grid.r[0] = model.r_center;
    for i in 1..=nzn {
        let k0 = nzn - i;
        grid.m[i] = model.m[k0];
        grid.dm[i] = model.dm[k0];
        grid.dm_bar[i] = model.dm_bar[k0];
        grid.r[i] = model.r[k0];
        grid.vol[i] = model.aux.rsp.vol_rsp[k0];
        grid.t[i] = model.t[k0];
        grid.et[i] = model.aux.rsp.et_rsp[k0];
        grid.lr[i] = 4.0
            * PI
            * spyres_math::pow2(model.r[k0])
            * model.aux.rsp.fr_rsp[k0];
    }
    let nmodes = model.controls.rsp.nmodes;
    // `VEL` is `allocate(VEL(sz,15))` without initialization
    // (`star/private/rsp.f90:357-358`), and `do_LINA` writes only its first
    // `NMODES` columns, so `vel(i,2)` and `vel(i,3)` at `:394-395` read
    // unset memory when `NMODES < 3` (#169).
    if nmodes < 3 {
        return Err(StarError::InvalidInput(format!(
            "get_LINA_info: RSP_nmodes = {nmodes} < 3 leaves VEL(:,{}:3) unset before \
             the velocity kick reads it (undefined upstream, #169)",
            nmodes + 1
        )));
    }
    let l_surf = model.controls.rsp_l * dc.sunl;
    let lina = do_lina(model, chem, dc, &grid, l_surf, nmodes, log_dir)?;
    // `s% rsp_LINA_periods(1:NMODES)` (`star/private/rsp.f90:375-376`); the
    // port keeps the first three, the only ones read later (history columns
    // and `star/private/rsp_def.f90:389`).
    for m in 0..3 {
        model.aux.rsp.lina_periods[m] = lina.periods_sec[m];
        model.aux.rsp.lina_growth_rates[m] = lina.growth_rates[m];
    }
    let mode_idx = model.controls.rsp.mode_for_setting_periodlin;
    // `star/private/rsp.f90:387-388`: an index past `NMODES` reads an entry
    // `do_LINA` did not set this call (#169).
    model.aux.rsp.period =
        lina.periods_sec.get(mode_idx).copied().ok_or_else(|| {
            StarError::InvalidInput(format!(
                "get_LINA_info: RSP_mode_for_setting_PERIODLIN+1 = {} > RSP_nmodes = {nmodes} \
                 reads an unset rsp_LINA_periods entry (undefined upstream, #169)",
                mode_idx + 1
            ))
        })?;

    let amix1 = model.controls.rsp.fraction_1st_overtone;
    let amix2 = model.controls.rsp.fraction_2nd_overtone;
    let kick = 1.0e5 * model.controls.rsp.kick_vsurf_km_per_sec;
    model.v_center = 0.0;
    for i in 1..=nzn {
        let (v0, v1, v2) = (
            lina.vel_modes[0][i],
            lina.vel_modes[1][i],
            lina.vel_modes[2][i],
        );
        model.v[nzn - i] =
            kick * ((1.0 - amix1 - amix2) * v0 + amix1 * v1 + amix2 * v2);
    }
    model.aux.rsp.have_set_velocities = true;
    Ok(())
}

/// The part of `finish_load_model` before `RSP_setup_part1`
/// (`star/private/read_model.f90:84-147`): mesh quantities from `dq`
/// (`set_qs`, `set_m_and_dm`, `set_m_grav_and_grav`, `set_dm_bar`),
/// `reset_epsnuc_vectors`, the rotation set-up and the cleared vectors.
fn finish_load_model_rsp_pre(
    model: &mut StarModel,
    restart: bool,
) -> Result<(), StarError> {
    let nz = model.nz;
    model.brunt_b.fill(0.0);
    model.set_qs()?;
    model.set_m_and_dm();
    model.set_m_grav_and_grav()?;
    model.set_dm_bar();
    crate::init::load_model::reset_epsnuc_vectors(model);
    // `read_model.f90:102-129`.
    if model.controls.rotation_flag {
        if model.aux.have_j_rot {
            crate::hydro::rotation::use_xh_to_update_i_rot(model);
            for k in 0..nz {
                model.omega[k] = model.j_rot[k] / model.aux.i_rot[k];
            }
        } else {
            crate::hydro::rotation::use_xh_to_update_i_rot_and_j_rot(model);
        }
        model.pack_xh();
    }
    // `read_model.f90:131-147`.
    model.d_mix.fill(0.0);
    model.aux.mixing.adjust_mlt_gradt_fraction.fill(-1.0);
    model.eps_mdot.fill(0.0);
    model.aux.mixing.dvc_dt_tdc.fill(0.0);
    model.eps_grav_ad.fill(
        <crate::state::star_ad::StarAdOrder1 as crate::state::star_ad::StarAdExt>::ZERO,
    );
    model.aux.ergs_error.fill(0.0);
    if !restart {
        model.aux.st_start.have_st_start_info = false;
    }
    if model.controls.do_element_diffusion {
        model.aux.edv.fill(0.0);
    }
    if model.controls.u_flag {
        model.aux.u_face_ad.fill(
            <crate::state::star_ad::StarAdOrder1 as crate::state::star_ad::StarAdExt>::ZERO,
        );
        model.aux.p_face_ad.fill(
            <crate::state::star_ad::StarAdOrder1 as crate::state::star_ad::StarAdExt>::ZERO,
        );
    }
    model.aux.flux_limit_r.fill(0.0);
    model.aux.flux_limit_lambda.fill(0.0);
    Ok(())
}

/// `set_vars` between `RSP_setup_part1` and `RSP_setup_part2` in
/// `finish_load_model` (`star/private/read_model.f90:153-173`), for loads,
/// builds and photo restarts alike.
fn finish_load_model_rsp_set_vars(
    model: &mut StarModel,
) -> Result<(), StarError> {
    if !model.aux.have_mlt_vc {
        model.aux.okay_to_set_mlt_vc = true;
    }
    model.aux.doing_finish_load_model = true;
    let set_vars_res = crate::hydro::vars::set_vars(model);
    model.aux.doing_finish_load_model = false;
    set_vars_res?;
    if model.controls.rotation_flag {
        model.aux.step_hist.total_angular_momentum =
            Some(crate::hydro::rotation::total_angular_momentum(model));
    }
    Ok(())
}

/// Tail of `finish_load_model` after `RSP_setup_part2`
/// (`star/private/read_model.f90:184-203`).
fn finish_load_model_rsp_tail(
    model: &mut StarModel,
    restart_csound_face: Option<&[f64]>,
) -> Result<(), StarError> {
    model.aux.doing_finish_load_model = true;
    let finish_post = (|| -> Result<(), StarError> {
        if model.controls.calculate_brunt_b {
            crate::hydro::brunt_surf::do_brunt_b(model)?;
        }
        if model.controls.calculate_brunt_n2 {
            crate::hydro::brunt_surf::do_brunt_n2(model)?;
        }
        crate::evolve::support::do_report_rotation_info(model);
        crate::evolve::support::do_report_age(model);
        // `do_report` (`star/private/read_model.f90:198`): report summaries
        // (`star/private/report.f90:177, 260, 276-325`; `#1727`), then
        // `set_phot_info` (`star/private/report.f90:327`), then
        // `get_core_info` (`star/private/report.f90:906`).
        crate::io::report::do_report_summaries_with_face(
            model,
            restart_csound_face,
        )?;
        crate::io::report::set_phot_info(model);
        crate::state::core_boundaries::store_report_core_info(model);
        Ok(())
    })();
    model.aux.doing_finish_load_model = false;
    finish_post
}

/// The `photo_*` arrays `rsp_photo_in` reads and `finish_rsp_photo_in`
/// copies back after `set_vars` (`star/private/rsp_def.f90:452-482`).
struct RspPhotoArrays {
    t: Vec<f64>,
    pgas: Vec<f64>,
    prad: Vec<f64>,
    egas: Vec<f64>,
    erad: Vec<f64>,
    opacity: Vec<f64>,
    csound: Vec<f64>,
    cp: Vec<f64>,
    qq: Vec<f64>,
    r: Vec<f64>,
    vol: Vec<f64>,
    et: Vec<f64>,
    v: Vec<f64>,
    m: Vec<f64>,
    dm: Vec<f64>,
    dm_bar: Vec<f64>,
}

impl RspPhotoArrays {
    /// The arrays a MESA photo held (`rsp_photo_in`,
    /// `star/private/rsp_def.f90:418-421`); `RSP_w` is kept as
    /// `RSP_Et = w**2`, the form `SPYRES` stores.
    fn from_photo_in(p: crate::rsp::def::RspPhotoIn) -> Self {
        Self {
            t: p.t,
            pgas: p.pgas,
            prad: p.prad,
            egas: p.egas,
            erad: p.erad,
            opacity: p.opacity,
            csound: p.csound,
            cp: p.cp,
            qq: p.qq,
            r: p.r,
            vol: p.vol,
            et: p.w.iter().map(|w| w * w).collect(),
            v: p.v,
            m: p.m,
            dm: p.dm,
            dm_bar: p.dm_bar,
        }
    }

    fn take(model: &StarModel) -> Self {
        let n = model.nz;
        let rsp = &model.aux.rsp;
        Self {
            t: model.t[..n].to_vec(),
            pgas: model.pgas[..n].to_vec(),
            prad: model.prad[..n].to_vec(),
            egas: rsp.egas_rsp[..n].to_vec(),
            erad: rsp.erad_rsp[..n].to_vec(),
            opacity: model.opacity[..n].to_vec(),
            csound: model.csound[..n].to_vec(),
            cp: model.cp[..n].to_vec(),
            qq: rsp.qq_rsp[..n].to_vec(),
            r: model.r[..n].to_vec(),
            vol: rsp.vol_rsp[..n].to_vec(),
            et: rsp.et_rsp[..n].to_vec(),
            v: model.v[..n].to_vec(),
            m: model.m[..n].to_vec(),
            dm: model.dm[..n].to_vec(),
            dm_bar: model.dm_bar[..n].to_vec(),
        }
    }

    /// `finish_rsp_photo_in` (`star/private/rsp_def.f90:452-482`): the
    /// restored arrays, `Peos = Pgas + Prad`, then `set_rmid(s, 1, NZN)`.
    fn restore(self, model: &mut StarModel) -> Result<(), StarError> {
        let n = model.nz;
        model.t[..n].copy_from_slice(&self.t);
        model.pgas[..n].copy_from_slice(&self.pgas);
        model.prad[..n].copy_from_slice(&self.prad);
        for k in 0..n {
            model.peos[k] = model.pgas[k] + model.prad[k];
        }
        model.aux.rsp.egas_rsp[..n].copy_from_slice(&self.egas);
        model.aux.rsp.erad_rsp[..n].copy_from_slice(&self.erad);
        model.opacity[..n].copy_from_slice(&self.opacity);
        model.csound[..n].copy_from_slice(&self.csound);
        model.cp[..n].copy_from_slice(&self.cp);
        model.aux.rsp.qq_rsp[..n].copy_from_slice(&self.qq);
        model.r[..n].copy_from_slice(&self.r);
        model.aux.rsp.vol_rsp[..n].copy_from_slice(&self.vol);
        model.aux.rsp.et_rsp[..n].copy_from_slice(&self.et);
        model.v[..n].copy_from_slice(&self.v);
        model.m[..n].copy_from_slice(&self.m);
        model.dm[..n].copy_from_slice(&self.dm);
        model.dm_bar[..n].copy_from_slice(&self.dm_bar);
        model.set_rmid()
    }
}

/// `set_random_velocities` (`star/private/rsp.f90:204-217`).
///
/// # Errors
/// Returns [`StarError`] if the generator's restored indices are invalid.
pub(crate) fn set_random_velocities(
    model: &mut StarModel,
) -> Result<(), StarError> {
    let nzn = model.nz;
    let (avel, arnd) = (model.controls.rsp.avel, model.controls.rsp.arnd);
    if avel != 0.0 || arnd != 0.0 {
        for i in 1..=nzn {
            let k0 = nzn - i;
            let rv = model.aux.rsp.rng.next_f64()?;
            model.v[k0] += 1.0e5 * (i as f64) / (nzn as f64)
                * (avel + arnd * (2.0 * rv - 1.0));
        }
        model.aux.rsp.have_set_velocities = true;
    }
    Ok(())
}

/// Executes post-step 3D map output and history file switching when
/// `RSP_write_map` is enabled (`add_to_map` and `read_map_specs` in
/// `star/private/rsp.f90:493-637`).
///
/// Matches MESA upstream by reading `model`'s stored `extra_profile_col_*`
/// fields (populated only when `pgstar_flag = true`,
/// `star/private/pgstar_full.f90:1395-1409`), rather than evaluating
/// `extras.extra_profile_columns` freshly.
///
/// # Errors
/// Returns [`StarError`] if `RSP_map_columns_filename` cannot be opened or
/// parsed, or map file I/O fails.
pub fn rsp_after_step_map(
    model: &mut StarModel,
    case_dir: &Path,
    log_dir: Option<&Path>,
    _extras: &dyn StarExtras,
) -> Result<(), StarError> {
    if !model.controls.rsp_flag || !model.controls.rsp.write_map {
        return Ok(());
    }
    let npch1 = model.controls.rsp.map_first_period;
    let npch2 = model.controls.rsp.map_last_period;
    let ip = model.aux.rsp.num_periods as isize;

    if ip + 1 >= npch1 && ip < npch2 {
        let extra_cols: Vec<(String, Vec<f64>)> = model
            .extra_profile_col_names()
            .iter()
            .zip(model.extra_profile_col_vals().iter())
            .map(|(name, vals)| (name.clone(), vals.clone()))
            .collect();
        let extra_names: Vec<&str> =
            extra_cols.iter().map(|(name, _)| name.trim()).collect();

        let col_specs = if model.aux.rsp.writing_map {
            resolve_rsp_map_column_names(
                &model.aux.rsp.map_col_names,
                &extra_names,
            )?
        } else {
            let cols_filename =
                match model.controls.rsp.map_columns_filename.trim() {
                    "" => "map_columns.list",
                    s => s,
                };
            let cols_path = if Path::new(cols_filename).is_absolute() {
                PathBuf::from(cols_filename)
            } else {
                case_dir.join(cols_filename)
            };
            let text = fs::read_to_string(&cols_path).map_err(|e| {
                StarError::IoError(format!(
                    "failed to open {}: {e}",
                    cols_path.display()
                ))
            })?;
            let (col_names, col_specs) =
                parse_rsp_map_columns(&text, cols_filename, &extra_names)?;
            if model.controls.rsp.map_filename.trim().is_empty() {
                model.with_internal_controls_diff(
                    "rsp:map_filename",
                    "star/private/rsp.f90",
                    |c| c.rsp.map_filename = String::from("map.data"),
                );
            }
            // `s% star_history_name = s% RSP_map_history_filename`
            // (`star/private/rsp.f90:535`), with no check on its value.
            let hist_name = model
                .controls
                .rsp
                .map_history_filename
                .trim_end()
                .to_owned();
            let hdr = format_rsp_map_header(&col_names);
            if let Some(dir) = log_dir {
                fs::create_dir_all(dir).map_err(|e| {
                    StarError::IoError(format!(
                        "failed to create {}: {e}",
                        dir.display()
                    ))
                })?;
                let map_path = dir.join(model.controls.rsp.map_filename.trim());
                fs::write(&map_path, hdr.as_bytes()).map_err(|e| {
                    StarError::IoError(format!(
                        "failed to write {}: {e}",
                        map_path.display()
                    ))
                })?;
            }
            model.aux.rsp.map_col_names = col_names;
            model.aux.rsp.writing_map = true;
            model.aux.rsp.done_writing_map = false;
            model.with_internal_controls_diff(
                "rsp:map_history_name:l535",
                "star/private/rsp.f90:535",
                |c| {
                    c.output.need_to_set_history_names_etc = true;
                    c.output.star_history_name = hist_name;
                },
            );
            model.aux.rsp.fase0 = model.aux.rsp.time_sec;
            col_specs
        };

        // `star/private/rsp.f90:538` (no guard on `rsp_period`).
        let phase = (model.aux.rsp.time_sec - model.aux.rsp.fase0)
            / model.aux.rsp.period;
        let ibotom =
            RspDerivedConsts::from_config(&model.controls.rsp, model.nz).ibotom;
        let rows = format_rsp_map_rows(
            model,
            &col_specs,
            &extra_cols,
            model.controls.rsp.map_zone_interval,
            ibotom,
            phase,
        )?;
        if !rows.is_empty() {
            if let Some(dir) = log_dir {
                let map_path = dir.join(model.controls.rsp.map_filename.trim());
                let mut f = OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&map_path)
                    .map_err(|e| {
                        StarError::IoError(format!(
                            "failed to open {}: {e}",
                            map_path.display()
                        ))
                    })?;
                f.write_all(rows.as_bytes()).map_err(|e| {
                    StarError::IoError(format!(
                        "failed to write {}: {e}",
                        map_path.display()
                    ))
                })?;
                f.flush().map_err(|e| {
                    StarError::IoError(format!(
                        "failed to flush {}: {e}",
                        map_path.display()
                    ))
                })?;
            }
        }
    }

    if ip == npch2 && !model.aux.rsp.done_writing_map {
        model.aux.rsp.done_writing_map = true;
    }
    Ok(())
}

#[cfg(test)]
#[path = "../unit_tests/inline/rsp_driver.rs"]
mod tests;
