// SPDX-License-Identifier: GPL-3.0-or-later
//! Saved `.mod` resolution/loading and `&star_job` pre-evolution relaxation
//! dispatchers (`star/private/read_model.f90` and `star/private/relax.f90`).

use std::fs;
use std::path::Path;

use spyres_const::M_SUN;

use crate::controls::error_layout::{
    AtmOption, AtmTTauOpacity, AtmTTauRelation,
};
use crate::controls::{StarControls, StarError, StarJobControls, VarLayout};
use crate::hydro::vars::set_hydro_vars;
use crate::init::relax_driver::{
    do_relax_num_steps, do_relax_to_radiative_core,
};
use crate::init::relax_entropy::{
    do_relax_entropy, parse_angular_momentum_profile_str,
    parse_entropy_profile_str, RelaxEntropyTarget,
};
use crate::init::relax_mass_comp::{
    do_relax_angular_momentum, do_relax_composition, do_relax_mass,
    do_relax_mass_scale, RelaxAngularMomentumConfig,
};
use crate::inlist::runner::StarExtras;
use crate::io::model_io::{
    read_mod_str_with_dir, read_mod_str_with_net_hook, ModNetSetupHook,
};
use crate::state::model::StarModel;

/// Resolves a `.mod` model file path against `case_dir`.
pub(crate) fn resolve_model_path(
    case_dir: &Path,
    model_name: &str,
) -> Option<std::path::PathBuf> {
    let direct = case_dir.join(model_name);
    if direct.exists() {
        return Some(direct);
    }
    if let Some(fname) = Path::new(model_name).file_name() {
        let local_fname = case_dir.join(fname);
        if local_fname.exists() {
            return Some(local_fname);
        }
    }
    None
}

/// Loads `model_name` from `case_dir`, failing loudly if missing, unreadable,
/// or malformed.
pub(super) fn load_saved_mod(
    case_dir: &Path,
    model_name: &str,
    controls: StarControls,
    job: StarJobControls,
) -> Result<StarModel, StarError> {
    load_saved_mod_with_net_hook(case_dir, model_name, controls, job, None)
}

/// [`load_saved_mod`] invoking an optional upstream `set_net` hook at
/// `star/private/read_model.f90:381`.
pub(super) fn load_saved_mod_with_net_hook(
    case_dir: &Path,
    model_name: &str,
    controls: StarControls,
    job: StarJobControls,
    net_hook: Option<ModNetSetupHook<'_>>,
) -> Result<StarModel, StarError> {
    let trimmed = model_name.trim();
    if trimmed.is_empty() {
        return Err(StarError::InvalidInput(String::from(
            "load_saved_model = true requires a non-empty load_model_filename",
        )));
    }
    let mod_path = resolve_model_path(case_dir, trimmed).ok_or_else(|| {
        StarError::IoError(format!(
            "missing saved model '{trimmed}' in '{}'",
            case_dir.display()
        ))
    })?;
    let text = fs::read_to_string(&mod_path).map_err(|e| {
        StarError::IoError(format!(
            "failed to read saved model {}: {e}",
            mod_path.display()
        ))
    })?;
    if let Some(hook) = net_hook {
        read_mod_str_with_net_hook(
            &text,
            controls,
            job,
            Some(case_dir),
            Some(hook),
            false,
        )
    } else {
        read_mod_str_with_dir(&text, controls, job, Some(case_dir))
    }
}

/// Clears nuclear energy generation rates and abundance derivatives before
/// `set_vars` (`reset_epsnuc_vectors`, `star/private/star_utils.f90:1544-1560`).
pub(crate) fn reset_epsnuc_vectors(model: &mut StarModel) {
    model.eps_nuc.fill(0.0);
    model
        .aux
        .eps_nuc_categories
        .fill([0.0; spyres_chem::NUM_CATEGORIES]);
    model.dxdt_nuc.fill(0.0);
    model.eps_nuc_neu_total.fill(0.0);
}

/// Runs `do_brunt_b`, `do_brunt_n2`, and `do_report` scalars while
/// `doing_finish_load_model = true` (`read_model.f90:184-203`), always
/// clearing the flag before returning.
fn finish_load_model_brunt_and_report(
    model: &mut StarModel,
) -> Result<(), StarError> {
    if model.controls.calculate_brunt_b {
        crate::hydro::brunt_surf::do_brunt_b(model)?;
    }
    if model.controls.calculate_brunt_n2 {
        crate::hydro::brunt_surf::do_brunt_n2(model)?;
    }
    crate::evolve::support::do_report_rotation_info(model);
    crate::evolve::support::do_report_age(model);
    crate::io::report::do_report_summaries(model)?;
    crate::io::report::set_phot_info(model);
    // `get_core_info` (`star/private/report.f90:906`).
    crate::state::core_boundaries::store_report_core_info(model);
    Ok(())
}

/// Clears `extra_heat` (`star/private/init.f90:1042-1044`) and runs
/// `finish_load_model` (`star/private/read_model.f90:69-205`) with
/// `DefaultStarExtras` on a standalone model built outside `init::job_init`
/// (such as Python `StarModel.from_zams` and `StarModel.from_pre_ms`).
///
/// Leaving this out of [`crate::load_zams_model`] and
/// [`crate::build_pre_ms_model`] keeps `init::job_init` running
/// `finish_load_model` (`set_vars`, `doing_finish_load_model = .true.`,
/// `okay_to_set_mlt_vc = .true.`, `do_report`) exactly once on the job path.
/// The post-`finish_load_model` `model_builder` tail
/// (`star/private/init.f90:1052-1075`: `max_years_for_timestep` cap,
/// `set_phase_of_evolution`, total-energy integrals) is intentionally omitted.
///
/// # Errors
/// Propagates `finish_load_model` (`set_vars`, `RSP`, `Brunt`, and report)
/// errors.
pub fn finish_load_model_standalone(
    model: &mut StarModel,
) -> Result<(), StarError> {
    crate::init::job_init::zero_extra_heat(model);
    finish_load_model(model, &mut crate::inlist::runner::DefaultStarExtras)
}

/// `finish_load_model` (`star/private/read_model.f90:69-205`) for a model
/// read from a `.mod` file (`restart = .false.`).
///
/// Mesh quantities (`set_qs`, `set_m_and_dm`, `set_m_grav_and_grav`,
/// `set_dm_bar`, the last inside `set_m_and_dm`; `dm_bar` depends only on
/// `dm`, which `set_m_grav_and_grav` leaves alone) come from
/// `sync_mesh_and_pack`, and the scratch/aux vectors
/// at `read_model.f90:88, 98, 133-147, 157-159` are reset explicitly before
/// `set_vars` so both fresh loads and `do_remove_center` start cleanly.
///
/// # Errors
/// Propagates `set_vars`, `set_viscosity_vars_TDC`, brunt and `RSP` setup
/// errors.
pub(crate) fn finish_load_model(
    model: &mut StarModel,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    finish_load_model_for(model, false, extras)
}

/// `finish_load_model(s, restart, ierr)` (`star/private/read_model.f90:
/// 69-205`); [`finish_load_model`] is the `restart = .false.` call. A photo
/// restart keeps the `have_ST_start_info` the photo restored
/// (`read_model.f90:139`); the rest is the same.
///
/// # Errors
/// As [`finish_load_model`].
pub(crate) fn finish_load_model_for(
    model: &mut StarModel,
    restart: bool,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    // `if (.not. restart) s% have_ST_start_info = .false.` (`read_model.f90:139`).
    if !restart {
        model.aux.st_start.have_st_start_info = false;
    }
    // With `RSP_flag`, `finish_load_model` runs `RSP_setup_part1` before
    // `set_vars` and `RSP_setup_part2` after it (`read_model.f90:150-156,
    // 175-181`); part1 picks its branch from `s% job% create_RSP_model`
    // (`star/private/rsp.f90:256`).
    if model.controls.rsp_flag {
        let build = model.job.create_rsp_model;
        return crate::rsp::driver::rsp_finish_load_model(
            model, build, restart,
        );
    }
    model.layout = VarLayout::from_controls(model.species, &model.controls);
    model.brunt_b.fill(0.0);
    model.sync_mesh_and_pack()?;
    reset_epsnuc_vectors(model);

    // `read_model.f90:102-129`.
    if model.controls.rotation_flag {
        crate::hydro::rotation::require_rotation_hooks(model)?;
        if model.aux.have_j_rot {
            crate::hydro::rotation::use_xh_to_update_i_rot(model);
            for k in 0..model.nz {
                model.omega[k] = model.j_rot[k] / model.aux.i_rot[k];
            }
        } else {
            crate::hydro::rotation::use_xh_to_update_i_rot_and_j_rot(model);
        }
        model.pack_xh();
    }

    // `read_model.f90:133-145, 157-159`: reset scratch/aux vectors before
    // `set_vars` so both fresh loads and `do_remove_center` start cleanly.
    // `okay_to_set_mlt_vc` is set from `have_mlt_vc` (`read_mod_str_with_dir`).
    // `other_cgrav` runs inside the `set_vars` below (`set_cgrav`,
    // `star/private/hydro_vars.f90:525,763-776`) from the installed handle.
    model.d_mix.fill(0.0);
    model.aux.mixing.adjust_mlt_gradt_fraction.fill(-1.0);
    model.eps_mdot.fill(0.0);
    // `s% dvc_dt_TDC(1:nz) = 0` (`read_model.f90:136`).
    let nz = model.nz;
    let n = nz.min(model.aux.mixing.dvc_dt_tdc.len());
    model.aux.mixing.dvc_dt_tdc[..n].fill(0.0);
    model.eps_grav_ad.fill(
        <crate::state::star_ad::StarAdOrder1 as crate::state::star_ad::StarAdExt>::ZERO,
    );
    model.aux.ergs_error.fill(0.0);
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
    // `s% flux_limit_R(1:nz) = 0`, `s% flux_limit_lambda(1:nz) = 0`
    // (`read_model.f90:146-147`).
    for v in [
        &mut model.aux.flux_limit_r,
        &mut model.aux.flux_limit_lambda,
    ] {
        let n = nz.min(v.len());
        v[..n].fill(0.0);
    }
    if !model.aux.have_mlt_vc {
        model.aux.okay_to_set_mlt_vc = true;
    }
    crate::inlist::runner::install_star_aux_hooks(&*extras, model);
    // `set_vars` with `doing_finish_load_model = .true.`
    // (`read_model.f90:161-168`): refreshes starting vectors and evaluates
    // hydro/micro vars; under `D_omega_flag` / `am_nu_rot_flag` it zeroes
    // `D_omega` and `am_nu_rot` (`star/private/rotation_mix_info.f90:255-258`,
    // `star/private/mix_info.f90:1810-1813`). The `RSP` `unpack_xh` branch
    // (`star/private/hydro_vars.f90:225`) is excluded above.
    model.aux.doing_finish_load_model = true;
    if let Err(e) = crate::hydro::vars::set_vars(model) {
        model.aux.doing_finish_load_model = false;
        return Err(e);
    }
    if model.controls.rsp2_flag {
        // `set_RSP2_vars` (`star/private/hydro_rsp2.f90:67-111`): fill
        // `Hp_face(k) <= 0` from the face scale height, then the RSP2 face
        // and cell variables.
        for k in 0..model.nz {
            if model.aux.rsp.hp_face[k] <= 0.0 {
                model.aux.rsp.hp_face[k] =
                    crate::rsp::rsp2_eqns::eval_rsp2_hp_face_zone(model, k);
            }
        }
        model.pack_xh();
        if let Err(e) = crate::hydro::eqns::check_start_of_step_arrays(model) {
            model.aux.doing_finish_load_model = false;
            return Err(e);
        }
        if let Err(e) = crate::rsp::rsp2_ad::update_rsp2_vars_ad(model) {
            model.aux.doing_finish_load_model = false;
            return Err(e);
        }
    }
    // `set_viscosity_vars_TDC` after `set_vars` (`read_model.f90:164-167`).
    if model.controls.tdc_alpha_m > 0.0
        && model.controls.mlt_option == spyres_turb::MltOption::Tdc
        && !(model.controls.rsp2_flag || model.controls.rsp_flag)
    {
        if let Err(e) = crate::hydro::tdc_hydro::set_viscosity_vars_tdc(model) {
            model.aux.doing_finish_load_model = false;
            return Err(e);
        }
    }
    model.aux.doing_finish_load_model = false;

    // `read_model.f90:174`.
    if model.controls.rotation_flag {
        model.aux.step_hist.total_angular_momentum =
            Some(crate::hydro::rotation::total_angular_momentum(model));
    }

    // `read_model.f90:184-203`: `doing_finish_load_model = .true.` across
    // `do_brunt_B`, `do_brunt_N2`, and `do_report`.
    model.aux.doing_finish_load_model = true;
    let post_res = finish_load_model_brunt_and_report(model);
    model.aux.doing_finish_load_model = false;
    post_res
}

/// Brings a newly built model into the state the step loop starts from, so
/// `model_builder` can relax it (`finish_load_model` and the energy integrals,
/// `star/private/init.f90:1031-1075`; `doing_first_model_of_run = .true.`,
/// `star/private/init.f90:921`).
pub(crate) fn prepare_new_model_for_relax(
    model: &mut StarModel,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    model.layout = VarLayout::from_controls(model.species, &model.controls);
    model.init_model_number = model.model_number as isize;
    model.doing_first_model_of_run = true;
    model.sync_mesh_and_pack()?;
    // `other_cgrav` runs inside the `set_vars` below (`set_cgrav`,
    // `star/private/hydro_vars.f90:525,763-776`) from the installed handle.
    crate::inlist::runner::install_star_aux_hooks(&*extras, model);
    // `finish_load_model` runs `set_vars` with `doing_finish_load_model`
    // (`star/private/init.f90:1045`, `star/private/read_model.f90:161-168`).
    model.aux.doing_finish_load_model = true;
    let set_vars_result = set_hydro_vars(model, false, false);
    model.aux.doing_finish_load_model = false;
    set_vars_result?;
    // `finish_load_model` ends in `do_report` (`read_model.f90:198`), which
    // populates the stored report summaries (`report.f90:177, 260, 276-325`)
    // and sets `s% Teff` in `set_phot_info` (`star/private/report.f90:327`).
    crate::evolve::support::do_report_rotation_info(model);
    crate::evolve::support::do_report_age(model);
    crate::io::report::do_report_summaries(model)?;
    crate::io::report::set_phot_info(model);
    // `get_core_info` (`star/private/report.f90:906`).
    crate::state::core_boundaries::store_report_core_info(model);
    model.save_start_values()?;
    model.save_old_values();
    model.m_center_old = model.m_center;
    model.xmstar_old = model.xmstar;
    model.r_center_old = model.r_center;
    model.l_center_old = model.l_center;
    model.v_center_old = model.v_center;
    Ok(())
}

/// `star_relax_mass_to_remove_H_env` (`star/public/star_lib.f90:1271-1287`):
/// relaxes the mass to the He core mass (`get_mass_info`) plus
/// `extra_mass_retained_by_remove_H_env`.
///
/// # Errors
/// Returns the `do_relax_mass` error.
pub(super) fn do_relax_mass_to_remove_h_env(
    model: &mut StarModel,
    job: &StarJobControls,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    let he_core_mass =
        crate::state::core_boundaries::compute_core_masses(model).he_core_mass;
    do_relax_mass(
        model,
        he_core_mass + job.extra_mass_retained_by_remove_h_env,
        job.lg_max_abs_mdot,
        extras,
    )
}

/// `do_relax_initial_composition` (`star/job/run_star_support.f90:2793-2845`):
/// reads `relax_composition_filename` with list-directed reads
/// (`num_pts num_species`, then `xq xa(1:num_species)` per point) and relaxes
/// to it with `star_relax_composition` over `num_steps_to_relax_composition`
/// steps. Each failure writes upstream's lines before the error. The
/// `'open failed', ierr, iounit` line (`:2806`) is not written: its `iostat`
/// and `newunit` values are gfortran's.
///
/// # Errors
/// Returns [`StarError::IoError`] when the file cannot be opened,
/// [`StarError::InvalidInput`] when a read fails or the species count
/// differs from the model (`ierr = -1`, `:2817-2824`), and the relax error.
pub(super) fn do_relax_initial_composition(
    model: &mut StarModel,
    job: &StarJobControls,
    case_dir: &Path,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    use crate::init::relax_entropy::ListDirectedRecords;
    write_relax_initial_header("relax_initial_composition");
    let fname = job.relax_composition_filename.trim();
    let path = case_dir.join(fname);
    let text = fs::read_to_string(&path).map_err(|e| {
        println!("failed to open {fname}");
        StarError::IoError(format!(
            "failed to open {} (star/job/run_star_support.f90:2803-2809): {e}",
            path.display()
        ))
    })?;
    let mut records = ListDirectedRecords::new(&text);
    let header = records.read(2).and_then(|h| {
        Some((h[0].parse::<usize>().ok()?, h[1].parse::<usize>().ok()?))
    });
    let Some((num_pts, num_species)) = header else {
        println!("failed while trying to read 1st line of {fname}");
        return Err(StarError::InvalidInput(format!(
            "failed while trying to read 1st line of {fname} \
             (star/job/run_star_support.f90:2810-2815)"
        )));
    };
    if num_species != model.species {
        println!(" Error in {fname}");
        println!("got {num_species:>4} species");
        println!("expected {:>4} species", model.species);
        println!();
        return Err(StarError::InvalidInput(format!(
            "{fname} has {num_species} species, the model has {} \
             (star/job/run_star_support.f90:2816-2824)",
            model.species
        )));
    }
    let mut xq = Vec::with_capacity(num_pts);
    let mut xa = Vec::with_capacity(num_pts * num_species);
    for i in 0..num_pts {
        let row = records.read(1 + num_species).and_then(|vals| {
            vals.iter()
                .map(|t| crate::init::zams::parse_fortran_f64(t).ok())
                .collect::<Option<Vec<f64>>>()
        });
        let Some(row) = row else {
            println!("failed while trying to read {fname}");
            println!(
                "{}",
                crate::solver::progress::list_text_int(
                    "line",
                    i64::try_from(i + 2).unwrap_or(i64::MAX),
                )
            );
            println!(" perhaps wrong info in 1st line?");
            println!(
                " 1st line must have num_pts and num_species in that order"
            );
            return Err(StarError::InvalidInput(format!(
                "failed while trying to read {fname} at line {} \
                 (star/job/run_star_support.f90:2826-2838)",
                i + 2
            )));
        };
        xq.push(row[0]);
        xa.extend_from_slice(&row[1..]);
    }
    let profile = crate::init::relax_comp::CompositionProfile {
        num_pts,
        species: num_species,
        xq,
        xa,
    };
    do_relax_composition(
        model,
        job.num_steps_to_relax_composition,
        &profile,
        extras,
    )
}

/// `write(*,'(A)')` then `write(*,1) label`, which opens each
/// `do_relax_initial_*` reader (`star/job/run_star_support.f90:2800-2801,
/// 2854-2855, 2915-2916`); format 1 ends at its first `1pd26.16`.
fn write_relax_initial_header(label: &str) {
    println!();
    println!("{}", spyres_kap::op_mono::fortran_write::a55(label));
}

/// `do_relax_initial_angular_momentum`
/// (`star/job/run_star_support.f90:2847-2889`): reads the target specific
/// angular momentum from `relax_angular_momentum_filename` and runs
/// `star_relax_angular_momentum` (`star/public/star_lib.f90`), which is
/// `do_relax_angular_momentum` with the `&star_job` relax controls.
///
/// # Errors
/// Returns [`StarError`] when the file cannot be opened or read, or when
/// the relax fails.
pub(super) fn do_relax_initial_angular_momentum(
    model: &mut StarModel,
    job: &StarJobControls,
    case_dir: &Path,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    write_relax_initial_header("relax_initial_angular_momentum");
    let fname = job.relax_angular_momentum_filename.trim();
    let path = case_dir.join(fname);
    let text = fs::read_to_string(&path).map_err(|e| {
        println!("failed to open \"{fname}\"");
        StarError::IoError(format!(
            "failed to open \"{}\" (star/job/run_star_support.f90:2857-2863): \
             {e}",
            path.display()
        ))
    })?;
    let (xq, angular_momentum) =
        parse_angular_momentum_profile_str(&text, fname)?;
    let config = RelaxAngularMomentumConfig {
        timescale_for_relax_angular_momentum: job
            .timescale_for_relax_angular_momentum,
        max_dt_for_relax_angular_momentum: job
            .max_dt_for_relax_angular_momentum,
        num_timescales_for_relax_angular_momentum: job
            .num_timescales_for_relax_angular_momentum,
        constant_omega_center: job.relax_angular_momentum_constant_omega_center,
    };
    do_relax_angular_momentum(
        model,
        job.max_steps_to_relax_angular_momentum,
        &angular_momentum,
        &xq,
        config,
        extras,
    )
}

/// `do_relax_initial_entropy` (`star/job/run_star_support.f90:2891-3009`):
/// reads the target entropy from `relax_entropy_filename`, directly or
/// through the EOS named by `get_entropy_for_relax_from_eos`, and runs
/// `star_relax_entropy` (`star/public/star_lib.f90:1444-1459`). Upstream
/// runs an unknown EOS name through the `'eosDE'` branch (#534).
///
/// # Errors
/// Returns [`StarError`] when the file cannot be opened or read, when an
/// EOS call fails, or when the relax fails.
pub(super) fn do_relax_initial_entropy(
    model: &mut StarModel,
    job: &StarJobControls,
    case_dir: &Path,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    write_relax_initial_header("relax_initial_entropy");
    let fname = job.relax_entropy_filename.trim();
    let path = case_dir.join(fname);
    let text = fs::read_to_string(&path).map_err(|e| {
        println!("failed to open \"{fname}\"");
        StarError::IoError(format!(
            "failed to open {} (star/job/run_star_support.f90:2918-2923): {e}",
            path.display()
        ))
    })?;
    let which = job.get_entropy_for_relax_from_eos.trim_end();
    let (xq, entropy) = if which.is_empty() {
        parse_entropy_profile_str(&text, fname)?
    } else {
        crate::init::relax_entropy::parse_entropy_profile_with_eos(
            &text, fname, which, model,
        )?
    };
    let target = RelaxEntropyTarget::new(&xq, &entropy)?;
    do_relax_entropy(model, job.max_steps_to_relax_entropy, target, extras)
}

/// Saved atmosphere controls held across
/// `setup_for_relax_after_create_pre_ms_model` and
/// `done_relax_after_create_pre_ms_model` (`star/private/init.f90:1126-1142`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct SavedPreMsAtm {
    pub(crate) atm_option: AtmOption,
    pub(crate) atm_t_tau_relation: AtmTTauRelation,
    pub(crate) atm_t_tau_opacity: AtmTTauOpacity,
    pub(crate) pextra_factor: f64,
}

/// Saves `atm_option`, `atm_T_tau_relation`, `atm_T_tau_opacity`, and
/// `Pextra_factor` and switches to the `T_tau`/`Eddington`/`fixed`/`2.0`
/// pre-MS relaxation atmosphere
/// (`model_builder::setup_for_relax_after_create_pre_ms_model`,
/// `star/private/init.f90:1126-1135`).
pub(crate) fn setup_for_relax_after_create_pre_ms_model(
    model: &mut StarModel,
) -> SavedPreMsAtm {
    let c = &mut model.controls;
    let saved = SavedPreMsAtm {
        atm_option: c.atm_option,
        atm_t_tau_relation: c.atm_t_tau_relation,
        atm_t_tau_opacity: c.atm_t_tau_opacity,
        pextra_factor: c.pextra_factor,
    };
    c.atm_option = AtmOption::TTau;
    c.atm_t_tau_relation = AtmTTauRelation::Eddington;
    c.atm_t_tau_opacity = AtmTTauOpacity::Fixed;
    c.pextra_factor = 2.0;
    saved
}

/// Restores `atm_option`, `atm_T_tau_relation`, `atm_T_tau_opacity`, and
/// `Pextra_factor` after pre-MS relaxation
/// (`model_builder::done_relax_after_create_pre_ms_model`,
/// `star/private/init.f90:1137-1142`).
pub(crate) fn done_relax_after_create_pre_ms_model(
    model: &mut StarModel,
    saved: SavedPreMsAtm,
) {
    let c = &mut model.controls;
    c.atm_option = saved.atm_option;
    c.atm_t_tau_relation = saved.atm_t_tau_relation;
    c.atm_t_tau_opacity = saved.atm_t_tau_opacity;
    c.pextra_factor = saved.pextra_factor;
}

/// `write(*,1) label, x` with the `formats` include
/// (`(a55,99(1pd26.16))`).
pub(super) fn write_formats_1(label: &str, x: f64) {
    for r in
        crate::evolve::timestep_checks::mesa_format_records(label, &[], &[x])
    {
        println!("{r}");
    }
}

/// The relaxes `model_builder` applies to a new pre-main-sequence model
/// (`star/private/init.f90:1077-1109`), with the atmosphere set by
/// `setup_for_relax_after_create_pre_ms_model` and restored by
/// `done_relax_after_create_pre_ms_model` (`star/private/init.f90:1126-1142`).
pub(super) fn relax_after_create_pre_ms_model(
    model: &mut StarModel,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    let saved_atm = setup_for_relax_after_create_pre_ms_model(model);

    // `lg_max_abs_mdot = -1000` picks the default rate by mass
    // (`star/private/init.f90:874`).
    // `write(*,*)` of the failed step (`init.f90:1083-1107`).
    let fail = |msg: &'static str| {
        move |e: StarError| {
            println!(" {msg}");
            e
        }
    };
    let target_mstar = model.controls.initial_mass * M_SUN;
    if model.mstar > target_mstar {
        let initial_mass = model.controls.initial_mass;
        write_formats_1("reduce mass to", initial_mass);
        do_relax_mass(model, initial_mass, -1000.0, extras)
            .map_err(fail("failed in do_relax_mass"))?;
    } else if model.mstar < target_mstar {
        let (initial_mass, dlgm, years) = (
            model.controls.initial_mass,
            model.job.dlgm_per_step,
            model.job.change_mass_years_for_dt,
        );
        write_formats_1("increase mass to", initial_mass);
        // Upstream reports this failure as `do_relax_mass` too
        // (`init.f90:1091`).
        do_relax_mass_scale(model, initial_mass, dlgm, years, extras)
            .map_err(fail("failed in do_relax_mass"))?;
    }
    let (num_steps, dt_next) =
        (model.job.pre_ms_relax_num_steps, model.dt_next);
    do_relax_num_steps(model, num_steps, dt_next, extras)
        .map_err(fail("failed in do_relax_num_steps"))?;
    if model.job.pre_ms_relax_to_start_radiative_core {
        do_relax_to_radiative_core(model, extras)
            .map_err(fail("failed in do_relax_to_radiative_core"))?;
    }

    done_relax_after_create_pre_ms_model(model, saved_atm);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn setup_and_done_relax_after_create_pre_ms_model_round_trip_atm() {
        let mut model = StarModel::new(
            10,
            vec![1, 2],
            StarJobControls::default(),
            StarControls::default(),
        );
        model.controls.atm_option = AtmOption::Table;
        model.controls.atm_t_tau_relation = AtmTTauRelation::KrishnaSwamy;
        model.controls.atm_t_tau_opacity = AtmTTauOpacity::Iterated;
        model.controls.pextra_factor = 1.25;

        let saved = setup_for_relax_after_create_pre_ms_model(&mut model);
        assert_eq!(model.controls.atm_option, AtmOption::TTau);
        assert_eq!(
            model.controls.atm_t_tau_relation,
            AtmTTauRelation::Eddington
        );
        assert_eq!(model.controls.atm_t_tau_opacity, AtmTTauOpacity::Fixed);
        assert_eq!(model.controls.pextra_factor, 2.0);

        done_relax_after_create_pre_ms_model(&mut model, saved);
        assert_eq!(model.controls.atm_option, AtmOption::Table);
        assert_eq!(
            model.controls.atm_t_tau_relation,
            AtmTTauRelation::KrishnaSwamy
        );
        assert_eq!(model.controls.atm_t_tau_opacity, AtmTTauOpacity::Iterated);
        assert_eq!(model.controls.pextra_factor, 1.25);
    }
}
