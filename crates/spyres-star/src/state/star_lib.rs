// SPDX-License-Identifier: GPL-3.0-or-later
//! The subset of the public star interface (`star/public/star_lib.f90`) that
//! test-side `run_star_extras` ports use to build a starting model cell by
//! cell, as `make_env`'s `create_env` does
//! (`star/test_suite/make_env/src/run_star_extras.f90:158-568`).
//!
//! Each function wraps the same private routine its `star_lib` counterpart
//! calls. Cell indices `k` are 0-based (upstream's `k - 1`).

use std::path::Path;

use spyres_chem::{get_composition_info, NuclideCatalog};
use spyres_eos::EosEvalOutput;

use crate::controls::{StarControls, StarError, StarJobControls};
use crate::state::model::{StarModel, SurfPt};

/// `star_set_net`, `star_set_var_info`, `star_set_chem_names` and
/// `star_allocate_arrays` (`star/public/star_lib.f90:301-345`) on a new star:
/// a model of `nz` cells on network `net_name`, with the starting values
/// `set_starting_star_data` gives the fields a builder reads before setting
/// them (`star/private/init.f90:428-775`).
///
/// `search_dir` is searched for `net_name` before the built-in networks
/// (`net/private/net_initialize.f90:286-302`).
///
/// # Errors
/// Returns [`StarError`] when the network cannot be loaded.
pub fn star_new_model_for_build(
    net_name: &str,
    nz: usize,
    controls: StarControls,
    mut job: StarJobControls,
    search_dir: Option<&Path>,
) -> Result<StarModel, StarError> {
    // `star_set_net` sets `s% net_name` (`star/public/star_lib.f90:309`) and
    // calls `set_net` (`:310`), which loads the net in the active run and sets
    // `rate_factors` twice (`star/private/net.f90:670, 729`).
    job.net_name = net_name.to_string();
    let rates_run = crate::micro::rates_run::current_rates_run();
    let net_definition = crate::micro::rates_run::star_net_definition();
    let net = crate::micro::micro::resolve_net_parts(
        net_name,
        search_dir,
        &controls,
        &job,
        None,
        &rates_run,
        net_definition,
    )?;
    let mut model = StarModel::new(nz, net.chem_id.clone(), job, controls);
    model.rates_run = rates_run;
    model.net_definition = net_definition;
    crate::micro::micro::record_net_search_dir(&mut model, search_dir);
    crate::micro::net::set_rate_factors(&mut model, &net)?;
    crate::micro::net::set_rate_factors(&mut model, &net)?;
    // `set_starting_star_data` (`star/private/init.f90:486, 541-542, 554-560,
    // 676, 686, 770-771`).
    model.model_number = 0;
    model.time_sec = 0.0;
    model.star_age = 0.0;
    model.dt = 0.0;
    model.dt_next = -1.0;
    model.v_center = 0.0;
    model.r_center = 0.0;
    model.l_center = 0.0;
    model.m_center = 0.0;
    model.aux.okay_to_set_mlt_vc = false;
    model.aux.have_mlt_vc = false;
    model.aux.crystal_core_boundary_mass = -1.0;
    model.aux.phase_sep_mixing_mass = -1.0;
    model.aux.mixing.resize(nz);
    Ok(model)
}

/// `star_normalize_dqs` (`star/public/star_lib.f90:2355-2367`).
///
/// # Errors
/// Returns [`StarError`] from `normalize_dqs`.
pub fn star_normalize_dqs(model: &mut StarModel) -> Result<(), StarError> {
    model.normalize_dqs()
}

/// `star_set_qs(id, s% nz, s% q, s% dq, ierr)`
/// (`star/public/star_lib.f90:2370-2381`, `set_qs` in
/// `star/private/star_utils.f90:712-752`) on the model's own `q` and `dq`.
///
/// # Errors
/// As [`crate::state::star_utils_mesh::set_qs`].
pub fn star_set_qs(model: &mut StarModel) -> Result<(), StarError> {
    let nz = model.nz;
    let mut q = std::mem::take(&mut model.q);
    let mut dq = std::mem::take(&mut model.dq);
    let res = crate::state::star_utils_mesh::set_qs(model, nz, &mut q, &mut dq);
    model.q = q;
    model.dq = dq;
    res
}

/// `star_set_m_and_dm` (`star/public/star_lib.f90:2384-2393`, `set_m_and_dm`
/// in `star/private/star_utils.f90:635-648`).
pub fn star_set_m_and_dm(model: &mut StarModel) {
    crate::state::star_utils_mesh::set_m_and_dm(model);
}

/// `star_set_dm_bar` (`star/public/star_lib.f90:2396-2405`):
/// `set_dm_bar(s, s% nz, s% dm, s% dm_bar)`.
///
/// # Errors
/// As [`crate::state::star_utils_mesh::set_dm_bar`].
pub fn star_set_dm_bar(model: &mut StarModel) -> Result<(), StarError> {
    let nz = model.nz;
    let mut dm_bar = std::mem::take(&mut model.dm_bar);
    let res = crate::state::star_utils_mesh::set_dm_bar(
        model,
        nz,
        &model.dm,
        &mut dm_bar,
    );
    model.dm_bar = dm_bar;
    res
}

/// `star_set_xqs(nz, xq, dq, ierr)` (`star/public/star_lib.f90:2048-2055`).
///
/// # Errors
/// As [`crate::state::star_utils_mesh::set_xqs`].
pub fn star_set_xqs(
    nz: usize,
    xq: &mut [f64],
    dq: &mut [f64],
) -> Result<(), StarError> {
    crate::state::star_utils_mesh::set_xqs(nz, xq, dq)
}

/// `change_to_xa_for_accretion(id, nzlo, nzhi, ierr)`
/// (`star/public/star_lib.f90:1038-1044`, `do_change_to_xa_for_accretion`
/// in `star/private/adjust_xyz.f90:950-988`) with upstream's 1-based
/// `nzlo_in`, `nzhi_in`: `nzlo < 1` becomes 1 and `nzhi < 1` becomes `nz`;
/// cells `nzlo..min(nz,nzhi)` get the accretion composition (the surface
/// composition when `accrete_same_as_surface`).
///
/// # Errors
/// Returns [`StarError`] from `get_xa_for_accretion`, after setting
/// `retry_message` as upstream does (`adjust_xyz.f90:974-979`).
pub fn change_to_xa_for_accretion(
    model: &mut StarModel,
    nzlo_in: i64,
    nzhi_in: i64,
) -> Result<(), StarError> {
    let nz = i64::try_from(model.nz).unwrap_or(i64::MAX);
    let nzlo = if nzlo_in < 1 { 1 } else { nzlo_in };
    let nzhi = if nzhi_in < 1 { nz } else { nzhi_in };
    // `get_xa_for_accretion` returns the surface row when
    // `accrete_same_as_surface` (`adjust_xyz.f90:968-972`).
    let xa = match crate::mesh::accretion_xa::get_xa_for_accretion(model) {
        Ok(xa) => xa,
        Err(e) => {
            model.retry_message = String::from(
                "get_xa_for_accretion failed in change_to_xa_for_accretion",
            );
            return Err(e);
        }
    };
    let hi = nz.min(nzhi);
    let mut k = nzlo;
    while k <= hi {
        let k0 = usize::try_from(k - 1).unwrap_or(usize::MAX);
        model.cell_xa_mut(k0).copy_from_slice(&xa);
        k += 1;
    }
    model.aux.need_to_setvars = true;
    Ok(())
}

/// `basic_composition_info` (`chem/public/chem_lib.f90`) for cell `k`,
/// storing `X`, `Y`, `Z`, `abar`, `zbar`, `z2bar`, `z53bar` and `ye`.
///
/// # Errors
/// Returns [`StarError::MicrophysicsError`] for an unknown isotope.
pub fn star_basic_composition_info(
    model: &mut StarModel,
    k: usize,
) -> Result<(), StarError> {
    let catalog = NuclideCatalog::builtin_ref();
    let comp =
        get_composition_info(catalog, &model.chem_id, model.cell_xa(k), true)
            .map_err(|e| {
            StarError::MicrophysicsError(format!(
                "basic_composition_info failed at cell {k}: {e}"
            ))
        })?;
    model.xh_mass[k] = comp.xh;
    model.yhe_mass[k] = comp.xhe;
    model.z_mass[k] = comp.xz;
    model.abar[k] = comp.abar;
    model.zbar[k] = comp.zbar;
    model.z2bar[k] = comp.z2bar;
    model.z53bar[k] = comp.z53bar;
    model.ye[k] = comp.ye;
    if model.aux.mass_correction.len() != model.nz {
        model.aux.mass_correction.resize(model.nz, 1.0);
    }
    model.aux.mass_correction[k] = comp.mass_correction;
    Ok(())
}

/// `star_build_atm` (`star/public/star_lib.f90:683-690`): forwards to
/// `build_atm` (`star/private/atm_support.f90:1001-1027`) for the given
/// `L`, `R`, `Teff`, `M` and `cgrav`. Returns the atmosphere structure
/// upstream stores in `s% atm_structure_num_pts` and `s% atm_structure`.
///
/// # Errors
/// [`StarError::InvalidInput`] when the model has no surface cell, and the
/// `build_atm` error.
pub fn star_build_atm(
    model: &StarModel,
    l: f64,
    r: f64,
    teff: f64,
    m: f64,
    cgrav: f64,
) -> Result<spyres_atm::AtmStructure, StarError> {
    let atm = crate::pulse::fgong::PulseAtmInput::from_model(model)
        .ok_or_else(|| {
            StarError::InvalidInput(String::from(
                "star_build_atm: the model has no surface abar(1)",
            ))
        })?;
    let ctx = crate::pulse::gyre_data::GyreAtmInput {
        atm,
        species: model.species,
        chem_id: &model.chem_id,
        xa_surf: model.xa.get(..model.species).unwrap_or(&[]),
        eos_config: &model.eos_config,
        teff,
    };
    let opacity_1 = model.opacity.first().copied().ok_or_else(|| {
        StarError::InvalidInput(String::from(
            "star_build_atm: the model has no cell-1 opacity",
        ))
    })?;
    crate::pulse::fgong::build_atm(&ctx, opacity_1, l, r, teff, m, cgrav)
        .map_err(|e| StarError::InvalidInput(e.to_string()))
}

/// `star_get_atm_PT` (`star/public/star_lib.f90:2223-2247`): forwards to
/// `get_atm_PT` (`star/private/atm_support.f90:37-108`). Returns the surface
/// $(\ln T, \ln P)$ and their partials.
///
/// # Errors
/// As [`crate::hydro::brunt_surf::get_atm_pt`].
#[allow(clippy::too_many_arguments)]
pub fn star_get_atm_pt(
    model: &mut StarModel,
    tau_surf: f64,
    l: f64,
    r: f64,
    m: f64,
    cgrav: f64,
    skip_partials: bool,
    teff: f64,
) -> Result<SurfPt, StarError> {
    crate::hydro::brunt_surf::get_atm_pt(
        model,
        tau_surf,
        l,
        r,
        m,
        cgrav,
        skip_partials,
        teff,
    )
}

/// `star_get_surf_PT` (`star/public/star_lib.f90:2250-2271`): forwards to
/// `get_surf_PT` (`star/private/hydro_vars.f90:779-1030`), which reads
/// `Teff = s% Teff` (`:821`). Returns the surface $(\ln T, \ln P)$ and
/// their partials.
///
/// # Errors
/// As [`crate::hydro::brunt_surf::get_surf_pt_args`] and
/// [`crate::hydro::brunt_surf::check_surf_pt_outputs`].
pub fn star_get_surf_pt(
    model: &mut StarModel,
    skip_partials: bool,
    need_atm_psurf: bool,
    need_atm_tsurf: bool,
) -> Result<SurfPt, StarError> {
    let teff = model.teff;
    let sp = crate::hydro::brunt_surf::get_surf_pt_args(
        model,
        teff,
        skip_partials,
        need_atm_psurf,
        need_atm_tsurf,
    )?;
    crate::hydro::brunt_surf::check_surf_pt_outputs(model, &sp)?;
    Ok(sp)
}

/// `star_solve_eos_given_PgasT` (`star/public/star_lib.f90:2114-2139`,
/// `solve_eos_given_PgasT` in `star/private/eos_support.f90:315-358`):
/// returns $\log_{10}\rho$ and the EOS results at it. `k` is upstream's
/// cell argument, passed through to the solve as upstream passes it.
///
/// # Errors
/// Returns [`StarError::MicrophysicsError`] when the root solve fails.
#[allow(clippy::too_many_arguments)]
pub fn star_solve_eos_given_pgas_t(
    model: &StarModel,
    k: usize,
    xa: &[f64],
    log_t: f64,
    log_pgas: f64,
    log_rho_guess: f64,
    log_rho_tol: f64,
    log_pgas_tol: f64,
) -> Result<(f64, EosEvalOutput), StarError> {
    let inv = crate::micro::eos_support::solve_eos_given_pgas_t(
        model,
        k,
        xa,
        log_t,
        log_pgas,
        log_rho_guess,
        log_rho_tol,
        log_pgas_tol,
    )?;
    Ok((inv.log10_result, inv.eos))
}

/// `star_solve_eos_given_PgasT_auto` (`star/public/star_lib.f90:2142-2165`,
/// `solve_eos_given_PgasT_auto` in `star/private/eos_support.f90:365-411`):
/// the $\gamma = 5/3$ ideal-gas density guess of `eos_gamma_PT_get`
/// (`eos/public/eos_lib.f90:380-389`), then [`star_solve_eos_given_pgas_t`].
///
/// `k` is upstream's cell argument, passed through as upstream passes it.
///
/// # Errors
/// Returns [`StarError`] for an unknown isotope or a failed root solve.
pub fn star_solve_eos_given_pgas_t_auto(
    model: &StarModel,
    k: usize,
    xa: &[f64],
    log_t: f64,
    log_pgas: f64,
    log_rho_tol: f64,
    log_pgas_tol: f64,
) -> Result<(f64, EosEvalOutput), StarError> {
    let inv = crate::micro::eos_support::solve_eos_given_pgas_t_auto(
        model,
        k,
        xa,
        log_t,
        log_pgas,
        log_rho_tol,
        log_pgas_tol,
    )?;
    Ok((inv.log10_result, inv.eos))
}

/// `star_do_eos_for_cell` (`star/public/star_lib.f90:2197-2207`,
/// `do_eos_for_cell` in `star/private/micro.f90:292-413`) from `lnd(k)`,
/// `lnT(k)`, `rho(k)` and `T(k)`.
///
/// # Errors
/// Returns [`StarError`] from the composition, EOS or store step.
pub fn star_do_eos_for_cell(
    model: &mut StarModel,
    k: usize,
) -> Result<(), StarError> {
    crate::micro::micro::do_eos_for_cell(model, k)
}

/// `star_get_kap` (`star/public/star_lib.f90:2170-2195`): `get_kap` for one
/// point (`star/private/kap_support.f90:204-524`), with `k` in upstream
/// numbering. `lnfree_e` and `eta` are `[value, d/dlnRho, d/dlnT]`. Returns
/// `(kap_fracs, kap, dlnkap_dlnRho, dlnkap_dlnT)`; `kap_fracs` is `None`
/// where upstream leaves the `intent(out)` array unassigned
/// (`use_simple_es_for_kap` and a pure OP mono opacity). At the self-test
/// cell, `solver_test_kap_partials` stores `kap_test_partials_val`, which
/// kap never assigns (zero), as `get_kap` does (`:406-409, 501-504`, #1713).
///
/// # Errors
/// The `ierr` returns of `get_kap` and its callees.
#[allow(clippy::too_many_arguments)]
pub fn star_get_kap(
    model: &mut StarModel,
    k: usize,
    zbar: f64,
    xa: &[f64],
    log_rho: f64,
    log_t: f64,
    lnfree_e: [f64; 3],
    eta: [f64; 3],
) -> Result<(Option<[f64; spyres_kap::NUM_KAP_FRACS]>, f64, f64, f64), StarError>
{
    // `kap_get` recomputes X, Z, zbar and the CNO and Ne fractions from `xa`
    // (`kap/public/kap_lib.f90:207-226`).
    let chem = crate::rsp::eos_kap::RspChemCache::from_xa(
        &model.chem_id,
        xa.to_vec(),
    )?;
    let out = crate::hydro::brunt_surf::get_kap_point(
        model, k, zbar, xa, &chem, log_rho, log_t, lnfree_e, eta,
    )?;
    if model.controls.solver_test_kap_partials
        && k >= 1
        && crate::solver::test_partials::is_test_partials_cell(model, k - 1)
    {
        model.aux.solver_test_partials_val = 0.0;
        model.aux.solver_test_partials_dval_dx = 0.0;
    }
    Ok(out)
}

/// `star_mlt_gradT` (`star/public/star_lib.f90:3077-3098`): forwards to
/// `get_gradT` (`star/private/turb_support.f90:58-108`). `vals` are
/// `(r, L, T, P, opacity, rho, chiRho, chiT, Cp, gradr, grada,
/// scale_height)`. Returns `(mixing_type, [gradT, Y_face, conv_vel, D,
/// Gamma])`.
///
/// # Errors
/// As `get_gradT`.
#[allow(clippy::too_many_arguments)]
pub fn star_mlt_grad_t(
    model: &mut StarModel,
    mlt_option: spyres_turb::MltOption,
    vals: [f64; 12],
    iso: usize,
    xh1: f64,
    cgrav: f64,
    m: f64,
    gradl_composition_term: f64,
    mixing_length_alpha: f64,
) -> Result<(spyres_const::MixingType, [f64; 5]), StarError> {
    crate::hydro::vars::get_grad_t_for_model(
        model,
        mlt_option,
        vals,
        iso,
        xh1,
        cgrav,
        m,
        gradl_composition_term,
        mixing_length_alpha,
    )
}

/// `star_mlt_results` (`star/public/star_lib.f90:3101-3133`): `Get_results`
/// at upstream's 1-based `k` (`k = 0` is valid) with `dV = 0` ("we assume
/// rho = rho_start") and `energy = 0` (`:3127-3128`); every other argument
/// is the caller's, in `inp`, whose `face` is overwritten.
///
/// # Errors
/// As `Get_results` (`star/private/turb_support.f90:198-510`).
pub fn star_mlt_results(
    model: &mut StarModel,
    k: usize,
    mlt_option: spyres_turb::MltOption,
    inp: &crate::hydro::vars::GetResultsIn,
    xh1: f64,
) -> Result<
    spyres_turb::TurbOutput<crate::state::star_ad::StarAdOrder1>,
    StarError,
> {
    use crate::state::star_ad::{StarAdExt, StarAdOrder1};
    let mut args = *inp;
    args.face = crate::hydro::vars::GetResultsFace::Given {
        dv: StarAdOrder1::ZERO,
        energy: StarAdOrder1::ZERO,
        xh1,
    };
    crate::hydro::vars::get_results(model, k, mlt_option, &args)
}

/// `star_do_kap_for_cell` (`star/public/star_lib.f90:2210-2220`,
/// `do_kap_for_cell` in `star/private/micro.f90:548-754`). The opacity
/// factor is `opacity_factor`, which `set_hydro_vars` copies into every
/// `extra_opacity_factor(k)`.
///
/// # Errors
/// Returns [`StarError`] from the opacity evaluation.
pub fn star_do_kap_for_cell(
    model: &mut StarModel,
    k: usize,
) -> Result<(), StarError> {
    crate::micro::micro::eval_kap_for_range(model, k, k)
}

/// `star_set_mlt_vars` (`star/public/star_lib.f90:3064-3074`): forwards to
/// `set_mlt_vars` (`star/private/turb_info.f90:40-67`) for the 0-based
/// faces `k_lo..=k_hi`.
///
/// # Errors
/// Returns [`StarError`] from the MLT evaluation, including a face outside
/// the model (`bad k for do1_mlt`, `star/private/turb_info.f90:100-105`).
pub fn star_set_mlt_vars(
    model: &mut StarModel,
    k_lo: usize,
    k_hi: usize,
) -> Result<(), StarError> {
    crate::hydro::vars::set_mlt_vars_range(model, k_lo, k_hi)
}

/// `rsp_do1_eos_and_kap` (`star/public/star_lib.f90:3187-3193`): forwards
/// to `do1_eos_and_kap(s, s% nz+1-k, ierr)`
/// (`star/private/rsp_step.f90:1086-1123`) for the 1-based cell `k`.
/// `chem` and `wk` hold what upstream keeps in the `rsp_step` module
/// (the composition and the `RSP` work arrays).
///
/// # Errors
/// [`StarError::InvalidInput`] for `k` outside `1..nz`: upstream then
/// indexes outside its arrays, with no defined result (#1702). Otherwise
/// the EOS or opacity error.
pub fn rsp_do1_eos_and_kap(
    model: &mut StarModel,
    chem: &crate::rsp::eos_kap::RspChemCache,
    wk: &mut crate::rsp::hyd_vars::RspHydWork,
    k: usize,
) -> Result<(), StarError> {
    if k < 1 || k > model.nz {
        return Err(StarError::InvalidInput(format!(
            "rsp_do1_eos_and_kap: k = {k} outside 1..{}: upstream reads \
             outside its arrays (star/public/star_lib.f90:3192; #1702)",
            model.nz
        )));
    }
    let i = model.nz + 1 - k;
    crate::rsp::hyd_vars::do1_eos_and_kap(model, chem, wk, i)
}

/// `star_write_model` (`star/public/star_lib.f90:483-489`, `do_write_model`
/// in `star/private/write_model.f90`).
///
/// # Errors
/// Returns [`StarError::IoError`] when the file cannot be written.
pub fn star_write_model(
    model: &StarModel,
    path: &Path,
) -> Result<(), StarError> {
    let text = crate::io::model_io::write_mod_string(model)?;
    std::fs::write(path, text).map_err(|e| {
        StarError::IoError(format!(
            "star_write_model failed for {}: {e}",
            path.display()
        ))
    })
}

/// `star_relax_uniform_omega(id, kind_of_relax, target_value,
/// num_steps_to_relax_rotation, relax_omega_max_yrs_dt, ierr)`
/// (`star/public/star_lib.f90:1536-1546`, `do_relax_uniform_omega` in
/// `star/private/relax.f90:1234-1391`). `kind_of_relax` is
/// `relax_to_new_omega` (0), `relax_to_new_omega_div_omega_crit` (1) or
/// `relax_to_new_surface_rotation_v` (2)
/// (`star_data/public/star_data_def.inc:306-308`). The relax steps run with
/// `extras`, whose hooks the star keeps during the relax.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] for any other `kind_of_relax`, and
/// the errors of the relax.
pub fn star_relax_uniform_omega(
    model: &mut StarModel,
    kind_of_relax: i64,
    target_value: f64,
    num_steps_to_relax_rotation: isize,
    relax_omega_max_yrs_dt: f64,
    extras: &mut dyn crate::inlist::runner::StarExtras,
) -> Result<(), StarError> {
    use crate::init::relax_driver::RelaxOmegaKind;
    let kind = match kind_of_relax {
        0 => RelaxOmegaKind::NewOmega,
        1 => RelaxOmegaKind::NewOmegaDivOmegaCrit,
        2 => RelaxOmegaKind::NewSurfaceRotationV,
        other => {
            return Err(StarError::InvalidInput(format!(
                "star_relax_uniform_omega: kind_of_relax = {other} is not \
                 0, 1 or 2 (star_data/public/star_data_def.inc:306-308)"
            )));
        }
    };
    crate::init::relax_driver::do_relax_uniform_omega(
        model,
        kind,
        target_value,
        num_steps_to_relax_rotation,
        relax_omega_max_yrs_dt,
        extras,
    )
}

/// Cells `1..nz` of upstream's whole-star calls as a 0-based inclusive
/// range; `nz = 0` gives the empty range `(1, 0)`.
fn whole_star(model: &StarModel) -> (usize, usize) {
    if model.nz == 0 {
        (1, 0)
    } else {
        (0, model.nz - 1)
    }
}

/// `s% net_iso(iso)` for chem id `iso`: the 0-based species index, or `None`
/// when the species is not in the net (`net_iso = 0`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] for a chem id outside `net_iso`
/// (a read past the array upstream, `#169`).
fn net_iso_of(
    model: &StarModel,
    iso: usize,
) -> Result<Option<usize>, StarError> {
    model.net_iso.get(iso).copied().ok_or_else(|| {
        StarError::InvalidInput(format!(
            "net_iso({iso}) is outside net_iso (len {}); upstream reads \
             past the array (#169)",
            model.net_iso.len()
        ))
    })
}

/// `get_current_y` (`star/public/star_lib.f90:1812-1823`): the
/// mass-weighted helium mass fraction of the whole star.
///
/// # Errors
/// As [`crate::init::relax_comp::eval_current_y`].
pub fn get_current_y(model: &StarModel) -> Result<f64, StarError> {
    let (lo, hi) = whole_star(model);
    crate::init::relax_comp::eval_current_y(model, lo, hi)
}

/// `get_current_y_in_section` (`star/public/star_lib.f90:1826-1838`) for
/// the 0-based cells `nzlo..=nzhi`.
///
/// # Errors
/// As [`crate::init::relax_comp::eval_current_y`].
pub fn get_current_y_in_section(
    model: &StarModel,
    nzlo: usize,
    nzhi: usize,
) -> Result<f64, StarError> {
    crate::init::relax_comp::eval_current_y(model, nzlo, nzhi)
}

/// `get_current_y_at_point` (`star/public/star_lib.f90:1841-1853`) at the
/// 0-based cell `k`.
///
/// # Errors
/// As [`crate::init::relax_comp::eval_current_y`].
pub fn get_current_y_at_point(
    model: &StarModel,
    k: usize,
) -> Result<f64, StarError> {
    crate::init::relax_comp::eval_current_y(model, k, k)
}

/// `get_current_z` (`star/public/star_lib.f90:1856-1867`): the mass-weighted
/// metal mass fraction of the whole star.
///
/// # Errors
/// As [`crate::init::relax_comp::eval_current_z`].
pub fn get_current_z(model: &StarModel) -> Result<f64, StarError> {
    let (lo, hi) = whole_star(model);
    crate::init::relax_comp::eval_current_z(model, lo, hi)
}

/// `get_current_z_in_section` (`star/public/star_lib.f90:1870-1882`) for
/// the 0-based cells `nzlo..=nzhi`.
///
/// # Errors
/// As [`crate::init::relax_comp::eval_current_z`].
pub fn get_current_z_in_section(
    model: &StarModel,
    nzlo: usize,
    nzhi: usize,
) -> Result<f64, StarError> {
    crate::init::relax_comp::eval_current_z(model, nzlo, nzhi)
}

/// `get_current_z_at_point` (`star/public/star_lib.f90:1885-1897`) at the
/// 0-based cell `k`.
///
/// # Errors
/// As [`crate::init::relax_comp::eval_current_z`].
pub fn get_current_z_at_point(
    model: &StarModel,
    k: usize,
) -> Result<f64, StarError> {
    crate::init::relax_comp::eval_current_z(model, k, k)
}

/// `get_current_abundance` (`star/public/star_lib.f90:1900-1914`): the
/// mass-weighted mass fraction of chem id `iso` over the whole star, `0`
/// when it is not in the net.
///
/// # Errors
/// As [`current_abundance_in_section`].
pub fn get_current_abundance(
    model: &StarModel,
    iso: usize,
) -> Result<f64, StarError> {
    let (lo, hi) = whole_star(model);
    current_abundance_in_section(model, iso, lo, hi)
}

/// `current_abundance_in_section` (`star/public/star_lib.f90:1917-1932`)
/// for chem id `iso` over the 0-based cells `nzlo..=nzhi`.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] for a chem id outside `net_iso` and
/// the errors of [`crate::init::relax_comp::eval_current_abundance`].
pub fn current_abundance_in_section(
    model: &StarModel,
    iso: usize,
    nzlo: usize,
    nzhi: usize,
) -> Result<f64, StarError> {
    let j = net_iso_of(model, iso)?;
    crate::init::relax_comp::eval_current_abundance(model, j, nzlo, nzhi)
}

/// `current_abundance_at_point` (`star/public/star_lib.f90:1935-1943`) for
/// chem id `iso` at the 0-based cell `k`.
///
/// # Errors
/// As [`current_abundance_in_section`].
pub fn current_abundance_at_point(
    model: &StarModel,
    iso: usize,
    k: usize,
) -> Result<f64, StarError> {
    current_abundance_in_section(model, iso, k, k)
}

/// `star_set_abundance_ratio` (`star/public/star_lib.f90:1047-1057`):
/// `set_abundance_ratio` for chem ids `i1`, `i2` over the whole star.
///
/// # Errors
/// As [`set_abundance_ratio_in_section`].
pub fn star_set_abundance_ratio(
    model: &mut StarModel,
    i1: usize,
    i2: usize,
    ratio: f64,
) -> Result<(), StarError> {
    let (lo, hi) = whole_star(model);
    set_abundance_ratio_in_section(model, i1, i2, ratio, lo, hi)
}

/// `set_abundance_ratio_in_section` (`star/public/star_lib.f90:1060-1068`,
/// `set_abundance_ratio` in `star/private/adjust_xyz.f90:684-713`) for chem
/// ids `i1`, `i2` over the 0-based cells `nzlo..=nzhi`.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] for a chem id outside `net_iso` and
/// the errors of [`crate::init::relax_comp::set_abundance_ratio`].
pub fn set_abundance_ratio_in_section(
    model: &mut StarModel,
    i1: usize,
    i2: usize,
    ratio: f64,
    nzlo: usize,
    nzhi: usize,
) -> Result<(), StarError> {
    let j1 = net_iso_of(model, i1)?;
    let j2 = net_iso_of(model, i2)?;
    crate::init::relax_comp::set_abundance_ratio(
        model, j1, j2, ratio, nzlo, nzhi,
    )
}

/// `star_set_y` (`star/public/star_lib.f90:1079-1090`): `set_y` over the
/// whole star.
///
/// # Errors
/// As [`crate::init::relax_comp::set_y`].
pub fn star_set_y(model: &mut StarModel, y: f64) -> Result<(), StarError> {
    let (lo, hi) = whole_star(model);
    crate::init::relax_comp::set_y(model, y, lo, hi)
}

/// `set_y_in_section` (`star/public/star_lib.f90:1093-1104`) for the 0-based
/// cells `nzlo..=nzhi`.
///
/// # Errors
/// As [`crate::init::relax_comp::set_y`].
pub fn set_y_in_section(
    model: &mut StarModel,
    y: f64,
    nzlo: usize,
    nzhi: usize,
) -> Result<(), StarError> {
    crate::init::relax_comp::set_y(model, y, nzlo, nzhi)
}

/// `star_set_z` (`star/public/star_lib.f90:1107-1119`): `set_z` over the
/// whole star.
///
/// # Errors
/// As [`crate::init::relax_comp::set_z`].
pub fn star_set_z(model: &mut StarModel, new_z: f64) -> Result<(), StarError> {
    let (lo, hi) = whole_star(model);
    crate::init::relax_comp::set_z(model, new_z, lo, hi)
}

/// `set_z_in_section` (`star/public/star_lib.f90:1122-1136`) for the 0-based
/// cells `nzlo..=nzhi`.
///
/// # Errors
/// As [`crate::init::relax_comp::set_z`].
pub fn set_z_in_section(
    model: &mut StarModel,
    new_z: f64,
    nzlo: usize,
    nzhi: usize,
) -> Result<(), StarError> {
    crate::init::relax_comp::set_z(model, new_z, nzlo, nzhi)
}

/// `star_xa_for_standard_metals(s, species, chem_id, net_iso, h1, h2, he3,
/// he4, which_zfracs, dump_missing_metals_into_heaviest, xa, ierr)`
/// (`star/public/star_lib.f90:1960-1974`, `get_xa_for_standard_metals` in
/// `star/private/adjust_xyz.f90:991-1093`): the mass fractions (`len =
/// chem_id.len()`) for the given hydrogen and helium and the metal mixture
/// `which_zfracs`, with the custom `z_fraction_*` controls of `model`. The
/// net index of each species is its position in `chem_id`.
///
/// # Errors
/// As `get_xa_for_standard_metals` (`ierr = -1` outcomes).
#[allow(clippy::too_many_arguments)]
pub fn star_xa_for_standard_metals(
    model: &StarModel,
    chem_id: &[usize],
    h1: f64,
    h2: f64,
    he3: f64,
    he4: f64,
    which_zfracs: i32,
    dump_missing_metals_into_heaviest: bool,
) -> Result<Vec<f64>, StarError> {
    crate::mesh::accretion_xa::standard_metals_xa(
        chem_id,
        &model.controls.mix_wind,
        h1,
        h2,
        he3,
        he4,
        which_zfracs,
        dump_missing_metals_into_heaviest,
    )
}
