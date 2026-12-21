// SPDX-License-Identifier: GPL-3.0-or-later
//! Default/null hook implementations for `star/other/other_kap.f90` through
//! `star/other/other_wind.f90` (unwired PR-a2 batch).

use spyres_kap::NUM_KAP_FRACS;
use spyres_math::{log10, Quad};
use spyres_net::{net_get_with_qs, NetEvalWithQsResult, NetGeneralInfo};
use spyres_neu::{neu_get, NeuFlags, NeuResult};
use spyres_rates::{ScreenInfo, Screening, TFactors};

use crate::controls::StarError;
use crate::inlist::runner::ExtrasDirective;
use crate::state::model::{StarModel, SurfPt};
use crate::state::star_ad::{StarAdExt, StarAdOrder1};

/// Default `other_kap_get` sentinel zeroing all outputs and returning `ierr = -1`
/// (`null_other_kap_get` in `star/other/other_kap.f90:31-73`).
///
/// # Errors
/// Always returns [`StarError::InvalidInput`] matching upstream `ierr = -1`.
#[allow(clippy::too_many_arguments)]
pub fn null_other_kap_get(
    _model: &StarModel,
    _k: usize,
    _handle: usize,
    _species: usize,
    _chem_id: &[usize],
    _net_iso: &[Option<usize>],
    _xa: &[f64],
    _log10_rho: f64,
    _log10_t: f64,
    _lnfree_e: f64,
    _d_lnfree_e_dlnrho: f64,
    _d_lnfree_e_dlnt: f64,
    _eta: f64,
    _d_eta_dlnrho: f64,
    _d_eta_dlnt: f64,
    kap_fracs: &mut [f64; NUM_KAP_FRACS],
    kap: &mut f64,
    dln_kap_dlnrho: &mut f64,
    dln_kap_dlnt: &mut f64,
    dln_kap_dxa: &mut [f64],
) -> Result<(), StarError> {
    kap_fracs.fill(0.0);
    *kap = 0.0;
    *dln_kap_dlnrho = 0.0;
    *dln_kap_dlnt = 0.0;
    dln_kap_dxa.fill(0.0);
    Err(StarError::InvalidInput(String::from(
        "no implementation for other_kap_get (star/other/other_kap.f90:70-71)",
    )))
}

/// Default `other_kap_get_op_mono` sentinel zeroing outputs and returning
/// `ierr = -1` (`null_other_kap_get_op_mono` in `star/other/other_kap.f90:75-108`).
///
/// # Errors
/// Always returns [`StarError::InvalidInput`] matching upstream `ierr = -1`.
#[allow(clippy::too_many_arguments)]
pub fn null_other_kap_get_op_mono(
    _handle: usize,
    _zbar: f64,
    _log10_rho: f64,
    _log10_t: f64,
    _use_op_mono_alt_get_kap: bool,
    _nel: usize,
    _izzp: &[i32],
    _fap: &[f64],
    _fac: &[f64],
    _screening: bool,
    kap: &mut f64,
    dlnkap_dlnrho: &mut f64,
    dlnkap_dlnt: &mut f64,
) -> Result<(), StarError> {
    *kap = 0.0;
    *dlnkap_dlnrho = 0.0;
    *dlnkap_dlnt = 0.0;
    Err(StarError::InvalidInput(String::from(
        "no implementation for other_kap_get_op_mono \
         (star/other/other_kap.f90:106-107)",
    )))
}

/// Default mesh spacing factor hook filling `mesh_delta_coeff_factor` with
/// `1.0` (`default_other_mesh_delta_coeff_factor` in
/// `star/other/other_mesh_delta_coeff_factor.f90:30-39`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `mesh_delta_coeff_factor.len() <
/// model.nz` (`#169`).
pub fn default_other_mesh_delta_coeff_factor(
    model: &StarModel,
    mesh_delta_coeff_factor: &mut [f64],
) -> Result<(), StarError> {
    if mesh_delta_coeff_factor.len() < model.nz {
        return Err(StarError::InvalidInput(format!(
            "default_other_mesh_delta_coeff_factor: buffer len {} < nz={} \
             (star/other/other_mesh_delta_coeff_factor.f90:38; #169)",
            mesh_delta_coeff_factor.len(),
            model.nz
        )));
    }
    mesh_delta_coeff_factor.fill(1.0);
    Ok(())
}

/// Default null count (`0`) for custom mesh spacing functions
/// (`null_how_many_other_mesh_fcns` in
/// `star/other/other_mesh_functions.f90:36-40`).
#[must_use]
pub const fn null_how_many_other_mesh_fcns(_model: &StarModel) -> usize {
    0
}

/// Default mesh-function data filler marking `gval_is_xa_function[..nfcns]`
/// false (`null_other_mesh_fcn_data` in
/// `star/other/other_mesh_functions.f90:42-53`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `gval_is_xa_function.len() < nfcns`
/// (`#169`, `#1341`).
pub fn null_other_mesh_fcn_data(
    _model: &StarModel,
    nfcns: usize,
    _names: &mut [String],
    gval_is_xa_function: &mut [bool],
    _vals1: &mut [f64],
) -> Result<(), StarError> {
    if gval_is_xa_function.len() < nfcns {
        return Err(StarError::InvalidInput(format!(
            "null_other_mesh_fcn_data: flags len {} < nfcns={nfcns} \
             (star/other/other_mesh_functions.f90:51; #169, #1341)",
            gval_is_xa_function.len()
        )));
    }
    gval_is_xa_function[..nfcns].fill(false);
    Ok(())
}

/// Example custom mesh-function count (`1`)
/// (`how_many_other_mesh_fcns` in `star/other/other_mesh_functions.f90:56-60`).
#[must_use]
pub const fn how_many_other_mesh_fcns(_model: &StarModel) -> usize {
    1
}

/// Example custom mesh function evaluating `20.0 * log10(opacity(k))` for
/// `"kap_function"` (`other_mesh_fcn_data` in
/// `star/other/other_mesh_functions.f90:62-87`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `nfcns < 1` or output slices are too
/// short for `model.nz` and `nfcns` (`#169`, `#1341`).
pub fn other_mesh_fcn_data(
    model: &StarModel,
    nfcns: usize,
    names: &mut [String],
    gval_is_xa_function: &mut [bool],
    vals1: &mut [f64],
) -> Result<(), StarError> {
    const WEIGHT: f64 = 20.0;
    let nz = model.nz;
    if nfcns == 0
        || names.is_empty()
        || gval_is_xa_function.is_empty()
        || vals1.len() < nz.saturating_mul(nfcns)
        || model.opacity.len() < nz
    {
        return Err(StarError::InvalidInput(format!(
            "other_mesh_fcn_data: invalid dims nfcns={nfcns}, nz={nz}, \
             names={}, flags={}, vals1={}, opacity={} \
             (star/other/other_mesh_functions.f90:80-86; #169, #1341)",
            names.len(),
            gval_is_xa_function.len(),
            vals1.len(),
            model.opacity.len(),
        )));
    }
    names[0] = String::from("kap_function");
    gval_is_xa_function[0] = false;
    for k in 0..nz {
        vals1[k] = WEIGHT * log10(model.opacity[k]);
    }
    Ok(())
}

/// Optional `intent(out)` outputs of `null_other_mlt_results`, left `None`
/// (unmodified) to match upstream's unassigned `intent(out)` arguments (`#1341`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct MltResultsOut {
    /// Convective mixing type code (`mixing_type`).
    pub mixing_type: Option<i32>,
    /// Actual temperature gradient $\nabla$ (`gradT`).
    pub gradt: Option<StarAdOrder1>,
    /// Dimensionless superadiabaticity (`Y_face`).
    pub y_face: Option<StarAdOrder1>,
    /// Convective velocity in $\mathrm{cm\,s^{-1}}$ (`conv_vel`).
    pub conv_vel: Option<StarAdOrder1>,
    /// Mixing diffusion coefficient in $\mathrm{cm^2\,s^{-1}}$ (`D`).
    pub d: Option<StarAdOrder1>,
    /// Convective efficiency parameter $\Gamma$ (`Gamma`).
    pub gamma: Option<StarAdOrder1>,
}

/// Default `other_mlt_results` no-op returning `Ok(())` while leaving all
/// `intent(out)` physics fields in [`MltResultsOut`] unmodified
/// (`null_other_mlt_results` in `star/other/other_mlt_results.f90:30-52`;
/// `#169`, `#1341`).
///
/// # Errors
/// Never returns an error in the default null implementation (`ierr = 0`).
#[allow(clippy::too_many_arguments)]
pub const fn null_other_mlt_results(
    _model: &StarModel,
    _k: usize,
    _mlt_option: &str,
    _r: StarAdOrder1,
    _l: StarAdOrder1,
    _t: StarAdOrder1,
    _p: StarAdOrder1,
    _opacity: StarAdOrder1,
    _rho: StarAdOrder1,
    _dv: StarAdOrder1,
    _chirho: StarAdOrder1,
    _chit: StarAdOrder1,
    _cp: StarAdOrder1,
    _gradr: StarAdOrder1,
    _grada: StarAdOrder1,
    _scale_height: StarAdOrder1,
    _iso: usize,
    _xh1: f64,
    _cgrav: f64,
    _m: f64,
    _gradl_composition_term: f64,
    _mixing_length_alpha: f64,
    _alpha_semiconvection: f64,
    _thermohaline_coeff: f64,
    _energy: StarAdOrder1,
    _out: &mut MltResultsOut,
) -> Result<(), StarError> {
    Ok(())
}

/// Default no-op explicit extra-gravity momentum hook (`default_other_momentum`
/// in `star/other/other_momentum.f90:30-42`).
///
/// # Errors
/// Never returns an error in the default implementation (`ierr = 0`).
pub const fn default_other_momentum(
    _model: &mut StarModel,
) -> Result<(), StarError> {
    Ok(())
}

/// Default no-op implicit extra-gravity momentum hook
/// (`default_other_momentum_implicit` in
/// `star/other/other_momentum_implicit.f90:30-40`).
///
/// # Errors
/// Never returns an error in the default implementation (`ierr = 0`).
pub const fn default_other_momentum_implicit(
    _model: &mut StarModel,
) -> Result<(), StarError> {
    Ok(())
}

/// Default no-op network-derivative hook leaving `ierr` unmodified
/// (matching upstream's unassigned `integer, intent(out) :: ierr` in
/// `default_other_net_derivs`, `star/other/other_net_derivs.f90:37-53`; `#169`,
/// `#1341`).
#[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
pub const fn default_other_net_derivs(
    _dydt: &mut [Quad],
    _eps_nuc_mev: &mut [Quad],
    _eta: f64,
    _ye: f64,
    _logtemp: f64,
    _temp: f64,
    _den: f64,
    _abar: f64,
    _zbar: f64,
    _num_reactions: usize,
    _rate_factors: &[f64],
    _symbolic: bool,
    _just_dydt: bool,
    _ierr: &mut Option<i32>,
) {
}

/// Default `other_net_get` delegating directly to `spyres_net::net_get_with_qs`
/// (`null_other_net_get` in `star/other/other_net_get.f90:30-86`).
///
/// # Errors
/// Propagates errors returned by [`spyres_net::net_get_with_qs`].
#[allow(clippy::too_many_arguments)]
pub fn null_other_net_get<'s>(
    _model: &StarModel,
    _k: usize,
    g: &NetGeneralInfo,
    just_dxdt: bool,
    x: &[f64],
    temp: f64,
    log10temp: f64,
    rho: f64,
    log10rho: f64,
    abar: f64,
    zbar: f64,
    z2bar: f64,
    ye: f64,
    eta: f64,
    d_eta_dlnt: f64,
    d_eta_dlnrho: f64,
    rate_factors: &[f64],
    weak_rate_factor: f64,
    reaction_qs: &[f64],
    reaction_neu_qs: &[f64],
    screening: impl Into<Screening<'s>>,
) -> Result<NetEvalWithQsResult, StarError> {
    net_get_with_qs(
        g,
        just_dxdt,
        x,
        temp,
        log10temp,
        rho,
        log10rho,
        abar,
        zbar,
        z2bar,
        ye,
        eta,
        d_eta_dlnt,
        d_eta_dlnrho,
        rate_factors,
        weak_rate_factor,
        reaction_qs,
        reaction_neu_qs,
        screening,
    )
    .map_err(|e| StarError::InvalidInput(format!("null_other_net_get: {e}")))
}

/// Default `other_neu` delegating directly to `spyres_neu::neu_get`
/// (`null_other_neu` in `star/other/other_neu.f90:30-52`).
///
/// # Errors
/// Propagates errors returned by [`spyres_neu::neu_get`].
#[allow(clippy::too_many_arguments)]
pub fn null_other_neu(
    _model: &StarModel,
    _k: usize,
    t: f64,
    log10_t: f64,
    rho: f64,
    log10_rho: f64,
    abar: f64,
    zbar: f64,
    log10_tlim: f64,
    flags: NeuFlags,
) -> Result<NeuResult, StarError> {
    neu_get(
        Some(t),
        Some(log10_t),
        Some(rho),
        Some(log10_rho),
        abar,
        zbar,
        log10_tlim,
        flags,
    )
    .map_err(|e| StarError::InvalidInput(format!("null_other_neu: {e}")))
}

/// Default opacity-factor hook filling `extra_opacity_factor[..model.nz]` with
/// `model.controls.opacity_factor` (`default_other_opacity_factor` in
/// `star/other/other_opacity_factor.f90:30-39`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `extra_opacity_factor.len() <
/// model.nz` (`#169`).
pub fn default_other_opacity_factor(
    model: &StarModel,
    extra_opacity_factor: &mut [f64],
) -> Result<(), StarError> {
    let nz = model.nz;
    if extra_opacity_factor.len() < nz {
        return Err(StarError::InvalidInput(format!(
            "default_other_opacity_factor: buffer len {} < nz={nz} \
             (star/other/other_opacity_factor.f90:38; #169)",
            extra_opacity_factor.len()
        )));
    }
    extra_opacity_factor[..nz].fill(model.controls.opacity_factor);
    Ok(())
}

/// Default `other_overshooting_scheme` sentinel setting `k_a = -1, k_b = -1`,
/// zeroing `d` and `vc`, and returning `ierr = -1`
/// (`null_other_overshooting_scheme` in
/// `star/other/other_overshooting_scheme.f90:31-43`).
///
/// # Errors
/// Always returns [`StarError::InvalidInput`] matching upstream `ierr = -1`.
pub fn null_other_overshooting_scheme(
    _model: &StarModel,
    _i: usize,
    _j: usize,
    k_a: &mut i32,
    k_b: &mut i32,
    d: &mut [f64],
    vc: &mut [f64],
) -> Result<(), StarError> {
    *k_a = -1;
    *k_b = -1;
    d.fill(0.0);
    vc.fill(0.0);
    Err(StarError::InvalidInput(String::from(
        "null_other_overshooting_scheme: unimplemented \
         (star/other/other_overshooting_scheme.f90:37-42)",
    )))
}

/// Default no-op photo-read hook (`default_other_photo_read` in
/// `star/other/other_photo_read.f90:30-36`).
///
/// # Errors
/// Never returns an error in the default implementation (`ierr = 0`).
pub const fn default_other_photo_read(
    _model: &mut StarModel,
    _iounit: i32,
) -> Result<(), StarError> {
    Ok(())
}

/// Default no-op photo-write hook (`default_other_photo_write` in
/// `star/other/other_photo_write.f90:32-35`).
pub const fn default_other_photo_write(_model: &StarModel, _iounit: i32) {}

/// Default extra-pressure hook zeroing `extra_pressure[..model.nz]`
/// (`default_other_pressure` in `star/other/other_pressure.f90:30-45`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `extra_pressure.len() < model.nz`
/// (`#169`).
pub fn default_other_pressure(
    model: &StarModel,
    extra_pressure: &mut [StarAdOrder1],
) -> Result<(), StarError> {
    let nz = model.nz;
    if extra_pressure.len() < nz {
        return Err(StarError::InvalidInput(format!(
            "default_other_pressure: buffer len {} < nz={nz} \
             (star/other/other_pressure.f90:40-42; #169)",
            extra_pressure.len()
        )));
    }
    extra_pressure[..nz].fill(StarAdOrder1::ZERO);
    Ok(())
}

/// Default reaction-rate override hook applying `raw_rate = 1.0 * raw_rate`
/// when `reaction_name.trim() == "r_c12_ag_o16"` (`default_other_rate_get` in
/// `star/other/other_rate_get.f90:43-59`).
///
/// # Errors
/// Never returns an error in the default implementation (`ierr = 0`).
pub fn default_other_rate_get(
    reaction_name: &str,
    _temp: f64,
    _tf: &TFactors,
    raw_rate: &mut f64,
) -> Result<(), StarError> {
    if reaction_name.trim() == "r_c12_ag_o16" {
        *raw_rate *= 1.0;
    }
    Ok(())
}

/// Default `other_remove_surface` hook returning cut cell `k = 0`
/// (`default_other_remove_surface` in
/// `star/other/other_remove_surface.f90:30-42`).
///
/// # Errors
/// Never returns an error in the default implementation (`ierr = 0`).
pub const fn default_other_remove_surface(
    _model: &StarModel,
) -> Result<usize, StarError> {
    Ok(0)
}

/// Default screening hook zeroing `screen`, `dscreendt`, and `dscreendd`
/// (`default_other_screening` in `star/other/other_screening.f90:31-49`).
///
/// # Errors
/// Never returns an error in the default implementation (`ierr = 0`).
#[allow(clippy::too_many_arguments)]
pub const fn default_other_screening(
    _sc: &ScreenInfo,
    _z1: f64,
    _z2: f64,
    _a1: f64,
    _a2: f64,
    screen: &mut f64,
    dscreendt: &mut f64,
    dscreendd: &mut f64,
) -> Result<(), StarError> {
    *screen = 0.0;
    *dscreendt = 0.0;
    *dscreendd = 0.0;
    Ok(())
}

/// Default no-op solver iteration monitor hook (`default_other_solver_monitor`
/// in `star/other/other_solver_monitor.f90:30-45`).
///
/// # Errors
/// Never returns an error in the default implementation (`ierr = 0`).
pub const fn default_other_solver_monitor(
    _model: &StarModel,
    _iter: usize,
    _passed_tol_tests: bool,
    _correction_norm: f64,
    _max_correction: f64,
    _residual_norm: f64,
    _max_residual: f64,
) -> Result<(), StarError> {
    Ok(())
}

/// Default no-op split-burn substep callback (`my_burn_finish_substep` in
/// `star/other/other_split_burn.f90:91-104`).
///
/// # Errors
/// Never returns an error (`ierr = 0`).
pub const fn my_burn_finish_substep(
    _nstp: usize,
    _time: f64,
    _y: &[f64],
) -> Result<(), StarError> {
    Ok(())
}

/// Default no-op split-burn hook (`null_other_split_burn` in
/// `star/other/other_split_burn.f90:31-106`).
///
/// # Errors
/// Never returns an error (`ierr = 0`).
#[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
pub const fn null_other_split_burn(
    _model: &StarModel,
    _k: usize,
    _net_handle: usize,
    _eos_handle: usize,
    _num_isos: usize,
    _num_reactions: usize,
    _t_start: f64,
    _t_end: f64,
    _starting_x: &[f64],
    _times: &[f64],
    _log10_ts_f1: &[f64],
    _log10_rhos_f1: &[f64],
    _etas_f1: &[f64],
    _dxdt_source_term: Option<&[f64]>,
    _rate_factors: &[f64],
    _weak_rate_factor: f64,
    _reaction_qs: &[f64],
    _reaction_neu_qs: &[f64],
    _screening_mode: i32,
    _stptry: f64,
    _max_steps: usize,
    _eps: f64,
    _odescal: f64,
    _use_pivoting: bool,
    _trace: bool,
    _dbg: bool,
    _ending_x: &mut [f64],
    _eps_nuc_categories: &mut [f64],
    _avg_eps_nuc: &mut f64,
    _eps_neu_total: &mut f64,
    _nfcn: &mut usize,
    _njac: &mut usize,
    _nstep: &mut usize,
    _naccpt: &mut usize,
    _nrejct: &mut usize,
) -> Result<(), StarError> {
    Ok(())
}

/// Default `other_surface_PT` sentinel zeroing all [`SurfPt`] outputs and
/// returning `ierr = -1` (`null_other_surface_PT` in
/// `star/other/other_surface_pt.f90:33-63`).
///
/// # Errors
/// Always returns [`StarError::InvalidInput`] matching upstream `ierr = -1`.
pub fn null_other_surface_pt(
    _model: &StarModel,
    _skip_partials: bool,
    surf: &mut SurfPt,
) -> Result<(), StarError> {
    *surf = SurfPt {
        ln_t: 0.0,
        dlnt_dl: 0.0,
        dlnt_dlnr: 0.0,
        dlnt_dlnm: 0.0,
        dlnt_dlnkap: 0.0,
        ln_p: 0.0,
        dlnp_dl: 0.0,
        dlnp_dlnr: 0.0,
        dlnp_dlnm: 0.0,
        dlnp_dlnkap: 0.0,
    };
    Err(StarError::InvalidInput(String::from(
        "null_other_surface_PT: unimplemented \
         (star/other/other_surface_pt.f90:46-56)",
    )))
}

/// Default timestep-limit hook returning [`ExtrasDirective::KeepGoing`]
/// (`null_other_timestep_limit` in `star/other/other_timestep_limit.f90:30-39`).
#[must_use]
pub const fn null_other_timestep_limit(
    _model: &StarModel,
    _skip_hard_limit: bool,
    _dt: f64,
    _dt_limit_ratio: &mut f64,
) -> ExtrasDirective {
    ExtrasDirective::KeepGoing
}

/// Default explicit torque hook zeroing `extra_jdot` and `extra_omegadot`
/// (`default_other_torque` in `star/other/other_torque.f90:30-42`).
///
/// # Errors
/// Never returns an error in the default implementation (`ierr = 0`).
pub fn default_other_torque(model: &mut StarModel) -> Result<(), StarError> {
    model.aux.extra_jdot.fill(0.0);
    model.aux.extra_omegadot.fill(0.0);
    Ok(())
}

/// Default implicit torque hook zeroing `extra_jdot`, `extra_omegadot`, and
/// all six `d_extra_*_domega_*` arrays in `model.aux`
/// (`default_other_torque_implicit` in
/// `star/other/other_torque_implicit.f90:30-46`).
///
/// # Errors
/// Never returns an error in the default implementation (`ierr = 0`).
pub fn default_other_torque_implicit(
    model: &mut StarModel,
) -> Result<(), StarError> {
    model.aux.extra_jdot.fill(0.0);
    model.aux.extra_omegadot.fill(0.0);
    model.aux.d_extra_jdot_domega_m1.fill(0.0);
    model.aux.d_extra_omegadot_domega_m1.fill(0.0);
    model.aux.d_extra_jdot_domega_00.fill(0.0);
    model.aux.d_extra_omegadot_domega_00.fill(0.0);
    model.aux.d_extra_jdot_domega_p1.fill(0.0);
    model.aux.d_extra_omegadot_domega_p1.fill(0.0);
    Ok(())
}

/// Default wind hook returning `0.0` $M_\odot\,\mathrm{yr}^{-1}$
/// (`null_other_wind` in `star/other/other_wind.f90:35-48`).
///
/// # Errors
/// Never returns an error in the default null implementation (`ierr = 0`).
#[allow(clippy::too_many_arguments)]
pub const fn null_other_wind(
    _model: &StarModel,
    _l_surf: f64,
    _m_surf: f64,
    _r_surf: f64,
    _t_surf: f64,
    _x: f64,
    _y: f64,
    _z: f64,
) -> Result<f64, StarError> {
    Ok(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::controls::{StarControls, StarJobControls};
    use spyres_chem::NuclideCatalog;

    fn mini_model(nz: usize) -> StarModel {
        let h1 = NuclideCatalog::builtin_ref()
            .get_nuclide_index("h1")
            .expect("h1");
        StarModel::new(
            nz,
            vec![h1],
            StarJobControls::default(),
            StarControls::default(),
        )
    }

    #[test]
    fn other_b_hooks_smoke() {
        let mut m = mini_model(4);
        m.opacity.fill(0.4);
        let mut kap_fracs = [1.0; NUM_KAP_FRACS];
        let mut kap = 1.0;
        let mut dk_r = 1.0;
        let mut dk_t = 1.0;
        let mut dk_x = [1.0; 1];
        assert!(null_other_kap_get(
            &m,
            0,
            0,
            1,
            &[1],
            &[Some(0)],
            &[1.0],
            0.0,
            5.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            &mut kap_fracs,
            &mut kap,
            &mut dk_r,
            &mut dk_t,
            &mut dk_x,
        )
        .is_err());
        assert_eq!(kap, 0.0);
        assert!(null_other_kap_get_op_mono(
            0,
            1.0,
            0.0,
            5.0,
            false,
            1,
            &[1],
            &[1.0],
            &[1.0],
            false,
            &mut kap,
            &mut dk_r,
            &mut dk_t,
        )
        .is_err());

        let mut mdcf = vec![0.0; 4];
        default_other_mesh_delta_coeff_factor(&m, &mut mdcf).expect("mdcf");
        assert_eq!(mdcf, [1.0; 4]);

        assert_eq!(null_how_many_other_mesh_fcns(&m), 0);
        assert_eq!(how_many_other_mesh_fcns(&m), 1);
        let mut xa_flags = [true; 1];
        null_other_mesh_fcn_data(&m, 1, &mut [], &mut xa_flags, &mut [])
            .expect("null mesh fcn");
        assert!(!xa_flags[0]);

        let mut names = vec![String::new()];
        let mut vals = vec![0.0; 4];
        other_mesh_fcn_data(&m, 1, &mut names, &mut xa_flags, &mut vals)
            .expect("mesh fcn");
        assert_eq!(names[0], "kap_function");
        assert!((vals[0] - 20.0 * log10(0.4)).abs() < 1.0e-12);

        let mut mlt_out = MltResultsOut::default();
        null_other_mlt_results(
            &m,
            0,
            "Cox",
            StarAdOrder1::ZERO,
            StarAdOrder1::ZERO,
            StarAdOrder1::ZERO,
            StarAdOrder1::ZERO,
            StarAdOrder1::ZERO,
            StarAdOrder1::ZERO,
            StarAdOrder1::ZERO,
            StarAdOrder1::ZERO,
            StarAdOrder1::ZERO,
            StarAdOrder1::ZERO,
            StarAdOrder1::ZERO,
            StarAdOrder1::ZERO,
            StarAdOrder1::ZERO,
            0,
            0.7,
            1.0,
            1.0,
            0.0,
            1.8,
            0.0,
            0.0,
            StarAdOrder1::ZERO,
            &mut mlt_out,
        )
        .expect("mlt results");
        assert_eq!(mlt_out, MltResultsOut::default());

        assert!(default_other_momentum(&mut m).is_ok());
        assert!(default_other_momentum_implicit(&mut m).is_ok());
        let mut ierr_opt = Some(42);
        default_other_net_derivs(
            &mut [],
            &mut [],
            0.0,
            0.8,
            8.0,
            1.0e8,
            1.0e2,
            1.0,
            1.0,
            0,
            &[],
            false,
            true,
            &mut ierr_opt,
        );
        assert_eq!(ierr_opt, Some(42));

        let neu = null_other_neu(
            &m,
            0,
            1.0e9,
            9.0,
            1.0e4,
            4.0,
            12.0,
            6.0,
            7.5,
            NeuFlags::all(),
        )
        .expect("neu_get");
        assert!(neu.total.val > 0.0);

        m.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.opacity_factor = 1.25;
        }).unwrap();
        let mut op_fac = vec![0.0; 4];
        default_other_opacity_factor(&m, &mut op_fac).expect("op_fac");
        assert_eq!(op_fac, [1.25; 4]);

        let (mut ka, mut kb) = (0, 0);
        let (mut dd, mut vv) = ([1.0], [1.0]);
        assert!(null_other_overshooting_scheme(
            &m, 0, 0, &mut ka, &mut kb, &mut dd, &mut vv
        )
        .is_err());
        assert_eq!((ka, kb, dd[0], vv[0]), (-1, -1, 0.0, 0.0));

        assert!(default_other_photo_read(&mut m, 1).is_ok());
        default_other_photo_write(&m, 1);

        let mut ep = vec![StarAdOrder1::constant(3.0); 4];
        default_other_pressure(&m, &mut ep).expect("pressure");
        assert_eq!(ep[0].val, 0.0);

        let tf = TFactors::from_temp(1.0e8);
        let mut rate = 2.5;
        default_other_rate_get("r_c12_ag_o16", 1.0e8, &tf, &mut rate)
            .expect("rate");
        assert_eq!(rate, 2.5);
        assert_eq!(default_other_remove_surface(&m).expect("remove"), 0);

        let sc = ScreenInfo {
            temp: 1.0e8,
            den: 1.0e2,
            log_t: 8.0,
            log_rho: 2.0,
            zbar: 1.0,
            abar: 1.0,
            z2bar: 1.0,
            ..ScreenInfo::default()
        };
        let (mut scr, mut dscr_t, mut dscr_d) = (1.0, 1.0, 1.0);
        default_other_screening(
            &sc,
            1.0,
            1.0,
            1.0,
            1.0,
            &mut scr,
            &mut dscr_t,
            &mut dscr_d,
        )
        .expect("screen");
        assert_eq!((scr, dscr_t, dscr_d), (0.0, 0.0, 0.0));

        assert!(
            default_other_solver_monitor(&m, 1, true, 0.0, 0.0, 0.0, 0.0)
                .is_ok()
        );
        assert!(my_burn_finish_substep(1, 1.0, &[]).is_ok());

        let (mut avg_e, mut neu_e) = (0.0, 0.0);
        let (mut nfcn, mut njac, mut nstep, mut naccpt, mut nrejct) =
            (0, 0, 0, 0, 0);
        assert!(null_other_split_burn(
            &m,
            0,
            0,
            0,
            1,
            0,
            0.0,
            1.0,
            &[],
            &[],
            &[],
            &[],
            &[],
            None,
            &[],
            1.0,
            &[],
            &[],
            0,
            0.0,
            10,
            1.0e-6,
            1.0e-6,
            false,
            false,
            false,
            &mut [],
            &mut [],
            &mut avg_e,
            &mut neu_e,
            &mut nfcn,
            &mut njac,
            &mut nstep,
            &mut naccpt,
            &mut nrejct,
        )
        .is_ok());

        let mut surf = SurfPt {
            ln_t: 1.0,
            dlnt_dl: 1.0,
            dlnt_dlnr: 1.0,
            dlnt_dlnm: 1.0,
            dlnt_dlnkap: 1.0,
            ln_p: 1.0,
            dlnp_dl: 1.0,
            dlnp_dlnr: 1.0,
            dlnp_dlnm: 1.0,
            dlnp_dlnkap: 1.0,
        };
        assert!(null_other_surface_pt(&m, false, &mut surf).is_err());
        assert_eq!(surf.ln_t, 0.0);

        let mut dt_ratio = 1.0;
        assert_eq!(
            null_other_timestep_limit(&m, false, 1.0, &mut dt_ratio),
            ExtrasDirective::KeepGoing
        );

        m.aux.extra_jdot.fill(2.0);
        m.aux.d_extra_omegadot_domega_p1.fill(3.0);
        default_other_torque(&mut m).expect("torque");
        assert!(m.aux.extra_jdot.iter().all(|&v| v == 0.0));
        default_other_torque_implicit(&mut m).expect("torque implicit");
        assert!(m.aux.d_extra_omegadot_domega_p1.iter().all(|&v| v == 0.0));

        assert_eq!(
            null_other_wind(&m, 1.0, 1.0, 1.0, 1.0, 0.7, 0.28, 0.02)
                .expect("wind"),
            0.0
        );
    }
}
