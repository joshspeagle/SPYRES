// SPDX-License-Identifier: GPL-3.0-or-later
//! Face-centered temperature gradients, Mixing-Length Theory, Time-Dependent
//! Convection, Semiconvection, and Thermohaline Mixing (`set_mlt_vars`,
//! `do1_mlt_2`, `check_for_redo_MLT`, `set_gradT_excess_alpha` in
//! `star/private/turb_info.f90` and `star/private/turb_support.f90`), and
//! top-level microphysics/hydro variable evaluation (`set_hydro_vars` in
//! `star/private/hydro_vars.f90`).

use spyres_autodiff::{f_max_mesa, f_min_mesa};
use spyres_const::{
    MixingType, BOLTZ_SIGMA, CGAS, CLIGHT, CRAD, FOUR_PI, LN10,
};
use spyres_eos::{
    I_CHI_RHO, I_CHI_T, I_CP, I_GAMMA1, I_GRAD_AD, I_PHASE,
};
use spyres_turb::{
    set_mlt, set_semiconvection, set_tdc, set_thermohaline, MltInputs,
    MltOption, MltParams, SemiconvectionInputs, SemiconvectionParams,
    TdcInputs, TdcParams, ThermohalineInputs, ThermohalineOption,
    ThermohalineParams,
};

use crate::controls::StarError;
pub use crate::hydro::brunt_surf::{do_brunt_b, do_brunt_n2, eval_surf_bc};
use crate::micro::cache::MicrophysicsCache;
use crate::mix::mixing_state::driving_species_for_cid;
use crate::state::model::StarModel;
use crate::state::star_ad::{
    StarAdExt, StarAdOrder1, I_LND_00, I_LND_M1, I_L_00,
};

/// Evaluates face-centered radiative, adiabatic, Ledoux, and actual temperature
/// gradients ($\nabla_{\mathrm{rad}}, \nabla_{\mathrm{ad}}, \nabla_L, \nabla_T$),
/// pressure scale height $H_P$, convective velocity $v_{\mathrm{conv}}$, and
/// diffusivity $D_{\mathrm{MLT}}$ with 3-cell stencil [`StarAdOrder1`] partials
/// across all faces `k = 0..nz` (`set_mlt_vars` in
/// `star/private/turb_info.f90:40-67`).
///
/// Writes only to MLT outputs (`mlt_mixing_type`, `mlt_d`, `mlt_cdc`, `mlt_vc`,
/// `mlt_gamma`, `mlt_mixing_length`, `gradt`, `gradr`, `gradl`, `grada_face`,
/// `scale_height`) and never overwrites `model.mixing_type`, `model.d_mix`, or
/// `model.conv_vel`.
///
/// # Errors
/// Returns [`StarError::MicrophysicsError`] if `set_mlt` / `set_tdc` fails at
/// any face.
pub fn set_mlt_vars(model: &mut StarModel) -> Result<(), StarError> {
    // `start_time` / `update_time(..., s% time_mlt)` (`star/private/turb_info.f90:51, 65`).
    let timing_start = model.aux.timing.start_time();
    let timed = set_mlt_vars_timed_body(model);
    model.aux.timing.update_time(
        timing_start,
        crate::state::timing::TimeBucket::Mlt,
    );
    timed
}

/// The body of [`set_mlt_vars`], between its timers.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn set_mlt_vars_timed_body(model: &mut StarModel) -> Result<(), StarError> {
    let nz = model.nz;
    if nz == 0 {
        return Ok(());
    }
    if model.aux.fixed_gradr_sticky.len() != nz {
        model.aux.fixed_gradr_sticky.resize(nz, false);
    }
    if model.aux.mixing.mlt_mixing_type.len() != nz {
        model.aux.mixing.resize(nz);
    }
    // Upstream `set_mlt_vars` (`star/private/turb_info.f90:40-67`) does not
    // clear `fixed_gradr_for_rest_of_solver_iters`; `set_hydro_vars` does,
    // under `.not. skip_mixing_info` (`star/private/hydro_vars.f90:567-570`).
    set_mlt_vars_range(model, 0, nz - 1)
}

/// Refreshes the rotation information that `set_hydro_vars` sets before the
/// gradients (`star/private/hydro_vars.f90:539-543`), whether or not MLT is
/// evaluated; [`rotation_info_refreshed`] says when.
/// Upstream reads `j_rot` as it stands: it is set where `omega` is set
/// (`read_model.f90:102-129`, `set_uniform_omega` in
/// `hydro_rotation.f90:492-535`), not here.
fn refresh_rotation_info(model: &mut StarModel) -> Result<(), StarError> {
    if model.controls.rotation_flag {
        crate::hydro::rotation::require_rotation_hooks(model)?;
        crate::hydro::rotation::set_rotation_info(model, true);
    }
    Ok(())
}

/// Whether `set_hydro_vars` with `skips` runs `set_rotation_info`: upstream's
/// `.not. skip_rotation .or. w_div_wc_flag` (`star/private/hydro_vars.f90:539`),
/// where only the solver's skip set has `skip_rotation`
/// (`star/private/solver_support.f90:832`). A caller that keeps the rotation
/// information ([`set_hydro_vars_keep_rotation_info`]) has no upstream
/// `set_hydro_vars` at that point.
pub(crate) fn rotation_info_refreshed(
    model: &StarModel,
    skips: SetHydroVarsSkips,
) -> bool {
    if skips.solver || skips.rotation {
        model.controls.w_div_wc_flag
    } else {
        !skips.keep_rotation_info
    }
}

/// Evaluates `do1_mlt_2` over the inclusive face range `k_lo..=k_hi` and
/// applies `make_gradr_sticky_in_solver_iters` after solver iteration 3
/// (`set_mlt_vars` in `star/private/turb_info.f90:40-67`).
///
/// Upstream reads the OpenMP-private `make_gradr_sticky_in_solver_iters`
/// also for faces whose `do1_mlt_2` left through `set_no_mixing` before
/// assigning it (`turb_info.f90:138-200, 213`), so it holds whatever the same
/// thread's previous face stored, which depends on the OpenMP schedule.
/// Measured in MESA `26.4.1` (`benchmarks/fortran_mesa/sticky_gradr_tap`):
/// such reads are `.true.` in `pisn` (17 of 217) and `ccsn_IIp` (6,837 of
/// 8,500). SPYRES uses `false` for those faces, deterministically (project
/// lead's decision; deferred issue for the departure).
///
/// # Errors
/// Returns [`StarError::MicrophysicsError`] if any face MLT/TDC evaluation fails.
pub(crate) fn set_mlt_vars_range(
    model: &mut StarModel,
    k_lo: usize,
    k_hi: usize,
) -> Result<(), StarError> {
    let nz = model.nz;
    // `do k = nzlo, nzhi` (`star/private/turb_info.f90:52`): an empty range
    // does nothing, and a face outside `1..nz` fails in `do1_mlt_2`.
    if k_lo > k_hi {
        return Ok(());
    }
    if model.aux.fixed_gradr_sticky.len() != nz {
        model.aux.fixed_gradr_sticky.resize(nz, false);
    }
    if model.aux.mixing.mlt_mixing_type.len() != nz {
        model.aux.mixing.resize(nz);
    }
    // `s% solver_iter > 3` (`star/private/turb_info.f90:56`).
    let solver_iter = model.aux.solver_iter;
    // `star/private/turb_info.f90:52-63`: every face is evaluated, a failing
    // face only sets `ierr`, and the sticky update reads the
    // `make_gradr_sticky_in_solver_iters` that `do1_mlt_2` set before failing.
    let mut first_err = None;
    for k in k_lo..=k_hi {
        let (make_sticky, res) = do1_mlt_2_with_sticky(model, k, None, None);
        if make_sticky && solver_iter > 3 {
            check_fixed_gradr_defined(model, "turb_info.f90:57")?;
            if !model.aux.fixed_gradr_sticky[k] {
                model.aux.fixed_gradr_sticky[k] =
                    model.aux.mixing.mlt_mixing_type[k] == MixingType::NoMixing;
            }
        }
        if let Err(e) = res {
            first_err.get_or_insert(e);
        }
    }
    first_err.map_or(Ok(()), Err)
}

/// Updates Lagrangian mass-diffusion coefficients `model.sig` from `model.d_mix`
/// by delegating to [`crate::mix::mix_info::compute_convection_sigmas`].
pub fn update_sig_from_d_mix(model: &mut StarModel) -> Result<(), StarError> {
    let eff_mix_factor = if model.controls.do_mix {
        model.controls.mix_factor
    } else {
        0.0
    };
    crate::mix::mix_info::compute_convection_sigmas(
        model,
        model.dt,
        eff_mix_factor,
        model.controls.sig_term_limit,
    )
}

/// Switches face `k` to radiative transport for MLT variables
/// (`switch_to_radiative` in `star/private/turb_info.f90:389-399`).
pub fn switch_to_radiative(model: &mut StarModel, k: usize) {
    model.aux.mixing.mlt_mixing_type[k] = MixingType::NoMixing;
    model.aux.mixing.mlt_mixing_length[k] = 0.0;
    model.mlt_d[k] = 0.0;
    model.mlt_cdc[k] = 0.0;
    model.mlt_vc[k] = 0.0;
    model.gradt_ad[k] = model.gradr_ad[k];
    model.gradt[k] = model.gradt_ad[k].val;
    // Upstream `switch_to_radiative` leaves `s% gradT_sub_grada(k)` as it was
    // (`star/private/turb_info.f90:389-399`); only `adjust_gradT_fraction`
    // writes it (`turb_info.f90:354`).
}

/// `starspot_tweak_gradr` (`star/private/starspots.f90:41-66`): divides
/// `gradr` by `fspot*xspot_of_r^4 + 1 - fspot`, with
/// `xspot_of_r = (P - PB_i)/P`, outside relaxation and the first model of a
/// run.
fn starspot_tweak_gradr(
    model: &StarModel,
    p: StarAdOrder1,
    gradr: StarAdOrder1,
) -> StarAdOrder1 {
    if !model.aux.doing_relax && !model.doing_first_model_of_run {
        let c = &model.controls;
        let mu_ideal_gas = model.mu[0];
        let r2 = spyres_math::pow2(model.r[0]);
        let teff_local =
            spyres_math::pow(model.lum[0] / (FOUR_PI * BOLTZ_SIGMA * r2), 0.25);
        let pb_i =
            (CGAS * model.rho[0] / mu_ideal_gas) * (1.0 - c.xspot) * teff_local;
        let xspot_of_r = (p - pb_i) / p;
        gradr / (xspot_of_r.pow4() * c.fspot + 1.0 - c.fspot)
    } else {
        gradr
    }
}

/// `gradr_factor` of `do1_mlt_2` at face `k` (`star/private/turb_info.f90:85,
/// 125-129`), an `auto_diff_real_star_order1`: `ft_rot/fp_rot*gradr_factor(k)`
/// with the rotation correction, else `gradr_factor(k)`.
///
/// `ft_rot` and `fp_rot` are `auto_diff_real_star_order1`
/// (`star_data/public/star_data_step_work.inc:153`) and carry the `lnR_00`
/// partials that `set_rotation_info` gives them, nonzero with a tidal
/// deformation hook (`star/private/hydro_rotation.f90:568-573`,
/// `binary/private/binary_roche_deformation.f90:284-285`), and with
/// `w_div_wc_flag` their `i_w_div_wc_00` partials (`hydro_rotation.f90:799-804`).
/// `ft_rot/fp_rot` is `div_self`
/// (`auto_diff/private/auto_diff_real_star_order1_module.f90:1069-1075`): value
/// `ft * powm1(fp) = ft * (1.0 / fp)` and partials
/// `(dft*fp - ft*dfp)*powm1(pow2(fp))`, not the product rule of
/// `ft * powm1(fp)`, which rounds differently.
pub(crate) fn eval_gradr_factor_ad(
    model: &StarModel,
    k: usize,
) -> StarAdOrder1 {
    let base_gradr_fac = model.aux.mixing.gradr_factor[k];
    if model.controls.rotation_flag
        && model.controls.mix_wind.mlt_use_rotation_correction
    {
        let fp = crate::hydro::rotation::wrap_fp_rot_00(model, k);
        let ft = crate::hydro::rotation::wrap_ft_rot_00(model, k);
        (ft / fp) * base_gradr_fac
    } else {
        StarAdOrder1::constant(base_gradr_fac)
    }
}

/// `s% fixed_gradr_for_rest_of_solver_iters(k)` is a logical array that
/// `star/private/alloc.f90:1036` allocates without a value
/// (`do1D_logical`, `:2269-2270`, fills it only under `zero_when_allocate`).
/// The only store that defines it before `turb_info.f90:57,220` read it is
/// `hydro_vars.f90:568-570`, the only clear upstream has, which runs only when
/// `make_gradr_sticky_in_solver_iters` is set. With sticky mode reached
/// through `min_logT_for_make_gradr_sticky_in_solver_iters` alone, upstream
/// reads an element nothing has set (with `zero_when_allocate` the array is
/// `.false.` and defined, so there is no error). A logical is not initialised by
/// `-finit-real=snan`, so there is no defined value to reproduce: an
/// explicit error at the consuming read (`#1516`, `#1491`).
fn check_fixed_gradr_defined(
    model: &StarModel,
    site: &str,
) -> Result<(), StarError> {
    if model.controls.mix_wind.make_gradr_sticky_in_solver_iters
        || model.controls.mix_wind.zero_when_allocate
    {
        return Ok(());
    }
    Err(StarError::InvalidInput(format!(
        "star/private/{site} reads fixed_gradr_for_rest_of_solver_iters, \
         which hydro_vars.f90:568-570 clears only when \
         make_gradr_sticky_in_solver_iters is true; sticky mode here comes \
         from min_logT_for_make_gradr_sticky_in_solver_iters alone, so \
         upstream reads an unset logical (#1516, #1491)"
    )))
}

/// Evaluates MLT/TDC/semiconvective/thermohaline quantities at a single face `k`
/// (`do1_mlt_2` in `star/private/turb_info.f90:70-334` and `do1_mlt_eval` /
/// `Get_results` in `star/private/turb_support.f90:111-510`).
///
/// Returns `Ok(make_gradr_sticky_in_solver_iters)`.
///
/// # Errors
/// Returns [`StarError::MicrophysicsError`] if `k >= nz`, `gradr_factor` is
/// non-finite, or `set_mlt` / `set_tdc` / `set_semiconvection` /
/// `set_thermohaline` fails.
pub fn do1_mlt_2(
    model: &mut StarModel,
    k: usize,
    mixing_length_alpha_in: Option<f64>,
    gradl_composition_term_in: Option<f64>,
) -> Result<bool, StarError> {
    let (sticky, res) = do1_mlt_2_with_sticky(
        model,
        k,
        mixing_length_alpha_in,
        gradl_composition_term_in,
    );
    res.map(|()| sticky)
}

/// [`do1_mlt_2`] returning its `make_gradr_sticky_in_solver_iters` output
/// beside the result, as `set_mlt_vars` reads it whether or not the call
/// failed (`star/private/turb_info.f90:54-62`). Faces that leave through
/// `set_no_mixing` before `turb_info.f90:213` never assign the argument
/// upstream; they report `false` here (see [`set_mlt_vars_range`]).
pub(crate) fn do1_mlt_2_with_sticky(
    model: &mut StarModel,
    k: usize,
    mixing_length_alpha_in: Option<f64>,
    gradl_composition_term_in: Option<f64>,
) -> (bool, Result<(), StarError>) {
    let mut sticky = false;
    let res = do1_mlt_2_impl(
        model,
        k,
        mixing_length_alpha_in,
        gradl_composition_term_in,
        &mut sticky,
    );
    (sticky, res)
}

fn do1_mlt_2_impl(
    model: &mut StarModel,
    k: usize,
    mixing_length_alpha_in: Option<f64>,
    gradl_composition_term_in: Option<f64>,
    sticky_out: &mut bool,
) -> Result<(), StarError> {
    let nz = model.nz;
    if k >= nz {
        // `write(*,3) 'bad k for do1_mlt', k, nz` and `ierr = -1`
        // (`star/private/turb_info.f90:100-105`), with 1-based `k`.
        let wide = |i: usize| {
            spyres_kap::op_mono::fortran_write::i_w(
                i64::try_from(i).unwrap_or(i64::MAX),
                12,
            )
        };
        println!(
            "{}{}{}",
            spyres_kap::op_mono::fortran_write::a55("bad k for do1_mlt"),
            wide(k + 1),
            wide(nz)
        );
        return Err(StarError::MicrophysicsError(format!(
            "bad k for do1_mlt_2: k={k}, nz={nz}"
        )));
    }
    if model.aux.mixing.mlt_mixing_type.len() != nz {
        model.aux.mixing.resize(nz);
    }

    let mixing_length_alpha =
        mixing_length_alpha_in.unwrap_or(model.controls.mixing_length_alpha);
    let gradl_composition_term = if let Some(b_in) = gradl_composition_term_in {
        b_in
    } else if model.controls.use_ledoux_criterion {
        model.aux.mixing.gradl_composition_term[k]
    } else {
        0.0
    };

    // Mirror upstream face helpers (`star/private/star_utils.f90:3788-3794`,
    // `:4001`), which return the cell value at `k == 0` and only call
    // `get_face_weights` on interior faces `k > 0`.
    let weights = if k == 0 {
        None
    } else {
        Some(model.get_face_weights(k)?)
    };

    // Match `wrap_d_00` and `wrap_T_00` (`auto_diff_support.f90:257-276`),
    // reading `model.rho[k]` and `model.t[k]` directly (reproduces upstream
    // `#169 / #277` during `predictive_mix` trial MLT calls).
    let rho_00 =
        StarAdOrder1::from_dlnd_dlnt_00(model.rho[k], model.rho[k], 0.0);
    let t_00 = StarAdOrder1::from_dlnd_dlnt_00(model.t[k], 0.0, model.t[k]);
    // `get_Peos_face` (`star/private/star_utils.f90:3846-3856`) from
    // `wrap_Peos_00`/`wrap_Peos_m1` (`auto_diff_support.f90:550-570`).
    let p_00 = crate::hydro::momentum::wrap_peos_00(model, k);

    let (rho_f, t_f, p_f) = if let Some((alfa, beta_w)) = weights {
        let km1 = k - 1;
        let rho_m1 = StarAdOrder1::from_dlnd_dlnt_m1(
            model.rho[km1],
            model.rho[km1],
            0.0,
        );
        let t_m1 =
            StarAdOrder1::from_dlnd_dlnt_m1(model.t[km1], 0.0, model.t[km1]);
        let p_m1 = crate::hydro::momentum::wrap_peos_m1(model, k);
        (
            rho_00 * alfa + rho_m1 * beta_w,
            t_00 * alfa + t_m1 * beta_w,
            p_00 * alfa + p_m1 * beta_w,
        )
    } else {
        (rho_00, t_00, p_00)
    };
    // `get_Prad_face = crad*pow4(get_T_face(s,k))/3d0`
    // (`star/private/star_utils.f90:3838-3843`): the face radiation pressure
    // comes from the face temperature, not from the cell pressures.
    let prad_f = CRAD * t_f.pow4() / 3.0;

    let kap_f = model.interp_cell_ad_to_face(
        &model.opacity,
        &model.d_opacity_dlnd,
        &model.d_opacity_dlnt,
        k,
    );
    // `get_grada_face` (`star/private/star_utils.f90:3941-3960`).
    let mut grada_face_ad =
        model.interp_eos_ad_to_face(&model.grada, I_GRAD_AD, k);
    if model.aux.have_mlt_vc
        && model.aux.okay_to_set_mlt_vc
        && model.controls.include_mlt_pturb_in_thermodynamic_gradients
        && model.controls.mlt_pturb_factor > 0.0
        && k > 0
    {
        // `:3953-3959`.
        let gamma1_face =
            model.interp_eos_ad_to_face(&model.gamma1, I_GAMMA1, k);
        let mlt_pturb_ad = model.controls.mlt_pturb_factor
            * spyres_math::pow2(model.aux.mlt_vc_old[k])
            * rho_f
            / 3.0;
        let alpha = mlt_pturb_ad / (p_f * gamma1_face);
        grada_face_ad =
            grada_face_ad * (p_f + mlt_pturb_ad) / (p_f * (1.0 + alpha));
    }
    let cp_f = model.interp_eos_ad_to_face(&model.cp, I_CP, k);
    let chi_rho_f = model.interp_eos_ad_to_face(&model.chi_rho, I_CHI_RHO, k);
    let chi_t_f = model.interp_eos_ad_to_face(&model.chi_t, I_CHI_T, k);

    // `wrap_r_00` (`star/private/auto_diff_support.f90:922-929`, `#1349`).
    let r_k = crate::hydro::momentum::wrap_r_00(model, k);
    let lum_k = StarAdOrder1::variable(model.lum[k], I_L_00);
    let cgrav_k = model.cgrav[k];
    let m_grav_k = model.m_grav[k];
    let gm_k = cgrav_k * m_grav_k;
    // Upstream `get_scale_height_face` (`star_utils.f90:4001`) and
    // `Get_results` (`turb_support.f90:159, 259-262`) use spherical
    // `G*m_grav/r^2` with `wrap_r_00` whenever
    // `include_mlt_in_velocity_time_centering` is `.false.` (#888).
    let grav_f = gm_k / (r_k * r_k);
    // `get_scale_height_face` (`star/private/star_utils.f90:3993-4018`).
    let use_rsp_hp = model.controls.use_rsp_form_of_scale_height && k > 0;
    let hp_std = if let Some((alfa, beta_w)) = weights.filter(|_| use_rsp_hp) {
        // `(alfa*(wrap_Peos_00)/wrap_d_00 + beta*(wrap_Peos_m1)/wrap_d_m1)/grav`
        // (`:4002-4003`).
        let rho_m1 = StarAdOrder1::from_dlnd_dlnt_m1(
            model.rho[k - 1],
            model.rho[k - 1],
            0.0,
        );
        let p_m1 = crate::hydro::momentum::wrap_peos_m1(model, k);
        ((p_00 * alfa) / rho_00 + (p_m1 * beta_w) / rho_m1) / grav_f
    } else {
        p_f / (grav_f * rho_f)
    };
    let scale_height_ad = if model.controls.mix_wind.alt_scale_height_flag {
        // `:4009-4016` read the locals `P` and `rho`, which the RSP form
        // leaves unset (undefined upstream, #169).
        if use_rsp_hp {
            return Err(StarError::InvalidInput(String::from(
                "get_scale_height_face: alt_scale_height_flag with \
                 use_rsp_form_of_scale_height reads unset P and rho \
                 (star/private/star_utils.f90:4009-4016; #169, #1989)",
            )));
        }
        let hp_alt = (p_f / cgrav_k).sqrt() / rho_f;
        if hp_alt.val < hp_std.val {
            hp_alt
        } else {
            hp_std
        }
    } else {
        hp_std
    };

    // `get_gradr_face` (`star/private/star_utils.f90:3963-3990`): with
    // `include_mlt_in_velocity_time_centering`, `L` is time-centred
    // (`:3973-3982`; the time-centred `r` there is unused).
    let tc_mlt = model.controls.include_mlt_in_velocity_time_centering;
    let lum_tc = if tc_mlt {
        let l_theta = crate::hydro::energy::eval_l_theta(model, k);
        lum_k * l_theta + (1.0 - l_theta) * model.lum_start[k]
    } else {
        lum_k
    };
    let gradr_base = p_f * kap_f * lum_tc
        / (4.0 * FOUR_PI * CLIGHT * m_grav_k * cgrav_k * prad_f);
    let gradr_factor = eval_gradr_factor_ad(model, k);
    // `is_bad_num(gradr_factor% val)` (`star/private/turb_info.f90:130-133`).
    if !gradr_factor.val.is_finite() {
        return Err(StarError::MicrophysicsError(format!(
            "non-finite gradr_factor at face {k}: {}",
            gradr_factor.val
        )));
    }
    // `gradr_ad = gradr_ad*gradr_factor`, a product of two
    // `auto_diff_real_star_order1` values (`star/private/turb_info.f90:134`).
    let gradr_ad = gradr_base * gradr_factor;

    let mw = &model.controls.mix_wind;

    // Early no-mixing gates (`star/private/turb_info.f90:138-223`).
    if k == 0 && mw.mlt_make_surface_no_mixing {
        set_no_mixing_face(
            model,
            k,
            grada_face_ad,
            gradr_ad,
            scale_height_ad,
            mixing_length_alpha,
            MixingType::NoMixing,
        );
        return Ok(());
    }

    let crystal_pad = mw.min_dq * model.m[0] * 0.5;
    let phase_k = model.eos_res.get(k).ok_or_else(|| {
        StarError::InvalidInput(format!(
            "do1_mlt_2: eos results unset at cell {k} for nz = {nz}"
        ))
    })?[I_PHASE];
    let m_cryst = model.aux.crystal_core_boundary_mass;
    let m_mix = model.aux.phase_sep_mixing_mass;
    // `turb_info.f90:143-159` tests the boundary masses without a sign gate;
    // the `-1` sentinels (`init.f90:770-771`) never satisfy either test.
    if (phase_k > 0.5 && model.mu[k] > 1.7)
        || m_cryst + crystal_pad > model.m[k]
    {
        set_no_mixing_face(
            model,
            k,
            grada_face_ad,
            gradr_ad,
            scale_height_ad,
            mixing_length_alpha,
            MixingType::Crystallized,
        );
        return Ok(());
    }

    if model.m[k] <= m_mix {
        set_no_mixing_face(
            model,
            k,
            grada_face_ad,
            gradr_ad,
            scale_height_ad,
            mixing_length_alpha,
            MixingType::PhaseSeparationMixing,
        );
        return Ok(());
    }

    // `s% lnT_start(k)/ln10 > s% max_logT_for_mlt` (`turb_info.f90:161`),
    // read as stored.
    let lnt_start_k = *model.ln_t_start.get(k).ok_or_else(|| {
        StarError::InvalidInput(format!(
            "do1_mlt_2: lnT_start has {} entries for nz = {nz}",
            model.ln_t_start.len()
        ))
    })?;
    if lnt_start_k / LN10 > mw.max_logt_for_mlt {
        set_no_mixing_face(
            model,
            k,
            grada_face_ad,
            gradr_ad,
            scale_height_ad,
            mixing_length_alpha,
            MixingType::NoMixing,
        );
        return Ok(());
    }

    if mw.no_mlt_below_shock && (model.controls.u_flag || model.controls.v_flag)
    {
        let vel = if model.controls.u_flag {
            &model.u
        } else {
            &model.v
        };
        if vel_sized(vel.len(), nz)? {
            for i in (0..k).rev() {
                let cs = model.csound[i];
                if vel[i + 1] >= cs && vel[i] < cs {
                    set_no_mixing_face(
                        model,
                        k,
                        grada_face_ad,
                        gradr_ad,
                        scale_height_ad,
                        mixing_length_alpha,
                        MixingType::NoMixing,
                    );
                    return Ok(());
                }
            }
        }
    }

    let cs_start_k = *model.aux.csound_start.get(k).ok_or_else(|| {
        StarError::InvalidInput(format!(
            "do1_mlt_2: csound_start unset at cell {k} for nz = {nz}"
        ))
    })?;
    if cs_start_k > 0.0 && (model.controls.u_flag || model.controls.v_flag) {
        let vel = if model.controls.u_flag {
            &model.u_start
        } else {
            &model.v_start
        };
        if vel_sized(vel.len(), nz)? {
            let mut no_mix = vel[k] / 1.0e5 > mw.max_v_for_convection
                || model.q[k] > mw.max_q_for_convection_with_hydro_on
                || vel[k].abs() >= cs_start_k * mw.max_v_div_cs_for_convection;
            if !no_mix && model.controls.u_flag {
                let abs_du_div_cs = if k == 0 {
                    1.0e99
                } else if k + 1 < nz {
                    // `turb_info.o:16a7..16af`: `maxsd(|u[k]-u[k+1]|, |u[k]-u[k-1]|)`.
                    f_max_mesa(
                        (vel[k] - vel[k - 1]).abs(),
                        (vel[k] - vel[k + 1]).abs(),
                    ) / cs_start_k
                } else {
                    0.0
                };
                if abs_du_div_cs > mw.max_abs_du_div_cs_for_convection {
                    no_mix = true;
                }
            }
            if no_mix {
                set_no_mixing_face(
                    model,
                    k,
                    grada_face_ad,
                    gradr_ad,
                    scale_height_ad,
                    mixing_length_alpha,
                    MixingType::NoMixing,
                );
                return Ok(());
            }
        }
    }

    let mut make_gradr_sticky = mw.make_gradr_sticky_in_solver_iters;
    if !make_gradr_sticky
        && mw.min_logt_for_make_gradr_sticky_in_solver_iters < 1.0e20
    {
        let max_lnt_start = if model.ln_t_start.len() == nz {
            model
                .ln_t_start
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, |acc, x| f_max_mesa(x, acc))
        } else {
            model
                .ln_t
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, |acc, x| f_max_mesa(x, acc))
        };
        make_gradr_sticky = max_lnt_start / LN10
            >= mw.min_logt_for_make_gradr_sticky_in_solver_iters;
    }
    *sticky_out = make_gradr_sticky;
    // `star/private/turb_info.f90:220`: no solver-iteration test here.
    if make_gradr_sticky {
        check_fixed_gradr_defined(model, "turb_info.f90:220")?;
    }
    if make_gradr_sticky && model.aux.fixed_gradr_sticky[k] {
        set_no_mixing_face(
            model,
            k,
            grada_face_ad,
            gradr_ad,
            scale_height_ad,
            mixing_length_alpha,
            MixingType::NoMixing,
        );
        return Ok(());
    }

    let tap_on = crate::io::replay_tap::active(model);

    // `Get_results` (`star/private/turb_support.f90:198-510`) reads
    // `s% MLT_option`, which `steps_before_use_TDC` switches at the start of
    // each step (`crate::hydro::tdc_hydro::set_mlt_option_for_new_step`).
    let mlt_opt = model.controls.mlt_option;
    let use_other_mlt = model.controls.use_other_mlt_results;

    // `do1_mlt_eval` (`star/private/turb_support.f90:139-161`): with
    // `include_mlt_in_velocity_time_centering`, `P`, `L` and `r` are
    // time-centred before `Get_results`.
    let (p_e, l_e, r_e) = if tc_mlt {
        let c = &model.controls;
        let p_theta = if c.using_velocity_time_centering
            && c.include_p_in_velocity_time_centering
            && model.ln_t[k] / LN10
                <= c.max_logt_for_include_p_and_l_in_velocity_time_centering
        {
            c.p_theta_for_velocity_time_centering
        } else {
            1.0
        };
        let peos_face_start =
            *model.aux.peos_face_start.get(k).ok_or_else(|| {
                StarError::InvalidInput(String::from(
                    "do1_mlt_eval: Peos_face_start unset \
                     (star/private/struct_burn_mix.f90:300)",
                ))
            })?;
        (
            p_f * p_theta + (1.0 - p_theta) * peos_face_start,
            lum_tc,
            crate::hydro::tdc_hydro::otc_r_00(model, k),
        )
    } else {
        (p_f, lum_k, r_k)
    };
    let lambda_f = scale_height_ad * mixing_length_alpha;

    // `starspot_tweak_gradr` before `Get_results`
    // (`star/private/turb_support.f90:183-187`,
    // `star/private/starspots.f90:41-66`): `Get_results` sees the spotted
    // `gradr`, while `store_results` keeps `gradr_in` in `s% gradr`
    // (`star/private/turb_info.f90:277-278`).
    let gradr_spot = if model.controls.do_starspots && !use_other_mlt {
        starspot_tweak_gradr(model, p_e, gradr_ad)
    } else {
        gradr_ad
    };

    // `star/private/turb_support.f90:176-188`: `other_mlt_results` or
    // `Get_results`.
    let res = if use_other_mlt {
        let Some(hook) = model.aux.other_mlt_results.clone() else {
            return Err(StarError::InvalidInput(String::from(
                "use_other_mlt_results with no other_mlt_results installed: \
                 the default null_other_mlt_results leaves mixing_type, gradT, \
                 Y_face, conv_vel, D and Gamma unset \
                 (star/other/other_mlt_results.f90; #169)",
            )));
        };
        let (dv_f, e_f) = face_dv_and_energy(model, k, weights, rho_f);
        let args = crate::state::aux_hooks::OtherMltResultsArgs {
            k,
            mlt_option: mlt_opt,
            r: r_e,
            l: l_e,
            t: t_f,
            p: p_e,
            opacity: kap_f,
            rho: rho_f,
            dv: dv_f,
            chi_rho: chi_rho_f,
            chi_t: chi_t_f,
            cp: cp_f,
            gradr: gradr_ad,
            grada: grada_face_ad,
            scale_height: scale_height_ad,
            iso: model
                .aux
                .mixing
                .dominant_iso_for_thermohaline
                .get(k)
                .copied()
                .unwrap_or(0),
            xh1: other_mlt_results_xh1(model, k)?,
            cgrav: cgrav_k,
            m: m_grav_k,
            gradl_composition_term,
            mixing_length_alpha,
            alpha_semiconvection: model.controls.alpha_semiconvection,
            thermohaline_coeff: model.controls.thermohaline_coeff,
            energy: e_f,
        };
        let out = hook.0.call(model, &args)?;
        spyres_turb::TurbOutput {
            gamma: out.gamma,
            grad_t: out.grad_t,
            y_face: out.y_face,
            conv_vel: out.conv_vel,
            d: out.d,
            mixing_type: out.mixing_type,
        }
    } else {
        let iso = model
            .aux
            .mixing
            .dominant_iso_for_thermohaline
            .get(k)
            .copied()
            .unwrap_or(0);
        get_results(
            model,
            k + 1,
            mlt_opt,
            &GetResultsIn {
                r: r_e,
                l: l_e,
                t: t_f,
                p: p_e,
                opacity: kap_f,
                rho: rho_f,
                chi_rho: chi_rho_f,
                chi_t: chi_t_f,
                cp: cp_f,
                gradr: gradr_spot,
                grada: grada_face_ad,
                scale_height: scale_height_ad,
                iso,
                cgrav: cgrav_k,
                m: m_grav_k,
                gradl_composition_term,
                mixing_length_alpha,
                alpha_semiconvection: model.controls.alpha_semiconvection,
                thermohaline_coeff: model.controls.thermohaline_coeff,
                face: GetResultsFace::Model { weights },
            },
        )?
    };
    let mix_type = res.mixing_type;
    let grad_t_f = res.grad_t;
    let y_face_f = res.y_face;
    let conv_vel_f = res.conv_vel;
    let d_f = res.d;
    let gamma_f = res.gamma;

    if tap_on {
        tap_get_results(
            model,
            k,
            weights,
            mlt_opt,
            &TapFace {
                r: r_e,
                l: l_e,
                t: t_f,
                p: p_e,
                opacity: kap_f,
                rho: rho_f,
                chi_rho: chi_rho_f,
                chi_t: chi_t_f,
                cp: cp_f,
                gradr: gradr_spot,
                grada: grada_face_ad,
                scale_height: scale_height_ad,
            },
            (
                cgrav_k,
                m_grav_k,
                gradl_composition_term,
                mixing_length_alpha,
            ),
            &spyres_turb::TurbOutput {
                gamma: gamma_f,
                grad_t: grad_t_f,
                y_face: y_face_f,
                conv_vel: conv_vel_f,
                d: d_f,
                mixing_type: mix_type,
            },
        );
    }

    // `store_results` (`star/private/turb_info.f90:252-289`).
    model.aux.mixing.mlt_mixing_type[k] = mix_type;
    model.aux.mixing.grada_face_ad[k] = grada_face_ad;
    model.aux.mixing.grada_face[k] = grada_face_ad.val;
    model.gradt_ad[k] = grad_t_f;
    model.gradt[k] = grad_t_f.val;
    model.aux.mixing.mlt_gradt[k] = model.gradt[k];
    model.aux.mixing.y_face_ad[k] = y_face_f;
    model.aux.mixing.y_face[k] = y_face_f.val;
    model.mlt_vc_ad[k] = conv_vel_f;
    if model.aux.okay_to_set_mlt_vc {
        model.mlt_vc[k] = conv_vel_f.val;
    }
    model.mlt_d_ad[k] = d_f;
    model.mlt_d[k] = d_f.val;
    let area_rho = FOUR_PI * spyres_math::pow2(model.r[k]) * rho_f.val;
    let cdc_val = model.mlt_d[k] * spyres_math::pow2(area_rho);
    // `star/private/turb_info.f90:272`: `pow2(pi4*pow2(s% r(k))*rho_face_ad)`.
    let area_rho_ad = FOUR_PI * r_k.pow2() * rho_f;
    model.mlt_cdc[k] = cdc_val;
    model.mlt_cdc_ad[k] = d_f * area_rho_ad.pow2();
    model.mlt_gamma[k] = gamma_f.val;
    model.gradr_ad[k] = gradr_ad;
    model.gradr[k] = gradr_ad.val;
    model.gradl_ad[k] = grada_face_ad + gradl_composition_term;
    model.gradl[k] = model.gradl_ad[k].val;
    model.scale_height_ad[k] = scale_height_ad;
    model.scale_height[k] = scale_height_ad.val;
    model.aux.mixing.lambda_ad[k] = lambda_f;
    model.aux.mixing.mlt_mixing_length[k] = lambda_f.val;

    // `adjust_gradT_fraction` + `adjust_gradT_excess` (`turb_info.f90:237-248,337-386`).
    let mlt_gf = model.controls.mix_wind.mlt_gradt_fraction;
    let f_blend = if (0.0..=1.0).contains(&mlt_gf) {
        mlt_gf
    } else {
        model.aux.mixing.adjust_mlt_gradt_fraction[k]
    };
    crate::mix::mix_info::adjust_gradt_fraction(model, k, f_blend)?;

    if model.aux.mixing.mlt_mixing_type[k] == MixingType::NoMixing
        || model.gradr[k].abs() < 1.0e-20
    {
        model.aux.mixing.l_conv[k] = 0.0;
    } else {
        model.aux.mixing.l_conv[k] =
            model.lum[k] * (1.0 - model.gradt[k] / model.gradr[k]);
    }

    Ok(())
}

/// Stores `s% Eq_ad(k) = Eq_face*w_00` and `s% Eq(k)`, the output side
/// effect of `compute_tdc_Eq_div_w_face` (`star/private/tdc_hydro.f90:352-353`).
fn store_tdc_eq(
    model: &mut StarModel,
    k: usize,
    eq_out: StarAdOrder1,
    chi_out: Option<StarAdOrder1>,
) {
    let nz = model.nz;
    if model.aux.eq_ad.len() != nz {
        model.aux.eq_ad.resize(nz, StarAdOrder1::ZERO);
    }
    model.aux.rsp.resize(nz);
    model.aux.eq_ad[k] = eq_out;
    model.aux.rsp.eq_rsp[k] = eq_out.val;
    // `compute_Chi_div_w_face` stores `Chi(k)` and `Chi_ad(k)`
    // (`star/private/tdc_hydro.f90:290-291`).
    if let Some(c) = chi_out {
        if model.aux.chi_ad.len() != nz {
            model.aux.chi_ad.resize(nz, StarAdOrder1::ZERO);
        }
        model.aux.chi_ad[k] = c;
        model.aux.rsp.chi_rsp[k] = c.val;
    }
}

/// `XH1` for `set_thermohaline` at face `k` (0-based): the `h1` mass
/// fraction `XH1 = s% xa(s% net_iso(ih1),k)`
/// (`star/private/turb_support.f90:174`), not `X`, the summed hydrogen
/// isotopes (#556).
///
/// Upstream reads `xa(0,k)`, outside the array, when the network has no
/// `h1` (#557). Only the `Traxler_Garaud_Stellmach_11` and
/// `Brown_Garaud_Stellmach_13` options read `XH1`
/// (`turb/private/thermohaline.f90:69`); for them that path is an explicit
/// error (#169). `Kippenhahn` does not read it
/// (`turb/private/thermohaline.f90:64-66`; `spyres_turb::thermohaline`
/// `get_d_thermohaline` passes `xh1` only to `get_diff_coeffs`), so the
/// `NaN` it gets here reaches no result. The `other_mlt_results` hook,
/// which receives `XH1` whatever the option, takes it from
/// [`other_mlt_results_xh1`] instead.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] when the network has no `h1` and
/// `option` reads `XH1`.
pub(crate) fn thermohaline_xh1(
    model: &StarModel,
    k: usize,
    option: ThermohalineOption,
) -> Result<f64, StarError> {
    let h1 = spyres_chem::NuclideCatalog::builtin_ref()
        .get_by_name("h1")
        .and_then(|e| model.net_iso.get(e.chem_id).copied().flatten());
    match (h1, option) {
        (Some(j), _) => Ok(model.xa[k * model.species + j]),
        (None, ThermohalineOption::Kippenhahn) => Ok(f64::NAN),
        (None, _) => Err(StarError::InvalidInput(String::from(
            "thermohaline XH1: the network has no h1, where upstream reads \
             xa(0,k) outside the array (star/private/turb_support.f90:174; \
             #557, #169)",
        ))),
    }
}

/// `XH1` as `do1_mlt_eval` hands it to `other_mlt_results`
/// (`star/private/turb_support.f90:174-180`). The hook receives it whatever
/// the thermohaline option, so when the network has no `h1` it would receive
/// upstream's out-of-bounds `xa(0,k)` (#557): that is an explicit error
/// (#169, #1606).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] when the network has no `h1`.
pub(crate) fn other_mlt_results_xh1(
    model: &StarModel,
    k: usize,
) -> Result<f64, StarError> {
    let h1 = spyres_chem::NuclideCatalog::builtin_ref()
        .get_by_name("h1")
        .and_then(|e| model.net_iso.get(e.chem_id).copied().flatten());
    h1.map(|j| model.xa[k * model.species + j]).ok_or_else(|| {
        StarError::InvalidInput(String::from(
            "other_mlt_results XH1: the network has no h1, where upstream \
             passes xa(0,k) from outside the array to the hook \
             (star/private/turb_support.f90:174-180; #557, #169)",
        ))
    })
}

/// Where `Get_results` takes `dV`, `energy` and `XH1` from. Upstream's
/// `do1_mlt_eval` forms all three at every face
/// (`star/private/turb_support.f90:166-174`); here they are formed when
/// `Get_results` first reads them, because outside the step they can read
/// unset storage (`rho_start`) or a network without `h1` (#169, #557).
#[derive(Debug, Clone, Copy)]
#[allow(clippy::large_enum_variant)]
pub enum GetResultsFace {
    /// Given values, as `star_mlt_results` passes `dV = 0` and `energy = 0`
    /// (`star/public/star_lib.f90:3127-3128`).
    Given {
        /// `dV = 1/rho - 1/rho_start`.
        dv: StarAdOrder1,
        /// Face specific internal energy.
        energy: StarAdOrder1,
        /// `XH1`.
        xh1: f64,
    },
    /// Face `k` of the model, with the face weights of `do1_mlt_2` (`None` at
    /// surface `k == 0`).
    Model {
        /// Interior face weights `(alfa, beta_w)`, or `None` at surface `k == 0`.
        weights: Option<(f64, f64)>,
    },
}

impl GetResultsFace {
    fn dv_and_energy(
        &self,
        model: &StarModel,
        k: usize,
        rho_f: StarAdOrder1,
    ) -> (StarAdOrder1, StarAdOrder1) {
        match *self {
            Self::Given { dv, energy, .. } => (dv, energy),
            Self::Model { weights } => {
                face_dv_and_energy(model, k, weights, rho_f)
            }
        }
    }

    fn xh1(
        &self,
        model: &StarModel,
        k: usize,
        option: spyres_turb::ThermohalineOption,
    ) -> Result<f64, StarError> {
        match *self {
            Self::Given { xh1, .. } => Ok(xh1),
            Self::Model { .. } => thermohaline_xh1(model, k, option),
        }
    }
}

/// The arguments of `Get_results` after `s`, `k` and `MLT_option`
/// (`star/private/turb_support.f90:198-213`).
#[derive(Debug, Clone, Copy)]
pub struct GetResultsIn {
    /// Face radius $r$ (cm).
    pub r: StarAdOrder1,
    /// Face luminosity $L$ (erg s$^{-1}$).
    pub l: StarAdOrder1,
    /// Face temperature $T$ (K).
    pub t: StarAdOrder1,
    /// Face pressure $P$ (dyn cm$^{-2}$).
    pub p: StarAdOrder1,
    /// Face opacity $\kappa$ (cm$^2$ g$^{-1}$).
    pub opacity: StarAdOrder1,
    /// Face density $\rho$ (g cm$^{-3}$).
    pub rho: StarAdOrder1,
    /// $\chi_\rho$ at the face.
    pub chi_rho: StarAdOrder1,
    /// $\chi_T$ at the face.
    pub chi_t: StarAdOrder1,
    /// $C_P$ at the face (erg g$^{-1}$ K$^{-1}$).
    pub cp: StarAdOrder1,
    /// Radiative gradient $\nabla_{\rm rad}$.
    pub gradr: StarAdOrder1,
    /// Adiabatic gradient $\nabla_{\rm ad}$.
    pub grada: StarAdOrder1,
    /// Pressure scale height (cm).
    pub scale_height: StarAdOrder1,
    /// Dominant isotope for thermohaline mixing (`chem_id`).
    pub iso: usize,
    /// Gravitational constant (cgs).
    pub cgrav: f64,
    /// Enclosed gravitational mass (g).
    pub m: f64,
    /// Ledoux composition term.
    pub gradl_composition_term: f64,
    /// Mixing-length $\alpha$.
    pub mixing_length_alpha: f64,
    /// Semiconvection efficiency.
    pub alpha_semiconvection: f64,
    /// Thermohaline coefficient.
    pub thermohaline_coeff: f64,
    /// `dV`, `energy` and `XH1`.
    pub face: GetResultsFace,
}

/// `Get_results` (`star/private/turb_support.f90:198-510`) at upstream's
/// 1-based face `k1`; `k1 = 0` is valid, as `get_gradT` and
/// `star_mlt_results` pass it, and then no TDC, no `Pturb`, no
/// `max_conv_vel` cap and no `s%` array writes. `mlt_option` is the
/// argument; `using_TDC` reads `s% MLT_option` (`:231`).
///
/// # Errors
/// The `ierr` returns of `set_TDC`, `set_MLT`, `set_thermohaline` and
/// `set_semiconvection`, and reads of unset storage (#169).
#[allow(clippy::too_many_lines)]
pub fn get_results(
    model: &mut StarModel,
    k1: usize,
    mlt_option: MltOption,
    a: &GetResultsIn,
) -> Result<spyres_turb::TurbOutput<StarAdOrder1>, StarError> {
    let nz = model.nz;
    // 0-based face; read only where `k1 > 0`.
    let k = k1.saturating_sub(1);
    let tap_on = crate::io::replay_tap::active(model);
    let (r_e, l_e, t_f, p_e, kap_f, rho_f) =
        (a.r, a.l, a.t, a.p, a.opacity, a.rho);
    let (chi_rho_f, chi_t_f, cp_f) = (a.chi_rho, a.chi_t, a.cp);
    let (gradr_spot, grada_face_ad, scale_height_ad) =
        (a.gradr, a.grada, a.scale_height);
    let (cgrav_k, m_grav_k) = (a.cgrav, a.m);
    let gradl_composition_term = a.gradl_composition_term;
    let mixing_length_alpha = a.mixing_length_alpha;

    // `:230-234`. `check_if_must_fall_back_to_MLT` (`:110-122`).
    let using_tdc = model.controls.mlt_option == MltOption::Tdc
        && model.aux.have_mlt_vc
        && k1 > 0
        && model.dt > 0.0
        && !(model.mstar_dot.abs() > 1.0e-99 && k < model.aux.k_const_mass);

    // `Eq_div_w = compute_tdc_Eq_div_w_face(s, k, ierr)` (`:236-243`),
    // storing `Eq_ad(k)` and `Eq(k)` (`star/private/tdc_hydro.f90:352-353`).
    let eq_div_w = if (model.controls.v_flag || model.controls.u_flag)
        && k1 > 0
        && using_tdc
        && model.controls.tdc_alpha_m > 0.0
    {
        let (eq_face, eq_out, chi_out) =
            crate::hydro::tdc_hydro::compute_tdc_eq_div_w_face_with_chi(
                model, k,
            )?;
        store_tdc_eq(model, k, eq_out, chi_out);
        eq_face
    } else {
        StarAdOrder1::ZERO
    };

    // `:245-251`: `Ptot = P + mlt_Pturb` with `get_rho_face(s,k)`.
    let ptot_f = if model.aux.okay_to_set_mlt_vc
        && model.controls.include_mlt_pturb_in_thermodynamic_gradients
        && k1 > 0
    {
        p_e + model.controls.mlt_pturb_factor
            * spyres_math::pow2(model.aux.mlt_vc_old[k])
            * crate::state::star_utils_face::get_rho_face(model, k)
            / 3.0
    } else {
        p_e
    };
    // `Pr = crad*pow4(T)/3d0` (`:253`).
    let pr_f = CRAD * t_f.pow4() / 3.0;
    let pg_f = ptot_f - pr_f;
    let beta_ad = pg_f / ptot_f;
    let lambda_f = scale_height_ad * mixing_length_alpha;
    // `grav = cgrav*m/pow2(r)` (`:258-262`).
    let grav_e = (cgrav_k * m_grav_k) / (r_e * r_e);
    let gradl_f = if model.controls.use_ledoux_criterion {
        grada_face_ad + gradl_composition_term
    } else {
        grada_face_ad
    };

    // `:270-279`; `csound_face(k)` is `star/private/micro.f90:94-100`.
    let max_conv_vel = if k1 > 0
        && model.q[k] <= model.controls.output.max_conv_vel_div_csound_maxq
    {
        model.face_value_alfa_beta(&model.csound, k)
            * model.controls.max_conv_vel_div_csound
    } else {
        1.0e99
    };

    let mut mix_type = MixingType::NoMixing;
    let mut grad_t_f = gradr_spot;
    let mut y_face_f = grad_t_f - gradl_f;
    let mut conv_vel_f = StarAdOrder1::ZERO;
    let mut d_f = StarAdOrder1::ZERO;
    let mut gamma_f = StarAdOrder1::ZERO;

    if k1 != 0 {
        model.aux.mixing.superad_reduction_factor[k] = 1.0;
    }

    // `MLT_option == 'none'` bails with no mixing (`turb_support.f90:292`).
    let bad_params = mlt_option == MltOption::None
        || beta_ad.val < 1.0e-10
        || mixing_length_alpha <= 0.0
        || kap_f.val < 1.0e-10
        || p_e.val < 1.0e-20
        || t_f.val < 1.0e-10
        || rho_f.val < 1.0e-20
        || m_grav_k < 1.0e-10
        || r_e.val < 1.0e-10
        || cgrav_k < 1.0e-10;

    if !bad_params {
        // `Get_results` past its bail-out (`turb_support.f90:299-311`).
        if k1 > 0 {
            model.aux.mixing.tdc_num_iters[k] = 0;
            model.aux.mixing.dvc_dt_tdc[k] = 0.0;
        }
        if using_tdc {
            // `conv_vel_start = mlt_vc_old(k)` when `okay_to_set_mlt_vc`,
            // else `mlt_vc(k)` (`star/private/turb_support.f90:314-318`).
            // A missing or short array has no upstream value.
            let (vc_src, vc_name) = if model.aux.okay_to_set_mlt_vc {
                (&model.aux.mlt_vc_old, "mlt_vc_old")
            } else {
                (&model.mlt_vc, "mlt_vc")
            };
            let vc_old = *vc_src.get(k).ok_or_else(|| {
                StarError::MicrophysicsError(format!(
                    "TDC conv_vel_start needs {vc_name}({k}) \
                     (`star/private/turb_support.f90:314-318`), but it has \
                     {} entries for nz = {nz}",
                    vc_src.len()
                ))
            })?;
            let (dv_f, e_f) = a.face.dv_and_energy(model, k, rho_f);
            // Scale for the TDC luminosity equation
            // (`star/private/turb_support.f90:319-325`): `L` when
            // `s% solver_iter == 0`, otherwise `L_start`.
            let l_ref = if model.aux.solver_iter == 0 {
                &model.lum
            } else if model.lum_start.len() == nz {
                &model.lum_start
            } else {
                return Err(StarError::MicrophysicsError(String::from(
                    "TDC scale needs L_start inside the solver \
                     (`star/private/turb_support.f90:324`), but it is unset",
                )));
            };
            // `turb_support.o:104a, 109f`: `maxval` uses `f_max_mesa(x, acc)` and
            // `max(abs(L(k)), 1e-3*maxval)` has `1e-3*l_max` as `maxsd` `dst`.
            let l_max = l_ref
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, |acc, x| f_max_mesa(x, acc));
            let scale = f_max_mesa(1.0e-3 * l_max, l_ref[k].abs());
            let tdc_params = TdcParams {
                conv_vel_start: vc_old,
                mixing_length_alpha,
                tdc_alpha_d: model.controls.tdc_alpha_d,
                tdc_alpha_r: model.controls.tdc_alpha_r,
                tdc_alpha_pt: model.controls.tdc_alpha_pt,
                tdc_alpha_c: model.controls.tdc_alpha_c,
                tdc_alpha_s: model.controls.tdc_alpha_s,
                dt: model.dt,
                cgrav: cgrav_k,
                m: m_grav_k,
                scale,
                max_conv_vel,
                include_mlt_corr_to_tdc: model.controls.include_mlt_corr_to_tdc,
                use_tdc_enthalpy_flux_limiter: model
                    .controls
                    .rsp2
                    .use_tdc_enthalpy_flux_limiter,
            };
            let mut tdc_in = TdcInputs {
                chi_t: chi_t_f,
                chi_rho: chi_rho_f,
                gradr: gradr_spot,
                r: r_e,
                p: ptot_f,
                t: t_f,
                rho: rho_f,
                dv: dv_f,
                cp: cp_f,
                opacity: kap_f,
                scale_height: scale_height_ad,
                gradl: gradl_f,
                grada: grada_face_ad,
                eq_div_w,
                grav: grav_e,
                energy: e_f,
            };
            let tdc_full = set_tdc(&tdc_params, &tdc_in).map_err(|e| {
                StarError::MicrophysicsError(format!(
                    "TDC evaluation failed at face {k} (`star/private/turb_support.f90:337-340`): {e}"
                ))
            })?;
            if tap_on && k1 > 0 {
                crate::io::replay_tap::tdc(
                    model,
                    k,
                    1,
                    &tdc_params,
                    &tdc_in,
                    &tdc_full,
                );
            }
            let tdc_out = tdc_full.output;
            // `s% tdc_num_iters(k)` and `s% dvc_dt_TDC(k)` after `set_TDC`
            // (`star/private/turb_support.f90:328-335`).
            model.aux.mixing.tdc_num_iters[k] = tdc_iters(tdc_full.num_iters);
            model.aux.mixing.dvc_dt_tdc[k] =
                (tdc_out.conv_vel.val - vc_old) / model.dt;
            // Upstream `set_TDC` (`turb/public/turb.f90:114-130`) keeps `Gamma`
            // local and does not modify `Get_results`'s `Gamma = 0`
            // (`star/private/turb_support.f90:288,328-334`).
            mix_type = tdc_out.mixing_type;
            grad_t_f = tdc_out.grad_t;
            y_face_f = tdc_out.y_face;
            conv_vel_f = tdc_out.conv_vel;
            d_f = tdc_out.d;

            if model.controls.mix_wind.use_superad_reduction {
                let (gamma_factor, gradr_scaled) = eval_superad_reduction(
                    &model.controls.mix_wind,
                    t_f,
                    p_e,
                    beta_ad,
                    grad_t_f,
                    gradr_spot,
                    gradl_f,
                );
                if k1 != 0 {
                    model.aux.mixing.superad_reduction_factor[k] = gamma_factor.val;
                }
                if gamma_factor.val > 1.0 {
                    tdc_in.gradr = gradr_scaled;
                    let tdc_full2 =
                        set_tdc(&tdc_params, &tdc_in).map_err(|e| {
                            StarError::MicrophysicsError(format!(
                                "TDC superad_reduction failed at face {k}: {e}"
                            ))
                        })?;
                    if tap_on && k1 > 0 {
                        crate::io::replay_tap::tdc(
                            model,
                            k,
                            2,
                            &tdc_params,
                            &tdc_in,
                            &tdc_full2,
                        );
                    }
                    let tdc_out2 = tdc_full2.output;
                    // `turb_support.f90:350-356`.
                    model.aux.mixing.tdc_num_iters[k] =
                        tdc_iters(tdc_full2.num_iters);
                    model.aux.mixing.dvc_dt_tdc[k] =
                        (tdc_out2.conv_vel.val - vc_old) / model.dt;
                    mix_type = tdc_out2.mixing_type;
                    grad_t_f = tdc_out2.grad_t;
                    y_face_f = tdc_out2.y_face;
                    conv_vel_f = tdc_out2.conv_vel;
                    d_f = tdc_out2.d;
                }
            }
        } else if gradr_spot.val > gradl_f.val {
            let mlt_params = MltParams {
                option: mlt_option,
                mixing_length_alpha,
                henyey_nu: model.controls.henyey_mlt_nu_param,
                henyey_y: model.controls.henyey_mlt_y_param,
                max_conv_vel,
            };
            let mut mlt_in = MltInputs {
                chi_t: chi_t_f,
                chi_rho: chi_rho_f,
                cp: cp_f,
                grav: grav_e,
                lambda: lambda_f,
                rho: rho_f,
                p: ptot_f,
                t: t_f,
                opacity: kap_f,
                gradr: gradr_spot,
                grada: grada_face_ad,
                gradl: gradl_f,
            };
            let out = set_mlt(&mlt_params, &mlt_in).map_err(|e| {
                StarError::MicrophysicsError(format!(
                    "set_mlt failed at face {k}: {e}"
                ))
            })?;
            if tap_on && k1 > 0 {
                crate::io::replay_tap::mlt(
                    model,
                    k,
                    3,
                    &mlt_params,
                    &mlt_in,
                    &out,
                );
            }
            mix_type = out.mixing_type;
            grad_t_f = out.grad_t;
            y_face_f = out.y_face;
            conv_vel_f = out.conv_vel;
            d_f = out.d;
            gamma_f = out.gamma;

            if model.controls.mix_wind.use_superad_reduction {
                let (gamma_factor, gradr_scaled) = eval_superad_reduction(
                    &model.controls.mix_wind,
                    t_f,
                    p_e,
                    beta_ad,
                    grad_t_f,
                    gradr_spot,
                    gradl_f,
                );
                if k1 != 0 {
                    model.aux.mixing.superad_reduction_factor[k] = gamma_factor.val;
                }
                if gamma_factor.val > 1.0 {
                    mlt_in.gradr = gradr_scaled;
                    let out2 = set_mlt(&mlt_params, &mlt_in).map_err(|e| {
                        StarError::MicrophysicsError(format!(
                            "set_mlt superad_reduction failed at face {k}: {e}"
                        ))
                    })?;
                    if tap_on && k1 > 0 {
                        crate::io::replay_tap::mlt(
                            model,
                            k,
                            4,
                            &mlt_params,
                            &mlt_in,
                            &out2,
                        );
                    }
                    mix_type = out2.mixing_type;
                    grad_t_f = out2.grad_t;
                    y_face_f = out2.y_face;
                    conv_vel_f = out2.conv_vel;
                    d_f = out2.d;
                    gamma_f = out2.gamma;
                }
            }
        }

        // Semiconvection and thermohaline (`turb_support.f90:398-419`).
        // Upstream invokes both unconditionally within the `no_mixing` branch
        // so that `D` (`intent(out)` in `set_thermohaline` and
        // `calc_semiconvection`) is always updated before the
        // `remove_small_D_limit` check at `turb_support.f90:422-430`.
        if mix_type == MixingType::NoMixing {
            if gradl_composition_term < 0.0 {
                let iso_cid = a.iso;
                let th_option = model.controls.thermohaline_option;
                let xh1 = a.face.xh1(model, k, th_option)?;
                let th_params = ThermohalineParams {
                    option: th_option,
                    gradl_composition_term,
                    xh1,
                    thermohaline_coeff: a.thermohaline_coeff,
                    species: driving_species_for_cid(iso_cid),
                };
                let th_in = ThermohalineInputs {
                    lambda: lambda_f,
                    grada: grada_face_ad,
                    gradr: gradr_spot,
                    t: t_f,
                    opacity: kap_f,
                    rho: rho_f,
                    cp: cp_f,
                };
                let th_out =
                    set_thermohaline(&th_params, &th_in).map_err(|e| {
                        StarError::MicrophysicsError(format!(
                            "thermohaline mixing failed at face {k} (`star/private/turb_support.f90:404-407`): {e}"
                        ))
                    })?;
                grad_t_f = th_out.grad_t;
                y_face_f = th_out.y_face;
                conv_vel_f = th_out.conv_vel;
                d_f = th_out.d;
                mix_type = th_out.mixing_type;
            } else if gradr_spot.val > grada_face_ad.val {
                let sc_params = SemiconvectionParams {
                    option: model.controls.semiconvection_option,
                    alpha_semiconvection: a.alpha_semiconvection,
                    cgrav: cgrav_k,
                    gradl_composition_term,
                    m: m_grav_k,
                };
                let sc_in = SemiconvectionInputs {
                    l: l_e,
                    lambda: lambda_f,
                    t: t_f,
                    p: ptot_f,
                    pr: pr_f,
                    beta: beta_ad,
                    opacity: kap_f,
                    rho: rho_f,
                    cp: cp_f,
                    gradr: gradr_spot,
                    grada: grada_face_ad,
                    gradl: gradl_f,
                };
                let sc_out =
                    set_semiconvection(&sc_params, &sc_in).map_err(|e| {
                        StarError::MicrophysicsError(format!(
                            "semiconvection failed at face {k} (`star/private/turb_support.f90:414-417`): {e}"
                        ))
                    })?;
                // `calc_semiconvection` assigns `intent(out) :: D` before
                // `if (D%val <= 0) return` (`turb/private/semiconvection.f90:79-81`).
                d_f = sc_out.d;
                if sc_out.mixing_type != MixingType::NoMixing {
                    grad_t_f = sc_out.grad_t;
                    y_face_f = sc_out.y_face;
                    conv_vel_f = sc_out.conv_vel;
                    mix_type = sc_out.mixing_type;
                }
            }
        }

        // `remove_small_D_limit` (`star/private/turb_support.f90:422-430`).
        if d_f.val < model.controls.mix_wind.remove_small_d_limit
            || !d_f.val.is_finite()
        {
            mix_type = MixingType::NoMixing;
            grad_t_f = gradr_spot;
            y_face_f = grad_t_f - gradl_f;
            conv_vel_f = StarAdOrder1::ZERO;
            d_f = StarAdOrder1::ZERO;
            gamma_f = StarAdOrder1::ZERO;
        }

        // Forced non-turbulent boundary cells (`turb_support.f90:434-443`).
        let n_in = model
            .controls
            .mix_wind
            .tdc_num_innermost_cells_forced_nonturbulent;
        let n_out = model
            .controls
            .mix_wind
            .tdc_num_outermost_cells_forced_nonturbulent;
        // Upstream's 1-based `k` (`k = 0` from `get_gradT` and
        // `star_mlt_results`), promoted to `real(dp)` (`turb_support.f90:434-435`).
        let k1f = k1 as f64;
        if k1f > (nz as f64) - n_in || k1f < n_out {
            mix_type = MixingType::NoMixing;
            grad_t_f = gradr_spot;
            y_face_f = grad_t_f - gradl_f;
            conv_vel_f = StarAdOrder1::ZERO;
            d_f = StarAdOrder1::ZERO;
            gamma_f = StarAdOrder1::ZERO;
        }
    }

    Ok(spyres_turb::TurbOutput {
        gamma: gamma_f,
        grad_t: grad_t_f,
        y_face: y_face_f,
        conv_vel: conv_vel_f,
        d: d_f,
        mixing_type: mix_type,
    })
}

/// `get_gradT` (`star/private/turb_support.f90:58-108`): `Get_results`, or
/// `s% other_mlt_results` under `use_other_mlt_results`, at `k = 0` on
/// constant values with `dV = 0` and `energy = 0`, `alpha_semiconvection`
/// and `thermohaline_coeff` from the controls. Returns
/// `(mixing_type, gradT, Y_face, conv_vel, D, Gamma)` as values.
///
/// # Errors
/// As [`get_results`]; the default `null_other_mlt_results` leaves the
/// outputs unset, an explicit error (#169).
#[allow(clippy::too_many_arguments)]
pub(crate) fn get_grad_t_for_model(
    model: &mut StarModel,
    mlt_option: MltOption,
    vals: [f64; 12],
    iso: usize,
    xh1: f64,
    cgrav: f64,
    m: f64,
    gradl_composition_term: f64,
    mixing_length_alpha: f64,
) -> Result<(MixingType, [f64; 5]), StarError> {
    let ad = StarAdOrder1::constant;
    let [r, l, t, p, opacity, rho, chi_rho, chi_t, cp, gradr, grada, scale_height] =
        vals;
    let alpha_semiconvection = model.controls.alpha_semiconvection;
    let thermohaline_coeff = model.controls.thermohaline_coeff;
    let out = if model.controls.use_other_mlt_results {
        let Some(hook) = model.aux.other_mlt_results.clone() else {
            return Err(StarError::InvalidInput(String::from(
                "get_gradT: use_other_mlt_results with no other_mlt_results \
                 installed: the default null_other_mlt_results leaves gradT \
                 unset (star/private/turb_support.f90:88-103, \
                 star/other/other_mlt_results.f90; #169)",
            )));
        };
        let args = crate::state::aux_hooks::OtherMltResultsArgs {
            k: 0,
            mlt_option,
            r: ad(r),
            l: ad(l),
            t: ad(t),
            p: ad(p),
            opacity: ad(opacity),
            rho: ad(rho),
            dv: ad(0.0),
            chi_rho: ad(chi_rho),
            chi_t: ad(chi_t),
            cp: ad(cp),
            gradr: ad(gradr),
            grada: ad(grada),
            scale_height: ad(scale_height),
            iso,
            xh1,
            cgrav,
            m,
            gradl_composition_term,
            mixing_length_alpha,
            alpha_semiconvection,
            thermohaline_coeff,
            energy: ad(0.0),
        };
        let o = hook.0.call(model, &args)?;
        spyres_turb::TurbOutput {
            gamma: o.gamma,
            grad_t: o.grad_t,
            y_face: o.y_face,
            conv_vel: o.conv_vel,
            d: o.d,
            mixing_type: o.mixing_type,
        }
    } else {
        get_results(
            model,
            0,
            mlt_option,
            &GetResultsIn {
                r: ad(r),
                l: ad(l),
                t: ad(t),
                p: ad(p),
                opacity: ad(opacity),
                rho: ad(rho),
                chi_rho: ad(chi_rho),
                chi_t: ad(chi_t),
                cp: ad(cp),
                gradr: ad(gradr),
                grada: ad(grada),
                scale_height: ad(scale_height),
                iso,
                cgrav,
                m,
                gradl_composition_term,
                mixing_length_alpha,
                alpha_semiconvection,
                thermohaline_coeff,
                face: GetResultsFace::Given {
                    dv: ad(0.0),
                    energy: ad(0.0),
                    xh1,
                },
            },
        )?
    };
    Ok((
        out.mixing_type,
        [
            out.grad_t.val,
            out.y_face.val,
            out.conv_vel.val,
            out.d.val,
            out.gamma.val,
        ],
    ))
}

/// `dV` and `energy` at face `k` as `do1_mlt_eval` forms them
/// (`star/private/turb_support.f90:166-170`).
fn face_dv_and_energy(
    model: &StarModel,
    k: usize,
    weights: Option<(f64, f64)>,
    rho_f: StarAdOrder1,
) -> (StarAdOrder1, StarAdOrder1) {
    let face_w = if k == 0 {
        None
    } else if let Some(w) = weights {
        Some(w)
    } else {
        Some(model.interior_face_weights(k))
    };
    // `get_e_face` -> `wrap_e_00`/`wrap_e_m1` (`turb_support.f90:172`,
    // `star_utils.f90:3872-3883`, `auto_diff_support.f90:516-536`) reads the
    // cached `dE_dRho_for_partials`/`Cv_for_partials` (#558), rather than
    // recomputing from trial-updated `eos_d_dlnd`/`eos_d_dlnt`.
    let e_00 = crate::hydro::energy::wrap_e_cell_00(model, k);
    let e_f = if let Some((alfa, beta_w)) = face_w {
        e_00 * alfa
            + crate::hydro::energy::wrap_e_cell_00(model, k - 1).shift_m1()
                * beta_w
    } else {
        e_00
    };
    // `dV = 1d0/rho - 1d0/rho_start` with `rho_start = get_rho_start_face`
    // (`star/private/turb_support.f90:166-168`, `star_utils.f90:3811-3822`):
    // `wrap_d_00_start`/`wrap_d_m1_start` read stored `s% rho_start(k)`
    // (`star/private/hydro_vars.f90:722`, `star/private/auto_diff_support.f90:288-306`, `#1349`).
    let rho_start_00 = model.aux.rho_start[k];
    let mut d_00_start = StarAdOrder1::ZERO;
    d_00_start.val = rho_start_00;
    d_00_start.d1[I_LND_00] = rho_start_00;
    let rho_start_f = if let Some((alfa, beta_w)) = face_w {
        let rho_start_m1 = model.aux.rho_start[k - 1];
        let mut d_m1_start = StarAdOrder1::ZERO;
        d_m1_start.val = rho_start_m1;
        d_m1_start.d1[I_LND_M1] = rho_start_m1;
        d_00_start * alfa + d_m1_start * beta_w
    } else {
        d_00_start
    };
    let dv_f = (StarAdOrder1::constant(1.0) / rho_f)
        - (StarAdOrder1::constant(1.0) / rho_start_f);
    (dv_f, e_f)
}

/// Face values `do1_mlt_2` passes to `Get_results`, for the replay tap.
struct TapFace {
    r: StarAdOrder1,
    l: StarAdOrder1,
    t: StarAdOrder1,
    p: StarAdOrder1,
    opacity: StarAdOrder1,
    rho: StarAdOrder1,
    chi_rho: StarAdOrder1,
    chi_t: StarAdOrder1,
    cp: StarAdOrder1,
    gradr: StarAdOrder1,
    grada: StarAdOrder1,
    scale_height: StarAdOrder1,
}

/// Writes the `GETR` record of face `k` (`#552`). Reads only; `dV` and
/// `energy` are formed by [`face_dv_and_energy`], as for `set_tdc`, when the
/// start-of-step density is available and written as not available
/// otherwise. `scalars` is `(cgrav, m, gradL_composition_term,
/// mixing_length_alpha)`.
fn tap_get_results(
    model: &StarModel,
    k: usize,
    weights: Option<(f64, f64)>,
    mlt_option: MltOption,
    f: &TapFace,
    scalars: (f64, f64, f64, f64),
    out: &spyres_turb::TurbOutput<StarAdOrder1>,
) {
    let (dv, energy) = if model.lnd_start.len() == model.nz {
        let (dv, e) = face_dv_and_energy(model, k, weights, f.rho);
        (Some(dv), Some(e))
    } else {
        (None, None)
    };
    let (cgrav, m, gradl_composition_term, mixing_length_alpha) = scalars;
    let args = crate::io::replay_tap::GetResultsArgs {
        mlt_option,
        r: &f.r,
        l: &f.l,
        t: &f.t,
        p: &f.p,
        opacity: &f.opacity,
        rho: &f.rho,
        dv,
        chi_rho: &f.chi_rho,
        chi_t: &f.chi_t,
        cp: &f.cp,
        gradr: &f.gradr,
        grada: &f.grada,
        scale_height: &f.scale_height,
        iso: model
            .aux
            .mixing
            .dominant_iso_for_thermohaline
            .get(k)
            .copied()
            .unwrap_or(0),
        // `XH1` as `do1_mlt_2` passes it to `set_thermohaline`: the `h1`
        // mass fraction (#556). The tap only reads, so when the network
        // has no `h1` (the engine's explicit error, #557) it records `NaN`
        // and leaves that error to the engine path.
        xh1: thermohaline_xh1(model, k, model.controls.thermohaline_option)
            .unwrap_or(f64::NAN),
        cgrav,
        m,
        gradl_composition_term,
        mixing_length_alpha,
        alpha_semiconvection: model.controls.alpha_semiconvection,
        thermohaline_coeff: model.controls.thermohaline_coeff,
        energy,
        out,
    };
    crate::io::replay_tap::get_results(model, k, &args);
}

/// MESA's default-integer `tdc_num_iters` from the solver's count, which
/// `set_TDC` fills with no failure path; the count is bounded by the TDC
/// iteration limit, so the saturation is never reached.
fn tdc_iters(n: usize) -> i32 {
    i32::try_from(n).unwrap_or(i32::MAX)
}

/// The velocity arrays `do1_mlt_2` reads have `nz` entries upstream; a
/// shorter SPYRES array is a state-lifecycle error, not a skipped test.
fn vel_sized(len: usize, nz: usize) -> Result<bool, StarError> {
    if len == nz {
        Ok(true)
    } else {
        Err(StarError::InvalidInput(format!(
            "do1_mlt_2: velocity array has {len} entries for nz = {nz}"
        )))
    }
}

fn set_no_mixing_face(
    model: &mut StarModel,
    k: usize,
    grada_face_ad: StarAdOrder1,
    gradr_ad: StarAdOrder1,
    scale_height_ad: StarAdOrder1,
    mixing_length_alpha: f64,
    mix_type: MixingType,
) {
    model.aux.mixing.mlt_mixing_type[k] = mix_type;
    model.aux.mixing.grada_face_ad[k] = grada_face_ad;
    model.aux.mixing.grada_face[k] = grada_face_ad.val;
    model.gradt_ad[k] = gradr_ad;
    model.gradt[k] = gradr_ad.val;
    // Upstream `set_no_mixing` writes neither `s% mlt_gradT` nor
    // `s% gradT_sub_grada` (`star/private/turb_info.f90:291-332`).
    let y_face_ad = gradr_ad - grada_face_ad;
    model.aux.mixing.y_face_ad[k] = y_face_ad;
    model.aux.mixing.y_face[k] = y_face_ad.val;
    model.mlt_vc_ad[k] = StarAdOrder1::ZERO;
    if model.aux.okay_to_set_mlt_vc {
        model.mlt_vc[k] = 0.0;
    }
    model.mlt_d_ad[k] = StarAdOrder1::ZERO;
    model.mlt_d[k] = 0.0;
    model.mlt_cdc[k] = 0.0;
    model.mlt_cdc_ad[k] = StarAdOrder1::ZERO;
    model.mlt_gamma[k] = 0.0;
    model.gradr_ad[k] = gradr_ad;
    model.gradr[k] = gradr_ad.val;
    model.gradl_ad[k] = StarAdOrder1::ZERO;
    model.gradl[k] = 0.0;
    model.scale_height_ad[k] = scale_height_ad;
    model.scale_height[k] = scale_height_ad.val;
    // `s% Lambda_ad(k) = mixing_length_alpha*scale_height_ad`
    // (`star/private/turb_info.f90:326-327`).
    let lambda_ad = scale_height_ad * mixing_length_alpha;
    model.aux.mixing.lambda_ad[k] = lambda_ad;
    model.aux.mixing.mlt_mixing_length[k] = lambda_ad.val;
    model.aux.mixing.l_conv[k] = 0.0;
    // Upstream `set_no_mixing` (`star/private/turb_info.f90:291-332`) never
    // writes `s% sig(k)`; `sig` is set only by `get_convection_sigmas`
    // (`star/private/mix_info.f90:1384-1558`), which gives 0 where `D_mix == 0`.
}

/// Evaluates implicit superadiabaticity reduction (`set_superad_reduction` in
/// `star/private/turb_support.f90:448-509`).
pub fn eval_superad_reduction(
    mw: &crate::controls::mix_wind::MixWindControls,
    t_f: StarAdOrder1,
    p_f: StarAdOrder1,
    beta_ad: StarAdOrder1,
    grad_t_f: StarAdOrder1,
    gradr_ad: StarAdOrder1,
    gradl_f: StarAdOrder1,
) -> (StarAdOrder1, StarAdOrder1) {
    let gamma_limit = mw.superad_reduction_gamma_limit;
    let scale_value1 = mw.superad_reduction_gamma_limit_scale;
    // Upstream `turb_support.f90:486` reads `superad_reduction_gamma_inv_scale`
    // into `scale_value2` but uses `scale_value1` in the `beta_inv` formula
    // (tracked under #169 / #267).
    let diff_grads_limit = mw.superad_reduction_diff_grads_limit;
    let reduction_limit = mw.superad_reduction_limit;

    let lrad_div_ledd = (4.0 * CRAD / 3.0) * t_f.pow4() / p_f * grad_t_f;
    let gamma_inv_threshold = (StarAdOrder1::constant(1.0) - beta_ad) * 4.0
        / (StarAdOrder1::constant(4.0) - beta_ad * 3.0);

    let mut gamma_factor = StarAdOrder1::constant(1.0);
    if grad_t_f.val > gradl_f.val
        && (lrad_div_ledd.val > gamma_limit
            || lrad_div_ledd.val > gamma_inv_threshold.val)
    {
        let alfa0 = (grad_t_f - gradl_f) / diff_grads_limit;
        let diff_grads_factor = if alfa0.val < 1.0 {
            let a3 = alfa0 * alfa0 * alfa0;
            (StarAdOrder1::constant(0.0) - a3)
                * (StarAdOrder1::constant(-10.0)
                    + alfa0 * (StarAdOrder1::constant(15.0) - alfa0 * 6.0))
        } else {
            StarAdOrder1::constant(1.0)
        };

        let mut gamma_term = StarAdOrder1::ZERO;
        if lrad_div_ledd.val > gamma_limit {
            let a = lrad_div_ledd / gamma_limit - 1.0;
            if a.val < 1.0 {
                gamma_term = gamma_term + (a * a * 0.5) * scale_value1;
            } else {
                gamma_term = gamma_term + (a - 0.5) * scale_value1;
            }
        }
        // Verbatim upstream `star/private/turb_support.f90:483-490`: uses
        // `scale_value1` (`superad_reduction_Gamma_limit_scale`) in the
        // `Gamma_inv_threshold` branch as well (tracked under #169 / #267).
        if lrad_div_ledd.val > gamma_inv_threshold.val {
            let a = lrad_div_ledd / gamma_inv_threshold - 1.0;
            if a.val < 1.0 {
                gamma_term = gamma_term + (a * a * 0.5) * scale_value1;
            } else {
                gamma_term = gamma_term + (a - 0.5) * scale_value1;
            }
        }
        if gamma_term.val > 0.0 {
            gamma_factor =
                gamma_term / beta_ad.powf(0.5) * diff_grads_factor + 1.0;
            if reduction_limit > 1.0 {
                let lambda_limit = 2.0 / (reduction_limit - 1.0);
                let exp_limit = ((gamma_factor - 1.0) * (-lambda_limit)).exp();
                gamma_factor =
                    ((StarAdOrder1::constant(1.0) / (exp_limit + 1.0)) - 0.5)
                        * (2.0 * (reduction_limit - 1.0))
                        + 1.0;
            }
        }
    }

    let gradr_scaled = if gamma_factor.val > 1.0 {
        let grad_scale = (gradr_ad - gradl_f) / (gamma_factor * gradr_ad)
            + gradl_f / gradr_ad;
        grad_scale * gradr_ad
    } else {
        gradr_ad
    };
    (gamma_factor, gradr_scaled)
}

/// `set_gradT_excess_alpha` (`star/private/turb_info.f90:411-519`), kept
/// under this path for existing callers.
pub use crate::mix::mix_info::set_gradt_excess_alpha;

/// Checks for geometrically thin convection zones where
/// $\Delta r_{\mathrm{cz}} < \alpha_{\mathrm{MLT}} \min(H_{P,\mathrm{top}}, H_{P,\mathrm{bot}})$
/// and re-evaluates MLT using $\alpha_{\mathrm{MLT}} = \Delta r_{\mathrm{cz}} / H_{P,k}$
/// (`check_for_redo_MLT` in `star/private/turb_info.f90:522-605`).
///
/// # Errors
/// Returns [`StarError::MicrophysicsError`] if `do1_mlt_2` fails on re-evaluation.
pub fn check_for_redo_mlt(model: &mut StarModel) -> Result<(), StarError> {
    let nz = model.nz;
    // The redo in `end_of_convective_region` is the routine's only effect and
    // needs `redo_conv_for_dr_lt_mixing_length` (`turb_info.f90:578-579`).
    if nz == 0 || !model.controls.redo_conv_for_dr_lt_mixing_length {
        return Ok(());
    }
    if model.aux.mixing.mlt_mixing_type.len() != nz {
        return Err(StarError::InvalidInput(format!(
            "check_for_redo_MLT: mlt_mixing_type has {} entries for nz = {nz}",
            model.aux.mixing.mlt_mixing_type.len()
        )));
    }
    let mut in_conv = model.aux.mixing.mlt_mixing_type[nz - 1]
        == MixingType::ConvectiveMixing;
    let mut k_bot = nz - 1;
    let mut bot_r = model.r[k_bot];
    let mut bot_hp = model.scale_height[k_bot];

    for k in (1..(nz - 1)).rev() {
        if in_conv {
            if model.aux.mixing.mlt_mixing_type[k]
                != MixingType::ConvectiveMixing
            {
                redo_convective_region(model, k, k_bot, bot_r, bot_hp)?;
                in_conv = false;
            }
        } else if model.aux.mixing.mlt_mixing_type[k]
            == MixingType::ConvectiveMixing
        {
            k_bot = k + 1;
            in_conv = true;
            bot_r = model.r[k_bot];
            bot_hp = model.scale_height[k_bot];
        }
    }
    if in_conv {
        redo_convective_region(model, 0, k_bot, bot_r, bot_hp)?;
    }
    Ok(())
}

fn redo_convective_region(
    model: &mut StarModel,
    k_top: usize,
    k_bot: usize,
    bot_r: f64,
    bot_hp: f64,
) -> Result<(), StarError> {
    let top_r = model.r[k_top];
    let top_hp = model.scale_height[k_top];
    let dr = top_r - bot_r;
    // `s% alpha_mlt(k)` is read as is (`star/private/turb_info.f90:578`).
    let alpha_k = model.aux.mixing.alpha_mlt[k_top];
    // `turb_info.o:0x7d`: `minsd 0x8(%r10), %xmm0` (`dst = top_hp`, `src = bot_hp`).
    if dr < alpha_k * f_min_mesa(top_hp, bot_hp) {
        // `redo1_mlt` (`turb_info.f90:590-603`) for every `kk`; a failure only
        // sets `ierr` (`:582-584`).
        let mut first_err = None;
        for kk in k_top..=k_bot {
            // `if (dr >= s% mlt_mixing_length(k)) return` (`:598`).
            if dr >= model.aux.mixing.mlt_mixing_length[kk] {
                continue;
            }
            let new_alpha = dr / model.scale_height[kk];
            if let Err(e) = do1_mlt_2(model, kk, Some(new_alpha), None) {
                first_err.get_or_insert(e);
            }
        }
        if let Some(e) = first_err {
            return Err(e);
        }
    }
    Ok(())
}

/// `update_vars` irradiation block (`star/private/hydro_vars.f90:258-265`)
/// with `eval_irradiation_heat` (`star/private/star_utils.f90:1849-1866`):
/// heat in erg g$^{-1}$ s$^{-1}$ deposited in the outer column depth
/// `column_depth_for_irradiation` (g cm$^{-2}$).
pub(crate) fn set_irradiation_heat(model: &mut StarModel) {
    let nz = model.nz;
    if model.aux.irradiation_heat.len() != nz {
        model.aux.irradiation_heat.resize(nz, 0.0);
    }
    if model.controls.irradiation_flux == 0.0 {
        model.aux.irradiation_heat[..nz].fill(0.0);
        return;
    }
    for k in 0..nz {
        model.aux.irradiation_heat[k] = eval_irradiation_heat(model, k);
    }
}

/// `eval_irradiation_heat` (`star/private/star_utils.f90:1849-1866`).
fn eval_irradiation_heat(model: &StarModel, k: usize) -> f64 {
    let mut heat = 0.0;
    let flux = model.controls.irradiation_flux;
    let col = model.controls.column_depth_for_irradiation;
    if flux != 0.0 {
        let irradiation_dq =
            spyres_const::PI4 * model.r[0] * model.r[0] * col / model.xmstar;
        let xq = 1.0 - model.q[k];
        if irradiation_dq > xq {
            let eps = 0.25 * flux / col;
            if irradiation_dq < xq + model.dq[k] {
                heat = eps * (irradiation_dq - xq) / model.dq[k];
            } else {
                heat = eps;
            }
        }
    }
    heat
}

/// Evaluates all zone and face microphysics and hydrodynamic variables
/// (`set_hydro_vars` in `star/private/hydro_vars.f90:500-635`).
///
/// # Errors
/// Returns [`StarError`] if any microphysics, MLT, mixing, or boundary
/// evaluation fails.
pub fn set_hydro_vars(
    model: &mut StarModel,
    skip_net: bool,
    skip_net_jacobian: bool,
) -> Result<(), StarError> {
    // The Newton solver evaluates its variables through this function
    // (`eval_henyey_equations_into`) while `doing_struct_burn_mix`; that is
    // upstream's `set_vars_for_solver` skip set
    // (`star/private/solver_support.f90:825-837`).
    let solver = model.aux.doing_struct_burn_mix;
    set_hydro_vars_with_skips(
        model,
        skip_net,
        skip_net_jacobian,
        SetHydroVarsSkips {
            solver,
            ..SetHydroVarsSkips::default()
        },
    )
}

/// The `set_hydro_vars` skip flags that `set_final_vars` sets from
/// `.not. s% need_to_setvars` (`star/private/hydro_vars.f90:91-164`) and
/// `remesh_for_RSP2`'s `setvars` (`star/private/hydro_rsp2_support.f90:96-123`).
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct SetHydroVarsSkips {
    /// `skip_basic_vars` and `skip_micro_vars` (with `skip_eos`, `skip_kap`,
    /// `skip_neu`, `skip_net`): keep the basic and microphysics variables of
    /// the last evaluation.
    pub(crate) micro: bool,
    /// `skip_neu`: forwarded to `set_micro_vars`, where `do1_neu_kap` is
    /// skipped only when both `skip_kap` and `skip_neu` are `true`
    /// (`star/private/micro.f90:104-105, 221-236`).
    pub(crate) neu: bool,
    /// `skip_mlt`: keep the MLT/TDC results of the last evaluation, including
    /// `alpha_mlt`, `gradr_factor` and `mlt_vc`.
    pub(crate) mlt: bool,
    /// `set_vars` calls `reset_starting_vectors` before `set_hydro_vars`
    /// (`star/private/hydro_vars.f90:80`), so the start values are refilled
    /// from the current state (`hydro_vars.f90:719-741`).
    pub(crate) reset_starting_vectors: bool,
    /// The skip set of the solver's `set_vars_for_solver`
    /// (`star/private/solver_support.f90:825-837`): `skip_other_cgrav`,
    /// `skip_m_grav_and_grav`, `skip_grads`, `skip_rotation`, `skip_brunt`,
    /// `skip_mixing_info` and `skip_set_cz_bdy_mass`, and no irradiation
    /// update. `set_vars` and `set_final_vars` pass all of these as false
    /// (`star/private/hydro_vars.f90:62-85,91-164`), including the post-burn
    /// `set_vars` inside `do_struct_burn_mix` (`struct_burn_mix.f90:112`).
    pub(crate) solver: bool,
    /// Leave `i_rot`, `omega`, `fp_rot` and `ft_rot` as they stand instead of
    /// running `set_rotation_info(s, .true.)` (`star/private/hydro_vars.f90:539-543`):
    /// for a caller whose upstream counterpart refreshes them at another
    /// point, or has no counterpart at all (see
    /// [`set_hydro_vars_keep_rotation_info`]).
    pub(crate) keep_rotation_info: bool,
    /// `skip_other_cgrav`: skip `set_cgrav` (`hydro_vars.f90:525`).
    pub(crate) other_cgrav: bool,
    /// `skip_m_grav_and_grav`: skip `set_m_grav_and_grav` (`hydro_vars.f90:530`).
    pub(crate) m_grav_and_grav: bool,
    /// `skip_grads`: skip `do_brunt_B` and `set_grads` (`hydro_vars.f90:545`).
    pub(crate) grads: bool,
    /// `skip_rotation`: skip `set_rotation_info` unless `w_div_wc_flag`
    /// (`hydro_vars.f90:539`).
    pub(crate) rotation: bool,
    /// `skip_brunt`: skip `do_brunt_N2` (`hydro_vars.f90:621`).
    pub(crate) brunt: bool,
    /// `skip_mixing_info`: skip `other_adjust_mlt_gradT_fraction`,
    /// `set_abs_du_div_cs`, `alpha_mlt`/`other_alpha_mlt`, `set_mixing_info`,
    /// and `RSP2` mixing/diffusivity fields (`hydro_vars.f90:555-580, 627`).
    pub(crate) mixing_info: bool,
    /// `skip_set_cz_bdy_mass`: skip `set_cz_bdy_mass` inside `set_mixing_info`
    /// (`hydro_vars.f90:629`).
    pub(crate) set_cz_bdy_mass: bool,
    /// Skip `update_vars`'s entry reset of `mixing_type` and
    /// `adjust_mlt_gradt_fraction` (`star/private/hydro_vars.f90:232-235`):
    /// upstream `set_final_vars` calls `set_hydro_vars` directly rather than
    /// `update_vars` (`star/private/hydro_vars.f90:91-164`).
    pub(crate) skip_update_vars_mixing_reset: bool,
}

impl SetHydroVarsSkips {
    /// Upstream `remesh_for_RSP2` `setvars` skip set
    /// (`star/private/hydro_rsp2_support.f90:99-121`): runs `set_basic_vars`,
    /// `eos`, `kap`, `get_tau`, `set_m_grav_and_grav`, and `set_RSP2_vars`,
    /// while skipping `neu`, `other_cgrav`, `irradiation_heat`, `grads`,
    /// `rotation` (unless `w_div_wc_flag`), `brunt`, `mixing_info`,
    /// `set_cz_bdy_mass`, and `mlt` (and calling `set_hydro_vars` directly,
    /// not `update_vars`).
    #[must_use]
    pub(crate) const fn remesh_for_rsp2() -> Self {
        Self {
            micro: false,
            neu: true,
            mlt: true,
            reset_starting_vectors: false,
            solver: false,
            keep_rotation_info: false,
            other_cgrav: true,
            m_grav_and_grav: false,
            grads: true,
            rotation: true,
            brunt: true,
            mixing_info: true,
            set_cz_bdy_mass: true,
            skip_update_vars_mixing_reset: true,
        }
    }
}

/// [`set_hydro_vars`] without its `set_rotation_info(s, .true.)`
/// (`star/private/hydro_vars.f90:539-543`), so that `i_rot`, `omega`,
/// `fp_rot` and `ft_rot` stay as they are. With a tidal deformation hook
/// every `set_rotation_info` moves `i_rot` and `omega`, because the blend
/// reads the current `omega` (`star/private/hydro_rotation.f90:317-336`),
/// so a refresh that upstream does not make changes the model. This is for
/// the variable refreshes that have no `set_rotation_info` in upstream at
/// that point: the binary set-up and the binary loop's post-remesh
/// `set_vars`, which `star_evolve_step_part1` repeats as the single upstream
/// `set_vars_if_needed` (`star/private/evolve.f90:1891`), and the relax
/// refresh between accepted steps (issue #761).
///
/// # Errors
/// Returns [`StarError`] if any microphysics, MLT, mixing, or boundary
/// evaluation fails.
pub fn set_hydro_vars_keep_rotation_info(
    model: &mut StarModel,
) -> Result<(), StarError> {
    set_hydro_vars_with_skips(
        model,
        false,
        false,
        SetHydroVarsSkips {
            keep_rotation_info: true,
            ..SetHydroVarsSkips::default()
        },
    )?;
    run_update_vars_post_hooks(model)
}

/// `reset_starting_vectors` of `set_vars` (`star/private/hydro_vars.f90:80`).
/// The start-value latch is `set_basic_vars`'
/// (`star/private/hydro_vars.f90:719-745`), applied there or, on a
/// microphysics cache hit, where the cache restores its results.
fn fill_reset_starting_vectors(model: &mut StarModel) {
    crate::state::star_utils_start::reset_starting_vectors(model);
}

/// `v_start` after `reset_starting_vectors` and the `set_basic_vars` latch:
/// `v` when `v_flag`, otherwise left at `-1d99`
/// (`star/private/star_utils.f90:1571`, `star/private/hydro_vars.f90:728-730`).
/// Without `v_flag` the only reader is the op-split burn's infall test
/// `minval(s% v_start(1:nz))` (`star/private/struct_burn_mix.f90:875`).
pub(crate) fn latch_v_start(model: &mut StarModel) {
    if model.controls.v_flag {
        model.v_start.clone_from(&model.v);
    } else {
        model.v_start.clear();
        model.v_start.resize(model.nz, -1.0e99);
    }
}

/// Sets `model.scale_height[0..nz]` (`set_scale_height` in
/// `star/private/star_utils.f90:1716-1747`).
///
/// Upstream runs this unconditionally inside `set_hydro_vars`
/// (`star/private/hydro_vars.f90:537`), prior to `set_mlt_vars`. When
/// `skips.mlt` is `true` (such as `set_final_vars` when
/// `need_to_setvars == false`), `set_mlt_vars` does not overwrite
/// `scale_height`, so `set_mixing_info` subsequently updates `conv_vel` using
/// the `Hp = min(Peos_face/(rho_face*grav), sqrt(Peos_face/cgrav)/rho_face)`
/// values computed here. Resizing `model.scale_height` when shorter than `nz`
/// allocates the vector buffer (`StarModel` lazily grows some buffers whereas
/// upstream pre-allocates `nz`).
pub(crate) fn set_scale_height(model: &mut StarModel) {
    let nz = model.nz;
    if nz == 0 {
        return;
    }
    if model.scale_height.len() < nz {
        model.scale_height.resize(nz, 0.0);
    }
    for k in 0..nz {
        let cgrav_k = model.cgrav[k];
        if cgrav_k == 0.0 {
            model.scale_height[k] = 0.0;
            continue;
        }
        let alfa = if k == 0 {
            1.0
        } else {
            model.dq[k - 1] / (model.dq[k - 1] + model.dq[k])
        };
        let beta = 1.0 - alfa;
        let (rho_face, peos_face) = if alfa == 1.0 {
            (model.rho[k], model.peos[k])
        } else {
            (
                alfa * model.rho[k] + beta * model.rho[k - 1],
                alfa * model.peos[k] + beta * model.peos[k - 1],
            )
        };
        let hp = peos_face / (rho_face * model.grav[k]);
        let alt_hp = if cgrav_k <= 0.0 {
            model.r[k]
        } else {
            (peos_face / cgrav_k).sqrt() / rho_face
        };
        // `star_utils.o:c9b4`: `minsd %xmm4, %xmm0` (`dst = alt_hp`, `src = hp`).
        model.scale_height[k] = f_min_mesa(alt_hp, hp);
    }
}

/// `set_cgrav` (`star/private/hydro_vars.f90:763-776`): the `other_cgrav`
/// hook when `use_other_cgrav`, else `cgrav(1:nz) = standard_cgrav`. With no
/// hook installed the hook is upstream's default, `default_other_cgrav`
/// (`star/other/other_cgrav.f90:33-43`, installed at
/// `star/private/init.f90:615`), which sets `cgrav(:) = standard_cgrav`.
///
/// Besides `set_hydro_vars` (`star/private/hydro_vars.f90:525`), upstream
/// calls it at the start of every try of `do_step_part1` when
/// `rotation_flag` (`star/private/evolve.f90:340-341`, in
/// `crate::evolve::evolve::do_step_part1_rotation`) and at the start of
/// `implicit_mdot_loop` when `RSP_flag` (`star/private/evolve.f90:583-586`).
///
/// # Errors
/// Returns [`StarError`] if the installed `other_cgrav` hook fails.
pub fn set_cgrav(model: &mut StarModel) -> Result<(), StarError> {
    if model.controls.use_other_cgrav {
        if let Some(hook) = model.aux.other_cgrav.clone() {
            hook.apply(model)
        } else {
            default_other_cgrav(model);
            Ok(())
        }
    } else {
        let nz = model.nz;
        model.cgrav[..nz].fill(spyres_const::STANDARD_CGRAV);
        Ok(())
    }
}

/// `default_other_cgrav` (`star/other/other_cgrav.f90:33-43`), the
/// `other_cgrav` routine upstream installs before `extras_controls`
/// (`star/private/init.f90:615`) and so runs when `use_other_cgrav` is set
/// without a case hook: `s%cgrav(:) = standard_cgrav` (`:42`).
pub(crate) fn default_other_cgrav(model: &mut StarModel) {
    model.cgrav.fill(spyres_const::STANDARD_CGRAV);
}

/// `default_other_alpha_mlt` (`star/other/other_alpha_mlt.f90:30-39`), the
/// `other_alpha_mlt` routine upstream installs before `extras_controls`
/// (`star/private/init.f90:617`) and so runs when `use_other_alpha_mlt` is
/// set without a case hook: `s%alpha_mlt(:) = s%mixing_length_alpha`
/// (`:38`).
pub(crate) fn default_other_alpha_mlt(model: &mut StarModel) {
    model
        .aux
        .mixing
        .alpha_mlt
        .fill(model.controls.mixing_length_alpha);
}

/// `default_other_momentum` (`star/other/other_momentum.f90:30-42`), the
/// `other_momentum` routine upstream installs before `extras_controls`
/// (`star/private/init.f90:610`) and so runs when `use_other_momentum` is set
/// without a case hook: leaves `extra_grav` unchanged (`ierr = 0`).
pub(crate) fn default_other_momentum(_model: &mut StarModel) {}

/// Post-`set_hydro_vars` steps executed by `update_vars`
/// (`star/private/hydro_vars.f90:249-266`): `other_momentum` and
/// `set_irradiation_heat`.
fn run_update_vars_post_hooks(model: &mut StarModel) -> Result<(), StarError> {
    if model.nz == 0 {
        return Ok(());
    }
    if model.controls.use_other_momentum {
        match model.aux.other_momentum.clone() {
            Some(hook) => hook.apply(model)?,
            None => default_other_momentum(model),
        }
    }
    set_irradiation_heat(model);
    Ok(())
}

/// Unpacks solver vector `xh` into `(lnd, rho, lnT, T, lnR, r, lum, ...)`
/// (`unpack_xh` in `star/private/hydro_vars.f90:271-367`).
///
/// # Errors
/// Propagates layout/unpack validation errors from `StarModel::try_unpack_xh`.
pub fn unpack_xh(model: &mut StarModel) -> Result<(), StarError> {
    model.try_unpack_xh()
}

/// Evaluates variables if `need_to_setvars` is set (`set_vars_if_needed` in
/// `star/private/hydro_vars.f90:47-59`).
///
/// # Errors
/// Returns [`StarError`] from `set_vars`.
pub fn set_vars_if_needed(model: &mut StarModel) -> Result<(), StarError> {
    if !model.aux.need_to_setvars {
        // `star/private/hydro_vars.f90:54`.
        model.run_counters.num_skipped_setvars += 1;
        return Ok(());
    }
    set_vars(model)
}

/// Unpacks `xh`, evaluates variables, and runs post-`set_hydro_vars` hooks
/// (`update_vars` in `star/private/hydro_vars.f90:205-268`).
///
/// # Errors
/// Returns [`StarError`] from [`unpack_xh`], [`set_hydro_vars`], or
/// `other_momentum`.
pub fn update_vars(model: &mut StarModel) -> Result<(), StarError> {
    update_vars_with_skips(
        model,
        SetHydroVarsSkips {
            reset_starting_vectors: false,
            ..SetHydroVarsSkips::default()
        },
    )
}

/// Unpacks `xh`, evaluates variables with caller-supplied skip flags, and runs
/// post-`set_hydro_vars` hooks (`set_some_vars` in
/// `star/private/hydro_vars.f90:167-202`).
///
/// # Errors
/// Returns [`StarError`] from [`unpack_xh`], [`set_hydro_vars`], or
/// `other_momentum`.
#[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
pub fn set_some_vars(
    model: &mut StarModel,
    skip_micro_vars: bool,
    skip_mlt: bool,
    skip_grads: bool,
    skip_rotation: bool,
    skip_brunt: bool,
    skip_other_cgrav: bool,
    skip_mixing_info: bool,
    skip_set_cz_bdy_mass: bool,
) -> Result<(), StarError> {
    update_vars_with_skips(
        model,
        SetHydroVarsSkips {
            micro: skip_micro_vars,
            mlt: skip_mlt,
            grads: skip_grads,
            rotation: skip_rotation,
            brunt: skip_brunt,
            other_cgrav: skip_other_cgrav,
            mixing_info: skip_mixing_info,
            set_cz_bdy_mass: skip_set_cz_bdy_mass,
            ..SetHydroVarsSkips::default()
        },
    )
}

/// `set_final_vars` (`star/private/hydro_vars.f90:91-164`): reruns only
/// what the last solver evaluation skipped. With `need_to_setvars` false the
/// basic, micro and MLT variables, and so `mlt_vc`, stay as the last solver
/// iteration left them; gravity, gradients, rotation information, Brunt and
/// the convective-boundary masses are recomputed, and the mixing information
/// only under `recalc_mix_info_after_evolve`. `do_step_part2` calls it once,
/// after the `implicit_mdot_loop` exits and so after the omega mix
/// (`star/private/evolve.f90:694-696`).
///
/// `dt` is the step's timestep in seconds.
///
/// # Errors
/// Returns [`StarError`] from [`set_hydro_vars`] or from the mixing
/// recalculation.
pub fn set_final_vars(model: &mut StarModel, dt: f64) -> Result<(), StarError> {
    let prev_ok_mix = model.aux.mixing.okay_to_set_mixing_info;
    model.aux.mixing.okay_to_set_mixing_info =
        model.controls.mix_wind.recalc_mix_info_after_evolve;
    // `set_final_vars` calls `set_hydro_vars`, not `update_vars`, so
    // `irradiation_heat` keeps its start-of-step value.
    let irradiation_heat = model.aux.irradiation_heat.clone();
    let skip = !model.aux.need_to_setvars;
    // `star/private/hydro_vars.f90:137-142`.
    if skip {
        model.run_counters.num_skipped_setvars += 1;
    } else {
        model.run_counters.num_setvars += 1;
    }
    let final_res = set_hydro_vars_with_skips(
        model,
        false,
        false,
        SetHydroVarsSkips {
            micro: skip,
            mlt: skip,
            // `set_hydro_vars` directly, not `update_vars`, so `update_vars`'s
            // reset of `mixing_type` and `adjust_mlt_gradT_fraction` is
            // skipped even when `recalc_mix_info_after_evolve` is true.
            skip_update_vars_mixing_reset: true,
            ..SetHydroVarsSkips::default()
        },
    );
    if final_res.is_ok() {
        model.aux.need_to_setvars = false;
    }
    model.aux.irradiation_heat = irradiation_heat;
    model.aux.mixing.okay_to_set_mixing_info = prev_ok_mix;
    final_res?;
    if model.controls.do_mix
        && model.controls.mix_wind.recalc_mix_info_after_evolve
    {
        crate::evolve::struct_burn_mix::refresh_mixing_state(model, dt, &[])?;
    }
    // `if (s% op_split_burn)` (`star/private/hydro_vars.f90:157-162`), after
    // the `ierr` return.
    if model.controls.op_split_burn {
        crate::evolve::struct_burn_mix::apply_burn_avg_epsnuc(model);
    }
    Ok(())
}

/// `set_vars` (`star/private/hydro_vars.f90:62-88`, `update_vars` `:205-268`):
/// resets the start values to the current state and evaluates all variables.
///
/// # Errors
/// Returns the [`StarError`] of [`set_hydro_vars`] or `other_momentum`.
pub fn set_vars(model: &mut StarModel) -> Result<(), StarError> {
    // `star/private/hydro_vars.f90:78`.
    model.run_counters.num_setvars += 1;
    update_vars_with_skips(
        model,
        SetHydroVarsSkips {
            reset_starting_vectors: true,
            ..SetHydroVarsSkips::default()
        },
    )
}

fn update_vars_with_skips(
    model: &mut StarModel,
    skips: SetHydroVarsSkips,
) -> Result<(), StarError> {
    // `update_vars` -> `unpack_xh` (`star/private/hydro_vars.f90:225-226`).
    if model.nz > 0
        && (model.aux.doing_finish_load_model || !model.controls.rsp_flag)
    {
        unpack_xh(model)?;
    }
    set_hydro_vars_with_skips(model, false, false, skips)?;
    run_update_vars_post_hooks(model)
}

/// [`set_hydro_vars`] with upstream's `skip_micro_vars` and `skip_mlt`
/// (`star/private/hydro_vars.f90:509-603`).
///
/// # Errors
/// Returns [`StarError`] if any microphysics, MLT, mixing, or boundary
/// evaluation fails.
pub(crate) fn set_hydro_vars_with_skips(
    model: &mut StarModel,
    skip_net: bool,
    skip_net_jacobian: bool,
    skips: SetHydroVarsSkips,
) -> Result<(), StarError> {
    // `start_time` / `update_time(..., s% time_set_hydro_vars)` (`star/private/hydro_vars.f90:507, 651`).
    let timing_start = model.aux.timing.start_time();
    let timed = set_hydro_vars_with_skips_timed_body(model, skip_net, skip_net_jacobian, skips);
    model.aux.timing.update_time(
        timing_start,
        crate::state::timing::TimeBucket::SetHydroVars,
    );
    timed
}

/// The body of [`set_hydro_vars_with_skips`], between its timers.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn set_hydro_vars_with_skips_timed_body(
    model: &mut StarModel,
    skip_net: bool,
    skip_net_jacobian: bool,
    skips: SetHydroVarsSkips,
) -> Result<(), StarError> {
    // `xa` must follow the star's net (`star/private/net.f90:589-691`).
    crate::micro::micro::check_xa_follows_net(model)?;
    // Match `update_vars` -> `unpack_xh` -> `set_qs`
    // (`star/private/hydro_vars.f90:225-226, 359-366` and
    // `star/private/star_utils.f90:712-752`): rebuild `q` from `dq` via
    // `q[k] = q[k-1] - dq[k-1]` when `.not. RSP_flag` before
    // `eval_or_restore` invokes `set_m_and_dm` and `set_m_grav_and_grav`
    // (critical after `do_adjust_mass` sets `q = 1 - sumdq`).
    if model.nz > 0 && !model.controls.rsp_flag {
        model.set_qs()?;
    }
    if skips.reset_starting_vectors {
        fill_reset_starting_vectors(model);
    }
    let nz = model.nz;
    // Upstream `update_vars` resets `mixing_type` and
    // `adjust_mlt_gradT_fraction` before calling `set_hydro_vars` whenever
    // mixing info is enabled (`star/private/hydro_vars.f90:82,225-236`,
    // #971); direct `set_hydro_vars` callers such as `set_final_vars` set
    // `skip_update_vars_mixing_reset`.
    if nz > 0
        && (model.aux.doing_finish_load_model || !model.controls.rsp_flag)
        && !skips.solver
        && !skips.mixing_info
        && model.aux.mixing.okay_to_set_mixing_info
        && !skips.skip_update_vars_mixing_reset
    {
        if model.mixing_type.len() != nz {
            model.mixing_type.resize(nz, MixingType::NoMixing);
        }
        model.mixing_type[..nz].fill(MixingType::NoMixing);
        if model.aux.mixing.mlt_mixing_type.len() != nz
            || model.aux.mixing.adjust_mlt_gradt_fraction.len() != nz
        {
            model.aux.mixing.resize(nz);
        }
        model.aux.mixing.adjust_mlt_gradt_fraction[..nz].fill(-1.0);
    }
    if !skips.micro {
        MicrophysicsCache::eval_or_restore(
            model,
            skip_net,
            skip_net_jacobian,
            !skips.solver,
            skips.neu,
        )?;
        crate::micro::micro::latch_csound_start(model);
        crate::micro::micro::set_micro_face_values(model);
    }
    if nz == 0 {
        return Ok(());
    }
    // `if (.not. skip_other_cgrav) call set_cgrav(s, ierr)` after the micro
    // variables and before `get_tau` and `set_m_grav_and_grav`
    // (`star/private/hydro_vars.f90:525-534`).
    if !(skips.solver || skips.other_cgrav) {
        set_cgrav(model)?;
    }
    // `call get_tau(s, ierr)` runs unconditionally outside `set_micro_vars`
    // even when `skip_micro_vars` is true (`star/private/hydro_vars.f90:527`).
    crate::micro::micro::do_get_tau(model)?;
    if !(skips.solver || skips.m_grav_and_grav) {
        model.set_m_grav_and_grav()?;
    }
    if model.aux.mixing.mlt_mixing_type.len() != nz {
        model.aux.mixing.resize(nz);
    }

    // `call set_scale_height(s)` runs unconditionally before `set_rotation_info`
    // and `if (.not. skip_mlt)` (`star/private/hydro_vars.f90:537`).
    set_scale_height(model);

    // `if (s% rotation_flag .and. (.not. skip_rotation .or. s% w_div_wc_flag))
    // call set_rotation_info(s, .true., ierr)`, before `do_brunt_B` and
    // `set_grads` (`star/private/hydro_vars.f90:539-543`). The solver's
    // `set_vars_for_solver` passes `skip_rotation = .true.`
    // (`star/private/solver_support.f90:832`), so its iterations refresh
    // the rotation information only with `w_div_wc_flag`.
    if rotation_info_refreshed(model, skips) {
        refresh_rotation_info(model)?;
    }
    if !(skips.solver || skips.grads) {
        do_brunt_b(model)?;
        crate::mix::mixing_state::try_set_grads(model)?;
    }

    // `other_adjust_mlt_gradT_fraction` and `set_abs_du_div_cs`
    // (`star/private/hydro_vars.f90:555-563`).
    if !(skips.solver || skips.mixing_info)
        && model.aux.mixing.okay_to_set_mixing_info
    {
        if !model.controls.rsp2_flag {
            if let Some(hook) =
                model.aux.other_adjust_mlt_gradt_fraction.clone()
            {
                hook.apply(model)?;
                if model.aux.mixing.adjust_mlt_gradt_fraction.len() < nz {
                    return Err(StarError::InvalidInput(format!(
                        "other_adjust_mlt_gradT_fraction left len={} < nz={nz}",
                        model.aux.mixing.adjust_mlt_gradt_fraction.len()
                    )));
                }
                if let Some((k, &f)) =
                    model.aux.mixing.adjust_mlt_gradt_fraction[..nz]
                        .iter()
                        .enumerate()
                        .find(|(_, v)| !v.is_finite())
                {
                    return Err(StarError::InvalidInput(format!(
                        "other_adjust_mlt_gradT_fraction produced non-finite value at face {k}: {f}"
                    )));
                }
            }
        }
        crate::io::history::set_abs_du_div_cs(model);
    }

    if !skips.mlt && !model.controls.rsp_flag {
        if !(skips.solver || skips.mixing_info)
            && model.aux.mixing.okay_to_set_mixing_info
        {
            if model.controls.mix_wind.make_gradr_sticky_in_solver_iters {
                model.aux.fixed_gradr_sticky.fill(false);
            }
            model.aux.mixing.alpha_mlt[..nz]
                .fill(model.controls.mixing_length_alpha);
            // `star/private/hydro_vars.f90:572-579`.
            if model.controls.use_other_alpha_mlt {
                match model.aux.other_alpha_mlt.clone() {
                    Some(hook) => hook.apply(model)?,
                    None => default_other_alpha_mlt(model),
                }
            }
        }
        // `star/private/hydro_vars.f90:582-600`.
        if model.controls.misc.use_other_gradr_factor {
            match model.aux.other_gradr_factor.clone() {
                Some(hook) => hook.apply(model)?,
                // `null_other_gradr_factor`
                // (`star/other/other_gradr_factor.f90:30-42`).
                None => model.aux.mixing.gradr_factor[..nz].fill(1.0),
            }
        } else if model.controls.mix_wind.use_t_tau_gradr_factor {
            let t_tau_id = model.controls.atm_t_tau_relation.id();
            for k in 0..nz {
                let dq = spyres_atm::eval_t_tau_dq_dtau(t_tau_id, model.tau[k])
                    .map_err(|e| {
                        StarError::MicrophysicsError(format!(
                            "eval_t_tau_dq_dtau failed at face {k}: {e}"
                        ))
                    })?;
                model.aux.mixing.gradr_factor[k] = 1.0 + dq;
            }
        } else {
            model.aux.mixing.gradr_factor[..nz].fill(1.0);
        }

        // `star/private/hydro_vars.f90:602-610`. `RSP_flag` never reaches
        // here (`.not. s% RSP_flag` above), but the test is upstream's.
        if model.controls.tdc_alpha_m > 0.0
            && model.controls.mlt_option == MltOption::Tdc
            && !(model.controls.rsp2_flag || model.controls.rsp_flag)
        {
            crate::hydro::tdc_hydro::set_viscosity_vars_tdc(model)?;
        }

        set_mlt_vars(model)?;
        check_for_redo_mlt(model)?;
    }

    // `if (.not. skip_brunt) call do_brunt_N2` (`star/private/hydro_vars.f90:621-625`),
    // `if (.not. skip_mixing_info) call set_mixing_info` (`:627-631`), then
    // `if (s% RSP2_flag) call set_RSP2_vars` (`:640-647`), and finally `u_flag`.
    if !(skips.solver || skips.brunt) {
        do_brunt_n2(model)?;
    }
    if !(skips.solver || skips.mixing_info)
        && model.aux.mixing.okay_to_set_mixing_info
    {
        let skip_set_cz_bdy_mass =
            skips.set_cz_bdy_mass || !model.aux.mixing.have_new_generation;
        crate::mix::mix_info::set_mixing_info_with_skip(
            model,
            skip_set_cz_bdy_mass,
        )?;
    }
    // `if (s% j_rot_flag) call compute_j_fluxes_and_extra_jdot(s% id, ierr)`
    // (`star/private/hydro_vars.f90:633-638`).
    if model.controls.j_rot_flag {
        compute_j_fluxes(model)?;
    }
    // `set_hydro_vars` does not evaluate the surface boundary condition:
    // `get_surf_PT` runs in `PT_eqns_surf` on every evaluation of the
    // equations (`star/private/hydro_eqns.f90:838`), here
    // `assemble_henyey_system`, and in `set_Teff` for `RSP`
    // (`star/private/rsp.f90:65, 317`).
    if model.controls.rsp2_flag {
        crate::hydro::eqns::check_start_of_step_arrays(model)?;
        crate::rsp::rsp2_ad::update_rsp2_vars_ad(model)?;
    }
    // `set_vars` does not evaluate `eps_grav` (`hydro_energy.f90:389-418`) or
    // `do_uface_and_Pface` (`hydro_eqns.f90:86`, `eval_equ_for_solver`).
    Ok(())
}

/// `compute_j_fluxes_and_extra_jdot` from `set_hydro_vars`
/// (`star/private/hydro_rotation.f90:808-872`), storing `j_flux(1:nz)` in
/// the 33-slot layout the `dj_rot_dt` equation reads. Upstream writes
/// `'failed in compute_j_fluxes'` on an error (`hydro_vars.f90:635-637`).
///
/// # Errors
/// [`StarError::InvalidInput`] with `use_other_torque`: the `other_torque`
/// hook is called from the case's extras, which `set_vars` does not
/// receive. Otherwise the errors of the flux evaluation and of a
/// `binary_other_torque` hook.
fn compute_j_fluxes(model: &mut StarModel) -> Result<(), StarError> {
    if model.controls.use_other_torque {
        return Err(StarError::InvalidInput(String::from(
            "j_rot_flag with use_other_torque: set_hydro_vars calls \
             other_torque through compute_j_fluxes_and_extra_jdot \
             (star/private/hydro_rotation.f90:826-833), and SPYRES's \
             set_vars does not receive the case's extras",
        )));
    }
    let mut extras = crate::inlist::runner::DefaultStarExtras;
    match crate::rotation::am_flux::compute_j_fluxes_and_extra_jdot(
        model,
        &mut extras,
    ) {
        Ok(j_flux) => {
            model.aux.j_flux = j_flux
                .iter()
                .map(crate::rotation::am_flux::jflux_to_star33)
                .collect();
            Ok(())
        }
        Err(e) => {
            println!(" failed in compute_j_fluxes");
            Err(e)
        }
    }
}

#[cfg(test)]
#[path = "../unit_tests/inline/hydro_vars.rs"]
mod tests;
