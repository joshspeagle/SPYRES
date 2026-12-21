// SPDX-License-Identifier: GPL-3.0-or-later
//! Targeted coverage and physical-invariant tests for
//! `spyres_star::hydro::vars` and `spyres_star::hydro::brunt_surf`.

#![forbid(unsafe_code)]

use std::sync::OnceLock;

use spyres_atm::{AtmEosCallbackResult, AtmError};
use spyres_chem::NuclideCatalog;
use spyres_const::{
    MixingType, BOLTZ_SIGMA, FOUR_PI, LN10, L_SUN, M_SUN, R_SUN, STANDARD_CGRAV,
};
use spyres_eos::NUM_EOS_BASIC_RESULTS;
use spyres_star::controls::{
    AtmIrradiatedOpacity, AtmOption, AtmTTauOpacity, AtmTTauRelation,
};
use spyres_star::hydro::brunt_surf::{
    atm_kap_proc, check_surf_pt_outputs, do_brunt_b, do_brunt_n2, eval_surf_bc,
    get_atm_pt, get_atm_tau_base, get_surf_pt, get_surf_pt_args, get_table,
    AtmOtherKap,
};
use spyres_star::hydro::vars::{
    check_for_redo_mlt, do1_mlt_2, eval_superad_reduction, get_results,
    set_final_vars, set_hydro_vars, set_mlt_vars, set_vars, update_vars,
    GetResultsFace, GetResultsIn,
};
use spyres_star::micro::other_hooks::{
    OtherKapGetArgs, OtherKapGetHandle, OtherKapGetHook, OtherKapGetResult,
};
use spyres_star::rsp::eos_kap::RspChemCache;
use spyres_star::state::aux_hooks::{
    OtherAdjustMltGradtFractionHandle, OtherAdjustMltGradtFractionHook,
    OtherMltResultsArgs, OtherMltResultsHandle, OtherMltResultsHook,
    OtherSurfacePtHandle, OtherSurfacePtHook, StarModelHook,
    StarModelHookHandle,
};
use spyres_star::state::model::SurfPt;
use spyres_star::state::star_ad::StarAdOrder1;
use spyres_star::state::star_lib::{star_mlt_grad_t, star_mlt_results};
use spyres_star::{
    load_zams_model, record_start_of_step_energy_integrals,
    reset_dpdr_drhodr_info, StarControls, StarError, StarJobControls,
    StarModel,
};
use spyres_turb::{MltOption, ThermohalineOption, TurbOutput};

fn fill_vec<T: Clone>(v: &mut Vec<T>, n: usize, val: T) {
    v.clear();
    v.resize(n, val);
}

fn base_zams() -> &'static StarModel {
    static ZAMS: OnceLock<StarModel> = OnceLock::new();
    ZAMS.get_or_init(|| {
        let controls = StarControls {
            zbase: 0.02,
            ..StarControls::default()
        };
        load_zams_model(controls, StarJobControls::default())
            .expect("1 Msun ZAMS model should load")
    })
}

fn compact_zams(nz_target: usize, mut controls: StarControls) -> StarModel {
    if controls.zbase < 0.0 {
        controls.zbase = 0.02;
    }
    let full = base_zams();
    let nz = nz_target.max(4).min(full.nz);
    let sp = full.species;
    let mut m = StarModel::new(
        nz,
        full.chem_id.clone(),
        StarJobControls::default(),
        controls,
    );
    m.mstar = full.mstar;
    m.m_center = full.m_center;
    m.r_center = full.r_center;
    m.xmstar = full.xmstar;
    m.dt = full.dt;
    let stride = full.nz / nz;
    let mut dm_sum = 0.0;
    for k in 0..nz {
        let src_lo = k * stride;
        let src_hi = if k + 1 == nz {
            full.nz
        } else {
            (k + 1) * stride
        };
        let mut dm_cell = 0.0;
        let mut weighted_rho = 0.0;
        let mut weighted_temp = 0.0;
        let mut xa_w = vec![0.0; sp];
        for i in src_lo..src_hi {
            dm_cell += full.dm[i];
            weighted_rho += full.dm[i] * full.lnd[i];
            weighted_temp += full.dm[i] * full.ln_t[i];
            for (s, w) in xa_w.iter_mut().enumerate() {
                *w += full.dm[i] * full.xa[i * sp + s];
            }
        }
        m.dm[k] = dm_cell;
        m.lnd[k] = weighted_rho / dm_cell;
        m.ln_t[k] = weighted_temp / dm_cell;
        m.lum[k] = full.lum[src_lo];
        for (s, &w) in xa_w.iter().enumerate() {
            m.xa[k * sp + s] = w / dm_cell;
        }
        dm_sum += dm_cell;
    }
    for (dq, &dm) in m.dq.iter_mut().zip(&m.dm) {
        *dq = dm / dm_sum;
    }
    m.xmstar = dm_sum;
    m.mstar = m.m_center + dm_sum;
    m.reconstruct_ln_r_from_lnd_and_dm();
    m.finish_init_model()
        .expect("compact ZAMS init should succeed");
    set_hydro_vars(&mut m, false, false).expect("compact ZAMS set_hydro_vars");
    m.save_start_values()
        .expect("compact ZAMS save_start_values");
    record_start_of_step_energy_integrals(&mut m);
    m.save_old_values();
    reset_dpdr_drhodr_info(&mut m);
    m
}

fn cached_compact_8() -> &'static StarModel {
    static ZAMS8: OnceLock<StarModel> = OnceLock::new();
    ZAMS8.get_or_init(|| compact_zams(8, StarControls::default()))
}

fn cached_compact_8_u_flag() -> &'static StarModel {
    static ZAMS8_U: OnceLock<StarModel> = OnceLock::new();
    ZAMS8_U.get_or_init(|| {
        let c = StarControls {
            u_flag: true,
            ..StarControls::default()
        };
        compact_zams(8, c)
    })
}

fn cached_compact_8_v_flag() -> &'static StarModel {
    static ZAMS8_V: OnceLock<StarModel> = OnceLock::new();
    ZAMS8_V.get_or_init(|| {
        let c = StarControls {
            v_flag: true,
            ..StarControls::default()
        };
        compact_zams(8, c)
    })
}

fn convective_face_index(m: &StarModel) -> usize {
    (1..m.nz.saturating_sub(1))
        .find(|&k| {
            m.aux.mixing.mlt_mixing_type[k] == MixingType::ConvectiveMixing
        })
        .expect("ZAMS model has an interior convective face")
}

fn model_face_inputs(m: &StarModel, k: usize) -> GetResultsIn {
    let ad = StarAdOrder1::constant;
    let alfa = m.dq[k - 1] / (m.dq[k - 1] + m.dq[k]);
    let beta = 1.0 - alfa;
    GetResultsIn {
        r: ad(m.r[k]),
        l: ad(m.lum[k]),
        t: ad(alfa * m.t[k] + beta * m.t[k - 1]),
        p: ad(alfa * m.peos[k] + beta * m.peos[k - 1]),
        opacity: ad(alfa * m.opacity[k] + beta * m.opacity[k - 1]),
        rho: ad(alfa * m.rho[k] + beta * m.rho[k - 1]),
        chi_rho: ad(alfa * m.chi_rho[k] + beta * m.chi_rho[k - 1]),
        chi_t: ad(alfa * m.chi_t[k] + beta * m.chi_t[k - 1]),
        cp: ad(alfa * m.cp[k] + beta * m.cp[k - 1]),
        gradr: ad(m.gradr[k]),
        grada: ad(m.aux.mixing.grada_face[k]),
        scale_height: ad(m.scale_height[k]),
        iso: 0,
        cgrav: m.cgrav[k],
        m: m.m_grav[k],
        gradl_composition_term: 0.0,
        mixing_length_alpha: m.controls.mixing_length_alpha,
        alpha_semiconvection: m.controls.alpha_semiconvection,
        thermohaline_coeff: m.controls.thermohaline_coeff,
        face: GetResultsFace::Given {
            dv: StarAdOrder1::constant(0.0),
            energy: ad(m.energy[k]),
            xh1: 0.7,
        },
    }
}

struct ScaleGradrHook(f64);

impl StarModelHook for ScaleGradrHook {
    fn apply(&self, model: &mut StarModel) -> Result<(), StarError> {
        let nz = model.nz;
        model.aux.mixing.gradr_factor[..nz].fill(self.0);
        Ok(())
    }
}

struct AdjustGradtFractionHook(f64);

impl OtherAdjustMltGradtFractionHook for AdjustGradtFractionHook {
    fn apply(&self, model: &mut StarModel) -> Result<(), StarError> {
        let nz = model.nz;
        model.aux.mixing.adjust_mlt_gradt_fraction[..nz].fill(self.0);
        Ok(())
    }
}

struct FixedMltResultsHook(f64);

impl OtherMltResultsHook for FixedMltResultsHook {
    fn call(
        &self,
        _model: &StarModel,
        args: &OtherMltResultsArgs,
    ) -> Result<TurbOutput<StarAdOrder1>, StarError> {
        let ad = StarAdOrder1::constant;
        Ok(TurbOutput {
            gamma: ad(1.0),
            grad_t: ad(self.0),
            y_face: ad(self.0 - args.grada.val),
            conv_vel: ad(1.0e3),
            d: ad(1.0e10),
            mixing_type: MixingType::ConvectiveMixing,
        })
    }
}

struct FixedSurfPtHook(Result<SurfPt, StarError>);

impl OtherSurfacePtHook for FixedSurfPtHook {
    fn eval(
        &self,
        _model: &StarModel,
        _skip_partials: bool,
    ) -> Result<SurfPt, StarError> {
        self.0.clone()
    }
}

struct FixedKapHook(f64);

impl OtherKapGetHook for FixedKapHook {
    fn other_kap_get(
        &self,
        args: &OtherKapGetArgs<'_>,
    ) -> Result<OtherKapGetResult, StarError> {
        Ok(OtherKapGetResult {
            kap_fracs: [1.0, 0.0, 0.0, 0.0],
            kap: self.0,
            dlnkap_dlnrho: 0.0,
            dlnkap_dlnt: 0.0,
            dlnkap_dxa: vec![0.0; args.xa.len()],
        })
    }
}

// =========================================================================
// Section 1: spyres_star::hydro::vars
// =========================================================================

#[test]
fn set_mlt_vars_zero_nz_returns_ok_early() {
    let mut m = cached_compact_8().clone();
    m.nz = 0;
    assert!(set_mlt_vars(&mut m).is_ok());
}

#[test]
fn set_mlt_vars_undersized_sticky_resizes_buffers_cleanly() {
    let mut m = cached_compact_8().clone();
    m.aux.fixed_gradr_sticky.clear();
    m.aux.mixing.mlt_mixing_type.clear();
    set_mlt_vars(&mut m).expect("set_mlt_vars resizes sticky and mlt buffers");
    assert_eq!(m.aux.fixed_gradr_sticky.len(), m.nz);
    assert_eq!(m.aux.mixing.mlt_mixing_type.len(), m.nz);
    assert!(m.gradt.iter().all(|g| g.is_finite() && *g > 0.0));
}

#[test]
fn set_mlt_vars_sticky_solver_iter_marks_radiative_faces_sticky() {
    let mut m = cached_compact_8().clone();
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.mix_wind.make_gradr_sticky_in_solver_iters = true;
    }).unwrap();
    m.aux.fixed_gradr_sticky.fill(false);
    m.aux.solver_iter = 4;
    set_mlt_vars(&mut m).expect("sticky mode in later solver iters succeeds");
    for k in 1..m.nz {
        let is_no_mix = m.aux.mixing.mlt_mixing_type[k] == MixingType::NoMixing;
        assert_eq!(m.aux.fixed_gradr_sticky[k], is_no_mix);
    }
}

#[test]
fn set_mlt_vars_bad_gradr_factor_propagates_microphysics_error() {
    let mut m = cached_compact_8().clone();
    m.aux.mixing.gradr_factor[2] = f64::NAN;
    let err = set_mlt_vars(&mut m).expect_err("NaN gradr_factor should fail");
    assert!(matches!(err, StarError::MicrophysicsError(_)));
}

#[test]
fn do1_mlt_2_out_of_bounds_face_returns_microphysics_error() {
    let mut m = cached_compact_8().clone();
    let nz = m.nz;
    let err = do1_mlt_2(&mut m, nz, None, None).expect_err("k >= nz must fail");
    assert!(matches!(err, StarError::MicrophysicsError(_)));
}

#[test]
fn do1_mlt_2_undersized_mixing_type_resizes_buffer() {
    let mut m = cached_compact_8().clone();
    m.aux.mixing.mlt_mixing_type.pop();
    do1_mlt_2(&mut m, 1, None, None)
        .expect("do1_mlt_2 resizes undersized mixing buffers");
    assert_eq!(m.aux.mixing.mlt_mixing_type.len(), m.nz);
}

#[test]
fn do1_mlt_2_missing_eos_res_returns_invalid_input() {
    let mut m = cached_compact_8().clone();
    m.eos_res.pop();
    let k_last = m.nz - 1;
    let err = do1_mlt_2(&mut m, k_last, None, None)
        .expect_err("missing eos_res slot must fail");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn do1_mlt_2_missing_ln_t_start_returns_invalid_input() {
    let mut m = cached_compact_8().clone();
    m.ln_t_start.clear();
    let err = do1_mlt_2(&mut m, 1, None, None)
        .expect_err("missing ln_t_start must fail");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn do1_mlt_2_missing_csound_start_returns_invalid_input() {
    let mut m = cached_compact_8().clone();
    m.aux.csound_start.pop();
    let k_last = m.nz - 1;
    let err = do1_mlt_2(&mut m, k_last, None, None)
        .expect_err("missing csound_start must fail");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn do1_mlt_2_above_max_logt_disables_mixing() {
    let mut m = cached_compact_8().clone();
    let k = convective_face_index(&m);
    let logt_k = m.ln_t_start[k] / LN10;
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.mix_wind.max_logt_for_mlt = logt_k - 0.1;
    }).unwrap();
    do1_mlt_2(&mut m, k, None, None).expect("above max_logt succeeds");
    assert_eq!(m.aux.mixing.mlt_mixing_type[k], MixingType::NoMixing);
    assert_eq!(m.mlt_d[k].to_bits(), 0.0_f64.to_bits());
    assert_eq!(m.gradt[k].to_bits(), m.gradr[k].to_bits());
}

#[test]
fn do1_mlt_2_no_mlt_below_shock_u_flag_suppresses_convection() {
    let mut m = cached_compact_8_u_flag().clone();
    let k = convective_face_index(&m).max(2);
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.mix_wind.no_mlt_below_shock = true;
    }).unwrap();
    m.u[0] = 0.2 * m.csound[0];
    m.u[1] = 1.5 * m.csound[0];
    do1_mlt_2(&mut m, k, None, None)
        .expect("no_mlt_below_shock suppresses interior convection");
    assert_eq!(m.aux.mixing.mlt_mixing_type[k], MixingType::NoMixing);
    assert_eq!(m.mlt_d[k].to_bits(), 0.0_f64.to_bits());
}

#[test]
fn do1_mlt_2_no_mlt_below_shock_wrong_u_len_returns_invalid_input() {
    let mut m = cached_compact_8_u_flag().clone();
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.mix_wind.no_mlt_below_shock = true;
    }).unwrap();
    m.u.pop();
    let err = do1_mlt_2(&mut m, 2, None, None)
        .expect_err("wrong u length triggers vel_sized error");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn do1_mlt_2_high_v_div_cs_suppresses_convection() {
    let mut m = cached_compact_8_v_flag().clone();
    let k = convective_face_index(&m);
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.mix_wind.max_v_div_cs_for_convection = 0.5;
    }).unwrap();
    m.v_start[k] = m.aux.csound_start[k];
    do1_mlt_2(&mut m, k, None, None).expect("high v/cs suppresses convection");
    assert_eq!(m.aux.mixing.mlt_mixing_type[k], MixingType::NoMixing);
    assert_eq!(m.mlt_d[k].to_bits(), 0.0_f64.to_bits());
}

#[test]
fn do1_mlt_2_high_q_with_v_flag_suppresses_convection() {
    let mut m = cached_compact_8_v_flag().clone();
    let k = convective_face_index(&m);
    let max_q = 0.5 * m.q[k];
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.mix_wind.max_q_for_convection_with_hydro_on = max_q;
    }).unwrap();
    do1_mlt_2(&mut m, k, None, None)
        .expect("q above limit suppresses convection");
    assert_eq!(m.aux.mixing.mlt_mixing_type[k], MixingType::NoMixing);
}

#[test]
fn do1_mlt_2_high_u_gradient_suppresses_interior_convection() {
    let mut m = cached_compact_8_u_flag().clone();
    let k = convective_face_index(&m);
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.mix_wind.max_abs_du_div_cs_for_convection = 0.1;
    }).unwrap();
    m.u_start[k] = 0.5 * m.aux.csound_start[k];
    m.u_start[k - 1] = 0.0;
    do1_mlt_2(&mut m, k, None, None)
        .expect("steep du/cs suppresses convection");
    assert_eq!(m.aux.mixing.mlt_mixing_type[k], MixingType::NoMixing);
}

#[test]
fn do1_mlt_2_surface_face_with_du_cap_suppresses_mixing() {
    let mut m = cached_compact_8_u_flag().clone();
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.mix_wind.max_abs_du_div_cs_for_convection = 10.0;
    }).unwrap();
    do1_mlt_2(&mut m, 0, None, None)
        .expect("surface k=0 with abs_du_div_cs=1e99 suppresses mixing");
    assert_eq!(m.aux.mixing.mlt_mixing_type[0], MixingType::NoMixing);
}

#[test]
fn do1_mlt_2_wrong_u_start_len_returns_invalid_input() {
    let mut m = cached_compact_8_u_flag().clone();
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.mix_wind.max_v_for_convection = 1.0e99;
    }).unwrap();
    m.u_start.clear();
    let err = do1_mlt_2(&mut m, 1, None, None)
        .expect_err("wrong u_start len must fail");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn do1_mlt_2_sticky_threshold_without_flag_or_zero_alloc_errors() {
    let mut m = cached_compact_8().clone();
    let k = convective_face_index(&m);
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg
        .mix_wind
        .min_logt_for_make_gradr_sticky_in_solver_iters = -10.0;
    }).unwrap();
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.mix_wind.make_gradr_sticky_in_solver_iters = false;
        __cfg.mix_wind.zero_when_allocate = false;
    }).unwrap();
    let err = do1_mlt_2(&mut m, k, None, None)
        .expect_err("unset sticky threshold without zero_when_allocate fails");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn do1_mlt_2_sticky_frozen_face_forces_no_mixing() {
    let mut m = cached_compact_8().clone();
    let k = convective_face_index(&m);
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.mix_wind.make_gradr_sticky_in_solver_iters = true;
    }).unwrap();
    m.aux.fixed_gradr_sticky[k] = true;
    let sticky = do1_mlt_2(&mut m, k, None, None)
        .expect("frozen sticky face returns radiative state");
    assert!(sticky);
    assert_eq!(m.aux.mixing.mlt_mixing_type[k], MixingType::NoMixing);
    assert_eq!(m.gradt[k].to_bits(), m.gradr[k].to_bits());
}

#[test]
fn do1_mlt_2_sticky_threshold_falls_back_to_ln_t_when_start_shorter() {
    let mut m = cached_compact_8().clone();
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg
        .mix_wind
        .min_logt_for_make_gradr_sticky_in_solver_iters = 1.0;
    }).unwrap();
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.mix_wind.zero_when_allocate = true;
    }).unwrap();
    m.ln_t_start.pop();
    let sticky = do1_mlt_2(&mut m, 1, None, None)
        .expect("ln_t fallback evaluates max logT when ln_t_start shorter");
    assert!(sticky);
}

#[test]
fn do1_mlt_2_velocity_time_centering_p_theta_shifts_gradt() {
    let mut m = cached_compact_8().clone();
    let k = convective_face_index(&m);
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.include_mlt_in_velocity_time_centering = true;
        __cfg.using_velocity_time_centering = true;
        __cfg.include_p_in_velocity_time_centering = true;
    }).unwrap();
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.max_logt_for_include_p_and_l_in_velocity_time_centering = 10.0;
    }).unwrap();
    m.aux.peos_face_start[k] = 2.0 * m.peos[k];

    let mut m_full = m.clone();
    m_full.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.p_theta_for_velocity_time_centering = 1.0;
    }).unwrap();
    do1_mlt_2(&mut m_full, k, None, None).expect("p_theta = 1");

    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.p_theta_for_velocity_time_centering = 0.5;
    }).unwrap();
    do1_mlt_2(&mut m, k, None, None).expect("p_theta = 0.5");

    assert!((m.gradt[k] - m_full.gradt[k]).abs() > 1.0e-12);
    assert!(m.gradt[k] >= m.aux.mixing.grada_face[k]);
    assert!(m.gradt[k] <= m.gradr[k]);
}

#[test]
fn do1_mlt_2_starspots_active_after_relax_alters_convective_gradt() {
    let mut m = cached_compact_8().clone();
    let k = convective_face_index(&m);
    m.doing_first_model_of_run = false;
    m.aux.doing_relax = false;
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.do_starspots = true;
        __cfg.xspot = 0.5;
        __cfg.fspot = 0.3;
    }).unwrap();

    let mut m_off = m.clone();
    m_off.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.do_starspots = false;
    }).unwrap();
    do1_mlt_2(&mut m_off, k, None, None).expect("no starspots");
    do1_mlt_2(&mut m, k, None, None).expect("active starspots");
    assert_ne!(m.gradt[k].to_bits(), m_off.gradt[k].to_bits());
    assert!(m.gradt[k].is_finite() && m.gradt[k] > 0.0);
}

#[test]
fn do1_mlt_2_starspots_during_relax_matches_unspotted_gradt() {
    let mut m = cached_compact_8().clone();
    let k = convective_face_index(&m);
    m.doing_first_model_of_run = false;
    m.aux.doing_relax = true;
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.do_starspots = true;
        __cfg.xspot = 0.5;
        __cfg.fspot = 0.3;
    }).unwrap();

    let mut m_off = m.clone();
    m_off.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.do_starspots = false;
    }).unwrap();
    do1_mlt_2(&mut m_off, k, None, None).expect("no starspots");
    do1_mlt_2(&mut m, k, None, None).expect("starspots during relax");
    assert_eq!(m.gradt[k].to_bits(), m_off.gradt[k].to_bits());
}

#[test]
fn star_mlt_results_max_conv_vel_cap_bounds_convective_speed() {
    let mut m = cached_compact_8().clone();
    let k = convective_face_index(&m);
    let mut inp = model_face_inputs(&m, k);
    inp.gradr = StarAdOrder1::constant(inp.grada.val + 10.0);
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.output.max_conv_vel_div_csound_maxq = 1.0;
        __cfg.max_conv_vel_div_csound = 1.0e-5;
    }).unwrap();
    let out = star_mlt_results(&mut m, k + 1, MltOption::Cox, &inp, 0.7)
        .expect("capped MLT succeeds");
    let cs_face = spyres_math::safe_sqrt(m.gamma1[k] * inp.p.val / inp.rho.val);
    let cap = cs_face * 1.0e-5;
    assert!(out.conv_vel.val <= cap * (1.0 + 1.0e-4));
}

#[test]
fn get_results_tdc_missing_mlt_vc_returns_microphysics_error() {
    let mut m = cached_compact_8().clone();
    let k = convective_face_index(&m);
    let inp = model_face_inputs(&m, k);
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.mlt_option = MltOption::Tdc;
    }).unwrap();
    m.aux.have_mlt_vc = true;
    m.aux.okay_to_set_mlt_vc = false;
    m.dt = 1.0e4;
    m.mlt_vc.clear();
    let err = get_results(&mut m, k + 1, MltOption::Tdc, &inp)
        .expect_err("unset mlt_vc in TDC mode must fail");
    assert!(matches!(err, StarError::MicrophysicsError(_)));
}

#[test]
fn get_results_tdc_missing_mlt_vc_old_returns_microphysics_error() {
    let mut m = cached_compact_8().clone();
    let k = convective_face_index(&m);
    let inp = model_face_inputs(&m, k);
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.mlt_option = MltOption::Tdc;
    }).unwrap();
    m.aux.have_mlt_vc = true;
    m.aux.okay_to_set_mlt_vc = true;
    m.dt = 1.0e4;
    m.aux.mlt_vc_old.clear();
    let err = get_results(&mut m, k + 1, MltOption::Tdc, &inp)
        .expect_err("unset mlt_vc_old with okay_to_set_mlt_vc must fail");
    assert!(matches!(err, StarError::MicrophysicsError(_)));
}

#[test]
fn get_results_tdc_solver_iter_missing_lum_start_returns_error() {
    let mut m = cached_compact_8().clone();
    let k = convective_face_index(&m);
    let inp = model_face_inputs(&m, k);
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.mlt_option = MltOption::Tdc;
    }).unwrap();
    m.aux.have_mlt_vc = true;
    m.aux.solver_iter = 1;
    m.dt = 1.0e4;
    m.lum_start.clear();
    let err = get_results(&mut m, k + 1, MltOption::Tdc, &inp)
        .expect_err("missing lum_start at solver_iter > 0 must fail");
    assert!(matches!(err, StarError::MicrophysicsError(_)));
}

#[test]
fn get_results_tdc_superad_reduction_resizes_tdc_eq_buffers() {
    let mut m = cached_compact_8_u_flag().clone();
    let k = convective_face_index(&m);
    let mut inp = model_face_inputs(&m, k);
    inp.t = StarAdOrder1::constant(1.0e5);
    inp.p = StarAdOrder1::constant(1.0e6);
    inp.rho = StarAdOrder1::constant(1.0e-7);
    inp.opacity = StarAdOrder1::constant(1.0);
    inp.scale_height = StarAdOrder1::constant(1.0e9);
    inp.gradr = StarAdOrder1::constant(inp.grada.val + 10.0);
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.mlt_option = MltOption::Tdc;
        __cfg.tdc_alpha_m = 0.25;
        __cfg.mix_wind.use_superad_reduction = true;
        __cfg.mix_wind.superad_reduction_gamma_limit = 0.1;
    }).unwrap();
    m.aux.have_mlt_vc = true;
    m.aux.solver_iter = 1;
    m.dt = 1.0e12;
    m.aux.eq_ad.clear();
    m.aux.chi_ad.clear();
    let out = get_results(&mut m, k + 1, MltOption::Tdc, &inp)
        .expect("TDC with superad_reduction should succeed");
    assert_eq!(m.aux.eq_ad.len(), m.nz);
    assert_eq!(m.aux.chi_ad.len(), m.nz);
    assert!(m.aux.mixing.superad_reduction_factor[k] > 1.0);
    assert!(out.grad_t.val <= inp.gradr.val);
}

#[test]
fn get_results_mlt_superad_reduction_lowers_gradt() {
    let mut m = cached_compact_8().clone();
    let k = convective_face_index(&m);
    let mut inp = model_face_inputs(&m, k);
    inp.t = StarAdOrder1::constant(1.0e5);
    inp.p = StarAdOrder1::constant(1.0e6);
    inp.rho = StarAdOrder1::constant(1.0e-7);
    inp.opacity = StarAdOrder1::constant(1.0);
    inp.scale_height = StarAdOrder1::constant(1.0e9);
    inp.gradr = StarAdOrder1::constant(inp.grada.val + 2.0);
    let base = get_results(&mut m, k + 1, MltOption::Cox, &inp)
        .expect("baseline MLT succeeds");

    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.mix_wind.use_superad_reduction = true;
        __cfg.mix_wind.superad_reduction_gamma_limit = 0.1;
    }).unwrap();
    let reduced = get_results(&mut m, k + 1, MltOption::Cox, &inp)
        .expect("superad reduced MLT succeeds");
    assert!(m.aux.mixing.superad_reduction_factor[k] > 1.0);
    assert!(reduced.grad_t.val < base.grad_t.val);
}

#[test]
fn get_results_thermohaline_without_h1_returns_invalid_input() {
    let mut m = cached_compact_8().clone();
    let k = 1_usize;
    let mut inp = model_face_inputs(&m, k);
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.thermohaline_option = ThermohalineOption::TraxlerGaraudStellmach11;
        __cfg.thermohaline_coeff = 1.0;
    }).unwrap();
    m.net_iso.clear();
    inp.gradr = StarAdOrder1::constant(inp.grada.val - 0.1);
    inp.gradl_composition_term = -0.05;
    inp.face = GetResultsFace::Model {
        weights: Some((0.5, 0.5)),
    };
    let err = get_results(&mut m, k + 1, MltOption::Cox, &inp)
        .expect_err("thermohaline without h1 must error");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn get_results_semiconvection_zone_computes_positive_diffusivity() {
    let mut m = cached_compact_8().clone();
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.mlt_option = MltOption::Cox;
        __cfg.use_ledoux_criterion = true;
        __cfg.mix_wind.remove_small_d_limit = 0.0;
    }).unwrap();
    let mut inp = model_face_inputs(&m, 1);
    inp.gradr = StarAdOrder1::constant(inp.grada.val + 0.02);
    inp.gradl_composition_term = 0.1;
    inp.alpha_semiconvection = 0.05;
    let out = get_results(&mut m, 2, MltOption::Cox, &inp)
        .expect("semiconvection zone should succeed");
    assert_eq!(out.mixing_type, MixingType::SemiconvectiveMixing);
    assert!(out.d.val > 0.0);
    assert!(out.grad_t.val >= inp.grada.val);
    assert!(out.grad_t.val <= inp.gradr.val);
}

#[test]
fn star_mlt_grad_t_other_mlt_without_hook_returns_invalid_input() {
    let mut m = cached_compact_8().clone();
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.use_other_mlt_results = true;
    }).unwrap();
    m.aux.other_mlt_results = None;
    let inp = model_face_inputs(&m, 1);
    let vals = [
        inp.r.val,
        inp.l.val,
        inp.t.val,
        inp.p.val,
        inp.opacity.val,
        inp.rho.val,
        inp.chi_rho.val,
        inp.chi_t.val,
        inp.cp.val,
        inp.gradr.val,
        inp.grada.val,
        inp.scale_height.val,
    ];
    let err = star_mlt_grad_t(
        &mut m,
        MltOption::Cox,
        vals,
        0,
        0.7,
        STANDARD_CGRAV,
        M_SUN,
        0.0,
        2.0,
    )
    .expect_err("use_other_mlt_results without hook must fail");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn star_mlt_grad_t_other_mlt_hook_overrides_gradient() {
    let mut m = cached_compact_8().clone();
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.use_other_mlt_results = true;
    }).unwrap();
    m.aux.other_mlt_results =
        Some(OtherMltResultsHandle::new(FixedMltResultsHook(0.31)));
    let inp = model_face_inputs(&m, 1);
    let vals = [
        inp.r.val,
        inp.l.val,
        inp.t.val,
        inp.p.val,
        inp.opacity.val,
        inp.rho.val,
        inp.chi_rho.val,
        inp.chi_t.val,
        inp.cp.val,
        inp.gradr.val,
        inp.grada.val,
        inp.scale_height.val,
    ];
    let (mix_type, out) = star_mlt_grad_t(
        &mut m,
        MltOption::Cox,
        vals,
        0,
        0.7,
        STANDARD_CGRAV,
        M_SUN,
        0.0,
        2.0,
    )
    .expect("custom other_mlt_results succeeds");
    assert_eq!(mix_type, MixingType::ConvectiveMixing);
    assert!((out[0] - 0.31).abs() < 1.0e-12);
}

#[test]
fn eval_superad_reduction_quintic_ramp_monotonically_increases() {
    let m = cached_compact_8();
    let mut mw = m.controls.mix_wind.clone();
    mw.superad_reduction_gamma_limit = 0.2;
    mw.superad_reduction_diff_grads_limit = 1.0e-2;
    mw.superad_reduction_limit = -1.0;

    let ad = StarAdOrder1::constant;
    let t_f = ad(1.0e5);
    let p_f = ad(1.0e6);
    let beta = ad(0.5);
    let ledoux_grad = ad(0.4);
    let rad_grad = ad(10.0);

    let (f_low, _) = eval_superad_reduction(
        &mw,
        t_f,
        p_f,
        beta,
        ad(0.402),
        rad_grad,
        ledoux_grad,
    );
    let (f_high, gradr_scaled) = eval_superad_reduction(
        &mw,
        t_f,
        p_f,
        beta,
        ad(0.408),
        rad_grad,
        ledoux_grad,
    );
    assert!(f_low.val > 1.0);
    assert!(f_high.val > f_low.val);
    let expected_scaled =
        ledoux_grad.val + (rad_grad.val - ledoux_grad.val) / f_high.val;
    assert!((gradr_scaled.val - expected_scaled).abs() < 1.0e-12);
}

#[test]
fn eval_superad_reduction_density_inversion_regime_amplifies_factor() {
    let m = cached_compact_8();
    let mut mw = m.controls.mix_wind.clone();
    mw.superad_reduction_gamma_limit = 10.0;
    mw.superad_reduction_diff_grads_limit = 1.0e-3;
    mw.superad_reduction_limit = -1.0;

    let ad = StarAdOrder1::constant;
    let (f_below_inv, _) = eval_superad_reduction(
        &mw,
        ad(1.0e5),
        ad(1.0e6),
        ad(0.1),
        ad(0.6),
        ad(5.0),
        ad(0.4),
    );
    let (f_above_inv, _) = eval_superad_reduction(
        &mw,
        ad(1.0e5),
        ad(1.0e6),
        ad(0.85),
        ad(0.6),
        ad(5.0),
        ad(0.4),
    );
    assert_eq!(f_below_inv.val.to_bits(), 1.0_f64.to_bits());
    assert!(f_above_inv.val > f_below_inv.val);
}

#[test]
fn eval_superad_reduction_logistic_cap_bounds_output() {
    let m = cached_compact_8();
    let mut mw = m.controls.mix_wind.clone();
    mw.superad_reduction_gamma_limit = 0.2;
    mw.superad_reduction_diff_grads_limit = 1.0e-4;
    mw.superad_reduction_limit = 2.5;

    let ad = StarAdOrder1::constant;
    let (f_capped, _) = eval_superad_reduction(
        &mw,
        ad(1.0e5),
        ad(1.0e6),
        ad(0.5),
        ad(0.5),
        ad(5.0),
        ad(0.4),
    );
    assert!(f_capped.val > 1.0);
    assert!(f_capped.val < 2.5);
}

#[test]
fn check_for_redo_mlt_wrong_mlt_type_len_returns_invalid_input() {
    let mut m = cached_compact_8().clone();
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.redo_conv_for_dr_lt_mixing_length = true;
    }).unwrap();
    m.aux.mixing.mlt_mixing_type.clear();
    let err = check_for_redo_mlt(&mut m)
        .expect_err("wrong mlt_mixing_type len fails");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn check_for_redo_mlt_thin_convective_zone_reduces_mixing_length() {
    let mut m = cached_compact_8().clone();
    let k = convective_face_index(&m).clamp(2, m.nz - 3);
    m.aux.mixing.mlt_mixing_type.fill(MixingType::NoMixing);
    m.aux.mixing.mlt_mixing_type[k] = MixingType::ConvectiveMixing;
    let r_base = m.r[k + 1];
    m.r[k] = r_base + 1.0;
    m.r[k - 1] = r_base + 2.0;
    for i in (k - 1)..=(k + 1) {
        m.scale_height[i] = 1.0e9;
        m.aux.mixing.mlt_mixing_length[i] = 1.0e9;
        m.gradr[i] = m.aux.mixing.grada_face[i] + 1.0;
    }
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.redo_conv_for_dr_lt_mixing_length = true;
    }).unwrap();
    check_for_redo_mlt(&mut m).expect("thin CZ re-evaluation succeeds");
    assert!(m.aux.mixing.mlt_mixing_length[k] < 1.0e9);
}

#[test]
fn check_for_redo_mlt_surface_convective_zone_handles_surface_exit() {
    let mut m = cached_compact_8().clone();
    m.aux.mixing.mlt_mixing_type.fill(MixingType::NoMixing);
    m.aux.mixing.mlt_mixing_type[1] = MixingType::ConvectiveMixing;
    let r_bot = m.r[2];
    m.r[1] = r_bot + 1.0;
    m.r[0] = r_bot + 2.0;
    for i in 0..=2 {
        m.scale_height[i] = 1.0e9;
        m.aux.mixing.mlt_mixing_length[i] = 1.0e9;
        m.gradr[i] = m.aux.mixing.grada_face[i] + 1.0;
    }
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.redo_conv_for_dr_lt_mixing_length = true;
    }).unwrap();
    check_for_redo_mlt(&mut m).expect("surface-reaching thin CZ succeeds");
    assert!(m.aux.mixing.mlt_mixing_length[1] < 1.0e9);
}

#[test]
fn set_vars_zero_nz_increments_counter_without_error() {
    let mut m = cached_compact_8().clone();
    m.nz = 0;
    let before = m.run_counters.num_setvars;
    set_vars(&mut m).expect("nz = 0 returns ok");
    assert_eq!(m.run_counters.num_setvars, before + 1);
}

#[test]
fn update_vars_irradiation_flux_deposits_exact_column_heating() {
    let mut m = cached_compact_8().clone();
    let flux = 1.0e8;
    let col = 1.0e3;
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.irradiation_flux = flux;
        __cfg.column_depth_for_irradiation = col;
    }).unwrap();
    update_vars(&mut m).expect("update_vars with irradiation succeeds");
    let expected_cap = 0.25 * flux / col;
    let irrad_dq = FOUR_PI * m.r[0] * m.r[0] * col / m.xmstar;
    for (h, &q_k) in m.aux.irradiation_heat[..m.nz].iter().zip(&m.q[..m.nz]) {
        assert!(*h >= 0.0);
        assert!(*h <= expected_cap * (1.0 + 1.0e-12));
        if 1.0 - q_k > irrad_dq {
            assert_eq!(h.to_bits(), 0.0_f64.to_bits());
        }
    }
    assert!(m.aux.irradiation_heat[0] > 0.0);
}

#[test]
fn update_vars_other_momentum_none_preserves_extra_grav() {
    let mut m = cached_compact_8().clone();
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.use_other_momentum = true;
    }).unwrap();
    m.aux.other_momentum = None;
    let before: Vec<u64> =
        m.aux.extra_grav.iter().map(|g| g.val.to_bits()).collect();
    update_vars(&mut m).expect("default_other_momentum leaves extra_grav");
    let after: Vec<u64> =
        m.aux.extra_grav.iter().map(|g| g.val.to_bits()).collect();
    assert_eq!(after, before);
}

#[test]
fn set_final_vars_need_setvars_with_recalc_mix_updates_counters() {
    let mut m = cached_compact_8().clone();
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.do_mix = true;
        __cfg.mix_wind.recalc_mix_info_after_evolve = true;
    }).unwrap();
    m.aux.need_to_setvars = true;
    m.aux.mixing.okay_to_set_mixing_info = false;
    let before = m.run_counters.num_setvars;
    set_final_vars(&mut m, 1.0e6).expect("set_final_vars succeeds");
    assert_eq!(m.run_counters.num_setvars, before + 1);
    assert!(!m.aux.mixing.okay_to_set_mixing_info);
}

#[test]
fn set_vars_other_adjust_mlt_gradt_fraction_nan_returns_error() {
    let mut m = cached_compact_8().clone();
    m.aux.other_adjust_mlt_gradt_fraction =
        Some(OtherAdjustMltGradtFractionHandle::new(
            AdjustGradtFractionHook(f64::NAN),
        ));
    let err = set_vars(&mut m).expect_err("NaN gradT fraction must fail");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn set_vars_other_adjust_mlt_gradt_fraction_half_interpolates_gradt() {
    let mut m = cached_compact_8().clone();
    let k = convective_face_index(&m);
    m.aux.other_adjust_mlt_gradt_fraction = Some(
        OtherAdjustMltGradtFractionHandle::new(AdjustGradtFractionHook(0.5)),
    );
    set_vars(&mut m)
        .expect("0.5 fraction blends gradT between grada and gradr");
    let expected = f64::midpoint(m.aux.mixing.grada_face[k], m.gradr[k]);
    assert!((m.gradt[k] - expected).abs() < 1.0e-12);
}

#[test]
fn set_vars_other_gradr_factor_none_fills_unit_factors() {
    let mut m = cached_compact_8().clone();
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.misc.use_other_gradr_factor = true;
    }).unwrap();
    m.aux.other_gradr_factor = None;
    m.aux.mixing.gradr_factor.fill(2.5);
    set_vars(&mut m).expect("null other_gradr_factor fills 1.0");
    assert!(m.aux.mixing.gradr_factor[..m.nz]
        .iter()
        .all(|&f| f.to_bits() == 1.0_f64.to_bits()));
}

#[test]
fn set_vars_other_gradr_factor_hook_scales_gradr_values() {
    let mut m = cached_compact_8().clone();
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.misc.use_other_gradr_factor = true;
    }).unwrap();
    m.aux.other_gradr_factor =
        Some(StarModelHookHandle::new(ScaleGradrHook(2.0)));
    set_vars(&mut m).expect("custom other_gradr_factor succeeds");
    assert!(m.aux.mixing.gradr_factor[..m.nz]
        .iter()
        .all(|&f| f.to_bits() == 2.0_f64.to_bits()));
}

#[test]
fn set_hydro_vars_j_rot_with_other_torque_returns_invalid_input() {
    let c = StarControls {
        j_rot_flag: true,
        ..StarControls::default()
    };
    let mut m = compact_zams(6, c);
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.use_other_torque = true;
    }).unwrap();
    let err = set_hydro_vars(&mut m, false, false)
        .expect_err("j_rot_flag + use_other_torque returns InvalidInput");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

// =========================================================================
// Section 2: spyres_star::hydro::brunt_surf
// =========================================================================

#[test]
fn do_brunt_b_zero_nz_returns_ok() {
    let mut m = cached_compact_8().clone();
    m.nz = 0;
    assert!(do_brunt_b(&mut m).is_ok());
}

#[test]
fn do_brunt_b_undersized_unsmoothed_resizes_to_nz() {
    let mut m = cached_compact_8().clone();
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.calculate_brunt_b = true;
    }).unwrap();
    m.aux.mixing.unsmoothed_brunt_b.clear();
    do_brunt_b(&mut m).expect("do_brunt_b resizes and succeeds");
    assert_eq!(m.aux.mixing.unsmoothed_brunt_b.len(), m.nz);
    assert!(m.brunt_b[1..m.nz].iter().all(|v| v.is_finite()));
}

#[test]
fn do_brunt_b_nonpositive_density_returns_microphysics_error() {
    let mut m = cached_compact_8().clone();
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.calculate_brunt_b = true;
    }).unwrap();
    m.rho[1] = -1.0;
    m.rho[2] = -1.0;
    let err = do_brunt_b(&mut m).expect_err("rho <= 0 must fail");
    assert!(matches!(err, StarError::MicrophysicsError(_)));
}

#[test]
fn do_brunt_b_mass_corrections_alter_buoyancy_term() {
    let mut base_model = cached_compact_8().clone();
    base_model.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.calculate_brunt_b = true;
    }).unwrap();
    do_brunt_b(&mut base_model).expect("baseline brunt_b");

    let mut corr_model = base_model.clone();
    corr_model.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.use_mass_corrections = true;
    }).unwrap();
    fill_vec(&mut corr_model.aux.mass_correction, corr_model.nz, 1.0);
    corr_model.aux.mass_correction[2] = 2.0;
    do_brunt_b(&mut corr_model).expect("mass-corrected brunt_b");
    assert!(corr_model.brunt_b[1..corr_model.nz]
        .iter()
        .all(|v| v.is_finite()));
    assert_ne!(
        corr_model.brunt_b[2].to_bits(),
        base_model.brunt_b[2].to_bits()
    );
}

#[test]
fn do_brunt_n2_zero_nz_returns_ok() {
    let mut m = cached_compact_8().clone();
    m.nz = 0;
    assert!(do_brunt_n2(&mut m).is_ok());
}

#[test]
fn do_brunt_n2_undersized_gradt_sub_grada_returns_invalid_input() {
    let mut m = cached_compact_8().clone();
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.calculate_brunt_b = true;
        __cfg.calculate_brunt_n2 = true;
    }).unwrap();
    m.aux.mixing.gradt_sub_grada.clear();
    let err =
        do_brunt_n2(&mut m).expect_err("undersized gradt_sub_grada must error");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn do_brunt_n2_mass_corrections_scale_dynamical_frequency_linearly() {
    let mut base_model = cached_compact_8().clone();
    base_model.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.calculate_brunt_b = true;
        __cfg.calculate_brunt_n2 = true;
    }).unwrap();
    do_brunt_b(&mut base_model).expect("brunt_b baseline");
    do_brunt_n2(&mut base_model).expect("brunt_n2 baseline");

    let mut scaled_model = base_model.clone();
    scaled_model.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.use_mass_corrections = true;
    }).unwrap();
    fill_vec(&mut scaled_model.aux.mass_correction, scaled_model.nz, 2.0);
    do_brunt_n2(&mut scaled_model).expect("brunt_n2 scaled");

    for k in 1..base_model.nz {
        assert!(
            (scaled_model.brunt_n2[k] - 2.0 * base_model.brunt_n2[k]).abs()
                < 1.0e-15
        );
    }
}

#[test]
fn get_atm_tau_base_eddington_equals_two_thirds() {
    let c = StarControls {
        atm_option: AtmOption::TTau,
        atm_t_tau_relation: AtmTTauRelation::Eddington,
        ..StarControls::default()
    };
    let tau = get_atm_tau_base(&c).expect("Eddington tau_base");
    assert!((tau - 2.0 / 3.0).abs() < 1.0e-14);
}

#[test]
fn get_atm_tau_base_all_ttau_relations_return_positive_tau() {
    for rel in [
        AtmTTauRelation::Eddington,
        AtmTTauRelation::SolarHopf,
        AtmTTauRelation::KrishnaSwamy,
        AtmTTauRelation::TrampedachSolar,
    ] {
        let c = StarControls {
            atm_option: AtmOption::TTau,
            atm_t_tau_relation: rel,
            ..StarControls::default()
        };
        let tau = get_atm_tau_base(&c).expect("T-tau tau_base");
        assert!(tau > 0.0 && tau.is_finite());
    }
}

#[test]
fn get_atm_tau_base_invalid_table_returns_microphysics_error() {
    let c = StarControls {
        atm_option: AtmOption::Table,
        atm_table: String::from("no_such_table"),
        ..StarControls::default()
    };
    let err = get_atm_tau_base(&c).expect_err("invalid table must fail");
    assert!(matches!(err, StarError::MicrophysicsError(_)));
}

#[test]
fn get_atm_tau_base_valid_tables_return_positive_tau() {
    let c_photo = StarControls {
        atm_option: AtmOption::Table,
        atm_table: String::from("photosphere"),
        ..StarControls::default()
    };
    let tau_photo = get_atm_tau_base(&c_photo).expect("photosphere table");
    assert!(tau_photo > 0.0);

    let c_hundred = StarControls {
        atm_option: AtmOption::Table,
        atm_table: String::from("tau_100"),
        ..StarControls::default()
    };
    let tau_100 = get_atm_tau_base(&c_hundred).expect("tau_100 table");
    assert!((tau_100 - 100.0).abs() < 1.0e-12);
}

#[test]
fn eval_surf_bc_zero_nz_returns_ok() {
    let mut m = cached_compact_8().clone();
    m.nz = 0;
    assert!(eval_surf_bc(&mut m).is_ok());
}

#[test]
fn eval_surf_bc_other_surface_pt_without_hook_returns_invalid_input() {
    let mut m = cached_compact_8().clone();
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.use_other_surface_pt = true;
    }).unwrap();
    m.aux.other_surface_pt = None;
    let err = eval_surf_bc(&mut m)
        .expect_err("use_other_surface_pt without hook must fail");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn eval_surf_bc_other_surface_pt_hook_sets_surf_pt() {
    let mut m = cached_compact_8().clone();
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.use_other_surface_pt = true;
    }).unwrap();
    let want_ln_temp = spyres_math::log(5500.0);
    let want_ln_press = spyres_math::log(1.0e5);
    m.aux.other_surface_pt =
        Some(OtherSurfacePtHandle::new(FixedSurfPtHook(Ok(SurfPt {
            ln_t: want_ln_temp,
            ln_p: want_ln_press,
            ..SurfPt::default()
        }))));
    eval_surf_bc(&mut m).expect("custom other_surface_pt succeeds");
    assert_eq!(m.surf_pt.ln_t.to_bits(), want_ln_temp.to_bits());
    assert_eq!(m.surf_pt.ln_p.to_bits(), want_ln_press.to_bits());
}

#[test]
fn eval_surf_bc_starspots_restore_surface_luminosity_after_success() {
    let mut m = cached_compact_8().clone();
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.do_starspots = true;
        __cfg.xspot = 0.6;
        __cfg.fspot = 0.25;
        __cfg.use_other_surface_pt = false;
        __cfg.atm_option = AtmOption::FixedTeff;
        __cfg.misc.atm_fixed_teff = 5500.0;
    }).unwrap();
    let l0 = m.lum[0];
    eval_surf_bc(&mut m).expect("starspots eval_surf_bc succeeds");
    assert_eq!(m.lum[0].to_bits(), l0.to_bits());
}

#[test]
fn eval_surf_bc_starspots_restore_surface_luminosity_on_error() {
    let mut m = cached_compact_8().clone();
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.do_starspots = true;
        __cfg.xspot = 0.6;
        __cfg.fspot = 0.25;
        __cfg.use_other_surface_pt = false;
        __cfg.atm_option = AtmOption::FixedPsurf;
        __cfg.output.report_ierr = true;
    }).unwrap();
    m.lum[0] = -1.0;
    let l0 = m.lum[0];
    let err = eval_surf_bc(&mut m).expect_err("L < 0 must fail");
    assert!(matches!(err, StarError::MicrophysicsError(_)));
    assert_eq!(m.lum[0].to_bits(), l0.to_bits());
}

#[test]
fn get_surf_pt_args_no_atm_needed_bad_peos_defaults_ln_p_zero() {
    let mut m = cached_compact_8().clone();
    m.ln_peos_start[0] = f64::NAN;
    let sp = get_surf_pt_args(&mut m, 5777.0, false, false, false)
        .expect("no atm needed fallback succeeds");
    assert_eq!(sp.ln_p.to_bits(), 0.0_f64.to_bits());
    assert!((sp.ln_t - spyres_math::log(m.aux.t_start[0])).abs() < 1.0e-12);
}

#[test]
fn get_surf_pt_args_fixed_teff_sets_exact_surface_temp() {
    let mut m = cached_compact_8().clone();
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.atm_option = AtmOption::FixedTeff;
        __cfg.misc.atm_fixed_teff = 5400.0;
    }).unwrap();
    let sp = get_surf_pt_args(&mut m, 5777.0, false, true, true)
        .expect("fixed Teff succeeds");
    assert!((sp.ln_t - spyres_math::log(5400.0)).abs() < 1.0e-12);
    assert_eq!(sp.dlnt_dl.to_bits(), 0.0_f64.to_bits());
    assert_eq!(sp.dlnt_dlnr.to_bits(), 0.0_f64.to_bits());
}

#[test]
fn get_surf_pt_args_fixed_tsurf_sets_exact_surface_temp() {
    let mut m = cached_compact_8().clone();
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.atm_option = AtmOption::FixedTsurf;
        __cfg.misc.atm_fixed_tsurf = 4300.0;
    }).unwrap();
    let sp = get_surf_pt_args(&mut m, 5777.0, false, true, true)
        .expect("fixed Tsurf succeeds");
    assert!((sp.ln_t - spyres_math::log(4300.0)).abs() < 1.0e-12);
}

#[test]
fn get_surf_pt_args_fixed_psurf_with_partials_sets_stefan_boltzmann_slopes() {
    let mut m = cached_compact_8().clone();
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.atm_option = AtmOption::FixedPsurf;
        __cfg.misc.atm_fixed_psurf = 2.0e5;
        __cfg.pextra_factor = 0.0;
    }).unwrap();
    let sp = get_surf_pt_args(&mut m, 5777.0, false, true, true)
        .expect("fixed Psurf with partials succeeds");
    assert!((sp.ln_p - spyres_math::log(2.0e5)).abs() < 1.0e-12);
    assert!((sp.dlnt_dlnr + 0.5).abs() < 1.0e-12);
    assert!((sp.dlnt_dl - 0.25 / m.lum[0]).abs() < 1.0e-12);
}

#[test]
fn get_surf_pt_args_fixed_psurf_skip_partials_zeroes_slopes() {
    let mut m = cached_compact_8().clone();
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.atm_option = AtmOption::FixedPsurf;
        __cfg.misc.atm_fixed_psurf = 2.0e5;
    }).unwrap();
    let sp = get_surf_pt_args(&mut m, 5777.0, true, true, true)
        .expect("fixed Psurf skip_partials succeeds");
    assert_eq!(sp.dlnt_dl.to_bits(), 0.0_f64.to_bits());
    assert_eq!(sp.dlnt_dlnr.to_bits(), 0.0_f64.to_bits());
}

#[test]
fn get_surf_pt_args_fixed_psurf_negative_lum_returns_error() {
    let mut m = cached_compact_8().clone();
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.atm_option = AtmOption::FixedPsurf;
        __cfg.output.report_ierr = true;
    }).unwrap();
    m.lum[0] = -1.0;
    let err = get_surf_pt_args(&mut m, 5777.0, false, true, true)
        .expect_err("L < 0 with FixedPsurf must error");
    assert!(matches!(err, StarError::MicrophysicsError(_)));
}

#[test]
fn get_surf_pt_args_fixed_psurf_tsurf_sets_both_targets() {
    let mut m = cached_compact_8().clone();
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.atm_option = AtmOption::FixedPsurfAndTsurf;
        __cfg.misc.atm_fixed_psurf = 1.5e5;
        __cfg.misc.atm_fixed_tsurf = 4900.0;
        __cfg.pextra_factor = 0.0;
    }).unwrap();
    let sp = get_surf_pt_args(&mut m, 5777.0, false, true, true)
        .expect("FixedPsurfAndTsurf succeeds");
    assert!((sp.ln_p - spyres_math::log(1.5e5)).abs() < 1.0e-12);
    assert!((sp.ln_t - spyres_math::log(4900.0)).abs() < 1.0e-12);
}

#[test]
fn get_surf_pt_args_pextra_factor_positive_shifts_pressure() {
    let mut m = cached_compact_8().clone();
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.atm_option = AtmOption::FixedPsurf;
        __cfg.misc.atm_fixed_psurf = 1.0e5;
        __cfg.pextra_factor = 0.0;
    }).unwrap();
    let sp_base = get_surf_pt_args(&mut m, 5777.0, false, true, true)
        .expect("baseline pressure");

    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.pextra_factor = 1.0;
    }).unwrap();
    let sp_extra = get_surf_pt_args(&mut m, 5777.0, false, true, true)
        .expect("pextra shifted pressure");
    assert!(sp_extra.ln_p > sp_base.ln_p);
}

#[test]
fn get_surf_pt_args_pextra_negative_clamps_pressure_floor() {
    let mut m = cached_compact_8().clone();
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.atm_option = AtmOption::FixedPsurf;
        __cfg.misc.atm_fixed_psurf = 1.0;
        __cfg.pextra_factor = -1.0;
    }).unwrap();
    let sp = get_surf_pt_args(&mut m, 5777.0, false, true, true)
        .expect("negative total Psurf clamps at 1e-50 floor");
    assert!((sp.ln_p + 50.0 * LN10).abs() < 1.0e-10);
    assert_eq!(sp.dlnp_dl.to_bits(), 0.0_f64.to_bits());
    assert_eq!(sp.dlnp_dlnr.to_bits(), 0.0_f64.to_bits());
}

#[test]
fn check_surf_pt_outputs_bad_ln_t_sets_retry_message() {
    let mut m = cached_compact_8().clone();
    m.retry_message.clear();
    let bad = SurfPt {
        ln_t: f64::NAN,
        ..SurfPt::default()
    };
    let err = check_surf_pt_outputs(&mut m, &bad)
        .expect_err("NaN ln_t fails check_surf_pt_outputs");
    assert!(matches!(err, StarError::MicrophysicsError(_)));
    assert_ne!(m.retry_message.len(), 0);

    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.stop_for_bad_nums = true;
    }).unwrap();
    let stop_err = check_surf_pt_outputs(&mut m, &bad)
        .expect_err("stop_for_bad_nums raises InvalidInput");
    assert!(matches!(stop_err, StarError::InvalidInput(_)));
}

#[test]
fn get_atm_pt_bad_tau_surf_returns_microphysics_error() {
    let mut m = cached_compact_8().clone();
    let err = get_atm_pt(
        &mut m,
        f64::NAN,
        L_SUN,
        R_SUN,
        M_SUN,
        STANDARD_CGRAV,
        false,
        5777.0,
    )
    .expect_err("NaN tau_surf must fail");
    assert!(matches!(err, StarError::MicrophysicsError(_)));
}

#[test]
fn get_atm_pt_fixed_option_returns_invalid_input() {
    let mut m = cached_compact_8().clone();
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.atm_option = AtmOption::FixedTeff;
    }).unwrap();
    let err = get_atm_pt(
        &mut m,
        2.0 / 3.0,
        L_SUN,
        R_SUN,
        M_SUN,
        STANDARD_CGRAV,
        false,
        5777.0,
    )
    .expect_err("FixedTeff cannot dispatch through get_atm_pt");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn get_table_nonunit_tau_factor_returns_invalid_input() {
    let mut m = cached_compact_8().clone();
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.atm_option = AtmOption::Table;
        __cfg.tau_factor = 0.5;
    }).unwrap();
    let err =
        get_table(&mut m, false, L_SUN, R_SUN, M_SUN, STANDARD_CGRAV, 5777.0)
            .expect_err("tau_factor != 1.0 rejected by get_table");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn get_table_negative_luminosity_returns_microphysics_error() {
    let mut m = cached_compact_8().clone();
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.atm_option = AtmOption::Table;
        __cfg.tau_factor = 1.0;
    }).unwrap();
    let err =
        get_table(&mut m, false, -L_SUN, R_SUN, M_SUN, STANDARD_CGRAV, 5777.0)
            .expect_err("L < 0 rejected by get_table");
    assert!(matches!(err, StarError::MicrophysicsError(_)));
}

#[test]
fn get_table_invalid_atm_table_returns_microphysics_error() {
    let mut m = cached_compact_8().clone();
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.atm_option = AtmOption::Table;
        __cfg.atm_table = String::from("bogus_table");
    }).unwrap();
    let err =
        get_table(&mut m, false, L_SUN, R_SUN, M_SUN, STANDARD_CGRAV, 5777.0)
            .expect_err("invalid table rejected");
    assert!(matches!(err, StarError::MicrophysicsError(_)));
}

#[test]
fn get_table_photosphere_skip_partials_zeroes_derivatives() {
    let mut m = cached_compact_8().clone();
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.atm_option = AtmOption::Table;
        __cfg.atm_table = String::from("photosphere");
    }).unwrap();
    let sp =
        get_table(&mut m, true, L_SUN, R_SUN, M_SUN, STANDARD_CGRAV, 5777.0)
            .expect("solar photosphere table succeeds");
    assert!(sp.ln_t.is_finite() && sp.ln_p.is_finite());
    assert_eq!(sp.dlnt_dl.to_bits(), 0.0_f64.to_bits());
    assert_eq!(sp.dlnp_dlnr.to_bits(), 0.0_f64.to_bits());
}

#[test]
fn get_table_photosphere_with_partials_populates_derivatives() {
    let mut m = cached_compact_8().clone();
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.atm_option = AtmOption::Table;
        __cfg.atm_table = String::from("photosphere");
    }).unwrap();
    let sp =
        get_table(&mut m, false, L_SUN, R_SUN, M_SUN, STANDARD_CGRAV, 5777.0)
            .expect("solar photosphere with partials succeeds");
    assert!(sp.dlnt_dl > 0.0);
    assert!(sp.dlnt_dlnr < 0.0);
}

#[test]
fn get_table_off_table_t_tau_fallback_succeeds() {
    let mut m = cached_compact_8().clone();
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.atm_option = AtmOption::Table;
        __cfg.atm_table = String::from("photosphere");
        __cfg.atm_off_table_option = String::from("T_tau");
        __cfg.atm_t_tau_relation = AtmTTauRelation::Eddington;
        __cfg.atm_t_tau_opacity = AtmTTauOpacity::Fixed;
    }).unwrap();
    m.tau_base = 2.0 / 3.0;
    let sp = get_table(
        &mut m,
        false,
        1.0e8 * L_SUN,
        0.1 * R_SUN,
        M_SUN,
        STANDARD_CGRAV,
        5.0e5,
    )
    .expect("off-table T_tau fallback should succeed");
    assert!(sp.ln_t.is_finite() && sp.ln_p.is_finite());
}

#[test]
fn get_table_off_table_empty_option_returns_invalid_input() {
    let mut m = cached_compact_8().clone();
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.atm_option = AtmOption::Table;
        __cfg.atm_table = String::from("photosphere");
        __cfg.atm_off_table_option = String::new();
    }).unwrap();
    let err = get_table(
        &mut m,
        false,
        1.0e8 * L_SUN,
        0.1 * R_SUN,
        M_SUN,
        STANDARD_CGRAV,
        5.0e5,
    )
    .expect_err("off-table with empty option fails");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn atm_kap_proc_other_kap_zero_returns_callback_error() {
    let mut m = cached_compact_8().clone();
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.use_other_kap = true;
    }).unwrap();
    m.aux.other_kap_get = Some(OtherKapGetHandle::new(FixedKapHook(0.0)));
    let chem = RspChemCache::from_model_zone0(&m).expect("chem cache");
    let eos = AtmEosCallbackResult {
        ln_rho: m.lnd[0],
        res: [0.0; NUM_EOS_BASIC_RESULTS],
        dres_dln_rho: [0.0; NUM_EOS_BASIC_RESULTS],
        dres_dln_t: [0.0; NUM_EOS_BASIC_RESULTS],
    };
    let err = atm_kap_proc(&m, &chem, m.lnd[0], m.ln_t[0], &eos, "test")
        .expect_err("kap = 0 fails atm_kap_proc");
    assert!(matches!(err, AtmError::CallbackError { .. }));
}

#[test]
fn atm_kap_proc_negative_xa_returns_callback_error() {
    let mut m = cached_compact_8().clone();
    let cat = NuclideCatalog::builtin_ref();
    let cno_slot = m
        .chem_id
        .iter()
        .position(|&cid| {
            cat.get_by_id(cid).is_some_and(|n| n.z == 8 || n.z == 6)
        })
        .expect("ZAMS network has C or O species");
    m.xa[cno_slot] = -0.1;
    let chem = RspChemCache::from_model_zone0(&m).expect("chem cache");
    let eos = AtmEosCallbackResult {
        ln_rho: m.lnd[0],
        res: [0.0; NUM_EOS_BASIC_RESULTS],
        dres_dln_rho: [0.0; NUM_EOS_BASIC_RESULTS],
        dres_dln_t: [0.0; NUM_EOS_BASIC_RESULTS],
    };
    let err = atm_kap_proc(&m, &chem, m.lnd[0], m.ln_t[0], &eos, "test")
        .expect_err("negative metal mass fraction fails atm_kap_proc");
    assert!(matches!(err, AtmError::CallbackError { .. }));
}

#[test]
fn atm_kap_proc_hu_op_mono_without_factors_returns_callback_error() {
    let mut m = cached_compact_8().clone();
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.op_mono.op_mono_method = String::from("hu");
        __cfg.op_mono.high_logt_op_mono_full_on = 5.0;
        __cfg.op_mono.high_logt_op_mono_full_off = 5.5;
    }).unwrap();
    m.aux.op_mono_factors = None;
    let chem = RspChemCache::from_model_zone0(&m).expect("chem cache");
    let eos = AtmEosCallbackResult {
        ln_rho: m.lnd[0],
        res: [0.0; NUM_EOS_BASIC_RESULTS],
        dres_dln_rho: [0.0; NUM_EOS_BASIC_RESULTS],
        dres_dln_t: [0.0; NUM_EOS_BASIC_RESULTS],
    };
    let err = atm_kap_proc(&m, &chem, m.lnd[0], m.ln_t[0], &eos, "test")
        .expect_err("op_mono without factors errors");
    assert!(matches!(err, AtmError::CallbackError { .. }));
}

#[test]
fn atm_other_kap_debug_formats_placeholder() {
    let mut m = cached_compact_8().clone();
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.use_other_kap = true;
    }).unwrap();
    m.aux.other_kap_get = Some(OtherKapGetHandle::new(FixedKapHook(1.0)));
    let wrapper = AtmOtherKap::for_model(&m).expect("hook installed");
    assert_eq!(format!("{wrapper:?}"), "AtmOtherKap(..)");
}

#[test]
fn eval_irradiated_surf_solver_iter_unset_opacity_returns_invalid_input() {
    let mut m = cached_compact_8().clone();
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.atm_option = AtmOption::IrradiatedGrey;
        __cfg.atm_irradiated_opacity = AtmIrradiatedOpacity::Fixed;
    }).unwrap();
    m.aux.solver_iter = 1;
    m.aux.opacity_start_surf = 0.0;
    let err = get_surf_pt(&mut m, 5777.0)
        .expect_err("unset opacity_start_surf at solver_iter > 0 must fail");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn eval_irradiated_surf_fixed_negative_lum_returns_error() {
    let mut m = cached_compact_8().clone();
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.atm_option = AtmOption::IrradiatedGrey;
        __cfg.atm_irradiated_opacity = AtmIrradiatedOpacity::Fixed;
        __cfg.output.report_ierr = true;
    }).unwrap();
    m.lum[0] = -1.0;
    let err = get_surf_pt(&mut m, 5777.0)
        .expect_err("negative L fails irradiated fixed surface");
    assert!(matches!(err, StarError::MicrophysicsError(_)));
}

#[test]
fn eval_grey_t_tau_surf_eddington_fixed_matches_effective_temp() {
    let mut m = cached_compact_8().clone();
    m.override_controls_with("test:cov4a2_hydro_vars_atm", "test setup", |__cfg| {
        __cfg.atm_option = AtmOption::TTau;
        __cfg.atm_t_tau_relation = AtmTTauRelation::Eddington;
        __cfg.atm_t_tau_opacity = AtmTTauOpacity::Fixed;
    }).unwrap();
    let l = L_SUN;
    let r = R_SUN;
    let teff = spyres_math::pow(l / (FOUR_PI * BOLTZ_SIGMA * r * r), 0.25);
    m.lum[0] = l;
    m.r[0] = r;
    m.teff = teff;
    let sp =
        get_atm_pt(&mut m, 2.0 / 3.0, l, r, M_SUN, STANDARD_CGRAV, false, teff)
            .expect("Eddington fixed T-tau succeeds");
    assert!((spyres_math::exp(sp.ln_t) - teff).abs() / teff < 1.0e-12);
}
