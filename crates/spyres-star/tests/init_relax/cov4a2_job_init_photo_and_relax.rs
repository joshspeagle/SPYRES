// SPDX-License-Identifier: GPL-3.0-or-later
//! Single-condition integration tests covering `spyres_star::init::job_init`
//! (photo restarts, hook preservation, pre-MS/merger dispatch, startup controls,
//! shell removal, net/info printing) and `spyres_star::init::relax_extra`
//! (relaxation targets, stepping directions, error guards, limiters).

#![forbid(unsafe_code)]

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use spyres_chem::NuclideCatalog;
use spyres_const::{MixingType, AVO, KERG, M_SUN, R_SUN, SECYER};
use spyres_neu::NeuResult;
use spyres_rates::{
    OtherRateGet, OtherScreening, RatesError, ScreenEval, ScreenInfo, TFactors,
};
use spyres_star::controls::error_layout::AtmOption;
use spyres_star::hydro::eqns::HenyeySystem;
use spyres_star::hydro::vars::set_hydro_vars;
use spyres_star::init::job_init::{
    init_model_from_restart_photo, init_model_from_zams_seed,
    init_or_update_model_from_bundle,
};
use spyres_star::init::relax_extra::{
    do_relax_dxdt_nuc_factor, do_relax_eps_nuc_factor, do_relax_l_center,
    do_relax_mass_change, do_relax_max_surf_dq, do_relax_opacity_factor,
    do_relax_opacity_max, do_relax_r_center, do_relax_to_limit,
    do_relax_to_xaccrete, do_relax_tsurf_factor, do_relax_v_center,
};
use spyres_star::init::zams::load_zams_model;
use spyres_star::inlist::parser::InlistBundle;
use spyres_star::inlist::runner::{
    DefaultStarExtras, ExtrasDirective, RspBuildOutcome, StarExtras,
};
use spyres_star::io::model_io::write_mod_string;
use spyres_star::io::photo_mesa_build::{
    mesa_star_photo_bytes, MesaPhotoContext,
};
use spyres_star::mesh::adjust::{do_adjust_mesh, MeshFunctionConfig};
use spyres_star::mesh::eps_mdot::{
    OtherAccretingStateHandle, OtherAccretingStateHook,
};
use spyres_star::micro::micro::change_model_network;
use spyres_star::micro::other_hooks::{
    OtherKapGetArgs, OtherKapGetHandle, OtherKapGetHook, OtherKapGetResult,
    OtherNeuArgs, OtherNeuHandle, OtherNeuHook, OtherRateGetHandle,
    OtherScreeningHandle, SetOpMonoFactorsArgs, SetOpMonoFactorsHandle,
    SetOpMonoFactorsHook,
};
use spyres_star::state::aux_hooks::{
    OtherAdjustMltGradtFractionHandle, OtherAdjustMltGradtFractionHook,
    OtherAfterSolverSetmatrix, OtherAfterSolverSetmatrixHandle,
    OtherAfterStructBurnMix, OtherAfterStructBurnMixHandle,
    OtherBeforeStructBurnMix, OtherBeforeStructBurnMixHandle,
    OtherCloseGapsHandle, OtherCloseGapsHook, OtherEvalFpFtHandle,
    OtherEvalFpFtHook, OtherEvalFpFtOut, OtherEvalIRotHandle,
    OtherEvalIRotHook, OtherJForAdjustJLost, OtherJForAdjustJLostHandle,
    OtherMltResultsArgs, OtherMltResultsHandle, OtherMltResultsHook,
    OtherOvershootingSchemeHandle, OtherOvershootingSchemeHook,
    OtherSolverMonitor, OtherSolverMonitorHandle, OtherSurfacePtHandle,
    OtherSurfacePtHook, StarModelHook, StarModelHookHandle,
};
use spyres_star::{
    record_start_of_step_energy_integrals, yrs_for_init_timestep,
    OtherMeshDeltaCoeffFactorHandle, OtherMeshDeltaCoeffFactorHook,
    OtherMeshFunctionColumn, OtherMeshFunctionsHandle, OtherMeshFunctionsHook,
    StarAdOrder1, StarControls, StarError, StarJobControls, StarModel, SurfPt,
};
use spyres_turb::TurbOutput;

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir()
            .join(format!("spyres_cov4a2_{tag}_{pid}_{id}"));
        if path.exists() {
            let _ = fs::remove_dir_all(&path);
        }
        fs::create_dir_all(&path).expect("create isolated test dir");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn fill_vec<T: Clone>(v: &mut Vec<T>, n: usize, val: T) {
    v.clear();
    v.resize(n, val);
}

fn base_zams_controls() -> StarControls {
    StarControls {
        initial_mass: 1.0,
        initial_z: 0.02,
        zbase: 0.02,
        ..StarControls::default()
    }
}

fn build_coarse_zams() -> StarModel {
    let mut model =
        load_zams_model(base_zams_controls(), StarJobControls::default())
            .expect("load 1 Msun ZAMS");
    model.override_kap_config_with("test:cov4a2_job_init_photo_and_relax", "test setup", |__cfg| {
        __cfg.zbase = 0.02;
    }).unwrap();
    set_hydro_vars(&mut model, false, false).expect("initial hydro vars");

    let mut cfg = MeshFunctionConfig::from_controls(&model.controls);
    cfg.p_function_weight = 1.0;
    cfg.t_function1_weight = 1.0;
    cfg.grad_function_weight = 0.0;
    cfg.xa_function_weight = 0.0;
    cfg.max_dq = 0.25;
    cfg.max_surface_cell_dq = 1.0e-2;
    cfg.max_center_cell_dq = 1.0e-2;
    let _ = do_adjust_mesh(&mut model, &cfg).expect("coarsen ZAMS mesh");
    let nz = model.nz;
    assert!(nz >= 12, "coarse mesh kept {nz} zones");
    model.override_controls_with("test:cov4a2_job_init_photo_and_relax", "test setup", |__cfg| {
        __cfg.mesh_delta_coeff = 8.0;
        __cfg.mix_wind.max_dq = 0.25;
        __cfg.mix_wind.max_surface_cell_dq = 1.0e-2;
        __cfg.mix_wind.max_center_cell_dq = 1.0e-2;
    }).unwrap();
    model.sync_mesh_and_pack().expect("sync coarse mesh");
    set_hydro_vars(&mut model, false, false).expect("coarse hydro vars");
    if model.dt_next <= 0.0 {
        model.dt_next = 1.0e2 * SECYER;
    }
    model.dt = 0.0;
    model.dt_old = model.dt_next;
    model.save_start_values().expect("save start values");
    record_start_of_step_energy_integrals(&mut model);
    model.save_old_values();
    model
}

fn coarse_zams() -> StarModel {
    static CACHE: OnceLock<StarModel> = OnceLock::new();
    CACHE.get_or_init(build_coarse_zams).clone()
}

fn coarse_approx21_zams() -> StarModel {
    static CACHE: OnceLock<StarModel> = OnceLock::new();
    CACHE
        .get_or_init(|| {
            let mut m = coarse_zams();
            change_model_network(&mut m, "approx21_plus_co56.net", None)
                .expect("switch coarse model to approx21_plus_co56.net");
            set_hydro_vars(&mut m, false, false).expect("approx21 hydro");
            m.save_start_values().expect("save start approx21");
            record_start_of_step_energy_integrals(&mut m);
            m.save_old_values();
            m
        })
        .clone()
}

fn coarse_zams_mod_str() -> &'static str {
    static CACHE: OnceLock<String> = OnceLock::new();
    CACHE
        .get_or_init(|| {
            write_mod_string(&coarse_zams()).expect("serialize coarse .mod")
        })
        .as_str()
}

fn coarse_low_mass_zams_mod_str() -> &'static str {
    static CACHE: OnceLock<String> = OnceLock::new();
    CACHE
        .get_or_init(|| {
            let controls = StarControls {
                initial_mass: 0.15,
                initial_z: 0.02,
                zbase: 0.02,
                ..StarControls::default()
            };
            let mut model =
                load_zams_model(controls, StarJobControls::default())
                    .expect("load 0.15 Msun ZAMS");
            model.override_kap_config_with("test:cov4a2_job_init_photo_and_relax", "test setup", |__cfg| {
                __cfg.zbase = 0.02;
            }).unwrap();
            set_hydro_vars(&mut model, false, false)
                .expect("0.15 Msun initial hydro vars");
            let mut cfg = MeshFunctionConfig::from_controls(&model.controls);
            cfg.p_function_weight = 1.0;
            cfg.t_function1_weight = 1.0;
            cfg.grad_function_weight = 0.0;
            cfg.xa_function_weight = 0.0;
            cfg.max_dq = 0.25;
            cfg.max_surface_cell_dq = 1.0e-2;
            cfg.max_center_cell_dq = 1.0e-2;
            let _ = do_adjust_mesh(&mut model, &cfg)
                .expect("coarsen 0.15 Msun ZAMS");
            model.sync_mesh_and_pack().expect("sync 0.15 Msun mesh");
            set_hydro_vars(&mut model, false, false)
                .expect("0.15 Msun coarse hydro vars");
            write_mod_string(&model).expect("serialize 0.15 Msun .mod")
        })
        .as_str()
}

fn coarse_zams_photo_bytes() -> &'static [u8] {
    static CACHE: OnceLock<Vec<u8>> = OnceLock::new();
    CACHE
        .get_or_init(|| {
            mesa_star_photo_bytes(
                &coarse_zams(),
                &MesaPhotoContext::default(),
                "restart_photo",
            )
            .expect("serialize coarse .photo")
        })
        .as_slice()
}

fn make_default_mesh_bundle(dir: &Path) -> InlistBundle {
    let path = dir.join("inlist");
    if !path.exists() {
        fs::write(
            &path,
            "&star_job\n/\n&controls\n  initial_mass = 1.0d0\n  \
             initial_z = 0.02d0\n/\n&kap\n  Zbase = 0.02d0\n/\n",
        )
        .expect("write minimal inlist");
    }
    InlistBundle::from_file(&path).expect("parse bundle")
}

fn make_bundle(dir: &Path) -> InlistBundle {
    let mut bundle = make_default_mesh_bundle(dir);
    bundle.controls.mesh_delta_coeff = 8.0;
    bundle.controls.mix_wind.max_dq = 0.25;
    bundle.controls.mix_wind.max_surface_cell_dq = 1.0e-2;
    bundle.controls.mix_wind.max_center_cell_dq = 1.0e-2;
    bundle
}

fn iso_slot(model: &StarModel, name: &str) -> usize {
    let cid = NuclideCatalog::builtin_ref()
        .get_nuclide_index(name)
        .expect("known nuclide");
    model
        .chem_id
        .iter()
        .position(|&id| id == cid)
        .expect("nuclide present in model net")
}

fn set_zone_composition(
    model: &mut StarModel,
    k: usize,
    entries: &[(&str, f64)],
) {
    let species = model.species;
    let start = k * species;
    model.xa[start..start + species].fill(0.0);
    for &(name, frac) in entries {
        let slot = iso_slot(model, name);
        model.xa[start + slot] = frac;
    }
}

fn enable_v_flag_on_coarse(model: &mut StarModel) {
    model.set_v_flag(true).expect("enable v_flag");
    fill_vec(&mut model.v, model.nz, 0.0);
    model.pack_xh();
    set_hydro_vars(model, false, false).expect("hydro with v_flag");
    model.save_start_values().expect("save start v_flag");
    model.save_old_values();
}

fn make_rti_coarse_seed(dir: &Path) -> StarModel {
    let mut bundle = make_bundle(dir);
    bundle.job.change_rti_flag = true;
    bundle.job.new_rti_flag = true;
    let mut extras = DefaultStarExtras;
    init_or_update_model_from_bundle(&bundle, Some(coarse_zams()), &mut extras)
        .expect("enable rti_flag on coarse seed")
}

// ===========================================================================
// Hook fixtures for carry_extras_hooks and RSP / relax termination checks
// ===========================================================================

struct NoopModelHook;
impl StarModelHook for NoopModelHook {
    fn apply(&self, _model: &mut StarModel) -> Result<(), StarError> {
        Ok(())
    }
}

struct NoopOvershoot;
impl OtherOvershootingSchemeHook for NoopOvershoot {
    fn eval_overshooting(
        &self,
        _model: &StarModel,
        _i: usize,
        _j: usize,
        _d_out: &mut [f64],
        _vc_out: &mut [f64],
    ) -> Result<Option<(usize, usize)>, StarError> {
        Ok(None)
    }
}

struct NoopGradtFrac;
impl OtherAdjustMltGradtFractionHook for NoopGradtFrac {
    fn apply(&self, _model: &mut StarModel) -> Result<(), StarError> {
        Ok(())
    }
}

struct NoopAdjustJLost;
impl OtherJForAdjustJLost for NoopAdjustJLost {
    fn eval(
        &self,
        _model: &StarModel,
        starting_j_rot_surf: f64,
    ) -> Result<f64, StarError> {
        Ok(starting_j_rot_surf)
    }
}

struct NoopScreening;
impl OtherScreening for NoopScreening {
    fn other_screening(
        &self,
        _sc: &ScreenInfo,
        _z1: f64,
        _z2: f64,
        _a1: f64,
        _a2: f64,
    ) -> Result<ScreenEval, RatesError> {
        Ok(ScreenEval::UNSCREENED)
    }
}

struct NoopRateGet;
impl OtherRateGet for NoopRateGet {
    fn other_rate_get(
        &self,
        _ir: usize,
        _name: &str,
        _temp: f64,
        _tf: &TFactors,
        _raw_rate: &mut f64,
    ) -> Result<(), RatesError> {
        Ok(())
    }
}

struct NoopKapGet;
impl OtherKapGetHook for NoopKapGet {
    fn other_kap_get(
        &self,
        args: &OtherKapGetArgs<'_>,
    ) -> Result<OtherKapGetResult, StarError> {
        args.kap_get()
    }
}

struct NoopNeu;
impl OtherNeuHook for NoopNeu {
    fn other_neu(&self, _args: &OtherNeuArgs) -> Result<NeuResult, StarError> {
        Ok(NeuResult::default())
    }
}

struct NoopOpMono;
impl SetOpMonoFactorsHook for NoopOpMono {
    fn set_op_mono_factors(
        &self,
        args: &SetOpMonoFactorsArgs<'_>,
    ) -> Result<Vec<f64>, StarError> {
        Ok(vec![1.0; args.chem_id.len()])
    }
}

struct NoopMeshFcns;
impl OtherMeshFunctionsHook for NoopMeshFcns {
    fn eval_other_mesh_functions(
        &self,
        _model: &StarModel,
    ) -> Result<Vec<OtherMeshFunctionColumn>, StarError> {
        Ok(Vec::new())
    }
}

struct NoopDeltaFactor;
impl OtherMeshDeltaCoeffFactorHook for NoopDeltaFactor {
    fn eval_mesh_delta_coeff_factor(
        &self,
        _model: &StarModel,
        _mesh_delta_coeff_factor: &mut [f64],
    ) -> Result<(), StarError> {
        Ok(())
    }
}

struct NoopBeforeSbm;
impl OtherBeforeStructBurnMix for NoopBeforeSbm {
    fn call(
        &self,
        _model: &mut StarModel,
        _dt: f64,
    ) -> Result<ExtrasDirective, StarError> {
        Ok(ExtrasDirective::KeepGoing)
    }
}

struct NoopAfterSbm;
impl OtherAfterStructBurnMix for NoopAfterSbm {
    fn call(
        &self,
        _model: &mut StarModel,
        _dt: f64,
    ) -> Result<ExtrasDirective, StarError> {
        Ok(ExtrasDirective::KeepGoing)
    }
}

struct NoopAccreting;
impl OtherAccretingStateHook for NoopAccreting {
    fn call(&self, _model: &StarModel) -> Result<(f64, f64, f64), StarError> {
        Ok((0.0, 0.0, 0.0))
    }
}

struct NoopSetmatrix;
impl OtherAfterSolverSetmatrix for NoopSetmatrix {
    fn call(
        &self,
        _model: &mut StarModel,
        _sys: &mut HenyeySystem,
    ) -> Result<(), StarError> {
        Ok(())
    }
}

struct NoopCloseGaps;
impl OtherCloseGapsHook for NoopCloseGaps {
    fn call(
        &self,
        _model: &mut StarModel,
        _mix_type: MixingType,
        _min_gap: f64,
    ) -> Result<(), StarError> {
        Ok(())
    }
}

struct NoopMltResults;
impl OtherMltResultsHook for NoopMltResults {
    fn call(
        &self,
        _model: &StarModel,
        args: &OtherMltResultsArgs,
    ) -> Result<TurbOutput<StarAdOrder1>, StarError> {
        Ok(TurbOutput {
            gamma: StarAdOrder1::constant(0.0),
            grad_t: args.grada,
            y_face: StarAdOrder1::constant(0.0),
            conv_vel: StarAdOrder1::constant(0.0),
            d: StarAdOrder1::constant(0.0),
            mixing_type: MixingType::NoMixing,
        })
    }
}

struct NoopMonitor;
impl OtherSolverMonitor for NoopMonitor {
    fn call(
        &self,
        _model: &mut StarModel,
        _iter: usize,
        _passed_tol_tests: bool,
        _correction_norm: f64,
        _max_correction: f64,
        _residual_norm: f64,
        _max_residual: f64,
    ) -> Result<(), StarError> {
        Ok(())
    }
}

struct NoopSurfacePt;
impl OtherSurfacePtHook for NoopSurfacePt {
    fn eval(
        &self,
        _model: &StarModel,
        _skip_partials: bool,
    ) -> Result<SurfPt, StarError> {
        Ok(SurfPt::default())
    }
}

struct NoopEvalIRot;
impl OtherEvalIRotHook for NoopEvalIRot {
    fn call(
        &self,
        _model: &StarModel,
        _k: usize,
        _r: f64,
        _w: f64,
    ) -> StarAdOrder1 {
        StarAdOrder1::constant(0.0)
    }
}

struct NoopEvalFpFt;
impl OtherEvalFpFtHook for NoopEvalFpFt {
    fn call(
        &self,
        _model: &StarModel,
        _k: usize,
        _xm: f64,
        _r: f64,
        _rho: f64,
        _aw: f64,
        _r_polar: f64,
        _r_equatorial: f64,
    ) -> Result<OtherEvalFpFtOut, StarError> {
        Ok(OtherEvalFpFtOut {
            fp: StarAdOrder1::constant(0.0),
            ft: StarAdOrder1::constant(0.0),
            r_polar: 0.0,
            r_equatorial: 0.0,
        })
    }
}

struct AllHooksExtras;

impl StarExtras for AllHooksExtras {
    fn other_overshooting_scheme_handle(
        &self,
    ) -> Option<OtherOvershootingSchemeHandle> {
        Some(OtherOvershootingSchemeHandle::new(NoopOvershoot))
    }

    fn other_adjust_mlt_gradt_fraction_handle(
        &self,
    ) -> Option<OtherAdjustMltGradtFractionHandle> {
        Some(OtherAdjustMltGradtFractionHandle::new(NoopGradtFrac))
    }

    fn other_cgrav_handle(&self) -> Option<StarModelHookHandle> {
        Some(StarModelHookHandle::new(NoopModelHook))
    }

    fn other_j_for_adjust_j_lost_handle(
        &self,
    ) -> Option<OtherJForAdjustJLostHandle> {
        Some(OtherJForAdjustJLostHandle::new(NoopAdjustJLost))
    }

    fn other_alpha_mlt_handle(&self) -> Option<StarModelHookHandle> {
        Some(StarModelHookHandle::new(NoopModelHook))
    }

    fn other_gradr_factor_handle(&self) -> Option<StarModelHookHandle> {
        Some(StarModelHookHandle::new(NoopModelHook))
    }

    fn other_energy_implicit_handle(&self) -> Option<StarModelHookHandle> {
        Some(StarModelHookHandle::new(NoopModelHook))
    }

    fn other_momentum_implicit_handle(&self) -> Option<StarModelHookHandle> {
        Some(StarModelHookHandle::new(NoopModelHook))
    }

    fn other_opacity_factor_handle(&self) -> Option<StarModelHookHandle> {
        Some(StarModelHookHandle::new(NoopModelHook))
    }

    fn other_screening_handle(&self) -> Option<OtherScreeningHandle> {
        Some(OtherScreeningHandle::new(NoopScreening))
    }

    fn other_rate_get_handle(&self) -> Option<OtherRateGetHandle> {
        Some(OtherRateGetHandle::new(NoopRateGet))
    }

    fn other_kap_get_handle(&self) -> Option<OtherKapGetHandle> {
        Some(OtherKapGetHandle::new(NoopKapGet))
    }

    fn set_op_mono_factors_handle(&self) -> Option<SetOpMonoFactorsHandle> {
        Some(SetOpMonoFactorsHandle::new(NoopOpMono))
    }

    fn other_mesh_functions_handle(&self) -> Option<OtherMeshFunctionsHandle> {
        Some(OtherMeshFunctionsHandle(Arc::new(NoopMeshFcns)))
    }

    fn other_mesh_delta_coeff_factor_handle(
        &self,
    ) -> Option<OtherMeshDeltaCoeffFactorHandle> {
        Some(OtherMeshDeltaCoeffFactorHandle(Arc::new(NoopDeltaFactor)))
    }

    fn other_before_struct_burn_mix_handle(
        &self,
    ) -> Option<OtherBeforeStructBurnMixHandle> {
        Some(OtherBeforeStructBurnMixHandle::new(NoopBeforeSbm))
    }

    fn other_after_struct_burn_mix_handle(
        &self,
    ) -> Option<OtherAfterStructBurnMixHandle> {
        Some(OtherAfterStructBurnMixHandle::new(NoopAfterSbm))
    }

    fn other_accreting_state_handle(
        &self,
    ) -> Option<OtherAccretingStateHandle> {
        Some(OtherAccretingStateHandle::new(NoopAccreting))
    }

    fn other_after_set_mixing_info_handle(
        &self,
    ) -> Option<StarModelHookHandle> {
        Some(StarModelHookHandle::new(NoopModelHook))
    }

    fn other_after_solver_setmatrix_handle(
        &self,
    ) -> Option<OtherAfterSolverSetmatrixHandle> {
        Some(OtherAfterSolverSetmatrixHandle::new(NoopSetmatrix))
    }

    fn other_brunt_handle(&self) -> Option<StarModelHookHandle> {
        Some(StarModelHookHandle::new(NoopModelHook))
    }

    fn other_brunt_smoothing_handle(&self) -> Option<StarModelHookHandle> {
        Some(StarModelHookHandle::new(NoopModelHook))
    }

    fn other_close_gaps_handle(&self) -> Option<OtherCloseGapsHandle> {
        Some(OtherCloseGapsHandle::new(NoopCloseGaps))
    }

    fn other_d_mix_handle(&self) -> Option<StarModelHookHandle> {
        Some(StarModelHookHandle::new(NoopModelHook))
    }

    fn other_mlt_results_handle(&self) -> Option<OtherMltResultsHandle> {
        Some(OtherMltResultsHandle::new(NoopMltResults))
    }

    fn other_momentum_handle(&self) -> Option<StarModelHookHandle> {
        Some(StarModelHookHandle::new(NoopModelHook))
    }

    fn other_neu_handle(&self) -> Option<OtherNeuHandle> {
        Some(OtherNeuHandle::new(NoopNeu))
    }

    fn other_solver_monitor_handle(&self) -> Option<OtherSolverMonitorHandle> {
        Some(OtherSolverMonitorHandle::new(NoopMonitor))
    }

    fn other_surface_pt_handle(&self) -> Option<OtherSurfacePtHandle> {
        Some(OtherSurfacePtHandle::new(NoopSurfacePt))
    }

    fn other_eval_i_rot_handle(&self) -> Option<OtherEvalIRotHandle> {
        Some(OtherEvalIRotHandle::new(NoopEvalIRot))
    }

    fn other_eval_fp_ft_handle(&self) -> Option<OtherEvalFpFtHandle> {
        Some(OtherEvalFpFtHandle::new(NoopEvalFpFt))
    }

    fn other_am_mixing_handle(&self) -> Option<StarModelHookHandle> {
        Some(StarModelHookHandle::new(NoopModelHook))
    }
}

struct RspTerminateExtras;

impl StarExtras for RspTerminateExtras {
    fn other_rsp_build_model(
        &mut self,
        _model: &mut StarModel,
        _bundle: &InlistBundle,
    ) -> Result<Option<RspBuildOutcome>, StarError> {
        Ok(Some(RspBuildOutcome::Terminate(String::from(
            "cov4a2_rsp_terminate",
        ))))
    }
}

struct FailBeforeSbmHook;

impl OtherBeforeStructBurnMix for FailBeforeSbmHook {
    fn call(
        &self,
        _model: &mut StarModel,
        _dt: f64,
    ) -> Result<ExtrasDirective, StarError> {
        Err(StarError::InvalidInput(String::from("abort_before_sbm")))
    }
}

struct FinishRelaxStepTerminateExtras;

impl StarExtras for FinishRelaxStepTerminateExtras {
    fn finish_relax_step(&mut self, _m: &mut StarModel) -> ExtrasDirective {
        ExtrasDirective::Terminate(String::from("early_limit_stop"))
    }
}

struct RedoFirstStepTlimExtras(AtomicUsize);

impl StarExtras for RedoFirstStepTlimExtras {
    fn other_timestep_limit(
        &mut self,
        _m: &mut StarModel,
        _skip_hard_limit: bool,
        _dt: f64,
    ) -> (ExtrasDirective, f64) {
        if self.0.fetch_add(1, Ordering::Relaxed) == 0 {
            (ExtrasDirective::Redo, 2.0)
        } else {
            (ExtrasDirective::KeepGoing, 0.5)
        }
    }
}

fn assert_carried_hooks_present(model: &StarModel) {
    assert!(model.aux.other_overshooting_scheme.is_some());
    assert!(model.aux.other_adjust_mlt_gradt_fraction.is_some());
    assert!(model.aux.other_cgrav.is_some());
    assert!(model.aux.other_j_for_adjust_j_lost.is_some());
    assert!(model.aux.other_alpha_mlt.is_some());
    assert!(model.aux.other_eval_i_rot.is_some());
    assert!(model.aux.other_eval_fp_ft.is_some());
    assert!(model.aux.other_am_mixing.is_some());
    assert!(model.aux.other_opacity_factor.is_some());
    assert!(model.aux.other_screening.is_some());
    assert!(model.aux.other_rate_get.is_some());
    assert!(model.aux.other_kap_get.is_some());
    assert!(model.aux.set_op_mono_factors.is_some());
    assert!(model.aux.other_mesh_functions.is_some());
    assert!(model.aux.other_mesh_delta_coeff_factor.is_some());
    assert!(model.aux.other_before_struct_burn_mix.is_some());
    assert!(model.aux.other_after_struct_burn_mix.is_some());
    assert!(model.aux.other_accreting_state.is_some());
    assert!(model.aux.other_after_set_mixing_info.is_some());
    assert!(model.aux.other_after_solver_setmatrix.is_some());
    assert!(model.aux.other_brunt.is_some());
    assert!(model.aux.other_brunt_smoothing.is_some());
    assert!(model.aux.other_close_gaps.is_some());
    assert!(model.aux.other_d_mix.is_some());
    assert!(model.aux.other_mlt_results.is_some());
    assert!(model.aux.other_momentum.is_some());
    assert!(model.aux.other_neu.is_some());
    assert!(model.aux.other_solver_monitor.is_some());
    assert!(model.aux.other_surface_pt.is_some());
}

// ===========================================================================
// 1. relax_extra.rs direct driver coverage
// ===========================================================================

#[test]
fn do_relax_to_limit_restore_false_advances_model_number() {
    let mut model = coarse_zams();
    let start = model.model_number;
    model.override_controls_with("test:cov4a2_job_init_photo_and_relax", "test setup", |__cfg| {
        __cfg.max_model_number = Some(start + 1);
    }).unwrap();
    let mut extras = DefaultStarExtras;
    do_relax_to_limit(&mut model, false, &mut extras)
        .expect("do_relax_to_limit restore_at_end=false");
    assert_eq!(model.model_number, start + 1);
}

#[test]
fn do_relax_to_limit_restore_true_restores_clock_state() {
    let mut model = coarse_zams();
    let start = model.model_number;
    let initial_dt_next = model.dt_next;
    let initial_lnd0 = model.lnd[0];
    model.override_controls_with("test:cov4a2_job_init_photo_and_relax", "test setup", |__cfg| {
        __cfg.max_model_number = Some(start + 1);
    }).unwrap();
    let mut extras = DefaultStarExtras;
    do_relax_to_limit(&mut model, true, &mut extras)
        .expect("do_relax_to_limit restore_at_end=true");
    assert_eq!(model.model_number, start);
    assert_eq!(model.dt_next.to_bits(), initial_dt_next.to_bits());
    assert!((model.lnd[0] - initial_lnd0).abs() > 0.0);
}

#[test]
fn star_evolve_to_limit_restore_true_restores_clock_state() {
    let mut model = coarse_zams();
    let start = model.model_number;
    let initial_dt_next = model.dt_next;
    let initial_lnd0 = model.lnd[0];
    model
        .override_controls_with(
            "test:cov4a2_job_init_photo_and_relax",
            "test setup",
            |cfg| {
                cfg.max_model_number = Some(start + 1);
            },
        )
        .unwrap();
    let mut extras = DefaultStarExtras;
    spyres_star::state::star_lib_ext::star_evolve_to_limit(
        &mut model,
        true,
        &mut extras,
    )
    .expect("star_evolve_to_limit restore_at_end=true");
    assert_eq!(model.model_number, start);
    assert_eq!(model.dt_next.to_bits(), initial_dt_next.to_bits());
    assert!((model.lnd[0] - initial_lnd0).abs() > 0.0);
}

#[test]
fn do_relax_to_limit_when_to_stop_rtol_hits_max_age_with_redo() {
    let mut model = coarse_zams();
    let start = model.model_number;
    model.star_age = 0.0;
    model.star_age_old = 0.0;
    model.time_sec = 0.0;
    model.time_old_sec = 0.0;
    model.dt_next = 100.0 * SECYER;
    model.override_controls_with("test:cov4a2_job_init_photo_and_relax", "test setup", |__cfg| {
        __cfg.max_age = 50.0;
        __cfg.ts_stop.when_to_stop_rtol = 1.0e-3;
        __cfg.max_model_number = Some(start + 8);
    }).unwrap();
    let mut extras = DefaultStarExtras;
    do_relax_to_limit(&mut model, false, &mut extras)
        .expect("do_relax_to_limit hits max_age via redo");
    assert!(model.model_number > start);
    assert!(model.star_age <= model.controls.max_age + 1.0);
}

#[test]
fn do_relax_to_limit_finish_relax_step_stops_at_first_step() {
    let mut model = coarse_zams();
    let start = model.model_number;
    model.override_controls_with("test:cov4a2_job_init_photo_and_relax", "test setup", |__cfg| {
        __cfg.max_model_number = Some(start + 10);
    }).unwrap();
    let mut extras = FinishRelaxStepTerminateExtras;
    let err = do_relax_to_limit(&mut model, false, &mut extras)
        .expect_err("finish_relax_step Terminate exits relax loop");
    assert!(matches!(err, StarError::ConvergenceFailure(_)));
    assert_eq!(model.model_number, start + 1);
}

#[test]
fn do_relax_to_xaccrete_zero_steps_returns_error() {
    let mut model = coarse_zams();
    let mut extras = DefaultStarExtras;
    let err = do_relax_to_xaccrete(&mut model, 0, &mut extras)
        .expect_err("zero steps must fail");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn do_relax_to_xaccrete_negative_steps_returns_error() {
    let mut model = coarse_zams();
    let mut extras = DefaultStarExtras;
    let err = do_relax_to_xaccrete(&mut model, -2, &mut extras)
        .expect_err("negative steps must fail");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn do_relax_to_xaccrete_single_step_shifts_surface_h1_toward_target() {
    let mut model = coarse_zams();
    let h1 = iso_slot(&model, "h1");
    let before = model.cell_xa(0)[h1];
    model.override_controls_with("test:cov4a2_job_init_photo_and_relax", "test setup", |__cfg| {
        __cfg.accrete_same_as_surface = false;
        __cfg.accrete_given_mass_fractions = false;
        __cfg.accretion_h1 = 0.72;
        __cfg.mix_wind.accretion_h2 = 0.0;
        __cfg.mix_wind.accretion_he3 = 0.0;
        __cfg.accretion_he4 = 0.26;
        __cfg.mix_wind.accretion_zfracs = 3;
    }).unwrap();
    let mut extras = DefaultStarExtras;
    do_relax_to_xaccrete(&mut model, 1, &mut extras)
        .expect("one-step relax_to_xaccrete");
    let after = model.cell_xa(0)[h1];
    assert!(after > before && after <= 0.72 + 1.0e-12);
}

#[test]
fn do_relax_opacity_factor_nonpositive_target_returns_error() {
    let mut model = coarse_zams();
    let mut extras = DefaultStarExtras;
    let err = do_relax_opacity_factor(&mut model, 0.0, 0.05, &mut extras)
        .expect_err("nonpositive opacity_factor must fail");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn do_relax_opacity_factor_at_target_returns_without_evolving() {
    let mut model = coarse_zams();
    let start = model.model_number;
    let mut extras = DefaultStarExtras;
    do_relax_opacity_factor(&mut model, 1.0, 0.05, &mut extras)
        .expect("at-target opacity_factor is a no-op");
    assert_eq!(model.model_number, start);
    assert_eq!(model.aux.step_hist.force_opacity_factor.to_bits(), 0);
}

#[test]
fn do_relax_opacity_factor_upward_reaches_target_in_one_step() {
    let mut model = coarse_zams();
    let mut extras = DefaultStarExtras;
    do_relax_opacity_factor(&mut model, 1.02, 0.05, &mut extras)
        .expect("upward relax_opacity_factor");
    assert!((model.controls.opacity_factor - 1.02).abs() < 1.0e-12);
    assert!((model.aux.step_hist.force_opacity_factor - 1.02).abs() < 1.0e-12);
}

#[test]
fn do_relax_opacity_factor_downward_reaches_target() {
    let mut model = coarse_zams();
    model.override_controls_with("test:cov4a2_job_init_photo_and_relax", "test setup", |__cfg| {
        __cfg.opacity_factor = 1.02;
    }).unwrap();
    let mut extras = DefaultStarExtras;
    do_relax_opacity_factor(&mut model, 1.0, 0.05, &mut extras)
        .expect("downward relax_opacity_factor");
    assert!((model.controls.opacity_factor - 1.0).abs() < 1.0e-12);
}

#[test]
fn do_relax_tsurf_factor_nonpositive_target_returns_error() {
    let mut model = coarse_zams();
    let mut extras = DefaultStarExtras;
    let err = do_relax_tsurf_factor(&mut model, -0.5, 0.1, &mut extras)
        .expect_err("nonpositive Tsurf_factor must fail");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn do_relax_tsurf_factor_at_target_returns_without_evolving() {
    let mut model = coarse_zams();
    let start = model.model_number;
    let mut extras = DefaultStarExtras;
    do_relax_tsurf_factor(&mut model, 1.0, 0.1, &mut extras)
        .expect("at-target Tsurf_factor is a no-op");
    assert_eq!(model.model_number, start);
}

#[test]
fn do_relax_tsurf_factor_upward_reaches_target() {
    let mut model = coarse_zams();
    let mut extras = DefaultStarExtras;
    do_relax_tsurf_factor(&mut model, 1.05, 0.1, &mut extras)
        .expect("upward relax_tsurf_factor");
    assert!((model.controls.misc.tsurf_factor - 1.05).abs() < 1.0e-12);
    assert!((model.aux.step_hist.force_tsurf_factor - 1.05).abs() < 1.0e-12);
}

#[test]
fn do_relax_tsurf_factor_downward_reaches_target() {
    let mut model = coarse_zams();
    model.override_controls_with("test:cov4a2_job_init_photo_and_relax", "test setup", |__cfg| {
        __cfg.misc.tsurf_factor = 1.05;
    }).unwrap();
    let mut extras = DefaultStarExtras;
    do_relax_tsurf_factor(&mut model, 1.0, 0.1, &mut extras)
        .expect("downward relax_tsurf_factor");
    assert!((model.controls.misc.tsurf_factor - 1.0).abs() < 1.0e-12);
    assert_eq!(model.aux.step_hist.force_tsurf_factor.to_bits(), 0);
}

#[test]
fn do_relax_tsurf_factor_evolve_failure_propagates_error() {
    let mut model = coarse_zams();
    model.override_controls_with("test:cov4a2_job_init_photo_and_relax", "test setup", |__cfg| {
        __cfg.use_other_before_struct_burn_mix = true;
    }).unwrap();
    model.aux.other_before_struct_burn_mix =
        Some(OtherBeforeStructBurnMixHandle::new(FailBeforeSbmHook));
    let mut extras = DefaultStarExtras;
    let err = do_relax_tsurf_factor(&mut model, 1.05, 0.1, &mut extras)
        .expect_err("failed internal evolve must propagate");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn do_relax_mass_change_equal_targets_returns_without_evolving() {
    let mut model = coarse_zams();
    let start = model.model_number;
    let mut extras = DefaultStarExtras;
    do_relax_mass_change(&mut model, 1, -1.0e-11, -1.0e-11, 1.0e4, &mut extras)
        .expect("equal mass_change is a no-op");
    assert_eq!(model.model_number, start);
}

#[test]
fn do_relax_mass_change_ramp_reaches_final_mdot() {
    let mut model = coarse_zams();
    let lnd0 = model.lnd[0];
    model.dt_next = 1.0e2 * SECYER;
    let mut extras = DefaultStarExtras;
    do_relax_mass_change(&mut model, 1, 0.0, -1.0e-10, 1.0e4, &mut extras)
        .expect("relax_mass_change ramps mdot");
    assert!((model.controls.mass_change - (-1.0e-10)).abs() < 1.0e-20);
    assert!((model.lnd[0] - lnd0).abs() > 0.0);
}

#[test]
fn do_relax_r_center_negative_target_returns_error() {
    let mut model = coarse_zams();
    let mut extras = DefaultStarExtras;
    let err = do_relax_r_center(&mut model, -1.0, 0.5, 1.0e2, &mut extras)
        .expect_err("negative r_center must fail");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn do_relax_r_center_at_target_returns_without_evolving() {
    let mut model = coarse_zams();
    let start = model.model_number;
    let mut extras = DefaultStarExtras;
    do_relax_r_center(&mut model, 0.0, 0.5, 1.0e2, &mut extras)
        .expect("at-target r_center is a no-op");
    assert_eq!(model.model_number, start);
}

#[test]
fn do_relax_r_center_from_zero_reaches_small_positive_target() {
    let mut model = coarse_zams();
    let mut extras = DefaultStarExtras;
    do_relax_r_center(&mut model, 2.0, 0.5, 1.0e2, &mut extras)
        .expect("relax r_center from 0 to 2.0 cm");
    assert!((model.r_center - 2.0).abs() < 1.0e-12);
}

#[test]
fn do_relax_r_center_positive_downward_reaches_target() {
    let mut model = coarse_zams();
    let mut extras = DefaultStarExtras;
    do_relax_r_center(&mut model, 2.0, 0.5, 1.0e2, &mut extras)
        .expect("seed r_center = 2.0 cm");
    do_relax_r_center(&mut model, 1.0, 0.5, 1.0e2, &mut extras)
        .expect("decrease r_center from 2.0 to 1.0 cm");
    assert!((model.r_center - 1.0).abs() < 1.0e-12);
}

#[test]
fn do_relax_r_center_small_initial_dt_stabilizes_then_reaches_target() {
    let mut model = coarse_zams();
    let mut extras = RedoFirstStepTlimExtras(AtomicUsize::new(0));
    do_relax_r_center(&mut model, 1.0, 0.5, 1.0e2, &mut extras)
        .expect("relax r_center stabilizes after reduced dt");
    assert!((model.r_center - 1.0).abs() < 1.0e-12);
}

#[test]
fn do_relax_v_center_negative_target_returns_error() {
    let mut model = coarse_zams();
    let mut extras = DefaultStarExtras;
    let err = do_relax_v_center(&mut model, -5.0, 10.0, 1.0e2, &mut extras)
        .expect_err("negative v_center must fail");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn do_relax_v_center_at_target_returns_without_evolving() {
    let mut model = coarse_zams();
    let start = model.model_number;
    let mut extras = DefaultStarExtras;
    do_relax_v_center(&mut model, 0.0, 10.0, 1.0e2, &mut extras)
        .expect("at-target v_center is a no-op");
    assert_eq!(model.model_number, start);
}

#[test]
fn do_relax_v_center_upward_reaches_target() {
    let mut model = coarse_zams();
    enable_v_flag_on_coarse(&mut model);
    let mut extras = DefaultStarExtras;
    do_relax_v_center(&mut model, 10.0, 20.0, 1.0e2, &mut extras)
        .expect("upward relax_v_center");
    assert!((model.v_center - 10.0).abs() < 1.0e-12);
}

#[test]
fn do_relax_v_center_downward_reaches_target() {
    let mut model = coarse_zams();
    enable_v_flag_on_coarse(&mut model);
    model.v_center = 10.0;
    let mut extras = DefaultStarExtras;
    do_relax_v_center(&mut model, 2.0, 20.0, 1.0e2, &mut extras)
        .expect("downward relax_v_center");
    assert!((model.v_center - 2.0).abs() < 1.0e-12);
}

#[test]
fn do_relax_l_center_at_target_returns_without_evolving() {
    let mut model = coarse_zams();
    let start = model.model_number;
    let mut extras = DefaultStarExtras;
    do_relax_l_center(&mut model, 0.0, 0.6, 1.0e2, &mut extras)
        .expect("at-target l_center is a no-op");
    assert_eq!(model.model_number, start);
}

#[test]
fn do_relax_l_center_upward_reaches_target() {
    let mut model = coarse_zams();
    let mut extras = DefaultStarExtras;
    do_relax_l_center(&mut model, 1.0e24, 0.6, 1.0e2, &mut extras)
        .expect("upward relax_l_center");
    assert!((model.l_center - 1.0e24).abs() < 1.0e14);
}

#[test]
fn do_relax_l_center_downward_reaches_target() {
    let mut model = coarse_zams();
    let mut extras = DefaultStarExtras;
    do_relax_l_center(&mut model, 2.0e24, 0.6, 1.0e2, &mut extras)
        .expect("seed l_center = 2e24");
    do_relax_l_center(&mut model, 1.0e24, 0.6, 1.0e2, &mut extras)
        .expect("downward relax_l_center");
    assert!((model.l_center - 1.0e24).abs() < 1.0e14);
}

#[test]
fn do_relax_dxdt_nuc_factor_multiplier_reaches_target() {
    let mut model = coarse_zams();
    let mut extras = DefaultStarExtras;
    do_relax_dxdt_nuc_factor(&mut model, 0.8, 0.5, &mut extras)
        .expect("relax_dxdt_nuc_factor");
    assert!((model.controls.dxdt_nuc_factor - 0.8).abs() < 1.0e-12);
}

#[test]
fn do_relax_eps_nuc_factor_multiplier_reaches_target() {
    let mut model = coarse_zams();
    let mut extras = DefaultStarExtras;
    do_relax_eps_nuc_factor(&mut model, 0.8, 0.5, &mut extras)
        .expect("relax_eps_nuc_factor");
    assert!((model.controls.eps_nuc_factor - 0.8).abs() < 1.0e-12);
}

#[test]
fn do_relax_opacity_max_multiplier_reaches_target() {
    let mut model = coarse_zams();
    model.override_controls_with("test:cov4a2_job_init_photo_and_relax", "test setup", |__cfg| {
        __cfg.opacity_max = 10.0;
    }).unwrap();
    let mut extras = DefaultStarExtras;
    do_relax_opacity_max(&mut model, 100.0, 20.0, &mut extras)
        .expect("relax_opacity_max");
    assert!((model.controls.opacity_max - 100.0).abs() < 1.0e-12);
}

#[test]
fn do_relax_max_surf_dq_at_target_returns_without_evolving() {
    let mut model = coarse_zams();
    let start = model.model_number;
    let cur = model.controls.mix_wind.max_surface_cell_dq;
    let mut extras = DefaultStarExtras;
    do_relax_max_surf_dq(&mut model, cur, 0.5, &mut extras)
        .expect("at-target max_surf_dq is a no-op");
    assert_eq!(model.model_number, start);
}

#[test]
fn do_relax_max_surf_dq_multiplier_reaches_target() {
    let mut model = coarse_zams();
    let mut extras = DefaultStarExtras;
    do_relax_max_surf_dq(&mut model, 1.0e-3, 0.5, &mut extras)
        .expect("relax_max_surf_dq");
    assert!(
        (model.controls.mix_wind.max_surface_cell_dq - 1.0e-3).abs() < 1.0e-12
    );
}

// ===========================================================================
// 2. job_init.rs photo restart, seed update, hooks, builders
// ===========================================================================

#[test]
fn init_model_from_restart_photo_restart_photo_restores_mass() {
    let dir = TempDirGuard::new("restart_photo");
    fs::write(dir.path().join("restart_photo"), coarse_zams_photo_bytes())
        .expect("write restart_photo");
    let bundle = make_bundle(dir.path());
    let base = coarse_zams();
    let mut extras = DefaultStarExtras;
    let loaded =
        init_model_from_restart_photo(&bundle, "restart_photo", &mut extras)
            .expect("restart from restart_photo");
    assert_eq!(loaded.nz, base.nz);
    assert!((loaded.mstar - base.mstar).abs() < 1.0e-12 * M_SUN);
}

#[test]
fn init_model_from_restart_photo_named_photo_reads_photo_directory() {
    let dir = TempDirGuard::new("named_photo");
    let photos_dir = dir.path().join("custom_photos");
    fs::create_dir_all(&photos_dir).expect("create custom_photos");
    fs::write(photos_dir.join("x010"), coarse_zams_photo_bytes())
        .expect("write named photo");
    let mut bundle = make_bundle(dir.path());
    bundle.controls.output.photo_directory = String::from("custom_photos");
    let base = coarse_zams();
    let mut extras = DefaultStarExtras;
    let loaded = init_model_from_restart_photo(&bundle, "x010", &mut extras)
        .expect("restart from named photo in photo_directory");
    assert_eq!(loaded.nz, base.nz);
    assert!((loaded.mstar - base.mstar).abs() < 1.0e-12 * M_SUN);
}

#[test]
fn init_model_from_restart_photo_missing_file_falls_back_to_initial_zams() {
    let dir = TempDirGuard::new("missing_restart");
    let bundle = make_bundle(dir.path());
    let mut extras = DefaultStarExtras;
    let loaded = init_model_from_restart_photo(
        &bundle,
        "nonexistent_photo",
        &mut extras,
    )
    .expect("missing restart photo falls back to fresh ZAMS");
    assert!((loaded.mstar / M_SUN - 1.0).abs() < 1.0e-6);
}

#[test]
fn init_or_update_load_saved_photo_reads_saved_photo_name() {
    let dir = TempDirGuard::new("saved_photo");
    fs::write(dir.path().join("snap_photo"), coarse_zams_photo_bytes())
        .expect("write snap_photo");
    let mut bundle = make_bundle(dir.path());
    bundle.job.misc.load_saved_photo = true;
    bundle.job.misc.saved_photo_name = String::from("snap_photo");
    let base = coarse_zams();
    let mut extras = DefaultStarExtras;
    let loaded = init_or_update_model_from_bundle(&bundle, None, &mut extras)
        .expect("load_saved_photo loads snap_photo");
    assert_eq!(loaded.nz, base.nz);
    assert!((loaded.mstar - base.mstar).abs() < 1.0e-12 * M_SUN);
}

#[test]
fn init_or_update_load_saved_photo_missing_file_returns_error() {
    let dir = TempDirGuard::new("missing_saved_photo");
    let mut bundle = make_bundle(dir.path());
    bundle.job.misc.load_saved_photo = true;
    bundle.job.misc.saved_photo_name = String::from("absent_photo");
    let mut extras = DefaultStarExtras;
    let err = init_or_update_model_from_bundle(&bundle, None, &mut extras)
        .expect_err("missing saved_photo_name must fail");
    assert!(matches!(err, StarError::IoError(_)));
}

#[test]
fn init_model_from_restart_photo_skips_initial_only_controls() {
    let dir = TempDirGuard::new("restart_skip_init");
    fs::write(dir.path().join("restart_photo"), coarse_zams_photo_bytes())
        .expect("write restart_photo");
    let mut bundle = make_bundle(dir.path());
    bundle.job.set_initial_tsurf_factor = true;
    bundle.job.set_to_this_tsurf_factor = 2.5;
    bundle.job.set_initial_dt = true;
    bundle.job.seconds_for_initial_dt = 123.0;
    let mut extras = DefaultStarExtras;
    let loaded =
        init_model_from_restart_photo(&bundle, "restart_photo", &mut extras)
            .expect("restart skips initial-only controls");
    assert!((loaded.controls.misc.tsurf_factor - 1.0).abs() < 1.0e-12);
    assert!((loaded.dt_next - 123.0).abs() > 1.0);
}

#[test]
fn init_model_from_restart_photo_applies_non_initial_tsurf_factor() {
    let dir = TempDirGuard::new("restart_apply");
    fs::write(dir.path().join("restart_photo"), coarse_zams_photo_bytes())
        .expect("write restart_photo");
    let mut bundle = make_bundle(dir.path());
    bundle.job.set_tsurf_factor = true;
    bundle.job.set_to_this_tsurf_factor = 1.3;
    let mut extras = DefaultStarExtras;
    let loaded =
        init_model_from_restart_photo(&bundle, "restart_photo", &mut extras)
            .expect("restart applies non-initial tsurf_factor");
    assert!((loaded.controls.misc.tsurf_factor - 1.3).abs() < 1.0e-12);
}

#[test]
fn init_model_from_zams_seed_negative_dt_next_uses_yrs_for_init_timestep() {
    let dir = TempDirGuard::new("zams_seed_neg_dt");
    let bundle = make_bundle(dir.path());
    let mut seed = coarse_zams();
    seed.dt_next = -1.0;
    let mut extras = DefaultStarExtras;
    let loaded = init_model_from_zams_seed(&bundle, seed, &mut extras)
        .expect("zams seed with negative dt_next");
    let expected = yrs_for_init_timestep(loaded.mstar / M_SUN) * SECYER;
    assert!((loaded.dt_next - expected).abs() <= 1.0e-12 * expected);
}

#[test]
fn init_or_update_carry_extras_hooks_preserves_handles_on_mod_load() {
    let dir = TempDirGuard::new("carry_hooks");
    fs::write(dir.path().join("coarse.mod"), coarse_zams_mod_str())
        .expect("write coarse.mod");
    let mut bundle = make_bundle(dir.path());
    bundle.job.load_saved_model = true;
    bundle.job.saved_model_name = String::from("coarse.mod");
    let mut extras = AllHooksExtras;
    let loaded = init_or_update_model_from_bundle(&bundle, None, &mut extras)
        .expect("load saved model with AllHooksExtras");
    assert_carried_hooks_present(&loaded);
}

#[test]
fn init_or_update_rsp_other_build_terminate_returns_error() {
    let dir = TempDirGuard::new("rsp_term");
    let mut bundle = make_bundle(dir.path());
    bundle.job.create_rsp_model = true;
    bundle.controls.rsp.use_other_rsp_build_model = true;
    let mut extras = RspTerminateExtras;
    let err = init_or_update_model_from_bundle(&bundle, None, &mut extras)
        .expect_err("RspBuildOutcome::Terminate returns error");
    assert!(err.to_string().contains("cov4a2_rsp_terminate"), "{err}");
}

#[test]
fn init_or_update_rsp_other_build_unset_calls_null_hook() {
    let dir = TempDirGuard::new("rsp_null_build");
    let mut bundle = make_bundle(dir.path());
    bundle.job.create_rsp_model = true;
    bundle.controls.rsp.use_other_rsp_build_model = true;
    let mut extras = DefaultStarExtras;
    let err = init_or_update_model_from_bundle(&bundle, None, &mut extras)
        .expect_err("unset other_rsp_build_model calls null hook");
    assert!(
        err.to_string()
            .contains("no implementation for other_rsp_build_model"),
        "{err}"
    );
}

#[test]
fn init_model_from_zams_seed_rsp_other_build_terminate_returns_error() {
    let dir = TempDirGuard::new("seed_rsp_term");
    let mut bundle = make_bundle(dir.path());
    bundle.job.create_rsp_model = true;
    bundle.controls.rsp.use_other_rsp_build_model = true;
    let mut extras = RspTerminateExtras;
    let err = init_model_from_zams_seed(&bundle, coarse_zams(), &mut extras)
        .expect_err("zams seed RSP Terminate returns error");
    assert!(err.to_string().contains("cov4a2_rsp_terminate"), "{err}");
}

#[test]
fn init_or_update_solver_test_eos_partials_populates_abar_probe() {
    let dir = TempDirGuard::new("eos_partials");
    let mut bundle = make_bundle(dir.path());
    bundle.controls.solver_test_eos_partials = true;
    bundle.controls.solver_test_partials_k = 1;
    bundle.controls.solver_test_partials_dx_0 = 1.0e-6;
    bundle.controls.solver_test_partials_call_number = 0;
    bundle.controls.solver_test_partials_iter_number = 0;
    let mut seed = coarse_zams();
    seed.aux.need_to_setvars = true;
    let mut extras = DefaultStarExtras;
    let loaded =
        init_or_update_model_from_bundle(&bundle, Some(seed), &mut extras)
            .expect("solver_test_eos_partials succeeds");
    assert!(loaded.aux.solver_test_partials_val > 0.0);
}

#[test]
fn init_or_update_saved_model_initial_mass_mismatch_preserves_mod_mass() {
    let dir = TempDirGuard::new("init_mass_warn");
    fs::write(dir.path().join("coarse.mod"), coarse_zams_mod_str())
        .expect("write coarse.mod");
    let mut bundle = make_bundle(dir.path());
    bundle.job.load_saved_model = true;
    bundle.job.saved_model_name = String::from("coarse.mod");
    bundle.controls.initial_mass = 2.0;
    let mut extras = DefaultStarExtras;
    let loaded = init_or_update_model_from_bundle(&bundle, None, &mut extras)
        .expect("saved model mass mismatch only warns");
    assert!((loaded.mstar / M_SUN - 1.0).abs() < 1.0e-6);
}

#[test]
fn init_or_update_saved_model_tsurf_factor_mismatch_adopts_saved_value() {
    let dir = TempDirGuard::new("mod_tsurf");
    let mut src = coarse_zams();
    src.override_controls_with("test:cov4a2_job_init_photo_and_relax", "test setup", |__cfg| {
        __cfg.misc.tsurf_factor = 1.35;
    }).unwrap();
    let mod_text = write_mod_string(&src).expect("write tsurf .mod");
    fs::write(dir.path().join("tsurf.mod"), mod_text).expect("save tsurf.mod");
    let mut bundle = make_bundle(dir.path());
    bundle.job.load_saved_model = true;
    bundle.job.saved_model_name = String::from("tsurf.mod");
    bundle.controls.misc.tsurf_factor = 1.0;
    let mut extras = DefaultStarExtras;
    let loaded = init_or_update_model_from_bundle(&bundle, None, &mut extras)
        .expect("load .mod with differing tsurf_factor");
    assert!((loaded.controls.misc.tsurf_factor - 1.35).abs() < 1.0e-12);
    assert!((loaded.aux.step_hist.force_tsurf_factor - 1.35).abs() < 1.0e-12);
}

#[test]
fn init_or_update_saved_model_opacity_factor_mismatch_adopts_saved_value() {
    let dir = TempDirGuard::new("mod_opacity");
    let mut src = coarse_zams();
    src.override_controls_with("test:cov4a2_job_init_photo_and_relax", "test setup", |__cfg| {
        __cfg.opacity_factor = 1.25;
    }).unwrap();
    let mod_text = write_mod_string(&src).expect("write opacity .mod");
    fs::write(dir.path().join("opac.mod"), mod_text).expect("save opac.mod");
    let mut bundle = make_bundle(dir.path());
    bundle.job.load_saved_model = true;
    bundle.job.saved_model_name = String::from("opac.mod");
    bundle.controls.opacity_factor = 1.0;
    let mut extras = DefaultStarExtras;
    let loaded = init_or_update_model_from_bundle(&bundle, None, &mut extras)
        .expect("load .mod with differing opacity_factor");
    assert!((loaded.controls.opacity_factor - 1.25).abs() < 1.0e-12);
    assert!((loaded.aux.step_hist.force_opacity_factor - 1.25).abs() < 1.0e-12);
}

#[test]
fn init_or_update_create_pre_ms_model_zero_relax_builds_pre_ms_star() {
    let dir = TempDirGuard::new("pre_ms_zero");
    let mut bundle = make_default_mesh_bundle(dir.path());
    bundle.job.create_pre_ms_model = true;
    bundle.job.pre_ms_relax_num_steps = 0;
    bundle.job.pre_ms_relax_to_start_radiative_core = false;
    bundle.job.change_net = true;
    bundle.job.new_net_name = String::from("basic.net");
    let mut extras = DefaultStarExtras;
    let model = init_or_update_model_from_bundle(&bundle, None, &mut extras)
        .expect("create_pre_ms_model with 0 relax steps");
    assert!(model.nz > 0);
    assert!((model.mstar / M_SUN - 1.0).abs() < 1.0e-6);
}

#[test]
fn init_or_update_create_pre_ms_model_one_step_relax_builds_star() {
    let dir = TempDirGuard::new("pre_ms_one");
    let mut bundle = make_default_mesh_bundle(dir.path());
    bundle.job.create_pre_ms_model = true;
    bundle.job.pre_ms_relax_num_steps = 1;
    bundle.job.pre_ms_relax_to_start_radiative_core = false;
    let mut extras = DefaultStarExtras;
    let model = init_or_update_model_from_bundle(&bundle, None, &mut extras)
        .expect("create_pre_ms_model with 1 relax step");
    assert!(model.nz > 0);
    assert!((model.mstar / M_SUN - 1.0).abs() < 1.0e-6);
}

#[test]
fn init_or_update_merger_with_load_saved_model_returns_error() {
    let dir = TempDirGuard::new("merger_conflict_load");
    let mut bundle = make_bundle(dir.path());
    bundle.job.load_saved_model = true;
    bundle.job.misc.create_merger_model = true;
    let mut extras = DefaultStarExtras;
    let err = init_or_update_model_from_bundle(&bundle, None, &mut extras)
        .expect_err("load_saved_model + create_merger_model must conflict");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn init_or_update_merger_with_create_pre_ms_returns_error() {
    let dir = TempDirGuard::new("merger_conflict_prems");
    let mut bundle = make_bundle(dir.path());
    bundle.job.misc.create_merger_model = true;
    bundle.job.create_pre_ms_model = true;
    let mut extras = DefaultStarExtras;
    let err = init_or_update_model_from_bundle(&bundle, None, &mut extras)
        .expect_err("create_merger_model + create_pre_ms_model must conflict");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn init_or_update_merger_with_create_initial_returns_error() {
    let dir = TempDirGuard::new("merger_conflict_init");
    let mut bundle = make_bundle(dir.path());
    bundle.job.misc.create_merger_model = true;
    bundle.job.create_initial_model = true;
    let mut extras = DefaultStarExtras;
    let err = init_or_update_model_from_bundle(&bundle, None, &mut extras)
        .expect_err("create_merger_model + create_initial_model must conflict");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn init_or_update_create_merger_model_merges_two_saved_models() {
    let dir = TempDirGuard::new("merger_run");
    fs::write(dir.path().join("m1.mod"), coarse_zams_mod_str())
        .expect("write m1.mod");
    fs::write(dir.path().join("m2.mod"), coarse_low_mass_zams_mod_str())
        .expect("write m2.mod");
    let mut bundle = make_bundle(dir.path());
    bundle.job.misc.create_merger_model = true;
    bundle.job.misc.saved_model_for_merger_1 = String::from("m1.mod");
    bundle.job.misc.saved_model_for_merger_2 = String::from("m2.mod");
    bundle.job.num_steps_to_relax_composition = 1;
    bundle.job.dlgm_per_step = 0.1;
    bundle.job.change_mass_years_for_dt = 1.0e2;
    let mut extras = DefaultStarExtras;
    let merged = init_or_update_model_from_bundle(&bundle, None, &mut extras)
        .expect("create_merger_model merges two coarse models");
    assert!((merged.mstar / M_SUN - 1.15).abs() < 1.0e-5);
}

#[test]
fn init_or_update_create_initial_missing_other_hook_returns_error() {
    let dir = TempDirGuard::new("missing_other_init");
    let mut bundle = make_bundle(dir.path());
    bundle.job.create_initial_model = true;
    bundle.job.use_other_build_initial_model = true;
    let mut extras = DefaultStarExtras;
    let err = init_or_update_model_from_bundle(&bundle, None, &mut extras)
        .expect_err("use_other_build_initial_model without hook must fail");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn init_or_update_zams_just_below_grid_relaxes_to_target_mass() {
    let dir = TempDirGuard::new("zams_edge_mass");
    let mut bundle = make_default_mesh_bundle(dir.path());
    bundle.controls.initial_mass = 0.1258;
    bundle.job.dlgm_per_step = 0.05;
    let mut extras = DefaultStarExtras;
    let model = init_or_update_model_from_bundle(&bundle, None, &mut extras)
        .expect("out-of-range ZAMS relaxes to 0.1258 Msun");
    assert!((model.mstar / M_SUN - 0.1258).abs() < 1.0e-5);
}

// ===========================================================================
// 3. job_init.rs do_star_job_controls_after & info / composition branches
// ===========================================================================

#[test]
fn job_change_small_net_switches_species_count() {
    let dir = TempDirGuard::new("small_net");
    let mut bundle = make_bundle(dir.path());
    bundle.job.change_small_net = true;
    bundle.job.new_small_net_name = String::from("basic.net");
    bundle.job.adjust_abundances_for_new_isos = true;
    let mut extras = DefaultStarExtras;
    let model = init_or_update_model_from_bundle(
        &bundle,
        Some(coarse_approx21_zams()),
        &mut extras,
    )
    .expect("change_small_net switches approx21 to basic.net");
    assert_eq!(model.species, 8);
}

#[test]
fn job_change_initial_small_net_skipped_on_restart() {
    let dir = TempDirGuard::new("init_small_net_restart");
    fs::write(dir.path().join("restart_photo"), coarse_zams_photo_bytes())
        .expect("write restart_photo");
    let mut bundle = make_bundle(dir.path());
    bundle.job.change_initial_small_net = true;
    bundle.job.new_small_net_name = String::from("approx21_plus_co56.net");
    let mut extras = DefaultStarExtras;
    let model =
        init_model_from_restart_photo(&bundle, "restart_photo", &mut extras)
            .expect("restart skips change_initial_small_net");
    assert_eq!(model.species, 8);
}

#[test]
fn job_set_initial_dt_seconds_sets_dt_next() {
    let dir = TempDirGuard::new("set_init_dt_sec");
    let mut bundle = make_bundle(dir.path());
    bundle.job.set_initial_dt = true;
    bundle.job.seconds_for_initial_dt = 42.0;
    let mut extras = DefaultStarExtras;
    let model = init_or_update_model_from_bundle(
        &bundle,
        Some(coarse_zams()),
        &mut extras,
    )
    .expect("set_initial_dt in seconds");
    assert!((model.dt_next - 42.0).abs() < 1.0e-12);
}

#[test]
fn job_limit_initial_dt_seconds_caps_dt_next() {
    let dir = TempDirGuard::new("limit_init_dt_sec");
    let mut bundle = make_bundle(dir.path());
    bundle.job.limit_initial_dt = true;
    bundle.job.seconds_for_initial_dt = 10.0;
    let mut extras = DefaultStarExtras;
    let model = init_or_update_model_from_bundle(
        &bundle,
        Some(coarse_zams()),
        &mut extras,
    )
    .expect("limit_initial_dt caps dt_next");
    assert!((model.dt_next - 10.0).abs() < 1.0e-12);
}

#[test]
fn job_enforce_max_timestep_caps_larger_dt_next() {
    let dir = TempDirGuard::new("cap_max_ts");
    let mut bundle = make_bundle(dir.path());
    bundle.controls.ts_stop.max_timestep = 25.0;
    let mut extras = DefaultStarExtras;
    let model = init_or_update_model_from_bundle(
        &bundle,
        Some(coarse_zams()),
        &mut extras,
    )
    .expect("max_timestep caps initial dt_next");
    assert!((model.dt_next - 25.0).abs() < 1.0e-12);
}

#[test]
fn job_steps_before_start_timing_advances_first_model_for_timing() {
    let dir = TempDirGuard::new("start_timing");
    let mut bundle = make_bundle(dir.path());
    bundle.job.steps_before_start_timing = 5;
    let seed = coarse_zams();
    let expected =
        i64::try_from(seed.model_number).expect("model_number fits i64") + 5;
    let mut extras = DefaultStarExtras;
    let model =
        init_or_update_model_from_bundle(&bundle, Some(seed), &mut extras)
            .expect("steps_before_start_timing");
    assert_eq!(model.job.first_model_for_timing, expected);
}

#[test]
fn job_v_flag_short_velocity_array_resizes_to_nz() {
    let dir = TempDirGuard::new("v_resize");
    let mut seed = coarse_zams();
    enable_v_flag_on_coarse(&mut seed);
    seed.v.clear();
    let mut bundle = make_bundle(dir.path());
    bundle.controls.v_flag = true;
    let mut extras = DefaultStarExtras;
    let model =
        init_or_update_model_from_bundle(&bundle, Some(seed), &mut extras)
            .expect("v_flag resizes cleared v vector");
    assert_eq!(model.v.len(), model.nz);
}

#[test]
fn job_u_flag_short_velocity_array_resizes_to_nz() {
    let dir = TempDirGuard::new("u_resize");
    let mut seed = coarse_zams();
    seed.set_u_flag(true).expect("enable u_flag");
    fill_vec(&mut seed.u, seed.nz, 0.0);
    seed.pack_xh();
    seed.u.clear();
    let mut bundle = make_bundle(dir.path());
    bundle.controls.u_flag = true;
    let mut extras = DefaultStarExtras;
    let model =
        init_or_update_model_from_bundle(&bundle, Some(seed), &mut extras)
            .expect("u_flag resizes cleared u vector");
    assert_eq!(model.u.len(), model.nz);
}

#[test]
fn job_rti_flag_short_alpha_rti_array_resizes_to_nz() {
    let dir = TempDirGuard::new("rti_resize");
    let mut seed = make_rti_coarse_seed(dir.path());
    seed.aux.alpha_rti.clear();
    let mut bundle = make_bundle(dir.path());
    bundle.controls.rti_flag = true;
    let mut extras = DefaultStarExtras;
    let model =
        init_or_update_model_from_bundle(&bundle, Some(seed), &mut extras)
            .expect("rti_flag resizes cleared alpha_rti vector");
    assert_eq!(model.aux.alpha_rti.len(), model.nz);
}

#[test]
fn job_set_omega_applies_uniform_angular_velocity() {
    let dir = TempDirGuard::new("set_omega");
    let mut bundle = make_bundle(dir.path());
    bundle.job.change_rotation_flag = true;
    bundle.job.new_rotation_flag = true;
    bundle.job.set_omega = true;
    bundle.job.new_omega = 1.0e-6;
    let mut extras = DefaultStarExtras;
    let model = init_or_update_model_from_bundle(
        &bundle,
        Some(coarse_zams()),
        &mut extras,
    )
    .expect("set_omega sets uniform omega");
    assert!((model.omega[0] - 1.0e-6).abs() < 1.0e-18);
}

#[test]
fn job_set_initial_omega_skipped_on_restart() {
    let dir = TempDirGuard::new("set_init_omega_restart");
    let mut rot = coarse_zams();
    let mut pre = make_bundle(dir.path());
    pre.job.change_rotation_flag = true;
    pre.job.new_rotation_flag = true;
    pre.job.set_omega = true;
    pre.job.new_omega = 1.0e-6;
    let mut extras = DefaultStarExtras;
    rot = init_or_update_model_from_bundle(&pre, Some(rot), &mut extras)
        .expect("seed rotating model");
    let bytes = mesa_star_photo_bytes(
        &rot,
        &MesaPhotoContext::default(),
        "restart_photo",
    )
    .expect("encode rotating photo");
    fs::write(dir.path().join("restart_photo"), bytes)
        .expect("write restart_photo");
    let mut bundle = make_bundle(dir.path());
    bundle.job.set_initial_omega = true;
    bundle.job.new_omega = 5.0e-5;
    let loaded =
        init_model_from_restart_photo(&bundle, "restart_photo", &mut extras)
            .expect("restart skips set_initial_omega");
    assert!((loaded.omega[0] - 1.0e-6).abs() < 1.0e-16);
}

#[test]
fn job_set_surface_rotation_v_computes_omega_from_radius() {
    let dir = TempDirGuard::new("set_v_rot");
    let mut bundle = make_bundle(dir.path());
    bundle.job.change_rotation_flag = true;
    bundle.job.new_rotation_flag = true;
    bundle.job.set_surface_rotation_v = true;
    bundle.job.new_surface_rotation_v = 2.0;
    let mut extras = DefaultStarExtras;
    let model = init_or_update_model_from_bundle(
        &bundle,
        Some(coarse_zams()),
        &mut extras,
    )
    .expect("set_surface_rotation_v computes omega");
    let expected = 2.0e5 / model.r[0];
    assert!((model.omega[0] - expected).abs() <= 1.0e-12 * expected);
}

#[test]
fn job_set_to_xa_for_accretion_replaces_composition() {
    let dir = TempDirGuard::new("set_xa_acc");
    let mut bundle = make_bundle(dir.path());
    bundle.controls.accrete_same_as_surface = false;
    bundle.controls.accrete_given_mass_fractions = false;
    bundle.controls.accretion_h1 = 0.72;
    bundle.controls.mix_wind.accretion_h2 = 0.0;
    bundle.controls.mix_wind.accretion_he3 = 0.0;
    bundle.controls.accretion_he4 = 0.26;
    bundle.controls.mix_wind.accretion_zfracs = 3;
    bundle.job.set_to_xa_for_accretion = true;
    let mut extras = DefaultStarExtras;
    let model = init_or_update_model_from_bundle(
        &bundle,
        Some(coarse_zams()),
        &mut extras,
    )
    .expect("set_to_xa_for_accretion");
    let h1 = iso_slot(&model, "h1");
    assert!((model.cell_xa(0)[h1] - 0.72).abs() < 1.0e-12);
}

#[test]
fn job_set_uniform_xa_from_file_imposes_file_abundances() {
    let dir = TempDirGuard::new("uniform_xa_file");
    fs::write(
        dir.path().join("xa.txt"),
        "h1 0.70d0\nhe4 0.28d0\nc12 0.02d0\n",
    )
    .expect("write xa.txt");
    let mut bundle = make_bundle(dir.path());
    bundle.job.set_uniform_xa_from_file = true;
    bundle.job.file_for_uniform_xa = String::from("xa.txt");
    let mut extras = DefaultStarExtras;
    let model = init_or_update_model_from_bundle(
        &bundle,
        Some(coarse_zams()),
        &mut extras,
    )
    .expect("set_uniform_xa_from_file");
    let h1 = iso_slot(&model, "h1");
    assert!((model.cell_xa(model.nz - 1)[h1] - 0.70).abs() < 1.0e-12);
}

#[test]
fn job_relax_initial_composition_shifts_center_toward_profile() {
    let dir = TempDirGuard::new("relax_comp");
    let base = coarse_zams();
    let h1 = iso_slot(&base, "h1");
    let he4 = iso_slot(&base, "he4");
    let species = base.species;
    let mut prof = format!("4 {species}\n");
    let center = (base.nz - 1) * base.species;
    let before = base.xa[center + h1];
    for xq in [0.0_f64, 0.25, 0.75, 1.0] {
        let _ = write!(prof, "{xq:.6e}");
        for s in 0..base.species {
            let mut val = base.xa[center + s];
            if s == h1 {
                val += 0.02;
            } else if s == he4 {
                val = (val - 0.02).max(0.0);
            }
            let _ = write!(prof, " {val:.12e}");
        }
        prof.push('\n');
    }
    fs::write(dir.path().join("comp.dat"), prof).expect("write comp.dat");
    let mut bundle = make_bundle(dir.path());
    bundle.job.relax_initial_composition = true;
    bundle.job.relax_composition_filename = String::from("comp.dat");
    bundle.job.num_steps_to_relax_composition = 2;
    let mut extras = DefaultStarExtras;
    let model =
        init_or_update_model_from_bundle(&bundle, Some(base), &mut extras)
            .expect("relax_initial_composition");
    let after_center = (model.nz - 1) * species;
    assert!(model.xa[after_center + h1] > before);
}

#[test]
fn job_relax_initial_to_xaccrete_shifts_surface_composition() {
    let dir = TempDirGuard::new("relax_init_xacc");
    let base = coarse_zams();
    let h1 = iso_slot(&base, "h1");
    let before = base.cell_xa(0)[h1];
    let mut bundle = make_bundle(dir.path());
    bundle.controls.accrete_same_as_surface = false;
    bundle.controls.accrete_given_mass_fractions = false;
    bundle.controls.accretion_h1 = 0.72;
    bundle.controls.mix_wind.accretion_h2 = 0.0;
    bundle.controls.mix_wind.accretion_he3 = 0.0;
    bundle.controls.accretion_he4 = 0.26;
    bundle.controls.mix_wind.accretion_zfracs = 3;
    bundle.job.relax_initial_to_xaccrete = true;
    bundle.job.num_steps_to_relax_composition = 1;
    let mut extras = DefaultStarExtras;
    let model =
        init_or_update_model_from_bundle(&bundle, Some(base), &mut extras)
            .expect("relax_initial_to_xaccrete");
    assert!(model.cell_xa(0)[h1] > before);
}

#[test]
fn job_relax_initial_angular_momentum_runs_one_step() {
    let dir = TempDirGuard::new("relax_init_j");
    fs::write(
        dir.path().join("j_prof.dat"),
        "3\n0.0d0 1.0d14\n0.5d0 1.0d14\n1.0d0 1.0d14\n",
    )
    .expect("write j_prof.dat");
    let mut bundle = make_bundle(dir.path());
    bundle.job.change_rotation_flag = true;
    bundle.job.new_rotation_flag = true;
    bundle.job.relax_initial_angular_momentum = true;
    bundle.job.relax_angular_momentum_filename = String::from("j_prof.dat");
    bundle.job.max_steps_to_relax_angular_momentum = 1;
    bundle.job.timescale_for_relax_angular_momentum = 1.0e-8;
    bundle.job.max_dt_for_relax_angular_momentum = 1.0e-7;
    bundle.job.num_timescales_for_relax_angular_momentum = 50.0;
    let mut extras = DefaultStarExtras;
    let model = init_or_update_model_from_bundle(
        &bundle,
        Some(coarse_zams()),
        &mut extras,
    )
    .expect("relax_initial_angular_momentum");
    assert!(model.controls.rotation_flag);
}

#[test]
fn job_relax_initial_entropy_runs_one_step() {
    let dir = TempDirGuard::new("relax_init_s");
    let base = coarse_zams();
    let k0 = 1_usize;
    let k1 = base.nz / 2;
    let k2 = base.nz - 2;
    let xq0: f64 = base.dq[..=k0].iter().sum();
    let xq1: f64 = base.dq[..=k1].iter().sum();
    let xq2: f64 = base.dq[..=k2].iter().sum();
    let s0 = spyres_math::exp(base.ln_s[k0]) * 1.001;
    let s1 = spyres_math::exp(base.ln_s[k1]) * 1.001;
    let s2 = spyres_math::exp(base.ln_s[k2]) * 1.001;
    let s_dat = format!(
        "3\n{xq0:.8e} {s0:.8e}\n{xq1:.8e} {s1:.8e}\n{xq2:.8e} {s2:.8e}\n"
    );
    fs::write(dir.path().join("s_prof.dat"), s_dat).expect("write s_prof.dat");
    let mut bundle = make_bundle(dir.path());
    bundle.job.relax_initial_entropy = true;
    bundle.job.relax_entropy_filename = String::from("s_prof.dat");
    bundle.job.max_steps_to_relax_entropy = 1;
    let mut extras = DefaultStarExtras;
    let model =
        init_or_update_model_from_bundle(&bundle, Some(base), &mut extras)
            .expect("relax_initial_entropy");
    assert!(model.nz > 0);
}

#[test]
fn job_mix_envelope_down_to_t_runs_without_error() {
    let dir = TempDirGuard::new("mix_env_t");
    let mut bundle = make_bundle(dir.path());
    bundle.job.mix_envelope_down_to_t = 1.0e5;
    let mut extras = DefaultStarExtras;
    let model = init_or_update_model_from_bundle(
        &bundle,
        Some(coarse_zams()),
        &mut extras,
    )
    .expect("mix_envelope_down_to_t");
    assert!(model.nz > 0);
}

#[test]
fn job_change_z_updates_surface_metallicity() {
    let dir = TempDirGuard::new("change_z");
    let mut bundle = make_bundle(dir.path());
    bundle.job.change_z = true;
    bundle.job.new_z = 0.015;
    let mut extras = DefaultStarExtras;
    let model = init_or_update_model_from_bundle(
        &bundle,
        Some(coarse_zams()),
        &mut extras,
    )
    .expect("change_z");
    let h1 = iso_slot(&model, "h1");
    let he4 = iso_slot(&model, "he4");
    let surf = model.cell_xa(0);
    let z_surf = 1.0 - surf[h1] - surf[he4];
    assert!((z_surf - 0.015).abs() < 1.0e-3);
}

#[test]
fn job_change_y_updates_surface_helium() {
    let dir = TempDirGuard::new("change_y");
    let mut bundle = make_bundle(dir.path());
    bundle.job.change_y = true;
    bundle.job.new_y = 0.30;
    let mut extras = DefaultStarExtras;
    let model = init_or_update_model_from_bundle(
        &bundle,
        Some(coarse_zams()),
        &mut extras,
    )
    .expect("change_y");
    let he4 = iso_slot(&model, "he4");
    assert!((model.cell_xa(0)[he4] - 0.30).abs() < 1.0e-3);
}

#[test]
fn job_set_irradiation_updates_flux_control() {
    let dir = TempDirGuard::new("set_irrad");
    let mut bundle = make_bundle(dir.path());
    bundle.job.set_irradiation = true;
    bundle.job.set_to_this_irrad_flux = 1.0e5;
    bundle.job.column_depth_for_irradiation = 100.0;
    let mut extras = DefaultStarExtras;
    let model = init_or_update_model_from_bundle(
        &bundle,
        Some(coarse_zams()),
        &mut extras,
    )
    .expect("set_irradiation");
    assert!((model.controls.irradiation_flux - 1.0e5).abs() < 1.0e-12);
    assert!(
        (model.controls.column_depth_for_irradiation - 100.0).abs() < 1.0e-12
    );
}

#[test]
fn job_do_special_test_runs_cleanly() {
    let dir = TempDirGuard::new("special_test");
    let mut bundle = make_bundle(dir.path());
    bundle.job.do_special_test = true;
    let mut extras = DefaultStarExtras;
    let model = init_or_update_model_from_bundle(
        &bundle,
        Some(coarse_zams()),
        &mut extras,
    )
    .expect("do_special_test");
    assert!(model.nz > 0);
}

#[test]
fn job_relax_mass_reaches_new_mass() {
    let dir = TempDirGuard::new("job_relax_mass");
    let mut bundle = make_bundle(dir.path());
    bundle.job.relax_mass = true;
    bundle.job.new_mass = 1.02;
    bundle.job.lg_max_abs_mdot = 0.0;
    let mut extras = DefaultStarExtras;
    let model = init_or_update_model_from_bundle(
        &bundle,
        Some(coarse_zams()),
        &mut extras,
    )
    .expect("job relax_mass");
    assert!((model.mstar / M_SUN - 1.02).abs() < 1.0e-4);
}

#[test]
fn job_relax_mass_to_remove_h_env_strips_outer_hydrogen_layers() {
    let dir = TempDirGuard::new("job_strip_h_env");
    let mut seed = coarse_zams();
    for k in 0..seed.nz {
        if seed.q[k] <= 0.90 {
            set_zone_composition(&mut seed, k, &[("he4", 0.98), ("o16", 0.02)]);
        }
    }
    set_hydro_vars(&mut seed, false, false).expect("hydro he core seed");
    let mut bundle = make_bundle(dir.path());
    bundle.job.relax_mass_to_remove_h_env = true;
    bundle.job.lg_max_abs_mdot = 0.0;
    let mut extras = DefaultStarExtras;
    let model =
        init_or_update_model_from_bundle(&bundle, Some(seed), &mut extras)
            .expect("relax_mass_to_remove_h_env");
    assert!(model.mstar / M_SUN < 0.95);
}

#[test]
fn job_relax_mass_scale_reaches_new_mass() {
    let dir = TempDirGuard::new("job_mass_scale");
    let mut bundle = make_bundle(dir.path());
    bundle.job.relax_mass_scale = true;
    bundle.job.new_mass = 1.02;
    bundle.job.dlgm_per_step = 0.1;
    let mut extras = DefaultStarExtras;
    let model = init_or_update_model_from_bundle(
        &bundle,
        Some(coarse_zams()),
        &mut extras,
    )
    .expect("job relax_mass_scale");
    assert!((model.mstar / M_SUN - 1.02).abs() < 1.0e-4);
}

#[test]
fn job_relax_m_center_increases_core_mass() {
    let dir = TempDirGuard::new("job_m_center");
    let mut bundle = make_bundle(dir.path());
    bundle.job.relax_m_center = true;
    bundle.job.new_mass = 1.0001;
    bundle.job.dlgm_per_step = 0.5;
    bundle.job.relax_m_center_dt = 1.0e2;
    let mut extras = DefaultStarExtras;
    let model = init_or_update_model_from_bundle(
        &bundle,
        Some(coarse_zams()),
        &mut extras,
    )
    .expect("job relax_M_center");
    assert!(model.m_center > 0.0);
}

#[test]
fn job_relax_r_center_reaches_target_radius() {
    let dir = TempDirGuard::new("job_r_center");
    let mut bundle = make_bundle(dir.path());
    bundle.job.relax_r_center = true;
    bundle.job.new_r_center = 1.0;
    bundle.job.dlgr_per_step = 0.5;
    bundle.job.relax_r_center_dt = 1.0e2;
    let mut extras = DefaultStarExtras;
    let model = init_or_update_model_from_bundle(
        &bundle,
        Some(coarse_zams()),
        &mut extras,
    )
    .expect("job relax_r_center");
    assert!((model.r_center - 1.0).abs() < 1.0e-12);
}

#[test]
fn job_relax_v_center_reaches_target_velocity() {
    let dir = TempDirGuard::new("job_v_center");
    let mut seed = coarse_zams();
    enable_v_flag_on_coarse(&mut seed);
    let mut bundle = make_bundle(dir.path());
    bundle.controls.v_flag = true;
    bundle.job.relax_v_center = true;
    bundle.job.new_v_center = 10.0;
    bundle.job.dv_per_step = 20.0;
    bundle.job.relax_v_center_dt = 1.0e2;
    let mut extras = DefaultStarExtras;
    let model =
        init_or_update_model_from_bundle(&bundle, Some(seed), &mut extras)
            .expect("job relax_v_center");
    assert!((model.v_center - 10.0).abs() < 1.0e-12);
}

#[test]
fn job_relax_l_center_reaches_target_luminosity() {
    let dir = TempDirGuard::new("job_l_center");
    let mut bundle = make_bundle(dir.path());
    bundle.job.relax_l_center = true;
    bundle.job.new_l_center = 1.0e24;
    bundle.job.dlgl_per_step = 0.6;
    bundle.job.relax_l_center_dt = 1.0e2;
    let mut extras = DefaultStarExtras;
    let model = init_or_update_model_from_bundle(
        &bundle,
        Some(coarse_zams()),
        &mut extras,
    )
    .expect("job relax_l_center");
    assert!((model.l_center - 1.0e24).abs() < 1.0e14);
}

#[test]
fn job_relax_tsurf_factor_updates_tsurf_control() {
    let dir = TempDirGuard::new("job_tsurf");
    let mut bundle = make_bundle(dir.path());
    bundle.job.relax_tsurf_factor = true;
    bundle.job.relax_to_this_tsurf_factor = 1.05;
    bundle.job.dlogtsurf_factor = 0.1;
    let mut extras = DefaultStarExtras;
    let model = init_or_update_model_from_bundle(
        &bundle,
        Some(coarse_zams()),
        &mut extras,
    )
    .expect("job relax_tsurf_factor");
    assert!((model.controls.misc.tsurf_factor - 1.05).abs() < 1.0e-12);
}

#[test]
fn job_relax_irradiation_updates_irradiation_flux() {
    let dir = TempDirGuard::new("job_relax_irrad");
    let mut bundle = make_bundle(dir.path());
    bundle.job.relax_irradiation = true;
    bundle.job.new_irradiation_flux = 1.0e5;
    bundle.job.column_depth_for_irradiation = 100.0;
    bundle.job.relax_irradiation_min_steps = 1;
    bundle.job.relax_irradiation_max_yrs_dt = 1.0e4;
    let mut extras = DefaultStarExtras;
    let model = init_or_update_model_from_bundle(
        &bundle,
        Some(coarse_zams()),
        &mut extras,
    )
    .expect("job relax_irradiation");
    assert!((model.controls.irradiation_flux - 1.0e5).abs() < 1.0e-6);
}

#[test]
fn job_relax_mass_change_ramps_to_final_mdot() {
    let dir = TempDirGuard::new("job_relax_mdot");
    let mut bundle = make_bundle(dir.path());
    bundle.job.relax_mass_change = true;
    bundle.job.relax_mass_change_min_steps = 1;
    bundle.job.relax_mass_change_max_yrs_dt = 1.0e4;
    bundle.job.relax_mass_change_init_mdot = 0.0;
    bundle.job.relax_mass_change_final_mdot = -1.0e-10;
    let mut extras = DefaultStarExtras;
    let model = init_or_update_model_from_bundle(
        &bundle,
        Some(coarse_zams()),
        &mut extras,
    )
    .expect("job relax_mass_change");
    assert!((model.controls.mass_change - (-1.0e-10)).abs() < 1.0e-20);
}

#[test]
fn job_relax_mass_change_overflowing_min_steps_returns_error() {
    let dir = TempDirGuard::new("job_mdot_overflow");
    let mut bundle = make_bundle(dir.path());
    bundle.job.relax_mass_change = true;
    bundle.job.relax_mass_change_min_steps = i64::MAX;
    bundle.job.relax_mass_change_init_mdot = 0.0;
    bundle.job.relax_mass_change_final_mdot = -1.0e-10;
    let mut extras = DefaultStarExtras;
    let err = init_or_update_model_from_bundle(
        &bundle,
        Some(coarse_zams()),
        &mut extras,
    )
    .expect_err("out-of-i32 min_steps must fail");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn job_relax_omega_spins_up_model_in_one_step() {
    let dir = TempDirGuard::new("job_relax_omega");
    let mut bundle = make_bundle(dir.path());
    bundle.job.change_rotation_flag = true;
    bundle.job.new_rotation_flag = true;
    bundle.job.relax_omega = true;
    bundle.job.new_omega = 1.0e-6;
    bundle.job.num_steps_to_relax_rotation = 1;
    let mut extras = DefaultStarExtras;
    let model = init_or_update_model_from_bundle(
        &bundle,
        Some(coarse_zams()),
        &mut extras,
    )
    .expect("job relax_omega");
    assert!(model.omega[0] > 0.0);
}

#[test]
fn job_relax_omega_div_omega_crit_spins_up_model() {
    let dir = TempDirGuard::new("job_relax_wwc");
    let mut bundle = make_bundle(dir.path());
    bundle.job.change_rotation_flag = true;
    bundle.job.new_rotation_flag = true;
    bundle.job.relax_omega_div_omega_crit = true;
    bundle.job.new_omega_div_omega_crit = 0.01;
    bundle.job.num_steps_to_relax_rotation = 1;
    let mut extras = DefaultStarExtras;
    let model = init_or_update_model_from_bundle(
        &bundle,
        Some(coarse_zams()),
        &mut extras,
    )
    .expect("job relax_omega_div_omega_crit");
    assert!(model.omega[0] > 0.0);
}

#[test]
fn job_relax_surface_rotation_v_spins_up_model() {
    let dir = TempDirGuard::new("job_relax_vrot");
    let mut bundle = make_bundle(dir.path());
    bundle.job.change_rotation_flag = true;
    bundle.job.new_rotation_flag = true;
    bundle.job.relax_surface_rotation_v = true;
    bundle.job.new_surface_rotation_v = 2.0;
    bundle.job.num_steps_to_relax_rotation = 1;
    let mut extras = DefaultStarExtras;
    let model = init_or_update_model_from_bundle(
        &bundle,
        Some(coarse_zams()),
        &mut extras,
    )
    .expect("job relax_surface_rotation_v");
    assert!(model.omega[0] > 0.0);
}

#[test]
fn job_set_max_dt_to_frac_lifetime_caps_large_max_timestep() {
    let dir = TempDirGuard::new("max_dt_lifetime");
    let mut bundle = make_bundle(dir.path());
    bundle.controls.ts_stop.max_timestep = 1.0e20;
    bundle.job.set_max_dt_to_frac_lifetime = true;
    bundle.job.max_frac_of_lifetime_per_step = 0.01;
    let mut extras = DefaultStarExtras;
    let model = init_or_update_model_from_bundle(
        &bundle,
        Some(coarse_zams()),
        &mut extras,
    )
    .expect("set_max_dt_to_frac_lifetime");
    assert!(model.controls.ts_stop.max_timestep < 1.0e20);
}

#[test]
fn job_zero_alpha_rti_clears_rti_arrays() {
    let dir = TempDirGuard::new("zero_rti");
    let mut seed = make_rti_coarse_seed(dir.path());
    let nz = seed.nz;
    fill_vec(&mut seed.aux.alpha_rti, nz, 1.5);
    fill_vec(&mut seed.aux.alpha_rti_old, nz, 1.5);
    fill_vec(&mut seed.aux.alpha_rti_start, nz, 1.5);
    let mut bundle = make_bundle(dir.path());
    bundle.controls.rti_flag = true;
    bundle.job.zero_alpha_rti = true;
    let mut extras = DefaultStarExtras;
    let model =
        init_or_update_model_from_bundle(&bundle, Some(seed), &mut extras)
            .expect("zero_alpha_rti");
    assert!(model.aux.alpha_rti.iter().all(|&v| v.to_bits() == 0));
}

#[test]
fn job_replace_element_with_positive_zone_bounds_modifies_slice_only() {
    let dir = TempDirGuard::new("replace_bounds");
    let seed = coarse_zams();
    let he4 = iso_slot(&seed, "he4");
    let outer_before = seed.cell_xa(0)[he4];
    let mut bundle = make_bundle(dir.path());
    bundle.job.replace_element = true;
    bundle.job.chem_name1 = String::from("he4");
    bundle.job.chem_name2 = String::from("h1");
    bundle.job.replace_element_nzlo = 2;
    bundle.job.replace_element_nzhi = 4;
    let mut extras = DefaultStarExtras;
    let model =
        init_or_update_model_from_bundle(&bundle, Some(seed), &mut extras)
            .expect("replace_element with positive bounds");
    assert_eq!(model.cell_xa(0)[he4].to_bits(), outer_before.to_bits());
    assert_eq!(model.cell_xa(1)[he4].to_bits(), 0);
}

#[test]
fn job_show_net_reactions_info_with_approx21_completes() {
    let dir = TempDirGuard::new("show_rxn_info");
    let mut bundle = make_bundle(dir.path());
    bundle.job.show_net_reactions_info = true;
    let mut extras = DefaultStarExtras;
    let model = init_or_update_model_from_bundle(
        &bundle,
        Some(coarse_approx21_zams()),
        &mut extras,
    )
    .expect("show_net_reactions_info on approx21_plus_co56");
    assert_eq!(model.species, 22);
}

#[test]
fn job_list_net_reactions_with_approx21_completes() {
    let dir = TempDirGuard::new("list_rxn");
    let mut bundle = make_bundle(dir.path());
    bundle.job.list_net_reactions = true;
    let mut extras = DefaultStarExtras;
    let model = init_or_update_model_from_bundle(
        &bundle,
        Some(coarse_approx21_zams()),
        &mut extras,
    )
    .expect("list_net_reactions on approx21_plus_co56");
    assert_eq!(model.species, 22);
}

#[test]
fn job_show_net_species_info_completes() {
    let dir = TempDirGuard::new("show_species");
    let mut bundle = make_bundle(dir.path());
    bundle.job.show_net_species_info = true;
    let mut extras = DefaultStarExtras;
    let model = init_or_update_model_from_bundle(
        &bundle,
        Some(coarse_zams()),
        &mut extras,
    )
    .expect("show_net_species_info");
    assert!(model.species > 0);
}

#[test]
fn job_show_eqns_vars_names_completes() {
    let dir = TempDirGuard::new("show_eqns_vars");
    let mut bundle = make_bundle(dir.path());
    bundle.job.show_eqns_and_vars_names = true;
    let mut extras = DefaultStarExtras;
    let model = init_or_update_model_from_bundle(
        &bundle,
        Some(coarse_zams()),
        &mut extras,
    )
    .expect("show_eqns_and_vars_names");
    assert!(model.nz > 0);
}

#[test]
fn job_write_start_info_rescaled_physics_factors_succeeds() {
    let dir = TempDirGuard::new("start_info_factors");
    let mut bundle = make_bundle(dir.path());
    bundle.job.set_tau_factor = true;
    bundle.job.set_to_this_tau_factor = 1.5;
    bundle.controls.mix_factor = 0.5;
    bundle.controls.tau_factor = 1.5;
    bundle.controls.eps_grav_factor = 0.5;
    bundle.controls.mix_wind.eps_mdot_factor = 0.5;
    bundle.controls.opacity_max = 1.0e5;
    bundle.controls.opacity_min = 1.0e-3;
    bundle.controls.atm_option = AtmOption::IrradiatedGrey;
    let mut extras = DefaultStarExtras;
    let model = init_or_update_model_from_bundle(
        &bundle,
        Some(coarse_zams()),
        &mut extras,
    )
    .expect("write_start_info with nondefault physics factors");
    assert!((model.controls.tau_factor - 1.5).abs() < 1.0e-12);
}

#[test]
fn job_uniform_initial_composition_all_zfracs_ids_succeed() {
    let dir = TempDirGuard::new("zfracs_1_to_10");
    let mut extras = DefaultStarExtras;
    for id in 1..=10_i32 {
        let mut bundle = make_bundle(dir.path());
        bundle.job.set_uniform_initial_composition = true;
        bundle.job.initial_h1 = 0.70;
        bundle.job.initial_h2 = 0.0;
        bundle.job.initial_he3 = 0.0;
        bundle.job.initial_he4 = 0.28;
        bundle.job.initial_zfracs = id;
        let model = init_or_update_model_from_bundle(
            &bundle,
            Some(coarse_zams()),
            &mut extras,
        )
        .expect("initial_zfracs 1..=10 succeeds");
        let h1 = iso_slot(&model, "h1");
        assert!((model.cell_xa(0)[h1] - 0.70).abs() < 1.0e-12);
    }
}

#[test]
fn job_uniform_initial_composition_unknown_zfracs_returns_error() {
    let dir = TempDirGuard::new("zfracs_unknown");
    let mut bundle = make_bundle(dir.path());
    bundle.job.set_uniform_initial_composition = true;
    bundle.job.initial_h1 = 0.70;
    bundle.job.initial_h2 = 0.0;
    bundle.job.initial_he3 = 0.0;
    bundle.job.initial_he4 = 0.28;
    bundle.job.initial_zfracs = 99;
    let mut extras = DefaultStarExtras;
    let err = init_or_update_model_from_bundle(
        &bundle,
        Some(coarse_zams()),
        &mut extras,
    )
    .expect_err("unknown initial_zfracs with nonzero Z must error");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

// ===========================================================================
// 4. job_init.rs do_remove_center / do_remove_initial_surface / do_remove_surface
// ===========================================================================

#[test]
fn job_remove_center_by_temperature_reduces_nz() {
    let dir = TempDirGuard::new("rc_temp");
    let seed = coarse_zams();
    let nz0 = seed.nz;
    let mut bundle = make_bundle(dir.path());
    bundle.job.remove_center_by_temperature =
        f64::midpoint(seed.t[nz0 - 4], seed.t[nz0 - 3]);
    let mut extras = DefaultStarExtras;
    let model =
        init_or_update_model_from_bundle(&bundle, Some(seed), &mut extras)
            .expect("remove_center_by_temperature");
    assert!(model.nz < nz0);
}

#[test]
fn job_remove_center_by_radius_cm_reduces_nz() {
    let dir = TempDirGuard::new("rc_rcm");
    let seed = coarse_zams();
    let nz0 = seed.nz;
    let mut bundle = make_bundle(dir.path());
    bundle.job.remove_center_by_radius_cm =
        f64::midpoint(seed.r[nz0 - 4], seed.r[nz0 - 3]);
    let mut extras = DefaultStarExtras;
    let model =
        init_or_update_model_from_bundle(&bundle, Some(seed), &mut extras)
            .expect("remove_center_by_radius_cm");
    assert!(model.nz < nz0);
}

#[test]
fn job_remove_center_by_radius_rsun_reduces_nz() {
    let dir = TempDirGuard::new("rc_rsun");
    let seed = coarse_zams();
    let nz0 = seed.nz;
    let mut bundle = make_bundle(dir.path());
    bundle.job.remove_center_by_radius_rsun =
        f64::midpoint(seed.r[nz0 - 4], seed.r[nz0 - 3]) / R_SUN;
    let mut extras = DefaultStarExtras;
    let model =
        init_or_update_model_from_bundle(&bundle, Some(seed), &mut extras)
            .expect("remove_center_by_radius_rsun");
    assert!(model.nz < nz0);
}

#[test]
fn job_remove_center_by_mass_gm_reduces_nz() {
    let dir = TempDirGuard::new("rc_mgm");
    let seed = coarse_zams();
    let nz0 = seed.nz;
    let mut bundle = make_bundle(dir.path());
    bundle.job.remove_center_by_mass_gm =
        f64::midpoint(seed.m[nz0 - 4], seed.m[nz0 - 3]);
    let mut extras = DefaultStarExtras;
    let model =
        init_or_update_model_from_bundle(&bundle, Some(seed), &mut extras)
            .expect("remove_center_by_mass_gm");
    assert!(model.nz < nz0);
}

#[test]
fn job_remove_center_by_mass_msun_reduces_nz() {
    let dir = TempDirGuard::new("rc_msun");
    let seed = coarse_zams();
    let nz0 = seed.nz;
    let mut bundle = make_bundle(dir.path());
    bundle.job.remove_center_by_mass_msun =
        f64::midpoint(seed.m[nz0 - 4], seed.m[nz0 - 3]) / M_SUN;
    let mut extras = DefaultStarExtras;
    let model =
        init_or_update_model_from_bundle(&bundle, Some(seed), &mut extras)
            .expect("remove_center_by_mass_msun");
    assert!(model.nz < nz0);
}

#[test]
fn job_remove_center_by_delta_mass_gm_reduces_nz() {
    let dir = TempDirGuard::new("rc_dmgm");
    let seed = coarse_zams();
    let nz0 = seed.nz;
    let mut bundle = make_bundle(dir.path());
    bundle.job.remove_center_by_delta_mass_gm =
        f64::midpoint(seed.m[nz0 - 4], seed.m[nz0 - 3]) - seed.m_center;
    let mut extras = DefaultStarExtras;
    let model =
        init_or_update_model_from_bundle(&bundle, Some(seed), &mut extras)
            .expect("remove_center_by_delta_mass_gm");
    assert!(model.nz < nz0);
}

#[test]
fn job_remove_center_by_delta_mass_msun_reduces_nz() {
    let dir = TempDirGuard::new("rc_dmsun");
    let seed = coarse_zams();
    let nz0 = seed.nz;
    let mut bundle = make_bundle(dir.path());
    bundle.job.remove_center_by_delta_mass_msun =
        (f64::midpoint(seed.m[nz0 - 4], seed.m[nz0 - 3]) - seed.m_center)
            / M_SUN;
    let mut extras = DefaultStarExtras;
    let model =
        init_or_update_model_from_bundle(&bundle, Some(seed), &mut extras)
            .expect("remove_center_by_delta_mass_msun");
    assert!(model.nz < nz0);
}

#[test]
fn job_remove_center_by_entropy_reduces_nz() {
    let dir = TempDirGuard::new("rc_entropy");
    let seed = coarse_zams();
    let nz0 = seed.nz;
    let s_kb = f64::midpoint(
        spyres_math::exp(seed.ln_s[nz0 - 2]),
        spyres_math::exp(seed.ln_s[nz0 - 3]),
    ) / (AVO * KERG);
    let mut bundle = make_bundle(dir.path());
    bundle.job.remove_center_by_entropy = s_kb;
    let mut extras = DefaultStarExtras;
    let model =
        init_or_update_model_from_bundle(&bundle, Some(seed), &mut extras)
            .expect("remove_center_by_entropy");
    assert!(model.nz < nz0);
}

#[test]
fn job_remove_center_by_infall_kms_excises_infalling_core() {
    let dir = TempDirGuard::new("rc_infall");
    let mut seed = coarse_zams();
    enable_v_flag_on_coarse(&mut seed);
    let nz0 = seed.nz;
    seed.v[nz0 - 2] = -5.0e6;
    seed.v[nz0 - 1] = -5.0e6;
    seed.pack_xh();
    let mut bundle = make_bundle(dir.path());
    bundle.controls.v_flag = true;
    bundle.job.remove_center_by_infall_kms = 10.0;
    let mut extras = DefaultStarExtras;
    let model =
        init_or_update_model_from_bundle(&bundle, Some(seed), &mut extras)
            .expect("remove_center_by_infall_kms");
    assert!(model.nz < nz0);
}

#[test]
fn job_remove_center_at_inner_max_abs_v_excises_peak_infall() {
    let dir = TempDirGuard::new("rc_max_absv");
    let mut seed = coarse_zams();
    enable_v_flag_on_coarse(&mut seed);
    let nz0 = seed.nz;
    seed.v[nz0 - 3] = -5.0e7;
    seed.pack_xh();
    let mut bundle = make_bundle(dir.path());
    bundle.controls.v_flag = true;
    bundle.job.remove_center_at_inner_max_abs_v = true;
    let mut extras = DefaultStarExtras;
    let model =
        init_or_update_model_from_bundle(&bundle, Some(seed), &mut extras)
            .expect("remove_center_at_inner_max_abs_v");
    assert!(model.nz < nz0);
}

#[test]
fn job_remove_center_by_he4_excises_helium_core() {
    let dir = TempDirGuard::new("rc_he4");
    let mut seed = coarse_zams();
    let nz0 = seed.nz;
    for k in (nz0 - 4)..nz0 {
        set_zone_composition(
            &mut seed,
            k,
            &[("he4", 0.90), ("h1", 0.08), ("o16", 0.02)],
        );
    }
    set_hydro_vars(&mut seed, false, false).expect("hydro he4 core");
    let mut bundle = make_bundle(dir.path());
    bundle.job.remove_center_by_he4 = 0.5;
    let mut extras = DefaultStarExtras;
    let model =
        init_or_update_model_from_bundle(&bundle, Some(seed), &mut extras)
            .expect("remove_center_by_he4");
    assert!(model.nz < nz0);
}

#[test]
fn job_remove_center_by_c12_o16_excises_carbon_oxygen_core() {
    let dir = TempDirGuard::new("rc_co");
    let mut seed = coarse_zams();
    let nz0 = seed.nz;
    for k in (nz0 - 4)..nz0 {
        set_zone_composition(
            &mut seed,
            k,
            &[("c12", 0.45), ("o16", 0.45), ("he4", 0.10)],
        );
    }
    set_hydro_vars(&mut seed, false, false).expect("hydro co core");
    let mut bundle = make_bundle(dir.path());
    bundle.job.remove_center_by_c12_o16 = 0.5;
    let mut extras = DefaultStarExtras;
    let model =
        init_or_update_model_from_bundle(&bundle, Some(seed), &mut extras)
            .expect("remove_center_by_c12_o16");
    assert!(model.nz < nz0);
}

#[test]
fn job_remove_center_by_si28_excises_silicon_core() {
    let dir = TempDirGuard::new("rc_si28");
    let mut seed = coarse_approx21_zams();
    let nz0 = seed.nz;
    for k in (nz0 - 4)..nz0 {
        set_zone_composition(&mut seed, k, &[("si28", 0.80), ("he4", 0.20)]);
    }
    set_hydro_vars(&mut seed, false, false).expect("hydro si28 core");
    let mut bundle = make_bundle(dir.path());
    bundle.job.remove_center_by_si28 = 0.5;
    let mut extras = DefaultStarExtras;
    let model =
        init_or_update_model_from_bundle(&bundle, Some(seed), &mut extras)
            .expect("remove_center_by_si28");
    assert!(model.nz < nz0);
}

#[test]
fn job_remove_center_by_ye_excises_low_ye_core() {
    let dir = TempDirGuard::new("rc_ye");
    let mut seed = coarse_approx21_zams();
    let nz0 = seed.nz;
    for k in (nz0 - 4)..nz0 {
        set_zone_composition(&mut seed, k, &[("fe56", 0.90), ("si28", 0.10)]);
    }
    set_hydro_vars(&mut seed, false, false).expect("hydro ye core");
    let mut bundle = make_bundle(dir.path());
    bundle.job.remove_center_by_ye = 0.48;
    let mut extras = DefaultStarExtras;
    let model =
        init_or_update_model_from_bundle(&bundle, Some(seed), &mut extras)
            .expect("remove_center_by_ye");
    assert!(model.nz < nz0);
}

#[test]
fn job_remove_center_to_reduce_co56_ni56_hits_debug_stop_error() {
    let dir = TempDirGuard::new("rc_co56_ni56");
    let mut seed = coarse_approx21_zams();
    let nz0 = seed.nz;
    let mut dm56 = 0.0;
    for k in (nz0 - 4)..nz0 {
        set_zone_composition(
            &mut seed,
            k,
            &[("ni56", 0.60), ("co56", 0.30), ("si28", 0.10)],
        );
        dm56 += seed.dm[k] * 0.90 / M_SUN;
    }
    set_hydro_vars(&mut seed, false, false).expect("hydro co56_ni56");
    let mut bundle = make_bundle(dir.path());
    bundle.job.remove_center_to_reduce_co56_ni56 = 0.05 * dm56;
    let mut extras = DefaultStarExtras;
    let err =
        init_or_update_model_from_bundle(&bundle, Some(seed), &mut extras)
            .expect_err("co56_ni56 reaches upstream debug stop");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn job_remove_fe_core_cuts_at_stored_fe_core_k() {
    let dir = TempDirGuard::new("rc_fe_core");
    let mut seed = coarse_zams();
    let nz0 = seed.nz;
    seed.aux.step_hist.fe_core_k = Some(nz0 - 4);
    let mut bundle = make_bundle(dir.path());
    bundle.job.remove_fe_core = true;
    let mut extras = DefaultStarExtras;
    let model =
        init_or_update_model_from_bundle(&bundle, Some(seed), &mut extras)
            .expect("remove_fe_core");
    assert!(model.nz < nz0);
}

#[test]
fn job_remove_center_at_cell_k_cuts_at_one_based_index() {
    let dir = TempDirGuard::new("rc_cell_k");
    let seed = coarse_zams();
    let nz0 = seed.nz;
    let mut bundle = make_bundle(dir.path());
    bundle.job.remove_center_at_cell_k =
        i64::try_from(nz0 - 3).expect("cell index fits i64");
    let mut extras = DefaultStarExtras;
    let model =
        init_or_update_model_from_bundle(&bundle, Some(seed), &mut extras)
            .expect("remove_center_at_cell_k");
    assert_eq!(model.nz, nz0 - 4);
}

#[test]
fn job_remove_initial_surface_by_optical_depth_reduces_nz() {
    let dir = TempDirGuard::new("ris_tau");
    let seed = coarse_zams();
    let nz0 = seed.nz;
    let mut bundle = make_bundle(dir.path());
    bundle.job.remove_initial_surface_by_optical_depth =
        f64::midpoint(seed.tau[2], seed.tau[3]);
    let mut extras = DefaultStarExtras;
    let model =
        init_or_update_model_from_bundle(&bundle, Some(seed), &mut extras)
            .expect("remove_initial_surface_by_optical_depth");
    assert!(model.nz < nz0);
}

#[test]
fn job_remove_initial_surface_by_density_reduces_nz() {
    let dir = TempDirGuard::new("ris_rho");
    let seed = coarse_zams();
    let nz0 = seed.nz;
    let mut bundle = make_bundle(dir.path());
    bundle.job.remove_initial_surface_by_density = seed.rho[0] * 10.0;
    let mut extras = DefaultStarExtras;
    let model =
        init_or_update_model_from_bundle(&bundle, Some(seed), &mut extras)
            .expect("remove_initial_surface_by_density");
    assert!(model.nz < nz0);
}

#[test]
fn job_remove_initial_surface_by_pressure_reduces_nz() {
    let dir = TempDirGuard::new("ris_p");
    let seed = coarse_zams();
    let nz0 = seed.nz;
    let mut bundle = make_bundle(dir.path());
    bundle.job.remove_initial_surface_by_pressure =
        f64::midpoint(seed.peos[2], seed.peos[3]);
    let mut extras = DefaultStarExtras;
    let model =
        init_or_update_model_from_bundle(&bundle, Some(seed), &mut extras)
            .expect("remove_initial_surface_by_pressure");
    assert!(model.nz < nz0);
}

#[test]
fn job_remove_initial_surface_by_radius_cm_reduces_nz() {
    let dir = TempDirGuard::new("ris_rcm");
    let seed = coarse_zams();
    let nz0 = seed.nz;
    let mut bundle = make_bundle(dir.path());
    bundle.job.remove_initial_surface_by_radius_cm =
        f64::midpoint(seed.r[2], seed.r[3]);
    let mut extras = DefaultStarExtras;
    let model =
        init_or_update_model_from_bundle(&bundle, Some(seed), &mut extras)
            .expect("remove_initial_surface_by_radius_cm");
    assert!(model.nz < nz0);
}

#[test]
fn job_remove_initial_surface_by_radius_rsun_reduces_nz() {
    let dir = TempDirGuard::new("ris_rsun");
    let seed = coarse_zams();
    let nz0 = seed.nz;
    let mut bundle = make_bundle(dir.path());
    bundle.job.remove_initial_surface_by_radius_rsun =
        f64::midpoint(seed.r[2], seed.r[3]) / R_SUN;
    let mut extras = DefaultStarExtras;
    let model =
        init_or_update_model_from_bundle(&bundle, Some(seed), &mut extras)
            .expect("remove_initial_surface_by_radius_rsun");
    assert!(model.nz < nz0);
}

#[test]
fn job_remove_initial_surface_by_mass_gm_reduces_nz() {
    let dir = TempDirGuard::new("ris_mgm");
    let seed = coarse_zams();
    let nz0 = seed.nz;
    let mut bundle = make_bundle(dir.path());
    bundle.job.remove_initial_surface_by_mass_gm =
        f64::midpoint(seed.m[2], seed.m[3]);
    let mut extras = DefaultStarExtras;
    let model =
        init_or_update_model_from_bundle(&bundle, Some(seed), &mut extras)
            .expect("remove_initial_surface_by_mass_gm");
    assert!(model.nz < nz0);
}

#[test]
fn job_remove_initial_surface_by_mass_msun_reduces_nz() {
    let dir = TempDirGuard::new("ris_msun");
    let seed = coarse_zams();
    let nz0 = seed.nz;
    let mut bundle = make_bundle(dir.path());
    bundle.job.remove_initial_surface_by_mass_msun =
        f64::midpoint(seed.m[2], seed.m[3]) / M_SUN;
    let mut extras = DefaultStarExtras;
    let model =
        init_or_update_model_from_bundle(&bundle, Some(seed), &mut extras)
            .expect("remove_initial_surface_by_mass_msun");
    assert!(model.nz < nz0);
}

#[test]
fn job_remove_initial_surface_at_he_core_boundary_reduces_nz() {
    let dir = TempDirGuard::new("ris_he_core");
    let mut seed = coarse_zams();
    let nz0 = seed.nz;
    for k in 4..nz0 {
        set_zone_composition(&mut seed, k, &[("he4", 0.98), ("o16", 0.02)]);
    }
    set_hydro_vars(&mut seed, false, false).expect("hydro he boundary");
    let mut bundle = make_bundle(dir.path());
    bundle.job.remove_initial_surface_at_he_core_boundary = 0.1;
    let mut extras = DefaultStarExtras;
    let model =
        init_or_update_model_from_bundle(&bundle, Some(seed), &mut extras)
            .expect("remove_initial_surface_at_he_core_boundary");
    assert!(model.nz < nz0);
}

#[test]
fn job_remove_initial_surface_at_cell_k_reduces_nz() {
    let dir = TempDirGuard::new("ris_cell_k");
    let seed = coarse_zams();
    let nz0 = seed.nz;
    let mut bundle = make_bundle(dir.path());
    bundle.job.remove_initial_surface_at_cell_k = 4;
    let mut extras = DefaultStarExtras;
    let model =
        init_or_update_model_from_bundle(&bundle, Some(seed), &mut extras)
            .expect("remove_initial_surface_at_cell_k");
    assert!(model.nz < nz0);
}

#[test]
fn job_remove_surface_by_optical_depth_reduces_nz() {
    let dir = TempDirGuard::new("rs_tau");
    let seed = coarse_zams();
    let nz0 = seed.nz;
    let mut bundle = make_bundle(dir.path());
    bundle.job.remove_surface_by_optical_depth =
        f64::midpoint(seed.tau[2], seed.tau[3]);
    let mut extras = DefaultStarExtras;
    let model =
        init_or_update_model_from_bundle(&bundle, Some(seed), &mut extras)
            .expect("remove_surface_by_optical_depth");
    assert!(model.nz < nz0);
}

#[test]
fn job_remove_surface_by_density_reduces_nz() {
    let dir = TempDirGuard::new("rs_rho");
    let seed = coarse_zams();
    let nz0 = seed.nz;
    let mut bundle = make_bundle(dir.path());
    bundle.job.remove_surface_by_density = seed.rho[0] * 10.0;
    let mut extras = DefaultStarExtras;
    let model =
        init_or_update_model_from_bundle(&bundle, Some(seed), &mut extras)
            .expect("remove_surface_by_density");
    assert!(model.nz < nz0);
}

#[test]
fn job_remove_surface_by_pressure_reduces_nz() {
    let dir = TempDirGuard::new("rs_p");
    let seed = coarse_zams();
    let nz0 = seed.nz;
    let mut bundle = make_bundle(dir.path());
    bundle.job.remove_surface_by_pressure =
        f64::midpoint(seed.peos[2], seed.peos[3]);
    let mut extras = DefaultStarExtras;
    let model =
        init_or_update_model_from_bundle(&bundle, Some(seed), &mut extras)
            .expect("remove_surface_by_pressure");
    assert!(model.nz < nz0);
}

#[test]
fn job_remove_surface_by_mass_fraction_q_reduces_nz() {
    let dir = TempDirGuard::new("rs_q");
    let seed = coarse_zams();
    let nz0 = seed.nz;
    let mut bundle = make_bundle(dir.path());
    bundle.job.remove_surface_by_mass_fraction_q = 0.9;
    let mut extras = DefaultStarExtras;
    let model =
        init_or_update_model_from_bundle(&bundle, Some(seed), &mut extras)
            .expect("remove_surface_by_mass_fraction_q");
    assert!(model.nz < nz0);
}

#[test]
fn job_remove_surface_by_mass_gm_reduces_nz() {
    let dir = TempDirGuard::new("rs_mgm");
    let seed = coarse_zams();
    let nz0 = seed.nz;
    let mut bundle = make_bundle(dir.path());
    bundle.job.remove_surface_by_mass_gm = f64::midpoint(seed.m[2], seed.m[3]);
    let mut extras = DefaultStarExtras;
    let model =
        init_or_update_model_from_bundle(&bundle, Some(seed), &mut extras)
            .expect("remove_surface_by_mass_gm");
    assert!(model.nz < nz0);
}

#[test]
fn job_remove_surface_by_mass_msun_reduces_nz() {
    let dir = TempDirGuard::new("rs_msun");
    let seed = coarse_zams();
    let nz0 = seed.nz;
    let mut bundle = make_bundle(dir.path());
    bundle.job.remove_surface_by_mass_msun =
        f64::midpoint(seed.m[2], seed.m[3]) / M_SUN;
    let mut extras = DefaultStarExtras;
    let model =
        init_or_update_model_from_bundle(&bundle, Some(seed), &mut extras)
            .expect("remove_surface_by_mass_msun");
    assert!(model.nz < nz0);
}

#[test]
fn job_remove_surface_by_radius_cm_reduces_nz() {
    let dir = TempDirGuard::new("rs_rcm");
    let seed = coarse_zams();
    let nz0 = seed.nz;
    let mut bundle = make_bundle(dir.path());
    bundle.job.remove_surface_by_radius_cm =
        f64::midpoint(seed.r[2], seed.r[3]);
    let mut extras = DefaultStarExtras;
    let model =
        init_or_update_model_from_bundle(&bundle, Some(seed), &mut extras)
            .expect("remove_surface_by_radius_cm");
    assert!(model.nz < nz0);
}

#[test]
fn job_remove_surface_by_radius_rsun_reduces_nz() {
    let dir = TempDirGuard::new("rs_rsun");
    let seed = coarse_zams();
    let nz0 = seed.nz;
    let mut bundle = make_bundle(dir.path());
    bundle.job.remove_surface_by_radius_rsun =
        f64::midpoint(seed.r[2], seed.r[3]) / R_SUN;
    let mut extras = DefaultStarExtras;
    let model =
        init_or_update_model_from_bundle(&bundle, Some(seed), &mut extras)
            .expect("remove_surface_by_radius_rsun");
    assert!(model.nz < nz0);
}

#[test]
fn job_remove_surface_at_he_core_boundary_reduces_nz() {
    let dir = TempDirGuard::new("rs_he_core");
    let mut seed = coarse_zams();
    let nz0 = seed.nz;
    for k in 4..nz0 {
        set_zone_composition(&mut seed, k, &[("he4", 0.98), ("o16", 0.02)]);
    }
    set_hydro_vars(&mut seed, false, false).expect("hydro he surf cut");
    let mut bundle = make_bundle(dir.path());
    bundle.job.remove_surface_at_he_core_boundary = 0.1;
    let mut extras = DefaultStarExtras;
    let model =
        init_or_update_model_from_bundle(&bundle, Some(seed), &mut extras)
            .expect("remove_surface_at_he_core_boundary");
    assert!(model.nz < nz0);
}

#[test]
fn job_remove_surface_at_cell_k_reduces_nz() {
    let dir = TempDirGuard::new("rs_cell_k");
    let seed = coarse_zams();
    let nz0 = seed.nz;
    let mut bundle = make_bundle(dir.path());
    bundle.job.remove_surface_at_cell_k = 4;
    let mut extras = DefaultStarExtras;
    let model =
        init_or_update_model_from_bundle(&bundle, Some(seed), &mut extras)
            .expect("remove_surface_at_cell_k");
    assert!(model.nz < nz0);
}

#[test]
fn job_remove_surface_by_v_surf_km_s_reduces_nz() {
    let dir = TempDirGuard::new("rs_v_kms");
    let mut seed = coarse_zams();
    enable_v_flag_on_coarse(&mut seed);
    let nz0 = seed.nz;
    seed.v[0] = 5.0e6;
    seed.v[1] = 5.0e6;
    seed.pack_xh();
    let mut bundle = make_bundle(dir.path());
    bundle.controls.v_flag = true;
    bundle.job.remove_surface_by_v_surf_km_s = 10.0;
    let mut extras = DefaultStarExtras;
    let model =
        init_or_update_model_from_bundle(&bundle, Some(seed), &mut extras)
            .expect("remove_surface_by_v_surf_km_s");
    assert!(model.nz < nz0);
}

#[test]
fn job_remove_surface_by_v_surf_div_cs_reduces_nz() {
    let dir = TempDirGuard::new("rs_v_cs");
    let mut seed = coarse_zams();
    enable_v_flag_on_coarse(&mut seed);
    let nz0 = seed.nz;
    seed.v[0] = 2.0 * seed.csound[0];
    seed.v[1] = 2.0 * seed.csound[1];
    seed.pack_xh();
    let mut bundle = make_bundle(dir.path());
    bundle.controls.v_flag = true;
    bundle.job.remove_surface_by_v_surf_div_cs = 1.0;
    let mut extras = DefaultStarExtras;
    let model =
        init_or_update_model_from_bundle(&bundle, Some(seed), &mut extras)
            .expect("remove_surface_by_v_surf_div_cs");
    assert!(model.nz < nz0);
}

#[test]
fn job_remove_surface_by_v_surf_div_v_escape_reduces_nz() {
    let dir = TempDirGuard::new("rs_v_esc");
    let mut seed = coarse_zams();
    enable_v_flag_on_coarse(&mut seed);
    let nz0 = seed.nz;
    let v_esc = (2.0 * seed.cgrav[1] * seed.m[1] / seed.r[1]).sqrt();
    seed.v[1] = 2.0 * v_esc;
    seed.pack_xh();
    let mut bundle = make_bundle(dir.path());
    bundle.controls.v_flag = true;
    bundle.job.remove_surface_by_v_surf_div_v_escape = 1.0;
    bundle.job.min_q_for_remove_surface_by_v_surf_div_v_escape = 0.0;
    bundle.job.max_q_for_remove_surface_by_v_surf_div_v_escape = 1.0;
    let mut extras = DefaultStarExtras;
    let model =
        init_or_update_model_from_bundle(&bundle, Some(seed), &mut extras)
            .expect("remove_surface_by_v_surf_div_v_escape");
    assert!(model.nz < nz0);
}

fn has_site_write(
    model: &spyres_star::StarModel,
    site_id: &str,
    key: &str,
    want: &str,
) -> bool {
    model.controls.write_log().events().iter().any(|ev| {
        ev.site_id.as_deref() == Some(site_id)
            && ev.key == key
            && match &ev.value {
                spyres_schema::ProvenanceValue::String(s) => s == want,
                spyres_schema::ProvenanceValue::Int(i) => i.to_string() == want,
                spyres_schema::ProvenanceValue::Bool(b) => {
                    b.to_string() == want
                }
                spyres_schema::ProvenanceValue::Float { value, .. } => want
                    .parse::<f64>()
                    .is_ok_and(|w| value.to_bits() == w.to_bits()),
            }
    })
}

fn assert_xaccrete_driver_writes(extras: &mut DefaultStarExtras) {
    let mut m = coarse_zams();
    m.override_controls_with("test", "seed xaccrete", |c| {
        c.max_model_number = Some(999);
        c.dxdt_nuc_factor = 0.7;
        c.mix_factor = 0.8;
        c.do_element_diffusion = true;
        c.accrete_same_as_surface = false;
        c.accrete_given_mass_fractions = false;
        c.accretion_h1 = 0.72;
        c.mix_wind.accretion_h2 = 0.0;
        c.mix_wind.accretion_he3 = 0.0;
        c.accretion_he4 = 0.26;
        c.mix_wind.accretion_zfracs = 3;
    })
    .unwrap();
    do_relax_to_xaccrete(&mut m, 1, extras).unwrap();
    for (site, key, want) in [
        ("relax:do_relax_to_xaccrete:enter", "max_model_number", "2"),
        ("relax:do_relax_to_xaccrete:enter", "dxdt_nuc_factor", "0.0"),
        ("relax:do_relax_to_xaccrete:enter", "mix_factor", "0.0"),
        ("relax:do_relax_to_xaccrete:exit", "max_model_number", "999"),
        ("relax:do_relax_to_xaccrete:exit", "dxdt_nuc_factor", "0.7"),
        ("relax:do_relax_to_xaccrete:exit", "mix_factor", "0.8"),
        (
            "relax:do_relax_to_xaccrete:exit",
            "do_element_diffusion",
            "false",
        ),
    ] {
        assert!(has_site_write(&m, site, key, want), "{site} {key}={want}");
    }
    assert_eq!(m.controls.max_model_number, Some(999));
    assert_eq!(m.controls.dxdt_nuc_factor.to_bits(), 0.7_f64.to_bits());
    assert_eq!(m.controls.mix_factor.to_bits(), 0.8_f64.to_bits());
    assert!(!m.controls.do_element_diffusion);
}

fn assert_enter_exit_max_mn_and_dt(
    m: &spyres_star::StarModel,
    prefix: &str,
    want_dt_yr: Option<&str>,
) {
    let enter = format!("{prefix}:enter");
    let exit = format!("{prefix}:exit");
    assert!(has_site_write(m, &enter, "max_model_number", "<none>"));
    assert!(has_site_write(m, &exit, "max_model_number", "999"));
    assert_eq!(m.controls.max_model_number, Some(999));
    if let Some(dt_yr) = want_dt_yr {
        assert!(has_site_write(m, &enter, "max_years_for_timestep", dt_yr));
        assert!(has_site_write(m, &exit, "max_years_for_timestep", "50.0"));
        assert_eq!(
            m.controls.max_years_for_timestep.to_bits(),
            50.0_f64.to_bits()
        );
    }
}

fn assert_factor_and_mass_change_driver_writes(extras: &mut DefaultStarExtras) {
    let mut m = coarse_zams();
    m.override_controls_with("test", "seed opacity_factor", |c| {
        c.max_model_number = Some(999);
        c.opacity_factor = 1.0;
    })
    .unwrap();
    do_relax_opacity_factor(&mut m, 1.02, 0.05, extras).unwrap();
    assert_enter_exit_max_mn_and_dt(&m, "relax:do_relax_opacity_factor", None);

    let mut m = coarse_zams();
    let ts_target = 1.0 + 5.0e-7;
    let ts_str = ts_target.to_string();
    m.override_controls_with("test", "seed tsurf noop", |c| {
        c.misc.tsurf_factor = 1.0;
    })
    .unwrap();
    do_relax_tsurf_factor(&mut m, ts_target, 0.1, extras).unwrap();
    assert_eq!(m.controls.misc.tsurf_factor.to_bits(), ts_target.to_bits());
    assert!(has_site_write(
        &m,
        "relax:do_relax_tsurf_factor:noop",
        "tsurf_factor",
        &ts_str,
    ));
    m.override_controls_with("test", "seed tsurf", |c| {
        c.max_model_number = Some(999);
        c.misc.tsurf_factor = 1.0;
    })
    .unwrap();
    do_relax_tsurf_factor(&mut m, 1.05, 0.1, extras).unwrap();
    assert_enter_exit_max_mn_and_dt(&m, "relax:do_relax_tsurf_factor", None);

    let mut m = coarse_zams();
    m.dt_next = 1.0e2 * SECYER;
    m.override_controls_with("test", "seed mass_change", |c| {
        c.max_model_number = Some(999);
        c.max_years_for_timestep = 50.0;
    })
    .unwrap();
    do_relax_mass_change(&mut m, 1, 0.0, -1.0e-10, 1.0e4, extras).unwrap();
    assert_enter_exit_max_mn_and_dt(
        &m,
        "relax:do_relax_mass_change",
        Some("10000.0"),
    );
}

fn assert_center_driver_writes(extras: &mut DefaultStarExtras) {
    let want_dt_yr = (1.0e2_f64 / SECYER).to_string();

    let mut m = coarse_zams();
    m.override_controls_with("test", "seed r_center", |c| {
        c.max_model_number = Some(999);
        c.max_years_for_timestep = 50.0;
    })
    .unwrap();
    do_relax_r_center(&mut m, 2.0, 0.5, 1.0e2, extras).unwrap();
    assert_enter_exit_max_mn_and_dt(
        &m,
        "relax:do_relax_r_center",
        Some(&want_dt_yr),
    );

    let mut m = coarse_zams();
    enable_v_flag_on_coarse(&mut m);
    m.override_controls_with("test", "seed v_center", |c| {
        c.max_model_number = Some(999);
        c.max_years_for_timestep = 50.0;
    })
    .unwrap();
    do_relax_v_center(&mut m, 10.0, 20.0, 1.0e2, extras).unwrap();
    assert_enter_exit_max_mn_and_dt(
        &m,
        "relax:do_relax_v_center",
        Some(&want_dt_yr),
    );

    let mut m = coarse_zams();
    m.override_controls_with("test", "seed l_center", |c| {
        c.max_model_number = Some(999);
        c.max_years_for_timestep = 50.0;
    })
    .unwrap();
    do_relax_l_center(&mut m, 1.0e24, 0.6, 1.0e2, extras).unwrap();
    assert_enter_exit_max_mn_and_dt(
        &m,
        "relax:do_relax_l_center",
        Some(&want_dt_yr),
    );
}

fn assert_multiplier_driver_writes(extras: &mut DefaultStarExtras) {
    let mut m = coarse_zams();
    let dxdt_noop = 1.0 + 5.0e-7;
    do_relax_dxdt_nuc_factor(&mut m, dxdt_noop, 0.5, extras).unwrap();
    assert_eq!(m.controls.dxdt_nuc_factor.to_bits(), dxdt_noop.to_bits());
    assert!(has_site_write(
        &m,
        "relax:do_relax_dxdt_nuc_factor:noop",
        "dxdt_nuc_factor",
        &dxdt_noop.to_string(),
    ));
    m.override_controls_with("test", "seed dxdt", |c| {
        c.max_model_number = Some(999);
        c.dxdt_nuc_factor = 1.0;
    })
    .unwrap();
    do_relax_dxdt_nuc_factor(&mut m, 0.8, 0.5, extras).unwrap();
    assert_enter_exit_max_mn_and_dt(&m, "relax:do_relax_dxdt_nuc_factor", None);

    let mut m = coarse_zams();
    let eps_noop = 1.0 + 5.0e-7;
    do_relax_eps_nuc_factor(&mut m, eps_noop, 0.5, extras).unwrap();
    assert_eq!(m.controls.eps_nuc_factor.to_bits(), eps_noop.to_bits());
    assert!(has_site_write(
        &m,
        "relax:do_relax_eps_nuc_factor:noop",
        "eps_nuc_factor",
        &eps_noop.to_string(),
    ));
    m.override_controls_with("test", "seed eps", |c| {
        c.max_model_number = Some(999);
        c.eps_nuc_factor = 1.0;
    })
    .unwrap();
    do_relax_eps_nuc_factor(&mut m, 0.8, 0.5, extras).unwrap();
    assert_enter_exit_max_mn_and_dt(&m, "relax:do_relax_eps_nuc_factor", None);

    let mut m = coarse_zams();
    let omax_noop = 10.0 + 5.0e-7;
    m.override_controls_with("test", "seed omax noop", |c| {
        c.opacity_max = 10.0;
    })
    .unwrap();
    do_relax_opacity_max(&mut m, omax_noop, 2.0, extras).unwrap();
    assert_eq!(m.controls.opacity_max.to_bits(), omax_noop.to_bits());
    assert!(has_site_write(
        &m,
        "relax:do_relax_opacity_max:noop",
        "opacity_max",
        &omax_noop.to_string(),
    ));
    m.override_controls_with("test", "seed omax", |c| {
        c.max_model_number = Some(999);
        c.opacity_max = 10.0;
    })
    .unwrap();
    do_relax_opacity_max(&mut m, 100.0, 20.0, extras).unwrap();
    assert_enter_exit_max_mn_and_dt(&m, "relax:do_relax_opacity_max", None);

    let mut m = coarse_zams();
    let cur_dq = m.controls.mix_wind.max_surface_cell_dq;
    let sdq_noop = cur_dq * (1.0 + 5.0e-7);
    do_relax_max_surf_dq(&mut m, sdq_noop, 0.5, extras).unwrap();
    assert_eq!(
        m.controls.mix_wind.max_surface_cell_dq.to_bits(),
        sdq_noop.to_bits()
    );
    assert!(has_site_write(
        &m,
        "relax:do_relax_max_surf_dq:noop",
        "max_surface_cell_dq",
        &sdq_noop.to_string(),
    ));
    m.override_controls_with("test", "seed sdq", |c| {
        c.max_model_number = Some(999);
        c.mix_wind.max_surface_cell_dq = cur_dq;
    })
    .unwrap();
    do_relax_max_surf_dq(&mut m, 1.0e-3, 0.5, extras).unwrap();
    assert_enter_exit_max_mn_and_dt(&m, "relax:do_relax_max_surf_dq", None);
}

#[test]
fn relax_extra_drivers_record_enter_exit_and_noop_control_writes() {
    let mut extras = DefaultStarExtras;
    assert_xaccrete_driver_writes(&mut extras);
    assert_factor_and_mass_change_driver_writes(&mut extras);
    assert_center_driver_writes(&mut extras);
    assert_multiplier_driver_writes(&mut extras);
}
