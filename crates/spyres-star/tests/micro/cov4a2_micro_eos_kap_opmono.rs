// SPDX-License-Identifier: GPL-3.0-or-later
//! Targeted branch and physics-invariant integration tests for
//! `spyres_star::micro::micro` and `spyres_star::micro::op_mono`.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use spyres_chem::NuclideCatalog;
use spyres_const::{CRAD, FOUR_PI, LN10, L_SUN, M_SUN, STANDARD_CGRAV};
use spyres_eos::{
    EosConfig, EosEvalOutput, SkyeSolidMixingRule, I_CHI_RHO, I_CHI_T, I_CP,
    I_CV, I_FRAC_HELM, I_FRAC_IDEAL, I_FRAC_SKYE, I_GAMMA1, I_GRAD_AD, I_LN_E,
    I_LN_PGAS, I_LN_S, I_PHASE,
};
use spyres_kap::{KapConfig, NUM_KAP_FRACS};
use spyres_math::{exp, exp10, log, log10, pow};
use spyres_net::{NetGeneralInfo, RatesRun};
use spyres_neu::{NeuRate, NeuResult};
use spyres_star::controls::op_mono::OpMonoControls;
use spyres_star::diffusion::phase_separation::{
    do_phase_separation_step, EOS_PHASE_BOUNDARY,
};
use spyres_star::init::zams::load_zams_model;
use spyres_star::micro::cache::MicrophysicsCache;
use spyres_star::micro::eos_support::{
    get_eos, solve_eos_given_de, solve_eos_given_dp, solve_eos_given_ds,
    solve_eos_given_pgas_t, solve_eos_given_pgas_t_auto, solve_eos_given_pt,
};
use spyres_star::micro::micro::{
    change_model_network, change_model_network_with_adjust,
    check_tau_with_report_ierr, check_xa_follows_net, do_eos, do_eos_for_cell,
    do_kap, do_net, do_neu, do_neu_inner, eval_kap_for_range,
    fix_d_eos_dxa_partials, get_dtau1, get_or_load_net,
    get_or_load_net_with_fe56ec, get_tau, resolve_model_net, set_basic_vars,
    set_cell_composition, set_eos_with_mask, set_extra_opacity_factor, set_net,
    store_d_eos_dxa, store_eos_for_cell, EosZoneContext, NetSearchDirGuard,
};
use spyres_star::micro::op_mono::{
    blend_op_mono, calc_g_rad_not_ported, check_diffusion_op_mono_load,
    check_get_kap_op_mono, frac_op_mono, fraction_of_op_mono, get_kap_op_mono,
    kap_fracs_unset, op_mono_beta_for_cell, op_mono_may_be_active, prepare_kap,
    prepare_op_mono, setup_for_op_mono, species_names_and_weights,
    species_z_and_a, Ad2, OpMonoCell, OpMonoKap, OP_MONO_NOT_PORTED,
};
use spyres_star::micro::other_hooks::{
    OtherKapGetArgs, OtherKapGetHandle, OtherKapGetHook, OtherKapGetResult,
    OtherNeuArgs, OtherNeuHandle, OtherNeuHook, SetOpMonoFactorsArgs,
    SetOpMonoFactorsHandle, SetOpMonoFactorsHook,
};
use spyres_star::micro::rates_run::RatesRunScope;
use spyres_star::state::aux_hooks::{StarModelHook, StarModelHookHandle};
use spyres_star::state::model::StarModel;
use spyres_star::{set_hydro_vars, StarControls, StarError, StarJobControls};

struct TempDirGuard {
    root: PathBuf,
}

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let root = std::env::temp_dir()
            .join(format!("spyres_cov4a2_{pid}_{tag}_{id}"));
        std::fs::create_dir_all(&root).expect("create temp test dir");
        Self { root }
    }

    fn write_file(&self, rel: &str, content: &str) -> PathBuf {
        let path = self.root.join(rel);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).expect("create parent dirs");
        }
        std::fs::write(&path, content).expect("write temp fixture file");
        path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

fn fill_vec<T: Clone>(v: &mut Vec<T>, n: usize, val: T) {
    v.clear();
    v.resize(n, val);
}

fn usize_to_f64(n: usize) -> f64 {
    f64::from(u32::try_from(n).expect("usize fits in u32"))
}

fn solar_zams_controls() -> StarControls {
    StarControls {
        zbase: 0.02,
        ..StarControls::default()
    }
}

fn cached_zams_basic() -> StarModel {
    static BASE: OnceLock<StarModel> = OnceLock::new();
    BASE.get_or_init(|| {
        let _scope = RatesRunScope::enter(RatesRun::uncached());
        let mut model =
            load_zams_model(solar_zams_controls(), StarJobControls::default())
                .expect("load base ZAMS model");
        set_hydro_vars(&mut model, false, false).expect("init base ZAMS vars");
        model
    })
    .clone()
}

fn cached_zams_approx21() -> StarModel {
    static APPROX21: OnceLock<StarModel> = OnceLock::new();
    APPROX21
        .get_or_init(|| {
            let _scope = RatesRunScope::enter(RatesRun::uncached());
            let mut model = load_zams_model(
                solar_zams_controls(),
                StarJobControls::default(),
            )
            .expect("load base ZAMS model for approx21");
            change_model_network(&mut model, "approx21.net", None)
                .expect("convert ZAMS model to approx21.net");
            set_hydro_vars(&mut model, false, false)
                .expect("init approx21 hydro vars");
            model
        })
        .clone()
}

fn cached_zams_approx21_cr60() -> StarModel {
    static CR60: OnceLock<StarModel> = OnceLock::new();
    CR60.get_or_init(|| {
        let _scope = RatesRunScope::enter(RatesRun::uncached());
        let mut model =
            load_zams_model(solar_zams_controls(), StarJobControls::default())
                .expect("load base ZAMS model for approx21_cr60");
        change_model_network(&mut model, "approx21_cr60_plus_co56.net", None)
            .expect("convert ZAMS model to approx21_cr60_plus_co56.net");
        set_hydro_vars(&mut model, false, false).expect("init cr60 hydro vars");
        model
    })
    .clone()
}

fn chem_id_of(name: &str) -> usize {
    NuclideCatalog::builtin_ref()
        .get_by_name(name)
        .expect("nuclide must exist in builtin catalog")
        .chem_id
}

fn fill_zone_xa(model: &mut StarModel, k: usize, entries: &[(&str, f64)]) {
    let species = model.species;
    let start = k * species;
    model.xa[start..start + species].fill(0.0);
    for &(name, val) in entries {
        let cid = chem_id_of(name);
        let idx = model
            .chem_id
            .iter()
            .position(|&c| c == cid)
            .expect("species present in model network");
        model.xa[start + idx] = val;
    }
}

fn ideal_helm_only_eos_config() -> EosConfig {
    EosConfig {
        use_cms: false,
        use_skye: false,
        use_pc: false,
        use_free_eos: false,
        use_opal_scvh: false,
        ..EosConfig::default()
    }
}

fn hu_active_controls() -> OpMonoControls {
    OpMonoControls {
        op_mono_method: String::from("hu"),
        low_logt_op_mono_full_off: 4.0,
        low_logt_op_mono_full_on: 4.5,
        high_logt_op_mono_full_on: 6.0,
        high_logt_op_mono_full_off: 6.5,
        ..OpMonoControls::default()
    }
}

fn mombarg_active_controls() -> OpMonoControls {
    OpMonoControls {
        op_mono_method: String::from("mombarg"),
        low_logt_op_mono_full_off: 4.0,
        low_logt_op_mono_full_on: 4.5,
        high_logt_op_mono_full_on: 7.0,
        high_logt_op_mono_full_off: 7.5,
        ..OpMonoControls::default()
    }
}

struct FailKapHook;

impl OtherKapGetHook for FailKapHook {
    fn other_kap_get(
        &self,
        _args: &OtherKapGetArgs<'_>,
    ) -> Result<OtherKapGetResult, StarError> {
        Err(StarError::MicrophysicsError(String::from(
            "synthetic other_kap failure",
        )))
    }
}

struct ConstantKapHook {
    kap: f64,
    dlnkap_dlnrho: f64,
    dlnkap_dlnt: f64,
    parallel: bool,
}

impl OtherKapGetHook for ConstantKapHook {
    fn parallel_safe(&self) -> bool {
        self.parallel
    }

    fn other_kap_get(
        &self,
        args: &OtherKapGetArgs<'_>,
    ) -> Result<OtherKapGetResult, StarError> {
        Ok(OtherKapGetResult {
            kap_fracs: [0.0, 1.0, 0.0, 0.0],
            kap: self.kap,
            dlnkap_dlnrho: self.dlnkap_dlnrho,
            dlnkap_dlnt: self.dlnkap_dlnt,
            dlnkap_dxa: vec![0.0; args.chem_id.len()],
        })
    }
}

struct ErrOpMonoFactorsHook;

impl SetOpMonoFactorsHook for ErrOpMonoFactorsHook {
    fn set_op_mono_factors(
        &self,
        _args: &SetOpMonoFactorsArgs<'_>,
    ) -> Result<Vec<f64>, StarError> {
        Err(StarError::InvalidInput(String::from(
            "synthetic set_op_mono_factors failure",
        )))
    }
}

struct WrongLenOpMonoFactorsHook;

impl SetOpMonoFactorsHook for WrongLenOpMonoFactorsHook {
    fn set_op_mono_factors(
        &self,
        args: &SetOpMonoFactorsArgs<'_>,
    ) -> Result<Vec<f64>, StarError> {
        Ok(vec![1.0; args.names.len().saturating_sub(1)])
    }
}

struct ConstNeuHook {
    rate_val: f64,
}

impl OtherNeuHook for ConstNeuHook {
    fn other_neu(&self, _args: &OtherNeuArgs) -> Result<NeuResult, StarError> {
        let total = NeuRate {
            val: self.rate_val,
            d_t: 0.0,
            d_rho: 0.0,
            d_abar: 0.0,
            d_zbar: 0.0,
        };
        Ok(NeuResult {
            total,
            pair: total,
            plas: NeuRate::ZERO,
            phot: NeuRate::ZERO,
            brem: NeuRate::ZERO,
            reco: NeuRate::ZERO,
            loss: total.to_array(),
            sources: [total.to_array(), [0.0; 5], [0.0; 5], [0.0; 5], [0.0; 5]],
        })
    }
}

struct ScaleExtraOpacityHook {
    factor: f64,
}

impl StarModelHook for ScaleExtraOpacityHook {
    fn apply(&self, model: &mut StarModel) -> Result<(), StarError> {
        model.aux.extra_opacity_factor.fill(self.factor);
        Ok(())
    }
}

fn net_contains_nuclide(net: &NetGeneralInfo, name: &str) -> bool {
    let cid = chem_id_of(name);
    net.chem_id.contains(&cid)
}

fn write_minimal_special_weak_files(dir: &TempDirGuard) -> (PathBuf, PathBuf) {
    let states = dir.write_file(
        "special.states",
        "ne20 2\n0.0 0\n1.634 2\nf20 2\n0.0 2\n0.656 3\n",
    );
    let transitions =
        dir.write_file("special.transitions", "ne20 f20 1\n1 2 4.97\n");
    (states, transitions)
}

fn configure_co_wd_controls(model: &mut StarModel) {
    model.override_controls_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.calculate_brunt_b = true;
        __cfg.use_ledoux_criterion = true;
        __cfg.do_phase_separation = true;
        __cfg.do_phase_separation_heating = true;
        __cfg.phase_separation_option = String::from("CO");
        __cfg.diffusion.phase_separation_mixing_use_brunt = false;
        __cfg.mix_wind.min_dq = 1.0e-14;
    }).unwrap();
    model.override_eos_config_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.use_skye = true;
        __cfg.use_pc = false;
        __cfg.skye.skye_solid_mixing_rule = SkyeSolidMixingRule::Ogata;
    }).unwrap();
    model.override_kap_config_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.use_type2_opacities = true;
        __cfg.zbase = 0.02;
    }).unwrap();
}

fn build_crystallized_co_wd_model() -> StarModel {
    let nz = 8_usize;
    let mut m = cached_zams_basic();
    m.rates_run = RatesRun::uncached();
    configure_co_wd_controls(&mut m);
    m.resize_zones(nz);
    m.mstar = 0.6 * M_SUN;
    m.xmstar = m.mstar;
    m.m_center = 0.0;
    m.r_center = 0.0;
    m.l_center = 0.0;
    m.aux.crystal_core_boundary_mass = 0.0;
    fill_vec(&mut m.dq, nz, 1.0 / usize_to_f64(nz));
    m.set_qs().expect("set_qs on WD fixture");
    m.set_xqs().expect("set_xqs on WD fixture");
    m.set_m_and_dm();
    let c12_slot = m.net_iso[chem_id_of("c12")].expect("c12 in net");
    let o16_slot = m.net_iso[chem_id_of("o16")].expect("o16 in net");
    m.xa.fill(0.0);
    let sp = m.species;
    for k in 0..nz {
        let k_f = usize_to_f64(k);
        m.lnd[k] = log(1.5e6 * (1.0 + 1.2 * k_f));
        m.ln_t[k] = log(5.5e6 - 4.0e5 * k_f);
        let (x_c, x_o) = if k < 2 { (0.85, 0.15) } else { (0.40, 0.60) };
        m.xa[k * sp + c12_slot] = x_c;
        m.xa[k * sp + o16_slot] = x_o;
    }
    let mut r3_run = 0.0_f64;
    for k in (0..nz).rev() {
        let rho_k = exp(m.lnd[k]);
        r3_run += (3.0 * m.dm[k]) / (FOUR_PI * rho_k);
        m.ln_r[k] = log(pow(r3_run, 1.0 / 3.0));
        m.lum[k] = 1.0e-3 * L_SUN * m.q[k];
    }
    m.cgrav.fill(STANDARD_CGRAV);
    m.xa_start.clone_from(&m.xa);
    m.dt = 1.0e13;
    m.pack_xh();
    set_hydro_vars(&mut m, true, true).expect("set_hydro_vars on WD fixture");
    m
}

// =========================================================================
// Section A: Networks, fe56ec remapping, weak/local rate tables, set_net
// =========================================================================

#[test]
fn get_or_load_net_blank_name_returns_err() {
    let dir = TempDirGuard::new("blank_net");
    let res = get_or_load_net("   ", Some(&dir.root));
    assert!(res.is_err());
}

#[test]
fn get_or_load_net_unknown_name_returns_err() {
    let res = get_or_load_net("nonexistent_cov4a2_net.net", None);
    assert!(res.is_err());
}

#[test]
fn get_or_load_net_fe56ec_cr60_records_parameters() {
    let fake_factor = 2.5e-5;
    let min_t = 2.8e9;
    let net = get_or_load_net_with_fe56ec(
        "approx21_cr60_plus_co56.net",
        None,
        fake_factor,
        min_t,
    )
    .expect("load approx21_cr60_plus_co56.net");
    assert_eq!(net.fe56ec_fake_factor.to_bits(), fake_factor.to_bits());
    assert_eq!(net.min_t_for_fe56ec_fake_factor.to_bits(), min_t.to_bits());
    assert!(net_contains_nuclide(&net, "cr60"));
    assert!(net_contains_nuclide(&net, "co56"));
    assert!(net_contains_nuclide(&net, "fe56"));
}

#[test]
fn get_or_load_net_fe56ec_unknown_net_returns_err() {
    let res = get_or_load_net_with_fe56ec(
        "unknown_cr60_cov4a2.net",
        None,
        1.0e-5,
        2.5e9,
    );
    assert!(res.is_err());
}

#[test]
fn do_net_approx21_core_burn_conserves_baryon_mass() {
    let mut model = cached_zams_approx21();
    let net = resolve_model_net(&model).expect("resolve approx21.net");
    do_net(&mut model, &net, false).expect("do_net approx21 core burn");
    let c = model.nz - 1;
    let sp = model.species;
    let dxdt_sum: f64 = model.dxdt_nuc[c * sp..(c + 1) * sp].iter().sum();
    assert!(dxdt_sum.abs() <= 1.0e-12);
    assert!(model.eps_nuc[c] > 0.0);
    assert!(model.eps_nuc_neu_total[c] >= 0.0);
}

#[test]
fn do_net_approx21_cr60_high_temp_scales_dxdt_conserving_mass() {
    let mut hi_model = cached_zams_approx21_cr60();
    let nz = hi_model.nz;
    let c = nz - 1;
    let t_burn = 4.0e9;
    hi_model.t[c] = t_burn;
    hi_model.ln_t[c] = log(t_burn);
    hi_model.lnd[c] = 7.0 * LN10;
    hi_model.rho[c] = exp10(7.0);
    fill_zone_xa(
        &mut hi_model,
        c,
        &[("fe56", 0.5), ("co56", 0.3), ("ni56", 0.2)],
    );
    hi_model.override_controls_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.min_t_for_fe56ec_fake_factor = 2.5e9;
    }).unwrap();
    let mut lo_model = hi_model.clone();
    hi_model.override_controls_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.fe56ec_fake_factor = 1.0e-2;
    }).unwrap();
    lo_model.override_controls_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.fe56ec_fake_factor = 1.0e-8;
    }).unwrap();
    let net_hi = resolve_model_net(&hi_model).expect("net high fe56ec");
    let net_lo = resolve_model_net(&lo_model).expect("net low fe56ec");
    do_net(&mut hi_model, &net_hi, true).expect("do_net high fe56ec");
    do_net(&mut lo_model, &net_lo, true).expect("do_net low fe56ec");
    let sp = hi_model.species;
    let dxdt_hi_sum: f64 = hi_model.dxdt_nuc[c * sp..(c + 1) * sp].iter().sum();
    assert!(dxdt_hi_sum.abs() <= 1.0e-12);
    assert!(
        (hi_model.eps_nuc[c] - lo_model.eps_nuc[c]).abs() > 0.0,
        "expected distinct eps_nuc above min_t_for_fe56ec_fake_factor"
    );
}

#[test]
fn do_net_approx21_cr60_below_threshold_matches_rates() {
    let mut m1 = cached_zams_approx21_cr60();
    let c = m1.nz - 1;
    let t_low = 1.0e9;
    m1.t[c] = t_low;
    m1.ln_t[c] = log(t_low);
    m1.lnd[c] = 7.0 * LN10;
    m1.rho[c] = exp10(7.0);
    fill_zone_xa(&mut m1, c, &[("fe56", 0.5), ("co56", 0.3), ("ni56", 0.2)]);
    m1.override_controls_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.min_t_for_fe56ec_fake_factor = 3.0e9;
    }).unwrap();
    let mut m2 = m1.clone();
    m1.override_controls_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.fe56ec_fake_factor = 1.0e-2;
    }).unwrap();
    m2.override_controls_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.fe56ec_fake_factor = 1.0e-8;
    }).unwrap();
    let net1 = resolve_model_net(&m1).expect("net m1");
    let net2 = resolve_model_net(&m2).expect("net m2");
    do_net(&mut m1, &net1, true).expect("do_net m1");
    do_net(&mut m2, &net2, true).expect("do_net m2");
    let sp = m1.species;
    assert_eq!(m1.eps_nuc[c].to_bits(), m2.eps_nuc[c].to_bits());
    for j in 0..sp {
        assert_eq!(
            m1.dxdt_nuc[c * sp + j].to_bits(),
            m2.dxdt_nuc[c * sp + j].to_bits()
        );
    }
}

#[test]
fn resolve_model_net_special_weak_relative_files_loads_ecapture() {
    let dir = TempDirGuard::new("sw_rel");
    write_minimal_special_weak_files(&dir);
    let _guard = NetSearchDirGuard::new(&dir.root);
    let mut model = cached_zams_basic();
    model.override_job_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.use_special_weak_rates = true;
        __cfg.special_weak_states_file = String::from("special.states");
        __cfg.special_weak_transitions_file = String::from("special.transitions");
        __cfg.ion_coulomb_corrections = String::from("none");
        __cfg.electron_coulomb_corrections = String::from("none");
    }).unwrap();
    let net = resolve_model_net(&model).expect("resolve relative special weak");
    assert!(net.special_weak_rates.is_some());
}

#[test]
fn resolve_model_net_special_weak_absolute_files_loads_ecapture() {
    let dir = TempDirGuard::new("sw_abs");
    let (states, transitions) = write_minimal_special_weak_files(&dir);
    let mut model = cached_zams_basic();
    model.override_job_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.use_special_weak_rates = true;
        __cfg.special_weak_states_file = states.to_string_lossy().into_owned();
        __cfg.special_weak_transitions_file = transitions.to_string_lossy().into_owned();
        __cfg.ion_coulomb_corrections = String::from("none");
        __cfg.electron_coulomb_corrections = String::from("none");
    }).unwrap();
    let net = resolve_model_net(&model).expect("resolve absolute special weak");
    assert!(net.special_weak_rates.is_some());
}

#[test]
fn resolve_model_net_special_weak_missing_states_returns_err() {
    let dir = TempDirGuard::new("sw_missing");
    let (_, transitions) = write_minimal_special_weak_files(&dir);
    let mut model = cached_zams_basic();
    model.override_job_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.use_special_weak_rates = true;
        __cfg.special_weak_states_file = dir
        .root
        .join("missing.states")
        .to_string_lossy()
        .into_owned();
        __cfg.special_weak_transitions_file = transitions.to_string_lossy().into_owned();
        __cfg.ion_coulomb_corrections = String::from("none");
        __cfg.electron_coulomb_corrections = String::from("none");
    }).unwrap();
    assert!(resolve_model_net(&model).is_err());
}

#[test]
fn resolve_model_net_special_weak_bad_ion_coulomb_returns_err() {
    let dir = TempDirGuard::new("sw_bad_ion");
    let (states, transitions) = write_minimal_special_weak_files(&dir);
    let mut model = cached_zams_basic();
    model.override_job_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.use_special_weak_rates = true;
        __cfg.special_weak_states_file = states.to_string_lossy().into_owned();
        __cfg.special_weak_transitions_file = transitions.to_string_lossy().into_owned();
        __cfg.ion_coulomb_corrections = String::from("bad_ion_corr");
        __cfg.electron_coulomb_corrections = String::from("none");
    }).unwrap();
    assert!(resolve_model_net(&model).is_err());
}

#[test]
fn resolve_model_net_special_weak_bad_electron_coulomb_returns_err() {
    let dir = TempDirGuard::new("sw_bad_elec");
    let (states, transitions) = write_minimal_special_weak_files(&dir);
    let mut model = cached_zams_basic();
    model.override_job_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.use_special_weak_rates = true;
        __cfg.special_weak_states_file = states.to_string_lossy().into_owned();
        __cfg.special_weak_transitions_file = transitions.to_string_lossy().into_owned();
        __cfg.ion_coulomb_corrections = String::from("none");
        __cfg.electron_coulomb_corrections = String::from("bad_elec_corr");
    }).unwrap();
    assert!(resolve_model_net(&model).is_err());
}

#[test]
fn resolve_model_net_blank_rate_tables_dir_succeeds() {
    let mut model = cached_zams_basic();
    model.override_job_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.rate_tables_dir = String::new();
    }).unwrap();
    let net = resolve_model_net(&model).expect("blank rate_tables_dir ok");
    assert_eq!(net.num_isos, model.species);
}

#[test]
fn resolve_model_net_empty_weak_rate_list_succeeds() {
    let dir = TempDirGuard::new("weak_empty");
    dir.write_file("rates/weak_rate_list.txt", "! header comment\n\n");
    let _guard = NetSearchDirGuard::new(&dir.root);
    let mut model = cached_zams_basic();
    model.override_job_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.rate_tables_dir = String::from("rates");
    }).unwrap();
    let net = resolve_model_net(&model).expect("empty weak_rate_list succeeds");
    assert_eq!(net.num_isos, model.species);
}

#[test]
fn resolve_model_net_malformed_weak_rate_list_returns_err() {
    let dir = TempDirGuard::new("weak_bad");
    dir.write_file("rates/weak_rate_list.txt", "only_one_token_invalid\n");
    let _guard = NetSearchDirGuard::new(&dir.root);
    let mut model = cached_zams_basic();
    model.override_job_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.rate_tables_dir = String::from("rates");
    }).unwrap();
    assert!(resolve_model_net(&model).is_err());
}

#[test]
fn resolve_model_net_blank_rate_list_entry_continues() {
    let dir = TempDirGuard::new("rate_blank");
    dir.write_file("rates/rate_list.txt", "r_c14_ag_o18 \"\"\n");
    let _guard = NetSearchDirGuard::new(&dir.root);
    let mut model = cached_zams_basic();
    model.override_job_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.rate_tables_dir = String::from("rates");
    }).unwrap();
    let net = resolve_model_net(&model).expect("blank entry skipped cleanly");
    assert_eq!(net.num_isos, model.species);
}

#[test]
fn resolve_model_net_missing_local_rate_table_returns_err() {
    let dir = TempDirGuard::new("rate_missing");
    dir.write_file("rates/rate_list.txt", "r_c12_ag_o16 missing_tbl.dat\n");
    let _guard = NetSearchDirGuard::new(&dir.root);
    let mut model = cached_zams_basic();
    model.override_job_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.rate_tables_dir = String::from("rates");
    }).unwrap();
    assert!(resolve_model_net(&model).is_err());
}

#[test]
fn resolve_model_net_missing_special_rate_file_returns_err() {
    let mut model = cached_zams_basic();
    model.override_job_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.reaction_for_special_factor = vec![String::from("rpp_to_he3")];
        __cfg.filename_of_special_rate = vec![String::from("no_such_special_rate_cov4a2.txt")];
    }).unwrap();
    assert!(resolve_model_net(&model).is_err());
}

#[test]
fn resolve_model_net_mismatched_job_net_name_returns_micro_err() {
    let mut model = cached_zams_basic();
    model.override_job_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.net_name = String::from("approx21.net");
    }).unwrap();
    let err = resolve_model_net(&model)
        .expect_err("species mismatch between job.net_name and model errors");
    assert!(matches!(err, StarError::MicrophysicsError(_)));
}

#[test]
fn set_net_unknown_with_report_ierr_returns_err() {
    let mut model = cached_zams_basic();
    model.override_controls_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.output.report_ierr = true;
    }).unwrap();
    model.override_job_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.net_name = String::from("no_such_net_cov4a2.net");
    }).unwrap();
    assert!(set_net(&mut model, "no_such_net_cov4a2.net", None).is_err());
}

#[test]
fn set_net_co_only_missing_h_he_returns_invalid_input() {
    let dir = TempDirGuard::new("co_only_net");
    dir.write_file("co_only.net", "add_isos(c12 o16)\n");
    let mut model = cached_zams_basic();
    model.override_job_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.net_name = String::from("co_only.net");
    }).unwrap();
    let err = set_net(&mut model, "co_only.net", Some(&dir.root))
        .expect_err("net without h1/he4 must be rejected by set_net");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn set_net_approx21_leaves_xa_mismatch_error() {
    let mut model = cached_zams_basic();
    model.rates_run = RatesRun::uncached();
    model.override_job_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.net_name = String::from("approx21.net");
    }).unwrap();
    set_net(&mut model, "approx21.net", None).expect("set_net approx21.net");
    assert!(model.species > 8);
    assert!(check_xa_follows_net(&model).is_err());
}

#[test]
fn change_net_unknown_with_report_ierr_returns_err() {
    let mut model = cached_zams_basic();
    model.override_controls_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.output.report_ierr = true;
    }).unwrap();
    let res = change_model_network_with_adjust(
        &mut model,
        "no_such_target_cov4a2.net",
        None,
        false,
    );
    assert!(res.is_err());
}

#[test]
fn change_net_generations_two_xa_old_mismatch_returns_err() {
    let mut model = cached_zams_basic();
    let nz = model.nz;
    let sp = model.species;
    model.generations = 2;
    fill_vec(&mut model.xa_old, (nz + 1) * sp, 0.0);
    let res = change_model_network_with_adjust(
        &mut model,
        "approx21.net",
        None,
        false,
    );
    assert!(res.is_err());
}

#[test]
fn change_net_generations_two_remaps_xa_old_conserving_mass() {
    let mut model = cached_zams_basic();
    let nz = model.nz;
    model.generations = 2;
    model.xa_old.clone_from(&model.xa);
    change_model_network_with_adjust(&mut model, "approx21.net", None, false)
        .expect("change_net with generations=2");
    let new_sp = model.species;
    assert_eq!(model.xa.len(), nz * new_sp);
    assert_eq!(model.xa_old.len(), nz * new_sp);
    let row_sum: f64 = model.xa_old[..new_sp].iter().sum();
    assert!((row_sum - 1.0).abs() <= 1.0e-12);
}

#[test]
fn change_net_preclean_sum_out_of_range_returns_err() {
    let mut model = cached_zams_basic();
    fill_zone_xa(&mut model, 0, &[("h1", 1.5)]);
    assert!(change_model_network(&mut model, "approx21.net", None).is_err());
}

#[test]
fn change_net_abs_sum_exceeds_limit_returns_err() {
    let mut model = cached_zams_basic();
    fill_zone_xa(&mut model, 0, &[("h1", 6.0), ("he4", -5.0)]);
    assert!(change_model_network(&mut model, "approx21.net", None).is_err());
}

#[test]
fn change_net_overshot_single_abundance_clamps_to_unity() {
    let mut model = cached_zams_basic();
    fill_zone_xa(&mut model, 0, &[("h1", 1.05), ("he4", -0.05)]);
    change_model_network(&mut model, "approx21.net", None)
        .expect("clean1 clamps small negative & >1.0 within tol");
    let new_sp = model.species;
    let sum0: f64 = model.xa[..new_sp].iter().sum();
    assert!((sum0 - 1.0).abs() <= 1.0e-12);
}

#[test]
fn change_net_post_clamp_renorm_exceeds_tol_returns_err() {
    let mut model = cached_zams_basic();
    fill_zone_xa(
        &mut model,
        0,
        &[("h1", 0.90), ("he4", 0.25), ("c12", -0.10)],
    );
    assert!(change_model_network(&mut model, "approx21.net", None).is_err());
}

// =========================================================================
// Section B: EOS storage, cell/full eval, solvers & thermodynamic checks
// =========================================================================

#[test]
fn set_basic_vars_short_mass_correction_resizes_buffer() {
    let mut model = cached_zams_basic();
    model.aux.mass_correction.clear();
    set_basic_vars(&mut model).expect("set_basic_vars resizes mass_correction");
    assert_eq!(model.aux.mass_correction.len(), model.nz);
}

#[test]
fn set_cell_composition_unknown_chem_id_returns_err() {
    let mut model = cached_zams_basic();
    model.chem_id[0] = 999_999;
    assert!(set_cell_composition(&mut model, 0).is_err());
}

#[test]
fn set_cell_composition_short_mass_correction_resizes_buffer() {
    let mut model = cached_zams_basic();
    model.aux.mass_correction.clear();
    set_cell_composition(&mut model, 0)
        .expect("set_cell_composition resizes mass_correction");
    assert_eq!(model.aux.mass_correction.len(), model.nz);
}

#[test]
fn store_d_eos_dxa_writes_column_major_species_partials() {
    let mut model = cached_zams_basic();
    let sp = model.species;
    let mut out = EosEvalOutput::zeros(sp);
    for (j, slot) in out.d_dxa.iter_mut().enumerate() {
        let j_f = usize_to_f64(j);
        *slot = [1.5 + j_f, -2.5 - j_f];
    }
    model.aux.d_eos_dxa.clear();
    store_d_eos_dxa(&mut model, 1, &out);
    assert_eq!(model.aux.d_eos_dxa.len(), 2 * model.nz * sp);
    for (j, dxa) in out.d_dxa.iter().enumerate().take(sp) {
        let idx = 2 * (sp + j);
        assert!((model.aux.d_eos_dxa[idx] - dxa[0]).abs() <= 1.0e-12);
        assert!((model.aux.d_eos_dxa[idx + 1] - dxa[1]).abs() <= 1.0e-12);
    }
}

#[test]
fn store_eos_for_cell_resizes_cleared_aux_buffers() {
    let mut model = cached_zams_basic();
    let sp = model.species;
    let xa0 = model.xa[..sp].to_vec();
    let rho = model.rho[0];
    let log_rho = model.lnd[0] / LN10;
    let t = model.t[0];
    let log_t = model.ln_t[0] / LN10;
    let out =
        get_eos(&mut model, 0, &xa0, rho, log_rho, t, log_t).expect("get_eos");
    model.aux.mass_correction.clear();
    model.aux.eos_frac_pc.clear();
    model.aux.latent_ddlnt.clear();
    model.aux.latent_ddlnrho.clear();
    model.aux.dln_e_dxa_for_partials.clear();
    model.aux.dln_peos_dxa_for_partials.clear();
    store_eos_for_cell(&mut model, 0, &out).expect("store_eos_for_cell");
    let nz = model.nz;
    assert_eq!(model.aux.mass_correction.len(), nz);
    assert_eq!(model.aux.eos_frac_pc.len(), nz);
    assert_eq!(model.aux.latent_ddlnt.len(), nz);
    assert_eq!(model.aux.latent_ddlnrho.len(), nz);
    assert_eq!(model.aux.dln_e_dxa_for_partials.len(), nz * sp);
    assert_eq!(model.aux.dln_peos_dxa_for_partials.len(), nz * sp);
}

#[test]
fn store_eos_for_cell_nan_pgas_returns_micro_err() {
    let mut model = cached_zams_basic();
    let sp = model.species;
    let mut out = EosEvalOutput::zeros(sp);
    out.res[I_GAMMA1] = 5.0 / 3.0;
    out.res[I_GRAD_AD] = 0.4;
    out.res[I_CHI_RHO] = 1.0;
    out.res[I_CHI_T] = 1.0;
    out.res[I_CV] = 1.0e8;
    out.res[I_CP] = 5.0e8 / 3.0;
    out.res[I_LN_PGAS] = f64::NAN;
    model.override_controls_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.stop_for_bad_nums = false;
    }).unwrap();
    let err = store_eos_for_cell(&mut model, 0, &out)
        .expect_err("NaN lnPgas should fail");
    assert!(matches!(err, StarError::MicrophysicsError(_)));
}

#[test]
fn store_eos_for_cell_nan_pgas_stop_bad_nums_returns_invalid_input() {
    let mut model = cached_zams_basic();
    let sp = model.species;
    let mut out = EosEvalOutput::zeros(sp);
    out.res[I_GAMMA1] = 5.0 / 3.0;
    out.res[I_GRAD_AD] = 0.4;
    out.res[I_CHI_RHO] = 1.0;
    out.res[I_CHI_T] = 1.0;
    out.res[I_CV] = 1.0e8;
    out.res[I_CP] = 5.0e8 / 3.0;
    out.res[I_LN_PGAS] = f64::NAN;
    model.override_controls_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.stop_for_bad_nums = true;
    }).unwrap();
    let err = store_eos_for_cell(&mut model, 0, &out)
        .expect_err("stop_for_bad_nums should return InvalidInput");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn store_eos_for_cell_extreme_temperature_returns_err() {
    let mut model = cached_zams_basic();
    let sp = model.species;
    let xa0 = model.xa[..sp].to_vec();
    let rho = model.rho[0];
    let log_rho = model.lnd[0] / LN10;
    let t = model.t[0];
    let log_t = model.ln_t[0] / LN10;
    let out =
        get_eos(&mut model, 0, &xa0, rho, log_rho, t, log_t).expect("get_eos");
    let t_hi = 2.0e15;
    model.t[0] = t_hi;
    model.ln_t[0] = log(t_hi);
    assert!(store_eos_for_cell(&mut model, 0, &out).is_err());
}

#[test]
fn store_eos_for_cell_extreme_density_returns_err() {
    let mut model = cached_zams_basic();
    let sp = model.species;
    let xa0 = model.xa[..sp].to_vec();
    let rho = model.rho[0];
    let log_rho = model.lnd[0] / LN10;
    let t = model.t[0];
    let log_t = model.ln_t[0] / LN10;
    let out =
        get_eos(&mut model, 0, &xa0, rho, log_rho, t, log_t).expect("get_eos");
    let rho_hi = 2.0e15;
    model.rho[0] = rho_hi;
    model.lnd[0] = log(rho_hi);
    assert!(store_eos_for_cell(&mut model, 0, &out).is_err());
}

#[test]
fn store_eos_for_cell_negative_gamma1_returns_err() {
    let mut model = cached_zams_basic();
    let sp = model.species;
    let xa0 = model.xa[..sp].to_vec();
    let rho = model.rho[0];
    let log_rho = model.lnd[0] / LN10;
    let t = model.t[0];
    let log_t = model.ln_t[0] / LN10;
    let mut out =
        get_eos(&mut model, 0, &xa0, rho, log_rho, t, log_t).expect("get_eos");
    out.res[I_GAMMA1] = -1.0;
    assert!(store_eos_for_cell(&mut model, 0, &out).is_err());
}

#[test]
fn do_eos_for_cell_unknown_chem_id_returns_err() {
    let mut model = cached_zams_basic();
    model.chem_id[0] = 999_999;
    assert!(do_eos_for_cell(&mut model, 0).is_err());
}

#[test]
fn do_eos_for_cell_extreme_low_rho_returns_micro_err() {
    let mut model = cached_zams_basic();
    model.override_controls_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.stop_for_bad_nums = false;
    }).unwrap();
    model.lnd[0] = -26.0 * LN10;
    model.rho[0] = exp10(-26.0);
    let err = do_eos_for_cell(&mut model, 0)
        .expect_err("off-table low density fails cleanly");
    assert!(matches!(err, StarError::MicrophysicsError(_)));
}

#[test]
fn do_eos_for_cell_extreme_low_rho_stop_bad_nums_returns_invalid_input() {
    let mut model = cached_zams_basic();
    model.override_controls_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.stop_for_bad_nums = true;
    }).unwrap();
    model.lnd[0] = -26.0 * LN10;
    model.rho[0] = exp10(-26.0);
    let err = do_eos_for_cell(&mut model, 0)
        .expect_err("off-table low density with stop_for_bad_nums fails");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn do_eos_for_cell_ideal_extreme_high_temp_fails_store() {
    let mut model = cached_zams_basic();
    model.override_controls_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.stop_for_bad_nums = false;
    }).unwrap();
    model.restore_controls_snapshot("stage_1", "test_setup", None, None, Some(ideal_helm_only_eos_config()), None);
    let t_hi = 2.0e15;
    model.t[0] = t_hi;
    model.ln_t[0] = log(t_hi);
    let err = do_eos_for_cell(&mut model, 0)
        .expect_err("t > 1e15 fails store_eos_for_cell");
    assert!(matches!(err, StarError::MicrophysicsError(_)));
}

#[test]
fn do_eos_for_cell_ideal_extreme_high_temp_stop_bad_nums_returns_invalid_input()
{
    let mut model = cached_zams_basic();
    model.override_controls_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.stop_for_bad_nums = true;
    }).unwrap();
    model.restore_controls_snapshot("stage_1", "test_setup", None, None, Some(ideal_helm_only_eos_config()), None);
    let t_hi = 2.0e15;
    model.t[0] = t_hi;
    model.ln_t[0] = log(t_hi);
    let err = do_eos_for_cell(&mut model, 0)
        .expect_err("t > 1e15 with stop_for_bad_nums returns InvalidInput");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn do_eos_for_cell_test_eos_partials_stores_abar() {
    let mut model = cached_zams_basic();
    model.override_controls_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.solver_test_eos_partials = true;
        __cfg.solver_test_partials_k = 1;
        __cfg.solver_test_partials_call_number = 0;
        __cfg.solver_test_partials_iter_number = 0;
    }).unwrap();
    model.solver_call_number = 0;
    model.aux.solver_iter = 0;
    model.aux.solver_test_partials_val = -1.0;
    do_eos_for_cell(&mut model, 0)
        .expect("solver_test_eos_partials updates test cell val");
    assert!(
        (model.aux.solver_test_partials_val - model.abar[0]).abs() <= 1.0e-12
    );
    assert!(model.aux.solver_test_partials_dval_dx.abs() <= 1.0e-15);
}

#[test]
fn do_eos_for_cell_write_eos_call_info_succeeds_without_stop() {
    let mut model = cached_zams_basic();
    model.override_controls_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.stop_for_bad_nums = false;
        __cfg.solver_test_partials_write_eos_call_info = true;
        __cfg.solver_test_partials_k = 1;
        __cfg.solver_test_partials_call_number = 0;
        __cfg.solver_test_partials_iter_number = 0;
    }).unwrap();
    model.solver_call_number = 0;
    model.aux.solver_iter = 0;
    do_eos_for_cell(&mut model, 0)
        .expect("write_eos_call_info succeeds with stop_for_bad_nums=false");
}

#[test]
fn do_eos_for_cell_write_eos_call_info_aborts_when_stop_bad_nums() {
    let mut model = cached_zams_basic();
    model.override_controls_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.stop_for_bad_nums = true;
        __cfg.solver_test_partials_write_eos_call_info = true;
        __cfg.solver_test_partials_k = 1;
        __cfg.solver_test_partials_call_number = 0;
        __cfg.solver_test_partials_iter_number = 0;
    }).unwrap();
    model.solver_call_number = 0;
    model.aux.solver_iter = 0;
    let err = do_eos_for_cell(&mut model, 0)
        .expect_err("write_eos_call_info aborts when stop_for_bad_nums=true");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn do_eos_write_eos_call_info_succeeds_without_stop() {
    let mut model = cached_zams_basic();
    model.override_controls_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.stop_for_bad_nums = false;
        __cfg.solver_test_partials_write_eos_call_info = true;
        __cfg.solver_test_partials_k = 1;
        __cfg.solver_test_partials_call_number = 0;
        __cfg.solver_test_partials_iter_number = 0;
    }).unwrap();
    model.solver_call_number = 0;
    model.aux.solver_iter = 0;
    do_eos(&mut model).expect("do_eos write_eos_call_info succeeds");
}

#[test]
fn do_eos_write_eos_call_info_aborts_when_stop_bad_nums() {
    let mut model = cached_zams_basic();
    model.override_controls_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.stop_for_bad_nums = true;
        __cfg.solver_test_partials_write_eos_call_info = true;
        __cfg.solver_test_partials_k = 1;
        __cfg.solver_test_partials_call_number = 0;
        __cfg.solver_test_partials_iter_number = 0;
    }).unwrap();
    model.solver_call_number = 0;
    model.aux.solver_iter = 0;
    let err = do_eos(&mut model)
        .expect_err("do_eos write_eos_call_info aborts on stop_for_bad_nums");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn do_eos_extreme_low_rho_stop_bad_nums_returns_invalid_input() {
    let mut model = cached_zams_basic();
    model.override_controls_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.stop_for_bad_nums = true;
    }).unwrap();
    model.lnd[0] = -26.0 * LN10;
    model.rho[0] = exp10(-26.0);
    let err = do_eos(&mut model).expect_err("do_eos low rho stops");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn do_eos_ideal_extreme_high_temp_fails_store() {
    let mut model = cached_zams_basic();
    model.restore_controls_snapshot("stage_1", "test_setup", None, None, Some(ideal_helm_only_eos_config()), None);
    let t_hi = 2.0e15;
    model.t[0] = t_hi;
    model.ln_t[0] = log(t_hi);
    assert!(do_eos(&mut model).is_err());
}

fn assert_exact_thermodynamic_identities(model: &StarModel, k: usize) {
    let peos = model.peos[k];
    let p_sum = model.pgas[k] + model.prad[k];
    assert!(((peos - p_sum) / peos).abs() <= 1.0e-12);
    let t = model.t[k];
    let prad_expected = (CRAD * t * t * t * t) / 3.0;
    assert!(((model.prad[k] - prad_expected) / prad_expected).abs() <= 1.0e-12);
    let lhs_g1 =
        model.chi_rho[k] + model.chi_t[k] * model.gamma1[k] * model.grada[k];
    assert!(((lhs_g1 - model.gamma1[k]) / model.gamma1[k]).abs() <= 1.0e-10);
    let g3_minus_one = model.gamma1[k] * model.grada[k];
    assert!(
        ((model.gamma3[k] - 1.0 - g3_minus_one) / g3_minus_one).abs()
            <= 1.0e-10
    );
    let cp_minus_cv = model.cp[k] - model.cv[k];
    let mayer = (peos * model.chi_t[k] * model.chi_t[k])
        / (model.rho[k] * t * model.chi_rho[k]);
    assert!(((cp_minus_cv - mayer) / model.cp[k]).abs() <= 1.0e-10);
    let cs2 = model.csound[k] * model.csound[k];
    let cs2_id = (model.gamma1[k] * peos) / model.rho[k];
    assert!(((cs2 - cs2_id) / cs2_id).abs() <= 1.0e-12);
}

#[test]
fn do_eos_maxwell_thermodynamic_identities_hold() {
    let mut ideal = cached_zams_basic();
    ideal.restore_controls_snapshot("stage_1", "test_setup", None, None, Some(ideal_helm_only_eos_config()), None);
    ideal.lnd[0] = -15.0 * LN10;
    ideal.rho[0] = exp10(-15.0);
    ideal.ln_t[0] = 5.0 * LN10;
    ideal.t[0] = exp10(5.0);
    do_eos_for_cell(&mut ideal, 0).expect("pure Ideal EOS cell");
    assert!((ideal.eos_res[0][I_FRAC_IDEAL] - 1.0).abs() <= 1.0e-12);
    assert_exact_thermodynamic_identities(&ideal, 0);

    let mut skye = cached_zams_basic();
    skye.restore_controls_snapshot("stage_1", "test_setup", None, None, Some(ideal_helm_only_eos_config()), None);
    skye.override_eos_config_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.use_skye = true;
    }).unwrap();
    skye.lnd[0] = 6.5 * LN10;
    skye.rho[0] = exp10(6.5);
    skye.ln_t[0] = 6.5 * LN10;
    skye.t[0] = exp10(6.5);
    fill_zone_xa(&mut skye, 0, &[("c12", 0.5), ("o16", 0.5)]);
    do_eos_for_cell(&mut skye, 0).expect("pure Skye EOS cell");
    assert!((skye.eos_res[0][I_FRAC_SKYE] - 1.0).abs() <= 1.0e-12);
    assert_exact_thermodynamic_identities(&skye, 0);
}

#[test]
fn do_eos_zams_storage_identities_hold() {
    let mut model = cached_zams_basic();
    do_eos(&mut model).expect("do_eos on ZAMS");
    let nz = model.nz;
    for k in [0, nz / 2, nz - 1] {
        let peos = model.peos[k];
        let p_sum = model.pgas[k] + model.prad[k];
        assert!(((peos - p_sum) / peos).abs() <= 1.0e-12);
        let t = model.t[k];
        let prad_expected = (CRAD * t * t * t * t) / 3.0;
        assert!(
            ((model.prad[k] - prad_expected) / prad_expected).abs() <= 1.0e-12
        );
        let lhs_g1 = model.chi_rho[k]
            + model.chi_t[k] * model.gamma1[k] * model.grada[k];
        assert!(((lhs_g1 - model.gamma1[k]) / model.gamma1[k]).abs() <= 1.0e-6);
        let g3_minus_one = model.gamma1[k] * model.grada[k];
        assert!(
            ((model.gamma3[k] - 1.0 - g3_minus_one) / g3_minus_one).abs()
                <= 1.0e-6
        );
        let qq_expected =
            model.chi_t[k] / (model.rho[k] * t * model.chi_rho[k]);
        assert!(
            ((model.aux.qq[k] - qq_expected) / qq_expected).abs() <= 1.0e-12
        );
        let cs2 = model.csound[k] * model.csound[k];
        let cs2_id = (model.gamma1[k] * peos) / model.rho[k];
        assert!(((cs2 - cs2_id) / cs2_id).abs() <= 1.0e-12);
    }
}

#[test]
fn do_eos_linear_blend_mode_satisfies_maxwell_identities() {
    let mut model = cached_zams_basic();
    model.override_eos_config_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.linear_blend = true;
    }).unwrap();
    do_eos(&mut model).expect("do_eos with linear_blend=true");
    let k = model.nz / 2;
    let lhs =
        model.chi_rho[k] + model.chi_t[k] * model.gamma1[k] * model.grada[k];
    assert!(((lhs - model.gamma1[k]) / model.gamma1[k]).abs() <= 1.0e-6);
}

#[test]
fn do_eos_cms_pc_components_satisfy_pressure_blend_sum() {
    let mut model = cached_zams_basic();
    model.override_eos_config_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.use_cms = true;
        __cfg.use_pc = true;
    }).unwrap();
    let c = model.nz - 1;
    do_eos_for_cell(&mut model, c).expect("do_eos_for_cell with cms+pc");
    let frac_sum: f64 =
        model.eos_res[c][I_FRAC_HELM..=I_FRAC_IDEAL].iter().sum();
    assert!((frac_sum - 1.0).abs() <= 1.0e-12);
    let p_sum = model.pgas[c] + model.prad[c];
    assert!(((model.peos[c] - p_sum) / model.peos[c]).abs() <= 1.0e-12);
}

#[test]
fn eos_solve_pt_recovers_density_from_pressure_temperature() {
    let mut model = cached_zams_basic();
    let k = model.nz / 2;
    let sp = model.species;
    let xa = model.xa[k * sp..(k + 1) * sp].to_vec();
    let log_t = model.ln_t[k] / LN10;
    let log_rho = model.lnd[k] / LN10;
    let log_p = model.ln_peos[k] / LN10;
    let inv = solve_eos_given_pt(
        &model,
        k,
        &xa,
        log_t,
        log_p,
        log_rho - 0.05,
        1.0e-9,
        1.0e-9,
    )
    .expect("solve_eos_given_pt");
    let rho_rec = inv.linear_result;
    let t_k = model.t[k];
    let out =
        get_eos(&mut model, k, &xa, rho_rec, inv.log10_result, t_k, log_t)
            .expect("verify PT round trip");
    let p_rec = exp(out.res[I_LN_PGAS]) + model.prad[k];
    assert!(((log10(p_rec) - log_p) / log_p.abs()).abs() <= 1.0e-7);
}

#[test]
fn eos_solve_pgas_t_recovers_density_from_gas_pressure() {
    let model = cached_zams_basic();
    let k = model.nz / 2;
    let sp = model.species;
    let xa = &model.xa[k * sp..(k + 1) * sp];
    let log_t = model.ln_t[k] / LN10;
    let log_rho = model.lnd[k] / LN10;
    let log_pgas = model.ln_pgas[k] / LN10;
    let inv1 = solve_eos_given_pgas_t(
        &model,
        k,
        xa,
        log_t,
        log_pgas,
        log_rho + 0.05,
        1.0e-9,
        1.0e-9,
    )
    .expect("solve_eos_given_pgas_t");
    let inv2 = solve_eos_given_pgas_t_auto(
        &model, k, xa, log_t, log_pgas, 1.0e-9, 1.0e-9,
    )
    .expect("solve_eos_given_pgas_t_auto");
    assert!((inv1.eos.res[I_LN_PGAS] / LN10 - log_pgas).abs() <= 1.0e-7);
    assert!((inv2.eos.res[I_LN_PGAS] / LN10 - log_pgas).abs() <= 1.0e-7);
}

#[test]
fn eos_solve_de_recovers_temperature_at_fixed_density() {
    let model = cached_zams_basic();
    let k = model.nz / 2;
    let sp = model.species;
    let xa = &model.xa[k * sp..(k + 1) * sp];
    let log_rho = model.lnd[k] / LN10;
    let log_t = model.ln_t[k] / LN10;
    let log_e = model.ln_e[k] / LN10;
    let inv = solve_eos_given_de(
        &model,
        k,
        xa,
        log_rho,
        log_e,
        log_t - 0.04,
        1.0e-9,
        1.0e-9,
    )
    .expect("solve_eos_given_de");
    assert!((inv.log10_result - log_t).abs() <= 1.0e-6);
    assert!((inv.eos.res[I_LN_E] / LN10 - log_e).abs() <= 1.0e-7);
}

#[test]
fn eos_solve_dp_recovers_temperature_at_fixed_density() {
    let model = cached_zams_basic();
    let k = model.nz / 2;
    let sp = model.species;
    let xa = &model.xa[k * sp..(k + 1) * sp];
    let log_rho = model.lnd[k] / LN10;
    let log_t = model.ln_t[k] / LN10;
    let log_p = model.ln_peos[k] / LN10;
    let inv = solve_eos_given_dp(
        &model,
        k,
        xa,
        log_rho,
        log_p,
        log_t - 0.04,
        1.0e-9,
        1.0e-9,
    )
    .expect("solve_eos_given_dp");
    assert!((inv.log10_result - log_t).abs() <= 1.0e-6);
}

#[test]
fn eos_solve_ds_recovers_temperature_at_fixed_density() {
    let model = cached_zams_basic();
    let k = model.nz / 2;
    let sp = model.species;
    let xa = &model.xa[k * sp..(k + 1) * sp];
    let log_rho = model.lnd[k] / LN10;
    let log_t = model.ln_t[k] / LN10;
    let log_s = model.ln_s[k] / LN10;
    let inv = solve_eos_given_ds(
        &model,
        k,
        xa,
        log_rho,
        log_s,
        log_t - 0.04,
        1.0e-9,
        1.0e-9,
    )
    .expect("solve_eos_given_ds");
    assert!((inv.log10_result - log_t).abs() <= 1.0e-6);
    assert!((inv.eos.res[I_LN_S] / LN10 - log_s).abs() <= 1.0e-7);
}

#[test]
fn set_eos_with_mask_empty_range_leaves_state_unchanged() {
    let mut model = cached_zams_basic();
    let p0_before = model.ln_pgas[0];
    let mask = vec![true; model.nz];
    set_eos_with_mask(&mut model, 5, 2, &mask)
        .expect("empty range set_eos_with_mask returns Ok");
    assert_eq!(model.ln_pgas[0].to_bits(), p0_before.to_bits());
}

#[test]
fn micro_cache_eval_or_restore_latches_cleared_face_buffers() {
    let mut model = cached_zams_basic();
    let nz = model.nz;
    model.aux.csound_start.clear();
    model.aux.p_face_ad.clear();
    MicrophysicsCache::eval_or_restore(&mut model, true, true, false, false)
        .expect("eval_or_restore populates csound_start and p_face_ad");
    assert_eq!(model.aux.csound_start.len(), nz);
    assert_eq!(model.aux.p_face_ad.len(), nz);
    assert!(model.aux.csound_start[0] > 0.0);
}

#[test]
fn eos_zone_context_unknown_chem_id_returns_err() {
    assert!(EosZoneContext::new(&[999_999]).is_err());
}

#[test]
fn eos_zone_context_eval_cell_matches_get_eos() {
    let mut model = cached_zams_basic();
    let k = model.nz / 2;
    let sp = model.species;
    let xa = model.xa[k * sp..(k + 1) * sp].to_vec();
    let rho = model.rho[k];
    let log_rho = model.lnd[k] / LN10;
    let t = model.t[k];
    let log_t = model.ln_t[k] / LN10;
    let ctx = EosZoneContext::new(&model.chem_id).expect("EosZoneContext::new");
    let cfg = *model.eos_config;
    let fast = ctx
        .eval_cell(k, &xa, rho, log_rho, t, log_t, &cfg)
        .expect("ctx eval");
    let direct =
        get_eos(&mut model, k, &xa, rho, log_rho, t, log_t).expect("get_eos");
    assert!((fast.res[I_LN_PGAS] - direct.res[I_LN_PGAS]).abs() <= 1.0e-12);
    assert!((fast.res[I_LN_E] - direct.res[I_LN_E]).abs() <= 1.0e-12);
    assert!((fast.res[I_GAMMA1] - direct.res[I_GAMMA1]).abs() <= 1.0e-12);
}

#[test]
fn fix_d_eos_dxa_partials_zero_zones_returns_ok() {
    let mut model = cached_zams_basic();
    model.nz = 0;
    fix_d_eos_dxa_partials(&mut model).expect("zero zones early return Ok");
}

#[test]
fn fix_d_eos_dxa_partials_ideal_zero_xa_start_leaves_partials_untouched() {
    let mut model = cached_zams_basic();
    let nz = model.nz;
    let sp = model.species;
    model.override_controls_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.misc.fix_d_eos_dxa_partials = true;
    }).unwrap();
    fill_vec(&mut model.xa_start, nz * sp, 0.0);
    for row in &mut model.eos_res {
        row[I_FRAC_IDEAL] = 1.0;
    }
    fill_vec(&mut model.aux.dln_e_dxa_for_partials, nz * sp, 1.23);
    fill_vec(&mut model.aux.dln_peos_dxa_for_partials, nz * sp, 4.56);
    fix_d_eos_dxa_partials(&mut model)
        .expect("zero xa_start skips active list cleanly");
    assert!((model.aux.dln_e_dxa_for_partials[0] - 1.23).abs() <= 1.0e-12);
    assert!((model.aux.dln_peos_dxa_for_partials[0] - 4.56).abs() <= 1.0e-12);
}

#[test]
fn fix_d_eos_dxa_partials_ideal_zeroed_perturbed_xa_succeeds() {
    let mut model = cached_zams_basic();
    model.nz = 1;
    let sp = model.species;
    model.restore_controls_snapshot("stage_1", "test_setup", None, None, Some(ideal_helm_only_eos_config()), None);
    model.override_controls_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.misc.fix_d_eos_dxa_partials = true;
    }).unwrap();
    model.t[0] = 1.0e8;
    model.ln_t[0] = log(1.0e8);
    model.rho[0] = 1.0;
    model.lnd[0] = 0.0;
    model.eos_res.truncate(1);
    model.eos_res[0][I_FRAC_IDEAL] = 1.0;
    fill_vec(&mut model.xa_start, sp, 0.0);
    model.xa_start[0] = 1.0;
    fill_vec(&mut model.xa, sp, 0.0);
    fill_vec(&mut model.aux.dln_e_dxa_for_partials, sp, 2.0);
    fill_vec(&mut model.aux.dln_peos_dxa_for_partials, sp, 3.0);
    fix_d_eos_dxa_partials(&mut model)
        .expect("perturbed EOS failure falls back to zero partials");
    assert!(model.aux.dln_e_dxa_for_partials[0].abs() <= 1.0e-15);
    assert!(model.aux.dln_peos_dxa_for_partials[0].abs() <= 1.0e-15);
}

#[test]
fn do_phase_separation_step_crystallized_co_wd_exercises_fix_pgas() {
    let mut wd = build_crystallized_co_wd_model();
    assert!(wd.eos_res[0][I_PHASE] <= EOS_PHASE_BOUNDARY);
    assert!(wd.eos_res[wd.nz - 1][I_PHASE] > EOS_PHASE_BOUNDARY);
    let has_front = (1..wd.nz).any(|k| {
        wd.eos_res[k - 1][I_PHASE] <= EOS_PHASE_BOUNDARY
            && wd.eos_res[k][I_PHASE] > EOS_PHASE_BOUNDARY
    });
    assert!(has_front, "expected liquid-to-solid transition in WD grid");
    let c12_slot = wd.net_iso[chem_id_of("c12")].expect("c12 slot");
    let o16_slot = wd.net_iso[chem_id_of("o16")].expect("o16 slot");
    let sp = wd.species;
    do_phase_separation_step(&mut wd, 1.0e13)
        .expect("CO phase separation step succeeds");
    assert!(wd.aux.crystal_core_boundary_mass > 0.0);
    for k in 0..wd.nz {
        assert!(wd.aux.eps_phase_separation[k].is_finite());
        let sum_co = wd.xa[k * sp + c12_slot] + wd.xa[k * sp + o16_slot];
        assert!((sum_co - 1.0).abs() <= 1.0e-12);
    }
}

// =========================================================================
// Section C: Neutrino, opacity, tau, opacity factors & hooks (micro.rs)
// =========================================================================

#[test]
fn do_neu_inner_cleared_channels_resizes_buffers() {
    let mut model = cached_zams_basic();
    model.aux.nonnucneu_channels.clear();
    model.override_controls_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.non_nuc_neu_factor = 1.0;
    }).unwrap();
    do_neu_inner(&mut model).expect("do_neu_inner resizes channels");
    assert_eq!(model.aux.nonnucneu_channels.len(), model.nz);
}

#[test]
fn do_neu_zero_factor_zeroes_non_nuc_neu() {
    let mut model = cached_zams_basic();
    model.override_controls_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.non_nuc_neu_factor = 0.0;
    }).unwrap();
    do_neu(&mut model).expect("do_neu zero factor succeeds");
    assert!(model.non_nuc_neu.iter().all(|&v| v.abs() <= 1.0e-15));
}

#[test]
fn do_neu_other_neu_hook_scales_non_nuc_neu() {
    let mut model = cached_zams_basic();
    let core_k = model.nz - 1;
    model.override_controls_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.use_other_neu = true;
        __cfg.non_nuc_neu_factor = 2.0;
    }).unwrap();
    model.aux.other_neu =
        Some(OtherNeuHandle::new(ConstNeuHook { rate_val: 1.5e4 }));
    do_neu(&mut model).expect("do_neu with OtherNeuHandle");
    assert!((model.non_nuc_neu[core_k] - 3.0e4).abs() <= 1.0e-9);
    assert!(model.non_nuc_neu[0].abs() <= 1.0e-15);
}

#[test]
fn do_kap_zero_zones_default_opacity_returns_ok() {
    let mut model = cached_zams_basic();
    model.nz = 0;
    do_kap(&mut model).expect("do_kap on zero zones");
}

#[test]
fn do_kap_zero_zones_missing_other_kap_hook_returns_invalid_input() {
    let mut model = cached_zams_basic();
    model.nz = 0;
    model.override_controls_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.use_other_kap = true;
    }).unwrap();
    model.aux.other_kap_get = None;
    let err = do_kap(&mut model)
        .expect_err("use_other_kap without hook errors even for nz=0");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn do_kap_zero_zones_with_other_kap_hook_returns_ok() {
    let mut model = cached_zams_basic();
    model.nz = 0;
    model.override_controls_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.use_other_kap = true;
    }).unwrap();
    model.aux.other_kap_get = Some(OtherKapGetHandle::new(ConstantKapHook {
        kap: 1.0,
        dlnkap_dlnrho: 0.0,
        dlnkap_dlnt: 0.0,
        parallel: true,
    }));
    do_kap(&mut model).expect("do_kap use_other_kap with hook on nz=0");
}

#[test]
fn get_dtau1_zero_zones_returns_zero() {
    let mut model = cached_zams_basic();
    model.nz = 0;
    let dtau = get_dtau1(&model).expect("get_dtau1 nz=0");
    assert!(dtau.abs() <= 1.0e-15);
}

#[test]
fn get_tau_nan_opacity_with_report_ierr_returns_invalid_input() {
    let mut model = cached_zams_basic();
    model.override_controls_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.output.report_ierr = true;
    }).unwrap();
    model.opacity[0] = f64::NAN;
    let err =
        get_tau(&mut model).expect_err("NaN opacity with report_ierr fails");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn get_tau_nan_opacity_without_report_ierr_returns_micro_err() {
    let mut model = cached_zams_basic();
    model.override_controls_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.output.report_ierr = false;
    }).unwrap();
    model.opacity[0] = f64::NAN;
    let err = get_tau(&mut model).expect_err(
        "NaN opacity without report_ierr returns MicrophysicsError",
    );
    assert!(matches!(err, StarError::MicrophysicsError(_)));
}

#[test]
fn check_tau_with_report_ierr_nan_tau_returns_micro_err() {
    let mut model = cached_zams_basic();
    model.override_controls_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.output.report_ierr = true;
    }).unwrap();
    model.tau[0] = f64::NAN;
    let err = check_tau_with_report_ierr(&model)
        .expect_err("NaN tau rejected by check_tau_with_report_ierr");
    assert!(matches!(err, StarError::MicrophysicsError(_)));
}

#[test]
fn eval_kap_for_range_empty_range_returns_ok() {
    let mut model = cached_zams_basic();
    let k0_before = model.opacity[0];
    eval_kap_for_range(&mut model, 5, 2)
        .expect("empty eval_kap_for_range returns Ok");
    assert_eq!(model.opacity[0].to_bits(), k0_before.to_bits());
}

#[test]
fn eval_kap_for_range_cleared_kap_frac_resizes_buffers() {
    let mut model = cached_zams_basic();
    model.aux.kap_frac.clear();
    model.aux.kap_frac_op_mono.clear();
    eval_kap_for_range(&mut model, 0, 2)
        .expect("eval_kap_for_range resizes kap_frac buffers");
    assert_eq!(model.aux.kap_frac.len(), model.nz);
    assert_eq!(model.aux.kap_frac_op_mono.len(), model.nz);
}

#[test]
fn eval_kap_for_range_use_other_opacity_factor_short_vec_returns_err() {
    let mut model = cached_zams_basic();
    model.override_controls_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.use_other_opacity_factor = true;
    }).unwrap();
    model.aux.extra_opacity_factor.clear();
    assert!(eval_kap_for_range(&mut model, 0, 0).is_err());
}

#[test]
fn eval_kap_for_range_start_comp_short_xa_start_returns_err() {
    let mut model = cached_zams_basic();
    model.override_controls_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.use_starting_composition_for_kap = true;
    }).unwrap();
    model.xa_start.clear();
    assert!(eval_kap_for_range(&mut model, 0, 0).is_err());
}

#[test]
fn eval_kap_for_range_start_comp_bad_chem_id_returns_err() {
    let mut model = cached_zams_basic();
    model.override_controls_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.use_starting_composition_for_kap = true;
    }).unwrap();
    model.chem_id[0] = 999_999;
    assert!(eval_kap_for_range(&mut model, 0, 0).is_err());
}

#[test]
fn eval_kap_for_range_start_comp_short_zbar_start_returns_err() {
    let mut model = cached_zams_basic();
    model.override_controls_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.use_starting_composition_for_kap = true;
    }).unwrap();
    model.aux.zbar_start.clear();
    assert!(eval_kap_for_range(&mut model, 0, 0).is_err());
}

#[test]
fn eval_kap_for_range_start_comp_valid_uses_initial_composition() {
    let mut orig = cached_zams_basic();
    let k = orig.nz / 2;
    eval_kap_for_range(&mut orig, k, k).expect("baseline kap");
    let mut start_comp = orig.clone();
    start_comp.override_controls_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.use_starting_composition_for_kap = true;
    }).unwrap();
    fill_zone_xa(&mut start_comp, k, &[("o16", 1.0)]);
    eval_kap_for_range(&mut start_comp, k, k)
        .expect("use_starting_composition_for_kap uses xa_start");
    assert!((start_comp.opacity[k] - orig.opacity[k]).abs() <= 1.0e-12);
}

#[test]
fn eval_kap_for_range_hu_zero_beta_completes_cleanly() {
    let mut model = cached_zams_basic();
    model.aux.op_mono_factors = None;
    model.override_controls_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.op_mono = OpMonoControls {
        op_mono_method: String::from("hu"),
        low_logt_op_mono_full_off: 4.0,
        low_logt_op_mono_full_on: 4.5,
        high_logt_op_mono_full_on: 5.8,
        high_logt_op_mono_full_off: 6.3,
        ..OpMonoControls::default()
        };
    }).unwrap();
    let hot_k = (0..model.nz)
        .find(|&k| model.ln_t[k] / LN10 > 6.8)
        .expect("ZAMS core zone has logT > 6.8");
    eval_kap_for_range(&mut model, hot_k, hot_k)
        .expect("hu outside temperature window gives beta=0");
    assert!(model.aux.kap_frac_op_mono[hot_k].abs() <= 1.0e-15);
    assert!(model.opacity[hot_k] > 0.0);
}

#[test]
fn eval_kap_for_range_hu_set_op_mono_factors_err_propagates() {
    let mut model = cached_zams_basic();
    model.aux.op_mono_factors = None;
    model.override_controls_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.op_mono = hu_active_controls();
    }).unwrap();
    model.aux.set_op_mono_factors =
        Some(SetOpMonoFactorsHandle::new(ErrOpMonoFactorsHook));
    assert!(eval_kap_for_range(&mut model, 0, 0).is_err());
}

#[test]
fn eval_kap_for_range_hu_wrong_len_op_mono_factors_returns_err() {
    let mut model = cached_zams_basic();
    model.aux.op_mono_factors = None;
    model.override_controls_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.op_mono = hu_active_controls();
    }).unwrap();
    model.aux.set_op_mono_factors =
        Some(SetOpMonoFactorsHandle::new(WrongLenOpMonoFactorsHook));
    assert!(eval_kap_for_range(&mut model, 0, 0).is_err());
}

#[test]
fn eval_kap_for_range_invalid_carbon_mass_fraction_returns_err() {
    let mut model = cached_zams_basic();
    fill_zone_xa(&mut model, 0, &[("c12", 1.5)]);
    assert!(eval_kap_for_range(&mut model, 0, 0).is_err());
}

#[test]
fn eval_kap_for_range_other_kap_error_returns_micro_err() {
    let mut model = cached_zams_basic();
    model.override_controls_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.use_other_kap = true;
    }).unwrap();
    model.aux.other_kap_get = Some(OtherKapGetHandle::new(FailKapHook));
    let err = eval_kap_for_range(&mut model, 0, 0)
        .expect_err("other_kap_get error propagates");
    assert!(matches!(err, StarError::MicrophysicsError(_)));
}

#[test]
fn eval_kap_for_range_other_kap_nan_returns_micro_err() {
    let mut model = cached_zams_basic();
    model.override_controls_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.stop_for_bad_nums = false;
        __cfg.use_other_kap = true;
    }).unwrap();
    model.aux.other_kap_get = Some(OtherKapGetHandle::new(ConstantKapHook {
        kap: f64::NAN,
        dlnkap_dlnrho: 0.0,
        dlnkap_dlnt: 0.0,
        parallel: true,
    }));
    let err = eval_kap_for_range(&mut model, 0, 0).expect_err("NaN kap errors");
    assert!(matches!(err, StarError::MicrophysicsError(_)));
}

#[test]
fn eval_kap_for_range_other_kap_nan_stop_bad_nums_returns_invalid_input() {
    let mut model = cached_zams_basic();
    model.override_controls_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.stop_for_bad_nums = true;
        __cfg.use_other_kap = true;
    }).unwrap();
    model.aux.other_kap_get = Some(OtherKapGetHandle::new(ConstantKapHook {
        kap: f64::NAN,
        dlnkap_dlnrho: 0.0,
        dlnkap_dlnt: 0.0,
        parallel: true,
    }));
    let err = eval_kap_for_range(&mut model, 0, 0)
        .expect_err("NaN kap with stop_for_bad_nums returns InvalidInput");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn eval_kap_for_range_serial_other_kap_updates_all_zones() {
    let mut model = cached_zams_basic();
    model.override_controls_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.use_other_kap = true;
    }).unwrap();
    model.aux.other_kap_get = Some(OtherKapGetHandle::new(ConstantKapHook {
        kap: 2.5,
        dlnkap_dlnrho: 0.1,
        dlnkap_dlnt: -0.2,
        parallel: false,
    }));
    do_kap(&mut model).expect("serial other_kap runs all zones");
    for &kap in &model.opacity[..model.nz] {
        assert!((kap - 2.5).abs() <= 1.0e-12);
    }
}

#[test]
fn eval_kap_for_range_nan_opacity_factor_returns_micro_err() {
    let mut model = cached_zams_basic();
    model.override_controls_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.stop_for_bad_nums = false;
        __cfg.opacity_factor = f64::NAN;
    }).unwrap();
    let err = eval_kap_for_range(&mut model, 0, 0)
        .expect_err("NaN opacity_factor returns MicrophysicsError");
    assert!(matches!(err, StarError::MicrophysicsError(_)));
}

#[test]
fn eval_kap_for_range_nan_opacity_factor_stop_bad_nums_returns_invalid_input() {
    let mut model = cached_zams_basic();
    model.override_controls_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.stop_for_bad_nums = true;
        __cfg.opacity_factor = f64::NAN;
    }).unwrap();
    let err = eval_kap_for_range(&mut model, 0, 0)
        .expect_err("NaN opacity_factor stops with InvalidInput");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn eval_kap_for_range_simple_electron_scattering_matches_thomson() {
    let mut model = cached_zams_basic();
    model.override_controls_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.use_simple_es_for_kap = true;
        __cfg.opacity_factor = 1.0;
        __cfg.opacity_max = -1.0;
        __cfg.opacity_min = -1.0;
    }).unwrap();
    let k = model.nz / 2;
    eval_kap_for_range(&mut model, k, k).expect("simple electron scattering");
    let ih1 = model
        .chem_id
        .iter()
        .position(|&cid| cid == chem_id_of("h1"))
        .expect("h1 present");
    let xh = model.xa[k * model.species + ih1];
    let expected = 0.2 * (1.0 + xh);
    assert!((model.opacity[k] - expected).abs() <= 1.0e-12);
    assert!(model.d_opacity_dlnd[k].abs() <= 1.0e-15);
    assert!(model.d_opacity_dlnt[k].abs() <= 1.0e-15);
}

#[test]
fn eval_kap_for_range_opacity_max_clamps_high_kappa() {
    let mut model = cached_zams_basic();
    let k = model.nz / 2;
    model.override_controls_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.opacity_max = 1.0e-4;
    }).unwrap();
    eval_kap_for_range(&mut model, k, k).expect("opacity_max clamp");
    assert!((model.opacity[k] - 1.0e-4).abs() <= 1.0e-12);
    assert!(model.d_opacity_dlnd[k].abs() <= 1.0e-15);
    assert!(model.d_opacity_dlnt[k].abs() <= 1.0e-15);
}

#[test]
fn eval_kap_for_range_opacity_min_floors_low_kappa() {
    let mut model = cached_zams_basic();
    let c = model.nz - 1;
    model.override_controls_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.opacity_min = 1.0e5;
    }).unwrap();
    eval_kap_for_range(&mut model, c, c).expect("opacity_min floor");
    assert!((model.opacity[c] - 1.0e5).abs() <= 1.0e-8);
    assert!(model.d_opacity_dlnd[c].abs() <= 1.0e-15);
    assert!(model.d_opacity_dlnt[c].abs() <= 1.0e-15);
}

#[test]
fn eval_kap_for_range_kramers_regime_decreases_with_temperature() {
    let mut model = cached_zams_basic();
    for (k, log_t) in [(0_usize, 5.8_f64), (1_usize, 6.2_f64)] {
        model.lnd[k] = -2.0 * LN10;
        model.rho[k] = exp10(-2.0);
        model.ln_t[k] = log_t * LN10;
        model.t[k] = exp10(log_t);
        fill_zone_xa(
            &mut model,
            k,
            &[("h1", 0.70), ("he4", 0.28), ("o16", 0.02)],
        );
        do_eos_for_cell(&mut model, k).expect("eos at Kramers point");
    }
    eval_kap_for_range(&mut model, 0, 1).expect("eval_kap Kramers pair");
    assert!(model.opacity[1] < model.opacity[0]);
    assert!(model.d_opacity_dlnt[0] < 0.0);
}

#[test]
fn eval_kap_for_range_test_kap_partials_clears_accumulators() {
    let mut model = cached_zams_basic();
    model.override_controls_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.solver_test_kap_partials = true;
        __cfg.solver_test_partials_k = 1;
        __cfg.solver_test_partials_call_number = 0;
        __cfg.solver_test_partials_iter_number = 0;
    }).unwrap();
    model.solver_call_number = 0;
    model.aux.solver_iter = 0;
    model.aux.solver_test_partials_val = 42.0;
    model.aux.solver_test_partials_dval_dx = -7.0;
    eval_kap_for_range(&mut model, 0, 0).expect("test_kap_partials clears");
    assert!(model.aux.solver_test_partials_val.abs() <= 1.0e-15);
    assert!(model.aux.solver_test_partials_dval_dx.abs() <= 1.0e-15);
}

#[test]
fn eval_kap_for_range_extra_opacity_factor_hook_scales_result() {
    let mut base = cached_zams_basic();
    eval_kap_for_range(&mut base, 0, 0).expect("baseline kap");
    let mut scaled = base.clone();
    scaled.override_controls_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.use_other_opacity_factor = true;
    }).unwrap();
    scaled.aux.other_opacity_factor =
        Some(StarModelHookHandle::new(ScaleExtraOpacityHook {
            factor: 3.0,
        }));
    set_extra_opacity_factor(&mut scaled).expect("set_extra_opacity_factor");
    eval_kap_for_range(&mut scaled, 0, 0).expect("scaled kap");
    assert!((scaled.opacity[0] - 3.0 * base.opacity[0]).abs() <= 1.0e-12);
}

#[test]
fn set_extra_opacity_factor_rsp_ramp_interpolates_bounds() {
    let mut model = cached_zams_basic();
    model.override_controls_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.opacity_factor = 4.0;
        __cfg.rsp.min_logt_for_opacity_factor_off = 4.0;
        __cfg.rsp.min_logt_for_opacity_factor_on = 4.5;
        __cfg.rsp.max_logt_for_opacity_factor_on = 5.5;
        __cfg.rsp.max_logt_for_opacity_factor_off = 6.0;
    }).unwrap();
    for (k, log_t) in
        [(0_usize, 3.8_f64), (1, 4.25), (2, 5.0), (3, 5.75), (4, 6.2)]
    {
        model.lnd[k] = -7.0 * LN10;
        model.rho[k] = exp10(-7.0);
        model.ln_t[k] = log_t * LN10;
        model.t[k] = exp10(log_t);
        do_eos_for_cell(&mut model, k).expect("eos at ramp temperature");
    }
    eval_kap_for_range(&mut model, 0, 4).expect("rsp ramp opacity factors");
    let mut plain = model.clone();
    plain.override_controls_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.opacity_factor = 1.0;
    }).unwrap();
    eval_kap_for_range(&mut plain, 0, 4).expect("unscaled opacity");
    assert!((model.opacity[0] - plain.opacity[0]).abs() <= 1.0e-12);
    assert!(model.opacity[1] > plain.opacity[1]);
    assert!(model.opacity[1] < 4.0 * plain.opacity[1]);
    assert!((model.opacity[2] - 4.0 * plain.opacity[2]).abs() <= 1.0e-12);
    assert!(model.opacity[3] > plain.opacity[3]);
    assert!((model.opacity[4] - plain.opacity[4]).abs() <= 1.0e-12);
}

// =========================================================================
// Section D: micro::op_mono utilities, blends, guards & error paths
// =========================================================================

#[test]
fn frac_op_mono_narrow_high_blend_snaps_to_zero() {
    let c = OpMonoControls {
        op_mono_method: String::from("hu"),
        low_logt_op_mono_full_off: 4.0,
        low_logt_op_mono_full_on: 4.5,
        high_logt_op_mono_full_on: 6.0,
        high_logt_op_mono_full_off: 6.0 + 1.0e-12,
        ..OpMonoControls::default()
    };
    let beta = frac_op_mono(&c, 6.0 + 5.0e-13).expect("narrow high blend");
    assert!(beta.val.abs() <= 1.0e-15);
}

#[test]
fn frac_op_mono_narrow_low_blend_snaps_to_zero() {
    let c = OpMonoControls {
        op_mono_method: String::from("hu"),
        low_logt_op_mono_full_off: 5.0,
        low_logt_op_mono_full_on: 5.0 + 1.0e-12,
        high_logt_op_mono_full_on: 6.5,
        high_logt_op_mono_full_off: 7.0,
        ..OpMonoControls::default()
    };
    let beta = frac_op_mono(&c, 5.0 + 5.0e-13).expect("narrow low blend");
    assert!(beta.val.abs() <= 1.0e-15);
}

#[test]
fn op_mono_beta_for_cell_mombarg_outer_zones_returns_zero() {
    let c = mombarg_active_controls();
    for k in [0_usize, 1_usize] {
        let beta =
            op_mono_beta_for_cell(&c, k, 5.5).expect("mombarg outer cell beta");
        assert!(beta.val.abs() <= 1.0e-15);
    }
}

#[test]
fn fraction_of_op_mono_mombarg_outer_cell_returns_invalid_input() {
    let mut model = cached_zams_basic();
    model.override_controls_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.op_mono = mombarg_active_controls();
    }).unwrap();
    let err = fraction_of_op_mono(&model, 1)
        .expect_err("mombarg k=1 fraction_of_op_mono errors");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn check_get_kap_op_mono_hu_active_returns_err() {
    let c = hu_active_controls();
    assert!(check_get_kap_op_mono(&c, 3, 5.2).is_err());
}

#[test]
fn check_get_kap_op_mono_mombarg_active_returns_err() {
    let c = mombarg_active_controls();
    assert!(check_get_kap_op_mono(&c, 3, 5.5).is_err());
}

#[test]
fn check_get_kap_op_mono_nan_log_t_returns_invalid_input() {
    let c = hu_active_controls();
    let err = check_get_kap_op_mono(&c, 3, f64::NAN)
        .expect_err("NaN log_t produces beta=NaN and returns InvalidInput");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn get_kap_op_mono_zero_beta_returns_standard() {
    let c = hu_active_controls();
    let xa = [0.7, 0.28, 0.02];
    let species = [("h1", 1.008), ("he4", 4.003), ("o16", 15.999)];
    let z_a = [(1, 1), (2, 4), (8, 16)];
    let factors = [1.0, 1.0, 1.0];
    let cell = OpMonoCell {
        k: 3,
        log_rho: -2.0,
        log_t: 7.2,
        zbar: 1.5,
        xa: &xa,
        species: &species,
        z_and_a: &z_a,
        factors: &factors,
        use_other_kap: false,
    };
    let res = get_kap_op_mono(&c, &KapConfig::default(), &cell)
        .expect("beta=0 returns Standard");
    assert!(matches!(res, OpMonoKap::Standard));
}

#[test]
fn get_kap_op_mono_mombarg_outside_temp_window_returns_err() {
    let c = OpMonoControls {
        op_mono_method: String::from("mombarg"),
        low_logt_op_mono_full_off: 2.8,
        low_logt_op_mono_full_on: 3.0,
        high_logt_op_mono_full_on: 4.0,
        high_logt_op_mono_full_off: 4.2,
        ..OpMonoControls::default()
    };
    let xa = [0.7, 0.28, 0.02];
    let species = [("h1", 1.008), ("he4", 4.003), ("o16", 15.999)];
    let z_a = [(1, 1), (2, 4), (8, 16)];
    let factors = [1.0, 1.0, 1.0];
    let cell = OpMonoCell {
        k: 3,
        log_rho: -5.0,
        log_t: 3.2,
        zbar: 1.2,
        xa: &xa,
        species: &species,
        z_and_a: &z_a,
        factors: &factors,
        use_other_kap: false,
    };
    let err = get_kap_op_mono(&c, &KapConfig::default(), &cell)
        .expect_err("mombarg outside 3.5 < logT < 8 returns Err");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn get_kap_op_mono_mombarg_missing_master_grid_returns_err() {
    let c = mombarg_active_controls();
    let xa = [0.7, 0.28, 0.02];
    let species = [("h1", 1.008), ("he4", 4.003), ("o16", 15.999)];
    let z_a = [(1, 1), (2, 4), (8, 16)];
    let factors = [1.0, 1.0, 1.0];
    let cell = OpMonoCell {
        k: 3,
        log_rho: -3.0,
        log_t: 5.5,
        zbar: 1.4,
        xa: &xa,
        species: &species,
        z_and_a: &z_a,
        factors: &factors,
        use_other_kap: false,
    };
    let err = get_kap_op_mono(&c, &KapConfig::default(), &cell)
        .expect_err("missing master grid returns Err");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn get_kap_op_mono_hu_mismatched_z_table_len_returns_err() {
    let c = hu_active_controls();
    let xa = [0.7, 0.3];
    let species = [("h1", 1.008), ("he4", 4.003)];
    let z_a: [(i32, i32); 0] = [];
    let factors = [1.0, 1.0];
    let cell = OpMonoCell {
        k: 3,
        log_rho: -3.0,
        log_t: 5.2,
        zbar: 1.2,
        xa: &xa,
        species: &species,
        z_and_a: &z_a,
        factors: &factors,
        use_other_kap: false,
    };
    let err = get_kap_op_mono(&c, &KapConfig::default(), &cell)
        .expect_err("mismatched z_and_a returns InvalidInput");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn get_kap_op_mono_hu_all_below_min_x_returns_micro_err() {
    let mut c = hu_active_controls();
    c.op_mono_min_x_to_include = 1.0e-5;
    let xa = [1.0e-12, 1.0e-12];
    let species = [("h1", 1.008), ("he4", 4.003)];
    let z_a = [(1, 1), (2, 4)];
    let factors = [1.0, 1.0];
    let cell = OpMonoCell {
        k: 3,
        log_rho: -3.0,
        log_t: 5.2,
        zbar: 1.2,
        xa: &xa,
        species: &species,
        z_and_a: &z_a,
        factors: &factors,
        use_other_kap: false,
    };
    let err = get_kap_op_mono(&c, &KapConfig::default(), &cell)
        .expect_err("all mass fractions excluded gives MicrophysicsError");
    assert!(matches!(err, StarError::MicrophysicsError(_)));
}

#[test]
fn get_kap_op_mono_hu_missing_data_dir_returns_err() {
    let mut c = hu_active_controls();
    c.op_mono_data_path = String::new();
    let xa = [0.7, 0.3];
    let species = [("h1", 1.008), ("he4", 4.003)];
    let z_a = [(1, 1), (2, 4)];
    let factors = [1.0, 1.0];
    let cell = OpMonoCell {
        k: 3,
        log_rho: -3.0,
        log_t: 5.2,
        zbar: 1.2,
        xa: &xa,
        species: &species,
        z_and_a: &z_a,
        factors: &factors,
        use_other_kap: false,
    };
    assert!(get_kap_op_mono(&c, &KapConfig::default(), &cell).is_err());
}

#[test]
fn get_kap_op_mono_hu_malformed_index_returns_invalid_input() {
    let dir = TempDirGuard::new("bad_m01");
    dir.write_file("m01.index", "99 0 0 0\n");
    let mut c = hu_active_controls();
    c.op_mono_data_path = dir.root.to_string_lossy().into_owned();
    let xa = [0.7, 0.3];
    let species = [("h1", 1.008), ("he4", 4.003)];
    let z_a = [(1, 1), (2, 4)];
    let factors = [1.0, 1.0];
    let cell = OpMonoCell {
        k: 3,
        log_rho: -3.0,
        log_t: 5.2,
        zbar: 1.2,
        xa: &xa,
        species: &species,
        z_and_a: &z_a,
        factors: &factors,
        use_other_kap: false,
    };
    let err = get_kap_op_mono(&c, &KapConfig::default(), &cell)
        .expect_err("malformed m01.index fails cleanly via ierr_of");
    assert!(matches!(err, StarError::InvalidInput(_)));
    assert!(err.to_string().contains("load_op_mono_data"));
}

#[test]
fn blend_op_mono_matches_analytical_log_interpolation() {
    let beta = Ad2 {
        val: 0.35,
        d1val1: 0.0,
        d1val2: 0.8,
    };
    let lnkap_op = Ad2 {
        val: 2.1,
        d1val1: 0.4,
        d1val2: -1.3,
    };
    let kap_std = 3.2;
    let d_std_rho = 0.25;
    let d_std_t = -2.1;
    let (kap, d_rho, d_t) =
        blend_op_mono(beta, lnkap_op, kap_std, d_std_rho, d_std_t);
    let ln_std = log(kap_std);
    let ln_blend = beta.val * lnkap_op.val + (1.0 - beta.val) * ln_std;
    let exp_kap = exp(ln_blend);
    let exp_drho = beta.val * lnkap_op.d1val1 + (1.0 - beta.val) * d_std_rho;
    let exp_dt = beta.d1val2 * (lnkap_op.val - ln_std)
        + beta.val * lnkap_op.d1val2
        + (1.0 - beta.val) * d_std_t;
    assert!((kap - exp_kap).abs() <= 1.0e-12);
    assert!((d_rho - exp_drho).abs() <= 1.0e-12);
    assert!((d_t - exp_dt).abs() <= 1.0e-12);
}

#[test]
fn kap_fracs_unset_returns_sentinel_array() {
    let fracs = kap_fracs_unset();
    assert_eq!(fracs.len(), NUM_KAP_FRACS);
    assert!(fracs.iter().all(|&f| !f.is_finite() || f < -1.0e30));
}

#[test]
fn species_names_weights_valid_catalog_matches_entries() {
    let ids = [chem_id_of("h1"), chem_id_of("c12"), chem_id_of("fe56")];
    let info =
        species_names_and_weights(&ids).expect("valid species names/weights");
    assert_eq!(info.len(), 3);
    assert_eq!(info[0].0, "h1");
    assert_eq!(info[1].0, "c12");
    assert_eq!(info[2].0, "fe56");
    assert!(info[0].1 > 0.9 && info[2].1 > 55.0);
}

#[test]
fn species_names_weights_unknown_id_returns_invalid_input() {
    let err = species_names_and_weights(&[999_999])
        .expect_err("unknown id returns Err");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn species_z_a_valid_catalog_matches_charge_mass() {
    let ids = [chem_id_of("h1"), chem_id_of("he4"), chem_id_of("fe56")];
    let za = species_z_and_a(&ids).expect("valid Z and A");
    assert_eq!(za, vec![(1, 1), (2, 4), (26, 56)]);
}

#[test]
fn species_z_a_unknown_id_returns_invalid_input() {
    let err = species_z_and_a(&[999_999]).expect_err("unknown id errors");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn op_mono_may_be_active_mombarg_enabled_window_returns_true() {
    let c = mombarg_active_controls();
    assert!(op_mono_may_be_active(&c));
}

#[test]
fn op_mono_may_be_active_hu_half_disabled_returns_false() {
    let c = OpMonoControls {
        op_mono_method: String::from("hu"),
        high_logt_op_mono_full_off: 6.5,
        high_logt_op_mono_full_on: -1.0,
        ..OpMonoControls::default()
    };
    assert!(!op_mono_may_be_active(&c));
}

#[test]
fn prepare_op_mono_mombarg_disabled_window_succeeds() {
    let mut model = cached_zams_basic();
    model.override_controls_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.op_mono = OpMonoControls {
        op_mono_method: String::from("mombarg"),
        low_logt_op_mono_full_on: 5.0,
        high_logt_op_mono_full_on: 4.5,
        ..OpMonoControls::default()
        };
    }).unwrap();
    prepare_op_mono(&model).expect("disabled mombarg prepare_op_mono Ok");
}

#[test]
fn prepare_op_mono_unknown_method_skips_setup() {
    let mut model = cached_zams_basic();
    model.override_controls_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.op_mono.op_mono_method = String::from("unrecognized_method");
    }).unwrap();
    prepare_op_mono(&model).expect("unknown method skips setup cleanly");
}

#[test]
fn prepare_op_mono_mombarg_zero_zones_returns_ok() {
    let mut model = cached_zams_basic();
    model.override_controls_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.op_mono = mombarg_active_controls();
    }).unwrap();
    model.nz = 0;
    prepare_op_mono(&model).expect("nz=0 mombarg prepare_op_mono Ok");
}

#[test]
fn prepare_op_mono_mombarg_unknown_chem_id_returns_err() {
    let mut model = cached_zams_basic();
    model.override_controls_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.op_mono = mombarg_active_controls();
    }).unwrap();
    model.chem_id[0] = 999_999;
    assert!(prepare_op_mono(&model).is_err());
}

#[test]
fn prepare_op_mono_mombarg_missing_master_grid_file_returns_err() {
    let dir = TempDirGuard::new("missing_emesh");
    let mut model = cached_zams_basic();
    model.override_controls_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.op_mono = mombarg_active_controls();
        __cfg.op_mono.emesh_data_for_op_mono_path = dir
        .root
        .join("missing_emesh.txt")
        .to_string_lossy()
        .into_owned();
    }).unwrap();
    assert!(prepare_op_mono(&model).is_err());
}

#[test]
fn prepare_op_mono_mombarg_empty_master_grid_file_returns_err() {
    let dir = TempDirGuard::new("empty_emesh");
    let path = dir.write_file("emesh.txt", "");
    let mut model = cached_zams_basic();
    model.override_controls_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.op_mono = mombarg_active_controls();
        __cfg.op_mono.emesh_data_for_op_mono_path = path.to_string_lossy().into_owned();
    }).unwrap();
    assert!(prepare_op_mono(&model).is_err());
}

#[test]
fn setup_for_op_mono_hu_active_cell_reaches_loader() {
    let mut model = cached_zams_basic();
    model.override_controls_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.op_mono = hu_active_controls();
        __cfg.op_mono.op_mono_data_path = String::new();
    }).unwrap();
    assert!(prepare_kap(&model).is_err());
}

#[test]
fn setup_for_op_mono_hu_all_cells_inactive_returns_ok() {
    let mut model = cached_zams_basic();
    model.override_controls_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.op_mono = OpMonoControls {
        op_mono_method: String::from("hu"),
        low_logt_op_mono_full_off: 9.5,
        low_logt_op_mono_full_on: 9.7,
        high_logt_op_mono_full_on: 10.0,
        high_logt_op_mono_full_off: 10.2,
        ..OpMonoControls::default()
        };
    }).unwrap();
    setup_for_op_mono(&model, true)
        .expect("inactive cell temperature window returns Ok");
}

#[test]
fn setup_for_op_mono_check_if_need_false_attempts_load() {
    let mut model = cached_zams_basic();
    model.override_controls_with("test:cov4a2_micro_eos_kap_opmono", "test setup", |__cfg| {
        __cfg.op_mono = OpMonoControls {
        op_mono_method: String::from("hu"),
        op_mono_data_path: String::new(),
        ..OpMonoControls::default()
        };
    }).unwrap();
    assert!(setup_for_op_mono(&model, false).is_err());
}

#[test]
fn check_diffusion_op_mono_load_cold_hu_attempts_load() {
    let c = hu_active_controls();
    assert!(check_diffusion_op_mono_load(&c, 1.0e5, 1.0e7).is_err());
}

#[test]
fn check_diffusion_op_mono_load_hot_surface_returns_ok() {
    let c = hu_active_controls();
    check_diffusion_op_mono_load(&c, 2.0e7, 1.0e7)
        .expect("surface above max_t_for_radaccel skips op_mono load");
}

#[test]
fn calc_g_rad_not_ported_mombarg_returns_invalid_input() {
    let c = mombarg_active_controls();
    let err = calc_g_rad_not_ported(&c, 10);
    assert!(matches!(err, StarError::InvalidInput(_)));
    let msg = err.to_string();
    assert!(msg.contains(OP_MONO_NOT_PORTED));
    assert!(msg.contains("calc_g_rad_mombarg"));
}

#[test]
fn calc_g_rad_not_ported_hu_returns_invalid_input() {
    let c = hu_active_controls();
    let err = calc_g_rad_not_ported(&c, 10);
    assert!(matches!(err, StarError::InvalidInput(_)));
    let msg = err.to_string();
    assert!(msg.contains(OP_MONO_NOT_PORTED));
    assert!(msg.contains("calc_g_rad_hu"));
}

#[test]
fn calc_g_rad_not_ported_unknown_method_returns_invalid_input() {
    let c = OpMonoControls {
        op_mono_method: String::from("unknown_method"),
        ..OpMonoControls::default()
    };
    let err = calc_g_rad_not_ported(&c, 10);
    assert!(matches!(err, StarError::InvalidInput(_)));
    assert!(!err.to_string().contains(OP_MONO_NOT_PORTED));
}
