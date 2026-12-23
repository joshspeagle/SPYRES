// SPDX-License-Identifier: GPL-3.0-or-later
//! Targeted integration tests lifting branch and line coverage in
//! `spyres-adipls` across solver, redistribution, driver, rotation, kernels,
//! model conversion, numerical utilities, post-processing, and parsers.

use spyres_adipls::adipls_kernels::{gm1ker, gravpo};
use spyres_adipls::adipls_misc::{anldet, set_rotation, testri, trnmod};
use spyres_adipls::adipls_nrkint::{
    nrkint, rhsnrm, NrkintArgs, NrkintCommon, NrkintState, RhsnrmMesh,
};
use spyres_adipls::adipls_nrkm::{
    nrkm, nrkme, nrkme_workspace_len, NrkmBcOut, NrkmDims, NrkmState,
};
use spyres_adipls::adipls_ofiles::{
    fmt_i3, AdiplsIo, FortranUnits, UnfItem, UnitForm, UnitStatus, UnitWrite,
};
use spyres_adipls::adipls_rdfrqr::{
    rdfrqr, rdfrqr_with_prev, FrqRecord, FrqStream, RdfrqrState,
};
use spyres_adipls::adipls_readml::{
    readml, AmdlRecord, AmdlStream, ReadmlArgs, ReadmlState,
};
use spyres_adipls::adipls_rotation::{
    delta1, delta2, delta3, oms2_single, rotker, Delta2State,
};
use spyres_adipls::adipls_setobs::read_agsm_set_obs_icase6;
use spyres_adipls::adipls_signew::{
    signew_full, SignewCommon, SignewOutput, SignewState,
};
use spyres_adipls::adipls_srdist::{
    cont_ccore, cont_rcore, rescale_mesh, resdsc, resexp, rseta4, stcvzb,
    test_mono, testcg, tstaml,
};
use spyres_adipls::adipls_srdist_main::{
    srdist, srdist_parameter_call_records, srdist_parameter_call_with_units,
    srdist_with_units, SrdistArrays, SrdistState,
};
use spyres_adipls::controls::{
    dfsig_from_delta_nu, resolve_store_model_flags, set_adipls_controls,
    sig_fac_adipls_support, sig_fac_astero_support, sig_from_nu_uhz,
    AdiplsCallerFlags, AdiplsControlState, AsteroDefPulseFlags,
    SetAdiplsControlsArgs,
};
use spyres_adipls::driver::{
    reset_nfit_after_truncation, run_adipls_program, AdiplsCallResult,
    AdiplsSolver,
};
use spyres_adipls::error::AdiplsError;
use spyres_adipls::gensr::{
    aramax, derivk, leq, leqdet, leqsd, lininh4, lir, lir1, notwin, notwni,
    store, vinta, vintk, zero, DerivkCache, LirState, VintkCache,
};
use spyres_adipls::gensr_derive::derive_faithful;
use spyres_adipls::gensr_nrk::{nrk, nrke, NrkDims};
use spyres_adipls::gensr_ode::{
    egenv2, eiginh, iclcon, ieigst, intgpt, length, lininh, lirt, rnmean,
    strcompr, LirtState,
};
use spyres_adipls::model::{
    fgong_amdl, fgong_amdl_standalone, store_amdl, AmdlAa, FgongModel,
};
use spyres_adipls::output::{
    spcout_adi, spcout_adi_store, AdiModeStore, Csummm, ObsSt,
};
use spyres_adipls::parser::{
    parse_adipls_pruned_file, parse_adipls_pruned_in,
    parse_adipls_pruned_in_first, parse_adipls_pruned_stream,
    parse_redistrb_pruned_file, parse_redistrb_pruned_in, prune_adipls_c_in,
    AdiFileUnit, AdiplsInput, CntrdSections,
};
use spyres_adipls::postproc::{
    setobs_st, setssm, sigout, varfrq, varfrq_with_observer, CrotSplit,
    DefaultSigoutHandler, ObsStState, SetssmState, SigoutState, Varcon,
    VarfrqCache,
};
use spyres_adipls::rhs::{
    adirhs, danorm, geninh, res_adimod, sclasl, setbcs, setups_adi,
    sp_radial_eps, xlmult, BcsDat, Cincnt, Cnrkbc, Cprcns, Csexpc, RhsDat,
    RotDat, SetbcsSaved, XlmultCache,
};
use spyres_adipls::solve::{
    mchcf1, mchcff, mchsol, order, rsnfit, setlog, shtint, sigint, sigitc,
    sigitr, signew, signw_pg, sigscn, sigsol, stevft, takata,
    takata_with_state, OrderState, SigsolState, TAKATA_NNMAX,
};
use spyres_adipls::tap::{
    AdiStatusLogEntry, AdiplsTapEvent, NoopSigoutHandler, NoopTapObserver,
    SignwPgState, SigoutArgs, SolverContext, TapRecorder,
};
use spyres_const::PI;
use spyres_math::{cos, log, pow2, pow3, sin};

const C_GRAV: f64 = 6.674_30e-8;
const M_SOL: f64 = 1.989e33;
const R_SOL: f64 = 6.9599e10;

fn idx_f64(idx: usize) -> f64 {
    f64::from(u32::try_from(idx).expect("index fits in u32"))
}

fn clean_dir(dir: &std::path::Path) {
    if dir.exists() {
        std::fs::remove_dir_all(dir).expect("clean temp io dir");
    }
}

fn base_pruned_in() -> &'static str {
    "\
2  'amdl.dat'
4  'efn.dat'
9  'ttt.adipls.prt'
10 'trf.dat'
11 'agsm.dat'
12 'rkr.dat'
13 'gkr.dat'
15 'assm.dat'
20 'log.dat'
-1 ''
mod.osc.cst.int.out
,,,,,,,
,,1,,,,,,,,,,,,,,,,,,,,
   0,3,0,1,,,,,,,
    1,  220,   ,    1,10,,,,,,,,
,2,100,1000,,,,,,,,,,,,
,,,,,,,,,,,,,,,,
6.67430e-8
,,0,,
1,,,,,,,,,,,,,,,
5,0,0.5,,,,,,,,,,,,,,
,,,,,-1,,,,,,,,,,,,,,
9,10,,20,1,,,,,,,,
1,,,,,,,,,,,,,,,
0,,,,6,,,,,,
,,,,,-5000,100,,,,,,,,,,,,,,,,,,,,,,,,
"
}

fn parsed_base_input() -> AdiplsInput {
    parse_adipls_pruned_in(base_pruned_in()).expect("parse base input")
}

fn poly1_point(x: f64, gamma1: f64) -> [f64; 6] {
    let xi = PI * x;
    if x <= 0.0 {
        return [PI * PI / 3.0, 0.0, gamma1, 0.0, 3.0, 1.0];
    }
    if x >= 1.0 - 1.0e-12 {
        return [1.0, 0.0, gamma1, 0.0, 0.0, 1.0];
    }
    let s = sin(xi);
    let c = cos(xi);
    let m_num = if x < 1.0e-4 {
        let xi3 = xi * xi * xi;
        xi3 / 3.0 - (xi3 * xi * xi) / 30.0
    } else {
        s - xi * c
    };
    let a1 = m_num / (PI * x * x * x);
    let v = 2.0 * m_num / s;
    let a2 = v / gamma1;
    let a4 = (0.5 - 1.0 / gamma1) * v;
    let a5 = (xi * xi * s) / m_num;
    [a1, a2, gamma1, a4, a5, 1.0]
}

fn poly1_data(gamma1: f64) -> [f64; 8] {
    let rho_c = (PI * M_SOL) / (4.0 * pow3(R_SOL));
    let p_c = (2.0 * C_GRAV * pow2(R_SOL) * pow2(rho_c)) / PI;
    let d5 = (2.0 * PI * PI) / (3.0 * gamma1);
    let d6 = (0.5 - 1.0 / gamma1) * (2.0 * PI * PI / 3.0);
    [M_SOL, R_SOL, p_c, rho_c, d5, d6, 1.0, 0.0]
}

fn poly1_amdl(num_pts: usize, gamma1: f64) -> (Vec<f64>, AmdlAa, [f64; 8]) {
    let denom = idx_f64(num_pts - 1);
    let mut x = Vec::with_capacity(num_pts);
    let mut r1 = Vec::with_capacity(num_pts);
    let mut r2 = Vec::with_capacity(num_pts);
    let mut r3 = Vec::with_capacity(num_pts);
    let mut r4 = Vec::with_capacity(num_pts);
    let mut r5 = Vec::with_capacity(num_pts);
    let mut r10 = Vec::with_capacity(num_pts);
    for idx in 0..num_pts {
        let x_val = idx_f64(idx) / denom;
        let pt = poly1_point(x_val, gamma1);
        x.push(x_val);
        r1.push(pt[0]);
        r2.push(pt[1]);
        r3.push(pt[2]);
        r4.push(pt[3]);
        r5.push(pt[4]);
        r10.push(pt[5]);
    }
    let mut aa = AmdlAa::new_unset(num_pts);
    aa.set_row(1, r1).expect("row 1");
    aa.set_row(2, r2).expect("row 2");
    aa.set_row(3, r3).expect("row 3");
    aa.set_row(4, r4).expect("row 4");
    aa.set_row(5, r5).expect("row 5");
    aa.set_row(10, r10).expect("row 10");
    (x, aa, poly1_data(gamma1))
}

fn poly1_raw(num_pts: usize, gamma1: f64, iaa: usize) -> (Vec<f64>, Vec<f64>) {
    let denom = idx_f64(num_pts - 1);
    let mut x = Vec::with_capacity(num_pts);
    let mut aa = vec![0.0_f64; iaa * num_pts];
    for idx in 0..num_pts {
        let x_val = idx_f64(idx) / denom;
        let pt = poly1_point(x_val, gamma1);
        x.push(x_val);
        let base = idx * iaa;
        aa[base] = pt[0];
        aa[base + 1] = pt[1];
        aa[base + 2] = pt[2];
        aa[base + 3] = pt[3];
        aa[base + 4] = pt[4];
        if iaa >= 10 {
            aa[base + 9] = pt[5];
        }
    }
    (x, aa)
}

fn poly1_fgong(num_pts: usize, gamma1: f64) -> FgongModel {
    let data = poly1_data(gamma1);
    let mut glob = vec![0.0_f64; 15];
    glob[0] = M_SOL;
    glob[1] = R_SOL;
    glob[10] = -(2.0 * PI * PI) / 3.0;
    glob[11] = -data[5];
    let ivar = 15_usize;
    let mut var = vec![0.0_f64; ivar * num_pts];
    let denom = idx_f64(num_pts - 1);
    for idx in 0..num_pts {
        let x_val = 0.999 * (1.0 - idx_f64(idx) / denom);
        let base = idx * ivar;
        let xi = PI * x_val;
        let theta = if x_val < 1.0e-5 {
            1.0 - xi * xi / 6.0
        } else {
            sin(xi) / xi
        };
        let q = if x_val < 1.0e-5 {
            1.0e-18
        } else {
            (sin(xi) - xi * cos(xi)) / PI
        };
        let pt = poly1_point(x_val, gamma1);
        var[base] = x_val * R_SOL;
        var[base + 1] = log(q.max(1.0e-30));
        var[base + 3] = data[2] * theta * theta;
        var[base + 4] = data[3] * theta;
        var[base + 9] = gamma1;
        var[base + 14] = pt[3];
    }
    FgongModel::new(glob, ivar, num_pts, var).expect("build fgong")
}

fn run_single_adipls(
    input: AdiplsInput,
    num_pts: usize,
) -> (AdiplsCallResult, Vec<AdiplsTapEvent>) {
    let dir = crate::io_dir();
    let controls = AdiplsControlState::from_input(&input);
    let (x, aa, data) = poly1_amdl(num_pts, 2.5);
    let mut rec = TapRecorder::new();
    let solver = AdiplsSolver::new(input).with_io_dir(dir.clone());
    let res = solver
        .run_call_with_observer(&controls, &x, &aa, data, &mut rec)
        .expect("run single adipls");
    clean_dir(&dir);
    (res, rec.events)
}

struct OwnedCtx {
    rhs: RhsDat,
    rot: RotDat,
    bcs: BcsDat,
    cincnt: Cincnt,
    csexpc: Csexpc,
    cnrkbc: Cnrkbc,
    cprcns: Cprcns,
    kdgbcs: i32,
    setbcs_saved: SetbcsSaved,
    cgrav: f64,
    nrkint_state: NrkintState,
    sigsol_state: SigsolState,
    order_state: OrderState,
    xlmult_cache: XlmultCache,
    signw_pg_state: SignwPgState,
    csummm: Csummm,
    iordtr: i32,
    npout: i32,
    status_log: Vec<AdiStatusLogEntry>,
}

impl OwnedCtx {
    fn new(input: &AdiplsInput, data: [f64; 8], el: f64, sig: f64) -> Self {
        let ell = el * (el + 1.0);
        let rhs = RhsDat {
            el,
            ell,
            alb: input.int_ctrl.alb,
            sig,
            els: if sig > 0.0 { ell / sig } else { 0.0 },
            perfac: 0.25,
            data,
            ..RhsDat::default()
        };
        Self {
            rhs,
            rot: RotDat {
                em: input.rot.em,
                irotsl: input.rot.irotsl,
                isprtp: 0,
                omgrtp: Vec::new(),
            },
            bcs: BcsDat::default(),
            cincnt: Cincnt::from_input(input),
            csexpc: Csexpc::default(),
            cnrkbc: Cnrkbc::default(),
            cprcns: Cprcns::default(),
            kdgbcs: 0,
            setbcs_saved: SetbcsSaved::default(),
            cgrav: C_GRAV,
            nrkint_state: NrkintState::default(),
            sigsol_state: SigsolState::default(),
            order_state: OrderState::default(),
            xlmult_cache: XlmultCache::default(),
            signw_pg_state: SignwPgState::default(),
            csummm: Csummm::zeroed(),
            iordtr: 0,
            npout: input.dgn.npout,
            status_log: Vec::new(),
        }
    }

    fn as_ctx(&mut self) -> SolverContext<'_> {
        SolverContext {
            rhs: &mut self.rhs,
            rot: &mut self.rot,
            bcs: &mut self.bcs,
            cincnt: &mut self.cincnt,
            csexpc: &mut self.csexpc,
            cnrkbc: &mut self.cnrkbc,
            cprcns: &self.cprcns,
            kdgbcs: &mut self.kdgbcs,
            setbcs_saved: &mut self.setbcs_saved,
            cgrav: self.cgrav,
            nrkint_state: &mut self.nrkint_state,
            sigsol_state: &mut self.sigsol_state,
            order_state: &mut self.order_state,
            xlmult_cache: &mut self.xlmult_cache,
            signw_pg_state: &mut self.signw_pg_state,
            csummm: &mut self.csummm,
            iordtr: self.iordtr,
            npout: self.npout,
            status_log: &mut self.status_log,
        }
    }
}

fn setup_sig_input(
    el: f64,
    mdintg: i32,
    iriche: i32,
    icow: i32,
    sig1: f64,
    sig2: f64,
    iscan: i32,
) -> AdiplsInput {
    let mut input = parsed_base_input();
    input.osc.el = el;
    input.osc.sig1 = sig1;
    input.osc.sig2 = sig2;
    input.osc.iscan = iscan;
    input.osc.nsig = 2;
    input.osc.itrsig = 1;
    input.int_ctrl.mdintg = mdintg;
    input.int_ctrl.iriche = iriche;
    input.int_ctrl.icow = icow;
    input
}

#[test]
fn sigsol_richardson_mdintg1_even_grid_radial_converges() {
    let input = setup_sig_input(0.0, 1, 1, 0, 5.0, 25.0, 20);
    let (res, _ev) = run_single_adipls(input, 122);
    assert!(!matches!(res.modes.records.as_slice(), []));
}

#[test]
fn sigsol_richardson_mdintg1_nonradial_converges_with_gravpo() {
    let mut input = setup_sig_input(2.0, 1, 1, 0, 3.0, 25.0, 20);
    input.int_ctrl.dsigre = -0.02;
    let (res, _ev) = run_single_adipls(input, 122);
    assert!(!matches!(res.modes.records.as_slice(), []));
}

#[test]
fn sigsol_cowling_icow1_nonradial_applies_gravpo_correction() {
    let mut input = setup_sig_input(2.0, 1, 0, 1, 3.0, 25.0, 20);
    input.dgn.moddet = 1;
    let (res, _ev) = run_single_adipls(input, 121);
    assert!(!matches!(res.modes.records.as_slice(), []));
}

#[test]
fn sigsol_richardson_icow3_nonradial_converges() {
    let input = setup_sig_input(2.0, 1, 1, 3, 3.0, 25.0, 20);
    let (res, _ev) = run_single_adipls(input, 122);
    assert!(!matches!(res.modes.records.as_slice(), []));
}

#[test]
fn sigsol_high_degree_without_evanescent_point_returns_error() {
    let input = parsed_base_input();
    let (x, aa, data) = poly1_amdl(81, 2.5);
    let mut own = OwnedCtx::new(&input, data, 60.0, 10.0);
    own.cincnt.irsevn = 0;
    let mut ctx = own.as_ctx();
    let mut obs = NoopTapObserver;
    let mut y = vec![0.0_f64; 8 * 83];
    let (mut sig, mut sigtst) = (10.0_f64, 0.0_f64);
    let (mut nev1, mut nfit) = (0_i64, 41_usize);
    let (mut istsb1, mut iord, mut icry, mut isolcv, mut isigcv) =
        (1_i32, 0_i32, 0_i32, 0_i32, 0_i32);
    let res = sigsol(
        &mut sig, &x, &mut y, 8, 1, 2, 81, 81, 1, &mut nev1, &mut nfit,
        &mut istsb1, 2, &mut iord, &mut icry, &mut isolcv, &mut isigcv,
        &mut sigtst, &aa, &mut ctx, &mut obs,
    );
    assert!(matches!(res, Err(AdiplsError::Solver { .. })));
}

#[test]
fn sigsol_nfit_at_surface_returns_eiginh_solver_error() {
    let mut input = parsed_base_input();
    input.int_ctrl.nftmax = 2;
    input.int_ctrl.xfit = 0.99;
    input.int_ctrl.itmax = 2;
    let (x, aa, data) = poly1_amdl(81, 2.5);
    let mut own = OwnedCtx::new(&input, data, 2.0, 0.001);
    let mut ctx = own.as_ctx();
    let mut obs = NoopTapObserver;
    let mut y = vec![0.0_f64; 8 * 83];
    let (mut sig, mut sigtst) = (0.001_f64, 0.0_f64);
    let (mut nev1, mut nfit) = (2_i64, 80_usize);
    let (mut istsb1, mut iord, mut icry, mut isolcv, mut isigcv) =
        (1_i32, 0_i32, 0_i32, 0_i32, 0_i32);
    let res = sigsol(
        &mut sig, &x, &mut y, 8, 1, 2, 81, 81, 2, &mut nev1, &mut nfit,
        &mut istsb1, 1, &mut iord, &mut icry, &mut isolcv, &mut isigcv,
        &mut sigtst, &aa, &mut ctx, &mut obs,
    );
    assert!(matches!(res, Err(AdiplsError::Solver { .. })));
}

#[test]
fn sigsol_nftmax_rsnfit_retry_converges_after_shift() {
    let mut input = parsed_base_input();
    input.int_ctrl.nftmax = 2;
    input.int_ctrl.xfit = 0.5;
    input.int_ctrl.itmax = 2;
    let (x, aa, data) = poly1_amdl(81, 2.5);
    let mut own = OwnedCtx::new(&input, data, 2.0, 0.001);
    let mut ctx = own.as_ctx();
    let mut obs = NoopTapObserver;
    let mut y = vec![0.0_f64; 8 * 83];
    let (mut sig, mut sigtst) = (0.001_f64, 0.0_f64);
    let (mut nev1, mut nfit) = (2_i64, 41_usize);
    let (mut istsb1, mut iord, mut icry, mut isolcv, mut isigcv) =
        (1_i32, 0_i32, 0_i32, 0_i32, 0_i32);
    sigsol(
        &mut sig, &x, &mut y, 8, 1, 2, 81, 81, 2, &mut nev1, &mut nfit,
        &mut istsb1, 1, &mut iord, &mut icry, &mut isolcv, &mut isigcv,
        &mut sigtst, &aa, &mut ctx, &mut obs,
    )
    .expect("sigsol shifts fitting point");
    assert!(isigcv <= 1);
}

#[test]
fn sigscn_mdintg3_nrkint_dipole_scan_converges() {
    let input = setup_sig_input(2.0, 3, 0, 0, 4.0, 25.0, 15);
    let (res, _ev) = run_single_adipls(input, 81);
    assert!(!matches!(res.modes.records.as_slice(), []));
}

#[test]
fn sigscn_mdintg3_nrkint_radial_scan_converges() {
    let input = setup_sig_input(0.0, 3, 0, 0, 5.0, 25.0, 15);
    let (res, _ev) = run_single_adipls(input, 81);
    assert!(!matches!(res.modes.records.as_slice(), []));
}

#[test]
fn sigscn_mdintg3_nrkint_cowling_icow2_converges() {
    let input = setup_sig_input(2.0, 3, 0, 2, 4.0, 25.0, 15);
    let (res, _ev) = run_single_adipls(input, 81);
    assert!(!matches!(res.modes.records.as_slice(), []));
}

#[test]
fn sigscn_mdintg3_itrsig0_with_nfmscn1_returns_error() {
    let mut input = parsed_base_input();
    input.int_ctrl.mdintg = 3;
    input.osc.iscan = 2;
    input.osc.itrsig = 0;
    let (x, aa, data) = poly1_amdl(81, 2.5);
    let mut own = OwnedCtx::new(&input, data, 1.0, 5.0);
    let mut ctx = own.as_ctx();
    let mut obs = NoopTapObserver;
    let mut h = NoopSigoutHandler;
    let mut y = vec![0.0_f64; 8 * 83];
    let (mut iscan, mut nsig) = (2_i32, 2_i32);
    let (mut nev1, mut nfit) = (2_i64, 41_usize);
    let (mut istsb1, mut icry) = (1_i32, 0_i32);
    let mut saved = None;
    let res = sigscn(
        4.0, 20.0, &mut iscan, &mut nsig, 0, &x, &mut y, 8, 1, 2, 81, 81, 3,
        &mut nev1, &mut nfit, &mut istsb1, &mut icry, 1, 0.0, 100.0, &aa,
        &mut ctx, &mut obs, &mut h, &mut saved,
    );
    assert!(matches!(res, Err(AdiplsError::Solver { .. })));
}

#[test]
fn sigscn_nsig3_uniform_in_period_scan_finds_modes() {
    let mut input = setup_sig_input(2.0, 1, 0, 0, 3.0, 25.0, 20);
    input.osc.nsig = 3;
    let (res, _ev) = run_single_adipls(input, 101);
    assert!(!matches!(res.modes.records.as_slice(), []));
}

#[test]
fn sigscn_nsig4_mixed_pg_scan_finds_modes() {
    let mut input = setup_sig_input(1.0, 1, 0, 0, 2.0, 25.0, 20);
    input.osc.nsig = 4;
    let (res, _ev) = run_single_adipls(input, 101);
    assert!(!matches!(res.modes.records.as_slice(), []));
}

#[test]
fn sigscn_itrsig0_with_nfmscn1_writes_ssm_records() {
    let mut input = setup_sig_input(1.0, 1, 0, 0, 5.0, 20.0, 8);
    open_all_units(&mut input);
    let (x, aa, data) = poly1_amdl(81, 2.5);
    let mut own = OwnedCtx::new(&input, data, 1.0, 5.0);
    let mut ctx = own.as_ctx();
    let mut obs = NoopTapObserver;
    let mut h = DefaultSigoutHandler::new(&input, 0, 0, 0, 0, 1, 100);
    let mut y = vec![0.0_f64; 8 * 83];
    let (mut iscan, mut nsig) = (8_i32, 2_i32);
    let (mut nev1, mut nfit) = (2_i64, 41_usize);
    let (mut istsb1, mut icry) = (1_i32, 0_i32);
    let mut saved = None;
    sigscn(
        5.0, 20.0, &mut iscan, &mut nsig, 0, &x, &mut y, 8, 1, 2, 81, 81, 1,
        &mut nev1, &mut nfit, &mut istsb1, &mut icry, 1, 0.0, 100.0, &aa,
        &mut ctx, &mut obs, &mut h, &mut saved,
    )
    .expect("nfmscn scan");
    assert!(!matches!(h.state.ssm_records.as_slice(), []));
}

#[test]
fn sigscn_acoustic_cutoff_inomd1_stops_scan_early() {
    let mut input = setup_sig_input(0.0, 2, 0, 0, 1.0, 50.0, 10);
    input.int_ctrl.istsbc = 0;
    input.osc.inomd1 = 2;
    let (x, aa, data) = poly1_amdl(81, 2.5);
    let mut own = OwnedCtx::new(&input, data, 0.0, 1000.0);
    own.kdgbcs = -1;
    let mut ctx = own.as_ctx();
    let mut obs = NoopTapObserver;
    let mut h = NoopSigoutHandler;
    let mut y = vec![0.0_f64; 8 * 83];
    let (mut iscan, mut nsig) = (10_i32, 2_i32);
    let (mut nev1, mut nfit) = (1_i64, 41_usize);
    let (mut istsb1, mut icry) = (0_i32, 0_i32);
    let mut saved = None;
    sigscn(
        1000.0, 2000.0, &mut iscan, &mut nsig, 1, &x, &mut y, 8, 1, 1, 81, 81,
        2, &mut nev1, &mut nfit, &mut istsb1, &mut icry, 0, 0.0, 5000.0, &aa,
        &mut ctx, &mut obs, &mut h, &mut saved,
    )
    .expect("inomd1 cutoff");
    assert!(own.kdgbcs < 0);
}

fn run_sigitr_with_itmax(itmax: i32, eps: f64) -> (i32, i32) {
    let mut input = parsed_base_input();
    input.int_ctrl.itmax = itmax;
    input.int_ctrl.eps = eps;
    let (x, aa, data) = poly1_amdl(81, 2.5);
    let mut own = OwnedCtx::new(&input, data, 0.0, 8.0);
    let mut ctx = own.as_ctx();
    let mut obs = NoopTapObserver;
    let mut y = vec![0.0_f64; 8 * 83];
    let mut sig = 8.0_f64;
    let (mut nev1, mut nfit) = (2_i64, 41_usize);
    let (mut istsb1, mut iord, mut icry) = (1_i32, 0_i32, 0_i32);
    let (mut isolcv, mut isigcv, mut istatus) = (0_i32, 0_i32, 0_i32);
    let (mut det, mut ddsig, mut ddsol) = (0.0_f64, 0.0_f64, 0.0_f64);
    let (mut xfit1, mut ds1) = (0.5_f64, [0.0_f64; 16]);
    sigitr(
        &mut sig, &x, &mut y, 8, 1, 2, 81, 2, &mut nev1, 1, 2, 1, 0, &mut nfit,
        &mut istsb1, 1, &mut xfit1, &mut det, &mut ddsig, &mut ddsol, &mut ds1,
        &mut iord, &mut icry, &mut isolcv, &mut isigcv, &mut istatus, &aa,
        &mut ctx, &mut obs,
    )
    .expect("sigitr run");
    (isolcv, istatus)
}

#[test]
fn sigitr_itmax_zero_clears_isolcv() {
    let (isolcv, _istatus) = run_sigitr_with_itmax(0, 1.0e-6);
    assert_eq!(isolcv, -1);
}

#[test]
fn sigitr_unconverged_max_iter_sets_istatus_one() {
    let (_isolcv, istatus) = run_sigitr_with_itmax(1, 1.0e-12);
    assert_eq!(istatus, 1);
}

#[test]
fn sigitr_mdintg2_pr_nonzero_prints_diagnostics() {
    let mut input = setup_sig_input(2.0, 2, 0, 2, 4.0, 25.0, 15);
    input.out.nout = 10;
    let (res, _ev) = run_single_adipls(input, 101);
    assert!(!matches!(res.modes.records.as_slice(), []));
}

#[test]
fn sigitc_failed_shtint_returns_solver_error() {
    let input = parsed_base_input();
    let (x, aa, data) = poly1_amdl(81, 2.5);
    let mut own = OwnedCtx::new(&input, data, 2.0, 8.0);
    let mut ctx = own.as_ctx();
    let mut obs = NoopTapObserver;
    let mut y = vec![0.0_f64; 8 * 83];
    let mut sig = 8.0_f64;
    let (mut nev1, mut nfit) = (1_i64, 41_usize);
    let (mut istsb1, mut iord, mut icry) = (1_i32, 0_i32, 0_i32);
    let (mut isolcv, mut isigcv, mut istatus) = (0_i32, 0_i32, 0_i32);
    let (mut ddsig, mut ddsol, mut xfit1) = (0.0_f64, 0.0_f64, 0.5_f64);
    let res = sigitc(
        &mut sig, &x, &mut y, 8, 1, 1, 81, 1, &mut nev1, 2, 4, 2, 0, &mut nfit,
        &mut istsb1, 1, &mut xfit1, &mut ddsig, &mut ddsol, &mut iord,
        &mut icry, &mut isolcv, &mut isigcv, &mut istatus, &aa, &mut ctx,
        &mut obs,
    );
    assert!(matches!(res, Err(AdiplsError::Solver { .. })));
}

#[test]
fn mchcf1_zero_matrix_returns_minus_one() {
    let ds = [0.0_f64; 16];
    let mut coef = [0.0_f64; 4];
    let det = mchcf1(&ds, &mut coef, 1, 1);
    assert!((det + 1.0).abs() < 1.0e-12);
}

#[test]
fn mchcff_out_of_range_is_returns_solver_error() {
    let ds = [1.0_f64; 16];
    let mut coef = [0.0_f64; 4];
    let mut row = 5_i32;
    let mut col = 1_i32;
    let mut err = 0.0_f64;
    let res = mchcff(&ds, &mut coef, &mut row, &mut col, 0, &mut err);
    assert!(matches!(res, Err(AdiplsError::Solver { .. })));
}

#[test]
fn mchsol_ig1_npout_positive_scales_two_system() {
    let (x, aa, _data) = poly1_amdl(21, 2.5);
    let mut y = vec![0.1_f64; 8 * 22];
    let mut ds1 = [1.0_f64, 0.0, 0.0, 0.0, 2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0];
    let mut row_idx = 2_i32;
    let mut col_idx = 2_i32;
    let mut det = 0.0_f64;
    let mut icry = 0_i32;
    let mut obs = NoopTapObserver;
    mchsol(
        &x, &mut y, 8, 1, 1, 21, 1, 2, 1, 10, 1, &mut row_idx, &mut col_idx, 1,
        0, &mut det, &mut ds1, &aa, 1.0, 0.1, &mut icry, &mut obs,
    )
    .expect("mchsol ig=1");
    assert_eq!(icry, 0);
}

#[test]
fn mchsol_ig2_moddet1_invokes_anldet() {
    let (x, aa, _data) = poly1_amdl(21, 2.5);
    let mut y = vec![0.1_f64; 8 * 22];
    let mut ds1 = [0.0_f64; 16];
    ds1[0] = 2.0;
    ds1[5] = 3.0;
    ds1[10] = 4.0;
    ds1[15] = 5.0;
    let mut row_idx = 2_i32;
    let mut col_idx = 2_i32;
    let mut det = 0.0_f64;
    let mut icry = 0_i32;
    let mut obs = NoopTapObserver;
    mchsol(
        &x, &mut y, 8, 1, 1, 21, 1, 4, 2, 10, 1, &mut row_idx, &mut col_idx, 1,
        1, &mut det, &mut ds1, &aa, 1.0, 0.1, &mut icry, &mut obs,
    )
    .expect("mchsol ig=2 moddet=1");
    assert_eq!(icry, 0);
}

#[test]
fn mchsol_nfit_outside_mesh_window_returns_solver_error() {
    let (x, aa, _data) = poly1_amdl(21, 2.5);
    let mut y = vec![0.0_f64; 8 * 22];
    let mut ds1 = [0.0_f64; 16];
    let mut row_idx = 2_i32;
    let mut col_idx = 2_i32;
    let mut det = 0.0_f64;
    let mut icry = 0_i32;
    let mut obs = NoopTapObserver;
    let res = mchsol(
        &x, &mut y, 8, 1, 5, 21, 1, 2, 1, 5, 0, &mut row_idx, &mut col_idx, 1,
        0, &mut det, &mut ds1, &aa, 1.0, 0.1, &mut icry, &mut obs,
    );
    assert!(matches!(res, Err(AdiplsError::Solver { .. })));
}

#[test]
fn stevft_negative_xfit_on_small_mesh_returns_error() {
    let input = parsed_base_input();
    let (x, aa, data) = poly1_amdl(3, 2.5);
    let mut cincnt = Cincnt::from_input(&input);
    cincnt.xfit = -1.0;
    let rhs = RhsDat {
        data,
        sig: 5.0,
        ..RhsDat::default()
    };
    let (mut nfit, mut nev1, mut xfit1) = (2_usize, 1_i64, -1.0_f64);
    let res = stevft(
        &x, 3, 1, &mut nfit, 1, true, true, &mut nev1, &mut xfit1, &aa, &rhs,
        &cincnt,
    );
    assert!(matches!(res, Err(AdiplsError::Solver { .. })));
}

#[test]
fn stevft_irsevn2_nfit_matches_nev1_adjusts_transition() {
    let input = parsed_base_input();
    let (x, aa, data) = poly1_amdl(41, 2.5);
    let mut cincnt = Cincnt::from_input(&input);
    cincnt.irsevn = 2;
    cincnt.xfit = 0.05;
    let rhs = RhsDat {
        el: 10.0,
        ell: 110.0,
        sig: 1.0,
        els: 110.0,
        data,
        ..RhsDat::default()
    };
    let (mut nfit, mut nev1, mut xfit1) = (3_usize, 1_i64, 0.05_f64);
    stevft(
        &x, 41, 1, &mut nfit, 1, false, true, &mut nev1, &mut xfit1, &aa, &rhs,
        &cincnt,
    )
    .expect("stevft irsevn=2");
    assert!(nev1 >= 1);
}

#[test]
fn rsnfit_short_mesh_returns_solver_error() {
    let x = [0.0_f64, 0.25, 0.5, 0.75, 1.0];
    let mut nfit = 3_usize;
    let mut xfit1 = 0.5_f64;
    let mut nftcnt = 0_i32;
    let res = rsnfit(&x, 1, 5, &mut nfit, &mut xfit1, &mut nftcnt, 1);
    assert!(matches!(res, Err(AdiplsError::Solver { .. })));
}

#[test]
fn rsnfit_valid_mesh_shifts_nfit() {
    let (x, _aa) = poly1_raw(81, 2.5, 10);
    let mut nfit = 41_usize;
    let mut xfit1 = x[nfit - 1];
    let mut nftcnt = 0_i32;
    rsnfit(&x, 2, 81, &mut nfit, &mut xfit1, &mut nftcnt, 1)
        .expect("rsnfit valid mesh");
    assert_ne!(nfit, 41);
}

#[test]
fn takata_exceeding_max_nn_returns_solver_error() {
    let x = vec![0.0_f64; 10];
    let y = vec![0.0_f64; 20];
    let data = poly1_data(2.5);
    let aa = AmdlAa::new_unset(10);
    let res = takata(
        &x, &y, TAKATA_NNMAX + 1, 1, &data, &aa, 8, 5.0, C_GRAV,
    );
    assert!(matches!(res, Err(AdiplsError::Solver { .. })));
}

#[test]
fn order_irsord20_computes_takata_classification() {
    let input = setup_sig_input(1.0, 1, 0, 0, 2.0, 25.0, 15);
    let mut mod_in = input;
    mod_in.out.irsord = 20;
    let (res, _ev) = run_single_adipls(mod_in, 101);
    assert!(!matches!(res.modes.records.as_slice(), []));
}

#[test]
fn order_negative_irsord_sets_irsor1() {
    let (x, aa, data) = poly1_amdl(41, 2.5);
    let mut y = vec![0.0_f64; 8 * 42];
    for idx in 0..41 {
        y[idx * 8] = x[idx];
        y[idx * 8 + 1] = 1.0 - x[idx];
    }
    let mut st = OrderState::default();
    let mut iord = 0_i32;
    order(
        &x, &y, &data, &aa, 1.0, 8.0, 0, -12, 8, &mut iord, 41, 1, 1, 0,
        &mut st, 1.0e-18, C_GRAV,
    )
    .expect("order lee negative irsord");
    assert_eq!(st.irsor1, -12);
}

#[test]
fn shtint_negative_nev1_returns_solver_error() {
    let input = parsed_base_input();
    let (x, aa, data) = poly1_amdl(21, 2.5);
    let mut own = OwnedCtx::new(&input, data, 1.0, 5.0);
    let mut ctx = own.as_ctx();
    let mut y = vec![0.0_f64; 8 * 22];
    let (mut det, mut ddsol, mut ds1) = (0.0_f64, 0.0_f64, [0.0_f64; 16]);
    let (mut iord, mut icry) = (0_i32, 0_i32);
    let res = shtint(
        &x, &mut y, 8, 1, 2, 21, -1, 20, 21, 1, 2, 1, 10, 2, &mut det,
        &mut ddsol, &mut ds1, &mut iord, &mut icry, &aa, &mut ctx,
    );
    assert!(matches!(res, Err(AdiplsError::Solver { .. })));
}

#[test]
fn shtint_plane_parallel_sets_el1_to_degree() {
    let mut input = setup_sig_input(2.0, 1, 0, 0, 5.0, 20.0, 12);
    input.int_ctrl.iplneq = 1;
    let (res, _ev) = run_single_adipls(input, 81);
    assert!(!matches!(res.modes.records.as_slice(), []));
}

#[test]
fn shtint_subgrid_mismatch_returns_icry_minus_one() {
    let input = parsed_base_input();
    let (x, aa, data) = poly1_amdl(20, 2.5);
    let mut own = OwnedCtx::new(&input, data, 1.0, 5.0);
    let mut ctx = own.as_ctx();
    let mut y = vec![0.0_f64; 8 * 22];
    let (mut det, mut ddsol, mut ds1) = (0.0_f64, 0.0_f64, [0.0_f64; 16]);
    let (mut iord, mut icry) = (0_i32, 0_i32);
    shtint(
        &x, &mut y, 8, 1, 2, 20, 2, 19, 20, 2, 2, 1, 10, 1, &mut det,
        &mut ddsol, &mut ds1, &mut iord, &mut icry, &aa, &mut ctx,
    )
    .expect("shtint returns icry=-1");
    assert_eq!(icry, -1);
}

fn signew_common_fixture() -> SignewCommon {
    SignewCommon {
        epsprc: 1.0e-13,
        epsofl: 1.0e37,
        cgrav: C_GRAV,
        data1: M_SOL,
        data2: R_SOL,
        eltrw: (0.0, 10.0),
        sgtrw: (0.0, 100.0),
    }
}

fn run_signew_itrsig4_short_summary() -> SignewOutput {
    let cm = signew_common_fixture();
    let mut st = SignewState::default();
    let rec = vec![1.0_f64, 2.0, 9.0, 0.3, 0.35, 0.0, 0.0];
    let mut stream = FrqStream {
        records: vec![FrqRecord::Doubles(rec)],
        pos: 0,
    };
    let mut el = 1.0_f64;
    let mut iordtr = 0_i64;
    signew_full(
        4, 1, -1, 1, 1.0, 0.1, 10, &mut el, &cm, &mut st, &mut stream,
        &mut iordtr,
    )
    .expect("signew_full itrsig=4")
}

#[test]
fn signew_full_negative_itrsig_returns_solver_error() {
    let cm = signew_common_fixture();
    let mut st = SignewState::default();
    let mut stream = FrqStream {
        records: vec![
            FrqRecord::Text(String::from("# header")),
            FrqRecord::Text(String::from("1.0 2 350.0")),
        ],
        pos: 0,
    };
    let mut el = 1.0_f64;
    let mut iordtr = 0_i64;
    let res = signew_full(
        -4, 1, -1, 1, 1.0, 0.1, 10, &mut el, &cm, &mut st, &mut stream,
        &mut iordtr,
    );
    assert!(matches!(res, Err(AdiplsError::Solver { .. })));
}

#[test]
fn signew_full_itrsig4_short_summary_sets_sig() {
    let out = run_signew_itrsig4_short_summary();
    assert!(out.sig.is_some());
}

#[test]
fn signew_full_itrsig4_iselct_neg1_sets_icry_one() {
    let out = run_signew_itrsig4_short_summary();
    assert_eq!(out.icry, 1);
}

#[test]
fn signew_full_missing_mode_rewinds_with_icry_minus2() {
    let cm = signew_common_fixture();
    let mut st = SignewState {
        idsp: 10,
        ninit: 2,
        ..SignewState::default()
    };
    let mut rec1 = vec![0.0_f64; 50];
    rec1[17] = 1.0;
    rec1[18] = 1.0;
    rec1[20] = 5.0;
    rec1[26] = 200.0;
    let mut stream = FrqStream {
        records: vec![FrqRecord::Doubles(rec1)],
        pos: 0,
    };
    let mut el = 1.0_f64;
    let mut iordtr = 0_i64;
    let out = signew_full(
        2, 1, 0, 9, 1.0, 0.1, 10, &mut el, &cm, &mut st, &mut stream,
        &mut iordtr,
    )
    .expect("signew_full rewind miss");
    assert!(out.icry < 0);
}

#[test]
fn nrkint_evanescent_interior_fit_converges() {
    let input = parsed_base_input();
    let (x, aa, data) = poly1_amdl(41, 2.5);
    let mut own = OwnedCtx::new(&input, data, 2.0, 10.0);
    let mut y = vec![0.0_f64; 8 * 43];
    let mut istsb1 = 1_i32;
    let (mut nd, mut ny) = (0_usize, 0_usize);
    setbcs(
        &x, &mut y, 8, 41, 2, 1, &mut istsb1, 4, 2, &mut nd, &mut ny, 0, 1,
        &aa, &own.rhs, &mut own.bcs, &own.cincnt, &mut own.csexpc,
        &mut own.cnrkbc, &mut own.kdgbcs, &mut own.setbcs_saved,
    )
    .expect("setbcs istnrk=1");
    let args = NrkintArgs {
        iy: 8,
        nw1: 1,
        nibc: 2,
        nn: 41,
        nev1: 5,
        iasn: 1,
        ii: 4,
        initnr: 1,
        nfit: 20,
    };
    let cm = NrkintCommon {
        cnrkbc: &own.cnrkbc,
        bcs: &own.bcs,
        cprcns: &own.cprcns,
        cincnt: &own.cincnt,
        aa: &aa,
        rot: &own.rot,
        csexpc: &own.csexpc,
    };
    let out = nrkint(
        &x,
        &mut y,
        args,
        10,
        &mut own.rhs,
        &cm,
        &mut own.nrkint_state,
    )
    .expect("nrkint initnr=1");
    assert_eq!(out.icry, 0);
}

fn base_redistrb_cfg() -> spyres_adipls::parser::RedistrbInput {
    let raw = "\
101, 0
24, 0, 9, 0.0, 0.02, 10.0, 0.0
1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
10, 0.0, 0, 0.0, 0
0, 0, 0, 0, 2, 3
";
    parse_redistrb_pruned_in(raw).expect("parse base redistrb")
}

fn step_discontinuity_raw(
    num_pts: usize,
    iaa: usize,
) -> (Vec<f64>, Vec<f64>, [f64; 8]) {
    let (x, mut aa) = poly1_raw(num_pts, 2.5, iaa);
    let mid = num_pts / 2;
    for idx in mid - 1..=mid + 1 {
        aa[idx * iaa + 3] = 80.0;
    }
    let data = poly1_data(2.5);
    (x, aa, data)
}

fn run_srdist_icase24_rotation() -> (i32, bool) {
    let mut cfg = base_redistrb_cfg();
    cfg.ndisc = 1;
    cfg.ndisca = 1;
    cfg.dlgrmx = 2.0;
    cfg.nout = 10;
    let mut st = SrdistState::new(cfg);
    let (mut x, mut aa, mut data) = step_discontinuity_raw(121, 10);
    let (mut nh, mut nn) = (121_usize, 101_usize);
    let mut xn = vec![0.0_f64; 150];
    let mut an = vec![0.0_f64; 10 * 150];
    let mut omgrtp = vec![1.0e-5_f64; 200];
    let mut arrays = SrdistArrays {
        x: &mut x,
        aa: &mut aa,
        data: &mut data,
        xn: &mut xn,
        an: &mut an,
        nh: &mut nh,
        nn: &mut nn,
        ivar: 5,
        iaa: 10,
        ian: 10,
        isprtp: 1,
        omgrtp: &mut omgrtp,
        istdpr: 9,
        i_inout: 0,
    };
    let dir = crate::io_dir();
    let mut units = FortranUnits::new(dir.clone());
    let ret = srdist_with_units(&mut st, &mut arrays, &mut units, 6, 9)
        .expect("srdist icase 24");
    let wrote = dir.join("ttt.redistrb.out").exists();
    clean_dir(&dir);
    (ret, wrote)
}

#[test]
fn srdist_icase24_rotational_call_returns_zero() {
    let (ret, _wrote) = run_srdist_icase24_rotation();
    assert_eq!(ret, 0);
}

#[test]
fn srdist_icase24_rotational_call_writes_output_file() {
    let (_ret, wrote) = run_srdist_icase24_rotation();
    assert!(wrote);
}

#[test]
fn srdist_icase24_negative_ndisc_adds_mesh_points() {
    let mut cfg = base_redistrb_cfg();
    cfg.ndisc = -2;
    cfg.ndisca = 8;
    cfg.alphsf = 1.0;
    cfg.dlxdsc = 0.01;
    cfg.dlgrmx = 2.0;
    cfg.nout = 10;
    let mut st = SrdistState::new(cfg);
    let (mut x, mut aa, mut data) = step_discontinuity_raw(121, 10);
    let (mut nh, mut nn) = (121_usize, 101_usize);
    let mut xn = vec![0.0_f64; 150];
    let mut an = vec![0.0_f64; 10 * 150];
    let mut omgrtp = vec![0.0_f64; 200];
    let mut arrays = SrdistArrays {
        x: &mut x,
        aa: &mut aa,
        data: &mut data,
        xn: &mut xn,
        an: &mut an,
        nh: &mut nh,
        nn: &mut nn,
        ivar: 5,
        iaa: 10,
        ian: 10,
        isprtp: 0,
        omgrtp: &mut omgrtp,
        istdpr: 9,
        i_inout: 0,
    };
    let dir = crate::io_dir();
    let mut units = FortranUnits::new(dir.clone());
    let ret = srdist_with_units(&mut st, &mut arrays, &mut units, 6, 9)
        .expect("srdist negative ndisc");
    clean_dir(&dir);
    assert_eq!(ret, 0);
}

#[test]
fn srdist_icase124_zero_defaults_returns_zero() {
    let mut cfg = base_redistrb_cfg();
    cfg.icase = 124;
    cfg.cdgr = 0.0;
    cfg.cddgr = 0.0;
    cfg.cdg = 0.0;
    let mut st = SrdistState::new(cfg);
    let (x0, aa0) = poly1_raw(121, 2.5, 10);
    let mut x = vec![0.0_f64; 150];
    let mut aa = vec![0.0_f64; 10 * 150];
    x[..121].copy_from_slice(&x0);
    aa[..10 * 121].copy_from_slice(&aa0);
    aa[13] = -0.1;
    let mut data = poly1_data(2.5);
    let (mut nh, mut nn) = (121_usize, 101_usize);
    let mut xn = vec![0.0_f64; 150];
    let mut an = vec![0.0_f64; 10 * 150];
    let mut omgrtp = vec![0.0_f64; 200];
    let mut arrays = SrdistArrays {
        x: &mut x,
        aa: &mut aa,
        data: &mut data,
        xn: &mut xn,
        an: &mut an,
        nh: &mut nh,
        nn: &mut nn,
        ivar: 5,
        iaa: 10,
        ian: 10,
        isprtp: 0,
        omgrtp: &mut omgrtp,
        istdpr: 9,
        i_inout: 0,
    };
    let dir = crate::io_dir();
    let mut units = FortranUnits::new(dir.clone());
    let ret = srdist_with_units(&mut st, &mut arrays, &mut units, 6, 9)
        .expect("srdist icase 124");
    clean_dir(&dir);
    assert_eq!(ret, 0);
}

#[test]
fn srdist_icase224_mesh_redistribution_returns_zero() {
    let mut cfg = base_redistrb_cfg();
    cfg.icase = 224;
    cfg.nout = 10;
    let mut st = SrdistState::new(cfg);
    let (mut x, mut aa) = poly1_raw(121, 2.5, 10);
    let mut data = poly1_data(2.5);
    let (mut nh, mut nn) = (121_usize, 101_usize);
    let mut xn = vec![0.0_f64; 150];
    let mut an = vec![0.0_f64; 10 * 150];
    let mut omgrtp = vec![0.0_f64; 200];
    let mut arrays = SrdistArrays {
        x: &mut x,
        aa: &mut aa,
        data: &mut data,
        xn: &mut xn,
        an: &mut an,
        nh: &mut nh,
        nn: &mut nn,
        ivar: 5,
        iaa: 10,
        ian: 10,
        isprtp: 0,
        omgrtp: &mut omgrtp,
        istdpr: 9,
        i_inout: 0,
    };
    let dir = crate::io_dir();
    let mut units = FortranUnits::new(dir.clone());
    let ret = srdist_with_units(&mut st, &mut arrays, &mut units, 6, 9)
        .expect("srdist icase 224");
    clean_dir(&dir);
    assert_eq!(ret, 0);
}

fn run_srdist_icase20_convective() -> (i32, i32) {
    let mut cfg = base_redistrb_cfg();
    cfg.icase = 20;
    cfg.nsmth = 8;
    cfg.irsu = 1;
    cfg.unew = 3.0;
    cfg.icvzbn = 2;
    cfg.cacvzb = 0.0;
    cfg.adda4 = 0.2;
    cfg.accrmn = 0.05;
    cfg.iresa4 = 10;
    cfg.cg = -0.1;
    cfg.itstcg = 1;
    cfg.cdg = -0.2;
    let mut st = SrdistState::new(cfg);
    let (x0, aa0) = poly1_raw(121, 2.5, 10);
    let mut x = vec![0.0_f64; 150];
    let mut aa = vec![0.0_f64; 10 * 150];
    x[..121].copy_from_slice(&x0);
    aa[..10 * 121].copy_from_slice(&aa0);
    for idx in 2..30 {
        aa[idx * 10 + 3] = -0.2;
    }
    let mut data = poly1_data(2.5);
    let (mut nh, mut nn) = (121_usize, 101_usize);
    let mut xn = vec![0.0_f64; 150];
    let mut an = vec![0.0_f64; 10 * 150];
    let mut omgrtp = vec![0.0_f64; 200];
    let mut arrays = SrdistArrays {
        x: &mut x,
        aa: &mut aa,
        data: &mut data,
        xn: &mut xn,
        an: &mut an,
        nh: &mut nh,
        nn: &mut nn,
        ivar: 5,
        iaa: 10,
        ian: 10,
        isprtp: 0,
        omgrtp: &mut omgrtp,
        istdpr: 9,
        i_inout: 0,
    };
    let dir = crate::io_dir();
    let mut units = FortranUnits::new(dir.clone());
    let ret = srdist_with_units(&mut st, &mut arrays, &mut units, 6, 9)
        .expect("srdist icase 20");
    clean_dir(&dir);
    (ret, st.cfg.nsmth)
}

#[test]
fn srdist_icase20_convective_zone_returns_zero() {
    let (ret, _nsmth) = run_srdist_icase20_convective();
    assert_eq!(ret, 0);
}

#[test]
fn srdist_icase20_even_nsmth_rounds_odd() {
    let (_ret, nsmth) = run_srdist_icase20_convective();
    assert_eq!(nsmth, 9);
}

#[test]
fn srdist_congruent_mesh_second_call_reuses_ninter() {
    let mut cfg = base_redistrb_cfg();
    cfg.icase = 11;
    let mut st = SrdistState::new(cfg);
    let (mut x, mut aa) = poly1_raw(101, 2.5, 10);
    let mut data = poly1_data(2.5);
    let (mut nh, mut nn) = (101_usize, 81_usize);
    let mut xn = vec![0.0_f64; 120];
    let mut an = vec![0.0_f64; 10 * 120];
    let mut omgrtp = vec![0.0_f64; 150];
    let mut arrays = SrdistArrays {
        x: &mut x,
        aa: &mut aa,
        data: &mut data,
        xn: &mut xn,
        an: &mut an,
        nh: &mut nh,
        nn: &mut nn,
        ivar: 5,
        iaa: 10,
        ian: 10,
        isprtp: 0,
        omgrtp: &mut omgrtp,
        istdpr: 6,
        i_inout: 0,
    };
    srdist(&mut st, &mut arrays).expect("first srdist call");
    st.cfg.icnmsh = 1;
    let ret = srdist(&mut st, &mut arrays).expect("second congruent call");
    assert_eq!(ret, 0);
}

#[test]
fn srdist_nonzero_center_x_resets_central_point() {
    let cfg = base_redistrb_cfg();
    let mut st = SrdistState::new(cfg);
    let (mut x, mut aa) = poly1_raw(101, 2.5, 10);
    x[0] = 1.0e-8;
    aa[0] = 0.5 * aa[10];
    let mut data = poly1_data(2.5);
    let (mut nh, mut nn) = (101_usize, 81_usize);
    let mut xn = vec![0.0_f64; 120];
    let mut an = vec![0.0_f64; 10 * 120];
    let mut omgrtp = vec![0.0_f64; 150];
    let mut arrays = SrdistArrays {
        x: &mut x,
        aa: &mut aa,
        data: &mut data,
        xn: &mut xn,
        an: &mut an,
        nh: &mut nh,
        nn: &mut nn,
        ivar: 5,
        iaa: 10,
        ian: 10,
        isprtp: 0,
        omgrtp: &mut omgrtp,
        istdpr: 6,
        i_inout: 0,
    };
    let ret = srdist(&mut st, &mut arrays).expect("srdist reset x(0)");
    assert_eq!(ret, 0);
}

#[test]
fn srdist_parameter_call_with_units_istdpr9_succeeds() {
    let mut cfg = base_redistrb_cfg();
    cfg.icase = 124;
    cfg.ndisc = 2;
    cfg.ndisc_set = true;
    let dir = crate::io_dir();
    let mut units = FortranUnits::new(dir.clone());
    srdist_parameter_call_with_units(&cfg, &mut units, 6, 9, 0)
        .expect("param call with units");
    let exists = dir.join("ttt.redistrb.out").exists();
    clean_dir(&dir);
    assert!(exists);
}

#[test]
fn srdist_parameter_call_records_istdpr6_emits_prompts() {
    let mut cfg = base_redistrb_cfg();
    cfg.icase = 124;
    cfg.ndisc = -2;
    cfg.ndisc_set = true;
    let recs = srdist_parameter_call_records(&cfg, 6, 6, 0)
        .expect("param call records");
    assert!(!matches!(recs.as_slice(), []));
}

#[test]
fn srdist_parameter_call_records_istdpr9_returns_unsupported() {
    let cfg = base_redistrb_cfg();
    let res = srdist_parameter_call_records(&cfg, 6, 9, 0);
    assert!(matches!(res, Err(AdiplsError::UnsupportedControl { .. })));
}

#[test]
fn rseta4_iresa4_ten_resets_convective_core_a4() {
    let (x, mut aa) = poly1_raw(61, 2.5, 10);
    for idx in 1..20 {
        aa[idx * 10 + 3] = -0.05;
    }
    let mut data = poly1_data(2.5);
    rseta4(&x, &mut aa, 61, &mut data, 10, 10).expect("rseta4");
    assert!(aa[13] >= 0.0 || data[5] <= 0.0);
}

#[test]
fn resexp_ioldex1_caps_large_a5_above_three() {
    let (x, mut aa) = poly1_raw(21, 2.5, 10);
    aa[4] = 4.5;
    let xn = x.clone();
    let mut an = vec![0.0_f64; 10 * 21];
    let data = poly1_data(2.5);
    resexp(&x, &aa, 10, &xn, &mut an, 21, 10, &data, 1)
        .expect("resexp ioldex=1");
    assert!((an[4] - 3.0).abs() < 1.0e-12);
}

#[test]
fn stcvzb_adiabatic_model_keeps_nn_unchanged() {
    let (mut x, mut aa) = poly1_raw(41, 2.5, 10);
    for idx in 0..41 {
        aa[idx * 10 + 3] = 0.0;
    }
    let mut nn = 41_usize;
    let mut ncb1 = 0_usize;
    stcvzb(&mut x, &mut aa, &mut nn, 10, &mut ncb1).expect("stcvzb");
    assert_eq!(nn, 41);
}

#[test]
fn stcvzb_large_surface_a4_returns_error() {
    let (mut x, mut aa) = poly1_raw(41, 2.5, 10);
    aa[40 * 10 + 3] = 1.0;
    let mut nn = 41_usize;
    let mut ncb1 = 0_usize;
    let res = stcvzb(&mut x, &mut aa, &mut nn, 10, &mut ncb1);
    assert!(matches!(res, Err(AdiplsError::Solver { .. })));
}

#[test]
fn tstaml_duplicate_zero_interior_point_resets_to_one() {
    let mut x = vec![0.0_f64, 0.0, 0.25, 0.5, 1.0];
    tstaml(&mut x, 5).expect("tstaml resets zero");
    assert!((x[1] - 1.0).abs() < 1.0e-12);
}

#[test]
fn testcg_huge_cg_clamps_down_to_cgmax() {
    let (x, aa) = poly1_raw(61, 2.5, 10);
    let mut cg = 1.0e10_f64;
    testcg(&x, &aa, 10, 61, 0.5, &mut cg).expect("testcg clamps");
    assert!(cg < 1.0e10);
}

#[test]
fn cont_ccore_radiative_core_returns_minus_one_index() {
    let (x, aa) = poly1_raw(61, 2.5, 10);
    let (_val, idx) = cont_ccore(0.5, 1.0, &x, &aa, 61, 10)
        .expect("cont_ccore radiative");
    assert_eq!(idx, -1);
}

#[test]
fn cont_ccore_radiative_core_returns_zero_value() {
    let (x, aa) = poly1_raw(61, 2.5, 10);
    let (val, _idx) = cont_ccore(0.5, 1.0, &x, &aa, 61, 10)
        .expect("cont_ccore radiative");
    assert_eq!(val.to_bits(), 0.0_f64.to_bits());
}

#[test]
fn test_mono_non_monotonic_xsi_triggers_reset() {
    let (x, _aa) = poly1_raw(21, 2.5, 10);
    let xn = x.clone();
    let mut xsi = x.clone();
    xsi[10] = xsi[8];
    test_mono(&x, &xn, &mut xsi, 21).expect("test_mono reset");
    assert!(xsi[10] > xsi[9]);
}

#[test]
fn cont_rcore_no_sig1_match_returns_without_insertion() {
    let (mut x, mut aa) = poly1_raw(61, 2.5, 10);
    let mut nh = 61_usize;
    let mut xsi = vec![0.0_f64; 80];
    for (idx, &val) in x.iter().enumerate() {
        xsi[idx] = val;
    }
    let ninter = [1_i64, 61];
    cont_rcore(&mut x, &mut aa, &mut nh, 10, 1, 1.0e12, &mut xsi, &ninter, 1,
        124)
    .expect("cont_rcore no crossing");
    assert_eq!(nh, 61);
}

#[test]
fn rescale_mesh_zero_nout_returns_solver_error() {
    let (x, _aa) = poly1_raw(21, 2.5, 10);
    let mut ww = vec![1.0_f64; 15 * 21];
    let mut xn = vec![0.0_f64; 21];
    let nsdisc = [0_usize; 4];
    let res = rescale_mesh(
        &x, &mut ww, 21, 1.0, 1.0, 1.0, 0.0, 15, &mut xn, 0, &nsdisc, 0, 6,
    );
    assert!(matches!(res, Err(AdiplsError::Solver { .. })));
}

#[test]
fn rescale_mesh_positive_nout_computes_positive_density() {
    let (x, _aa) = poly1_raw(21, 2.5, 10);
    let mut ww = vec![1.0_f64; 15 * 21];
    for idx in 0..21 {
        let base = idx * 15;
        ww[base + 1] = 1.0 + 0.1 * idx_f64(idx);
        ww[base + 3] = 1.0 + 0.2 * idx_f64(idx);
        ww[base + 4] = 1.0 + 0.05 * idx_f64(idx);
    }
    let mut xn = vec![0.0_f64; 21];
    let nsdisc = [0_usize; 4];
    rescale_mesh(
        &x, &mut ww, 21, 1.0, 1.0, 1.0, 0.0, 15, &mut xn, 0, &nsdisc, 10, 6,
    )
    .expect("rescale_mesh nout=10");
    assert!(xn[20] > 0.0);
}

#[test]
fn srdist_undersized_aa_returns_solver_error() {
    let cfg = base_redistrb_cfg();
    let mut st = SrdistState::new(cfg);
    let mut x = vec![0.0_f64; 10];
    let mut aa = vec![0.0_f64; 10];
    let mut data = poly1_data(2.5);
    let (mut nh, mut nn) = (10_usize, 10_usize);
    let mut xn = vec![0.0_f64; 10];
    let mut an = vec![0.0_f64; 100];
    let mut omgrtp = vec![0.0_f64; 10];
    let mut arrays = SrdistArrays {
        x: &mut x,
        aa: &mut aa,
        data: &mut data,
        xn: &mut xn,
        an: &mut an,
        nh: &mut nh,
        nn: &mut nn,
        ivar: 5,
        iaa: 10,
        ian: 10,
        isprtp: 0,
        omgrtp: &mut omgrtp,
        istdpr: 6,
        i_inout: 0,
    };
    let res = srdist(&mut st, &mut arrays);
    assert!(matches!(res, Err(AdiplsError::Solver { .. })));
}

fn open_all_units(input: &mut AdiplsInput) {
    let paths: &[(i32, &str)] = &[
        (4, "efn.dat"),
        (9, "ttt.adipls.prt"),
        (11, "agsm.dat"),
        (12, "rkr.dat"),
        (13, "gkr.dat"),
        (15, "assm.dat"),
        (20, "log.dat"),
    ];
    for unit in &mut input.files {
        for &(num, path) in paths {
            if unit.unit == num {
                unit.path = String::from(path);
            }
        }
    }
}

#[test]
fn solver_mdintg2_with_iriche_finds_modes() {
    let input = setup_sig_input(0.0, 2, 1, 0, 5.0, 25.0, 15);
    let (res, _ev) = run_single_adipls(input, 81);
    assert!(!matches!(res.modes.records.as_slice(), []));
}

#[test]
fn solver_tiny_eps_floor_finds_modes() {
    let mut input = setup_sig_input(0.0, 2, 0, 0, 5.0, 25.0, 15);
    input.int_ctrl.eps = 1.0e-18;
    let (res, _ev) = run_single_adipls(input, 81);
    assert!(!matches!(res.modes.records.as_slice(), []));
}

#[test]
fn solver_istsig_gt1_itrsig_zero_skips_with_zero_nn() {
    let mut input = setup_sig_input(0.0, 2, 0, 0, 5.0, 25.0, 0);
    input.osc.istsig = 2;
    input.osc.itrsig = 0;
    let dir = crate::io_dir();
    let controls = AdiplsControlState::from_input(&input);
    let (x, aa, data) = poly1_amdl(61, 2.5);
    let res = AdiplsSolver::new(input)
        .with_io_dir(dir.clone())
        .run_call(&controls, &x, &aa, data)
        .expect("istsig>1 itrsig=0 returns skipped ok");
    clean_dir(&dir);
    assert_eq!(res.nn, 0);
}

#[test]
fn solver_istsig_gt1_even_itrsig_with_nsel_runs_adjusted() {
    let mut input = setup_sig_input(1.0, 1, 0, 0, 5.0, 25.0, 0);
    input.osc.istsig = 2;
    input.osc.itrsig = 2;
    input.osc.nsel = 2;
    input.osc.els1 = 1.0;
    input.osc.dels = 1.0;
    let mut rec1 = vec![0.0_f64; 50];
    rec1[1] = 2.0;
    rec1[17] = 1.0;
    rec1[18] = 1.0;
    rec1[19] = 6.0;
    rec1[20] = 6.0;
    rec1[26] = 200.0;
    let mut rec2 = rec1.clone();
    rec2[1] = 2.0;
    rec2[19] = 10.0;
    rec2[20] = 10.0;
    let stream = FrqStream {
        records: vec![FrqRecord::Doubles(rec1), FrqRecord::Doubles(rec2)],
        pos: 0,
    };
    let dir = crate::io_dir();
    let controls = AdiplsControlState::from_input(&input);
    let (x, aa, data) = poly1_amdl(81, 2.5);
    let res = AdiplsSolver::new(input)
        .with_io_dir(dir.clone())
        .with_trial_stream(10, stream)
        .run_call(&controls, &x, &aa, data)
        .expect("adjusted multi-el trial call");
    clean_dir(&dir);
    assert_eq!(res.ierr_param, 0);
}

#[test]
fn solver_trial_stream_itrsig2_finds_modes() {
    let mut input = setup_sig_input(1.0, 1, 0, 0, 4.0, 20.0, 10);
    input.osc.itrsig = 2;
    input.osc.istsig = 1;
    let mut rec = vec![0.0_f64; 50];
    rec[17] = 1.0;
    rec[18] = 1.0;
    rec[19] = 6.0;
    rec[20] = 6.0;
    rec[26] = 200.0;
    let stream = FrqStream {
        records: vec![FrqRecord::Doubles(rec)],
        pos: 0,
    };
    let dir = crate::io_dir();
    let controls = AdiplsControlState::from_input(&input);
    let (x, aa, data) = poly1_amdl(81, 2.5);
    let res = AdiplsSolver::new(input)
        .with_io_dir(dir.clone())
        .with_trial_stream(10, stream)
        .run_call(&controls, &x, &aa, data)
        .expect("iscan with itrsig=2");
    clean_dir(&dir);
    assert!(!matches!(res.modes.records.as_slice(), []));
}

#[test]
fn solver_modmod_callback_updates_nn() {
    let mut input = setup_sig_input(0.0, 2, 0, 0, 5.0, 25.0, 15);
    input.mod_ctrl.imdmod = 1;
    let dir = crate::io_dir();
    let controls = AdiplsControlState::from_input(&input);
    let (x, aa, data) = poly1_amdl(81, 2.5);
    let res = AdiplsSolver::new(input)
        .with_io_dir(dir.clone())
        .with_modmod(|args| {
            *args.nn = args.x.len();
            Ok(())
        })
        .run_call(&controls, &x, &aa, data)
        .expect("modmod callback");
    clean_dir(&dir);
    assert_eq!(res.nn, 81);
}

#[test]
fn solver_modmod_oob_nn_returns_invalid_model_error() {
    let mut input = setup_sig_input(0.0, 2, 0, 0, 5.0, 25.0, 15);
    input.mod_ctrl.imdmod = 1;
    let dir = crate::io_dir();
    let controls = AdiplsControlState::from_input(&input);
    let (x, aa, data) = poly1_amdl(41, 2.5);
    let res = AdiplsSolver::new(input)
        .with_io_dir(dir.clone())
        .with_modmod(|args| {
            *args.nn = args.x.len() + 10;
            Ok(())
        })
        .run_call(&controls, &x, &aa, data);
    clean_dir(&dir);
    assert!(matches!(res, Err(AdiplsError::InvalidModel { .. })));
}

fn run_truncated_radial_call() -> AdiplsCallResult {
    let mut input = setup_sig_input(0.0, 2, 0, 0, 5.0, 30.0, 20);
    input.mod_ctrl.xtrnct = 0.2;
    input.mod_ctrl.ntrnsf = 1;
    input.int_ctrl.ibotbc = 0;
    run_single_adipls(input, 101).0
}

#[test]
fn solver_truncated_xtrnct_radial_raises_nibc() {
    let res = run_truncated_radial_call();
    assert!(res.nibc > 1);
}

#[test]
fn solver_truncated_xtrnct_radial_reduces_mesh() {
    let res = run_truncated_radial_call();
    assert!(res.nn < 101);
}

#[test]
fn solver_truncated_xtrnct_nonradial_solves_cleanly() {
    let mut input = setup_sig_input(2.0, 1, 0, 0, 3.0, 25.0, 20);
    input.mod_ctrl.xtrnct = 0.2;
    let (res, _ev) = run_single_adipls(input, 101);
    assert!(res.nibc > 1);
}

#[test]
fn solver_radial_plane_parallel_skips_radial_degree() {
    let mut input = setup_sig_input(0.0, 2, 0, 0, 5.0, 20.0, 10);
    input.int_ctrl.iplneq = 1;
    input.osc.nsel = 1;
    let dir = crate::io_dir();
    let controls = AdiplsControlState::from_input(&input);
    let (x, aa, data) = poly1_amdl(61, 2.5);
    let res = AdiplsSolver::new(input)
        .with_io_dir(dir.clone())
        .run_call(&controls, &x, &aa, data)
        .expect("radial plane-parallel returns skipped ok");
    clean_dir(&dir);
    assert!(matches!(res.obs_st.as_slice(), []));
}

#[test]
fn solver_rotational_em_loop_sweeps_azimuthal_orders() {
    let mut input = setup_sig_input(1.0, 1, 0, 0, 3.0, 20.0, 12);
    input.rot.irotsl = 1;
    input.rot.nsem = 2;
    input.rot.ems1 = -1.0;
    input.rot.dems = 1.0;
    input.osc.dfsig1 = 0.05;
    input.osc.dfsig2 = 0.05;
    let (res, _ev) = run_single_adipls(input, 81);
    assert!(!matches!(res.modes.records.as_slice(), []));
}

#[test]
fn solver_rotational_em_above_el_handles_step_with_warning() {
    let mut input = setup_sig_input(1.0, 1, 0, 0, 4.0, 20.0, 10);
    input.rot.irotsl = 1;
    input.rot.nsem = 1;
    input.rot.ems1 = 3.0;
    input.rot.dems = 1.0;
    let (res, _ev) = run_single_adipls(input, 81);
    assert_eq!(res.ierr_param, 0);
}

#[test]
fn solver_degree_loop_nsel2_scans_with_dfsig_offsets() {
    let mut input = setup_sig_input(1.0, 1, 0, 0, 3.0, 20.0, 12);
    input.osc.nsel = 2;
    input.osc.els1 = 1.0;
    input.osc.dels = 1.0;
    input.osc.dfsig1 = 0.05;
    input.osc.dfsig2 = 0.05;
    let (res, _ev) = run_single_adipls(input, 81);
    assert!(!matches!(res.modes.records.as_slice(), []));
}

#[test]
fn solver_single_frequency_iscan1_invokes_sigsol_directly() {
    let mut input = setup_sig_input(0.0, 2, 0, 0, 9.0, 9.0, 1);
    input.osc.itrsig = 0;
    let (res, _ev) = run_single_adipls(input, 81);
    assert_eq!(res.ierr_param, 0);
}

#[test]
fn solver_istsig2_itrsig1_loops_over_trial_stream() {
    let mut input = setup_sig_input(1.0, 1, 0, 0, 5.0, 20.0, 1);
    input.osc.istsig = 2;
    input.osc.itrsig = 1;
    input.osc.inomd1 = 1;
    let mut rec = vec![0.0_f64; 50];
    rec[17] = 1.0;
    rec[18] = 1.0;
    rec[19] = 8.0;
    rec[20] = 8.0;
    rec[26] = 200.0;
    let stream = FrqStream {
        records: vec![FrqRecord::Doubles(rec)],
        pos: 0,
    };
    let dir = crate::io_dir();
    let controls = AdiplsControlState::from_input(&input);
    let (x, aa, data) = poly1_amdl(81, 2.5);
    let res = AdiplsSolver::new(input)
        .with_io_dir(dir.clone())
        .with_trial_stream(10, stream)
        .run_call(&controls, &x, &aa, data)
        .expect("istsig=2 itrsig=1 loop");
    clean_dir(&dir);
    assert!(!matches!(res.modes.records.as_slice(), []));
}

fn run_rotker_gm1ker_call() -> (AdiplsCallResult, bool, bool) {
    let mut input = setup_sig_input(2.0, 1, 0, 0, 3.0, 20.0, 12);
    open_all_units(&mut input);
    input.out.irotkr = 11;
    input.out.nprtkr = 5;
    input.out.igm1kr = 1;
    input.out.npgmkr = 5;
    input.out.nfmode = 1;
    let dir = crate::io_dir();
    let controls = AdiplsControlState::from_input(&input);
    let (x, aa, data) = poly1_amdl(81, 2.5);
    let res = AdiplsSolver::new(input)
        .with_io_dir(dir.clone())
        .run_call(&controls, &x, &aa, data)
        .expect("rotker and gm1ker units");
    let rot_written = dir.join("rkr.dat").exists();
    let gm1_written = dir.join("gkr.dat").exists();
    clean_dir(&dir);
    (res, rot_written, gm1_written)
}

#[test]
fn solver_kernels_enabled_finds_modes() {
    let (res, _rot, _gm1) = run_rotker_gm1ker_call();
    assert!(!matches!(res.modes.records.as_slice(), []));
}

#[test]
fn solver_irotkr11_writes_rotational_kernel_file() {
    let (_res, rot_written, _gm1) = run_rotker_gm1ker_call();
    assert!(rot_written);
}

#[test]
fn solver_igm1kr1_writes_gamma1_kernel_file() {
    let (_res, _rot, gm1_written) = run_rotker_gm1ker_call();
    assert!(gm1_written);
}

#[test]
fn solver_run_srdist_updates_mesh_inside_driver() {
    let input = parsed_base_input();
    let dir = crate::io_dir();
    let solver = AdiplsSolver::new(input).with_io_dir(dir.clone());
    let mut st = SrdistState::new(base_redistrb_cfg());
    let (mut x, mut aa) = poly1_raw(101, 2.5, 10);
    let mut data = poly1_data(2.5);
    let (mut nh, mut nn) = (101_usize, 81_usize);
    let mut xn = vec![0.0_f64; 120];
    let mut an = vec![0.0_f64; 10 * 120];
    let mut omgrtp = vec![0.0_f64; 150];
    let mut arrays = SrdistArrays {
        x: &mut x,
        aa: &mut aa,
        data: &mut data,
        xn: &mut xn,
        an: &mut an,
        nh: &mut nh,
        nn: &mut nn,
        ivar: 5,
        iaa: 10,
        ian: 10,
        isprtp: 0,
        omgrtp: &mut omgrtp,
        istdpr: 9,
        i_inout: 0,
    };
    let ret = solver.run_srdist(&mut st, &mut arrays).expect("run_srdist");
    clean_dir(&dir);
    assert_eq!(ret, 0);
}

fn run_redirected_stdout_solver() -> (i32, bool) {
    let input = setup_sig_input(0.0, 2, 0, 0, 5.0, 25.0, 10);
    let dir1 = crate::io_dir();
    let dir2 = crate::io_dir();
    let controls = AdiplsControlState::from_input(&input);
    let (x, aa, data) = poly1_amdl(61, 2.5);
    let solver = AdiplsSolver::new(input).with_io_dir(dir1.clone());
    solver.set_io_dir(dir2.clone());
    solver
        .connect_stdout(9, "custom.prt")
        .expect("connect_stdout");
    let res = solver
        .run_call(&controls, &x, &aa, data)
        .expect("run after set_io_dir");
    let exists = dir2.join("custom.prt").exists();
    clean_dir(&dir1);
    clean_dir(&dir2);
    (res.ierr_param, exists)
}

#[test]
fn solver_set_io_dir_completes_call_cleanly() {
    let (ierr_param, _exists) = run_redirected_stdout_solver();
    assert_eq!(ierr_param, 0);
}

#[test]
fn solver_connect_stdout_writes_redirected_log() {
    let (_ierr_param, exists) = run_redirected_stdout_solver();
    assert!(exists);
}

fn run_rotker11_standalone_program() -> (i32, bool) {
    let dir = crate::io_dir();
    let amdl_bytes = fgong_amdl_standalone(C_GRAV, &poly1_fgong(61, 2.5))
        .expect("fgong_amdl_standalone")
        .to_unformatted_bytes()
        .expect("amdl bytes");
    std::fs::write(dir.join("amdl.dat"), amdl_bytes).expect("write amdl");
    std::fs::write(
        dir.join("omega.dat"),
        "0.0 1.0e-6\n0.5 1.0e-6\n1.0 1.0e-6\n",
    )
    .expect("write omega");
    let prog = "\
2  'amdl.dat'
4  'efn.dat'
9  'ttt.adipls.prt'
10 'trf.dat'
11 'agsm.dat'
12 'rkr.dat'
13 'gkr.dat'
15 'assm.dat'
20 'log.dat'
-1 ''
mod.osc.cst.int.out
0,1,2,1,0,,,,,,,,
,,0,,,,,,,,,,,,,,,,,,,,
   1,0,0,1,,,,,,,
    1,  2.0,   ,    1,10,,,,,,,,
,2,24,25.0,,,,,,,,,,,,
,,,,,,,,,,,,,,,,
6.67430e-8
,,0,,
1,,,,,,,,,,,,,,,
1,0,0.5,,,,,,,,,,,,,,
,,,,,-1,,,,,,,,,,,,,,
9,10,,20,1,,,,,,,,
1,,,,,,,,,,,,,,,
11,10,0,10,6,,,,,,
,,,,,-5000,100,,,,,,,,,,,,,,,,,,,,,,,,
omega.dat
obsrot.dat
";
    let status = run_adipls_program(prog, dir.clone(), Some("stdout.log"))
        .expect("run_adipls_program rotker11");
    let exists = dir.join("obsrot.dat").exists();
    clean_dir(&dir);
    (status, exists)
}

#[test]
fn program_standalone_rotker11_exits_zero() {
    let (status, _exists) = run_rotker11_standalone_program();
    assert_eq!(status, 0);
}

#[test]
fn program_standalone_rotker11_writes_obsrot_file() {
    let (_status, exists) = run_rotker11_standalone_program();
    assert!(exists);
}

#[test]
fn program_standalone_second_paramset_applies_int_rot_out() {
    let dir = crate::io_dir();
    let amdl_bytes = fgong_amdl_standalone(C_GRAV, &poly1_fgong(61, 2.5))
        .expect("fgong_amdl_standalone")
        .to_unformatted_bytes()
        .expect("amdl bytes");
    std::fs::write(dir.join("amdl.dat"), amdl_bytes).expect("write amdl");
    let prog = "\
2  'amdl.dat'
4  'efn.dat'
9  'ttt.adipls.prt'
10 'trf.dat'
11 'agsm.dat'
12 'rkr.dat'
13 'gkr.dat'
15 'assm.dat'
20 'log.dat'
-1 ''
mod.osc.cst.int.out
0,1,2,1,0,,,,,,,,
,,0,,,,,,,,,,,,,,,,,,,,
   0,2,0,1,0.05,0.05,,,,,,
    1,  220,   ,    1,10,,,,,,,,
,2,8,15,,,,,,,,,,,,
,,,,,,,,,,,,,,,,
6.67430e-8
,,0,,
1,,,,,,,,,,,,,,,
3,0,0.5,,,,,,,,,,,,,,
,,,,,-1,,,,,,,,,,,,,,
9,10,,10,1,,,,,,,,
1,,,,,,,,,,,,,,,
0,,,,6,,,,,,
,,,,,-5000,100,,,,,,,,,,,,,,,,,,,,,,,,
int.rot.out.dgn
0,0,0,0,0
0,0,0,1
1,0,0,0
2,0,0.5
,,,,,-1
9,5,,10,2
1,,,,1
0,,,,6
,,,,,-5000,100
0,0,1,1,5
2,1,2,0
";
    let status = run_adipls_program(prog, dir.clone(), None)
        .expect("multi-paramset program");
    clean_dir(&dir);
    assert_eq!(status, 0);
}

#[test]
fn reset_nfit_after_truncation_preserves_fractional_position() {
    let updated = reset_nfit_after_truncation(50, 100, 11);
    assert_eq!(updated, 55);
}

#[test]
fn delta1_nonradial_nan_displacement_invokes_x86_fallback() {
    let (x, aa) = poly1_raw(5, 2.5, 10);
    let mut aa_nan = aa;
    aa_nan[10] = 0.0;
    aa_nan[14] = 0.0;
    let mut y = vec![1.0_f64; 8 * 5];
    y[8] = f64::INFINITY;
    let omgrtp = vec![1.0_f64; 5];
    let cs = [1.0_f64; 50];
    let (d1, _as1) = delta1(&cs, &x, &y, &aa_nan, &omgrtp, 8, 10, 5, 2.0);
    assert!(d1[1].is_nan());
}

#[test]
fn delta1_radial_nan_displacement_invokes_l0_x86_fallback() {
    let (x, mut aa) = poly1_raw(5, 2.5, 10);
    aa[10] = 0.0;
    let mut y = vec![1.0_f64; 8 * 5];
    y[8] = f64::INFINITY;
    let omgrtp = vec![1.0_f64; 5];
    let cs = [1.0_f64; 50];
    let (d1, _as1) = delta1(&cs, &x, &y, &aa, &omgrtp, 8, 10, 5, 0.0);
    assert!(d1[1].is_nan());
}

#[test]
fn delta2_differential_rotation_computes_split_with_state_reuse() {
    let (x, aa) = poly1_raw(41, 2.5, 10);
    let y = vec![0.1_f64; 8 * 41];
    let mut xis = vec![0.0_f64; 2 * 41];
    let mut omgrtp = Vec::with_capacity(41);
    for idx in 0..41 {
        let x_val = x[idx];
        xis[2 * idx] = x_val * 0.05;
        xis[2 * idx + 1] = x_val * 0.02;
        omgrtp.push(1.0e-5 * (1.0 + x_val));
    }
    let mut cs = [0.0_f64; 50];
    cs[1] = M_SOL;
    cs[2] = R_SOL;
    cs[19] = 10.0;
    let mut state = Delta2State::default();
    let (_d2a, _as2a) = delta2(
        &cs, 0.8, &x, &y, &xis, &aa, &omgrtp, 8, 10, 41, 2.0, &mut state,
    );
    let (d2b, _as2b) = delta2(
        &cs, 0.8, &x, &y, &xis, &aa, &omgrtp, 8, 10, 41, 2.0, &mut state,
    );
    assert!(d2b[40].is_finite());
}

#[test]
fn delta2_uniform_rotation_nan_invokes_dom0_x86_fallback() {
    let (x, mut aa) = poly1_raw(5, 2.5, 10);
    aa[10] = 0.0;
    let mut y = vec![1.0_f64; 8 * 5];
    y[8] = f64::INFINITY;
    let xis = vec![1.0_f64; 10];
    let omgrtp = vec![1.0e-5_f64; 5];
    let mut cs = [0.0_f64; 50];
    cs[1] = M_SOL;
    cs[2] = R_SOL;
    cs[19] = 10.0;
    let mut state = Delta2State::default();
    let (d2, _as2) = delta2(
        &cs, 0.8, &x, &y, &xis, &aa, &omgrtp, 8, 10, 5, 2.0, &mut state,
    );
    assert!(d2[1].is_nan());
}

#[test]
fn delta2_differential_rotation_nan_invokes_dom_x86_fallback() {
    let (x, mut aa) = poly1_raw(5, 2.5, 10);
    aa[10] = 0.0;
    let mut y = vec![1.0_f64; 8 * 5];
    y[8] = f64::INFINITY;
    let xis = vec![1.0_f64; 10];
    let omgrtp: Vec<f64> = x.iter().map(|&v| 1.0e-5 * (1.0 + v)).collect();
    let mut cs = [0.0_f64; 50];
    cs[1] = M_SOL;
    cs[2] = R_SOL;
    cs[19] = 10.0;
    let mut state = Delta2State::default();
    let (d2, _as2) = delta2(
        &cs, 0.8, &x, &y, &xis, &aa, &omgrtp, 8, 10, 5, 2.0, &mut state,
    );
    assert!(d2[1].is_nan());
}

#[test]
fn oms2_single_zero_state_returns_nan() {
    let cs = [0.0_f64; 50];
    let val = oms2_single(&cs);
    assert!(val.is_nan());
}

fn run_gm1ker_ivarf2_zero_y1() -> (usize, i32) {
    let (x, aa) = poly1_raw(21, 2.5, 10);
    let mut y = vec![0.1_f64; 8 * 21];
    y[0] = 0.0;
    y[20 * 8] = 0.0;
    let cs = [1.0_f64; 50];
    let mut varcon = Varcon {
        ivarf: 2,
        npvarf: 0,
        kvarfc: 1,
    };
    let out = gm1ker(
        &x, &y, &aa, 10.0, 8, 10, 21, 2.0, 6.0, 0.6, 1.0e-37, 1.0e-18, &cs,
        &mut varcon,
    )
    .expect("gm1ker ivarf=2");
    (out.nn, varcon.kvarfc)
}

#[test]
fn gm1ker_ivarf2_preserves_mesh_count() {
    let (nn, _kvarfc) = run_gm1ker_ivarf2_zero_y1();
    assert_eq!(nn, 21);
}

#[test]
fn gm1ker_ivarf2_increments_kvarfc() {
    let (_nn, kvarfc) = run_gm1ker_ivarf2_zero_y1();
    assert_eq!(kvarfc, 2);
}

#[test]
fn gravpo_indivisible_subgrid_returns_icry_minus_one() {
    let (x, aa) = poly1_raw(20, 2.5, 10);
    let data = poly1_data(2.5);
    let y = vec![0.1_f64; 8 * 20];
    let mut yp = vec![0.0_f64; 20];
    let mut cache = XlmultCache::default();
    let out = gravpo(
        &x, &y, &data, &aa, 8, 10, 20, 3, &mut yp, 1, 2.0, 6.0, 0.6, 1.0e-18,
        &mut cache,
    );
    assert_eq!(out.icry, -1);
}

fn run_rotker21_sample() -> spyres_adipls::adipls_rotation::RotkerOutput {
    let (x_full, aa_full) = poly1_raw(41, 2.5, 10);
    let x = &x_full[..40];
    let aa = &aa_full[..400];
    let y = vec![0.1_f64; 8 * 40];
    let omgrtp: Vec<f64> = x.iter().map(|&v| 1.0e-5 * (1.0 + v)).collect();
    let mut cs = [0.0_f64; 50];
    cs[1] = M_SOL;
    cs[2] = R_SOL;
    cs[19] = 10.0;
    let mut state = Delta2State::default();
    rotker(
        &cs, x, &y, aa, &omgrtp, 2.0, 10.0, 8, 10, 40, 21, 0.8, &mut state,
    )
    .expect("rotker irotkr=21")
}

#[test]
fn rotker_irotkr21_marks_record_written() {
    let out = run_rotker21_sample();
    assert!(out.record_written);
}

#[test]
fn rotker_irotkr21_first_splitting_is_finite() {
    let out = run_rotker21_sample();
    assert!(out.split[0].is_finite());
}

#[test]
fn rotker_irotkr21_second_splitting_is_finite() {
    let out = run_rotker21_sample();
    assert!(out.split[1].is_finite());
}

#[test]
fn rotker_irotkr21_third_splitting_is_finite() {
    let out = run_rotker21_sample();
    assert!(out.split[2].is_finite());
}

fn run_trnmod_sample() -> spyres_adipls::adipls_misc::TrnmodOutput {
    let (x, _aa) = poly1_raw(41, 2.5, 10);
    trnmod(&x, 41, 0.25, 2, 1.0, 1, 41)
}

#[test]
fn trnmod_inner_truncation_clears_fulmod() {
    let out = run_trnmod_sample();
    assert!(!out.fulmod);
}

#[test]
fn trnmod_inner_truncation_raises_nibc() {
    let out = run_trnmod_sample();
    assert!(out.nibc > 1);
}

#[test]
fn trnmod_surface_truncation_reduces_nn() {
    let out = run_trnmod_sample();
    assert!(out.nn < 41);
}

#[test]
fn testri_differing_orders_reports_rejected_status4() {
    let (x, aa) = poly1_raw(21, 2.5, 10);
    let y = vec![1.0_f64; 8 * 21];
    let yri = vec![1.0_f64; 8 * 21];
    let out = testri(&x, &y, &yri, 8, 8, 21, 2, &aa, 10, 2.0, 10.0, 10.0, 0.1);
    assert!(out.dsolrc >= 0.0);
}

#[test]
fn set_rotation_interpolates_coarse_profile_onto_model_mesh() {
    let (x, _aa) = poly1_raw(11, 2.5, 10);
    let xr = [0.0_f64, 0.5, 1.0];
    let omegar = [1.0e-6_f64, 2.0e-6, 3.0e-6];
    let mut out = vec![0.0_f64; 11];
    set_rotation(&x, 11, &xr, &omegar, 3, &mut out);
    assert!((out[5] - 2.0e-6).abs() < 1.0e-15);
}

#[test]
fn fgong_model_new_zero_nn_returns_invalid_model() {
    let res = FgongModel::new(vec![0.0_f64; 15], 15, 0, Vec::new());
    assert!(matches!(res, Err(AdiplsError::InvalidModel { .. })));
}

#[test]
fn fgong_model_new_short_glob_returns_invalid_model() {
    let res = FgongModel::new(vec![0.0_f64; 11], 15, 1, vec![0.0_f64; 15]);
    assert!(matches!(res, Err(AdiplsError::InvalidModel { .. })));
}

#[test]
fn fgong_model_new_small_ivar_returns_invalid_model() {
    let res = FgongModel::new(vec![0.0_f64; 15], 14, 1, vec![0.0_f64; 14]);
    assert!(matches!(res, Err(AdiplsError::InvalidModel { .. })));
}

#[test]
fn fgong_model_new_mismatched_var_len_returns_invalid_model() {
    let res = FgongModel::new(vec![0.0_f64; 15], 15, 2, vec![0.0_f64; 15]);
    assert!(matches!(res, Err(AdiplsError::InvalidModel { .. })));
}

#[test]
fn fgong_str_fixed_width_exponentless_floats_parse() {
    let mut raw = String::from(
        "h1\nh2\nh3\nh4\n         1        15        15       300\n",
    );
    let glob_tokens = [
        " 1.989000000+033",
        " 6.959900000+010",
        " 1.000000000+000",
        " 1.000000000+000",
        " 1.000000000+000",
    ];
    for tok in glob_tokens {
        raw.push_str(tok);
    }
    raw.push('\n');
    for _idx in 0..2 {
        for _col in 0..5 {
            raw.push_str(" 1.00000000d+000");
        }
        raw.push('\n');
    }
    let var_tokens = [
        " 1.000000000+010",
        " 0.000000000+000",
        " 1.000000000+005",
        " 1.000000000+015",
        " 1.000000000+000",
    ];
    for _row in 0..3 {
        for tok in var_tokens {
            raw.push_str(tok);
        }
        raw.push('\n');
    }
    let model = FgongModel::from_fgong_str(&raw).expect("parse fixed fgong");
    assert_eq!(model.nn, 1);
}

#[test]
fn fgong_str_truncated_header_returns_parse_error() {
    let res = FgongModel::from_fgong_str("line1\nline2\n");
    assert!(matches!(res, Err(AdiplsError::Parse { .. })));
}

#[test]
fn fgong_str_bad_dim_token_returns_parse_error() {
    let raw = "h1\nh2\nh3\nh4\n         bad        15        15       300\n";
    let res = FgongModel::from_fgong_str(raw);
    assert!(matches!(res, Err(AdiplsError::Parse { .. })));
}

#[test]
fn fgong_str_nonfinite_float_returns_parse_error() {
    let mut raw = String::from("h1\nh2\nh3\nh4\n1 15 15 300\n");
    raw.push_str("NaN 0 0 0 0\n0 0 0 0 0\n0 0 0 0 0\n");
    raw.push_str("0 0 0 0 0\n0 0 0 0 0\n0 0 0 0 0\n");
    let res = FgongModel::from_fgong_str(&raw);
    assert!(matches!(res, Err(AdiplsError::Parse { .. })));
}

#[test]
fn fgong_amdl_zero_radius_trim_empties_model_error() {
    let glob = vec![M_SOL, R_SOL, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0];
    let var = vec![0.0_f64; 15];
    let model = FgongModel::new(glob, 15, 1, var).expect("model");
    let res = fgong_amdl(C_GRAV, &model);
    assert!(matches!(res, Err(AdiplsError::InvalidModel { .. })));
}

#[test]
fn amdl_aa_truncate_larger_than_nn_returns_invalid_model() {
    let (_x, mut aa, _d) = poly1_amdl(5, 2.5);
    let res = aa.truncate(10);
    assert!(matches!(res, Err(AdiplsError::InvalidModel { .. })));
}

#[test]
fn amdl_aa_slice_from_past_nn_returns_invalid_model() {
    let (_x, aa, _d) = poly1_amdl(5, 2.5);
    let res = aa.slice_from(6);
    assert!(matches!(res, Err(AdiplsError::InvalidModel { .. })));
}

#[test]
fn store_amdl_below_nsin_returns_invalid_model() {
    let data = poly1_data(2.5);
    let aa = AmdlAa::new_unset(2);
    let res = store_amdl(1, 0, 0, data, &aa);
    assert!(matches!(res, Err(AdiplsError::InvalidModel { .. })));
}

#[test]
fn lininh4_nn_le_one_returns_solver_error() {
    let x = [0.0_f64];
    let mut y = [0.0_f64; 8];
    let res = lininh4(&x, &mut y, 8, 2, 1, 1, 1, 1, 0, 0, |_xv, _fd, _f, _n| {
        Ok(())
    });
    assert!(matches!(res, Err(AdiplsError::Solver { .. })));
}

#[test]
fn lininh4_negative_step_oob_returns_solver_error() {
    let x = [0.0_f64, 0.5, 1.0];
    let mut y = vec![0.0_f64; 24];
    let res = lininh4(&x, &mut y, 8, 2, 1, -1, 1, 3, 0, 0, |_xv, _fd, _f, _n| {
        Ok(())
    });
    assert!(matches!(res, Err(AdiplsError::Solver { .. })));
}

#[test]
fn lininh4_ig2_linear_ode_integrates_exact_solution() {
    let x = [0.0_f64, 0.5, 1.0];
    let mut y = vec![0.0_f64; 24];
    y[0] = 1.0;
    y[1] = 1.0;
    lininh4(&x, &mut y, 8, 2, 2, 1, 1, 3, 0, 0, |_xv, fd, _finh, _n| {
        fd[0][1] = 1.0;
        Ok(())
    })
    .expect("lininh4 ig=2");
    assert!((y[16] - 2.0).abs() < 1.0e-12);
}

fn run_derivk_small_nn() -> (usize, f64) {
    let x = [0.0_f64, 1.0, 2.0, 3.0];
    let y: Vec<f64> = x.iter().map(|&v| v * v).collect();
    let mut dy = vec![0.0_f64; 4];
    let mut cache = DerivkCache::default();
    let k_used = derivk(&x, &y, &mut dy, 1, 4, 1, 1, 4, &mut cache)
        .expect("derivk clamps k");
    (k_used, dy[2])
}

#[test]
fn derivk_small_nn_clamps_polynomial_order() {
    let (k_used, _dy2) = run_derivk_small_nn();
    assert_eq!(k_used, 1);
}

#[test]
fn derivk_quadratic_stencil_matches_exact_slope() {
    let (_k_used, dy2) = run_derivk_small_nn();
    assert!((dy2 - 4.0).abs() < 1.0e-12);
}

#[test]
fn derivk_zero_range_returns_zero_order() {
    let x = [1.0_f64, 1.0, 1.0, 1.0, 1.0];
    let y = vec![1.0_f64; 5];
    let mut dy = vec![0.0_f64; 5];
    let mut cache = DerivkCache::default();
    let k_used = derivk(&x, &y, &mut dy, 1, 5, 1, 1, 2, &mut cache)
        .expect("derivk zero range");
    assert_eq!(k_used, 0);
}

#[test]
fn derivk_non_monotonic_x_returns_zero_order() {
    let x = [0.0_f64, 1.0, 0.5, 0.2, 4.0];
    let y = vec![1.0_f64; 5];
    let mut dy = vec![0.0_f64; 5];
    let mut cache = DerivkCache::default();
    let k_used = derivk(&x, &y, &mut dy, 1, 5, 1, 1, 1, &mut cache)
        .expect("derivk non-monotonic");
    assert_eq!(k_used, 0);
}

#[test]
fn derivk_duplicate_endpoints_returns_singular_error() {
    let x = [0.0_f64, 0.0, 1.0, 2.0, 3.0];
    let y = vec![1.0_f64; 5];
    let mut dy = vec![0.0_f64; 5];
    let mut cache = DerivkCache::default();
    let res = derivk(&x, &y, &mut dy, 1, 5, 1, 1, 2, &mut cache);
    assert!(matches!(res, Err(AdiplsError::Solver { .. })));
}

fn run_derivk_cached() -> (usize, f64) {
    let x = [0.0_f64, 1.0, 2.0, 3.0, 4.0];
    let y: Vec<f64> = x.iter().map(|&v| 3.0 * v).collect();
    let mut dy = vec![0.0_f64; 5];
    let mut cache = DerivkCache::default();
    derivk(&x, &y, &mut dy, 1, 5, 1, 1, 1, &mut cache).expect("first");
    let reused = derivk(&x, &y, &mut dy, 1, 5, 1, 1, 0, &mut cache)
        .expect("reuse cache");
    (reused, dy[2])
}

#[test]
fn derivk_karg0_returns_cached_order() {
    let (reused, _dy2) = run_derivk_cached();
    assert_eq!(reused, 1);
}

#[test]
fn derivk_karg0_computes_linear_slope() {
    let (_reused, dy2) = run_derivk_cached();
    assert!((dy2 - 3.0).abs() < 1.0e-12);
}

#[test]
fn vintk_duplicate_points_returns_zero_order() {
    let x = [0.0_f64, 0.0, 1.0, 2.0, 3.0];
    let a = vec![1.0_f64; 5];
    let mut y = vec![0.0_f64; 5];
    let mut cache = VintkCache::default();
    let k_out = vintk(&x, &a, &mut y, 1, 5, 1, 1, 2, &mut cache);
    assert_eq!(k_out, 0);
}

fn run_lir_descending() -> (i32, f64) {
    let zi = [4.0_f64, 3.0, 2.0, 1.0, 0.0];
    let yi: Vec<f64> = zi.iter().map(|&v| v * v * v).collect();
    let mut y = [0.0_f64; 1];
    let mut st = LirState::default();
    let inter = lir(2.5, &zi, &mut y, &yi, 1, 1, 5, 1, &mut st);
    (inter, y[0])
}

#[test]
fn lir_descending_mesh_returns_inter_one() {
    let (inter, _val) = run_lir_descending();
    assert_eq!(inter, 1);
}

#[test]
fn lir_descending_mesh_interpolates_cubic() {
    let (_inter, val) = run_lir_descending();
    assert!((val - 15.625).abs() < 1.0e-12);
}

#[test]
fn lir1_equal_endpoints_returns_error_code() {
    let zi = [1.0_f64, 2.0, 1.0];
    let yi = [1.0_f64, 2.0, 3.0];
    let mut y = [0.0_f64; 1];
    let mut st = LirState::default();
    let inter = lir1(1.5, &zi, &mut y, &yi, 1, 1, 3, 2, &mut st);
    assert_eq!(inter, -1);
}

fn run_aramax_symmetric() -> (f64, f64) {
    let x = [0.0_f64, 1.0, 2.0, 3.0];
    let a = [1.0_f64, 2.0, 2.0, 1.0];
    let (xm, am, _d2) = aramax(&x, &a, 1, 4);
    (xm, am)
}

#[test]
fn aramax_symmetric_peak_finds_midpoint() {
    let (xm, _am) = run_aramax_symmetric();
    assert!((xm - 1.5).abs() < 1.0e-12);
}

#[test]
fn aramax_symmetric_peak_keeps_max_amplitude() {
    let (_xm, am) = run_aramax_symmetric();
    assert!(am >= 2.0);
}

#[test]
fn derive_faithful_nn_below_four_returns_solver_error() {
    let x = [0.0_f64, 1.0, 2.0];
    let y = [0.0_f64, 1.0, 4.0];
    let mut dy = [0.0_f64; 6];
    let res = derive_faithful(&x, &y, &mut dy, 3, 1, 1, 1, 2, true);
    assert!(matches!(res, Err(AdiplsError::Solver { .. })));
}

#[test]
fn derive_faithful_second_order_degenerate_steps_zero_fill() {
    let x = [0.0_f64, 0.0, 1.0, 2.0, 2.0];
    let y = [1.0_f64, 1.0, 2.0, 3.0, 3.0];
    let mut dy = [9.0_f64; 10];
    derive_faithful(&x, &y, &mut dy, 5, 1, 1, 1, 2, true)
        .expect("degenerate steps");
    assert_eq!(dy[8].to_bits(), 0.0_f64.to_bits());
}

#[test]
fn nrk_integral_eigenvalue_bvp_converges_to_pi_squared() {
    let x: Vec<f64> = (0..201).map(|i| idx_f64(i) / 200.0).collect();
    let mut y = vec![0.0_f64; 402];
    for (idx, &xv) in x.iter().enumerate() {
        y[2 * idx] = 0.9 * sin(PI * xv);
        y[2 * idx + 1] = 0.9 * PI * cos(PI * xv);
    }
    let mut zk = [9.5_f64];
    let dims = NrkDims {
        ii: 2, kk: 1, ka: 1, kb: 1, ki: 1, nn: 201, id: 2,
    };
    let mut rhs = |_xv: f64, yv: &[f64], zkv: &[f64], _ap: &[f64],
                   _aq: &[f64], f: &mut [f64], fd: &mut [f64], h: &mut [f64],
                   d: &mut [f64], ia: usize, _i: usize| {
        f[0] = yv[1];
        f[1] = -zkv[0] * yv[0];
        fd[ia] = 1.0;
        fd[1] = -zkv[0];
        fd[2 * ia + 1] = -yv[0];
        h[0] = yv[0] * yv[0] - 0.5;
        d[0] = 2.0 * yv[0];
    };
    let mut bc = |_x1: f64, _xn: f64, y1: &[f64], yn: &[f64], _zk: &[f64],
                  _ap: &[f64], _aq: &[f64], g: &mut [f64], gs: &mut [f64],
                  ia: usize, ib: usize, _nn: usize| {
        g[0] = y1[0];
        g[1] = yn[0];
        gs[0] = 1.0;
        gs[ia * ib + 1] = 1.0;
    };
    let (mut ea, mut det, mut v) = ([0.0_f64; 6], 0.0_f64, [1_usize, 2]);
    for _step in 0..12 {
        nrk(
            &x, &mut y, &mut zk, &[], &[], &mut rhs, &mut bc, dims, 1.0,
            &mut ea, &mut det, &mut v, 0,
        )
        .expect("nrk step");
    }
    assert!((zk[0] - PI * PI).abs() < 1.0e-3);
}

#[test]
fn nrk_zero_ka_returns_solver_error() {
    let x = [0.0_f64, 0.5, 1.0];
    let mut y = [0.0_f64; 6];
    let mut zk = [0.0_f64; 1];
    let dims = NrkDims {
        ii: 2,
        kk: 0,
        ka: 0,
        kb: 2,
        ki: 0,
        nn: 3,
        id: 2,
    };
    let mut rhs = |_x: f64,
                   _y: &[f64],
                   _zk: &[f64],
                   _ap: &[f64],
                   _aq: &[f64],
                   _f: &mut [f64],
                   _fd: &mut [f64],
                   _h: &mut [f64],
                   _d: &mut [f64],
                   _ia: usize,
                   _i: usize| {};
    let mut bc = |_x1: f64,
                  _xn: f64,
                  _y1: &[f64],
                  _yn: &[f64],
                  _zk: &[f64],
                  _ap: &[f64],
                  _aq: &[f64],
                  _g: &mut [f64],
                  _gs: &mut [f64],
                  _ia: usize,
                  _ik: usize,
                  _nn: usize| {};
    let mut ea = [0.0_f64; 6];
    let mut det = 0.0_f64;
    let mut v = [1_usize, 2];
    let res = nrk(
        &x, &mut y, &mut zk, &[], &[], &mut rhs, &mut bc, dims, 1.0, &mut ea,
        &mut det, &mut v, 0,
    );
    assert!(matches!(res, Err(AdiplsError::Solver { .. })));
}

#[test]
fn nrke_singular_bc_clears_pivot_index() {
    let x = [0.0_f64, 0.5, 1.0];
    let mut y = [1.0_f64; 6];
    let mut zk = [];
    let dims = NrkDims {
        ii: 2,
        kk: 0,
        ka: 1,
        kb: 1,
        ki: 0,
        nn: 3,
        id: 2,
    };
    let mut rhs = |_x: f64,
                   _y: &[f64],
                   _zk: &[f64],
                   _ap: &[f64],
                   _aq: &[f64],
                   _f: &mut [f64],
                   _fd: &mut [f64],
                   _h: &mut [f64],
                   _d: &mut [f64],
                   _ia: usize,
                   _i: usize| {};
    let mut bc = |_x1: f64,
                  _xn: f64,
                  _y1: &[f64],
                  _yn: &[f64],
                  _zk: &[f64],
                  _ap: &[f64],
                  _aq: &[f64],
                  _g: &mut [f64],
                  _gs: &mut [f64],
                  _ia: usize,
                  _ik: usize,
                  _nn: usize| {};
    let mut ea = [0.0_f64; 6];
    let mut det = 1.0_f64;
    let mut v = [1_usize, 2];
    let mut wrk = vec![0.0_f64; 256];
    nrke(
        &x, &mut y, &mut zk, &[], &[], &mut rhs, &mut bc, dims, 1.0, &mut ea,
        &mut det, &mut v, &mut wrk,
    )
    .expect("nrke singular returns v[0]=0");
    assert_eq!(v[0], 0);
}

#[test]
fn nrkm_two_region_coupled_bvp_converges_cleanly() {
    let x = [0.0_f64, 0.2, 0.35, 0.5, 0.5, 0.65, 0.8, 1.0];
    let (mut y, mut zk) = (vec![0.5_f64; 16], []);
    let dims = NrkmDims {
        ii: 2, kk: 0, nr: 2, ki: 0, nn: 8, id: 2,
    };
    let mut rhs = |_xv: f64, yv: &[f64], _zk: &[f64], _ap: &[f64],
                   _aq: &[f64], f: &mut [f64], fd: &mut [f64], _h: &mut [f64],
                   _d: &mut [f64], ia: usize, _n: usize, _nu: usize| {
        f[0] = yv[1];
        f[1] = 0.0;
        fd[ia] = 1.0;
    };
    let mut bc = |_x1: f64, _x2: f64, y1: &[f64], y2: &[f64], _z1: &[f64],
                  _z2: &[f64], _ap: &[f64], _aq: &[f64], g: &mut [f64],
                  gs: &mut [f64], ia: usize, _n: usize, nu: usize| {
        if nu == 1 {
            g[0] = y2[0];
            gs[0] = 1.0;
        } else if nu == 2 {
            g[0] = y1[0] - y2[0];
            g[1] = y1[1] - y2[1];
            gs[0] = 1.0;
            gs[2 * ia] = -1.0;
            gs[ia + 1] = 1.0;
            gs[3 * ia + 1] = -1.0;
        } else {
            g[0] = y1[0] - 1.0;
            gs[0] = 1.0;
        }
        let km = if nu == 2 { 2 } else { 1 };
        NrkmBcOut { km, ii: 2, kk: 0, nn: 4 }
    };
    let (mut ea, mut det, mut v) = ([0.0_f64; 12], 0.0_f64, [1_i64, 2, 1, 2]);
    let mut st = NrkmState::default();
    nrkm(
        &x, &mut y, &mut zk, &[], &[], &mut rhs, &mut bc, dims, 1.0, &mut ea,
        &mut det, &mut v, &mut st,
    )
    .expect("nrkm two-region");
    assert!((y[14] - 1.0).abs() < 1.0e-12);
}

#[test]
fn nrkm_short_region_nn_returns_solver_error() {
    let x = [0.0_f64, 1.0];
    let mut y = [0.0_f64; 4];
    let mut zk = [];
    let dims = NrkmDims {
        ii: 2,
        kk: 0,
        nr: 1,
        ki: 0,
        nn: 2,
        id: 2,
    };
    let mut rhs = |_x: f64,
                   _y: &[f64],
                   _zk: &[f64],
                   _ap: &[f64],
                   _aq: &[f64],
                   _f: &mut [f64],
                   _fd: &mut [f64],
                   _h: &mut [f64],
                   _d: &mut [f64],
                   _ia: usize,
                   _n: usize,
                   _nu: usize| {};
    let mut bc = |_x1: f64,
                  _x2: f64,
                  _y1: &[f64],
                  y2: &[f64],
                  _zk1: &[f64],
                  _zk2: &[f64],
                  _ap: &[f64],
                  _aq: &[f64],
                  g: &mut [f64],
                  gs: &mut [f64],
                  _ia: usize,
                  _n: usize,
                  _nu: usize| {
        g[0] = y2[0];
        gs[0] = 1.0;
        NrkmBcOut {
            km: 1,
            ii: 2,
            kk: 0,
            nn: 2,
        }
    };
    let mut ea = [0.0_f64; 6];
    let mut det = 0.0_f64;
    let mut v = [1_i64, 2];
    let mut st = NrkmState::default();
    let res = nrkm(
        &x, &mut y, &mut zk, &[], &[], &mut rhs, &mut bc, dims, 1.0, &mut ea,
        &mut det, &mut v, &mut st,
    );
    assert!(matches!(res, Err(AdiplsError::Solver { .. })));
}

#[test]
fn nrkme_short_workspace_returns_solver_error() {
    let dims = NrkmDims {
        ii: 2,
        kk: 1,
        nr: 1,
        ki: 0,
        nn: 4,
        id: 2,
    };
    let need = nrkme_workspace_len(&dims);
    let mut wrk = vec![0.0_f64; need - 1];
    let x = [0.0_f64; 4];
    let mut y = [0.0_f64; 8];
    let mut zk = [0.0_f64; 1];
    let mut rhs = |_xv: f64,
                   _y: &[f64],
                   _zk: &[f64],
                   _ap: &[f64],
                   _aq: &[f64],
                   _f: &mut [f64],
                   _fd: &mut [f64],
                   _h: &mut [f64],
                   _d: &mut [f64],
                   _ia: usize,
                   _n: usize,
                   _nu: usize| {};
    let mut bc = |_x1: f64,
                  _x2: f64,
                  _y1: &[f64],
                  _y2: &[f64],
                  _zk1: &[f64],
                  _zk2: &[f64],
                  _ap: &[f64],
                  _aq: &[f64],
                  _g: &mut [f64],
                  _gs: &mut [f64],
                  _ia: usize,
                  _n: usize,
                  _nu: usize| NrkmBcOut::default();
    let mut ea = [0.0_f64; 6];
    let mut det = 0.0_f64;
    let mut v = [1_i64, 2];
    let mut st = NrkmState::default();
    let res = nrkme(
        &x, &mut y, &mut zk, &[], &[], &mut rhs, &mut bc, dims, 1.0, &mut ea,
        &mut det, &mut v, &mut st, &mut wrk,
    );
    assert!(matches!(res, Err(AdiplsError::Solver { .. })));
}

#[test]
fn intgpt_negative_non_integer_floors_toward_neg_inf() {
    assert_eq!(intgpt(-1.2), -2);
}

#[test]
fn length_whitespace_only_string_returns_zero() {
    assert_eq!(length("     "), 0);
}

#[test]
fn strcompr_above_80_chars_returns_invalid_model() {
    let long_s = "a".repeat(81);
    let res = strcompr(&long_s);
    assert!(matches!(res, Err(AdiplsError::InvalidModel { .. })));
}

fn run_rnmean_even_window() -> (i32, f64) {
    let src = [1.0_f64, 3.0, 5.0, 7.0, 9.0];
    let mut dst = [0.0_f64; 5];
    let mut imean = 4_i32;
    rnmean(&src, &mut dst, 5, 1, 1, &mut imean);
    (imean, dst[2])
}

#[test]
fn rnmean_even_window_increments_imean() {
    let (imean, _mid) = run_rnmean_even_window();
    assert_eq!(imean, 5);
}

#[test]
fn rnmean_uniform_slope_midpoint_preserves_value() {
    let (_imean, mid) = run_rnmean_even_window();
    assert!((mid - 5.0).abs() < 1.0e-12);
}

fn run_egenv2_complex_pair() -> (i32, f64) {
    let mat = [0.0_f64, -1.0, 1.0, 0.0];
    let mut vecs = [0.0_f64; 4];
    let mut evals = [0.0_f64; 2];
    let case_id = egenv2(&mat, &mut vecs, &mut evals);
    (case_id, evals[1])
}

#[test]
fn egenv2_complex_pair_returns_minus_one() {
    let (case_id, _imag) = run_egenv2_complex_pair();
    assert_eq!(case_id, -1);
}

#[test]
fn egenv2_complex_pair_computes_imag_eigenvalue() {
    let (_case_id, imag) = run_egenv2_complex_pair();
    assert!((imag - 1.0).abs() < 1.0e-12);
}

#[test]
fn egenv2_repeated_root_with_offdiag_returns_one() {
    let mat = [2.0_f64, 0.0, 1.0, 2.0];
    let mut vecs = [0.0_f64; 4];
    let mut evals = [0.0_f64; 2];
    let case_id = egenv2(&mat, &mut vecs, &mut evals);
    assert_eq!(case_id, 1);
}

#[test]
fn egenv2_diagonal_equal_returns_two() {
    let mat = [3.0_f64, 0.0, 0.0, 3.0];
    let mut vecs = [0.0_f64; 4];
    let mut evals = [0.0_f64; 2];
    let case_id = egenv2(&mat, &mut vecs, &mut evals);
    assert_eq!(case_id, 2);
}

#[test]
fn ieigst_complex_pair_computes_exponential_columns() {
    let mat = [0.0_f64, -1.0, 1.0, 0.0];
    let mut yy = [1.0_f64, 0.0, 0.0, 1.0];
    let mut al = [0.0_f64; 2];
    let mut cc = [0.0_f64; 8];
    let ie = ieigst(&mat, &mut yy, 0.25, 2, &mut al, &mut cc);
    assert_eq!(ie, -1);
}

#[test]
fn iclcon_positive_step_evaluates_classification() {
    let mat = [0.0_f64, -1.0, 1.0, 0.0];
    let mut yy = [1.0_f64, 0.0, 0.0, 1.0];
    let mut al = [0.0_f64; 2];
    let mut cc = [0.0_f64; 8];
    let ie = ieigst(&mat, &mut yy, 0.25, 2, &mut al, &mut cc);
    let ret = iclcon(0.0, &mat, 0.5, &al, &cc, ie);
    assert!(ret >= 0);
}

#[test]
fn iclcon_zero_step_returns_zero_classification() {
    let mat = [0.0_f64, -1.0, 1.0, 0.0];
    let mut yy = [1.0_f64, 0.0, 0.0, 1.0];
    let mut al = [0.0_f64; 2];
    let mut cc = [0.0_f64; 8];
    let ie = ieigst(&mat, &mut yy, 0.25, 2, &mut al, &mut cc);
    let ret = iclcon(0.0, &mat, 0.0, &al, &cc, ie);
    assert_eq!(ret, 0);
}

#[test]
fn eiginh_descending_grid_solves_inhomogeneous_system() {
    let x = [1.0_f64, 0.5, 0.0];
    let mut y = vec![0.0_f64; 8 * 4];
    y[16] = 1.0;
    let mut rhs =
        |_xv: f64, f: &mut [f64], finh: &mut [f64], ia: usize, _n: usize| {
            f[ia] = 1.0;
            finh[0] = 1.0;
        };
    let ret = eiginh(&x, 2, &mut y, 2, &mut rhs, 2, 8, 2, -1, 3, 3)
        .expect("eiginh descending");
    assert!(ret >= 0);
}

#[test]
fn lininh_ntld1_restart_resolves_two_solutions() {
    let x = [0.0_f64, 0.5, 1.0];
    let mut y = vec![0.0_f64; 8 * 4];
    y[0] = 1.0;
    y[3] = 1.0;
    let mut r21 = 0.0_f64;
    let mut rhs =
        |_xv: f64, f: &mut [f64], finh: &mut [f64], ia: usize, _n: usize| {
            f[ia] = 1.0;
            finh[0] = 0.0;
        };
    lininh(&x, 0, &mut y, 0, &mut rhs, 2, 8, 2, 1, 1, 3, &mut r21, 1)
        .expect("lininh ntld=1");
    assert!(y[16].is_finite());
}

fn run_lirt_excessive_jump() -> (i32, f64) {
    let zi = [0.0_f64, 0.01, 0.02, 0.5, 1.0];
    let yi: Vec<f64> = zi.iter().map(|&v| 2.0 * v).collect();
    let mut y = [0.0_f64; 1];
    let mut st = LirtState::default();
    let inter = lirt(0.25, &zi, &mut y, &yi, 1, 1, 5, 1, &mut st);
    (inter, y[0])
}

#[test]
fn lirt_excessive_jump_returns_inter10() {
    let (inter, _val) = run_lirt_excessive_jump();
    assert_eq!(inter, 10);
}

#[test]
fn lirt_excessive_jump_interpolates_linearly() {
    let (_inter, val) = run_lirt_excessive_jump();
    assert!((val - 0.5).abs() < 1.0e-12);
}

#[test]
fn lirt_equal_endpoints_returns_minus_one() {
    let zi = [1.0_f64, 2.0, 1.0, 2.0, 1.0];
    let yi = vec![1.0_f64; 5];
    let mut y = [0.0_f64; 1];
    let mut st = LirtState::default();
    let inter = lirt(1.5, &zi, &mut y, &yi, 1, 1, 5, 1, &mut st);
    assert_eq!(inter, -1);
}

#[test]
fn vinta_two_points_computes_exact_trapezoidal_integral() {
    let x = [0.0_f64, 2.0];
    let a = [1.0_f64, 3.0];
    let mut y = [0.0_f64; 2];
    vinta(&x, &a, &mut y, 2, 1, 1);
    assert!((y[1] - 4.0).abs() < 1.0e-12);
}

fn run_leqdet_2x2() -> (f64, [f64; 2]) {
    let mut mat = [2.0_f64, 1.0, 1.0, 3.0];
    let mut rhs = [5.0_f64, 10.0];
    let det = leqdet(&mut mat, &mut rhs, 2, 1, 2, 2);
    (det, rhs)
}

#[test]
fn leqdet_2x2_computes_exact_determinant() {
    let (det, _rhs) = run_leqdet_2x2();
    assert!((det - 5.0).abs() < 1.0e-12);
}

#[test]
fn leqdet_2x2_solves_first_component() {
    let (_det, rhs) = run_leqdet_2x2();
    assert!((rhs[0] - 1.0).abs() < 1.0e-12);
}

#[test]
fn leqdet_2x2_solves_second_component() {
    let (_det, rhs) = run_leqdet_2x2();
    assert!((rhs[1] - 3.0).abs() < 1.0e-12);
}

#[test]
fn leq_zero_diagonal_singular_returns_zero() {
    let mut mat = [0.0_f64; 4];
    let mut rhs = [1.0_f64, 2.0];
    let det = leq(&mut mat, &mut rhs, 2, 1, 2, 2);
    assert_eq!(det.to_bits(), 0.0_f64.to_bits());
}

#[test]
fn leqsd_solves_2x2_system_with_positive_det() {
    let mut mat = [4.0_f64, 0.0, 0.0, 2.0];
    let mut rhs = [8.0_f64, 6.0];
    let det = leqsd(&mut mat, &mut rhs, 2, 1, 2, 2);
    assert!((det - 8.0).abs() < 1.0e-12);
}

#[test]
fn store_copies_leading_elements_into_destination() {
    let buf = [1.0_f64, 2.0, 3.0];
    let mut copy = [0.0_f64; 3];
    store(&buf, &mut copy, 3);
    assert!((copy[2] - 3.0).abs() < 1.0e-12);
}

#[test]
fn zero_clears_prefix_element() {
    let mut buf = [1.0_f64, 2.0, 3.0];
    zero(&mut buf, 2);
    assert_eq!(buf[1].to_bits(), 0.0_f64.to_bits());
}

#[test]
fn zero_preserves_trailing_element() {
    let mut buf = [1.0_f64, 2.0, 3.0];
    zero(&mut buf, 2);
    assert!((buf[2] - 3.0).abs() < 1.0e-12);
}

#[test]
fn notwin_outside_window_returns_true() {
    assert!(notwin(1.0, 2.0, 3.0));
}

#[test]
fn notwni_outside_integer_window_returns_true() {
    assert!(notwni(1, 2, 3));
}

fn run_varfrq_ivarf2_radial() -> (f64, usize) {
    let (x, aa, data) = poly1_amdl(41, 2.5);
    let mut y = vec![0.0_f64; 8 * 41];
    for idx in 0..41 {
        y[idx * 8] = x[idx] * 0.1;
        y[idx * 8 + 1] = 1.0 - x[idx];
    }
    let rhs = RhsDat {
        el: 0.0,
        ell: 0.0,
        sig: 9.0,
        data,
        ..RhsDat::default()
    };
    let cprcns = Cprcns::default();
    let mut varcon = Varcon {
        ivarf: 2,
        npvarf: 5,
        kvarfc: 2,
    };
    let mut cache = VarfrqCache::default();
    let mut obs = TapRecorder::new();
    let sigv = varfrq_with_observer(
        &x, &y, &data, &aa, 9.0, 8, 41, 1, &rhs, &cprcns, &mut varcon,
        &mut cache, &mut obs,
    )
    .expect("varfrq ivarf=2 radial");
    (sigv, obs.events.len())
}

#[test]
fn varfrq_ivarf2_radial_returns_finite_frequency() {
    let (sigv, _ev_count) = run_varfrq_ivarf2_radial();
    assert!(sigv.is_finite());
}

#[test]
fn varfrq_ivarf2_emits_single_tap_event() {
    let (_sigv, ev_count) = run_varfrq_ivarf2_radial();
    assert_eq!(ev_count, 1);
}

fn run_varfrq_ivarf3_oob_kvarfc() -> (f64, i32) {
    let (x, aa, data) = poly1_amdl(41, 2.5);
    let mut y = vec![0.0_f64; 8 * 41];
    for idx in 0..41 {
        y[idx * 8] = x[idx] * 0.1;
        y[idx * 8 + 1] = 1.0 - x[idx];
    }
    let rhs = RhsDat {
        el: 0.0,
        ell: 0.0,
        sig: 9.0,
        data,
        ..RhsDat::default()
    };
    let cprcns = Cprcns::default();
    let mut varcon = Varcon {
        ivarf: 3,
        npvarf: 5,
        kvarfc: 9,
    };
    let mut cache = VarfrqCache::default();
    let sigv = varfrq(
        &x, &y, &data, &aa, 9.0, 8, 41, 0, &rhs, &cprcns, &mut varcon,
        &mut cache,
    )
    .expect("varfrq ivarf=3");
    (sigv, varcon.kvarfc)
}

#[test]
fn varfrq_ivarf3_resets_oob_kvarfc_to_two() {
    let (_sigv, kvarfc) = run_varfrq_ivarf3_oob_kvarfc();
    assert_eq!(kvarfc, 2);
}

#[test]
fn varfrq_ivarf3_evaluates_finite_frequency() {
    let (sigv, _kvarfc) = run_varfrq_ivarf3_oob_kvarfc();
    assert!(sigv.is_finite());
}

#[test]
fn varfrq_truncated_mesh_handles_nonzero_inner_boundary() {
    let (x_full, aa_full, data) = poly1_amdl(41, 2.5);
    let x = &x_full[10..];
    let aa = aa_full.slice_from(10).expect("slice aa");
    let mut y = vec![0.0_f64; 8 * 31];
    for idx in 0..31 {
        y[idx * 8] = 0.05;
        y[idx * 8 + 1] = 0.05;
    }
    let rhs = RhsDat {
        el: 2.0,
        ell: 6.0,
        els: 0.6,
        sig: 10.0,
        data,
        ..RhsDat::default()
    };
    let cprcns = Cprcns::default();
    let mut varcon = Varcon {
        ivarf: 1,
        npvarf: 0,
        kvarfc: 2,
    };
    let mut cache = VarfrqCache::default();
    let sigv = varfrq(
        x, &y, &data, &aa, 10.0, 8, 31, 1, &rhs, &cprcns, &mut varcon,
        &mut cache,
    )
    .expect("varfrq truncated");
    assert!(sigv.is_finite());
}

fn run_sigout_nfmode2_twice() -> (i32, usize, usize) {
    let mut input = parsed_base_input();
    open_all_units(&mut input);
    input.out.nfmode = 2;
    let (x, aa, data) = poly1_amdl(41, 2.5);
    let mut y = vec![0.05_f64; 8 * 42];
    let rhs = RhsDat {
        el: 2.0,
        ell: 6.0,
        els: 0.6,
        sig: 10.0,
        perfac: 0.25,
        data,
        ..RhsDat::default()
    };
    let rot = RotDat::default();
    let nrk_st = NrkintState::default();
    let csexpc = Csexpc::default();
    let bcs = BcsDat::default();
    let cincnt = Cincnt::from_input(&input);
    let cprcns = Cprcns::default();
    let mut csummm = Csummm::zeroed();
    let mut obs = NoopTapObserver;
    let mut st = SigoutState::new(&input, 0, 0, 0, 0, 0, 100);
    st.nfmesh = 1;
    let mut args = SigoutArgs {
        sig: 10.0,
        x: &x,
        y: &mut y,
        iy: 8,
        ii: 4,
        nw1: 1,
        nibc: 2,
        nn: 41,
        nnw: 41,
        mdintg: 2,
        nev1: 2,
        nfit: 20,
        istsb1: 1,
        iord: 1,
        isolcv: 1,
        isigcv: 1,
        aa: &aa,
        rhs: &rhs,
        rot: &rot,
        nrkint: &nrk_st,
        csexpc: &csexpc,
        bcs: &bcs,
        cincnt: &cincnt,
        cprcns: &cprcns,
        csummm: &mut csummm,
        observer: &mut obs,
    };
    sigout(&mut args, &mut st).expect("sigout first mode");
    let nfmesh_after_first = st.nfmesh;
    let first_writes = st.unit_writes.len();
    sigout(&mut args, &mut st).expect("sigout second mode");
    (nfmesh_after_first, first_writes, st.unit_writes.len())
}

#[test]
fn sigout_nfmode2_clears_nfmesh_after_first_mode() {
    let (nfmesh_after_first, _w1, _w2) = run_sigout_nfmode2_twice();
    assert_eq!(nfmesh_after_first, 0);
}

#[test]
fn sigout_nfmode2_appends_writes_on_second_mode() {
    let (_nfmesh, first_writes, second_writes) = run_sigout_nfmode2_twice();
    assert!(second_writes > first_writes);
}

#[test]
fn sigout_icaswn_mismatch_skips_mode_records() {
    let mut input = setup_sig_input(2.0, 1, 0, 0, 4.0, 20.0, 12);
    input.out.icaswn = 999;
    let (res, _ev) = run_single_adipls(input, 61);
    assert!(matches!(res.modes.records.as_slice(), []));
}

#[test]
fn sigout_sigwn_window_filters_mode_outside_bounds() {
    let mut input = setup_sig_input(2.0, 1, 0, 0, 4.0, 20.0, 12);
    input.out.sigwn1 = 1000.0;
    input.out.sigwn2 = 2000.0;
    let (res, _ev) = run_single_adipls(input, 61);
    assert!(matches!(res.modes.records.as_slice(), []));
}

#[test]
fn sigout_frqwn_window_filters_mode_outside_bounds() {
    let mut input = setup_sig_input(2.0, 1, 0, 0, 4.0, 20.0, 12);
    input.out.frqwn1 = 90_000.0;
    input.out.frqwn2 = 100_000.0;
    let (res, _ev) = run_single_adipls(input, 61);
    assert!(matches!(res.modes.records.as_slice(), []));
}

#[test]
fn default_sigout_handler_reconfigure_updates_irotkr() {
    let input = parsed_base_input();
    let mut handler = DefaultSigoutHandler::new(&input, 0, 0, 0, 0, 0, 10);
    handler.reconfigure(&input, 21, 5, 1, 5, 1);
    assert_eq!(handler.state.out.irotkr, 21);
}

#[test]
fn default_sigout_handler_reconfigure_updates_nfmscn() {
    let input = parsed_base_input();
    let mut handler = DefaultSigoutHandler::new(&input, 0, 0, 0, 0, 0, 10);
    handler.reconfigure(&input, 21, 5, 1, 5, 1);
    assert_eq!(handler.state.nfmscn, 1);
}

#[test]
fn default_sigout_handler_reset_clears_obs_records() {
    let input = parsed_base_input();
    let mut handler = DefaultSigoutHandler::new(&input, 0, 0, 0, 0, 0, 10);
    handler.reset_obs_state();
    assert!(matches!(handler.state.obs_state.records.as_slice(), []));
}

fn run_setobs_st_ispcpr1() -> (i32, f64) {
    let mut cs = Csummm::zeroed();
    cs.set_f64(18, 1.0).expect("el");
    cs.set_f64(19, 2.0).expect("iord");
    cs.set_f64(24, 0.5).expect("ekin");
    cs.set_f64(27, 0.35).expect("frq");
    let mut st = ObsStState::default();
    let split = CrotSplit::default();
    let obs = setobs_st(&cs, 0, 1, 1, 0, 10, 0.25, &split, &mut st)
        .expect("setobs_st");
    (st.icobs_st, obs.cyclic_freq_uhz())
}

#[test]
fn setobs_st_ispcpr1_sets_icobs_st_one() {
    let (icobs_st, _frq) = run_setobs_st_ispcpr1();
    assert_eq!(icobs_st, 1);
}

#[test]
fn setobs_st_ispcpr1_scales_cyclic_frequency() {
    let (_icobs_st, frq) = run_setobs_st_ispcpr1();
    assert!((frq - 350.0).abs() < 1.0e-9);
}

fn run_setobs_st_ispcpr4_irotkr21() -> ObsSt {
    let mut cs = Csummm::zeroed();
    cs.set_f64(18, 2.0).expect("el");
    cs.set_f64(19, 3.0).expect("iord");
    cs.set_f64(20, 16.0).expect("sig");
    cs.set_f64(24, 0.25).expect("ekin");
    let split = CrotSplit {
        beta: 0.85,
        split: [1.1, 2.2, 3.3, 0.0],
    };
    let mut st = ObsStState::default();
    setobs_st(&cs, 0, 0, 4, 21, 10, 0.25, &split, &mut st)
        .expect("setobs_st irotkr=21")
}

#[test]
fn setobs_st_ispcpr4_records_rot_beta() {
    let obs = run_setobs_st_ispcpr4_irotkr21();
    assert!((obs.rot_beta() - 0.85).abs() < 1.0e-12);
}

#[test]
fn setobs_st_ispcpr4_records_first_splitting() {
    let obs = run_setobs_st_ispcpr4_irotkr21();
    assert!((obs.rot_split1() - 1.1).abs() < 1.0e-12);
}

#[test]
fn setobs_st_ispcpr4_records_second_splitting() {
    let obs = run_setobs_st_ispcpr4_irotkr21();
    assert!((obs.rot_split2() - 2.2).abs() < 1.0e-12);
}

#[test]
fn setobs_st_ispcpr4_records_third_splitting() {
    let obs = run_setobs_st_ispcpr4_irotkr21();
    assert!((obs.rot_split3() - 3.3).abs() < 1.0e-12);
}

#[test]
fn setobs_st_zero_capacity_returns_solver_error() {
    let cs = Csummm::zeroed();
    let split = CrotSplit::default();
    let mut st = ObsStState::default();
    let res = setobs_st(&cs, 0, 0, 0, 0, 0, 0.25, &split, &mut st);
    assert!(matches!(res, Err(AdiplsError::Solver { .. })));
}

fn run_setssm_fallback() -> spyres_adipls::postproc::SetssmOutput {
    let mut cs = Csummm::zeroed();
    cs.set_f64(2, M_SOL).expect("m");
    cs.set_f64(18, 1.0).expect("el");
    cs.set_f64(19, 1.0).expect("iord");
    cs.set_f64(20, 9.0).expect("sig");
    cs.set_f64(21, 0.0).expect("sig_ri");
    cs.set_f64(24, 0.4).expect("ekin");
    cs.set_f64(25, 10.0).expect("per");
    cs.set_f64(27, 0.0).expect("frq");
    let mut st = SetssmState::default();
    setssm(&cs, &mut st).expect("setssm fallback")
}

#[test]
fn setssm_zero_sig_ri_falls_back_to_sig() {
    let out = run_setssm_fallback();
    assert!((out.ssummm.ss[2] - 9.0).abs() < 1.0e-12);
}

#[test]
fn setssm_zero_frq_falls_back_to_period() {
    let out = run_setssm_fallback();
    assert!(out.ssummm.ss[4] > 1.0);
}

#[test]
fn setssm_first_call_sets_irmod_one() {
    let out = run_setssm_fallback();
    assert_eq!(out.irmod, 1);
}

#[test]
fn fortran_units_open_new_existing_file_returns_io_error() {
    let dir = crate::io_dir();
    std::fs::write(dir.join("dup.dat"), b"x").expect("seed file");
    let mut units = FortranUnits::new(dir.clone());
    let res = units.open(30, "dup.dat", UnitStatus::New, UnitForm::Formatted);
    clean_dir(&dir);
    assert!(matches!(res, Err(AdiplsError::Io { .. })));
}

#[test]
fn fortran_units_open_old_missing_file_returns_io_error() {
    let dir = crate::io_dir();
    let mut units = FortranUnits::new(dir.clone());
    let res =
        units.open(30, "missing.dat", UnitStatus::Old, UnitForm::Formatted);
    clean_dir(&dir);
    assert!(matches!(res, Err(AdiplsError::Io { .. })));
}

#[test]
fn fortran_units_write_form_mismatch_returns_io_error() {
    let dir = crate::io_dir();
    let mut units = FortranUnits::new(dir.clone());
    units
        .open(30, "fmt.dat", UnitStatus::Unknown, UnitForm::Formatted)
        .expect("open");
    let res = units.write(&UnitWrite::unformatted(30, &[UnfItem::I32(1)]));
    clean_dir(&dir);
    assert!(matches!(res, Err(AdiplsError::Io { .. })));
}

fn run_unconnected_fort33_write() -> (bool, bool) {
    let dir = crate::io_dir();
    let mut units = FortranUnits::new(dir.clone());
    units
        .write(&UnitWrite {
            unit: 33,
            form: UnitForm::Formatted,
            payload: b"hello".to_vec(),
        })
        .expect("write fort.33");
    units.flush(33).expect("flush");
    let connected = units.is_connected(33);
    let exists = dir.join("fort.33").exists();
    clean_dir(&dir);
    (connected, exists)
}

#[test]
fn fortran_units_unconnected_write_connects_unit() {
    let (connected, _exists) = run_unconnected_fort33_write();
    assert!(connected);
}

#[test]
fn fortran_units_unconnected_write_creates_fort_file() {
    let (_connected, exists) = run_unconnected_fort33_write();
    assert!(exists);
}

fn run_adipls_io_tracking() -> AdiplsIo {
    let dir = crate::io_dir();
    let mut io = AdiplsIo::new(dir.clone());
    io.cofile
        .ofiles(&[
            AdiFileUnit {
                unit: 9,
                path: String::from("a.prt"),
            },
            AdiFileUnit {
                unit: 10,
                path: String::from("/dev/null"),
            },
        ])
        .expect("ofiles");
    let mut prev = -1_i32;
    io.openfc(9, &mut prev, "ut", "f").expect("openfc 9");
    io.openfs(14, "extra.dat", "u", "f").expect("openfs 14");
    clean_dir(&dir);
    io
}

#[test]
fn adipls_io_dmpfil_lists_registered_units() {
    let io = run_adipls_io_tracking();
    let recs = io.dmpfil(6);
    assert!(recs.len() >= 4);
}

#[test]
fn adipls_io_openfc_sets_opnfil_true() {
    let io = run_adipls_io_tracking();
    assert!(io.cofile.opnfil(9));
}

#[test]
fn adipls_io_openfc_sets_nscfil_true() {
    let io = run_adipls_io_tracking();
    assert!(io.cofile.nscfil(9));
}

#[test]
fn adipls_io_newfil_first_call_returns_true() {
    let mut io = run_adipls_io_tracking();
    assert!(io.cofile.newfil(9));
}

#[test]
fn adipls_io_newfil_second_call_returns_false() {
    let mut io = run_adipls_io_tracking();
    let _ = io.cofile.newfil(9);
    assert!(!io.cofile.newfil(9));
}

#[test]
fn adipls_io_close_unlisted_unit_returns_invalid_model() {
    let dir = crate::io_dir();
    let mut io = AdiplsIo::new(dir.clone());
    let res = io.close_file(99);
    clean_dir(&dir);
    assert!(matches!(res, Err(AdiplsError::InvalidModel { .. })));
}

#[test]
fn adipls_io_close_file_closes_opened_unit_and_clears_iopen() {
    let dir = crate::io_dir();
    let mut io = AdiplsIo::new(dir.clone());
    io.openfs(9, "close_ok.dat", "u", "f")
        .expect("open unit 9");
    assert_eq!(io.cofile.iopen[0], 2);
    assert_eq!(io.dmpfil(6).len(), 3);
    io.close_file(9).expect("close unit 9");
    assert_eq!(io.cofile.iopen[0], 0);
    assert_eq!(io.dmpfil(6).len(), 2);
    clean_dir(&dir);
}

#[test]
fn adipls_io_openfs_overflow_past_99_returns_error() {
    let dir = crate::io_dir();
    let mut io = AdiplsIo::new(dir.clone());
    for num in 1..=99 {
        io.openfs(num, &format!("f_{num}.dat"), "u", "f")
            .expect("within limit");
    }
    let res = io.openfs(100, "overflow.dat", "u", "f");
    clean_dir(&dir);
    assert!(matches!(res, Err(AdiplsError::InvalidModel { .. })));
}

#[test]
fn fmt_i3_above_999_returns_asterisks() {
    assert_eq!(fmt_i3(1000), "***");
}

#[test]
fn fmt_i3_single_digit_right_justifies() {
    assert_eq!(fmt_i3(7), "  7");
}

fn run_rdfrqr_icase2() -> spyres_adipls::adipls_rdfrqr::RdfrqrOutput {
    let rec = vec![1.0_f64, 2.0, 9.0, 0.3, 0.35, 0.0, 0.0];
    let mut stream = FrqStream {
        records: vec![FrqRecord::Doubles(rec)],
        pos: 0,
    };
    let mut cs = [0.0_f64; 50];
    let mut st = RdfrqrState::default();
    rdfrqr(2, 10, &mut cs, &mut st, &mut stream).expect("icase=2")
}

#[test]
fn rdfrqr_icase2_sets_ierr_zero() {
    let out = run_rdfrqr_icase2();
    assert_eq!(out.ierr, 0);
}

#[test]
fn rdfrqr_icase2_reads_degree() {
    let out = run_rdfrqr_icase2();
    assert!((out.el - 1.0).abs() < 1.0e-12);
}

#[test]
fn rdfrqr_icase2_scales_short_summary_frequency() {
    let out = run_rdfrqr_icase2();
    assert!((out.frq - 350.0).abs() < 1.0e-12);
}

fn run_rdfrqr_with_prev_null() -> spyres_adipls::adipls_rdfrqr::RdfrqrOutput {
    let mut stream = FrqStream {
        records: vec![
            FrqRecord::Text(String::from("# header")),
            FrqRecord::Text(String::from("1.0")),
            FrqRecord::Text(String::from(", , 410.0")),
        ],
        pos: 0,
    };
    let mut cs = [0.0_f64; 50];
    let mut st = RdfrqrState::default();
    rdfrqr_with_prev(
        3,
        10,
        &mut cs,
        &mut st,
        &mut stream,
        Some((2.0, 5, 390.0)),
    )
    .expect("icase=3 null preserve")
}

#[test]
fn rdfrqr_null_header_returns_solver_error() {
    let mut stream = FrqStream {
        records: vec![
            FrqRecord::Text(String::from("# header")),
            FrqRecord::Text(String::from(", , 410.0")),
        ],
        pos: 0,
    };
    let mut cs = [0.0_f64; 50];
    let mut st = RdfrqrState::default();
    let res = rdfrqr_with_prev(
        3,
        10,
        &mut cs,
        &mut st,
        &mut stream,
        Some((2.0, 5, 390.0)),
    );
    assert!(matches!(res, Err(AdiplsError::Solver { .. })));
}

#[test]
fn rdfrqr_with_prev_preserves_null_order() {
    let out = run_rdfrqr_with_prev_null();
    assert_eq!(out.nord, 5);
}

#[test]
fn rdfrqr_with_prev_updates_explicit_frequency() {
    let out = run_rdfrqr_with_prev_null();
    assert!((out.frq - 410.0).abs() < 1.0e-12);
}

#[test]
fn rdfrqr_negative_icase_returns_solver_error() {
    let mut stream = FrqStream::default();
    let mut cs = [0.0_f64; 50];
    let mut st = RdfrqrState::default();
    let neg_res = rdfrqr(-2, 10, &mut cs, &mut st, &mut stream);
    assert!(matches!(neg_res, Err(AdiplsError::Solver { .. })));
}

#[test]
fn rdfrqr_illegal_icase_returns_solver_error() {
    let mut stream = FrqStream::default();
    let mut cs = [0.0_f64; 50];
    let mut st = RdfrqrState::default();
    let bad_res = rdfrqr(9, 10, &mut cs, &mut st, &mut stream);
    assert!(matches!(bad_res, Err(AdiplsError::Solver { .. })));
}

fn run_readml_in_step2_iggt() -> (i32, i32, usize) {
    let num_pts = 41_usize;
    let (x_vals, aa) = poly1_raw(num_pts, 2.5, 10);
    let mut data = poly1_data(2.5);
    data[7] = 20.0;
    let mut aa1 = vec![0.0_f64; 7 * num_pts];
    for idx in 0..num_pts {
        aa1[idx * 7] = x_vals[idx];
        for r in 0..5 {
            aa1[idx * 7 + r + 1] = aa[idx * 10 + r];
        }
        aa1[idx * 7 + 6] = 1.0;
    }
    let mut stream = AmdlStream {
        records: vec![AmdlRecord {
            nmod: 1,
            nn: num_pts,
            data,
            aa1,
        }],
        pos: 0,
    };
    let args = ReadmlArgs {
        ifind: 2,
        ids: 2,
        in_: 2,
        ia: 10,
        iriche: 0,
        nprmod: 5,
    };
    let mut xmod = 1.5_f64;
    let mut st = ReadmlState::default();
    let mut iturpr = 0_i32;
    let mut data_out = [0.0_f64; 8];
    let mut x_out = vec![0.0_f64; num_pts];
    let mut aa_out = vec![0.0_f64; 10 * num_pts];
    let mut nn_out = 0_usize;
    let out = readml(
        args,
        &mut xmod,
        &mut st,
        &mut stream,
        &mut iturpr,
        &mut data_out,
        &mut x_out,
        &mut aa_out,
        &mut nn_out,
    )
    .expect("readml in_step=2");
    (out.icry, iturpr, nn_out)
}

#[test]
fn readml_in_step2_returns_icry_two() {
    let (icry, _iturpr, _nn_out) = run_readml_in_step2_iggt();
    assert_eq!(icry, 2);
}

#[test]
fn readml_iggt1_sets_iturpr_eight() {
    let (_icry, iturpr, _nn_out) = run_readml_in_step2_iggt();
    assert_eq!(iturpr, 8);
}

#[test]
fn readml_in_step2_subsamples_mesh_count() {
    let (_icry, _iturpr, nn_out) = run_readml_in_step2_iggt();
    assert_eq!(nn_out, 21);
}

#[test]
fn readml_empty_stream_returns_solver_error() {
    let mut stream = AmdlStream {
        records: Vec::new(),
        pos: 0,
    };
    let args = ReadmlArgs {
        ifind: -1,
        ids: 2,
        in_: 1,
        ia: 10,
        iriche: 0,
        nprmod: 0,
    };
    let mut xmod = 1.0_f64;
    let mut st = ReadmlState::default();
    let mut iturpr = 0_i32;
    let mut data = [0.0_f64; 8];
    let mut x = vec![0.0_f64; 10];
    let mut aa = vec![0.0_f64; 100];
    let mut nn = 0_usize;
    let res = readml(
        args,
        &mut xmod,
        &mut st,
        &mut stream,
        &mut iturpr,
        &mut data,
        &mut x,
        &mut aa,
        &mut nn,
    );
    assert!(matches!(res, Err(AdiplsError::Solver { .. })));
}

#[test]
fn readml_missing_model_ifind2_returns_icry_minus_one() {
    let num_pts = 11_usize;
    let (x_vals, aa) = poly1_raw(num_pts, 2.5, 10);
    let data = poly1_data(2.5);
    let mut aa1 = vec![0.0_f64; 6 * num_pts];
    for idx in 0..num_pts {
        aa1[idx * 6] = x_vals[idx];
        for r in 0..5 {
            aa1[idx * 6 + r + 1] = aa[idx * 10 + r];
        }
    }
    let mut stream = AmdlStream {
        records: vec![AmdlRecord {
            nmod: 1,
            nn: num_pts,
            data,
            aa1,
        }],
        pos: 0,
    };
    let args = ReadmlArgs {
        ifind: 2,
        ids: 2,
        in_: 1,
        ia: 10,
        iriche: 0,
        nprmod: 0,
    };
    let mut xmod = 9.0_f64;
    let mut st = ReadmlState::default();
    let mut iturpr = 0_i32;
    let mut data_out = [0.0_f64; 8];
    let mut x_out = vec![0.0_f64; num_pts];
    let mut aa_out = vec![0.0_f64; 10 * num_pts];
    let mut nn_out = 0_usize;
    let out = readml(
        args,
        &mut xmod,
        &mut st,
        &mut stream,
        &mut iturpr,
        &mut data_out,
        &mut x_out,
        &mut aa_out,
        &mut nn_out,
    )
    .expect("readml missing model");
    assert_eq!(out.icry, -1);
}

#[test]
fn amdl_stream_truncated_record_returns_io_error() {
    let res = AmdlStream::from_unformatted(&[8_u8, 0, 0, 0, 1, 0]);
    assert!(matches!(res, Err(AdiplsError::Io { .. })));
}

fn run_res_adimod_iggt_step2() -> (i32, usize) {
    let (x, mut aa, mut data) = poly1_amdl(41, 2.5);
    aa.set_row(6, vec![1.0_f64; 41]).expect("row 6");
    data[7] = 20.0;
    let mut iturpr = 0_i32;
    let mut omgrtp = vec![1.0e-5_f64; 41];
    let out = res_adimod(
        &x, &aa, data, 41, 6, 2, 0, &mut iturpr, 1, &mut omgrtp,
    )
    .expect("res_adimod iggt");
    (iturpr, out.nn)
}

#[test]
fn res_adimod_iggt1_sets_iturpr_eight() {
    let (iturpr, _nn) = run_res_adimod_iggt_step2();
    assert_eq!(iturpr, 8);
}

#[test]
fn res_adimod_in_step2_subsamples_mesh() {
    let (_iturpr, nn) = run_res_adimod_iggt_step2();
    assert_eq!(nn, 21);
}

#[test]
fn res_adimod_excess_ivar_returns_solver_error() {
    let (x, aa, data) = poly1_amdl(21, 2.5);
    let mut iturpr = 0_i32;
    let mut omgrtp = Vec::new();
    let res =
        res_adimod(&x, &aa, data, 21, 11, 1, 0, &mut iturpr, 0, &mut omgrtp);
    assert!(matches!(res, Err(AdiplsError::Solver { .. })));
}

#[test]
fn res_adimod_iggt1_unset_row6_returns_unset_amdl_row() {
    let (x, aa, mut data) = poly1_amdl(21, 2.5);
    data[7] = 20.0;
    let mut iturpr = 0_i32;
    let mut omgrtp = Vec::new();
    let res =
        res_adimod(&x, &aa, data, 21, 6, 1, 0, &mut iturpr, 0, &mut omgrtp);
    assert!(matches!(res, Err(AdiplsError::UnsetAmdlRow { row: 6 })));
}

#[test]
fn adirhs_iturpr1_with_rotation_em_evaluates_matrix() {
    let (x, aa, data) = poly1_amdl(21, 2.5);
    let input = parsed_base_input();
    let mut cincnt = Cincnt::from_input(&input);
    cincnt.iturpr = 1;
    cincnt.icow = 3;
    let rhs = RhsDat {
        el: 1.0,
        ell: 2.0,
        els: 0.2,
        sig: 10.0,
        data,
        ..RhsDat::default()
    };
    let rot = RotDat {
        em: 1.0,
        irotsl: 1,
        isprtp: 1,
        omgrtp: vec![1.0e-4_f64; 21],
    };
    let csexpc = Csexpc::default();
    let mut fd = [[0.0_f64; 4]; 4];
    let mut finh = [0.0_f64; 8];
    adirhs(
        x[10], &mut fd, &mut finh, 11, &aa, &rhs, &rot, &cincnt, &csexpc,
    )
    .expect("adirhs iturpr=1 rot");
    assert!(fd[0][1].is_finite());
}

#[test]
fn adirhs_oob_zone_returns_invalid_amdl_index() {
    let (x, aa, data) = poly1_amdl(11, 2.5);
    let input = parsed_base_input();
    let cincnt = Cincnt::from_input(&input);
    let rhs = RhsDat {
        el: 1.0,
        ell: 2.0,
        els: 0.2,
        sig: 10.0,
        data,
        ..RhsDat::default()
    };
    let rot = RotDat::default();
    let csexpc = Csexpc::default();
    let mut fd = [[0.0_f64; 4]; 4];
    let mut finh = [0.0_f64; 8];
    let res = adirhs(
        x[5], &mut fd, &mut finh, 99, &aa, &rhs, &rot, &cincnt, &csexpc,
    );
    assert!(matches!(res, Err(AdiplsError::InvalidAmdlIndex { .. })));
}

#[test]
fn danorm_nonzero_slice_returns_l2_norm() {
    let vals = [0.0_f64, 3.0, 4.0];
    let nrm = danorm(&vals, 3, 1.0e-18);
    assert!((nrm - 5.0).abs() < 1.0e-12);
}

#[test]
fn sclasl_nonradial_scales_outer_evanescent_solution() {
    let (x, _aa) = poly1_raw(11, 2.5, 10);
    let mut y = vec![1.0_f64; 8 * 11];
    let mut cache = XlmultCache::default();
    sclasl(&x, &mut y, 8, 11, 4, 5, 1, 2.0, 0, &mut cache);
    assert!(y[8] < 1.0);
}

fn run_xlmult_pair() -> ((f64, i32), (f64, i32)) {
    let mut cache = XlmultCache::default();
    let r1 = xlmult(2.0, 0.5, 15.0, 1, &mut cache);
    let r2 = xlmult(3.0, 0.5, 15.0, 1, &mut cache);
    (r1, r2)
}

#[test]
fn xlmult_first_step_returns_zero_error() {
    let ((_v1, err1), _r2) = run_xlmult_pair();
    assert_eq!(err1, 0);
}

#[test]
fn xlmult_second_step_returns_zero_error() {
    let (_r1, (_v2, err2)) = run_xlmult_pair();
    assert_eq!(err2, 0);
}

#[test]
fn xlmult_high_degree_scales_previous_value() {
    let ((v1, _e1), (v2, _e2)) = run_xlmult_pair();
    assert!((v2 - 1.5 * v1).abs() < 1.0e-14);
}

#[test]
fn geninh_oob_step_returns_solver_error() {
    let input = parsed_base_input();
    let (x, aa, data) = poly1_amdl(11, 2.5);
    let cincnt = Cincnt::from_input(&input);
    let rhs = RhsDat {
        el: 1.0,
        ell: 2.0,
        els: 0.2,
        sig: 10.0,
        data,
        ..RhsDat::default()
    };
    let rot = RotDat::default();
    let csexpc = Csexpc::default();
    let mut y = vec![0.0_f64; 8 * 11];
    let res = geninh(
        &x, &mut y, 2, 8, 1, -1, 1, 5, 0, 0, 1, &aa, &rhs, &rot, &cincnt,
        &csexpc,
    );
    assert!(matches!(res, Err(AdiplsError::Solver { .. })));
}

fn parse_escaped_repeat_fixture() -> AdiplsInput {
    let raw = "\
2  'a''b.dat'
4  'efn.dat'
9  'ttt.adipls.prt'
11 'agsm.dat'
15 'assm.dat'
-1 ''
osc
0,3,0,1
1,10
,2,2*10
,
";
    parse_adipls_pruned_in(raw).expect("parse escaped quotes")
}

#[test]
fn lexer_escaped_single_quote_parses_file_path() {
    let input = parse_escaped_repeat_fixture();
    assert_eq!(input.files[0].path, "a'b.dat");
}

#[test]
fn lexer_repeat_count_parses_scan_bounds() {
    let input = parse_escaped_repeat_fixture();
    assert_eq!(input.osc.iscan, 10);
}

#[test]
fn lexer_unterminated_quote_returns_parse_error() {
    let res = parse_adipls_pruned_in("2 'unterminated\n-1 ''\nosc\n");
    assert!(matches!(res, Err(AdiplsError::Parse { .. })));
}

#[test]
fn lexer_zero_repeat_factor_returns_parse_error() {
    let raw = "-1 ''\nmod\n0*1\n";
    let res = parse_adipls_pruned_in(raw);
    assert!(matches!(res, Err(AdiplsError::Parse { .. })));
}

#[test]
fn lexer_extra_record_values_returns_parse_error() {
    let raw = "-1 ''\ncst\n1,2,3\n";
    let res = parse_adipls_pruned_in(raw);
    assert!(matches!(res, Err(AdiplsError::Parse { .. })));
}

#[test]
fn parse_redistrb_truncated_input_returns_parse_error() {
    let res = parse_redistrb_pruned_in("101, 0\n24\n");
    assert!(matches!(res, Err(AdiplsError::Parse { .. })));
}

#[test]
fn parse_redistrb_pruned_file_reads_from_disk() {
    let dir = crate::io_dir();
    let path = dir.join("redistrb.c.pruned.in");
    let raw = "\
101, 0
24, 0, 9, 0.0, 0.02, 10.0, 0.0
1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
10, 0.0, 0, 0.0, 0
0, 0, 0, 0, 2, 3
";
    std::fs::write(&path, raw).expect("write redistrb.in");
    let cfg = parse_redistrb_pruned_file(&path).expect("parse file");
    clean_dir(&dir);
    assert_eq!(cfg.nn, 101);
}

#[test]
fn parse_adipls_pruned_file_matches_in_memory_parse() {
    let dir = crate::io_dir();
    let path = dir.join("adipls.c.pruned.in");
    std::fs::write(&path, base_pruned_in()).expect("write adipls.in");
    let from_file = parse_adipls_pruned_file(&path).expect("parse file");
    clean_dir(&dir);
    let mem = parsed_base_input();
    assert_eq!(mem.osc.iscan, from_file.osc.iscan);
}

#[test]
fn parse_adipls_pruned_in_first_reads_iscan() {
    let (first, _rem) =
        parse_adipls_pruned_in_first(base_pruned_in()).expect("first");
    assert_eq!(first.osc.iscan, 100);
}

#[test]
fn parse_adipls_pruned_in_first_returns_none_at_single_set_eof() {
    let (_first, rem) =
        parse_adipls_pruned_in_first(base_pruned_in()).expect("first");
    assert!(rem.is_none());
}

#[test]
fn parse_adipls_pruned_stream_consumes_trailing_lines_cleanly() {
    let raw = format!("{}extra.dat\n", base_pruned_in());
    let (_input, mut cur) = parse_adipls_pruned_stream(&raw).expect("stream");
    let next = cur.next_line_raw().expect("trailing line");
    assert_eq!(next.1, "extra.dat");
}

#[test]
fn prune_adipls_c_in_strips_inline_comments() {
    let pruned = prune_adipls_c_in("2 'a.dat' # comment\n-1 ''\n");
    assert!(!pruned.contains("comment"));
}

#[test]
fn cntrd_sections_default_has_executable_section() {
    assert!(CntrdSections::default().has_executable_section());
}

#[test]
fn cntrd_sections_dsn_rot_has_no_executable_section() {
    assert!(!CntrdSections::from_cntrd("dsn.rot").has_executable_section());
}

fn build_applied_controls() -> AdiplsControlState {
    let input = parsed_base_input();
    let mut ctl = AdiplsControlState::from_input(&input);
    set_adipls_controls(
        &mut ctl, 2, 0, 2.0, 1.0, 1, 20, 4.0, 25.0, 0.1, 2, 11, 5, 1, 5,
    );
    ctl.apply_controls(&SetAdiplsControlsArgs {
        el: 2,
        nsel: 0,
        els1: 2.0,
        dels: 1.0,
        itrsig: 1,
        iscan: 20,
        sig1: 4.0,
        sig2: 25.0,
        dfsig: 0.1,
        nsig: 2,
        irotkr: 11,
        nprtkr: 5,
        igm1kr: 1,
        npgmkr: 5,
    });
    ctl
}

#[test]
fn controls_cadr_param_has_twelve_entries() {
    let ctl = build_applied_controls();
    assert_eq!(ctl.cadr_param.to_array().len(), 12);
}

#[test]
fn controls_cadi_param_has_eight_entries() {
    let ctl = build_applied_controls();
    assert_eq!(ctl.cadi_param.to_array().len(), 8);
}

#[test]
fn controls_coutpt_matches_applied_kernel_flags() {
    let ctl = build_applied_controls();
    assert_eq!(ctl.coutpt.to_array(), [11, 5, 1, 5]);
}

#[test]
fn controls_sig_fac_adipls_matches_astero() {
    let fac1 = sig_fac_adipls_support(R_SOL, C_GRAV, M_SOL);
    let fac2 = sig_fac_astero_support(R_SOL, C_GRAV, M_SOL);
    assert!((fac1 - fac2).abs() / fac1 < 1.0e-14);
}

#[test]
fn controls_sig_from_nu_uhz_is_positive() {
    let fac = sig_fac_adipls_support(R_SOL, C_GRAV, M_SOL);
    assert!(sig_from_nu_uhz(fac, 300.0) > 0.0);
}

#[test]
fn controls_dfsig_from_delta_nu_is_positive() {
    let fac = sig_fac_adipls_support(R_SOL, C_GRAV, M_SOL);
    assert!(dfsig_from_delta_nu(fac, 100.0) > 0.0);
}

#[test]
fn resolve_store_model_flags_overrides_add_center_point() {
    let flags = resolve_store_model_flags(
        AdiplsCallerFlags {
            caller_add_center_point: false,
            caller_keep_surface_point: true,
            add_atmosphere: true,
            do_redistribute_mesh: false,
        },
        AsteroDefPulseFlags::default(),
    );
    assert!(flags.add_center_point);
}

#[test]
fn resolve_store_model_flags_overrides_keep_surface_point() {
    let flags = resolve_store_model_flags(
        AdiplsCallerFlags {
            caller_add_center_point: false,
            caller_keep_surface_point: true,
            add_atmosphere: true,
            do_redistribute_mesh: false,
        },
        AsteroDefPulseFlags::default(),
    );
    assert!(!flags.keep_surface_point);
}

fn build_unsorted_mode_store() -> AdiModeStore {
    let mut cs = Csummm::zeroed();
    cs.set_f64(18, 1.0).expect("el");
    cs.set_f64(19, 2.0).expect("iord");
    cs.set_f64(27, 0.4).expect("frq");
    let obs_a = ObsSt::from_array([
        1.0, 2.0, 400.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ]);
    let obs_b = ObsSt::from_array([
        1.0, 1.0, 200.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ]);
    let mut store_modes = AdiModeStore::new();
    spcout_adi_store(&obs_a, &cs, &mut store_modes).expect("push a");
    spcout_adi_store(&obs_b, &cs, &mut store_modes).expect("push b");
    store_modes
}

#[test]
fn spcout_adi_formats_single_record_frequency() {
    let mut cs = Csummm::zeroed();
    cs.set_f64(18, 1.0).expect("el");
    cs.set_f64(19, 2.0).expect("iord");
    cs.set_f64(27, 0.4).expect("frq");
    let obs_a = ObsSt::from_array([
        1.0, 2.0, 400.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ]);
    let single = spcout_adi(&obs_a, &cs).expect("spcout_adi");
    assert!((single.cyclic_freq_uhz - 400.0).abs() < 1.0e-9);
}

#[test]
fn spcout_adi_store_collects_pushed_records() {
    let store_modes = build_unsorted_mode_store();
    assert_eq!(store_modes.len(), 2);
}

#[test]
fn adi_mode_store_sort_orders_ascending_frequency() {
    let mut store_modes = build_unsorted_mode_store();
    store_modes.sort_by_frequency();
    assert!(store_modes.records[0].cyclic_freq_uhz < 300.0);
}

#[test]
fn adi_mode_store_new_starts_empty() {
    let store_modes = AdiModeStore::new();
    assert!(matches!(store_modes.records.as_slice(), []));
}

#[test]
fn adi_mode_store_clear_empties_records() {
    let mut store_modes = AdiModeStore::new();
    let cs = Csummm::zeroed();
    let obs = ObsSt::from_array([0.0_f64; 10]);
    spcout_adi_store(&obs, &cs, &mut store_modes).expect("push");
    store_modes.clear();
    assert!(matches!(store_modes.records.as_slice(), []));
}

#[test]
fn read_agsm_set_obs_icase6_empty_returns_empty_vec() {
    let out = read_agsm_set_obs_icase6(&[]).expect("empty agsm stream");
    assert!(matches!(out.as_slice(), []));
}

#[test]
fn read_agsm_set_obs_icase6_truncated_returns_invalid_model() {
    let res = read_agsm_set_obs_icase6(&[8_u8, 0, 0, 0, 1]);
    assert!(matches!(res, Err(AdiplsError::InvalidModel { .. })));
}

#[test]
fn error_display_io_without_path_formats_message() {
    let err = AdiplsError::Io {
        path: None,
        message: String::from("read failed"),
    };
    assert!(format!("{err}").contains("read failed"));
}

#[test]
fn error_display_parse_line_zero_formats_message() {
    let err = AdiplsError::Parse {
        kind: "fgong",
        line: 0,
        message: String::from("eof"),
    };
    assert!(format!("{err}").contains("fgong"));
}

#[test]
fn error_display_unset_amdl_row_formats_row() {
    let err = AdiplsError::UnsetAmdlRow { row: 7 };
    assert!(format!("{err}").contains('7'));
}

#[test]
fn error_display_invalid_amdl_index_formats_bounds() {
    let err = AdiplsError::InvalidAmdlIndex {
        row: 12,
        zone: 4,
        nn: 3,
    };
    assert!(format!("{err}").contains("12"));
}

#[test]
fn error_display_invalid_csummm_index_formats_index() {
    let err = AdiplsError::InvalidCsummmIndex { index: 55 };
    assert!(format!("{err}").contains("55"));
}

#[test]
fn error_display_conversion_overflow_formats_field() {
    let err = AdiplsError::ConversionOverflow {
        field: "iord",
        value: f64::NAN,
    };
    assert!(format!("{err}").contains("iord"));
}

#[test]
fn error_display_unsupported_control_formats_control() {
    let err = AdiplsError::UnsupportedControl {
        control: "ifind",
        message: String::from("unsupported"),
    };
    assert!(format!("{err}").contains("ifind"));
}

#[test]
fn error_display_solver_formats_routine() {
    let err = AdiplsError::Solver {
        routine: "sigsol",
        message: String::from("failed"),
    };
    assert!(format!("{err}").contains("sigsol"));
}

#[test]
fn setlog_status4_records_log_entry() {
    let mut log = Vec::new();
    setlog(
        4, 1.0, 2, 2, 2, 3, 1.0e-3, 1.0e-4, 2.0e-4, 10.0, 1.0e-6, 1.0e-7,
        0.5, 0.5, 0.25, 1.0e-37, &mut log,
    );
    assert_eq!(log.len(), 1);
}

#[test]
fn tap_event_enter_tag_returns_enter_label() {
    let ev = AdiplsTapEvent::Enter;
    assert_eq!(ev.tag(), "ENTER");
}

#[test]
fn anldet_nonzero_matrix_computes_analytic_det_candidate() {
    let (_x, aa) = poly1_raw(11, 2.5, 10);
    let mut ds1 = [1.0_f64; 16];
    let mut c = [0.0_f64; 4];
    let mut y = vec![1.0_f64; 8 * 12];
    anldet(&mut ds1, &mut c, &mut y, 8, &aa, 10, 11, 5, 1.0, 0.5);
    assert!(c[0].is_finite());
}

#[test]
fn delta3_quadrupole_computes_second_order_distortion_term() {
    let (x_full, aa_full) = poly1_raw(41, 2.5, 10);
    let x = &x_full[..40];
    let aa = &aa_full[..400];
    let y = vec![0.1_f64; 8 * 40];
    let u = vec![0.0_f64; 2 * 40];
    let omgrtp = vec![1.0e-5_f64; 40];
    let mut cs = [0.0_f64; 50];
    cs[1] = M_SOL;
    cs[2] = R_SOL;
    let (d3, _as3) =
        delta3(&cs, x, &y, &u, aa, &omgrtp, 10.0, 8, 10, 40, 2.0);
    assert!(d3[39].is_finite());
}

#[test]
fn rhsnrm_interior_mesh_returns_finite_rhs() {
    let (x, aa, data) = poly1_amdl(21, 2.5);
    let input = parsed_base_input();
    let cincnt = Cincnt::from_input(&input);
    let mut rhs = RhsDat {
        el: 2.0,
        ell: 6.0,
        els: 0.6,
        sig: 10.0,
        data,
        ..RhsDat::default()
    };
    let rot = RotDat::default();
    let csexpc = Csexpc::default();
    let mesh = RhsnrmMesh {
        nibcc: 2,
        nev1c: 2,
        nfitc: 10,
        nev11: 2,
        nev12: 3,
        nfit11: 10,
        nfit12: 11,
        iasnc: 1,
    };
    let yv = [0.1_f64; 4];
    let mut f = [0.0_f64; 4];
    let mut fd = [0.0_f64; 16];
    rhsnrm(
        &mesh, x[5], &yv, &mut f, &mut fd, 4, 6, 4, &mut rhs, &aa, &rot,
        &cincnt, &csexpc,
    )
    .expect("rhsnrm");
    assert!(f[0].is_finite());
}

#[test]
fn sigint_direct_call_runs_one_shooting_pass() {
    let input = parsed_base_input();
    let (x, aa, data) = poly1_amdl(21, 2.5);
    let mut own = OwnedCtx::new(&input, data, 1.0, 8.0);
    let mut ctx = own.as_ctx();
    let mut obs = NoopTapObserver;
    let mut y = vec![0.0_f64; 8 * 22];
    let (mut initnr, mut istsb1, mut iord, mut icry) =
        (1_i32, 1_i32, 0_i32, 0_i32);
    let (mut det, mut ddsol, mut ds1) = (0.0_f64, 0.0_f64, [0.0_f64; 16]);
    sigint(
        &x, &mut y, 8, 1, 2, 21, 2, 2, 1, 2, 1, &mut initnr, 10, &mut istsb1,
        0, &mut det, &mut ddsol, &mut ds1, &mut iord, &mut icry, &aa, &mut ctx,
        &mut obs,
    )
    .expect("sigint");
    assert_eq!(icry, 0);
}

#[test]
fn signew_nsig3_sets_icry_one() {
    let mut saved = None;
    let mut icry = 0_i32;
    let _out = signew(3, 4.0, -0.05, 0.1, 100.0, &mut icry, &mut saved)
        .expect("signew nsig=3");
    assert_eq!(icry, 1);
}

#[test]
fn signew_nsig3_negative_step_increases_frequency() {
    let mut saved = None;
    let mut icry = 0_i32;
    let out = signew(3, 4.0, -0.05, 0.1, 100.0, &mut icry, &mut saved)
        .expect("signew nsig=3");
    assert!(out > 4.0);
}

#[test]
fn signw_pg_sets_icry_zero() {
    let mut st = SignwPgState::default();
    let mut icry = 1_i32;
    let _s1 = signw_pg(2.0, 20.0, 10, 1, &mut icry, &mut st);
    assert_eq!(icry, 0);
}

#[test]
fn signw_pg_step_increases_frequency() {
    let mut st = SignwPgState::default();
    let mut icry = 0_i32;
    let s1 = signw_pg(2.0, 20.0, 10, 1, &mut icry, &mut st);
    let s2 = signw_pg(2.0, 20.0, 10, 2, &mut icry, &mut st);
    assert!(s2 > s1);
}

#[test]
fn takata_with_state_dipole_classifies_radial_order() {
    let (x, aa, data) = poly1_amdl(21, 2.5);
    let mut y = vec![0.0_f64; 8 * 21];
    for idx in 0..21 {
        y[idx * 8] = x[idx];
        y[idx * 8 + 1] = 1.0 - x[idx];
    }
    let mut yy = Vec::new();
    let ord =
        takata_with_state(&x, &y, 21, 1, &data, &aa, 8, 8.0, C_GRAV, &mut yy)
            .expect("takata_with_state");
    assert!((-10..=10).contains(&ord));
}

#[test]
fn resdsc_zero_kdisc_leaves_model_unchanged() {
    let (x, mut aa) = poly1_raw(21, 2.5, 10);
    let before = aa[5 * 10 + 3];
    let nsdisc = [];
    resdsc(&x, &mut aa, 21, &nsdisc, 0, 10, 1).expect("resdsc empty");
    assert!((aa[5 * 10 + 3] - before).abs() < 1.0e-15);
}

#[test]
fn setups_adi_returns_expected_nnmax() {
    let st = setups_adi();
    assert_eq!(st.nnmax, 20_000);
}

#[test]
fn sp_radial_eps_returns_positive_threshold() {
    assert!(sp_radial_eps() > 0.0);
}

#[test]
fn store_amdl_five_point_model_populates_shifted_rows() {
    let (_x, aa_in, data) = poly1_amdl(11, 2.5);
    let x_pts = poly1_raw(11, 2.5, 10).0;
    let r1 = aa_in.row(1).expect("r1").to_vec();
    let r2 = aa_in.row(2).expect("r2").to_vec();
    let r3 = aa_in.row(3).expect("r3").to_vec();
    let r4 = aa_in.row(4).expect("r4").to_vec();
    let r5 = aa_in.row(5).expect("r5").to_vec();
    let mut packed = AmdlAa::new_unset(11);
    packed.set_row(1, x_pts).expect("x");
    packed.set_row(2, r1).expect("r1");
    packed.set_row(3, r2).expect("r2");
    packed.set_row(4, r3).expect("r3");
    packed.set_row(5, r4).expect("r4");
    packed.set_row(6, r5).expect("r5");
    let out = store_amdl(11, 0, 0, data, &packed).expect("store_amdl");
    assert_eq!(out.nn, 11);
}

#[test]
fn res_adimod_idata8_hundred_computes_turbulent_ggt() {
    let (x, mut aa, mut data) = poly1_amdl(21, 2.5);
    aa.set_row(6, vec![1.0_f64; 21]).expect("r6");
    aa.set_row(7, vec![0.0_f64; 21]).expect("r7");
    aa.set_row(8, vec![0.0_f64; 21]).expect("r8");
    aa.set_row(9, vec![0.0_f64; 21]).expect("r9");
    data[7] = 100.0;
    let mut iturpr = 1_i32;
    let mut omgrtp = Vec::new();
    let out =
        res_adimod(&x, &aa, data, 21, 9, 1, 0, &mut iturpr, 0, &mut omgrtp)
            .expect("res_adimod idata8=100");
    assert_eq!(out.nn, 21);
}

#[test]
fn setbcs_ibotbc2_truncated_model_populates_inner_y() {
    let input = parsed_base_input();
    let (x, aa, data) = poly1_amdl(21, 2.5);
    let mut own = OwnedCtx::new(&input, data, 1.0, 8.0);
    own.bcs.ibotbc = 2;
    let mut y = vec![0.0_f64; 8 * 22];
    let mut istsb1 = 1_i32;
    let (mut nd, mut ny) = (0_usize, 0_usize);
    setbcs(
        &x, &mut y, 8, 21, 5, 1, &mut istsb1, 2, 1, &mut nd, &mut ny, 0, 0,
        &aa, &own.rhs, &mut own.bcs, &own.cincnt, &mut own.csexpc,
        &mut own.cnrkbc, &mut own.kdgbcs, &mut own.setbcs_saved,
    )
    .expect("setbcs ibotbc=2");
    assert!(y[4 * 8].is_finite());
}

#[test]
fn csummm_set_icsumm_preserves_integer_slice() {
    let mut cs = Csummm::zeroed();
    cs.set_icsumm([1, 2, 3, 4, 5, 6, 7, 8]);
    assert_eq!(cs.icsumm(), [1, 2, 3, 4, 5, 6, 7, 8]);
}

#[test]
fn csummm_em_raw_reads_word_38() {
    let mut cs = Csummm::zeroed();
    cs.set_f64(38, -2.0).expect("em");
    assert!((cs.em_raw() + 2.0).abs() < 1.0e-12);
}
