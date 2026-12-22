// SPDX-License-Identifier: GPL-3.0-or-later
//! `rsp_eval_eos_and_kap`, `EOP`, `mesa_eos_kap`, `init_HYD`, `eval_vars`,
//! `eval_eqns`, `get_Psurf` (Eddington grey), and `HYD` (`micro_*`, `hyd_6zone_*`)
//! oracle replay.

use spyres_const::{CRAD, LN10, PI};
use spyres_eos::EosConfig;
use spyres_kap::KapConfig;
use spyres_star::rsp::config::RspConfig;
use spyres_star::rsp::def::{RspDerivedConsts, F_EDD_ISOTROPIC};
use spyres_star::rsp::eos_inv::{
    eval1_gamma_pt_get_rho, eval1_mesa_eos_de_and_kap,
    eval1_mesa_eos_degas_and_kap, eval1_mesa_rho_given_pt,
    eval1_mesa_t_given_dp, set_rho_for_new_pgas, set_t_for_new_egas,
    set_t_for_new_energy, set_t_for_new_pgas,
};
use spyres_star::rsp::eos_kap::{
    eval1_mesa_eos_and_kap, eval_mesa_eos_and_kap, RspChemCache,
};
use spyres_star::rsp::eqns::{eval_eqns, RspHydBand, LD_HD};
use spyres_star::rsp::grid::{eop, mesa_eos_kap, set_star_vars_rsp};
use spyres_star::rsp::hyd::{get_psurf, hyd, init_hyd};
use spyres_star::rsp::hyd_work::RspHydWork;
use spyres_star::{get_or_load_net, StarControls, StarJobControls, StarModel};

use super::{fi, fk, Oracle};

const ORACLE_TSV: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../benchmarks/fortran_mesa/star_rsp_r2_oracles/",
    "mesa_26_4_1_star_rsp_r2_oracles.tsv"
));

fn check_0ulp(o: &mut Oracle, case: &str, field: &str, got: f64) {
    o.check_bits(case, field, got.to_bits());
}

fn make_o18_model(nz: usize, rsp_cfg: RspConfig) -> (StarModel, RspChemCache) {
    let net = get_or_load_net("o18_and_ne22.net", None).expect("o18_and_ne22");
    let job = StarJobControls {
        initial_zfracs: 6, // AGSS09
        ..StarJobControls::default()
    };
    let ctrl = StarControls {
        rsp_flag: true,
        v_flag: true,
        tau_factor: 1.5e-3,
        initial_he3: -1.0,
        rsp_x: 0.73,
        rsp_z: 0.007,
        rsp: RspConfig {
            initial_dump_missing_heaviest: true,
            ..rsp_cfg
        },
        ..StarControls::default()
    };
    let mut model =
        StarModel::new(nz, net.chem_id.clone(), job.clone(), ctrl.clone());
    model.tau_base = 2.0 / 3.0;
    model.restore_controls_snapshot("stage_1", "test_setup", None, None, Some(EosConfig::default()), None);
    model.restore_controls_snapshot("stage_1", "test_setup", None, None, None, Some(KapConfig {
        zbase: 0.007,
        ..KapConfig::default()
    }));
    model.cgrav.fill(spyres_const::STANDARD_CGRAV);
    let chem =
        RspChemCache::from_controls(&model.chem_id, &job, &ctrl).expect("chem");
    for k in 0..nz {
        model.cell_xa_mut(k).copy_from_slice(&chem.xa);
    }
    (model, chem)
}

fn fk2(name: &str, i1: usize, i2: usize) -> String {
    format!("{name}({i1},{i2})")
}

fn run_init_chem(o: &mut Oracle, c: &str) {
    let _x_in = o.input(c, "RSP_X");
    let _z_in = o.input(c, "RSP_Z");
    let (_model, chem) = make_o18_model(
        6,
        RspConfig {
            nz: 6,
            ..RspConfig::default()
        },
    );
    check_0ulp(o, c, "X", chem.x);
    o.check(c, "Y", chem.y);
    o.check(c, "Z", chem.z);
    o.check(c, "abar", chem.abar);
    o.check(c, "zbar", chem.zbar);
    o.check(c, "z53bar", chem.z53bar);
    o.check(c, "XC", chem.xc);
    o.check(c, "XN", chem.xn);
    o.check(c, "XO", chem.xo);
    o.check(c, "Xne", chem.xne);
    for (j, &val) in chem.xa.iter().enumerate() {
        o.check(c, &fk("xa", j + 1), val);
    }
}

#[allow(clippy::too_many_lines)]
fn run_micro_pt(o: &mut Oracle, c: &str, cell_k: usize) {
    let t_in = o.input(c, "T_in");
    let v_in = o.input(c, "V_in");
    let nzn = 6usize;
    let (mut model, chem) = make_o18_model(
        nzn,
        RspConfig {
            nz: nzn,
            ..RspConfig::default()
        },
    );
    let k0 = cell_k - 1;
    model.t[k0] = t_in;
    model.ln_t[k0] = spyres_math::log(t_in);
    model.rho[k0] = 1.0 / v_in;
    model.lnd[k0] = spyres_math::log(model.rho[k0]);

    let ek = eval_mesa_eos_and_kap(&mut model, &chem, Some(k0), t_in, v_in)
        .expect("eval_mesa_eos_and_kap");
    let ek1 =
        eval1_mesa_eos_and_kap(&mut model, &chem, Some(k0), false, t_in, v_in)
            .expect("eval1_mesa_eos_and_kap");
    assert_eq!(ek1.pgas.to_bits(), ek.pgas.to_bits());
    assert_eq!(ek1.op.to_bits(), ek.op.to_bits());
    o.check(c, "Pg", ek.pgas);
    o.check(c, "dPgdV", ek.d_pg_dv);
    o.check(c, "dPgdT", ek.d_pg_dt);
    o.check(c, "Pr", ek.prad);
    o.check(c, "dPrdT", ek.d_pr_dt);
    o.check(c, "egas", ek.egas);
    o.check(c, "degdV", ek.d_egas_dv);
    o.check(c, "degdT", ek.d_egas_dt);
    o.check(c, "erad", ek.erad);
    o.check(c, "derdV", ek.d_erad_dv);
    o.check(c, "derdT", ek.d_erad_dt);
    o.check(c, "CSND", ek.csnd);
    o.check(c, "CP", ek.cp);
    o.check(c, "CPV", ek.cpv);
    o.check(c, "CPT", ek.cpt);
    o.check(c, "Q", ek.q);
    o.check(c, "QV", ek.qv);
    o.check(c, "QT", ek.qt);
    o.check(c, "OP", ek.op);
    o.check(c, "OPV", ek.opv);
    o.check(c, "OPT", ek.opt);

    let ptot = ek.pgas + ek.prad;
    let (v_eop, eop_out) =
        eop(&mut model, &chem, nzn, t_in, ptot).expect("eop");
    o.check(c, "eop_V", v_eop);
    o.check(c, "eop_E", eop_out.e);
    o.check(c, "eop_CP", eop_out.cp);
    o.check(c, "eop_Q", eop_out.qq);
    o.check(c, "eop_OP", eop_out.op);

    let lina =
        mesa_eos_kap(&mut model, &chem, cell_k, nzn, t_in, v_in).expect("lina");
    o.check(c, "lina_P", lina.p);
    o.check(c, "lina_E", lina.e);
    o.check(c, "lina_OP", lina.op);
    o.check(c, "lina_CP", lina.cp);

    let rho_g = eval1_gamma_pt_get_rho(&chem, ptot, t_in)
        .expect("eval1_gamma_pt_get_rho");
    o.check(c, "gamma_rho", rho_g);
    let rho_pt =
        eval1_mesa_rho_given_pt(&model, &chem, ptot, t_in, 0.98 / v_in)
            .expect("rho_given_pt");
    o.check(c, "rho_given_pt", rho_pt);
    let t_dp = eval1_mesa_t_given_dp(&model, &chem, v_in, ptot, 0.99 * t_in)
        .expect("t_given_dp");
    o.check(c, "t_given_dp", t_dp);

    model.t[k0] = 0.98 * t_in;
    model.ln_t[k0] = spyres_math::log(model.t[k0]);
    let (degas_t, degas_ek) = eval1_mesa_eos_degas_and_kap(
        &mut model, &chem, k0, false, ek.egas, v_in,
    )
    .expect("degas");
    o.check(c, "degas_T", degas_t);
    o.check(c, "degas_Pg", degas_ek.pgas);
    o.check(c, "degas_OP", degas_ek.op);

    model.t[k0] = 0.98 * t_in;
    model.ln_t[k0] = spyres_math::log(model.t[k0]);
    let (de_t, de_ek) = eval1_mesa_eos_de_and_kap(
        &mut model,
        &chem,
        k0,
        false,
        ek.egas + ek.erad,
        v_in,
    )
    .expect("de");
    o.check(c, "de_T", de_t);
    o.check(c, "de_Pg", de_ek.pgas);
    o.check(c, "de_OP", de_ek.op);

    model.t[k0] = t_in;
    model.ln_t[k0] = spyres_math::log(t_in);
    model.rho[k0] = 0.99 / v_in;
    model.lnd[k0] = spyres_math::log(model.rho[k0]);
    model.pgas[k0] = ek.pgas;
    set_rho_for_new_pgas(&mut model, &chem, k0).expect("new_pgas_rho");
    o.check(c, "new_pgas_rho", model.rho[k0]);

    model.t[k0] = 0.99 * t_in;
    model.ln_t[k0] = spyres_math::log(model.t[k0]);
    model.rho[k0] = 1.0 / v_in;
    model.lnd[k0] = spyres_math::log(model.rho[k0]);
    model.aux.rsp.egas_rsp[k0] = ek.egas;
    set_t_for_new_egas(&mut model, &chem, k0).expect("new_egas_T");
    o.check(c, "new_egas_T", model.t[k0]);

    model.t[k0] = 0.99 * t_in;
    model.ln_t[k0] = spyres_math::log(model.t[k0]);
    model.pgas[k0] = ek.pgas;
    set_t_for_new_pgas(&mut model, &chem, k0).expect("new_pgas_T");
    o.check(c, "new_pgas_T", model.t[k0]);

    model.t[k0] = 0.99 * t_in;
    model.ln_t[k0] = spyres_math::log(model.t[k0]);
    model.energy[k0] = ek.egas + ek.erad;
    set_t_for_new_energy(&mut model, &chem, k0, 1.0e-11, 1.0e-11 * LN10)
        .expect("new_energy_T");
    o.check(c, "new_energy_T", model.t[k0]);
}

#[allow(clippy::too_many_lines)]
fn run_6zone_hyd(o: &mut Oracle, c: &str) {
    let nzn = usize::try_from(o.input_int(c, "nzn")).expect("nzn");
    let cfg = RspConfig {
        nz: nzn,
        nz_outer: 2,
        t_anchor: 1.1e4,
        t_inner: 2.0e5,
        alfa: 1.2,
        alfap: 1.0,
        alfam: 0.25,
        alfat: 0.01,
        alfac: 1.0,
        alfas: 1.0,
        alfad: 1.0,
        gammar: 1.0,
        nz_div_ibotom: 6.0,
        min_tau_for_turbulent_flux: 0.0,
        use_prad_for_psurf: true,
        use_atm_grey_with_kap_for_psurf: false,
        fixed_psurf: false,
        hydro_only: false,
        max_retries_per_step: 4,
        max_iters_per_try: 25,
        tol_max_corr: 1.0e-8,
        tol_max_resid: 1.0e-6,
        ..RspConfig::default()
    };
    let (mut model, chem) = make_o18_model(nzn, cfg);
    model.override_controls_with("test:micro", "test setup", |__cfg| {
        __cfg.rsp_mass = 4.165;
        __cfg.rsp_l = 1438.8;
        __cfg.rsp_teff = 6057.2;
    }).unwrap();

    model.dt = o.input(c, "dt");
    model.mstar = o.input(c, "mstar");
    model.m_center = o.input(c, "M_center");
    model.xmstar = model.mstar - model.m_center;
    model.r_center = o.input(c, "R_center");
    model.l_center = o.input(c, "L_center");
    model.v_center = o.input(c, "v_center");

    let mut w_vals = vec![0.0; nzn];
    for k1 in 1..=nzn {
        let k0 = k1 - 1;
        model.dm[k0] = o.input(c, &fk("dm", k1));
        model.r[k0] = o.input(c, &fk("r", k1));
        model.t[k0] = o.input(c, &fk("T", k1));
        model.v[k0] = o.input(c, &fk("v", k1));
        w_vals[k0] = o.input(c, &fk("RSP_w", k1));
        model.aux.rsp.w[k0] = w_vals[k0];
        model.aux.rsp.fr_rsp[k0] = o.input(c, &fk("Fr", k1));
        model.lum[k0] = o.input(c, &fk("L", k1));
        model.lum_start[k0] = o.input(c, &fk("L_start", k1));
        model.aux.rsp.f_edd_rsp[k0] = F_EDD_ISOTROPIC;
        model.aux.rsp.erad_rsp[k0] =
            CRAD * spyres_math::powi_f90(model.t[k0], 4) * 1.0e5;
    }
    for k0 in 0..nzn {
        model.m[k0] = model.mstar - model.dm[..k0].iter().sum::<f64>();
        let _ = PI;
    }

    let dc = RspDerivedConsts::from_config(&model.controls.rsp, nzn);
    set_star_vars_rsp(&mut model, &dc).expect("set_star_vars_rsp");
    let mut wk = RspHydWork::from_model(&model);
    wk.w.copy_from_slice(&w_vals);
    let mut band = RspHydBand::new(nzn);

    init_hyd(&mut model, &chem, &dc, &mut wk, &mut band).expect("init_hyd");
    for k1 in 1..=nzn {
        let k0 = k1 - 1;
        o.check(c, &fk("init_Pgas", k1), model.pgas[k0]);
        o.check(c, &fk("init_Prad", k1), model.prad[k0]);
        o.check(c, &fk("init_op", k1), model.opacity[k0]);
        o.check(c, &fk("init_Fr", k1), model.aux.rsp.fr_rsp[k0]);
        o.check(c, &fk("init_Lc", k1), model.aux.rsp.lc_rsp[k0]);
        o.check(c, &fk("init_Lt", k1), model.aux.rsp.lt_rsp[k0]);
    }
    for row in 1..=(5 * nzn + 1) {
        o.check(c, &fi("init_HR", row), band.hr[row]);
        for (col, val) in
            band.hd[row].iter().enumerate().take(LD_HD + 1).skip(1)
        {
            o.check(c, &fk2("init_HD", row, col), *val);
        }
    }

    let p_surf = get_psurf(&model, &chem).expect("get_psurf");
    o.check(c, "p_surf", p_surf);

    eval_eqns(&mut model, &dc, &wk, &mut band, p_surf);
    for (row, val) in band.hr.iter().enumerate().skip(1).take(5 * nzn + 1) {
        o.check(c, &fi("psurf_HR", row), *val);
    }

    let res = hyd(&mut model, &chem, &dc, &mut wk, &mut band);
    if res.is_ok() {
        o.check_int(c, "hyd_ierr", 0);
        for k1 in 1..=nzn {
            let k0 = k1 - 1;
            o.check(c, &fk("hyd_r", k1), model.r[k0]);
            o.check(c, &fk("hyd_T", k1), model.t[k0]);
            o.check(c, &fk("hyd_v", k1), model.v[k0]);
            o.check(c, &fk("hyd_w", k1), wk.w[k0]);
            o.check(c, &fk("hyd_Fr", k1), model.aux.rsp.fr_rsp[k0]);
        }
    } else {
        // Drain only if Fortran emitted no hyd_* rows (Fortran checks hyd_ierr)
        assert!(
            !o.has(c, "out", "hyd_r(1)"),
            "Rust hyd failed when Fortran succeeded"
        );
        o.check_int(c, "hyd_ierr", -1);
    }
}

pub(crate) fn run(o: &mut Oracle) {
    run_init_chem(o, "micro_init_chem");
    run_micro_pt(o, "micro_pt_cool", 1);
    run_micro_pt(o, "micro_pt_he_ion", 2);
    run_micro_pt(o, "micro_pt_deep", 3);
    run_6zone_hyd(o, "hyd_6zone_eqns");
}

#[test]
fn micro_r2_rows_match_mesa_26_4_1_at_zero_ulp() {
    let mut o = Oracle::load_from(ORACLE_TSV);
    run(&mut o);
    o.finish_slice();
}
