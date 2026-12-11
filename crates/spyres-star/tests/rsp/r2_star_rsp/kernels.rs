// SPDX-License-Identifier: GPL-3.0-or-later
//! `star/private/rsp_def.f90` and `star/private/rsp_step.f90` per-zone /
//! per-face kernel oracle replay (case ids `rk_*`).

use spyres_chem::NuclideCatalog;
use spyres_star::rsp::config::RspConfig;
use spyres_star::rsp::def::RspDerivedConsts;
use spyres_star::rsp::hyd::save_start_vars;
use spyres_star::rsp::hyd_flux::{
    calc_lc, calc_lt, rsp_calc_xp, t_form_of_calc_fr,
};
use spyres_star::rsp::hyd_turb::{calc_chi, calc_eq, calc_source_sink};
use spyres_star::rsp::hyd_vars::{
    calc_hp_face, calc_pii_face, calc_prad, calc_pturb, calc_pvsc, calc_y_face,
    do1_specific_volume,
};
use spyres_star::rsp::hyd_work::RspHydWork;
use spyres_star::rsp::unwired::calc_fr;
use spyres_star::{StarControls, StarJobControls, StarModel};

use super::{fi, fk, Oracle};

const ORACLE_TSV: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../benchmarks/fortran_mesa/star_rsp_r2_oracles/",
    "mesa_26_4_1_star_rsp_r2_oracles.tsv"
));

fn check_0ulp(o: &mut Oracle, case: &str, field: &str, got: f64) {
    o.check_bits(case, field, got.to_bits());
}

fn new_model(nz: usize, rsp_cfg: RspConfig) -> StarModel {
    let cat = NuclideCatalog::builtin_ref();
    let h1 = cat.get_nuclide_index("h1").expect("h1");
    let he4 = cat.get_nuclide_index("he4").expect("he4");
    let ctrl = StarControls {
        rsp_flag: true,
        rsp: rsp_cfg,
        ..StarControls::default()
    };
    StarModel::new(nz, vec![h1, he4], StarJobControls::default(), ctrl)
}

#[allow(clippy::similar_names, clippy::too_many_lines)]
fn run_one(o: &mut Oracle, c: &str) {
    let alfa = o.input(c, "RSP_alfa");
    let alfap = o.input(c, "RSP_alfap");
    let alfam = o.input(c, "RSP_alfam");
    let alfat = o.input(c, "RSP_alfat");
    let alfas = o.input(c, "RSP_alfas");
    let alfac = o.input(c, "RSP_alfac");
    let alfad = o.input(c, "RSP_alfad");
    let gammar = o.input(c, "RSP_gammar");
    let cq = o.input(c, "RSP_cq");
    let zsh = o.input(c, "RSP_zsh");
    let efl0 = o.input(c, "RSP_efl0");
    let nz_div_ibotom = o.input(c, "RSP_nz_div_IBOT");
    let theta = o.input(c, "RSP_theta");
    let thetat = o.input(c, "RSP_thetat");
    let thetaq = o.input(c, "RSP_thetaq");
    let thetae = o.input(c, "RSP_thetae");
    let thetau = o.input(c, "RSP_thetau");
    let wtr = o.input(c, "RSP_wtr");
    let wtc = o.input(c, "RSP_wtc");
    let wtt = o.input(c, "RSP_wtt");
    let gam = o.input(c, "RSP_gam");
    let dt = o.input(c, "dt");
    let _v_scale = o.input(c, "v_scale");
    let l_center = o.input(c, "L_center");
    let nzn = usize::try_from(o.input_int(c, "nzn")).expect("nzn");
    let use_set_f_edd = o.input_int(c, "use_set_f_edd") != 0;
    let hydro_only = o.input_int(c, "hydro_only") != 0;
    let time_weighting_off = o.input_int(c, "time_weighting_off") != 0;

    let rsp_cfg = RspConfig {
        alfa,
        alfap,
        alfam,
        alfat,
        alfas,
        alfac,
        alfad,
        gammar,
        cq,
        zsh,
        efl0,
        nz_div_ibotom,
        theta,
        thetat,
        thetaq,
        thetae,
        thetau,
        wtr,
        wtc,
        wtt,
        gam,
        nz: nzn,
        hydro_only,
        ..RspConfig::default()
    };

    let mut model = new_model(nzn, rsp_cfg);
    model.dt = dt;
    model.l_center = l_center;

    let mut dc = RspDerivedConsts::from_config(&model.controls.rsp, nzn);
    if time_weighting_off {
        dc.turn_off_time_weighting();
    }

    check_0ulp(o, c, "P4", dc.p4);
    o.check(c, "P43", dc.p43);
    o.check(c, "G", dc.g);
    o.check(c, "SIG", dc.sig);
    o.check(c, "SUNL", dc.sunl);
    o.check(c, "SUNM", dc.sunm);
    o.check(c, "SUNR", dc.sunr);
    o.check(c, "CL", dc.cl);
    o.check(c, "ALFA", dc.alfa);
    o.check(c, "ALFAP", dc.alfap);
    o.check(c, "ALFAM", dc.alfam);
    o.check(c, "ALFAT", dc.alfat);
    o.check(c, "ALFAS", dc.alfas);
    o.check(c, "ALFAC", dc.alfac);
    o.check(c, "CEDE", dc.cede);
    o.check(c, "GAMMAR", dc.gammar);
    o.check(c, "CQ", dc.cq);
    o.check(c, "ZSH", dc.zsh);
    o.check(c, "EFL0", dc.efl0);
    o.check(c, "kapE_factor", dc.kape_factor);
    o.check(c, "kapP_factor", dc.kapp_factor);
    o.check(c, "THETA", dc.theta);
    o.check(c, "THETA1", dc.theta1);
    o.check(c, "THETAT", dc.thetat);
    o.check(c, "THETAT1", dc.thetat1);
    o.check(c, "THETAQ", dc.thetaq);
    o.check(c, "THETAQ1", dc.thetaq1);
    o.check(c, "THETAE", dc.thetae);
    o.check(c, "THETAE1", dc.thetae1);
    o.check(c, "THETAU", dc.thetau);
    o.check(c, "THETAU1", dc.thetau1);
    o.check(c, "WTR", dc.wtr);
    o.check(c, "WTR1", dc.wtr1);
    o.check(c, "WTC", dc.wtc);
    o.check(c, "WTC1", dc.wtc1);
    o.check(c, "WTT", dc.wtt);
    o.check(c, "WTT1", dc.wtt1);
    o.check(c, "GAM", dc.gam);
    o.check(c, "GAM1", dc.gam1);
    o.check_int(c, "NZN", i64::try_from(nzn).unwrap());
    o.check_int(c, "IBOTOM", i64::try_from(dc.ibotom).unwrap());

    model.r_center = o.input(c, "r_center");
    model.v_center = o.input(c, "v_center");
    let mut w_vals = Vec::with_capacity(nzn);
    for k in 1..=nzn {
        let k0 = k - 1;
        model.r[k0] = o.input(c, &fk("r", k));
        model.m[k0] = o.input(c, &fk("m", k));
        model.cgrav[k0] = o.input(c, &fk("cgrav", k));
        model.dm[k0] = o.input(c, &fk("dm", k));
        model.dm_bar[k0] = o.input(c, &fk("dm_bar", k));
        model.t[k0] = o.input(c, &fk("T", k));
        model.ln_t[k0] = o.input(c, &fk("lnT", k));
        model.pgas[k0] = o.input(c, &fk("Pgas", k));
        model.aux.rsp.erad_rsp[k0] = o.input(c, &fk("erad", k));
        model.aux.rsp.f_edd_rsp[k0] = o.input(c, &fk("f_Edd", k));
        model.cp[k0] = o.input(c, &fk("Cp", k));
        model.aux.rsp.qq_rsp[k0] = o.input(c, &fk("QQ", k));
        model.opacity[k0] = o.input(c, &fk("opacity", k));
        let w_k = o.input(c, &fk("RSP_w", k));
        w_vals.push(w_k);
        model.aux.rsp.et_rsp[k0] = w_k * w_k;
        model.v[k0] = o.input(c, &fk("v", k));
        model.aux.rsp.r_start_rsp[k0] = o.input(c, &fk("r_start", k));
        model.aux.rsp.v_start_rsp[k0] = o.input(c, &fk("v_start", k));
        model.aux.rsp.chi_start[k0] = o.input(c, &fk("Chi_start", k));
        model.csound[k0] = o.input(c, &fk("csound", k));
        model.aux.rsp.egas_rsp[k0] = o.input(c, &fk("egas", k));
        model.aux.rsp.fr_rsp[k0] = o.input(c, &fk("Fr", k));
    }

    let mut wk = RspHydWork::from_model(&model);
    wk.w = w_vals;

    for i in 1..=nzn {
        do1_specific_volume(&mut model, &dc, &mut wk, i)
            .expect("do1_specific_volume");
    }
    for i in 1..=nzn {
        let k = nzn + 1 - i;
        let k0 = k - 1;
        o.check(c, &fk("Vol", k), model.aux.rsp.vol_rsp[k0]);
        o.check(c, &fi("dVol_dr_00", i), wk.dvol_dr_00[i]);
        o.check(c, &fi("dVol_dr_in", i), wk.dvol_dr_in[i]);
    }

    for i in 1..=nzn {
        wk.d_pg_dvol[i] = o.input(c, &fi("d_Pg_dVol", i));
        wk.d_pg_dt[i] = o.input(c, &fi("d_Pg_dT", i));
        wk.d_pg_dr_00[i] = o.input(c, &fi("d_Pg_dr_00", i));
        wk.d_pg_dr_in[i] = o.input(c, &fi("d_Pg_dr_in", i));
        wk.dcp_dvol[i] = o.input(c, &fi("dCp_dVol", i));
        wk.dcp_dt[i] = o.input(c, &fi("dCp_dT", i));
        wk.dcp_dr_00[i] = o.input(c, &fi("dCp_dr_00", i));
        wk.dcp_dr_in[i] = o.input(c, &fi("dCp_dr_in", i));
        wk.dqq_dvol[i] = o.input(c, &fi("dQQ_dVol", i));
        wk.dqq_dt[i] = o.input(c, &fi("dQQ_dT", i));
        wk.dqq_dr_00[i] = o.input(c, &fi("dQQ_dr_00", i));
        wk.dqq_dr_in[i] = o.input(c, &fi("dQQ_dr_in", i));
        wk.dk_dvol[i] = o.input(c, &fi("dK_dVol", i));
        wk.dk_dt[i] = o.input(c, &fi("dK_dT", i));
        wk.dk_dr_00[i] = o.input(c, &fi("dK_dr_00", i));
        wk.dk_dr_in[i] = o.input(c, &fi("dK_dr_in", i));
    }

    if use_set_f_edd {
        spyres_star::rsp::hyd::set_f_edd(&mut model);
        o.check_int(c, "set_f_Edd_ierr", 0);
        o.check(c, "g_Edd", model.aux.rsp.g_edd);
        for k in 1..=nzn {
            o.check(c, &fk("f_Edd", k), model.aux.rsp.f_edd_rsp[k - 1]);
        }
    } else {
        model.aux.rsp.g_edd = o.input(c, "g_Edd");
    }

    for i in 1..=nzn {
        calc_prad(&mut model, &mut wk, i);
    }
    for i in 1..=nzn {
        calc_hp_face(&mut model, &mut wk, i);
        calc_y_face(&mut model, &dc, &mut wk, i);
        calc_pii_face(&mut model, &dc, &mut wk, i);
        calc_pvsc(&mut model, &dc, &mut wk, i);
    }
    for i in 1..=nzn {
        calc_pturb(&mut model, &dc, &mut wk, i);
        calc_chi(&mut model, &dc, &mut wk, i).expect("rsp kernel");
        calc_eq(&mut model, &dc, &mut wk, i).expect("rsp kernel");
        calc_source_sink(&mut model, &dc, &mut wk, i).expect("rsp kernel");
    }

    for i in 1..=nzn {
        let k = nzn + 1 - i;
        let k0 = k - 1;
        o.check(c, &fk("Prad", k), model.prad[k0]);
        o.check(c, &fi("d_Pr_der", i), wk.d_pr_der[i]);
        o.check(c, &fi("d_Pr_dVol", i), wk.d_pr_dvol[i]);
        o.check(c, &fi("d_Pr_dr_00", i), wk.d_pr_dr_00[i]);
        o.check(c, &fi("d_Pr_dr_in", i), wk.d_pr_dr_in[i]);

        o.check(c, &fk("Hp_face", k), model.aux.rsp.hp_face[k0]);
        o.check(c, &fi("dHp_dr_out", i), wk.dhp_dr_out[i]);
        o.check(c, &fi("dHp_dr_00", i), wk.dhp_dr_00[i]);
        o.check(c, &fi("dHp_dr_in", i), wk.dhp_dr_in[i]);
        o.check(c, &fi("dHp_dVol_00", i), wk.dhp_dvol_00[i]);
        o.check(c, &fi("dHp_dVol_out", i), wk.dhp_dvol_out[i]);
        o.check(c, &fi("dHp_dT_00", i), wk.dhp_dt_00[i]);
        o.check(c, &fi("dHp_dT_out", i), wk.dhp_dt_out[i]);
        o.check(c, &fi("dHp_der_00", i), wk.dhp_der_00[i]);
        o.check(c, &fi("dHp_der_out", i), wk.dhp_der_out[i]);

        o.check(c, &fk("Y_face", k), model.aux.rsp.y_face_rsp[k0]);
        o.check(c, &fi("dY_dr_in", i), wk.dy_dr_in[i]);
        o.check(c, &fi("dY_dr_00", i), wk.dy_dr_00[i]);
        o.check(c, &fi("dY_dr_out", i), wk.dy_dr_out[i]);
        o.check(c, &fi("dY_dVol_00", i), wk.dy_dvol_00[i]);
        o.check(c, &fi("dY_dVol_out", i), wk.dy_dvol_out[i]);
        o.check(c, &fi("dY_dT_00", i), wk.dy_dt_00[i]);
        o.check(c, &fi("dY_dT_out", i), wk.dy_dt_out[i]);
        o.check(c, &fi("dY_der_00", i), wk.dy_der_00[i]);
        o.check(c, &fi("dY_der_out", i), wk.dy_der_out[i]);

        o.check(c, &fk("PII", k), model.aux.rsp.pii_rsp[k0]);
        o.check(c, &fi("dPII_dr_in", i), wk.dpii_dr_in[i]);
        o.check(c, &fi("dPII_dr_00", i), wk.dpii_dr_00[i]);
        o.check(c, &fi("dPII_dr_out", i), wk.dpii_dr_out[i]);
        o.check(c, &fi("dPII_dVol_00", i), wk.dpii_dvol_00[i]);
        o.check(c, &fi("dPII_dVol_out", i), wk.dpii_dvol_out[i]);
        o.check(c, &fi("dPII_dT_00", i), wk.dpii_dt_00[i]);
        o.check(c, &fi("dPII_dT_out", i), wk.dpii_dt_out[i]);
        o.check(c, &fi("dPII_der_00", i), wk.dpii_der_00[i]);
        o.check(c, &fi("dPII_der_out", i), wk.dpii_der_out[i]);

        o.check(c, &fk("Pvsc", k), model.aux.rsp.pvsc_rsp[k0]);
        o.check(c, &fi("d_Pvsc_dr_00", i), wk.d_pvsc_dr_00[i]);
        o.check(c, &fi("d_Pvsc_dr_in", i), wk.d_pvsc_dr_in[i]);
        o.check(c, &fi("d_Pvsc_dVol", i), wk.d_pvsc_dvol[i]);
        o.check(c, &fi("d_Pvsc_dT", i), wk.d_pvsc_dt[i]);
        o.check(c, &fi("d_Pvsc_der", i), wk.d_pvsc_der[i]);

        o.check(c, &fk("Ptrb", k), model.aux.rsp.ptrb_rsp[k0]);
        o.check(c, &fi("dPtrb_dr_00", i), wk.dptrb_dr_00[i]);
        o.check(c, &fi("dPtrb_dr_in", i), wk.dptrb_dr_in[i]);
        o.check(c, &fi("dPtrb_dVol_00", i), wk.dptrb_dvol_00[i]);
        o.check(c, &fi("dPtrb_dw_00", i), wk.dptrb_dw_00[i]);

        o.check(c, &fk("Chi", k), model.aux.rsp.chi_rsp[k0]);
        o.check(c, &fi("dChi_dr_in2", i), wk.dchi_dr_in2[i]);
        o.check(c, &fi("dChi_dr_in", i), wk.dchi_dr_in[i]);
        o.check(c, &fi("dChi_dr_00", i), wk.dchi_dr_00[i]);
        o.check(c, &fi("dChi_dr_out", i), wk.dchi_dr_out[i]);
        o.check(c, &fi("dChi_dT_in", i), wk.dchi_dt_in[i]);
        o.check(c, &fi("dChi_dT_00", i), wk.dchi_dt_00[i]);
        o.check(c, &fi("dChi_dT_out", i), wk.dchi_dt_out[i]);
        o.check(c, &fi("dChi_der_in", i), wk.dchi_der_in[i]);
        o.check(c, &fi("dChi_der_00", i), wk.dchi_der_00[i]);
        o.check(c, &fi("dChi_der_out", i), wk.dchi_der_out[i]);
        o.check(c, &fi("dChi_dw_00", i), wk.dchi_dw_00[i]);
        o.check_opt(c, &fi("dChi_dVol_in", i), wk.dchi_dvol_in[i]);
        o.check_opt(c, &fi("dChi_dVol_00", i), wk.dchi_dvol_00[i]);
        o.check_opt(c, &fi("dChi_dVol_out", i), wk.dchi_dvol_out[i]);

        o.check(c, &fk("Eq", k), model.aux.rsp.eq_rsp[k0]);
        o.check(c, &fi("dEq_dr_out", i), wk.deq_dr_out[i]);
        o.check(c, &fi("dEq_dr_00", i), wk.deq_dr_00[i]);
        o.check(c, &fi("dEq_dr_in", i), wk.deq_dr_in[i]);
        o.check(c, &fi("dEq_dr_in2", i), wk.deq_dr_in2[i]);
        o.check(c, &fi("dEq_dVol_out", i), wk.deq_dvol_out[i]);
        o.check(c, &fi("dEq_dVol_00", i), wk.deq_dvol_00[i]);
        o.check(c, &fi("dEq_dVol_in", i), wk.deq_dvol_in[i]);
        o.check(c, &fi("dEq_dT_out", i), wk.deq_dt_out[i]);
        o.check(c, &fi("dEq_dT_00", i), wk.deq_dt_00[i]);
        o.check(c, &fi("dEq_dT_in", i), wk.deq_dt_in[i]);
        o.check(c, &fi("dEq_der_out", i), wk.deq_der_out[i]);
        o.check(c, &fi("dEq_der_00", i), wk.deq_der_00[i]);
        o.check(c, &fi("dEq_der_in", i), wk.deq_der_in[i]);
        o.check(c, &fi("dEq_dw_00", i), wk.deq_dw_00[i]);

        o.check(c, &fk("SOURCE", k), model.aux.rsp.source_rsp[k0]);
        o.check(c, &fk("DAMP", k), model.aux.rsp.damp_rsp[k0]);
        o.check(c, &fk("DAMPR", k), model.aux.rsp.dampr_rsp[k0]);
        o.check(c, &fk("COUPL", k), model.aux.rsp.coupl_rsp[k0]);
        o.check_opt(c, &fi("dC_dr_in2", i), wk.dc_dr_in2[i]);
        o.check_opt(c, &fi("dC_dr_in", i), wk.dc_dr_in[i]);
        o.check_opt(c, &fi("dC_dr_00", i), wk.dc_dr_00[i]);
        o.check_opt(c, &fi("dC_dr_out", i), wk.dc_dr_out[i]);
        o.check_opt(c, &fi("dC_dVol_in", i), wk.dc_dvol_in[i]);
        o.check_opt(c, &fi("dC_dVol_00", i), wk.dc_dvol_00[i]);
        o.check_opt(c, &fi("dC_dVol_out", i), wk.dc_dvol_out[i]);
        o.check_opt(c, &fi("dC_dT_in", i), wk.dc_dt_in[i]);
        o.check_opt(c, &fi("dC_dT_00", i), wk.dc_dt_00[i]);
        o.check_opt(c, &fi("dC_dT_out", i), wk.dc_dt_out[i]);
        o.check_opt(c, &fi("dC_der_in", i), wk.dc_der_in[i]);
        o.check_opt(c, &fi("dC_der_00", i), wk.dc_der_00[i]);
        o.check_opt(c, &fi("dC_der_out", i), wk.dc_der_out[i]);
        o.check_opt(c, &fi("dC_dw_00", i), wk.dc_dw_00[i]);
    }

    for i in 0..=nzn {
        let lt = calc_lt(&mut model, &dc, &wk, i);
        o.check(c, &fi("Lt_00", i), lt.lt_00);
        o.check(c, &fi("dLt_dr_00", i), lt.dlt_dr_00);
        o.check(c, &fi("dLt_dr_in", i), lt.dlt_dr_in);
        o.check(c, &fi("dLt_dr_out", i), lt.dlt_dr_out);
        o.check(c, &fi("dLt_dVol_00", i), lt.dlt_dvol_00);
        o.check(c, &fi("dLt_dVol_out", i), lt.dlt_dvol_out);
        o.check(c, &fi("dLt_dT_00", i), lt.dlt_dt_00);
        o.check(c, &fi("dLt_dT_out", i), lt.dlt_dt_out);
        o.check(c, &fi("dLt_der_00", i), lt.dlt_der_00);
        o.check(c, &fi("dLt_der_out", i), lt.dlt_der_out);
        o.check(c, &fi("dLt_dw_00", i), lt.dlt_dw_00);
        o.check(c, &fi("dLt_dw_out", i), lt.dlt_dw_out);

        let lc = calc_lc(&mut model, &dc, &wk, i);
        o.check(c, &fi("Lc_00", i), lc.lc_00);
        o.check(c, &fi("dLc_dr_in", i), lc.dlc_dr_in);
        o.check(c, &fi("dLc_dr_00", i), lc.dlc_dr_00);
        o.check(c, &fi("dLc_dr_out", i), lc.dlc_dr_out);
        o.check(c, &fi("dLc_dVol_00", i), lc.dlc_dvol_00);
        o.check(c, &fi("dLc_dVol_out", i), lc.dlc_dvol_out);
        o.check(c, &fi("dLc_dT_00", i), lc.dlc_dt_00);
        o.check(c, &fi("dLc_dT_out", i), lc.dlc_dt_out);
        o.check(c, &fi("dLc_der_00", i), lc.dlc_der_00);
        o.check(c, &fi("dLc_der_out", i), lc.dlc_der_out);
        o.check(c, &fi("dLc_dw_00", i), lc.dlc_dw_00);
        o.check(c, &fi("dLc_dw_out", i), lc.dlc_dw_out);

        let tfr = t_form_of_calc_fr(&model, &dc, &wk, i);
        o.check(c, &fi("TFr_00", i), tfr.fr_00);
        o.check(c, &fi("TdFr_dr_out", i), tfr.dfr_dr_out);
        o.check(c, &fi("TdFr_dr_in", i), tfr.dfr_dr_in);
        o.check(c, &fi("TdFr_dr_00", i), tfr.dfr_dr_00);
        o.check(c, &fi("TdFr_dT_out", i), tfr.dfr_dt_out);
        o.check(c, &fi("TdFr_dT_00", i), tfr.dfr_dt_00);

        let fr = calc_fr(&model, &dc, &wk, i);
        if i >= 1 {
            let xp_chk = rsp_calc_xp(&model, &dc, &wk, 0.0, i, true);
            assert!(xp_chk.xp.is_finite());
        }
        o.check(c, &fi("Fr_00", i), fr.fr_00);
        o.check(c, &fi("dFr_dr_out", i), fr.dfr_dr_out);
        o.check(c, &fi("dFr_dr_00", i), fr.dfr_dr_00);
        o.check(c, &fi("dFr_dr_in", i), fr.dfr_dr_in);
        o.check(c, &fi("dFr_dVol_out", i), fr.dfr_dvol_out);
        o.check(c, &fi("dFr_dVol_00", i), fr.dfr_dvol_00);
        o.check(c, &fi("dFr_dT_out", i), fr.dfr_dt_out);
        o.check(c, &fi("dFr_dT_00", i), fr.dfr_dt_00);
        o.check(c, &fi("dFr_der_out", i), fr.dfr_der_out);
        o.check(c, &fi("dFr_der_00", i), fr.dfr_der_00);
    }

    for k in 1..=nzn {
        let k0 = k - 1;
        o.check(c, &fk("Lt", k), model.aux.rsp.lt_rsp[k0]);
        o.check(c, &fk("Lc", k), model.aux.rsp.lc_rsp[k0]);
    }

    save_start_vars(&mut model, &wk);
    for k in 1..=nzn {
        let k0 = k - 1;
        o.check(c, &fk("T_start", k), model.aux.rsp.t_start_rsp[k0]);
        o.check(c, &fk("r_start", k), model.aux.rsp.r_start_rsp[k0]);
        o.check(c, &fk("Pgas_start", k), model.aux.rsp.pgas_start[k0]);
        o.check(c, &fk("Prad_start", k), model.aux.rsp.prad_start[k0]);
        o.check(c, &fk("Pvsc_start", k), model.aux.rsp.pvsc_start[k0]);
        o.check(c, &fk("Vol_start", k), model.aux.rsp.vol_start[k0]);
        o.check(
            c,
            &fk("csound_start", k),
            model.aux.rsp.csound_start_rsp[k0],
        );
        o.check(c, &fk("opacity_start", k), model.aux.rsp.opacity_start[k0]);
        o.check(c, &fk("egas_start", k), model.aux.rsp.egas_start[k0]);
        o.check(c, &fk("erad_start", k), model.aux.rsp.erad_start[k0]);
        o.check(c, &fk("RSP_w_start", k), model.aux.rsp.w_start[k0]);
        o.check(c, &fk("Ptrb_start", k), model.aux.rsp.ptrb_start[k0]);
        o.check(c, &fk("Chi_start", k), model.aux.rsp.chi_start[k0]);
        o.check(c, &fk("v_start", k), model.aux.rsp.v_start_rsp[k0]);
        o.check(c, &fk("Fr_start", k), model.aux.rsp.fr_start[k0]);
        o.check(c, &fk("Lc_start", k), model.aux.rsp.lc_start[k0]);
        o.check(c, &fk("Lt_start", k), model.aux.rsp.lt_start[k0]);
        o.check(c, &fk("COUPL_start", k), model.aux.rsp.coupl_start[k0]);
    }
}

/// Replays every `rk_*` case.
pub(crate) fn run(o: &mut Oracle) {
    for c in o.case_ids("rk_") {
        run_one(o, &c);
    }
}

#[test]
fn kernels_r2_rows_match_mesa_26_4_1_at_zero_ulp() {
    let mut o = Oracle::load_from(ORACLE_TSV);
    run(&mut o);
    o.finish_slice();
}
