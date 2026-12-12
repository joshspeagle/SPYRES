// SPDX-License-Identifier: GPL-3.0-or-later
//! `calc_Fr`, `rsp_total_energy_integrals`, `calculate_energies`, `rsp_set_Teff`,
//! and `rsp_def` helpers (`fr_*`, `energy_*`) oracle replay.

use spyres_chem::NuclideCatalog;
use spyres_star::rsp::config::RspConfig;
use spyres_star::rsp::def::{RspDerivedConsts, F_EDD_ISOTROPIC};
use spyres_star::rsp::driver::rsp_total_energy_integrals;
use spyres_star::rsp::grid::{
    copy_from_xh_to_rsp, copy_results, finish_after_build_model,
    set_star_vars_rsp,
};
use spyres_star::rsp::hyd::{calculate_energies, rsp_set_teff};
use spyres_star::rsp::hyd_work::RspHydWork;
use spyres_star::rsp::unwired::{
    calc_fr, check_for_t_or_p_inversions, check_r,
};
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

fn run_fr_d_prad(o: &mut Oracle, c: &str) {
    let nzn = usize::try_from(o.input_int(c, "nzn")).expect("nzn");
    let hydro_only = o.input_int(c, "hydro_only") != 0;
    let l_center = o.input(c, "L_center");
    let r_center = o.input(c, "R_center");
    let g_edd = o.input(c, "g_Edd");

    let cat = NuclideCatalog::builtin_ref();
    let h1 = cat.get_nuclide_index("h1").expect("h1");
    let he4 = cat.get_nuclide_index("he4").expect("he4");
    let ctrl = StarControls {
        rsp_flag: true,
        rsp: RspConfig {
            nz: nzn,
            hydro_only,
            ..RspConfig::default()
        },
        ..StarControls::default()
    };
    let mut model =
        StarModel::new(nzn, vec![h1, he4], StarJobControls::default(), ctrl);
    model.l_center = l_center;
    model.r_center = r_center;
    model.aux.rsp.g_edd = g_edd;
    for k1 in 1..=nzn {
        let k0 = k1 - 1;
        model.r[k0] = o.input(c, &fk("r", k1));
        model.dm_bar[k0] = o.input(c, &fk("dm_bar", k1));
        model.opacity[k0] = o.input(c, &fk("opacity", k1));
        model.prad[k0] = o.input(c, &fk("Prad", k1));
        model.aux.rsp.vol_rsp[k0] = o.input(c, &fk("Vol", k1));
    }

    let mut dc = RspDerivedConsts::from_config(&model.controls.rsp, nzn);
    if hydro_only {
        dc.turn_off_time_weighting();
    }
    let mut wk = RspHydWork::from_model(&model);
    for i in 1..=nzn {
        wk.d_pr_dvol[i] = o.input(c, &fi("d_Pr_dVol", i));
        wk.d_pr_dr_in[i] = o.input(c, &fi("d_Pr_dr_in", i));
        wk.d_pr_dr_00[i] = o.input(c, &fi("d_Pr_dr_00", i));
        wk.d_pr_der[i] = o.input(c, &fi("d_Pr_der", i));
        wk.dk_dr_in[i] = o.input(c, &fi("dk_dr_in", i));
        wk.dk_dr_00[i] = o.input(c, &fi("dk_dr_00", i));
        wk.dk_dvol[i] = o.input(c, &fi("dk_dVol", i));
        wk.dk_dt[i] = o.input(c, &fi("dk_dT", i));
    }

    for i in 0..=nzn {
        let out = calc_fr(&model, &dc, &wk, i);
        check_0ulp(o, c, &fi("Fr_00", i), out.fr_00);
        o.check(c, &fi("dFr_dr_out", i), out.dfr_dr_out);
        o.check(c, &fi("dFr_dr_00", i), out.dfr_dr_00);
        o.check(c, &fi("dFr_dr_in", i), out.dfr_dr_in);
        o.check(c, &fi("dFr_dVol_out", i), out.dfr_dvol_out);
        o.check(c, &fi("dFr_dVol_00", i), out.dfr_dvol_00);
        o.check(c, &fi("dFr_dT_out", i), out.dfr_dt_out);
        o.check(c, &fi("dFr_dT_00", i), out.dfr_dt_00);
        o.check(c, &fi("dFr_der_out", i), out.dfr_der_out);
        o.check(c, &fi("dFr_der_00", i), out.dfr_der_00);
    }
}

#[allow(clippy::too_many_lines)]
fn run_energy_teff_def(o: &mut Oracle, c: &str) {
    let nzn = usize::try_from(o.input_int(c, "nzn")).expect("nzn");
    let tw = o.input_int(c, "tw") != 0;
    let hydro_only = o.input_int(c, "hydro_only") != 0;
    let dt = o.input(c, "dt");
    let tau_base = o.input(c, "tau_base");
    let tau_factor = o.input(c, "tau_factor");
    let mstar = o.input(c, "mstar");
    let m_center = o.input(c, "M_center");
    let r_center = o.input(c, "R_center");
    let l_center = o.input(c, "L_center");
    let v_center = o.input(c, "v_center");
    let e0 = o.input(c, "E0");
    let ede_start = o.input(c, "EDE_start");

    let cat = NuclideCatalog::builtin_ref();
    let h1 = cat.get_nuclide_index("h1").expect("h1");
    let he4 = cat.get_nuclide_index("he4").expect("he4");
    let ctrl = StarControls {
        rsp_flag: true,
        v_flag: true,
        tau_factor,
        rsp: RspConfig {
            nz: nzn,
            hydro_only,
            theta: 0.52,
            wtr: 0.53,
            wtc: 0.54,
            wtt: 0.55,
            gam: 0.56,
            ..RspConfig::default()
        },
        ..StarControls::default()
    };
    let mut model =
        StarModel::new(nzn, vec![h1, he4], StarJobControls::default(), ctrl);
    model.dt = dt;
    model.tau_base = tau_base;
    model.mstar = mstar;
    model.m_center = m_center;
    model.xmstar = mstar - m_center;
    model.r_center = r_center;
    model.l_center = l_center;
    model.v_center = v_center;
    model.aux.rsp.e0 = e0;
    model.aux.rsp.ede_start = ede_start;
    model.aux.rsp.ekmax = -1.0e50;
    model.aux.rsp.ekmin = 1.0e50;
    model.cgrav.fill(spyres_const::STANDARD_CGRAV);
    model.aux.mixing.gradt_sub_grada.resize(nzn, 0.0);

    let mut w_rsp = vec![0.0; nzn];
    for k1 in 1..=nzn {
        let k0 = k1 - 1;
        model.dm[k0] = o.input(c, &fk("dm", k1));
        model.m[k0] = o.input(c, &fk("m", k1));
        model.r[k0] = o.input(c, &fk("r", k1));
        model.v[k0] = o.input(c, &fk("v", k1));
        model.t[k0] = o.input(c, &fk("T", k1));
        model.pgas[k0] = o.input(c, &fk("Pgas", k1));
        model.prad[k0] = o.input(c, &fk("Prad", k1));
        model.peos[k0] = model.pgas[k0] + model.prad[k0];
        model.aux.rsp.egas_rsp[k0] = o.input(c, &fk("egas", k1));
        model.aux.rsp.erad_rsp[k0] = o.input(c, &fk("erad", k1));
        w_rsp[k0] = o.input(c, &fk("RSP_w", k1));
        // RSP's `s% RSP_Et` (`xh(i_Et_RSP,k) = RSP_w(k)**2`,
        // `star/private/rsp.f90:179`); `RspHydWork` takes `RSP_w` from it.
        // `aux.rsp.w` is RSP2's `s% w` and plays no part here.
        model.aux.rsp.et_rsp[k0] = w_rsp[k0] * w_rsp[k0];
        model.lum[k0] = o.input(c, &fk("L", k1));
        model.lum_start[k0] = o.input(c, &fk("L_start", k1));
        model.opacity[k0] = o.input(c, &fk("opacity", k1));
        model.grada[k0] = o.input(c, &fk("grada", k1));
        model.aux.rsp.y_face_rsp[k0] = o.input(c, &fk("Y_face", k1));
    }

    let mut dc = RspDerivedConsts::from_config(&model.controls.rsp, nzn);
    if !tw {
        dc.turn_on_time_weighting(&model.controls.rsp);
        dc.turn_off_time_weighting();
    }
    set_star_vars_rsp(&mut model, &dc).expect("set_star_vars_rsp");
    // The oracle driver sets `s% m_grav(1:N) = s% m(1:N)` after
    // `set_star_vars` (oracle driver `benchmarks/fortran_mesa/star_rsp_r2_oracles/step_eqns_cases.inc`, line 190); upstream `set_star_vars`
    // itself leaves grav to `finish_load_model` (`read_model.f90:95`).
    model.m_grav[..nzn].copy_from_slice(&model.m[..nzn]);
    for k1 in 1..=nzn {
        let k0 = k1 - 1;
        o.check(c, &fk("ssv_Vol", k1), model.aux.rsp.vol_rsp[k0]);
        o.check(c, &fk("ssv_lnd", k1), model.lnd[k0]);
        o.check(c, &fk("ssv_rho", k1), model.rho[k0]);
        o.check(c, &fk("ssv_lnT", k1), model.ln_t[k0]);
        o.check(c, &fk("ssv_lnR", k1), model.ln_r[k0]);
    }

    model.aux.rsp.f_edd_rsp.fill(F_EDD_ISOTROPIC);
    finish_after_build_model(&mut model);
    for k1 in 1..=nzn {
        let k0 = k1 - 1;
        o.check(c, &fk("fab_erad", k1), model.aux.rsp.erad_rsp[k0]);
        o.check(c, &fk("fab_Prad", k1), model.prad[k0]);
    }

    copy_results(&mut model, &dc).expect("copy_results");
    for k1 in 1..=nzn {
        let k0 = k1 - 1;
        o.check(c, &fk("cr_gradT", k1), model.gradt[k0]);
    }

    let (etot, total_rad) = if tw {
        rsp_total_energy_integrals(&mut model)
    } else {
        let mut wk = RspHydWork::from_model(&model);
        wk.w.copy_from_slice(&w_rsp);
        let tr = calculate_energies(&mut model, &dc, &wk);
        (model.aux.rsp.etot, tr)
    };
    o.check(c, "etot", etot);
    o.check(c, "total_radiation", total_rad);
    o.check(c, "ethe", model.aux.rsp.ethe);
    o.check(c, "econ", model.aux.rsp.econ);
    o.check(c, "ekin", model.aux.rsp.ekin);
    o.check(c, "egrv", model.aux.rsp.egrv);
    o.check(c, "erot", 0.0);
    o.check(c, "ede_start", model.aux.rsp.ede_start);

    rsp_set_teff(&mut model);
    o.check(c, "Teff", model.teff);

    copy_from_xh_to_rsp(&mut model, &dc).expect("copy_from_xh_to_rsp");
    for k1 in 1..=nzn {
        let k0 = k1 - 1;
        o.check(c, &fk("cfx_Vol", k1), model.aux.rsp.vol_rsp[k0]);
        o.check(c, &fk("cfx_Prad", k1), model.prad[k0]);
    }

    check_r(&model, "ok").expect("check_r");
    check_for_t_or_p_inversions(&model, "ok").expect("inversions");
}

pub(crate) fn run(o: &mut Oracle) {
    for cid in o.case_ids("fr_d_prad_") {
        run_fr_d_prad(o, &cid);
    }
    for cid in o.case_ids("energy_teff_") {
        run_energy_teff_def(o, &cid);
    }
}

#[test]
fn step_eqns_r2_rows_match_mesa_26_4_1_at_zero_ulp() {
    let mut o = Oracle::load_from(ORACLE_TSV);
    run(&mut o);
    o.finish_slice();
}
