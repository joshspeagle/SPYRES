// SPDX-License-Identifier: GPL-3.0-or-later
//! `star/private/hydro_rsp2.f90` 0-ULP oracle replay (`rsp2_*`).

use spyres_chem::NuclideCatalog;
use spyres_const::{PI4, STANDARD_CGRAV};
use spyres_eos::{I_CHI_RHO, I_CHI_T, I_CP, I_GRAD_AD, I_LN_E};
use spyres_star::hydro::eqns::HenyeySystem;
use spyres_star::rsp::config::Rsp2Controls;
use spyres_star::rsp::rsp2::compute_rsp2_uq_face;
use spyres_star::rsp::rsp2_ad::{
    eval_and_save_rsp2_eqns, eval_rsp2_hp_face_ad, set_etrb_start_vars,
    update_rsp2_vars_ad,
};
use spyres_star::rsp::rsp2_eqns::{
    eval_rsp2_profile_equations, hp_face_for_rsp2_val,
    rsp2_adjust_vars_before_call_solver,
};
use spyres_star::state::star_ad::{
    StarAdExt, StarAdOrder1, I_LND_00, I_LNR_00, I_LNT_00,
};
use spyres_star::{StarControls, StarJobControls, StarModel};

use super::{fk, Oracle};

const ORACLE_TSV: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../benchmarks/fortran_mesa/star_rsp_r2_oracles/",
    "mesa_26_4_1_star_rsp_r2_oracles.tsv"
));

fn check_0ulp(o: &mut Oracle, case: &str, field: &str, got: f64) {
    o.check_bits(case, field, got.to_bits());
}

#[allow(clippy::too_many_lines)]
fn build_rsp2_model(o: &mut Oracle) -> StarModel {
    let cid = "rsp2_state";
    let nz = usize::try_from(o.input_int(cid, "nz")).expect("nz");
    let dt = o.input(cid, "dt");
    let m_center = o.input(cid, "m_center");
    let r_center = o.input(cid, "r_center");
    let xmstar = o.input(cid, "xmstar");
    let mstar = o.input(cid, "mstar");

    let rsp2 = Rsp2Controls {
        alfap: o.input(cid, "alfap"),
        alfad: o.input(cid, "alfad"),
        alfam: o.input(cid, "alfam"),
        alfat: o.input(cid, "alfat"),
        alfar: o.input(cid, "alfar"),
        lsurf_factor: o.input(cid, "lsurf_factor"),
        source_seed: o.input(cid, "source_seed"),
        w_min_for_damping: o.input(cid, "w_min"),
        num_outermost_cells_forced_nonturbulent: 2,
        nz_div_ibotom: 4.0,
        assume_hse: false,
        use_mass_interp_face_values: true,
        use_tdc_enthalpy_flux_limiter: true,
        use_stellingwerf_lr: true,
        ..Rsp2Controls::default()
    };
    let mut ctrl = StarControls {
        v_flag: true,
        rsp_flag: false,
        rsp2_flag: true,
        mixing_length_alpha: o.input(cid, "alpha"),
        using_velocity_time_centering: true,
        include_p_in_velocity_time_centering: true,
        include_l_in_velocity_time_centering: true,
        p_theta_for_velocity_time_centering: o.input(cid, "p_theta"),
        l_theta_for_velocity_time_centering: o.input(cid, "l_theta"),
        dedt_eqn_r_scale: 0.0,
        rsp2,
        ..StarControls::default()
    };
    ctrl.rsp.nz_div_ibotom = 4.0;
    // `s% alt_scale_height_flag = .false.` (oracle driver `benchmarks/fortran_mesa/star_rsp_r2_oracles/rsp2_cases.inc`, line 49).
    ctrl.mix_wind.alt_scale_height_flag = false;

    let cat = NuclideCatalog::builtin_ref();
    let h1 = cat.get_nuclide_index("h1").expect("h1");
    let mut model =
        StarModel::new(nz, vec![h1], StarJobControls::default(), ctrl);
    model.dt = dt;
    model.m_center = m_center;
    model.r_center = r_center;
    model.xmstar = xmstar;
    model.mstar = mstar;
    let _ = o.input(cid, "total_internal_energy_old");
    model.aux.rsp.resize(nz);
    model.aux.uq_ad.resize(nz, StarAdOrder1::ZERO);
    model.aux.eq_ad.resize(nz, StarAdOrder1::ZERO);
    model.aux.r_start.resize(nz, 0.0);
    model.aux.rho_start.resize(nz, 0.0);

    for k1 in 1..=nz {
        let k0 = k1 - 1;
        model.dm[k0] = o.input(cid, &fk("dm", k1));
        model.dm_bar[k0] = o.input(cid, &fk("dm_bar", k1));
        model.dq[k0] = o.input(cid, &fk("dq", k1));
        model.m[k0] = o.input(cid, &fk("m", k1));
        model.m_grav[k0] = model.m[k0];
        model.cgrav[k0] = STANDARD_CGRAV;
        model.r[k0] = o.input(cid, &fk("r", k1));
        model.ln_r[k0] = o.input(cid, &fk("lnR", k1));
        model.aux.r_start[k0] = o.input(cid, &fk("r_start", k1));
        model.ln_r_start[k0] = o.input(cid, &fk("lnR_start", k1));
        model.t[k0] = o.input(cid, &fk("T", k1));
        model.ln_t[k0] = o.input(cid, &fk("lnT", k1));
        model.rho[k0] = o.input(cid, &fk("rho", k1));
        model.lnd[k0] = o.input(cid, &fk("lnd", k1));
        model.aux.rho_start[k0] = o.input(cid, &fk("rho_start", k1));
        model.lnd_start[k0] = spyres_math::log(model.aux.rho_start[k0]);
        model.peos[k0] = o.input(cid, &fk("Peos", k1));
        model.ln_peos[k0] = o.input(cid, &fk("lnPeos", k1));
        model.pgas[k0] = 0.92 * model.peos[k0];
        model.lum[k0] = o.input(cid, &fk("L", k1));
        model.lum_start[k0] = o.input(cid, &fk("L_start", k1));
        model.v[k0] = o.input(cid, &fk("v", k1));
        model.v_start[k0] = o.input(cid, &fk("v_start", k1));
        let w_k = o.input(cid, &fk("w", k1));
        let w_s = o.input(cid, &fk("w_start", k1));
        model.aux.rsp.w[k0] = w_k;
        model.aux.rsp.w_start[k0] = w_s;
        model.aux.rsp.hp_face[k0] = o.input(cid, &fk("Hp_face", k1));
        let _ = o.input(cid, &fk("Hp_face_start", k1));
        model.aux.rsp.ptrb_start[k0] = o.input(cid, &fk("Ptrb_start", k1));
        model.gradt[k0] = o.input(cid, &fk("gradT", k1));
        model.grada[k0] = o.input(cid, &fk("grada", k1));
        model.cp[k0] = o.input(cid, &fk("cp", k1));
        model.chi_t[k0] = o.input(cid, &fk("chiT", k1));
        model.chi_rho[k0] = o.input(cid, &fk("chiRho", k1));
        model.ln_peos_ad[k0] = StarAdOrder1::from_dlnd_dlnt_00(
            model.ln_peos[k0],
            model.chi_rho[k0],
            model.chi_t[k0],
        );
        model.csound[k0] = o.input(cid, &fk("csound", k1));
        model.opacity[k0] = o.input(cid, &fk("opacity", k1));
        model.d_opacity_dlnd[k0] = o.input(cid, &fk("d_opacity_dlnd", k1));
        model.d_opacity_dlnt[k0] = o.input(cid, &fk("d_opacity_dlnT", k1));
        model.energy[k0] = o.input(cid, &fk("energy", k1));
        model.energy_start[k0] = o.input(cid, &fk("energy_start", k1));
        model.ln_e[k0] = spyres_math::log(model.energy[k0]);
        model.eos_d_dlnd[k0][I_LN_E] = 0.05;
        model.eos_d_dlnt[k0][I_LN_E] = 1.02;
        model.eos_d_dlnd[k0][I_CP] = o.input(cid, &fk("dcp_dlnd", k1));
        model.eos_d_dlnt[k0][I_CP] = o.input(cid, &fk("dcp_dlnT", k1));
        model.eos_d_dlnd[k0][I_GRAD_AD] = o.input(cid, &fk("dgradad_dlnd", k1));
        model.eos_d_dlnt[k0][I_GRAD_AD] = o.input(cid, &fk("dgradad_dlnT", k1));
        model.eos_d_dlnd[k0][I_CHI_T] = o.input(cid, &fk("dchit_dlnd", k1));
        model.eos_d_dlnt[k0][I_CHI_T] = o.input(cid, &fk("dchit_dlnT", k1));
        model.eos_d_dlnd[k0][I_CHI_RHO] = o.input(cid, &fk("dchirho_dlnd", k1));
        model.eos_d_dlnt[k0][I_CHI_RHO] = o.input(cid, &fk("dchirho_dlnT", k1));
    }
    model.pack_xh();
    model
}

#[allow(clippy::too_many_lines)]
pub(crate) fn run(o: &mut Oracle) {
    let mut model = build_rsp2_model(o);
    let nz = model.nz;

    for k1 in 1..=nz {
        let k0 = k1 - 1;
        if k1 > 1 {
            let denom = model.dq[k0 - 1] + model.dq[k0];
            let alfa = model.dq[k0 - 1] / denom;
            let beta = 1.0 - alfa;
            o.check("rsp2_hp_nohse", &fk("alfa", k1), alfa);
            o.check("rsp2_hp_nohse", &fk("beta", k1), beta);
        }
        let hp_v = hp_face_for_rsp2_val(&model, k0).expect("RSP2 routine");
        let hp_ad = eval_rsp2_hp_face_ad(&model, k0).expect("RSP2 routine");
        o.check("rsp2_hp_nohse", &fk("hp_val", k1), hp_v);
        o.check("rsp2_hp_nohse", &fk("hp_ad", k1), hp_ad.val);
        o.check("rsp2_hp_nohse", &fk("dhp_dlnr", k1), hp_ad.d1[I_LNR_00]);
        o.check("rsp2_hp_nohse", &fk("dhp_dlnd", k1), hp_ad.d1[I_LND_00]);
        o.check("rsp2_hp_nohse", &fk("dhp_dlnt", k1), hp_ad.d1[I_LNT_00]);
    }

    model.override_controls_with("test:rsp2", "test setup", |__cfg| {
        __cfg.rsp2.assume_hse = true;
    }).unwrap();
    for k1 in 1..=nz {
        let hp_v = hp_face_for_rsp2_val(&model, k1 - 1).expect("RSP2 routine");
        o.check("rsp2_hp_hse", &fk("hp_val", k1), hp_v);
    }
    model.override_controls_with("test:rsp2", "test setup", |__cfg| {
        __cfg.rsp2.assume_hse = false;
    }).unwrap();

    update_rsp2_vars_ad(&mut model).expect("RSP2 routine");
    let i_hp = model.layout.i_hp.expect("i_hp");
    let nvar = model.layout.nvar_hydro;
    for k1 in 1..=nz {
        let k0 = k1 - 1;
        let area = PI4 * spyres_math::pow2(model.r[k0]);
        o.check("rsp2_vars", &fk("Hp_face", k1), model.aux.rsp.hp_face[k0]);
        o.check("rsp2_vars", &fk("Y_face", k1), model.aux.rsp.y_face_rsp[k0]);
        o.check("rsp2_vars", &fk("PII", k1), model.aux.rsp.pii_rsp[k0]);
        o.check("rsp2_vars", &fk("Chi", k1), model.aux.rsp.chi_rsp[k0]);
        o.check("rsp2_vars", &fk("Eq", k1), model.aux.rsp.eq_rsp[k0]);
        o.check("rsp2_vars", &fk("COUPL", k1), model.aux.rsp.coupl_rsp[k0]);
        let lr_want = o.expected("rsp2_vars", &fk("Lr", k1));
        assert_eq!(
            model.aux.rsp.fr_rsp[k0].to_bits(),
            (lr_want * (1.0 / area)).to_bits(),
            "rsp2_vars Fr({k1}) mismatch"
        );
        o.check("rsp2_vars", &fk("Lc", k1), model.aux.rsp.lc_rsp[k0]);
        o.check("rsp2_vars", &fk("Lt", k1), model.aux.rsp.lt_rsp[k0]);
        o.check("rsp2_vars", &fk("xh_Hp", k1), model.xh[k0 * nvar + i_hp]);
        o.check("rsp2_vars", &fk("eq_cell", k1), model.aux.eq_ad[k0].val);
        o.check("rsp2_vars", &fk("uq_face", k1), model.aux.uq_ad[k0].val);
        if k0 > 0 && model.aux.uq_ad[k0].val != 0.0 {
            let r_00 = spyres_math::exp(model.ln_r[k0]);
            #[allow(clippy::manual_midpoint)]
            let r_tc = if model.controls.using_velocity_time_centering {
                (r_00 + spyres_math::exp(model.ln_r_start[k0])) * 0.5
            } else {
                r_00
            };
            let uq_direct = compute_rsp2_uq_face(
                model.aux.rsp.chi_rsp[k0 - 1],
                model.aux.rsp.chi_rsp[k0],
                r_tc,
                model.dm_bar[k0],
            );
            assert!(
                uq_direct
                    .to_bits()
                    .abs_diff(model.aux.uq_ad[k0].val.to_bits())
                    <= 1,
                "compute_rsp2_uq_face({k1}) mismatch (>1 ULP)"
            );
        }
    }

    set_etrb_start_vars(&mut model).expect("set_etrb_start_vars");
    for k0 in 0..nz {
        let k1 = k0 + 1;
        o.check(
            "rsp2_etrb_start",
            &fk("Y_face_start", k1),
            model.aux.rsp.y_face_rsp[k0],
        );
        o.check(
            "rsp2_etrb_start",
            &fk("Lt_start", k1),
            model.aux.rsp.lt_start[k0],
        );
        o.check(
            "rsp2_etrb_start",
            &fk("w_start", k1),
            model.aux.rsp.w_start[k0],
        );
        o.check(
            "rsp2_etrb_start",
            &fk("Hp_face_start", k1),
            model.aux.rsp.hp_face[k0],
        );
    }

    let prof = eval_rsp2_profile_equations(&mut model).expect("RSP2 routine");
    let mut sys = HenyeySystem::new(nz, nvar, vec![1.0; nz * nvar]);
    eval_and_save_rsp2_eqns(&mut model, &mut sys).expect("RSP2 routine");
    let i_equ_l = model.layout.i_equ_l;
    let i_equ_hp = model.layout.i_equ_hp.expect("i_equ_hp");
    let i_lum = model.layout.i_lum;
    let i_w = model.layout.i_w.expect("i_w");
    for k1 in 1..=nz {
        let k0 = k1 - 1;
        o.check("rsp2_eqns", &fk("equL", k1), prof.equ_l[k0]);
        o.check("rsp2_eqns", &fk("equHp", k1), prof.equ_hp[k0]);
        o.check("rsp2_eqns", &fk("equw", k1), prof.equ_etrb[k0]);
        o.check(
            "rsp2_eqns",
            &fk("dL_dL", k1),
            sys.dblk[(k0 * nvar + i_equ_l) * nvar + i_lum],
        );
        o.check(
            "rsp2_eqns",
            &fk("dL_dw", k1),
            sys.dblk[(k0 * nvar + i_equ_l) * nvar + i_w],
        );
        o.check(
            "rsp2_eqns",
            &fk("dHp_dHp", k1),
            sys.dblk[(k0 * nvar + i_equ_hp) * nvar + i_hp],
        );
    }

    for val in &mut model.aux.rsp.w[2..6] {
        *val = 50.0_f64;
    }
    rsp2_adjust_vars_before_call_solver(&mut model).expect("RSP2 routine");
    for k1 in 1..=nz {
        let k0 = k1 - 1;
        check_0ulp(
            o,
            "rsp2_adjust_w",
            &fk("w", k1),
            model.aux.rsp.w[k0],
        );
    }
    model.save_start_values().expect("save_start_values");
    for k0 in 0..nz {
        assert_eq!(
            model.aux.rsp.w_start[k0].to_bits(),
            model.aux.rsp.w[k0].to_bits(),
            "save_start_values w_start({k0}) mismatch"
        );
    }
}

#[test]
fn rsp2_r2_rows_match_mesa_26_4_1_at_zero_ulp() {
    let mut o = Oracle::load_from(ORACLE_TSV);
    run(&mut o);
    o.finish_slice();
}
