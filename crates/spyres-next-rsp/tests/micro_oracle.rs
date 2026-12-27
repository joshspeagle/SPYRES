// SPDX-License-Identifier: GPL-3.0-or-later
//! Oracle tests comparing `spyres-next-rsp` `RspMicro` against frozen
//! `spyres-star` `rsp::eos_kap` across representative `rsp_Cepheid` envelope
//! conditions (`#2407`, M1).

use spyres_const::LN10;
use spyres_eos::{eos_dt_get_t, I_LN_E};
use spyres_kap::{KapCoOption, KapLowTOption, KapOption};
use spyres_next_eos::FastEos;
use spyres_next_rsp::micro::RspMicro;
use spyres_next_rsp::params::{cepheid_chem_ids, RspParams};
use spyres_star::rsp::eos_kap::{
    eval1_gamma_pt_get_rho, eval1_mesa_rho_given_pt, eval1_mesa_t_given_dp,
    eval_mesa_eos_and_kap, RspChemCache,
};
use spyres_star::{get_or_load_net, StarControls, StarJobControls, StarModel};

const REL_TOL: f64 = 1.0e-11;
const ROUND_TRIP_TOL: f64 = 1.0e-12;
const FROZEN_RHO_TOL: f64 = 1.0e-9; // Frozen `eval1_mesa_rho_given_pt` uses `rho_tol = 5e-10`.

fn assert_rel_tol(name: &str, got: f64, want: f64, tol: f64) {
    let denom = want.abs().max(1.0e-30);
    let rel = (got - want).abs() / denom;
    assert!(
        rel <= tol,
        "{name}: got={got:.17e}, want={want:.17e}, rel={rel:.3e} > {tol:.1e}"
    );
}

fn assert_rel(name: &str, got: f64, want: f64) {
    assert_rel_tol(name, got, want, REL_TOL);
}

fn frozen_cepheid_setup() -> (StarModel, RspChemCache) {
    let net = get_or_load_net("o18_and_ne22.net", None).expect("o18_and_ne22");
    let job = StarJobControls {
        create_rsp_model: true,
        initial_zfracs: 6,
        ..StarJobControls::default()
    };
    let controls = StarControls {
        rsp_x: 0.73,
        rsp_z: 0.007,
        zbase: 0.007,
        ..StarControls::default()
    };
    let mut model = StarModel::new(1, net.chem_id.clone(), job, controls);
    model
        .override_kap_config_with("test:micro_oracle", "rsp_Cepheid", |cfg| {
            cfg.zbase = 0.007;
            cfg.kap_option = KapOption::A09;
            cfg.kap_co_option = KapCoOption::A09Co;
            cfg.kap_low_t_option = KapLowTOption::LowTFa05A09p;
        })
        .expect("override kap_config");
    let chem = RspChemCache::from_controls(
        &model.chem_id,
        &model.job,
        &model.controls,
    )
    .expect("frozen RspChemCache");
    (model, chem)
}

#[test]
fn cepheid_composition_matches_frozen_rsp_chem_cache() {
    let (model, frozen) = frozen_cepheid_setup();
    let ids = cepheid_chem_ids().expect("cepheid_chem_ids");
    assert_eq!(ids, model.chem_id);

    let micro = RspMicro::cepheid_default().expect("RspMicro::cepheid_default");
    let c = micro.composition();
    assert_eq!(c.chem_id, frozen.chem_id);
    for (j, (&got, &want)) in c.xa.iter().zip(frozen.xa.iter()).enumerate() {
        assert_rel(&format!("xa[{j}]"), got, want);
    }
    assert_rel("abar", c.abar, frozen.abar);
    assert_rel("zbar", c.zbar, frozen.zbar);
    assert_rel("z53bar", c.z53bar, frozen.z53bar);
    assert_rel("xc", c.xc, frozen.xc);
    assert_rel("xn", c.xn, frozen.xn);
    assert_rel("xo", c.xo, frozen.xo);
    assert_rel("xne", c.xne, frozen.xne);
}

#[test]
fn eval_rho_t_matches_frozen_across_cepheid_envelope() {
    let (mut model, chem) = frozen_cepheid_setup();
    let micro = RspMicro::cepheid_default().expect("RspMicro::cepheid_default");

    // Representative Cepheid envelope: surface/photosphere, H/He ionization
    // zones, mid envelope, and deep envelope near T_inner = 2e6 K.
    let grid: &[(f64, f64)] = &[
        (-9.4, 3.71),
        (-8.5, 3.78),
        (-7.5, 4.00),
        (-7.0, 4.18),
        (-6.2, 4.45),
        (-5.6, 4.65),
        (-4.5, 5.15),
        (-3.6, 5.65),
        (-2.8, 6.00),
        (-2.4, 6.30),
    ];

    let mut log_rhos = Vec::with_capacity(grid.len());
    let mut log_ts = Vec::with_capacity(grid.len());
    let mut serial = Vec::with_capacity(grid.len());

    for &(lr, lt) in grid {
        log_rhos.push(lr);
        log_ts.push(lt);
        let t = spyres_math::exp10(lt);
        let vol = 1.0 / spyres_math::exp10(lr);
        let got = micro.eval_t_v(t, vol).expect("next eval_t_v");
        let got_lr = micro.eval_rho_t(lr, lt).expect("next eval_rho_t");
        let want = eval_mesa_eos_and_kap(&mut model, &chem, None, t, vol)
            .expect("frozen eval_mesa_eos_and_kap");
        let tag = format!("(lr={lr}, lt={lt})");
        assert_rel(&format!("pgas {tag}"), got.pgas, want.pgas);
        assert_rel(&format!("d_pg_dv {tag}"), got.d_pg_dv, want.d_pg_dv);
        assert_rel(&format!("d_pg_dt {tag}"), got.d_pg_dt, want.d_pg_dt);
        assert_rel(&format!("prad {tag}"), got.prad, want.prad);
        assert_rel(&format!("d_pr_dt {tag}"), got.d_pr_dt, want.d_pr_dt);
        assert_rel(&format!("egas {tag}"), got.egas, want.egas);
        let degas_rel = (got.d_egas_dv - want.d_egas_dv).abs()
            / want.d_egas_dv.abs().max(1.0e-30);
        if degas_rel > REL_TOL {
            let comp = micro.composition();
            let exact = micro.eos().eval_dt_exact(lr, lt, comp.x, comp.z);
            let route = match exact {
                Ok(Some(ref z)) => format!("Some({:?})", z.route),
                Ok(None) => "None(fallback eval_zone)".to_owned(),
                Err(ref e) => format!("Err({e})"),
            };
            let rho = 1.0 / vol;
            let e_tot = got.egas + got.erad;
            let de_dv = got.d_egas_dv + got.d_erad_dv;
            eprintln!(
                "DIAG d_egas_dv {tag}: route={route}, rho={rho:.17e}, \
                 e_tot={e_tot:.17e}, erad={:.17e}, de_dv={de_dv:.17e}, \
                 d_erad_dv={:.17e}, got={:.17e}, want={:.17e}, rel={degas_rel:.3e}",
                got.erad, got.d_erad_dv, got.d_egas_dv, want.d_egas_dv
            );
        }
        assert_rel(&format!("d_egas_dv {tag}"), got.d_egas_dv, want.d_egas_dv);
        assert_rel(&format!("d_egas_dt {tag}"), got.d_egas_dt, want.d_egas_dt);
        assert_rel(&format!("erad {tag}"), got.erad, want.erad);
        assert_rel(&format!("d_erad_dv {tag}"), got.d_erad_dv, want.d_erad_dv);
        assert_rel(&format!("d_erad_dt {tag}"), got.d_erad_dt, want.d_erad_dt);
        assert_rel(&format!("csnd {tag}"), got.csnd, want.csnd);
        assert_rel(&format!("cp {tag}"), got.cp, want.cp);
        assert_rel(&format!("cpv {tag}"), got.cpv, want.cpv);
        assert_rel(&format!("cpt {tag}"), got.cpt, want.cpt);
        assert_rel(&format!("q {tag}"), got.q, want.q);
        assert_rel(&format!("qv {tag}"), got.qv, want.qv);
        assert_rel(&format!("qt {tag}"), got.qt, want.qt);
        assert_rel(&format!("op {tag}"), got.op, want.op);
        assert_rel(&format!("opv {tag}"), got.opv, want.opv);
        assert_rel(&format!("opt {tag}"), got.opt, want.opt);
        serial.push(got_lr);
    }

    let par = micro
        .eval_shells_par(&log_rhos, &log_ts)
        .expect("eval_shells_par");
    assert_eq!(par.len(), serial.len());
    for (k, (g, s)) in par.iter().zip(serial.iter()).enumerate() {
        assert_eq!(g.pgas.to_bits(), s.pgas.to_bits(), "shell {k} pgas");
        assert_eq!(g.egas.to_bits(), s.egas.to_bits(), "shell {k} egas");
        assert_eq!(g.op.to_bits(), s.op.to_bits(), "shell {k} op");
    }
}

#[test]
fn inversions_match_frozen_eos_inv() {
    let (mut model, chem) = frozen_cepheid_setup();
    let params = RspParams::cepheid_default();
    let ids = cepheid_chem_ids().expect("cepheid_chem_ids");
    let micro = RspMicro::new(ids, &params).expect("RspMicro::new");
    let ht = FastEos::ht().expect("helm table");

    for &(lr, lt) in &[(-8.5_f64, 3.78_f64), (-6.2, 4.45), (-2.8, 6.00)] {
        let rho = spyres_math::exp10(lr);
        let t = spyres_math::exp10(lt);
        let vol = 1.0 / rho;
        let base = eval_mesa_eos_and_kap(&mut model, &chem, None, t, vol)
            .expect("base");
        let next_base = micro.eval_t_v(t, vol).expect("next base");
        let p_tot = next_base.pgas + next_base.prad;
        let e_tot = next_base.egas + next_base.erad;
        let e_gas = next_base.egas;
        let p_tot_frozen = base.pgas + base.prad;
        let e_tot_frozen = base.egas + base.erad;

        let g_rho = micro
            .gamma_rho_of_pt(p_tot_frozen, t)
            .expect("next gamma_rho_of_pt");
        let w_grho = eval1_gamma_pt_get_rho(&chem, p_tot_frozen, t)
            .expect("frozen gamma_rho_of_pt");
        assert_rel("gamma_rho_of_pt", g_rho, w_grho);

        let rho_got = micro
            .rho_of_pt(p_tot, t, rho * 1.05)
            .expect("next rho_of_pt");
        assert_rel_tol("rho_of_pt round-trip", rho_got, rho, ROUND_TRIP_TOL);
        let rho_want =
            eval1_mesa_rho_given_pt(&model, &chem, p_tot_frozen, t, rho * 1.05)
                .expect("frozen rho_of_pt");
        assert_rel_tol(
            "rho_of_pt vs frozen",
            rho_got,
            rho_want,
            FROZEN_RHO_TOL,
        );

        let t_pressure_got = micro
            .t_of_prho(p_tot, rho, t * 0.95)
            .expect("next t_of_prho");
        assert_rel_tol(
            "t_of_prho round-trip",
            t_pressure_got,
            t,
            ROUND_TRIP_TOL,
        );
        let t_pressure_want =
            eval1_mesa_t_given_dp(&model, &chem, vol, p_tot_frozen, t * 0.95)
                .expect("frozen t_of_prho");
        assert_rel("t_of_prho vs frozen", t_pressure_got, t_pressure_want);

        let t_energy_got = micro
            .t_of_erho(e_tot, rho, t * 1.05)
            .expect("next t_of_erho");
        assert_rel_tol("t_of_erho round-trip", t_energy_got, t, ROUND_TRIP_TOL);
        let t_energy_want = eos_dt_get_t(
            ht,
            &chem.chem_id,
            &chem.xa,
            lr,
            isize::try_from(I_LN_E).expect("I_LN_E fits isize"),
            spyres_math::log10(e_tot_frozen) * LN10,
            spyres_math::log10(t * 1.05),
            1.0e-11,
            1.0e-11 * LN10,
            100,
            &model.eos_config,
        )
        .expect("frozen t_of_erho")
        .linear_result;
        assert_rel("t_of_erho vs frozen", t_energy_got, t_energy_want);

        let teg_got = micro
            .t_of_egas_rho(e_gas, rho, t * 1.05)
            .expect("next t_of_egas_rho");
        assert_rel_tol("t_of_egas_rho round-trip", teg_got, t, ROUND_TRIP_TOL);
    }
}
