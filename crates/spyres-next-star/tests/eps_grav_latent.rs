// SPDX-License-Identifier: GPL-3.0-or-later
//! Skye crystallization latent-heat check for [`local_work_eps_grav`]
//! (`#2335`, departure `#2336`): integrates `-De/Dt - P_work D(1/rho)/Dt`
//! across the Skye phase transition and compares against the frozen engine's
//! `do_std_eps_grav` (`spyres_star::hydro::eps_grav::eval_eps_grav_std_cell`)
//! with and without its explicit latent-heat terms.

use spyres_const::CRAD;
use spyres_eos::{
    skye_eos_into, EosEvalOutput, HelmTable, SkyeConfig, I_CHI_RHO, I_CHI_T,
    I_CP, I_GRAD_AD, I_LATENT_DDLNRHO, I_LATENT_DDLNT, I_LN_E, I_LN_PGAS,
    I_PHASE,
};
use spyres_next_num::{Exact, Plain, Real};
use spyres_next_star::physics::local_work_eps_grav;
use spyres_star::controls::{StarControls, StarJobControls};
use spyres_star::hydro::eps_grav::eval_eps_grav_std_cell;
use spyres_star::state::model::StarModel;

fn eval_skye(
    cfg: &SkyeConfig,
    ht: &HelmTable,
    log_rho: f64,
    log_t: f64,
) -> (EosEvalOutput, f64, f64) {
    let xa = [0.5_f64, 0.5_f64];
    let z = [6_usize, 8_usize];
    let acmi = [12.0_f64, 16.0_f64];
    let ytot1: f64 = xa[0] / acmi[0] + xa[1] / acmi[1];
    let abar = 1.0 / ytot1;
    let zbar = abar * (xa[0] * 6.0 / acmi[0] + xa[1] * 8.0 / acmi[1]);
    let rho = 10.0_f64.powf(log_rho);
    let t = 10.0_f64.powf(log_t);
    let mut out = EosEvalOutput::zeros(2);
    skye_eos_into(cfg, ht, t, rho, abar, zbar, &xa, &z, &acmi, &acmi, &mut out)
        .expect("skye_eos_into");
    let p_tot = out.res[I_LN_PGAS].exp() + (1.0 / 3.0) * CRAD * t.powi(4);
    (out, rho, p_tot)
}

fn fill_model(
    model: &mut StarModel,
    out: &EosEvalOutput,
    rho: f64,
    t: f64,
    out_s: &EosEvalOutput,
    rho_s: f64,
    t_s: f64,
    dt: f64,
    with_latent: bool,
) {
    let k = 0;
    model.dt = dt;
    model.rho[k] = rho;
    model.lnd[k] = rho.ln();
    model.t[k] = t;
    model.ln_t[k] = t.ln();
    model.lnd_start[k] = rho_s.ln();
    model.ln_t_start[k] = t_s.ln();
    model.aux.dxh_lnd[k] = rho.ln() - rho_s.ln();
    model.aux.dxh_lnt[k] = t.ln() - t_s.ln();
    model.cp[k] = out.res[I_CP];
    model.grada[k] = out.res[I_GRAD_AD];
    model.chi_t[k] = out.res[I_CHI_T];
    model.chi_rho[k] = out.res[I_CHI_RHO];
    model.aux.cp_start[k] = out_s.res[I_CP];
    model.aux.grada_start[k] = out_s.res[I_GRAD_AD];
    model.aux.chi_t_start[k] = out_s.res[I_CHI_T];
    model.aux.chi_rho_start[k] = out_s.res[I_CHI_RHO];
    if with_latent {
        model.aux.latent_ddlnt[k] = out.res[I_LATENT_DDLNT];
        model.aux.latent_ddlnrho[k] = out.res[I_LATENT_DDLNRHO];
        model.aux.latent_ddlnt_start[k] = out_s.res[I_LATENT_DDLNT];
        model.aux.latent_ddlnrho_start[k] = out_s.res[I_LATENT_DDLNRHO];
    } else {
        model.aux.latent_ddlnt[k] = 0.0;
        model.aux.latent_ddlnrho[k] = 0.0;
        model.aux.latent_ddlnt_start[k] = 0.0;
        model.aux.latent_ddlnrho_start[k] = 0.0;
    }
}

#[test]
fn local_work_matches_frozen_do_std_eps_grav_across_skye_phase_transition() {
    let ht = HelmTable::builtin().expect("builtin HELM");
    let skye_cfg = SkyeConfig::default();
    let mut controls = StarControls::default();
    controls.use_time_centered_eps_grav = true;
    controls.include_composition_in_eps_grav = false;
    let mut model =
        StarModel::new(1, vec![1, 2], StarJobControls::default(), controls);
    model.aux.doing_relax = false;

    // 50/50 C/O white-dwarf core cooling across crystallization at logRho=7.0.
    let log_rho0 = 7.0_f64;
    let log_t_hi = 6.95_f64;
    let log_t_lo = 6.50_f64;
    let n_steps = 400_usize;
    let dt = 1.0_f64;

    let mut q_local_be = 0.0_f64;
    let mut q_local_tc = 0.0_f64;
    let mut q_std_lat = 0.0_f64;
    let mut q_std_no_lat = 0.0_f64;
    let mut max_abs_latent = 0.0_f64;
    let mut phase_min = f64::INFINITY;
    let mut phase_max = f64::NEG_INFINITY;

    let (mut prev, mut rho_prev, mut p_prev) =
        eval_skye(&skye_cfg, &ht, log_rho0, log_t_hi);
    let e_hi = prev.res[I_LN_E].exp();
    let mut t_prev = 10.0_f64.powf(log_t_hi);
    for i in 1..=n_steps {
        let frac = (i as f64) / (n_steps as f64);
        let log_t = log_t_hi + frac * (log_t_lo - log_t_hi);
        let t = 10.0_f64.powf(log_t);
        let (cur, rho, p) = eval_skye(&skye_cfg, &ht, log_rho0, log_t);
        let e = cur.res[I_LN_E].exp();
        let e_prev = prev.res[I_LN_E].exp();
        phase_min = phase_min.min(cur.res[I_PHASE]);
        phase_max = phase_max.max(cur.res[I_PHASE]);
        max_abs_latent = max_abs_latent.max(cur.res[I_LATENT_DDLNT].abs());

        q_local_be += local_work_eps_grav(
            Plain::<Exact>::cst(e),
            e_prev,
            Plain::<Exact>::cst(rho),
            rho_prev,
            Plain::<Exact>::cst(p),
            None,
            dt,
        )
        .0 * dt;
        q_local_tc += local_work_eps_grav(
            Plain::<Exact>::cst(e),
            e_prev,
            Plain::<Exact>::cst(rho),
            rho_prev,
            Plain::<Exact>::cst(p),
            Some(p_prev),
            dt,
        )
        .0 * dt;

        fill_model(&mut model, &cur, rho, t, &prev, rho_prev, t_prev, dt, true);
        q_std_lat +=
            eval_eps_grav_std_cell(&model, 0).expect("std latent").val * dt;
        fill_model(
            &mut model, &cur, rho, t, &prev, rho_prev, t_prev, dt, false,
        );
        q_std_no_lat += eval_eps_grav_std_cell(&model, 0)
            .expect("std no latent")
            .val
            * dt;

        prev = cur;
        rho_prev = rho;
        p_prev = p;
        t_prev = t;
    }
    let e_lo = prev.res[I_LN_E].exp();
    let delta_e = e_hi - e_lo;

    assert!(
        phase_min < 0.05 && phase_max > 0.95,
        "trajectory must cross Skye liquid->solid transition: \
         phase=[{phase_min}, {phase_max}]"
    );
    assert!(
        max_abs_latent > 1.0e13,
        "expected substantial latent_ddlnT across transition, got \
         {max_abs_latent:e}"
    );
    // Constant-density telescope identity.
    assert!(
        (q_local_be - delta_e).abs() <= 1.0e-12 * delta_e.abs(),
        "q_local_be={q_local_be:e} delta_e={delta_e:e}"
    );
    assert!(
        (q_local_tc - delta_e).abs() <= 1.0e-12 * delta_e.abs(),
        "q_local_tc={q_local_tc:e} delta_e={delta_e:e}"
    );

    let rel_with_lat = (q_local_tc - q_std_lat).abs() / delta_e.abs();
    let rel_no_lat = (q_local_tc - q_std_no_lat).abs() / delta_e.abs();
    assert!(
        rel_with_lat <= 5.0e-3,
        "phase=[{phase_min:.3},{phase_max:.3}] max|lat|={max_abs_latent:e} \
         q_local_tc={q_local_tc:e} q_std_lat={q_std_lat:e} \
         q_std_no_lat={q_std_no_lat:e} rel_lat={rel_with_lat:e} \
         rel_no_lat={rel_no_lat:e}"
    );
    assert!(
        rel_no_lat > 5.0 * rel_with_lat,
        "omitting latent heat must degrade match: rel_lat={rel_with_lat:e} \
         rel_no_lat={rel_no_lat:e}"
    );

    // Also test a diagonal (cooling + compressing) path crossing the transition.
    let (mut prev, mut rho_prev, mut p_prev) =
        eval_skye(&skye_cfg, &ht, 6.85, log_t_hi);
    let mut t_prev = 10.0_f64.powf(log_t_hi);
    let (mut q_tc, mut q_lat, mut q_nolat) = (0.0, 0.0, 0.0);
    for i in 1..=n_steps {
        let frac = (i as f64) / (n_steps as f64);
        let log_rho = 6.85 + 0.30 * frac;
        let log_t = log_t_hi + frac * (log_t_lo - log_t_hi);
        let t = 10.0_f64.powf(log_t);
        let (cur, rho, p) = eval_skye(&skye_cfg, &ht, log_rho, log_t);
        let e = cur.res[I_LN_E].exp();
        let e_prev = prev.res[I_LN_E].exp();
        q_tc += local_work_eps_grav(
            Plain::<Exact>::cst(e),
            e_prev,
            Plain::<Exact>::cst(rho),
            rho_prev,
            Plain::<Exact>::cst(p),
            Some(p_prev),
            dt,
        )
        .0 * dt;
        fill_model(&mut model, &cur, rho, t, &prev, rho_prev, t_prev, dt, true);
        q_lat += eval_eps_grav_std_cell(&model, 0)
            .expect("diag std latent")
            .val
            * dt;
        fill_model(
            &mut model, &cur, rho, t, &prev, rho_prev, t_prev, dt, false,
        );
        q_nolat += eval_eps_grav_std_cell(&model, 0)
            .expect("diag std no latent")
            .val
            * dt;
        prev = cur;
        rho_prev = rho;
        p_prev = p;
        t_prev = t;
    }
    let rel_diag = (q_tc - q_lat).abs() / q_tc.abs().max(1.0);
    let rel_diag_nolat = (q_tc - q_nolat).abs() / q_tc.abs().max(1.0);
    assert!(
        rel_diag <= 5.0e-3,
        "diag: q_tc={q_tc:e} q_lat={q_lat:e} q_nolat={q_nolat:e} \
         rel={rel_diag:e} rel_nolat={rel_diag_nolat:e}"
    );
    eprintln!(
        "SKYE_LATENT phase=[{phase_min:.3},{phase_max:.3}] \
         max|latent_ddlnT|={max_abs_latent:.4e} \
         const_rho: q_local={q_local_tc:.6e} q_std_lat={q_std_lat:.6e} \
         q_std_nolat={q_std_no_lat:.6e} rel_lat={rel_with_lat:.3e} \
         rel_nolat={rel_no_lat:.3e} | \
         diag: q_local={q_tc:.6e} q_std_lat={q_lat:.6e} \
         q_std_nolat={q_nolat:.6e} rel_lat={rel_diag:.3e} \
         rel_nolat={rel_diag_nolat:.3e}"
    );
}
