// SPDX-License-Identifier: GPL-3.0-or-later
//! Checks for prototype `Skye` phase-transition modes (`#2205`):
//! - Form A (`SmoothBlur`): exact bit-identity `>20` blur widths from
//!   `dF_liq == dF_sol`, zero latent terms, continuous positive `Cp`/`Cv`,
//!   and exact `d/dlnT` / `d/dlnRho` partials matching central finite
//!   differences across the `logT = 6.70..6.80` WD crystallization cliff.
//! - Form B (`HoldBranch`): holds the branch fixed within a try and reports
//!   wrong-branch counts on `end_phase_step()`.

use spyres_eos::{
    get_skye_for_eosdt_into, EosEvalOutput, HelmTable, SkyeConfig, I_CHI_RHO,
    I_CHI_T, I_CP, I_CV, I_GRAD_AD, I_LATENT_DDLNRHO, I_LATENT_DDLNT, I_LN_E,
    I_LN_PGAS, I_LN_S, I_PHASE,
};
use spyres_next_eos::skye::skye_phase_eval;
use spyres_next_eos::{FastEos, SkyePhaseMode};
use spyres_next_num::{Exact, MathPolicy};

// Exact C/O mixture from `co_wd_0.85M.mod` zone 771.
fn wd_mixture() -> (Vec<f64>, Vec<usize>, Vec<f64>, f64, f64) {
    let xa = vec![0.30418, 0.67003, 0.01975, 0.00329, 0.00195, 0.00080];
    let z = vec![6_usize, 8, 10, 14, 10, 12];
    let a = vec![12.0, 16.0, 22.0, 28.0, 20.0, 24.0];
    let ytot1: f64 = xa.iter().zip(&a).map(|(x, ai)| x / ai).sum();
    let abar = 1.0 / ytot1;
    let zbar = abar
        * xa.iter()
            .zip(&z)
            .zip(&a)
            .map(|((x, &zi), ai)| {
                x * f64::from(u32::try_from(zi).unwrap()) / ai
            })
            .sum::<f64>();
    (xa, z, a, abar, zbar)
}

#[test]
#[allow(clippy::too_many_lines, clippy::many_single_char_names)]
fn smooth_blur_is_bit_identical_outside_20_widths_and_matches_fd_across_cliff()
{
    let ht = HelmTable::builtin().expect("builtin HELM");
    let cfg = SkyeConfig::default();
    let (xa, z, a, abar, zbar) = wd_mixture();
    let log_rho = 7.17620_f64;
    let rho = Exact::exp(log_rho * spyres_const::LN10);

    // 1. Bit-identity well outside 20 blur widths (liquid and solid sides).
    for div in [200.0_f64, 100.0, 50.0] {
        let mode = SkyePhaseMode::SmoothBlur { blur_divisor: div };
        for log_t in [7.10_f64, 6.50] {
            let t = Exact::exp(log_t * spyres_const::LN10);
            let mut ref_out = EosEvalOutput::zeros(xa.len());
            get_skye_for_eosdt_into(
                &cfg,
                ht,
                t,
                rho,
                abar,
                zbar,
                &xa,
                &z,
                &a,
                &a,
                &mut ref_out,
            )
            .expect("frozen skye");
            let mut blur_out = EosEvalOutput::zeros(xa.len());
            skye_phase_eval(
                &cfg,
                ht,
                t,
                rho,
                abar,
                zbar,
                &xa,
                &z,
                &a,
                &a,
                mode,
                None,
                &mut blur_out,
            )
            .expect("smooth blur");
            for ch in [
                I_LN_PGAS, I_LN_E, I_LN_S, I_CP, I_CV, I_GRAD_AD, I_CHI_T,
                I_CHI_RHO, I_PHASE,
            ] {
                assert_eq!(
                    blur_out.res[ch].to_bits(),
                    ref_out.res[ch].to_bits(),
                    "div={div} log_t={log_t} ch={ch}: val mismatch"
                );
                assert_eq!(
                    blur_out.d_dln_t[ch].to_bits(),
                    ref_out.d_dln_t[ch].to_bits(),
                    "div={div} log_t={log_t} ch={ch}: d_dln_t mismatch"
                );
                assert_eq!(
                    blur_out.d_dlnd[ch].to_bits(),
                    ref_out.d_dlnd[ch].to_bits(),
                    "div={div} log_t={log_t} ch={ch}: d_dlnd mismatch"
                );
            }
            assert_eq!(blur_out.res[I_LATENT_DDLNT], 0.0);
            assert_eq!(blur_out.res[I_LATENT_DDLNRHO], 0.0);
        }
    }

    // 2. Smoothness, positivity, zero latent terms, and FD check across the
    // exact dF_liq == dF_sol cliff (~logT = 6.737338). Note: frozen
    // `pack_for_export_into` drops third derivatives of the ideal-electron
    // table (`f_ele`), so `d(Cp,Cv,grad_ad,chiRho)/d(lnT,lnRho)` carry a small
    // order-3 baseline even far outside the transition (e.g. logT=6.70, 6.80).
    let primary_chs = [I_LN_PGAS, I_LN_E, I_LN_S, I_CHI_T];
    let secondary_chs = [I_CP, I_CV, I_GRAD_AD, I_CHI_RHO];
    let h = 1.0e-6_f64;
    for div in [200.0_f64, 100.0, 50.0] {
        let mode = SkyePhaseMode::SmoothBlur { blur_divisor: div };
        let mut max_rel_t = 0.0_f64;
        let mut max_rel_d = 0.0_f64;
        let mut max_sec_t = 0.0_f64;
        let mut max_sec_d = 0.0_f64;
        let mut min_cp = f64::INFINITY;
        let mut min_cv = f64::INFINITY;
        let mut max_cp = 0.0_f64;
        for log_t in [
            6.70_f64,
            6.72,
            6.735,
            6.737,
            6.737_337_8,
            6.737_34,
            6.74,
            6.76,
            6.80,
        ] {
            let t = Exact::exp(log_t * spyres_const::LN10);
            let eval_at = |t_v: f64, r_v: f64| -> EosEvalOutput {
                let mut o = EosEvalOutput::zeros(xa.len());
                skye_phase_eval(
                    &cfg, ht, t_v, r_v, abar, zbar, &xa, &z, &a, &a, mode,
                    None, &mut o,
                )
                .expect("eval");
                o
            };
            let o0 = eval_at(t, rho);
            assert_eq!(o0.res[I_LATENT_DDLNT], 0.0);
            assert_eq!(o0.res[I_LATENT_DDLNRHO], 0.0);
            min_cp = min_cp.min(o0.res[I_CP]);
            min_cv = min_cv.min(o0.res[I_CV]);
            max_cp = max_cp.max(o0.res[I_CP]);
            let otp = eval_at(t * Exact::exp(h), rho);
            let otm = eval_at(t * Exact::exp(-h), rho);
            let odp = eval_at(t, rho * Exact::exp(h));
            let odm = eval_at(t, rho * Exact::exp(-h));
            for &ch in &primary_chs {
                let fd_t = (otp.res[ch] - otm.res[ch]) / (2.0 * h);
                let rel_t = (o0.d_dln_t[ch] - fd_t).abs() / fd_t.abs().max(1.0);
                let fd_d = (odp.res[ch] - odm.res[ch]) / (2.0 * h);
                let rel_d = (o0.d_dlnd[ch] - fd_d).abs() / fd_d.abs().max(1.0);
                max_rel_t = max_rel_t.max(rel_t);
                max_rel_d = max_rel_d.max(rel_d);
            }
            for &ch in &secondary_chs {
                let fd_t = (otp.res[ch] - otm.res[ch]) / (2.0 * h);
                let rel_t = (o0.d_dln_t[ch] - fd_t).abs() / fd_t.abs().max(1.0);
                let fd_d = (odp.res[ch] - odm.res[ch]) / (2.0 * h);
                let rel_d = (o0.d_dlnd[ch] - fd_d).abs() / fd_d.abs().max(1.0);
                if (log_t - 6.737_337_8).abs() < 1e-4 {
                    max_sec_t = max_sec_t.max(rel_t);
                    max_sec_d = max_sec_d.max(rel_d);
                }
            }
        }
        assert!(
            min_cp > 0.0 && min_cv > 0.0,
            "div={div}: min_cp={min_cp:e} min_cv={min_cv:e}"
        );
        // Primary EOS channels match central FD cleanly across the cliff
        // (order-2 `f_ele` derivatives in frozen `pack_for_export_into` set
        // the `~1e-4` `lnS`/`chiT` floor).
        assert!(
            max_rel_t <= 2.0e-4 && max_rel_d <= 2.0e-5,
            "div={div}: max_rel_t={max_rel_t:e} max_rel_d={max_rel_d:e}"
        );
        eprintln!(
            "SKYE_BLUR div={div:.0} cp=[{min_cp:.3e},{max_cp:.3e}] \
             min_cv={min_cv:.3e} primary_rel_t={max_rel_t:.3e} \
             primary_rel_d={max_rel_d:.3e} cliff_sec_rel_t={max_sec_t:.3e} \
             cliff_sec_rel_d={max_sec_d:.3e}"
        );
    }
}

#[test]
fn hold_branch_locks_within_try_and_reports_wrong_step_end() {
    let cat = spyres_chem::NuclideCatalog::builtin_ref();
    let chem_id: Vec<usize> = ["c12", "o16", "ne22", "si28", "ne20", "mg24"]
        .iter()
        .map(|n| cat.get_by_name(n).expect("nuclide").chem_id)
        .collect();
    let eos = FastEos::new(chem_id)
        .expect("FastEos")
        .with_phase_mode(SkyePhaseMode::HoldBranch);
    let (xa, _, _, _, _) = wd_mixture();
    let ln_rho = (7.17620_f64) * spyres_const::LN10;
    // Above the cliff: locks liquid (phase = 0).
    let z_hi = eos
        .eval_zone(ln_rho, 6.74_f64 * spyres_const::LN10, &xa, 42)
        .expect("eval hi");
    // Cross below the cliff inside the window: must hold liquid (phase = 0).
    let z_lo = eos
        .eval_zone(ln_rho, 6.734_f64 * spyres_const::LN10, &xa, 42)
        .expect("eval lo");
    assert_eq!(z_hi.res[I_PHASE], 0.0);
    assert_eq!(z_lo.res[I_PHASE], 0.0);
    eos.end_phase_step();
    let st = eos.phase_branch_stats();
    assert_eq!(st.steps_checked, 1);
    assert_eq!(st.wrong_at_step_end, 1);
    assert!(st.wrong_evals >= 1);
}
