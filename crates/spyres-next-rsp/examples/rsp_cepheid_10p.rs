// SPDX-License-Identifier: GPL-3.0-or-later
//! Standalone 10-period `rsp_Cepheid` evolution benchmark (`#2407`, M2).
//! Zero `spyres-star` imports.
//!
//! Usage:
//! - default: `1x` cold + warm run, asserting all pinned `#2407` marks
//! - `--2x-nz`: `nz = 300, nz_outer = 80` mesh sensitivity run
//! - `RSP_PROFILE=1`: enables phase timings on the warm `1x` run

use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

use spyres_chem::NuclideCatalog;
use spyres_kap::{KapCoOption, KapLowTOption, KapOption};
use spyres_next_rsp::driver::RspRunner;
use spyres_next_rsp::micro::RspMicro;
use spyres_next_rsp::params::RspParams;

fn cepheid_params() -> RspParams {
    RspParams {
        mass: 4.165,
        teff: 6050.0,
        lum: 1438.8,
        x: 0.73,
        z: 0.007,
        zbase: 0.007,
        initial_zfracs: 6,
        kap_option: KapOption::A09,
        kap_co_option: KapCoOption::A09Co,
        kap_low_t_option: KapLowTOption::LowTFa05A09p,
        ..RspParams::mesa_defaults()
    }
}

fn cepheid_micro() -> Result<RspMicro, String> {
    let cat = NuclideCatalog::builtin_ref();
    let isos = [
        "h1", "he3", "he4", "c12", "n14", "o16", "o18", "ne20", "ne22", "mg24",
    ];
    let mut ids = Vec::with_capacity(isos.len());
    for name in isos {
        ids.push(
            cat.get_nuclide_index(name)
                .ok_or_else(|| format!("isotope {name} missing"))?,
        );
    }
    RspMicro::new(ids, &cepheid_params())
        .map_err(|e| format!("micro init: {e}"))
}

fn run_1x() -> Result<(), String> {
    let t_cold = Instant::now();
    let cold_micro = cepheid_micro()?;
    let mut cold_runner = RspRunner::new(cepheid_params(), cold_micro)
        .map_err(|e| format!("cold init: {e}"))?;
    let cold_init_ms = t_cold.elapsed().as_secs_f64() * 1.0e3;
    let t_cold_ev = Instant::now();
    let cold_rep = cold_runner
        .run_to_period(10, 16_000)
        .map_err(|e| format!("cold 10p: {e}"))?;
    let cold_evolve_ms = t_cold_ev.elapsed().as_secs_f64() * 1.0e3;
    let cold_ms = t_cold.elapsed().as_secs_f64() * 1.0e3;

    let micro = cold_runner.shared_micro();
    let params = cepheid_params();
    let t_warm = Instant::now();
    let mut warm_runner =
        RspRunner::with_shared_micro(params, Arc::clone(&micro))
            .map_err(|e| format!("warm init: {e}"))?;
    let warm_init_ms = t_warm.elapsed().as_secs_f64() * 1.0e3;
    let profile = std::env::var_os("RSP_PROFILE").is_some();
    if profile {
        warm_runner.enable_timings();
    }
    let t_warm_ev = Instant::now();
    let rep = warm_runner
        .run_to_period(10, 16_000)
        .map_err(|e| format!("warm 10p: {e}"))?;
    let warm_evolve_ms = t_warm_ev.elapsed().as_secs_f64() * 1.0e3;
    let warm_ms = t_warm.elapsed().as_secs_f64() * 1.0e3;
    let period_days = rep.period_sec / 86_400.0;
    println!(
        "RSP_NEXT_10P cold_ms={cold_ms:.2} cold_init_ms={cold_init_ms:.2} \
         cold_evolve_ms={cold_evolve_ms:.2} warm_ms={warm_ms:.2} \
         init_ms={warm_init_ms:.2} evolve_ms={warm_evolve_ms:.2} steps={} \
         iters={} retries={} periods={} P_d={period_days:.6} growth={:.6e} \
         dR={:.6e} dMag={:.6e} rel_run_E_err={:.3e}",
        rep.steps,
        rep.total_iters,
        rep.total_retries,
        rep.num_periods,
        rep.growth,
        rep.delta_r,
        rep.delta_mag,
        rep.rel_run_e_err
    );
    if let Some(tm) = warm_runner.timings().filter(|_| profile) {
        let denom = warm_evolve_ms.max(1.0e-9);
        #[allow(clippy::cast_precision_loss)]
        let ms = |ns: u64| ns as f64 * 1.0e-6;
        let pct = |ns: u64| 100.0 * ms(ns) / denom;
        println!(
            "RSP_NEXT_10P_PROFILE vol_ms={:.2} ({:.1}%) micro_ms={:.2} \
             ({:.1}%) turb_ms={:.2} ({:.1}%) eqns_ms={:.2} ({:.1}%) \
             pack_ab_ms={:.2} ({:.1}%) dgbtrf_ms={:.2} ({:.1}%) \
             dgbtrs_ms={:.2} ({:.1}%) corr_ms={:.2} ({:.1}%) \
             post_step_ms={:.2} ({:.1}%)",
            ms(tm.eval_vars_vol_ns),
            pct(tm.eval_vars_vol_ns),
            ms(tm.eval_vars_micro_ns),
            pct(tm.eval_vars_micro_ns),
            ms(tm.eval_vars_turb_ns),
            pct(tm.eval_vars_turb_ns),
            ms(tm.eval_eqns_ns),
            pct(tm.eval_eqns_ns),
            ms(tm.pack_ab_ns),
            pct(tm.pack_ab_ns),
            ms(tm.dgbtrf_ns),
            pct(tm.dgbtrf_ns),
            ms(tm.dgbtrs_ns),
            pct(tm.dgbtrs_ns),
            ms(tm.apply_corr_ns),
            pct(tm.apply_corr_ns),
            ms(tm.post_step_ns),
            pct(tm.post_step_ns),
        );
    }
    check_1x_marks(cold_rep.steps, &rep, period_days)
}

fn check_1x_marks(
    cold_steps: usize,
    rep: &spyres_next_rsp::state::RunReport,
    period_days: f64,
) -> Result<(), String> {
    if cold_steps != rep.steps {
        return Err(format!(
            "cold/warm step mismatch: cold={cold_steps} warm={}",
            rep.steps
        ));
    }
    if rep.num_periods != 10 {
        return Err(format!(
            "did not reach period 10 (got {})",
            rep.num_periods
        ));
    }
    if (period_days - 3.923_960).abs() > 0.005 {
        return Err(format!("period_days={period_days:.6}"));
    }
    if (rep.growth - 8.814_67e-3).abs() > 1.0e-4 {
        return Err(format!("growth={:.6e}", rep.growth));
    }
    if (rep.delta_r - 1.738_78e-2).abs() > 5.0e-5 {
        return Err(format!("delta_r={:.6e}", rep.delta_r));
    }
    if (rep.delta_mag - 2.703_81e-3).abs() > 2.5e-5 {
        return Err(format!("delta_mag={:.6e}", rep.delta_mag));
    }
    if rep.rel_run_e_err.abs() > 1.0e-5 {
        return Err(format!("rel_run_e_err={:.3e}", rep.rel_run_e_err));
    }
    Ok(())
}

fn run_2x_nz() -> Result<(), String> {
    let params = RspParams {
        nz: 300,
        nz_outer: 80,
        ..cepheid_params()
    };
    let micro = Arc::new(cepheid_micro()?);
    let t0 = Instant::now();
    let mut runner = RspRunner::with_shared_micro(params, Arc::clone(&micro))
        .map_err(|e| format!("2x nz init: {e}"))?;
    let init_ms = t0.elapsed().as_secs_f64() * 1.0e3;
    let t_ev = Instant::now();
    let rep = runner
        .run_to_period(10, 20_000)
        .map_err(|e| format!("2x nz 10p: {e}"))?;
    let evolve_ms = t_ev.elapsed().as_secs_f64() * 1.0e3;
    let total_ms = t0.elapsed().as_secs_f64() * 1.0e3;
    let lina_mode0_p_d = runner.lina().periods_sec[0] / 86_400.0;
    let lina_mode0_growth = runner.lina().growth_rates[0];
    let period_days = rep.period_sec / 86_400.0;
    println!(
        "RSP_NEXT_2X_NZ_10P init_ms={init_ms:.2} evolve_ms={evolve_ms:.2} \
         total_ms={total_ms:.2} steps={} iters={} retries={} periods={} \
         LINA_P0_d={lina_mode0_p_d:.6} LINA_eta0={lina_mode0_growth:.6e} \
         P_d={period_days:.6} dP_d={:+.6} growth={:.6e} dgrowth={:+.6e} \
         dR={:.6e} ddR={:+.6e} dMag={:.6e} ddMag={:+.6e} rel_run_E_err={:.3e}",
        rep.steps,
        rep.total_iters,
        rep.total_retries,
        rep.num_periods,
        period_days - 3.923_960,
        rep.growth,
        rep.growth - 8.814_67e-3,
        rep.delta_r,
        rep.delta_r - 1.738_78e-2,
        rep.delta_mag,
        rep.delta_mag - 2.703_81e-3,
        rep.rel_run_e_err
    );
    if rep.num_periods != 10 {
        return Err(format!(
            "2x nz did not reach period 10 (got {})",
            rep.num_periods
        ));
    }
    if rep.rel_run_e_err.abs() > 1.0e-5 {
        return Err(format!("2x nz rel_run_e_err={:.3e}", rep.rel_run_e_err));
    }
    Ok(())
}

fn main() -> ExitCode {
    let two_x = std::env::args().skip(1).any(|arg| arg == "--2x-nz");
    let res = if two_x { run_2x_nz() } else { run_1x() };
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("rsp_cepheid_10p failed: {msg}");
            ExitCode::FAILURE
        }
    }
}
