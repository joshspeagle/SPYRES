// SPDX-License-Identifier: GPL-3.0-or-later
//! Fast non-ignored nonlinear `RSP` evolution smoke test (`#2407`, M2).
//! Zero `spyres-star` imports. The full 10-period `1x` and `2x nz` benchmarks
//! live in `examples/rsp_cepheid_10p.rs`.

use spyres_next_rsp::driver::RspRunner;

#[test]
fn rsp_cepheid_20_steps_conserves_energy_and_evolves_cleanly() {
    let mut runner = RspRunner::cepheid_default().expect("runner init");
    let mut last_rep = None;
    for _ in 0..20 {
        let rep = runner.step().expect("hyd step");
        assert_eq!(
            rep.retries, 0,
            "unexpected retry at step {}",
            rep.model_number
        );
        assert!(
            rep.dt.is_finite() && rep.dt > 0.0,
            "invalid dt={} at step {}",
            rep.dt,
            rep.model_number
        );
        assert!(
            rep.teff.is_finite() && rep.teff > 5000.0 && rep.teff < 7500.0,
            "unexpected teff={} at step {}",
            rep.teff,
            rep.model_number
        );
        assert!(
            rep.rel_run_e_err.is_finite() && rep.rel_run_e_err.abs() <= 1.0e-8,
            "rel_run_e_err={:.3e} at step {}",
            rep.rel_run_e_err,
            rep.model_number
        );
        last_rep = Some(rep);
    }
    let last = last_rep.expect("ran 20 steps");
    assert_eq!(last.model_number, 20);
    assert!(
        runner.state().v[0].is_finite(),
        "non-finite surface velocity v[0]={}",
        runner.state().v[0]
    );
}
