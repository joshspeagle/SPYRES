// SPDX-License-Identifier: GPL-3.0-or-later
//! Round-trip, restart, and header-detection tests for
//! `spyres_next_rsp::mod_io` and `RspRunner::{save_mod, from_mod}`.

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use spyres_next_rsp::driver::RspRunner;
use spyres_next_rsp::micro::RspMicro;
use spyres_next_rsp::mod_io::{
    is_rsp_mod_file, read_rsp_mod, RSP_MOD_FILE_TYPE,
};
use spyres_next_rsp::params::RspParams;

fn unique_tmp_path(tag: &str) -> PathBuf {
    std::env::temp_dir()
        .join(format!("spyres_rsp_mod_{}_{tag}.mod", std::process::id()))
}

fn assert_rel(label: &str, got: f64, want: f64, tol: f64) {
    let denom = want.abs().max(1.0e-30);
    let rel = (got - want).abs() / denom;
    assert!(
        rel <= tol,
        "{label}: got={got:.17e}, want={want:.17e}, rel={rel:.3e} > {tol:.1e}"
    );
}

#[test]
fn rsp_mod_round_trip_preserves_scalars_and_zones() {
    let mut runner = RspRunner::cepheid_default().expect("runner");
    for _ in 0..5 {
        let _ = runner.step().expect("step");
    }
    let path = unique_tmp_path("roundtrip");
    runner
        .save_mod(&path, "o18_and_ne22.net")
        .expect("save_mod");
    assert!(is_rsp_mod_file(&path));

    let data = read_rsp_mod(&path).expect("read_rsp_mod");
    let _ = fs::remove_file(&path);

    let st = runner.state();
    assert_eq!(data.version_number, "r26.4.1");
    assert_eq!(data.net_name, "o18_and_ne22.net");
    assert_eq!(data.model_number, st.model_number);
    assert_eq!(data.n_shells, st.nz);
    assert_eq!(data.species, 10);
    assert_eq!(data.chem_names.len(), 10);
    assert_eq!(data.num_retries, st.total_retries);
    assert_eq!(data.prev_nz, st.nz);
    assert_rel(
        "m_msun",
        data.m_msun,
        st.mstar / spyres_const::M_SUN,
        1.0e-15,
    );
    assert_rel("xmstar", data.xmstar, st.xmstar, 1.0e-15);
    assert_rel("r_center", data.r_center, st.r_center, 1.0e-15);
    assert_rel("l_center", data.l_center, st.l_center, 1.0e-15);
    assert_rel("tau_factor", data.tau_factor, st.tau_factor, 1.0e-15);
    assert_rel("teff", data.teff, st.teff, 1.0e-15);
    assert_rel("total_energy", data.total_energy, st.etot, 1.0e-15);
    assert_rel("dt_next_sec", data.dt_next_sec, st.dt, 1.0e-15);

    for k in 0..st.nz {
        assert_rel(
            &format!("lnd[{k}]"),
            data.lnd[k],
            spyres_math::log(st.rho[k]),
            1.0e-15,
        );
        assert_rel(
            &format!("lnT[{k}]"),
            data.lnt[k],
            spyres_math::log(st.t[k]),
            1.0e-15,
        );
        assert_rel(
            &format!("lnR[{k}]"),
            data.lnr[k],
            spyres_math::log(st.r[k]),
            1.0e-15,
        );
        assert_rel(&format!("et[{k}]"), data.et_rsp[k], st.et[k], 1.0e-15);
        assert_rel(
            &format!("erad[{k}]"),
            data.erad_rsp[k],
            st.erad[k],
            1.0e-15,
        );
        assert_rel(&format!("fr[{k}]"), data.fr_rsp[k], st.fr[k], 1.0e-15);
        assert_rel(&format!("L[{k}]"), data.lum[k], st.lum[k], 1.0e-15);
        assert_rel(
            &format!("dq[{k}]"),
            data.dq[k],
            st.dm[k] / st.xmstar,
            1.0e-15,
        );
        assert_rel(&format!("v[{k}]"), data.v[k], st.v[k], 1.0e-15);
    }
}

#[test]
fn rsp_from_mod_restart_matches_continuous_evolution() {
    // `.mod` omits `L_start`, `min_dr_div_cs`, and `w` sign, so a restarted run
    // diverges slightly from continuous evolution over the first steps while
    // preserving the physical envelope state closely.
    let mut cont = RspRunner::cepheid_default().expect("continuous runner");
    for _ in 0..50 {
        let _ = cont.step().expect("step 0..50");
    }
    let path = unique_tmp_path("restart");
    cont.save_mod(&path, "o18_and_ne22.net")
        .expect("save at 50");
    let mod_data = read_rsp_mod(&path).expect("read at 50");
    let _ = fs::remove_file(&path);

    let micro = cont.shared_micro();
    let restart_params = RspParams {
        initial_dt_factor: 1.0,
        ..RspParams::cepheid_default()
    };
    let mut restarted = RspRunner::from_mod(
        restart_params,
        Arc::clone(&micro),
        &mod_data,
        None,
        None,
        None,
    )
    .expect("from_mod");

    for _ in 50..60 {
        let _ = cont.step().expect("cont 50..60");
        let _ = restarted.step().expect("restart 50..60");
    }
    let a = cont.state();
    let b = restarted.state();
    assert_eq!(a.model_number, b.model_number);
    assert_rel("etot", b.etot, a.etot, 1.0e-6);
    assert_rel("period", b.period, a.period, 5.0e-2);
    let v_scale = a.v[0].abs().max(1.0);
    for k in 0..a.nz {
        assert_rel(&format!("r[{k}]"), b.r[k], a.r[k], 1.0e-4);
        assert_rel(&format!("t[{k}]"), b.t[k], a.t[k], 1.0e-3);
        assert_rel(&format!("rho[{k}]"), b.rho[k], a.rho[k], 5.0e-3);
        assert_rel(&format!("L[{k}]"), b.lum[k], a.lum[k], 5.0e-3);
        let dv = (b.v[k] - a.v[k]).abs() / a.v[k].abs().max(v_scale);
        assert!(
            dv <= 5.0e-2,
            "v[{k}]: got={} want={} rel={dv:.3e}",
            b.v[k],
            a.v[k]
        );
    }
}

#[test]
fn is_rsp_mod_file_distinguishes_rsp_star_and_missing() {
    let rsp_path = unique_tmp_path("kind_rsp");
    let star_path = unique_tmp_path("kind_star");
    let missing_path = unique_tmp_path("kind_missing");
    let _ = fs::remove_file(&missing_path);

    fs::write(
        &rsp_path,
        format!("! comment\n  {RSP_MOD_FILE_TYPE} -- rsp\n"),
    )
    .expect("write rsp stub");
    fs::write(&star_path, "! comment\n  12 -- star\n")
        .expect("write star stub");

    assert!(is_rsp_mod_file(&rsp_path));
    assert!(!is_rsp_mod_file(&star_path));
    assert!(!is_rsp_mod_file(&missing_path));

    let _ = fs::remove_file(&rsp_path);
    let _ = fs::remove_file(&star_path);
}

#[test]
fn rsp_from_mod_adopts_file_composition_and_rejects_mismatch() {
    let mut cont = RspRunner::cepheid_default().expect("continuous runner");
    for _ in 0..5 {
        let _ = cont.step().expect("step 0..5");
    }
    let orig_path = unique_tmp_path("comp_orig");
    cont.save_mod(&orig_path, "o18_and_ne22.net")
        .expect("save orig");
    let orig_data = read_rsp_mod(&orig_path).expect("read orig");
    let _ = fs::remove_file(&orig_path);

    let orig_micro = cont.shared_micro();
    let params = RspParams::cepheid_default();
    let base_runner = RspRunner::from_mod(
        params.clone(),
        Arc::clone(&orig_micro),
        &orig_data,
        None,
        None,
        None,
    )
    .expect("base from_mod");

    let h1_idx = orig_data
        .chem_names
        .iter()
        .position(|n| n == "h1")
        .expect("h1 index");
    let he4_idx = orig_data
        .chem_names
        .iter()
        .position(|n| n == "he4")
        .expect("he4 index");
    let mut shifted = orig_data.clone();
    let delta = 0.02_f64;
    for row in &mut shifted.xa {
        row[h1_idx] += delta;
        row[he4_idx] -= delta;
    }

    // (a) `RspMicro::from_mod_data` adopts the modified mixture from the file.
    let mod_micro = Arc::new(
        RspMicro::from_mod_data(&shifted, &params)
            .expect("from_mod_data shifted"),
    );
    let orig_x = orig_micro.composition().x;
    assert_rel(
        "adopted x",
        mod_micro.composition().x,
        orig_x + delta,
        1.0e-12,
    );
    let adopted = RspRunner::from_mod(
        params.clone(),
        Arc::clone(&mod_micro),
        &shifted,
        None,
        None,
        None,
    )
    .expect("adopted from_mod");
    assert!(
        (adopted.state().etot - base_runner.state().etot).abs()
            / base_runner.state().etot.abs()
            > 1.0e-5,
        "expected distinct etot for shifted composition"
    );
    let saved_shifted_path = unique_tmp_path("comp_shifted_out");
    adopted
        .save_mod(&saved_shifted_path, "o18_and_ne22.net")
        .expect("save shifted");
    let reloaded =
        read_rsp_mod(&saved_shifted_path).expect("read saved shifted");
    let _ = fs::remove_file(&saved_shifted_path);
    assert_rel(
        "reloaded h1",
        reloaded.xa[0][h1_idx],
        shifted.xa[0][h1_idx],
        1.0e-14,
    );
    assert_rel(
        "reloaded he4",
        reloaded.xa[0][he4_idx],
        shifted.xa[0][he4_idx],
        1.0e-14,
    );

    // (b) Passing the unmodified `orig_micro` with shifted `mod_data` fails.
    let err = match RspRunner::from_mod(
        params, orig_micro, &shifted, None, None, None,
    ) {
        Ok(_) => panic!("expected mismatch error"),
        Err(e) => e.to_string(),
    };
    assert!(err.contains("h1"), "expected species name in err: {err}");
    assert!(
        err.contains("2.000e-2") || err.contains("mismatch"),
        "expected mismatch detail in err: {err}"
    );
}
