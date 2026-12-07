// SPDX-License-Identifier: GPL-3.0-or-later
//! Tests for `atm_utils` (`init`, `create_E2_interpolant`), `table_atm` ASCII
//! loaders (`table_atm_init`, `load_table_summary`, `load_atm_table`), and
//! online `build_solout` / `dopri5_atm` behavior in `spyres-atm`.

use spyres_atm::types::{
    AtmEosCallbackResult, AtmError, AtmKapCallbackResult,
    ATM_TABLE_DB_WD_TAU_25, ATM_TABLE_PHOTOSPHERE, ATM_TABLE_TAU_1,
    ATM_TABLE_TAU_10, ATM_TABLE_TAU_100, ATM_TABLE_TAU_1M1,
    ATM_TABLE_WD_TAU_25, ATM_TAU, ATM_T_TAU_EDDINGTON,
};
use spyres_atm::{
    atm_teff, atm_utils_init, build_t_tau_uniform,
    build_t_tau_uniform_with_kap, build_t_tau_varying, create_e2_interpolant,
    eval_e2, eval_e2_with_spline, eval_t_tau_varying, get_table_values,
    get_table_values_from, load_atm_table, load_table_summary, table_atm_init,
    AtmTables,
};
use spyres_eos::NUM_EOS_BASIC_RESULTS;
use std::fmt::Write as _;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

const L_SUN: f64 = 3.828e33;
const R_SUN: f64 = 6.957e10;
const M_SUN: f64 = 1.98847e33;
const CGRAV: f64 = 6.67430e-8;

fn analytic_eos_at(ln_p: f64, ln_t: f64) -> AtmEosCallbackResult {
    let mut res = [0.0_f64; NUM_EOS_BASIC_RESULTS];
    res[spyres_eos::I_LN_PGAS] = ln_p - 0.01;
    res[spyres_eos::I_GAMMA1] = 5.0 / 3.0;
    res[spyres_eos::I_GRAD_AD] = 0.4;
    res[spyres_eos::I_CHI_T] = 1.0;
    res[spyres_eos::I_CHI_RHO] = 1.0;
    res[spyres_eos::I_CP] = 1.0e8;
    res[spyres_eos::I_CV] = 6.0e7;
    res[spyres_eos::I_LN_FREE_E] = -2.0;
    AtmEosCallbackResult {
        ln_rho: ln_p - ln_t - 18.0,
        res,
        dres_dln_rho: [0.0; NUM_EOS_BASIC_RESULTS],
        dres_dln_t: [0.0; NUM_EOS_BASIC_RESULTS],
    }
}

fn analytic_kap() -> AtmKapCallbackResult {
    AtmKapCallbackResult {
        kap: 0.35,
        dlnkap_dln_rho: 0.1,
        dlnkap_dln_t: -0.2,
    }
}

#[test]
fn test_create_e2_interpolant_and_atm_utils_init_match_builtin() {
    let builtin = AtmTables::builtin();
    let (e2_x, e2_f) = create_e2_interpolant().expect("create_e2_interpolant");
    assert_eq!(e2_x.len(), builtin.e2_x.len());
    for (i, (&got, &want)) in e2_x.iter().zip(&builtin.e2_x).enumerate() {
        assert_eq!(got.to_bits(), want.to_bits(), "e2_x[{i}] bit mismatch");
    }
    for (i, (got, want)) in e2_f.iter().zip(&builtin.e2_f).enumerate() {
        for c in 0..4 {
            assert_eq!(
                got[c].to_bits(),
                want[c].to_bits(),
                "e2_f[{i}][{c}] bit mismatch"
            );
        }
    }

    for &x in &[-0.5, 0.0, 0.25, 1.5, 10.0, 30.0, 35.0, f64::NAN] {
        let (a, da) = eval_e2(x).expect("eval_e2");
        let (b, db) =
            eval_e2_with_spline(&e2_x, &e2_f, x).expect("eval_e2_with_spline");
        assert_eq!(a.to_bits(), b.to_bits(), "E2 mismatch at x={x}");
        assert_eq!(da.to_bits(), db.to_bits(), "dE2_dx mismatch at x={x}");
    }

    let tables = atm_utils_init(None, false).expect("atm_utils_init(None)");
    assert_eq!(tables.sets.len(), builtin.sets.len());
}

#[test]
fn test_table_atm_from_mesa_dir_matches_builtin_bit_for_bit() {
    let Some(mesa_dir) = std::env::var_os("MESA_DIR") else {
        return;
    };
    let atm_data_dir = PathBuf::from(mesa_dir).join("data").join("atm_data");
    if !atm_data_dir.join("table_summary.txt").is_file() {
        return;
    }

    let loaded = AtmTables::from_data_dir(&atm_data_dir, true)
        .expect("AtmTables::from_data_dir");
    let builtin = AtmTables::builtin();
    assert_eq!(loaded.sets.len(), builtin.sets.len());

    for (got, want) in loaded.sets.iter().zip(&builtin.sets) {
        assert_eq!(got.id, want.id);
        assert_eq!(got.nz, want.nz);
        assert_eq!(got.nt, want.nt);
        assert_eq!(got.ng, want.ng);
        assert_eq!(got.has_temp, want.has_temp);
        assert_eq!(got.iling, want.iling);
        assert_eq!(got.ilint, want.ilint);
        assert_eq!(got.pgas_splines.len(), want.pgas_splines.len());
        assert_eq!(got.temp_splines.len(), want.temp_splines.len());
        for (iz, (pg, pw)) in
            got.pgas_splines.iter().zip(&want.pgas_splines).enumerate()
        {
            assert_eq!(pg.len(), pw.len(), "id={} iz={iz} len", got.id);
            for (k, (a, b)) in pg.iter().zip(pw).enumerate() {
                for c in 0..4 {
                    assert_eq!(
                        a[c].to_bits(),
                        b[c].to_bits(),
                        "Pgas spline mismatch id={} iz={iz} k={k} c={c}",
                        got.id
                    );
                }
            }
        }
        for (iz, (tg, tw)) in
            got.temp_splines.iter().zip(&want.temp_splines).enumerate()
        {
            for (k, (a, b)) in tg.iter().zip(tw).enumerate() {
                for c in 0..4 {
                    assert_eq!(
                        a[c].to_bits(),
                        b[c].to_bits(),
                        "T spline mismatch id={} iz={iz} k={k} c={c}",
                        got.id
                    );
                }
            }
        }

        let r_got = get_table_values_from(got, 0.02, 4.0, 5777.0)
            .expect("get_table_values_from");
        let r_want = get_table_values(got.id, 0.02, 4.0, 5777.0)
            .expect("get_table_values");
        assert_eq!(r_got.0.to_bits(), r_want.0.to_bits());
        assert_eq!(r_got.3.to_bits(), r_want.3.to_bits());
    }
}

fn write_synthetic_atm_dir(dir: &std::path::Path) {
    let summary_specs = [
        (
            ATM_TABLE_PHOTOSPHERE,
            "table_summary.txt",
            "syn_p.tbl",
            false,
        ),
        (
            ATM_TABLE_TAU_100,
            "table100_summary.txt",
            "syn_100.tbl",
            true,
        ),
        (ATM_TABLE_TAU_10, "table10_summary.txt", "syn_10.tbl", true),
        (ATM_TABLE_TAU_1, "table1_summary.txt", "syn_1.tbl", true),
        (
            ATM_TABLE_TAU_1M1,
            "table1m1_summary.txt",
            "syn_1m1.tbl",
            true,
        ),
        (
            ATM_TABLE_WD_TAU_25,
            "table_wd_25_summary.txt",
            "syn_wd.tbl",
            true,
        ),
        (
            ATM_TABLE_DB_WD_TAU_25,
            "table_db_wd_25_summary.txt",
            "syn_db.tbl",
            true,
        ),
    ];

    for (_id, sum_name, tbl_name, has_temp) in summary_specs {
        let sum_txt = format!(
            " synthetic atm summary\n 1 4 4\n header\n{tbl_name}\n#Table Version   5\n#[Z/Z_SOLAR]= 0.00 [A/Fe]= 0.0 GN93     | VALID RANGE:    4   4   4   4\nTeff_array(1:nT)\n   3000   4000   5000   6000\nlogg_array(1:ng)\n   1.00   2.00   3.00   4.00\n"
        );
        std::fs::write(dir.join(sum_name), sum_txt).expect("write summary");

        let mut tbl_txt = String::from(
            "#Table Version   5\n#[Z/Z_SOLAR]= 0.00 [A/Fe]= 0.0 GN93     | VALID RANGE:    4   4   4   4\n#Teff(K)| Pgas@  log g = 1.00   log g = 2.00   log g = 3.00   log g = 4.00 \n",
        );
        for (it, teff) in [3000.0, 4000.0, 5000.0, 6000.0].iter().enumerate() {
            let p0 = 1.0e4 + f64::from(u32::try_from(it).unwrap()) * 500.0;
            let _ = writeln!(
                tbl_txt,
                "  {teff:13.7E}  {p0:13.7E}  {:13.7E}  {:13.7E}  {:13.7E}",
                p0 * 2.0,
                p0 * 4.0,
                p0 * 8.0
            );
        }
        if has_temp {
            tbl_txt.push_str(
                "#Teff(K)|    T@  log g = 1.00   log g = 2.00   log g = 3.00   log g = 4.00 \n",
            );
            for teff in [3000.0, 4000.0, 5000.0, 6000.0] {
                let _ = writeln!(
                    tbl_txt,
                    "  {teff:13.7E}  {:13.7E}  {:13.7E}  {:13.7E}  {:13.7E}",
                    teff * 1.1,
                    teff * 1.12,
                    teff * 1.14,
                    teff * 1.16
                );
            }
        }
        std::fs::write(dir.join(tbl_name), tbl_txt).expect("write tbl");
    }
}

#[test]
fn test_synthetic_table_atm_loader_and_error_checks() {
    let dir = std::env::temp_dir()
        .join(format!("spyres_atm_synth_{}", std::process::id()));
    if dir.exists() {
        std::fs::remove_dir_all(&dir).expect("clean stale dir");
    }
    std::fs::create_dir_all(&dir).expect("mkdir");
    write_synthetic_atm_dir(&dir);

    let mut entries =
        table_atm_init(&dir, false).expect("table_atm_init synthetic");
    assert_eq!(entries.len(), 7);
    let (ref mut summary, ref mut info) = entries[1];
    assert!(!summary.have_atm_table[0]);
    load_atm_table(&dir, summary, 0, info).expect("load_atm_table synthetic");
    assert!(summary.have_atm_table[0]);

    let (pgas, _, _, t, _, _) =
        get_table_values_from(info, 0.0179, 2.5, 4500.0)
            .expect("eval synthetic table");
    assert!(pgas > 0.0 && t > 4500.0);

    let full =
        atm_utils_init(Some(&dir), false).expect("atm_utils_init synthetic");
    assert_eq!(full.sets.len(), 7);

    std::fs::write(dir.join("syn_p.tbl"), "#Table Version   4\n")
        .expect("corrupt version");
    let mut bad_sum =
        load_table_summary(&dir, ATM_TABLE_PHOTOSPHERE, "table_summary.txt")
            .expect("summary ok");
    let mut bad_info = full.sets[0].clone();
    assert!(matches!(
        load_atm_table(&dir, &mut bad_sum, 0, &mut bad_info),
        Err(AtmError::CallbackError { .. })
    ));

    std::fs::remove_dir_all(&dir).expect("cleanup synthetic dir");
}

#[test]
fn test_build_t_tau_tau_outer_gt_tau_surf_skips_id_check() {
    let teff = atm_teff(L_SUN, R_SUN);
    let empty_u = build_t_tau_uniform(
        0.5,
        L_SUN,
        R_SUN,
        teff,
        M_SUN,
        CGRAV,
        0.35,
        1.0,
        1.0,
        999,
        |p, t| Ok(analytic_eos_at(p, t)),
        1.0e-4,
        0.1,
    )
    .expect("empty uniform should return Ok even for invalid id");
    assert_eq!(empty_u.points.len(), 0);

    let empty_v = build_t_tau_varying(
        0.5,
        L_SUN,
        R_SUN,
        teff,
        M_SUN,
        CGRAV,
        10.0,
        1.0,
        999,
        |p, t| Ok(analytic_eos_at(p, t)),
        |_, _, _| Ok(analytic_kap()),
        1.0e-4,
        0.1,
    )
    .expect("empty varying should return Ok even for invalid id");
    assert_eq!(empty_v.points.len(), 0);
}

#[test]
fn test_build_solout_early_termination_returns_partial_profile() {
    let teff = atm_teff(L_SUN, R_SUN);
    let mut prev_pt_u: Option<(f64, f64)> = None;
    let mut streak_u = 0usize;
    let partial_u = build_t_tau_uniform_with_kap(
        2.0 / 3.0,
        L_SUN,
        R_SUN,
        teff,
        M_SUN,
        CGRAV,
        0.35,
        1.0,
        1.0e-4,
        ATM_T_TAU_EDDINGTON,
        |ln_p, ln_t| {
            if prev_pt_u == Some((ln_p, ln_t)) {
                streak_u += 1;
            } else {
                prev_pt_u = Some((ln_p, ln_t));
                streak_u = 1;
            }
            if streak_u == 3 && ln_t < spyres_math::log(teff * 0.85) {
                Err(AtmError::CallbackError {
                    context: "synthetic_cut",
                    detail: "solout cutoff".to_string(),
                })
            } else {
                Ok(analytic_eos_at(ln_p, ln_t))
            }
        },
        |_, _, _| Ok(analytic_kap()),
        1.0e-4,
        0.1,
    )
    .expect("build_solout irtrn=-1 should return partial Ok profile");
    assert_ne!(partial_u.points.len(), 0);
    assert!(partial_u.points[0][ATM_TAU] > 1.0e-4);
    for w in partial_u.points.windows(2) {
        assert!(w[0][ATM_TAU] < w[1][ATM_TAU], "must be outward-in");
    }

    let mut prev_pt_v: Option<(f64, f64)> = None;
    let mut streak_v = 0usize;
    let partial_v = build_t_tau_varying(
        2.0 / 3.0,
        L_SUN,
        R_SUN,
        teff,
        M_SUN,
        CGRAV,
        11.0,
        1.0e-4,
        ATM_T_TAU_EDDINGTON,
        |ln_p, ln_t| {
            if prev_pt_v == Some((ln_p, ln_t)) {
                streak_v += 1;
            } else {
                prev_pt_v = Some((ln_p, ln_t));
                streak_v = 1;
            }
            if streak_v == 2 && ln_t < spyres_math::log(teff * 0.85) {
                Err(AtmError::CallbackError {
                    context: "synthetic_cut",
                    detail: "solout cutoff".to_string(),
                })
            } else {
                Ok(analytic_eos_at(ln_p, ln_t))
            }
        },
        |_, _, _| Ok(analytic_kap()),
        1.0e-4,
        0.1,
    )
    .expect("build_t_tau_varying irtrn=-1 should return partial Ok");
    assert_ne!(partial_v.points.len(), 0);
    for w in partial_v.points.windows(2) {
        assert!(w[0][ATM_TAU] < w[1][ATM_TAU], "must be outward-in");
    }
}

#[test]
fn test_dopri5_atm_stage_error_recovery() {
    let teff = atm_teff(L_SUN, R_SUN);
    let stage_calls = AtomicUsize::new(0);
    let recovered = eval_t_tau_varying(
        2.0 / 3.0,
        L_SUN,
        R_SUN,
        M_SUN,
        CGRAV,
        ATM_T_TAU_EDDINGTON,
        |ln_p, ln_t| {
            let n = stage_calls.fetch_add(1, Ordering::Relaxed);
            if n == 2 {
                Err(AtmError::CallbackError {
                    context: "transient_stage_err",
                    detail: "shrink h by 5x".to_string(),
                })
            } else {
                Ok(analytic_eos_at(ln_p, ln_t))
            }
        },
        |_, _, _| Ok(analytic_kap()),
        1.0e-4,
        1000,
        true,
        teff,
    )
    .expect("transient stage failure should shrink step and recover");
    assert!(recovered.ln_p.is_finite() && recovered.ln_t.is_finite());
}
