// SPDX-License-Identifier: GPL-3.0-or-later
//! Oracle test for `custom_rates` local `rate_tables_dir` (`tables_hashimoto`,
//! `rate_list.txt` + `weak_rate_list.txt`) against frozen `spyres_net::eval_net`
//! (`#2225`). No silent skips: requires `MESA_DIR` with `custom_rates` fixtures.

use std::path::PathBuf;
use std::sync::Arc;

use spyres_net::{eval_net, NetGeneralInfo};
use spyres_next_net::a21::A21Balance;
use spyres_next_net::provider::{CompiledNetwork, ZoneNet};
use spyres_next_num::Exact;
use spyres_rates::user_tables::{
    load_user_weak_tables, read_rate_list, resolve_rate_table_file,
};
use spyres_rates::{RateTable1D, ScreeningMode, WeakTable};

fn custom_rates_dir() -> PathBuf {
    let mesa = std::env::var_os("MESA_DIR")
        .expect("MESA_DIR must be set for custom_rates_oracles");
    let dir = PathBuf::from(mesa).join("star/test_suite/custom_rates");
    for f in [
        "nco.net",
        "tables_hashimoto/rate_list.txt",
        "tables_hashimoto/weak_rate_list.txt",
    ] {
        assert!(
            dir.join(f).is_file(),
            "missing custom_rates fixture file: {}",
            dir.join(f).display()
        );
    }
    dir
}

#[test]
fn custom_rates_tables_hashimoto_match_frozen_eval_net() {
    let dir = custom_rates_dir();
    let rdir = dir.join("tables_hashimoto");

    let with_local = CompiledNetwork::from_name_in_dir_with_local_rates(
        "nco.net",
        &[],
        Some(&dir),
        Some(&rdir),
        A21Balance::default(),
        None,
    )
    .expect("compile nco.net with tables_hashimoto");
    let without_local = CompiledNetwork::from_name_in_dir_with_local_rates(
        "nco.net",
        &[],
        Some(&dir),
        None,
        A21Balance::default(),
        None,
    )
    .expect("compile nco.net without tables_hashimoto");

    let g_next = with_local.general_info();
    assert_eq!(
        g_next.user_weak_tables.len(),
        2,
        "expected 2 weak tables from tables_hashimoto/weak_rate_list.txt"
    );
    let r_idx = g_next
        .reaction_index_by_name("r_c14_ag_o18")
        .expect("r_c14_ag_o18 in nco.net");
    assert_ne!(
        g_next.rattab_splines[r_idx - 1].as_slice(),
        without_local.general_info().rattab_splines[r_idx - 1].as_slice(),
        "expected r_c14_ag_o18 local table override to replace spline table"
    );

    // Build identical frozen NetGeneralInfo oracle with tables_hashimoto.
    let mut strong_overrides = Vec::new();
    for (rname, fname) in
        read_rate_list(&rdir.join("rate_list.txt")).expect("read_rate_list")
    {
        if rname.trim().is_empty() || fname.trim().is_empty() {
            continue;
        }
        let path = resolve_rate_table_file(fname.trim(), &dir, &rdir)
            .expect("resolve strong table");
        strong_overrides
            .push((rname, Arc::new(RateTable1D::from_file(&path).unwrap())));
    }
    let mut g_frozen = NetGeneralInfo::from_name_or_dir_with_rate_overrides(
        "nco.net",
        Some(&dir),
        &strong_overrides,
    )
    .expect("frozen nco.net");
    let weak_tables: Vec<Arc<WeakTable>> =
        load_user_weak_tables(&rdir.join("weak_rate_list.txt"), &rdir)
            .expect("load_user_weak_tables")
            .into_iter()
            .map(Arc::new)
            .collect();
    g_frozen.set_local_weak_tables(&weak_tables);

    // before_flash.mod core conditions: log T = 7.55, log rho = 6.2.
    let (log_t, log_rho) = (7.55_f64, 6.2_f64);
    let ln_t = log_t * 10.0_f64.ln();
    let ln_rho = log_rho * 10.0_f64.ln();
    let (temp, rho) = (ln_t.exp(), ln_rho.exp());
    let mut x = vec![0.0; with_local.species().len()];
    let (mut inv_a_sum, mut z_a_sum, mut z2_a_sum) = (0.0, 0.0, 0.0);
    for (i, sp) in with_local.species().iter().enumerate() {
        let xi = match sp.name.as_str() {
            "he4" => 0.90,
            "n14" => 0.05,
            "c14" => 0.04,
            "o18" => 0.01,
            _ => 0.0,
        };
        x[i] = xi;
        inv_a_sum += xi / sp.a;
        z_a_sum += xi * sp.z / sp.a;
        z2_a_sum += xi * sp.z * sp.z / sp.a;
    }
    let abar = 1.0 / inv_a_sum;
    let zbar = z_a_sum * abar;
    let z2bar = z2_a_sum * abar;
    let ye = zbar / abar;

    let mut ws_local = with_local.workspace();
    let mut ws_plain = without_local.workspace();
    let mut out_local = ZoneNet::default();
    let mut out_plain = ZoneNet::default();
    with_local
        .eval_zone::<Exact>(
            &mut ws_local,
            &x,
            ln_rho,
            ln_t,
            abar,
            zbar,
            [0.0; 3],
            &mut out_local,
        )
        .expect("eval_zone with tables_hashimoto");
    without_local
        .eval_zone::<Exact>(
            &mut ws_plain,
            &x,
            ln_rho,
            ln_t,
            abar,
            zbar,
            [0.0; 3],
            &mut out_plain,
        )
        .expect("eval_zone without tables_hashimoto");

    let factors = vec![1.0; g_frozen.num_reactions];
    let frozen = eval_net(
        &g_frozen,
        false,
        false,
        &x,
        temp,
        log_t,
        rho,
        log_rho,
        abar,
        zbar,
        z2bar,
        ye,
        0.0,
        0.0,
        0.0,
        &factors,
        1.0,
        ScreeningMode::Chugunov,
        false,
        false,
        false,
    )
    .expect("frozen eval_net");

    let rel_err = |got: f64, want: f64| -> f64 {
        (got - want).abs() / want.abs().max(f64::MIN_POSITIVE)
    };
    let f_eps = frozen.eps_nuc.expect("frozen eps_nuc");
    let f_neu = frozen.eps_neu_total.expect("frozen eps_neu_total");
    let f_dxdt = frozen.dxdt.as_ref().expect("frozen dxdt");

    assert!(
        rel_err(out_local.eps_nuc, f_eps) <= 1e-12,
        "eps_nuc mismatch: got={} want={f_eps}",
        out_local.eps_nuc
    );
    assert!(
        rel_err(out_local.eps_neu_total, f_neu) <= 1e-12,
        "eps_neu_total mismatch: got={} want={f_neu}",
        out_local.eps_neu_total
    );
    for (i, sp) in with_local.species().iter().enumerate() {
        let got_dxdt = out_local.dydt[i] * sp.a;
        let want_dxdt = f_dxdt[i];
        let denom = want_dxdt.abs().max(1e-30);
        assert!(
            (got_dxdt - want_dxdt).abs() / denom <= 1e-12,
            "dxdt[{}] mismatch: got={got_dxdt} want={want_dxdt}",
            sp.name
        );
    }

    // Confirm local tables actually change the result vs plain nco.net.
    let diff = (out_local.eps_nuc - out_plain.eps_nuc).abs()
        + (out_local.eps_neu_total - out_plain.eps_neu_total).abs();
    assert!(
        diff > 0.0,
        "tables_hashimoto must measurably change nco.net evaluation"
    );
}
