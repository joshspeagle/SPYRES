// SPDX-License-Identifier: GPL-3.0-or-later
//! Private unit tests for `micro/micro.rs` (`#[cfg(test)] #[path]`).

use super::*;
use spyres_net::derivs_support::eval_single_weak_blended_with_table;

/// `star/test_suite/custom_rates` in the MESA `26.4.1` test-inputs
/// bundle (`None` skips only when `SPYRES_REQUIRE_ZERO_SKIPS` is opted
/// out).
fn custom_rates_dir() -> Option<PathBuf> {
    spyres_utils::require_mesa_test_input_path(
        "star/test_suite/custom_rates/tables_hashimoto/weak_rate_list.txt",
    )
    .map(|_| {
        spyres_utils::resolve_mesa_test_inputs_dir()
            .join("star/test_suite/custom_rates")
    })
}

fn load(dir: &Path, local: Option<&LocalRateTables>) -> Arc<NetGeneralInfo> {
    get_or_load_net_with_canonical_dir(
        "nco.net",
        Some(dir),
        1.0e-7,
        3.0e9,
        0.0,
        0.0,
        1.0,
        false,
        false,
        spyres_net::MAX_SAFE_LOGT_FOR_RATES,
        &[],
        None,
        local,
        None,
    )
    .expect("load nco.net")
}

/// With a local `rate_list.txt`, `filename_of_special_rate` resolves
/// against the run directory and then the local `rate_tables_dir`, never
/// the default `rate_tables` (`raw_rates.f90:946-958`,
/// `rates_initialize.f90:539-552`); a list entry for the same reaction
/// replaces the special rate (`star/private/net.f90:735,759`).
#[test]
fn test_special_rate_files_follow_local_rate_tables_dir_and_list_wins() {
    let Some(dir) = custom_rates_dir() else {
        return;
    };
    let local = find_local_rate_tables("tables_hashimoto", Some(&dir))
        .expect("local lists");
    let bits = |t: &RateTable1D| {
        t.t8s
            .iter()
            .chain(t.f1.iter().flatten())
            .map(|x| x.to_bits())
            .collect::<Vec<_>>()
    };
    let c14 = "c14rate_Hashimoto_reduced.txt";
    let from_local = load_special_rate_table(c14, Some(&dir), Some(&local))
        .expect("found in rate_tables_dir");
    let direct =
        RateTable1D::from_file(&dir.join("tables_hashimoto").join(c14))
            .expect("c14 table");
    assert_eq!(bits(&from_local), bits(&direct));
    assert!(load_special_rate_table(c14, Some(&dir), None).is_err());
    let al26 = "r_al26-1_to_al26-2.dat";
    assert!(load_special_rate_table(al26, Some(&dir), None).is_ok());
    assert!(load_special_rate_table(al26, Some(&dir), Some(&local)).is_err());

    let tmp = std::env::temp_dir()
        .join(format!("spyres_special_rate_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).expect("tmp dir");
    let special = tmp.join("flat.txt");
    std::fs::write(&special, "3\n0.01 1.0\n1.0 1.0\n100.0 1.0\n")
        .expect("write table");
    let with_special = get_or_load_net_with_canonical_dir(
        "nco.net",
        Some(&dir),
        1.0e-7,
        3.0e9,
        0.0,
        0.0,
        1.0,
        false,
        false,
        spyres_net::MAX_SAFE_LOGT_FOR_RATES,
        &[(
            String::from("r_c14_ag_o18"),
            special.to_string_lossy().into_owned(),
        )],
        None,
        Some(&local),
        None,
    )
    .expect("load nco.net");
    let _ = std::fs::remove_file(&special);
    let _ = std::fs::remove_dir(&tmp);
    let list_only = load(&dir, Some(&local));
    assert_eq!(with_special.identity_id, list_only.identity_id);
}

#[test]
fn test_default_rate_tables_dir_without_local_lists_keeps_builtin_rates() {
    let Some(dir) = custom_rates_dir() else {
        return;
    };
    assert!(find_local_rate_tables("rate_tables", Some(&dir)).is_none());
    assert!(load(&dir, None).user_weak_tables.is_empty());
}

/// `rate_tables_dir = 'tables_hashimoto'` (relative to the run directory)
/// replaces `r_c14_ag_o18` by its table and the `n14 <-> c14` weak tables
/// by the case's HDF5 tables.
#[test]
fn test_custom_rates_tables_dir_overrides_raw_and_weak_rates() {
    let Some(dir) = custom_rates_dir() else {
        return;
    };
    let local = find_local_rate_tables("tables_hashimoto", Some(&dir))
        .expect("local lists");
    assert!(local.rate_list.is_some() && local.weak_rate_list.is_some());
    let g_default = load(&dir, None);
    let g_local = load(&dir, Some(&local));

    // Raw rates: identical to an explicit override with the same table.
    let tbl = Arc::new(
        RateTable1D::from_file(
            &dir.join("tables_hashimoto/c14rate_Hashimoto_reduced.txt"),
        )
        .expect("c14 table"),
    );
    let g_explicit = NetGeneralInfo::from_name_or_dir_with_rate_overrides(
        "nco.net",
        Some(&dir),
        &[(String::from("r_c14_ag_o18"), tbl)],
    )
    .expect("explicit override");
    let raw = |g: &NetGeneralInfo, log_t: f64| -> Vec<u64> {
        let n = g.num_reactions;
        let rf = vec![1.0; n];
        let (mut r, mut dt, mut dr) =
            (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        g.eval_raw_rates_from_tables(
            0.5,
            log_t,
            spyres_math::exp10(log_t),
            1.0e6,
            &rf,
            &mut r,
            &mut dt,
            &mut dr,
        )
        .expect("raw rates");
        r.iter().map(|x| x.to_bits()).collect()
    };
    let i = g_local.net_reaction_by_name["r_c14_ag_o18"] - 1;
    for log_t in [7.6, 8.0, 8.5] {
        assert_eq!(raw(&g_local, log_t), raw(&g_explicit, log_t));
        assert_ne!(raw(&g_local, log_t)[i], raw(&g_default, log_t)[i]);
    }

    // Weak rates: both directions use the user tables.
    assert_eq!(g_local.user_weak_tables.len(), 2);
    let nuclides = NuclideCatalog::builtin_ref();
    for k in 0..g_local.num_wk_reactions {
        let rxn = &g_local.reactions[g_local.weak_reaction_num[k] - 1];
        let names = rxn.weak_isos.map(|id| {
            nuclides
                .get_by_id(usize::from(id))
                .map_or("", |e| e.name.as_str())
        });
        let Some(t) = g_local
            .user_weak_tables
            .get(&(rxn.weak_isos[0], rxn.weak_isos[1]))
        else {
            continue;
        };
        assert_eq!([t.lhs_name.as_str(), t.rhs_name.as_str()], names);
        let ev = |table| {
            eval_single_weak_blended_with_table(
                &rxn.name,
                rxn.weak_isos,
                true,
                table,
                1.0,
                1.0e9,
                1.0,
                0.0,
                0.0,
                false,
                None,
            )
            .expect("weak rate")
            .lambda
        };
        assert_ne!(
            ev(Some(t.as_ref())).to_bits(),
            ev(None).to_bits(),
            "{}",
            rxn.name
        );
    }
}
