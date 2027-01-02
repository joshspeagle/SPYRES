// SPDX-License-Identifier: GPL-3.0-or-later
//! Special rate handles outside the active network are kept aside before the
//! frozen `spyres-net` constructor with no effect and reported via
//! [`CompiledNetwork::unused_special_rates`]
//! (`rates/private/rates_initialize.f90:632-662`), reverse-partner overrides
//! still reach the constructor via detailed balance, typo / unparseable
//! handles remain an error, and active-net handles apply as before.

use std::path::PathBuf;
use std::sync::Arc;

use spyres_next_net::a21::A21Balance;
use spyres_next_net::provider::{CompiledNetwork, ZoneNet};
use spyres_next_num::Exact;
use spyres_rates::RateTable1D;

#[test]
fn valid_non_net_handle_accepted_and_listed_unused_while_active_handle_applied()
{
    let tbl = Arc::new(
        RateTable1D::resolve_and_load(
            "c12ag_deboer_sigma_0p0_2000_Tgrid.dat",
            None,
        )
        .expect("deboer table"),
    );
    let plain = CompiledNetwork::from_name("basic.net").expect("basic.net");
    assert!(plain.unused_special_rates().is_empty());

    // A synthesized non-catalogue handle (`r_c14_ag_o18`) absent from
    // `basic.net` is kept aside, listed in `unused_special_rates`, and leaves
    // `basic.net` bit-identical; a built-in catalogue handle absent from
    // `basic.net` (`r_si28_ag_s32`) passes straight to frozen `spyres-net`
    // with no effect and is NOT listed in `unused_special_rates`.
    let with_unused = CompiledNetwork::from_name_with_tables(
        "basic.net",
        &[
            (String::from("r_c14_ag_o18"), Arc::clone(&tbl)),
            (String::from("r_si28_ag_s32"), Arc::clone(&tbl)),
        ],
        A21Balance::default(),
    )
    .expect("valid non-net handles must be accepted");
    assert_eq!(with_unused.unused_special_rates(), &["r_c14_ag_o18"]);

    let (ln_t, ln_rho) = (8.4_f64 * 10.0_f64.ln(), 4.0_f64 * 10.0_f64.ln());
    let mut x = vec![0.0; plain.n_species()];
    let (mut inv_a, mut z_a) = (0.0, 0.0);
    for (i, sp) in plain.species().iter().enumerate() {
        let xi = match sp.name.as_str() {
            "he4" => 0.50,
            "c12" => 0.30,
            "o16" => 0.20,
            _ => 0.0,
        };
        x[i] = xi;
        inv_a += xi / sp.a;
        z_a += xi * sp.z / sp.a;
    }
    let abar = 1.0 / inv_a;
    let zbar = z_a * abar;

    let mut ws_plain = plain.workspace();
    let mut ws_unused = with_unused.workspace();
    let mut out_plain = ZoneNet::default();
    let mut out_unused = ZoneNet::default();
    plain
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
        .expect("eval plain");
    with_unused
        .eval_zone::<Exact>(
            &mut ws_unused,
            &x,
            ln_rho,
            ln_t,
            abar,
            zbar,
            [0.0; 3],
            &mut out_unused,
        )
        .expect("eval with unused");
    assert_eq!(out_plain.eps_nuc.to_bits(), out_unused.eps_nuc.to_bits());
    assert_eq!(out_plain.dydt.len(), out_unused.dydt.len());
    for (a, b) in out_plain.dydt.iter().zip(&out_unused.dydt) {
        assert_eq!(a.to_bits(), b.to_bits());
    }

    // Active-net handle (`r_c12_ag_o16`) alongside non-net handle: active
    // handle is applied and NOT listed unused; non-net handle IS listed.
    let mixed = CompiledNetwork::from_name_with_tables(
        "basic.net",
        &[
            (String::from("r_c12_ag_o16"), Arc::clone(&tbl)),
            (String::from("r_c14_ag_o18"), Arc::clone(&tbl)),
        ],
        A21Balance::default(),
    )
    .expect("mixed handles must succeed");
    assert_eq!(mixed.unused_special_rates(), &["r_c14_ag_o18"]);
    let mut ws_mixed = mixed.workspace();
    let mut out_mixed = ZoneNet::default();
    mixed
        .eval_zone::<Exact>(
            &mut ws_mixed,
            &x,
            ln_rho,
            ln_t,
            abar,
            zbar,
            [0.0; 3],
            &mut out_mixed,
        )
        .expect("eval mixed");
    assert_ne!(
        out_mixed.eps_nuc.to_bits(),
        out_plain.eps_nuc.to_bits(),
        "active r_c12_ag_o16 override must change eps_nuc"
    );

    // Typo / unparseable handles remain an error.
    for bad in [
        "not_a_rate",
        "r_bogus_ag_o18",
        "r_c14_az_o18",
        "r_c14_ag_o99",
    ] {
        let err = CompiledNetwork::from_name_with_tables(
            "basic.net",
            &[(String::from(bad), Arc::clone(&tbl))],
            A21Balance::default(),
        )
        .expect_err("typo handle must fail");
        assert!(err.0.contains(bad), "error for '{bad}': {}", err.0);
    }
}

#[test]
fn forward_override_reaches_reverse_only_net_via_detailed_balance() {
    let dir = std::env::temp_dir()
        .join(format!("spyres_next_net_rev_only_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let net_name = "rev_only_o16_ga_c12.net";
    std::fs::write(
        dir.join(net_name),
        "add_isos(\n   he4\n   c12\n   o16\n)\n\
         add_reactions(\n   r_o16_ga_c12\n)\n",
    )
    .expect("write net");
    let tbl = Arc::new(
        RateTable1D::resolve_and_load(
            "c12ag_deboer_sigma_0p0_2000_Tgrid.dat",
            None,
        )
        .expect("deboer table"),
    );

    let plain = CompiledNetwork::from_name_in_dir_with_tables(
        net_name,
        Some(&dir),
        &[],
        A21Balance::default(),
    )
    .expect("plain reverse-only net");
    // `r_c12_ag_o16` is NOT in `rev_only_o16_ga_c12.net`, but it IS the
    // forward reverse partner of `r_o16_ga_c12`: it must still reach the
    // frozen constructor, change `r_o16_ga_c12`'s spline via detailed balance,
    // and NOT be reported as unused.
    let overridden = CompiledNetwork::from_name_in_dir_with_tables(
        net_name,
        Some(&dir),
        &[(String::from("r_c12_ag_o16"), Arc::clone(&tbl))],
        A21Balance::default(),
    )
    .expect("reverse-partner override must succeed");
    assert!(
        overridden.unused_special_rates().is_empty(),
        "reverse-partner override must not be listed unused: {:?}",
        overridden.unused_special_rates()
    );
    let idx = overridden
        .general_info()
        .reaction_index_by_name("r_o16_ga_c12")
        .expect("r_o16_ga_c12 index")
        - 1;
    assert_ne!(
        overridden.general_info().rattab_splines[idx].as_slice(),
        plain.general_info().rattab_splines[idx].as_slice(),
        "forward override must alter reverse-only r_o16_ga_c12 spline"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn custom_rates_tables_hashimoto_on_basic_vs_nco_reports_unused_correctly() {
    let mesa = match std::env::var_os("MESA_DIR") {
        Some(d) => PathBuf::from(d),
        None => {
            assert!(
                std::env::var_os("SPYRES_REQUIRE_ZERO_SKIPS").is_none(),
                "MESA_DIR must be set when SPYRES_REQUIRE_ZERO_SKIPS is set"
            );
            return;
        }
    };
    let dir = mesa.join("star/test_suite/custom_rates");
    let rdir = dir.join("tables_hashimoto");
    if !rdir.join("rate_list.txt").is_file() {
        assert!(
            std::env::var_os("SPYRES_REQUIRE_ZERO_SKIPS").is_none(),
            "missing {}",
            rdir.join("rate_list.txt").display()
        );
        return;
    }

    // `custom_rates` p4 (`inlist_NCO_hashimoto`) pre-change_net micro on
    // `basic.net`: succeeds and lists the non-catalogue `rate_list.txt`
    // handle `r_c14_ag_o18` as kept aside.
    let on_basic = CompiledNetwork::from_name_in_dir_with_local_rates(
        "basic.net",
        &[],
        Some(&dir),
        Some(&rdir),
        A21Balance::default(),
        None,
    )
    .expect("basic.net with tables_hashimoto must succeed");
    assert_eq!(on_basic.unused_special_rates(), &["r_c14_ag_o18"]);

    // Target network `nco.net`: every supplied strong & weak handle is active.
    let on_nco = CompiledNetwork::from_name_in_dir_with_local_rates(
        "nco.net",
        &[],
        Some(&dir),
        Some(&rdir),
        A21Balance::default(),
        None,
    )
    .expect("nco.net with tables_hashimoto must succeed");
    assert!(
        on_nco.unused_special_rates().is_empty(),
        "expected no unused rates on nco.net, got {:?}",
        on_nco.unused_special_rates()
    );
}
