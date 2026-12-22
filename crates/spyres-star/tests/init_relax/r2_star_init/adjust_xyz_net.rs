// SPDX-License-Identifier: GPL-3.0-or-later
//! Batch 4: `adjust_xyz`, `adjust_net`, and `extend_net` 0-ULP oracles (#1590).

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

static TMP_SEQ: AtomicUsize = AtomicUsize::new(0);

fn next_temp_suffix() -> String {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("{}_{seq}", std::process::id())
}

use spyres_chem::NuclideCatalog;
use spyres_const::LN10;
use spyres_star::init::adjust_xyz_extra::{
    do_replace, do_set_abundance, do_uniform_mix_envelope_down_to_t,
    do_uniform_mix_section, parse_xa_str, read_xa, set_composition,
    set_standard_composition, set_uniform_composition,
    set_uniform_xa_from_file,
};
use spyres_star::init::relax::set_uniform_initial_composition;
use spyres_star::init::relax_comp::{set_abundance_ratio, set_y, set_z};
use spyres_star::mesh::accretion_xa::get_xa_for_accretion;
use spyres_star::micro::adjust_net::check_adjust_net;
use spyres_star::micro::extend_net::extend_net;
use spyres_star::micro::micro::change_model_network_with_adjust;
use spyres_star::state::star_lib::change_to_xa_for_accretion;
use spyres_star::{
    load_zams_model, set_hydro_vars, StarControls, StarJobControls,
};

const ORACLE_TSV: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../benchmarks/fortran_mesa/star_init_r2_oracles/mesa_26_4_1_star_init_r2_oracles.tsv"
));

use super::from_hex_f64;

fn rows_with_prefix(prefix: &str) -> Vec<Vec<&'static str>> {
    super::rows_with_prefix_in(ORACLE_TSV, prefix)
}

fn assert_xa_row_0ulp(
    actual: &[f64],
    row: &[&str],
    col_offset: usize,
    label: &str,
) {
    let n = actual.len().min(8);
    assert_eq!(row.len(), col_offset + n, "{label} column count");
    for j in 0..n {
        let exp = from_hex_f64(row[col_offset + j]);
        assert_eq!(
            actual[j].to_bits(),
            exp.to_bits(),
            "{label} sp={j} actual={} exp={}",
            actual[j],
            exp
        );
    }
}

#[test]
fn adjust_xyz_composition_and_mixing_0ulp() {
    let mut model = load_zams_model(
        StarControls {
            initial_mass: 1.0,
            initial_z: 0.02,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("load 1 Msun ZAMS");
    model.dt = 1.0e7;
    set_hydro_vars(&mut model, false, false).expect("set_hydro_vars");
    let nz = model.nz;
    let sp = model.species;

    // 1. Standard metals across zfracs 0..=10
    for row in rows_with_prefix("XYZ_STD") {
        let zf: i32 = row[1].parse().unwrap();
        assert_eq!(row[2].parse::<i32>().unwrap(), 0);
        if zf == 0 {
            model.override_controls_with("test:adjust_xyz_net", "test setup", |__cfg| {
                __cfg.mix_wind.z_fraction_c = 0.2;
                __cfg.mix_wind.z_fraction_n = 0.1;
                __cfg.mix_wind.z_fraction_o = 0.5;
                __cfg.mix_wind.z_fraction_ne = 0.1;
                __cfg.mix_wind.z_fraction_mg = 0.1;
            }).unwrap();
        }
        let job = StarJobControls {
            initial_h1: 0.70,
            initial_h2: 0.0,
            initial_he3: 1.0e-5,
            initial_he4: 0.27999,
            initial_zfracs: zf,
            dump_missing_metals_into_heaviest: true,
            ..StarJobControls::default()
        };
        set_uniform_initial_composition(&mut model, &job)
            .expect("set_uniform_initial_composition");
        assert_xa_row_0ulp(
            model.cell_xa(0),
            &row,
            3,
            &format!("XYZ_STD zf={zf}"),
        );
    }

    // 2. get_xa_for_accretion
    model.override_controls_with("test:adjust_xyz_net", "test setup", |__cfg| {
        __cfg.accrete_same_as_surface = false;
        __cfg.accrete_given_mass_fractions = false;
        __cfg.accretion_h1 = 0.72;
        __cfg.mix_wind.accretion_h2 = 0.0;
        __cfg.mix_wind.accretion_he3 = 1.0e-5;
        __cfg.accretion_he4 = 0.25999;
        __cfg.mix_wind.accretion_zfracs = 3;
    }).unwrap();
    let acc_xa = get_xa_for_accretion(&model).expect("get_xa_for_accretion");
    let acc_rows = rows_with_prefix("XYZ_ACC");
    assert_eq!(acc_rows.len(), 1);
    assert_xa_row_0ulp(&acc_xa, &acc_rows[0], 2, "XYZ_ACC");

    // 3. set_z, set_y, set_abundance_ratio on fresh 1 Msun ZAMS model
    let mut model = load_zams_model(
        StarControls {
            initial_mass: 1.0,
            initial_z: 0.02,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("reload 1 Msun ZAMS");
    model.dt = 1.0e7;
    set_hydro_vars(&mut model, false, false).expect("set_hydro_vars 2");

    set_z(&mut model, 0.015, 0, nz - 1).expect("set_z");
    assert_xa_row_0ulp(
        model.cell_xa(0),
        &rows_with_prefix("XYZ_SETZ")[0],
        2,
        "XYZ_SETZ",
    );
    set_y(&mut model, 0.30, 0, nz - 1).expect("set_y");
    assert_xa_row_0ulp(
        model.cell_xa(0),
        &rows_with_prefix("XYZ_SETY")[0],
        2,
        "XYZ_SETY",
    );
    let cat = NuclideCatalog::builtin_ref();
    let ih1 = cat.get_nuclide_index("h1").unwrap();
    let ihe4 = cat.get_nuclide_index("he4").unwrap();
    let ihe3 = cat.get_nuclide_index("he3").unwrap();
    let io16 = cat.get_nuclide_index("o16").unwrap();
    let h1_slot = model.net_iso[ih1];
    let he4_slot = model.net_iso[ihe4];
    set_abundance_ratio(&mut model, h1_slot, he4_slot, 2.5, 0, nz - 1)
        .expect("set_abundance_ratio");
    assert_xa_row_0ulp(
        model.cell_xa(0),
        &rows_with_prefix("XYZ_RAT")[0],
        2,
        "XYZ_RAT",
    );

    // 4. do_replace, do_set_abundance, do_uniform_mix_section, do_uniform_mix_envelope_down_to_t
    do_replace(&mut model, ihe3, ihe4, 1, 10).expect("do_replace");
    assert_xa_row_0ulp(
        model.cell_xa(0),
        &rows_with_prefix("XYZ_REP")[0],
        2,
        "XYZ_REP",
    );
    do_set_abundance(&mut model, io16, 0.01, 1, 10).expect("do_set_abundance");
    assert_xa_row_0ulp(
        model.cell_xa(0),
        &rows_with_prefix("XYZ_SETAB")[0],
        2,
        "XYZ_SETAB",
    );
    do_uniform_mix_section(&mut model, 1, 20).expect("do_uniform_mix_section");
    assert_xa_row_0ulp(
        model.cell_xa(0),
        &rows_with_prefix("XYZ_MIX")[0],
        2,
        "XYZ_MIX",
    );
    let t15 = model.t[14];
    do_uniform_mix_envelope_down_to_t(&mut model, t15)
        .expect("do_uniform_mix_envelope_down_to_t");
    assert_xa_row_0ulp(
        model.cell_xa(0),
        &rows_with_prefix("XYZ_MIXT")[0],
        2,
        "XYZ_MIXT",
    );

    // 5. set_uniform_xa_from_file & change_to_xa_for_accretion
    let xa_text = "h1 0.68d0\nhe4 0.30d0\nc12 0.01d0\no16 0.01d0\n";
    let parsed_xa =
        parse_xa_str(&model, "uniform_xa.txt", xa_text).expect("parse_xa_str");
    let xa_tmp: PathBuf = std::env::temp_dir()
        .join(format!("spyres_r2_uniform_xa_{}.txt", next_temp_suffix()));
    std::fs::write(&xa_tmp, xa_text).expect("write temp uniform_xa");
    let read_back = read_xa(&model, &xa_tmp).expect("read_xa");
    assert_eq!(parsed_xa, read_back);
    set_uniform_xa_from_file(&mut model, &xa_tmp)
        .expect("set_uniform_xa_from_file");
    let _ = std::fs::remove_file(&xa_tmp);
    assert_xa_row_0ulp(
        model.cell_xa(0),
        &rows_with_prefix("XYZ_FILE")[0],
        2,
        "XYZ_FILE",
    );

    model.override_controls_with("test:adjust_xyz_net", "test setup", |__cfg| {
        __cfg.accrete_same_as_surface = false;
        __cfg.accrete_given_mass_fractions = false;
        __cfg.accretion_h1 = 0.72;
        __cfg.mix_wind.accretion_h2 = 0.0;
        __cfg.mix_wind.accretion_he3 = 1.0e-5;
        __cfg.accretion_he4 = 0.25999;
        __cfg.mix_wind.accretion_zfracs = 3;
    }).unwrap();

    change_to_xa_for_accretion(&mut model, 1, 5)
        .expect("change_to_xa_for_accretion");
    assert_xa_row_0ulp(
        model.cell_xa(0),
        &rows_with_prefix("XYZ_CHACC")[0],
        2,
        "XYZ_CHACC",
    );

    // 6. set_standard_composition & set_uniform_composition / set_composition
    let stdc_job = StarJobControls {
        initial_h1: 0.70,
        initial_h2: 0.0,
        initial_he3: 0.0,
        initial_he4: 0.28,
        initial_zfracs: 3,
        dump_missing_metals_into_heaviest: true,
        ..StarJobControls::default()
    };
    set_uniform_initial_composition(&mut model, &stdc_job)
        .expect("set_standard_composition via uniform_initial");
    assert_xa_row_0ulp(
        model.cell_xa(0),
        &rows_with_prefix("XYZ_STDC")[0],
        2,
        "XYZ_STDC",
    );
    // The oracle calls `set_standard_composition` directly.
    set_standard_composition(&mut model, 0.70, 0.0, 0.0, 0.28, 3, true)
        .expect("set_standard_composition");
    assert_xa_row_0ulp(
        model.cell_xa(0),
        &rows_with_prefix("XYZ_STDC")[0],
        2,
        "XYZ_STDC direct",
    );
    let xa_new = model.cell_xa(0)[..sp].to_vec();
    set_uniform_composition(&mut model, &xa_new)
        .expect("set_uniform_composition");
    let unic_rows = rows_with_prefix("XYZ_UNIC");
    assert_eq!(
        model.cell_xa(nz - 1)[0].to_bits(),
        from_hex_f64(unic_rows[0][2]).to_bits(),
        "XYZ_UNIC"
    );
    set_composition(&mut model, 1, 10, &xa_new).expect("set_composition");
    let setc_rows = rows_with_prefix("XYZ_SETC");
    assert_eq!(
        model.cell_xa(4)[0].to_bits(),
        from_hex_f64(setc_rows[0][2]).to_bits(),
        "XYZ_SETC"
    );
}

#[test]
fn adjust_net_and_extend_net_0ulp() {
    let mut model = load_zams_model(
        StarControls {
            initial_mass: 1.0,
            initial_z: 0.02,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("load 1 Msun ZAMS");
    model.dt = 1.0e7;
    set_hydro_vars(&mut model, false, false).expect("set_hydro_vars");

    change_model_network_with_adjust(
        &mut model,
        "pp_and_cno_extras.net",
        None,
        true,
    )
    .expect("change_net");
    let chg = rows_with_prefix("NET_CHG");
    assert_eq!(
        model.species,
        chg[0][2].parse::<usize>().unwrap(),
        "NET_CHG sp"
    );
    assert_eq!(model.job.net_name.trim(), chg[0][3], "NET_CHG net_name");
    for row in rows_with_prefix("NET_XA") {
        let j = row[1].parse::<usize>().unwrap() - 1;
        let exp_x = from_hex_f64(row[3]);
        assert_eq!(
            model.cell_xa(0)[j].to_bits(),
            exp_x.to_bits(),
            "NET_XA j={j} iso={}",
            row[2]
        );
    }

    change_model_network_with_adjust(&mut model, "basic.net", None, false)
        .expect("change_small_net");
    let sm = rows_with_prefix("NET_SM");
    assert_eq!(
        model.species,
        sm[0][2].parse::<usize>().unwrap(),
        "NET_SM sp"
    );
    assert_eq!(model.job.net_name.trim(), sm[0][3], "NET_SM net_name");

    let tmp_dir = std::env::temp_dir()
        .join(format!("spyres_r2_adj_net_{}", next_temp_suffix()));
    let _ = std::fs::create_dir_all(&tmp_dir);
    model.override_job_with("test:adjust_xyz_net", "test setup", |__cfg| {
        __cfg.min_x_for_keep = 1.0e-5;
        __cfg.min_x_for_n = 1.0e-5;
        __cfg.min_x_for_add = 1.0e-4;
        __cfg.max_z_for_add = 14.0;
        __cfg.max_n_for_add = 16.0;
        __cfg.max_a_for_add = 30.0;
    }).unwrap();
    check_adjust_net(&mut model, &tmp_dir).expect("check_adjust_net");
    let adj = rows_with_prefix("NET_ADJ");
    assert_eq!(
        model.species,
        adj[0][2].parse::<usize>().unwrap(),
        "NET_ADJ sp"
    );
    assert_eq!(model.job.net_name.trim(), adj[0][3], "NET_ADJ net_name");
    let _ = std::fs::remove_dir_all(&tmp_dir);

    // extend_net: h_he_net -> co_net -> adv_net
    let mut ext_model = load_zams_model(
        StarControls {
            initial_mass: 1.0,
            initial_z: 0.02,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls {
            auto_extend_net: true,
            h_he_net: String::from("basic.net"),
            co_net: String::from("co_burn.net"),
            adv_net: String::from("approx21.net"),
            adjust_abundances_for_new_isos: false,
            ..StarJobControls::default()
        },
    )
    .expect("load 1 Msun ZAMS for extend_net");
    ext_model.dt = 1.0e7;
    set_hydro_vars(&mut ext_model, false, false).expect("set_hydro_vars ext");

    let cat = NuclideCatalog::builtin_ref();
    let ih1 = cat.get_nuclide_index("h1").unwrap();
    let ihe4 = cat.get_nuclide_index("he4").unwrap();
    let ic12 = cat.get_nuclide_index("c12").unwrap();
    let h1_slot = ext_model.net_iso[ih1].unwrap();
    let he4_slot = ext_model.net_iso[ihe4].unwrap();
    let c12_slot = ext_model.net_iso[ic12].unwrap();
    let nzc = ext_model.nz - 1;
    let h1_v = ext_model.cell_xa(nzc)[h1_slot];
    let he4_v = ext_model.cell_xa(nzc)[he4_slot];
    ext_model.cell_xa_mut(nzc)[c12_slot] += h1_v + he4_v;
    ext_model.cell_xa_mut(nzc)[h1_slot] = 0.0;
    ext_model.cell_xa_mut(nzc)[he4_slot] = 0.0;
    ext_model.ln_t[nzc] = 8.5 * LN10;
    ext_model.lnd[nzc] = 8.6 * LN10;
    let ext_dir = std::env::temp_dir()
        .join(format!("spyres_r2_ext_net_{}", next_temp_suffix()));
    let _ = std::fs::create_dir_all(&ext_dir);
    let changed1 = extend_net(&mut ext_model, &ext_dir).expect("extend_net 1");
    assert!(changed1, "expected transition to co_burn.net");
    let ext1 = rows_with_prefix("NET_EXT1");
    assert_eq!(
        ext_model.species,
        ext1[0][2].parse::<usize>().unwrap(),
        "NET_EXT1 sp"
    );
    assert_eq!(
        ext_model.job.net_name.trim(),
        ext1[0][3],
        "NET_EXT1 net_name"
    );
    assert_eq!(
        ext_model.dt_next.to_bits(),
        from_hex_f64(ext1[0][4]).to_bits(),
        "NET_EXT1 dt_next"
    );

    ext_model.ln_t[nzc] = 9.2 * LN10;
    ext_model.lnd[nzc] = 9.2 * LN10;
    let changed2 = extend_net(&mut ext_model, &ext_dir).expect("extend_net 2");
    assert!(changed2, "expected transition to approx21.net");
    let ext2 = rows_with_prefix("NET_EXT2");
    assert_eq!(
        ext_model.species,
        ext2[0][2].parse::<usize>().unwrap(),
        "NET_EXT2 sp"
    );
    assert_eq!(
        ext_model.job.net_name.trim(),
        ext2[0][3],
        "NET_EXT2 net_name"
    );
    assert_eq!(
        ext_model.dt_next.to_bits(),
        from_hex_f64(ext2[0][4]).to_bits(),
        "NET_EXT2 dt_next"
    );
    let _ = std::fs::remove_dir_all(&ext_dir);
}
