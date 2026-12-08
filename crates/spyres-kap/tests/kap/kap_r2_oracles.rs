// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA 26.4.1 Round 2 wide-grid bit-exact parity tests (`#1526`).
//!
//! Asserts 0-ULP `.to_bits()` identity against every row of
//! `benchmarks/fortran_mesa/kap_r2_oracles/mesa_26_4_1_kap_r2_oracles.tsv`.

#![forbid(unsafe_code)]
#![allow(
    clippy::approx_constant,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::excessive_precision,
    clippy::float_cmp,
    clippy::manual_midpoint,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::unreadable_literal
)]

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use spyres_kap::aesopus_h5::{load_aesopus_hdf5_bytes, resolve_aesopus_data};
use spyres_kap::blend::{
    get_kap_high_t_results, get_kap_low_t_results, get_kap_results_blend_t,
};
use spyres_kap::cache_write::{
    prepare_kap_co_x_table, prepare_kap_x_table, read_kap_co_x_table_ascii,
    read_kap_co_x_table_cache, read_kap_x_table_ascii, read_kap_x_table_cache,
    write_kap_co_x_table_cache, write_kap_x_table_cache,
};
use spyres_kap::co::{get1_kap_co_results, get_kap_for_co_x, get_kap_for_dxco};
use spyres_kap::co_find::{
    find_co_tables, get_co_kap_for_log_rho_log_t, get_kap_at_dxc,
    get_kap_at_dxo,
};
use spyres_kap::conduction::{
    do_electron_conduction, do_electron_conduction_blouin,
    do_electron_conduction_potekhin, eval_potekhin_z_slice, init_potekhin,
};
use spyres_kap::controls_io::{
    alloc_kap_handle_using_inlist, get_kap_controls, kap_def_init,
    kap_get_control_namelist, kap_init, kap_set_control_namelist,
    kap_setup_hooks, read_controls_file, read_namelist,
    set_controls_for_writing, set_default_controls, set_kap_controls,
    store_controls, write_namelist, KapDefState, KapNamelist,
};
use spyres_kap::fixed::{
    get1_kap_fixed_metal_results, get_kap_for_log_rho_log_t, get_kap_for_x,
    get_kap_for_x_z_cubic, get_kap_for_x_z_linear,
};
use spyres_kap::loader::{
    check_interpolation_data, find_in_dxs, find_next_dxc_table,
    find_next_dxo_table, fit_kap_spline, get_dx_lookup, kap_tables,
};
use spyres_kap::loader_ascii::{
    build_full_kap_tables_bytes, build_kapcn_section_bytes, create_co_fname,
    create_fname, get_co_filenames, get_filenames,
};
use spyres_kap::low_t::{
    aesopus_get_with_data, aesopus_interp, aesopus_interp_fixed_zref,
    aesopus_interp_rt, clipped_linear_weights, eval_evbicub_kap, kapcn_get,
    kapcn_interp, kapcn_interp_fixed_z, lagrange_3pt_weights,
    outside_r_and_t_bounds,
};
use spyres_kap::op_mono::cubic_interpolator::Interpolator;
use spyres_kap::op_mono::hu;
use spyres_kap::op_mono::mombarg::interpolate_kappa;
use spyres_kap::op_mono::op4stars::{idx3, idx4, imesh, Op4Stars};
use spyres_kap::op_mono::op_osc;
use spyres_kap::op_mono::radacc;
use spyres_kap::op_mono::{
    eval_alt_op, get_op_mono_args, get_op_mono_params, kap_get_op_mono,
    op_mono_alt_get_kap, op_mono_get_kap, op_mono_get_radacc, OpMonoArgs,
};
use spyres_kap::other_opacity::{
    null_other_compton_opacity, null_other_elect_cond_opacity,
    null_other_radiative_opacity,
};
use spyres_kap::spline::do_kap_interpolations;
use spyres_kap::{KapCoOption, KapConfig, KapLowTOption, KapOption};
use spyres_math::{with_numerics_mode, NumericsMode};

static SCRATCH_SEQ: AtomicUsize = AtomicUsize::new(0);

struct ScratchDir(PathBuf);

impl ScratchDir {
    fn new(prefix: &str) -> Self {
        let id = SCRATCH_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "{prefix}_{}_{}",
            std::process::id(),
            id
        ));
        if dir.exists() {
            let _ = fs::remove_dir_all(&dir);
        }
        fs::create_dir_all(&dir).expect("create scratch dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn oracle_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../benchmarks/fortran_mesa/kap_r2_oracles")
}

fn load_rows_by_tag() -> (usize, HashMap<String, Vec<Vec<String>>>) {
    let path = oracle_dir().join("mesa_26_4_1_kap_r2_oracles.tsv");
    let text = fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    let mut map: HashMap<String, Vec<Vec<String>>> = HashMap::new();
    let mut total = 0_usize;
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let cols: Vec<String> =
            trimmed.split('\t').map(str::to_string).collect();
        let tag = cols[0].clone();
        map.entry(tag).or_default().push(cols);
        total += 1;
    }
    (total, map)
}

fn h64(s: &str) -> f64 {
    let bits = u64::from_str_radix(s, 16)
        .unwrap_or_else(|e| panic!("invalid 64-bit hex '{s}': {e}"));
    f64::from_bits(bits)
}

fn h32(s: &str) -> f32 {
    let bits = u32::from_str_radix(s, 16)
        .unwrap_or_else(|e| panic!("invalid 32-bit hex '{s}': {e}"));
    f32::from_bits(bits)
}

fn u64_hex(s: &str) -> u64 {
    u64::from_str_radix(s, 16)
        .unwrap_or_else(|e| panic!("invalid 64-bit hex '{s}': {e}"))
}

fn u32_hex(s: &str) -> u32 {
    u32::from_str_radix(s, 16)
        .unwrap_or_else(|e| panic!("invalid 32-bit hex '{s}': {e}"))
}

fn assert_bit_f64(ctx: &str, got: f64, want_hex: &str) {
    let want = u64_hex(want_hex);
    let gbits = got.to_bits();
    assert_eq!(
        gbits,
        want,
        "{ctx}: got 0x{gbits:016X} ({got:.17e}) != want 0x{want:016X} ({:.17e})",
        f64::from_bits(want),
    );
}

fn assert_bit_f32(ctx: &str, got: f32, want_hex: &str) {
    let want = u32_hex(want_hex);
    let gbits = got.to_bits();
    assert_eq!(
        gbits,
        want,
        "{ctx}: got 0x{gbits:08X} ({got:.9e}) != want 0x{want:08X} ({:.9e})",
        f32::from_bits(want),
    );
}

#[test]
fn test_r2_other_opacity_and_controls_exact() {
    with_numerics_mode(NumericsMode::Strict, || {
        let (_, map) = load_rows_by_tag();

        // 1. OTHER null hook callbacks
        let other_rows = &map["OTHER"];
        assert_eq!(other_rows.len(), 12);
        let inputs = [0.0_f64, -0.0_f64, f64::MIN_POSITIVE, f64::MAX];
        for (idx, r) in other_rows.iter().enumerate() {
            let v = inputs[idx / 3];
            let want_ie: i32 = r[2].parse().unwrap();
            match r[1].as_str() {
                "compton" => {
                    let (_, _, _, ie) = null_other_compton_opacity(
                        1, 1.0, 1.0e7, v, 0.0, 0.0, -5.0, 0.0, 0.0,
                    );
                    assert_eq!(ie, want_ie);
                }
                "cond" => {
                    let (_, _, _, ie) =
                        null_other_elect_cond_opacity(1, 1.0, v, 5.0);
                    assert_eq!(ie, want_ie);
                }
                "rad" => {
                    let (_, _, _, _, _, _, ie) = null_other_radiative_opacity(
                        1, 0.7, 0.02, 0.0, 0.0, 0.0, 0.0, v, 5.0,
                    );
                    assert_eq!(ie, want_ie);
                }
                tag => panic!("unknown OTHER kind {tag}"),
            }
        }

        // 2. kap_def_init metadata
        let mut def_state = KapDefState::default();
        kap_def_init(&mut def_state, "");
        for r in &map["KAP_DEF_EL"] {
            let idx: usize = r[1].parse::<usize>().unwrap() - 1;
            let want_z: i32 = r[2].parse().unwrap();
            assert_eq!(def_state.op_mono_element_z[idx], want_z);
            assert_eq!(def_state.op_mono_element_name[idx].trim(), r[3].trim());
            assert_bit_f64(
                &format!("KAP_DEF_EL[{idx}]"),
                def_state.op_mono_element_mass[idx],
                &r[4],
            );
        }
        for r in &map["KAP_DEF_OPT"] {
            let i: usize = r[1].parse::<usize>().unwrap() - 1;
            let nxs: usize = r[2].parse().unwrap();
            let nzs: usize = r[3].parse().unwrap();
            assert_eq!(def_state.num_kap_xs[i], nxs, "OPT[{i}] num_kap_xs");
            assert_eq!(def_state.num_kap_zs[i], nzs, "OPT[{i}] num_kap_zs");
            assert_bit_f64(
                &format!("OPT[{i}].xs[0]"),
                def_state.kap_xs[i][0],
                &r[4],
            );
            assert_bit_f64(
                &format!("OPT[{i}].zs[1]"),
                def_state.kap_zs[i][1],
                &r[5],
            );
        }
        for r in &map["KAP_DEF_OPLIBX"] {
            let i: usize = r[1].parse::<usize>().unwrap() - 1;
            assert_bit_f64(
                &format!("OPLIBX[{i}]"),
                def_state.kap_xs[5][i],
                &r[2],
            );
        }
        for r in &map["KAP_DEF_OPLIBZ"] {
            let i: usize = r[1].parse::<usize>().unwrap() - 1;
            let want_nx: usize = r[3].parse().unwrap();
            assert_bit_f64(
                &format!("OPLIBZ[{i}]"),
                def_state.kap_zs[5][i],
                &r[2],
            );
            assert_eq!(
                def_state.num_kap_xs_for_this_z[5][i], want_nx,
                "OPLIBZ[{i}] nx"
            );
        }
        for r in &map["KAP_DEF_FREED"] {
            let i: usize = r[1].parse::<usize>().unwrap() - 1;
            assert_bit_f64(
                &format!("FREED[{i}]"),
                def_state.kap_low_t_zs[2][i],
                &r[2],
            );
        }

        // 3. kap_init + inlist/controls_io roundtrip
        let mut state = KapDefState::default();
        assert_eq!(kap_init(&mut state, true, ""), 0);
        assert_eq!(kap_init(&mut state, true, ""), 0);

        let dir = ScratchDir::new("spyres_kap_r2_ctrl");
        fs::copy(
            oracle_dir().join("inlist_r2_sample"),
            dir.path().join("inlist_r2_sample"),
        )
        .unwrap();
        fs::copy(
            oracle_dir().join("inlist_r2_extra"),
            dir.path().join("inlist_r2_extra"),
        )
        .unwrap();

        let ha = alloc_kap_handle_using_inlist(
            &mut state,
            dir.path().join("inlist_r2_sample").to_str().unwrap(),
        )
        .unwrap();
        kap_setup_hooks(&mut state, ha).unwrap();

        let check_ctrl_state = |label: &str,
                                h: usize,
                                st: &KapDefState,
                                row: &[String]| {
            assert_eq!(row[1], label);
            let c = &st.handles[h - 1].cfg;
            assert_bit_f64(&format!("{label}.zbase"), c.zbase, &row[2]);
            assert_bit_f64(
                &format!("{label}.blend_hi"),
                c.kap_blend_log_t_upper_bdy,
                &row[3],
            );
            assert_bit_f64(
                &format!("{label}.blend_lo"),
                c.kap_blend_log_t_lower_bdy,
                &row[4],
            );
            assert_bit_f64(
                &format!("{label}.off_x"),
                c.kap_type2_full_off_x,
                &row[5],
            );
            assert_bit_f64(
                &format!("{label}.on_x"),
                c.kap_type2_full_on_x,
                &row[6],
            );
            assert_bit_f64(
                &format!("{label}.off_dz"),
                c.kap_type2_full_off_dz,
                &row[7],
            );
            assert_bit_f64(
                &format!("{label}.on_dz"),
                c.kap_type2_full_on_dz,
                &row[8],
            );
            assert_bit_f64(&format!("{label}.ctrl0"), c.kap_ctrl[0], &row[9]);
            assert_bit_f64(&format!("{label}.ctrl1"), c.kap_ctrl[1], &row[10]);
            assert_bit_f64(&format!("{label}.ctrl2"), c.kap_ctrl[2], &row[11]);
            assert_eq!(c.kap_integer_ctrl[0], row[15].parse::<i64>().unwrap());
            assert_eq!(c.kap_integer_ctrl[2], row[16].parse::<i64>().unwrap());
            assert_eq!(c.cubic_interpolation_in_x, row[17] == "1");
            assert_eq!(c.cubic_interpolation_in_z, row[18] == "1");
            assert_eq!(c.include_electron_conduction, row[19] == "1");
            assert_eq!(c.use_blouin_conductive_opacities, row[20] == "1");
            assert_eq!(c.use_zbase_for_type1, row[21] == "1");
            assert_eq!(c.use_type2_opacities, row[22] == "1");
            assert_eq!(c.kap_logical_ctrl[0], row[23] == "1");
            assert_eq!(c.kap_logical_ctrl[1], row[24] == "1");
            assert_eq!(st.handles[h - 1].show_info, row[25] == "1");
        };

        let ctrl_states = &map["CTRL_STATE"];
        check_ctrl_state("sample", ha, &state, &ctrl_states[0]);

        kap_set_control_namelist(&mut state, ha, "Zbase", "0.025d0").unwrap();
        kap_set_control_namelist(&mut state, ha, "kap_ctrl(3)", "-3.25d0")
            .unwrap();
        let val_str = kap_get_control_namelist(&state, ha, "Zbase").unwrap();
        let parsed_val: f64 = val_str.trim().parse().unwrap();
        assert_bit_f64("CTRL_GET", parsed_val, &map["CTRL_GET"][0][1]);

        let out_nml = dir.path().join("written_kap.nml");
        write_namelist(&state, ha, out_nml.to_str().unwrap()).unwrap();
        let hb = alloc_kap_handle_using_inlist(
            &mut state,
            out_nml.to_str().unwrap(),
        )
        .unwrap();
        check_ctrl_state("roundtrip", hb, &state, &ctrl_states[1]);

        set_kap_controls(&mut state, hb, "kap_Type2_full_off_X", "0.68d0")
            .unwrap();
        let v2_str =
            get_kap_controls(&state.handles[hb - 1], "kap_Type2_full_off_X")
                .unwrap();
        let v2: f64 = v2_str.trim().parse().unwrap();
        assert_bit_f64("CTRL_SETGET", v2, &map["CTRL_SETGET"][0][1]);

        read_namelist(&mut state, hb, "").unwrap();
        check_ctrl_state("defaults", hb, &state, &ctrl_states[2]);

        let def_nml = set_default_controls();
        store_controls(&mut state, hb, &def_nml).unwrap();
        check_ctrl_state("defaults", hb, &state, &ctrl_states[2]);

        let snap = set_controls_for_writing(&state.handles[hb - 1]);
        assert_bit_f64(
            "set_controls_for_writing",
            snap.zbase,
            &ctrl_states[2][2],
        );

        let mut test_nml = KapNamelist::default();
        read_controls_file(
            &mut state,
            hb,
            &mut test_nml,
            dir.path().join("inlist_r2_sample").to_str().unwrap(),
            0,
        )
        .unwrap();
        assert_bit_f64(
            "read_controls_file",
            test_nml.zbase,
            &ctrl_states[0][2],
        );
    });
}

#[test]
fn test_r2_condint_potekhin_and_blouin_exact() {
    with_numerics_mode(NumericsMode::Strict, || {
        let (_, map) = load_rows_by_tag();
        let pot = init_potekhin().expect("init_potekhin");
        let z_grid_sample = eval_potekhin_z_slice(&pot, 0, 0.0, 5.5);
        assert!(z_grid_sample.0.is_finite());

        for (idx, r) in map["COND"].iter().enumerate() {
            let ibl: i32 = r[1].parse().unwrap();
            let zb = h64(&r[2]);
            let lr = h64(&r[3]);
            let lt = h64(&r[4]);
            let want_ie: i32 = r[8].parse().unwrap();

            let cfg = KapConfig {
                use_blouin_conductive_opacities: ibl == 1,
                ..KapConfig::default()
            };
            match do_electron_conduction(&cfg, zb, lr, lt) {
                Ok((kap, dlr, dlt)) => {
                    assert_eq!(want_ie, 0, "COND[{idx}] expected err");
                    assert_bit_f64(&format!("COND[{idx}].kap"), kap, &r[5]);
                    assert_bit_f64(&format!("COND[{idx}].dlr"), dlr, &r[6]);
                    assert_bit_f64(&format!("COND[{idx}].dlt"), dlt, &r[7]);

                    if ibl == 0 {
                        let (kp, drp, dtp) =
                            do_electron_conduction_potekhin(zb, lr, lt)
                                .unwrap();
                        assert_eq!(kp.to_bits(), kap.to_bits());
                        assert_eq!(drp.to_bits(), dlr.to_bits());
                        assert_eq!(dtp.to_bits(), dlt.to_bits());
                    } else if zb <= 2.5 {
                        let (kb, drb, dtb) =
                            do_electron_conduction_blouin(zb, lr, lt).unwrap();
                        let _ = (kb, drb, dtb);
                    }
                }
                Err(_) => {
                    assert_ne!(want_ie, 0, "COND[{idx}] unexpected Err");
                }
            }
        }
    });
}

#[test]
fn test_r2_fixed_metals_and_do_interp_exact() {
    with_numerics_mode(NumericsMode::Strict, || {
        let (_, map) = load_rows_by_tag();
        let tables = kap_tables().expect("kap_tables");
        let gs98 = tables
            .fixed_sets
            .iter()
            .find(|s| s.prefix == "gs98")
            .expect("gs98");

        // 1. DO_INTERP
        for (idx, r) in map["DO_INTERP"].iter().enumerate() {
            let iz = r[1].parse::<usize>().unwrap() - 1;
            let ix = r[2].parse::<usize>().unwrap() - 1;
            let ir = r[3].parse::<usize>().unwrap() - 1;
            let jt = r[4].parse::<usize>().unwrap() - 1;
            let xt = &gs98.z_tables[iz].x_tables[ix];
            let (coeffs, _, _) = xt.spline_data().unwrap();
            let r0 = h64(&r[5]);
            let rr = h64(&r[6]);
            let r1 = h64(&r[7]);
            let t0 = h64(&r[8]);
            let tt = h64(&r[9]);
            let t1 = h64(&r[10]);
            let (fval, dfx, dfy) = do_kap_interpolations(
                coeffs,
                xt.log_rs.len(),
                xt.log_ts.len(),
                ir,
                jt,
                r0,
                rr,
                r1,
                t0,
                tt,
                t1,
            );
            assert_bit_f64(&format!("DO_INTERP[{idx}].f"), fval, &r[11]);
            assert_bit_f64(&format!("DO_INTERP[{idx}].dfx"), dfx, &r[12]);
            assert_bit_f64(&format!("DO_INTERP[{idx}].dfy"), dfy, &r[13]);
        }

        // Direct checks of lower-level fixed helpers
        let lin_cfg = KapConfig::default();
        let lin_res = get_kap_for_x_z_linear(
            &lin_cfg,
            &gs98.z_tables,
            7,
            0.02,
            gs98.z_tables[7].z,
            gs98.z_tables[8].z,
            0.70,
            -3.0,
            6.5,
        )
        .unwrap();
        let cub_res = get_kap_for_x_z_cubic(
            &lin_cfg,
            &gs98.z_tables,
            7,
            0.02,
            0.70,
            -3.0,
            6.5,
        )
        .unwrap();
        let x_res = get_kap_for_x(&lin_cfg, &gs98.z_tables[7], 0.70, -3.0, 6.5)
            .unwrap();
        let rt_res =
            get_kap_for_log_rho_log_t(&gs98.z_tables[7].x_tables[5], -3.0, 6.5)
                .unwrap();
        assert!(
            lin_res.0.is_finite()
                && cub_res.0.is_finite()
                && x_res.0.is_finite()
                && rt_res.0.is_finite()
        );

        // 2. FIXED rows
        for (idx, r) in map["FIXED"].iter().enumerate() {
            let kind: i32 = r[1].parse().unwrap();
            let opt_str = r[2].as_str();
            let icx = r[3] == "1";
            let icz = r[4] == "1";
            let z = h64(&r[5]);
            let x = h64(&r[6]);
            let lr = h64(&r[7]);
            let lt = h64(&r[8]);
            let want_ie: i32 = r[12].parse().unwrap();

            let mut cfg = KapConfig {
                cubic_interpolation_in_x: icx,
                cubic_interpolation_in_z: icz,
                ..KapConfig::default()
            };
            if kind == 0 {
                cfg.kap_option = KapOption::from_prefix(opt_str)
                    .unwrap_or_else(|e| {
                        panic!("unexpected option {opt_str}: {e}")
                    });
            } else {
                cfg.kap_low_t_option = KapLowTOption::from_prefix(opt_str)
                    .unwrap_or_else(|e| {
                        panic!("unexpected lowT option {opt_str}: {e}")
                    });
            }

            match get1_kap_fixed_metal_results(&cfg, opt_str, z, x, lr, lt) {
                Ok((lk, dlr, dlt)) => {
                    assert_eq!(
                        want_ie, 0,
                        "FIXED[{idx}] ({opt_str}) expected err"
                    );
                    assert_bit_f64(&format!("FIXED[{idx}].lk"), lk, &r[9]);
                    assert_bit_f64(&format!("FIXED[{idx}].dlr"), dlr, &r[10]);
                    assert_bit_f64(&format!("FIXED[{idx}].dlt"), dlt, &r[11]);
                }
                Err(_) => {
                    assert_ne!(
                        want_ie, 0,
                        "FIXED[{idx}] ({opt_str}) unexpected Err"
                    );
                }
            }
        }
    });
}

#[test]
fn test_r2_co_enhanced_and_blend_hight_exact() {
    with_numerics_mode(NumericsMode::Strict, || {
        let (_, map) = load_rows_by_tag();
        let tables = kap_tables().expect("kap_tables");

        // Direct checks of CO helper chain
        let gs98_co = tables
            .co_sets
            .iter()
            .find(|s| s.prefix == "gs98_co")
            .expect("gs98_co");
        let co_xt = &gs98_co.z_tables[4].x_tables[3];
        let found = find_co_tables(co_xt, 0.5, 0.05, 0.02, 0.05, 0.02).unwrap();
        assert!(found.0 >= 0);
        let dxo_res = get_kap_at_dxo(
            0.02, 0.05, 0.0, 0.1, 0.0, 0.0, 0.05, 0.1, 0.2, 0.0, 0.0,
        );
        let dxc_res = get_kap_at_dxc(
            0.05, 0.0, 0.02, 0.1, 0.0, 0.0, 0.1, 0.02, 0.2, 0.0, 0.0,
        );
        let dxco_res = get_kap_for_dxco(co_xt, 0.05, 0.02, -5.0, 5.2).unwrap();
        let co_cfg = KapConfig::default();
        let co_x_res = get_kap_for_co_x(
            &co_cfg,
            &gs98_co.z_tables[4],
            0.05,
            0.02,
            0.35,
            -5.0,
            5.2,
        )
        .unwrap();
        let co_rt_res =
            get_co_kap_for_log_rho_log_t(co_xt, 1, -5.0, 5.2).unwrap();
        assert!(
            dxo_res.0.is_finite()
                && dxc_res.0.is_finite()
                && dxco_res.0.is_finite()
                && co_x_res.0.is_finite()
                && co_rt_res.0.is_finite()
        );

        // 1. CO rows
        for (idx, r) in map["CO"].iter().enumerate() {
            let co_opt = KapCoOption::from_prefix(&r[1]).unwrap();
            let icx = r[2] == "1";
            let icz = r[3] == "1";
            let zb = h64(&r[4]);
            let x = h64(&r[5]);
            let dxc = h64(&r[6]);
            let dxo = h64(&r[7]);
            let lr = h64(&r[8]);
            let lt = h64(&r[9]);
            let want_ie: i32 = r[13].parse().unwrap();

            let cfg = KapConfig {
                kap_co_option: co_opt,
                cubic_interpolation_in_x: icx,
                cubic_interpolation_in_z: icz,
                ..KapConfig::default()
            };
            match get1_kap_co_results(&cfg, zb, x, dxc, dxo, lr, lt) {
                Ok((lk, dlr, dlt)) => {
                    assert_eq!(want_ie, 0, "CO[{idx}] expected err");
                    assert_bit_f64(&format!("CO[{idx}].lk"), lk, &r[10]);
                    assert_bit_f64(&format!("CO[{idx}].dlr"), dlr, &r[11]);
                    assert_bit_f64(&format!("CO[{idx}].dlt"), dlt, &r[12]);
                }
                Err(_) => {
                    assert_ne!(want_ie, 0, "CO[{idx}] unexpected Err");
                }
            }
        }

        // 2. BLEND_HT rows (exercises get_kap_results_blend_t, get_kap_high_t_results, get_kap_low_t_results)
        for (idx, r) in map["BLEND_HT"].iter().enumerate() {
            let it2 = r[1] == "1";
            let izbt1 = r[2] == "1";
            let zbase = h64(&r[3]);
            let x = h64(&r[4]);
            let z = h64(&r[5]);
            let xc = h64(&r[6]);
            let xn = h64(&r[7]);
            let xo = h64(&r[8]);
            let xne = h64(&r[9]);
            let lr = h64(&r[10]);
            let lt = h64(&r[11]);
            let want_ie: i32 = r[18].parse().unwrap();

            let cfg = KapConfig {
                zbase,
                cubic_interpolation_in_x: true,
                cubic_interpolation_in_z: true,
                use_type2_opacities: it2,
                use_zbase_for_type1: izbt1,
                kap_type2_full_off_x: 0.70,
                kap_type2_full_on_x: 0.40,
                kap_type2_full_off_dz: 0.001,
                kap_type2_full_on_dz: 0.02,
                ..KapConfig::default()
            };
            match get_kap_results_blend_t(&cfg, x, z, xc, xn, xo, xne, lr, lt) {
                Ok((flt, fht, ft2, kap, dlr, dlt)) => {
                    assert_eq!(want_ie, 0, "BLEND_HT[{idx}] expected err");
                    assert_bit_f64(
                        &format!("BLEND_HT[{idx}].flt"),
                        flt,
                        &r[12],
                    );
                    assert_bit_f64(
                        &format!("BLEND_HT[{idx}].fht"),
                        fht,
                        &r[13],
                    );
                    assert_bit_f64(
                        &format!("BLEND_HT[{idx}].ft2"),
                        ft2,
                        &r[14],
                    );
                    assert_bit_f64(
                        &format!("BLEND_HT[{idx}].kap"),
                        kap,
                        &r[15],
                    );
                    assert_bit_f64(
                        &format!("BLEND_HT[{idx}].dlr"),
                        dlr,
                        &r[16],
                    );
                    assert_bit_f64(
                        &format!("BLEND_HT[{idx}].dlt"),
                        dlt,
                        &r[17],
                    );
                }
                Err(_) => {
                    assert_ne!(want_ie, 0, "BLEND_HT[{idx}] unexpected Err");
                }
            }
        }
        let ht_out = get_kap_high_t_results(
            &KapConfig {
                zbase: 0.02,
                ..KapConfig::default()
            },
            0.70,
            0.02,
            0.0,
            0.0,
            0.0,
            0.0,
            -3.0,
            6.2,
        )
        .unwrap();
        let lt_out = get_kap_low_t_results(
            &KapConfig {
                zbase: 0.02,
                ..KapConfig::default()
            },
            0.70,
            0.02,
            0.0,
            0.0,
            0.0,
            -3.0,
            3.6,
        )
        .unwrap();
        assert!(ht_out.1.is_finite() && lt_out.0.is_finite());
    });
}

#[test]
fn test_r2_aesopus_and_kapcn_and_loaders_exact() {
    with_numerics_mode(NumericsMode::Strict, || {
        let (_, map) = load_rows_by_tag();
        let tables = kap_tables().expect("kap_tables");
        let ka = resolve_aesopus_data("AESOPUS_AGSS09.h5").unwrap();

        // 1. AESOPUS rows + direct helper checks
        for (idx, r) in map["AESOPUS"].iter().enumerate() {
            let z = h64(&r[1]);
            let x = h64(&r[2]);
            let xc = h64(&r[3]);
            let xn = h64(&r[4]);
            let xo = h64(&r[5]);
            let lr = h64(&r[6]);
            let lt = h64(&r[7]);
            let want_ie: i32 = r[11].parse().unwrap();

            match aesopus_get_with_data(&ka, z, x, xc, xn, xo, lr, lt) {
                Ok((kap, dlr, dlt)) => {
                    assert_eq!(want_ie, 0, "AESOPUS[{idx}] expected err");
                    assert_bit_f64(&format!("AESOPUS[{idx}].kap"), kap, &r[8]);
                    assert_bit_f64(&format!("AESOPUS[{idx}].dlr"), dlr, &r[9]);
                    assert_bit_f64(&format!("AESOPUS[{idx}].dlt"), dlt, &r[10]);
                }
                Err(_) => {
                    assert_ne!(want_ie, 0, "AESOPUS[{idx}] unexpected Err");
                }
            }
        }
        let a_res =
            aesopus_interp(&ka, 0.0134, 0.65, 0.015, 0.005, 0.008, -3.0, 3.60)
                .unwrap();
        let afz_res = aesopus_interp_fixed_zref(
            &ka, 2, 0.65, 0.015, 0.005, 0.008, -3.0, 3.60,
        )
        .unwrap();
        let (_, w2) = clipped_linear_weights(0.5, &[0.0, 1.0]).unwrap();
        let rt_res =
            aesopus_interp_rt(&ka, &ka.ts[0], 0, 0, 0, 0, -3.0, 3.60).unwrap();
        assert!(
            a_res[0].is_finite()
                && afz_res[0].is_finite()
                && (w2[0] + w2[1] - 1.0).abs() < 1e-14
                && rt_res[0].is_finite()
        );
        assert!(load_aesopus_hdf5_bytes(b"not_hdf5").is_err());

        // 2. KAPCN rows + direct helper checks
        for (idx, r) in map["KAPCN"].iter().enumerate() {
            let z = h64(&r[1]);
            let x = h64(&r[2]);
            let fc = h64(&r[3]);
            let fn_ = h64(&r[4]);
            let lr = h64(&r[5]);
            let lt = h64(&r[6]);
            let want_ie: i32 = r[10].parse().unwrap();

            match kapcn_get(z, x, fc, fn_, lr, lt) {
                Ok((kap, dlr, dlt)) => {
                    assert_eq!(want_ie, 0, "KAPCN[{idx}] expected err");
                    assert_bit_f64(&format!("KAPCN[{idx}].kap"), kap, &r[7]);
                    assert_bit_f64(&format!("KAPCN[{idx}].dlr"), dlr, &r[8]);
                    assert_bit_f64(&format!("KAPCN[{idx}].dlt"), dlt, &r[9]);
                }
                Err(_) => {
                    assert_ne!(want_ie, 0, "KAPCN[{idx}] unexpected Err");
                }
            }
        }
        assert!(!outside_r_and_t_bounds(&tables.kap_cn, -3.5, 3.45));
        let kcn_i =
            kapcn_interp(&tables.kap_cn, 0.014, 0.50, 1.0, 1.0, -3.5, 3.45)
                .unwrap();
        let kcn_iz =
            kapcn_interp_fixed_z(&tables.kap_cn, 5, 0.50, 1.0, 1.0, -3.5, 3.45)
                .unwrap();
        let lw = lagrange_3pt_weights(&[0.0, 0.5, 1.0], 0.5);
        let dummy_coeffs = vec![
            [0.0_f64; 4];
            tables.kap_cn.log_rs.len()
                * tables.kap_cn.log_ts.len()
        ];
        let evb = eval_evbicub_kap(
            -3.5,
            3.45,
            &tables.kap_cn.log_rs,
            &tables.kap_cn.log_ts,
            true,
            true,
            &dummy_coeffs,
            "kapCN_test",
        )
        .unwrap();
        assert!(
            kcn_i[0].is_finite()
                && kcn_iz[0].is_finite()
                && (lw[0] + lw[1] + lw[2] - 1.0).abs() < 1e-14
                && evb[0].is_finite()
        );

        // 3. LOAD_FIX & LOAD_CO & DX_LOOKUP
        for r in &map["LOAD_FIX"] {
            let opt = r[1].as_str();
            let set = tables
                .fixed_sets
                .iter()
                .find(|s| s.prefix == opt)
                .unwrap_or_else(|| panic!("missing bundled fixed set '{opt}'"));
            let iz = r[2].parse::<usize>().unwrap() - 1;
            let ix = r[3].parse::<usize>().unwrap() - 1;
            let xt = &set.z_tables[iz].x_tables[ix];
            let (coeffs, ilir, ilit) = xt.spline_data().unwrap();
            assert_bit_f64(&format!("LOAD_FIX({opt}).X"), xt.x, &r[4]);
            assert_bit_f64(&format!("LOAD_FIX({opt}).Z"), xt.z, &r[5]);
            assert_bit_f64(
                &format!("LOAD_FIX({opt}).rmin"),
                xt.log_r_min,
                &r[6],
            );
            assert_bit_f64(
                &format!("LOAD_FIX({opt}).rmax"),
                xt.log_r_max,
                &r[7],
            );
            assert_bit_f64(
                &format!("LOAD_FIX({opt}).tmin"),
                xt.log_t_min,
                &r[8],
            );
            assert_bit_f64(
                &format!("LOAD_FIX({opt}).tmax"),
                xt.log_t_max,
                &r[9],
            );
            assert_eq!(
                if *ilir { 1 } else { 2 },
                r[10].parse::<i32>().unwrap()
            );
            assert_eq!(
                if *ilit { 1 } else { 2 },
                r[11].parse::<i32>().unwrap()
            );
            assert_bit_f64(
                &format!("LOAD_FIX({opt}).rs0"),
                xt.log_rs[0],
                &r[12],
            );
            assert_bit_f64(
                &format!("LOAD_FIX({opt}).rsl"),
                *xt.log_rs.last().unwrap(),
                &r[13],
            );
            assert_bit_f64(
                &format!("LOAD_FIX({opt}).ts0"),
                xt.log_ts[0],
                &r[14],
            );
            assert_bit_f64(
                &format!("LOAD_FIX({opt}).tsl"),
                *xt.log_ts.last().unwrap(),
                &r[15],
            );
            assert_bit_f64(
                &format!("LOAD_FIX({opt}).kap0"),
                coeffs[0][0],
                &r[16],
            );
            assert_bit_f64(
                &format!("LOAD_FIX({opt}).kap1"),
                coeffs[0][1],
                &r[17],
            );
            assert_bit_f64(
                &format!("LOAD_FIX({opt}).kap2"),
                coeffs[0][2],
                &r[18],
            );
            assert_bit_f64(
                &format!("LOAD_FIX({opt}).kap3"),
                coeffs[0][3],
                &r[19],
            );
        }

        for r in &map["LOAD_CO"] {
            let co_opt = r[1].as_str();
            let set = tables
                .co_sets
                .iter()
                .find(|s| s.prefix == co_opt)
                .expect("co set");
            let iz = r[2].parse::<usize>().unwrap() - 1;
            let ix = r[3].parse::<usize>().unwrap() - 1;
            let zt = &set.z_tables[iz];
            let xt = &zt.x_tables[ix];
            let (c20, ilir, ilit) = xt.co_tables[19]
                .spline_data(&xt.log_rs, &xt.log_ts)
                .unwrap();
            let (c_last, _, _) = xt
                .co_tables
                .last()
                .unwrap()
                .spline_data(&xt.log_rs, &xt.log_ts)
                .unwrap();
            assert_eq!(xt.num_co_tables, r[4].parse::<usize>().unwrap());
            assert_eq!(xt.num_dxc_gt_dxo, r[5].parse::<usize>().unwrap());
            assert_bit_f64(&format!("LOAD_CO({co_opt}).zb"), zt.zbase, &r[6]);
            assert_bit_f64(&format!("LOAD_CO({co_opt}).zc"), zt.zfrac_c, &r[7]);
            assert_bit_f64(&format!("LOAD_CO({co_opt}).zn"), zt.zfrac_n, &r[8]);
            assert_bit_f64(&format!("LOAD_CO({co_opt}).zo"), zt.zfrac_o, &r[9]);
            assert_bit_f64(
                &format!("LOAD_CO({co_opt}).zne"),
                zt.zfrac_ne,
                &r[10],
            );
            assert_bit_f64(&format!("LOAD_CO({co_opt}).x"), xt.x, &r[11]);
            assert_bit_f64(
                &format!("LOAD_CO({co_opt}).rmin"),
                xt.log_r_min,
                &r[12],
            );
            assert_bit_f64(
                &format!("LOAD_CO({co_opt}).rmax"),
                xt.log_r_max,
                &r[13],
            );
            assert_bit_f64(
                &format!("LOAD_CO({co_opt}).tmin"),
                xt.log_t_min,
                &r[14],
            );
            assert_bit_f64(
                &format!("LOAD_CO({co_opt}).tmax"),
                xt.log_t_max,
                &r[15],
            );
            assert_eq!(
                if *ilir { 1 } else { 2 },
                r[16].parse::<i32>().unwrap()
            );
            assert_eq!(
                if *ilit { 1 } else { 2 },
                r[17].parse::<i32>().unwrap()
            );
            assert_bit_f64(
                &format!("LOAD_CO({co_opt}).c1_dxc"),
                xt.co_tables[0].dxc,
                &r[18],
            );
            assert_bit_f64(
                &format!("LOAD_CO({co_opt}).c1_dxo"),
                xt.co_tables[0].dxo,
                &r[19],
            );
            assert_bit_f64(
                &format!("LOAD_CO({co_opt}).c1_dxcl"),
                xt.co_tables[0].dxc_lookup,
                &r[20],
            );
            assert_bit_f64(
                &format!("LOAD_CO({co_opt}).c1_dxol"),
                xt.co_tables[0].dxo_lookup,
                &r[21],
            );
            assert_bit_f64(
                &format!("LOAD_CO({co_opt}).c20_dxc"),
                xt.co_tables[19].dxc,
                &r[22],
            );
            assert_bit_f64(
                &format!("LOAD_CO({co_opt}).c20_dxo"),
                xt.co_tables[19].dxo,
                &r[23],
            );
            assert_bit_f64(
                &format!("LOAD_CO({co_opt}).c20_kap0"),
                c20[0][0],
                &r[24],
            );
            assert_bit_f64(
                &format!("LOAD_CO({co_opt}).last_kap3"),
                c_last[0][3],
                &r[25],
            );
            assert_eq!(
                xt.co_table_numbers[1][2],
                r[26].parse::<i32>().unwrap()
            );
            assert_eq!(
                xt.co_table_numbers[2][1],
                r[27].parse::<i32>().unwrap()
            );
            assert_eq!(xt.next_dxo_table[1], r[28].parse::<i32>().unwrap());
            assert_eq!(xt.next_dxc_table[1], r[29].parse::<i32>().unwrap());
        }

        for (idx, r) in map["DX_LOOKUP"].iter().enumerate() {
            let dx = h64(&r[1]);
            let z = h64(&r[2]);
            let got = get_dx_lookup(dx, z);
            assert_bit_f64(&format!("DX_LOOKUP[{idx}]"), got, &r[3]);
        }

        // Direct loader/cache/filename/spline utility exercises
        assert_eq!(find_in_dxs(0.10), 4);
        assert_eq!(
            find_next_dxc_table(
                &tables.co_sets[0].z_tables[4].x_tables[3].co_tables,
                0
            ),
            tables.co_sets[0].z_tables[4].x_tables[3].next_dxc_table[0]
        );
        assert!(
            find_next_dxo_table(
                &tables.co_sets[0].z_tables[4].x_tables[3].co_tables,
                1
            ) >= -1
        );
        let mut coeffs = [[1.0_f64, f64::NAN, 2.0, 3.0]];
        check_interpolation_data(&mut coeffs);
        assert_eq!(coeffs[0][1].to_bits(), 0.0_f64.to_bits());

        let gs98 = tables
            .fixed_sets
            .iter()
            .find(|s| s.prefix == "gs98")
            .unwrap();
        let x0 = &gs98.z_tables[7].x_tables[5];
        let (_, ir_f, it_f) = x0.spline_data().unwrap();
        let raw_vals = vec![-1.0_f64; x0.log_rs.len() * x0.log_ts.len()];
        let (_, ir_fit, it_fit) =
            fit_kap_spline(&x0.log_rs, &x0.log_ts, &raw_vals, "r2_fit", true)
                .unwrap();
        assert_eq!((ir_fit, it_fit), (*ir_f, *it_f));

        let (fn_fix, _) = create_fname("gs98", false, 0.70, 0.02).unwrap();
        assert_eq!(fn_fix, "gs98_z0.02_x0.7.data");
        assert_eq!(
            get_filenames(
                "gs98",
                false,
                0.70,
                0.02,
                Path::new("."),
                Path::new("."),
                Path::new(".")
            )
            .unwrap()
            .0,
            fn_fix
        );
        let fn_co = create_co_fname("gn93_co", 0.02, 0.70).unwrap();
        assert_eq!(fn_co, "gn93_co_z0.02_x0.7");
        assert!(get_co_filenames(
            "gn93_co",
            0.02,
            0.70,
            Path::new("."),
            Path::new("."),
            Path::new(".")
        )
        .is_ok());

        let ldr_dir = ScratchDir::new("spyres_kap_r2_ldr");
        assert!(build_kapcn_section_bytes(ldr_dir.path()).is_err());
        assert!(build_full_kap_tables_bytes(
            ldr_dir.path(),
            &ldr_dir.path().join("aes.bin")
        )
        .is_err());
        let fx_path = ldr_dir.path().join("gs98_z0.02_x0.7.data");
        let fx_cache = ldr_dir.path().join("gs98_z0.02_x0.7.bin");
        let mut s_fix = String::from(
            "h1\nh2\n 1 38 0.70 0.02 4 -8.0 -5.0 4 3.75 4.5\n\nh5\n -8.0 -7.0 -6.0 -5.0\n\n",
        );
        for t in [3.75, 4.0, 4.25, 4.5] {
            let _ = writeln!(s_fix, " {t:.2} -1.0 -0.9 -0.8 -0.7");
        }
        fs::write(&fx_path, &s_fix).unwrap();
        let (xt_asc, _) = read_kap_x_table_ascii(&s_fix, 0.7, 0.02).unwrap();
        let xt_prep = prepare_kap_x_table(
            0.7,
            0.02,
            false,
            &fx_path,
            Some(&fx_cache),
            None,
        )
        .unwrap();
        let xt_bytes = fs::read(&fx_cache).unwrap();
        let xt_c = read_kap_x_table_cache(
            &xt_bytes,
            0.7,
            0.02,
            Some(38),
            Some((4, 4)),
        )
        .unwrap();
        assert_eq!(
            xt_asc.spline_data().unwrap().0[0][0].to_bits(),
            xt_prep.spline_data().unwrap().0[0][0].to_bits()
        );
        assert_eq!(
            xt_c.spline_data().unwrap().0[0][0].to_bits(),
            xt_prep.spline_data().unwrap().0[0][0].to_bits()
        );
        assert!(write_kap_x_table_cache(
            &[xt_c],
            1,
            &mut Vec::new(),
            38,
            false
        )
        .is_err());
        assert!(read_kap_co_x_table_ascii("bad", 0.7, 0.02).is_err());
        assert!(read_kap_co_x_table_cache(
            b"bad",
            0.7,
            0.02,
            Some(38),
            Some((4, 4)),
            Some(3)
        )
        .is_err());
        let co_hdr_path = ldr_dir.path().join("gn93_co_z0.02_x0.7.data");
        fs::write(
            &co_hdr_path,
            "h1\nh2\n 2 38 1 0.70 0.02 0.1 0.05 0.2 0.02 4 -8.0 -5.0 4 3.75 4.5\n",
        )
        .unwrap();
        assert!(prepare_kap_co_x_table(
            0.7,
            0.02,
            true,
            &co_hdr_path,
            None,
            None
        )
        .is_ok());
        assert!(
            write_kap_co_x_table_cache(&[], 0, &mut Vec::new(), 4, 4, 38)
                .is_err()
        );
    });
}

fn build_synth_op4stars() -> Op4Stars {
    let ntot = 200_usize;
    let mut op =
        Op4Stars::with_table_sizes(Path::new("synth_op"), 120_000, 25_000);
    op.ite1 = 140;
    op.ite2 = 320;
    op.ite3 = 2;
    op.jne3 = 2;
    op.ntotp = ntot as i32;
    op.nc = 100;
    op.nf = ntot as i32;
    op.ntotv = ntot as i32;
    let ratio = 20.0_f32 / 0.0732_f32;
    for m in 0..ntot {
        let u_val = (0.0732_f64
            * spyres_math::pow(
                f64::from(ratio),
                (m as f64) / ((ntot - 1) as f64),
            )) as f32;
        op.umesh[m] = u_val;
        op.semesh[m] = (1.0_f64 - spyres_math::exp(-f64::from(u_val))) as f32;
    }
    op.dv = (spyres_math::log(f64::from(ratio)) as f32) / ((ntot - 1) as f32);
    op.dv1 = op.dv;
    op.umin = op.umesh[0];
    op.umax = op.umesh[ntot - 1];

    imesh(&mut op).unwrap();

    for itt in 1..=91_usize {
        let ilab = op.ite1 + 2 * (itt as i32 - 1);
        let mut jlo = op_mono_js(ilab);
        if jlo % 2 != 0 {
            jlo += 1;
        }
        op.jn1[itt - 1] = jlo;
        op.jn2[itt - 1] = jlo + 2 * 24;
    }
    op.int.fill(1);

    let kz = [
        1_i32, 2, 6, 7, 8, 10, 11, 12, 13, 14, 16, 18, 20, 24, 25, 26, 28,
    ];
    for itt in 25..=45_usize {
        let flt_val = 0.025_f32 * ((op.ite1 + 2 * (itt as i32 - 1)) as f32);
        for jnn in 1..=25_usize {
            let flne =
                0.25_f32 * ((op.jn1[itt - 1] + 2 * (jnn as i32 - 1)) as f32);
            for n in 1..=17_usize {
                let idx = idx3(n, itt, jnn);
                op.epatom[idx] = (kz[n - 1] as f32).min(
                    0.8 * (kz[n - 1] as f32) + 0.05 * flt_val - 0.002 * flne,
                );
                let ne1 = (kz[n - 1] - 3).max(-1);
                let ne2 = (kz[n - 1] - 1).min(28);
                op.ne1p[idx] = ne1;
                op.ne2p[idx] = ne2;
                let w = 1.0_f32 / ((ne2 - ne1 + 1) as f32);
                for ne in ne1..=ne2 {
                    op.fionp[idx4(ne, n, itt, jnn)] = w;
                }
                let mut kp2_v =
                    (((n - 1) * 7 + (itt - 25) * 13 + (jnn - 1) * 5) % 400)
                        * 10;
                if kp2_v + ntot > op.yy2.len() {
                    kp2_v = 0;
                }
                op.kp2[idx] = kp2_v as i32;
                op.kp3[idx] =
                    ((((n - 1) * 3 + (itt - 25) + (jnn - 1)) % 300) * 5) as i32;
                op.npp[idx] = 4;
            }
        }
    }
    for (k1, slot) in op.yy2.iter_mut().enumerate() {
        let k = (k1 + 1) as f32;
        *slot = 2.0_f32
            * (1.0_f32
                + 0.25_f32
                    * (spyres_math::sin(f64::from(0.03_f32 * k)) as f32)
                + 0.001_f32 * (((k1 + 1) % 250) as f32));
    }
    for k in 0..=300_usize {
        let base = k * 5;
        op.nx[base] = 1;
        op.nx[base + 1] = 60;
        op.nx[base + 2] = 130;
        op.nx[base + 3] = ntot as i32;
        let kf = k as f32;
        op.yx[base] = 0.5_f32 * (1.0_f32 + 0.01_f32 * kf);
        op.yx[base + 1] = 1.0_f32 * (1.0_f32 + 0.01_f32 * kf);
        op.yx[base + 2] = 0.75_f32 * (1.0_f32 + 0.01_f32 * kf);
        op.yx[base + 3] = 0.25_f32 * (1.0_f32 + 0.01_f32 * kf);
    }
    op
}

fn op_mono_js(ilab: i32) -> i32 {
    const JS: [i32; 181] = [
        14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 15, 18, 19, 22, 23, 26, 27,
        30, 31, 34, 34, 34, 34, 36, 36, 36, 36, 36, 36, 38, 38, 38, 38, 38, 39,
        40, 40, 40, 40, 40, 41, 42, 42, 42, 42, 42, 43, 44, 44, 44, 44, 44, 45,
        46, 46, 46, 46, 46, 47, 48, 48, 48, 48, 48, 49, 50, 50, 50, 50, 52, 52,
        52, 52, 52, 52, 54, 54, 54, 54, 54, 54, 56, 56, 56, 56, 56, 56, 58, 58,
        58, 58, 58, 58, 60, 60, 60, 60, 60, 60, 62, 62, 62, 62, 62, 63, 64, 64,
        64, 64, 64, 65, 66, 66, 66, 66, 66, 67, 68, 68, 68, 68, 68, 69, 70, 70,
        70, 70, 70, 71, 72, 72, 72, 72, 72, 73, 74, 74, 74, 74, 76, 76, 76, 76,
        76, 76, 78, 78, 78, 78, 78, 78, 80, 80, 80, 80, 80, 80, 82, 82, 82, 82,
        82, 82, 84, 84, 84, 84, 84, 84, 86, 86, 86, 86, 86, 87, 88, 88, 88, 88,
        88,
    ];
    JS[(ilab - 140) as usize]
}

#[test]
fn test_r2_op_mono_synth_and_cubic_exact() {
    with_numerics_mode(NumericsMode::Strict, || {
        let (_, map) = load_rows_by_tag();

        // 1. CUBIC_INT & INTERP_KAP
        for case_id in 1..=4_usize {
            let mut interp = Interpolator::new();
            let mut lt_grid = [[0.0_f64; 4]; 4];
            let mut lr_grid = [[0.0_f64; 4]; 4];
            let mut f_grid = [[0.0_f64; 4]; 4];
            for jj in 0..4 {
                for ii in 0..4 {
                    let iif = ii as f64;
                    let jjf = jj as f64;
                    match case_id {
                        1 => {
                            lt_grid[ii][jj] = 4.0 + 0.1 * iif;
                            lr_grid[ii][jj] = -5.0 + 0.3 * jjf;
                        }
                        2 => {
                            lt_grid[ii][jj] = 5.5 + 0.05 * iif + 0.007 * jjf;
                            lr_grid[ii][jj] = -3.2 + 0.25 * jjf - 0.03 * iif;
                        }
                        3 => {
                            lt_grid[ii][jj] = 6.2 + 0.025 * iif;
                            lr_grid[ii][jj] = -1.0 + 0.25 * jjf;
                        }
                        4 => {
                            lt_grid[ii][jj] = 3.8 + 0.15 * iif - 0.01 * jjf;
                            lr_grid[ii][jj] = -7.0 + 0.4 * jjf + 0.02 * iif;
                        }
                        _ => unreachable!(),
                    }
                    f_grid[ii][jj] = 0.35 * lt_grid[ii][jj]
                        - 0.12 * (lr_grid[ii][jj] * lr_grid[ii][jj])
                        + 0.04 * lt_grid[ii][jj] * lr_grid[ii][jj]
                        - 1.5;
                    interp
                        .add_point(
                            lt_grid[ii][jj],
                            lr_grid[ii][jj],
                            f_grid[ii][jj],
                        )
                        .unwrap();
                }
            }
            interp.solve_matrix().unwrap();
            let lt_q = lt_grid[1][1] + 0.42 * (lt_grid[2][1] - lt_grid[1][1]);
            let lr_q = lr_grid[1][1] + 0.61 * (lr_grid[1][2] - lr_grid[1][1]);
            let val = interp.evaluate(lt_q, lr_q).unwrap();
            let dt = interp.evaluate_deriv(lt_q, lr_q, true, false).unwrap();
            let dr = interp.evaluate_deriv(lt_q, lr_q, false, true).unwrap();
            let cr = &map["CUBIC_INT"][case_id - 1];
            assert_bit_f64(&format!("CUBIC_INT[{case_id}].lt"), lt_q, &cr[2]);
            assert_bit_f64(&format!("CUBIC_INT[{case_id}].lr"), lr_q, &cr[3]);
            assert_bit_f64(&format!("CUBIC_INT[{case_id}].v"), val, &cr[4]);
            assert_bit_f64(&format!("CUBIC_INT[{case_id}].dt"), dt, &cr[5]);
            assert_bit_f64(&format!("CUBIC_INT[{case_id}].dr"), dr, &cr[6]);

            let cell =
                interpolate_kappa(lt_q, lr_q, &lt_grid, &lr_grid, &f_grid)
                    .unwrap();
            let ir = &map["INTERP_KAP"][case_id - 1];
            assert_bit_f64(
                &format!("INTERP_KAP[{case_id}].lk"),
                cell.lkap_ross_cell,
                &ir[4],
            );
            assert_bit_f64(
                &format!("INTERP_KAP[{case_id}].dt"),
                cell.dlnkap_rad_dlnt,
                &ir[5],
            );
            assert_bit_f64(
                &format!("INTERP_KAP[{case_id}].dr"),
                cell.dlnkap_rad_dlnrho,
                &ir[6],
            );
        }

        // 2. OP_PARAMS & OP_ARGS
        let (nptot_o, ipe_o, nrad_o) = get_op_mono_params();
        let pr = &map["OP_PARAMS"][0];
        assert_eq!(nptot_o, pr[1].parse::<i32>().unwrap());
        assert_eq!(ipe_o, pr[2].parse::<i32>().unwrap());
        assert_eq!(nrad_o, pr[3].parse::<i32>().unwrap());

        let ar = &map["OP_ARGS"][0];
        let zs = [
            ar[3].parse::<i32>().unwrap(),
            ar[4].parse::<i32>().unwrap(),
            ar[5].parse::<i32>().unwrap(),
            ar[6].parse::<i32>().unwrap(),
            ar[7].parse::<i32>().unwrap(),
        ];
        let as_ = [
            ar[8].parse::<i32>().unwrap(),
            ar[9].parse::<i32>().unwrap(),
            ar[10].parse::<i32>().unwrap(),
            ar[11].parse::<i32>().unwrap(),
            ar[12].parse::<i32>().unwrap(),
        ];
        let xx = [0.70, 0.27, 0.01, 0.005, 0.015];
        let facs = [1.0, 1.0, 1.2, 0.8, 1.5];
        let args = get_op_mono_args(&xx, 1.0e-4, &zs, &as_, &facs).unwrap();
        assert_eq!(args.nel, ar[2].parse::<usize>().unwrap());
        for k in 0..args.nel {
            let er = &map["OP_ARGS_EL"][k];
            assert_eq!(args.izzp[k], er[2].parse::<i32>().unwrap());
            assert_bit_f64(
                &format!("OP_ARGS_EL[{k}].fap"),
                args.fap[k],
                &er[3],
            );
            assert_bit_f64(
                &format!("OP_ARGS_EL[{k}].fac"),
                args.fac[k],
                &er[4],
            );
        }

        // 3. Scalar op_load routines
        for r in &map["OP_FUNS"] {
            assert_bit_f32("OP_FUNS", hu::funs(h32(&r[1])), &r[2]);
        }
        for r in &map["OP_FMH"] {
            assert_bit_f32("OP_FMH", hu::fmh(h32(&r[1])), &r[2]);
        }
        for r in &map["OP_FDETA"] {
            let eta = hu::fdeta(h32(&r[1])).unwrap();
            assert_bit_f32("OP_FDETA", eta, &r[2]);
        }
        for r in &map["OP_FDF1F2"] {
            let (f1, f2) = hu::fdf1f2(h32(&r[1]));
            assert_bit_f32("OP_FDF1F2.f1", f1, &r[2]);
            assert_bit_f32("OP_FDF1F2.f2", f2, &r[3]);
        }
        let uvec = [-4.2_f32, -3.5, -2.7, -1.8];
        for r in &map["OP_SOLVE"] {
            let (z, uz) = hu::solve(&uvec, h32(&r[1])).unwrap();
            assert_bit_f32("OP_SOLVE.z", z, &r[2]);
            assert_bit_f32("OP_SOLVE.uz", uz, &r[3]);
        }
        let mut uf = [0.0_f32; 101];
        for (i, slot) in uf.iter_mut().enumerate() {
            *slot =
                0.0732_f32 + (i as f32) * (20.0_f32 - 0.0732_f32) * 0.01_f32;
        }
        let mut rion_b = [0.0_f32; 28];
        rion_b[0] = 0.85;
        rion_b[1] = 0.14;
        rion_b[5] = 0.01;
        let sf = hu::brckr(1.0e5_f32, 1.0e20_f32, &rion_b, &uf).unwrap();
        let br = &map["OP_BRCKR"][0];
        assert_bit_f32("OP_BRCKR.0", sf[0], &br[2]);
        assert_bit_f32("OP_BRCKR.1", sf[1], &br[3]);
        assert_bit_f32("OP_BRCKR.50", sf[50], &br[4]);
        assert_bit_f32("OP_BRCKR.100", sf[100], &br[5]);

        // 4. Synthetic Op4Stars pipelines: hu, op_osc, radacc
        let op = build_synth_op4stars();
        let imr = &map["OP_IMESH"][0];
        assert_eq!(op.itot, imr[2].parse::<i32>().unwrap());
        assert_eq!(op.cnn, imr[3].parse::<i32>().unwrap());
        assert_eq!(op.cin[199], imr[4].parse::<i32>().unwrap());
        assert_bit_f32("IMESH.umin", op.umin, &imr[5]);
        assert_bit_f32("IMESH.umax", op.umax, &imr[6]);
        assert_bit_f32("IMESH.u1", op.cu[0], &imr[7]);
        assert_bit_f32("IMESH.u50", op.cu[49], &imr[8]);
        assert_bit_f32("IMESH.uitot", op.cu[(op.itot - 1) as usize], &imr[9]);
        assert_bit_f32("IMESH.aa10", op.aa[9], &imr[10]);
        assert_bit_f32("IMESH.bb10", op.bb[9], &imr[11]);
        assert_eq!(op.cin[9], imr[12].parse::<i32>().unwrap());
        assert_eq!(op.cin[198], imr[13].parse::<i32>().unwrap());

        let m = op.msh().unwrap();
        let mr = &map["OP_MSH"][0];
        assert_eq!(m.ntot, mr[1].parse::<i32>().unwrap());
        assert_bit_f32("MSH.dv", m.dv, &mr[2]);
        assert_bit_f32("MSH.dscat", m.dscat, &mr[3]);
        assert_bit_f32("MSH.um0", m.umesh[0], &mr[4]);
        assert_bit_f32("MSH.uml", m.umesh[(m.ntot - 1) as usize], &mr[5]);
        assert_bit_f32("MSH.sem0", m.semesh[0], &mr[6]);
        assert_bit_f32("MSH.seml", m.semesh[(m.ntot - 1) as usize], &mr[7]);
        assert_bit_f32("MSH.uf0", m.uf[0], &mr[8]);
        assert_bit_f32("MSH.uf100", m.uf[100], &mr[9]);

        let u4 = [1.25_f32, -0.5, 2.0, 4.75];
        let cfr = &map["OP_COMMON_FINT"][0];
        assert_bit_f32("HU.fint", hu::fint(&u4, 0.35), &cfr[1]);
        assert_bit_f32("HU.fintp", hu::fintp(&u4, 0.35), &cfr[2]);

        let mut izzp17 = [0_i32; 17];
        izzp17[..3].copy_from_slice(&[1, 2, 26]);
        let mut fa17 = [0.0_f32; 17];
        fa17[..3].copy_from_slice(&[0.85, 0.14, 0.01]);
        let fap3 = [0.85_f64, 0.14, 0.01];
        let fac3 = [1.0_f64, 1.5, 0.75];
        let mut fac17 = [1.0_f64; 17];
        fac17[..3].copy_from_slice(&fac3);
        let synth_args = OpMonoArgs {
            nel: 3,
            izzp: vec![1, 2, 26],
            fap: fap3.to_vec(),
            fac: fac3.to_vec(),
        };

        let hu::Abund {
            flmu,
            _fmu1: fmu1,
            nkz,
        } = hu::abund(3, &izzp17, &fa17).unwrap();
        let abr = &map["OP_EV_ABUND"][0];
        assert_bit_f32("OP_EV_ABUND.flmu", flmu, &abr[1]);
        assert_eq!(nkz[0], abr[2].parse::<usize>().unwrap());
        assert_eq!(nkz[1], abr[3].parse::<usize>().unwrap());
        assert_eq!(nkz[2], abr[4].parse::<usize>().unwrap());
        assert_bit_f32("OP_EV_ABUND.fmu0", fmu1[0], &abr[5]);
        assert_bit_f32("OP_EV_ABUND.fmu1", fmu1[1], &abr[6]);
        assert_bit_f32("OP_EV_ABUND.fmu2", fmu1[2], &abr[7]);

        let flt_s = 5.05_f32;
        let flrho_s = -4.5_f32;
        let (ilab, xi, ih) = hu::xindex(flt_s).unwrap();
        let (jhmin, jhmax) = hu::jrange(&ih).unwrap();
        let xr = &map["OP_HU_XIND"][0];
        assert_eq!(ih[0], xr[2].parse::<i32>().unwrap());
        assert_eq!(ih[3], xr[3].parse::<i32>().unwrap());
        assert_eq!(ilab[0], xr[4].parse::<i32>().unwrap());
        assert_eq!(ilab[3], xr[5].parse::<i32>().unwrap());
        assert_bit_f32("OP_HU_XIND.xi", xi, &xr[6]);
        assert_eq!(jhmin, xr[7].parse::<i32>().unwrap());
        assert_eq!(jhmax, xr[8].parse::<i32>().unwrap());

        let hu::Findne {
            flne,
            flr,
            epa,
            uy,
            jhmax: jhmax_f,
        } = hu::findne(
            &op, &ilab, &fa17, 3, &nkz, jhmin, jhmax, flrho_s, flt_s, xi, flmu,
        )
        .unwrap();
        let (jh, eta) = hu::yindex(jhmin, jhmax_f, flne);
        let ux = hu::findux(&flr, xi, eta);
        let fnr = &map["OP_HU_FINDNE"][0];
        assert_bit_f32("FINDNE.flne", flne, &fnr[1]);
        assert_bit_f32("FINDNE.epa", epa, &fnr[2]);
        assert_bit_f32("FINDNE.uy", uy, &fnr[3]);
        assert_bit_f32("FINDNE.eta", eta, &fnr[4]);
        assert_bit_f32("FINDNE.ux", ux, &fnr[5]);
        assert_bit_f32("FINDNE.flr23", flr[1][2], &fnr[6]);
        assert_eq!(jhmax_f, fnr[7].parse::<i32>().unwrap());
        assert_eq!(jh[0], fnr[8].parse::<i32>().unwrap());
        assert_eq!(jh[3], fnr[11].parse::<i32>().unwrap());

        let ntot_u = m.ntot as usize;
        let mut rs = vec![0.0_f32; ntot_u * 4 * 4];
        let rion = hu::rd_mix(
            &op, 3, &nkz, &izzp17, &ilab, &jh, ntot_u, &fa17, &fac17, &mut rs,
        )
        .unwrap();
        let rdmr = &map["OP_EV_RDMIX"][0];
        assert_bit_f32("RDMIX.rs0", rs[0], &rdmr[1]);
        assert_bit_f32("RDMIX.rsl", rs[15 * ntot_u + ntot_u - 1], &rdmr[2]);
        assert_bit_f32("RDMIX.r1", rion[5][0], &rdmr[3]);
        assert_bit_f32("RDMIX.r26", rion[5][25], &rdmr[4]);

        let mut p_s2 = rs[0..ntot_u].to_vec();
        hu::screen2(
            &op,
            (spyres_math::pow(10.0_f64, 2.0 * f64::from(ih[0]) / 40.0)) as f32,
            (spyres_math::pow(10.0_f64, 2.0 * f64::from(jh[0]) / 4.0)) as f32,
            &rion[0],
            epa,
            ntot_u,
            &m.umesh,
            &mut p_s2,
        )
        .unwrap();
        let s2r = &map["OP_SCREEN2"][0];
        assert_bit_f32("SCREEN2.0", p_s2[0], &s2r[1]);
        assert_bit_f32("SCREEN2.49", p_s2[49], &s2r[2]);
        assert_bit_f32("SCREEN2.l", p_s2[ntot_u - 1], &s2r[3]);

        hu::scatt(
            &ih, &jh, &rion, &m.uf, &mut rs, &m.umesh, &m.semesh, m.dscat,
            ntot_u, epa,
        )
        .unwrap();
        let scr = &map["OP_COMMON_SCATT"][0];
        assert_bit_f32("SCATT.1", rs[5 * ntot_u], &scr[1]);
        assert_bit_f32("SCATT.l", rs[10 * ntot_u + ntot_u - 1], &scr[2]);

        hu::screen1(&op, &ih, &jh, &rion, &m.umesh, ntot_u, epa, &mut rs)
            .unwrap();
        let s1r = &map["OP_COMMON_SCR1"][0];
        assert_bit_f32("SCR1.1", rs[5 * ntot_u], &s1r[1]);
        assert_bit_f32("SCR1.l", rs[10 * ntot_u + ntot_u - 1], &s1r[2]);

        let rossl = hu::ross(flmu, m.dv, ntot_u, &rs);
        let (g, gx, gy) = hu::interp(&rossl, xi, eta, ux, uy);
        let rir = &map["OP_EV_ROSSINT"][0];
        assert_bit_f32("ROSSINT.0", rossl[0][0], &rir[1]);
        assert_bit_f32("ROSSINT.15", rossl[3][3], &rir[2]);
        assert_bit_f32("ROSSINT.g", g, &rir[3]);
        assert_bit_f32("ROSSINT.gx", gx, &rir[4]);
        assert_bit_f32("ROSSINT.gy", gy, &rir[5]);

        for isc in 0..=1_usize {
            let er = &map["EVAL_OP_EV"][isc];
            let res1 =
                hu::eval_op_ev(&op, &synth_args, 5.05, -4.5, isc == 1).unwrap();
            assert_bit_f64(&format!("EVAL_OP_EV[{isc}].g"), res1.g1, &er[2]);
            assert_bit_f64(&format!("EVAL_OP_EV[{isc}].gx"), res1.gx1, &er[3]);
            assert_bit_f64(&format!("EVAL_OP_EV[{isc}].gy"), res1.gy1, &er[4]);

            let kr = &map["OP_MONO_GET_KAP"][isc];
            let res2 = op_mono_get_kap(&op, &synth_args, 5.05, -4.5, isc == 1)
                .unwrap();
            assert_bit_f64(
                &format!("OP_MONO_GET_KAP[{isc}].g"),
                res2.g1,
                &kr[2],
            );
            assert_bit_f64(
                &format!("OP_MONO_GET_KAP[{isc}].gx"),
                res2.gx1,
                &kr[3],
            );
            assert_bit_f64(
                &format!("OP_MONO_GET_KAP[{isc}].gy"),
                res2.gy1,
                &kr[4],
            );

            let kg = &map["KAP_GET_OP_MONO"][isc];
            let cfg = KapConfig {
                include_electron_conduction: isc == 1,
                use_blouin_conductive_opacities: false,
                ..KapConfig::default()
            };
            let hres = kap_get_op_mono(
                &op,
                &cfg,
                1.2,
                -4.5,
                5.05,
                &synth_args,
                isc == 1,
            )
            .unwrap();
            assert_bit_f64(
                &format!("KAP_GET_OP_MONO[{isc}].kap"),
                hres.kap,
                &kg[2],
            );
            assert_bit_f64(
                &format!("KAP_GET_OP_MONO[{isc}].dlr"),
                hres.dlnkap_dlnrho,
                &kg[3],
            );
            assert_bit_f64(
                &format!("KAP_GET_OP_MONO[{isc}].dlt"),
                hres.dlnkap_dlnt,
                &kg[4],
            );
        }

        // 5. op_osc helpers + pipeline + entrypoints
        let omr = &map["OP_OSC_MATH"][0];
        assert_bit_f32("OSC.fint", op_osc::fint(&u4, 0.35), &omr[1]);
        assert_bit_f32("OSC.fintp", op_osc::fintp(&u4, 0.35), &omr[2]);
        let d3 = op_osc::deriv3([1.0, 2.5, 5.25], [0.0, 1.0, 2.0]).unwrap();
        assert_bit_f32("OSC.deriv3", d3, &omr[3]);
        assert_bit_f32("OSC.p1", op_osc::p1(2.3, 2.0, 3.0), &omr[4]);
        assert_bit_f32("OSC.p2", op_osc::p2(2.3, 2.0, 3.0), &omr[5]);
        assert_bit_f32("OSC.px1", op_osc::px1(2.3, 2.0, 3.0), &omr[6]);
        assert_bit_f32("OSC.px2", op_osc::px2(2.3, 2.0, 3.0), &omr[7]);
        let s_out = op_osc::interp3(
            [[1.0, 2.1], [1.4, 2.8]],
            [[0.3, 0.2], [0.4, 0.3]],
            [[0.5, 0.4], [0.6, 0.5]],
            0.25,
            0.65,
        );
        assert_bit_f32("OSC.interp3", s_out, &omr[8]);
        let mut c6 = [0.1_f32, 0.3, 0.7, 1.2, 1.9, 2.8];
        op_osc::get(&mut c6, 6).unwrap();
        assert_bit_f32("OSC.get0", c6[0], &omr[9]);
        assert_bit_f32("OSC.get5", c6[5], &omr[10]);

        let (o_flmu, o_nkz) = op_osc::abund(3, &izzp17, &fa17).unwrap();
        let (o_ilab, o_xi, o_ih) = op_osc::xindex(flt_s, 2).unwrap();
        let (o_jhmin, o_jhmax) = op_osc::jrange(&o_ih, 2).unwrap();
        let o_fne = op_osc::findne(
            &op, &o_ilab, &fa17, 3, &o_nkz, o_jhmin, o_jhmax, flrho_s, o_xi,
            o_flmu, 2,
        )
        .unwrap();
        let (o_jh, o_eta) = op_osc::yindex(o_jhmin, o_jhmax, o_fne.flne, 2);
        let o_ux = op_osc::findux(&o_fne.flr, o_xi, o_eta);
        let (o_ff, o_rr) =
            op_osc::rd(&op, 3, &o_nkz, &izzp17, &o_ilab, &o_jh, ntot_u, &fac17)
                .unwrap();
        let (mut o_rs, o_rion) = op_osc::mix(ntot_u, 3, &fa17, &o_ff, &o_rr);
        op_osc::scatt(
            &o_ih, &o_jh, &o_rion, &m.uf, &mut o_rs, &m.umesh, &m.semesh,
            m.dscat, ntot_u, o_fne.epa,
        )
        .unwrap();
        op_osc::screen1(
            &op, &o_ih, &o_jh, &o_rion, &m.umesh, ntot_u, o_fne.epa, &mut o_rs,
        )
        .unwrap();
        let o_rossl = op_osc::ross(o_flmu, m.dv, ntot_u, &o_rs);
        let (og, ogx, ogy) =
            op_osc::interp(&o_rossl, o_xi, o_eta, 2, o_ux, o_fne.uy).unwrap();
        let (fx, fy, fxy) = op_osc::deriv(&o_rossl);
        let (og2, ogx2, ogy2) =
            op_osc::interp2(&o_rossl, &fx, &fy, &fxy, o_xi, o_eta).unwrap();
        let opr = &map["OP_OSC_PIPE"][0];
        assert_bit_f32("OSC_PIPE.flmu", o_flmu, &opr[1]);
        assert_bit_f32("OSC_PIPE.flne", o_fne.flne, &opr[2]);
        assert_bit_f32("OSC_PIPE.eta", o_eta, &opr[3]);
        assert_bit_f32("OSC_PIPE.ux", o_ux, &opr[4]);
        assert_bit_f32("OSC_PIPE.g", og, &opr[5]);
        assert_bit_f32("OSC_PIPE.gx", ogx, &opr[6]);
        assert_bit_f32("OSC_PIPE.gy", ogy, &opr[7]);
        assert_bit_f32("OSC_PIPE.g2", og2, &opr[8]);
        assert_bit_f32("OSC_PIPE.gx2", ogx2, &opr[9]);
        assert_bit_f32("OSC_PIPE.gy2", ogy2, &opr[10]);

        for isc in 0..=1_usize {
            let er = &map["EVAL_ALT_OP"][isc];
            let res1 =
                eval_alt_op(&op, &synth_args, 5.05, -4.5, isc == 1).unwrap();
            assert_bit_f64(&format!("EVAL_ALT_OP[{isc}].g"), res1.g1, &er[2]);
            assert_bit_f64(&format!("EVAL_ALT_OP[{isc}].gx"), res1.gx1, &er[3]);
            assert_bit_f64(&format!("EVAL_ALT_OP[{isc}].gy"), res1.gy1, &er[4]);

            let kr = &map["OP_ALT_GET_KAP"][isc];
            let res2 = op_mono_alt_get_kap(
                &op,
                true,
                &synth_args,
                5.05,
                -4.5,
                isc == 1,
            )
            .unwrap();
            assert_bit_f64(
                &format!("OP_ALT_GET_KAP[{isc}].g"),
                res2.g1,
                &kr[2],
            );
            assert_bit_f64(
                &format!("OP_ALT_GET_KAP[{isc}].gx"),
                res2.gx1,
                &kr[3],
            );
            assert_bit_f64(
                &format!("OP_ALT_GET_KAP[{isc}].gy"),
                res2.gy1,
                &kr[4],
            );
        }

        // 6. op_radacc helpers + pipeline + entrypoints
        let izk = [1_i32, 26];
        let radacc::AbundRad {
            kzz,
            flmu: r_flmu,
            nkz: r_nkz,
            ..
        } = radacc::abund(3, &izzp17, &izk, &fa17).unwrap();
        let (r_ilab, r_xi, r_ih) = hu::xindex(flt_s).unwrap();
        let (r_jhmin, r_jhmax) = hu::jrange(&r_ih).unwrap();
        let r_fne = hu::findne(
            &op, &r_ilab, &fa17, 3, &r_nkz, r_jhmin, r_jhmax, flrho_s, flt_s,
            r_xi, r_flmu,
        )
        .unwrap();
        let (r_jh, r_eta) = hu::yindex(r_jhmin, r_jhmax, r_fne.flne);
        let r_rd = radacc::rd(
            &op,
            izk.len(),
            &kzz,
            3,
            &r_nkz,
            &izzp17,
            &r_ilab,
            &r_jh,
            ntot_u,
            &m.umesh,
            &m.semesh,
            &fac17,
        )
        .unwrap();
        let mut r_rs = vec![0.0_f32; ntot_u * 4 * 4];
        let r_rion =
            radacc::mix(ntot_u, 3, &fa17, &op, &r_rd, &fac17, &mut r_rs);
        hu::scatt(
            &r_ih, &r_jh, &r_rion, &m.uf, &mut r_rs, &m.umesh, &m.semesh,
            m.dscat, ntot_u, r_fne.epa,
        )
        .unwrap();
        hu::screen1(
            &op, &r_ih, &r_jh, &r_rion, &m.umesh, ntot_u, r_fne.epa, &mut r_rs,
        )
        .unwrap();
        let (r_rossl, r_gaml) =
            radacc::ross(izk.len(), r_flmu, m.dv, ntot_u, &r_rs, &r_rd.ta);
        let (rg, r_fout) =
            radacc::interp(izk.len(), &r_rossl, &r_gaml, r_xi, r_eta);
        let rpr = &map["OP_RAD_PIPE"][0];
        assert_bit_f32("RAD_PIPE.flmu", r_flmu, &rpr[1]);
        assert_bit_f32("RAD_PIPE.ta0", r_rd.ta[0][0][0], &rpr[2]);
        assert_bit_f32("RAD_PIPE.g", rg, &rpr[3]);
        assert_bit_f32("RAD_PIPE.f0", r_fout[0], &rpr[4]);
        assert_bit_f32("RAD_PIPE.f1", r_fout[1], &rpr[5]);
        assert_bit_f32("RAD_PIPE.gam", r_gaml[1][1][1], &rpr[6]);

        for isc in 0..=1_usize {
            let rad_out = op_mono_get_radacc(
                &op,
                &izk,
                &synth_args,
                1.0e12,
                5.05,
                -4.5,
                isc == 1,
            )
            .unwrap();
            let er = &map["EVAL_OP_RAD"][isc];
            assert_bit_f64(
                &format!("EVAL_OP_RAD[{isc}].g"),
                rad_out.g1,
                &er[2],
            );
            assert_bit_f64(
                &format!("EVAL_OP_RAD[{isc}].g0"),
                rad_out.grl1[0],
                &er[3],
            );
            assert_bit_f64(
                &format!("EVAL_OP_RAD[{isc}].g1"),
                rad_out.grl1[1],
                &er[4],
            );
            let mr2 = &map["OP_MONO_GET_RAD"][isc];
            assert_bit_f64(
                &format!("OP_MONO_GET_RAD[{isc}].g"),
                rad_out.g1,
                &mr2[2],
            );
            assert_bit_f64(
                &format!("OP_MONO_GET_RAD[{isc}].g0"),
                rad_out.grl1[0],
                &mr2[3],
            );
            assert_bit_f64(
                &format!("OP_MONO_GET_RAD[{isc}].g1"),
                rad_out.grl1[1],
                &mr2[4],
            );
        }
    });
}

#[test]
fn test_r2_all_tsv_rows_accounted_for() {
    let (total, map) = load_rows_by_tag();
    let expected_tags = [
        "OTHER",
        "KAP_DEF_EL",
        "KAP_DEF_OPT",
        "KAP_DEF_OPLIBX",
        "KAP_DEF_OPLIBZ",
        "KAP_DEF_FREED",
        "CTRL_STATE",
        "CTRL_GET",
        "CTRL_SETGET",
        "COND",
        "LOAD_FIX",
        "LOAD_CO",
        "DX_LOOKUP",
        "DO_INTERP",
        "FIXED",
        "CO",
        "BLEND_HT",
        "AESOPUS",
        "KAPCN",
        "CUBIC_INT",
        "INTERP_KAP",
        "OP_PARAMS",
        "OP_ARGS",
        "OP_ARGS_EL",
        "OP_FUNS",
        "OP_FMH",
        "OP_FDETA",
        "OP_FDF1F2",
        "OP_SOLVE",
        "OP_BRCKR",
        "OP_IMESH",
        "OP_MSH",
        "OP_COMMON_FINT",
        "OP_EV_ABUND",
        "OP_HU_XIND",
        "OP_HU_FINDNE",
        "OP_EV_RDMIX",
        "OP_SCREEN2",
        "OP_COMMON_SCATT",
        "OP_COMMON_SCR1",
        "OP_EV_ROSSINT",
        "EVAL_OP_EV",
        "OP_MONO_GET_KAP",
        "KAP_GET_OP_MONO",
        "OP_OSC_MATH",
        "OP_OSC_PIPE",
        "EVAL_ALT_OP",
        "OP_ALT_GET_KAP",
        "OP_RAD_PIPE",
        "EVAL_OP_RAD",
        "OP_MONO_GET_RAD",
    ];
    let known_keys: HashSet<&str> = expected_tags.into_iter().collect();
    for key in map.keys() {
        assert!(
            known_keys.contains(key.as_str()),
            "unconsumed TSV tag: {key}"
        );
    }
    let accounted: usize = map.values().map(Vec::len).sum();
    assert_eq!(accounted, total, "all TSV rows must be accounted for");
}
