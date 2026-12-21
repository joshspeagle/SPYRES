// SPDX-License-Identifier: GPL-3.0-or-later
//! Batch 2: `mesh_functions`, `adjust_mesh_support`, `mesh_plan`, `adjust_mesh`,
//! `mesh_adjust`, and `adjust_mesh_split_merge` 0-ULP oracles (#1590).

use spyres_const::LN10;
use spyres_star::mesh::adjust::{do_adjust_mesh, MeshFunctionConfig};
use spyres_star::mesh::functions::{
    num_mesh_functions, set_mesh_function_data,
};
use spyres_star::mesh::plan::do_mesh_plan;
use spyres_star::mesh::remap::solve_cell_lnt_for_energy;
use spyres_star::mesh::split_merge::remesh_split_merge;
use spyres_star::mesh::support::{check_validity, get_gval_info};
use spyres_star::{
    apply_uniform_rotation, load_zams_model, set_hydro_vars, StarControls,
    StarJobControls,
};

const ORACLE_TSV: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../benchmarks/fortran_mesa/star_init_r2_oracles/mesa_26_4_1_star_init_r2_oracles.tsv"
));

use super::from_hex_f64;

fn rows_with_prefix(prefix: &str) -> Vec<Vec<&'static str>> {
    super::rows_with_prefix_in(ORACLE_TSV, prefix)
}

#[test]
fn mesh_functions_support_and_gval_0ulp() {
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
    model.override_controls_with("test:mesh_plan_func", "test setup", |__cfg| {
        __cfg.rotation_flag = true;
    }).unwrap();
    apply_uniform_rotation(&mut model, 1.0e-5);

    model.override_controls_with("test:mesh_plan_func", "test setup", |__cfg| {
        let mw = &mut __cfg.mix_wind;
        mw.convective_bdy_weight = 0.0;
        mw.e_function_weight = 1.0;
        mw.p_function_weight = 1.0;
        mw.t_function1_weight = 1.0;
        mw.t_function2_weight = 1.0;
        mw.r_function_weight = 1.0;
        mw.r_function2_weight = 1.0;
        mw.r_function3_weight = 1.0;
        mw.m_function_weight = 1.0;
        mw.gradt_function_weight = 1.0;
        mw.log_tau_function_weight = 1.0;
        mw.log_kap_function_weight = 1.0;
        mw.gam_function_weight = 1.0;
        mw.omega_function_weight = 1.0;
        mw.xa_function_species =
        vec![String::from("h1"), String::from("he4"), String::from("c12")];
        mw.xa_function_weight = vec![1.0, 0.5, 0.25];
        mw.xa_function_param.resize(3, 0.0);
        mw.xa_mesh_delta_coeff.resize(3, 1.0);
    }).unwrap();

    let nz = model.nz;
    let nfcns = num_mesh_functions(&model).expect("num_mesh_functions");
    let count_rows = rows_with_prefix("MF_COUNT");
    assert_eq!(count_rows.len(), 1);
    assert_eq!(count_rows[0][1].parse::<usize>().unwrap(), nz);
    assert_eq!(count_rows[0][2].parse::<usize>().unwrap(), nfcns);

    let mf =
        set_mesh_function_data(&model, nfcns).expect("set_mesh_function_data");
    let col_rows = rows_with_prefix("MF_COL");
    assert_eq!(col_rows.len(), nfcns);
    for row in col_rows {
        let j = row[1].parse::<usize>().unwrap() - 1;
        let name = row[2];
        let is_xa = row[3] == "1";
        let is_logt = row[4] == "1";
        let v_first = from_hex_f64(row[5]);
        let v_mid = from_hex_f64(row[6]);
        let v_last = from_hex_f64(row[7]);
        assert_eq!(mf.names[j], name, "MF_COL name j={j}");
        assert_eq!(mf.is_xa_function[j], is_xa, "MF_COL is_xa j={j}");
        assert_eq!(mf.is_logt_function[j], is_logt, "MF_COL is_logt j={j}");
        let col = mf.column(j, nz);
        assert_eq!(
            col[0].to_bits(),
            v_first.to_bits(),
            "MF_COL[0] j={j} ({name})"
        );
        assert_eq!(
            col[nz / 2 - 1].to_bits(),
            v_mid.to_bits(),
            "MF_COL[mid] j={j} ({name})"
        );
        assert_eq!(
            col[nz - 1].to_bits(),
            v_last.to_bits(),
            "MF_COL[last] j={j} ({name})"
        );
    }

    model.override_controls_with("test:mesh_plan_func", "test setup", |__cfg| {
        let mw = &mut __cfg.mix_wind;
        mw.mesh_pgas_div_p_exponent = 0.5;
        mw.mesh_dlog_pp_dlogp_extra = 0.2;
        mw.mesh_dlog_cno_dlogp_extra = 0.2;
        mw.mesh_logx_species = vec![String::from("h1")];
        mw.mesh_logx_min_for_extra = vec![-6.0];
        mw.mesh_dlogx_dlogp_extra = vec![0.3];
        mw.mesh_dlogx_dlogp_full_on = vec![-3.0];
        mw.mesh_dlogx_dlogp_full_off = vec![-4.0];
    }).unwrap();
    let valid_res = check_validity(&model);
    let valid_rows = rows_with_prefix("M_VALID");
    assert_eq!(valid_rows[0][1].parse::<i32>().unwrap(), 0);
    assert!(valid_res.is_ok(), "check_validity failed: {valid_res:?}");

    let gval = get_gval_info(&model, nfcns).expect("get_gval_info");
    for row in rows_with_prefix("M_GVAL") {
        let k = row[1].parse::<usize>().unwrap() - 1;
        let exp_dmax = from_hex_f64(row[2]);
        let exp_g0 = from_hex_f64(row[3]);
        let exp_glast = from_hex_f64(row[4]);
        assert_eq!(
            gval.delta_gval_max[k].to_bits(),
            exp_dmax.to_bits(),
            "M_GVAL delta_gval_max k={k}"
        );
        assert_eq!(
            gval.fcns.column(0, nz)[k].to_bits(),
            exp_g0.to_bits(),
            "M_GVAL g[0] k={k}"
        );
        assert_eq!(
            gval.fcns.column(nfcns - 1, nz)[k].to_bits(),
            exp_glast.to_bits(),
            "M_GVAL g[last] k={k}"
        );
    }

    // Separate safe convective_bdy_weight case (column 2 <= 10, avoids upstream OOB #241)
    let mut cbdy_model = load_zams_model(
        StarControls {
            initial_mass: 1.0,
            initial_z: 0.02,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("load 1 Msun ZAMS for cbdy");
    cbdy_model.dt = 1.0e7;
    set_hydro_vars(&mut cbdy_model, false, false).expect("set_hydro_vars cbdy");
    cbdy_model.override_controls_with("test:mesh_plan_func", "test setup", |__cfg| {
        let mw = &mut __cfg.mix_wind;
        mw.p_function_weight = 40.0;
        mw.t_function1_weight = 0.0;
        mw.xa_function_weight.fill(0.0);
        mw.convective_bdy_weight = 1.0;
    }).unwrap();
    let cbdy_nfcns =
        num_mesh_functions(&cbdy_model).expect("cbdy num_mesh_functions");
    let cbdy_mf =
        set_mesh_function_data(&cbdy_model, cbdy_nfcns).expect("cbdy mf");
    let cbdy_rows = rows_with_prefix("MF_CBDY");
    assert_eq!(cbdy_rows.len(), 1);
    assert_eq!(cbdy_rows[0][1].parse::<usize>().unwrap(), cbdy_nfcns);
    assert_eq!(cbdy_mf.names[cbdy_nfcns - 1], cbdy_rows[0][2]);
    let cbdy_col = cbdy_mf.column(cbdy_nfcns - 1, cbdy_model.nz);
    assert_eq!(
        cbdy_col[0].to_bits(),
        from_hex_f64(cbdy_rows[0][3]).to_bits(),
        "MF_CBDY[0]"
    );
    assert_eq!(
        cbdy_col[cbdy_model.nz / 2 - 1].to_bits(),
        from_hex_f64(cbdy_rows[0][4]).to_bits(),
        "MF_CBDY[mid]"
    );
    assert_eq!(
        cbdy_col[cbdy_model.nz - 1].to_bits(),
        from_hex_f64(cbdy_rows[0][5]).to_bits(),
        "MF_CBDY[last]"
    );
}

#[test]
fn mesh_plan_r2_merge_and_limit_0ulp() {
    let hdrs = rows_with_prefix("MP_HDR");
    let rows = rows_with_prefix("MP_ROW");
    assert_eq!(hdrs.len(), 2);

    for icase in 1..=2_usize {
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

        let nz_old = model.nz;
        let nfcns = num_mesh_functions(&model).expect("num_mesh_functions");
        let mut gval = get_gval_info(&model, nfcns).expect("get_gval_info");
        let dq_old = model.dq.clone();
        let mut xq_old = vec![0.0_f64; nz_old];
        for k in 1..nz_old {
            xq_old[k] = xq_old[k - 1] + dq_old[k - 1];
        }
        let do_not_split = vec![false; nz_old];

        let mut mw = model.controls.mix_wind.clone();
        mw.max_num_subcells = 20;
        mw.max_num_merge_cells = 10;
        mw.max_num_merge_surface_cells = 10;
        if icase == 1 {
            mw.mesh_ok_to_merge = true;
            mw.max_allowed_nz = 5000;
            for v in &mut gval.fcns.vals {
                *v *= 1.0 / 1.5;
            }
        } else {
            mw.mesh_ok_to_merge = false;
            mw.max_allowed_nz = (nz_old + 40).cast_signed();
            for v in &mut gval.fcns.vals {
                *v *= 1.0 / 0.4;
            }
        }

        let hdr = hdrs
            .iter()
            .find(|r| r[1].parse::<usize>().unwrap() == icase)
            .unwrap();
        let exp_ierr: i32 = hdr[2].parse().unwrap();
        let exp_nz_old: usize = hdr[3].parse().unwrap();
        let exp_nz_new: usize = hdr[4].parse().unwrap();
        assert_eq!(nz_old, exp_nz_old);

        let plan_res = do_mesh_plan(
            &model,
            &mw,
            &xq_old,
            &dq_old,
            mw.min_dq,
            mw.max_dq,
            mw.min_dq,
            mw.mesh_max_allowed_ratio,
            &do_not_split,
            &gval.fcns,
            &gval.delta_gval_max,
            mw.max_center_cell_dq,
            mw.max_surface_cell_dq,
            mw.min_surface_cell_dq,
        );
        if exp_ierr != 0 {
            assert!(
                plan_res.is_err(),
                "MP_HDR case={icase} expected Err, got Ok"
            );
            continue;
        }
        let plan = plan_res.expect("do_mesh_plan");
        assert_eq!(plan.dq_new.len(), exp_nz_new, "MP_HDR nz_new case={icase}");

        for row in rows
            .iter()
            .filter(|r| r[1].parse::<usize>().unwrap() == icase)
        {
            let k = row[2].parse::<usize>().unwrap() - 1;
            let exp_xq = from_hex_f64(row[3]);
            let exp_dq = from_hex_f64(row[4]);
            let exp_wg: usize = row[5].parse().unwrap();
            let exp_cf: usize = row[6].parse().unwrap();
            assert_eq!(
                plan.xq_new[k].to_bits(),
                exp_xq.to_bits(),
                "MP_ROW xq case={icase} k={k}"
            );
            assert_eq!(
                plan.dq_new[k].to_bits(),
                exp_dq.to_bits(),
                "MP_ROW dq case={icase} k={k}"
            );
            assert_eq!(
                plan.which_gval[k], exp_wg,
                "MP_ROW which_gval case={icase} k={k}"
            );
            assert_eq!(
                plan.comes_from[k] + 1,
                exp_cf,
                "MP_ROW comes_from case={icase} k={k}"
            );
        }
    }
}

#[test]
fn remesh_and_split_merge_and_lnt_0ulp() {
    // 1. Standard remesh (rotation enabled, mesh_delta_coeff = 0.75) + solve_cell_lnt_for_energy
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
    model.override_controls_with("test:mesh_plan_func", "test setup", |__cfg| {
        __cfg.rotation_flag = true;
    }).unwrap();
    apply_uniform_rotation(&mut model, 1.0e-5);
    model.override_controls_with("test:mesh_plan_func", "test setup", |__cfg| {
        __cfg.okay_to_remesh = true;
        __cfg.mesh_delta_coeff = 0.75;
    }).unwrap();
    let cfg = MeshFunctionConfig::from_controls(&model.controls);
    let nz_pre = model.nz;
    let (_splits, _merges) = do_adjust_mesh(&mut model, &cfg).expect("remesh");
    let nz_post = model.nz;
    set_hydro_vars(&mut model, false, false).expect("post-remesh set_vars");

    let rm_hdr = rows_with_prefix("RM_STD");
    assert_eq!(rm_hdr[0][2].parse::<usize>().unwrap(), nz_pre);
    assert_eq!(rm_hdr[0][3].parse::<usize>().unwrap(), nz_post);

    for row in rows_with_prefix("RM_ZONE") {
        let k = row[1].parse::<usize>().unwrap() - 1;
        assert_eq!(
            model.dq[k].to_bits(),
            from_hex_f64(row[2]).to_bits(),
            "RM dq k={k}"
        );
        assert_eq!(
            model.lnd[k].to_bits(),
            from_hex_f64(row[3]).to_bits(),
            "RM lnd k={k}"
        );
        assert_eq!(
            model.ln_t[k].to_bits(),
            from_hex_f64(row[4]).to_bits(),
            "RM lnT k={k}"
        );
        assert_eq!(
            model.ln_r[k].to_bits(),
            from_hex_f64(row[5]).to_bits(),
            "RM lnR k={k}"
        );
        assert_eq!(
            model.omega[k].to_bits(),
            from_hex_f64(row[6]).to_bits(),
            "RM omega k={k}"
        );
    }

    let lnt_rows = rows_with_prefix("MA_LNT");
    assert_eq!(lnt_rows[0][1].parse::<i32>().unwrap(), 0);
    let k10 = 9_usize;
    let (lnt_out, res_e) = solve_cell_lnt_for_energy(
        &model,
        model.cell_xa(k10),
        model.lnd[k10] / LN10,
        model.energy[k10],
        model.ln_t[k10],
        1.0e-11,
    )
    .expect("solve_cell_lnt_for_energy");
    assert_eq!(
        lnt_out.to_bits(),
        from_hex_f64(lnt_rows[0][2]).to_bits(),
        "MA_LNT lnT_out"
    );
    assert_eq!(
        res_e.to_bits(),
        from_hex_f64(lnt_rows[0][3]).to_bits(),
        "MA_LNT res_e"
    );

    // 2. Split-merge AMR (remesh_split_merge)
    let mut amr_model = load_zams_model(
        StarControls {
            initial_mass: 1.0,
            initial_z: 0.02,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("load 1 Msun ZAMS for AMR");
    amr_model.dt = 1.0e7;
    set_hydro_vars(&mut amr_model, false, false).expect("set_hydro_vars");
    amr_model.override_controls_with("test:mesh_plan_func", "test setup", |__cfg| {
        __cfg.okay_to_remesh = true;
    }).unwrap();
    amr_model.override_controls_with("test:mesh_plan_func", "test setup", |__cfg| {
        let mw = &mut __cfg.mix_wind;
        mw.use_split_merge_amr = true;
        mw.split_merge_amr_maxlong = 0.05;
        mw.split_merge_amr_maxshort = 200.0;
        mw.split_merge_amr_max_iters = 10;
    }).unwrap();
    let amr_pre = amr_model.nz;
    let (_amr_splits, _amr_merges) =
        remesh_split_merge(&mut amr_model).expect("remesh_split_merge");
    let amr_post = amr_model.nz;
    set_hydro_vars(&mut amr_model, false, false).expect("post-amr set_vars");

    let amr_hdr = rows_with_prefix("RM_AMR");
    assert_eq!(amr_hdr[0][2].parse::<usize>().unwrap(), amr_pre);
    assert_eq!(amr_hdr[0][3].parse::<usize>().unwrap(), amr_post);

    for row in rows_with_prefix("AMR_ZONE") {
        let k = row[1].parse::<usize>().unwrap() - 1;
        assert_eq!(
            amr_model.dq[k].to_bits(),
            from_hex_f64(row[2]).to_bits(),
            "AMR dq k={k}"
        );
        assert_eq!(
            amr_model.lnd[k].to_bits(),
            from_hex_f64(row[3]).to_bits(),
            "AMR lnd k={k}"
        );
        assert_eq!(
            amr_model.ln_t[k].to_bits(),
            from_hex_f64(row[4]).to_bits(),
            "AMR lnT k={k}"
        );
    }
}
