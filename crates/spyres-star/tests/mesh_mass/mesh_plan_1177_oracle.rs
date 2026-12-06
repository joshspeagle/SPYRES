// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA `26.4.1` 0-ULP hex oracle replay tests for [`do_mesh_plan`]
//! (`star/private/mesh_plan.f90` `split1` coverage for `#1177`).

#![allow(clippy::cast_precision_loss)]

use spyres_chem::NuclideCatalog;
use spyres_const::MixingType;
use spyres_star::controls::mix_wind::MixWindControls;
use spyres_star::{
    do_mesh_plan, MeshFunctionData, StarControls, StarError, StarJobControls,
    StarModel,
};

const STAR_1177_ORACLE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../benchmarks/fortran_mesa/star_1177_oracles/mesa_26_4_1_star_1177.hex"
));

fn from_hex(tok: &str) -> f64 {
    let bits = u64::from_str_radix(tok.trim(), 16)
        .unwrap_or_else(|e| panic!("invalid hex '{tok}': {e}"));
    f64::from_bits(bits)
}

#[derive(Debug)]
struct MeshPlanCase {
    name: String,
    nz_old: usize,
    max_allowed_nz: isize,
    okay_to_merge: bool,
    ierr: isize,
    nz_new: usize,
    min_dq: f64,
    max_dq: f64,
    min_dq_for_split: f64,
    mesh_ratio: f64,
    max_cntr_dq: f64,
    max_surf_dq: f64,
    min_dq_xa: f64,
    xq_old: Vec<f64>,
    dq_old: Vec<f64>,
    gvals: Vec<f64>,
    xq_new: Vec<f64>,
    dq_new: Vec<f64>,
    which_gval: Vec<usize>,
    comes_from_1based: Vec<usize>,
}

fn parse_mesh_plan_cases() -> Vec<MeshPlanCase> {
    let mut cases: Vec<MeshPlanCase> = Vec::new();
    for raw in STAR_1177_ORACLE.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = line.split_whitespace().collect();
        match cols[0] {
            "MESH_PLAN_HDR" => {
                assert_eq!(cols.len(), 14);
                cases.push(MeshPlanCase {
                    name: cols[1].to_string(),
                    nz_old: cols[2].parse().expect("nz_old"),
                    max_allowed_nz: cols[3].parse().expect("max_allowed_nz"),
                    okay_to_merge: cols[4] == "1",
                    ierr: cols[5].parse().expect("ierr"),
                    nz_new: cols[6].parse().expect("nz_new"),
                    min_dq: from_hex(cols[7]),
                    max_dq: from_hex(cols[8]),
                    min_dq_for_split: from_hex(cols[9]),
                    mesh_ratio: from_hex(cols[10]),
                    max_cntr_dq: from_hex(cols[11]),
                    max_surf_dq: from_hex(cols[12]),
                    min_dq_xa: from_hex(cols[13]),
                    xq_old: Vec::new(),
                    dq_old: Vec::new(),
                    gvals: Vec::new(),
                    xq_new: Vec::new(),
                    dq_new: Vec::new(),
                    which_gval: Vec::new(),
                    comes_from_1based: Vec::new(),
                });
            }
            "MESH_OLD" => {
                let c = cases
                    .iter_mut()
                    .find(|c| c.name == cols[1])
                    .expect("case header before MESH_OLD");
                c.xq_old.push(from_hex(cols[3]));
                c.dq_old.push(from_hex(cols[4]));
                c.gvals.push(from_hex(cols[5]));
            }
            "MESH_NEW" => {
                let c = cases
                    .iter_mut()
                    .find(|c| c.name == cols[1])
                    .expect("case header before MESH_NEW");
                c.xq_new.push(from_hex(cols[3]));
                c.dq_new.push(from_hex(cols[4]));
                c.which_gval.push(cols[5].parse().expect("which_gval"));
                c.comes_from_1based
                    .push(cols[6].parse().expect("comes_from"));
            }
            _ => {}
        }
    }
    cases
}

fn build_mesh_case_inputs(
    case: &MeshPlanCase,
) -> (
    StarModel,
    MixWindControls,
    MeshFunctionData,
    Vec<bool>,
    Vec<f64>,
) {
    let cat = NuclideCatalog::builtin_ref();
    let h1 = cat.get_nuclide_index("h1").expect("h1");
    let he4 = cat.get_nuclide_index("he4").expect("he4");

    let ctrl = StarControls {
        v_flag: false,
        do_phase_separation: false,
        ..StarControls::default()
    };
    let mut model = StarModel::new(
        case.nz_old,
        vec![h1, he4],
        StarJobControls::default(),
        ctrl,
    );
    model.r_center = 1.0e8;
    model.aux.crystal_core_boundary_mass = 0.0;

    let nz = case.nz_old;
    for k in 0..nz {
        let frac = ((nz - k) as f64) / (nz as f64);
        model.r[k] = 1.0e11 * frac;
        model.ln_r[k] = spyres_math::log(model.r[k]);
        model.csound[k] = 1.0e7;
        model.gradr[k] = 0.1;
        model.grada[k] = 0.4;
        model.m[k] = 2.0e33 * frac;
        model.v[k] = 0.0;
        model.mixing_type[k] = MixingType::NoMixing;
        model.xa[k * 2] = 0.7;
        model.xa[k * 2 + 1] = 0.3;
    }

    let mw = MixWindControls {
        max_allowed_nz: case.max_allowed_nz,
        mesh_ok_to_merge: case.okay_to_merge,
        mesh_max_k_old_for_split: -1,
        mesh_min_k_old_for_split: 1,
        mesh_min_dr_div_cs: 0.0,
        mesh_min_dr_div_drstar: 0.0,
        mesh_min_dlnr: 0.0,
        min_dq_for_xa: case.min_dq_xa,
        min_dq_for_xa_convective: 0.0,
        min_dq_for_logt: 0.0,
        use_hydro_merge_limits_in_mesh_plan: false,
        merge_amr_du_div_cs_limit_only_for_compression: false,
        merge_amr_max_abs_du_div_cs: 1.0,
        merge_amr_inhibit_at_jumps: false,
        max_delta_x_for_merge: 1.0,
        merge_if_dlnr_too_small: false,
        merge_if_dr_div_cs_too_small: false,
        merge_if_dr_div_drstar_too_small: false,
        max_num_subcells: 10,
        max_num_merge_cells: 10,
        max_num_merge_surface_cells: 10,
        ..MixWindControls::default()
    };

    let fcns = MeshFunctionData {
        names: vec![String::from("xa_h1")],
        is_xa_function: vec![true],
        is_logt_function: vec![false],
        vals: case.gvals.clone(),
    };
    let do_not_split = vec![false; nz];
    let delta_gval_max = vec![0.5; nz];
    (model, mw, fcns, do_not_split, delta_gval_max)
}

#[test]
fn test_do_mesh_plan_split1_matches_mesa_26_4_1_hex_oracle_at_zero_ulp() {
    let cases = parse_mesh_plan_cases();
    assert_eq!(cases.len(), 3);

    for case in &cases {
        let (model, mw, fcns, do_not_split, delta_gval_max) =
            build_mesh_case_inputs(case);
        let res = do_mesh_plan(
            &model,
            &mw,
            &case.xq_old,
            &case.dq_old,
            case.min_dq,
            case.max_dq,
            case.min_dq_for_split,
            case.mesh_ratio,
            &do_not_split,
            &fcns,
            &delta_gval_max,
            case.max_cntr_dq,
            case.max_surf_dq,
            0.0,
        );

        if case.ierr != 0 {
            let err = res.expect_err(&format!(
                "case {} must return Err matching MESA ierr={}",
                case.name, case.ierr
            ));
            assert!(
                matches!(err, StarError::InvalidInput(_)),
                "unexpected error variant for {}: {err}",
                case.name
            );
            continue;
        }

        let out = res.unwrap_or_else(|e| {
            panic!("case {} failed unexpectedly: {e}", case.name)
        });
        assert_eq!(out.xq_new.len(), case.nz_new, "case {}", case.name);
        for k in 0..case.nz_new {
            assert_eq!(
                out.xq_new[k].to_bits(),
                case.xq_new[k].to_bits(),
                "{} xq_new[{k}]",
                case.name
            );
            assert_eq!(
                out.dq_new[k].to_bits(),
                case.dq_new[k].to_bits(),
                "{} dq_new[{k}]",
                case.name
            );
            assert_eq!(
                out.which_gval[k], case.which_gval[k],
                "{} which_gval[{k}]",
                case.name
            );
            assert_eq!(
                out.comes_from[k] + 1,
                case.comes_from_1based[k],
                "{} comes_from[{k}]",
                case.name
            );
        }
    }
}
