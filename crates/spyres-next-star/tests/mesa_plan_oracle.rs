// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA's mesh planner in this crate ([`spyres_next_star::mesa_plan`],
//! `#2225`) against the frozen engine's `do_mesh_plan`
//! (`star/private/mesh_plan.f90:37-178`), bit for bit, on identical
//! inputs.
//!
//! The frozen engine reads each saved model and forms its mesh functions,
//! `delta_gval_max`, mixing types and gradients (`get_gval_info`,
//! `set_hydro_vars`); both planners then plan from those same arrays, and
//! the new meshes (`dq_new`, `comes_from`) must agree in every bit. The
//! states differ in kind: main-sequence stars of 1.3 and 20 solar masses,
//! a core-helium-burning star with a hydrogen shell (`hb_2M`), the 20 solar
//! mass star after core helium burning (helium core, hydrogen shell) and
//! after core carbon burning (burning shells), and MESA 26.4.1's own
//! final model of the 20 solar mass run. Each is planned with MESA's
//! default controls at three mesh coefficients, with the radius rules on
//! (`mesh_min_dlnR`, `mesh_min_dr_div_dRstar`, `mesh_min_dr_div_cs`, and the
//! `merge_if_*` rules), and with tighter merge and composition limits, so
//! that every rule of the planner takes part.

use std::path::{Path, PathBuf};

use spyres_const::MixingType;
use spyres_next_star::mesa_plan::{fates, plan, PlanInput};
use spyres_star::controls::mix_wind::MixWindControls;
use spyres_star::io::model_io::do_read_saved_model;
use spyres_star::{
    do_mesh_plan, eval_effective_mesh_delta_coeff, get_gval_info_with_controls,
    num_mesh_functions, set_hydro_vars, StarControls, StarJobControls,
    StarModel,
};

fn require_zero_skips() -> bool {
    !std::env::var("SPYRES_REQUIRE_ZERO_SKIPS").is_ok_and(|v| v == "0")
}

fn env_dir(var: &str, sub: &str, what: &str) -> Option<PathBuf> {
    let d = std::env::var_os(var)
        .map(|d| PathBuf::from(d).join(sub))
        .filter(|p| p.is_dir());
    if d.is_none() {
        assert!(
            !require_zero_skips(),
            "{var} unset: set it to {what}, or SPYRES_REQUIRE_ZERO_SKIPS=0 \
             to skip"
        );
        eprintln!("SKIPPED: {var} unset");
    }
    d
}

/// A header value of a saved model (`name value`).
fn header(text: &str, name: &str) -> Option<String> {
    text.lines()
        .take(40)
        .map(str::trim)
        .find_map(|l| l.strip_prefix(name).map(|v| v.trim().to_owned()))
}

/// The frozen model of a saved model after `set_hydro_vars`.
fn frozen_mod(path: &Path, dir: &Path) -> StarModel {
    let text = std::fs::read_to_string(path).expect("read .mod");
    let net = header(&text, "net_name")
        .expect("net_name")
        .trim_matches('\'')
        .to_owned();
    let z = header(&text, "initial_z")
        .and_then(|v| v.replace('D', "e").parse::<f64>().ok())
        .unwrap_or(0.02);
    let sc = StarControls {
        zbase: z,
        ..StarControls::default()
    };
    let job = StarJobControls {
        net_name: net,
        ..StarJobControls::default()
    };
    let mut m = do_read_saved_model(&text, sc, job, Some(dir)).expect("frozen");
    m.aux.okay_to_set_mlt_vc = true;
    if m.dt.is_nan() || m.dt <= 0.0 {
        m.dt = 1.0e3;
    }
    set_hydro_vars(&mut m, false, false).expect("set_hydro_vars");
    m
}

/// Counts of one comparison: (merged-away old cells, extra new cells,
/// plans with a cell cut into unequal parts).
type Moves = (usize, usize, usize);

/// Plans `m` with both planners under the controls `mw` at `coeff` times
/// the effective mesh coefficient and asserts equal plans; returns what
/// the plan did.
#[allow(clippy::too_many_lines)] // one block per planner input
fn compare(
    label: &str,
    m: &StarModel,
    mw: &MixWindControls,
    coeff: f64,
) -> Moves {
    let mw = mw.clone();
    let nz = m.nz;
    let ns = m.species;
    let num = num_mesh_functions(m).expect("num gvals");
    let info = get_gval_info_with_controls(m, &mw, num).expect("gvals");
    let dc = eval_effective_mesh_delta_coeff(m, &mw) * coeff;
    let delta: Vec<f64> = info.delta_gval_max.iter().map(|d| d * dc).collect();
    let mut do_not_split = vec![false; nz];
    for k in 0..nz - 1 {
        do_not_split[k] = (m.ln_r[k] - m.ln_r[k + 1] < 2.0 * mw.mesh_min_dlnr)
            || (m.r[k] - m.r[k + 1]
                < 2.0 * mw.mesh_min_dr_div_cs * m.csound[k]);
    }
    do_not_split[nz - 1] = m.r[nz - 1] - m.r_center
        < 2.0 * mw.mesh_min_dr_div_cs * m.csound[nz - 1];
    // The centre cell takes the rest of 1 (adjust_mesh.f90:242-262).
    let mut dq = m.dq.clone();
    let mut rest = 0.0_f64;
    for d in &dq[..nz - 1] {
        rest += d;
    }
    dq[nz - 1] = 1.0 - rest;
    assert!(dq[nz - 1] > 0.0, "{label}: centre cell");
    let mut xq = vec![0.0; nz];
    for k in 1..nz {
        xq[k] = xq[k - 1] + dq[k - 1];
    }
    let mesh = m.controls.mesh_delta_coeff;
    let frozen = do_mesh_plan(
        m,
        &mw,
        &xq,
        &dq,
        mw.min_dq,
        mw.max_dq * mesh,
        mw.min_dq_for_split,
        mw.mesh_max_allowed_ratio,
        &do_not_split,
        &info.fcns,
        &delta,
        mw.max_center_cell_dq * mesh,
        mw.max_surface_cell_dq * mesh,
        mw.min_surface_cell_dq * mesh,
    )
    .expect("frozen do_mesh_plan");
    let nf = info.fcns.names.len();
    let inp = PlanInput {
        dq: dq.clone(),
        gvals: (0..nf).map(|j| info.fcns.column(j, nz).to_vec()).collect(),
        is_xa: info.fcns.is_xa_function.clone(),
        is_log_t: info.fcns.is_logt_function.clone(),
        delta_gval_max: delta,
        do_not_split,
        xa: m.xa[..nz * ns].to_vec(),
        ns,
        convective: m.mixing_type[..nz]
            .iter()
            .map(|t| *t == MixingType::ConvectiveMixing)
            .collect(),
        gradr_above_grada: (0..nz).map(|k| m.gradr[k] > m.grada[k]).collect(),
        min_dq_for_xa: mw.min_dq_for_xa,
        min_dq_for_xa_convective: mw.min_dq_for_xa_convective,
        max_delta_x_for_merge: mw.max_delta_x_for_merge,
        r: m.r[..nz].to_vec(),
        ln_r: m.ln_r[..nz].to_vec(),
        r_center: m.r_center,
        csound: m.csound[..nz].to_vec(),
        min_dlnr: mw.mesh_min_dlnr,
        min_dr_div_cs: mw.mesh_min_dr_div_cs,
        min_dr_div_drstar: mw.mesh_min_dr_div_drstar,
        merge_if_dlnr_too_small: mw.merge_if_dlnr_too_small,
        merge_if_dr_div_cs_too_small: mw.merge_if_dr_div_cs_too_small,
        merge_if_dr_div_drstar_too_small: mw.merge_if_dr_div_drstar_too_small,
        min_dq: mw.min_dq,
        min_dq_for_split: mw.min_dq_for_split,
        min_dq_for_log_t: mw.min_dq_for_logt,
        max_dq: mw.max_dq * mesh,
        max_ratio: mw.mesh_max_allowed_ratio,
        max_center_cell_dq: mw.max_center_cell_dq * mesh,
        max_surface_cell_dq: mw.max_surface_cell_dq * mesh,
        min_surface_cell_dq: mw.min_surface_cell_dq * mesh,
        max_num_subcells: mw.max_num_subcells,
        max_num_merge_cells: mw.max_num_merge_cells,
        max_num_merge_surface_cells: mw.max_num_merge_surface_cells,
        max_allowed_nz: usize::try_from(mw.max_allowed_nz).unwrap_or(0),
    };
    let ours = plan(&inp).unwrap_or_else(|e| panic!("{label}: {e}"));
    let nf_new = frozen.dq_new.len();
    assert_eq!(ours.dq.len(), nf_new, "{label}: number of new cells");
    for k in 0..nf_new {
        assert_eq!(
            ours.dq[k].to_bits(),
            frozen.dq_new[k].to_bits(),
            "{label}: dq_new[{k}] {} against {}",
            ours.dq[k],
            frozen.dq_new[k]
        );
        assert_eq!(
            ours.comes_from[k], frozen.comes_from[k],
            "{label}: comes_from[{k}]"
        );
    }
    // The plan is whole-cell merges and splits, which the remesher's cell
    // operations carry.
    let (groups, equal) =
        fates(&m.dq, &ours).unwrap_or_else(|| panic!("{label}: fates"));
    let cells: usize = groups.iter().map(|g| g.1).sum();
    let old: usize = groups.iter().map(|g| g.2).sum();
    assert_eq!((cells, old), (nf_new, nz), "{label}: fates cover the plan");
    let mut kept = vec![false; nz];
    for &k in &ours.comes_from {
        kept[k] = true;
    }
    let merged = kept.iter().filter(|k| !**k).count();
    (
        merged,
        (nf_new + merged).saturating_sub(nz),
        usize::from(!equal),
    )
}

#[test]
fn mesa_plans_equal_the_frozen_engines_on_saved_models_of_several_kinds() {
    let Some(suite) = env_dir(
        "MESA_DIR",
        "star/test_suite",
        "the MESA test inputs (star/test_suite)",
    ) else {
        return;
    };
    let Some(runs) = env_dir(
        "SPYRES_MESA_RUNS",
        "star",
        "the MESA 26.4.1 reference runs (mesa-histories-v4 runs/)",
    ) else {
        return;
    };
    let m20 = suite.join("20M_pre_ms_to_core_collapse");
    let states: Vec<(String, PathBuf, PathBuf)> = vec![
        (
            "1.3M ZAMS".into(),
            suite.join("1.3M_ms_high_Z/standard_zams_0.040_1.30.mod"),
            suite.join("1.3M_ms_high_Z"),
        ),
        (
            "20M ZAMS".into(),
            m20.join("standard_zams.mod"),
            m20.clone(),
        ),
        (
            "hb_2M ZACHeB".into(),
            suite.join("hb_2M/standard_2.0_ZACHeB.mod"),
            suite.join("hb_2M"),
        ),
        (
            "20M after core He burning".into(),
            m20.join("standard_after_core_he_burn.mod"),
            m20.clone(),
        ),
        (
            "20M after core C burning".into(),
            m20.join("standard_after_core_c_burn.mod"),
            m20.clone(),
        ),
        (
            "20M final (MESA 26.4.1)".into(),
            runs.join("20M_pre_ms_to_core_collapse/final.mod"),
            m20.clone(),
        ),
    ];
    let (mut merges, mut splits, mut boundaries, mut unequal) = (0, 0, 0, 0);
    let mut radius_moved = false;
    let mut limits_moved = false;
    for (name, path, dir) in &states {
        let base = frozen_mod(path, dir);
        let mw0 = base.controls.mix_wind.clone();
        let nz = base.nz;
        boundaries += (1..nz)
            .filter(|&k| {
                (base.mixing_type[k - 1] == MixingType::ConvectiveMixing)
                    != (base.mixing_type[k] == MixingType::ConvectiveMixing)
            })
            .count();
        let mut plain = (0, 0, 0);
        for coeff in [0.5, 1.0, 2.5] {
            let mv = compare(&format!("{name} x{coeff}"), &base, &mw0, coeff);
            merges += mv.0;
            splits += mv.1;
            unequal += mv.2;
            if coeff == 1.0 {
                plain = mv;
            }
        }
        // The radius rules.
        let mut mw = mw0.clone();
        mw.mesh_min_dlnr = 1e-4;
        mw.merge_if_dlnr_too_small = true;
        mw.mesh_min_dr_div_drstar = 1e-4;
        mw.mesh_min_dr_div_cs = 1e-3;
        let mv = compare(&format!("{name} radius rules"), &base, &mw, 1.0);
        radius_moved |= mv != plain;
        // Tighter merge and composition limits.
        let mut mw = mw0.clone();
        mw.max_delta_x_for_merge = 1e-3;
        mw.min_dq_for_xa = 1e-8;
        mw.min_dq_for_xa_convective = 1e-4;
        let mv = compare(&format!("{name} merge limits"), &base, &mw, 1.0);
        limits_moved |= mv != plain;
    }
    eprintln!(
        "merged-away cells {merges}, added cells {splits}, plans with \
         unequal parts {unequal}, convective boundaries {boundaries}"
    );
    // Not vacuous: the plans merge and split, the states hold convective
    // boundaries, and the rules change plans.
    assert!(merges > 0 && splits > 0, "merges {merges} splits {splits}");
    assert!(boundaries > 0, "no convective boundary in any state");
    assert!(radius_moved, "the radius rules changed no plan");
    assert!(limits_moved, "the merge limits changed no plan");
}
