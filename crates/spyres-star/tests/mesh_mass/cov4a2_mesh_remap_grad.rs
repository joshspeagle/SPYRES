// SPDX-License-Identifier: GPL-3.0-or-later
//! Targeted integration tests for `mesh::remap` and `mesh::split_merge`:
//! LPP quadratic interpolation, cell energy inversion, plan caching,
//! `do_interp_cell_val`, `do_prune_mesh_surface`, AMR gradient limits,
//! hybrid zoning, and conservation/flag branches in `remesh_split_merge`.

#![forbid(unsafe_code)]

use std::sync::OnceLock;

use spyres_const::FOUR_THIRDS_PI;
use spyres_math::{log, pow, pow2};
use spyres_star::mesh::adjust::{
    plan_mesh, try_plan_standard_mesh, MeshFunctionConfig,
};
use spyres_star::mesh::remap::{
    classify_new_cells, do_interp_cell_val, do_prune_mesh_surface,
    get1_lpp_zone, get_old_value_integral, get_xq_integral_col, remap_onto_dq,
    solve_cell_lnt_for_energy, total_angular_momentum, CellType,
};
use spyres_star::mesh::split_merge::{
    get1_grad, minmod3, preview_split_merge_amr, remesh_split_merge,
};
use spyres_star::{
    load_zams_model, set_hydro_vars, set_rotation_info,
    use_xh_to_update_i_rot_and_j_rot, StarControls, StarError, StarJobControls,
    StarModel,
};

fn fill_vec<T: Clone>(v: &mut Vec<T>, n: usize, val: T) {
    v.clear();
    v.resize(n, val);
}

fn to_f64(n: usize) -> f64 {
    f64::from(u32::try_from(n).expect("usize value fits in u32"))
}

fn assert_close(label: &str, got: f64, want: f64, rtol: f64, atol: f64) {
    let diff = (got - want).abs();
    let scale = atol.max(rtol * want.abs().max(got.abs()));
    assert!(
        diff <= scale,
        "{label}: got={got:.16e}, want={want:.16e}, diff={diff:.3e} > tol={scale:.3e}"
    );
}

fn load_zams_fixture(mut controls: StarControls) -> StarModel {
    controls.initial_mass = 1.0;
    controls.initial_z = 0.02;
    controls.zbase = 0.02;
    controls.okay_to_remesh = true;
    let mut model = load_zams_model(controls, StarJobControls::default())
        .expect("load 1 Msun ZAMS fixture");
    set_hydro_vars(&mut model, false, false).expect("set_hydro_vars");
    model
}

fn zams_1m() -> &'static StarModel {
    static ZAMS: OnceLock<StarModel> = OnceLock::new();
    ZAMS.get_or_init(|| load_zams_fixture(StarControls::default()))
}

fn zams_u_rsp2_1m() -> &'static StarModel {
    static ZAMS_U_RSP2: OnceLock<StarModel> = OnceLock::new();
    ZAMS_U_RSP2.get_or_init(|| {
        let mut model = load_zams_fixture(StarControls {
            u_flag: true,
            rsp2_flag: true,
            ..StarControls::default()
        });
        let nz = model.nz;
        let nvar = model.layout.nvar_hydro;
        let iw = model.layout.i_w.expect("i_w under rsp2_flag");
        fill_vec(&mut model.aux.rsp.w, nz, 1.0e4);
        fill_vec(&mut model.aux.rsp.hp_face, nz, 1.0e9);
        fill_vec(&mut model.aux.etrb, nz, 1.0e8);
        for (k, (u_slot, xh_row)) in model
            .u
            .iter_mut()
            .zip(model.xh.chunks_exact_mut(nvar))
            .enumerate()
        {
            let frac = to_f64(k) / to_f64(nz.max(1));
            *u_slot = -1.0e4 * (0.2 + frac);
            xh_row[iw] = 1.0e4 * (1.0 + 0.1 * frac);
        }
        model.aux.rsp.w.copy_from_slice(
            &model
                .xh
                .chunks_exact(nvar)
                .map(|row| row[iw])
                .collect::<Vec<f64>>(),
        );
        for (et_slot, &w_val) in
            model.aux.etrb.iter_mut().zip(model.aux.rsp.w.iter())
        {
            *et_slot = pow2(w_val);
        }
        model
    })
}

fn zams_rot_1m() -> &'static StarModel {
    static ZAMS_ROT: OnceLock<StarModel> = OnceLock::new();
    ZAMS_ROT.get_or_init(|| {
        let mut model = load_zams_fixture(StarControls {
            rotation_flag: true,
            d_omega_flag: true,
            ..StarControls::default()
        });
        let nz = model.nz;
        let denom = to_f64(nz.saturating_sub(1).max(1));
        for (k, omega_slot) in model.omega.iter_mut().enumerate().take(nz) {
            *omega_slot = 1.0e-4 * (1.0 + to_f64(k) / denom);
        }
        use_xh_to_update_i_rot_and_j_rot(&mut model);
        set_rotation_info(&mut model, false);
        set_hydro_vars(&mut model, false, false).expect("rot set_hydro_vars");
        fill_vec(&mut model.aux.rotmix.d_omega, nz, 1.0e6);
        model
    })
}

fn zams_rti_1m() -> &'static StarModel {
    static ZAMS_RTI: OnceLock<StarModel> = OnceLock::new();
    ZAMS_RTI.get_or_init(|| {
        let mut model = load_zams_fixture(StarControls {
            rti_flag: true,
            ..StarControls::default()
        });
        let nz = model.nz;
        let nvar = model.layout.nvar_hydro;
        let i_rti = model
            .layout
            .i_alpha_rti
            .expect("i_alpha_rti under rti_flag");
        fill_vec(&mut model.aux.alpha_rti, nz, 0.25);
        fill_vec(&mut model.aux.alpha_rti_xh, nz, 0.25);
        fill_vec(&mut model.aux.dpdr_drhodr_info, nz, 1.0e-3);
        for (k, xh_row) in model.xh.chunks_exact_mut(nvar).enumerate() {
            let alpha_val = 0.05 + 0.002 * to_f64(k % 50);
            model.aux.alpha_rti[k] = alpha_val;
            model.aux.alpha_rti_xh[k] = alpha_val;
            xh_row[i_rti] = alpha_val;
        }
        model
    })
}

fn total_species_mass(model: &StarModel, spec_idx: usize) -> f64 {
    let sp = model.species;
    model
        .dm
        .iter()
        .zip(model.xa.chunks_exact(sp))
        .take(model.nz)
        .map(|(&dm_val, row)| dm_val * row[spec_idx])
        .sum()
}

fn total_internal_energy(model: &StarModel) -> f64 {
    model
        .dm
        .iter()
        .zip(model.energy.iter())
        .take(model.nz)
        .map(|(&dm_val, &e_val)| dm_val * e_val)
        .sum()
}

fn make_split_target_dq(model: &StarModel, split_at: usize) -> Vec<f64> {
    let nz = model.nz;
    let mut dq_new = Vec::with_capacity(nz + 1);
    dq_new.extend_from_slice(&model.dq[..split_at]);
    dq_new.push(0.5 * model.dq[split_at]);
    dq_new.push(0.5 * model.dq[split_at]);
    dq_new.extend_from_slice(&model.dq[(split_at + 1)..nz]);
    dq_new
}

fn make_merge_target_dq(model: &StarModel, merge_at: usize) -> Vec<f64> {
    let nz = model.nz;
    let mut dq_new = Vec::with_capacity(nz - 1);
    dq_new.extend_from_slice(&model.dq[..merge_at]);
    dq_new.push(model.dq[merge_at] + model.dq[merge_at + 1]);
    dq_new.extend_from_slice(&model.dq[(merge_at + 2)..nz]);
    dq_new
}

fn build_amr_neutral_profile(model: &mut StarModel) {
    model.override_controls_with("test:cov4a2_mesh_remap_grad", "test setup", |__cfg| {
        let mw = &mut __cfg.mix_wind;
        mw.split_merge_amr_max_iters = 4;
        mw.split_merge_amr_maxlong = 10.0;
        mw.split_merge_amr_maxshort = 10.0;
        mw.split_merge_amr_dq_max = 0.5;
        mw.split_merge_amr_dq_min = 1.0e-12;
    }).unwrap();
}

fn max_dq_zone(model: &StarModel) -> (usize, f64) {
    model.dq[..model.nz].iter().enumerate().fold(
        (0_usize, 0.0_f64),
        |(best_k, best_dq), (k, &dq_k)| {
            if dq_k > best_dq {
                (k, dq_k)
            } else {
                (best_k, best_dq)
            }
        },
    )
}

fn force_uniform_dq_with_tiny_zone(
    model: &mut StarModel,
    tiny_k: usize,
    tiny_dq: f64,
) {
    let nz = model.nz;
    let rest_dq = (1.0 - tiny_dq) / to_f64(nz - 1);
    for (k, dq_slot) in model.dq.iter_mut().enumerate().take(nz) {
        *dq_slot = if k == tiny_k { tiny_dq } else { rest_dq };
    }
    model.set_qs().expect("set_qs");
    model.set_xqs().expect("set_xqs");
    model.set_m_and_dm();
    let mut vol3 = pow(model.r_center, 3.0);
    for k in (0..nz).rev() {
        vol3 += (model.dm[k] / model.rho[k]) / FOUR_THIRDS_PI;
        model.r[k] = pow(vol3, 1.0 / 3.0);
        model.ln_r[k] = log(model.r[k]);
    }
    model.pack_xh();
    model.unpack_xh();
    set_hydro_vars(model, false, false).expect("set_hydro_vars uniform");
}

#[test]
fn classify_new_cells_mixed_grid_counts_all_cell_types() {
    let xq_old = [0.0, 0.25, 0.50, 0.75, 0.90];
    let xq_new = [0.0, 0.25, 0.375, 0.50, 0.90];
    let comes_from = [0, 1, 1, 2, 4];

    let (types, n_unchanged, n_split, n_merge) =
        classify_new_cells(&xq_old, &xq_new, &comes_from)
            .expect("classify_new_cells mixed");

    assert_eq!(n_unchanged, 2);
    assert_eq!(n_split, 2);
    assert_eq!(n_merge, 1);
    assert_eq!(types[0], CellType::Unchanged);
    assert_eq!(types[1], CellType::Split);
    assert_eq!(types[2], CellType::Split);
    assert_eq!(types[3], CellType::Merged);
    assert_eq!(types[4], CellType::Unchanged);
}

#[test]
fn classify_new_cells_mismatched_comes_from_length_returns_invalid_input() {
    let xq_old = [0.0, 0.5];
    let xq_new = [0.0, 0.5];
    let comes_from = [0];

    let err = classify_new_cells(&xq_old, &xq_new, &comes_from)
        .expect_err("length mismatch fails");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn classify_new_cells_comes_from_past_old_nz_returns_invalid_input() {
    let xq_old = [0.0, 0.5];
    let xq_new = [0.0, 0.5];
    let comes_from = [0, 2];

    let err = classify_new_cells(&xq_old, &xq_new, &comes_from)
        .expect_err("out-of-range comes_from fails");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn classify_new_cells_decreasing_xq_order_returns_invalid_input() {
    let xq_old = [0.0, 0.5];
    let xq_new = [0.0, 0.4];
    let comes_from = [0, 1];

    let err = classify_new_cells(&xq_old, &xq_new, &comes_from)
        .expect_err("xq_new < xq_old[comes_from] fails");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn get1_lpp_zone_quad_monotone_reconstructs_full_cell_average() {
    let dq = [0.25, 0.25, 0.25, 0.25];
    let v = [0.10, 0.28, 0.55, 0.90];
    let xq = [0.0, 0.25, 0.50, 0.75];

    let mut c0 = vec![0.0; 4];
    let mut c1 = vec![0.0; 4];
    let mut c2 = vec![0.0; 4];
    for (k, ((s0, s1), s2)) in c0
        .iter_mut()
        .zip(c1.iter_mut())
        .zip(c2.iter_mut())
        .enumerate()
    {
        (*s0, *s1, *s2) = get1_lpp_zone(k, 4, 1, 0, &dq, &v, true);
    }

    for (k, ((&xk, &dk), &vk)) in
        xq.iter().zip(dq.iter()).zip(v.iter()).enumerate()
    {
        let cell_int = get_xq_integral_col(
            k,
            4,
            &xq,
            xk,
            dk,
            2,
            1,
            0,
            &c0,
            &c1,
            Some(&c2),
        )
        .expect("quadratic full-cell integral");
        assert_close("quad_cell_avg", cell_int, dk * vk, 1.0e-13, 1.0e-14);
    }
}

#[test]
fn get1_lpp_zone_quad_steep_boundary_overshoot_clamps_to_zero_limit() {
    let dq = [0.25, 0.25, 0.25, 0.25];
    let v = [0.01, 0.80, 0.90, 0.95];

    let (c0, c1, c2) = get1_lpp_zone(0, 4, 1, 0, &dq, &v, true);
    assert_close("clamped_zero", c0, v[0], 1.0e-15, 1.0e-15);
    assert_eq!(c1.to_bits(), 0.0_f64.to_bits());
    assert_eq!(c2.to_bits(), 0.0_f64.to_bits());
}

#[test]
fn get1_lpp_zone_quad_small_left_slope_exercises_sm1_curvature() {
    let dq = [0.2, 0.2, 0.2, 0.4];
    let v = [0.10, 0.14, 0.36, 0.80];

    let (c0, c1, c2) = get1_lpp_zone(1, 4, 1, 0, &dq, &v, true);
    let recon_avg = c0 + c2 * (dq[1] * dq[1]) / 24.0;
    assert_close("quad_recon_left", recon_avg, v[1], 1.0e-13, 1.0e-14);
    assert!(c1 < 0.0);
}

#[test]
fn get_xq_integral_col_order2_additivity_matches_whole_span() {
    let dq = [0.2, 0.3, 0.3, 0.2];
    let xq = [0.0, 0.2, 0.5, 0.8];
    let v = [0.1, 0.35, 0.70, 0.92];
    let mut c0 = vec![0.0; 4];
    let mut c1 = vec![0.0; 4];
    let mut c2 = vec![0.0; 4];
    for (k, ((s0, s1), s2)) in c0
        .iter_mut()
        .zip(c1.iter_mut())
        .zip(c2.iter_mut())
        .enumerate()
    {
        (*s0, *s1, *s2) = get1_lpp_zone(k, 4, 1, 0, &dq, &v, true);
    }

    let left = get_xq_integral_col(
        3,
        4,
        &xq,
        0.10,
        0.25,
        2,
        1,
        0,
        &c0,
        &c1,
        Some(&c2),
    )
    .expect("left half with k_old_in rewind");
    let right = get_xq_integral_col(
        1,
        4,
        &xq,
        0.35,
        0.35,
        2,
        1,
        0,
        &c0,
        &c1,
        Some(&c2),
    )
    .expect("right half");
    let whole = get_xq_integral_col(
        0,
        4,
        &xq,
        0.10,
        0.60,
        2,
        1,
        0,
        &c0,
        &c1,
        Some(&c2),
    )
    .expect("whole span");

    assert_close("order2_additive", left + right, whole, 1.0e-13, 1.0e-14);
}

#[test]
fn get_xq_integral_col_oob_k_old_in_returns_invalid_input() {
    let xq = [0.0, 0.5];
    let c0 = [1.0, 1.0];
    let c1 = [0.0, 0.0];

    let err = get_xq_integral_col(2, 2, &xq, 0.0, 0.5, 1, 1, 0, &c0, &c1, None)
        .expect_err("k_old_in >= nz_old fails");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn get_old_value_integral_oob_k_old_in_returns_invalid_input() {
    let xq = [0.0, 0.5];
    let dq = [0.5, 0.5];
    let val = [1.0, 2.0];

    let err = get_old_value_integral(2, 2, &xq, &dq, 0.0, 0.5, &val)
        .expect_err("k_old_in >= nz_old fails");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn do_interp_cell_val_linear_profile_reproduces_target_midpoints() {
    let nz_old = 4_usize;
    let old_widths = [0.25, 0.25, 0.25, 0.25];
    let old_bounds = [0.0, 0.25, 0.50, 0.75];
    let val_old: Vec<f64> = old_bounds
        .iter()
        .zip(old_widths.iter())
        .map(|(&bound, &width)| 2.0 + 5.0 * f64::midpoint(bound, bound + width))
        .collect();

    let nz = 5_usize;
    let new_widths = [0.25, 0.125, 0.125, 0.25, 0.25];
    let new_bounds = [0.0, 0.25, 0.375, 0.50, 0.75];
    let mut val_out = vec![0.0; nz];

    do_interp_cell_val(
        nz,
        nz_old,
        2,
        4,
        &mut val_out,
        &val_old,
        &new_bounds,
        &old_bounds,
        &new_widths,
        &old_widths,
    )
    .expect("do_interp_cell_val linear");

    assert_eq!(val_out[0].to_bits(), val_old[0].to_bits());
    assert_eq!(val_out[4].to_bits(), val_old[3].to_bits());
    for ((&out_v, &bound), &width) in val_out
        .iter()
        .zip(new_bounds.iter())
        .zip(new_widths.iter())
        .skip(1)
        .take(3)
    {
        let mid = f64::midpoint(bound, bound + width);
        assert_close("linear_mid", out_v, 2.0 + 5.0 * mid, 1.0e-12, 1.0e-12);
    }
}

#[test]
fn do_interp_cell_val_duplicate_midpoints_returns_invalid_input() {
    let old_bounds = [0.2, 0.2, 0.6];
    let old_widths = [0.2, 0.2, 0.2];
    let val_old = [1.0, 2.0, 3.0];
    let new_bounds = [0.0, 0.4, 0.8];
    let new_widths = [0.4, 0.4, 0.2];
    let mut val_out = vec![0.0; 3];

    let err = do_interp_cell_val(
        3,
        3,
        1,
        3,
        &mut val_out,
        &val_old,
        &new_bounds,
        &old_bounds,
        &new_widths,
        &old_widths,
    )
    .expect_err("duplicate midpoints fail interp_pm");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn solve_cell_lnt_for_energy_round_trips_perturbed_zams_guess() {
    let model = zams_1m();
    let mid = model.nz / 2;
    let sp = model.species;
    let xa_k = &model.xa[mid * sp..(mid + 1) * sp];
    let log_rho = model.lnd[mid] / log(10.0);
    let target_e = 1.05 * model.energy[mid];

    let (lnt_sol, energy_out) = solve_cell_lnt_for_energy(
        model,
        xa_k,
        log_rho,
        target_e,
        model.ln_t[mid],
        1.0e-8,
    )
    .expect("solve_cell_lnt_for_energy converges");

    assert_close("eos_energy_match", energy_out, target_e, 1.0e-7, 0.0);
    assert!(lnt_sol > model.ln_t[mid]);
}

#[test]
fn solve_cell_lnt_for_energy_unphysical_energy_fails_with_stop_false() {
    let model = zams_1m();
    let mid = model.nz / 2;
    let sp = model.species;
    let xa_k = &model.xa[mid * sp..(mid + 1) * sp];

    let err = solve_cell_lnt_for_energy(
        model,
        xa_k,
        0.0,
        1.0e220,
        model.ln_t[mid],
        1.0e-8,
    )
    .expect_err("super-ceiling energy fails EOS root find");
    assert!(matches!(err, StarError::MicrophysicsError(_)));
}

#[test]
fn solve_cell_lnt_for_energy_stop_for_bad_nums_returns_invalid_input() {
    let mut model = zams_1m().clone();
    model.override_controls_with("test:cov4a2_mesh_remap_grad", "test setup", |__cfg| {
        __cfg.stop_for_bad_nums = true;
    }).unwrap();
    let mid = model.nz / 2;
    let sp = model.species;
    let xa_k = &model.xa[mid * sp..(mid + 1) * sp];

    let err = solve_cell_lnt_for_energy(
        &model,
        xa_k,
        0.0,
        1.0e220,
        model.ln_t[mid],
        1.0e-8,
    )
    .expect_err("stop_for_bad_nums triggers fatal_bad_num_error InvalidInput");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn remap_onto_dq_fewer_than_two_zones_returns_invalid_input() {
    let mut model = zams_1m().clone();
    let err = remap_onto_dq(&mut model, &[1.0])
        .expect_err("nz < 2 rejected by build_plan_for_given_dq");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn remap_onto_dq_zero_cell_dq_returns_bad_xq_invalid_input() {
    let mut model = zams_1m().clone();
    let mut dq_new = model.dq[..model.nz].to_vec();
    dq_new[5] = 0.0;
    dq_new[6] += model.dq[5];

    let err = remap_onto_dq(&mut model, &dq_new)
        .expect_err("zero dq produces repeated xq and errors");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn remap_onto_dq_excess_tail_dq_normalizes_total_dq() {
    let mut model = zams_1m().clone();
    let nz = model.nz;
    let mut dq_new = model.dq[..nz].to_vec();
    dq_new[nz - 1] += 5.0e-2;
    let h_before = total_species_mass(&model, 0);

    remap_onto_dq(&mut model, &dq_new)
        .expect("oversummed dq triggers normalization fallback");

    let dq_sum: f64 = model.dq[..model.nz].iter().sum();
    assert_close("normalized_dq_sum", dq_sum, 1.0, 1.0e-12, 1.0e-12);
    assert_close(
        "species0_conserved",
        total_species_mass(&model, 0),
        h_before,
        1.0e-12,
        1.0e-6,
    );
}

#[test]
fn remap_onto_dq_negative_tail_remainder_returns_invalid_input() {
    let mut model = zams_1m().clone();
    let nz = model.nz;
    let mut dq_new = model.dq[..nz].to_vec();
    dq_new[nz - 2] += dq_new[nz - 1];
    dq_new[nz - 1] = -0.5;

    let err = remap_onto_dq(&mut model, &dq_new)
        .expect_err("non-positive last dq triggers fix_tail_dq error");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn remap_onto_dq_equal_count_boundary_shift_remaps_conservatively() {
    let mut model = zams_1m().clone();
    let mid = model.nz / 2;
    let mut dq_new = model.dq[..model.nz].to_vec();
    let shift = 0.25 * dq_new[mid];
    dq_new[mid] -= shift;
    dq_new[mid + 1] += shift;
    let h_before = total_species_mass(&model, 0);

    remap_onto_dq(&mut model, &dq_new)
        .expect("equal-count shifted boundary succeeds");

    assert_close(
        "shift_conserves_h",
        total_species_mass(&model, 0),
        h_before,
        1.0e-12,
        1.0e-6,
    );
}

#[test]
fn remap_onto_dq_near_aligned_boundary_merges_cleanly() {
    let mut model = zams_1m().clone();
    let mid = model.nz / 2;
    let eps = 5.0e-16 * model.dq[mid];
    let mut dq_new = Vec::with_capacity(model.nz);
    dq_new.extend_from_slice(&model.dq[..mid]);
    dq_new.push(model.dq[mid] - eps);
    dq_new.push(model.dq[mid + 1] + eps);
    dq_new.extend_from_slice(&model.dq[(mid + 2)..model.nz]);

    remap_onto_dq(&mut model, &dq_new)
        .expect("sub-1e-15 boundary triggers exact alignment snap");

    assert_eq!(model.nz, dq_new.len());
}

#[test]
fn remap_onto_dq_unbalanced_xa_sum_triggers_cleanup_error() {
    let mut model = zams_1m().clone();
    let mid = model.nz / 2;
    let sp = model.species;
    for slot in &mut model.xa[mid * sp..(mid + 1) * sp] {
        *slot *= 1.5;
    }
    let dq_new = make_split_target_dq(&model, mid);

    let err = remap_onto_dq(&mut model, &dq_new)
        .expect_err("clean_up_fractions_remesh rejects sum mismatch");
    assert!(matches!(err, StarError::MicrophysicsError(_)));
}

#[test]
fn remap_onto_dq_non_decreasing_radius_returns_invalid_input() {
    let mut model = zams_1m().clone();
    let mid = model.nz / 2;
    model.r[mid] = model.r[mid - 1] * 1.1;
    let dq_new = make_split_target_dq(&model, mid);

    let err = remap_onto_dq(&mut model, &dq_new)
        .expect_err("non-decreasing radius rejected by do_lnr_and_lnd");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn remap_onto_dq_rti_flag_interpolates_alpha_rti_across_split() {
    let mut model = zams_rti_1m().clone();
    let mid = model.nz / 2;
    let nz_old = model.nz;
    let dq_new = make_split_target_dq(&model, mid);

    remap_onto_dq(&mut model, &dq_new).expect("rti_flag remap succeeds");

    assert_eq!(model.nz, nz_old + 1);
    assert_eq!(model.aux.alpha_rti_xh.len(), model.nz);
    assert_eq!(model.aux.dpdr_drhodr_info.len(), model.nz);
    assert!(model.aux.alpha_rti.iter().all(|&a| a.is_finite()));
}

#[test]
fn remap_onto_dq_d_omega_flag_short_array_returns_invalid_input() {
    let mut model = zams_rot_1m().clone();
    model.aux.rotmix.d_omega.pop();
    let dq_new = make_split_target_dq(&model, model.nz / 2);

    let err =
        remap_onto_dq(&mut model, &dq_new).expect_err("short d_omega rejected");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn remap_onto_dq_rsp2_short_xh_returns_invalid_input() {
    let mut model = zams_u_rsp2_1m().clone();
    let mid = model.nz / 2;
    model.xh.pop();
    let dq_new = make_split_target_dq(&model, mid);

    let err = remap_onto_dq(&mut model, &dq_new)
        .expect_err("short xh under rsp2_flag rejected");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn remap_onto_dq_rsp2_short_hp_face_returns_invalid_input() {
    let mut model = zams_u_rsp2_1m().clone();
    let mid = model.nz / 2;
    model.aux.rsp.hp_face.pop();
    let dq_new = make_split_target_dq(&model, mid);

    let err = remap_onto_dq(&mut model, &dq_new)
        .expect_err("short hp_face under rsp2_flag rejected");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn remap_onto_dq_u_rsp2_with_trace_conservation_preserves_ke() {
    let mut model = zams_u_rsp2_1m().clone();
    let nz = model.nz;
    let nvar = model.layout.nvar_hydro;
    let iw = model.layout.i_w.expect("i_w under rsp2_flag");
    let small_w = 1.0e-3;
    model.u.fill(-1.0e-3);
    fill_vec(&mut model.aux.rsp.w, nz, small_w);
    fill_vec(&mut model.aux.etrb, nz, pow2(small_w));
    for xh_row in model.xh.chunks_exact_mut(nvar) {
        xh_row[iw] = small_w;
    }
    model.pack_xh();
    model.override_controls_with("test:cov4a2_mesh_remap_grad", "test setup", |__cfg| {
        __cfg.mix_wind.trace_mesh_adjust_error_in_conservation = true;
    }).unwrap();
    let dq_new = make_split_target_dq(&model, model.nz / 2);

    remap_onto_dq(&mut model, &dq_new)
        .expect("u_flag + rsp2_flag conservation trace passes");

    assert!(model.aux.mesh_adjust_ke_conservation < 1.0e-10);
    assert!(model.aux.mesh_adjust_eturb_conservation < 1.0e-10);
}

#[test]
fn remap_onto_dq_v_flag_with_trace_conservation_preserves_ke() {
    let mut model = zams_1m().clone();
    model.set_v_flag(true).expect("set_v_flag");
    for (k, v_slot) in model.v.iter_mut().enumerate().take(model.nz) {
        *v_slot = -1.0e4 * (1.0 - to_f64(k) / to_f64(model.nz));
    }
    model.pack_xh();
    model.override_controls_with("test:cov4a2_mesh_remap_grad", "test setup", |__cfg| {
        __cfg.mix_wind.trace_mesh_adjust_error_in_conservation = true;
    }).unwrap();
    let dq_new = make_split_target_dq(&model, model.nz / 2);

    remap_onto_dq(&mut model, &dq_new)
        .expect("v_flag conservation trace passes");

    assert!(model.aux.mesh_adjust_ke_conservation < 1.0e-10);
}

#[test]
fn remap_onto_dq_trace_ie_mismatch_reports_show_errors() {
    let mut model = zams_1m().clone();
    let mid = model.nz / 2;
    model.override_controls_with("test:cov4a2_mesh_remap_grad", "test setup", |__cfg| {
        __cfg.mix_wind.mesh_adjust_get_t_from_e = false;
    }).unwrap();
    model.override_controls_with("test:cov4a2_mesh_remap_grad", "test setup", |__cfg| {
        __cfg.mix_wind.trace_mesh_adjust_error_in_conservation = true;
    }).unwrap();
    model.energy[mid] *= 10.0;
    let dq_new = make_merge_target_dq(&model, mid);

    let err = remap_onto_dq(&mut model, &dq_new)
        .expect_err("large IE mismatch with trace triggers show_errors err");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn remap_onto_dq_nan_energy_with_get_t_from_e_returns_error() {
    let mut model = zams_1m().clone();
    let mid = model.nz / 2;
    model.energy[mid] = f64::NAN;
    let dq_new = make_split_target_dq(&model, mid);

    let err = remap_onto_dq(&mut model, &dq_new)
        .expect_err("NaN old energy rejected before remapping T");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn remap_onto_dq_negative_lnt_after_blend_returns_error() {
    let mut model = zams_1m().clone();
    let mid = model.nz / 2;
    model.override_controls_with("test:cov4a2_mesh_remap_grad", "test setup", |__cfg| {
        __cfg.mix_wind.mesh_adjust_get_t_from_e = false;
    }).unwrap();
    model.ln_t[mid] = -1.0;
    model.ln_t[mid + 1] = -1.0;
    let dq_new = make_split_target_dq(&model, mid);

    let err = remap_onto_dq(&mut model, &dq_new)
        .expect_err("negative ln_t rejected after remapping");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn remap_onto_dq_steep_three_species_profile_conserves_after_lpp_clamp() {
    let mut model = zams_1m().clone();
    let mid = model.nz / 2;
    let sp = model.species;
    assert!(sp >= 3);
    for (k, row) in model.xa.chunks_exact_mut(sp).enumerate() {
        row.fill(0.0);
        if k <= mid {
            row[0] = 0.9;
            row[1] = 0.09;
            row[2] = 0.01;
        } else {
            row[0] = 0.01;
            row[1] = 0.90;
            row[2] = 0.09;
        }
    }
    let h_before = total_species_mass(&model, 0);
    let dq_new = make_split_target_dq(&model, mid);

    remap_onto_dq(&mut model, &dq_new)
        .expect("steep step profile triggers LPP clamp safely");

    assert_close(
        "lpp_clamp_conserves_h",
        total_species_mass(&model, 0),
        h_before,
        1.0e-12,
        1.0e-6,
    );
}

#[test]
fn remap_onto_dq_positive_max_rel_delta_ie_clamps_candidate_energy() {
    let mut model = zams_1m().clone();
    let mid = model.nz / 2;
    model.override_controls_with("test:cov4a2_mesh_remap_grad", "test setup", |__cfg| {
        __cfg.mix_wind.max_rel_delta_ie_for_mesh_total_energy_balance = 0.5;
    }).unwrap();
    model.energy[mid] = 1.0e-3;
    let dq_new = make_split_target_dq(&model, mid);

    remap_onto_dq(&mut model, &dq_new)
        .expect("negative delta_e exceeding energy falls back to avg_energy");

    assert!(model.energy[mid].is_finite() && model.energy[mid] > 0.0);
}

#[test]
fn remap_onto_dq_consumes_zero_change_cached_plan_from_plan_mesh() {
    let mut model = zams_1m().clone();
    let nz = model.nz;
    model.override_controls_with("test:cov4a2_mesh_remap_grad", "test setup", |__cfg| {
        let mw = &mut __cfg.mix_wind;
        mw.min_dq_for_split = 1.0;
        mw.max_dq = 1.0;
        mw.max_surface_cell_dq = 1.0;
        mw.max_center_cell_dq = 1.01 / to_f64(nz);
        mw.min_surface_cell_dq = 0.0;
        mw.mesh_ok_to_merge = false;
        mw.mesh_max_allowed_ratio = 2.0;
    }).unwrap();
    force_uniform_dq_with_tiny_zone(&mut model, 0, 1.0 / to_f64(nz));
    let cfg = MeshFunctionConfig::from_controls(&model.controls);
    let (dq_ret, ns, nm) = plan_mesh(&model, &cfg);
    assert_eq!(ns + nm, 0);

    remap_onto_dq(&mut model, &dq_ret)
        .expect("cached 0-change plan runs and clamps mesh_max_allowed_ratio");

    assert_close(
        "clamped_ratio",
        model.controls.mix_wind.mesh_max_allowed_ratio,
        2.5,
        1.0e-15,
        1.0e-15,
    );
}

#[test]
fn remap_onto_dq_consumes_amr_cached_plan_from_plan_mesh() {
    let mut model = zams_1m().clone();
    model.override_controls_with("test:cov4a2_mesh_remap_grad", "test setup", |__cfg| {
        __cfg.mix_wind.use_split_merge_amr = true;
    }).unwrap();
    build_amr_neutral_profile(&mut model);
    let (_, max_dq) = max_dq_zone(&model);
    model.override_controls_with("test:cov4a2_mesh_remap_grad", "test setup", |__cfg| {
        __cfg.mix_wind.split_merge_amr_dq_min = 0.0;
        __cfg.mix_wind.split_merge_amr_dq_max = 0.5 * max_dq;
    }).unwrap();
    let cfg = MeshFunctionConfig::from_controls(&model.controls);
    let (dq_ret, ns, nm) = plan_mesh(&model, &cfg);
    assert!(ns + nm > 0);
    let nz_before = model.nz;

    remap_onto_dq(&mut model, &dq_ret)
        .expect("cached SplitMergeAmr plan executes remesh_split_merge");

    assert!(model.nz > nz_before);
}

#[test]
fn remap_onto_dq_propagates_deferred_error_from_plan_mesh() {
    let mut model = zams_1m().clone();
    model.override_controls_with("test:cov4a2_mesh_remap_grad", "test setup", |__cfg| {
        __cfg.rsp2_flag = true;
        __cfg.mix_wind.use_split_merge_amr = true;
    }).unwrap();
    let cfg = MeshFunctionConfig::from_controls(&model.controls);
    let (dq_ret, _, _) = plan_mesh(&model, &cfg);

    let err = remap_onto_dq(&mut model, &dq_ret)
        .expect_err("DeferredError propagated by remap_onto_dq");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn remap_onto_dq_bypasses_stale_cached_plan_on_dq_mismatch() {
    let mut model = zams_1m().clone();
    model.override_controls_with("test:cov4a2_mesh_remap_grad", "test setup", |__cfg| {
        __cfg.mesh_delta_coeff = 0.5;
    }).unwrap();
    let cfg = MeshFunctionConfig::from_controls(&model.controls);
    let _ = try_plan_standard_mesh(&model, &cfg);
    let (dq_ret, ns, nm) = plan_mesh(&model, &cfg);
    assert!(dq_ret.len() >= 2 && ns + nm > 0);

    let custom_dq = make_split_target_dq(&model, model.nz / 2);
    let nz_before = model.nz;
    remap_onto_dq(&mut model, &custom_dq)
        .expect("mismatched dq_new bypasses cached plan");

    assert_eq!(model.nz, nz_before + 1);
}

#[test]
fn do_prune_mesh_surface_same_nz_is_exact_noop() {
    let mut model = zams_1m().clone();
    let nz_old = model.nz;
    let xh_snap = model.xh.clone();

    do_prune_mesh_surface(&mut model, nz_old)
        .expect("nz_new == nz_old succeeds");

    assert_eq!(model.nz, nz_old);
    assert_eq!(model.xh, xh_snap);
}

#[test]
fn do_prune_mesh_surface_zero_or_oversized_nz_returns_invalid_input() {
    let mut model = zams_1m().clone();
    let nz_old = model.nz;

    assert!(matches!(
        do_prune_mesh_surface(&mut model, 0),
        Err(StarError::InvalidInput(_))
    ));
    assert!(matches!(
        do_prune_mesh_surface(&mut model, nz_old + 1),
        Err(StarError::InvalidInput(_))
    ));
}

#[test]
fn do_prune_mesh_surface_preserves_interior_rot_rti_domega_arrays() {
    let mut model = load_zams_fixture(StarControls {
        rotation_flag: true,
        d_omega_flag: true,
        rti_flag: true,
        ..StarControls::default()
    });
    let nz_old = model.nz;
    fill_vec(&mut model.aux.rotmix.d_omega, nz_old, 7.5e5);
    fill_vec(&mut model.aux.dpdr_drhodr_info, nz_old, 2.25e-2);
    model.aux.rotmix.d_omega[nz_old - 1] = 9.9e5;
    model.aux.dpdr_drhodr_info[nz_old - 1] = 4.5e-2;
    let keep = nz_old - 10;
    let center_lnt = model.ln_t[nz_old - 1];

    do_prune_mesh_surface(&mut model, keep)
        .expect("prune with rotation + d_omega + rti");

    assert_eq!(model.nz, keep);
    assert_eq!(model.ln_t[keep - 1].to_bits(), center_lnt.to_bits());
    assert_eq!(
        model.aux.rotmix.d_omega[keep - 1].to_bits(),
        9.9e5_f64.to_bits()
    );
    assert_eq!(
        model.aux.dpdr_drhodr_info[keep - 1].to_bits(),
        4.5e-2_f64.to_bits()
    );
}

#[test]
fn do_prune_mesh_surface_short_xh_returns_invalid_input() {
    let mut model = zams_1m().clone();
    let nz_old = model.nz;
    model.xh.pop();

    let err = do_prune_mesh_surface(&mut model, nz_old - 5)
        .expect_err("short xh rejected by do_prune_mesh_surface");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn do_prune_mesh_surface_short_j_rot_returns_invalid_input() {
    let mut model = zams_rot_1m().clone();
    let nz_old = model.nz;
    model.j_rot.pop();

    let err = do_prune_mesh_surface(&mut model, nz_old - 5)
        .expect_err("short j_rot rejected by do_prune_mesh_surface");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn do_prune_mesh_surface_short_d_omega_returns_invalid_input() {
    let mut model = zams_rot_1m().clone();
    let nz_old = model.nz;
    model.aux.rotmix.d_omega.pop();

    let err = do_prune_mesh_surface(&mut model, nz_old - 5)
        .expect_err("short d_omega rejected by do_prune_mesh_surface");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn do_prune_mesh_surface_short_dpdr_returns_invalid_input() {
    let mut model = zams_rti_1m().clone();
    let nz_old = model.nz;
    model.aux.dpdr_drhodr_info.pop();

    let err = do_prune_mesh_surface(&mut model, nz_old - 5)
        .expect_err("short dpdr_drhodr_info rejected");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn do_prune_mesh_surface_short_rotmix_array_returns_invalid_input() {
    let mut model = zams_rot_1m().clone();
    let nz_old = model.nz;
    model.aux.rotmix.d_es.pop();

    let err = do_prune_mesh_surface(&mut model, nz_old - 5)
        .expect_err("short d_es rejected by do_prune_mesh_surface");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn get1_grad_linear_profile_matches_exact_slope() {
    let d_left = 2.0;
    let d_rght = 6.0;
    let d_cntr = d_left + d_rght;
    let v_c = 10.0;
    let v_r = v_c + 4.0 * d_rght;
    let v_l = v_c - 4.0 * d_left;

    let grad = get1_grad(v_l, v_c, v_r, d_left, d_cntr, d_rght);
    assert_close("exact_linear_grad", grad, 4.0, 1.0e-13, 1.0e-13);
}

#[test]
fn get1_grad_opposing_slopes_limits_to_zero() {
    assert_eq!(
        get1_grad(10.0, 20.0, 15.0, 1.0, 1.0, 1.0).to_bits(),
        0.0_f64.to_bits()
    );
    assert_eq!(minmod3(-1.0, 2.0, -3.0).to_bits(), 0.0_f64.to_bits());
}

#[test]
fn get1_grad_non_positive_spacing_returns_zero() {
    assert_eq!(
        get1_grad(1.0, 2.0, 3.0, 0.0, 1.0, 1.0).to_bits(),
        0.0_f64.to_bits()
    );
}

#[test]
fn preview_split_merge_amr_rsp2_flag_returns_invalid_input() {
    let mut model = zams_1m().clone();
    model.override_controls_with("test:cov4a2_mesh_remap_grad", "test setup", |__cfg| {
        __cfg.rsp2_flag = true;
    }).unwrap();
    let err = preview_split_merge_amr(&model)
        .expect_err("rsp2_flag rejected by AMR preview");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn preview_split_merge_amr_disabled_remesh_returns_zero_counts() {
    let mut model = zams_1m().clone();
    model.override_controls_with("test:cov4a2_mesh_remap_grad", "test setup", |__cfg| {
        __cfg.okay_to_remesh = false;
    }).unwrap();

    let counts = preview_split_merge_amr(&model)
        .expect("okay_to_remesh false skips preview");
    assert_eq!(counts, (0, 0));
}

#[test]
fn preview_split_merge_amr_emergency_split_counts_split() {
    let mut model = zams_1m().clone();
    build_amr_neutral_profile(&mut model);
    let (_, max_dq) = max_dq_zone(&model);
    model.override_controls_with("test:cov4a2_mesh_remap_grad", "test setup", |__cfg| {
        __cfg.mix_wind.split_merge_amr_max_iters = 0;
        __cfg.mix_wind.split_merge_amr_dq_min = 0.0;
        __cfg.mix_wind.split_merge_amr_dq_max = 0.5 * max_dq;
    }).unwrap();

    let (n_splits, n_merges) = preview_split_merge_amr(&model)
        .expect("oversized cell triggers emergency split in preview");
    assert!(n_splits >= 1);
    assert_eq!(n_merges, 0);
}

#[test]
fn remesh_split_merge_equal_split_density_amr_splits_preserving_mass() {
    let mut model = zams_1m().clone();
    build_amr_neutral_profile(&mut model);
    let (_, max_dq) = max_dq_zone(&model);
    model.override_controls_with("test:cov4a2_mesh_remap_grad", "test setup", |__cfg| {
        __cfg.mix_wind.equal_split_density_amr = true;
        __cfg.mix_wind.split_merge_amr_dq_min = 0.0;
        __cfg.mix_wind.split_merge_amr_dq_max = 0.5 * max_dq;
    }).unwrap();
    let nz_before = model.nz;
    let h_before = total_species_mass(&model, 0);

    let (ns, _) = remesh_split_merge(&mut model)
        .expect("equal_split_density_amr splits safely");

    assert!(ns >= 1 && model.nz > nz_before);
    assert_close(
        "equal_split_h",
        total_species_mass(&model, 0),
        h_before,
        1.0e-12,
        1.0e-6,
    );
}

#[test]
fn remesh_split_merge_u_flag_negative_velocity_preserves_sign() {
    let mut model = zams_1m().clone();
    model.set_u_flag(true).expect("set_u_flag");
    build_amr_neutral_profile(&mut model);
    let nz0 = model.nz;
    for (k, u_slot) in model.u.iter_mut().enumerate().take(nz0) {
        *u_slot = -1.0e4 * (1.0 + to_f64(k) / to_f64(nz0));
    }
    model.pack_xh();
    model.override_controls_with("test:cov4a2_mesh_remap_grad", "test setup", |__cfg| {
        __cfg.mix_wind.split_merge_amr_dq_max = 0.005;
        __cfg.mix_wind.split_merge_amr_dq_min = 0.0005;
    }).unwrap();
    let h_before = total_species_mass(&model, 0);

    let (ns, nm) =
        remesh_split_merge(&mut model).expect("u_flag split+merge succeeds");

    assert!(ns + nm > 0);
    assert!(model.u[..model.nz].iter().all(|&u_v| u_v <= 0.0));
    assert_close(
        "u_flag_amr_h",
        total_species_mass(&model, 0),
        h_before,
        1.0e-12,
        1.0e-6,
    );
}

#[test]
fn remesh_split_merge_v_flag_center_split_keeps_finite_velocities() {
    let mut model = zams_1m().clone();
    model.set_v_flag(true).expect("set_v_flag");
    build_amr_neutral_profile(&mut model);
    let nz0 = model.nz;
    model.v_center = -5.0e3;
    for (k, v_slot) in model.v.iter_mut().enumerate().take(nz0) {
        *v_slot = -1.0e4 * (0.1 + to_f64(k) / to_f64(nz0));
    }
    model.pack_xh();
    model.override_controls_with("test:cov4a2_mesh_remap_grad", "test setup", |__cfg| {
        __cfg.mix_wind.split_merge_amr_max_iters = 0;
        __cfg.mix_wind.split_merge_amr_dq_max = 1.0 / to_f64(nz0);
    }).unwrap();
    force_uniform_dq_with_tiny_zone(&mut model, nz0 - 1, 0.25);

    let (ns, _) =
        remesh_split_merge(&mut model).expect("v_flag center split succeeds");

    assert!(ns >= 1);
    assert!(model.v[..model.nz].iter().all(|&v_val| v_val.is_finite()));
}

#[test]
fn remesh_split_merge_rti_flag_surface_split_preserves_alpha() {
    let mut model = zams_rti_1m().clone();
    build_amr_neutral_profile(&mut model);
    model.override_controls_with("test:cov4a2_mesh_remap_grad", "test setup", |__cfg| {
        __cfg.mix_wind.split_merge_amr_max_iters = 0;
        __cfg.mix_wind.split_merge_amr_dq_max = 0.02;
    }).unwrap();
    force_uniform_dq_with_tiny_zone(&mut model, 0, 0.15);
    let alpha0 = model.aux.alpha_rti[0];

    let (ns, _) = remesh_split_merge(&mut model)
        .expect("rti_flag surface split succeeds");

    assert!(ns >= 1);
    assert_close("rti_surface0", model.aux.alpha_rti[0], alpha0, 1.0e-15, 0.0);
    assert_close("rti_surface1", model.aux.alpha_rti[1], alpha0, 1.0e-15, 0.0);
}

#[test]
fn remesh_split_merge_rti_flag_interior_tiny_alpha_stays_nonnegative() {
    let mut model = zams_rti_1m().clone();
    build_amr_neutral_profile(&mut model);
    let nz0 = model.nz;
    let mid = nz0 / 2;
    model.aux.alpha_rti[mid] = 1.0e-98;
    model.aux.alpha_rti[mid + 1] = 1.0;
    model.override_controls_with("test:cov4a2_mesh_remap_grad", "test setup", |__cfg| {
        __cfg.mix_wind.split_merge_amr_max_iters = 0;
        __cfg.mix_wind.split_merge_amr_dq_max = 0.02;
    }).unwrap();
    force_uniform_dq_with_tiny_zone(&mut model, mid, 0.15);

    let (ns, _) = remesh_split_merge(&mut model)
        .expect("rti_flag tiny interior split succeeds");

    assert!(ns >= 1);
    assert!(model.aux.alpha_rti[..model.nz].iter().all(|&a| a >= 0.0));
}

#[test]
fn remesh_split_merge_rti_flag_merges_cells_conserving_mass() {
    let mut model = zams_rti_1m().clone();
    build_amr_neutral_profile(&mut model);
    model.override_controls_with("test:cov4a2_mesh_remap_grad", "test setup", |__cfg| {
        __cfg.mix_wind.split_merge_amr_max_iters = 0;
        __cfg.mix_wind.split_merge_amr_dq_min = 0.002;
    }).unwrap();
    let h_before = total_species_mass(&model, 0);

    let (_, nm) = remesh_split_merge(&mut model)
        .expect("rti_flag emergency merge succeeds");

    assert!(nm >= 1);
    assert_close(
        "rti_merge_h",
        total_species_mass(&model, 0),
        h_before,
        1.0e-12,
        1.0e-6,
    );
}

#[test]
fn remesh_split_merge_rotation_flag_conserves_angular_momentum_across_merges() {
    let mut model = zams_rot_1m().clone();
    build_amr_neutral_profile(&mut model);
    model.override_controls_with("test:cov4a2_mesh_remap_grad", "test setup", |__cfg| {
        __cfg.mix_wind.split_merge_amr_max_iters = 0;
        __cfg.mix_wind.split_merge_amr_dq_min = 0.002;
    }).unwrap();
    let j_before = total_angular_momentum(&model);

    let (_, nm) =
        remesh_split_merge(&mut model).expect("rotation_flag merge succeeds");

    assert!(nm >= 1);
    assert_close(
        "rot_j_conserved",
        total_angular_momentum(&model),
        j_before,
        1.0e-10,
        1.0e-10,
    );
}

#[test]
fn remesh_split_merge_rotation_center_merge_conserves_j() {
    let mut model = zams_rot_1m().clone();
    build_amr_neutral_profile(&mut model);
    let nz0 = model.nz;
    model.override_controls_with("test:cov4a2_mesh_remap_grad", "test setup", |__cfg| {
        __cfg.mix_wind.split_merge_amr_max_iters = 0;
        __cfg.mix_wind.split_merge_amr_dq_min = 5.0e-4;
        __cfg.mix_wind.split_merge_amr_dq_max = 0.05;
    }).unwrap();
    force_uniform_dq_with_tiny_zone(&mut model, nz0 - 1, 1.0e-4);
    let j_before = total_angular_momentum(&model);

    let (_, nm) =
        remesh_split_merge(&mut model).expect("rotation center merge succeeds");

    assert!(nm >= 1);
    assert_close(
        "rot_center_j",
        total_angular_momentum(&model),
        j_before,
        1.0e-10,
        1.0e-10,
    );
}

#[test]
fn remesh_split_merge_hybrid_zoning_fraction_conserves_mass() {
    let mut model = zams_1m().clone();
    build_amr_neutral_profile(&mut model);
    model.override_controls_with("test:cov4a2_mesh_remap_grad", "test setup", |__cfg| {
        let mw = &mut __cfg.mix_wind;
        mw.split_merge_amr_hybrid_zoning = true;
        mw.split_merge_amr_r_core_cm = 0.0;
        mw.split_merge_amr_nz_r_core_fraction = 0.25;
        mw.split_merge_amr_mesh_delta_coeff = 0.8;
        mw.split_merge_amr_max_iters = 4;
    }).unwrap();
    let h_before = total_species_mass(&model, 0);

    let _ = remesh_split_merge(&mut model)
        .expect("hybrid_zoning fraction runs cleanly");

    assert_close(
        "hybrid_conserves_h",
        total_species_mass(&model, 0),
        h_before,
        1.0e-12,
        1.0e-6,
    );
}

#[test]
fn remesh_split_merge_core_ignore_flags_conserve_mass() {
    let mut model = zams_1m().clone();
    build_amr_neutral_profile(&mut model);
    model.override_controls_with("test:cov4a2_mesh_remap_grad", "test setup", |__cfg| {
        let mw = &mut __cfg.mix_wind;
        mw.split_amr_ignore_core_cells = true;
        mw.merge_amr_ignore_core_cells = true;
        mw.split_amr_logt_for_ignore_core_cells = 6.5;
        mw.merge_amr_logt_for_ignore_core_cells = 6.5;
        mw.split_merge_amr_max_iters = 4;
    }).unwrap();
    let h_before = total_species_mass(&model, 0);

    let _ =
        remesh_split_merge(&mut model).expect("core ignore flags run cleanly");

    assert_close(
        "core_ignore_h",
        total_species_mass(&model, 0),
        h_before,
        1.0e-12,
        1.0e-6,
    );
}

#[test]
fn remesh_split_merge_flipped_hybrid_zoning_with_r_core_conserves_mass() {
    let mut model = zams_1m().clone();
    build_amr_neutral_profile(&mut model);
    let mid = model.nz / 2;
    let r_mid = model.r[mid];
    model.override_controls_with("test:cov4a2_mesh_remap_grad", "test setup", |__cfg| {
        let mw = &mut __cfg.mix_wind;
        mw.split_merge_amr_flipped_hybrid_zoning = true;
        mw.split_merge_amr_r_core_cm = r_mid;
        mw.split_merge_amr_max_iters = 4;
    }).unwrap();
    let h_before = total_species_mass(&model, 0);

    let _ =
        remesh_split_merge(&mut model).expect("flipped_hybrid_zoning succeeds");

    assert_close(
        "flipped_hybrid_h",
        total_species_mass(&model, 0),
        h_before,
        1.0e-12,
        1.0e-6,
    );
}

#[test]
fn remesh_split_merge_u_flag_compression_limit_inhibit_runs_cleanly() {
    let mut model = zams_1m().clone();
    model.set_u_flag(true).expect("set_u_flag");
    build_amr_neutral_profile(&mut model);
    let nz0 = model.nz;
    for (k, u_slot) in model.u.iter_mut().enumerate().take(nz0) {
        *u_slot = 1.0e5 * (to_f64(k) / to_f64(nz0));
    }
    model.pack_xh();
    model.override_controls_with("test:cov4a2_mesh_remap_grad", "test setup", |__cfg| {
        let mw = &mut __cfg.mix_wind;
        mw.merge_amr_max_abs_du_div_cs = 0.05;
        mw.merge_amr_du_div_cs_limit_only_for_compression = true;
        mw.merge_amr_inhibit_at_jumps = true;
        mw.split_merge_amr_maxshort = 0.1;
        mw.split_merge_amr_max_iters = 4;
    }).unwrap();

    let _ = remesh_split_merge(&mut model)
        .expect("compression du/cs inhibitor succeeds");
}

#[test]
fn remesh_split_merge_one_cell_u_flag_velocity_check_returns_error() {
    let mut model = zams_1m().clone();
    model.set_u_flag(true).expect("set_u_flag");
    model.resize_zones(1);
    model.dq[0] = 1.0;
    model.tau[0] = 1.0;
    model.opacity[0] = 1.0;
    model.dm[0] = model.xmstar;
    model.rmid[0] = 1.0e10;
    model.csound[0] = 1.0e6;
    model.override_controls_with("test:cov4a2_mesh_remap_grad", "test setup", |__cfg| {
        let mw = &mut __cfg.mix_wind;
        mw.split_merge_amr_max_iters = 2;
        mw.split_merge_amr_dq_max = 10.0;
        mw.merge_amr_max_abs_du_div_cs = 0.5;
        mw.merge_amr_du_div_cs_limit_only_for_compression = false;
    }).unwrap();

    let err = remesh_split_merge(&mut model)
        .expect_err("1-cell mesh with velocity limit fails on v(2)");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn remesh_split_merge_avoid_repeated_remesh_halts_emergency_loop() {
    let mut model = zams_1m().clone();
    build_amr_neutral_profile(&mut model);
    model.override_controls_with("test:cov4a2_mesh_remap_grad", "test setup", |__cfg| {
        __cfg.mix_wind.split_merge_amr_avoid_repeated_remesh = true;
    }).unwrap();
    model.override_controls_with("test:cov4a2_mesh_remap_grad", "test setup", |__cfg| {
        __cfg.mix_wind.split_merge_amr_max_iters = 2;
        __cfg.mix_wind.split_merge_amr_dq_max = 0.002;
    }).unwrap();

    let (ns, _) = remesh_split_merge(&mut model)
        .expect("avoid_repeated_remesh stops repeated emergency splits");
    assert!(ns >= 1);
}

#[test]
fn remesh_split_merge_rsp_flag_skips_luminosity_remapping() {
    let mut model = zams_1m().clone();
    build_amr_neutral_profile(&mut model);
    let (_, max_dq) = max_dq_zone(&model);
    model.override_controls_with("test:cov4a2_mesh_remap_grad", "test setup", |__cfg| {
        __cfg.rsp_flag = true;
        __cfg.mix_wind.split_merge_amr_max_iters = 0;
        __cfg.mix_wind.split_merge_amr_dq_min = 0.0;
        __cfg.mix_wind.split_merge_amr_dq_max = 0.5 * max_dq;
    }).unwrap();
    let lum0 = model.lum[0];

    let (ns, _) =
        remesh_split_merge(&mut model).expect("rsp_flag split succeeds");

    assert!(ns >= 1);
    assert_eq!(model.lum[0].to_bits(), lum0.to_bits());
}

#[test]
fn remesh_split_merge_large_min_dm_triggers_density_split_fallback() {
    let mut model = zams_1m().clone();
    build_amr_neutral_profile(&mut model);
    let nz0 = model.nz;
    model.override_controls_with("test:cov4a2_mesh_remap_grad", "test setup", |__cfg| {
        __cfg.mix_wind.split_merge_amr_max_iters = 0;
        __cfg.mix_wind.split_merge_amr_dq_min = 0.1;
        __cfg.mix_wind.split_merge_amr_dq_max = 0.2;
    }).unwrap();
    force_uniform_dq_with_tiny_zone(&mut model, nz0 / 2, 0.30);

    let (ns, _) = remesh_split_merge(&mut model)
        .expect("dm_l < min_dm density fallback splits cleanly");

    assert!(ns >= 1);
}

#[test]
fn remesh_split_merge_negative_split_energy_falls_back_to_parent_energy() {
    let mut model = zams_1m().clone();
    build_amr_neutral_profile(&mut model);
    let nz0 = model.nz;
    let mid = nz0 - 2;
    model.energy[mid - 1] = 100.0 * model.energy[mid];
    model.energy[mid + 1] = 0.0;
    model.override_controls_with("test:cov4a2_mesh_remap_grad", "test setup", |__cfg| {
        __cfg.mix_wind.split_merge_amr_max_iters = 0;
        __cfg.mix_wind.split_merge_amr_dq_max = 0.40;
    }).unwrap();
    force_uniform_dq_with_tiny_zone(&mut model, mid, 0.60);
    let ie_before = total_internal_energy(&model);

    let (ns, _) = remesh_split_merge(&mut model)
        .expect("energy gradient clamp falls back safely");

    assert!(ns >= 1);
    assert_close(
        "fallback_ie_conserved",
        total_internal_energy(&model),
        ie_before,
        1.0e-12,
        1.0e-6,
    );
}

#[test]
fn remesh_split_merge_nan_tau_returns_invalid_input() {
    let mut model = zams_1m().clone();
    build_amr_neutral_profile(&mut model);
    let (k_max, max_dq) = max_dq_zone(&model);
    model.tau[k_max] = f64::NAN;
    model.override_controls_with("test:cov4a2_mesh_remap_grad", "test setup", |__cfg| {
        __cfg.mix_wind.split_merge_amr_max_iters = 0;
        __cfg.mix_wind.split_merge_amr_dq_min = 0.0;
        __cfg.mix_wind.split_merge_amr_dq_max = 0.5 * max_dq;
    }).unwrap();

    let err = remesh_split_merge(&mut model)
        .expect_err("NaN optical depth fails do_split");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn remesh_split_merge_cleared_rmid_start_reallocates_buffer() {
    let mut model = zams_1m().clone();
    model.aux.rmid_start.clear();
    build_amr_neutral_profile(&mut model);
    let (_, max_dq) = max_dq_zone(&model);
    model.override_controls_with("test:cov4a2_mesh_remap_grad", "test setup", |__cfg| {
        __cfg.mix_wind.split_merge_amr_max_iters = 0;
        __cfg.mix_wind.split_merge_amr_dq_min = 0.0;
        __cfg.mix_wind.split_merge_amr_dq_max = 0.5 * max_dq;
    }).unwrap();

    let (ns, _) = remesh_split_merge(&mut model)
        .expect("cleared rmid_start grows cleanly during remesh");
    assert!(ns >= 1);
    assert_eq!(model.aux.rmid_start.len(), model.nz);
}

#[test]
fn remesh_split_merge_nonpositive_energy_returns_invalid_input() {
    let mut model = zams_1m().clone();
    build_amr_neutral_profile(&mut model);
    model.override_controls_with("test:cov4a2_mesh_remap_grad", "test setup", |__cfg| {
        __cfg.mix_wind.split_merge_amr_max_iters = 0;
        __cfg.mix_wind.split_merge_amr_dq_min = 0.002;
    }).unwrap();
    model.energy[0] = -1.0;

    let err = remesh_split_merge(&mut model)
        .expect_err("non-positive energy fails get_cell_energies");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn remesh_split_merge_bad_eos_without_stop_terminates_cleanly() {
    let mut model = zams_1m().clone();
    build_amr_neutral_profile(&mut model);
    let (k_max, max_dq) = max_dq_zone(&model);
    model.override_controls_with("test:cov4a2_mesh_remap_grad", "test setup", |__cfg| {
        __cfg.stop_for_bad_nums = false;
    }).unwrap();
    model.energy[k_max] = 1.0e220;
    model.override_controls_with("test:cov4a2_mesh_remap_grad", "test setup", |__cfg| {
        __cfg.mix_wind.split_merge_amr_max_iters = 0;
        __cfg.mix_wind.split_merge_amr_dq_min = 0.0;
        __cfg.mix_wind.split_merge_amr_dq_max = 0.5 * max_dq;
    }).unwrap();

    let err = remesh_split_merge(&mut model).expect_err(
        "unattainable energy terminates when stop_for_bad_nums is false",
    );
    assert!(matches!(err, StarError::Terminated { .. }));
}

#[test]
fn remesh_split_merge_stop_for_bad_nums_propagates_eos_failure() {
    let mut model = zams_1m().clone();
    build_amr_neutral_profile(&mut model);
    let (k_max, max_dq) = max_dq_zone(&model);
    model.override_controls_with("test:cov4a2_mesh_remap_grad", "test setup", |__cfg| {
        __cfg.stop_for_bad_nums = true;
    }).unwrap();
    model.energy[k_max] = 1.0e220;
    model.override_controls_with("test:cov4a2_mesh_remap_grad", "test setup", |__cfg| {
        __cfg.mix_wind.split_merge_amr_max_iters = 0;
        __cfg.mix_wind.split_merge_amr_dq_min = 0.0;
        __cfg.mix_wind.split_merge_amr_dq_max = 0.5 * max_dq;
    }).unwrap();

    let err = remesh_split_merge(&mut model)
        .expect_err("stop_for_bad_nums propagates fatal_bad_num_error");
    assert!(matches!(err, StarError::InvalidInput(_)));
}
