// SPDX-License-Identifier: GPL-3.0-or-later
//! Fidelity-1 TDC turbulent viscosity, MLT switching, and rollback unit tests.

use spyres_turb::MltOption;

use super::fidelity1_hydro::build_solar_test_model;
use crate::hydro::energy::{eval_pvsc_cell_ad, setup_sources_and_others};
use crate::hydro::eqns::{compute_x_scale, do1_energy_eqn, HenyeySystem};
use crate::state::model::StarModel;
use crate::state::star_ad::{StarAdExt, StarAdOrder1, I_LND_00, I_V_00};

/// `Pvsc` in `eval1_work` is averaged with `Pvsc_start` on both sides of the
/// face when `include_P_in_velocity_time_centering` holds and
/// `lnT(k)/ln10 <= max_logT_for_include_P_and_L_in_velocity_time_centering`,
/// with no `using_velocity_time_centering` test
/// (`star/private/hydro_energy.f90:709-728`); `Pvsc_start` takes the first
/// `Pvsc` of the step and keeps it (`star/private/star_utils.f90:3452-3468`).
#[test]
fn test_eval1_work_pvsc_time_centred_with_captured_pvsc_start() {
    use crate::state::hydro_state::PVSC_START_UNSET;
    let mut model = build_solar_test_model(true);
    let k = 4;
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.using_velocity_time_centering = false;
        ctl_mut.include_p_in_velocity_time_centering = true;
        ctl_mut.use_pvsc_art_visc = true;
        ctl_mut.pvsc_cq = 2.0;
        ctl_mut.mlt_pturb_factor = 0.0;
    }).unwrap();
    let dr_k = (model.r[k] - model.r[k + 1]).max(1.0);
    let v_shock = -0.25 * model.csound[k] * (model.r[k] / dr_k);
    model.v[k - 1] = 2.0 * v_shock;
    model.v[k] = v_shock;
    model.v[k + 1] = 0.0;
    let pvsc_l = eval_pvsc_cell_ad(&model, k).val;
    let pvsc_r = eval_pvsc_cell_ad(&model, k - 1).val;
    assert!(pvsc_l > 0.0 && pvsc_r > 0.0);
    let (alfa, beta) = model.get_face_weights(k).expect("face weights");
    let av =
        crate::hydro::work::eval1_a_times_v_face_v_flag_ad(&model, k, false)
            .val;
    let work = |model: &StarModel| {
        crate::hydro::work::eval1_work_v_flag_ad(model, k, true, false)
            .expect("work")
            .0
            .val
    };

    // Before the first `get_Pvsc_ad` of the step, `Pvsc_start = Pvsc`.
    model.aux.pvsc_start = vec![PVSC_START_UNSET; model.nz];
    let expected_unset = av
        * ((0.5 * (pvsc_l + pvsc_l)) * alfa + (0.5 * (pvsc_r + pvsc_r)) * beta);
    assert_eq!(work(&model), expected_unset);

    crate::hydro::energy::capture_pvsc_start(&mut model);
    assert_eq!(model.aux.pvsc_start[k], pvsc_l);
    assert_eq!(model.aux.pvsc_start[k - 1], pvsc_r);
    // Cell `k - 2` is not compressed: `get_Pvsc_ad` returns early with 0.
    assert_eq!(model.aux.pvsc_start[k - 2], 0.0);

    // A captured value is kept for the rest of the step.
    let (start_l, start_r) = (0.25 * pvsc_l, 3.0 * pvsc_r);
    model.aux.pvsc_start[k] = start_l;
    model.aux.pvsc_start[k - 1] = start_r;
    crate::hydro::energy::capture_pvsc_start(&mut model);
    assert_eq!(model.aux.pvsc_start[k], start_l);
    let expected_tc = av
        * ((0.5 * (pvsc_l + start_l)) * alfa
            + (0.5 * (pvsc_r + start_r)) * beta);
    let w_tc = work(&model);
    assert!(
        (w_tc - expected_tc).abs() <= 1.0e-14 * expected_tc.abs(),
        "{w_tc} vs {expected_tc}"
    );

    // Above `max_logT_for_include_P_and_L_in_velocity_time_centering` or
    // without `include_P_in_velocity_time_centering`, `Pvsc` is not centred.
    let expected_plain = av * (pvsc_l * alfa + pvsc_r * beta);
    let max_logt = model.ln_t[k] / spyres_const::LN10 - 1.0;
    model
        .override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.max_logt_for_include_p_and_l_in_velocity_time_centering =
                max_logt;
        })
        .unwrap();
    let w_hot = work(&model);
    assert!((w_hot - expected_plain).abs() <= 1.0e-14 * expected_plain.abs());
    model
        .override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.max_logt_for_include_p_and_l_in_velocity_time_centering =
                1.0e99;
            ctl_mut.include_p_in_velocity_time_centering = false;
        })
        .unwrap();
    let w_off = work(&model);
    assert!((w_off - expected_plain).abs() <= 1.0e-14 * expected_plain.abs());
}

/// A `v_flag` model with TDC eddy viscosity on (`TDC_alpha_M > 0`,
/// `MLT_option = 'TDC'`), velocity time centering off, and a set
/// `mlt_vc_ad` profile.
fn tdc_viscosity_test_model() -> StarModel {
    let mut model = build_solar_test_model(true);
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.rsp2_flag = false;
        ctl_mut.mlt_option = MltOption::Tdc;
        ctl_mut.tdc_alpha_m = 0.25;
        ctl_mut.using_velocity_time_centering = false;
        ctl_mut.steps_before_use_velocity_time_centering = -1;
    }).unwrap();
    for k in 0..model.nz {
        model.mlt_vc_ad[k] = StarAdOrder1::from_dlnd_dlnt_00(
            1.0e5 * (1.0 + 0.1 * (k as f64)),
            2.0e3,
            -1.0e3,
        );
        // Shear the velocity field so `d(v/r)/dr` is not small.
        model.v[k] = -1.0e4 * (1.0 + 0.3 * spyres_math::sin(k as f64));
    }
    model
}

/// Hand evaluation of `compute_tdc_Eq_div_w_face` at an interior face `k`
/// for `v_flag` without time centering, written from
/// `star/private/tdc_hydro.f90:234-355` and `star_utils.f90:3785-4018`
/// with plain `f64` arithmetic.
fn hand_eq_div_w_face(model: &StarModel, k: usize) -> f64 {
    let (alfa, beta) = model.get_face_weights(k).expect("face weights");
    let v00 = 0.5 * (model.v[k] + model.v[k + 1]);
    let vm1 = 0.5 * (model.v[k] + model.v[k - 1]);
    let r00 = 0.5 * (model.r[k] + model.r[k + 1]);
    let rm1 = 0.5 * (model.r[k] + model.r[k - 1]);
    let d_v_div_r = vm1 / rm1 - v00 / r00;
    let rho = alfa * model.rho[k] + beta * model.rho[k - 1];
    let p = alfa * model.peos[k] + beta * model.peos[k - 1];
    let g = model.cgrav[k];
    let grav = g * model.m_grav[k] / (model.r[k] * model.r[k]);
    let mut hp = p / (grav * rho);
    if model.controls.mix_wind.alt_scale_height_flag {
        let hp2 = (p / g).sqrt() / rho;
        if hp2 < hp {
            hp = hp2;
        }
    }
    let dmbar = 0.5 * (model.dm[k] + model.dm[k - 1]);
    let alfam_alfa =
        model.controls.tdc_alpha_m * model.controls.mixing_length_alpha;
    let f = (16.0 / 3.0) * spyres_const::PI * alfam_alfa / dmbar;
    let chi = f * rho * rho * spyres_math::pow6(model.r[k]) * d_v_div_r * hp;
    4.0 * spyres_const::PI * chi * d_v_div_r / dmbar
}

/// `compute_tdc_Eq_div_w_face` against a hand evaluation of the upstream
/// formulas, its `v_00` and `lnR_00` partials against central finite
/// differences, and the zero at the forced-nonturbulent inner cells
/// (`star/private/tdc_hydro.f90:311-355`).
#[test]
fn test_tdc_eq_div_w_face_value_partials_and_forced_inner_cells() {
    use crate::hydro::tdc_hydro::compute_tdc_eq_div_w_face;
    let mut model = tdc_viscosity_test_model();
    let k = model.nz / 2;
    let (eq, eq_out) = compute_tdc_eq_div_w_face(&model, k).expect("tdc");
    let expected = hand_eq_div_w_face(&model, k);
    assert!(expected != 0.0);
    assert!(
        (eq.val - expected).abs() <= 1.0e-13 * expected.abs(),
        "{} vs {expected}",
        eq.val
    );
    // `s% Eq_ad(k) = Eq_face*w_00` with `w_00 = mlt_vc_ad(k)/sqrt_2_div_3`.
    let w = model.mlt_vc_ad[k].val / spyres_const::SQRT_2_DIV_3;
    assert!((eq_out.val - eq.val * w).abs() <= 1.0e-14 * (eq.val * w).abs());

    let h = 1.0e-6;
    let v0 = model.v[k];
    let dv = h * v0.abs();
    model.v[k] = v0 + dv;
    let up = compute_tdc_eq_div_w_face(&model, k).expect("tdc").0.val;
    model.v[k] = v0 - dv;
    let down = compute_tdc_eq_div_w_face(&model, k).expect("tdc").0.val;
    model.v[k] = v0;
    let fd = (up - down) / (2.0 * dv);
    assert!(
        (eq.d1[I_V_00] - fd).abs() <= 1.0e-6 * fd.abs(),
        "v_00: ad {} vs fd {fd}",
        eq.d1[I_V_00]
    );
    let r0 = model.r[k];
    model.r[k] = r0 * spyres_math::exp(h);
    let up = compute_tdc_eq_div_w_face(&model, k).expect("tdc").0.val;
    model.r[k] = r0 * spyres_math::exp(-h);
    let down = compute_tdc_eq_div_w_face(&model, k).expect("tdc").0.val;
    model.r[k] = r0;
    let fd = (up - down) / (2.0 * h);
    let ad = eq.d1[crate::state::star_ad::I_LNR_00];
    assert!(
        (ad - fd).abs() <= 1.0e-6 * fd.abs(),
        "lnR_00: ad {ad} vs fd {fd}"
    );

    let nz = model.nz;
    model
        .override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.mix_wind.tdc_num_innermost_cells_forced_nonturbulent =
                (nz - k) as f64;
        })
        .unwrap();
    assert_eq!(
        compute_tdc_eq_div_w_face(&model, k).expect("tdc").0.val,
        0.0
    );
    // Fractional real(dp) threshold (`tdc_hydro.f90:256`):
    // `k + 1 = nz - (nz - k - 1)`, so `nz - k - 0.5` forces cell `k` non-turbulent.
    model
        .override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.mix_wind.tdc_num_innermost_cells_forced_nonturbulent =
                (nz - k) as f64 - 0.5;
        })
        .unwrap();
    assert_eq!(
        compute_tdc_eq_div_w_face(&model, k).expect("tdc").0.val,
        0.0
    );
    model
        .override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.mix_wind.tdc_num_innermost_cells_forced_nonturbulent =
                (nz - k - 1) as f64;
        })
        .unwrap();
    assert_eq!(
        compute_tdc_eq_div_w_face(&model, k).expect("tdc").0.val,
        eq.val
    );
}

/// The energy equation's TDC heating term
/// `0.5*(Eq_div_w(k)*mlt_vc_ad(k) + shift_p1(Eq_div_w(k+1))*shift_p1(mlt_vc_ad(k+1)))/sqrt_2_div_3`
/// enters `sources` only with `TDC_include_eturb_in_energy_equation`
/// (`star/private/hydro_energy.f90:264-277,304-308`).
#[test]
fn test_tdc_eturb_heating_enters_energy_sources() {
    use crate::hydro::tdc_hydro::{
        compute_tdc_eq_div_w_face, tdc_energy_eq_ad,
    };
    let mut model = tdc_viscosity_test_model();
    let k = model.nz / 2;
    let eq_ad = tdc_energy_eq_ad(&model, k).expect("tdc");
    let e00 = compute_tdc_eq_div_w_face(&model, k).expect("tdc").0.val;
    let ep1 = compute_tdc_eq_div_w_face(&model, k + 1).expect("tdc").0.val;
    let expected = 0.5
        * (e00 * model.mlt_vc_ad[k].val + ep1 * model.mlt_vc_ad[k + 1].val)
        * (1.0 / spyres_const::SQRT_2_DIV_3);
    // `auto_diff` divides by a real as `powm1(y)*x`
    // (`auto_diff/private/auto_diff_real_star_order1_module.f90:1077-1085`).
    assert_eq!(eq_ad.val, expected);

    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.tdc_include_eturb_in_energy_equation = false;
    }).unwrap();
    let (sources_off, _, _) =
        setup_sources_and_others(&model, k).expect("sources");
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.tdc_include_eturb_in_energy_equation = true;
    }).unwrap();
    let (sources_on, _, _) =
        setup_sources_and_others(&model, k).expect("sources");
    let diff = sources_on.val - sources_off.val;
    assert!(
        (diff - eq_ad.val).abs()
            <= 1.0e-12 * eq_ad.val.abs().max(sources_on.val.abs()),
        "{diff} vs {}",
        eq_ad.val
    );
}

/// `compute_tdc_Uq_face` (`star/private/tdc_hydro.f90:358-392`) against a
/// hand evaluation of `4*pi*(Chi_cell(k-1) - Chi_cell(k))/(r(k)*dm_bar(k))`
/// with `compute_Chi_cell` (`:150-231`), and its entry in the momentum
/// equation's non-HSE term (`star/private/hydro_momentum.f90:433-438`).
#[test]
fn test_tdc_uq_face_value_and_momentum_term() {
    use crate::hydro::tdc_hydro::compute_tdc_uq_face;
    let mut model = tdc_viscosity_test_model();
    let k = model.nz / 2;
    let pi = spyres_const::PI;
    let hp_face = |model: &StarModel, j: usize| {
        crate::hydro::tdc_hydro::get_scale_height_face(model, j)
            .expect("tdc")
            .val
    };
    let chi_cell = |model: &StarModel, j: usize| {
        let hp_cell = 0.5 * (hp_face(model, j) + hp_face(model, j + 1));
        let d_v_div_r =
            model.v[j] / model.r[j] - model.v[j + 1] / model.r[j + 1];
        let w = 0.5 * (model.mlt_vc_ad[j].val + model.mlt_vc_ad[j + 1].val)
            / spyres_const::SQRT_2_DIV_3;
        let alfam_alfa =
            model.controls.tdc_alpha_m * model.controls.mixing_length_alpha;
        let f = (16.0 / 3.0) * pi * alfam_alfa / model.dm[j];
        let r6 = 0.5
            * (spyres_math::pow6(model.r[j])
                + spyres_math::pow6(model.r[j + 1]));
        f * model.rho[j] * model.rho[j] * r6 * d_v_div_r * hp_cell * w
    };
    let expected = 4.0 * pi * (chi_cell(&model, k - 1) - chi_cell(&model, k))
        / (model.r[k] * model.dm_bar[k]);
    let uq = compute_tdc_uq_face(&model, k).expect("tdc");
    assert!(expected != 0.0);
    assert!(
        (uq.val - expected).abs() <= 1.0e-12 * expected.abs(),
        "{} vs {expected}",
        uq.val
    );

    let with_uq = crate::hydro::momentum::expected_non_hse_term(&mut model, k)
        .expect("tdc");
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.tdc_alpha_m = 0.0;
    }).unwrap();
    let without = crate::hydro::momentum::expected_non_hse_term(&mut model, k)
        .expect("tdc");
    assert_eq!(with_uq.val, (without + uq).val);

    // Forced-nonturbulent outer cells give zero (`tdc_hydro.f90:403`).
    model
        .override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.tdc_alpha_m = 0.25;
            ctl_mut.mix_wind.tdc_num_outermost_cells_forced_nonturbulent =
                (k + 1) as f64;
        })
        .unwrap();
    assert_eq!(compute_tdc_uq_face(&model, k).expect("tdc").val, 0.0);
}

/// `set_viscosity_vars_TDC` (`star/private/tdc_hydro.f90:40-89`) stores
/// `Eq_ad = Eq_div_w*w`, `Eq`, `Chi` and `Uq` for every face, and zeroes
/// them without `v_flag` or `u_flag`.
#[test]
fn test_set_viscosity_vars_tdc_stores_outputs() {
    let mut model = tdc_viscosity_test_model();
    let k = model.nz / 2;
    crate::hydro::tdc_hydro::set_viscosity_vars_tdc(&mut model)
        .expect("tdc vars");
    let (_, eq_out) =
        crate::hydro::tdc_hydro::compute_tdc_eq_div_w_face(&model, k)
            .expect("tdc");
    assert_eq!(model.aux.eq_ad[k].val, eq_out.val);
    assert_eq!(model.aux.rsp.eq_rsp[k], eq_out.val);
    assert_eq!(
        model.aux.rsp.uq_rsp[k],
        crate::hydro::tdc_hydro::compute_tdc_uq_face(&model, k)
            .expect("tdc")
            .val
    );
    assert!(model.aux.rsp.chi_rsp[k] != 0.0);
    assert!(model.aux.rsp.hp_face.iter().all(|&h| h > 0.0));
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.v_flag = false;
    }).unwrap();
    crate::hydro::tdc_hydro::set_viscosity_vars_tdc(&mut model)
        .expect("tdc vars");
    assert_eq!(model.aux.eq_ad[k].val, 0.0);
    assert_eq!(model.aux.rsp.uq_rsp[k], 0.0);
}

/// `set_viscosity_vars_TDC` with velocity time centering on and a short
/// `ln_r_start` returns an error: `wrap_opt_time_center_r_*` read
/// `s% r_start(k)` (`star/private/auto_diff_support.f90:1121-1152`) and a
/// missing value has no upstream counterpart.
#[test]
fn test_set_viscosity_vars_tdc_errors_on_short_r_start_when_time_centred() {
    let mut model = tdc_viscosity_test_model();
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.using_velocity_time_centering = true;
    }).unwrap();
    model.ln_r_start.clone_from(&model.ln_r);
    model.aux.r_start.clone_from(&model.r);
    crate::hydro::tdc_hydro::set_viscosity_vars_tdc(&mut model)
        .expect("tdc vars");
    model.aux.r_start.truncate(model.nz - 1);
    let err = crate::hydro::tdc_hydro::set_viscosity_vars_tdc(&mut model)
        .expect_err("short r_start");
    assert!(err.to_string().contains("r_start"), "{err}");
}

/// `do_step_part1` sets `s% MLT_option` to `Cox` before
/// `steps_before_use_TDC` and to `TDC` from it on, outside a relax only,
/// and the value persists between steps (`star/private/evolve.f90:390-396`).
#[test]
fn test_set_mlt_option_for_new_step_switches_and_persists() {
    let mut model = tdc_viscosity_test_model();
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.steps_before_use_tdc = 5;
    }).unwrap();
    model.model_number = 4;
    crate::hydro::tdc_hydro::set_mlt_option_for_new_step(&mut model);
    assert_eq!(model.controls.mlt_option, MltOption::Cox);
    model.model_number = 5;
    model.aux.doing_relax = true;
    crate::hydro::tdc_hydro::set_mlt_option_for_new_step(&mut model);
    assert_eq!(model.controls.mlt_option, MltOption::Cox);
    model.aux.doing_relax = false;
    crate::hydro::tdc_hydro::set_mlt_option_for_new_step(&mut model);
    assert_eq!(model.controls.mlt_option, MltOption::Tdc);
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.steps_before_use_tdc = 0;
        ctl_mut.mlt_option = MltOption::Cox;
    }).unwrap();
    crate::hydro::tdc_hydro::set_mlt_option_for_new_step(&mut model);
    assert_eq!(model.controls.mlt_option, MltOption::Cox);
}

/// A retry restores the unclamped `alpha_RTI` row of `xh` from `xh_old`
/// (`star/private/evolve_support.f90:69-71, 186-188`), and `alpha_RTI`
/// follows as `max(0d0, xh)` (`hydro_vars.f90:343`): the failed try's values
/// of both are discarded, and negative raw values come back unclamped.
#[test]
fn test_restore_from_old_restores_unclamped_alpha_rti_row() {
    let mut model = build_solar_test_model(false);
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.rti_flag = true;
    }).unwrap();
    model.layout = crate::controls::VarLayout::from_controls(
        model.species,
        &model.controls,
    );
    let nz = model.nz;
    let raw: Vec<f64> = (0..nz)
        .map(|k| {
            if k % 3 == 0 {
                -1.0e-3
            } else {
                1.0e-2 * f64::from(u32::try_from(k).expect("k"))
            }
        })
        .collect();
    model.aux.alpha_rti_xh.clone_from(&raw);
    model.aux.alpha_rti = raw.iter().map(|&x| x.max(0.0)).collect();
    model.pack_xh();
    model.save_old_values();
    // The failed try moved both the variable and its raw `xh` row.
    model.aux.alpha_rti_xh.fill(0.5);
    model.aux.alpha_rti.fill(0.5);
    crate::evolve::evolve::restore_from_old(&mut model).expect("restore");
    let ia = model.layout.i_alpha_rti.expect("i_alpha_RTI");
    let nv = model.layout.nvar_hydro;
    for k in 0..nz {
        assert_eq!(model.aux.alpha_rti_xh[k].to_bits(), raw[k].to_bits());
        assert_eq!(model.aux.alpha_rti[k].to_bits(), raw[k].max(0.0).to_bits());
    }
    model.pack_xh();
    for k in 0..nz {
        assert_eq!(model.xh[k * nv + ia].to_bits(), raw[k].to_bits());
    }
}

/// A retry that restores a larger mesh gives the regained zones
/// `alpha_mlt = mixing_length_alpha`, which the remesh's resize wrote over
/// `max(prev_mesh_nz, nz)` (`star/private/alloc.f90:488, 980-984`), even when
/// `set_hydro_vars` does not refill `alpha_mlt`.
#[test]
fn test_restore_from_old_regained_zones_hold_mixing_length_alpha() {
    let mut model = build_solar_test_model(false);
    model.save_old_values();
    let nz = model.nz;
    // A remesh that removed three zones, with the `*_old` snapshot still on
    // the previous mesh (`restore_mesh_on_retry`).
    let snap = model.clone();
    model.resize_zones(nz - 3);
    model.lnd_old.clone_from(&snap.lnd_old);
    model.ln_t_old.clone_from(&snap.ln_t_old);
    model.ln_r_old.clone_from(&snap.ln_r_old);
    model.lum_old.clone_from(&snap.lum_old);
    model.v_old.clone_from(&snap.v_old);
    model.u_old.clone_from(&snap.u_old);
    model.xa_old.clone_from(&snap.xa_old);
    model.dq_old.clone_from(&snap.dq_old);
    model.aux.mlt_vc_old.clone_from(&snap.aux.mlt_vc_old);
    model.aux.et_rsp_old.clone_from(&snap.aux.et_rsp_old);
    model.aux.hp_face_old.clone_from(&snap.aux.hp_face_old);
    model.aux.alpha_rti_old.clone_from(&snap.aux.alpha_rti_old);
    model
        .aux
        .alpha_rti_xh_old
        .clone_from(&snap.aux.alpha_rti_xh_old);
    model.aux.mixing.okay_to_set_mixing_info = false;
    crate::evolve::evolve::restore_from_old(&mut model).expect("restore");
    assert_eq!(model.nz, nz);
    let alpha = model.controls.mixing_length_alpha;
    assert!(model.aux.mixing.alpha_mlt[nz - 3..nz]
        .iter()
        .all(|&a| a == alpha));
}

/// `eval_simple_PdV_work` with `mlt_Pturb_factor > 0` and velocity time
/// centering at an interior cell: `Ptot` is the face-averaged
/// `mlt_Pturb_factor*pow2(mlt_vc_old(k))*get_rho_face(s,k)/3` blended with
/// `mlt_Pturb_factor*pow2(mlt_vc_old(k))*(rho_start(k-1) + rho_start(k))/6`
/// by `P_theta_for_velocity_time_centering` (`star/private/star_utils.f90:3390-3432`),
/// times `Av_face00 - Av_facep1` over `dm` (`star/private/hydro_energy.f90:845-875`).
/// The density partials are checked against central finite differences.
#[test]
fn test_simple_pdv_work_mlt_pturb_time_centred_value_and_density_partials() {
    let mut model = build_solar_test_model(true);
    let k = 4;
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.using_velocity_time_centering = true;
        ctl_mut.include_p_in_velocity_time_centering = true;
        ctl_mut.p_theta_for_velocity_time_centering = 0.55;
        ctl_mut.mlt_pturb_factor = 0.6;
        ctl_mut.use_pvsc_art_visc = false;
    }).unwrap();
    model.aux.mlt_vc_old[k] = 2.0e5;
    for j in 0..model.nz {
        model.ln_r_start[j] = model.ln_r[j] - 1.0e-4;
        model.aux.r_start[j] = spyres_math::exp(model.ln_r_start[j]);
        model.lnd_start[j] = model.lnd[j] + 2.0e-3;
        model.aux.rho_start[j] = spyres_math::exp(model.lnd_start[j]);
    }
    let eval = |model: &StarModel| {
        crate::hydro::work::eval_v_flag_simple_pdv_dm_ad(model, k, true, true)
            .expect("simple PdV")
            .0
    };
    let dwork_dm = eval(&model);

    let (alfa_f, beta_f) = model.get_face_weights(k).expect("face weights");
    // `get_rho_face` reads `rho` (`star/private/star_utils.f90:3786-3796`).
    let rho_face = model.rho[k] * alfa_f + model.rho[k - 1] * beta_f;
    let coef = 0.6 * 2.0e5 * 2.0e5;
    let p_theta = 0.55;
    let pturb = coef * rho_face / 3.0;
    let pturb_start =
        coef * (model.aux.rho_start[k - 1] + model.aux.rho_start[k]) / 6.0;
    let p_tot = p_theta * pturb + (1.0 - p_theta) * pturb_start;
    let av_00 =
        crate::hydro::work::eval1_a_times_v_face_v_flag_ad(&model, k, true).val;
    let av_p1 =
        crate::hydro::work::eval1_a_times_v_face_v_flag_ad(&model, k + 1, true)
            .val;
    let expected = p_tot * (av_00 - av_p1) / model.dm[k];
    assert!(expected != 0.0);
    assert!(
        (dwork_dm.val - expected).abs() <= 1.0e-13 * expected.abs(),
        "{} vs {expected}",
        dwork_dm.val
    );

    let h = 1.0e-6;
    for (cell, idx) in [(k, I_LND_00), (k - 1, crate::state::star_ad::I_LND_M1)]
    {
        // `wrap_d_00` carries `rho` with `d rho/d lnd = rho`, so the
        // perturbation moves `lnd` and `rho` together.
        let base = model.lnd[cell];
        let rho_base = model.rho[cell];
        model.lnd[cell] = base + h;
        model.rho[cell] = spyres_math::exp(base + h);
        let up = eval(&model).val;
        model.lnd[cell] = base - h;
        model.rho[cell] = spyres_math::exp(base - h);
        let down = eval(&model).val;
        model.lnd[cell] = base;
        model.rho[cell] = rho_base;
        let fd = (up - down) / (2.0 * h);
        let ad = dwork_dm.d1[idx];
        assert!(
            (ad - fd).abs() <= 1.0e-6 * fd.abs(),
            "cell {cell}: ad {ad} vs fd {fd}"
        );
    }
}

/// Self-generated SPYRES internal algebraic consistency regression snapshot
/// (#146; not an upstream MESA reference, which is verified bit-for-bit in
/// `hydro_parity_oracles.rs::test_oracle_energy_vflag_simple_pdv_and_scal_edges_bit_identical`
/// under `energy_uflag_simple_pdv`):
/// with `u_flag`, upstream switches the work term to `eval_simple_PdV_work`
/// on the Riemann face velocity when velocity time centering and
/// `use_P_d_1_div_rho_form_of_work_when_time_centering_velocity` hold
/// (`star/private/hydro_energy.f90:170-175, 807-810, 824-877`).
#[test]
fn test_u_flag_simple_pdv_work_form_regression_snapshot() {
    use spyres_const::FOUR_PI;
    let mut model = build_solar_test_model(true);
    let k = 4;
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.v_flag = false;
        ctl_mut.u_flag = true;
    }).unwrap();
    model.layout = crate::controls::VarLayout::new(model.species, false, true);
    model
        .override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.using_velocity_time_centering = true;
            ctl_mut.use_p_d_1_div_rho_form_of_work_when_time_centering_velocity =
                true;
            ctl_mut.include_p_in_velocity_time_centering = true;
            ctl_mut.p_theta_for_velocity_time_centering = 0.5;
            ctl_mut.max_logt_for_include_p_and_l_in_velocity_time_centering =
                99.0;
        })
        .unwrap();
    for j in 0..model.nz {
        model.u[j] = 2.0e4 + 5.0e3 * (j as f64);
        model.u_start[j] = 1.0e4 + 3.0e3 * (j as f64);
    }
    crate::hydro::riemann_ad::do_uface_and_pface(&mut model)
        .expect("do_uface_and_pface");
    model.aux.u_face_start[k] = 1.5e4;
    model.aux.u_face_start[k + 1] = 2.5e4;

    let nvar = model.layout.nvar(false);
    let x_scale = compute_x_scale(&model, false);
    let mut sys = HenyeySystem::new(model.nz, nvar, x_scale.clone());
    do1_energy_eqn(&model, k, false, &mut sys)
        .expect("u_flag simple_PdV energy equation");

    let face_av = |f_idx: usize| {
        let lnr = StarAdOrder1::variable(
            model.ln_r[f_idx],
            crate::state::star_ad::I_LNR_00,
        );
        let r_start = spyres_math::exp(model.ln_r_start[f_idx]);
        let r = lnr.exp();
        let area = FOUR_PI * (r * r + r * r_start + r_start * r_start) / 3.0;
        let u_tc =
            0.5 * (model.aux.u_face_ad[f_idx] + model.aux.u_face_start[f_idx]);
        area * u_tc
    };
    let dv = face_av(k) - face_av(k + 1).shift_p1();
    let p_00 = crate::hydro::momentum::wrap_peos_00(&model, k);
    let p_tot = 0.5 * p_00 + 0.5 * model.peos_start[k];
    let dwork_dm_expected = (p_tot * dv) / model.dm[k];
    let dl_dm = crate::hydro::energy::setup_dl_dm(&model, k);
    let (sources, others, _) =
        setup_sources_and_others(&model, k).expect("sources");
    let e_k = model.energy[k];
    let de_drho = model.eos_d_dlnd[k][spyres_eos::I_LN_E] * e_k / model.rho[k];
    let cv = model.eos_d_dlnt[k][spyres_eos::I_LN_E] * e_k / model.t[k];
    let mut de_dt =
        StarAdOrder1::constant((e_k - model.energy_start[k]) / model.dt);
    de_dt.d1[I_LND_00] = de_drho * model.rho[k] / model.dt;
    de_dt.d1[crate::state::star_ad::I_LNT_00] = cv * model.t[k] / model.dt;
    let scal = crate::hydro::energy::set_energy_eqn_scal(&model, k)
        .expect("set_energy_eqn_scal");
    let expected_res =
        (-dl_dm + sources + others - dwork_dm_expected - de_dt) * scal;

    let actual_equ = sys.equ[k * nvar + model.layout.i_dlne_dt];
    assert!(
        (actual_equ - expected_res.val).abs() <= 1.0e-14,
        "u_flag simple_PdV residual mismatch: actual={actual_equ}, expected={}",
        expected_res.val
    );
    let i_u = model.layout.i_u.expect("i_u");
    let actual_du =
        sys.dblk[k * nvar * nvar + model.layout.i_dlne_dt * nvar + i_u];
    let expected_du = expected_res.d1[I_V_00] * x_scale[k * nvar + i_u];
    assert!(
        (actual_du - expected_du).abs() <= 1.0e-14,
        "u_flag simple_PdV u00 partial mismatch: actual={actual_du}, expected={expected_du}",
    );
}

/// `compute_tdc_Uq_dm_cell` for `u_flag` (`star/private/tdc_hydro.f90:395-445`):
/// `4*pi*(Chi_div_w_face(k)*w(k) - Chi_div_w_face(k+1)*w(k+1))/r_cell` with
/// `r_cell = 0.5*(r(k) + r(k+1))` and the `u_flag` form of `d(v/r)/dr`,
/// `u(k-1)/r(k-1) - u(k)/r(k)` (`:578-616`), evaluated by hand.
#[test]
fn test_tdc_uq_dm_cell_u_flag_value() {
    let mut model = tdc_viscosity_test_model();
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.v_flag = false;
        ctl_mut.u_flag = true;
    }).unwrap();
    for k in 0..model.nz {
        model.u[k] = model.v[k];
    }
    let k = model.nz / 2;
    let pi = spyres_const::PI;
    let chi_div_w = |model: &StarModel, j: usize| {
        let (alfa, beta) = model.get_face_weights(j).expect("face weights");
        let d_v_div_r =
            model.u[j - 1] / model.r[j - 1] - model.u[j] / model.r[j];
        let rho = alfa * model.rho[j] + beta * model.rho[j - 1];
        let hp = crate::hydro::tdc_hydro::get_scale_height_face(model, j)
            .expect("tdc")
            .val;
        let dmbar = 0.5 * (model.dm[j] + model.dm[j - 1]);
        let alfam_alfa =
            model.controls.tdc_alpha_m * model.controls.mixing_length_alpha;
        let f = (16.0 / 3.0) * pi * alfam_alfa / dmbar;
        f * rho * rho * spyres_math::pow6(model.r[j]) * d_v_div_r * hp
    };
    let w = |j: usize| model.mlt_vc_ad[j].val / spyres_const::SQRT_2_DIV_3;
    let r_cell = 0.5 * (model.r[k] + model.r[k + 1]);
    let expected = 4.0
        * pi
        * (chi_div_w(&model, k) * w(k) - chi_div_w(&model, k + 1) * w(k + 1))
        / r_cell;
    let uq = crate::hydro::tdc_hydro::compute_tdc_uq_dm_cell(&model, k)
        .expect("tdc");
    assert!(expected != 0.0);
    assert!(
        (uq.val - expected).abs() <= 1.0e-12 * expected.abs(),
        "{} vs {expected}",
        uq.val
    );
}

/// `get_TDC_alfa_beta_face_weights` with and without
/// `TDC_hydro_use_mass_interp_face_values`, and its `mesa_error` at the
/// surface face (`star/private/tdc_hydro.f90:91-104`).
#[test]
fn test_tdc_face_weights_mass_interp_and_surface_error() {
    use crate::hydro::tdc_hydro::get_tdc_alfa_beta_face_weights;
    let mut model = tdc_viscosity_test_model();
    let k = model.nz / 2;
    assert!(get_tdc_alfa_beta_face_weights(&model, 0).is_err());
    assert_eq!(
        get_tdc_alfa_beta_face_weights(&model, k).expect("k"),
        (0.5, 0.5)
    );
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.tdc_hydro_use_mass_interp_face_values = true;
    }).unwrap();
    let alfa = model.dq[k - 1] / (model.dq[k - 1] + model.dq[k]);
    assert_eq!(
        get_tdc_alfa_beta_face_weights(&model, k).expect("k"),
        (alfa, 1.0 - alfa)
    );
}

/// `TDC_use_density_form_for_eddy_viscosity`: the face form
/// `-dm_bar/(4 pi rho_face)*(dlnrho_dt/r^3 + 3 v/r^4)` and its use in
/// `compute_Chi_div_w_face` (`star/private/tdc_hydro.f90:252-258,520-547`).
#[test]
fn test_tdc_density_form_face_value_and_chi_switch() {
    use crate::hydro::tdc_hydro::{
        compute_chi_div_w_face, compute_rho_form_of_d_v_div_r_face,
    };
    let mut model = tdc_viscosity_test_model();
    let k = model.nz / 2;
    model.dt = 1.0e3;
    let nz = model.nz;
    model.aux.dxh_lnd = (0..nz).map(|j| 1.0e-6 * (j as f64 + 1.0)).collect();
    let got = compute_rho_form_of_d_v_div_r_face(&model, k);
    let (alfa, beta) = model.get_face_weights(k).expect("face weights");
    let rho_face = alfa * model.rho[k] + beta * model.rho[k - 1];
    let dm_bar = 0.5 * (model.dm[k] + model.dm[k - 1]);
    let dlnrho_dt = (0.5 * model.aux.dxh_lnd[k]
        + 0.5 * model.aux.dxh_lnd[k - 1])
        / model.dt;
    let r = model.r[k];
    let expected = -(dm_bar / (4.0 * spyres_const::PI * rho_face)
        * (dlnrho_dt / (r * r * r) + 3.0 * model.v[k] / (r * r * r * r)));
    assert!(
        (got.val - expected).abs() <= 1.0e-12 * expected.abs(),
        "{} vs {expected}",
        got.val
    );
    assert!(got.d1[I_LND_00] != 0.0);
    let base = compute_chi_div_w_face(&model, k).expect("tdc").0.val;
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.tdc_use_density_form_for_eddy_viscosity = true;
    }).unwrap();
    let dens = compute_chi_div_w_face(&model, k).expect("tdc").0.val;
    assert_ne!(base.to_bits(), dens.to_bits());
}

/// `TDC_alpha_M_use_explicit_mlt_vc_in_momentum_equation` with
/// `okay_to_set_mlt_vc`: `w_00 = mlt_vc_old(k)/sqrt_2_div_3` in
/// `s% Chi_ad`/`s% Eq_ad` (`star/private/tdc_hydro.f90:282-291,339-348`).
#[test]
fn test_tdc_explicit_mlt_vc_uses_mlt_vc_old() {
    use crate::hydro::tdc_hydro::compute_tdc_eq_div_w_face;
    let mut model = tdc_viscosity_test_model();
    let k = model.nz / 2;
    model.aux.mlt_vc_old = vec![2.5e4; model.nz];
    model.aux.okay_to_set_mlt_vc = true;
    model
        .override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.tdc_alpha_m_use_explicit_mlt_vc_in_momentum_equation = true;
        })
        .unwrap();
    let (eq, eq_out) = compute_tdc_eq_div_w_face(&model, k).expect("tdc");
    let w = StarAdOrder1::constant(2.5e4 / spyres_const::SQRT_2_DIV_3);
    assert_eq!(eq_out.val.to_bits(), (eq * w).val.to_bits());
    model.aux.okay_to_set_mlt_vc = false;
    let (_, eq_out_ad) = compute_tdc_eq_div_w_face(&model, k).expect("tdc");
    let w_ad = model.mlt_vc_ad[k] / spyres_const::SQRT_2_DIV_3;
    assert_eq!(eq_out_ad.val.to_bits(), (eq * w_ad).val.to_bits());
}

/// `use_rsp_form_of_scale_height` in `get_scale_height_face`: the RSP
/// form (`star/private/star_utils.f90:4001-4004`).
#[test]
fn test_tdc_scale_height_rsp_form() {
    use crate::hydro::tdc_hydro::get_scale_height_face;
    let mut model = tdc_viscosity_test_model();
    let k = model.nz / 2;
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_rsp_form_of_scale_height = true;
    }).unwrap();
    // `alt_scale_height_flag` defaults to `.true.`
    // (`star/defaults/controls.defaults:2272`), which upstream documents as
    // not compatible with the RSP form (`:2405`; #1989).
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.mix_wind.alt_scale_height_flag = false;
    }).unwrap();
    let hp = get_scale_height_face(&model, k).expect("tdc").val;
    let (alfa, beta) = model.get_face_weights(k).expect("face weights");
    let grav = model.cgrav[k] * model.m_grav[k] / (model.r[k] * model.r[k]);
    let expected = (alfa * model.peos[k] / model.rho[k]
        + beta * model.peos[k - 1] / model.rho[k - 1])
        / grav;
    assert!(
        (hp - expected).abs() <= 1.0e-13 * expected,
        "{hp} vs {expected}"
    );
}

/// With `alt_scale_height_flag` the RSP form leaves `P` and `rho` unset
/// upstream (`star/private/star_utils.f90:4009-4016`, #169, #1989): no value is
/// formed for them, and the public TDC functions that reach the read return
/// the error (#1606).
#[test]
fn test_tdc_scale_height_rsp_form_with_alt_flag_is_an_error() {
    use crate::controls::StarError;
    use crate::hydro::tdc_hydro::{
        compute_chi_div_w_face, get_scale_height_face, wrap_hp_cell,
    };
    let mut model = tdc_viscosity_test_model();
    let k = model.nz / 2;
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_rsp_form_of_scale_height = true;
        ctl_mut.mix_wind.alt_scale_height_flag = true;
    }).unwrap();
    for err in [
        get_scale_height_face(&model, k).unwrap_err(),
        wrap_hp_cell(&model, k).unwrap_err(),
        compute_chi_div_w_face(&model, k).unwrap_err(),
    ] {
        assert!(
            matches!(&err, StarError::InvalidInput(m) if m.contains("#1989")),
            "{err}"
        );
    }
}
