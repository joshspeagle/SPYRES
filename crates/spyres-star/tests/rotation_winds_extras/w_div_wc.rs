// SPDX-License-Identifier: GPL-3.0-or-later
//! `w_div_wc_flag`: $\omega/\omega_{\mathrm{crit}}$ as a solver variable
//! (`star/private/alloc.f90:2359-2363`, `star/private/hydro_eqns.f90:592-664`,
//! `star/private/hydro_rotation.f90:799-804`, `star/private/set_flags.f90:578-645`)
//! and the `&star_job` controls that set it
//! (`star/job/run_star_support.f90:2105-2110`).

#![forbid(unsafe_code)]
#![allow(clippy::float_cmp, clippy::similar_names)]

use std::fs;
use std::path::PathBuf;

use spyres_const::TWO_THIRDS;
use spyres_math::{log, pow, pow2, pow3, pow4, pow5, pow6};
use spyres_star::controls::{StarControls, StarJobControls, VarLayout};
use spyres_star::hydro::eqns::HenyeySystem;
use spyres_star::hydro::rotation::{
    roche_sigmoid, set_rotation_info, use_xh_to_update_i_rot_and_j_rot,
    w_div_w_roche_jrot, w_div_wc_residual, LOG_TERM_POWER,
};
use spyres_star::inlist::parser::InlistBundle;
use spyres_star::inlist::runner::DefaultStarExtras;
use spyres_star::{
    eval_henyey_equations, init_or_update_model_from_bundle, load_zams_model,
    StarAdExt, StarAdOrder1, StarModel, I_LNR_00, I_W_DIV_WC_00,
};

/// Closed form of the Fabry et al. (2022) fit $g(w) = \tfrac{2}{3} w C(w)/A(w)$
/// (Eqs. A.6 and A.12) and its derivative $g'(w)$, written out by hand from
/// `star/private/hydro_eqns.f90:626-631`.
fn g_and_dg(w: f64) -> (f64, f64) {
    let (a_fit, a_prime, lt, lt_prime) = a_and_da(w);
    let c_fit = 1.0 + 17.0 / 60.0 * pow2(w) + 0.4010 * pow4(w)
        - 0.8606 * pow6(w)
        - 0.9305 * lt;
    let c_prime = 2.0 * 17.0 / 60.0 * w + 4.0 * 0.4010 * pow3(w)
        - 6.0 * 0.8606 * pow5(w)
        - 0.9305 * lt_prime;
    let g_fit = TWO_THIRDS * w * c_fit / a_fit;
    let g_prime = TWO_THIRDS
        * (c_fit / a_fit + w * c_prime / a_fit
            - w * c_fit * a_prime / (a_fit * a_fit));
    (g_fit, g_prime)
}

/// $A(w)$ (Fabry et al. 2022, Eq. A.6), $A'(w)$, the log term
/// $\ln(1 - w^{5.626})$ and its derivative.
fn a_and_da(w: f64) -> (f64, f64, f64, f64) {
    let power = LOG_TERM_POWER;
    let wp = pow(w, power);
    let lt = log(1.0 - wp);
    let lt_prime = -power * pow(w, power - 1.0) / (1.0 - wp);
    let a_fit = 1.0 + 0.3293 * pow4(w) - 0.4926 * pow6(w) - 0.5560 * lt;
    let a_prime =
        4.0 * 0.3293 * pow3(w) - 6.0 * 0.4926 * pow5(w) - 0.5560 * lt_prime;
    (a_fit, a_prime, lt, lt_prime)
}

fn zams_1m(controls: StarControls) -> StarModel {
    load_zams_model(
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            ..controls
        },
        StarJobControls::default(),
    )
    .expect("load 1 Msun ZAMS")
}

/// A uniformly rotating 1 Msun ZAMS model with `w_div_wc_flag` set, its
/// `w_div_w_crit_roche` set from `j_rot` (`set_rotation_info(s, .false.)`).
fn rotating_w_div_wc_model(omega: f64) -> StarModel {
    let mut model = zams_1m(StarControls {
        rotation_flag: true,
        w_div_wc_flag: true,
        ..StarControls::default()
    });
    // A built star has `dt = 0` (`star/private/init.f90:896`); the solve
    // this fixture stands for takes `dt = dt_next`.
    model.dt = model.dt_next;
    model.omega.resize(model.nz, 0.0);
    model.j_rot.resize(model.nz, 0.0);
    model.omega.fill(omega);
    use_xh_to_update_i_rot_and_j_rot(&mut model);
    set_rotation_info(&mut model, false);
    spyres_star::set_hydro_vars(&mut model, false, false)
        .expect("set_hydro_vars");
    model.save_start_values().expect("save_start_values");
    // As the step driver does before a solve (`evolve.f90:427-436`).
    spyres_star::record_start_of_step_energy_integrals(&mut model);
    model
}

#[test]
fn var_layout_appends_w_div_wc_as_last_hydro_slot_with_paired_equation() {
    // `alloc.f90:2359-2363, 2394`: after lnd, lnT, lnR, L (and v, RTI).
    let base = VarLayout::with_flags(8, false, false, false, false);
    assert_eq!(base.i_w_div_wc, None);
    assert_eq!(base.clone().with_w_div_wc(false), base);

    let l = base.clone().with_w_div_wc(true);
    assert_eq!(l.i_w_div_wc, Some(4));
    assert_eq!(l.i_equ_w_div_wc, Some(4));
    assert_eq!((l.nvar_hydro, l.nvar_total), (5, 13));
    assert_eq!(l.chem_var_index(0), 5);
    assert_eq!(l.variable_name(4, &[]), "w_div_wc");
    assert_eq!(l.equation_name(4, &[]), "equ_w_div_wc");
    assert_eq!(l.paired_variable_name(4, &[]), "w_div_wc");
    // Applying the flag twice does not add a second slot.
    assert_eq!(l.clone().with_w_div_wc(true), l);

    let lv =
        VarLayout::with_flags(3, true, false, false, true).with_w_div_wc(true);
    assert_eq!(
        (lv.i_v, lv.i_alpha_rti, lv.i_w_div_wc),
        (Some(4), Some(5), Some(6))
    );
    assert_eq!((lv.nvar_hydro, lv.nvar_total), (7, 10));

    let controls = StarControls {
        w_div_wc_flag: true,
        ..StarControls::default()
    };
    assert_eq!(VarLayout::from_controls(8, &controls), l);
}

#[test]
fn w_div_wc_residual_vanishes_where_jrot_matches_closed_form_fit() {
    let mut model = rotating_w_div_wc_model(3.0e-4);
    let k = model.nz / 3;
    let w0 = 0.6_f64;
    let (g0, dg0) = g_and_dg(w0);
    let s = (model.cgrav[k] * model.m[k] * model.r[k]).sqrt();
    // Below `jr_lim1` (w = 0.89), the residual is `j/sqrt(G m r) - g(w)`.
    model.j_rot[k] = g0 * s;
    model.aux.w_div_wc[k] = w0;

    let resid = w_div_wc_residual(&model, k);
    assert!(resid.val.abs() <= 1.0e-14, "residual {}", resid.val);
    // d/dw = -g'(w); d/dlnR of j/sqrt(G m r) = -j/(2 sqrt(G m r)).
    let d_w = resid.d1[I_W_DIV_WC_00];
    assert!(
        (d_w + dg0).abs() <= 1.0e-12 * dg0.abs(),
        "{d_w} vs {}",
        -dg0
    );
    let d_lnr = resid.d1[I_LNR_00];
    assert!((d_lnr + 0.5 * g0).abs() <= 1.0e-12 * g0, "{d_lnr}");
    // Only the `lnR_00` and `w_div_wc_00` slots are set.
    for (slot, d) in resid.d1.iter().enumerate() {
        if slot != I_W_DIV_WC_00 && slot != I_LNR_00 {
            assert_eq!(*d, 0.0, "slot {slot}");
        }
    }

    // Negative `j_rot` flips the sign of the angular momentum term only.
    model.j_rot[k] = -g0 * s;
    let neg = w_div_wc_residual(&model, k);
    assert!((neg.val + 2.0 * g0).abs() <= 1.0e-14);
}

#[test]
fn w_div_wc_residual_caps_jrot_with_upstream_sigmoid_above_jr_lim1() {
    let mut model = rotating_w_div_wc_model(3.0e-4);
    let k = model.nz / 3;
    let (lim1, _) = g_and_dg(model.controls.mix_wind.w_div_wcrit_max);
    let (lim2, _) = g_and_dg(model.controls.mix_wind.w_div_wcrit_max2);
    assert_eq!(model.controls.mix_wind.w_div_wcrit_max, 0.89);
    assert_eq!(model.controls.mix_wind.w_div_wcrit_max2, 0.90);
    let s = (model.cgrav[k] * model.m[k] * model.r[k]).sqrt();
    let ratio = f64::midpoint(lim1, lim2);
    model.j_rot[k] = ratio * s;
    let w0 = 0.7_f64;
    model.aux.w_div_wc[k] = w0;
    let (g0, _) = g_and_dg(w0);

    let resid = w_div_wc_residual(&model, k);
    // `sigmoid` of `star/private/hydro_rotation.f90:916-920`.
    let expect = roche_sigmoid(ratio, lim1, lim2) - g0;
    assert!(
        (resid.val - expect).abs() <= 1.0e-13,
        "{} vs {expect}",
        resid.val
    );
    // The capped term is between the two limits.
    let capped = resid.val + g0;
    assert!(capped > lim1 && capped < lim2);

    model.j_rot[k] = -ratio * s;
    let neg = w_div_wc_residual(&model, k);
    assert!(
        (neg.val - (-roche_sigmoid(ratio, lim1, lim2) - g0)).abs() <= 1.0e-13
    );
}

#[test]
fn w_div_wc_residual_is_small_at_bisected_w_div_w_roche_jrot() {
    // Consistency between `w_div_w_roche_jrot` with `w_div_wc_flag`
    // (bisection to 1e-6, `hydro_rotation.f90:150-179`) and the equation it
    // initialises: both apply the same sigmoid cap.
    let mut model = rotating_w_div_wc_model(3.0e-4);
    let k = model.nz / 3;
    let s = (model.cgrav[k] * model.m[k] * model.r[k]).sqrt();
    for ratio in [0.2, 0.5, 0.8] {
        model.j_rot[k] = ratio * s;
        let w = w_div_w_roche_jrot(
            model.r[k],
            model.m[k],
            model.j_rot[k],
            model.cgrav[k],
            0.89,
            0.90,
            true,
        );
        model.aux.w_div_wc[k] = w;
        let (_, dg) = g_and_dg(w);
        let resid = w_div_wc_residual(&model, k);
        assert!(
            resid.val.abs() <= 1.0e-6 * dg,
            "ratio {ratio}: {}",
            resid.val
        );
    }
}

#[test]
fn fp_ft_w_partials_are_set_only_with_w_div_wc_flag() {
    let mut model = rotating_w_div_wc_model(4.0e-4);
    let k = 1;
    let w = model.aux.w_div_wc[k];
    assert!(w > 0.1, "surface w {w}");
    // Closed-form derivatives of Fabry et al. (2022) Eqs. A.10 and A.11.
    let (a_fit, a_prime, _, _) = a_and_da(w);
    let fp_num =
        1.0 - TWO_THIRDS * pow2(w) - 0.2133 * pow4(w) - 0.1068 * pow6(w);
    let fp_num_prime =
        -2.0 * TWO_THIRDS * w - 4.0 * 0.2133 * pow3(w) - 6.0 * 0.1068 * pow5(w);
    let ft_num = 1.0 - 0.07955 * pow4(w) - 0.2322 * pow6(w);
    let ft_num_prime = -4.0 * 0.07955 * pow3(w) - 6.0 * 0.2322 * pow5(w);
    let dfp = (fp_num_prime * a_fit - fp_num * a_prime) / (a_fit * a_fit);
    let dft = (ft_num_prime * a_fit - ft_num * a_prime) / (a_fit * a_fit);
    assert!(
        (model.aux.d_fp_rot_dw_div_wc[k] - dfp).abs() <= 1.0e-12 * dfp.abs()
    );
    assert!(
        (model.aux.d_ft_rot_dw_div_wc[k] - dft).abs() <= 1.0e-12 * dft.abs()
    );

    model.override_controls_with("test:w_div_wc", "test setup", |__cfg| {
        __cfg.w_div_wc_flag = false;
    }).unwrap();
    set_rotation_info(&mut model, true);
    assert!(model.aux.d_fp_rot_dw_div_wc.iter().all(|&d| d == 0.0));
    assert!(model.aux.d_ft_rot_dw_div_wc.iter().all(|&d| d == 0.0));
}

#[test]
fn save_eqn_residual_unpacks_w_div_wc_partials_into_its_column() {
    let layout = VarLayout::with_flags(2, false, false, false, false)
        .with_w_div_wc(true);
    let iwc = layout.i_w_div_wc.expect("slot");
    let nvar = layout.nvar_total;
    let nz = 3;
    let mut sys = HenyeySystem::new(nz, nvar, vec![1.0; nz * nvar]);
    let mut resid = StarAdOrder1::constant(0.25);
    resid.d1[I_W_DIV_WC_00 - 1] = 2.0;
    resid.d1[I_W_DIV_WC_00] = 3.0;
    resid.d1[I_W_DIV_WC_00 + 1] = 5.0;
    let k = 1;
    let i_equ = layout.i_equ_w_div_wc.expect("equ");
    sys.save_eqn_residual(&layout, k, i_equ, &resid);
    let row = (k * nvar + i_equ) * nvar;
    assert_eq!(sys.equ[k * nvar + i_equ], 0.25);
    assert_eq!(sys.lblk[row + iwc], 2.0);
    assert_eq!(sys.dblk[row + iwc], 3.0);
    assert_eq!(sys.ublk[row + iwc], 5.0);

    // Without the slot the partial has no column to go to.
    let plain = VarLayout::with_flags(2, false, false, false, false);
    let mut sys0 = HenyeySystem::new(
        nz,
        plain.nvar_total,
        vec![1.0; nz * plain.nvar_total],
    );
    sys0.save_eqn_residual(
        &plain,
        k,
        0,
        &StarAdOrder1::variable(1.0, I_W_DIV_WC_00),
    );
    assert!(sys0.dblk.iter().all(|&d| d == 0.0));
}

#[test]
fn henyey_w_div_wc_column_matches_central_differences() {
    let mut model = rotating_w_div_wc_model(3.0e-4);
    let nz = model.nz;
    let base = eval_henyey_equations(&mut model, false).expect("base");
    let nvar = base.nvar;
    let layout = model.layout.clone();
    let iwc = layout.i_w_div_wc.expect("w_div_wc slot");
    assert_eq!(nvar, layout.nvar_hydro);
    let w0 = model.aux.w_div_wc.clone();
    let rows = [
        layout.i_equ_w_div_wc.expect("equ"),
        layout.i_dv_dt,
        layout.i_equ_l,
    ];
    let mut checked_nonzero = [false; 3];
    for k in [1, nz / 4, nz / 2, 3 * nz / 4] {
        let h = 1.0e-6;
        model.aux.w_div_wc.clone_from(&w0);
        model.aux.w_div_wc[k] += h;
        let hi = eval_henyey_equations(&mut model, false).expect("hi");
        model.aux.w_div_wc.clone_from(&w0);
        model.aux.w_div_wc[k] -= h;
        let lo = eval_henyey_equations(&mut model, false).expect("lo");
        for (n, &i_equ) in rows.iter().enumerate() {
            let fd = (hi.equ[k * nvar + i_equ] - lo.equ[k * nvar + i_equ])
                / (2.0 * h);
            let ana = base.dblk[(k * nvar + i_equ) * nvar + iwc];
            let scale = ana.abs().max(fd.abs()).max(1.0e-12);
            assert!(
                (ana - fd).abs() <= 1.0e-5 * scale,
                "k={k} equ={i_equ}: ana={ana:e} fd={fd:e}"
            );
            if ana != 0.0 {
                checked_nonzero[n] = true;
            }
        }
    }
    model.aux.w_div_wc.clone_from(&w0);
    assert_eq!(checked_nonzero, [true; 3]);
}

struct TempDir(PathBuf);

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn star_job_change_initial_w_div_wc_flag_adds_the_solver_variable() {
    let dir = TempDir(
        std::env::temp_dir()
            .join(format!("spyres_w_div_wc_job_{}", std::process::id())),
    );
    fs::create_dir_all(&dir.0).expect("mkdir");

    let defaults = StarJobControls::default();
    assert!(!defaults.change_w_div_wc_flag);
    assert!(!defaults.change_initial_w_div_wc_flag);
    assert!(!defaults.new_w_div_wc_flag);

    let path = dir.0.join("inlist");
    fs::write(
        &path,
        "&star_job\n  change_initial_w_div_wc_flag = .true.\n  new_w_div_wc_flag = .true.\n/\n\
         &kap\n  Zbase = 0.02d0\n/\n\
         &controls\n  initial_mass = 1.0d0\n/\n",
    )
    .expect("write inlist");
    let bundle = InlistBundle::from_file(&path).expect("parse");
    assert_eq!(bundle.validation_report.unsupported_controls.len(), 0);
    assert!(bundle.job.change_initial_w_div_wc_flag);
    assert!(bundle.job.new_w_div_wc_flag);
    assert!(!bundle.job.change_w_div_wc_flag);

    let mut extras = DefaultStarExtras;
    let model = init_or_update_model_from_bundle(&bundle, None, &mut extras)
        .expect("init");
    assert!(model.controls.w_div_wc_flag);
    let n = model.layout.nvar_hydro;
    assert_eq!(model.layout.i_w_div_wc, Some(n - 1));
    assert_eq!(model.layout.nvar_total, n + model.species);
}
