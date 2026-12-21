// SPDX-License-Identifier: GPL-3.0-or-later
//! Unit tests for the rotation refreshes of the step (issue #782): which
//! `set_rotation_info` and `use_xh_to_update_i_rot` calls each routine makes,
//! counted through a tidal deformation hook, against the upstream call graph
//! of MESA 26.4.1, and the `lnR_00` partials of `fp_rot` and `ft_rot` in the
//! momentum and MLT equations, against central differences.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use spyres_const::R_SUN;

use crate::evolve::support::{set_start_of_step_info, StartOfStepCall};
use crate::state::aux_hooks::{
    TidalDeformationHandle, TidalDeformationHook, TidalShellDeformation,
};
use crate::state::star_ad::I_LNR_00;
use crate::{load_zams_model, StarControls, StarJobControls, StarModel};

/// A hook with `fp`, `ft` and `i_rot` smooth in `r` and their exact `lnR`
/// derivatives, a fixed blend weight, and a call counter.
struct CountingHook {
    calls: AtomicUsize,
    f_switch: f64,
}

impl TidalDeformationHook for CountingHook {
    fn eval_shell(
        &self,
        _k: usize,
        r_cm: f64,
        _omega: f64,
    ) -> TidalShellDeformation {
        self.calls.fetch_add(1, Ordering::Relaxed);
        let lnr = spyres_math::log(r_cm / R_SUN);
        TidalShellDeformation {
            fp: 0.9 + 0.01 * lnr,
            d_fp_dlnr: 0.01,
            ft: 0.95 + 0.02 * lnr,
            d_ft_dlnr: 0.02,
            i_rot: 0.1 * r_cm * r_cm,
            d_irot_dlnr: 0.2 * r_cm * r_cm,
            f_switch: self.f_switch,
        }
    }
}

fn rotating_model() -> StarModel {
    let mut ctrl = StarControls {
        initial_mass: 1.0,
        initial_z: 0.02,
        zbase: 0.02,
        rotation_flag: true,
        use_gravity_rotation_correction: true,
        ..StarControls::default()
    };
    ctrl.mix_wind.mlt_use_rotation_correction = true;
    let mut model =
        load_zams_model(ctrl, StarJobControls::default()).expect("1M ZAMS");
    model.omega.fill(2.0e-5);
    crate::hydro::rotation::use_xh_to_update_i_rot_and_j_rot(&mut model);
    crate::hydro::rotation::set_rotation_info(&mut model, false);
    crate::set_hydro_vars(&mut model, false, false).expect("set_hydro_vars");
    model
}

fn attach(model: &mut StarModel, f_switch: f64) -> Arc<CountingHook> {
    let hook = Arc::new(CountingHook {
        calls: AtomicUsize::new(0),
        f_switch,
    });
    model.aux.tidal_deformation = Some(TidalDeformationHandle(hook.clone()));
    hook
}

fn take_calls(hook: &CountingHook) -> usize {
    hook.calls.swap(0, Ordering::Relaxed)
}

/// Hook calls made by one `set_rotation_info` and by one
/// `use_xh_to_update_i_rot` on `model`.
fn unit_counts(model: &StarModel) -> (usize, usize) {
    let mut m = model.clone();
    let hook = attach(&mut m, 0.5);
    crate::hydro::rotation::set_rotation_info(&mut m, true);
    let per_set_rotation_info = take_calls(&hook);
    crate::hydro::rotation::use_xh_to_update_i_rot(&mut m);
    let per_use_xh = take_calls(&hook);
    assert_eq!(per_use_xh, m.nz);
    assert_eq!(per_set_rotation_info, 2 * m.nz);
    (per_set_rotation_info, per_use_xh)
}

fn rotation_bits(model: &StarModel) -> Vec<[u64; 4]> {
    (0..model.nz)
        .map(|k| {
            [
                model.omega[k].to_bits(),
                model.aux.i_rot[k].to_bits(),
                model.aux.fp_rot[k].to_bits(),
                model.aux.ft_rot[k].to_bits(),
            ]
        })
        .collect()
}

/// `set_start_of_step_info` (`star/private/evolve.f90:1768-1775`) makes two
/// `set_rotation_info(s, .true.)` calls when the variables need setting,
/// `set_vars` -> `set_hydro_vars` (`hydro_vars.f90:539-543`) and `do_report`
/// -> `set_surf_avg_rotation_info` (`report.f90:211`,
/// `hydro_rotation.f90:617`), and only `do_report`'s otherwise.
#[test]
fn test_set_start_of_step_info_makes_set_vars_and_do_report_rotation_refreshes()
{
    let base = rotating_model();
    let (per_sri, _) = unit_counts(&base);
    for call in [
        StartOfStepCall::BeforeDoMesh,
        StartOfStepCall::AfterPrepareForNewTry,
    ] {
        let mut m = base.clone();
        let hook = attach(&mut m, 0.5);
        m.aux.need_to_setvars = true;
        set_start_of_step_info(&mut m, call).expect("start of step");
        assert_eq!(take_calls(&hook), 2 * per_sri, "{call:?}, setvars");

        let mut m = base.clone();
        let hook = attach(&mut m, 0.5);
        m.aux.need_to_setvars = false;
        let mut want = m.clone();
        crate::hydro::rotation::set_rotation_info(&mut want, true);
        take_calls(&hook);
        set_start_of_step_info(&mut m, call).expect("start of step");
        assert_eq!(take_calls(&hook), per_sri, "{call:?}, no setvars");
        assert_eq!(rotation_bits(&m), rotation_bits(&want), "{call:?}");
    }
}

/// The refreshes with no upstream `set_rotation_info` (issue #761, the binary
/// set-up and post-remesh `set_vars`) leave the rotation information alone;
/// `set_hydro_vars` makes its one call (`hydro_vars.f90:539-543`).
#[test]
fn test_set_hydro_vars_keep_rotation_info_makes_no_rotation_refresh() {
    let base = rotating_model();
    let (per_sri, _) = unit_counts(&base);
    let mut m = base.clone();
    let hook = attach(&mut m, 0.5);
    let before = rotation_bits(&m);
    crate::hydro::vars::set_hydro_vars_keep_rotation_info(&mut m)
        .expect("keep rotation info");
    assert_eq!(take_calls(&hook), 0);
    assert_eq!(rotation_bits(&m), before);
    crate::set_hydro_vars(&mut m, false, false).expect("set_hydro_vars");
    assert_eq!(take_calls(&hook), per_sri);
    assert_ne!(rotation_bits(&m), before);
}

/// The rotation block of `do_step_part1` (`star/private/evolve.f90:340-353`):
/// `set_cgrav`, `use_xh_to_update_i_rot`, then `set_rotation_info(s, .true.)`.
#[test]
fn test_do_step_part1_rotation_runs_use_xh_then_set_rotation_info() {
    let base = rotating_model();
    let (per_sri, per_use_xh) = unit_counts(&base);
    let mut m = base.clone();
    let hook = attach(&mut m, 0.5);
    let mut want = m.clone();
    crate::hydro::rotation::use_xh_to_update_i_rot(&mut want);
    crate::hydro::rotation::set_rotation_info(&mut want, true);
    take_calls(&hook);
    crate::evolve::evolve::do_step_part1_rotation(&mut m)
        .expect("rotation block");
    assert_eq!(take_calls(&hook), per_use_xh + per_sri);
    assert_eq!(rotation_bits(&m), rotation_bits(&want));
}

/// A case `other_cgrav` hook that halves `cgrav`.
struct HalfCgrav;

impl crate::state::aux_hooks::StarModelHook for HalfCgrav {
    fn apply(
        &self,
        model: &mut StarModel,
    ) -> Result<(), crate::controls::StarError> {
        let nz = model.nz;
        model.cgrav[..nz].fill(0.5 * spyres_const::STANDARD_CGRAV);
        Ok(())
    }
}

/// With `rotation_flag` the block calls `set_cgrav` first
/// (`star/private/evolve.f90:340-341`), so an `other_cgrav` hook sets
/// `cgrav` before `set_rotation_info` reads it.
#[test]
fn test_do_step_part1_rotation_runs_other_cgrav_hook_before_rotation_info() {
    let mut m = rotating_model();
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_other_cgrav = true;
    }).unwrap();
    m.aux.other_cgrav =
        Some(crate::state::aux_hooks::StarModelHookHandle::new(HalfCgrav));
    let mut want = m.clone();
    want.cgrav.fill(0.5 * spyres_const::STANDARD_CGRAV);
    crate::hydro::rotation::use_xh_to_update_i_rot(&mut want);
    crate::hydro::rotation::set_rotation_info(&mut want, true);
    crate::evolve::evolve::do_step_part1_rotation(&mut m)
        .expect("rotation block");
    for k in 0..m.nz {
        assert_eq!(
            m.cgrav[k].to_bits(),
            (0.5 * spyres_const::STANDARD_CGRAV).to_bits(),
            "k={k}"
        );
    }
    assert_eq!(rotation_bits(&m), rotation_bits(&want));
}

/// The rotation part of `set_current_to_old`
/// (`star/private/evolve_support.f90:205-219`), on every try
/// (`evolve.f90:401`): `use_xh_to_update_i_rot`, then `omega = j_rot/i_rot`.
#[test]
fn test_set_current_to_old_rotation_updates_i_rot_from_xh_then_omega() {
    let base = rotating_model();
    let mut m = base.clone();
    let hook = attach(&mut m, 0.5);
    crate::evolve::evolve::set_current_to_old_rotation(&mut m);
    assert_eq!(take_calls(&hook), m.nz);
    for k in 0..m.nz {
        assert_eq!(
            m.omega[k].to_bits(),
            (m.j_rot[k] / m.aux.i_rot[k]).to_bits(),
            "face {k}"
        );
    }
}

/// Central difference of `value(model)` in `lnR(k)`, with `r(k) = exp(lnR(k))`
/// and the rotation information refreshed at each point.
fn central_difference_dlnr(
    base: &StarModel,
    k: usize,
    value: impl Fn(&StarModel) -> f64,
) -> f64 {
    let h = 1.0e-6;
    let eval = |dlnr: f64| {
        let mut m = base.clone();
        m.ln_r[k] += dlnr;
        m.r[k] = spyres_math::exp(m.ln_r[k]);
        crate::hydro::rotation::set_rotation_info(&mut m, true);
        value(&m)
    };
    (eval(h) - eval(-h)) / (2.0 * h)
}

/// `grav = -cgrav*m_grav*inv_R2*fp_rot` with `fp_rot` an
/// `auto_diff_real_star_order1` (`star/private/hydro_momentum.f90:352`):
/// its `lnR_00` partial includes `d fp_rot / d lnR` from the tidal blend.
#[test]
fn test_expected_hse_grav_lnr_partial_includes_fp_rot_partial() {
    let mut base = rotating_model();
    attach(&mut base, 1.0);
    crate::hydro::rotation::set_rotation_info(&mut base, true);
    let k = base.nz / 2;
    let (grav, _) =
        crate::hydro::momentum::expected_hse_grav_and_area(&base, k);
    let fd = central_difference_dlnr(&base, k, |m| {
        crate::hydro::momentum::expected_hse_grav_and_area(m, k)
            .0
            .val
    });
    let ad = grav.d1[I_LNR_00];
    assert!(
        ((ad - fd) / fd).abs() <= 1.0e-7,
        "grav d/dlnR: ad {ad:e} fd {fd:e}"
    );
    // Without the fp_rot partial the derivative would be -2*grav.
    assert!(((ad - (-2.0 * grav.val)) / ad).abs() > 1.0e-4);
}

/// `gradr_factor = ft_rot/fp_rot*gradr_factor(k)` is an
/// `auto_diff_real_star_order1` (`star/private/turb_info.f90:85, 126`)
/// carrying the `lnR_00` partials of `ft_rot` and `fp_rot`.
#[test]
fn test_gradr_factor_lnr_partial_from_ft_and_fp_rot() {
    let mut base = rotating_model();
    attach(&mut base, 1.0);
    crate::hydro::rotation::set_rotation_info(&mut base, true);
    let k = base.nz / 2;
    let gf = crate::hydro::vars::eval_gradr_factor_ad(&base, k);
    let fd = central_difference_dlnr(&base, k, |m| {
        crate::hydro::vars::eval_gradr_factor_ad(m, k).val
    });
    let ad = gf.d1[I_LNR_00];
    assert!(fd.abs() > 0.0);
    assert!(
        ((ad - fd) / fd).abs() <= 1.0e-7,
        "gradr_factor d/dlnR: ad {ad:e} fd {fd:e}"
    );
    // A single star has no lnR partial (`w_div_wc_flag` is off,
    // `star/private/hydro_rotation.f90:799-802`).
    let mut single = rotating_model();
    crate::hydro::rotation::set_rotation_info(&mut single, true);
    assert_eq!(
        crate::hydro::vars::eval_gradr_factor_ad(&single, k).d1[I_LNR_00],
        0.0
    );
}

/// `set_hydro_vars` calls `set_rotation_info` when
/// `rotation_flag .and. (.not. skip_rotation .or. w_div_wc_flag)`
/// (`star/private/hydro_vars.f90:539`); the solver's `set_vars_for_solver`
/// passes `skip_rotation = .true.` (`star/private/solver_support.f90:832`),
/// so a solver evaluation refreshes only with `w_div_wc_flag`.
#[test]
fn test_solver_set_hydro_vars_refreshes_rotation_info_only_with_w_div_wc_flag()
{
    let base = rotating_model();
    let (per_sri, _) = unit_counts(&base);
    for (w_div_wc_flag, want) in [(false, 0), (true, per_sri)] {
        let mut m = base.clone();
        m.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.w_div_wc_flag = w_div_wc_flag;
        }).unwrap();
        let hook = attach(&mut m, 0.5);
        m.aux.doing_struct_burn_mix = true;
        crate::set_hydro_vars(&mut m, false, false).expect("solver set_vars");
        m.aux.doing_struct_burn_mix = false;
        assert_eq!(take_calls(&hook), want, "w_div_wc_flag {w_div_wc_flag}");
    }
    let skips = crate::hydro::vars::SetHydroVarsSkips {
        solver: true,
        ..crate::hydro::vars::SetHydroVarsSkips::default()
    };
    let mut m = base.clone();
    assert!(!crate::hydro::vars::rotation_info_refreshed(&m, skips));
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.w_div_wc_flag = true;
    }).unwrap();
    assert!(crate::hydro::vars::rotation_info_refreshed(&m, skips));
}

/// `ft_rot/fp_rot` is `div_self`
/// (`auto_diff/private/auto_diff_real_star_order1_module.f90:1069-1075`):
/// value `ft*powm1(fp)`, partials `(dft*fp - ft*dfp)*powm1(pow2(fp))`, then
/// `*gradr_factor(k)` (`star/private/turb_info.f90:126`). Checked to the bit
/// for both the `lnR_00` and `i_w_div_wc_00` partials, on values where the
/// product rule of `ft*powm1(fp)` rounds differently.
#[test]
fn test_gradr_factor_is_div_self_of_ft_and_fp_to_the_bit() {
    use crate::state::star_ad::I_W_DIV_WC_00;
    let mut m = rotating_model();
    let k = m.nz / 3;
    let base_fac = m.aux.mixing.gradr_factor[k];
    let mut differs_from_product_rule = false;
    for (fp, ft, dfp_r, dft_r, dfp_w, dft_w) in [
        (0.913, 0.977, 0.0137, 0.0291, -0.31, -0.07),
        (0.8731, 0.9412, -0.0071, 0.0113, -0.47, -0.123),
        (0.99991, 0.99997, 1.3e-5, 7.1e-6, -0.0021, -0.0009),
    ] {
        m.aux.fp_rot[k] = fp;
        m.aux.ft_rot[k] = ft;
        m.aux.d_fp_rot_dlnr[k] = dfp_r;
        m.aux.d_ft_rot_dlnr[k] = dft_r;
        m.aux.d_fp_rot_dw_div_wc[k] = dfp_w;
        m.aux.d_ft_rot_dw_div_wc[k] = dft_w;
        let gf = crate::hydro::vars::eval_gradr_factor_ad(&m, k);
        let q0 = 1.0 / (fp * fp);
        assert_eq!(gf.val.to_bits(), ((ft * (1.0 / fp)) * base_fac).to_bits());
        for (i, dft, dfp) in
            [(I_LNR_00, dft_r, dfp_r), (I_W_DIV_WC_00, dft_w, dfp_w)]
        {
            let want = ((dft * fp - ft * dfp) * q0) * base_fac;
            assert_eq!(gf.d1[i].to_bits(), want.to_bits(), "partial {i}");
            let inv = 1.0 / fp;
            let product_rule = (dft * inv + (-dfp * inv * inv) * ft) * base_fac;
            differs_from_product_rule |=
                product_rule.to_bits() != want.to_bits();
        }
    }
    assert!(differs_from_product_rule, "test values do not discriminate");
}

/// `r_equatorial = r*re_from_rpsi_factor(w2% val, w4% val, w6% val)` with
/// `w2 = pow2(w)`, `w4 = pow4(w)`, `w6 = pow6(w)`
/// (`star/private/hydro_rotation.f90:778-780, 790-795, 882-888`;
/// `math/private/math_pown.f90:94-121`), to the bit, in the report helper
/// and in `eval_fp_ft`.
#[test]
fn test_equatorial_and_polar_r_use_pow4_and_pow6_of_w() {
    let mut m = rotating_model();
    let k = 0;
    let r = m.r[k];
    let mut differs_from_squares = false;
    for i in 1..200 {
        let w = 0.004_7 * f64::from(i);
        if w >= 0.95 {
            break;
        }
        m.aux.w_div_wc[k] = w;
        crate::hydro::rotation::set_rotation_info(&mut m, true);
        let (w2, w4, w6) = (w * w, w * w * w * w, w * w * w * w * w * w);
        let re = (r * crate::hydro::rotation::re_from_rpsi_factor(w2, w4, w6))
            .max(r);
        let rp = (re / (1.0 + 0.5 * w2)).min(r);
        let (re_got, rp_got) =
            crate::io::report::equatorial_and_polar_r_cm(&m, k);
        assert_eq!(
            (re_got.to_bits(), rp_got.to_bits()),
            (re.to_bits(), rp.to_bits()),
            "w {w}"
        );
        let (_, _, rp_fp, re_fp) = crate::hydro::rotation::eval_fp_ft(r, w);
        assert_eq!(
            (re_fp.to_bits(), rp_fp.to_bits()),
            (re.to_bits(), rp.to_bits()),
            "w {w}"
        );
        let (s4, s6) = (w2 * w2, w2 * w2 * w2);
        differs_from_squares |= s4.to_bits() != w4.to_bits()
            || (w2 * s4).to_bits() != w6.to_bits()
            || s6.to_bits() != w6.to_bits();
    }
    assert!(differs_from_squares, "sweep does not discriminate");
}

/// With a binary tidal deformation hook, `roche_fp_ft` sets `r_polar` and
/// `r_equatorial` to `r` after `eval_fp_ft`
/// (`binary/private/binary_roche_deformation.f90:288-289`), so the history
/// ratios read 1 (`star/private/history.f90:2141-2158`) and the surface
/// averages use `r` (`star/private/hydro_rotation.f90:680`).
#[test]
fn test_tidal_hook_sets_equatorial_and_polar_radii_to_r() {
    let mut m = rotating_model();
    m.aux.w_div_wc[0] = 0.5;
    crate::hydro::rotation::set_rotation_info(&mut m, true);
    let (re, rp) = crate::io::report::equatorial_and_polar_r_cm(&m, 0);
    assert!(
        re > m.r[0] && rp < m.r[0],
        "single-star distortion expected"
    );
    attach(&mut m, 0.5);
    crate::hydro::rotation::set_rotation_info(&mut m, true);
    let (re, rp) = crate::io::report::equatorial_and_polar_r_cm(&m, 0);
    assert_eq!(
        (re.to_bits(), rp.to_bits()),
        (m.r[0].to_bits(), m.r[0].to_bits())
    );
}

/// `eval_i_rot` stores the `i_w_div_wc_00` partial of `s% i_rot(k)`
/// (`star/private/hydro_rotation.f90:221-222`), and `set_rotation_info`
/// stores `r_polar`/`r_equatorial` from `eval_fp_ft` (`:556-558, 789-795`).
#[test]
fn test_set_rotation_info_stores_i_rot_w_partial_and_radii() {
    let mut m = rotating_model();
    let k = 3;
    m.aux.w_div_wc[k] = 0.4;
    crate::hydro::rotation::set_rotation_info(&mut m, true);
    let dual = crate::hydro::rotation::eval_i_rot_dual(
        m.r[k],
        0.4,
        m.controls.mix_wind.simple_i_rot_flag,
    );
    assert_eq!(m.aux.i_rot[k].to_bits(), dual.val.to_bits());
    assert_eq!(m.aux.d_i_rot_dw_div_wc[k].to_bits(), dual.d1[0].to_bits());
    assert!(m.aux.d_i_rot_dw_div_wc[k] != 0.0);
    let (_, _, rp, re) = crate::hydro::rotation::eval_fp_ft(m.r[k], 0.4);
    assert_eq!(m.aux.r_polar[k].to_bits(), rp.to_bits());
    assert_eq!(m.aux.r_equatorial[k].to_bits(), re.to_bits());
}

/// `use_other_eval_i_rot` replaces `eval_i_rot` with the installed routine
/// (`star/private/hydro_rotation.f90:325-326`), and a missing routine is
/// the error of `null_other_eval_i_rot` (`star/other/other_eval_i_rot.f90:39-40`).
#[test]
fn test_other_eval_i_rot_hook_and_missing_hook_error() {
    struct Fixed;
    impl crate::state::aux_hooks::OtherEvalIRotHook for Fixed {
        fn call(
            &self,
            _model: &StarModel,
            _k: usize,
            r: f64,
            _w: f64,
        ) -> crate::state::star_ad::StarAdOrder1 {
            let mut out = crate::state::star_ad::StarAdOrder1::constant(r * r);
            out.d1[I_LNR_00] = 2.0 * r * r;
            out
        }
    }
    let mut m = rotating_model();
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_other_eval_i_rot = true;
    }).unwrap();
    assert!(crate::hydro::rotation::require_rotation_hooks(&m).is_err());
    m.aux.other_eval_i_rot =
        Some(crate::state::aux_hooks::OtherEvalIRotHandle::new(Fixed));
    assert!(crate::hydro::rotation::require_rotation_hooks(&m).is_ok());
    let r = m.r[2];
    crate::hydro::rotation::set1_i_rot(&mut m, 2, r);
    assert_eq!(m.aux.i_rot[2].to_bits(), (r * r).to_bits());
    assert_eq!(m.aux.d_i_rot_dlnr[2].to_bits(), (2.0 * r * r).to_bits());
    assert_eq!(m.aux.d_i_rot_dw_div_wc[2], 0.0);
}

/// `use_other_eval_fp_ft` passes `omega(k)` as `aw` and stores the hook's
/// `fp`, `ft`, `r_polar` and `r_equatorial`
/// (`star/private/hydro_rotation.f90:552-555`).
#[test]
fn test_other_eval_fp_ft_hook_sets_factors_and_radii() {
    struct Half;
    impl crate::state::aux_hooks::OtherEvalFpFtHook for Half {
        fn call(
            &self,
            _model: &StarModel,
            _k: usize,
            _xm: f64,
            r: f64,
            _rho: f64,
            aw: f64,
            _r_polar: f64,
            _r_equatorial: f64,
        ) -> Result<crate::state::aux_hooks::OtherEvalFpFtOut, crate::StarError>
        {
            Ok(crate::state::aux_hooks::OtherEvalFpFtOut {
                fp: crate::state::star_ad::StarAdOrder1::constant(0.5),
                ft: crate::state::star_ad::StarAdOrder1::constant(aw),
                r_polar: 0.25 * r,
                r_equatorial: 2.0 * r,
            })
        }
    }
    let mut m = rotating_model();
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_other_eval_fp_ft = true;
    }).unwrap();
    assert!(crate::hydro::rotation::require_rotation_hooks(&m).is_err());
    m.aux.other_eval_fp_ft =
        Some(crate::state::aux_hooks::OtherEvalFpFtHandle::new(Half));
    crate::hydro::rotation::set_rotation_info(&mut m, true);
    let k = 1;
    assert_eq!(m.aux.fp_rot[k], 0.5);
    assert_eq!(m.aux.ft_rot[k].to_bits(), m.omega[k].to_bits());
    assert_eq!(m.aux.r_polar[k].to_bits(), (0.25 * m.r[k]).to_bits());
    let (re, rp) = crate::io::report::equatorial_and_polar_r_cm(&m, k);
    assert_eq!((re, rp), (2.0 * m.r[k], 0.25 * m.r[k]));
}

/// `set_surf_avg_rotation_info` stores the averages it computes after
/// `set_rotation_info(s, .true.)`, and zeroes them without `rotation_flag`
/// (`star/private/hydro_rotation.f90:601-617, 728-737`).
#[test]
fn test_set_surf_avg_rotation_info_stores_and_zeroes() {
    let mut m = rotating_model();
    crate::io::report::set_surf_avg_rotation_info(&mut m);
    let want = crate::io::report::eval_surf_avg_rotation_info(&m);
    assert!(want.omega > 0.0);
    assert_eq!(m.aux.surf_avg_rot.omega.to_bits(), want.omega.to_bits());
    assert_eq!(
        m.aux.surf_avg_rot.v_div_v_crit.to_bits(),
        want.v_div_v_crit.to_bits()
    );
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.rotation_flag = false;
    }).unwrap();
    crate::io::report::set_surf_avg_rotation_info(&mut m);
    assert_eq!(m.aux.surf_avg_rot.omega, 0.0);
    assert_eq!(m.aux.surf_avg_rot.lrad_div_ledd, 0.0);
}

/// With `j_rot_flag` (`set_flags.f90:648-715`), `set_hydro_vars` fills
/// `j_flux` (`hydro_vars.f90:633-638`), `save_start_values` sets
/// `j_rot_start` (`struct_burn_mix.f90:310`), `xh(i_j_rot)` holds `j_rot`
/// (`:154-155`), the `dj_rot_dt` residual built from them is finite in
/// every cell (`hydro_eqns.f90:667-719`), and the `j_rot` variable has the
/// `x_scale` of `solver_support.f90:60-61`.
#[test]
fn test_j_rot_flag_wires_j_flux_start_values_and_dj_rot_dt_equation() {
    let mut m = rotating_model();
    crate::init::job_flags::set_w_div_wc_flag(&mut m, true);
    crate::init::job_flags::set_j_rot_flag(&mut m, true);
    let ij = m.layout.i_j_rot.expect("i_j_rot");
    // The flag changes the layout only; `xh` is packed with it before the
    // next evaluation, as `do_star_job_controls_after`'s callers do.
    m.pack_xh();
    crate::set_hydro_vars(&mut m, false, false).expect("set_hydro_vars");
    assert_eq!(m.aux.j_flux.len(), m.nz);
    assert_eq!(m.aux.j_flux[m.nz - 1].val.to_bits(), 0);
    m.save_start_values().expect("save_start_values");
    let nv = m.layout.nvar_hydro;
    for k in 0..m.nz {
        assert_eq!(m.xh[k * nv + ij].to_bits(), m.j_rot[k].to_bits());
        assert_eq!(m.aux.j_rot_start[k].to_bits(), m.j_rot[k].to_bits());
    }
    m.dt = 1.0e7;
    m.aux.total_abs_angular_momentum =
        (0..m.nz).map(|k| m.j_rot[k].abs() * m.dm_bar[k]).sum();
    let nvar = m.layout.nvar(false);
    let mut x_scale = Vec::new();
    crate::hydro::eqns::compute_x_scale_into(&m, false, &mut x_scale);
    let mut sys =
        crate::hydro::eqns::HenyeySystem::new(m.nz, nvar, x_scale.clone());
    let ieq = m.layout.i_dj_rot_dt.expect("i_dj_rot_dt");
    let ctx = crate::hydro::solver_support_unwired::DjRotDtContext {
        i_dj_rot_dt: ieq,
        i_j_rot: ij,
        j_flux: &m.aux.j_flux,
        j_rot_start: &m.aux.j_rot_start,
        total_abs_angular_momentum: m.aux.total_abs_angular_momentum,
    };
    for k in 0..m.nz {
        crate::hydro::solver_support_unwired::do1_dj_rot_dt_eqn(
            &m, k, &mut sys, &ctx,
        );
        assert!(sys.equ[k * nvar + ieq].is_finite(), "cell {k}");
        let want = 10.0 * (m.cgrav[k] * m.m[k] * m.aux.r_start[k]).sqrt();
        assert_eq!(x_scale[k * nvar + ij].to_bits(), want.to_bits());
    }
}
