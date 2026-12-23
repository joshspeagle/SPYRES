// SPDX-License-Identifier: GPL-3.0-or-later
//! Private unit tests for `micro/op_mono.rs` (`#[cfg(test)] #[path]`).

use super::*;

fn controls(off: f64, on: f64) -> OpMonoControls {
    OpMonoControls {
        high_logt_op_mono_full_off: off,
        high_logt_op_mono_full_on: on,
        ..OpMonoControls::default()
    }
}

#[test]
fn default_controls_leave_op_mono_off_everywhere() {
    let c = OpMonoControls::default();
    for log_t in [-1.0, 3.5, 5.0, 6.0, 9.0] {
        assert_eq!(frac_op_mono(&c, log_t).unwrap().val, 0.0);
        check_get_kap_op_mono(&c, 5, log_t).unwrap();
    }
}

#[test]
fn blend_is_one_inside_and_zero_above_full_off() {
    let c = controls(6.3, 5.8);
    assert_eq!(frac_op_mono(&c, 5.0).unwrap().val, 1.0);
    assert_eq!(frac_op_mono(&c, 5.8).unwrap().val, 1.0);
    assert_eq!(frac_op_mono(&c, 6.3).unwrap().val, 0.0);
    assert_eq!(frac_op_mono(&c, 7.0).unwrap().val, 0.0);
    // Low limits at their `-99` defaults: `log_t <= low_full_off` turns
    // OP mono off.
    assert_eq!(frac_op_mono(&c, -99.0).unwrap().val, 0.0);
}

#[test]
fn blend_midpoint_and_quarter_point_follow_the_quintic() {
    // Exact binary inputs: off - on = 0.5, so alfa = (logT - 5.5) / 0.5.
    let c = controls(6.0, 5.5);
    // alfa = 0.5: quintic 0.5^3 (10 - 15/2 + 6/4) = 0.5 exactly.
    assert_eq!(frac_op_mono(&c, 5.75).unwrap().val, 0.5);
    // alfa = 0.25: 1 - 0.25^3 (10 - 3.75 + 0.375) = 1 - 0.103515625.
    assert_eq!(frac_op_mono(&c, 5.625).unwrap().val, 0.896_484_375);
    // Low ramp: alfa = (logT - low_on) / (low_off - low_on).
    let c = OpMonoControls {
        low_logt_op_mono_full_on: 4.0,
        low_logt_op_mono_full_off: 3.5,
        ..controls(6.0, 5.5)
    };
    assert_eq!(frac_op_mono(&c, 3.75).unwrap().val, 0.5);
    assert_eq!(frac_op_mono(&c, 3.5).unwrap().val, 0.0);
}

#[test]
fn negative_high_limit_disables_op_mono() {
    let c = OpMonoControls {
        high_logt_op_mono_full_off: 6.0,
        high_logt_op_mono_full_on: -1.0,
        ..OpMonoControls::default()
    };
    assert_eq!(frac_op_mono(&c, 5.0).unwrap().val, 0.0);
}

#[test]
fn out_of_order_controls_are_an_explicit_error() {
    let c = controls(5.8, 6.3);
    let msg = frac_op_mono(&c, 5.0).unwrap_err().to_string();
    assert!(
        msg.contains("star/private/kap_support.f90:157-165"),
        "{msg}"
    );
}

#[test]
fn frac_partials_follow_the_auto_diff_operators() {
    // Inside the high ramp: alfa = (1/(off - on))*(logT - on) with
    // d alfa/d lnT = (1/(off - on))*(1/ln10), then the quintic.
    let c = controls(6.3, 5.8);
    let log_t = 6.1;
    let b = frac_op_mono(&c, log_t).unwrap();
    let q0 = 1.0 / (6.3 - 5.8);
    let a = q0 * (log_t - 5.8);
    let da = q0 * (1.0 / LN10);
    let v6 = a * 6.0;
    let w = -v6 + 15.0;
    let y = a * w;
    let dy = da * w + a * (-(da * 6.0));
    let x = y + -10.0;
    let p1 = a * a;
    let dp1 = da * a + a * da;
    let p2 = p1 * a;
    let dp2 = dp1 * a + p1 * da;
    let p3 = p2 * x;
    let dp3 = dp2 * x + p2 * dy;
    assert_eq!(b.val.to_bits(), (-(-p3) + 1.0).to_bits());
    assert_eq!(b.d1val2.to_bits(), (-(-dp3)).to_bits());
    assert_eq!(b.d1val1, 0.0);
    // Fully on: beta = 1 with zero partials.
    let on = frac_op_mono(&c, 5.0).unwrap();
    assert_eq!((on.val, on.d1val2), (1.0, 0.0));
}

#[test]
fn blend_follows_the_auto_diff_operators() {
    let beta = Ad2 {
        val: 0.25,
        d1val1: 0.0,
        d1val2: -0.5,
    };
    let lnkap_op = Ad2 {
        val: 1.5,
        d1val1: 0.75,
        d1val2: -2.0,
    };
    let (kap, d_rho, d_t) = blend_op_mono(beta, lnkap_op, 2.0, 0.5, -1.0);
    let lnk = spyres_math::log(2.0);
    let a = -0.25 + 1.0;
    let val = a * lnk + 0.25 * 1.5;
    assert_eq!(kap.to_bits(), spyres_math::exp(val).to_bits());
    assert_eq!(d_rho, -0.0 * lnk + a * 0.5 + (0.0 * 1.5 + 0.25 * 0.75));
    assert_eq!(d_t, 0.5 * lnk + -a + (-0.5 * 1.5 + 0.25 * -2.0));
}

#[test]
fn mombarg_outside_3p5_to_8_is_an_explicit_error() {
    let c = OpMonoControls {
        op_mono_method: String::from("mombarg"),
        ..controls(6.3, 5.8)
    };
    let species = [("h1", 1.0), ("he4", 4.0)];
    let cell = OpMonoCell {
        k: 5,
        log_rho: -8.0,
        log_t: 3.4,
        zbar: 1.0,
        xa: &[0.7, 0.3],
        species: &species,
        z_and_a: &[(1, 1), (2, 4)],
        factors: &[1.0, 1.0],
        use_other_kap: false,
    };
    let err = get_kap_op_mono(&c, &KapConfig::default(), &cell)
        .unwrap_err()
        .to_string();
    assert!(err.contains("#169, #904"), "{err}");
    // Cells 0 and 1 never use 'mombarg'.
    let surface = OpMonoCell { k: 1, ..cell };
    assert_eq!(
        get_kap_op_mono(&c, &KapConfig::default(), &surface).unwrap(),
        OpMonoKap::Standard
    );
    // Above high_full_off the fraction is zero.
    let hot = OpMonoCell { log_t: 7.0, ..cell };
    assert_eq!(
        get_kap_op_mono(&c, &KapConfig::default(), &hot).unwrap(),
        OpMonoKap::Standard
    );
}

/// `kap_fracs` that `get_kap` leaves unset at beta = 1 are the unset local,
/// `7FF4000000000000` (#907, #1491).
#[test]
fn unset_kap_fracs_are_the_snan_local() {
    assert!(kap_fracs_unset()
        .iter()
        .all(|x| x.to_bits() == 0x7FF4_0000_0000_0000));
}

#[test]
fn get_kap_errors_only_where_the_blend_is_positive() {
    let c = controls(6.3, 5.8);
    check_get_kap_op_mono(&c, 10, 6.5).unwrap();
    let msg = check_get_kap_op_mono(&c, 10, 5.0).unwrap_err().to_string();
    assert!(msg.contains(OP_MONO_NOT_PORTED), "{msg}");
    assert!(msg.contains("(#2000)"), "{msg}");
    // `'mombarg'` skips the atmosphere and the surface cell.
    let m = OpMonoControls {
        op_mono_method: String::from("mombarg"),
        ..controls(6.3, 5.8)
    };
    check_get_kap_op_mono(&m, 0, 5.0).unwrap();
    check_get_kap_op_mono(&m, 1, 5.0).unwrap();
    assert!(check_get_kap_op_mono(&m, 2, 5.0).is_err());
}

#[test]
fn diffusion_load_applies_only_to_hu_below_max_t() {
    let hu = OpMonoControls::default();
    // `diffusion_max_T_for_radaccel = 0` default: never loads.
    check_diffusion_op_mono_load(&hu, 1.0e4, 0.0).unwrap();
    let msg = check_diffusion_op_mono_load(&hu, 1.0e4, 1.0e7)
        .unwrap_err()
        .to_string();
    assert!(msg.contains(ENV_OP_MONO_DATA_PATH), "{msg}");
    assert!(msg.contains(OP4STARS_BUNDLE), "{msg}");
    let m = OpMonoControls {
        op_mono_method: String::from("mombarg"),
        ..OpMonoControls::default()
    };
    check_diffusion_op_mono_load(&m, 1.0e4, 1.0e7).unwrap();
}

#[test]
fn missing_data_names_control_environment_and_bundle() {
    let c = OpMonoControls {
        op_mono_data_path: String::from("/nonexistent/op_mono"),
        ..OpMonoControls::default()
    };
    let msg = load_op_mono_data(&c, "site")
        .map(|_| ())
        .unwrap_err()
        .to_string();
    assert!(msg.contains("op_mono_data_path"), "{msg}");
    assert!(msg.contains("/nonexistent/op_mono/m01.index"), "{msg}");
    assert!(!msg.contains(OP_MONO_NOT_PORTED), "{msg}");
    let m = OpMonoControls {
        op_mono_method: String::from("mombarg"),
        ..OpMonoControls::default()
    };
    let msg = load_op_master(&m, "site")
        .map(|_| ())
        .unwrap_err()
        .to_string();
    assert!(msg.contains("emesh_data_for_op_mono_path"), "{msg}");
    assert!(msg.contains(ENV_OP_MONO_MASTER_GRID), "{msg}");
    assert!(msg.contains(MASTER_GRID_BUNDLE), "{msg}");
}

#[test]
fn present_data_reaches_the_loaders() {
    let dir = std::env::temp_dir()
        .join(format!("spyres_op_mono_test_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("m01.index"), b"1 1.0\n").unwrap();
    let grid = dir.join("grid.txt");
    std::fs::write(&grid, b"").unwrap();
    let c = OpMonoControls {
        op_mono_data_path: dir.to_string_lossy().into_owned(),
        emesh_data_for_op_mono_path: grid.to_string_lossy().into_owned(),
        ..OpMonoControls::default()
    };
    let hu = load_op_mono_data(&c, "site")
        .map(|_| ())
        .unwrap_err()
        .to_string();
    // An empty master grid reaches the loader, which rejects it
    // (unless a grid is already loaded in this process).
    let mb = load_op_master(&c, "site").map(|_| ()).unwrap_err();
    std::fs::remove_file(dir.join("m01.index")).unwrap();
    std::fs::remove_file(&grid).unwrap();
    std::fs::remove_dir(&dir).unwrap();
    // An unreadable index reaches the OP4STARS loader, which rejects it
    // (unless data are already loaded in this process).
    assert!(hu.contains("load_op_mono_data"), "{hu}");
    assert!(!hu.contains(OP_MONO_NOT_PORTED), "{hu}");
    let mb = mb.to_string();
    assert!(mb.contains("call_load_op_master"), "{mb}");
}

#[test]
fn unknown_op_mono_method_skips_inactive_paths_and_errors_at_dispatch() {
    let mut model = StarModel::new(
        2,
        vec![1, 2],
        crate::StarJobControls::default(),
        crate::StarControls::default(),
    );
    model.ln_t.fill(6.0 * LN10);
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.op_mono = OpMonoControls {
            op_mono_method: String::from("seaton  "),
            ..controls(6.3, 5.8)
        };
    }).unwrap();
    assert!(!op_mono_may_be_active(&OpMonoControls {
        op_mono_method: String::from("seaton"),
        ..OpMonoControls::default()
    }));
    // `prepare_op_mono` matches `micro.f90:106-150`: neither `'hu'` nor
    // `'mombarg'` loads anything here.
    prepare_op_mono(&model).unwrap();
    // Below / above OP mono bounds (`beta == 0`): `get_kap_op_mono` returns
    // `Standard` without dispatching on `op_mono_method`.
    let species = [("h1", 1.0), ("he4", 4.0)];
    let cell_off = OpMonoCell {
        k: 1,
        log_rho: -8.0,
        log_t: 7.0,
        zbar: 1.0,
        xa: &[0.7, 0.3],
        species: &species,
        z_and_a: &[(1, 1), (2, 4)],
        factors: &[1.0, 1.0],
        use_other_kap: false,
    };
    assert_eq!(
        get_kap_op_mono(
            &model.controls.op_mono,
            &KapConfig::default(),
            &cell_off
        )
        .unwrap(),
        OpMonoKap::Standard
    );
    // Active blend (`beta > 0`): dispatch rejects `'seaton'`.
    let cell_on = OpMonoCell {
        log_t: 5.0,
        ..cell_off
    };
    let err = get_kap_op_mono(
        &model.controls.op_mono,
        &KapConfig::default(),
        &cell_on,
    )
    .unwrap_err()
    .to_string();
    assert!(
        err.contains("Invalid argument for op_mono_method."),
        "{err}"
    );
    assert!(err.contains("'seaton'"), "{err}");
    let grad_err =
        calc_g_rad_not_ported(&model.controls.op_mono, 2).to_string();
    assert!(
        grad_err.contains("Invalid argument for op_mono_method."),
        "{grad_err}"
    );
}

#[test]
fn cache_filename_bypasses_missing_data_path_and_surfaces_loader_errors() {
    let dir = std::env::temp_dir()
        .join(format!("spyres_op_mono_cache_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // Missing cache + blank data path errors loudly naming both controls.
    let missing_cache = dir.join("missing.cache");
    let c_missing = OpMonoControls {
        op_mono_data_path: String::new(),
        op_mono_data_cache_filename: missing_cache
            .to_string_lossy()
            .into_owned(),
        ..OpMonoControls::default()
    };
    let msg_missing = load_op_mono_data(&c_missing, "site")
        .map(|_| ())
        .unwrap_err()
        .to_string();
    assert!(msg_missing.contains("op_mono_data_path"), "{msg_missing}");
    assert!(
        msg_missing.contains("op_mono_data_cache_filename"),
        "{msg_missing}"
    );
    assert!(
        !msg_missing.contains("does not read the cache"),
        "{msg_missing}"
    );

    // Existing unreadable/corrupt cache bypasses blank `op_mono_data_path`
    // and fails loudly inside `load_op_mono_data_with_cache` (`#1207`).
    let bad_cache = dir.join("corrupt.cache");
    std::fs::write(&bad_cache, b"bad_cache_bytes").unwrap();
    let c_corrupt = OpMonoControls {
        op_mono_data_path: String::new(),
        op_mono_data_cache_filename: bad_cache.to_string_lossy().into_owned(),
        ..OpMonoControls::default()
    };
    let msg_corrupt = load_op_mono_data(&c_corrupt, "site")
        .map(|_| ())
        .unwrap_err()
        .to_string();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(msg_corrupt.contains("load_op_mono_data"), "{msg_corrupt}");
    assert!(
        !msg_corrupt.contains("op_mono_data_path is blank"),
        "{msg_corrupt}"
    );
}

/// A failed OP call leaves `kap_op` at the `-finit-real=snan` value: with
/// `ierr /= 0` the fraction is zeroed and `is_bad(kap_op)` gives a retry
/// (`star/private/kap_support.f90:447-461`, #906, #1491); with `ierr == 0` and a fraction
/// of 1 `get_kap` copies the unset local out unchanged (`:453-456`).
#[test]
fn unset_kap_op_retries_or_is_copied_with_exact_bits() {
    let unset = f64::from_bits(0x7FF4_0000_0000_0000);
    let beta = |v: f64| Ad2::constant(v);
    let fail = op_mono_tail(3, 6.0, -5.0, beta(0.5), 1, unset, unset, unset);
    assert!(matches!(fail, Err(StarError::MicrophysicsError(_))));
    let fail = op_mono_tail(3, 6.0, -5.0, beta(1.0), 7, unset, unset, unset);
    assert!(matches!(fail, Err(StarError::MicrophysicsError(_))));
    match op_mono_tail(3, 6.0, -5.0, beta(1.0), 0, unset, unset, unset) {
        Ok(OpMonoKap::OpMono {
            kap,
            dlnkap_dlnd,
            dlnkap_dlnt,
        }) => {
            for v in [kap, dlnkap_dlnd, dlnkap_dlnt] {
                assert_eq!(v.to_bits(), 0x7FF4_0000_0000_0000);
            }
        }
        other => panic!("expected the copied OP mono triple, got {other:?}"),
    }
}

/// The mombarg failure arm of `get_kap` retries for every blend fraction and
/// never reads a value other than `7FF4000000000000` for `kap_op`: with any
/// other unset value (1.0, say) `ierr /= 0` would zero `beta` and the
/// standard opacity would be returned instead (`star/private/kap_support.f90:446-466`,
/// #1491).
#[test]
fn mombarg_failure_arm_retries_for_every_blend_fraction() {
    for b in [0.25, 0.5, 1.0] {
        for ierr in [1, 7, -1] {
            let r = mombarg_ierr_retry(3, 6.0, -5.0, Ad2::constant(b), ierr);
            assert!(
                matches!(r, Err(StarError::MicrophysicsError(_))),
                "beta {b} ierr {ierr}: {r:?}"
            );
        }
    }
}

/// `get_kap`'s dispatch of a failed `call_compute_kappa_mombarg`: the
/// `#906` error of a failed `compute_kappa` stays an explicit error, and the
/// `ierr` of `compute_kappa_fast` (`1`) or of the electron conduction (`-1`)
/// is a retry (`star/private/kap_support.f90:446-466`, #906, #1491).
#[test]
fn mombarg_compute_failure_errors_and_other_ierr_retries() {
    let beta = Ad2::constant(0.5);
    let r = mombarg_failure(
        3,
        6.0,
        -5.0,
        beta,
        OpMonoError::Unset(String::from(
            "call_compute_kappa_mombarg (kap/public/kap_lib.f90:818-826) \
             at k = 3: compute_kappa returned ierr = 1 (#906)",
        )),
    );
    match r {
        Err(StarError::InvalidInput(msg)) => {
            assert!(msg.contains("#906"), "{msg}");
        }
        other => panic!("expected the #906 error, got {other:?}"),
    }
    for ierr in [1, -1] {
        let r = mombarg_failure(
            3,
            6.0,
            -5.0,
            beta,
            OpMonoError::Ierr(ierr, String::from("fast branch or conduction")),
        );
        assert!(
            matches!(r, Err(StarError::MicrophysicsError(_))),
            "ierr {ierr}: {r:?}"
        );
    }
}

#[test]
fn nan_beta_with_active_controls_returns_invalid_input_per_924() {
    let active_mombarg = OpMonoControls {
        op_mono_method: String::from("mombarg"),
        low_logt_op_mono_full_off: 5.0,
        low_logt_op_mono_full_on: 5.2,
        high_logt_op_mono_full_on: 6.0,
        high_logt_op_mono_full_off: 6.2,
        ..OpMonoControls::default()
    };
    let active_hu = OpMonoControls {
        op_mono_method: String::from("hu"),
        ..active_mombarg.clone()
    };
    let xa = [0.7, 0.3];
    let species = [("h1", 1.007825), ("he4", 4.002603)];
    let z_and_a = [(1, 1), (2, 4)];
    let factors = [1.0, 1.0];
    let cell = OpMonoCell {
        k: 2,
        log_rho: -5.0,
        log_t: f64::NAN,
        zbar: 1.0,
        xa: &xa,
        species: &species,
        z_and_a: &z_and_a,
        factors: &factors,
        use_other_kap: false,
    };

    for c in [&active_mombarg, &active_hu] {
        let err = get_kap_op_mono(c, &KapConfig::default(), &cell).unwrap_err();
        match err {
            StarError::InvalidInput(msg) => {
                assert!(msg.contains("#1858"), "{msg}");
            }
            other => panic!("expected InvalidInput citing #1858, got {other:?}"),
        }
        let check_err = check_get_kap_op_mono(c, 2, f64::NAN).unwrap_err();
        match check_err {
            StarError::InvalidInput(msg) => {
                assert!(msg.contains("#1858"), "{msg}");
            }
            other => {
                panic!("expected check_get_kap_op_mono InvalidInput, got {other:?}")
            }
        }
    }

    let check_hu_atm =
        check_get_kap_op_mono(&active_hu, 0, f64::NAN).unwrap_err();
    match check_hu_atm {
        StarError::InvalidInput(msg) => assert!(msg.contains("#1858"), "{msg}"),
        other => {
            panic!("expected 'hu' atmosphere InvalidInput, got {other:?}")
        }
    }
}

#[test]
fn nan_log_t_with_inactive_controls_stays_standard() {
    let inactive = OpMonoControls::default();
    let xa = [0.7, 0.3];
    let species = [("h1", 1.007825), ("he4", 4.002603)];
    let z_and_a = [(1, 1), (2, 4)];
    let factors = [1.0, 1.0];
    let cell = OpMonoCell {
        k: 2,
        log_rho: -5.0,
        log_t: f64::NAN,
        zbar: 1.0,
        xa: &xa,
        species: &species,
        z_and_a: &z_and_a,
        factors: &factors,
        use_other_kap: false,
    };

    assert_eq!(
        get_kap_op_mono(&inactive, &KapConfig::default(), &cell).unwrap(),
        OpMonoKap::Standard
    );
    check_get_kap_op_mono(&inactive, 2, f64::NAN).unwrap();
}

#[test]
fn test_other_kap_get_op_mono_hook_dispatches() {
    use crate::micro::other_hooks::{
        OtherKapGetOpMonoArgs, OtherKapGetOpMonoHandle, OtherKapGetOpMonoHook,
        OtherKapGetOpMonoOut,
    };

    struct FixedOpMono;
    impl OtherKapGetOpMonoHook for FixedOpMono {
        fn call(
            &self,
            _args: &OtherKapGetOpMonoArgs<'_>,
        ) -> OtherKapGetOpMonoOut {
            OtherKapGetOpMonoOut {
                kap: 3.5,
                dlnkap_dlnrho: 0.25,
                dlnkap_dlnt: -1.5,
                ierr: 0,
            }
        }
    }

    let hook = OtherKapGetOpMonoHandle::new(FixedOpMono);
    let out = hook.0.call(&OtherKapGetOpMonoArgs {
        zbar: 1.0,
        log10_rho: -5.0,
        log10_t: 5.5,
        use_op_mono_alt_get_kap: false,
        nel: 2,
        izzp: &[1, 2],
        fap: &[0.7, 0.3],
        fac: &[1.0, 1.0],
        screening: true,
    });
    assert_eq!(out.ierr, 0);
    assert_eq!(out.kap, 3.5);
    assert_eq!(out.dlnkap_dlnrho, 0.25);
    assert_eq!(out.dlnkap_dlnt, -1.5);
}

#[test]
#[ignore = "#1999: needs the on-demand op_mono_op4stars bundle (MESA_OP_MONO_DATA_PATH) and about 1.3 GB"]
fn test_other_kap_get_op_mono_hook_dispatches_with_op4stars() {
    use crate::micro::other_hooks::{
        OtherKapGetOpMonoArgs, OtherKapGetOpMonoHandle, OtherKapGetOpMonoHook,
        OtherKapGetOpMonoOut,
    };

    struct FixedOpMono;
    impl OtherKapGetOpMonoHook for FixedOpMono {
        fn call(
            &self,
            _args: &OtherKapGetOpMonoArgs<'_>,
        ) -> OtherKapGetOpMonoOut {
            OtherKapGetOpMonoOut {
                kap: 3.5,
                dlnkap_dlnrho: 0.25,
                dlnkap_dlnt: -1.5,
                ierr: 0,
            }
        }
    }

    let dir = std::env::var("MESA_OP_MONO_DATA_PATH").expect(
        "set MESA_OP_MONO_DATA_PATH to the OP4STARS_1.3/mono directory",
    );
    spyres_kap::op_mono::load_op_mono_data(std::path::Path::new(&dir))
        .expect("op_dload");

    // Valid OP-mono temperature bounds from MESA 26.4.1
    // `star/test_suite/1.4M_ms_op_mono/inlist_1.4M_ms_op_mono:58-59` and
    // `star/defaults/controls.defaults:7795-7796`
    // (`star/private/kap_support.f90:157-165` ordering).
    let c = OpMonoControls {
        op_mono_method: String::from("hu"),
        high_logt_op_mono_full_off: 6.3,
        high_logt_op_mono_full_on: 5.8,
        low_logt_op_mono_full_on: -99.0,
        low_logt_op_mono_full_off: -99.0,
        ..OpMonoControls::default()
    };
    let xa = [0.7, 0.3];
    let species = [("h1", 1.007825), ("he4", 4.002603)];
    let z_and_a = [(1, 1), (2, 4)];
    let factors = [1.0, 1.0];
    let cell = OpMonoCell {
        k: 2,
        log_rho: -5.0,
        log_t: 5.5,
        zbar: 1.0,
        xa: &xa,
        species: &species,
        z_and_a: &z_and_a,
        factors: &factors,
        use_other_kap: true,
    };

    let hook = OtherKapGetOpMonoHandle::new(FixedOpMono);
    let res = get_kap_op_mono_with_hook(
        &c,
        &KapConfig::default(),
        &cell,
        Some(&hook),
    )
    .expect("custom other_kap_get_op_mono succeeds");
    match res {
        OpMonoKap::OpMono {
            kap,
            dlnkap_dlnd,
            dlnkap_dlnt,
        } => {
            assert_eq!(kap, 3.5);
            assert_eq!(dlnkap_dlnd, 0.25);
            assert_eq!(dlnkap_dlnt, -1.5);
        }
        other => panic!("expected OpMonoKap::OpMono, got {other:?}"),
    }
    assert!(get_kap_op_mono(&c, &KapConfig::default(), &cell).is_err());
}
