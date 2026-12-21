// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `rotation/mix.rs`.

use crate::controls::{StarControls, StarJobControls};
use crate::init::zams::load_zams_model;
use crate::rotation::mix::update_rotation_mixing_info;
use spyres_const::MixingType;

fn rotating_zams_1m() -> crate::state::model::StarModel {
    let mut ctrl = StarControls {
        initial_mass: 1.0,
        zbase: 0.02,
        rotation_flag: true,
        ..StarControls::default()
    };
    ctrl.mix_wind.am_d_mix_factor = 1.0 / 30.0;
    ctrl.mix_wind.d_dsi_factor = 0.0;
    ctrl.mix_wind.d_sh_factor = 1.0;
    ctrl.mix_wind.d_ssi_factor = 1.0;
    ctrl.mix_wind.d_es_factor = 1.0;
    ctrl.mix_wind.d_gsf_factor = 1.0;
    ctrl.mix_wind.d_st_factor = 1.0;
    let mut model =
        load_zams_model(ctrl, StarJobControls::default()).expect("1M ZAMS");
    model.omega.fill(2.0e-5);
    crate::hydro::rotation::use_xh_to_update_i_rot_and_j_rot(&mut model);
    crate::hydro::rotation::set_rotation_info(&mut model, false);
    crate::hydro::vars::set_hydro_vars(&mut model, false, false)
        .expect("set_hydro_vars");
    model
}

#[test]
fn test_update_rotation_mixing_info_unset_d_mix_non_rotation_is_an_error() {
    // Upstream reads the stored `D_mix_non_rotation`
    // (`star/private/mix_info.f90:281-283`); SPYRES no longer rebuilds it
    // from `D_mix` when it is missing (#169).
    let mut m = rotating_zams_1m();
    m.aux.mixing.d_mix_non_rotation.clear();
    let err = update_rotation_mixing_info(&mut m)
        .expect_err("unset D_mix_non_rotation");
    assert!(err.to_string().contains("D_mix_non_rotation"), "{err}");
}

#[test]
fn test_update_rotation_mixing_info_clears_face0_and_handles_flags() {
    let mut m = rotating_zams_1m();
    let nz = m.nz;
    m.aux.rotmix.d_mix_rotation.resize(nz, 1234.0);
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.d_omega_flag = false;
        ctl_mut.am_nu_rot_flag = true;
        ctl_mut.mix_wind.smooth_am_nu_rot = 2;
        ctl_mut.mix_wind.nu_omega_mixing_rate = 1.0;
    }).unwrap();
    m.dt = 1.0e10;
    m.aux.mixing.d_mix_non_rotation = m.d_mix[..nz].to_vec();

    let d_rot =
        update_rotation_mixing_info(&mut m).expect("am_nu_rot_flag update");
    assert_eq!(d_rot[0], 0.0);
    assert_eq!(m.aux.rotmix.d_mix_rotation[0], 0.0);
    assert_eq!(m.aux.am_nu_rot[0], 0.0);

    // `doing_finish_load_model` zeroes `am_nu_rot` (`mix_info.f90:1810`).
    m.aux.doing_finish_load_model = true;
    update_rotation_mixing_info(&mut m).expect("finish load model zeros");
    assert!(m.aux.am_nu_rot[..nz].iter().all(|&v| v == 0.0));
}

#[test]
fn test_magnetic_diffusion_calc_eta_and_all_five_sige_regimes() {
    use crate::rotation::mix_info::{calc_eta, calc_sige, sige1, sige2, sige3};
    use spyres_const::{CLIGHT, PI};

    // With He composition `abar = 4`, `zbar = 2`, `rho = 4e6` gives
    // `(rho * 1e-6 / abar) = 1.0`, so `gamma = 0.2275 * 4 * 1e8 / t = 9.1e7 / t`.
    let (abar, zbar, rho, cp, kap_cond, opacity) =
        (4.0_f64, 2.0_f64, 4.0e6_f64, 1.0e8_f64, 1.0e-3_f64, 0.2_f64);
    let gamma_coef = 9.1e7_f64;

    // 1. xlg < -1.5 (pure `sige1`) and `calc_eta` inverse identity.
    let t_r1 = gamma_coef / spyres_math::exp10(-2.0);
    let g_r1 = gamma_coef / t_r1;
    let got_r1 = calc_sige(abar, zbar, rho, t_r1, cp, kap_cond, opacity);
    let exp_r1 = sige1(zbar, t_r1, g_r1);
    assert_eq!(got_r1.to_bits(), exp_r1.to_bits());
    let expected_eta = (CLIGHT * CLIGHT / (4.0 * PI)) / got_r1;
    assert_eq!(calc_eta(got_r1).to_bits(), expected_eta.to_bits());

    // 2. -1.5 <= xlg <= 0.0: Hermite blend midpoint at `xlg = -0.75` (`ffff = 0.5`)
    //    and right endpoint at `xlg = 0.0` (`ffff = 0.0` -> pure `sige2`).
    let t_b1 = gamma_coef / spyres_math::exp10(-0.75);
    let g_b1 = gamma_coef / t_b1;
    let got_b1 = calc_sige(abar, zbar, rho, t_b1, cp, kap_cond, opacity);
    let exp_b1 =
        0.5 * sige2(t_b1, rho, kap_cond) + 0.5 * sige1(zbar, t_b1, g_b1);
    assert!((got_b1 - exp_b1).abs() <= 1.0e-14 * exp_b1.abs());

    let t_k0 = gamma_coef; // gamma = 1 -> xlg = 0.0
    let got_k0 = calc_sige(abar, zbar, rho, t_k0, cp, kap_cond, opacity);
    assert_eq!(got_k0.to_bits(), sige2(t_k0, rho, kap_cond).to_bits());

    // 3. 0.0 < xlg < 0.5: pure `sige2`.
    let t_r2 = gamma_coef / spyres_math::exp10(0.25);
    assert_eq!(
        calc_sige(abar, zbar, rho, t_r2, cp, kap_cond, opacity).to_bits(),
        sige2(t_r2, rho, kap_cond).to_bits()
    );

    // 4. 0.5 <= xlg < 1.0: Hermite blend midpoint at `xlg = 0.75` (`ffff = 0.5`).
    let t_b2 = gamma_coef / spyres_math::exp10(0.75);
    let g_b2 = gamma_coef / t_b2;
    let got_b2 = calc_sige(abar, zbar, rho, t_b2, cp, kap_cond, opacity);
    let exp_b2 =
        0.5 * sige3(zbar, t_b2, g_b2) + 0.5 * sige2(t_b2, rho, kap_cond);
    assert!((got_b2 - exp_b2).abs() <= 1.0e-14 * exp_b2.abs());

    // 5. xlg >= 1.0: pure `sige3`.
    let t_r3 = gamma_coef / spyres_math::exp10(1.5);
    let g_r3 = gamma_coef / t_r3;
    assert_eq!(
        calc_sige(abar, zbar, rho, t_r3, cp, kap_cond, opacity).to_bits(),
        sige3(zbar, t_r3, g_r3).to_bits()
    );
}

#[test]
fn test_set_rotation_mixing_info_stop_for_bad_nums_on_bad_ve() {
    use crate::controls::StarError;
    use crate::rotation::mix_info::set_rotation_mixing_info;

    // Inject tiny mass at an interior face so `denom` in `ve0` falls below
    // `1e-50` (`rotation_mix_info.f90:669-675`): clamps to `1e99` by default,
    // aborts fatally with `StarError::InvalidInput` under `stop_for_bad_nums`.
    let mut base = rotating_zams_1m();
    base.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.mix_wind.d_es_factor = 1.0;
        ctl_mut.mix_wind.d_gsf_factor = 0.0;
        ctl_mut.mix_wind.d_st_factor = 0.0;
        ctl_mut.mix_wind.am_nu_factor = 0.0;
    }).unwrap();
    let k = base.nz / 2;
    base.gradt[k] = base.aux.mixing.grada_face[k] + 1.0e-10;
    base.m[k] = 1.0e-20;

    let mut m_clamp = base.clone();
    m_clamp.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.stop_for_bad_nums = false;
    }).unwrap();
    set_rotation_mixing_info(&mut m_clamp)
        .expect("default !stop_for_bad_nums clamps tiny denom to 1e99");

    let mut m_abort = base.clone();
    m_abort.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.stop_for_bad_nums = true;
    }).unwrap();
    let err_denom = set_rotation_mixing_info(&mut m_abort)
        .expect_err("stop_for_bad_nums must abort on tiny/bad ve0 denom");
    assert!(matches!(err_denom, StarError::InvalidInput(_)));
    assert!(err_denom.to_string().contains("stop_for_bad_nums"));

    // Non-finite `ve_mu` from NaN `smoothed_brunt_b` also aborts cleanly when
    // `stop_for_bad_nums = true` (`rotation_mix_info.f90:688-694`).
    let mut m_nan = rotating_zams_1m();
    m_nan.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.mix_wind.d_es_factor = 1.0;
        ctl_mut.mix_wind.d_st_factor = 0.0;
        ctl_mut.mix_wind.am_nu_factor = 0.0;
    }).unwrap();
    m_nan.aux.smoothed_brunt_b[k] = f64::NAN;
    m_nan.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.stop_for_bad_nums = true;
    }).unwrap();
    let err_vemu = set_rotation_mixing_info(&mut m_nan)
        .expect_err("stop_for_bad_nums must abort on NaN ve_mu");
    assert!(matches!(err_vemu, StarError::InvalidInput(_)));
    assert!(err_vemu.to_string().contains("ve_mu"));
}

#[test]
fn test_mix_rotational_coefficient_and_min_am_nu_non_rot_nan_order() {
    use crate::rotation::mix_info::{mix_rotational_coefficient, MixVariant};

    let mix_types = vec![MixingType::NoMixing; 4];
    let mut v_domega = vec![0.0, 10.0, 20.0, 0.0];
    mix_rotational_coefficient(
        &mut v_domega,
        &mix_types,
        f64::NAN,
        false,
        2.0,
        MixVariant::DOmega,
    )
    .expect("DOmega returns Ok(()) early when rate=NaN makes x non-finite");
    assert_eq!(
        v_domega,
        vec![0.0, 10.0, 20.0, 0.0],
        "DOmega uses minsd(inv_dt, mixing_rate)=NaN so early return leaves v unchanged (rotation_mix_info.o:0xf004)"
    );

    let mut v_amnu = vec![0.0, 10.0, 20.0, 0.0];
    mix_rotational_coefficient(
        &mut v_amnu,
        &mix_types,
        f64::NAN,
        false,
        2.0,
        MixVariant::AmNuRot,
    )
    .expect("AmNuRot uses minsd(mixing_rate, inv_dt) so src=inv_dt mixes (mix_info.o:0x81cf)");
    assert!(
        v_amnu.iter().all(|v| v.is_finite())
            && v_amnu[1] > 10.0
            && v_amnu[2] < 20.0,
        "expected finite mixing with rate=inv_dt, got {v_amnu:?}"
    );

    let mut m = rotating_zams_1m();
    let nz = m.nz;
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.d_omega_flag = false;
        ctl_mut.am_nu_rot_flag = false;
        ctl_mut.mix_wind.d_dsi_factor = 0.0;
        ctl_mut.mix_wind.d_sh_factor = 0.0;
        ctl_mut.mix_wind.d_ssi_factor = 0.0;
        ctl_mut.mix_wind.d_es_factor = 0.0;
        ctl_mut.mix_wind.d_gsf_factor = 0.0;
        ctl_mut.mix_wind.d_st_factor = 0.0;
        ctl_mut.mix_wind.d_visc_factor = 0.0;
        ctl_mut.mix_wind.am_nu_factor = 1.0;
        ctl_mut.mix_wind.am_nu_non_rotation_factor = 1.0;
        ctl_mut.mix_wind.set_min_am_nu_non_rot = true;
        ctl_mut.mix_wind.min_center_ye_for_min_am_nu_non_rot = 0.0;
        ctl_mut.mix_wind.set_uniform_am_nu_non_rot = false;
        ctl_mut.mix_wind.am_nu_omega_non_rot_factor = 1.0;
        ctl_mut.mix_wind.am_nu_j_non_rot_factor = 1.0;
    }).unwrap();
    m.aux.mixing.have_mixing_info = true;

    m.aux.mixing.d_mix_non_rotation = vec![f64::NAN; nz];
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.mix_wind.min_am_nu_non_rot = 42.0;
    }).unwrap();
    // The NaN `D_mix` also makes `check` set `ierr = -1`
    // (`star/private/mix_info.f90:1638, 1747-1749`), returned after the
    // `am_nu` loop.
    update_rotation_mixing_info(&mut m).expect_err("bad D_mix sets ierr");
    assert_eq!(m.aux.am_nu_non_rot[1].to_bits(), 42.0_f64.to_bits());

    m.aux.mixing.d_mix_non_rotation = vec![10.0; nz];
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.mix_wind.min_am_nu_non_rot =
            f64::from_bits(0x7FF8_0000_0000_0000);
    }).unwrap();
    // `am_nu_non_rot` is set before the `ierr` from the earlier `check`
    // calls is returned (`star/private/mix_info.f90:1690-1704`).
    let _ = update_rotation_mixing_info(&mut m);
    assert_eq!(
        m.aux.am_nu_non_rot[1].to_bits(),
        0x7FF8_0000_0000_0000,
        "mix_info.o:0x6681 has min_am_nu_non_rot as src"
    );
}

/// A bad `D_mix_non_rotation` makes `D_mix` bad; `check` then sets
/// `ierr = -1` and carries on without `stop_for_bad_nums`, and an
/// `other_am_mixing` call overwrites `ierr` (`star/private/mix_info.f90:
/// 1635-1638, 1736-1739, 1743-1767`).
#[test]
fn test_update_rotation_mixing_info_bad_d_mix_ierr_and_other_am_mixing() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    struct Count(Arc<AtomicUsize>);
    impl crate::state::aux_hooks::StarModelHook for Count {
        fn apply(
            &self,
            _model: &mut crate::state::model::StarModel,
        ) -> Result<(), crate::controls::StarError> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
    }
    let mut m = rotating_zams_1m();
    let nz = m.nz;
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.stop_for_bad_nums = false;
    }).unwrap();
    m.aux.mixing.d_mix_non_rotation = m.d_mix[..nz].to_vec();
    m.aux.mixing.d_mix_non_rotation[nz / 2] = f64::NAN;
    let err = update_rotation_mixing_info(&mut m).expect_err("bad D_mix");
    assert!(err.to_string().contains("bad D_mix"), "{err}");

    let calls = Arc::new(AtomicUsize::new(0));
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_other_am_mixing = true;
    }).unwrap();
    m.aux.other_am_mixing = None;
    // Upstream `null_other_am_mixing` (`init.f90:604`, `other_am_mixing.f90`)
    // sets `ierr = 0`, so `None` succeeds as a no-op and clears `ierr_bad`.
    update_rotation_mixing_info(&mut m)
        .expect("null_other_am_mixing succeeds and clears ierr_bad");

    m.aux.other_am_mixing = Some(
        crate::state::aux_hooks::StarModelHookHandle::new(Count(calls.clone())),
    );
    update_rotation_mixing_info(&mut m).expect("ierr overwritten by hook");
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

#[test]
fn set_st_bad_d_st_returns_non_retriable_invalid_input() {
    use crate::controls::StarError;
    use crate::rotation::mix_info::set_rotation_mixing_info;

    let mut m = rotating_zams_1m();
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.stop_for_bad_nums = false;
        ctl_mut.mix_wind.d_dsi_factor = 0.0;
        ctl_mut.mix_wind.d_sh_factor = 0.0;
        ctl_mut.mix_wind.d_ssi_factor = 0.0;
        ctl_mut.mix_wind.d_es_factor = 1.0;
        ctl_mut.mix_wind.d_gsf_factor = 0.0;
        ctl_mut.mix_wind.d_st_factor = 1.0;
    }).unwrap();
    let k = m.nz / 2;
    m.mixing_type[k] = MixingType::NoMixing;
    m.omega[k] = 0.0;
    m.aux.rotmix.grad_density[k] = 0.8;
    m.aux.rotmix.grad_temperature[k] = 0.0;

    let err = set_rotation_mixing_info(&mut m)
        .expect_err("non-finite D_ST in set_ST must fail fatally");
    assert!(matches!(err, StarError::InvalidInput(_)), "{err}");
    assert!(!err.is_retriable(), "{err}");
    let msg = err.to_string();
    assert!(msg.contains("set_ST"), "{msg}");
    assert!(msg.contains("1319-1335"), "{msg}");
}

#[test]
fn set_st_bad_xmags0_returns_non_retriable_invalid_input() {
    use crate::controls::StarError;
    use crate::rotation::mix_info::set_rotation_mixing_info;

    let mut m = rotating_zams_1m();
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.stop_for_bad_nums = false;
        ctl_mut.mix_wind.d_dsi_factor = 0.0;
        ctl_mut.mix_wind.d_sh_factor = 0.0;
        ctl_mut.mix_wind.d_ssi_factor = 0.0;
        ctl_mut.mix_wind.d_es_factor = 1.0;
        ctl_mut.mix_wind.d_gsf_factor = 0.0;
        ctl_mut.mix_wind.d_st_factor = 1.0;
    }).unwrap();
    let k = m.nz / 2;
    m.omega[k] = 1.0e200;
    m.aux.rotmix.grad_density[k] = 10.0;
    m.aux.rotmix.grad_temperature[k] = 0.0;

    let err = set_rotation_mixing_info(&mut m)
        .expect_err("non-finite xmags0 in set_ST must fail fatally");
    assert!(matches!(err, StarError::InvalidInput(_)), "{err}");
    assert!(!err.is_retriable(), "{err}");
    let msg = err.to_string();
    assert!(msg.contains("set_ST"), "{msg}");
    assert!(msg.contains("1206-1220"), "{msg}");
}

fn assert_non_retriable_invalid_input(
    err: &crate::controls::StarError,
    expected_substrings: &[&str],
) {
    assert!(
        matches!(err, crate::controls::StarError::InvalidInput(_)),
        "expected InvalidInput, got {err:?}"
    );
    assert!(!err.is_retriable(), "{err}");
    let msg = err.to_string();
    for needle in expected_substrings {
        assert!(msg.contains(needle), "missing {needle:?} in {msg}");
    }
}

fn clear_rotmix_factors(m: &mut crate::state::model::StarModel) {
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.stop_for_bad_nums = false;
        ctl_mut.mix_wind.am_nu_factor = 0.0;
        ctl_mut.mix_wind.d_dsi_factor = 0.0;
        ctl_mut.mix_wind.d_sh_factor = 0.0;
        ctl_mut.mix_wind.d_ssi_factor = 0.0;
        ctl_mut.mix_wind.d_es_factor = 0.0;
        ctl_mut.mix_wind.d_gsf_factor = 0.0;
        ctl_mut.mix_wind.d_st_factor = 0.0;
    }).unwrap();
}

#[test]
fn mix_am_nu_rot_zero_pivot_returns_non_retriable_invalid_input() {
    use crate::rotation::mix_info::{mix_rotational_coefficient, MixVariant};

    let mut v = [1.0, 1.0, 1.0];
    let mt = [MixingType::NoMixing; 3];
    let err = mix_rotational_coefficient(
        &mut v,
        &mt,
        -1.0,
        true,
        1.0,
        MixVariant::AmNuRot,
    )
    .expect_err("zero pivot in AmNuRot solve must fail fatally");
    assert_non_retriable_invalid_input(&err, &["mix_info.f90:1901-1906"]);
}

#[test]
fn mix_d_omega_bad_updated_value_returns_non_retriable_invalid_input() {
    use crate::rotation::mix_info::{mix_rotational_coefficient, MixVariant};

    let mut v = [1.0, 1.79e308, 1.0e308];
    let mt = [MixingType::NoMixing; 3];
    let err = mix_rotational_coefficient(
        &mut v,
        &mt,
        -0.25,
        true,
        1.0,
        MixVariant::DOmega,
    )
    .expect_err("non-finite updated D_omega must fail fatally");
    assert_non_retriable_invalid_input(
        &err,
        &[
            "mixed rotational coefficient",
            "rotation_mix_info.f90:418-424",
        ],
    );
}

#[test]
fn set_d_omega_bad_source_returns_non_retriable_invalid_input() {
    use crate::rotation::mix_info::set_rotation_mixing_info;

    let mut m = rotating_zams_1m();
    clear_rotmix_factors(&mut m);
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.d_omega_flag = true;
        ctl_mut.mix_wind.d_dsi_factor = f64::NAN;
    }).unwrap();
    let err = set_rotation_mixing_info(&mut m)
        .expect_err("non-finite D_omega_source must fail fatally");
    assert_non_retriable_invalid_input(
        &err,
        &["D_omega_source", "rotation_mix_info.f90:274-289"],
    );
}

#[test]
fn set_am_nu_rot_bad_source_returns_non_retriable_invalid_input() {
    let mut m = rotating_zams_1m();
    clear_rotmix_factors(&mut m);
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.d_omega_flag = false;
        ctl_mut.am_nu_rot_flag = true;
        ctl_mut.mix_wind.am_nu_factor = f64::NAN;
    }).unwrap();
    m.aux.mixing.d_mix_non_rotation = m.d_mix[..m.nz].to_vec();
    let err = update_rotation_mixing_info(&mut m)
        .expect_err("non-finite am_nu_rot_source must fail fatally");
    assert_non_retriable_invalid_input(
        &err,
        &["set_am_nu_rot", "mix_info.f90:1830-1839"],
    );
}

#[test]
fn set_d_ssi_overflow_returns_non_retriable_invalid_input() {
    use crate::rotation::mix_info::set_rotation_mixing_info;

    let mut m = rotating_zams_1m();
    clear_rotmix_factors(&mut m);
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.mix_wind.d_ssi_factor = 1.0;
    }).unwrap();
    let k = m.nz / 2;
    for j in (k - 2)..=(k + 2) {
        m.gradt[j] = m.aux.mixing.grada_face[j] + 0.1;
        m.aux.smoothed_brunt_b[j] = 0.0;
        m.peos[j] = 1.0e130;
        m.csound[j] = 1.0e100;
        m.opacity[j] = 1.0e-180;
        m.omega[j] = (j as f64 + 1.0) * 1.0e35;
    }
    let err = set_rotation_mixing_info(&mut m)
        .expect_err("D_SSI > 1e100 must fail fatally");
    assert_non_retriable_invalid_input(
        &err,
        &["set_D_SSI", "rotation_mix_info.f90:894-901"],
    );
}

#[test]
fn set_d_gsf_bad_velocity_returns_non_retriable_invalid_input() {
    use crate::rotation::mix_info::set_rotation_mixing_info;

    let mut m = rotating_zams_1m();
    clear_rotmix_factors(&mut m);
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.mix_wind.d_gsf_factor = 1.0;
    }).unwrap();
    let k = m.nz / 2;
    m.gradt[k] = m.aux.mixing.grada_face[k];
    m.gradt[k + 1] = m.aux.mixing.grada_face[k + 1];
    m.peos[k - 1] = 1.0e300;
    m.peos[k] = 1.0e300;
    m.rho[k - 1] = 1.0e-200;
    m.rho[k] = 1.0e-200;
    let err = set_rotation_mixing_info(&mut m)
        .expect_err("non-finite v in set_D_GSF must fail fatally");
    assert_non_retriable_invalid_input(
        &err,
        &["set_D_GSF", "rotation_mix_info.f90:985-994"],
    );
}
