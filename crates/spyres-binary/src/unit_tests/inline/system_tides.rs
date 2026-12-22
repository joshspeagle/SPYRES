// SPDX-License-Identifier: GPL-3.0-or-later
//! Inline unit tests for `system/tides.rs`.

use super::*;
use crate::physics::jdot_tides::{
    eval_k_div_t_convective, eval_k_div_t_radiative, eval_tsync,
};
use crate::system::jdot::star_photosphere_radius_cm;
use spyres_const::{MSUN, SECDAY};
use spyres_star::{
    eval_photosphere_info, load_zams_model, StarControls, StarJobControls,
};

pub(crate) fn rotating_zams_star(mass_msun: f64, omega: f64) -> StarModel {
    let mut star = load_zams_model(
        StarControls {
            initial_mass: mass_msun,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("ZAMS model");
    star.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.rotation_flag = true;
    }).unwrap();
    apply_uniform_rotation(&mut star, omega);
    star.dt = 10.0 * SECDAY;
    star.aux.extra_jdot = vec![0.0; star.nz];
    spyres_star::io::report::set_phot_info(&mut star);
    star
}

#[test]
fn test_sync_spin_orbit_torque_first_model_records_tsync_with_zero_torque() {
    let period = 1.2 * SECDAY;
    let omega_orb = 2.0 * PI / period;
    let mut star = rotating_zams_star(5.0, 1.25 * omega_orb);
    let r_phot = star_photosphere_radius_cm(&star).expect("r_phot");
    let m_comp = 4.0 * MSUN;
    let osep = 12.0 * RSUN;
    let scratch = Arc::new([AtomicU64::new(0), AtomicU64::new(0)]);
    let hook = BinarySpinOrbitTorqueHook {
        do_tidal_sync: true,
        doing_first_model_of_run: true,
        is_star_1: true,
        is_donor: true,
        model_twins_flag: false,
        separation: osep,
        period,
        eccentricity: 0.0,
        rlr: 0.4 * osep,
        m_star: star.mstar,
        m_companion: m_comp,
        r_phot,
        omega_avg_surf: spyres_star::io::report::eval_surf_avg_rotation_info(
            &star,
        )
        .omega,
        f_tid: 1.0,
        sync_type: String::from("Hut_rad"),
        sync_mode: String::from("Uniform"),
        tidal_reduction: 2.0,
        t_sync_cells: scratch.clone(),
        use_other_tsync: false,
        use_other_sync_spin_to_orbit: false,
        other: crate::system::tides::BinaryTidesOtherHandle::default(),
    };

    hook.apply(&mut star).expect("first-model hook succeeds");
    let ts_recorded = f64::from_bits(scratch[0].load(Ordering::Relaxed));
    let k_div_t = eval_k_div_t_radiative(star.mstar, m_comp, r_phot, osep);
    let r_gyr_sq = eval_star_r_gyr_sq_with_mr(&star, star.mstar, r_phot);
    let ts_expected =
        eval_tsync(k_div_t, m_comp / star.mstar, r_gyr_sq, r_phot, osep, 1.0);
    assert!(
        (ts_recorded - ts_expected).abs() / ts_expected < 1.0e-14,
        "expected t_sync={ts_expected:.16e}, got {ts_recorded:.16e}"
    );
    assert!(star.aux.extra_jdot.iter().all(|&ej| ej == 0.0));
}

#[test]
fn test_sync_spin_orbit_torque_uses_model_dt_and_start_baselines() {
    let period = 1.0 * SECDAY;
    let omega_orb = 2.0 * PI / period;
    let mut star = rotating_zams_star(1.0, 0.8 * omega_orb);
    // Populate opacity and optical depth so eval_surf_avg_rotation_info
    // integrates past surf_avg_tau_min instead of dividing 0/0.
    spyres_star::micro::micro::do_kap(&mut star).expect("do_kap");
    spyres_star::io::report::set_phot_info(&mut star);
    let m_start = star.mstar;
    let r_start = star_photosphere_radius_cm(&star).expect("r_start");
    let om_surf_start =
        spyres_star::io::report::eval_surf_avg_rotation_info(&star).omega;
    assert!(
        om_surf_start.is_finite()
            && (om_surf_start - 0.8 * omega_orb).abs() <= 1.0e-6 * omega_orb,
        "expected om_surf_start~={:.16e}, got {om_surf_start:.16e}",
        0.8 * omega_orb
    );
    let m_comp = 0.8 * MSUN;
    let osep = 5.1 * RSUN;
    let ecc = 0.2;
    let scratch = Arc::new([AtomicU64::new(0), AtomicU64::new(0)]);
    let hook = BinarySpinOrbitTorqueHook {
        do_tidal_sync: true,
        doing_first_model_of_run: false,
        is_star_1: false,
        is_donor: true,
        model_twins_flag: false,
        separation: osep,
        period,
        eccentricity: ecc,
        rlr: 0.4 * osep,
        m_star: m_start,
        m_companion: m_comp,
        r_phot: r_start,
        omega_avg_surf: om_surf_start,
        f_tid: 1.5,
        sync_type: String::from("Hut_conv"),
        sync_mode: String::from("Uniform"),
        tidal_reduction: 2.0,
        t_sync_cells: scratch.clone(),
        use_other_tsync: false,
        use_other_sync_spin_to_orbit: false,
        other: crate::system::tides::BinaryTidesOtherHandle::default(),
    };

    // Mutate star.mstar and star.omega to simulate mid-step adjust_mass / Henyey
    // changes; upstream binary_tides reads start-of-step b% m, b% r, and
    // prior report omega_avg_surf rather than mutating star-side baselines.
    star.mstar *= 0.92;
    for om in &mut star.omega {
        *om *= 1.3;
    }
    let dt_next = 2.0e6;
    star.dt = dt_next;

    hook.apply(&mut star).expect("convective hook succeeds");
    let ts_recorded = f64::from_bits(scratch[1].load(Ordering::Relaxed));
    let (m_env, r_env) =
        eval_convective_envelope_mass_and_size_with_rphot(&star, r_start);
    let l_phot = eval_photosphere_info(&star).l_lsun;
    let k_div_t = eval_k_div_t_convective(
        m_start / MSUN,
        m_env,
        r_start / RSUN,
        r_env,
        l_phot,
        period,
        om_surf_start,
        2.0,
    );
    let r_gyr_sq = eval_star_r_gyr_sq_with_mr(&star, m_start, r_start);
    let ts_expected =
        eval_tsync(k_div_t, m_comp / m_start, r_gyr_sq, r_start, osep, 1.5);
    assert!(
        (ts_recorded - ts_expected).abs() / ts_expected < 1.0e-14,
        "expected t_sync={ts_expected:.16e}, got {ts_recorded:.16e}"
    );

    let a1 = hut_f2(ecc);
    let a2 = pow(1.0 - ecc * ecc, 1.5) * hut_f5(ecc);
    let factor = 1.0 - exp(-a2 * dt_next / ts_expected);
    for k in [0, star.nz / 2, star.nz - 1] {
        let j_sync = omega_orb * star.aux.i_rot[k];
        let dj = factor * (star.j_rot[k] - a1 / a2 * j_sync);
        let expected_ej = -dj / dt_next;
        let actual_ej = star.aux.extra_jdot[k];
        assert!(
            (actual_ej - expected_ej).abs()
                <= 1.0e-14 * expected_ej.abs().max(1.0),
            "zone {k}: actual={actual_ej:.16e}, expected={expected_ej:.16e}"
        );
    }
}

#[test]
fn test_eval_tdyn_div_tkh_delta_j_uses_pow2_grouping() {
    let mut star = spyres_star::load_zams_model(
        spyres_star::StarControls::default(),
        spyres_star::StarJobControls::default(),
    )
    .expect("load ZAMS");
    let nz = star.nz;
    for k in 0..nz {
        star.j_rot[k] = 1.0e16 * (1.0 + 0.01 * (k as f64));
    }
    let j_sync = vec![0.0_f64; nz];
    let t_sync = 1.0e10_f64;
    let dt_next = 1.0e8_f64;

    let actual = eval_tdyn_div_tkh_delta_j(&star, &j_sync, t_sync, dt_next)
        .expect("eval_tdyn_div_tkh_delta_j");

    let mut tdyn_div_tkh = vec![0.0_f64; nz];
    let mut delta_total_j = 0.0_f64;
    for k in 0..nz {
        let rho_f = interp_val_to_face(&star.rho, &star.dq, k).expect("rho_f");
        let cv_f = interp_val_to_face(&star.cv, &star.dq, k).expect("cv_f");
        let t_f = interp_val_to_face(&star.t, &star.dq, k).expect("t_f");
        let cs_f = interp_val_to_face(&star.csound, &star.dq, k).expect("cs_f");
        let tkh =
            4.0 * PI * star.r[k] * star.r[k] * rho_f * cv_f * t_f / star.lum[k];
        tdyn_div_tkh[k] = (1.0 / cs_f) / tkh;
        let dm_k = star.dm_bar.get(k).copied().unwrap_or(star.dm[k]);
        delta_total_j += (star.j_rot[k] - j_sync[k]).abs() * dm_k;
    }
    delta_total_j *= 1.0 - exp(-dt_next / t_sync);
    let mut layers_in_sync = vec![false; nz];
    let mut expected = vec![0.0_f64; nz];
    let mut num_sync_layers = 0_usize;
    loop {
        let (mut sum_j_sync, mut sum_j_non_sync) = (0.0_f64, 0.0_f64);
        for k in 0..nz {
            let dj = star.j_rot[k] - j_sync[k];
            expected[k] = dj;
            let dm_k = star.dm_bar.get(k).copied().unwrap_or(star.dm[k]);
            if layers_in_sync[k] {
                sum_j_sync += dm_k * dj.abs();
            } else {
                sum_j_non_sync += dm_k * dj.abs() * pow2(tdyn_div_tkh[k]);
            }
        }
        let ff = (delta_total_j - sum_j_sync) / sum_j_non_sync;
        for k in 0..nz {
            if layers_in_sync[k] {
                continue;
            }
            let dj_full = star.j_rot[k] - j_sync[k];
            let scaled = dj_full * pow2(tdyn_div_tkh[k]) * ff;
            let next_dj = if dj_full >= 0.0 {
                f_min_mesa(dj_full, scaled)
            } else {
                f_max_mesa(dj_full, scaled)
            };
            expected[k] = next_dj;
            if next_dj == dj_full {
                layers_in_sync[k] = true;
            }
        }
        let new_sync_count = layers_in_sync.iter().filter(|&&b| b).count();
        if new_sync_count == num_sync_layers {
            break;
        }
        num_sync_layers = new_sync_count;
    }

    assert_eq!(actual.len(), expected.len());
    let witness_x = 1.234e-5_f64;
    assert_ne!(
        (1.3e29_f64 * pow2(witness_x)).to_bits(),
        (1.3e29_f64 * witness_x * witness_x).to_bits()
    );
    for (k, (&a, &e)) in actual.iter().zip(&expected).enumerate() {
        assert_eq!(
            a.to_bits(),
            e.to_bits(),
            "zone {k}: bit mismatch {a:.16e} vs {e:.16e}"
        );
    }
}

#[test]
fn test_sync_spin_to_orbit_nan_propagation_and_interp_bounds() {
    let err_oob = interp_val_to_face(&[1.0, 2.0], &[0.5, 0.5], 2)
        .expect_err("k >= vals.len() must return Err instead of panicking");
    assert!(matches!(err_oob, StarError::InvalidInput(_)));

    let err_dq = interp_val_to_face(&[1.0, 2.0, 3.0], &[0.5, 0.5], 1)
        .expect_err("dq.len() < vals.len() must return Err");
    assert!(matches!(err_dq, StarError::InvalidInput(_)));

    let star_nan_rho = {
        let mut s = rotating_zams_star(1.5, 1.0e-5);
        s.rho[2] = f64::NAN;
        s
    };
    let j_sync_nan = vec![0.0; star_nan_rho.nz];
    let dj_nan_rho = eval_tdyn_div_tkh_delta_j(
        &star_nan_rho,
        &j_sync_nan,
        1.0e8,
        10.0 * SECDAY,
    )
    .expect("interp_4_to_1 propagates NaN density via IEEE-754 (#1211)");
    assert!(dj_nan_rho[2].is_nan());

    let star_nan_lum = {
        let mut s = rotating_zams_star(1.5, 1.0e-5);
        s.lum[2] = f64::NAN;
        s
    };
    let dj_nan = eval_tdyn_div_tkh_delta_j(
        &star_nan_lum,
        &j_sync_nan,
        1.0e8,
        10.0 * SECDAY,
    )
    .expect("NaN lum flows through tkh and f_{min,max}_mesa");
    assert!(dj_nan[2].is_nan());

    let star = rotating_zams_star(1.5, 1.0e-5);
    let params_nan_m = SyncSpinOrbitParams {
        m_star: f64::NAN,
        m_companion: 1.4 * MSUN,
        is_donor: true,
        r_phot_cm: star_photosphere_radius_cm(&star).expect("r_phot"),
        l_phot_lsun: 1.0,
        omega_avg_surf: 1.0e-5,
        separation: 2.0e12,
        period: 1.0e6,
        eccentricity: 0.0,
        rl_cm: 8.0e11,
        dt_next: 10.0 * SECDAY,
        f_tid: 1.0,
        sync_type: "Hut_conv",
        sync_mode: "Uniform",
        tidal_reduction: 2.0,
        other_tsync: None,
    };
    let (_, dj_m_nan) = eval_sync_spin_to_orbit_delta_j(&star, &params_nan_m)
        .expect("NaN mass evaluation")
        .expect("NaN qratio skips <= 0 early return");
    assert!(dj_m_nan[0].is_nan());

    let k_zero_lum = eval_star_k_div_t_with_state(
        &star,
        1.5 * MSUN,
        star_photosphere_radius_cm(&star).expect("r_phot"),
        0.0,
        1.0e-5,
        "Hut_conv",
        2.0,
        1.4 / 1.5,
        2.0e12,
        1.0e6,
    )
    .expect("zero luminosity runs IEEE division without 1e-30 clamp");
    assert_eq!(k_zero_lum.to_bits(), 0.0_f64.to_bits());
}

#[test]
fn test_sync_spin_orbit_torque_use_other_flags_match_null_and_custom_hooks() {
    use std::sync::atomic::AtomicUsize;

    struct CustomTides {
        calls: AtomicUsize,
    }
    impl crate::system::tides::BinaryTidesOtherHooks for CustomTides {
        fn other_tsync(
            &self,
            _star: &StarModel,
            _sync_type: &str,
            _ftid: f64,
            _qratio: f64,
            _m: f64,
            _r_phot: f64,
            _osep: f64,
        ) -> Result<f64, StarError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(1.0e12)
        }
        fn other_sync_spin_to_orbit(
            &self,
            _star: &mut StarModel,
            _nz: usize,
            _osep: f64,
            _qratio: f64,
            _rl: f64,
            _dt_next: f64,
            _ftid: f64,
            _sync_type: &str,
            _sync_mode: &str,
        ) -> Result<(), StarError> {
            self.calls.fetch_add(10, Ordering::SeqCst);
            Ok(())
        }
    }

    let period = 1.0 * SECDAY;
    let omega_orb = 2.0 * PI / period;
    let mut star = rotating_zams_star(1.0, 0.8 * omega_orb);
    spyres_star::micro::micro::do_kap(&mut star).expect("do_kap");
    spyres_star::io::report::set_phot_info(&mut star);
    let r_start = star_photosphere_radius_cm(&star).expect("r_phot");
    let om_surf =
        spyres_star::io::report::eval_surf_avg_rotation_info(&star).omega;
    let scratch = Arc::new([AtomicU64::new(0), AtomicU64::new(0)]);
    let base = BinarySpinOrbitTorqueHook {
        do_tidal_sync: true,
        doing_first_model_of_run: false,
        is_star_1: true,
        is_donor: true,
        model_twins_flag: false,
        separation: 5.0 * RSUN,
        period,
        eccentricity: 0.0,
        rlr: 2.0 * RSUN,
        m_star: star.mstar,
        m_companion: 0.8 * MSUN,
        r_phot: r_start,
        omega_avg_surf: om_surf,
        f_tid: 1.0,
        sync_type: String::from("Hut_conv"),
        sync_mode: String::from("Uniform"),
        tidal_reduction: 2.0,
        t_sync_cells: scratch.clone(),
        use_other_tsync: false,
        use_other_sync_spin_to_orbit: false,
        other: crate::system::tides::BinaryTidesOtherHandle::default(),
    };

    // Without a custom hook, `use_other_sync_spin_to_orbit` runs upstream's
    // `null_other_sync_spin_to_orbit`, adding zero torque (`extra_jdot` unchanged).
    let before_jdot = star.aux.extra_jdot.clone();
    let null_sync_hook = BinarySpinOrbitTorqueHook {
        use_other_sync_spin_to_orbit: true,
        ..base.clone()
    };
    null_sync_hook
        .apply(&mut star)
        .expect("null_other_sync_spin_to_orbit must succeed");
    assert_eq!(star.aux.extra_jdot, before_jdot);

    // Without a custom hook, `use_other_tsync` runs upstream's `null_other_tsync`
    // (`t_sync = 1e99`).
    let null_tsync_hook = BinarySpinOrbitTorqueHook {
        use_other_tsync: true,
        ..base.clone()
    };
    null_tsync_hook
        .apply(&mut star)
        .expect("null_other_tsync must succeed");
    assert_eq!(scratch[0].load(Ordering::Relaxed), 1.0e99_f64.to_bits());

    let custom = Arc::new(CustomTides {
        calls: AtomicUsize::new(0),
    });
    let handle =
        crate::system::tides::BinaryTidesOtherHandle(Some(custom.clone()));

    let with_tsync = BinarySpinOrbitTorqueHook {
        use_other_tsync: true,
        other: handle.clone(),
        ..base.clone()
    };
    with_tsync.apply(&mut star).expect("custom other_tsync");
    assert_eq!(scratch[0].load(Ordering::Relaxed), 1.0e12_f64.to_bits());

    let with_sync = BinarySpinOrbitTorqueHook {
        use_other_sync_spin_to_orbit: true,
        other: handle,
        ..base
    };
    with_sync
        .apply(&mut star)
        .expect("custom other_sync_spin_to_orbit");
    assert_eq!(custom.calls.load(Ordering::SeqCst), 11);
}

#[test]
fn test_binary_extras_other_tides_handle_installs_and_runs() {
    use std::sync::atomic::AtomicUsize;
    use crate::step::extras::{BinaryExtras, DefaultBinaryExtras};
    use crate::system::tides::{
        BinaryTidesOtherHandle, BinaryTidesOtherHooks,
    };

    struct CustomTides {
        tsync_calls: Arc<AtomicUsize>,
        sync_calls: Arc<AtomicUsize>,
    }
    impl BinaryTidesOtherHooks for CustomTides {
        fn other_tsync(
            &self,
            _star: &StarModel,
            _sync_type: &str,
            _ftid: f64,
            _qratio: f64,
            _m: f64,
            _r_phot: f64,
            _osep: f64,
        ) -> Result<f64, StarError> {
            self.tsync_calls.fetch_add(1, Ordering::SeqCst);
            Ok(2.5e11)
        }
        fn other_sync_spin_to_orbit(
            &self,
            star: &mut StarModel,
            nz: usize,
            _osep: f64,
            _qratio: f64,
            _rl: f64,
            _dt_next: f64,
            _ftid: f64,
            _sync_type: &str,
            _sync_mode: &str,
        ) -> Result<(), StarError> {
            self.sync_calls.fetch_add(1, Ordering::SeqCst);
            for k in 0..nz {
                star.aux.extra_jdot[k] += 7.0e14;
            }
            Ok(())
        }
    }
    struct ExtrasWithTides {
        handle: BinaryTidesOtherHandle,
    }
    impl BinaryExtras for ExtrasWithTides {
        fn other_tides_handle(&self) -> Option<BinaryTidesOtherHandle> {
            Some(self.handle.clone())
        }
    }

    assert!(DefaultBinaryExtras.other_tides_handle().is_none());
    let tsync_calls = Arc::new(AtomicUsize::new(0));
    let sync_calls = Arc::new(AtomicUsize::new(0));
    let extras = ExtrasWithTides {
        handle: BinaryTidesOtherHandle(Some(Arc::new(CustomTides {
            tsync_calls: tsync_calls.clone(),
            sync_calls: sync_calls.clone(),
        }))),
    };
    let installed = extras
        .other_tides_handle()
        .expect("BinaryExtras returns custom tides handle");

    let period = 1.0 * SECDAY;
    let omega_orb = 2.0 * PI / period;
    let mut star = rotating_zams_star(1.0, 0.8 * omega_orb);
    star.dt = 1.0e10;
    spyres_star::micro::micro::do_kap(&mut star).expect("do_kap");
    spyres_star::io::report::set_phot_info(&mut star);
    let r_start = star_photosphere_radius_cm(&star).expect("r_phot");
    let om_surf =
        spyres_star::io::report::eval_surf_avg_rotation_info(&star).omega;
    let scratch = Arc::new([AtomicU64::new(0), AtomicU64::new(0)]);
    let base = BinarySpinOrbitTorqueHook {
        do_tidal_sync: true,
        doing_first_model_of_run: false,
        is_star_1: true,
        is_donor: true,
        model_twins_flag: false,
        separation: 5.0 * RSUN,
        period,
        eccentricity: 0.0,
        rlr: 2.0 * RSUN,
        m_star: star.mstar,
        m_companion: 0.8 * MSUN,
        r_phot: r_start,
        omega_avg_surf: om_surf,
        f_tid: 1.0,
        sync_type: String::from("Hut_conv"),
        sync_mode: String::from("Uniform"),
        tidal_reduction: 1.0,
        t_sync_cells: scratch.clone(),
        use_other_tsync: false,
        use_other_sync_spin_to_orbit: false,
        other: installed,
    };
    let mut default_star = star.clone();
    let default_scratch = Arc::new([AtomicU64::new(0), AtomicU64::new(0)]);
    BinarySpinOrbitTorqueHook {
        t_sync_cells: default_scratch.clone(),
        ..base.clone()
    }
    .apply(&mut default_star)
    .expect("flags false keep defaults");
    assert_eq!(tsync_calls.load(Ordering::SeqCst), 0);
    assert_eq!(sync_calls.load(Ordering::SeqCst), 0);

    BinarySpinOrbitTorqueHook {
        use_other_tsync: true,
        ..base.clone()
    }
    .apply(&mut star)
    .expect("other_tsync runs");
    assert_eq!(tsync_calls.load(Ordering::SeqCst), 1);
    assert_eq!(scratch[0].load(Ordering::Relaxed), 2.5e11_f64.to_bits());
    assert_ne!(
        scratch[0].load(Ordering::Relaxed),
        default_scratch[0].load(Ordering::Relaxed)
    );

    let before_jdot = star.aux.extra_jdot.clone();
    BinarySpinOrbitTorqueHook {
        use_other_sync_spin_to_orbit: true,
        ..base
    }
    .apply(&mut star)
    .expect("other_sync_spin_to_orbit runs");
    assert_eq!(sync_calls.load(Ordering::SeqCst), 1);
    assert_ne!(star.aux.extra_jdot, before_jdot);
}
