// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `system/jdot.rs`.

use spyres_const::RSUN;
use spyres_star::{StarError, StarModel};

use crate::system::edot::eval_coupled_edot_breakdown;
use crate::system::jdot::*;
use crate::system::tides::{
    eval_convective_envelope_mass_and_size_with_rphot,
    eval_star_r_gyr_sq_with_mr, BinarySpinOrbitTorqueHook,
};
use spyres_const::{MSUN, PI, SECDAY};
use spyres_math::{pow, pow2};
use spyres_star::{
    eval_photosphere_info, load_zams_model, BinaryOtherTorqueHook,
    StarControls, StarJobControls,
};
use std::sync::atomic::AtomicU64;
use std::sync::Arc;

/// `default_jdot_ls` reads `total_angular_momentum_old`
/// (`binary/private/binary_jdot.f90:152-163`), the value `new_generation`
/// stores (`star/private/evolve_support.f90:93`), not the spin of the
/// remeshed model; before it is stored the read is an error.
#[test]
fn test_total_angular_momentum_old_reads_stored_value_not_current_spin() {
    let mut star = spyres_star::load_zams_model(
        spyres_star::StarControls {
            initial_mass: 1.0,
            initial_z: 0.02,
            zbase: 0.02,
            rotation_flag: true,
            ..spyres_star::StarControls::default()
        },
        spyres_star::StarJobControls::default(),
    )
    .expect("1M ZAMS");
    star.aux.step_hist.total_angular_momentum_old = None;
    assert!(total_angular_momentum_old(&star).is_err());
    star.omega.fill(1.0e-5);
    spyres_star::hydro::rotation::use_xh_to_update_i_rot_and_j_rot(&mut star);
    let stored = 0.5 * eval_star_spin_j(&star);
    star.aux.step_hist.total_angular_momentum_old = Some(stored);
    assert_eq!(
        total_angular_momentum_old(&star).expect("stored").to_bits(),
        stored.to_bits()
    );
}

/// `qratio = b% m(b% a_i)/b% m(b% d_i)` and `1d0/qratio` for the accretor
/// (`binary/private/binary_tides.f90:66-72, 406-414`,
/// `binary/private/binary_edot.f90:160-168`), to the bit, on masses where
/// `1/(m_a/m_d)` and `m_d/m_a` round differently.
#[test]
fn test_upstream_tidal_qratio_inverts_donor_ratio_for_accretor() {
    let mut found = false;
    for i in 1..400 {
        let m_d = MSUN * (20.0 + 0.137 * f64::from(i));
        let m_a = MSUN * (17.0 + 0.071 * f64::from(i));
        let q = m_a / m_d;
        assert_eq!(
            crate::physics::jdot_tides::upstream_tidal_qratio(m_d, m_a, true)
                .to_bits(),
            q.to_bits()
        );
        let q_acc =
            crate::physics::jdot_tides::upstream_tidal_qratio(m_d, m_a, false);
        assert_eq!(q_acc.to_bits(), (1.0 / q).to_bits());
        found |= q_acc.to_bits() != (m_d / m_a).to_bits();
    }
    assert!(found, "no mass pair where the two forms differ");
    // `edot_tidal_Hut` with that `qratio`: eq. (10) of Hut (1981) times
    // `k/T` and the omega terms (`binary_edot.f90:170-180`).
    let (kt, q, r, a, e, om, p, ft) =
        (1.3e-7, 0.81, 2.0e11, 3.0e12, 0.2, 1.0e-6, 4.0e5, 1.0);
    let one_m_e2 = 1.0 - pow2(e);
    let want = (-27.0
        * q
        * (1.0 + q)
        * spyres_math::pow8(r / a)
        * e
        * pow(one_m_e2, -6.5)
        * ft)
        * kt
        * (crate::physics::jdot_tides::hut_f3(e)
            - 11.0 / 18.0 * om / (2.0 * PI / p)
                * crate::physics::jdot_tides::hut_f4(e)
                * pow(one_m_e2, 1.5));
    let got = crate::physics::jdot_tides::eval_edot_tidal_hut_q(
        kt, q, r, a, e, om, p, ft,
    );
    assert_eq!(got.to_bits(), want.to_bits());
}

/// `binarydata_init` ends with `binary_finish_step`, which stores
/// `rl_relative_gap_old` before the initial orbit sync
/// (`binary/private/binary_evolve.f90:185, 529-534`,
/// `run_binary_support.f90:299-339`): the first step's old gaps are the
/// gaps of the stars as given, not of the synchronized stars.
#[test]
fn test_init_rl_relative_gap_old_uses_radii_before_initial_orbit_sync() {
    let d = crate::system::tides::tests::rotating_zams_star(2.0, 0.0);
    let a = crate::system::tides::tests::rotating_zams_star(1.5, 0.0);
    let bctrl = crate::inlist::controls::BinaryInlistControls {
        evolve_both_stars: true,
        m1_msun: 2.0,
        m2_msun: 1.5,
        initial_period_in_days: 2.0,
        terminate_if_initial_overflow: false,
        do_initial_orbit_sync_1: true,
        do_initial_orbit_sync_2: true,
        ..crate::inlist::controls::BinaryInlistControls::default()
    };
    let (m_d, m_a) = (d.mstar, a.mstar);
    let period = 2.0 * SECDAY;
    let sep = crate::physics::orbit::separation_from_period(m_d, m_a, period);
    let want = crate::system::system::compute_rl_and_gaps(
        m_d,
        m_a,
        star_photosphere_radius_cm(&d).expect("d r_phot"),
        star_photosphere_radius_cm(&a).expect("a r_phot"),
        sep,
        0.0,
    )
    .1;
    let bin = crate::system::system::BinarySystem::from_controls_two_stars(
        d, a, bctrl,
    )
    .expect("two-star binary");
    assert_eq!(
        [
            bin.init_rl_relative_gap_old[0].to_bits(),
            bin.init_rl_relative_gap_old[1].to_bits()
        ],
        [want[0].to_bits(), want[1].to_bits()]
    );
    // The sync moves the radii, so the gaps after it differ.
    assert_ne!(
        bin.rl_relative_gap[0].to_bits(),
        bin.init_rl_relative_gap_old[0].to_bits()
    );
}

/// Upstream's binary photo writes `rl_relative_gap_old` and `env_old`
/// (`binary/private/binary_photos.f90:94-95, 103-104`); the first-step
/// value SPYRES keeps for it, `init_rl_relative_gap_old`, survives a
/// checkpoint round trip to the bit.
#[test]
fn test_init_rl_relative_gap_old_survives_checkpoint_round_trip() {
    let mut donor = load_zams_model(
        StarControls {
            initial_mass: 1.5,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("ZAMS donor");
    spyres_star::io::report::set_phot_info(&mut donor);
    let bctrl = crate::inlist::controls::BinaryInlistControls {
        m1_msun: 1.5,
        m2_msun: 1.4,
        initial_period_in_days: 3.0,
        terminate_if_initial_overflow: false,
        ..crate::inlist::controls::BinaryInlistControls::default()
    };
    let mut bin =
        crate::system::system::BinarySystem::from_controls_point_mass(
            donor, bctrl,
        )
        .expect("point-mass binary");
    bin.init_rl_relative_gap_old = [-0.123_456_789, 0.987_654_321];
    let bytes = bin.to_checkpoint_bytes().expect("encode");
    let back =
        crate::system::system::BinarySystem::from_checkpoint_bytes(&bytes)
            .expect("decode");
    assert_eq!(
        back.init_rl_relative_gap_old.map(f64::to_bits),
        bin.init_rl_relative_gap_old.map(f64::to_bits)
    );
}

/// `set_donor_star` reads `rl_relative_gap_old` (`binary_evolve.f90:218-237`,
/// called before each step at `run_binary_support.f90:409`): before the
/// first step that is the pre-orbit-sync value `binarydata_init` stored,
/// afterwards the previous step's `rl_relative_gap`. A swap exchanges it
/// with the stars.
#[test]
fn test_donor_switch_reads_pre_sync_gap_old_on_first_step_only() {
    let make = || {
        let d = crate::system::tides::tests::rotating_zams_star(2.0, 0.0);
        let a = crate::system::tides::tests::rotating_zams_star(1.5, 0.0);
        let bctrl = crate::inlist::controls::BinaryInlistControls {
            evolve_both_stars: true,
            m1_msun: 2.0,
            m2_msun: 1.5,
            initial_period_in_days: 5.0,
            terminate_if_initial_overflow: false,
            mdot_scheme: String::from("roche_lobe"),
            keep_donor_fixed: false,
            ..crate::inlist::controls::BinaryInlistControls::default()
        };
        let mut bin =
            crate::system::system::BinarySystem::from_controls_two_stars(
                d, a, bctrl,
            )
            .expect("two-star binary");
        bin.ignore_rlof_flag = false;
        bin.mtransfer_rate = 0.0;
        // Current gaps say keep the donor; the stored pre-sync gaps say
        // the accretor is closer to its Roche lobe.
        bin.rl_relative_gap = [-0.2, -0.5];
        bin.init_rl_relative_gap_old = [-0.5, -0.2];
        bin
    };
    let mut first = make();
    let donor_before = first.donor_i;
    first.maybe_switch_donor_at_step_start().expect("switch");
    assert_ne!(
        first.donor_i, donor_before,
        "first step reads the pre-sync gaps"
    );
    assert_eq!(
        first.init_rl_relative_gap_old,
        [-0.2, -0.5],
        "swapped with the stars"
    );

    let mut resumed_first = make();
    resumed_first.model_number = 5;
    resumed_first.doing_first_model_of_run = true;
    let donor_before = resumed_first.donor_i;
    resumed_first
        .maybe_switch_donor_at_step_start()
        .expect("switch");
    assert_ne!(
        resumed_first.donor_i, donor_before,
        "resumed run first step still reads init_rl_relative_gap_old"
    );

    let mut later = make();
    later.model_number = 1;
    later.doing_first_model_of_run = false;
    let donor_before = later.donor_i;
    later.maybe_switch_donor_at_step_start().expect("switch");
    assert_eq!(
        later.donor_i, donor_before,
        "later steps read the stored gaps"
    );
}

fn call_jdot_for_phot_test(
    ctrl: &crate::inlist::controls::BinaryInlistControls,
    star: &StarModel,
    sep: f64,
    period: f64,
) -> Result<JdotBreakdown, StarError> {
    let mut using_mb = [true, false];
    eval_gated_jdot(
        ctrl,
        star,
        None,
        1,
        star.mstar,
        0.8 * MSUN,
        2.0 * RSUN,
        2.0 * RSUN,
        sep,
        period,
        0.0,
        1.0e52,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        SECDAY,
        0.0,
        &mut using_mb,
    )
}

#[test]
fn test_jdot_and_edot_fail_loudly_when_photosphere_cache_is_empty() {
    let mut star = crate::system::tides::tests::rotating_zams_star(1.0, 1.0e-5);
    star.photosphere = None;
    let mut ctrl = crate::inlist::controls::BinaryInlistControls {
        do_jdot_mb: true,
        keep_mb_on: true,
        do_tidal_circ: true,
        circ_type_1: String::from("Hut_rad"),
        circ_type_2: String::from("Hut_rad"),
        m1_msun: 1.0,
        m2_msun: 0.8,
        initial_period_in_days: 2.0,
        terminate_if_initial_overflow: false,
        ..crate::inlist::controls::BinaryInlistControls::default()
    };
    let sep = 6.0 * RSUN;
    let period = 2.0 * SECDAY;
    assert!(matches!(
        star_photosphere_radius_cm(&star),
        Err(StarError::InvalidInput(_))
    ));
    let hook = BinarySpinOrbitTorqueHook {
        do_tidal_sync: true,
        doing_first_model_of_run: false,
        is_star_1: true,
        is_donor: true,
        model_twins_flag: false,
        separation: sep,
        period,
        eccentricity: 0.0,
        rlr: 2.0 * RSUN,
        m_star: star.mstar,
        m_companion: 0.8 * MSUN,
        r_phot: RSUN,
        omega_avg_surf: 1.0e-5,
        f_tid: 1.0,
        sync_type: String::from("Hut_rad"),
        sync_mode: String::from("Uniform"),
        tidal_reduction: 2.0,
        t_sync_cells: Arc::new([AtomicU64::new(0), AtomicU64::new(0)]),
        use_other_tsync: false,
        use_other_sync_spin_to_orbit: false,
        other: crate::system::tides::BinaryTidesOtherHandle::default(),
    };
    assert!(matches!(
        hook.apply(&mut star),
        Err(StarError::InvalidInput(_))
    ));
    assert!(matches!(
        call_jdot_for_phot_test(&ctrl, &star, sep, period),
        Err(StarError::InvalidInput(_))
    ));
    assert!(matches!(
        eval_coupled_edot_breakdown(
            &ctrl,
            &star,
            None,
            1,
            star.mstar,
            0.8 * MSUN,
            sep,
            2.0 * SECDAY,
            0.2,
        ),
        Err(StarError::InvalidInput(_))
    ));
    ctrl.do_jdot_mb = false;
    assert!(matches!(
        crate::system::system::BinarySystem::from_controls_point_mass(
            star, ctrl
        ),
        Err(StarError::InvalidInput(_))
    ));
}

#[test]
fn test_jdot_and_edot_read_cached_photosphere_ignoring_live_shifts() {
    let mut star = crate::system::tides::tests::rotating_zams_star(1.0, 1.0e-5);
    let cached = spyres_star::cached_photosphere_info(&star)
        .expect("cached photosphere");
    let ctrl = crate::inlist::controls::BinaryInlistControls {
        do_jdot_mb: true,
        keep_mb_on: true,
        do_jdot_gr: false,
        do_jdot_ml: false,
        do_jdot_ls: false,
        do_tidal_sync: false,
        do_tidal_circ: true,
        circ_type_1: String::from("Hut_rad"),
        circ_type_2: String::from("Hut_rad"),
        ..crate::inlist::controls::BinaryInlistControls::default()
    };
    let sep = 6.0 * RSUN;
    let period = 2.0 * SECDAY;
    let r_before = star_photosphere_radius_cm(&star).expect("r_phot");
    let rgyr_before =
        eval_star_r_gyr_sq_with_mr(&star, star.mstar, r_before.max(1.0));
    let conv_before =
        eval_convective_envelope_mass_and_size_with_rphot(&star, r_before);
    let jdot_before =
        call_jdot_for_phot_test(&ctrl, &star, sep, period).expect("jdot");
    let edot_before = eval_coupled_edot_breakdown(
        &ctrl,
        &star,
        None,
        1,
        star.mstar,
        0.8 * MSUN,
        sep,
        period,
        0.2,
    )
    .expect("edot_before");
    let hook = BinarySpinOrbitTorqueHook {
        do_tidal_sync: true,
        doing_first_model_of_run: false,
        is_star_1: true,
        is_donor: true,
        model_twins_flag: false,
        separation: sep,
        period,
        eccentricity: 0.0,
        rlr: 2.0 * RSUN,
        m_star: star.mstar,
        m_companion: 0.8 * MSUN,
        r_phot: r_before,
        omega_avg_surf: 1.0e-5,
        f_tid: 1.0,
        sync_type: String::from("Hut_rad"),
        sync_mode: String::from("Uniform"),
        tidal_reduction: 2.0,
        t_sync_cells: Arc::new([AtomicU64::new(0), AtomicU64::new(0)]),
        use_other_tsync: false,
        use_other_sync_spin_to_orbit: false,
        other: crate::system::tides::BinaryTidesOtherHandle::default(),
    };
    let mut star_hook_before = star.clone();
    hook.apply(&mut star_hook_before).expect("hook before");

    star.r[0] *= 2.0;
    star.lum[0] *= 16.0;
    let live = eval_photosphere_info(&star);
    assert_ne!(live.r_rsun.to_bits(), cached.r_rsun.to_bits());
    assert_ne!(live.l_lsun.to_bits(), cached.l_lsun.to_bits());

    let r_after = star_photosphere_radius_cm(&star).expect("r_after");
    assert_eq!(r_after.to_bits(), r_before.to_bits());
    assert_eq!(
        eval_star_r_gyr_sq_with_mr(&star, star.mstar, r_after.max(1.0))
            .to_bits(),
        rgyr_before.to_bits()
    );
    let conv_after =
        eval_convective_envelope_mass_and_size_with_rphot(&star, r_after);
    assert_eq!(conv_after.0.to_bits(), conv_before.0.to_bits());
    assert_eq!(conv_after.1.to_bits(), conv_before.1.to_bits());
    let jdot_after =
        call_jdot_for_phot_test(&ctrl, &star, sep, period).expect("jdot");
    assert_eq!(jdot_after.jdot_mb.to_bits(), jdot_before.jdot_mb.to_bits());
    let edot_after = eval_coupled_edot_breakdown(
        &ctrl,
        &star,
        None,
        1,
        star.mstar,
        0.8 * MSUN,
        sep,
        period,
        0.2,
    )
    .expect("edot_after");
    assert_eq!(
        edot_after.edot_tidal.to_bits(),
        edot_before.edot_tidal.to_bits()
    );
    let mut star_hook_after = star.clone();
    hook.apply(&mut star_hook_after).expect("hook after");
    assert_eq!(
        star_hook_after.aux.extra_jdot[0].to_bits(),
        star_hook_before.aux.extra_jdot[0].to_bits()
    );
}

#[test]
fn test_1171_839_858_missing_wind_registry_twins_donor_switch_and_jdot_hooks() {
    use crate::physics::mdot_implicit::{
        ImplicitMdotSolver, ImplicitStepAction,
    };
    use crate::step::extras::{BinaryExtras, DefaultBinaryExtras};
    use crate::system::jdot::{
        default_jdot_gr_by_id, default_jdot_mb_by_id,
        default_jdot_missing_wind_by_id, default_jdot_ml_by_id,
    };
    use crate::system::mutators::BinaryRegistry;
    use crate::system::twins::set_model_twins_flag;
    use crate::{BinaryCompanion, BinaryInlistControls, BinarySystem};
    use spyres_const::{MSUN, SECYER};
    use spyres_star::{
        io::report::set_phot_info, load_zams_model, StarControls, StarError,
        StarJobControls,
    };

    let mut s1 = load_zams_model(
        StarControls {
            initial_mass: 1.2,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("ZAMS s1");
    let mut s2 = load_zams_model(
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("ZAMS s2");
    set_phot_info(&mut s1);
    set_phot_info(&mut s2);

    let bctrl = BinaryInlistControls {
        evolve_both_stars: true,
        m1_msun: 1.2,
        m2_msun: 1.0,
        initial_period_in_days: 3.0,
        mdot_scheme: String::from("roche_lobe"),
        keep_donor_fixed: true,
        mass_transfer_alpha: 0.1,
        mass_transfer_beta: 0.2,
        mass_transfer_delta: 0.3,
        terminate_if_initial_overflow: false,
        ..BinaryInlistControls::default()
    };
    let mut sys =
        BinarySystem::from_controls_two_stars(s1, s2, bctrl).expect("two-star");

    // `#1171` item 3: `default_jdot_missing_wind` uses stored `fixed_xfer_fraction`
    // (NOT `1 - alpha - beta - delta`) and fails loudly on empty `acc.j_rot`.
    sys.fixed_xfer_fraction = 0.25;
    sys.mtransfer_rate = -1.0e-7 * MSUN / SECYER;
    let j0 = if let BinaryCompanion::Star(ref mut acc) = sys.companion {
        acc.mstar_dot = 0.0;
        acc.j_rot[0]
    } else {
        panic!("expected stellar companion");
    };
    let got_mw = sys.default_jdot_missing_wind().expect("missing_wind");
    let want_mw = (0.0 - (-1.0e-7 * MSUN / SECYER) * 0.25) * j0;
    assert_eq!(got_mw.to_bits(), want_mw.to_bits());
    let saved_jrot = if let BinaryCompanion::Star(ref mut acc) = sys.companion {
        std::mem::take(&mut acc.j_rot)
    } else {
        unreachable!()
    };
    assert!(matches!(
        sys.default_jdot_missing_wind(),
        Err(StarError::InvalidInput(_))
    ));
    if let BinaryCompanion::Star(ref mut acc) = sys.companion {
        acc.j_rot = saved_jrot;
    }

    // `#1171` items 1-4: `BinaryRegistry` rejects invalid `binary_id` (`ierr = -1`)
    // and executes valid mutations / `default_jdot_*_by_id`.
    let mut reg = BinaryRegistry::new();
    let bad_id = 999_usize;
    assert!(matches!(
        default_jdot_gr_by_id(&mut reg, bad_id),
        Err(StarError::InvalidInput(_))
    ));
    assert!(matches!(
        default_jdot_ml_by_id(&mut reg, bad_id),
        Err(StarError::InvalidInput(_))
    ));
    assert!(matches!(
        default_jdot_missing_wind_by_id(&mut reg, bad_id),
        Err(StarError::InvalidInput(_))
    ));
    assert!(matches!(
        default_jdot_mb_by_id(&mut reg, bad_id, [false, false]),
        Err(StarError::InvalidInput(_))
    ));
    assert!(matches!(
        reg.set_ignore_rlof_flag_by_id(bad_id, true),
        Err(StarError::InvalidInput(_))
    ));
    let id = reg.insert(sys.clone());
    reg.set_ignore_rlof_flag_by_id(id, true)
        .expect("set ignore_rlof_flag");
    assert!(reg.binary_ptr(id).unwrap().ignore_rlof_flag);
    assert!(default_jdot_gr_by_id(&mut reg, id).is_ok());

    // `#839`: `set_donor_star` honors (1) `keep_donor_fixed` before positive-rate swap,
    // (2) `roche_lobe` small-mdot swap without flipping bounds, and (3) explicit `Err`
    // if switching onto a point mass.
    let mut solver =
        ImplicitMdotSolver::from_controls(&sys.controls, sys.change_factor)
            .expect("solver");
    sys.mtransfer_rate = 1.0e-6 * MSUN / SECYER;
    sys.override_control(
        "binary_controls",
        "keep_donor_fixed",
        None,
        &spyres_schema::provenance::ProvenanceValue::Bool(true),
        "test:system_jdot",
        "hold donor fixed",
    )
    .unwrap();
    assert!(!sys
        .set_donor_star(Some(&mut solver))
        .expect("keep_donor_fixed holds donor"));
    assert_eq!(sys.donor_i, 1);

    sys.override_control(
        "binary_controls",
        "keep_donor_fixed",
        None,
        &spyres_schema::provenance::ProvenanceValue::Bool(false),
        "test:system_jdot",
        "allow donor switch",
    )
    .unwrap();
    sys.override_control(
        "binary_controls",
        "mdot_scheme",
        None,
        &spyres_schema::provenance::ProvenanceValue::String(String::from(
            "roche_lobe",
        )),
        "test:system_jdot",
        "test roche_lobe donor switch",
    )
    .unwrap();
    sys.override_control(
        "binary_controls",
        "mdot_limit_donor_switch",
        None,
        &spyres_schema::provenance::ProvenanceValue::float(1.0e-5),
        "test:system_jdot",
        "test roche_lobe donor switch",
    )
    .unwrap();
    sys.doing_first_model_of_run = false;
    sys.rl_relative_gap = [-0.2, -0.05];
    sys.mtransfer_rate = 1.0e-8 * MSUN / SECYER;
    let m1_probe = -1.0e-7 * MSUN / SECYER;
    let _ = solver
        .evaluate_trial("roche_lobe", 1, 20, m1_probe, 0.0, 0.05, -0.5, 0.8)
        .expect("seed solver bracket");
    let mut solver_unflipped =
        ImplicitMdotSolver::from_controls(&sys.controls, sys.change_factor)
            .expect("solver unflipped");
    let _ = solver_unflipped
        .evaluate_trial("roche_lobe", 1, 20, m1_probe, 0.0, 0.05, -0.5, 0.8)
        .expect("seed reference bracket");
    assert!(sys
        .set_donor_star(Some(&mut solver))
        .expect("roche_lobe donor switch"));
    assert_eq!(sys.donor_i, 2);
    assert_eq!(
        sys.mtransfer_rate.to_bits(),
        (1.0e-8 * MSUN / SECYER).to_bits()
    );
    let m2_probe = -2.0e-7 * MSUN / SECYER;
    let act_after = solver
        .evaluate_trial("roche_lobe", 2, 20, m2_probe, 0.0, -0.05, -0.5, 0.8)
        .expect("after switch");
    let act_want = solver_unflipped
        .evaluate_trial("roche_lobe", 2, 20, m2_probe, 0.0, -0.05, -0.5, 0.8)
        .expect("reference");
    match (act_after, act_want) {
        (
            ImplicitStepAction::TryNextMdot(a),
            ImplicitStepAction::TryNextMdot(b),
        ) => {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        other => panic!("expected TryNextMdot parity, got {other:?}"),
    }

    // Switching back to star 1 fails loudly if star 1 is a point mass (`#839` item 3).
    sys.point_mass_i = 1;
    assert!(matches!(
        sys.set_donor_star(Some(&mut solver)),
        Err(StarError::InvalidInput(_))
    ));
    sys.point_mass_i = 0;

    // `#858`: `set_point_mass_i` leaves `step_mtransfer_rate` untouched.
    sys.step_mtransfer_rate = -3.21e17;
    sys.last_termination_reason = Some(String::from("prev"));
    sys.set_point_mass_i(2).expect("set_point_mass_i");
    assert_eq!(sys.step_mtransfer_rate.to_bits(), (-3.21e17_f64).to_bits());
    assert!(sys.last_termination_reason.is_none());

    // `model_twins_flag` wiring (`set_model_twins_flag`, `apply_binary_job_controls_after`,
    // `set_angular_momentum_j`, `default_jdot_ls` exact `-0.0 -> +0.0`).
    let mut stored_flag = false;
    set_model_twins_flag(&mut sys, true, &mut stored_flag).expect("set twins");
    assert!(stored_flag && sys.model_twins_flag && sys.ignore_rlof_flag);
    assert_eq!(sys.point_mass_i, 2);
    sys.set_angular_momentum_j().expect("twins j_orb + spin");
    let jls_zero = sys.default_jdot_ls(10.0, 10.0, 0.0, 0.0, 0.0, 0.0, 100.0);
    assert_eq!(jls_zero.to_bits(), 0.0_f64.to_bits());
    sys.donor.mstar_dot = -1.0e-8 * MSUN / SECYER;
    sys.last_mdot.mdot_system_wind[0] = sys.donor.mstar_dot;
    let jls_twins = sys.default_jdot_ls(10.0, 12.0, 0.5, 0.0, 0.0, 0.0, 100.0);
    let want_twins_ls: f64 = 2.0 * (-2.0 - 0.5) / 100.0;
    assert_eq!(jls_twins.to_bits(), want_twins_ls.to_bits());

    sys.override_control(
        "binary_job",
        "change_model_twins_flag",
        None,
        &spyres_schema::provenance::ProvenanceValue::Bool(true),
        "test:system_jdot",
        "disable model twins flag",
    )
    .unwrap();
    sys.override_control(
        "binary_job",
        "new_model_twins_flag",
        None,
        &spyres_schema::provenance::ProvenanceValue::Bool(false),
        "test:system_jdot",
        "disable model twins flag",
    )
    .unwrap();
    sys.apply_binary_job_controls_after(false)
        .expect("apply_binary_job_controls_after");
    assert!(!sys.model_twins_flag);

    // `use_other_jdot_*` and `use_other_extra_jdot` wiring via `BinaryExtras`.
    {
        struct CustomJdotExtras;
        impl BinaryExtras for CustomJdotExtras {
            fn other_jdot_gr(
                &mut self,
                bin: &mut BinarySystem,
            ) -> Result<(), StarError> {
                bin.last_jdot.jdot_gr = -11.0;
                Ok(())
            }
            fn other_jdot_ml(
                &mut self,
                bin: &mut BinarySystem,
            ) -> Result<(), StarError> {
                bin.last_jdot.jdot_ml = -22.0;
                Ok(())
            }
            fn other_jdot_ls(
                &mut self,
                bin: &mut BinarySystem,
            ) -> Result<(), StarError> {
                bin.last_jdot.jdot_ls = -33.0;
                Ok(())
            }
            fn other_jdot_missing_wind(
                &mut self,
                bin: &mut BinarySystem,
            ) -> Result<(), StarError> {
                bin.last_jdot.jdot_missing_wind = -44.0;
                Ok(())
            }
            fn other_jdot_mb(
                &mut self,
                bin: &mut BinarySystem,
            ) -> Result<(), StarError> {
                bin.last_jdot.jdot_mb = -55.0;
                Ok(())
            }
            fn other_extra_jdot(
                &mut self,
                bin: &mut BinarySystem,
            ) -> Result<(), StarError> {
                bin.last_jdot.jdot_extra = -66.0;
                Ok(())
            }
        }
        let _ = DefaultBinaryExtras;
        for key in [
            "do_jdot_gr",
            "do_jdot_ml",
            "do_jdot_ls",
            "do_jdot_missing_wind",
            "do_jdot_mb",
            "use_other_jdot_gr",
            "use_other_jdot_ml",
            "use_other_jdot_ls",
            "use_other_jdot_missing_wind",
            "use_other_jdot_mb",
            "use_other_extra_jdot",
        ] {
            sys.override_control(
                "binary_controls",
                key,
                None,
                &spyres_schema::provenance::ProvenanceValue::Bool(true),
                "test:system_jdot",
                "enable custom jdot hook",
            )
            .unwrap();
        }
        let m1 = sys.donor.mstar;
        let m2 = sys.accretor_mass_g();
        let j_sum = sys
            .get_jdot_for_step(
                &mut CustomJdotExtras,
                m1,
                m2,
                1.0,
                1.0,
                0.0,
                0.0,
                0.0,
                0.0,
                100.0,
                [false, false],
            )
            .expect("custom jdot sum");
        assert_eq!(sys.last_jdot.jdot_gr.to_bits(), (-11.0_f64).to_bits());
        assert_eq!(sys.last_jdot.jdot_ml.to_bits(), (-22.0_f64).to_bits());
        assert_eq!(sys.last_jdot.jdot_ls.to_bits(), (-33.0_f64).to_bits());
        assert_eq!(
            sys.last_jdot.jdot_missing_wind.to_bits(),
            (-44.0_f64).to_bits()
        );
        assert_eq!(sys.last_jdot.jdot_mb.to_bits(), (-55.0_f64).to_bits());
        assert_eq!(sys.last_jdot.jdot_extra.to_bits(), (-66.0_f64).to_bits());
        assert_eq!(
            j_sum.jdot_total.to_bits(),
            ((-55.0_f64 + -11.0 + -22.0 + -44.0 - 66.0)
                * sys.controls.jdot_multiplier
                + -33.0)
                .to_bits()
        );
    }
}
