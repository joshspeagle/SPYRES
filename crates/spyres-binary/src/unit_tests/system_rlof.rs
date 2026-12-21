// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `system/rlof.rs`.

use crate::inlist::controls::BinaryInlistControls;
use crate::step::extras::DefaultBinaryExtras;
use crate::system::jdot::star_photosphere_radius_cm;
use spyres_const::{MSUN, RSUN, SECYER};
use spyres_star::StarError;

use crate::system::rlof::*;
use spyres_const::{CLIGHT, PI4, STANDARD_CGRAV};
use spyres_math::pow2;
use spyres_star::{load_zams_model, StarControls, StarJobControls};

#[test]
fn apply_point_mass_retention_clamps_eddington_on_wind_recompute() {
    let ctrl_star = StarControls {
        initial_mass: 20.0,
        zbase: 0.02,
        ..StarControls::default()
    };
    let mut donor = load_zams_model(ctrl_star, StarJobControls::default())
        .expect("20 Msun");
    spyres_star::io::report::set_phot_info(&mut donor);
    let bctrl = BinaryInlistControls {
        m1_msun: 20.0,
        m2_msun: 10.0,
        limit_retention_by_mdot_edd: true,
        use_radiation_corrected_transfer_rate: true,
        ..BinaryInlistControls::default()
    };
    let mut acct = CoupledMdotAccounting::default();
    let m_pm = 10.0 * MSUN;
    let w_tr_base = -1.0e-9 * (MSUN / SECYER);
    apply_point_mass_retention(
        &mut acct,
        &donor,
        &bctrl,
        m_pm,
        m_pm,
        0.0,
        w_tr_base,
        donor.mstar_dot,
        &crate::system::rlof::AdjustMdotsInputs::default(),
    )
    .expect("apply_point_mass_retention sub-Eddington");
    assert!(acct.mdot_edd > 0.0);
    let sub_expected_ret = -w_tr_base * (1.0 - acct.mdot_edd_eta);
    assert!(
        (acct.retained_accretion_rate - sub_expected_ret).abs()
            / sub_expected_ret
            < 1.0e-12
    );

    let w_tr_super = -10.0 * acct.mdot_edd;
    apply_point_mass_retention(
        &mut acct,
        &donor,
        &bctrl,
        m_pm,
        m_pm,
        0.0,
        w_tr_super,
        donor.mstar_dot,
        &crate::system::rlof::AdjustMdotsInputs::default(),
    )
    .expect("apply_point_mass_retention super-Eddington");
    let edd_cap = acct.mdot_edd * (1.0 - acct.mdot_edd_eta);
    assert!((acct.retained_accretion_rate - edd_cap).abs() / edd_cap < 1.0e-12);
    let expected_sys = w_tr_super + acct.mdot_edd
        - acct.accretion_luminosity / (CLIGHT * CLIGHT);
    assert!(
        (acct.mdot_system_transfer[1] - expected_sys).abs()
            / expected_sys.abs()
            < 1.0e-12
    );
}

#[test]
fn apply_point_mass_retention_uses_surface_avg_x_for_edd() {
    let ctrl_star = StarControls {
        initial_mass: 20.0,
        zbase: 0.02,
        ..StarControls::default()
    };
    let mut donor = load_zams_model(ctrl_star, StarJobControls::default())
        .expect("20 Msun");
    let h1_slot = donor
        .iso_names
        .iter()
        .position(|n| n.eq_ignore_ascii_case("h1"))
        .expect("h1 slot in net");
    donor.cell_xa_mut(0)[h1_slot] = 0.55;

    let target_dq = donor.controls.output.surface_avg_abundance_dq;
    let (mut sum_x, mut sum_dq) = (0.0_f64, 0.0_f64);
    for k in 0..donor.nz {
        let dq = donor.dq[k];
        sum_x += donor.cell_xa(k)[h1_slot] * dq;
        sum_dq += dq;
        if sum_dq >= target_dq {
            break;
        }
    }
    let surface_h1 = sum_x / sum_dq;
    assert!(
        (surface_h1 - 0.55).abs() > 0.1,
        "zone-0 perturbation must differ from surface_avg_x ({surface_h1})"
    );

    let bctrl = BinaryInlistControls {
        m1_msun: 20.0,
        m2_msun: 10.0,
        limit_retention_by_mdot_edd: true,
        use_radiation_corrected_transfer_rate: true,
        ..BinaryInlistControls::default()
    };
    let mut acct = CoupledMdotAccounting::default();
    let m_pm = 10.0 * MSUN;
    apply_point_mass_retention(
        &mut acct,
        &donor,
        &bctrl,
        m_pm,
        m_pm,
        0.0,
        -1.0e-3 * (MSUN / SECYER),
        donor.mstar_dot,
        &crate::system::rlof::AdjustMdotsInputs::default(),
    )
    .expect("apply_point_mass_retention surface_avg_x");

    // Analytical oracle from `binary_mdot.f90:460-474, 581-592` with
    // `surface_avg_x` (`report.f90:260`, `star_utils.f90:3611-3629`).
    let eta = 1.0 - (1.0 - pow2(1.0 / 3.0)).sqrt();
    let expected_edd =
        PI4 * STANDARD_CGRAV * m_pm / (CLIGHT * 0.2 * (1.0 + surface_h1) * eta);
    let expected_ret = (1.0 - eta) * expected_edd;
    let zone0_edd =
        PI4 * STANDARD_CGRAV * m_pm / (CLIGHT * 0.2 * (1.0 + 0.55) * eta);
    assert_eq!(acct.mdot_edd.to_bits(), expected_edd.to_bits());
    assert_eq!(
        acct.retained_accretion_rate.to_bits(),
        expected_ret.to_bits()
    );
    assert_ne!(acct.mdot_edd.to_bits(), zone0_edd.to_bits());

    // Missing net or empty opacity must fail loudly rather than falling
    // back silently (`binary/private/binary_mdot.f90:470, 473`).
    let mut netless = donor.clone();
    netless.species = 0;
    let err_species = apply_point_mass_retention(
        &mut acct,
        &netless,
        &bctrl,
        m_pm,
        m_pm,
        0.0,
        -1.0e-3 * (MSUN / SECYER),
        donor.mstar_dot,
        &crate::system::rlof::AdjustMdotsInputs::default(),
    )
    .expect_err("netless donor must return InvalidInput");
    assert!(matches!(err_species, StarError::InvalidInput(_)));

    let mut no_kap = donor.clone();
    no_kap.opacity.clear();
    let err_kap = apply_point_mass_retention(
        &mut acct,
        &no_kap,
        &bctrl,
        m_pm,
        m_pm,
        0.0,
        -1.0e-3 * (MSUN / SECYER),
        donor.mstar_dot,
        &crate::system::rlof::AdjustMdotsInputs::default(),
    )
    .expect_err("empty opacity must return InvalidInput");
    assert!(matches!(err_kap, StarError::InvalidInput(_)));
}

#[test]
fn test_adjust_mdots_reads_stored_b_r_for_winds_and_accreted_j() {
    let mut s1 = spyres_star::load_zams_model(
        spyres_star::StarControls {
            initial_mass: 2.0,
            zbase: 0.02,
            ..spyres_star::StarControls::default()
        },
        spyres_star::StarJobControls::default(),
    )
    .expect("s1");
    let mut s2 = spyres_star::load_zams_model(
        spyres_star::StarControls {
            initial_mass: 1.2,
            zbase: 0.02,
            ..spyres_star::StarControls::default()
        },
        spyres_star::StarJobControls::default(),
    )
    .expect("s2");
    spyres_star::set_hydro_vars(&mut s1, false, false).expect("h1");
    spyres_star::set_hydro_vars(&mut s2, false, false).expect("h2");
    super::seed_start_of_step_winds(&mut s1);
    super::seed_start_of_step_winds(&mut s2);
    spyres_star::io::report::set_phot_info(&mut s1);
    spyres_star::io::report::set_phot_info(&mut s2);
    s1.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.reimers_scaling_factor = 0.5;
    }).unwrap();
    s2.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.reimers_scaling_factor = 0.5;
    }).unwrap();

    let ctrl = BinaryInlistControls {
        evolve_both_stars: true,
        do_enhance_wind_1: true,
        tout_b_wind_1: 1.0e4,
        do_wind_mass_transfer_1: true,
        wind_bh_alpha_1: 1.5,
        wind_bh_beta_1: 0.5,
        max_wind_transfer_fraction_1: 0.5,
        do_j_accretion: true,
        ..BinaryInlistControls::default()
    };
    let b_r = [
        star_photosphere_radius_cm(&s1).expect("r1"),
        star_photosphere_radius_cm(&s2).expect("r2"),
    ];
    let rl = [12.0 * RSUN, 8.0 * RSUN];
    let sep = 30.0 * RSUN;

    let acct_ref = prepare_coupled_mdots_for_trial(
        &ctrl,
        &mut s1.clone(),
        Some(&mut s2.clone()),
        None,
        1,
        rl,
        Some(b_r),
        sep,
        0.0,
        -1.0e-7 * MSUN / SECYER,
        false,
        &mut DefaultBinaryExtras,
        false,
        &crate::system::rlof::AdjustMdotsInputs::default(),
    )
    .expect("adjust_mdots ref");

    // Advance `s% photosphere_r` in star caches as `star_evolve_step_part1`
    // does while keeping `L_phot`, `Teff`, and stored `b% r` (`b_r`) fixed.
    let old_phot1 =
        spyres_star::io::report::cached_photosphere_info(&s1).expect("old p1");
    s1.photosphere = Some(spyres_star::PhotosphereInfo {
        r_rsun: 2.0 * old_phot1.r_rsun,
        r_cm: 2.0 * old_phot1.r_cm,
        ..old_phot1
    });
    assert_ne!(
        star_photosphere_radius_cm(&s1).expect("new r1").to_bits(),
        b_r[0].to_bits()
    );
    let old_phot2 =
        spyres_star::io::report::cached_photosphere_info(&s2).expect("old p2");
    s2.photosphere = Some(spyres_star::PhotosphereInfo {
        r_rsun: 2.0 * old_phot2.r_rsun,
        r_cm: 2.0 * old_phot2.r_cm,
        ..old_phot2
    });
    assert_ne!(
        star_photosphere_radius_cm(&s2).expect("new r2").to_bits(),
        b_r[1].to_bits()
    );

    let acct_b_r = prepare_coupled_mdots_for_trial(
        &ctrl,
        &mut s1,
        Some(&mut s2),
        None,
        1,
        rl,
        Some(b_r),
        sep,
        0.0,
        -1.0e-7 * MSUN / SECYER,
        false,
        &mut DefaultBinaryExtras,
        false,
        &crate::system::rlof::AdjustMdotsInputs::default(),
    )
    .expect("adjust_mdots uses stored b_r");

    assert_eq!(
        acct_b_r.mdot_wind_intrinsic[0].to_bits(),
        acct_ref.mdot_wind_intrinsic[0].to_bits()
    );
    assert_eq!(
        acct_b_r.wind_xfer_fraction[0].to_bits(),
        acct_ref.wind_xfer_fraction[0].to_bits()
    );
    assert_eq!(
        acct_b_r.accreted_material_j.to_bits(),
        acct_ref.accreted_material_j.to_bits()
    );
}
