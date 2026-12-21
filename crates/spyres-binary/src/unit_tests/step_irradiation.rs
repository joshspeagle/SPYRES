// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `step/irradiation.rs`.

use crate::system::system::{BinaryCompanion, BinarySystem};
use spyres_const::PI;
use spyres_star::StarError;

use crate::inlist::controls::BinaryInlistControls;
use crate::step::irradiation::*;
use spyres_star::{load_zams_model, StarControls, StarJobControls};

#[test]
fn test_eval_irradiation_heat_matches_upstream_partial_cell_straddling() {
    let mut star = load_zams_model(
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("1 Msun ZAMS");
    let xmstar = star.mstar - star.m_center;
    let r0 = star.r[0];
    let f_irr = 1.0e12;
    // Case A: sigma_max smaller than half of cell 0 column depth still heats cell 0 proportionally.
    let dq_small = 0.25 * star.dq[0];
    let sigma_small = dq_small * xmstar / (4.0 * PI * r0 * r0);
    star.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.irradiation_flux = f_irr;
        ctl_mut.column_depth_for_irradiation = sigma_small;
    }).unwrap();
    refresh_star_irradiation_heat(&mut star);
    let eps_small = 0.25 * f_irr / sigma_small;
    let expected_0 = eps_small * (dq_small / star.dq[0]);
    assert!(
        (star.aux.irradiation_heat[0] - expected_0).abs()
            <= 1.0e-12 * expected_0.abs()
    );
    assert_eq!(star.aux.irradiation_heat[1], 0.0);

    // Case B: straddling cell 1 heats cell 0 fully and cell 1 by (irradiation_dq - xq1)/dq1.
    let dq_straddle = star.dq[0] + 0.4 * star.dq[1];
    let sigma_straddle = dq_straddle * xmstar / (4.0 * PI * r0 * r0);
    star.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.column_depth_for_irradiation = sigma_straddle;
    }).unwrap();
    refresh_star_irradiation_heat(&mut star);
    let eps_straddle = 0.25 * f_irr / sigma_straddle;
    let xq1 = 1.0 - star.q[1];
    let expected_1 = eps_straddle * (dq_straddle - xq1) / star.dq[1];
    assert!(
        (star.aux.irradiation_heat[0] - eps_straddle).abs()
            <= 1.0e-12 * eps_straddle.abs()
    );
    assert!(
        (star.aux.irradiation_heat[1] - expected_1).abs()
            <= 1.0e-12 * expected_1.abs()
    );
    assert_eq!(star.aux.irradiation_heat[2], 0.0);
}

#[test]
fn test_adjust_irradiation_requires_and_reads_cached_accretor_photosphere() {
    let mut s1 = load_zams_model(
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("1 Msun donor");
    spyres_star::io::report::set_phot_info(&mut s1);
    let s2 = s1.clone();
    let bctrl = BinaryInlistControls {
        evolve_both_stars: true,
        m1_msun: 1.0,
        m2_msun: 1.0,
        initial_period_in_days: 5.0,
        terminate_if_initial_overflow: false,
        use_accretor_luminosity_for_irrad: true,
        col_depth_for_eps_extra: 1.0,
        max_f_irr: 1.0e20,
        ..BinaryInlistControls::default()
    };
    let mut sys =
        BinarySystem::from_controls_two_stars(s1, s2, bctrl).expect("two-star");
    if let BinaryCompanion::Star(ref mut st2) = sys.companion {
        st2.photosphere = None;
    }
    assert!(matches!(
        sys.adjust_irradiation(),
        Err(StarError::InvalidInput(_))
    ));

    let s2_mut = match &mut sys.companion {
        BinaryCompanion::Star(st) => &mut **st,
        BinaryCompanion::PointMass { .. } => unreachable!(),
    };
    spyres_star::io::report::set_phot_info(s2_mut);
    let cached_s2 = spyres_star::io::report::cached_photosphere_info(s2_mut)
        .expect("cached s2");
    s2_mut.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.tau_factor = 0.5;
    }).unwrap();
    s2_mut.tau_base = 1.0e99;
    s2_mut.l_center = 16.0 * spyres_const::L_SUN;
    let live_s2 = spyres_star::io::report::eval_photosphere_info(s2_mut);
    assert_ne!(live_s2.l_lsun.to_bits(), cached_s2.l_lsun.to_bits());

    sys.adjust_irradiation().expect("adjust_irradiation");
    let expected_firr = (cached_s2.l_lsun * spyres_const::LSUN)
        / (4.0 * PI * spyres_math::pow2(sys.separation));
    assert_eq!(
        sys.donor.controls.irradiation_flux.to_bits(),
        expected_firr.to_bits()
    );
}
