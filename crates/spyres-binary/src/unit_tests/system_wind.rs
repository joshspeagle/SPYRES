// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `system/wind.rs`.

use spyres_star::{StarError, StarModel};
use std::cell::RefCell;

use crate::system::wind::*;
use spyres_star::inlist::runner::StarExtras;

/// The adapter hands the star upstream's `w` unclamped: the binary hook's
/// `-w`, negated, with no `max(0)` (`star/private/winds.f90:172-189`).
#[test]
fn test_wind_adapter_passes_negative_w_unclamped() {
    struct SignedWind {
        ret: f64,
        seen_surface: Option<(f64, f64, f64, f64)>,
    }
    impl crate::step::extras::BinaryExtras for SignedWind {
        fn other_wind_msun_yr_with_surface(
            &mut self,
            _star: &StarModel,
            _star_idx: usize,
            _ignore_rlof_flag: bool,
            l1_erg_s: f64,
            m1_g: f64,
            r1_cm: f64,
            t1_k: f64,
        ) -> Result<Option<f64>, StarError> {
            self.seen_surface = Some((l1_erg_s, m1_g, r1_cm, t1_k));
            Ok(Some(self.ret))
        }
    }
    let star = spyres_star::load_zams_model(
        spyres_star::StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            ..spyres_star::StarControls::default()
        },
        spyres_star::StarJobControls::default(),
    )
    .expect("ZAMS");
    for hook_value in [-2.5e-6, 0.0, 3.0e-7] {
        let mut extras = SignedWind {
            ret: hook_value,
            seen_surface: None,
        };
        let adapter = StarWindExtrasAdapter {
            extras: RefCell::new(&mut extras),
            star_idx: 1,
            ignore_rlof: false,
        };
        let w = adapter
            .other_wind(&star, 1.5e33, 2.0e33, 7.0e10, 5800.0)
            .expect("other_wind")
            .expect("some");
        assert_eq!(w.to_bits(), (-hook_value).to_bits(), "hook {hook_value}");
        assert_eq!(
            extras.seen_surface.map(|(l, m, r, t)| (
                l.to_bits(),
                m.to_bits(),
                r.to_bits(),
                t.to_bits(),
            )),
            Some((
                1.5e33_f64.to_bits(),
                2.0e33_f64.to_bits(),
                7.0e10_f64.to_bits(),
                5800.0_f64.to_bits(),
            ))
        );
    }
}

#[test]
fn test_eval_star_intrinsic_wind_cgs_eccentric_matches_tout_enhancement() {
    struct FixedWind;
    impl crate::step::extras::BinaryExtras for FixedWind {
        fn other_wind_msun_yr_with_surface(
            &mut self,
            _star: &StarModel,
            _star_idx: usize,
            _ignore_rlof_flag: bool,
            _l1_erg_s: f64,
            _m1_g: f64,
            _r1_cm: f64,
            _t1_k: f64,
        ) -> Result<Option<f64>, StarError> {
            Ok(Some(-2.0e-7))
        }
    }

    let mut star = spyres_star::load_zams_model(
        spyres_star::StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            use_other_wind: true,
            ..spyres_star::StarControls::default()
        },
        spyres_star::StarJobControls::default(),
    )
    .expect("ZAMS");
    spyres_star::io::report::set_phot_info(&mut star);
    super::seed_start_of_step_winds(&mut star);
    let r_phot_cm =
        crate::system::jdot::star_photosphere_radius_cm(&star).expect("r_phot");
    let rl_cm = 4.0 * r_phot_cm;
    let mut extras = FixedWind;

    let base = eval_star_intrinsic_wind_cgs_eccentric(
        &mut star,
        1,
        rl_cm,
        false,
        150.0,
        0.3,
        100,
        false,
        &mut extras,
    )
    .expect("base wind");
    assert!(base < 0.0);

    let enhanced = eval_star_intrinsic_wind_cgs_eccentric(
        &mut star,
        1,
        rl_cm,
        true,
        150.0,
        0.3,
        100,
        false,
        &mut extras,
    )
    .expect("enhanced wind");
    let expected =
        crate::physics::edd_wind::eval_tout_wind_enhancement_orbit_averaged(
            base, r_phot_cm, rl_cm, 150.0, 0.3, 100,
        );
    assert_eq!(enhanced.to_bits(), expected.to_bits());
}
