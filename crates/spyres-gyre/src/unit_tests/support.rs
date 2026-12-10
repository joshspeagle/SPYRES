// SPDX-License-Identifier: GPL-3.0-only
//! Smoke tests for the common/context/rotation routines of the mass port
//! (`strings.rs`, `status.rs`, `rot.rs`, `freq.rs`, `atmos_cutoff.rs`,
//! `constants.rs`). They are not oracles: exact comparison against MESA's
//! GYRE comes from the replay oracles.

use crate::atmos_cutoff::eval_atmos_cutoff_freqs;
use crate::constants::GyreConstants;
use crate::fcomplex::Cplx;
use crate::freq::freq_scale_;
use crate::par::{ModePar, RotPar};
use crate::rot::RotModel;
use crate::status::{stat_str, STAT_ITER_MAX, STAT_OK};
use crate::strings::split_list;
use crate::GyreError;

#[test]
fn split_list_trims_elements_and_ignores_trailing_delimiter() {
    assert_eq!(split_list("a, b,c,", ',', false), ["a", "b", "c"]);
    assert_eq!(split_list("", ',', false), Vec::<String>::new());
}

#[test]
fn split_list_unique_sorts_and_drops_repeats() {
    assert_eq!(split_list("b,a,b", ',', true), ["a", "b"]);
}

#[test]
fn stat_str_names_each_status() {
    assert_eq!(stat_str(STAT_OK), "OK");
    assert_eq!(stat_str(STAT_ITER_MAX), "maximum iterations exceeded");
    assert_eq!(stat_str(99), "unrecognized stat");
}

#[test]
fn null_rotation_gives_l_and_l_times_l_plus_one() {
    let md_p = ModePar {
        l: 2,
        ..ModePar::default()
    };
    let rt = RotModel::new(&md_p, &RotPar::default(), "").unwrap();
    assert_eq!(rt.l_e(0.0, Cplx::from_real(1.5)).unwrap().re, 2.0);
    assert_eq!(rt.lambda(0.0, Cplx::from_real(1.0)).unwrap().re, 6.0);
}

#[test]
fn tar_rotation_reads_the_fit_table_under_gyre_dir() {
    // GYRE_DIR/data/tar/tar_fit.m+1.k+0.h5 for l = m = 1 (gravity, k = 0);
    // the test fixture is that file.
    let dir = std::env::temp_dir().join("spyres_gyre_unit_tar_dir");
    let tar = dir.join("data/tar");
    std::fs::create_dir_all(&tar).unwrap();
    std::fs::copy(
        concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/tar_fit.m+1.k+0.h5"),
        tar.join("tar_fit.m+1.k+0.h5"),
    )
    .unwrap();
    let rt_p = RotPar {
        coriolis_method: "TAR".into(),
        ..RotPar::default()
    };
    let md_p = ModePar {
        l: 1,
        m: 1,
        ..ModePar::default()
    };
    let r = RotModel::new(&md_p, &rt_p, &dir.to_string_lossy()).expect("TAR");
    // Omega_rot = 0: nu = 0, atan(0) = 0, lambda = cf(0)*l*(l+1) and the
    // real and complex instances agree there.
    let lam = r.lambda(0.0, Cplx::from_real(2.0)).unwrap();
    assert!(lam.re.is_finite() && lam.im == 0.0);
    // A missing table is a file error, not a silent default.
    let md_2 = ModePar {
        l: 2,
        m: 1,
        ..ModePar::default()
    };
    assert!(matches!(
        RotModel::new(&md_2, &rt_p, &dir.to_string_lossy()),
        Err(GyreError::Abort(_))
    ));
}

#[test]
fn freq_scale_without_model_handles_none_and_critical() {
    assert_eq!(freq_scale_("NONE").unwrap(), 1.0);
    assert!(freq_scale_("CRITICAL").unwrap() > 1.0);
    assert!(freq_scale_("HZ").is_err());
}

#[test]
fn cutoff_frequencies_come_out_ordered() {
    let (lo, hi) = eval_atmos_cutoff_freqs(5.0, 1.0, 1.0, 1.4, 2.0).unwrap();
    assert!(lo.is_finite() && hi >= lo);
}

#[test]
fn read_constants_requires_one_group_and_gyre_dir() {
    let mut k = GyreConstants::new();
    let txt = "&constants\n  M_SUN = 2.0d33\n/\n";
    assert!(k.read_constants(txt, None).is_err());
    k.read_constants(txt, Some("/gyre")).unwrap();
    assert_eq!(k.m_sun, 2.0e33);
    assert_eq!(k.gyre_dir, "/gyre");
    assert!(k.read_constants("", Some("/gyre")).is_err());
}
