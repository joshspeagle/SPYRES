// SPDX-License-Identifier: GPL-3.0-or-later
//! Focused parity unit tests for M7 PR-b1 (`kapcn` `#1234`, `KapHooks` wiring
//! in `KapHandle`, `set_default_controls`/`validate_kap_type2_bounds`, and
//! `outside_r_and_t_bounds`).

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use crate::controls_io::{
    alloc_kap_handle_using_inlist, kap_init, set_default_controls,
    validate_kap_type2_bounds, KapDefState,
};
use crate::loader::KapCnData;
use crate::loader_ascii::{build_kapcn_section_bytes, parse_kapcn_fixed_f};
use crate::low_t::outside_r_and_t_bounds;
use crate::types::KapError;

struct ScratchDir(PathBuf);

impl ScratchDir {
    fn new(prefix: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "{prefix}_{}_{}",
            std::process::id(),
            crate::controls_io::MAX_KAP_HANDLES
        ));
        if dir.exists() {
            let _ = fs::remove_dir_all(&dir);
        }
        fs::create_dir_all(&dir).expect("create scratch dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn custom_elect_cond(
    _handle: i32,
    _zbar: f64,
    _log_rho: f64,
    _log_t: f64,
) -> (f64, f64, f64, i32) {
    (2.5, 0.125, -0.25, 0)
}

fn custom_compton(
    _handle: i32,
    _rho: f64,
    _t: f64,
    _lnfree_e: f64,
    _d_lnfree_e_dln_rho: f64,
    _d_lnfree_e_dln_t: f64,
    _eta: f64,
    _d_eta_dln_rho: f64,
    _d_eta_dln_t: f64,
) -> (f64, f64, f64, i32) {
    (0.4, 0.05, -0.1, 0)
}

fn custom_radiative(
    _handle: i32,
    _x: f64,
    _z: f64,
    _xc: f64,
    _xn: f64,
    _xo: f64,
    _xne: f64,
    _log_rho: f64,
    _log_t: f64,
) -> (f64, f64, f64, f64, f64, f64, i32) {
    (0.25, 0.75, 0.5, 3.0, 0.2, -0.4, 0)
}

#[test]
fn kapcn_fixed_width_descriptors_handle_abutting_and_implicit_decimals_1234() {
    let p = Path::new("kR_Z_test.data");
    assert_eq!(parse_kapcn_fixed_f("       ", 3, p, "blank").unwrap(), 0.0);
    assert_eq!(parse_kapcn_fixed_f("   1234", 3, p, "f7.3").unwrap(), 1.234);
    assert_eq!(parse_kapcn_fixed_f(" 3200", 3, p, "f5.3").unwrap(), 3.200);
    assert_eq!(
        parse_kapcn_fixed_f("  1000 ", 5, p, "f7.5").unwrap(),
        0.01000
    );
    assert_eq!(parse_kapcn_fixed_f("       15", 1, p, "f9.1").unwrap(), 1.5);
    assert_eq!(
        parse_kapcn_fixed_f("  -12.3", 3, p, "explicit_dot").unwrap(),
        -12.3
    );

    let tmp = ScratchDir::new("spyres_kapcn_1234");
    let zs = [
        ("0.04000", "kR_Z4E-2.data"),
        ("0.02000", "kR_Z2E-2.data"),
        ("0.01000", "kR_Z1E-2.data"),
        ("0.00800", "kR_Z8E-3.data"),
        ("0.00600", "kR_Z6E-3.data"),
        ("0.00500", "kR_Z5E-3.data"),
        ("0.00400", "kR_Z4E-3.data"),
        ("0.00300", "kR_Z3E-3.data"),
        ("0.00200", "kR_Z2E-3.data"),
        ("0.00100", "kR_Z1E-3.data"),
        ("0.00030", "kR_Z3E-4.data"),
        ("0.00010", "kR_Z1E-4.data"),
        ("0.00003", "kR_Z3E-5.data"),
        ("0.00001", "kR_Z1E-5.data"),
    ];
    let mut fcn = String::from(
        "Z            fC1      fC2      fC3      fC4      fC5      fC6      fC7      fN1      fN2      fN3\n",
    );
    for (z_tok, fname) in zs {
        // Test abutting/no-decimal `(f7.5, 10f9.1)` columns (`fC1` without `.`).
        let _ = writeln!(
            fcn,
            "{z_tok:>7}       10      1.2      1.5      1.8      2.0      2.2      3.0      1.0      1.2      1.5"
        );
        let mut content = String::new();
        for blk in 0..63 {
            // `kap/private/kapcn.f90:199`: `(5x, 17f7.3)` header
            content.push_str("log T");
            for c in 0..17 {
                let lr = -7.0 + 0.5 * (c as f64);
                let _ = write!(content, "{lr:7.3}");
            }
            content.push('\n');
            // `kap/private/kapcn.f90:201`: `(f5.3, 17f7.3)` rows, including abutting `-10.123-11.234` and no-dot `  -1234`!
            for r in 0..18 {
                if r == 0 {
                    // `3200` in f5.3 -> 3.200
                    content.push_str(" 3200");
                } else {
                    let lt = 3.20 + 0.05 * (r as f64);
                    let _ = write!(content, "{lt:5.3}");
                }
                if blk == 0 && r == 0 {
                    content.push_str("-10.123-11.234  -1234");
                    for _ in 3..17 {
                        content.push_str(" -2.000");
                    }
                } else {
                    for _ in 0..17 {
                        content.push_str(" -2.000");
                    }
                }
                content.push('\n');
            }
        }
        fs::write(tmp.path().join(fname), content).expect("write kapCN tbl");
    }
    fs::write(tmp.path().join("kR_Z_fCN.data"), fcn).expect("write fCN");

    let bytes = build_kapcn_section_bytes(tmp.path())
        .expect("parse fixed-width kapCN section");
    // Layout: u32 nz (=14), u32 nlr (=17), u32 nlt (=18), 17*f64 logRs, 18*f64 logTs,
    // first z_payload (reversed: Z=1e-5 first) -> f64 z + 7*f64 fC + 3*f64 fN + 63*17*18*i16
    let off_lt0 = 12 + 17 * 8;
    let lt0 =
        f64::from_le_bytes(bytes[off_lt0..off_lt0 + 8].try_into().unwrap());
    assert_eq!(lt0, 3.200);
    // Note: rows are reversed, so Z=1e-5 is first payload (at offset 12 + 17*8 + 18*8).
    let z0_off = 12 + (17 + 18) * 8;
    let fc0_off = z0_off + 8;
    let fc0 =
        f64::from_le_bytes(bytes[fc0_off..fc0_off + 8].try_into().unwrap());
    assert_eq!(fc0, 1.0);
    let grid0_off = z0_off + (1 + 7 + 3) * 8;
    let k0 =
        i16::from_le_bytes(bytes[grid0_off..grid0_off + 2].try_into().unwrap());
    let k1 = i16::from_le_bytes(
        bytes[grid0_off + 2..grid0_off + 4].try_into().unwrap(),
    );
    let k2 = i16::from_le_bytes(
        bytes[grid0_off + 4..grid0_off + 6].try_into().unwrap(),
    );
    assert_eq!((k0, k1, k2), (-10_123, -11_234, -1_234));
}

#[test]
fn kap_handle_wires_other_opacity_hooks_and_controls_validation() {
    let uninit = KapDefState::default();
    assert!(uninit
        .kap_get_elect_cond_opacity(1, 1.0, -4.0, 5.0)
        .is_err());

    let mut state = KapDefState::default();
    assert_eq!(kap_init(&mut state, false, ""), 0);

    let mut nml = set_default_controls();
    assert_eq!(nml.kap_file_prefix, "gs98");
    assert!(validate_kap_type2_bounds(0.75, 0.1, 0.001, 0.01).is_err());
    assert!(validate_kap_type2_bounds(0.1, 0.2, 0.001, 0.01).is_err());
    assert!(validate_kap_type2_bounds(0.2, 0.1, 0.02, 0.01).is_err());
    nml.use_type2_opacities = false;

    let h =
        alloc_kap_handle_using_inlist(&mut state, "").expect("alloc handle");
    state.handles[h - 1].cfg.use_type2_opacities = false;

    // Enabling `use_other_*` after `kap_setup_hooks` invokes `null_other_*_opacity` (`ierr = -1`).
    state.handles[h - 1].use_other_elect_cond_opacity = true;
    assert!(matches!(
        state.handles[h - 1]
            .combine_rad_with_conduction(-4.0, 5.0, 1.0, 2.0, 0.0, 0.0),
        Err(KapError::NumericalFailure(_))
    ));
    state.handles[h - 1].other_elect_cond_opacity = Some(custom_elect_cond);
    let (k_comb, _, _) = state.handles[h - 1]
        .combine_rad_with_conduction(-4.0, 5.0, 1.0, 2.0, 0.0, 0.0)
        .expect("custom elect cond hook");
    assert!((k_comb - (1.0 / (1.0 / 2.0 + 1.0 / 2.5))).abs() < 1e-14);

    // Custom Compton + custom Radiative bypass table I/O too when blend < 1 or > 0.
    state.handles[h - 1].use_other_radiative_opacity = true;
    assert!(matches!(
        state.handles[h - 1].get_kap_results(
            1.0, 0.7, 0.02, 0.0, 0.0, 0.0, 0.0, -4.0, 5.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0,
        ),
        Err(KapError::NumericalFailure(_))
    ));
    state.handles[h - 1].other_radiative_opacity = Some(custom_radiative);
    let out = state
        .kap_get(
            h,
            &[2, 7],
            &[0.7, 0.3],
            -4.0,
            5.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        )
        .expect(
            "custom radiative + custom elect cond via KapDefState::kap_get",
        );
    assert!((out.kap - (1.0 / (1.0 / 3.0 + 1.0 / 2.5))).abs() < 1e-13);

    state.handles[h - 1].use_other_compton_opacity = true;
    assert!(matches!(
        state.handles[h - 1].get_kap_results(
            1.0, 0.7, 0.02, 0.0, 0.0, 0.0, 0.0, -10.0, 9.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0,
        ),
        Err(KapError::NumericalFailure(_))
    ));
    state.handles[h - 1].other_compton_opacity = Some(custom_compton);
    let out_comp = state.handles[h - 1]
        .get_kap_results(
            1.0, 0.7, 0.02, 0.0, 0.0, 0.0, 0.0, -10.0, 9.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0,
        )
        .expect("custom compton hook");
    assert!((out_comp.kap - (1.0 / (1.0 / 0.4 + 1.0 / 2.5))).abs() < 1e-13);

    // Handle Compton query returns infallibly when initialized.
    let (kc, _, _) = state
        .kap_get_compton_opacity(
            h, 1.0e-6, 1.0e7, 0.0, 0.0, 0.0, -5.0, 0.0, 0.0,
        )
        .expect("kap_get_compton_opacity");
    assert!(kc > 0.0);

    // `outside_r_and_t_bounds` domain helper.
    let dummy_kcn = KapCnData {
        zs: vec![],
        xs: [0.5, 0.7, 0.8],
        log_rs: vec![-7.0, 1.0],
        log_ts: vec![3.2, 4.05],
        z_sets: vec![],
    };
    assert!(!outside_r_and_t_bounds(&dummy_kcn, -7.0, 3.2));
    assert!(outside_r_and_t_bounds(&dummy_kcn, -7.01, 3.2));
    assert!(outside_r_and_t_bounds(&dummy_kcn, 0.0, 4.06));
}
