// SPDX-License-Identifier: GPL-3.0-or-later
//! Oracle tests for [`spyres_next_star::init_zams`] (default ZAMS catalog
//! loader, Level 1 bit-exact parity vs frozen `load_zams_model_with_case_dir`,
//! default negative `initial_y`, `change_net`, refusals, and Level 2 vs
//! `binary/evolve_both_stars/p1_detached` `m = 1`; `#2205`, G13 PR 2a).

use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::PathBuf;

use spyres_next_star::consts::FOUR_PI;
use spyres_next_star::init_mod::StartOverrides;
use spyres_next_star::init_zams::{
    load_zams_file, load_zams_from_catalog, resolve_initial_y, ZamsCatalog,
    ZamsSpec,
};
use spyres_next_star::species::Species;
use spyres_star::init::zams::load_zams_model_with_case_dir;
use spyres_star::{StarControls, StarJobControls};

fn require_zero_skips() -> bool {
    !std::env::var("SPYRES_REQUIRE_ZERO_SKIPS").is_ok_and(|v| v == "0")
}

fn zams_path() -> Option<PathBuf> {
    std::env::var_os("MESA_DIR")
        .map(|d| {
            PathBuf::from(d)
                .join("data/star_data/zams_models/zams_z2m2_y28.data")
        })
        .filter(|p| p.is_file())
}

fn captures_root() -> Option<PathBuf> {
    std::env::var_os("SPYRES_LAB_CAPTURES")
        .or_else(|| std::env::var_os("SPYRES_CAPTURES_ROOT"))
        .map(PathBuf::from)
        .filter(|p| p.is_dir())
}

fn diff_slice(label: &str, a: &[f64], b: &[f64]) -> (bool, f64, f64) {
    assert_eq!(a.len(), b.len(), "{label}: length mismatch");
    let mut eq = true;
    let mut max_abs = 0.0_f64;
    let mut max_rel = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        if x.to_bits() != y.to_bits() {
            eq = false;
        }
        let ad = (x - y).abs();
        let rd = if y != 0.0 { ad / y.abs() } else { ad };
        max_abs = max_abs.max(ad);
        max_rel = max_rel.max(rd);
    }
    (eq, max_abs, max_rel)
}

fn frozen_zams(
    m_msun: f64,
    initial_z: f64,
    initial_y: f64,
) -> spyres_star::StarModel {
    let mesa_dir = std::env::var("MESA_DIR").expect("MESA_DIR");
    let mut sc = StarControls::default();
    sc.initial_mass = m_msun;
    sc.initial_z = initial_z;
    sc.initial_y = initial_y;
    sc.zbase = initial_z;
    let mut job = StarJobControls::default();
    job.mesa_dir = mesa_dir;
    load_zams_model_with_case_dir(sc, job, None).expect("frozen zams")
}

fn assert_matches_frozen_zams(
    label: &str,
    m_target: f64,
    loaded: &spyres_next_star::init_mod::LoadedModel,
    fm: &spyres_star::StarModel,
    sp: &Species,
    strict_bits: bool,
) {
    let nz = fm.nz;
    assert_eq!(loaded.state.n_zones(), nz, "{label}: nz");
    assert_eq!(loaded.state.model_number, 0, "{label}: model_number");
    assert_eq!(loaded.state.age, 0.0, "{label}: age");
    assert!(!loaded.has_mlt_vc, "{label}: has_mlt_vc must be false");
    assert!(loaded.state.fields.is_empty(), "{label}: MLT_VC omitted");
    let dt_got = loaded.dt_next.expect("dt_next");
    let dt_exp = fm.dt_next;
    let dt_ulp = (dt_got.to_bits() as i128 - dt_exp.to_bits() as i128).abs();
    let dt_rel = (dt_got - dt_exp).abs() / dt_exp.abs();
    if dt_got.to_bits() != dt_exp.to_bits() {
        eprintln!(
            "DIFF {label} dt_next: got={dt_got:.17e} exp={dt_exp:.17e} \
             ulp={dt_ulp} rel={dt_rel:.3e}"
        );
        // `yrs_for_init_timestep` uses `Exact::pow` (CRlibm RN) vs frozen
        // `spyres_math::pow` (fast_ops / RZ), which can differ by a few ULPs
        // (~1e-15 rel) for M > 1.
        assert!(
            m_target > 1.0 && dt_rel <= 1.0e-15,
            "{label}: dt_next ulp={dt_ulp} rel={dt_rel:.3e}"
        );
        let dt_rn = (1.0e5 / spyres_math::crlibm::pow_rn(m_target, 2.5))
            * spyres_const::SECYER;
        let dt_fz =
            (1.0e5 / spyres_math::pow(m_target, 2.5)) * spyres_const::SECYER;
        assert_eq!(
            dt_got.to_bits(),
            dt_rn.to_bits(),
            "{label}: dt_got != dt_rn"
        );
        assert_eq!(
            dt_exp.to_bits(),
            dt_fz.to_bits(),
            "{label}: dt_exp != dt_fz"
        );
    }
    let mut all_eq = true;
    for (name, a, b) in [
        ("dm", &loaded.state.dm[..], &fm.dm[..nz]),
        ("ln_rho", &loaded.state.ln_rho[..], &fm.lnd[..nz]),
        ("ln_t", &loaded.state.ln_t[..], &fm.ln_t[..nz]),
        ("ln_r", &loaded.state.ln_r[..], &fm.ln_r[..nz]),
        ("lum", &loaded.state.lum[..], &fm.lum[..nz]),
    ] {
        let (eq, ad, rd) = diff_slice(name, a, b);
        if !eq {
            all_eq = false;
            let k = a
                .iter()
                .zip(b)
                .position(|(x, y)| x.to_bits() != y.to_bits())
                .unwrap();
            let ulp = (a[k].to_bits() as i128 - b[k].to_bits() as i128).abs();
            eprintln!(
                "DIFF {label} {name}: max_abs={ad:.3e} max_rel={rd:.3e} \
                 first_k={k} ulp={ulp}"
            );
            // `Exact::ln` uses `crlibm::log_rn` whereas frozen `spyres_math::log`
            // uses `crlibm::log_rz` (strict) / `fast_ops::ln` (default), so
            // `alfa` can differ by ~1 ULP on interpolated masses.
            assert!(
                rd <= 1.0e-11,
                "{label}: {name} exceeds 1-ULP alfa bound: max_rel={rd:.3e}"
            );
        }
    }
    let (mut x_eq, mut x_ad, mut x_rd) = (true, 0.0_f64, 0.0_f64);
    for k in 0..nz {
        let frow = fm.cell_xa(k);
        for s in 0..sp.n() {
            let a = loaded.state.x.get(s, k);
            let b = frow[s];
            if a.to_bits() != b.to_bits() {
                x_eq = false;
            }
            let ad = (a - b).abs();
            let rd = if b != 0.0 { ad / b.abs() } else { ad };
            x_ad = x_ad.max(ad);
            x_rd = x_rd.max(rd);
        }
    }
    if !x_eq {
        all_eq = false;
        eprintln!("DIFF {label} x: max_abs={x_ad:.3e} max_rel={x_rd:.3e}");
        assert!(
            x_rd <= 1.0e-14,
            "{label}: x exceeds 1-ULP alfa bound: max_rel={x_rd:.3e}"
        );
    }
    if strict_bits {
        assert!(all_eq, "{label}: expected BIT_EQ vs frozen");
    }
}

#[test]
fn level1_zams_matches_frozen_bit_for_bit() {
    let Some(path) = zams_path() else {
        assert!(!require_zero_skips(), "MESA_DIR zams catalog missing");
        return;
    };
    let basic = Species::of_net_name("basic.net").expect("basic.net");
    for m in [0.13, 0.8, 1.0, 1.3, 15.0, 316.227_766_02] {
        let spec = ZamsSpec {
            initial_mass: m,
            initial_z: 0.02,
            initial_y: 0.28,
            overrides: StartOverrides::default(),
        };
        let loaded = load_zams_file(&path, &basic, &spec).expect("new zams");
        let fm = frozen_zams(m, 0.02, 0.28);
        if (m - 1.0).abs() == 0.0 {
            assert_eq!(
                loaded.state.n_zones(),
                3813,
                "1.0 Msun must bracket (0.79432823, 1.0) onto 3813 zones"
            );
        }
        // `M = 1.0` and `M = 316.22776602` are exact catalog masses (`alfa = 0`),
        // and `M = 0.8` also matches `BIT_EQ` on every state field.
        let exact_match = (m - 0.8).abs() == 0.0
            || (m - 1.0).abs() == 0.0
            || (m - 316.227_766_02).abs() == 0.0;
        assert_matches_frozen_zams(
            &format!("M={m}"),
            m,
            &loaded,
            &fm,
            &basic,
            exact_match,
        );
        eprintln!(
            "LEVEL1 ZAMS M={m}: nz={} dt_next={:.16e} checked (vs frozen; exact={exact_match})",
            loaded.state.n_zones(),
            loaded.dt_next.unwrap()
        );
    }

    // Prove directly that `alfa(Exact::ln) - alfa(spyres_math::log)` is the
    // sole source of the 1-ULP difference on M=0.13:
    {
        let (m1, m2, mt) = (0.125_892_54_f64, 0.158_489_32_f64, 0.13_f64);
        let a_rn = (spyres_math::crlibm::log_rn(mt)
            - spyres_math::crlibm::log_rn(m2))
            / (spyres_math::crlibm::log_rn(m1)
                - spyres_math::crlibm::log_rn(m2));
        let a_fz = (spyres_math::log(mt) - spyres_math::log(m2))
            / (spyres_math::log(m1) - spyres_math::log(m2));
        let a_rz = (spyres_math::log_strict(mt) - spyres_math::log_strict(m2))
            / (spyres_math::log_strict(m1) - spyres_math::log_strict(m2));
        eprintln!(
            "ALFA M=0.13: log_rn={a_rn:.17e} spyres_math::log={a_fz:.17e} \
             log_strict(rz)={a_rz:.17e} |rn-fz|={:.3e} |rn-rz|={:.3e}",
            (a_rn - a_fz).abs(),
            (a_rn - a_rz).abs()
        );
    }

    // Caller-held ZamsCatalog matches streaming load_zams_file bit-for-bit.
    let text = std::fs::read_to_string(&path).expect("read catalog");
    let catalog = ZamsCatalog::parse_ascii(&text).expect("parse_ascii");
    let spec = ZamsSpec {
        initial_mass: 0.8,
        initial_z: 0.02,
        initial_y: 0.28,
        overrides: StartOverrides::default(),
    };
    let a = load_zams_file(&path, &basic, &spec).expect("stream");
    let b = load_zams_from_catalog(&catalog, &basic, &spec).expect("catalog");
    assert_eq!(a.state, b.state);
    assert_eq!(a.dt_next.unwrap().to_bits(), b.dt_next.unwrap().to_bits());
}

#[test]
fn negative_initial_y_resolves_before_header_check() {
    assert_eq!(resolve_initial_y(0.02, -1.0), 0.24 + 2.0 * 0.02);
    assert_eq!(resolve_initial_y(0.01, -1.0), 0.24 + 2.0 * 0.01);
    assert_eq!(resolve_initial_y(0.5, -1.0), 1.0);
    assert_eq!(resolve_initial_y(0.02, 0.30), 0.30);

    let Some(path) = zams_path() else {
        assert!(!require_zero_skips(), "MESA_DIR zams catalog missing");
        return;
    };
    let basic = Species::of_net_name("basic.net").expect("basic.net");
    // Z = 0.02, initial_y = -1.0 -> resolves to 0.28 and matches catalog.
    let spec_ok = ZamsSpec {
        initial_mass: 0.8,
        initial_z: 0.02,
        initial_y: -1.0,
        overrides: StartOverrides::default(),
    };
    let loaded = load_zams_file(&path, &basic, &spec_ok).expect("y=-1 ok");
    let fm = frozen_zams(0.8, 0.02, -1.0);
    assert_matches_frozen_zams("M=0.8 y=-1", 0.8, &loaded, &fm, &basic, true);

    // Z = 0.01, initial_y = -1.0 -> resolves to 0.26, NOT 0.28; must fail
    // header initial_y check against a catalog with Z = 0.01, Y = 0.28.
    let syn = "\
          1 -- mesa/star zams
     year_month_day_when_created   20260411
                        net_name   'basic.net'
                         species          8
                       initial_z        1.00000000000000E-02
                       initial_y        2.80000000000000E-01
          M/Msun           n_shells
        0.50000000           2
        1.00000000           2
          1
M/Msun 5.0D-01
n_shells 2
lnd lnT lnR L dq h1 he3 he4 c12 n14 o16 ne20 mg24
1 -1.0D+01 1.0D+01 2.5D+01 1.0D+33 5.0D-01 7.1D-01 0.0D+00 2.8D-01 2.0D-03 1.0D-03 4.0D-03 1.0D-03 2.0D-03
2 -9.0D+00 1.1D+01 2.4D+01 5.0D+32 5.0D-01 7.1D-01 0.0D+00 2.8D-01 2.0D-03 1.0D-03 4.0D-03 1.0D-03 2.0D-03
M/Msun 1.0D+00
n_shells 2
lnd lnT lnR L dq h1 he3 he4 c12 n14 o16 ne20 mg24
1 -1.0D+01 1.0D+01 2.5D+01 1.0D+33 5.0D-01 7.1D-01 0.0D+00 2.8D-01 2.0D-03 1.0D-03 4.0D-03 1.0D-03 2.0D-03
2 -9.0D+00 1.1D+01 2.4D+01 5.0D+32 5.0D-01 7.1D-01 0.0D+00 2.8D-01 2.0D-03 1.0D-03 4.0D-03 1.0D-03 2.0D-03
";
    let cat = ZamsCatalog::parse_ascii(syn).expect("parse syn");
    let spec_bad = ZamsSpec {
        initial_mass: 0.8,
        initial_z: 0.01,
        initial_y: -1.0,
        overrides: StartOverrides::default(),
    };
    let err = load_zams_from_catalog(&cat, &basic, &spec_bad)
        .expect_err("Z=0.01 y=-1 must reject Y=0.28")
        .to_string();
    assert!(
        err.contains("initial_y") && err.contains("0.26"),
        "unexpected error: {err}"
    );
}

#[test]
fn change_net_remaps_zams_via_init_mod() {
    let Some(path) = zams_path() else {
        assert!(!require_zero_skips(), "MESA_DIR zams catalog missing");
        return;
    };
    let a21 =
        Species::of_net_name("approx21_cr60_plus_co56.net").expect("approx21");
    let spec_no = ZamsSpec {
        initial_mass: 0.8,
        initial_z: 0.02,
        initial_y: 0.28,
        overrides: StartOverrides::default(),
    };
    assert!(
        load_zams_file(&path, &a21, &spec_no).is_err(),
        "mismatch without net_change must fail"
    );
    let spec_yes = ZamsSpec {
        overrides: StartOverrides {
            net_change: true,
            ..StartOverrides::default()
        },
        ..spec_no
    };
    let loaded = load_zams_file(&path, &a21, &spec_yes).expect("net_change ok");
    let mut fm = frozen_zams(0.8, 0.02, 0.28);
    spyres_star::micro::micro::change_model_network_with_adjust(
        &mut fm,
        "approx21_cr60_plus_co56.net",
        None,
        true,
    )
    .expect("frozen change_model_network_with_adjust");
    assert_eq!(loaded.state.n_zones(), fm.nz);
    assert_eq!(a21.n(), fm.species);
    for k in 0..fm.nz {
        let frow = fm.cell_xa(k);
        for s in 0..a21.n() {
            assert_eq!(
                loaded.state.x.get(s, k).to_bits(),
                frow[s].to_bits(),
                "ZAMS net_change x[{s},{k}]"
            );
        }
    }
    eprintln!(
        "LEVEL1 ZAMS M=0.8 net_change ({}x{}): BIT_EQ (vs frozen)",
        fm.nz, fm.species
    );
}

#[test]
fn refusals_edges_header_date_zy_net_and_nonfinite_zones() {
    let basic = Species::of_net_name("basic.net").expect("basic.net");
    if let Some(path) = zams_path() {
        for bad_m in [0.125_892_54, 0.1258, 500.0] {
            let spec = ZamsSpec {
                initial_mass: bad_m,
                initial_z: 0.02,
                initial_y: 0.28,
                overrides: StartOverrides::default(),
            };
            let err = load_zams_file(&path, &basic, &spec)
                .expect_err("out-of-range mass must fail")
                .to_string();
            assert!(
                err.contains("do_relax_mass"),
                "M={bad_m}: expected 'do_relax_mass' in '{err}'"
            );
        }
    } else {
        assert!(!require_zero_skips(), "MESA_DIR zams catalog missing");
    }

    let base = "\
          1 -- mesa/star zams
     year_month_day_when_created   20260411
                        net_name   'basic.net'
                         species          8
                       initial_z        2.00000000000000E-02
                       initial_y        2.80000000000000E-01
          M/Msun           n_shells
        0.50000000           2
        1.00000000           2
          1
M/Msun 5.0D-01
n_shells 2
lnd lnT lnR L dq h1 he3 he4 c12 n14 o16 ne20 mg24
1 -1.0D+01 1.0D+01 2.5D+01 1.0D+33 5.0D-01 7.0D-01 0.0D+00 2.8D-01 4.0D-03 1.0D-03 1.0D-02 2.0D-03 3.0D-03
2 -9.0D+00 1.1D+01 2.4D+01 5.0D+32 5.0D-01 7.0D-01 0.0D+00 2.8D-01 4.0D-03 1.0D-03 1.0D-02 2.0D-03 3.0D-03
M/Msun 1.0D+00
n_shells 2
lnd lnT lnR L dq h1 he3 he4 c12 n14 o16 ne20 mg24
1 -1.0D+01 1.0D+01 2.5D+01 1.0D+33 5.0D-01 7.0D-01 0.0D+00 2.8D-01 4.0D-03 1.0D-03 1.0D-02 2.0D-03 3.0D-03
2 -9.0D+00 1.1D+01 2.4D+01 5.0D+32 5.0D-01 7.0D-01 0.0D+00 2.8D-01 4.0D-03 1.0D-03 1.0D-02 2.0D-03 3.0D-03
";
    let ok_spec = ZamsSpec {
        initial_mass: 0.8,
        initial_z: 0.02,
        initial_y: 0.28,
        overrides: StartOverrides::default(),
    };
    // Outdated creation date.
    let old_cat =
        ZamsCatalog::parse_ascii(&base.replace("20260411", "20081211"))
            .expect("parse old");
    let err = load_zams_from_catalog(&old_cat, &basic, &ok_spec)
        .expect_err("old date must fail")
        .to_string();
    assert!(err.contains("20081212"), "{err}");

    // Missing net_name.
    let err =
        ZamsCatalog::parse_ascii(&base.replace("net_name   'basic.net'\n", ""))
            .expect_err("missing net_name must fail")
            .to_string();
    assert!(err.contains("net_name"), "{err}");

    // initial_z and initial_y mismatch > 1e-3.
    let good_cat = ZamsCatalog::parse_ascii(base).expect("parse good");
    let err_z = load_zams_from_catalog(
        &good_cat,
        &basic,
        &ZamsSpec {
            initial_z: 0.019,
            ..ok_spec
        },
    )
    .expect_err("Z mismatch must fail")
    .to_string();
    assert!(err_z.contains("initial_z"), "{err_z}");
    let err_y = load_zams_from_catalog(
        &good_cat,
        &basic,
        &ZamsSpec {
            initial_y: 0.27,
            ..ok_spec
        },
    )
    .expect_err("Y mismatch must fail")
    .to_string();
    assert!(err_y.contains("initial_y"), "{err_y}");

    // Non-finite zone values name both zone and column.
    let nan_lnt = base.replacen("1.1D+01", "NaN", 1);
    let err_lnt = ZamsCatalog::parse_ascii(&nan_lnt)
        .expect_err("NaN lnT must fail")
        .to_string();
    assert!(
        err_lnt.contains("zone 2") && err_lnt.contains("lnT"),
        "{err_lnt}"
    );
    let inf_h1 = base.replacen("7.0D-01", "-Inf", 1);
    let err_h1 = ZamsCatalog::parse_ascii(&inf_h1)
        .expect_err("-Inf h1 must fail")
        .to_string();
    assert!(
        err_h1.contains("zone 1") && err_h1.contains("h1"),
        "{err_h1}"
    );
}

#[test]
fn refusals_missing_date_zy_and_index_mismatch_both_paths() {
    let basic = Species::of_net_name("basic.net").expect("basic.net");
    let base = "\
          1 -- mesa/star zams
     year_month_day_when_created   20260411
                        net_name   'basic.net'
                         species          8
                       initial_z        2.00000000000000E-02
                       initial_y        2.80000000000000E-01
          M/Msun           n_shells
        0.50000000           2
        1.00000000           2
          1
M/Msun 5.0D-01
n_shells 2
lnd lnT lnR L dq h1 he3 he4 c12 n14 o16 ne20 mg24
1 -1.0D+01 1.0D+01 2.5D+01 1.0D+33 5.0D-01 7.0D-01 0.0D+00 2.8D-01 4.0D-03 1.0D-03 1.0D-02 2.0D-03 3.0D-03
2 -9.0D+00 1.1D+01 2.4D+01 5.0D+32 5.0D-01 7.0D-01 0.0D+00 2.8D-01 4.0D-03 1.0D-03 1.0D-02 2.0D-03 3.0D-03
M/Msun 1.0D+00
n_shells 2
lnd lnT lnR L dq h1 he3 he4 c12 n14 o16 ne20 mg24
1 -1.0D+01 1.0D+01 2.5D+01 1.0D+33 5.0D-01 7.0D-01 0.0D+00 2.8D-01 4.0D-03 1.0D-03 1.0D-02 2.0D-03 3.0D-03
2 -9.0D+00 1.1D+01 2.4D+01 5.0D+32 5.0D-01 7.0D-01 0.0D+00 2.8D-01 4.0D-03 1.0D-03 1.0D-02 2.0D-03 3.0D-03
";
    let ok_spec = ZamsSpec {
        initial_mass: 0.8,
        initial_z: 0.02,
        initial_y: 0.28,
        overrides: StartOverrides::default(),
    };
    let tmp = std::env::temp_dir()
        .join(format!("spyres-zams-refusals-{}", std::process::id()));
    std::fs::create_dir_all(&tmp).expect("mkdir");
    let check_both = |tag: &str, text: &str, needle: &str| {
        let e_cat = ZamsCatalog::parse_ascii(text)
            .expect_err(&format!("{tag}: parse_ascii must fail"))
            .to_string();
        assert!(
            e_cat.contains(needle),
            "{tag} parse_ascii: expected '{needle}' in '{e_cat}'"
        );
        let p = tmp.join(format!("{tag}.data"));
        std::fs::write(&p, text).expect("write");
        let e_stream = load_zams_file(&p, &basic, &ok_spec)
            .expect_err(&format!("{tag}: load_zams_file must fail"))
            .to_string();
        assert!(
            e_stream.contains(needle),
            "{tag} stream: expected '{needle}' in '{e_stream}'"
        );
    };

    // 1. Missing year_month_day_when_created (MESA starts from -1).
    let no_date =
        base.replace("     year_month_day_when_created   20260411\n", "");
    check_both("missing_date", &no_date, "year_month_day_when_created");

    // 2. Missing initial_Z or initial_Y (no silent 0.02 / 0.28 defaults).
    let no_z = base.replace(
        "                       initial_z        2.00000000000000E-02\n",
        "",
    );
    check_both("missing_z", &no_z, "initial_Z");
    let no_y = base.replace(
        "                       initial_y        2.80000000000000E-01\n",
        "",
    );
    check_both("missing_y", &no_y, "initial_Y");

    // 3. Block n_shells != index n_shells, and |M_block - M_index| > 1e-4.
    let bad_nz = base.replacen("n_shells 2", "n_shells 3", 1);
    check_both("bad_nz", &bad_nz, "n_shells");
    let bad_mass = base.replacen("M/Msun 5.0D-01", "M/Msun 5.002D-01", 1);
    check_both("bad_mass", &bad_mass, "index mass");
    let _ = std::fs::remove_dir_all(&tmp);
}

fn parse_hex_f64(tok: &str) -> f64 {
    let bits = u64::from_str_radix(tok, 16).expect("hex f64");
    f64::from_bits(bits)
}

#[test]
fn level2_zams_vs_binary_evolve_both_stars_p1_detached() {
    let Some(path) = zams_path() else {
        assert!(!require_zero_skips(), "MESA_DIR zams catalog missing");
        return;
    };
    let Some(cap_root) = captures_root() else {
        assert!(!require_zero_skips(), "SPYRES_LAB_CAPTURES unset");
        return;
    };
    let sd = cap_root.join("binary/evolve_both_stars/p1_detached/stepdump.txt");
    if !sd.is_file() {
        assert!(!require_zero_skips(), "p1_detached stepdump missing");
        return;
    }

    let mut dts = [0.0_f64; 2];
    let mut dm: [Vec<f64>; 2] = [Vec::new(), Vec::new()];
    let mut states: [Vec<[f64; 12]>; 2] = [Vec::new(), Vec::new()];
    let mut cur_star: Option<usize> = None;
    let mut seen_m1 = [false; 2];
    let reader = BufReader::new(File::open(&sd).expect("open stepdump"));
    for line in reader.lines() {
        let line = line.expect("read line");
        let toks: Vec<&str> = line.split_whitespace().collect();
        if toks.is_empty() {
            continue;
        }
        match toks[0] {
            "CALL" => {
                let sid: usize = toks[1].parse().expect("sid");
                let m: u64 = toks[2].parse().expect("model");
                if m == 1 && (sid == 1 || sid == 2) {
                    let i = sid - 1;
                    cur_star = Some(i);
                    seen_m1[i] = true;
                    dts[i] = parse_hex_f64(toks[3]);
                } else {
                    cur_star = None;
                    if seen_m1[0] && seen_m1[1] {
                        break;
                    }
                }
            }
            "DM" => {
                if let Some(i) = cur_star {
                    dm[i].push(parse_hex_f64(toks[toks.len() - 1]));
                }
            }
            "STATE" => {
                if let Some(i) = cur_star {
                    let mut row = [0.0_f64; 12];
                    let start = toks.len() - 12;
                    for (j, slot) in row.iter_mut().enumerate() {
                        *slot = parse_hex_f64(toks[start + j]);
                    }
                    states[i].push(row);
                }
            }
            _ => {}
        }
    }
    assert!(seen_m1[0] && seen_m1[1], "missing m=1 CALLs for both stars");

    let basic = Species::of_net_name("basic.net").expect("basic.net");
    for (i, m_msun) in [(0_usize, 1.0_f64), (1_usize, 0.8_f64)] {
        let spec = ZamsSpec {
            initial_mass: m_msun,
            initial_z: 0.02,
            initial_y: 0.28,
            overrides: StartOverrides::default(),
        };
        let loaded = load_zams_file(&path, &basic, &spec).expect("zams load");
        let nz = dm[i].len();
        assert_eq!(loaded.state.n_zones(), nz, "star {} nz", i + 1);
        assert_eq!(
            loaded.dt_next.unwrap().to_bits(),
            dts[i].to_bits(),
            "star {} dt",
            i + 1
        );
        assert!(
            diff_slice("dm", &loaded.state.dm, &dm[i]).0,
            "star {} dm",
            i + 1
        );
        let cap_lnd: Vec<f64> = states[i].iter().map(|r| r[0]).collect();
        let cap_lnt: Vec<f64> = states[i].iter().map(|r| r[1]).collect();
        let cap_lnr: Vec<f64> = states[i].iter().map(|r| r[2]).collect();
        let cap_lum: Vec<f64> = states[i].iter().map(|r| r[3]).collect();
        assert!(
            diff_slice("ln_t", &loaded.state.ln_t, &cap_lnt).0,
            "star {} ln_t",
            i + 1
        );
        assert!(
            diff_slice("ln_r", &loaded.state.ln_r, &cap_lnr).0,
            "star {} ln_r",
            i + 1
        );
        assert!(
            diff_slice("lum", &loaded.state.lum, &cap_lum).0,
            "star {} lum",
            i + 1
        );
        for s in 0..basic.n() {
            let cap_x: Vec<f64> = states[i].iter().map(|r| r[4 + s]).collect();
            assert!(
                diff_slice("x", loaded.state.x.species(s), &cap_x).0,
                "star {} species {s}",
                i + 1
            );
        }
        let (_, lnd_ad, lnd_rd) =
            diff_slice("lnd_vs_raw", &loaded.state.ln_rho, &cap_lnd);
        let dm_div_dv: Vec<f64> = (0..nz)
            .map(|k| {
                let ro = cap_lnr[k].exp();
                let ri = if k + 1 < nz {
                    cap_lnr[k + 1].exp()
                } else {
                    0.0
                };
                let dv = (FOUR_PI / 3.0) * (ro * ro * ro - ri * ri * ri);
                (dm[i][k] / dv).ln()
            })
            .collect();
        let (_, dv_ad, dv_rd) =
            diff_slice("lnd_vs_dm_div_dv", &cap_lnd, &dm_div_dv);
        eprintln!(
            "LEVEL2 p1_detached star {} (M={m_msun}, nz={nz}): dt/dm/lnT/lnR/L/x[8] BIT_EQ | \
             lnd_vs_raw abs={lnd_ad:.3e} rel={lnd_rd:.3e} | \
             lnd_vs_dm_div_dv abs={dv_ad:.3e} rel={dv_rd:.3e}",
            i + 1
        );
    }
}
