// SPDX-License-Identifier: LGPL-3.0-or-later
//! Bit-exact MESA `26.4.1` `libinterp_2d.a` oracle verification for `zonfind_db`,
//! exact-knot selection, uniform index rounding, `bipm`, and Akima
//! single-point/distinct-cell (`#1255`).

#![forbid(unsafe_code)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::excessive_precision,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::unreadable_literal
)]

use std::collections::BTreeMap;

use spyres_interp2d::{
    herm2xy_db, herm2xy_prevalidated_db, interp_evbicub_db,
    interp_evbicub_mask_db, interp_evbicub_prevalidated_db, interp_evbipm_db,
    interp_mkbicub_db, interp_mkbipm_db, interp_rgbi3p_db, interp_rgsf3p_db,
    zonfind_db, BicubicBc, Interp2dError,
};
use spyres_math::{exp, pow2, sin, with_numerics_mode, NumericsMode};

const ZONFIND_ORACLES_TSV: &str = include_str!(
    "../../../../benchmarks/fortran_mesa/interp2d_zonfind_oracles/mesa_26_4_1_interp2d_zonfind_oracles.tsv"
);

#[derive(Debug, Clone)]
struct OracleGroup {
    section: String,
    label: String,
    xget: f64,
    yget: f64,
    outputs: BTreeMap<String, u64>,
}

fn parse_hex_bits(raw: &str) -> u64 {
    let trimmed = raw
        .trim()
        .strip_prefix("0x")
        .or_else(|| raw.trim().strip_prefix("0X"))
        .unwrap_or_else(|| {
            panic!("expected 0x-prefixed hex bits, got {raw:?}")
        });
    u64::from_str_radix(trimmed, 16)
        .unwrap_or_else(|e| panic!("invalid hex bits {raw:?}: {e}"))
}

fn signed_magnitude(bits: u64) -> i128 {
    if (bits >> 63) != 0 {
        -i128::from(bits ^ (1_u64 << 63))
    } else {
        i128::from(bits)
    }
}

fn ulp_distance(actual: f64, expected_bits: u64) -> u64 {
    let expected = f64::from_bits(expected_bits);
    if actual.is_nan() || expected.is_nan() {
        return if actual.is_nan() && expected.is_nan() {
            0
        } else {
            u64::MAX
        };
    }
    let a = signed_magnitude(actual.to_bits());
    let b = signed_magnitude(expected_bits);
    u64::try_from((a - b).unsigned_abs()).unwrap_or(u64::MAX)
}

fn assert_bits_zero_ulp(ctx: &str, actual: f64, expected_bits: u64) {
    let actual_bits = actual.to_bits();
    let ulps = ulp_distance(actual, expected_bits);
    assert_eq!(
        actual_bits,
        expected_bits,
        "{ctx}: got={actual:.17e} (0x{actual_bits:016x}) exp={:.17e} (0x{expected_bits:016x}) ulps={ulps}",
        f64::from_bits(expected_bits)
    );
}

fn load_oracle_groups() -> Vec<OracleGroup> {
    let mut order: Vec<(String, String)> = Vec::new();
    let mut map: BTreeMap<(String, String), OracleGroup> = BTreeMap::new();
    let mut row_count = 0usize;
    for line in ZONFIND_ORACLES_TSV.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty()
            || trimmed.starts_with('#')
            || trimmed.starts_with("row_id\t")
        {
            continue;
        }
        row_count += 1;
        let cols: Vec<&str> = line.split('\t').collect();
        assert_eq!(cols.len(), 8, "unexpected column count in TSV: {line:?}");
        let section = cols[1].trim().to_string();
        let label = cols[2].trim().to_string();
        let xget = f64::from_bits(parse_hex_bits(cols[3]));
        let yget = f64::from_bits(parse_hex_bits(cols[4]));
        let out_name = cols[5].trim().to_string();
        let bits = parse_hex_bits(cols[6]);
        let key = (section.clone(), label.clone());
        let entry = map.entry(key.clone()).or_insert_with(|| {
            order.push(key);
            OracleGroup {
                section,
                label,
                xget,
                yget,
                outputs: BTreeMap::new(),
            }
        });
        assert!(
            entry.outputs.insert(out_name, bits).is_none(),
            "duplicate output key in {}/{}",
            entry.section,
            entry.label
        );
    }
    assert_eq!(
        row_count, 698,
        "unexpected interp2d_zonfind oracle row count"
    );
    order
        .into_iter()
        .map(|k| map.remove(&k).expect("group present"))
        .collect()
}

fn nonunif_setup() -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let x = vec![-1.0_f64, -0.5, 0.0, 0.7, 1.8, 3.5];
    let y = vec![
        100.0_f64, 200.0, 350.0, 500.0, 800.0, 1200.0, 2000.0, 5000.0,
    ];
    let nx = x.len();
    let ny = y.len();
    let mut z = vec![0.0_f64; nx * ny];
    for i in 0..nx {
        for j in 0..ny {
            z[i * ny + j] = sin(x[i]) * exp(-y[j] / 2000.0)
                + 0.01 * x[i] * pow2(y[j] / 1000.0);
        }
    }
    (x, y, z)
}

fn atm82_setup() -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let ng = 13usize;
    let nt = 82usize;
    let x: Vec<f64> = (0..ng).map(|i| -0.5 + 0.5 * (i as f64)).collect();
    let mut y = Vec::with_capacity(nt);
    for j in 0..21_i32 {
        y.push(2000.0 + 250.0 * f64::from(j));
    }
    for j in 21..51_i32 {
        y.push(7500.0 + 500.0 * f64::from(j - 21));
    }
    for j in 51..nt {
        y.push(23000.0 + 900.0 * ((j - 51) as f64));
    }
    let mut z = vec![0.0_f64; ng * nt];
    for i in 0..ng {
        for j in 0..nt {
            z[i * nt + j] =
                exp(0.4 * x[i]) * pow2(1000.0 / y[j]) + 2.5 * (y[j] / 5500.0);
        }
    }
    (x, y, z)
}

fn uniform10_setup() -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = 10usize;
    let x: Vec<f64> = (0..n).map(|i| 0.1 * (i as f64)).collect();
    let y = x.clone();
    let mut z = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..n {
            z[i * n + j] = spyres_math::pow3(x[i] + 0.2)
                + 0.7 * spyres_math::pow4(y[j] - 0.1)
                + 0.3 * sin(3.0 * x[i]) * spyres_math::cos(2.0 * y[j]);
        }
    }
    (x, y, z)
}

#[test]
fn test_all_698_interp2d_zonfind_and_knot_oracles() {
    let groups = load_oracle_groups();

    with_numerics_mode(NumericsMode::Strict, || {
        let (x_nu, y_nu, z_nu) = nonunif_setup();
        let (c_nu, ilinx_nu, iliny_nu) = interp_mkbicub_db(
            &x_nu,
            &y_nu,
            &z_nu,
            BicubicBc::NotAKnot,
            &[],
            BicubicBc::NotAKnot,
            &[],
            BicubicBc::NotAKnot,
            &[],
            BicubicBc::NotAKnot,
            &[],
        )
        .expect("non-uniform mkbicub");
        assert!(!ilinx_nu && !iliny_nu);
        let bipm_nu =
            interp_mkbipm_db(&x_nu, &y_nu, &z_nu).expect("nonunif mkbipm");

        let (x_atm, y_atm, z_atm) = atm82_setup();
        let (c_atm, ilinx_atm, iliny_atm) = interp_mkbicub_db(
            &x_atm,
            &y_atm,
            &z_atm,
            BicubicBc::NotAKnot,
            &[],
            BicubicBc::NotAKnot,
            &[],
            BicubicBc::NotAKnot,
            &[],
            BicubicBc::NotAKnot,
            &[],
        )
        .expect("atm82 mkbicub");
        assert!(ilinx_atm && !iliny_atm);

        let (x_u10, y_u10, z_u10) = uniform10_setup();
        let (c_u10, ilinx_u10, iliny_u10) = interp_mkbicub_db(
            &x_u10,
            &y_u10,
            &z_u10,
            BicubicBc::NotAKnot,
            &[],
            BicubicBc::NotAKnot,
            &[],
            BicubicBc::NotAKnot,
            &[],
            BicubicBc::NotAKnot,
            &[],
        )
        .expect("u10 mkbicub");
        assert!(ilinx_u10 && iliny_u10);

        let xd_ak: Vec<f64> = (0..9_i32).map(f64::from).collect();
        let yd_ak: Vec<f64> = (0..11_i32).map(f64::from).collect();
        let mut zd_ak = vec![0.0_f64; 9 * 11];
        for i in 0..9 {
            for j in 0..11 {
                zd_ak[i * 11 + j] = sin(0.7 * xd_ak[i])
                    + 0.3 * spyres_math::pow3(yd_ak[j])
                    - 1.2 * xd_ak[i] * yd_ak[j];
            }
        }
        let xs_ak = [0.0_f64, 1.5, 3.5, 5.5, 8.0];
        let ys_ak = [0.5_f64, 2.5, 5.5, 10.0];
        let z_ak_surf =
            interp_rgsf3p_db(&xd_ak, &yd_ak, &zd_ak, &xs_ak, &ys_ak)
                .expect("akima surf");

        for g in &groups {
            let ctx = format!("{}/{}", g.section, g.label);
            match g.section.as_str() {
                "zonfind_x" => {
                    assert_eq!(g.outputs.len(), 1, "{ctx}: unexpected keys");
                    let (ix, _, _, _, _, _, _, _) = herm2xy_db(
                        g.xget, y_nu[0], &x_nu, &y_nu, ilinx_nu, iliny_nu,
                    )
                    .expect("zonfind_x");
                    let direct_ix = zonfind_db(&x_nu, g.xget);
                    assert_eq!(direct_ix, ix);
                    assert_bits_zero_ulp(&ctx, ix as f64, g.outputs["cell_0"]);
                    assert_bits_zero_ulp(
                        &format!("{ctx}.zonfind_db"),
                        direct_ix as f64,
                        g.outputs["cell_0"],
                    );
                }
                "zonfind_y" => {
                    assert_eq!(g.outputs.len(), 1, "{ctx}: unexpected keys");
                    let (_, jy, _, _, _, _, _, _) = herm2xy_db(
                        x_nu[0], g.xget, &x_nu, &y_nu, ilinx_nu, iliny_nu,
                    )
                    .expect("zonfind_y");
                    let direct_jy = zonfind_db(&y_nu, g.xget);
                    assert_eq!(direct_jy, jy);
                    assert_bits_zero_ulp(&ctx, jy as f64, g.outputs["cell_0"]);
                    assert_bits_zero_ulp(
                        &format!("{ctx}.zonfind_db"),
                        direct_jy as f64,
                        g.outputs["cell_0"],
                    );
                }
                "zonfind_atm82" => {
                    assert_eq!(g.outputs.len(), 1, "{ctx}: unexpected keys");
                    let (_, jy, _, _, _, _, _, _) = herm2xy_db(
                        x_atm[0], g.xget, &x_atm, &y_atm, ilinx_atm, iliny_atm,
                    )
                    .expect("zonfind_atm82");
                    let direct_jy = zonfind_db(&y_atm, g.xget);
                    assert_eq!(direct_jy, jy);
                    assert_bits_zero_ulp(&ctx, jy as f64, g.outputs["cell_0"]);
                    assert_bits_zero_ulp(
                        &format!("{ctx}.zonfind_db"),
                        direct_jy as f64,
                        g.outputs["cell_0"],
                    );
                }
                "bicub_nu" => {
                    let exp_ierr = f64::from_bits(g.outputs["ierr"]);
                    if exp_ierr != 0.0 {
                        assert_eq!(
                            g.outputs.len(),
                            1,
                            "{ctx}: unexpected keys"
                        );
                        assert!(matches!(
                            interp_evbicub_db(
                                g.xget, g.yget, &x_nu, &y_nu, ilinx_nu,
                                iliny_nu, &c_nu,
                            ),
                            Err(Interp2dError::OutOfRange { .. })
                        ));
                        continue;
                    }
                    assert_eq!(g.outputs.len(), 7, "{ctx}: unexpected keys");
                    assert_bits_zero_ulp(
                        &format!("{ctx}.ierr"),
                        0.0,
                        g.outputs["ierr"],
                    );
                    let ev = interp_evbicub_db(
                        g.xget, g.yget, &x_nu, &y_nu, ilinx_nu, iliny_nu, &c_nu,
                    )
                    .expect("bicub_nu");
                    assert_bits_zero_ulp(
                        &format!("{ctx}.f"),
                        ev.f,
                        g.outputs["f"],
                    );
                    assert_bits_zero_ulp(
                        &format!("{ctx}.df_dx"),
                        ev.df_dx,
                        g.outputs["df_dx"],
                    );
                    assert_bits_zero_ulp(
                        &format!("{ctx}.df_dy"),
                        ev.df_dy,
                        g.outputs["df_dy"],
                    );
                    assert_bits_zero_ulp(
                        &format!("{ctx}.d2f_dx2"),
                        ev.d2f_dx2,
                        g.outputs["d2f_dx2"],
                    );
                    assert_bits_zero_ulp(
                        &format!("{ctx}.d2f_dy2"),
                        ev.d2f_dy2,
                        g.outputs["d2f_dy2"],
                    );
                    assert_bits_zero_ulp(
                        &format!("{ctx}.d2f_dxdy"),
                        ev.d2f_dxdy,
                        g.outputs["d2f_dxdy"],
                    );
                }
                "bipm_nu" => {
                    let exp_ierr = f64::from_bits(g.outputs["ierr"]);
                    if exp_ierr != 0.0 {
                        assert_eq!(
                            g.outputs.len(),
                            1,
                            "{ctx}: unexpected keys"
                        );
                        assert!(matches!(
                            interp_evbipm_db(
                                g.xget, g.yget, &x_nu, &y_nu, &bipm_nu
                            ),
                            Err(Interp2dError::OutOfRange { .. })
                        ));
                        continue;
                    }
                    assert_eq!(g.outputs.len(), 2, "{ctx}: unexpected keys");
                    assert_bits_zero_ulp(
                        &format!("{ctx}.ierr"),
                        0.0,
                        g.outputs["ierr"],
                    );
                    let z = interp_evbipm_db(
                        g.xget, g.yget, &x_nu, &y_nu, &bipm_nu,
                    )
                    .expect("bipm_nu");
                    assert_bits_zero_ulp(&ctx, z, g.outputs["z"]);
                }
                "bicub_atm82" => {
                    assert_eq!(g.outputs.len(), 7, "{ctx}: unexpected keys");
                    assert_bits_zero_ulp(
                        &format!("{ctx}.ierr"),
                        0.0,
                        g.outputs["ierr"],
                    );
                    let ev = interp_evbicub_db(
                        g.xget, g.yget, &x_atm, &y_atm, ilinx_atm, iliny_atm,
                        &c_atm,
                    )
                    .expect("bicub_atm82");
                    for (name, actual) in [
                        ("f", ev.f),
                        ("df_dx", ev.df_dx),
                        ("df_dy", ev.df_dy),
                        ("d2f_dx2", ev.d2f_dx2),
                        ("d2f_dy2", ev.d2f_dy2),
                        ("d2f_dxdy", ev.d2f_dxdy),
                    ] {
                        assert_bits_zero_ulp(
                            &format!("{ctx}.{name}"),
                            actual,
                            g.outputs[name],
                        );
                    }
                }
                "bicub_unif10" => {
                    assert_eq!(g.outputs.len(), 7, "{ctx}: unexpected keys");
                    assert_bits_zero_ulp(
                        &format!("{ctx}.ierr"),
                        0.0,
                        g.outputs["ierr"],
                    );
                    let ev = interp_evbicub_db(
                        g.xget, g.yget, &x_u10, &y_u10, ilinx_u10, iliny_u10,
                        &c_u10,
                    )
                    .expect("bicub_unif10");
                    for (name, actual) in [
                        ("f", ev.f),
                        ("df_dx", ev.df_dx),
                        ("df_dy", ev.df_dy),
                        ("d2f_dx2", ev.d2f_dx2),
                        ("d2f_dy2", ev.d2f_dy2),
                        ("d2f_dxdy", ev.d2f_dxdy),
                    ] {
                        assert_bits_zero_ulp(
                            &format!("{ctx}.{name}"),
                            actual,
                            g.outputs[name],
                        );
                    }
                }
                "akima_1pt" => {
                    assert_eq!(g.outputs.len(), 1, "{ctx}: unexpected keys");
                    let z1 = interp_rgbi3p_db(
                        &xd_ak,
                        &yd_ak,
                        &zd_ak,
                        &[g.xget],
                        &[g.yget],
                    )
                    .expect("akima_1pt");
                    assert_bits_zero_ulp(&ctx, z1[0], g.outputs["z"]);
                }
                "akima_surf" => {
                    assert_eq!(g.outputs.len(), 1, "{ctx}: unexpected keys");
                    let rest = g.label.strip_prefix("sf_").expect("sf_");
                    let (si, sj) = rest.split_once('_').expect("underscore");
                    let ix: usize = si.parse().expect("ix");
                    let iy: usize = sj.parse().expect("iy");
                    // `akima760_db.o` is compiled with `-O2 -ftree-vectorize`
                    // SIMD reductions, producing ~1e-16 (<= 2.22e-16 abs, 96 ULP
                    // near zero at (1.5, 0.5)) rounding diffs vs scalar f64,
                    // within the existing 1e-14 Akima tolerance (`interp2d_core`).
                    let actual = z_ak_surf[ix * ys_ak.len() + iy];
                    let exp = f64::from_bits(g.outputs["z"]);
                    assert!(
                        (actual - exp).abs() < 1.0e-14,
                        "{ctx}: got={actual:.17e} exp={exp:.17e} diff={:.3e}",
                        (actual - exp).abs()
                    );
                }
                "mkbicub_nan" => {
                    assert_eq!(g.outputs.len(), 3, "{ctx}: unexpected keys");
                    let xs = [0.0_f64, 1.0, 2.0, 3.0];
                    let ys = [0.0_f64, 1.0, 2.0, 3.0];
                    let mut z = vec![1.0_f64; 16];
                    z[2 * 4 + 1] = f64::NAN;
                    let (coeffs, _, _) = interp_mkbicub_db(
                        &xs,
                        &ys,
                        &z,
                        BicubicBc::NotAKnot,
                        &[],
                        BicubicBc::NotAKnot,
                        &[],
                        BicubicBc::NotAKnot,
                        &[],
                        BicubicBc::NotAKnot,
                        &[],
                    )
                    .expect("mkbicub_nan");
                    assert_bits_zero_ulp(
                        &format!("{ctx}.ierr"),
                        0.0,
                        g.outputs["ierr"],
                    );
                    assert_bits_zero_ulp(
                        &format!("{ctx}.f00_fxxyy"),
                        coeffs[0][3],
                        g.outputs["f00_fxxyy"],
                    );
                    assert_bits_zero_ulp(
                        &format!("{ctx}.f32_val"),
                        coeffs[2 * 4 + 1][0],
                        g.outputs["f32_val"],
                    );
                }
                other => panic!("unexpected oracle section {other}"),
            }
        }
    });
}

#[test]
fn test_interp2d_nonfinite_eval_guards_dec43_1242() {
    let (x_nu, y_nu, z_nu) = nonunif_setup();
    let (c_nu, ilinx_nu, iliny_nu) = interp_mkbicub_db(
        &x_nu,
        &y_nu,
        &z_nu,
        BicubicBc::NotAKnot,
        &[],
        BicubicBc::NotAKnot,
        &[],
        BicubicBc::NotAKnot,
        &[],
        BicubicBc::NotAKnot,
        &[],
    )
    .expect("setup");
    let bipm_nu = interp_mkbipm_db(&x_nu, &y_nu, &z_nu).expect("bipm");

    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            herm2xy_db(bad, 500.0, &x_nu, &y_nu, ilinx_nu, iliny_nu),
            Err(Interp2dError::NonFiniteInput)
        );
        assert_eq!(
            herm2xy_db(0.0, bad, &x_nu, &y_nu, ilinx_nu, iliny_nu),
            Err(Interp2dError::NonFiniteInput)
        );
        assert_eq!(
            herm2xy_prevalidated_db(bad, 500.0, &x_nu, &y_nu, true, false),
            Err(Interp2dError::NonFiniteInput)
        );
        assert_eq!(
            interp_evbicub_db(
                bad, 500.0, &x_nu, &y_nu, ilinx_nu, iliny_nu, &c_nu
            ),
            Err(Interp2dError::NonFiniteInput)
        );
        assert_eq!(
            interp_evbicub_prevalidated_db(
                0.0, bad, &x_nu, &y_nu, ilinx_nu, iliny_nu, &c_nu
            ),
            Err(Interp2dError::NonFiniteInput)
        );
        assert_eq!(
            interp_evbicub_mask_db(
                bad,
                500.0,
                &x_nu,
                &y_nu,
                ilinx_nu,
                iliny_nu,
                &c_nu,
                &[1, 1, 1, 0, 0, 0],
            ),
            Err(Interp2dError::NonFiniteInput)
        );
        // `bipm` out-of-range matches `bipm_db.f90:77-86` and
        // `num_binary_search.dek:57-88` (`ierr = -1`); Akima `z_i`/`z_f` bits are
        // SPYRES regression snapshots (`gen_interp2d_zonfind_oracles.f90` emits
        // no `rgbi3p`/`rgsf3p`/`bipm` NaN/Inf oracle rows; `#1211`, `#146`).
        match bad {
            x if x.is_nan() => {
                assert!(matches!(
                    interp_evbipm_db(bad, 500.0, &x_nu, &y_nu, &bipm_nu),
                    Err(Interp2dError::OutOfRange { axis: "x", value })
                        if value.to_bits() == 0x7FF8_0000_0000_0000
                ));
                assert!(matches!(
                    interp_evbipm_db(0.0, bad, &x_nu, &y_nu, &bipm_nu),
                    Err(Interp2dError::OutOfRange { axis: "y", value })
                        if value.to_bits() == 0x7FF8_0000_0000_0000
                ));
                let z_i =
                    interp_rgbi3p_db(&x_nu, &y_nu, &z_nu, &[bad], &[500.0])
                        .expect("akima rgbi3p propagates IEEE NaN");
                assert_eq!(z_i[0].to_bits(), 0x7FF8_0000_0000_0000);
                let z_f = interp_rgsf3p_db(&x_nu, &y_nu, &z_nu, &[0.0], &[bad])
                    .expect("akima rgsf3p propagates IEEE NaN");
                assert_eq!(z_f[0].to_bits(), 0x7FF8_0000_0000_0000);
            }
            _ => {
                assert_eq!(
                    interp_evbipm_db(bad, 500.0, &x_nu, &y_nu, &bipm_nu),
                    Err(Interp2dError::OutOfRange {
                        axis: "x",
                        value: bad
                    })
                );
                assert_eq!(
                    interp_evbipm_db(0.0, bad, &x_nu, &y_nu, &bipm_nu),
                    Err(Interp2dError::OutOfRange {
                        axis: "y",
                        value: bad
                    })
                );
                let z_i =
                    interp_rgbi3p_db(&x_nu, &y_nu, &z_nu, &[bad], &[500.0])
                        .expect("akima rgbi3p propagates IEEE Inf");
                assert_eq!(z_i[0].to_bits(), 0xFFF0_0000_0000_0000);
                let z_f = interp_rgsf3p_db(&x_nu, &y_nu, &z_nu, &[0.0], &[bad])
                    .expect("akima rgsf3p evaluates +-Inf");
                assert_eq!(z_f[0].to_bits(), 0xFFF8_0000_0000_0000);
            }
        }
    }

    let mut bad_x = x_nu.clone();
    bad_x[2] = f64::NAN;
    assert_eq!(
        herm2xy_prevalidated_db(0.0, 500.0, &bad_x, &y_nu, true, false),
        Err(Interp2dError::NonFiniteInput)
    );
}
