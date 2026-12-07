// SPDX-License-Identifier: LGPL-3.0-or-later
//! Bit-exact MESA `26.4.1` `libinterp_2d.a` oracle verification (698 rows,
//! `#1255`) of the live entry points and the `exact` transcriptions: `zonfind_db`,
//! exact-knot selection, uniform index rounding, `bicub`, `bipm`, and Akima
//! single-point and surface evaluation.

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

use spyres_interp2d::exact::akima::{do_rgbi3p, do_rgsf3p};
use spyres_interp2d::exact::bicub_db::{fvbicub_db, herm2xy_db, zonfind_db};
use spyres_interp2d::{
    interp_evbicub_db, interp_evbipm_db, interp_mkbicub_db, interp_mkbipm_db,
    BicubicBc, Interp2dError,
};
use spyres_math::{exp, pow2, sin};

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

fn mk(x: &[f64], y: &[f64], z: &[f64]) -> (Vec<[f64; 4]>, bool, bool) {
    let nb = BicubicBc::NotAKnot;
    interp_mkbicub_db(x, y, z, nb, &[], nb, &[], nb, &[], nb, &[])
        .expect("mkbicub")
}

/// Fortran column-major `zd(nx, ny)` from `z[ix * ny + iy]`.
/// `interp_evbicub_db` with the hints fixed at 0, bypassing the explicit
/// error for the unset locals (#1410).
fn eval_with_hint_zero(
    xget: f64,
    yget: f64,
    x: &[f64],
    y: &[f64],
    ilinx: bool,
    iliny: bool,
    coeffs: &[[f64; 4]],
) -> Result<spyres_interp2d::BicubicEval, Interp2dError> {
    let (nx, ny) = (
        i32::try_from(x.len()).expect("len fits"),
        i32::try_from(y.len()).expect("len fits"),
    );
    let (i, j, xp, yp, hx, hxi, hy, hyi, ierr) = herm2xy_db(
        xget,
        yget,
        x,
        nx,
        y,
        ny,
        if ilinx { 1 } else { 2 },
        if iliny { 1 } else { 2 },
        0,
        0,
    );
    if ierr != 0 {
        return Err(Interp2dError::Upstream { ierr });
    }
    let (iu, ju) = ((i - 1) as usize, (j - 1) as usize);
    let at = |dx: usize, dy: usize| coeffs[(iu + dx) * ny as usize + ju + dy];
    let mut patch = [0.0; 16];
    for (n, c) in [at(0, 0), at(1, 0), at(0, 1), at(1, 1)].iter().enumerate() {
        patch[4 * n..4 * n + 4].copy_from_slice(c);
    }
    let mut fval = [0.0; 6];
    fvbicub_db(
        &[1; 6],
        1,
        1,
        &mut fval,
        &[1],
        &[1],
        &[xp],
        &[yp],
        &[hx],
        &[hxi],
        &[hy],
        &[hyi],
        &patch,
        2,
        2,
    );
    Ok(spyres_interp2d::BicubicEval {
        f: fval[0],
        df_dx: fval[1],
        df_dy: fval[2],
        d2f_dx2: fval[3],
        d2f_dy2: fval[4],
        d2f_dxdy: fval[5],
    })
}

#[allow(dead_code)]
fn col_major(z: &[f64], nx: usize, ny: usize) -> Vec<f64> {
    let mut out = vec![0.0; nx * ny];
    for iy in 0..ny {
        for ix in 0..nx {
            out[ix + nx * iy] = z[ix * ny + iy];
        }
    }
    out
}

/// 0-based cell index of `herm2xy_db` along x (`i - 1`) and y (`j - 1`).
fn cells(
    xget: f64,
    yget: f64,
    x: &[f64],
    y: &[f64],
    ilinx: bool,
    iliny: bool,
) -> (i32, i32) {
    let (i, j, _, _, _, _, _, _, ier) = herm2xy_db(
        xget,
        yget,
        x,
        i32::try_from(x.len()).expect("len fits"),
        y,
        i32::try_from(y.len()).expect("len fits"),
        if ilinx { 1 } else { 2 },
        if iliny { 1 } else { 2 },
        0,
        0,
    );
    assert_eq!(ier, 0);
    (i - 1, j - 1)
}

#[test]
fn test_all_698_interp2d_zonfind_and_knot_oracles() {
    let groups = load_oracle_groups();
    let mut consumed = 0usize;
    let mut unknown_hint_rows = 0usize;

    let (x_nu, y_nu, z_nu) = nonunif_setup();
    let (c_nu, ilinx_nu, iliny_nu) = mk(&x_nu, &y_nu, &z_nu);
    assert!(!ilinx_nu && !iliny_nu);
    let bipm_nu =
        interp_mkbipm_db(&x_nu, &y_nu, &z_nu).expect("nonunif mkbipm");

    let (x_atm, y_atm, z_atm) = atm82_setup();
    let (c_atm, ilinx_atm, iliny_atm) = mk(&x_atm, &y_atm, &z_atm);
    assert!(ilinx_atm && !iliny_atm);

    let (x_u10, y_u10, z_u10) = uniform10_setup();
    let (c_u10, ilinx_u10, iliny_u10) = mk(&x_u10, &y_u10, &z_u10);
    assert!(ilinx_u10 && iliny_u10);

    let xd_ak: Vec<f64> = (0..9_i32).map(f64::from).collect();
    let yd_ak: Vec<f64> = (0..11_i32).map(f64::from).collect();
    let mut zd_ak = vec![0.0_f64; 9 * 11];
    for i in 0..9 {
        for j in 0..11 {
            zd_ak[i + 9 * j] = sin(0.7 * xd_ak[i])
                + 0.3 * spyres_math::pow3(yd_ak[j])
                - 1.2 * xd_ak[i] * yd_ak[j];
        }
    }
    let xs_ak = [0.0_f64, 1.5, 3.5, 5.5, 8.0];
    let ys_ak = [0.5_f64, 2.5, 5.5, 10.0];
    let mut z_ak_surf = vec![0.0_f64; xs_ak.len() * ys_ak.len()];
    let mut wk = vec![0.0_f64; 3 * 9 * 11];
    assert_eq!(
        do_rgsf3p(
            1,
            9,
            11,
            &xd_ak,
            &yd_ak,
            &zd_ak,
            xs_ak.len(),
            &xs_ak,
            ys_ak.len(),
            &ys_ak,
            &mut z_ak_surf,
            &mut wk,
        ),
        0
    );

    for g in &groups {
        let ctx = format!("{}/{}", g.section, g.label);
        consumed += g.outputs.len();
        match g.section.as_str() {
            "zonfind_x" => {
                assert_eq!(g.outputs.len(), 1, "{ctx}: unexpected keys");
                let (ix, _) =
                    cells(g.xget, y_nu[0], &x_nu, &y_nu, ilinx_nu, iliny_nu);
                let direct = zonfind_db(
                    &x_nu,
                    i32::try_from(x_nu.len()).expect("len fits"),
                    g.xget,
                    0,
                ) - 1;
                assert_eq!(direct, ix);
                assert_bits_zero_ulp(&ctx, f64::from(ix), g.outputs["cell_0"]);
            }
            "zonfind_y" => {
                assert_eq!(g.outputs.len(), 1, "{ctx}: unexpected keys");
                let (_, jy) =
                    cells(x_nu[0], g.xget, &x_nu, &y_nu, ilinx_nu, iliny_nu);
                let direct = zonfind_db(
                    &y_nu,
                    i32::try_from(y_nu.len()).expect("len fits"),
                    g.xget,
                    0,
                ) - 1;
                assert_eq!(direct, jy);
                assert_bits_zero_ulp(&ctx, f64::from(jy), g.outputs["cell_0"]);
            }
            "zonfind_atm82" => {
                assert_eq!(g.outputs.len(), 1, "{ctx}: unexpected keys");
                let (_, jy) = cells(
                    x_atm[0], g.xget, &x_atm, &y_atm, ilinx_atm, iliny_atm,
                );
                let direct = zonfind_db(
                    &y_atm,
                    i32::try_from(y_atm.len()).expect("len fits"),
                    g.xget,
                    0,
                ) - 1;
                assert_eq!(direct, jy);
                assert_bits_zero_ulp(&ctx, f64::from(jy), g.outputs["cell_0"]);
            }
            "bicub_nu" | "bicub_atm82" | "bicub_unif10" => {
                let (x, y, il, ij, c) = match g.section.as_str() {
                    "bicub_nu" => (&x_nu, &y_nu, ilinx_nu, iliny_nu, &c_nu),
                    "bicub_atm82" => {
                        (&x_atm, &y_atm, ilinx_atm, iliny_atm, &c_atm)
                    }
                    _ => (&x_u10, &y_u10, ilinx_u10, iliny_u10, &c_u10),
                };
                let exp_ierr = f64::from_bits(g.outputs["ierr"]);
                let mut r = interp_evbicub_db(g.xget, g.yget, x, y, il, ij, c);
                if matches!(r, Err(Interp2dError::UndefinedUpstream(_))) {
                    // Interior knot of a non-uniform axis: MESA reads unset
                    // hints (deferred bug #1410). The oracle row is what its
                    // build produced; compare with the full-bisection hint 0.
                    unknown_hint_rows += 1;
                    r = eval_with_hint_zero(g.xget, g.yget, x, y, il, ij, c);
                }
                if exp_ierr != 0.0 {
                    assert_eq!(g.outputs.len(), 1, "{ctx}: unexpected keys");
                    assert!(
                        matches!(r, Err(Interp2dError::Upstream { ierr: 1 })),
                        "{ctx}: {r:?}"
                    );
                    continue;
                }
                assert_eq!(g.outputs.len(), 7, "{ctx}: unexpected keys");
                assert_bits_zero_ulp(
                    &format!("{ctx}.ierr"),
                    0.0,
                    g.outputs["ierr"],
                );
                let ev = r.unwrap_or_else(|e| panic!("{ctx}: {e}"));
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
            "bipm_nu" => {
                let exp_ierr = f64::from_bits(g.outputs["ierr"]);
                let r =
                    interp_evbipm_db(g.xget, g.yget, &x_nu, &y_nu, &bipm_nu);
                if exp_ierr != 0.0 {
                    assert_eq!(g.outputs.len(), 1, "{ctx}: unexpected keys");
                    assert!(
                        matches!(r, Err(Interp2dError::Upstream { .. })),
                        "{ctx}: {r:?}"
                    );
                    continue;
                }
                assert_eq!(g.outputs.len(), 2, "{ctx}: unexpected keys");
                assert_bits_zero_ulp(
                    &format!("{ctx}.ierr"),
                    0.0,
                    g.outputs["ierr"],
                );
                assert_bits_zero_ulp(&ctx, r.expect("bipm_nu"), g.outputs["z"]);
            }
            "akima_1pt" => {
                assert_eq!(g.outputs.len(), 1, "{ctx}: unexpected keys");
                let mut zi = [0.0_f64];
                let mut wk = vec![0.0_f64; 3 * 9 * 11];
                assert_eq!(
                    do_rgbi3p(
                        1,
                        9,
                        11,
                        &xd_ak,
                        &yd_ak,
                        &zd_ak,
                        1,
                        &[g.xget],
                        &[g.yget],
                        &mut zi,
                        &mut wk,
                    ),
                    0
                );
                assert_bits_zero_ulp(&ctx, zi[0], g.outputs["z"]);
            }
            "akima_surf" => {
                assert_eq!(g.outputs.len(), 1, "{ctx}: unexpected keys");
                let rest = g.label.strip_prefix("sf_").expect("sf_");
                let (si, sj) = rest.split_once('_').expect("underscore");
                let ix: usize = si.parse().expect("ix");
                let iy: usize = sj.parse().expect("iy");
                // zi(nxi, nyi) is column-major.
                assert_bits_zero_ulp(
                    &ctx,
                    z_ak_surf[ix + xs_ak.len() * iy],
                    g.outputs["z"],
                );
            }
            "mkbicub_nan" => {
                assert_eq!(g.outputs.len(), 3, "{ctx}: unexpected keys");
                let xs = [0.0_f64, 1.0, 2.0, 3.0];
                let ys = [0.0_f64, 1.0, 2.0, 3.0];
                let mut z = vec![1.0_f64; 16];
                z[2 * 4 + 1] = f64::NAN;
                let (coeffs, _, _) = mk(&xs, &ys, &z);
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
    assert_eq!(consumed, 698, "every oracle row must be consumed");
    eprintln!(
        "rows evaluated with hint 0 (unset in MESA): {unknown_hint_rows}"
    );
}
