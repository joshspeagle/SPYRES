// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-exact (`0`-ULP `.to_bits()`) Round-2 oracle verification for
//! `spyres-interp1d` against MESA `26.4.1` (`interp_1d`).
//!
//! Consumes 100% of rows in
//! `benchmarks/fortran_mesa/interp_1d_r2_oracles/mesa_26_4_1_interp_1d_r2_oracles.tsv`
//! across all 111 routines (`f64`, `f32`, and `auto_diff_real_2var_order1`),
//! cross-checking both `spyres_interp1d::exact` and the public `api` wrappers.

#![forbid(unsafe_code)]

use std::path::PathBuf;

use spyres_autodiff::AutoDiffReal2VarOrder1;
use spyres_interp1d::exact::ad::{Ad, Dual};
use spyres_interp1d::exact::lib_api::{
    integrate_values, interp2_value_and_slope, interp2_values_and_slopes,
    interp3_value_and_slope, interp3_values_and_slopes,
    interp6_value_and_slope, interp6_values_and_slopes, interp_3_to_1,
    interp_3_to_2, interp_4_to_1, interp_4pt_pm, interp_m3,
    interp_m3_on_uniform_grid, interp_m3a, interp_m3a_on_uniform_grid,
    interp_m3b, interp_m3b_on_uniform_grid, interp_m3q,
    interp_m3q_on_uniform_grid, interp_pm, interp_pm_on_uniform_grid,
    interp_pm_slopes_only, interp_value, interp_value_and_slope, interp_values,
    interp_values_and_slopes, interp_weights_lp3, interp_weights_lp4,
    interpolate_vector, interpolate_vector_pm,
};
use spyres_interp1d::exact::misc::{
    do_integrate_values, do_interp2_values_and_slopes,
    do_interp3_values_and_slopes, do_interp6_values_and_slopes,
    do_interp_values, do_interp_values_and_slopes, median, median1, minmod,
    minmod1, minmod4,
};
use spyres_interp1d::exact::mp::{m3, m3_on_uniform_grid};
use spyres_interp1d::exact::pm::{
    mk_pmcub, mk_pmcub4, mk_pmcub_uniform, mk_pmlinear, mk_pmquad,
};
use spyres_interp1d::exact::{MP_WORK_SIZE, PM_WORK_SIZE};
use spyres_interp1d::{
    integrate_values as api_integrate_values,
    interp_3_to_1 as api_interp_3_to_1, interp_3_to_2 as api_interp_3_to_2,
    interp_4_to_1 as api_interp_4_to_1, interp_4pt_pm as api_interp_4pt_pm,
    interp_m3 as api_interp_m3, interp_m3a as api_interp_m3a,
    interp_m3b as api_interp_m3b, interp_m3q as api_interp_m3q,
    interp_pm as api_interp_pm,
    interp_pm_slopes_only as api_interp_pm_slopes_only,
    interp_value as api_interp_value,
    interp_value_and_slope as api_interp_value_and_slope,
    interp_values as api_interp_values,
    interp_values_and_slopes as api_interp_values_and_slopes,
    interpolate_vector as api_interpolate_vector,
    interpolate_vector_pm as api_interpolate_vector_pm,
    interpolate_vector_pm_autodiff as api_interpolate_vector_pm_autodiff,
    CubicCoeffs, MpLimiter,
};

fn tsv_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(
        "../../benchmarks/fortran_mesa/interp_1d_r2_oracles/mesa_26_4_1_interp_1d_r2_oracles.tsv",
    )
}

fn hex64(tok: &str) -> f64 {
    let bits = u64::from_str_radix(tok, 16)
        .unwrap_or_else(|e| panic!("bad hex64 `{tok}`: {e}"));
    f64::from_bits(bits)
}

fn hex32(tok: &str) -> f32 {
    let bits = u32::from_str_radix(tok, 16)
        .unwrap_or_else(|e| panic!("bad hex32 `{tok}`: {e}"));
    f32::from_bits(bits)
}

fn parse_i32(tok: &str) -> i32 {
    tok.parse::<i32>()
        .unwrap_or_else(|e| panic!("bad i32 `{tok}`: {e}"))
}

fn parse_usize(tok: &str) -> usize {
    tok.parse::<usize>()
        .unwrap_or_else(|e| panic!("bad usize `{tok}`: {e}"))
}

fn take_f64_vec(toks: &[&str], pos: &mut usize, count: usize) -> Vec<f64> {
    let out: Vec<f64> =
        toks[*pos..*pos + count].iter().map(|t| hex64(t)).collect();
    *pos += count;
    out
}

fn take_f32_vec(toks: &[&str], pos: &mut usize, count: usize) -> Vec<f32> {
    let out: Vec<f32> =
        toks[*pos..*pos + count].iter().map(|t| hex32(t)).collect();
    *pos += count;
    out
}

fn take_ad(toks: &[&str], pos: &mut usize) -> Ad {
    let val = hex64(toks[*pos]);
    let d0 = hex64(toks[*pos + 1]);
    let d1 = hex64(toks[*pos + 2]);
    *pos += 3;
    Ad::new(Dual { val, d1: [d0, d1] })
}

fn take_ad_vec(toks: &[&str], pos: &mut usize, count: usize) -> Vec<Ad> {
    (0..count).map(|_| take_ad(toks, pos)).collect()
}

fn eq64(ctx: &str, actual: f64, expected: f64) {
    assert_eq!(
        actual.to_bits(),
        expected.to_bits(),
        "{ctx}: f64 bit mismatch: got 0x{:016x} ({actual:?}), expected 0x{:016x} ({expected:?})",
        actual.to_bits(),
        expected.to_bits(),
    );
}

fn eq32(ctx: &str, actual: f32, expected: f32) {
    assert_eq!(
        actual.to_bits(),
        expected.to_bits(),
        "{ctx}: f32 bit mismatch: got 0x{:08x} ({actual:?}), expected 0x{:08x} ({expected:?})",
        actual.to_bits(),
        expected.to_bits(),
    );
}

fn eq_ad(ctx: &str, actual: Ad, expected: Ad) {
    eq64(&format!("{ctx}.val"), actual.d.val, expected.d.val);
    eq64(&format!("{ctx}.d1[0]"), actual.d.d1[0], expected.d.d1[0]);
    eq64(&format!("{ctx}.d1[1]"), actual.d.d1[1], expected.d.d1[1]);
}

fn eq64_slice(ctx: &str, actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len(), "{ctx}: len mismatch");
    for (idx, (&act, &exp)) in actual.iter().zip(expected).enumerate() {
        eq64(&format!("{ctx}[{idx}]"), act, exp);
    }
}

fn eq32_slice(ctx: &str, actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len(), "{ctx}: len mismatch");
    for (idx, (&act, &exp)) in actual.iter().zip(expected).enumerate() {
        eq32(&format!("{ctx}[{idx}]"), act, exp);
    }
}

fn eq_ad_slice(ctx: &str, actual: &[Ad], expected: &[Ad]) {
    assert_eq!(actual.len(), expected.len(), "{ctx}: len mismatch");
    for (idx, (&act, &exp)) in actual.iter().zip(expected).enumerate() {
        eq_ad(&format!("{ctx}[{idx}]"), act, exp);
    }
}

fn pack_f1_dp(y: &[f64]) -> Vec<f64> {
    let mut f1 = vec![0.0_f64; 4 * y.len()];
    for (idx, &val) in y.iter().enumerate() {
        f1[4 * idx] = val;
    }
    f1
}

fn pack_f1_sg(y: &[f32]) -> Vec<f32> {
    let mut f1 = vec![0.0_f32; 4 * y.len()];
    for (idx, &val) in y.iter().enumerate() {
        f1[4 * idx] = val;
    }
    f1
}

fn pack_f1_ad(y: &[Ad]) -> Vec<Ad> {
    let mut f1 = vec![Ad::new(Dual::from(0.0)); 4 * y.len()];
    for (idx, &val) in y.iter().enumerate() {
        f1[4 * idx] = val;
    }
    f1
}

fn to_coeffs(f1: &[f64]) -> Vec<CubicCoeffs> {
    f1.as_chunks::<4>().0.to_vec()
}

fn check_self(cid: &str, toks: &[&str]) {
    match cid {
        "f64" => {
            assert_eq!(toks.len(), 4);
            eq64("SELF f64 1.0", 1.0_f64, hex64(toks[0]));
            eq64("SELF f64 -2.5", -2.5_f64, hex64(toks[1]));
            eq64("SELF f64 +inf", f64::INFINITY, hex64(toks[2]));
            eq64("SELF f64 -inf", f64::NEG_INFINITY, hex64(toks[3]));
        }
        "f32" => {
            assert_eq!(toks.len(), 4);
            eq32("SELF f32 1.0", 1.0_f32, hex32(toks[0]));
            eq32("SELF f32 -2.5", -2.5_f32, hex32(toks[1]));
            eq32("SELF f32 +inf", f32::INFINITY, hex32(toks[2]));
            eq32("SELF f32 -inf", f32::NEG_INFINITY, hex32(toks[3]));
        }
        other => panic!("unknown SELF cid `{other}`"),
    }
}

fn check_lim1(sec: &str, cid: &str, toks: &[&str]) {
    let mut pos = 0;
    match sec {
        "LIM1_DP" => {
            if cid.starts_with("minmod1_") {
                let vals = take_f64_vec(toks, &mut pos, 3);
                eq64(cid, minmod1(vals[0], vals[1]), vals[2]);
            } else if cid.starts_with("median1_") {
                let vals = take_f64_vec(toks, &mut pos, 4);
                eq64(cid, median1(vals[0], vals[1], vals[2]), vals[3]);
            } else {
                panic!("unknown LIM1_DP `{cid}`");
            }
        }
        "LIM1_SG" => {
            if cid.starts_with("minmod1_sg_") {
                let vals = take_f32_vec(toks, &mut pos, 3);
                eq32(cid, minmod1(vals[0], vals[1]), vals[2]);
            } else if cid.starts_with("median1_sg_") {
                let vals = take_f32_vec(toks, &mut pos, 4);
                eq32(cid, median1(vals[0], vals[1], vals[2]), vals[3]);
            } else {
                panic!("unknown LIM1_SG `{cid}`");
            }
        }
        "LIM1_AD" => {
            if cid.starts_with("minmod1_ad_") {
                let vals = take_ad_vec(toks, &mut pos, 3);
                eq_ad(cid, minmod1(vals[0], vals[1]), vals[2]);
            } else if cid.starts_with("median1_ad_") {
                let vals = take_ad_vec(toks, &mut pos, 4);
                eq_ad(cid, median1(vals[0], vals[1], vals[2]), vals[3]);
            } else {
                panic!("unknown LIM1_AD `{cid}`");
            }
        }
        _ => unreachable!(),
    }
    assert_eq!(pos, toks.len(), "{sec} {cid}: unconsumed tokens");
}

fn check_limv_dp(cid: &str, len: usize, toks: &[&str], pos: &mut usize) {
    let vec_a = take_f64_vec(toks, pos, len);
    let vec_b = take_f64_vec(toks, pos, len);
    let mut out_z = vec![0.0_f64; len];
    if cid.starts_with("minmod_") {
        let exp = take_f64_vec(toks, pos, len);
        minmod(&mut out_z, len, &vec_a, &vec_b);
        eq64_slice(cid, &out_z, &exp);
    } else if cid.starts_with("minmod4_") {
        let vec_c = take_f64_vec(toks, pos, len);
        let vec_d = take_f64_vec(toks, pos, len);
        let exp = take_f64_vec(toks, pos, len);
        minmod4(&mut out_z, len, &vec_a, &vec_b, &vec_c, &vec_d);
        eq64_slice(cid, &out_z, &exp);
    } else if cid.starts_with("median_") {
        let vec_c = take_f64_vec(toks, pos, len);
        let exp = take_f64_vec(toks, pos, len);
        median(&mut out_z, len, &vec_a, &vec_b, &vec_c);
        eq64_slice(cid, &out_z, &exp);
    } else {
        panic!("unknown LIMV_DP `{cid}`");
    }
}

fn check_limv_sg(cid: &str, len: usize, toks: &[&str], pos: &mut usize) {
    let vec_a = take_f32_vec(toks, pos, len);
    let vec_b = take_f32_vec(toks, pos, len);
    let mut out_z = vec![0.0_f32; len];
    if cid.starts_with("minmod_sg_") {
        let exp = take_f32_vec(toks, pos, len);
        minmod(&mut out_z, len, &vec_a, &vec_b);
        eq32_slice(cid, &out_z, &exp);
    } else if cid.starts_with("minmod4_sg_") {
        let vec_c = take_f32_vec(toks, pos, len);
        let vec_d = take_f32_vec(toks, pos, len);
        let exp = take_f32_vec(toks, pos, len);
        minmod4(&mut out_z, len, &vec_a, &vec_b, &vec_c, &vec_d);
        eq32_slice(cid, &out_z, &exp);
    } else if cid.starts_with("median_sg_") {
        let vec_c = take_f32_vec(toks, pos, len);
        let exp = take_f32_vec(toks, pos, len);
        median(&mut out_z, len, &vec_a, &vec_b, &vec_c);
        eq32_slice(cid, &out_z, &exp);
    } else {
        panic!("unknown LIMV_SG `{cid}`");
    }
}

fn check_limv_ad(cid: &str, len: usize, toks: &[&str], pos: &mut usize) {
    let vec_a = take_ad_vec(toks, pos, len);
    let vec_b = take_ad_vec(toks, pos, len);
    let mut out_z = vec![Ad::new(Dual::from(0.0)); len];
    if cid.starts_with("minmod_ad_") {
        let exp = take_ad_vec(toks, pos, len);
        minmod(&mut out_z, len, &vec_a, &vec_b);
        eq_ad_slice(cid, &out_z, &exp);
    } else if cid.starts_with("minmod4_ad_") {
        let vec_c = take_ad_vec(toks, pos, len);
        let vec_d = take_ad_vec(toks, pos, len);
        let exp = take_ad_vec(toks, pos, len);
        minmod4(&mut out_z, len, &vec_a, &vec_b, &vec_c, &vec_d);
        eq_ad_slice(cid, &out_z, &exp);
    } else if cid.starts_with("median_ad_") {
        let vec_c = take_ad_vec(toks, pos, len);
        let exp = take_ad_vec(toks, pos, len);
        median(&mut out_z, len, &vec_a, &vec_b, &vec_c);
        eq_ad_slice(cid, &out_z, &exp);
    } else {
        panic!("unknown LIMV_AD `{cid}`");
    }
}

fn check_limv(sec: &str, cid: &str, toks: &[&str]) {
    let len = parse_usize(toks[0]);
    let mut pos = 1;
    match sec {
        "LIMV_DP" => check_limv_dp(cid, len, toks, &mut pos),
        "LIMV_SG" => check_limv_sg(cid, len, toks, &mut pos),
        "LIMV_AD" => check_limv_ad(cid, len, toks, &mut pos),
        _ => unreachable!(),
    }
    assert_eq!(pos, toks.len(), "{sec} {cid}: unconsumed tokens");
}

fn check_lp_and_pt4(sec: &str, cid: &str, toks: &[&str]) {
    let mut pos = 0;
    match sec {
        "LP3" => {
            let vals = take_f64_vec(toks, &mut pos, 7);
            let got = interp_weights_lp3(vals[0], vals[1], vals[2], vals[3]);
            eq64_slice(&format!("LP3 {cid}"), &got, &vals[4..7]);
        }
        "LP4" => {
            let vals = take_f64_vec(toks, &mut pos, 9);
            let got =
                interp_weights_lp4(vals[0], vals[1], vals[2], vals[3], vals[4]);
            eq64_slice(&format!("LP4 {cid}"), &got, &vals[5..9]);
        }
        "PT4_DP" => {
            let vals = take_f64_vec(toks, &mut pos, 11);
            let x4: [f64; 4] = vals[0..4].try_into().unwrap();
            let y4: [f64; 4] = vals[4..8].try_into().unwrap();
            let mut coeffs = [0.0_f64; 3];
            interp_4pt_pm(&x4, &y4, &mut coeffs);
            eq64_slice(&format!("PT4_DP {cid}"), &coeffs, &vals[8..11]);
            let api_coeffs = api_interp_4pt_pm(&x4, &y4);
            eq64_slice(&format!("PT4_DP api {cid}"), &api_coeffs, &vals[8..11]);
        }
        "PT4_SG" => {
            let vals = take_f32_vec(toks, &mut pos, 11);
            let x4: [f32; 4] = vals[0..4].try_into().unwrap();
            let y4: [f32; 4] = vals[4..8].try_into().unwrap();
            let mut coeffs = [0.0_f32; 3];
            interp_4pt_pm(&x4, &y4, &mut coeffs);
            eq32_slice(&format!("PT4_SG {cid}"), &coeffs, &vals[8..11]);
        }
        _ => unreachable!(),
    }
    assert_eq!(pos, toks.len(), "{sec} {cid}: unconsumed tokens");
}

fn check_api_build_dp(
    ctx: &str,
    rname: &str,
    xy: (&[f64], &[f64]),
    which: i32,
    nwork: i32,
    exp_ierr: i32,
    exp_f1: &[f64],
) {
    let min_work = if rname.contains("m3") {
        MP_WORK_SIZE
    } else {
        PM_WORK_SIZE
    };
    if nwork < min_work {
        return;
    }
    let (xs, ys) = xy;
    let res = match rname {
        "interp_pm" => api_interp_pm(xs, ys),
        "interp_pm_slopes_only" => api_interp_pm_slopes_only(xs, ys),
        "interp_m3" => {
            let lim = match which {
                1 => MpLimiter::Average,
                2 => MpLimiter::Quartic,
                3 => MpLimiter::SuperBee,
                _ => panic!("bad which {which}"),
            };
            api_interp_m3(xs, ys, lim)
        }
        "interp_m3a" => api_interp_m3a(xs, ys),
        "interp_m3b" => api_interp_m3b(xs, ys),
        "interp_m3q" => api_interp_m3q(xs, ys),
        _ => return,
    };
    if exp_ierr == 0 {
        let coeffs = res.unwrap_or_else(|e| panic!("{ctx} api err: {e}"));
        let flat: Vec<f64> = coeffs.iter().flatten().copied().collect();
        eq64_slice(&format!("{ctx} api"), &flat, exp_f1);
    } else {
        let err = res.unwrap_err();
        assert_eq!(
            err,
            spyres_interp1d::Interp1dError::Upstream { ierr: exp_ierr },
            "{ctx} api ierr"
        );
    }
}

struct BuildArgs<'a, T> {
    rname: &'a str,
    cid: &'a str,
    x_or_dx: &'a [T],
    nx: usize,
    slopes_only: bool,
    which: i32,
    nwork: i32,
}

fn dispatch_build<T: spyres_interp1d::exact::Real>(
    args: &BuildArgs<'_, T>,
    f1: &mut [T],
    work: &mut [T],
) -> i32 {
    let base = args
        .rname
        .trim_end_matches("_autodiff")
        .trim_end_matches("_sg")
        .trim_end_matches("_ad");
    let (x, nx, so, wh, nw, cid) = (
        args.x_or_dx,
        args.nx,
        args.slopes_only,
        args.which,
        args.nwork,
        args.cid,
    );
    match base {
        "mk_pmcub" => mk_pmcub(x, nx, f1, so, nw, work, cid),
        "mk_pmcub4" => mk_pmcub4(x, f1, so, nw, work, cid),
        "mk_pmquad" => mk_pmquad(x, f1, so, nw, work, cid),
        "mk_pmlinear" => mk_pmlinear(x, f1, so, nw, work, cid),
        "mk_pmcub_uniform" => mk_pmcub_uniform(x[0], nx, f1, so, nw, work, cid),
        "interp_pm" => interp_pm(x, nx, f1, nw, work, cid),
        "interp_pm_slopes_only" => {
            interp_pm_slopes_only(x, nx, f1, nw, work, cid)
        }
        "interp_pm_on_uniform_grid" => {
            interp_pm_on_uniform_grid(x[0], nx, f1, nw, work, cid)
        }
        "m3" => m3(x, nx, f1, wh, so, nw, work, cid),
        "m3_on_uniform_grid" => {
            m3_on_uniform_grid(x[0], nx, f1, wh, so, nw, work, cid)
        }
        "interp_m3" => interp_m3(x, nx, f1, wh, nw, work, cid),
        "interp_m3a" => interp_m3a(x, nx, f1, nw, work, cid),
        "interp_m3b" => interp_m3b(x, nx, f1, nw, work, cid),
        "interp_m3q" => interp_m3q(x, nx, f1, nw, work, cid),
        "interp_m3_on_uniform_grid" => {
            interp_m3_on_uniform_grid(x[0], nx, f1, wh, nw, work, cid)
        }
        "interp_m3a_on_uniform_grid" => {
            interp_m3a_on_uniform_grid(x[0], nx, f1, nw, work, cid)
        }
        "interp_m3b_on_uniform_grid" => {
            interp_m3b_on_uniform_grid(x[0], nx, f1, nw, work, cid)
        }
        "interp_m3q_on_uniform_grid" => {
            interp_m3q_on_uniform_grid(x[0], nx, f1, nw, work, cid)
        }
        other => panic!("unknown build routine `{other}` ({})", args.rname),
    }
}

fn check_build_dp(cid: &str, toks: &[&str]) {
    let rname = toks[0];
    let nx = parse_usize(toks[1]);
    let slopes_only = parse_i32(toks[2]) != 0;
    let which = parse_i32(toks[3]);
    let nwork = parse_i32(toks[4]);
    let is_unif = parse_i32(toks[5]) != 0;
    let exp_ierr = parse_i32(toks[6]);
    let mut pos = 7;
    let x_or_dx = take_f64_vec(toks, &mut pos, if is_unif { 1 } else { nx });
    let y_vals = take_f64_vec(toks, &mut pos, nx);
    let exp_f1 = take_f64_vec(toks, &mut pos, 4 * nx);
    assert_eq!(pos, toks.len(), "BUILD_DP {cid}: unconsumed tokens");

    let mut f1 = pack_f1_dp(&y_vals);
    let max_nw = MP_WORK_SIZE.max(PM_WORK_SIZE);
    let mut work = vec![0.0_f64; nx * usize::try_from(max_nw).unwrap()];
    let ctx = format!("BUILD_DP {rname} {cid}");
    let args = BuildArgs {
        rname,
        cid,
        x_or_dx: &x_or_dx,
        nx,
        slopes_only,
        which,
        nwork,
    };
    let ierr = dispatch_build(&args, &mut f1, &mut work);
    assert_eq!(ierr, exp_ierr, "{ctx}: ierr mismatch");
    eq64_slice(&ctx, &f1, &exp_f1);
    if !is_unif {
        check_api_build_dp(
            &ctx,
            rname,
            (&x_or_dx, &y_vals),
            which,
            nwork,
            exp_ierr,
            &exp_f1,
        );
    }
}

fn check_build_sg(cid: &str, toks: &[&str]) {
    let rname = toks[0];
    let nx = parse_usize(toks[1]);
    let slopes_only = parse_i32(toks[2]) != 0;
    let which = parse_i32(toks[3]);
    let nwork = parse_i32(toks[4]);
    let is_unif = parse_i32(toks[5]) != 0;
    let exp_ierr = parse_i32(toks[6]);
    let mut pos = 7;
    let x_or_dx = take_f32_vec(toks, &mut pos, if is_unif { 1 } else { nx });
    let y_vals = take_f32_vec(toks, &mut pos, nx);
    let exp_f1 = take_f32_vec(toks, &mut pos, 4 * nx);
    assert_eq!(pos, toks.len(), "BUILD_SG {cid}: unconsumed tokens");

    let mut f1 = pack_f1_sg(&y_vals);
    let max_nw = MP_WORK_SIZE.max(PM_WORK_SIZE);
    let mut work = vec![0.0_f32; nx * usize::try_from(max_nw).unwrap()];
    let ctx = format!("BUILD_SG {rname} {cid}");

    let ierr = match rname {
        "mk_pmcub_sg" => {
            mk_pmcub(&x_or_dx, nx, &mut f1, slopes_only, nwork, &mut work, cid)
        }
        "mk_pmcub4_sg" => {
            mk_pmcub4(&x_or_dx, &mut f1, slopes_only, nwork, &mut work, cid)
        }
        "mk_pmquad_sg" => {
            mk_pmquad(&x_or_dx, &mut f1, slopes_only, nwork, &mut work, cid)
        }
        "mk_pmlinear_sg" => {
            mk_pmlinear(&x_or_dx, &mut f1, slopes_only, nwork, &mut work, cid)
        }
        "mk_pmcub_uniform_sg" => mk_pmcub_uniform(
            x_or_dx[0],
            nx,
            &mut f1,
            slopes_only,
            nwork,
            &mut work,
            cid,
        ),
        "interp_pm_sg" => {
            interp_pm(&x_or_dx, nx, &mut f1, nwork, &mut work, cid)
        }
        "interp_pm_slopes_only_sg" => {
            interp_pm_slopes_only(&x_or_dx, nx, &mut f1, nwork, &mut work, cid)
        }
        "interp_pm_on_uniform_grid_sg" => interp_pm_on_uniform_grid(
            x_or_dx[0], nx, &mut f1, nwork, &mut work, cid,
        ),
        "m3_sg" => m3(
            &x_or_dx,
            nx,
            &mut f1,
            which,
            slopes_only,
            nwork,
            &mut work,
            cid,
        ),
        "m3_on_uniform_grid_sg" => m3_on_uniform_grid(
            x_or_dx[0],
            nx,
            &mut f1,
            which,
            slopes_only,
            nwork,
            &mut work,
            cid,
        ),
        "interp_m3_sg" => {
            interp_m3(&x_or_dx, nx, &mut f1, which, nwork, &mut work, cid)
        }
        "interp_m3a_sg" => {
            interp_m3a(&x_or_dx, nx, &mut f1, nwork, &mut work, cid)
        }
        "interp_m3b_sg" => {
            interp_m3b(&x_or_dx, nx, &mut f1, nwork, &mut work, cid)
        }
        "interp_m3q_sg" => {
            interp_m3q(&x_or_dx, nx, &mut f1, nwork, &mut work, cid)
        }
        "interp_m3_on_uniform_grid_sg" => interp_m3_on_uniform_grid(
            x_or_dx[0], nx, &mut f1, which, nwork, &mut work, cid,
        ),
        "interp_m3a_on_uniform_grid_sg" => interp_m3a_on_uniform_grid(
            x_or_dx[0], nx, &mut f1, nwork, &mut work, cid,
        ),
        "interp_m3b_on_uniform_grid_sg" => interp_m3b_on_uniform_grid(
            x_or_dx[0], nx, &mut f1, nwork, &mut work, cid,
        ),
        "interp_m3q_on_uniform_grid_sg" => interp_m3q_on_uniform_grid(
            x_or_dx[0], nx, &mut f1, nwork, &mut work, cid,
        ),
        other => panic!("unknown BUILD_SG routine `{other}`"),
    };
    assert_eq!(ierr, exp_ierr, "{ctx}: ierr mismatch");
    eq32_slice(&ctx, &f1, &exp_f1);
}

fn check_build_ad(cid: &str, toks: &[&str]) {
    let rname = toks[0];
    let nx = parse_usize(toks[1]);
    let slopes_only = parse_i32(toks[2]) != 0;
    let which = parse_i32(toks[3]);
    let nwork = parse_i32(toks[4]);
    let is_unif = parse_i32(toks[5]) != 0;
    let exp_ierr = parse_i32(toks[6]);
    let mut pos = 7;
    let x_or_dx = take_ad_vec(toks, &mut pos, if is_unif { 1 } else { nx });
    let y_vals = take_ad_vec(toks, &mut pos, nx);
    let exp_f1 = take_ad_vec(toks, &mut pos, 4 * nx);
    assert_eq!(pos, toks.len(), "BUILD_AD {cid}: unconsumed tokens");

    let mut f1 = pack_f1_ad(&y_vals);
    let max_nw = MP_WORK_SIZE.max(PM_WORK_SIZE);
    let mut work =
        vec![Ad::new(Dual::from(0.0)); nx * usize::try_from(max_nw).unwrap()];
    let ctx = format!("BUILD_AD {rname} {cid}");

    let ierr = match rname {
        "mk_pmcub_autodiff" => {
            mk_pmcub(&x_or_dx, nx, &mut f1, slopes_only, nwork, &mut work, cid)
        }
        "mk_pmcub4_ad" => {
            mk_pmcub4(&x_or_dx, &mut f1, slopes_only, nwork, &mut work, cid)
        }
        "mk_pmquad_ad" => {
            mk_pmquad(&x_or_dx, &mut f1, slopes_only, nwork, &mut work, cid)
        }
        "mk_pmlinear_ad" => {
            mk_pmlinear(&x_or_dx, &mut f1, slopes_only, nwork, &mut work, cid)
        }
        "mk_pmcub_uniform_ad" => mk_pmcub_uniform(
            x_or_dx[0],
            nx,
            &mut f1,
            slopes_only,
            nwork,
            &mut work,
            cid,
        ),
        "interp_pm_autodiff" => {
            interp_pm(&x_or_dx, nx, &mut f1, nwork, &mut work, cid)
        }
        "m3_autodiff" => m3(
            &x_or_dx,
            nx,
            &mut f1,
            which,
            slopes_only,
            nwork,
            &mut work,
            cid,
        ),
        "m3_on_uniform_grid_autodiff" => m3_on_uniform_grid(
            x_or_dx[0],
            nx,
            &mut f1,
            which,
            slopes_only,
            nwork,
            &mut work,
            cid,
        ),
        "interp_m3_autodiff" => {
            interp_m3(&x_or_dx, nx, &mut f1, which, nwork, &mut work, cid)
        }
        "interp_m3a_autodiff" => {
            interp_m3a(&x_or_dx, nx, &mut f1, nwork, &mut work, cid)
        }
        "interp_m3b_autodiff" => {
            interp_m3b(&x_or_dx, nx, &mut f1, nwork, &mut work, cid)
        }
        "interp_m3q_autodiff" => {
            interp_m3q(&x_or_dx, nx, &mut f1, nwork, &mut work, cid)
        }
        "interp_m3_on_uniform_grid_autodiff" => interp_m3_on_uniform_grid(
            x_or_dx[0], nx, &mut f1, which, nwork, &mut work, cid,
        ),
        "interp_m3a_on_uniform_grid_autodiff" => interp_m3a_on_uniform_grid(
            x_or_dx[0], nx, &mut f1, nwork, &mut work, cid,
        ),
        "interp_m3b_on_uniform_grid_autodiff" => interp_m3b_on_uniform_grid(
            x_or_dx[0], nx, &mut f1, nwork, &mut work, cid,
        ),
        "interp_m3q_on_uniform_grid_autodiff" => interp_m3q_on_uniform_grid(
            x_or_dx[0], nx, &mut f1, nwork, &mut work, cid,
        ),
        other => panic!("unknown BUILD_AD routine `{other}`"),
    };
    assert_eq!(ierr, exp_ierr, "{ctx}: ierr mismatch");
    eq_ad_slice(&ctx, &f1, &exp_f1);
}

fn check_eval_val_dp(cid: &str, toks: &[&str]) {
    let rname = toks[0];
    let nx = parse_usize(toks[1]);
    let nv = parse_usize(toks[2]);
    let exp_ierr = parse_i32(toks[3]);
    let mut pos = 4;
    let x_tab = take_f64_vec(toks, &mut pos, nx);
    let f1 = take_f64_vec(toks, &mut pos, 4 * nx);
    let xq = take_f64_vec(toks, &mut pos, nv);
    let exp_v = take_f64_vec(toks, &mut pos, nv);
    assert_eq!(pos, toks.len());
    let ctx = format!("EVAL_VAL_DP {rname} {cid}");

    let mut vals = vec![0.0_f64; nv];
    let ierr = match rname {
        "do_interp_values" => {
            do_interp_values(&x_tab, nx, &f1, nv, &xq, &mut vals)
        }
        "interp_values" => {
            let api_v =
                api_interp_values(&x_tab, &to_coeffs(&f1), &xq).unwrap();
            eq64_slice(&format!("{ctx} api"), &api_v, &exp_v);
            interp_values(&x_tab, nx, &f1, nv, &xq, &mut vals)
        }
        "interp_value" => {
            let api_v =
                api_interp_value(&x_tab, &to_coeffs(&f1), xq[0]).unwrap();
            eq64(&format!("{ctx} api"), api_v, exp_v[0]);
            let (val, err) = interp_value(&x_tab, nx, &f1, xq[0]);
            vals[0] = val;
            err
        }
        other => panic!("unknown EVAL_VAL_DP `{other}`"),
    };
    assert_eq!(ierr, exp_ierr, "{ctx}: ierr");
    eq64_slice(&ctx, &vals, &exp_v);
}

fn check_eval_vs_dp(cid: &str, toks: &[&str]) {
    let rname = toks[0];
    let nx = parse_usize(toks[1]);
    let nv = parse_usize(toks[2]);
    let exp_ierr = parse_i32(toks[3]);
    let mut pos = 4;
    let x_tab = take_f64_vec(toks, &mut pos, nx);
    let f1 = take_f64_vec(toks, &mut pos, 4 * nx);
    let xq = take_f64_vec(toks, &mut pos, nv);
    let exp_v = take_f64_vec(toks, &mut pos, nv);
    let exp_s = take_f64_vec(toks, &mut pos, nv);
    assert_eq!(pos, toks.len());
    let ctx = format!("EVAL_VS_DP {rname} {cid}");

    let (mut vals, mut slopes) = (vec![0.0_f64; nv], vec![0.0_f64; nv]);
    let ierr = match rname {
        "do_interp_values_and_slopes" => do_interp_values_and_slopes(
            &x_tab,
            nx,
            &f1,
            nv,
            &xq,
            &mut vals,
            &mut slopes,
        ),
        "interp_values_and_slopes" => {
            let (av, asl) =
                api_interp_values_and_slopes(&x_tab, &to_coeffs(&f1), &xq)
                    .unwrap();
            eq64_slice(&format!("{ctx} api v"), &av, &exp_v);
            eq64_slice(&format!("{ctx} api s"), &asl, &exp_s);
            interp_values_and_slopes(
                &x_tab,
                nx,
                &f1,
                nv,
                &xq,
                &mut vals,
                &mut slopes,
            )
        }
        "interp_value_and_slope" => {
            let (av, asl) =
                api_interp_value_and_slope(&x_tab, &to_coeffs(&f1), xq[0])
                    .unwrap();
            eq64(&format!("{ctx} api v"), av, exp_v[0]);
            eq64(&format!("{ctx} api s"), asl, exp_s[0]);
            let (val, sl, err) = interp_value_and_slope(&x_tab, nx, &f1, xq[0]);
            vals[0] = val;
            slopes[0] = sl;
            err
        }
        other => panic!("unknown EVAL_VS_DP `{other}`"),
    };
    assert_eq!(ierr, exp_ierr, "{ctx}: ierr");
    eq64_slice(&format!("{ctx} vals"), &vals, &exp_v);
    eq64_slice(&format!("{ctx} slopes"), &slopes, &exp_s);
}

fn check_intg_dp(cid: &str, toks: &[&str]) {
    let rname = toks[0];
    let nx = parse_usize(toks[1]);
    let nv = parse_usize(toks[2]);
    let exp_ierr = parse_i32(toks[3]);
    let mut pos = 4;
    let x_tab = take_f64_vec(toks, &mut pos, nx);
    let f1 = take_f64_vec(toks, &mut pos, 4 * nx);
    let xq = take_f64_vec(toks, &mut pos, nv);
    let exp_v = take_f64_vec(toks, &mut pos, nv);
    assert_eq!(pos, toks.len());
    let ctx = format!("INTG_DP {rname} {cid}");

    let mut vals = vec![0.0_f64; nv];
    let ierr = match rname {
        "do_integrate_values" => {
            do_integrate_values(&x_tab, nx, &f1, nv, &xq, &mut vals)
        }
        "integrate_values" => {
            let api_res = api_integrate_values(&x_tab, &to_coeffs(&f1), &xq);
            if exp_ierr == 0 {
                eq64_slice(&format!("{ctx} api"), &api_res.unwrap(), &exp_v);
            } else {
                assert!(api_res.is_err(), "{ctx} api expected err");
            }
            integrate_values(&x_tab, nx, &f1, nv, &xq, &mut vals)
        }
        other => panic!("unknown INTG_DP `{other}`"),
    };
    assert_eq!(ierr, exp_ierr, "{ctx}: ierr");
    if exp_ierr == 0 {
        eq64_slice(&ctx, &vals, &exp_v);
    }
}

fn check_eval2_dp(
    ctx: &str,
    rname: &str,
    x_tab: &[f64],
    tables: &[Vec<f64>],
    xq: &[f64],
    exp: &[Vec<f64>],
) -> i32 {
    let (nx, nv) = (x_tab.len(), xq.len());
    let fref: [&[f64]; 2] = [&tables[0], &tables[1]];
    let mut out = vec![vec![0.0_f64; nv]; 4];
    let [o0, o1, o2, o3] = out.as_mut_slice() else {
        unreachable!()
    };
    let ierr = match rname {
        "do_interp2_values_and_slopes" => do_interp2_values_and_slopes(
            x_tab,
            nx,
            fref,
            nv,
            xq,
            [o0, o1, o2, o3],
        ),
        "interp2_values_and_slopes" => {
            interp2_values_and_slopes(x_tab, nx, fref, nv, xq, [o0, o1, o2, o3])
        }
        "interp2_value_and_slope" => {
            let (res, err) = interp2_value_and_slope(x_tab, nx, fref, xq[0]);
            for (slot, val) in out.iter_mut().zip(res) {
                slot[0] = val;
            }
            err
        }
        other => panic!("bad ntab=2 `{other}`"),
    };
    for (idx, actual) in out.iter().enumerate() {
        eq64_slice(&format!("{ctx}[{idx}]"), actual, &exp[idx]);
    }
    ierr
}

fn check_eval3_dp(
    ctx: &str,
    rname: &str,
    x_tab: &[f64],
    tables: &[Vec<f64>],
    xq: &[f64],
    exp: &[Vec<f64>],
) -> i32 {
    let (nx, nv) = (x_tab.len(), xq.len());
    let fref: [&[f64]; 3] = [&tables[0], &tables[1], &tables[2]];
    let mut out = vec![vec![0.0_f64; nv]; 6];
    let [o0, o1, o2, o3, o4, o5] = out.as_mut_slice() else {
        unreachable!()
    };
    let ierr = match rname {
        "do_interp3_values_and_slopes" => do_interp3_values_and_slopes(
            x_tab,
            nx,
            fref,
            nv,
            xq,
            [o0, o1, o2, o3, o4, o5],
        ),
        "interp3_values_and_slopes" => interp3_values_and_slopes(
            x_tab,
            nx,
            fref,
            nv,
            xq,
            [o0, o1, o2, o3, o4, o5],
        ),
        "interp3_value_and_slope" => {
            let (res, err) = interp3_value_and_slope(x_tab, nx, fref, xq[0]);
            for (slot, val) in out.iter_mut().zip(res) {
                slot[0] = val;
            }
            err
        }
        other => panic!("bad ntab=3 `{other}`"),
    };
    for (idx, actual) in out.iter().enumerate() {
        eq64_slice(&format!("{ctx}[{idx}]"), actual, &exp[idx]);
    }
    ierr
}

fn check_eval6_dp(
    ctx: &str,
    rname: &str,
    x_tab: &[f64],
    tables: &[Vec<f64>],
    xq: &[f64],
    exp: &[Vec<f64>],
) -> i32 {
    let (nx, nv) = (x_tab.len(), xq.len());
    let fref: [&[f64]; 6] = [
        &tables[0], &tables[1], &tables[2], &tables[3], &tables[4], &tables[5],
    ];
    let mut out = vec![vec![0.0_f64; nv]; 12];
    let [o0, o1, o2, o3, o4, o5, o6, o7, o8, o9, o10, o11] = out.as_mut_slice()
    else {
        unreachable!()
    };
    let ierr = match rname {
        "do_interp6_values_and_slopes" => do_interp6_values_and_slopes(
            x_tab,
            nx,
            fref,
            nv,
            xq,
            [o0, o1, o2, o3, o4, o5, o6, o7, o8, o9, o10, o11],
        ),
        "interp6_values_and_slopes" => interp6_values_and_slopes(
            x_tab,
            nx,
            fref,
            nv,
            xq,
            [o0, o1, o2, o3, o4, o5, o6, o7, o8, o9, o10, o11],
        ),
        "interp6_value_and_slope" => {
            let (res, err) = interp6_value_and_slope(x_tab, nx, fref, xq[0]);
            for (slot, val) in out.iter_mut().zip(res) {
                slot[0] = val;
            }
            err
        }
        other => panic!("bad ntab=6 `{other}`"),
    };
    for (idx, actual) in out.iter().enumerate() {
        eq64_slice(&format!("{ctx}[{idx}]"), actual, &exp[idx]);
    }
    ierr
}

fn check_eval_multi_dp(cid: &str, toks: &[&str]) {
    let rname = toks[0];
    let ntab = parse_usize(toks[1]);
    let nx = parse_usize(toks[2]);
    let nv = parse_usize(toks[3]);
    let exp_ierr = parse_i32(toks[4]);
    let mut pos = 5;
    let x_tab = take_f64_vec(toks, &mut pos, nx);
    let tables: Vec<Vec<f64>> = (0..ntab)
        .map(|_| take_f64_vec(toks, &mut pos, 4 * nx))
        .collect();
    let xq = take_f64_vec(toks, &mut pos, nv);
    let exp: Vec<Vec<f64>> = (0..2 * ntab)
        .map(|_| take_f64_vec(toks, &mut pos, nv))
        .collect();
    assert_eq!(pos, toks.len(), "EVAL_MULTI_DP {cid}: unconsumed");
    let ctx = format!("EVAL_MULTI_DP {rname} {cid}");

    let ierr = match ntab {
        2 => check_eval2_dp(&ctx, rname, &x_tab, &tables, &xq, &exp),
        3 => check_eval3_dp(&ctx, rname, &x_tab, &tables, &xq, &exp),
        6 => check_eval6_dp(&ctx, rname, &x_tab, &tables, &xq, &exp),
        _ => panic!("unexpected ntab {ntab}"),
    };
    assert_eq!(ierr, exp_ierr, "{ctx}: ierr");
}

fn check_eval_val_or_intg_sg(sec: &str, cid: &str, toks: &[&str]) {
    let rname = toks[0];
    let nx = parse_usize(toks[1]);
    let nv = parse_usize(toks[2]);
    let exp_ierr = parse_i32(toks[3]);
    let mut pos = 4;
    let x_tab = take_f32_vec(toks, &mut pos, nx);
    let f1 = take_f32_vec(toks, &mut pos, 4 * nx);
    let xq = take_f32_vec(toks, &mut pos, nv);
    let exp_v = take_f32_vec(toks, &mut pos, nv);
    assert_eq!(pos, toks.len());
    let ctx = format!("{sec} {rname} {cid}");

    let mut vals = vec![0.0_f32; nv];
    let ierr = match rname {
        "do_interp_values_sg" => {
            do_interp_values(&x_tab, nx, &f1, nv, &xq, &mut vals)
        }
        "interp_values_sg" => {
            interp_values(&x_tab, nx, &f1, nv, &xq, &mut vals)
        }
        "interp_value_sg" => {
            let (val, err) = interp_value(&x_tab, nx, &f1, xq[0]);
            vals[0] = val;
            err
        }
        "do_integrate_values_sg" => {
            do_integrate_values(&x_tab, nx, &f1, nv, &xq, &mut vals)
        }
        "integrate_values_sg" => {
            integrate_values(&x_tab, nx, &f1, nv, &xq, &mut vals)
        }
        other => panic!("unknown {sec} `{other}`"),
    };
    assert_eq!(ierr, exp_ierr, "{ctx}: ierr");
    if exp_ierr == 0 {
        eq32_slice(&ctx, &vals, &exp_v);
    }
}

fn check_eval_vs_sg(cid: &str, toks: &[&str]) {
    let rname = toks[0];
    let nx = parse_usize(toks[1]);
    let nv = parse_usize(toks[2]);
    let exp_ierr = parse_i32(toks[3]);
    let mut pos = 4;
    let x_tab = take_f32_vec(toks, &mut pos, nx);
    let f1 = take_f32_vec(toks, &mut pos, 4 * nx);
    let xq = take_f32_vec(toks, &mut pos, nv);
    let exp_v = take_f32_vec(toks, &mut pos, nv);
    let exp_s = take_f32_vec(toks, &mut pos, nv);
    assert_eq!(pos, toks.len());
    let ctx = format!("EVAL_VS_SG {rname} {cid}");

    let (mut vals, mut slopes) = (vec![0.0_f32; nv], vec![0.0_f32; nv]);
    let ierr = match rname {
        "do_interp_values_and_slopes_sg" => do_interp_values_and_slopes(
            &x_tab,
            nx,
            &f1,
            nv,
            &xq,
            &mut vals,
            &mut slopes,
        ),
        "interp_values_and_slopes_sg" => interp_values_and_slopes(
            &x_tab,
            nx,
            &f1,
            nv,
            &xq,
            &mut vals,
            &mut slopes,
        ),
        "interp_value_and_slope_sg" => {
            let (val, sl, err) = interp_value_and_slope(&x_tab, nx, &f1, xq[0]);
            vals[0] = val;
            slopes[0] = sl;
            err
        }
        other => panic!("unknown EVAL_VS_SG `{other}`"),
    };
    assert_eq!(ierr, exp_ierr, "{ctx}: ierr");
    eq32_slice(&format!("{ctx} vals"), &vals, &exp_v);
    eq32_slice(&format!("{ctx} slopes"), &slopes, &exp_s);
}

fn check_eval_val_ad(cid: &str, toks: &[&str]) {
    let rname = toks[0];
    let nx = parse_usize(toks[1]);
    let nv = parse_usize(toks[2]);
    let exp_ierr = parse_i32(toks[3]);
    let mut pos = 4;
    let x_tab = take_ad_vec(toks, &mut pos, nx);
    let f1 = take_ad_vec(toks, &mut pos, 4 * nx);
    let xq = take_ad_vec(toks, &mut pos, nv);
    let exp_v = take_ad_vec(toks, &mut pos, nv);
    assert_eq!(pos, toks.len());
    let ctx = format!("EVAL_VAL_AD {rname} {cid}");

    let mut vals = vec![Ad::new(Dual::from(0.0)); nv];
    let ierr = match rname {
        "do_interp_values_autodiff" => {
            do_interp_values(&x_tab, nx, &f1, nv, &xq, &mut vals)
        }
        "interp_values_autodiff" => {
            interp_values(&x_tab, nx, &f1, nv, &xq, &mut vals)
        }
        other => panic!("unknown EVAL_VAL_AD `{other}`"),
    };
    assert_eq!(ierr, exp_ierr, "{ctx}: ierr");
    eq_ad_slice(&ctx, &vals, &exp_v);
}

fn check_vec_dp(cid: &str, toks: &[&str]) {
    let rname = toks[0];
    let n_old = parse_usize(toks[1]);
    let n_new = parse_usize(toks[2]);
    let nwork = parse_i32(toks[3]);
    let exp_ierr = parse_i32(toks[4]);
    let mut pos = 5;
    let xo = take_f64_vec(toks, &mut pos, n_old);
    let vo = take_f64_vec(toks, &mut pos, n_old);
    let xn = take_f64_vec(toks, &mut pos, n_new);
    let exp = take_f64_vec(toks, &mut pos, n_new);
    assert_eq!(pos, toks.len());
    let ctx = format!("VEC_DP {rname} {cid}");

    let mut vn = vec![0.0_f64; n_new];
    let mut work = vec![0.0_f64; n_old * usize::try_from(nwork).unwrap()];
    let ierr = match rname {
        "interpolate_vector_pm" => {
            let api_res = api_interpolate_vector_pm(&xo, &vo, &xn);
            eq64_slice(&format!("{ctx} api"), &api_res.unwrap(), &exp);
            interpolate_vector_pm(
                n_old, &xo, n_new, &xn, &vo, &mut vn, &mut work, cid,
            )
        }
        "interp_pm" => {
            let api_res = api_interpolate_vector(&xo, &vo, &xn, api_interp_pm);
            if exp_ierr == 0 {
                eq64_slice(&format!("{ctx} api"), &api_res.unwrap(), &exp);
            } else {
                assert!(api_res.is_err());
            }
            let mut cb = |xs: &[f64],
                          nx: usize,
                          f1: &mut [f64],
                          nw: i32,
                          wk: &mut [f64],
                          tag: &str| {
                interp_pm(xs, nx, f1, nw, wk, tag)
            };
            interpolate_vector(
                n_old, &xo, n_new, &xn, &vo, &mut vn, &mut cb, nwork,
                &mut work, cid,
            )
        }
        "interp_m3a" | "interp_m3b" | "interp_m3q" => {
            let builder = match rname {
                "interp_m3a" => api_interp_m3a,
                "interp_m3b" => api_interp_m3b,
                _ => api_interp_m3q,
            };
            let api_res = api_interpolate_vector(&xo, &vo, &xn, builder);
            eq64_slice(&format!("{ctx} api"), &api_res.unwrap(), &exp);
            let mut cb = |xs: &[f64],
                          nx: usize,
                          f1: &mut [f64],
                          nw: i32,
                          wk: &mut [f64],
                          tag: &str| match rname {
                "interp_m3a" => interp_m3a(xs, nx, f1, nw, wk, tag),
                "interp_m3b" => interp_m3b(xs, nx, f1, nw, wk, tag),
                _ => interp_m3q(xs, nx, f1, nw, wk, tag),
            };
            interpolate_vector(
                n_old, &xo, n_new, &xn, &vo, &mut vn, &mut cb, nwork,
                &mut work, cid,
            )
        }
        other => panic!("unknown VEC_DP `{other}`"),
    };
    assert_eq!(ierr, exp_ierr, "{ctx}: ierr");
    if exp_ierr == 0 {
        eq64_slice(&ctx, &vn, &exp);
    }
}

fn check_vec_sg(cid: &str, toks: &[&str]) {
    let rname = toks[0];
    let n_old = parse_usize(toks[1]);
    let n_new = parse_usize(toks[2]);
    let nwork = parse_i32(toks[3]);
    let exp_ierr = parse_i32(toks[4]);
    let mut pos = 5;
    let xo = take_f32_vec(toks, &mut pos, n_old);
    let vo = take_f32_vec(toks, &mut pos, n_old);
    let xn = take_f32_vec(toks, &mut pos, n_new);
    let exp = take_f32_vec(toks, &mut pos, n_new);
    assert_eq!(pos, toks.len());
    let ctx = format!("VEC_SG {rname} {cid}");

    let mut vn = vec![0.0_f32; n_new];
    let mut work = vec![0.0_f32; n_old * usize::try_from(nwork).unwrap()];
    let ierr = match rname {
        "interpolate_vector_pm_sg" => interpolate_vector_pm(
            n_old, &xo, n_new, &xn, &vo, &mut vn, &mut work, cid,
        ),
        "interp_m3q_sg" => {
            let mut cb = |xs: &[f32],
                          nx: usize,
                          f1: &mut [f32],
                          nw: i32,
                          wk: &mut [f32],
                          tag: &str| {
                interp_m3q(xs, nx, f1, nw, wk, tag)
            };
            interpolate_vector(
                n_old, &xo, n_new, &xn, &vo, &mut vn, &mut cb, nwork,
                &mut work, cid,
            )
        }
        other => panic!("unknown VEC_SG `{other}`"),
    };
    assert_eq!(ierr, exp_ierr, "{ctx}: ierr");
    eq32_slice(&ctx, &vn, &exp);
}

fn check_vec_ad(cid: &str, toks: &[&str]) {
    let rname = toks[0];
    let n_old = parse_usize(toks[1]);
    let n_new = parse_usize(toks[2]);
    let nwork = parse_i32(toks[3]);
    let exp_ierr = parse_i32(toks[4]);
    let mut pos = 5;
    let xo = take_ad_vec(toks, &mut pos, n_old);
    let vo = take_ad_vec(toks, &mut pos, n_old);
    let xn = take_ad_vec(toks, &mut pos, n_new);
    let exp = take_ad_vec(toks, &mut pos, n_new);
    assert_eq!(pos, toks.len());
    let ctx = format!("VEC_AD {rname} {cid}");

    let mut vn = vec![Ad::new(Dual::from(0.0)); n_new];
    let mut work =
        vec![Ad::new(Dual::from(0.0)); n_old * usize::try_from(nwork).unwrap()];
    let ierr = match rname {
        "interp_pm_ad" => {
            let to_dual = |slice: &[Ad]| -> Vec<AutoDiffReal2VarOrder1> {
                slice.iter().map(|ad| ad.d).collect()
            };
            let api_res = api_interpolate_vector_pm_autodiff(
                &to_dual(&xo),
                &to_dual(&vo),
                &to_dual(&xn),
            )
            .unwrap();
            let wrapped: Vec<Ad> = api_res.into_iter().map(Ad::new).collect();
            eq_ad_slice(&format!("{ctx} api"), &wrapped, &exp);
            let mut cb = |xs: &[Ad],
                          nx: usize,
                          f1: &mut [Ad],
                          nw: i32,
                          wk: &mut [Ad],
                          tag: &str| {
                interp_pm(xs, nx, f1, nw, wk, tag)
            };
            interpolate_vector(
                n_old, &xo, n_new, &xn, &vo, &mut vn, &mut cb, nwork,
                &mut work, cid,
            )
        }
        "interp_m3q_ad" => {
            let mut cb = |xs: &[Ad],
                          nx: usize,
                          f1: &mut [Ad],
                          nw: i32,
                          wk: &mut [Ad],
                          tag: &str| {
                interp_m3q(xs, nx, f1, nw, wk, tag)
            };
            interpolate_vector(
                n_old, &xo, n_new, &xn, &vo, &mut vn, &mut cb, nwork,
                &mut work, cid,
            )
        }
        other => panic!("unknown VEC_AD `{other}`"),
    };
    assert_eq!(ierr, exp_ierr, "{ctx}: ierr");
    eq_ad_slice(&ctx, &vn, &exp);
}

fn check_stencil_dp(cid: &str, toks: &[&str]) {
    let rname = toks[0];
    let exp_ierr = parse_i32(toks[1]);
    let mut pos = 2;
    let ctx = format!("STENCIL_DP {rname} {cid}");
    match rname {
        "interp_4_to_1" => {
            let vals = take_f64_vec(toks, &mut pos, 9);
            let (out, ierr) = interp_4_to_1(
                vals[0], vals[1], vals[2], vals[3], vals[4], vals[5], vals[6],
                vals[7], cid,
            );
            assert_eq!(ierr, exp_ierr, "{ctx}: ierr");
            if exp_ierr == 0 {
                eq64(&ctx, out, vals[8]);
                let av = api_interp_4_to_1(
                    vals[0], vals[1], vals[2], vals[3], vals[4], vals[5],
                    vals[6], vals[7],
                )
                .unwrap();
                eq64(&format!("{ctx} api"), av, vals[8]);
            } else {
                assert!(api_interp_4_to_1(
                    vals[0], vals[1], vals[2], vals[3], vals[4], vals[5],
                    vals[6], vals[7],
                )
                .is_err());
            }
        }
        "interp_3_to_1" => {
            let vals = take_f64_vec(toks, &mut pos, 7);
            let (out, ierr) = interp_3_to_1(
                vals[0], vals[1], vals[2], vals[3], vals[4], vals[5], cid,
            );
            assert_eq!(ierr, exp_ierr, "{ctx}: ierr");
            if exp_ierr == 0 {
                eq64(&ctx, out, vals[6]);
                let av = api_interp_3_to_1(
                    vals[0], vals[1], vals[2], vals[3], vals[4], vals[5],
                )
                .unwrap();
                eq64(&format!("{ctx} api"), av, vals[6]);
            } else {
                assert!(api_interp_3_to_1(
                    vals[0], vals[1], vals[2], vals[3], vals[4], vals[5],
                )
                .is_err());
            }
        }
        "interp_3_to_2" => {
            let vals = take_f64_vec(toks, &mut pos, 9);
            let (out0, out1, ierr) = interp_3_to_2(
                vals[0], vals[1], vals[2], vals[3], vals[4], vals[5], vals[6],
                cid,
            );
            assert_eq!(ierr, exp_ierr, "{ctx}: ierr");
            if exp_ierr == 0 {
                eq64(&format!("{ctx}.0"), out0, vals[7]);
                eq64(&format!("{ctx}.1"), out1, vals[8]);
                let (api0, api1) = api_interp_3_to_2(
                    vals[0], vals[1], vals[2], vals[3], vals[4], vals[5],
                    vals[6],
                )
                .unwrap();
                eq64(&format!("{ctx} api.0"), api0, vals[7]);
                eq64(&format!("{ctx} api.1"), api1, vals[8]);
            } else {
                assert!(api_interp_3_to_2(
                    vals[0], vals[1], vals[2], vals[3], vals[4], vals[5],
                    vals[6],
                )
                .is_err());
            }
        }
        other => panic!("unknown STENCIL_DP `{other}`"),
    }
    assert_eq!(pos, toks.len());
}

fn check_stencil_sg(cid: &str, toks: &[&str]) {
    let rname = toks[0];
    let exp_ierr = parse_i32(toks[1]);
    let mut pos = 2;
    let ctx = format!("STENCIL_SG {rname} {cid}");
    match rname {
        "interp_4_to_1_sg" => {
            let vals = take_f32_vec(toks, &mut pos, 9);
            let (out, ierr) = interp_4_to_1(
                vals[0], vals[1], vals[2], vals[3], vals[4], vals[5], vals[6],
                vals[7], cid,
            );
            assert_eq!(ierr, exp_ierr, "{ctx}: ierr");
            if exp_ierr == 0 {
                eq32(&ctx, out, vals[8]);
            }
        }
        "interp_3_to_1_sg" => {
            let vals = take_f32_vec(toks, &mut pos, 7);
            let (out, ierr) = interp_3_to_1(
                vals[0], vals[1], vals[2], vals[3], vals[4], vals[5], cid,
            );
            assert_eq!(ierr, exp_ierr, "{ctx}: ierr");
            if exp_ierr == 0 {
                eq32(&ctx, out, vals[6]);
            }
        }
        "interp_3_to_2_sg" => {
            let vals = take_f32_vec(toks, &mut pos, 9);
            let (out0, out1, ierr) = interp_3_to_2(
                vals[0], vals[1], vals[2], vals[3], vals[4], vals[5], vals[6],
                cid,
            );
            assert_eq!(ierr, exp_ierr, "{ctx}: ierr");
            if exp_ierr == 0 {
                eq32(&format!("{ctx}.0"), out0, vals[7]);
                eq32(&format!("{ctx}.1"), out1, vals[8]);
            }
        }
        other => panic!("unknown STENCIL_SG `{other}`"),
    }
    assert_eq!(pos, toks.len());
}

#[test]
fn test_mesa_26_4_1_interp_1d_r2_oracles_zero_ulp() {
    let path = tsv_path();
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    let mut consumed = 0usize;

    for (lineno, raw_line) in text.lines().enumerate() {
        let line = raw_line.trim_end();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        assert_eq!(
            cols.len(),
            3,
            "line {}: expected 3 tab-separated columns, got {}",
            lineno + 1,
            cols.len()
        );
        let (sec, cid, payload) = (cols[0], cols[1], cols[2]);
        let toks: Vec<&str> = payload.split_whitespace().collect();
        match sec {
            "SELF" => check_self(cid, &toks),
            "LIM1_DP" | "LIM1_SG" | "LIM1_AD" => check_lim1(sec, cid, &toks),
            "LIMV_DP" | "LIMV_SG" | "LIMV_AD" => check_limv(sec, cid, &toks),
            "LP3" | "LP4" | "PT4_DP" | "PT4_SG" => {
                check_lp_and_pt4(sec, cid, &toks);
            }
            "BUILD_DP" => check_build_dp(cid, &toks),
            "BUILD_SG" => check_build_sg(cid, &toks),
            "BUILD_AD" => check_build_ad(cid, &toks),
            "EVAL_VAL_DP" => check_eval_val_dp(cid, &toks),
            "EVAL_VS_DP" => check_eval_vs_dp(cid, &toks),
            "INTG_DP" => check_intg_dp(cid, &toks),
            "EVAL_MULTI_DP" => check_eval_multi_dp(cid, &toks),
            "EVAL_VAL_SG" | "INTG_SG" => {
                check_eval_val_or_intg_sg(sec, cid, &toks);
            }
            "EVAL_VS_SG" => check_eval_vs_sg(cid, &toks),
            "EVAL_VAL_AD" => check_eval_val_ad(cid, &toks),
            "VEC_DP" => check_vec_dp(cid, &toks),
            "VEC_SG" => check_vec_sg(cid, &toks),
            "VEC_AD" => check_vec_ad(cid, &toks),
            "STENCIL_DP" => check_stencil_dp(cid, &toks),
            "STENCIL_SG" => check_stencil_sg(cid, &toks),
            other => panic!("line {}: unknown section `{other}`", lineno + 1),
        }
        consumed += 1;
    }

    assert_eq!(consumed, 1777, "must consume 100% of TSV data rows");

    // Verify tracked upstream UB guards (#1364, #1365).
    let mut vals_sg = [0.0_f32; 1];
    let mut slopes_sg = [0.0_f32; 1];
    assert_eq!(
        do_interp_values_and_slopes(
            &[1.0_f32],
            1,
            &[2.0_f32, 0.0, 0.0, 0.0],
            1,
            &[1.0_f32],
            &mut vals_sg,
            &mut slopes_sg,
        ),
        -1,
        "#1364: f32 do_interp_values_and_slopes nx==1 guard"
    );

    let xa = [Ad::new(Dual::from(2.0)), Ad::new(Dual::from(1.0))];
    let fa = vec![Ad::new(Dual::from(0.0)); 8];
    let qa = [Ad::new(Dual::from(1.5))];
    let mut va = [Ad::new(Dual::from(0.0))];
    assert_eq!(
        do_interp_values(&xa, 2, &fa, 1, &qa, &mut va),
        -1,
        "#1365: autodiff do_interp_values decreasing table guard"
    );
}
