// SPDX-License-Identifier: GPL-3.0-or-later
//! Wide MESA 26.4.1 `turb` Round-2 IEEE-754 bit-exact (`0`-ULP `to_bits()`)
//! oracle test suite (`#1556`).
//!
//! Consumes 100% of rows in
//! `benchmarks/fortran_mesa/turb_r2_oracles/mesa_26_4_1_turb_r2_oracles.tsv`
//! across all `turb`, `mlt`, `semiconvection`, `thermohaline`, `tdc`, and
//! `tdc_support` routines and edge cases.

#![forbid(unsafe_code)]
#![allow(
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::unreadable_literal
)]

use std::collections::HashMap;

use spyres_const::MixingType;
use spyres_turb::tdc::get_tdc_solution;
use spyres_turb::tdc_dual::{AutoDiffRealTdc, DualOrder1, TdcLift};
use spyres_turb::tdc_search::{
    af_bisection_search, bracket_plus_newton_search, dq_dz_bisection_search,
    q_bisection_search,
};
use spyres_turb::tdc_support::{
    compute_q, eval_af, eval_xis, flux_limiter_function, safe_tanh, set_y,
    TdcInfo,
};
use spyres_turb::thermohaline::{
    analytical_estimate_th, get_d_thermohaline, get_diff_coeffs, nr_solve,
    numu, thermohaline_rhs,
};
use spyres_turb::{
    set_mlt, set_semiconvection, set_tdc, set_thermohaline, DrivingSpecies,
    MltInputs, MltOption, MltParams, SemiconvectionInputs,
    SemiconvectionOption, SemiconvectionParams, TdcInputs, TdcParams,
    ThermohalineInputs, ThermohalineOption, ThermohalineParams,
};

const TSV: &str = include_str!(
    "../../../../benchmarks/fortran_mesa/turb_r2_oracles/mesa_26_4_1_turb_r2_oracles.tsv"
);

const NL: usize = 5;

fn parse_hex_f64(tok: &str) -> f64 {
    let bits = u64::from_str_radix(tok.trim(), 16)
        .unwrap_or_else(|e| panic!("bad hex token `{tok}`: {e}"));
    f64::from_bits(bits)
}

fn parse_hex_vec(s: &str) -> Vec<f64> {
    s.trim().split(',').map(parse_hex_f64).collect()
}

fn take_f64(vals: &[f64], idx: &mut usize) -> f64 {
    let v = vals[*idx];
    *idx += 1;
    v
}

fn take_star(vals: &[f64], idx: &mut usize) -> DualOrder1<33> {
    let val = take_f64(vals, idx);
    let mut d1 = [0.0_f64; 33];
    for slot in d1.iter_mut().take(NL) {
        *slot = take_f64(vals, idx);
    }
    DualOrder1 { val, d1 }
}

fn take_tdc(vals: &[f64], idx: &mut usize) -> AutoDiffRealTdc<33> {
    let val = take_f64(vals, idx);
    let d1val1 = take_f64(vals, idx);
    let mut d1_array = [0.0_f64; 33];
    for slot in d1_array.iter_mut().take(NL) {
        *slot = take_f64(vals, idx);
    }
    let mut d1val1_d1_array = [0.0_f64; 33];
    for slot in d1val1_d1_array.iter_mut().take(NL) {
        *slot = take_f64(vals, idx);
    }
    AutoDiffRealTdc {
        val,
        d1val1,
        d1_array,
        d1val1_d1_array,
    }
}

fn parse_meta(meta: &str) -> HashMap<&str, &str> {
    let mut map = HashMap::new();
    if meta == "-" {
        return map;
    }
    let bytes = meta.as_bytes();
    let mut in_brackets = false;
    let mut start = 0_usize;
    for (idx, &b) in bytes.iter().enumerate() {
        match b {
            b'[' => in_brackets = true,
            b']' => in_brackets = false,
            b';' if !in_brackets => {
                if let Some((k, v)) = meta[start..idx].split_once('=') {
                    map.insert(k, v);
                }
                start = idx + 1;
            }
            _ => {}
        }
    }
    if start < meta.len() {
        if let Some((k, v)) = meta[start..].split_once('=') {
            map.insert(k, v);
        }
    }
    map
}

fn meta_bool(meta: &HashMap<&str, &str>, key: &str) -> bool {
    matches!(meta.get(key).copied(), Some("T" | "1" | "true"))
}

fn meta_opt<'a>(meta: &'a HashMap<&str, &'a str>) -> &'a str {
    let raw = meta["opt"];
    raw.strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(raw)
}

fn meta_i32(meta: &HashMap<&str, &str>, key: &str) -> i32 {
    meta[key]
        .parse::<i32>()
        .unwrap_or_else(|e| panic!("bad meta int `{key}`: {e}"))
}

fn cmp_bits(
    errs: &mut Vec<String>,
    cid: &str,
    field: &str,
    got: f64,
    exp: f64,
) {
    if got.to_bits() != exp.to_bits() {
        errs.push(format!(
            "{cid} {field}: got {:016X} ({got:?}), expected {:016X} ({exp:?})",
            got.to_bits(),
            exp.to_bits()
        ));
    }
}

fn cmp_star(
    errs: &mut Vec<String>,
    cid: &str,
    field: &str,
    got: &DualOrder1<33>,
    exp: &DualOrder1<33>,
) {
    cmp_bits(errs, cid, &format!("{field}.val"), got.val, exp.val);
    for i in 0..NL {
        cmp_bits(errs, cid, &format!("{field}.d1[{i}]"), got.d1[i], exp.d1[i]);
    }
}

fn cmp_tdc(
    errs: &mut Vec<String>,
    cid: &str,
    field: &str,
    got: &AutoDiffRealTdc<33>,
    exp: &AutoDiffRealTdc<33>,
) {
    cmp_bits(errs, cid, &format!("{field}.val"), got.val, exp.val);
    cmp_bits(
        errs,
        cid,
        &format!("{field}.d1val1"),
        got.d1val1,
        exp.d1val1,
    );
    for i in 0..NL {
        cmp_bits(
            errs,
            cid,
            &format!("{field}.d1[{i}]"),
            got.d1_array[i],
            exp.d1_array[i],
        );
        cmp_bits(
            errs,
            cid,
            &format!("{field}.d1val1_d1[{i}]"),
            got.d1val1_d1_array[i],
            exp.d1val1_d1_array[i],
        );
    }
}

fn take_info_tdc(
    meta: &HashMap<&str, &str>,
    vals: &[f64],
    idx: &mut usize,
) -> TdcInfo<AutoDiffRealTdc<33>> {
    let alpha = take_f64(vals, idx);
    let ac = take_f64(vals, idx);
    let as_p = take_f64(vals, idx);
    let ad = take_f64(vals, idx);
    let ar = take_f64(vals, idx);
    let apt = take_f64(vals, idx);
    let dt = take_f64(vals, idx);
    let _e = take_f64(vals, idx);
    let a0 = take_tdc(vals, idx);
    let c0 = take_tdc(vals, idx);
    let l = take_tdc(vals, idx);
    let l0 = take_tdc(vals, idx);
    let gradl = take_tdc(vals, idx);
    let grada = take_tdc(vals, idx);
    let t = take_star(vals, idx).convert();
    let rho = take_star(vals, idx).convert();
    let dv = take_star(vals, idx).convert();
    let cp = take_star(vals, idx).convert();
    let kap = take_star(vals, idx).convert();
    let hp = take_star(vals, idx).convert();
    let gamma = take_star(vals, idx).convert();
    let eq_div_w = take_star(vals, idx).convert();
    let _p = take_star(vals, idx);
    let h = take_star(vals, idx).convert();
    TdcInfo {
        include_mlt_corr_to_tdc: meta_bool(meta, "corr"),
        use_tdc_enthalpy_flux_limiter: meta_bool(meta, "flim"),
        mixing_length_alpha: alpha,
        tdc_alpha_c: ac,
        tdc_alpha_s: as_p,
        tdc_alpha_d: ad,
        tdc_alpha_r: ar,
        tdc_alpha_pt: apt,
        dt,
        a0,
        c0,
        l,
        l0,
        gradl,
        grada,
        t,
        rho,
        dv,
        cp,
        kap,
        hp,
        gamma,
        eq_div_w,
        h,
    }
}

fn take_info_star(
    meta: &HashMap<&str, &str>,
    vals: &[f64],
    idx: &mut usize,
) -> TdcInfo<DualOrder1<33>> {
    let tdc = take_info_tdc(meta, vals, idx);
    let unconv = |x: AutoDiffRealTdc<33>| DualOrder1 {
        val: x.val,
        d1: x.d1_array,
    };
    TdcInfo {
        include_mlt_corr_to_tdc: tdc.include_mlt_corr_to_tdc,
        use_tdc_enthalpy_flux_limiter: tdc.use_tdc_enthalpy_flux_limiter,
        mixing_length_alpha: tdc.mixing_length_alpha,
        tdc_alpha_c: tdc.tdc_alpha_c,
        tdc_alpha_s: tdc.tdc_alpha_s,
        tdc_alpha_d: tdc.tdc_alpha_d,
        tdc_alpha_r: tdc.tdc_alpha_r,
        tdc_alpha_pt: tdc.tdc_alpha_pt,
        dt: tdc.dt,
        a0: unconv(tdc.a0),
        c0: unconv(tdc.c0),
        l: unconv(tdc.l),
        l0: unconv(tdc.l0),
        gradl: unconv(tdc.gradl),
        grada: unconv(tdc.grada),
        t: unconv(tdc.t),
        rho: unconv(tdc.rho),
        dv: unconv(tdc.dv),
        cp: unconv(tdc.cp),
        kap: unconv(tdc.kap),
        hp: unconv(tdc.hp),
        gamma: unconv(tdc.gamma),
        eq_div_w: unconv(tdc.eq_div_w),
        h: unconv(tdc.h),
    }
}

#[test]
fn test_turb_r2_oracles_zero_ulp() {
    let mut header_keys = Vec::new();
    let mut rows = Vec::new();
    for line in TSV.lines() {
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix('#') {
            assert!(
                !rest.to_ascii_lowercase().contains("self-generated")
                    && !rest
                        .to_ascii_lowercase()
                        .contains("regression snapshot"),
                "forbidden synthetic banner in TSV: {line}"
            );
            header_keys.push(rest.trim());
            continue;
        }
        if line.starts_with("kind\t") {
            continue;
        }
        rows.push(line);
    }

    for required in [
        "mesa_version: r26.4.1",
        "mesa_git_commit: c8c202662922a22b3efefa824473ad615c623afd",
        "mesasdk_version: x86_64-linux-26.6.1",
        "math_backend: CRMATH",
        "compiler:",
        "fflags:",
    ] {
        assert!(
            header_keys.iter().any(|h| h.starts_with(required)),
            "missing TSV provenance header `{required}`"
        );
    }

    let total_rows = rows.len();
    assert!(total_rows >= 300, "expected >= 300 rows, got {total_rows}");

    let mut consumed = 0_usize;
    let mut errs = Vec::new();

    for row in rows {
        let cols: Vec<&str> = row.split('\t').collect();
        assert_eq!(cols.len(), 5, "malformed TSV row: {row}");
        let (kind, cid, meta_raw, in_s, out_s) =
            (cols[0], cols[1], cols[2], cols[3], cols[4]);
        let meta = parse_meta(meta_raw);
        let inp = parse_hex_vec(in_s);
        let out = parse_hex_vec(out_s);
        let mut ii = 0_usize;
        let mut oi = 0_usize;

        match kind {
            "TDCS_Y" => {
                let z = take_tdc(&inp, &mut ii);
                let exp = take_tdc(&out, &mut oi);
                let got = set_y(meta_bool(&meta, "ypos"), z);
                cmp_tdc(&mut errs, cid, "set_y", &got, &exp);
            }
            "TDCS_TANH" => {
                let x = take_tdc(&inp, &mut ii);
                let exp = take_tdc(&out, &mut oi);
                let got = safe_tanh(x);
                cmp_tdc(&mut errs, cid, "safe_tanh", &got, &exp);
            }
            "TDCS_CONV" => {
                if meta["dir"] == "C" {
                    let s = take_star(&inp, &mut ii);
                    let exp = take_tdc(&out, &mut oi);
                    let got = s.convert();
                    cmp_tdc(&mut errs, cid, "convert", &got, &exp);
                    let f_lifted = s.val.convert();
                    cmp_bits(
                        &mut errs,
                        cid,
                        "f64_convert",
                        f_lifted.val,
                        exp.val,
                    );
                } else {
                    let z = take_tdc(&inp, &mut ii);
                    let exp = take_star(&out, &mut oi);
                    let got: DualOrder1<33> = DualOrder1::unconvert(z);
                    cmp_star(&mut errs, cid, "unconvert", &got, &exp);
                    let f_un = f64::unconvert(z.val.convert());
                    cmp_bits(&mut errs, cid, "f64_unconvert", f_un, exp.val);
                }
            }
            "TDCS_XIS" => {
                let info = take_info_tdc(&meta, &inp, &mut ii);
                let y = take_tdc(&inp, &mut ii);
                let exp0 = take_tdc(&out, &mut oi);
                let exp1 = take_tdc(&out, &mut oi);
                let exp2 = take_tdc(&out, &mut oi);
                let (xi0, xi1, xi2) = eval_xis(&info, y);
                cmp_tdc(&mut errs, cid, "xi0", &xi0, &exp0);
                cmp_tdc(&mut errs, cid, "xi1", &xi1, &exp1);
                cmp_tdc(&mut errs, cid, "xi2", &xi2, &exp2);
                if cid.starts_with("xis_flim_") {
                    let fl = flux_limiter_function(y);
                    cmp_bits(
                        &mut errs,
                        cid,
                        "flim_scalar_eq",
                        fl.val,
                        flux_limiter_function(y.val),
                    );
                }
            }
            "TDCS_AF" => {
                let dt = take_f64(&inp, &mut ii);
                let a0 = take_tdc(&inp, &mut ii);
                let xi0 = take_tdc(&inp, &mut ii);
                let xi1 = take_tdc(&inp, &mut ii);
                let xi2 = take_tdc(&inp, &mut ii);
                let exp = take_tdc(&out, &mut oi);
                let got = eval_af(dt, a0, xi0, xi1, xi2);
                cmp_tdc(&mut errs, cid, "eval_af", &got, &exp);
            }
            "TDCS_Q" => {
                let info = take_info_tdc(&meta, &inp, &mut ii);
                let y = take_tdc(&inp, &mut ii);
                let exp_q = take_tdc(&out, &mut oi);
                let exp_af = take_tdc(&out, &mut oi);
                let (q, af) = compute_q(&info, y);
                cmp_tdc(&mut errs, cid, "q", &q, &exp_q);
                cmp_tdc(&mut errs, cid, "af", &af, &exp_af);
            }
            "TDCS_QBIS" => {
                let info_s = take_info_star(&meta, &inp, &mut ii);
                let mut lb = take_tdc(&inp, &mut ii).val;
                let mut ub = take_tdc(&inp, &mut ii).val;
                let exp_lb = take_tdc(&out, &mut oi).val;
                let exp_ub = take_tdc(&out, &mut oi).val;
                let exp_z = take_tdc(&out, &mut oi).val;
                let exp_ie = meta_i32(&meta, "ierr");
                let info_p = info_s.to_primal();
                let res = q_bisection_search(
                    &info_p,
                    meta_bool(&meta, "ypos"),
                    &mut lb,
                    &mut ub,
                );
                if exp_ie == 0 {
                    match res {
                        Ok(z) => {
                            cmp_bits(&mut errs, cid, "lb", lb, exp_lb);
                            cmp_bits(&mut errs, cid, "ub", ub, exp_ub);
                            cmp_bits(&mut errs, cid, "z", z, exp_z);
                        }
                        Err(e) => {
                            errs.push(format!("{cid}: unexpected Err {e:?}"));
                        }
                    }
                } else if res.is_ok() {
                    errs.push(format!("{cid}: expected Err, got Ok"));
                }
            }
            "TDCS_DQDZ" => {
                let info_s = take_info_star(&meta, &inp, &mut ii);
                let lb = take_tdc(&inp, &mut ii).val;
                let ub = take_tdc(&inp, &mut ii).val;
                let exp_z = take_tdc(&out, &mut oi).val;
                let exp_hr = meta_bool(&meta, "has_root");
                let info_z = info_s.to_z_dual();
                let got = dq_dz_bisection_search(&info_z, lb, ub);
                if got.is_some() != exp_hr {
                    errs.push(format!(
                        "{cid}: has_root got {}, exp {exp_hr}",
                        got.is_some()
                    ));
                }
                if let Some(z) = got {
                    cmp_bits(&mut errs, cid, "z", z, exp_z);
                }
            }
            "TDCS_AFBIS" => {
                let info_s = take_info_star(&meta, &inp, &mut ii);
                let lb = take_tdc(&inp, &mut ii).val;
                let ub = take_tdc(&inp, &mut ii).val;
                let exp_z = take_tdc(&out, &mut oi).val;
                let _exp_af = take_tdc(&out, &mut oi).val;
                let exp_ie = meta_i32(&meta, "ierr");
                let info_p = info_s.to_primal();
                let res = af_bisection_search(&info_p, lb, ub);
                if exp_ie == 0 {
                    match res {
                        Ok(z) => cmp_bits(&mut errs, cid, "z", z, exp_z),
                        Err(e) => {
                            errs.push(format!("{cid}: unexpected Err {e:?}"));
                        }
                    }
                } else if res.is_ok() {
                    errs.push(format!("{cid}: expected Err, got Ok"));
                }
            }
            "TDC_SOL" => {
                let info_s = take_info_star(&meta, &inp, &mut ii);
                let scale = take_f64(&inp, &mut ii);
                let zlb = take_tdc(&inp, &mut ii).val;
                let zub = take_tdc(&inp, &mut ii).val;
                let exp_cv = take_star(&out, &mut oi);
                let exp_yf = take_star(&out, &mut oi);
                let exp_iters =
                    usize::try_from(meta_i32(&meta, "iters")).unwrap_or(0);
                let exp_ie = meta_i32(&meta, "ierr");
                let res = get_tdc_solution(&info_s, scale, zlb, zub);
                if exp_ie == 0 {
                    match res {
                        Ok((cv, yf, iters)) => {
                            if iters != exp_iters {
                                errs.push(format!(
                                    "{cid}: iters got {iters}, exp {exp_iters}"
                                ));
                            }
                            cmp_star(&mut errs, cid, "conv_vel", &cv, &exp_cv);
                            cmp_star(&mut errs, cid, "y_face", &yf, &exp_yf);
                            if cid == "tdcsol_1" {
                                let info_p = info_s.to_primal();
                                let info_t = info_s.to_tdc();
                                let (bp_yf, bp_iters): (DualOrder1<33>, usize) =
                                    bracket_plus_newton_search(
                                        &info_p, &info_t, scale, true, zlb, zub,
                                    )
                                    .expect("bracket_plus_newton_search ok");
                                if bp_iters != exp_iters {
                                    errs.push(format!("{cid}: bp_iters got {bp_iters}, exp {exp_iters}"));
                                }
                                cmp_star(
                                    &mut errs, cid, "bp_yf", &bp_yf, &exp_yf,
                                );
                            }
                        }
                        Err(e) => {
                            errs.push(format!("{cid}: unexpected Err {e:?}"));
                        }
                    }
                } else if res.is_ok() {
                    errs.push(format!("{cid}: expected Err, got Ok"));
                }
            }
            "TDC_SET" => {
                let params = TdcParams {
                    conv_vel_start: take_f64(&inp, &mut ii),
                    mixing_length_alpha: take_f64(&inp, &mut ii),
                    tdc_alpha_d: take_f64(&inp, &mut ii),
                    tdc_alpha_r: take_f64(&inp, &mut ii),
                    tdc_alpha_pt: take_f64(&inp, &mut ii),
                    dt: take_f64(&inp, &mut ii),
                    cgrav: take_f64(&inp, &mut ii),
                    m: take_f64(&inp, &mut ii),
                    scale: take_f64(&inp, &mut ii),
                    max_conv_vel: take_f64(&inp, &mut ii),
                    tdc_alpha_c: take_f64(&inp, &mut ii),
                    tdc_alpha_s: take_f64(&inp, &mut ii),
                    include_mlt_corr_to_tdc: meta_bool(&meta, "corr"),
                    use_tdc_enthalpy_flux_limiter: meta_bool(&meta, "flim"),
                };
                let inputs = TdcInputs {
                    chi_t: take_star(&inp, &mut ii),
                    chi_rho: take_star(&inp, &mut ii),
                    gradr: take_star(&inp, &mut ii),
                    r: take_star(&inp, &mut ii),
                    p: take_star(&inp, &mut ii),
                    t: take_star(&inp, &mut ii),
                    rho: take_star(&inp, &mut ii),
                    dv: take_star(&inp, &mut ii),
                    cp: take_star(&inp, &mut ii),
                    opacity: take_star(&inp, &mut ii),
                    scale_height: take_star(&inp, &mut ii),
                    gradl: take_star(&inp, &mut ii),
                    grada: take_star(&inp, &mut ii),
                    eq_div_w: take_star(&inp, &mut ii),
                    grav: take_star(&inp, &mut ii),
                    energy: take_star(&inp, &mut ii),
                };
                let exp_cv = take_star(&out, &mut oi);
                let exp_d = take_star(&out, &mut oi);
                let exp_yf = take_star(&out, &mut oi);
                let exp_gt = take_star(&out, &mut oi);
                let exp_mix = meta_i32(&meta, "mix");
                let exp_iters =
                    usize::try_from(meta_i32(&meta, "iters")).unwrap_or(0);
                let exp_ie = meta_i32(&meta, "ierr");
                let res = set_tdc(&params, &inputs);
                if exp_ie == 0 {
                    match res {
                        Ok(got) => {
                            if got.output.mixing_type.code() != exp_mix {
                                errs.push(format!(
                                    "{cid} mix: got {}, exp {exp_mix}",
                                    got.output.mixing_type.code()
                                ));
                            }
                            if got.num_iters != exp_iters {
                                errs.push(format!(
                                    "{cid} iters: got {}, exp {exp_iters}",
                                    got.num_iters
                                ));
                            }
                            cmp_star(
                                &mut errs,
                                cid,
                                "conv_vel",
                                &got.output.conv_vel,
                                &exp_cv,
                            );
                            cmp_star(
                                &mut errs,
                                cid,
                                "d",
                                &got.output.d,
                                &exp_d,
                            );
                            cmp_star(
                                &mut errs,
                                cid,
                                "y_face",
                                &got.output.y_face,
                                &exp_yf,
                            );
                            cmp_star(
                                &mut errs,
                                cid,
                                "grad_t",
                                &got.output.grad_t,
                                &exp_gt,
                            );
                        }
                        Err(e) => {
                            errs.push(format!("{cid}: unexpected Err {e:?}"));
                        }
                    }
                } else if res.is_ok() {
                    errs.push(format!("{cid}: expected Err, got Ok"));
                }
            }
            "MLT_SET" | "MLT_CALC" => {
                let opt_str = meta_opt(&meta);
                let params_base = (
                    take_f64(&inp, &mut ii),
                    take_f64(&inp, &mut ii),
                    take_f64(&inp, &mut ii),
                    take_f64(&inp, &mut ii),
                );
                let inputs = MltInputs {
                    chi_t: take_star(&inp, &mut ii),
                    chi_rho: take_star(&inp, &mut ii),
                    cp: take_star(&inp, &mut ii),
                    grav: take_star(&inp, &mut ii),
                    lambda: take_star(&inp, &mut ii),
                    rho: take_star(&inp, &mut ii),
                    p: take_star(&inp, &mut ii),
                    t: take_star(&inp, &mut ii),
                    opacity: take_star(&inp, &mut ii),
                    gradr: take_star(&inp, &mut ii),
                    grada: take_star(&inp, &mut ii),
                    gradl: take_star(&inp, &mut ii),
                };
                let exp_gam = take_star(&out, &mut oi);
                let exp_gt = take_star(&out, &mut oi);
                let exp_yf = take_star(&out, &mut oi);
                let exp_cv = take_star(&out, &mut oi);
                let exp_d = take_star(&out, &mut oi);
                let exp_mix = meta_i32(&meta, "mix");
                if opt_str.trim() == "Unknown" {
                    assert!(opt_str.parse::<MltOption>().is_err(), "{cid}");
                } else {
                    let opt: MltOption =
                        opt_str.parse().expect("valid MltOption");
                    let params = MltParams {
                        option: opt,
                        mixing_length_alpha: params_base.0,
                        henyey_nu: params_base.1,
                        henyey_y: params_base.2,
                        max_conv_vel: params_base.3,
                    };
                    let got = set_mlt(&params, &inputs).expect("set_mlt ok");
                    if got.mixing_type.code() != exp_mix {
                        errs.push(format!(
                            "{cid} mix: got {}, exp {exp_mix}",
                            got.mixing_type.code()
                        ));
                    }
                    cmp_star(&mut errs, cid, "gamma", &got.gamma, &exp_gam);
                    cmp_star(&mut errs, cid, "grad_t", &got.grad_t, &exp_gt);
                    cmp_star(&mut errs, cid, "y_face", &got.y_face, &exp_yf);
                    cmp_star(
                        &mut errs,
                        cid,
                        "conv_vel",
                        &got.conv_vel,
                        &exp_cv,
                    );
                    cmp_star(&mut errs, cid, "d", &got.d, &exp_d);
                }
            }
            "SC_SET" | "SC_CALC" => {
                let opt_str = meta_opt(&meta);
                let exp_ie = meta_i32(&meta, "ierr");
                if exp_ie != 0 {
                    assert!(
                        opt_str.parse::<SemiconvectionOption>().is_err(),
                        "{cid}"
                    );
                } else {
                    let opt: SemiconvectionOption =
                        opt_str.parse().expect("valid SemiconvectionOption");
                    let params = SemiconvectionParams {
                        option: opt,
                        alpha_semiconvection: take_f64(&inp, &mut ii),
                        cgrav: take_f64(&inp, &mut ii),
                        gradl_composition_term: take_f64(&inp, &mut ii),
                        m: take_f64(&inp, &mut ii),
                    };
                    let inputs = SemiconvectionInputs {
                        l: take_star(&inp, &mut ii),
                        lambda: take_star(&inp, &mut ii),
                        t: take_star(&inp, &mut ii),
                        p: take_star(&inp, &mut ii),
                        pr: take_star(&inp, &mut ii),
                        beta: take_star(&inp, &mut ii),
                        opacity: take_star(&inp, &mut ii),
                        rho: take_star(&inp, &mut ii),
                        cp: take_star(&inp, &mut ii),
                        gradr: take_star(&inp, &mut ii),
                        grada: take_star(&inp, &mut ii),
                        gradl: take_star(&inp, &mut ii),
                    };
                    let exp_gt = take_star(&out, &mut oi);
                    let exp_yf = take_star(&out, &mut oi);
                    let exp_cv = take_star(&out, &mut oi);
                    let exp_d = take_star(&out, &mut oi);
                    let exp_mix = meta_i32(&meta, "mix");
                    let got = set_semiconvection(&params, &inputs)
                        .expect("set_semiconvection ok");
                    if got.mixing_type.code() != exp_mix {
                        errs.push(format!(
                            "{cid} mix: got {}, exp {exp_mix}",
                            got.mixing_type.code()
                        ));
                    }
                    cmp_star(&mut errs, cid, "grad_t", &got.grad_t, &exp_gt);
                    cmp_star(&mut errs, cid, "y_face", &got.y_face, &exp_yf);
                    cmp_star(
                        &mut errs,
                        cid,
                        "conv_vel",
                        &got.conv_vel,
                        &exp_cv,
                    );
                    cmp_star(&mut errs, cid, "d", &got.d, &exp_d);
                }
            }
            "THRM_GETD" => {
                let opt_str = meta_opt(&meta);
                let exp_ie = meta_i32(&meta, "ierr");
                if exp_ie != 0 {
                    assert!(
                        opt_str.parse::<ThermohalineOption>().is_err(),
                        "{cid}"
                    );
                } else {
                    let opt: ThermohalineOption =
                        opt_str.parse().expect("valid ThermohalineOption");
                    let species = DrivingSpecies::new(
                        f64::from(meta_i32(&meta, "z")),
                        f64::from(meta_i32(&meta, "a")),
                    );
                    let grada = take_f64(&inp, &mut ii);
                    let gradr = take_f64(&inp, &mut ii);
                    let t = take_f64(&inp, &mut ii);
                    let opacity = take_f64(&inp, &mut ii);
                    let rho = take_f64(&inp, &mut ii);
                    let cp = take_f64(&inp, &mut ii);
                    let glc = take_f64(&inp, &mut ii);
                    let xh1 = take_f64(&inp, &mut ii);
                    let thc = take_f64(&inp, &mut ii);
                    let exp_d = take_f64(&out, &mut oi);
                    let got = get_d_thermohaline(
                        opt, grada, gradr, t, opacity, rho, cp, glc, species,
                        xh1, thc,
                    );
                    cmp_bits(&mut errs, cid, "d_thrm", got, exp_d);
                    if cid == "thrmd_3_1" {
                        let k_therm = 4.0
                            * spyres_const::CRAD
                            * spyres_const::CLIGHT
                            * spyres_math::pow3(t)
                            / (3.0 * opacity * rho);
                        let (kt, kmu, nu) = get_diff_coeffs(
                            k_therm, cp, rho, t, opacity, species, xh1,
                        );
                        let pr = nu / kt;
                        let tau = kmu / kt;
                        let r0 = (grada - gradr) / (-glc);
                        let r_th = (r0 - 1.0) / (1.0 / tau - 1.0);
                        let n_val = numu(r0, r_th, pr, tau);
                        let (maxl, lam) = analytical_estimate_th(r_th, pr, tau);
                        let mut xrk = [maxl, lam];
                        assert!(nr_solve(&mut xrk, pr, tau, r0));
                        let (rhs, _) = thermohaline_rhs(xrk, pr, tau, r0);
                        assert!(
                            rhs[0].abs() <= 1.0e-12 && rhs[1].abs() <= 1.0e-12
                        );
                        let d_chk = thc * kmu * (n_val - 1.0);
                        cmp_bits(&mut errs, cid, "d_thrm_direct", d_chk, exp_d);
                    }
                }
            }
            "THRM_SET" => {
                let opt_str = meta_opt(&meta);
                let exp_ie = meta_i32(&meta, "ierr");
                if exp_ie != 0 {
                    assert!(
                        opt_str.parse::<ThermohalineOption>().is_err(),
                        "{cid}"
                    );
                } else {
                    let opt: ThermohalineOption =
                        opt_str.parse().expect("valid ThermohalineOption");
                    let species = DrivingSpecies::new(
                        f64::from(meta_i32(&meta, "z")),
                        f64::from(meta_i32(&meta, "a")),
                    );
                    let params = ThermohalineParams {
                        option: opt,
                        gradl_composition_term: take_f64(&inp, &mut ii),
                        xh1: take_f64(&inp, &mut ii),
                        thermohaline_coeff: take_f64(&inp, &mut ii),
                        species,
                    };
                    let inputs = ThermohalineInputs {
                        lambda: take_star(&inp, &mut ii),
                        grada: take_star(&inp, &mut ii),
                        gradr: take_star(&inp, &mut ii),
                        t: take_star(&inp, &mut ii),
                        opacity: take_star(&inp, &mut ii),
                        rho: take_star(&inp, &mut ii),
                        cp: take_star(&inp, &mut ii),
                    };
                    let exp_d = take_star(&out, &mut oi);
                    let exp_gt = take_star(&out, &mut oi);
                    let exp_yf = take_star(&out, &mut oi);
                    let exp_cv = take_star(&out, &mut oi);
                    let exp_mix = meta_i32(&meta, "mix");
                    let got = set_thermohaline(&params, &inputs)
                        .expect("set_thermohaline ok");
                    assert_eq!(got.mixing_type.code(), exp_mix, "{cid} mix");
                    cmp_star(&mut errs, cid, "d", &got.d, &exp_d);
                    cmp_star(&mut errs, cid, "grad_t", &got.grad_t, &exp_gt);
                    cmp_star(&mut errs, cid, "y_face", &got.y_face, &exp_yf);
                    cmp_star(
                        &mut errs,
                        cid,
                        "conv_vel",
                        &got.conv_vel,
                        &exp_cv,
                    );
                }
            }
            other => panic!("unexpected TSV kind `{other}` in row `{cid}`"),
        }

        consumed += 1;
    }

    assert_eq!(consumed, total_rows, "100% TSV rows must be consumed");
    assert_eq!(MixingType::NoMixing.code(), 0);
    if !errs.is_empty() {
        let preview = errs
            .iter()
            .take(200)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n");
        panic!(
            "{} bit mismatches across {total_rows} rows (first 200):\n{preview}",
            errs.len()
        );
    }
}
