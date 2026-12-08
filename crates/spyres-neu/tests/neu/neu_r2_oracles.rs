// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-exact MESA `26.4.1` Round-2 grid oracle tests for all `13` applicable
//! routines of `spyres-neu` (`#1560`).
//!
//! Consumes `100%` of `benchmarks/fortran_mesa/neu_r2_oracles/mesa_26_4_1_neu_r2_oracles.tsv`
//! and checks every output bit-for-bit using `f64::to_bits()` (`0` ULP,
//! signed-zero and NaN-bit exact, zero tolerance/ULP/`is_nan` shortcuts).

#![forbid(unsafe_code)]
#![allow(
    clippy::doc_markdown,
    clippy::float_cmp,
    clippy::similar_names,
    clippy::too_many_lines
)]

use std::collections::BTreeSet;

use spyres_math::{with_numerics_mode, NumericsMode};
use spyres_neu::brem::{brem_neu_liquid_metal, brem_neu_weak_degen};
use spyres_neu::{
    brem_neu, ifermi12, neu_get, pair_neu, phot_neu, plas_neu, reco_neu,
    zfermim12, NeuChannel, NeuError, NeuFlags, NeuInputs, NeuRate,
};

const ORACLE_TSV: &str = include_str!(
    "../../../../benchmarks/fortran_mesa/neu_r2_oracles/mesa_26_4_1_neu_r2_oracles.tsv"
);

const ARG_NOT_PROVIDED_BITS: u64 = 0xD4B0_7582_3B6C_498A;

const SET_INPUTS_FIELDS: [&str; 41] = [
    "temp", "logtemp", "den", "logden", "den6", "ye", "deni", "tempi", "abari",
    "zbari", "abar", "zbar", "t9", "xl", "xldt", "xlp5", "xl2", "xl3", "xl4",
    "xl5", "xl6", "xl7", "xl8", "xl9", "xlmp5", "xlm1", "xlm2", "xlm3", "xlm4",
    "rm", "rmdd", "rmda", "rmdz", "rmi", "zeta", "zetadt", "zetadd", "zetada",
    "zetadz", "zeta2", "zeta3",
];

const RATE_FIELDS: [&str; 5] = ["val", "d_t", "d_rho", "d_abar", "d_zbar"];

fn parse_bits(tok: &str) -> u64 {
    let s = tok
        .trim()
        .strip_prefix("0x")
        .or_else(|| tok.trim().strip_prefix("0X"))
        .unwrap_or(tok.trim());
    u64::from_str_radix(s, 16)
        .unwrap_or_else(|e| panic!("invalid 64-bit hex {tok:?}: {e}"))
}

fn parse_f64(tok: &str) -> f64 {
    f64::from_bits(parse_bits(tok))
}

fn opt_f64(tok: &str) -> Option<f64> {
    let bits = parse_bits(tok);
    if bits == ARG_NOT_PROVIDED_BITS {
        None
    } else {
        Some(f64::from_bits(bits))
    }
}

fn decode_flags(mask: &str) -> NeuFlags {
    let b = mask.trim().as_bytes();
    assert_eq!(b.len(), 5, "expected 5-bit flags mask, got {mask:?}");
    NeuFlags {
        pair: b[0] == b'1',
        plas: b[1] == b'1',
        phot: b[2] == b'1',
        brem: b[3] == b'1',
        reco: b[4] == b'1',
    }
}

fn assert_bits_eq(context: &str, field: &str, got: f64, want_bits: u64) {
    let got_bits = got.to_bits();
    let want = f64::from_bits(want_bits);
    assert_eq!(
        got_bits, want_bits,
        "{context} [{field}]: got 0x{got_bits:016X} ({got:.17e}) != want 0x{want_bits:016X} ({want:.17e})"
    );
}

fn data_rows() -> Vec<(usize, Vec<&'static str>)> {
    let mut rows = Vec::new();
    for (line_idx, raw) in ORACLE_TSV.lines().enumerate() {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let cols: Vec<&'static str> = raw.split('\t').collect();
        rows.push((line_idx + 1, cols));
    }
    rows
}

fn collect_inputs_bits(inp: &NeuInputs) -> [f64; 41] {
    [
        inp.temp,
        inp.logtemp,
        inp.den,
        inp.logden,
        inp.den6,
        inp.ye,
        inp.deni,
        inp.tempi,
        inp.abari,
        inp.zbari,
        inp.abar,
        inp.zbar,
        inp.t9,
        inp.xl,
        inp.xldt,
        inp.xlp5,
        inp.xl2,
        inp.xl3,
        inp.xl4,
        inp.xl5,
        inp.xl6,
        inp.xl7,
        inp.xl8,
        inp.xl9,
        inp.xlmp5,
        inp.xlm1,
        inp.xlm2,
        inp.xlm3,
        inp.xlm4,
        inp.rm,
        inp.rmdd,
        inp.rmda,
        inp.rmdz,
        inp.rmi,
        inp.zeta,
        inp.zetadt,
        inp.zetadd,
        inp.zetada,
        inp.zetadz,
        inp.zeta2,
        inp.zeta3,
    ]
}

fn assert_rate_eq(
    context: &str,
    rate: NeuRate,
    cols: &[&str],
    out_offset: usize,
) {
    let arr = rate.to_array();
    for i in 0..5 {
        assert_bits_eq(
            context,
            RATE_FIELDS[i],
            arr[i],
            parse_bits(cols[out_offset + i]),
        );
    }
}

fn check_ifermi12_row(cols: &[&str]) {
    assert_eq!(cols.len(), 5, "IFERMI12 row width mismatch");
    let ctx = format!("IFERMI12#{} ({})", cols[1], cols[2]);
    let f = parse_f64(cols[3]);
    let want_bits = parse_bits(cols[4]);
    let got = ifermi12(f);
    assert_bits_eq(&ctx, "nu", got, want_bits);
}

fn check_zfermim12_row(cols: &[&str]) {
    assert_eq!(cols.len(), 5, "ZFERMIM12 row width mismatch");
    let ctx = format!("ZFERMIM12#{} ({})", cols[1], cols[2]);
    let x = parse_f64(cols[3]);
    let want_bits = parse_bits(cols[4]);
    let got = zfermim12(x);
    assert_bits_eq(&ctx, "fm12", got, want_bits);
}

fn check_set_inputs_row(cols: &[&str]) {
    assert_eq!(cols.len(), 50, "SET_INPUTS row width mismatch");
    let ctx = format!("SET_INPUTS#{} ({})", cols[1], cols[2]);
    let inp = NeuInputs::new(
        parse_f64(cols[3]),
        parse_f64(cols[4]),
        parse_f64(cols[5]),
        parse_f64(cols[6]),
        parse_f64(cols[7]),
        parse_f64(cols[8]),
    );
    let actual = collect_inputs_bits(&inp);
    for (idx, &val) in actual.iter().enumerate() {
        assert_bits_eq(
            &ctx,
            SET_INPUTS_FIELDS[idx],
            val,
            parse_bits(cols[9 + idx]),
        );
    }
}

fn check_rate_row(cols: &[&str]) {
    assert_eq!(cols.len(), 15, "RATE row width mismatch");
    let routine = cols[2];
    let ctx = format!("{routine}#{} ({})", cols[1], cols[3]);
    let inp = NeuInputs::new(
        parse_f64(cols[4]),
        parse_f64(cols[5]),
        parse_f64(cols[6]),
        parse_f64(cols[7]),
        parse_f64(cols[8]),
        parse_f64(cols[9]),
    );
    let t8 = inp.temp * 1.0e-8;
    let rate = match routine {
        "PAIR_NEU" => pair_neu(&inp),
        "PLAS_NEU" => plas_neu(&inp),
        "PHOT_NEU" => phot_neu(&inp),
        "BREM_NEU_WEAK_DEGEN" => brem_neu_weak_degen(t8, &inp),
        "BREM_NEU_LIQUID_METAL" => brem_neu_liquid_metal(t8, &inp),
        "BREM_NEU" => brem_neu(&inp),
        "RECO_NEU" => reco_neu(&inp),
        other => panic!("unexpected RATE routine {other:?}"),
    };
    assert_rate_eq(&ctx, rate, cols, 10);
}

fn check_neu_full_row(cols: &[&str]) {
    assert_eq!(cols.len(), 43, "NEU_FULL row width mismatch");
    let api = cols[2];
    let ctx = format!("{api}#{} ({})", cols[1], cols[3]);
    let flags = decode_flags(cols[4]);
    let t_opt = opt_f64(cols[5]);
    let lt_opt = opt_f64(cols[6]);
    let rho_opt = opt_f64(cols[7]);
    let lrho_opt = opt_f64(cols[8]);
    let abar = parse_f64(cols[9]);
    let zbar = parse_f64(cols[10]);
    let ltlim = parse_f64(cols[11]);
    let want_info: i32 = cols[12].trim().parse().expect("info int");

    let res =
        neu_get(t_opt, lt_opt, rho_opt, lrho_opt, abar, zbar, ltlim, flags);
    match want_info {
        0 => {
            let out = res.unwrap_or_else(|e| {
                panic!("{ctx}: expected Ok (info=0), got {e}")
            });
            assert_rate_eq(&ctx, out.total, cols, 13);
            for (d, &val) in out.loss.iter().enumerate() {
                assert_bits_eq(
                    &ctx,
                    &format!("loss[{d}]"),
                    val,
                    parse_bits(cols[13 + d]),
                );
            }
            for (c, ch) in NeuChannel::ALL.iter().enumerate() {
                let ch_arr = out.channel(*ch).to_array();
                for (d, &val) in ch_arr.iter().enumerate() {
                    let want = parse_bits(cols[18 + c * 5 + d]);
                    assert_bits_eq(
                        &ctx,
                        &format!("sources[{c}][{d}]"),
                        val,
                        want,
                    );
                    assert_bits_eq(
                        &ctx,
                        &format!("sources_mat[{c}][{d}]"),
                        out.sources[c][d],
                        want,
                    );
                }
            }
        }
        -2 => assert_eq!(res, Err(NeuError::MissingTemperature), "{ctx}"),
        -3 => assert_eq!(res, Err(NeuError::MissingDensity), "{ctx}"),
        -1 => assert!(
            matches!(res, Err(NeuError::InvalidInput(_))),
            "{ctx}: expected InvalidInput (info=-1), got {res:?}"
        ),
        other => panic!("{ctx}: unexpected info={other}"),
    }
}

#[test]
fn test_neu_r2_oracles_fermi_dirac_and_inputs_bit_exact() {
    with_numerics_mode(NumericsMode::Strict, || {
        let mut n_ifermi = 0_usize;
        let mut n_zfermi = 0_usize;
        let mut n_inputs = 0_usize;
        for (_line, cols) in data_rows() {
            match cols[0] {
                "IFERMI12" => {
                    check_ifermi12_row(&cols);
                    n_ifermi += 1;
                }
                "ZFERMIM12" => {
                    check_zfermim12_row(&cols);
                    n_zfermi += 1;
                }
                "SET_INPUTS" => {
                    check_set_inputs_row(&cols);
                    n_inputs += 1;
                }
                _ => {}
            }
        }
        assert!(n_ifermi >= 30, "too few IFERMI12 rows: {n_ifermi}");
        assert!(n_zfermi >= 30, "too few ZFERMIM12 rows: {n_zfermi}");
        assert!(n_inputs >= 25, "too few SET_INPUTS rows: {n_inputs}");
    });
}

#[test]
fn test_neu_r2_oracles_all_seven_channel_kernels_bit_exact() {
    with_numerics_mode(NumericsMode::Strict, || {
        let mut seen_routines = BTreeSet::new();
        let mut n_rate = 0_usize;
        for (_line, cols) in data_rows() {
            if cols[0] == "RATE" {
                seen_routines.insert(cols[2]);
                check_rate_row(&cols);
                n_rate += 1;
            }
        }
        assert_eq!(seen_routines.len(), 7, "expected all 7 channel kernels");
        assert!(n_rate >= 400, "too few RATE rows: {n_rate}");
    });
}

#[test]
fn test_neu_r2_oracles_neu_get_and_neutrinos_bit_exact() {
    with_numerics_mode(NumericsMode::Strict, || {
        let mut seen_apis = BTreeSet::new();
        let mut n_full = 0_usize;
        for (_line, cols) in data_rows() {
            if cols[0] == "NEU_FULL" {
                seen_apis.insert(cols[2]);
                check_neu_full_row(&cols);
                n_full += 1;
            }
        }
        assert_eq!(
            seen_apis,
            BTreeSet::from(["NEUTRINOS", "NEU_GET"]),
            "expected both NEU_GET and NEUTRINOS rows"
        );
        assert!(n_full >= 90, "too few NEU_FULL rows: {n_full}");
    });
}

#[test]
fn test_neu_r2_oracles_all_tsv_rows_consumed_and_hygienic() {
    assert!(ORACLE_TSV.contains("# mesa_version: r26.4.1"));
    assert!(ORACLE_TSV.contains(
        "# mesa_git_commit: c8c202662922a22b3efefa824473ad615c623afd"
    ));
    assert!(ORACLE_TSV.contains("# mesasdk_version: x86_64-linux-26.6.1"));
    assert!(ORACLE_TSV.contains("# math_backend: CRMATH"));

    let forbidden = [
        concat!("/", "home/"),
        concat!("/", "tmp/"),
        concat!("/", "mnt/"),
        concat!(".", "venvs"),
        concat!("file", "://"),
    ];
    for tok in forbidden {
        assert!(!ORACLE_TSV.contains(tok), "forbidden token {tok:?} in TSV");
    }

    let rows = data_rows();
    let total = rows.len();
    let mut consumed = 0_usize;
    with_numerics_mode(NumericsMode::Strict, || {
        for (line_no, cols) in rows {
            match cols[0] {
                "IFERMI12" => check_ifermi12_row(&cols),
                "ZFERMIM12" => check_zfermim12_row(&cols),
                "SET_INPUTS" => check_set_inputs_row(&cols),
                "RATE" => check_rate_row(&cols),
                "NEU_FULL" => check_neu_full_row(&cols),
                other => {
                    panic!("unhandled TSV kind {other:?} at line {line_no}")
                }
            }
            consumed += 1;
        }
    });
    assert_eq!(consumed, total, "must consume 100% of TSV data rows");
    assert_eq!(consumed, 700, "expected 700 neu_r2_oracles data rows");
}
