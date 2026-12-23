// SPDX-License-Identifier: GPL-3.0-or-later
//! Integration and property-based tests verifying `spyres-utils` against
//! upstream MESA golden output (`utils/test/test_output`).
//!
//! Covers:
//! - String-keyed (`IntegerDict`) and integer-pair-keyed (`IntegerIdict`)
//!   dictionaries with duplicate-key reporting and trailing-space trimming.
//! - The `.net` reaction-network token stream lexer (`Tokenizer`, `tokenize`)
//!   against `utils/test/token.txt` and inline comment/continuation edge cases.
//! - IEEE-754 finiteness guards (`is_bad`, `is_bad_slice`, `replace_bad_nums`)
//!   and property-based fuzzing with `proptest`.

use proptest::prelude::*;
use spyres_utils::{
    is_bad, is_bad_slice, is_zero_skips_opt_out, remove_underbars,
    replace_bad_nums, require_mesa_test_input_path, split_line, tokenize,
    IntegerDict, IntegerIdict, Token, Tokenizer,
};

fn verify_upstream_utils_files(expected: &[Token]) {
    if let Some(upstream_token_path) =
        require_mesa_test_input_path("utils/test/token.txt")
    {
        let upstream_txt = std::fs::read_to_string(&upstream_token_path)
            .expect("read utils/test/token.txt");
        assert_eq!(tokenize(&upstream_txt), expected);
    }
    if let Some(upstream_output_path) =
        require_mesa_test_input_path("utils/test/test_output")
    {
        let out_txt = std::fs::read_to_string(&upstream_output_path)
            .expect("read utils/test/test_output");
        let token_lines: Vec<String> = out_txt
            .lines()
            .map(str::trim)
            .filter(|l| l.ends_with("_token") || l.contains("_token "))
            .map(str::to_owned)
            .collect();
        let formatted: Vec<String> = expected
            .iter()
            .map(|t| match t {
                Token::Name(s) => format!("name_token {:11} {}", s.len(), s),
                Token::String(s) => {
                    format!("string_token {:11} {}", s.len(), s)
                }
                Token::LeftParen => "left_paren_token".to_owned(),
                Token::RightParen => "right_paren_token".to_owned(),
                Token::Comma => "comma_token".to_owned(),
                Token::Eof => "eof_token".to_owned(),
            })
            .collect();
        assert_eq!(formatted, token_lines);
    }
}

const UTILS_DICT_ORACLES: &str = include_str!(
    "../../../../benchmarks/fortran_mesa/utils_dict_oracles/mesa_26_4_1_utils_dict_oracles.tsv"
);

fn parse_fortran_bool(tok: &str) -> bool {
    match tok {
        "T" => true,
        "F" => false,
        other => panic!("unexpected Fortran logical token {other:?}"),
    }
}

fn decode_oracle_bytes(tok: &str) -> Vec<u8> {
    if tok == "-" {
        return Vec::new();
    }
    assert_eq!(tok.len() % 2, 0, "odd hex token length: {tok:?}");
    let mut out = Vec::with_capacity(tok.len() / 2);
    for i in (0..tok.len()).step_by(2) {
        let byte = u8::from_str_radix(&tok[i..i + 2], 16)
            .unwrap_or_else(|e| panic!("bad hex byte in {tok:?}: {e}"));
        out.push(byte);
    }
    out
}

fn decode_oracle_str(tok: &str) -> String {
    let bytes = decode_oracle_bytes(tok);
    String::from_utf8(bytes)
        .unwrap_or_else(|e| panic!("non-UTF8 key in {tok:?}: {e}"))
}

fn parse_u64_hex(tok: &str) -> u64 {
    u64::from_str_radix(tok, 16)
        .unwrap_or_else(|e| panic!("bad u64 hex {tok:?}: {e}"))
}

#[derive(Default)]
struct DictOracleState {
    primary: std::collections::BTreeMap<String, IntegerDict>,
    plain: std::collections::BTreeMap<String, IntegerDict>,
    avl: std::collections::BTreeMap<
        String,
        spyres_utils::dict_avl::AvlIntegerDict,
    >,
    steps: std::collections::BTreeMap<String, usize>,
    entries_cache: std::collections::BTreeMap<String, Vec<(String, i64)>>,
    map_cache: std::collections::BTreeMap<String, Vec<(String, i64)>>,
    hashed: std::collections::BTreeMap<String, bool>,
}

#[derive(Default)]
struct IdictOracleState {
    primary: std::collections::BTreeMap<String, IntegerIdict>,
    plain: std::collections::BTreeMap<String, IntegerIdict>,
    avl: std::collections::BTreeMap<
        String,
        spyres_utils::idict_avl::AvlIntegerIdict,
    >,
    steps: std::collections::BTreeMap<String, usize>,
    entries_cache: std::collections::BTreeMap<String, Vec<(i32, i32, i32)>>,
    map_cache: std::collections::BTreeMap<String, Vec<(i32, i32, i32)>>,
    hashed: std::collections::BTreeMap<String, bool>,
}

fn verify_dict_row(
    state: &mut DictOracleState,
    cols: &[&str],
    line_no: usize,
    line: &str,
) {
    match cols[0] {
        "dict_empty_hash" => {
            assert_eq!(cols.len(), 3, "line {}: {line}", line_no + 1);
            let expected_ierr: i32 = cols[2].parse().expect("ierr");
            let mut empty = IntegerDict::new();
            assert_eq!(empty.len(), 0);
            assert_eq!(empty.create_hash().is_err(), expected_ierr != 0);
        }
        "dict_def" => {
            assert_eq!(cols.len(), 7, "line {}: {line}", line_no + 1);
            let cid = cols[1];
            let step: usize = cols[2].parse().expect("step");
            let expected_dup = parse_fortran_bool(cols[3]);
            let expected_ierr: i32 = cols[4].parse().expect("ierr");
            let val: i64 = cols[5].parse().expect("val");
            let key = decode_oracle_str(cols[6]);
            assert_eq!(expected_ierr, 0);

            let seen_step = state.steps.entry(cid.to_owned()).or_insert(0);
            *seen_step += 1;
            assert_eq!(step, *seen_step);

            let tree = state.primary.entry(cid.to_owned()).or_default();
            let dup = tree.define_and_report_duplicates(&key, val);
            assert_eq!(dup, expected_dup, "dict_def {cid} step {step}");
            let avl = state.avl.entry(cid.to_owned()).or_default();
            assert_eq!(avl.define(&key, val), dup);
            state
                .plain
                .entry(cid.to_owned())
                .or_default()
                .define(&key, val);
        }
        "dict_size" => {
            assert_eq!(cols.len(), 3, "line {}: {line}", line_no + 1);
            let cid = cols[1];
            let expected_sz: usize = cols[2].parse().expect("sz");
            assert_eq!(
                state.primary[cid].len(),
                expected_sz,
                "dict_size {cid}"
            );
            assert_eq!(state.plain[cid].len(), expected_sz);
        }
        "dict_entry" => {
            assert_eq!(cols.len(), 5, "line {}: {line}", line_no + 1);
            let cid = cols[1];
            let seq: usize = cols[2].parse().expect("seq");
            let val: i64 = cols[3].parse().expect("val");
            let key = decode_oracle_str(cols[4]);
            let primary = &state.primary[cid];
            let cached = state
                .entries_cache
                .entry(cid.to_owned())
                .or_insert_with(|| primary.entries());
            assert_eq!(
                cached[seq - 1],
                (key.clone(), val),
                "dict_entry {cid} #{seq}"
            );
            assert_eq!(state.plain[cid].entries()[seq - 1], (key, val));
        }
        "dict_map" => {
            assert_eq!(cols.len(), 5, "line {}: {line}", line_no + 1);
            let cid = cols[1];
            let seq: usize = cols[2].parse().expect("seq");
            let val: i64 = cols[3].parse().expect("val");
            let key = decode_oracle_str(cols[4]);
            let avl = &state.avl[cid];
            let mapped =
                state.map_cache.entry(cid.to_owned()).or_insert_with(|| {
                    let mut out = Vec::new();
                    spyres_utils::utils_extra::integer_dict_map(
                        avl,
                        &mut |k, v| {
                            out.push((k.to_owned(), v));
                            0
                        },
                    );
                    out
                });
            assert_eq!(mapped[seq - 1], (key, val), "dict_map {cid} #{seq}");
        }
        "dict_lookup" => {
            verify_dict_lookup_row(state, cols, line_no, line);
        }
        other => unreachable!("unexpected dict row {other:?}"),
    }
}

fn verify_dict_lookup_row(
    state: &mut DictOracleState,
    cols: &[&str],
    line_no: usize,
    line: &str,
) {
    assert_eq!(cols.len(), 6, "line {}: {line}", line_no + 1);
    let cid = cols[1];
    let hashed = parse_fortran_bool(cols[2]);
    let expected_ierr: i32 = cols[3].parse().expect("ierr");
    let val: i64 = cols[4].parse().expect("val");
    let key = decode_oracle_str(cols[5]);
    let tree = state.primary.get_mut(cid).expect("dict");
    if hashed && !state.hashed.get(cid).copied().unwrap_or(false) {
        let _collisions = tree.create_hash().expect("create_hash");
        assert_eq!(tree.create_hash().expect("rehash idempotent"), 0);
        state.hashed.insert(cid.to_owned(), true);
    }
    let expected = if expected_ierr == 0 { Some(val) } else { None };
    assert_eq!(
        tree.lookup(&key),
        expected,
        "dict_lookup {cid} hashed={hashed} key={key:?}"
    );
    assert_eq!(state.plain[cid].lookup(&key), expected);
}

fn verify_idict_row(
    state: &mut IdictOracleState,
    cols: &[&str],
    line_no: usize,
    line: &str,
) {
    match cols[0] {
        "idict_empty_hash" => {
            assert_eq!(cols.len(), 3, "line {}: {line}", line_no + 1);
            let expected_ierr: i32 = cols[2].parse().expect("ierr");
            let mut empty = IntegerIdict::new();
            assert_eq!(empty.len(), 0);
            assert_eq!(empty.create_hash().is_err(), expected_ierr != 0);
        }
        "idict_def" => {
            assert_eq!(cols.len(), 8, "line {}: {line}", line_no + 1);
            let cid = cols[1];
            let step: usize = cols[2].parse().expect("step");
            let expected_dup = parse_fortran_bool(cols[3]);
            let expected_ierr: i32 = cols[4].parse().expect("ierr");
            let k1: i32 = cols[5].parse().expect("k1");
            let k2: i32 = cols[6].parse().expect("k2");
            let val: i32 = cols[7].parse().expect("val");
            assert_eq!(expected_ierr, 0);

            let seen_step = state.steps.entry(cid.to_owned()).or_insert(0);
            *seen_step += 1;
            assert_eq!(step, *seen_step);

            let tree = state.primary.entry(cid.to_owned()).or_default();
            let dup = tree.define_and_report_duplicates(k1, k2, val);
            assert_eq!(dup, expected_dup, "idict_def {cid} step {step}");
            let avl = state.avl.entry(cid.to_owned()).or_default();
            assert_eq!(avl.define(k1, k2, val), dup);
            state
                .plain
                .entry(cid.to_owned())
                .or_default()
                .define(k1, k2, val);
        }
        "idict_size" => {
            assert_eq!(cols.len(), 3, "line {}: {line}", line_no + 1);
            let cid = cols[1];
            let expected_sz: usize = cols[2].parse().expect("sz");
            assert_eq!(
                state.primary[cid].len(),
                expected_sz,
                "idict_size {cid}"
            );
            assert_eq!(state.plain[cid].len(), expected_sz);
        }
        "idict_entry" => {
            assert_eq!(cols.len(), 6, "line {}: {line}", line_no + 1);
            let cid = cols[1];
            let seq: usize = cols[2].parse().expect("seq");
            let k1: i32 = cols[3].parse().expect("k1");
            let k2: i32 = cols[4].parse().expect("k2");
            let val: i32 = cols[5].parse().expect("val");
            let primary = &state.primary[cid];
            let cached = state
                .entries_cache
                .entry(cid.to_owned())
                .or_insert_with(|| primary.entries());
            assert_eq!(
                cached[seq - 1],
                (k1, k2, val),
                "idict_entry {cid} #{seq}"
            );
            assert_eq!(state.plain[cid].entries()[seq - 1], (k1, k2, val));
        }
        "idict_map" => {
            assert_eq!(cols.len(), 6, "line {}: {line}", line_no + 1);
            let cid = cols[1];
            let seq: usize = cols[2].parse().expect("seq");
            let k1: i32 = cols[3].parse().expect("k1");
            let k2: i32 = cols[4].parse().expect("k2");
            let val: i32 = cols[5].parse().expect("val");
            let avl = &state.avl[cid];
            let mapped =
                state.map_cache.entry(cid.to_owned()).or_insert_with(|| {
                    let mut out = Vec::new();
                    spyres_utils::utils_extra::integer_idict_map(
                        avl,
                        &mut |a, b, v| {
                            out.push((a, b, v));
                            0
                        },
                    );
                    out
                });
            assert_eq!(
                mapped[seq - 1],
                (k1, k2, val),
                "idict_map {cid} #{seq}"
            );
        }
        "idict_lookup" => {
            verify_idict_lookup_row(state, cols, line_no, line);
        }
        other => unreachable!("unexpected idict row {other:?}"),
    }
}

fn verify_idict_lookup_row(
    state: &mut IdictOracleState,
    cols: &[&str],
    line_no: usize,
    line: &str,
) {
    assert_eq!(cols.len(), 7, "line {}: {line}", line_no + 1);
    let cid = cols[1];
    let hashed = parse_fortran_bool(cols[2]);
    let expected_ierr: i32 = cols[3].parse().expect("ierr");
    let k1: i32 = cols[4].parse().expect("k1");
    let k2: i32 = cols[5].parse().expect("k2");
    let val: i32 = cols[6].parse().expect("val");
    let tree = state.primary.get_mut(cid).expect("idict");
    if hashed && !state.hashed.get(cid).copied().unwrap_or(false) {
        let _collisions = tree.create_hash().expect("create_hash");
        assert_eq!(tree.create_hash().expect("rehash idempotent"), 0);
        state.hashed.insert(cid.to_owned(), true);
    }
    let expected = if expected_ierr == 0 { Some(val) } else { None };
    assert_eq!(
        tree.lookup(k1, k2),
        expected,
        "idict_lookup {cid} ({k1}, {k2})"
    );
    assert_eq!(state.plain[cid].lookup(k1, k2), expected);
}

fn verify_nan_row(cols: &[&str], line_no: usize, line: &str) {
    match cols[0] {
        "nan_const" => {
            assert_eq!(cols.len(), 4, "line {}: {line}", line_no + 1);
            let set_to_nan_bits = parse_u64_hex(cols[1]);
            let qnan_bits = parse_u64_hex(cols[2]);
            let snan_bits = parse_u64_hex(cols[3]);

            let mut scalar_def = 0.0_f64;
            spyres_utils::utils_extra::set_to_nan(&mut scalar_def);
            assert_eq!(scalar_def.to_bits(), set_to_nan_bits, "set_to_nan");

            let mut quiet_val = 0.0_f64;
            spyres_utils::nan::set_nan_dp_0d(&mut quiet_val, Some(false));
            assert_eq!(quiet_val.to_bits(), qnan_bits, "set_nan_dp_0d(false)");

            let mut sig_val = 0.0_f64;
            spyres_utils::nan::set_nan_dp_0d(&mut sig_val, Some(true));
            assert_eq!(sig_val.to_bits(), snan_bits, "set_nan_dp_0d(true)");
        }
        "nan_dp" => {
            assert_eq!(cols.len(), 8, "line {}: {line}", line_no + 1);
            let cid = cols[1];
            let x_bits = parse_u64_hex(cols[2]);
            let x = f64::from_bits(x_bits);
            assert_eq!(x.to_bits(), x_bits);
            assert_eq!(is_bad(x), parse_fortran_bool(cols[3]), "is_bad {cid}");
            assert_eq!(
                spyres_utils::nan::is_nan_dp(x, None),
                parse_fortran_bool(cols[4]),
                "is_nan_dp(None) {cid}"
            );
            assert_eq!(
                spyres_utils::nan::is_nan_dp(x, Some(true)),
                parse_fortran_bool(cols[5]),
                "is_nan_dp(Some(true)) {cid}"
            );
            assert_eq!(
                spyres_utils::nan::is_nan_dp(x, Some(false)),
                parse_fortran_bool(cols[6]),
                "is_nan_dp(Some(false)) {cid}"
            );
            assert_eq!(
                spyres_utils::nan::is_inf_dp(x),
                parse_fortran_bool(cols[7]),
                "is_inf_dp {cid}"
            );
        }
        other => unreachable!("unexpected nan row {other:?}"),
    }
}

/// Verify `IntegerDict`, `IntegerIdict` (`i32` keys/values), `remove_underbars`,
/// and `utils_nan_dp` bit-exactness against committed MESA 26.4.1 `libutils.a`
/// oracles (#1109, #1119, #1377).
#[test]
fn test_mesa_26_4_1_utils_oracles_exact() {
    assert!(IntegerDict::new().create_hash().is_err());
    assert!(IntegerIdict::new().create_hash().is_err());

    let mut total_rows = 0_usize;
    let mut consumed = 0_usize;
    let mut str_state = DictOracleState::default();
    let mut pair_state = IdictOracleState::default();

    for (line_no, raw_line) in UTILS_DICT_ORACLES.lines().enumerate() {
        let line = raw_line.trim_end_matches('\r');
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        total_rows += 1;
        let cols: Vec<&str> = line.split('\t').collect();
        match cols[0] {
            "dict_empty_hash" | "dict_def" | "dict_size" | "dict_entry"
            | "dict_map" | "dict_lookup" => {
                verify_dict_row(&mut str_state, &cols, line_no, line);
                consumed += 1;
            }
            "idict_empty_hash" | "idict_def" | "idict_size" | "idict_entry"
            | "idict_map" | "idict_lookup" => {
                verify_idict_row(&mut pair_state, &cols, line_no, line);
                consumed += 1;
            }
            "remove_underbars" => {
                assert_eq!(cols.len(), 4, "line {}: {line}", line_no + 1);
                let input = decode_oracle_str(cols[2]);
                let expected = decode_oracle_bytes(cols[3]);
                let actual = remove_underbars(&input);
                assert_eq!(
                    actual.as_bytes(),
                    expected.as_slice(),
                    "remove_underbars {}",
                    cols[1]
                );
                consumed += 1;
            }
            "nan_const" | "nan_dp" => {
                verify_nan_row(&cols, line_no, line);
                consumed += 1;
            }
            other => {
                panic!(
                    "unexpected utils oracle tag {other:?} on line {}",
                    line_no + 1
                )
            }
        }
    }

    assert!(
        total_rows >= 250,
        "expected >= 250 utils oracle rows, got {total_rows}"
    );
    assert_eq!(consumed, total_rows, "unconsumed utils oracle rows");
}

/// Verify that `tokenize` reproduces the exact token sequence from upstream
/// `utils/test/token.txt` and `utils/test/test_output`, and stops identifiers
/// cleanly at adjacent `!` comments or `&` markers.
#[test]
fn test_token_stream_matches_upstream_mesa_token_txt() {
    let token_txt = "\
\n      ! test token reader
      
      file = \"token.txt\"
      file2 = 'token2.txt'
      
      add_isos(ih1, ihe4, ic12)
      
      add_reactions(
          rc12pg,           ! c12(p,g)n13
          rc12ap            ! c12(a,p)n15
          )
         ";
    let expected = vec![
        Token::Name("file".to_owned()),
        Token::Name("=".to_owned()),
        Token::String("token.txt".to_owned()),
        Token::Name("file2".to_owned()),
        Token::Name("=".to_owned()),
        Token::String("token2.txt".to_owned()),
        Token::Name("add_isos".to_owned()),
        Token::LeftParen,
        Token::Name("ih1".to_owned()),
        Token::Comma,
        Token::Name("ihe4".to_owned()),
        Token::Comma,
        Token::Name("ic12".to_owned()),
        Token::RightParen,
        Token::Name("add_reactions".to_owned()),
        Token::LeftParen,
        Token::Name("rc12pg".to_owned()),
        Token::Comma,
        Token::Name("rc12ap".to_owned()),
        Token::RightParen,
        Token::Eof,
    ];
    let tokens = tokenize(token_txt);
    assert_eq!(tokens, expected);

    let mut tz = Tokenizer::new(token_txt);
    for exp in &expected {
        assert_eq!(&tz.next_token(), exp);
    }
    assert_eq!(tz.next_token(), Token::Eof);

    // Verify directly against upstream MESA utils/test/token.txt and test_output
    verify_upstream_utils_files(&expected);

    // Also test inline comment and & continuation stripping. A `!` right
    // after a name character is part of the name: `token` ends a name only
    // before a blank, `(`, `)` or `,` (`utils/public/utils_lib.f90:642-647`).
    let inline_input = "add_isos(ih1, ihe4, & ! ignore &\n ic12!inline\n)";
    assert_eq!(
        tokenize(inline_input),
        vec![
            Token::Name("add_isos".to_owned()),
            Token::LeftParen,
            Token::Name("ih1".to_owned()),
            Token::Comma,
            Token::Name("ihe4".to_owned()),
            Token::Comma,
            Token::Name("ic12!inline".to_owned()),
            Token::RightParen,
            Token::Eof,
        ]
    );
}

/// Verify IEEE-754 finiteness checks (`is_bad`, `is_bad_slice`,
/// `replace_bad_nums`) and string manipulation helpers (`remove_underbars`,
/// `split_line`).
#[test]
fn test_finiteness_guards_and_string_helpers() {
    assert!(!is_bad(0.0));
    assert!(!is_bad(-1.0e99));
    assert!(is_bad(f64::NAN));
    assert!(is_bad(f64::INFINITY));
    assert!(is_bad(f64::NEG_INFINITY));

    let xs = [1.0, f64::NAN, -2.5, f64::INFINITY];
    assert!(is_bad_slice(&xs));
    let filtered = replace_bad_nums(&xs, -1.0e99);
    assert!(!is_bad_slice(&filtered));
    assert_eq!(filtered, vec![1.0, -1.0e99, -2.5, -1.0e99]);

    assert_eq!(remove_underbars("star_mass_msun   "), "star mass msun");
    // Fortran `len_trim` strips trailing ASCII `' '` only, preserving `\t`/`\n` (#1119).
    assert_eq!(remove_underbars("a_b\t\n  "), "a b\t\n");
    assert_eq!(
        split_line("alpha   beta  gamma delta", 3).expect("3 tokens"),
        vec!["alpha", "beta", "gamma"]
    );
}

/// `split_line` follows upstream's loop (`utils/public/utils_lib.f90:
/// 1104-1138`): a leading blank gives an empty first entry, a final token
/// with no blank after it loses its last character, and running past the
/// end of `line` is an error (#665).
#[test]
fn split_line_follows_upstream_loop() {
    assert_eq!(split_line(" a b", 2).expect("2"), vec!["", "a"]);
    assert_eq!(split_line("a bc", 2).expect("2"), vec!["a", "b"]);
    assert_eq!(split_line("a\tb c", 1).expect("1"), vec!["a\tb"]);
    assert!(split_line("a b", 3).is_err());
    assert!(split_line("", 1).is_err());
}

/// `token` (`utils/public/utils_lib.f90:567-667`): a name ends only before
/// a blank, `(`, `)` or `,`; tabs, `!`, `&` and quotes inside a name stay;
/// at a token start `&` and tabs are skipped and `!` ends the line; names
/// and strings are cut to `len(string)` (#665).
#[test]
fn tokenizer_follows_upstream_token() {
    assert_eq!(
        tokenize("a!b c&d e'f\tg & !x\n"),
        vec![
            Token::Name("a!b".to_owned()),
            Token::Name("c&d".to_owned()),
            Token::Name("e'f\tg".to_owned()),
            Token::Eof,
        ]
    );
    let mut tz = Tokenizer::with_lengths("abcdef 'xyz12' q", 256, 3);
    assert_eq!(tz.next_token(), Token::Name("abc".to_owned()));
    // The string is cut at 3 bytes; the byte that did not fit is consumed
    // and the scan resumes after it, as upstream's loop leaves `i`.
    assert_eq!(tz.next_token(), Token::String("xyz".to_owned()));
    assert_eq!(tz.next_token(), Token::Name("2'".to_owned()));
    let mut short = Tokenizer::with_lengths("abc def", 5, 256);
    assert_eq!(short.next_token(), Token::Name("abc".to_owned()));
    assert_eq!(short.next_token(), Token::Name("d".to_owned()));
    assert_eq!(short.next_token(), Token::Eof);
}

/// Records end at `\n`, `\r\n` and a lone `\r`, as gfortran's formatted
/// read does (MESA SDK gfortran 15.2.0: `ab\r\n`, `cd \r\n`, `xy\rzz\n`
/// read as `ab`, `cd`, `xy`, `zz`), so a CR is never part of a name.
#[test]
fn tokenizer_records_end_at_lf_crlf_and_lone_cr() {
    assert_eq!(
        tokenize("ab\r\ncd \r\nxy\rzz\n"),
        vec![
            Token::Name("ab".to_owned()),
            Token::Name("cd".to_owned()),
            Token::Name("xy".to_owned()),
            Token::Name("zz".to_owned()),
            Token::Eof,
        ]
    );
    let records: Vec<&str> =
        spyres_utils::Records::new("a\r\n\rb\nc").collect();
    assert_eq!(records, vec!["a", "", "b", "c"]);
}

/// `integer_dict` stores `character(len=50)` keys and compares with blank
/// padding (`utils/private/utils_dict.f90:101-141, 273-310`, #665).
#[test]
fn integer_dict_truncates_keys_to_50_bytes() {
    let long = "k".repeat(60);
    let mut dict = IntegerDict::new();
    dict.define(&long, 7);
    assert_eq!(dict.lookup(&long), None);
    assert_eq!(dict.lookup(&"k".repeat(50)), Some(7));
    assert!(dict.define_and_report_duplicates(&"k".repeat(55), 8));
    assert_eq!(dict.lookup("he4\t"), None);
    dict.define("he4", 1);
    assert_eq!(dict.lookup("he4   "), Some(1));
    assert_eq!(dict.lookup("he4\t"), None);
}

proptest! {
    /// Property test verifying that `replace_bad_nums` produces a finite slice
    /// for any combination of finite values, `NaN`, and infinities, and that
    /// `IntegerDict` normalizes trailing spaces consistently.
    #[test]
    fn prop_replace_bad_nums_and_dict_normalization(
        finite_vals in prop::collection::vec(-1.0e50_f64..1.0e50_f64, 1..32),
        key in "[a-z][a-z0-9_]{0,15}",
        val1 in any::<i64>(),
        val2 in any::<i64>(),
    ) {
        let mut mixed = finite_vals.clone();
        mixed.push(f64::NAN);
        mixed.push(f64::INFINITY);
        prop_assert!(is_bad_slice(&mixed));

        let cleaned = replace_bad_nums(&mixed, 0.0);
        prop_assert!(!is_bad_slice(&cleaned));
        prop_assert_eq!(cleaned.len(), mixed.len());

        let mut dict = IntegerDict::new();
        let padded = format!("{key}   ");
        prop_assert!(!dict.define_and_report_duplicates(&padded, val1));
        prop_assert_eq!(dict.lookup(&key), Some(val1));
        prop_assert!(dict.define_and_report_duplicates(&key, val2));
        prop_assert_eq!(dict.lookup(&padded), Some(val2));
    }
}

#[test]
fn test_is_zero_skips_opt_out_values() {
    assert!(!is_zero_skips_opt_out(None));
    assert!(!is_zero_skips_opt_out(Some("1")));
    assert!(!is_zero_skips_opt_out(Some("true")));
    for token in ["0", "false", "FALSE", "no", "off", " OFF "] {
        assert!(
            is_zero_skips_opt_out(Some(token)),
            "expected opt-out for {token}"
        );
    }
}
