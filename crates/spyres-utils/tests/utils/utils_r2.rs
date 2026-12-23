// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-exact MESA 26.4.1 Round-2 grid oracle verification for `spyres-utils`
//! (`#1530`, tracks `#1100`).
//!
//! Consumes every data row of
//! `benchmarks/fortran_mesa/utils_r2_oracles/mesa_26_4_1_utils_r2_oracles.tsv`
//! covering `utils_dict`, `utils_idict`, `utils_nan_{sp,dp,qp}`, `token`,
//! `split_line`, `strip`, `Str{Up,Low}Case`, `switch_str`, `remove_underbars`,
//! `utils_system`, `utils_lib` filesystem/error wrappers, `get_mesasdk_version`,
//! and `utils_OMP_*`.

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use spyres_utils::dict_avl::{self, AvlIntegerDict, DictNode};
use spyres_utils::idict_avl::{self, AvlIntegerIdict, IdictNode};
use spyres_utils::nan::{
    is_bad_qp, is_bad_sp, is_inf_dp, is_inf_qp, is_inf_sp, is_nan_dp,
    is_nan_qp, is_nan_sp, set_nan_dp_0d, set_nan_dp_1d, set_nan_dp_2d,
    set_nan_dp_3d, set_nan_dp_4d, set_nan_qp_0d, set_nan_qp_1d, set_nan_qp_2d,
    set_nan_qp_3d, set_nan_qp_4d, set_nan_sp_0d, set_nan_sp_1d, set_nan_sp_2d,
    set_nan_sp_3d, set_nan_sp_4d, QuadBits,
};
use spyres_utils::system_unwired;
use spyres_utils::utils_extra::{
    cp_file, cp_file_error, fill_with_nans, fill_with_nans_2d,
    fill_with_nans_3d, fill_with_nans_4d, folder_exists, get_mesasdk_version,
    is_bad_quad, is_bad_real, mkdir, mv, mv_error, set_to_nan, str_low_case,
    str_up_case, strip, switch_str, utils_omp_get_max_threads,
    utils_omp_set_num_threads,
};
use spyres_utils::{
    is_bad, remove_underbars, split_line, IntegerDict, IntegerIdict, Token,
    Tokenizer, TOKEN_BUFFER_LEN,
};

const UTILS_R2_ORACLES: &str = include_str!(
    "../../../../benchmarks/fortran_mesa/utils_r2_oracles/mesa_26_4_1_utils_r2_oracles.tsv"
);

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn create(prefix: &str) -> Self {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "{prefix}_{}_{}",
            std::process::id(),
            seq
        ));
        fs::create_dir_all(&path).expect("create temp sandbox");
        Self { path }
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

struct EnvGuard {
    saved: Vec<(&'static str, Option<OsString>)>,
}

impl EnvGuard {
    fn capture(keys: &[&'static str]) -> Self {
        let saved = keys.iter().map(|&k| (k, std::env::var_os(k))).collect();
        Self { saved }
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        for (k, v) in &self.saved {
            match v {
                Some(val) => std::env::set_var(k, val),
                None => std::env::remove_var(k),
            }
        }
    }
}

fn parse_bool(tok: &str) -> bool {
    match tok {
        "T" => true,
        "F" => false,
        other => panic!("unexpected Fortran logical {other:?}"),
    }
}

fn decode_hex_bytes(tok: &str) -> Vec<u8> {
    if tok == "-" {
        return Vec::new();
    }
    assert_eq!(tok.len() % 2, 0, "odd hex length in {tok:?}");
    let mut out = Vec::with_capacity(tok.len() / 2);
    for i in (0..tok.len()).step_by(2) {
        let b = u8::from_str_radix(&tok[i..i + 2], 16).expect("valid byte hex");
        out.push(b);
    }
    out
}

fn decode_hex_string(tok: &str) -> String {
    String::from_utf8(decode_hex_bytes(tok)).expect("utf8 oracle string")
}

fn token_to_code(tok: &Token) -> (i32, Vec<u8>) {
    match tok {
        Token::Eof => (1, Vec::new()),
        Token::String(s) => (2, s.as_bytes().to_vec()),
        Token::Name(s) => (3, s.as_bytes().to_vec()),
        Token::LeftParen => (4, Vec::new()),
        Token::RightParen => (5, Vec::new()),
        Token::Comma => (6, Vec::new()),
    }
}

fn make_dict_node(key: &str, value: i64, height: i32) -> DictNode {
    DictNode {
        key: key.to_owned(),
        value,
        height,
        left: None,
        right: None,
    }
}

fn verify_dict_rotations_explicit() {
    let mut ll = vec![
        make_dict_node("a", 1, 3),
        make_dict_node("b", 2, 2),
        make_dict_node("c", 3, 1),
    ];
    ll[0].left = Some(1);
    ll[1].left = Some(2);
    assert_eq!(dict_avl::height_of_left_branch(&ll, 0), 2);
    assert_eq!(dict_avl::height_of_right_branch(&ll, 0), 0);
    {
        let mut root = 0_usize;
        dict_avl::single_rotate_with_left(&mut ll, &mut root);
        assert_eq!(ll[root].key, "b");
    }

    let mut rr = vec![
        make_dict_node("g", 1, 3),
        make_dict_node("f", 2, 2),
        make_dict_node("e", 3, 1),
    ];
    rr[0].right = Some(1);
    rr[1].right = Some(2);
    {
        let mut root = 0_usize;
        dict_avl::single_rotate_with_right(&mut rr, &mut root);
        assert_eq!(rr[root].key, "f");
    }

    let mut lr = vec![
        make_dict_node("a", 1, 3),
        make_dict_node("c", 2, 2),
        make_dict_node("b", 3, 1),
    ];
    lr[0].left = Some(1);
    lr[1].right = Some(2);
    {
        let mut root = 0_usize;
        dict_avl::double_rotate_with_left(&mut lr, &mut root);
        assert_eq!(lr[root].key, "b");
    }

    let mut rl = vec![
        make_dict_node("z", 1, 3),
        make_dict_node("x", 2, 2),
        make_dict_node("y", 3, 1),
    ];
    rl[0].right = Some(1);
    rl[1].left = Some(2);
    {
        let mut root = 0_usize;
        dict_avl::double_rotate_with_right(&mut rl, &mut root);
        assert_eq!(rl[root].key, "y");
    }

    let mut ref_ll = AvlIntegerDict::new();
    for (k, v) in [("a", 1), ("b", 2), ("c", 3)] {
        let _ = ref_ll.define(k, v);
    }
    assert_eq!(ref_ll.root.map(|i| ref_ll.nodes[i].key.as_str()), Some("b"));
}

#[derive(Default)]
struct DictCase {
    steps: Vec<(bool, i64, String)>,
    unhashed: Vec<(bool, i64, String)>,
    map_full: Vec<(usize, i64, String)>,
    map_stop: Option<(usize, i32, usize, i64, String)>,
    entries: Vec<(usize, i64, String)>,
    hashed: Vec<(bool, i64, String)>,
    tight_hash: Option<(usize, usize)>,
}

fn collect_dict_row(
    idx: usize,
    row: &str,
    consumed: &mut [bool],
    cases: &mut BTreeMap<String, DictCase>,
) {
    let p: Vec<&str> = row.split('\t').collect();
    match p[0] {
        "dict_hash" => {
            consumed[idx] = true;
            let hs: usize = p[2].parse().expect("hash_size");
            let key = decode_hex_string(p[3]);
            let exp_slot: usize = p[4].parse().expect("slot");
            let got = dict_avl::dict_hashkey(&key, hs).expect("dict_hashkey");
            assert_eq!(got, exp_slot, "row {row}");
        }
        "dict_empty_info" => {
            consumed[idx] = true;
            let exp_size: usize = p[2].parse().expect("size");
            let exp_ierr: i32 = p[3].parse().expect("ierr");
            let d = AvlIntegerDict::new();
            assert_eq!(d.len(), exp_size);
            assert_eq!(
                dict_avl::do_integer_dict_map(&d, &mut |_, _| 0),
                exp_ierr
            );
        }
        "dict_step" => {
            consumed[idx] = true;
            let dup = parse_bool(p[4]);
            let val: i64 = p[6].parse().expect("val");
            let key = decode_hex_string(p[7]);
            cases
                .entry(p[1].to_owned())
                .or_default()
                .steps
                .push((dup, val, key));
        }
        "dict_unhashed" => {
            consumed[idx] = true;
            let found = parse_bool(p[2]);
            let val: i64 = p[3].parse().expect("val");
            let key = decode_hex_string(p[4]);
            cases
                .entry(p[1].to_owned())
                .or_default()
                .unhashed
                .push((found, val, key));
        }
        "dict_map_full" => {
            consumed[idx] = true;
            let seq: usize = p[2].parse().expect("seq");
            let val: i64 = p[3].parse().expect("val");
            let key = decode_hex_string(p[4]);
            cases
                .entry(p[1].to_owned())
                .or_default()
                .map_full
                .push((seq, val, key));
        }
        "dict_map_stop" => {
            consumed[idx] = true;
            let lim: usize = p[2].parse().expect("limit");
            let ierr: i32 = p[3].parse().expect("ierr");
            let seq: usize = p[4].parse().expect("seq");
            let lval: i64 = p[5].parse().expect("last_val");
            let lkey = decode_hex_string(p[6]);
            cases.entry(p[1].to_owned()).or_default().map_stop =
                Some((lim, ierr, seq, lval, lkey));
        }
        "dict_entries" => {
            consumed[idx] = true;
            let seq: usize = p[2].parse().expect("seq");
            let val: i64 = p[3].parse().expect("val");
            let key = decode_hex_string(p[4]);
            cases
                .entry(p[1].to_owned())
                .or_default()
                .entries
                .push((seq, val, key));
        }
        "dict_enter_hash" => {
            consumed[idx] = true;
            let hs: usize = p[2].parse().expect("hs");
            let coll: usize = p[3].parse().expect("coll");
            cases.entry(p[1].to_owned()).or_default().tight_hash =
                Some((hs, coll));
        }
        "dict_hashed" => {
            consumed[idx] = true;
            let found = parse_bool(p[2]);
            let val: i64 = p[3].parse().expect("val");
            let key = decode_hex_string(p[4]);
            cases
                .entry(p[1].to_owned())
                .or_default()
                .hashed
                .push((found, val, key));
        }
        _ => {}
    }
}

fn verify_dict_suite(rows: &[&str], consumed: &mut [bool]) {
    verify_dict_rotations_explicit();
    let mut cases: BTreeMap<String, DictCase> = BTreeMap::new();
    for (idx, row) in rows.iter().enumerate() {
        collect_dict_row(idx, row, consumed, &mut cases);
    }
    dispatch_dict_cases(&cases);
    assert!(dict_avl::dict_hashkey("a", 0).is_err());
}

fn dispatch_dict_cases(cases: &BTreeMap<String, DictCase>) {
    for (cid, case) in cases {
        if cid == "empty" {
            let empty = AvlIntegerDict::new();
            for &(exp_found, _, ref key) in &case.unhashed {
                assert_eq!(
                    dict_avl::find_key_entry(&empty, key).is_some(),
                    exp_found
                );
            }
        } else if cid == "direct_ins" {
            verify_dict_direct_case(case);
        } else if cid == "wrap_def" {
            let mut idict = IntegerDict::new();
            idict.define("wrap_k1", 111);
            idict.define("wrap_k2", 222);
            idict.define("wrap_k1", 333);
            for &(exp_found, exp_val, ref key) in &case.unhashed {
                assert_eq!(idict.lookup(key), exp_found.then_some(exp_val));
            }
        } else {
            verify_dict_rot_case(cid, case);
        }
    }
}

fn verify_dict_direct_case(case: &DictCase) {
    let mut nodes: Vec<DictNode> = Vec::new();
    let mut root: Option<usize> = None;
    for &(exp_dup, val, ref key) in &case.steps {
        let idx = nodes.len();
        nodes.push(make_dict_node(key, val, 1));
        let mut dup = false;
        if let Some(ref mut r) = root {
            dict_avl::insert_node(&mut nodes, idx, r, &mut dup);
            if dup {
                nodes.pop();
            }
        } else {
            root = Some(idx);
        }
        assert_eq!(dup, exp_dup);
    }
    let (hs, exp_coll) = case.tight_hash.expect("tight_hash");
    let mut tight_hash = vec![None; hs];
    let mut coll = 0_usize;
    dict_avl::do_enter_hash(&nodes, root, &mut tight_hash, &mut coll)
        .expect("do_enter_hash tight");
    assert_eq!(coll, exp_coll);

    let mut full_hash = vec![None; 4 * nodes.len()];
    let mut full_coll = 0_usize;
    dict_avl::do_enter_hash(&nodes, root, &mut full_hash, &mut full_coll)
        .expect("do_enter_hash full");
    let wrapped = AvlIntegerDict {
        nodes,
        root,
        hash: full_hash,
    };
    for &(exp_found, exp_val, ref key) in &case.hashed {
        let got = dict_avl::find_key_entry(&wrapped, key);
        assert_eq!(got.is_some(), exp_found);
        if let Some(i) = got {
            assert_eq!(wrapped.nodes[i].value, exp_val);
        }
    }
}

fn verify_dict_rot_case(cid: &str, case: &DictCase) {
    let mut avl = AvlIntegerDict::new();
    let mut idict = IntegerDict::new();
    for &(exp_dup, val, ref key) in &case.steps {
        assert_eq!(avl.define(key, val), exp_dup, "{cid}");
        assert_eq!(
            idict.define_and_report_duplicates(key, val),
            exp_dup,
            "{cid}"
        );
    }
    for &(exp_found, exp_val, ref key) in &case.unhashed {
        let idx = dict_avl::find_key_entry(&avl, key);
        assert_eq!(idx.is_some(), exp_found, "{cid} unhashed {key}");
        if let Some(i) = idx {
            assert_eq!(avl.nodes[i].value, exp_val);
        }
    }
    let mut mapped = Vec::new();
    let map_ierr = dict_avl::do_integer_dict_map(&avl, &mut |k, v| {
        mapped.push((mapped.len() + 1, v, k.to_owned()));
        0
    });
    assert_eq!(map_ierr, 0);
    assert_eq!(mapped, case.map_full, "{cid} map_full");

    if let Some((lim, exp_ierr, exp_seq, exp_val, ref exp_key)) = case.map_stop
    {
        let mut seq = 0_usize;
        let mut last_val = 0_i64;
        let mut last_key = String::new();
        let ierr = dict_avl::do_integer_dict_map(&avl, &mut |k, v| {
            seq += 1;
            last_val = v;
            k.clone_into(&mut last_key);
            if seq >= lim {
                77
            } else {
                0
            }
        });
        assert_eq!(
            (ierr, seq, last_val, last_key),
            (exp_ierr, exp_seq, exp_val, exp_key.clone())
        );
    }

    assert_eq!(idict.len(), case.entries.len());
    let got_entries: Vec<(usize, i64, String)> = idict
        .entries()
        .into_iter()
        .enumerate()
        .map(|(i, (k, v))| (i + 1, v, k))
        .collect();
    assert_eq!(got_entries, case.entries, "{cid} entries");

    let _ = avl.create_hash().expect("avl create_hash");
    let _ = idict.create_hash().expect("idict create_hash");
    for &(exp_found, exp_val, ref key) in &case.hashed {
        let got_avl = dict_avl::find_key_entry(&avl, key);
        assert_eq!(got_avl.is_some(), exp_found);
        assert_eq!(idict.lookup(key), exp_found.then_some(exp_val));
    }
}

fn make_idict_node(k1: i32, k2: i32, value: i32, height: i32) -> IdictNode {
    IdictNode {
        key1: k1,
        key2: k2,
        value,
        height,
        left: None,
        right: None,
    }
}

fn verify_idict_rotations_explicit() {
    let mut ll = vec![
        make_idict_node(1, 1, 1, 3),
        make_idict_node(1, 2, 2, 2),
        make_idict_node(1, 3, 3, 1),
    ];
    ll[0].left = Some(1);
    ll[1].left = Some(2);
    assert_eq!(idict_avl::height_of_left_branch(&ll, 0), 2);
    assert_eq!(idict_avl::height_of_right_branch(&ll, 0), 0);
    {
        let mut root = 0_usize;
        idict_avl::single_rotate_with_left(&mut ll, &mut root);
        assert_eq!((ll[root].key1, ll[root].key2), (1, 2));
    }

    let mut rr = vec![
        make_idict_node(5, 0, 1, 3),
        make_idict_node(4, 0, 2, 2),
        make_idict_node(3, 0, 3, 1),
    ];
    rr[0].right = Some(1);
    rr[1].right = Some(2);
    {
        let mut root = 0_usize;
        idict_avl::single_rotate_with_right(&mut rr, &mut root);
        assert_eq!(rr[root].key1, 4);
    }

    let mut lr = vec![
        make_idict_node(1, 0, 1, 3),
        make_idict_node(3, 0, 2, 2),
        make_idict_node(2, 0, 3, 1),
    ];
    lr[0].left = Some(1);
    lr[1].right = Some(2);
    {
        let mut root = 0_usize;
        idict_avl::double_rotate_with_left(&mut lr, &mut root);
        assert_eq!(lr[root].key1, 2);
    }

    let mut rl = vec![
        make_idict_node(10, 0, 1, 3),
        make_idict_node(5, 0, 2, 2),
        make_idict_node(7, 0, 3, 1),
    ];
    rl[0].right = Some(1);
    rl[1].left = Some(2);
    {
        let mut root = 0_usize;
        idict_avl::double_rotate_with_right(&mut rl, &mut root);
        assert_eq!(rl[root].key1, 7);
    }
}

#[derive(Default)]
struct IdictCase {
    steps: Vec<(bool, i32, i32, i32)>,
    unhashed: Vec<(bool, i32, i32, i32)>,
    map_full: Vec<(usize, i32, i32, i32)>,
    map_stop: Option<(usize, i32, usize, i32, i32, i32)>,
    entries: Vec<(usize, i32, i32, i32)>,
    hashed: Vec<(bool, i32, i32, i32)>,
    tight_hash: Option<(usize, usize)>,
}

fn parse_i32_triple(p: &[&str], off: usize) -> (i32, i32, i32) {
    (
        p[off].parse().expect("t0"),
        p[off + 1].parse().expect("t1"),
        p[off + 2].parse().expect("t2"),
    )
}

fn collect_idict_row(
    idx: usize,
    row: &str,
    consumed: &mut [bool],
    cases: &mut BTreeMap<String, IdictCase>,
) {
    let p: Vec<&str> = row.split('\t').collect();
    match p[0] {
        "idict_hash" => {
            consumed[idx] = true;
            let hs: usize = p[2].parse().expect("hs");
            let (k1, k2, _) = parse_i32_triple(&p, 3);
            let exp_slot: usize = p[5].parse().expect("slot");
            let got =
                idict_avl::idict_hashkey(k1, k2, hs).expect("idict_hashkey");
            assert_eq!(got, exp_slot);
        }
        "idict_empty_info" => {
            consumed[idx] = true;
            let exp_sz: usize = p[2].parse().expect("sz");
            let exp_err: i32 = p[3].parse().expect("err");
            let id = AvlIntegerIdict::new();
            assert_eq!(id.len(), exp_sz);
            assert_eq!(
                idict_avl::do_integer_idict_map(&id, &mut |_, _, _| 0),
                exp_err
            );
        }
        "idict_step" => {
            consumed[idx] = true;
            let (k1, k2, val) = parse_i32_triple(&p, 6);
            cases.entry(p[1].to_owned()).or_default().steps.push((
                parse_bool(p[4]),
                k1,
                k2,
                val,
            ));
        }
        "idict_unhashed" => {
            consumed[idx] = true;
            let (k1, k2, val) = parse_i32_triple(&p, 3);
            cases.entry(p[1].to_owned()).or_default().unhashed.push((
                parse_bool(p[2]),
                k1,
                k2,
                val,
            ));
        }
        "idict_map_full" => {
            consumed[idx] = true;
            let (k1, k2, val) = parse_i32_triple(&p, 3);
            let seq: usize = p[2].parse().expect("seq");
            cases
                .entry(p[1].to_owned())
                .or_default()
                .map_full
                .push((seq, k1, k2, val));
        }
        "idict_map_stop" => {
            consumed[idx] = true;
            let (lk1, lk2, lval) = parse_i32_triple(&p, 5);
            cases.entry(p[1].to_owned()).or_default().map_stop = Some((
                p[2].parse().expect("lim"),
                p[3].parse().expect("ierr"),
                p[4].parse().expect("seq"),
                lk1,
                lk2,
                lval,
            ));
        }
        "idict_entries" => {
            consumed[idx] = true;
            let (k1, k2, val) = parse_i32_triple(&p, 3);
            let seq: usize = p[2].parse().expect("seq");
            cases
                .entry(p[1].to_owned())
                .or_default()
                .entries
                .push((seq, k1, k2, val));
        }
        "idict_enter_hash" => {
            consumed[idx] = true;
            let hs: usize = p[2].parse().expect("hs");
            let coll: usize = p[3].parse().expect("coll");
            cases.entry(p[1].to_owned()).or_default().tight_hash =
                Some((hs, coll));
        }
        "idict_hashed" => {
            consumed[idx] = true;
            let (k1, k2, val) = parse_i32_triple(&p, 3);
            cases.entry(p[1].to_owned()).or_default().hashed.push((
                parse_bool(p[2]),
                k1,
                k2,
                val,
            ));
        }
        _ => {}
    }
}

fn verify_idict_suite(rows: &[&str], consumed: &mut [bool]) {
    verify_idict_rotations_explicit();
    let mut cases: BTreeMap<String, IdictCase> = BTreeMap::new();
    for (idx, row) in rows.iter().enumerate() {
        collect_idict_row(idx, row, consumed, &mut cases);
    }
    dispatch_idict_cases(&cases);
    assert!(idict_avl::idict_hashkey(1, 2, 0).is_err());
}

fn dispatch_idict_cases(cases: &BTreeMap<String, IdictCase>) {
    for (cid, case) in cases {
        if cid == "empty" {
            let empty = AvlIntegerIdict::new();
            for &(exp_found, k1, k2, _) in &case.unhashed {
                assert_eq!(
                    idict_avl::find_key1_key2_entry(&empty, k1, k2).is_some(),
                    exp_found
                );
            }
        } else if cid == "direct_ins" {
            verify_idict_direct_case(case);
        } else if cid == "wrap_def" {
            let mut idict = IntegerIdict::new();
            idict.define(7, 14, 111);
            idict.define(8, 16, 222);
            idict.define(7, 14, 333);
            for &(exp_found, k1, k2, exp_val) in &case.unhashed {
                assert_eq!(idict.lookup(k1, k2), exp_found.then_some(exp_val));
            }
        } else {
            verify_idict_rot_case(cid, case);
        }
    }
}

fn verify_idict_direct_case(case: &IdictCase) {
    let mut nodes: Vec<IdictNode> = Vec::new();
    let mut root: Option<usize> = None;
    for &(exp_dup, k1, k2, val) in &case.steps {
        let idx = nodes.len();
        nodes.push(make_idict_node(k1, k2, val, 1));
        let mut dup = false;
        if let Some(ref mut r) = root {
            idict_avl::insert_node(&mut nodes, idx, r, &mut dup);
            if dup {
                nodes.pop();
            }
        } else {
            root = Some(idx);
        }
        assert_eq!(dup, exp_dup);
    }
    let (hs, exp_coll) = case.tight_hash.expect("tight_hash");
    let mut tight_hash = vec![None; hs];
    let mut coll = 0_usize;
    idict_avl::do_enter_hash(&nodes, root, &mut tight_hash, &mut coll)
        .expect("idict do_enter_hash tight");
    assert_eq!(coll, exp_coll);

    let mut full_hash = vec![None; 4 * nodes.len()];
    let mut full_coll = 0_usize;
    idict_avl::do_enter_hash(&nodes, root, &mut full_hash, &mut full_coll)
        .expect("idict do_enter_hash full");
    let wrapped = AvlIntegerIdict {
        nodes,
        root,
        hash: full_hash,
    };
    for &(exp_found, k1, k2, exp_val) in &case.hashed {
        let got = idict_avl::find_key1_key2_entry(&wrapped, k1, k2);
        assert_eq!(got.is_some(), exp_found);
        if let Some(i) = got {
            assert_eq!(wrapped.nodes[i].value, exp_val);
        }
    }
}

fn verify_idict_rot_case(cid: &str, case: &IdictCase) {
    let mut avl = AvlIntegerIdict::new();
    let mut idict = IntegerIdict::new();
    for &(exp_dup, k1, k2, val) in &case.steps {
        assert_eq!(avl.define(k1, k2, val), exp_dup, "{cid}");
        assert_eq!(
            idict.define_and_report_duplicates(k1, k2, val),
            exp_dup,
            "{cid}"
        );
    }
    for &(exp_found, k1, k2, exp_val) in &case.unhashed {
        let idx = idict_avl::find_key1_key2_entry(&avl, k1, k2);
        assert_eq!(idx.is_some(), exp_found, "{cid}");
        if let Some(i) = idx {
            assert_eq!(avl.nodes[i].value, exp_val);
        }
    }
    let mut mapped = Vec::new();
    let map_ierr = idict_avl::do_integer_idict_map(&avl, &mut |k1, k2, v| {
        mapped.push((mapped.len() + 1, k1, k2, v));
        0
    });
    assert_eq!(map_ierr, 0);
    assert_eq!(mapped, case.map_full, "{cid}");

    if let Some((lim, exp_ierr, exp_seq, ek1, ek2, eval)) = case.map_stop {
        let mut seq = 0_usize;
        let mut lk1 = 0_i32;
        let mut lk2 = 0_i32;
        let mut lval = 0_i32;
        let ierr = idict_avl::do_integer_idict_map(&avl, &mut |k1, k2, v| {
            seq += 1;
            lk1 = k1;
            lk2 = k2;
            lval = v;
            if seq >= lim {
                -7
            } else {
                0
            }
        });
        assert_eq!(
            (ierr, seq, lk1, lk2, lval),
            (exp_ierr, exp_seq, ek1, ek2, eval)
        );
    }

    assert_eq!(idict.len(), case.entries.len());
    let got_entries: Vec<(usize, i32, i32, i32)> = idict
        .entries()
        .into_iter()
        .enumerate()
        .map(|(i, (k1, k2, v))| (i + 1, k1, k2, v))
        .collect();
    assert_eq!(got_entries, case.entries, "{cid}");

    let _ = avl.create_hash().expect("avl create_hash");
    let _ = idict.create_hash().expect("idict create_hash");
    for &(exp_found, k1, k2, exp_val) in &case.hashed {
        assert_eq!(
            idict_avl::find_key1_key2_entry(&avl, k1, k2).is_some(),
            exp_found
        );
        assert_eq!(idict.lookup(k1, k2), exp_found.then_some(exp_val));
    }
}

fn parse_signal(mode: &str) -> Option<bool> {
    match mode {
        "default" | "fill" => None,
        "true" => Some(true),
        "false" => Some(false),
        other => panic!("unknown signal mode {other:?}"),
    }
}

fn sp_expected_element(mode: &str, dims: usize, elem1: usize) -> u32 {
    let sig = parse_signal(mode);
    let idx0 = elem1 - 1;
    match dims {
        0 => {
            let mut val = 0.0_f32;
            set_nan_sp_0d(&mut val, sig);
            val.to_bits()
        }
        1 => {
            let mut arr = [0.0_f32; 3];
            set_nan_sp_1d(&mut arr, sig);
            arr[idx0].to_bits()
        }
        2 => {
            let mut arr = vec![vec![0.0_f32; 3]; 2];
            set_nan_sp_2d(&mut arr, sig);
            arr[idx0 / 3][idx0 % 3].to_bits()
        }
        3 => {
            let mut arr = vec![vec![vec![0.0_f32; 2]; 2]; 2];
            set_nan_sp_3d(&mut arr, sig);
            arr[idx0 / 4][(idx0 / 2) % 2][idx0 % 2].to_bits()
        }
        4 => {
            let mut arr = vec![vec![vec![vec![0.0_f32; 2]; 2]; 2]; 2];
            set_nan_sp_4d(&mut arr, sig);
            arr[idx0 / 8][(idx0 / 4) % 2][(idx0 / 2) % 2][idx0 % 2].to_bits()
        }
        _ => panic!("unexpected dims {dims}"),
    }
}

fn dp_expected_element(mode: &str, dims: usize, elem1: usize) -> u64 {
    let sig = parse_signal(mode);
    let fill = mode == "fill";
    let idx0 = elem1 - 1;
    match dims {
        0 => {
            let mut val = 0.0_f64;
            if fill {
                set_to_nan(&mut val);
            } else {
                set_nan_dp_0d(&mut val, sig);
            }
            val.to_bits()
        }
        1 => {
            let mut arr = [0.0_f64; 3];
            if fill {
                fill_with_nans(&mut arr);
            } else {
                set_nan_dp_1d(&mut arr, sig);
            }
            arr[idx0].to_bits()
        }
        2 => {
            let mut arr = vec![vec![0.0_f64; 3]; 2];
            if fill {
                fill_with_nans_2d(&mut arr);
            } else {
                set_nan_dp_2d(&mut arr, sig);
            }
            arr[idx0 / 3][idx0 % 3].to_bits()
        }
        3 => {
            let mut arr = vec![vec![vec![0.0_f64; 2]; 2]; 2];
            if fill {
                fill_with_nans_3d(&mut arr);
            } else {
                set_nan_dp_3d(&mut arr, sig);
            }
            arr[idx0 / 4][(idx0 / 2) % 2][idx0 % 2].to_bits()
        }
        4 => {
            let mut arr = vec![vec![vec![vec![0.0_f64; 2]; 2]; 2]; 2];
            if fill {
                fill_with_nans_4d(&mut arr);
            } else {
                set_nan_dp_4d(&mut arr, sig);
            }
            arr[idx0 / 8][(idx0 / 4) % 2][(idx0 / 2) % 2][idx0 % 2].to_bits()
        }
        _ => panic!("unexpected dims {dims}"),
    }
}

fn qp_expected_element(mode: &str, dims: usize, elem1: usize) -> QuadBits {
    let sig = parse_signal(mode);
    let idx0 = elem1 - 1;
    match dims {
        0 => {
            let mut val: QuadBits = [0, 0];
            set_nan_qp_0d(&mut val, sig);
            val
        }
        1 => {
            let mut arr: [QuadBits; 3] = [[0, 0]; 3];
            set_nan_qp_1d(&mut arr, sig);
            arr[idx0]
        }
        2 => {
            let mut arr: Vec<Vec<QuadBits>> = vec![vec![[0, 0]; 3]; 2];
            set_nan_qp_2d(&mut arr, sig);
            arr[idx0 / 3][idx0 % 3]
        }
        3 => {
            let mut arr = vec![vec![vec![[0, 0]; 2]; 2]; 2];
            set_nan_qp_3d(&mut arr, sig);
            arr[idx0 / 4][(idx0 / 2) % 2][idx0 % 2]
        }
        4 => {
            let mut arr = vec![vec![vec![vec![[0, 0]; 2]; 2]; 2]; 2];
            set_nan_qp_4d(&mut arr, sig);
            arr[idx0 / 8][(idx0 / 4) % 2][(idx0 / 2) % 2][idx0 % 2]
        }
        _ => panic!("unexpected dims {dims}"),
    }
}

fn verify_nan_suite(rows: &[&str], consumed: &mut [bool]) {
    for (idx, row) in rows.iter().enumerate() {
        let p: Vec<&str> = row.split('\t').collect();
        match p[0] {
            "nan_sp_pred" => {
                consumed[idx] = true;
                let bits = u32::from_str_radix(p[2], 16).expect("sp hex");
                let x = f32::from_bits(bits);
                assert_eq!(x.to_bits(), bits);
                assert_eq!(is_bad_sp(x), parse_bool(p[3]));
                assert_eq!(is_bad_real(x), parse_bool(p[4]));
                assert_eq!(is_nan_sp(x, None), parse_bool(p[5]));
                assert_eq!(is_nan_sp(x, Some(true)), parse_bool(p[6]));
                assert_eq!(is_nan_sp(x, Some(false)), parse_bool(p[7]));
                assert_eq!(is_inf_sp(x), parse_bool(p[8]));
            }
            "nan_sp_set" => {
                consumed[idx] = true;
                let dims: usize = p[2].parse().expect("dims");
                let elem: usize = p[4].parse().expect("elem");
                let exp = u32::from_str_radix(p[5], 16).expect("sp set hex");
                let got = sp_expected_element(p[3], dims, elem);
                assert_eq!(u64::from(got), u64::from(exp), "row {row}");
            }
            "nan_dp_pred" => {
                consumed[idx] = true;
                let bits = u64::from_str_radix(p[2], 16).expect("dp hex");
                let x = f64::from_bits(bits);
                assert_eq!(x.to_bits(), bits);
                assert_eq!(is_bad(x), parse_bool(p[3]));
                assert_eq!(is_bad(x), parse_bool(p[4]));
                assert_eq!(is_nan_dp(x, None), parse_bool(p[5]));
                assert_eq!(is_nan_dp(x, Some(true)), parse_bool(p[6]));
                assert_eq!(is_nan_dp(x, Some(false)), parse_bool(p[7]));
                assert_eq!(is_inf_dp(x), parse_bool(p[8]));
            }
            "nan_dp_set" => {
                consumed[idx] = true;
                let dims: usize = p[2].parse().expect("dims");
                let elem: usize = p[4].parse().expect("elem");
                let exp = u64::from_str_radix(p[5], 16).expect("dp set hex");
                let got = dp_expected_element(p[3], dims, elem);
                assert_eq!(got, exp, "row {row}");
            }
            "nan_qp_pred" => {
                consumed[idx] = true;
                let lo = u64::from_str_radix(p[2], 16).expect("lo");
                let hi = u64::from_str_radix(p[3], 16).expect("hi");
                let x: QuadBits = [lo, hi];
                assert_eq!(is_bad_qp(x), parse_bool(p[4]));
                assert_eq!(is_bad_quad(x), parse_bool(p[5]));
                assert_eq!(is_nan_qp(x, None), parse_bool(p[6]));
                assert_eq!(is_nan_qp(x, Some(true)), parse_bool(p[7]));
                assert_eq!(is_nan_qp(x, Some(false)), parse_bool(p[8]));
                assert_eq!(is_inf_qp(x), parse_bool(p[9]));
            }
            "nan_qp_set" => {
                consumed[idx] = true;
                let dims: usize = p[2].parse().expect("dims");
                let elem: usize = p[4].parse().expect("elem");
                let exp_lo = u64::from_str_radix(p[5], 16).expect("exp_lo");
                let exp_hi = u64::from_str_radix(p[6], 16).expect("exp_hi");
                let got = qp_expected_element(p[3], dims, elem);
                assert_eq!(got, [exp_lo, exp_hi], "row {row}");
            }
            _ => {}
        }
    }
}

fn check_string_row(idx: usize, row: &str, p: &[&str], consumed: &mut [bool]) {
    match p[0] {
        "split_line" => {
            consumed[idx] = true;
            let num: usize = p[2].parse().expect("num");
            let raw = decode_hex_string(p[3]);
            let exp: Vec<Vec<u8>> = if num == 0 {
                assert_eq!(p[4], "-", "row {row}");
                Vec::new()
            } else {
                p[4].split('|').map(decode_hex_bytes).collect()
            };
            let got = split_line(&raw, num).expect("split_line");
            let got_bytes: Vec<Vec<u8>> =
                got.into_iter().map(String::into_bytes).collect();
            assert_eq!(got_bytes, exp, "row {row}");
        }
        "strip" => {
            consumed[idx] = true;
            let raw = decode_hex_string(p[2]);
            let set = decode_hex_string(p[3]);
            let exp = decode_hex_bytes(p[4]);
            assert_eq!(strip(&raw, &set).into_bytes(), exp, "row {row}");
        }
        "str_case" => {
            consumed[idx] = true;
            let raw = decode_hex_string(p[2]);
            let exp_up = decode_hex_bytes(p[3]);
            let exp_lo = decode_hex_bytes(p[4]);
            assert_eq!(str_up_case(&raw).into_bytes(), exp_up, "row {row}");
            assert_eq!(str_low_case(&raw).into_bytes(), exp_lo, "row {row}");
        }
        "switch_str" => {
            consumed[idx] = true;
            let flag = parse_bool(p[2]);
            let s1 = decode_hex_string(p[3]);
            let s2 = decode_hex_string(p[4]);
            let exp = decode_hex_bytes(p[5]);
            assert_eq!(
                switch_str(&s1, &s2, flag).into_bytes(),
                exp,
                "row {row}"
            );
        }
        "remove_underbars" => {
            consumed[idx] = true;
            let raw = decode_hex_string(p[2]);
            let exp = decode_hex_bytes(p[3]);
            assert_eq!(remove_underbars(&raw).into_bytes(), exp, "row {row}");
        }
        _ => {}
    }
}

fn verify_token_and_string_suites(rows: &[&str], consumed: &mut [bool]) {
    let mut tok_cases: BTreeMap<String, (usize, usize, String)> =
        BTreeMap::new();
    let mut tok_items: BTreeMap<String, Vec<(usize, i32, Vec<u8>)>> =
        BTreeMap::new();

    for (idx, row) in rows.iter().enumerate() {
        let p: Vec<&str> = row.split('\t').collect();
        match p[0] {
            "token_case" => {
                consumed[idx] = true;
                let bl: usize = p[2].parse().expect("buf_len");
                let sl: usize = p[3].parse().expect("str_len");
                let stream = decode_hex_string(p[4]);
                tok_cases.insert(p[1].to_owned(), (bl, sl, stream));
            }
            "token_item" => {
                consumed[idx] = true;
                let seq: usize = p[2].parse().expect("seq");
                let code: i32 = p[3].parse().expect("code");
                let bytes = decode_hex_bytes(p[4]);
                tok_items
                    .entry(p[1].to_owned())
                    .or_default()
                    .push((seq, code, bytes));
            }
            _ => check_string_row(idx, row, &p, consumed),
        }
    }

    for (cid, (bl, sl, stream)) in &tok_cases {
        let mut lexer = if *bl == TOKEN_BUFFER_LEN && *sl == TOKEN_BUFFER_LEN {
            Tokenizer::new(stream)
        } else {
            Tokenizer::with_lengths(stream, *bl, *sl)
        };
        let mut got = Vec::new();
        loop {
            let tok = lexer.next_token();
            let is_eof = tok == Token::Eof;
            let (code, bytes) = token_to_code(&tok);
            got.push((got.len() + 1, code, bytes));
            if is_eof {
                break;
            }
        }
        assert_eq!(&got, &tok_items[cid], "token case {cid}");
    }
    assert!(split_line("onlyone", 3).is_err());
}

fn sandbox_path(base: &Path, leaf: &str) -> String {
    base.join(leaf).to_string_lossy().into_owned()
}

struct SandboxPaths {
    root: PathBuf,
    src: String,
    reg: String,
    c1: String,
    c2: String,
    m1: String,
    m2: String,
}

fn check_sys_cp_mv_row(
    sp: &SandboxPaths,
    cid: &str,
    exp_rc: i32,
    exp_flag: bool,
    exp_bytes: &[u8],
) {
    match cid {
        "cp_ok" => {
            assert_eq!(
                system_unwired::cp(
                    &format!("{}   ", sp.src),
                    &format!("{}  ", sp.c1),
                ),
                exp_rc
            );
            assert_eq!(fs::read(&sp.c1).expect("read c1"), exp_bytes);
        }
        "cp_missing_src" => {
            assert_eq!(
                system_unwired::cp(
                    &sandbox_path(&sp.root, "missing.txt"),
                    &sandbox_path(&sp.root, "cm.txt"),
                ),
                exp_rc
            );
        }
        "cp_bad_dest" => {
            assert_eq!(
                system_unwired::cp(
                    &sp.src,
                    &sandbox_path(&sp.root, "no_dir/c_bad.txt"),
                ),
                exp_rc
            );
        }
        "cp_dir_src" => {
            assert_eq!(
                system_unwired::cp(
                    &sandbox_path(&sp.root, "a"),
                    &sandbox_path(&sp.root, "c_dir.txt"),
                ),
                exp_rc
            );
        }
        "cp_file_ok" => {
            cp_file(&sp.src, &sp.c2, None).expect("cp_file");
            assert_eq!(fs::read(&sp.c2).expect("read c2"), exp_bytes);
        }
        "cp_file_skip" => {
            cp_file(
                &sandbox_path(&sp.root, "missing.txt"),
                &sandbox_path(&sp.root, "c_skip.txt"),
                Some(true),
            )
            .expect("cp_file skip");
        }
        "mv_ok" => {
            assert_eq!(
                system_unwired::mv(
                    &format!("{}   ", sp.c1),
                    &format!("{}  ", sp.m1),
                ),
                exp_rc
            );
            assert_eq!(!Path::new(&sp.c1).exists(), exp_flag);
            assert_eq!(fs::read(&sp.m1).expect("read m1"), exp_bytes);
        }
        "mv_missing_src" => {
            assert_eq!(
                system_unwired::mv(
                    &sandbox_path(&sp.root, "missing.txt"),
                    &sandbox_path(&sp.root, "mm.txt"),
                ),
                exp_rc
            );
        }
        "mv_lib_ok" => {
            mv(&sp.c2, &sp.m2, Some(false)).expect("mv");
            assert_eq!(Path::new(&sp.m2).exists(), exp_flag);
        }
        "mv_lib_skip" => {
            mv(
                &sandbox_path(&sp.root, "missing.txt"),
                &sandbox_path(&sp.root, "m_skip.txt"),
                Some(true),
            )
            .expect("mv skip");
        }
        other => panic!("unexpected sys_fs case {other:?}"),
    }
}

fn check_sys_fs_row(sp: &SandboxPaths, p: &[&str]) {
    let cid = p[1];
    let exp_rc: i32 = p[3].parse().expect("rc");
    let exp_flag = parse_bool(p[4]);
    let exp_bytes = decode_hex_bytes(p[5]);
    match cid {
        "is_dir_empty" => assert_eq!(system_unwired::is_dir(""), exp_flag),
        "is_dir_spaces" => assert_eq!(system_unwired::is_dir("   "), exp_flag),
        "is_dir_file" => assert_eq!(system_unwired::is_dir(&sp.src), exp_flag),
        "folder_missing" => {
            assert_eq!(
                folder_exists(&sandbox_path(&sp.root, "missing_dir   ")),
                exp_flag
            );
        }
        "mkdir_p_nested" => {
            let d = sandbox_path(&sp.root, "a/b   ");
            assert_eq!(system_unwired::mkdir_p(&d), exp_rc);
            assert_eq!(
                system_unwired::is_dir(&sandbox_path(&sp.root, "a/b")),
                exp_flag
            );
        }
        "mkdir_p_exists" => {
            let d = sandbox_path(&sp.root, "a/b");
            assert_eq!(system_unwired::mkdir_p(&d), exp_rc);
            assert_eq!(system_unwired::is_dir(&d), exp_flag);
        }
        "mkdir_p_regfile" => {
            assert_eq!(system_unwired::mkdir_p(&sp.reg), exp_rc);
            assert_eq!(system_unwired::is_dir(&sp.reg), exp_flag);
        }
        "mkdir_p_under_file" => {
            let sub = sandbox_path(&sp.root, "reg_file/sub");
            assert_eq!(system_unwired::mkdir_p(&sub), exp_rc);
            assert!(!exp_flag);
        }
        "mkdir_p_4096" => {
            assert_eq!(system_unwired::mkdir_p(&"x".repeat(4096)), exp_rc);
        }
        "lib_mkdir" => {
            mkdir(&sandbox_path(&sp.root, "c/d  ")).expect("mkdir");
            assert_eq!(folder_exists(&sandbox_path(&sp.root, "c/d")), exp_flag);
        }
        _ => check_sys_cp_mv_row(sp, cid, exp_rc, exp_flag, &exp_bytes),
    }
}

fn check_sys_err_row(sp: &SandboxPaths, p: &[&str]) {
    let exp_rc: i32 = p[2].parse().expect("err rc");
    assert_ne!(exp_rc, 0);
    let _ = decode_hex_bytes(p[3]);
    match p[1] {
        "err_mkdir" => {
            assert!(mkdir(&sandbox_path(&sp.root, "reg_file/child")).is_err());
        }
        "err_mv" => {
            let miss = sandbox_path(&sp.root, "does_not_exist.txt");
            let out = sandbox_path(&sp.root, "mv_err_out.txt");
            assert_eq!(mv(&miss, &out, None), mv_error(&miss, &out, -1));
        }
        "err_cp_src" => {
            let miss = sandbox_path(&sp.root, "does_not_exist.txt");
            let out = sandbox_path(&sp.root, "cp_err_out.txt");
            assert_eq!(
                cp_file(&miss, &out, None),
                cp_file_error(&miss, &out, -1)
            );
        }
        "err_cp_dest" => {
            let bad = sandbox_path(&sp.root, "no_such_dir/cp_err_out.txt");
            assert_eq!(
                cp_file(&sp.src, &bad, Some(false)),
                cp_file_error(&sp.src, &bad, -2)
            );
        }
        other => panic!("unexpected sys_err case {other:?}"),
    }
}

fn verify_sys_fs_and_err_suites(rows: &[&str], consumed: &mut [bool]) {
    let guard = TempDirGuard::create("spyres_utils_r2_fs");
    let root = guard.path.clone();
    let sp = SandboxPaths {
        src: sandbox_path(&root, "src.txt"),
        reg: sandbox_path(&root, "reg_file"),
        c1: sandbox_path(&root, "c1.txt"),
        c2: sandbox_path(&root, "c2.txt"),
        m1: sandbox_path(&root, "m1.txt"),
        m2: sandbox_path(&root, "m2.txt"),
        root,
    };
    fs::write(&sp.src, b"hello mesa 26.4.1\n").expect("write src");
    fs::write(&sp.reg, b"file\n").expect("write reg");

    let c_bytes = system_unwired::f_c_string(&format!("{}   ", sp.src));
    assert_eq!(c_bytes, format!("{}\0", sp.src).into_bytes());

    for (idx, row) in rows.iter().enumerate() {
        let p: Vec<&str> = row.split('\t').collect();
        match p[0] {
            "sys_fs" => {
                consumed[idx] = true;
                check_sys_fs_row(&sp, &p);
            }
            "sys_err" => {
                consumed[idx] = true;
                check_sys_err_row(&sp, &p);
            }
            _ => {}
        }
    }
}

fn verify_sdk_and_omp_suites(rows: &[&str], consumed: &mut [bool]) {
    let _env_guard = EnvGuard::capture(&[
        "MESASDK_VERSION",
        "MESASDK_ROOT",
        "OMP_NUM_THREADS",
    ]);
    let sdk_guard = TempDirGuard::create("spyres_utils_r2_sdk");
    let fake_root = sdk_guard.path.join("sdk_fake");
    let quoted_root = sdk_guard.path.join("sdk_quoted");
    fs::create_dir_all(fake_root.join("bin")).expect("fake bin");
    fs::create_dir_all(quoted_root.join("bin")).expect("quoted bin");
    fs::write(
        fake_root.join("bin/mesasdk_version"),
        "#!/bin/sh\n# 2\n# 3\n# 4\necho \"x86_64-linux-26.6.1\"\n",
    )
    .expect("write fake script");
    fs::write(
        quoted_root.join("bin/mesasdk_version"),
        "#!/bin/sh\n# 2\n# 3\n# 4\necho \"  x86-64\"\"linux\"\"-26.6.1  \"\n",
    )
    .expect("write quoted script");

    for (idx, row) in rows.iter().enumerate() {
        let p: Vec<&str> = row.split('\t').collect();
        match p[0] {
            "sdk_ver" => {
                consumed[idx] = true;
                assert_eq!(p[2], "0");
                let exp = decode_hex_bytes(p[3]);
                match p[1] {
                    "sdk_missing_both" => {
                        std::env::remove_var("MESASDK_VERSION");
                        std::env::remove_var("MESASDK_ROOT");
                    }
                    "sdk_env_only" => {
                        std::env::set_var(
                            "MESASDK_VERSION",
                            "env_fallback_ver",
                        );
                        std::env::remove_var("MESASDK_ROOT");
                    }
                    "sdk_empty_root" => {
                        std::env::set_var("MESASDK_VERSION", "ignored");
                        std::env::set_var("MESASDK_ROOT", "   ");
                    }
                    "sdk_root_file" => {
                        std::env::set_var("MESASDK_VERSION", "ignored");
                        std::env::set_var(
                            "MESASDK_ROOT",
                            format!("{}   ", fake_root.display()),
                        );
                    }
                    "sdk_root_quotes" => {
                        std::env::set_var("MESASDK_VERSION", "ignored");
                        std::env::set_var("MESASDK_ROOT", &quoted_root);
                    }
                    other => panic!("unexpected sdk case {other:?}"),
                }
                assert_eq!(
                    get_mesasdk_version().into_bytes(),
                    exp,
                    "row {row}"
                );
            }
            "omp_threads" => {
                consumed[idx] = true;
                std::env::set_var("OMP_NUM_THREADS", "1");
                let arg: i32 = p[3].parse().expect("omp arg");
                let exp: i32 = p[4].parse().expect("omp exp");
                if p[2] == "set" {
                    utils_omp_set_num_threads(arg);
                }
                assert_eq!(utils_omp_get_max_threads(), exp, "row {row}");
            }
            _ => {}
        }
    }
}

#[test]
fn test_mesa_26_4_1_utils_r2_oracles_exact() {
    let rows: Vec<&str> = UTILS_R2_ORACLES
        .lines()
        .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
        .collect();
    assert_eq!(rows.len(), 998, "expected exact 998 oracle data rows");
    let mut consumed = vec![false; rows.len()];

    verify_dict_suite(&rows, &mut consumed);
    verify_idict_suite(&rows, &mut consumed);
    verify_nan_suite(&rows, &mut consumed);
    verify_token_and_string_suites(&rows, &mut consumed);
    verify_sys_fs_and_err_suites(&rows, &mut consumed);
    verify_sdk_and_omp_suites(&rows, &mut consumed);

    assert!(
        consumed.iter().all(|&c| c),
        "unconsumed oracle rows present"
    );
}
