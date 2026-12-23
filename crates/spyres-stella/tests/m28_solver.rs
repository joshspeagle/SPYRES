// SPDX-License-Identifier: GPL-3.0-or-later
//! Exact IEEE-754 bit-level checks for STELLA S1c-1 (`#172`): sparse LU
//! solver (`m28y12`, `m30y12`, `m28bys`, `m30bys`, `m28dys`, `m28cys`,
//! `m30cys`, `m28cyn`, `m30cyn`), Harwell/NAG helpers (`f01brq`..`f01brz`,
//! `p01abf`, `p01abz`, `x04aaf`, `x04abf`, `x04baf`), and utilities (`words`,
//! `burnc`, `vtime`).
//!
//! Reference values are loaded directly from
//! `benchmarks/fortran_mesa/stella_solver_oracles/mesa_26_4_1_stella_solver.hex`
//! via `include_str!` as the single source of truth.

#![allow(clippy::similar_names, clippy::too_many_lines)]

use std::collections::BTreeMap;

use spyres_stella::{
    bas_tat, burnc, dat_tim, f01brq, f01brr, f01brs, f01brv, f01brx, f01bry,
    f01brz, format_unix_datetime, ltime, m28bys, m28cyn, m28cys, m28y12,
    m30bys, p01abf, p01abz, second, tremain, tremain_with_elapsed, vtime,
    words, x04aaf, x04abf, x04baf, NagState, StellaError, RUN_TIME_SECONDS,
};

const ORACLE_HEX: &str = include_str!(
    "../../../benchmarks/fortran_mesa/stella_solver_oracles/mesa_26_4_1_stella_solver.hex"
);

struct Oracle(BTreeMap<&'static str, &'static str>);

impl Oracle {
    fn load() -> Self {
        let mut map = BTreeMap::new();
        for line in ORACLE_HEX.lines() {
            let trimmed = line.trim_end_matches(['\r', '\n']);
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let (k, v) = trimmed
                .split_once('=')
                .unwrap_or_else(|| panic!("malformed oracle line: {trimmed}"));
            let prev = map.insert(k, v);
            assert!(prev.is_none(), "duplicate oracle key: {k}");
        }
        Self(map)
    }

    fn raw(&self, key: &str) -> &'static str {
        self.0
            .get(key)
            .unwrap_or_else(|| panic!("missing oracle key: {key}"))
    }

    fn int(&self, key: &str) -> i32 {
        self.raw(key)
            .trim()
            .parse::<i32>()
            .unwrap_or_else(|e| panic!("bad int for {key}: {e}"))
    }

    fn ivec(&self, key: &str) -> Vec<i32> {
        self.raw(key)
            .split(',')
            .map(|tok| {
                tok.trim()
                    .parse::<i32>()
                    .unwrap_or_else(|e| panic!("bad ivec item for {key}: {e}"))
            })
            .collect()
    }

    fn f64_bits(&self, key: &str) -> Vec<u64> {
        self.raw(key)
            .split(',')
            .map(|tok| {
                let s = tok.trim().strip_prefix("0x").unwrap_or_else(|| {
                    panic!("expected 0x hex for {key}, got {tok}")
                });
                u64::from_str_radix(s, 16)
                    .unwrap_or_else(|e| panic!("bad hex for {key}: {e}"))
            })
            .collect()
    }

    fn f32_bits(&self, key: &str) -> u32 {
        let s = self
            .raw(key)
            .trim()
            .strip_prefix("0x")
            .unwrap_or_else(|| panic!("expected 0x f32 hex for {key}"));
        u32::from_str_radix(s, 16)
            .unwrap_or_else(|e| panic!("bad f32 hex for {key}: {e}"))
    }
}

fn assert_bits_eq(oracle: &Oracle, key: &str, got: &[f64]) {
    let expected = oracle.f64_bits(key);
    assert_eq!(got.len(), expected.len(), "{key}: length mismatch");
    for (i, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
        assert_eq!(
            g.to_bits(),
            e,
            "{key}[{i}]: got 0x{:016X} ({g:e}), expected 0x{e:016X} ({:e})",
            g.to_bits(),
            f64::from_bits(e)
        );
    }
}

fn irr_10x10_triplets() -> (Vec<i32>, Vec<i32>, Vec<f64>) {
    let mut irn = Vec::with_capacity(34);
    let mut icn = Vec::with_capacity(34);
    let mut a = Vec::with_capacity(34);
    for i in 1..=10_i32 {
        irn.push(i);
        icn.push(i);
        a.push(5.0 + 0.125 * f64::from(i));
        if i < 10 {
            irn.push(i);
            icn.push(i + 1);
            a.push(-0.5 - 0.05 * f64::from(i));
            irn.push(i + 1);
            icn.push(i);
            a.push(0.75 + 0.025 * f64::from(i));
        }
    }
    for (r, c, v) in [
        (1, 6, 0.9),
        (2, 9, -0.8),
        (4, 10, 0.6),
        (7, 1, -0.7),
        (10, 3, 0.5),
        (8, 2, -0.4),
    ] {
        irn.push(r);
        icn.push(c);
        a.push(v);
    }
    (irn, icn, a)
}

#[test]
fn f01br_helpers_match_mesasdk_bits() {
    let o = Oracle::load();

    // F01BRZ: sort by row index.
    let mut irn = [3, 1, 5, 2, 1, 4, 3, 5, 2, 4];
    let mut icn = [2, 4, 5, 2, 1, 3, 3, 4, 1, 4];
    let mut a = [2.5, -1.25, 7.0, 3.0, 4.5, -0.5, 6.25, 1.5, 0.75, 8.0];
    let mut jptr = [0_i32; 5];
    f01brz(5, 10, &mut a, &mut icn, &mut jptr, &mut irn);
    assert_bits_eq(&o, "F01BRZ.a", &a);
    assert_eq!(icn, o.ivec("F01BRZ.icn").as_slice());
    assert_eq!(jptr, o.ivec("F01BRZ.jptr").as_slice());
    assert_eq!(irn, o.ivec("F01BRZ.irn").as_slice());

    // F01BRX / F01BRW: transversal on matrix with zero diagonal.
    let lenr = [2, 2, 2, 2, 2];
    let ip = [1, 3, 5, 7, 9];
    let icn_x = [2, 3, 1, 4, 2, 5, 3, 4, 1, 5];
    let mut iperm = [0_i32; 5];
    let mut iw5 = [0_i32; 25];
    let mut numnz = 0_i32;
    f01brx(5, &icn_x, 20, &ip, &lenr, &mut iperm, &mut numnz, &mut iw5);
    assert_eq!(numnz, o.int("F01BRX.numnz"));
    assert_eq!(iperm, o.ivec("F01BRX.iperm").as_slice());

    // F01BRV / F01BRU: block SCC decomposition.
    let lenr_v = [2, 2, 1, 2, 2];
    let ip_v = [1, 3, 5, 6, 8];
    let icn_v = [1, 2, 1, 2, 3, 1, 4, 4, 5];
    let mut ior = [0_i32; 5];
    let mut ib = [0_i32; 5];
    let mut iw3 = [0_i32; 15];
    let mut num = 0_i32;
    f01brv(
        5, &icn_v, 20, &ip_v, &lenr_v, &mut ior, &mut ib, &mut num, &mut iw3,
    );
    assert_eq!(num, o.int("F01BRV.num"));
    assert_eq!(ior, o.ivec("F01BRV.ior").as_slice());
    assert_eq!(ib, o.ivec("F01BRV.ib").as_slice());

    // F01BRY: full block lower triangular reorder.
    let mut state = NagState::default();
    let mut a_y = [0.0_f64; 20];
    let mut icn_y = [0_i32; 20];
    a_y[..9].copy_from_slice(&[4.0, 1.0, 2.0, 5.0, 3.0, -1.0, 6.0, 2.0, 7.0]);
    icn_y[..9].copy_from_slice(&[1, 2, 1, 2, 3, 1, 4, 4, 5]);
    let mut lenr_y = [2, 2, 1, 2, 2];
    let mut idisp_y = [0_i32; 10];
    let mut ip_y = [0_i32; 5];
    let mut iq_y = [0_i32; 5];
    let mut lenoff_y = [0_i32; 5];
    let mut iw2_y = [0_i32; 10];
    let mut ifail = 1_i32;
    f01bry(
        &mut state,
        5,
        &mut icn_y,
        &mut a_y,
        20,
        &mut lenr_y,
        &mut idisp_y,
        &mut ip_y,
        &mut iq_y,
        &mut lenoff_y,
        &mut iw5,
        &mut iw2_y,
        true,
        &mut ifail,
    );
    assert_eq!(ifail, o.int("F01BRY.ifail"));
    assert_eq!(idisp_y, o.ivec("F01BRY.idisp").as_slice());
    assert_eq!(lenr_y, o.ivec("F01BRY.lenr").as_slice());
    assert_eq!(lenoff_y, o.ivec("F01BRY.lenoff").as_slice());
    assert_eq!(ip_y, o.ivec("F01BRY.ip").as_slice());
    assert_eq!(iq_y, o.ivec("F01BRY.iq").as_slice());
    assert_bits_eq(&o, "F01BRY.a", &a_y);
    assert_eq!(icn_y, o.ivec("F01BRY.icn").as_slice());

    // F01BRY tight LICN -> ifail = 7.
    let mut a_t = [4.0, 1.0, 2.0, 5.0, 3.0, -1.0, 6.0, 2.0, 7.0];
    let mut icn_t = [1, 2, 1, 2, 3, 1, 4, 4, 5];
    let mut lenr_t = [2, 2, 1, 2, 2];
    let mut idisp_t = [0_i32; 10];
    ifail = 11;
    f01bry(
        &mut state,
        5,
        &mut icn_t,
        &mut a_t,
        9,
        &mut lenr_t,
        &mut idisp_t,
        &mut ip_y,
        &mut iq_y,
        &mut lenoff_y,
        &mut iw5,
        &mut iw2_y,
        true,
        &mut ifail,
    );
    assert_eq!(ifail, o.int("F01BRY_TIGHT.ifail"));
    assert_eq!(idisp_t, o.ivec("F01BRY_TIGHT.idisp").as_slice());

    // F01BRR: permute P*A*Q in place.
    let mut lenr_r = [2, 1, 2, 1];
    let mut icn_r = [1, 4, 2, 1, 3, 4];
    let mut a_r = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let ip_r = [3, 1, 4, 2];
    let iq_r = [4, 2, 1, 3];
    let mut iw2_r = [0_i32; 8];
    let mut iw1_r = [0_i32; 6];
    f01brr(
        4,
        &mut icn_r,
        &mut a_r,
        6,
        &mut lenr_r,
        &ip_r,
        &iq_r,
        &mut iw2_r,
        &mut iw1_r,
    );
    assert_eq!(lenr_r, o.ivec("F01BRR.lenr").as_slice());
    assert_eq!(icn_r, o.ivec("F01BRR.icn").as_slice());
    assert_bits_eq(&o, "F01BRR.a", &a_r);

    // F01BRS with reals = true and reals = false.
    let mut a_s: [f64; 10] =
        std::array::from_fn(|i| f64::from(u32::try_from(i + 1).unwrap()) * 1.5);
    let mut icn_s = [0, 0, 1, 2, 0, 3, 0, 4, 5, 0];
    let mut iptr_s = [3, 8];
    let mut iactiv = 3_i32;
    let mut iup = 0_i32;
    f01brs(
        &mut a_s,
        &mut icn_s,
        &mut iptr_s,
        2,
        &mut iactiv,
        10,
        true,
        &mut iup,
    );
    assert_eq!(iactiv, o.int("F01BRS_REAL.iactiv"));
    assert_eq!(iup, o.int("F01BRS_REAL.iup"));
    assert_eq!(iptr_s, o.ivec("F01BRS_REAL.iptr").as_slice());
    assert_eq!(icn_s, o.ivec("F01BRS_REAL.icn").as_slice());
    assert_bits_eq(&o, "F01BRS_REAL.a", &a_s);

    let mut a_si = [-99.0_f64; 10];
    let mut icn_si = [0, 1, 0, 2, 3, 0, 4, 0, 0, 5];
    let mut iptr_si = [2, 7];
    iactiv = 2;
    iup = 4;
    f01brs(
        &mut a_si,
        &mut icn_si,
        &mut iptr_si,
        2,
        &mut iactiv,
        10,
        false,
        &mut iup,
    );
    assert_eq!(iactiv, o.int("F01BRS_INT.iactiv"));
    assert_eq!(iup, o.int("F01BRS_INT.iup"));
    assert_eq!(iptr_si, o.ivec("F01BRS_INT.iptr").as_slice());
    assert_eq!(icn_si, o.ivec("F01BRS_INT.icn").as_slice());
    assert!(a_si.iter().all(|&v| v.to_bits() == (-99.0_f64).to_bits()));

    // F01BRQ direct check.
    let mut w_q = [0.0_f64; 3];
    f01brq(
        3,
        &[1, 3, 1, 2, 3, 2, 3],
        &[2.0, -0.5, 0.25, 4.0, 1.5, -0.75, 3.0],
        7,
        &[2, 3, 2],
        &[0, 1, 1],
        &mut w_q,
    )
    .unwrap();
    assert_bits_eq(&o, "F01BRQ.w", &w_q);

    // F01BRW structurally singular permutation fill.
    let mut iperm_s = [0_i32; 3];
    let mut iw5_s = [0_i32; 15];
    f01brx(
        3,
        &[2, 2],
        10,
        &[1, 2, 3],
        &[1, 1, 0],
        &mut iperm_s,
        &mut numnz,
        &mut iw5_s,
    );
    assert_eq!(numnz, o.int("F01BRW_SING.numnz"));
    assert_eq!(iperm_s, o.ivec("F01BRW_SING.iperm").as_slice());
}

#[test]
fn m28y12_and_solves_reducible_block_and_noblk_match_mesasdk() {
    let o = Oracle::load();
    let n = 6;
    let nz = 15;
    let licn = 48;
    let lirn = 48;
    let irn0 = [6, 4, 2, 5, 1, 3, 6, 5, 4, 3, 2, 1, 5, 4, 6];
    let icn0 = [5, 3, 1, 5, 2, 4, 6, 6, 4, 3, 2, 1, 2, 1, 3];
    let a0 = [
        0.5, -0.3, 1.25, 5.0, -0.75, 0.4, 6.0, 1.5, 4.5, 3.5, 4.0, 2.5, 0.2,
        -0.6, 0.8,
    ];
    let rhs_orig = [1.0, -2.0, 3.5, 0.5, -1.25, 2.75];

    // LBLOCK = true, GROW = true (exercises M28Y12:277 unshifted ICN quirk).
    let mut state = NagState::default();
    let mut a = vec![0.0_f64; licn];
    let mut icn = vec![0_i32; licn];
    let mut irn = vec![0_i32; lirn];
    a[..nz].copy_from_slice(&a0);
    icn[..nz].copy_from_slice(&icn0);
    irn[..nz].copy_from_slice(&irn0);
    let mut ikeep = vec![0_i32; 5 * n];
    let mut iw = vec![0_i32; 8 * n];
    let mut w = vec![0.0_f64; n];
    let mut idisp = [0, 0, 0, 0, 0, 0, 0, 91, 92, 93, 94];
    let mut ifail = 1_i32;
    m28y12(
        &mut state, 6, 15, &mut a, 48, &mut irn, 48, &mut icn, 0.1, &mut ikeep,
        &mut iw, &mut w, true, true, [false; 4], &mut idisp, &mut ifail, 0.0,
    )
    .unwrap();
    assert_eq!(ifail, o.int("M28Y12_RED_BLK.ifail"));
    assert_eq!(idisp, o.ivec("M28Y12_RED_BLK.idisp").as_slice());
    assert_eq!(ikeep, o.ivec("M28Y12_RED_BLK.ikeep"));
    assert_bits_eq(&o, "M28Y12_RED_BLK.w", &w);
    assert_bits_eq(&o, "M28Y12_RED_BLK.a_head", &a[..15]);
    assert_eq!(&icn[..15], o.ivec("M28Y12_RED_BLK.icn_head").as_slice());

    let id2 = [idisp[0], idisp[1]];
    let mut resid = -1.0_f64;
    let mut rhs = rhs_orig;
    m28cys(
        6, &a, 48, &icn, &mut ikeep, &mut rhs, &mut w, 1, &id2, &mut resid,
    )
    .unwrap();
    assert_bits_eq(&o, "M28Y12_RED_BLK.cys_fwd_x", &rhs);
    assert_bits_eq(&o, "M28Y12_RED_BLK.cys_fwd_r", &[resid]);

    rhs = rhs_orig;
    m28cys(
        6, &a, 48, &icn, &mut ikeep, &mut rhs, &mut w, 2, &id2, &mut resid,
    )
    .unwrap();
    assert_bits_eq(&o, "M28Y12_RED_BLK.cys_tr_x", &rhs);
    assert_bits_eq(&o, "M28Y12_RED_BLK.cys_tr_r", &[resid]);

    rhs = rhs_orig;
    ifail = 9;
    m28cyn(
        6, &a, 48, &icn, &mut ikeep, &mut rhs, &mut w, 1, &id2, &mut resid,
        &mut ifail,
    )
    .unwrap();
    assert_eq!(ifail, o.int("M28Y12_RED_BLK.cyn_fwd_ifail"));
    assert_bits_eq(&o, "M28Y12_RED_BLK.cyn_fwd_x", &rhs);
    assert_bits_eq(&o, "M28Y12_RED_BLK.cyn_fwd_r", &[resid]);

    rhs = rhs_orig;
    ifail = 9;
    m28cyn(
        6, &a, 48, &icn, &mut ikeep, &mut rhs, &mut w, 2, &id2, &mut resid,
        &mut ifail,
    )
    .unwrap();
    assert_eq!(ifail, o.int("M28Y12_RED_BLK.cyn_tr_ifail"));
    assert_bits_eq(&o, "M28Y12_RED_BLK.cyn_tr_x", &rhs);
    assert_bits_eq(&o, "M28Y12_RED_BLK.cyn_tr_r", &[resid]);

    // LBLOCK = false keeps idisp[7..10] intact (M28Y12:249-255).
    a.fill(0.0);
    icn.fill(0);
    irn.fill(0);
    a[..nz].copy_from_slice(&a0);
    icn[..nz].copy_from_slice(&icn0);
    irn[..nz].copy_from_slice(&irn0);
    idisp = [0, 0, 0, 0, 0, 0, 0, 91, 92, 93, 94];
    ifail = 1;
    m28y12(
        &mut state, 6, 15, &mut a, 48, &mut irn, 48, &mut icn, 0.5, &mut ikeep,
        &mut iw, &mut w, false, true, [false; 4], &mut idisp, &mut ifail, 0.0,
    )
    .unwrap();
    assert_eq!(ifail, o.int("M28Y12_RED_NOBLK.ifail"));
    assert_eq!(idisp, o.ivec("M28Y12_RED_NOBLK.idisp").as_slice());
    assert_bits_eq(&o, "M28Y12_RED_NOBLK.w", &w);
    rhs = rhs_orig;
    let id2_nb = [idisp[0], idisp[1]];
    m28cys(
        6, &a, 48, &icn, &mut ikeep, &mut rhs, &mut w, 1, &id2_nb, &mut resid,
    )
    .unwrap();
    assert_bits_eq(&o, "M28Y12_RED_NOBLK.cys_fwd_x", &rhs);
}

#[test]
fn m28y12_gc_both_arrays_and_drop_threshold_match_mesasdk() {
    let o = Oracle::load();
    let (irn0, icn0, a0) = irr_10x10_triplets();
    let mut state = NagState::default();

    // Tight LICN=65, LIRN=36 triggers both IRNCP=1 and ICNCP=3 with ifail=0.
    let mut a = vec![0.0_f64; 65];
    let mut icn = vec![0_i32; 65];
    let mut irn = vec![0_i32; 36];
    a[..34].copy_from_slice(&a0);
    icn[..34].copy_from_slice(&icn0);
    irn[..34].copy_from_slice(&irn0);
    let mut ikeep = vec![0_i32; 50];
    let mut iw = vec![0_i32; 80];
    let mut w = vec![0.0_f64; 10];
    let mut idisp = [0_i32; 11];
    let mut ifail = 1_i32;
    m28y12(
        &mut state, 10, 34, &mut a, 65, &mut irn, 36, &mut icn, 0.1,
        &mut ikeep, &mut iw, &mut w, true, true, [false; 4], &mut idisp,
        &mut ifail, 0.0,
    )
    .unwrap();
    assert_eq!(ifail, o.int("M28Y12_IRR_GC_OK.ifail"));
    assert_eq!(idisp, o.ivec("M28Y12_IRR_GC_OK.idisp").as_slice());
    assert_bits_eq(&o, "M28Y12_IRR_GC_OK.w", &w);
    assert_bits_eq(&o, "M28Y12_IRR_GC_OK.a_head", &a[..48]);
    assert_eq!(&icn[..48], o.ivec("M28Y12_IRR_GC_OK.icn_head").as_slice());

    let mut rhs: [f64; 10] = std::array::from_fn(|i| {
        f64::from(u32::try_from(i + 1).unwrap()) * 0.5 - 2.0
    });
    let mut resid = 1.0_f64;
    m28cys(
        10,
        &a,
        65,
        &icn,
        &mut ikeep,
        &mut rhs,
        &mut w,
        1,
        &[idisp[0], idisp[1]],
        &mut resid,
    )
    .unwrap();
    assert_bits_eq(&o, "M28Y12_IRR_GC_OK.cys_fwd_x", &rhs);
    assert_bits_eq(&o, "M28Y12_IRR_GC_OK.cys_fwd_r", &[resid]);

    // Over-tight LICN=55 triggers ifail=5 with ICNCP=8.
    let mut a55 = vec![0.0_f64; 55];
    let mut icn55 = vec![0_i32; 55];
    let mut irn50 = vec![0_i32; 50];
    a55[..34].copy_from_slice(&a0);
    icn55[..34].copy_from_slice(&icn0);
    irn50[..34].copy_from_slice(&irn0);
    idisp = [0_i32; 11];
    ifail = 1;
    m28y12(
        &mut state, 10, 34, &mut a55, 55, &mut irn50, 50, &mut icn55, 0.1,
        &mut ikeep, &mut iw, &mut w, true, true, [false; 4], &mut idisp,
        &mut ifail, 0.0,
    )
    .unwrap();
    assert_eq!(ifail, o.int("M28Y12_IRR_GC_FAIL5.ifail"));
    assert_eq!(idisp, o.ivec("M28Y12_IRR_GC_FAIL5.idisp").as_slice());
    assert_bits_eq(&o, "M28Y12_IRR_GC_FAIL5.a_head", &a55[..15]);

    // Zlatev drop threshold THR = 0.05 drops one fill-in entry (idisp[1]=47).
    let mut a_th = vec![0.0_f64; 120];
    let mut icn_th = vec![0_i32; 120];
    let mut irn_th = vec![0_i32; 120];
    a_th[..34].copy_from_slice(&a0);
    icn_th[..34].copy_from_slice(&icn0);
    irn_th[..34].copy_from_slice(&irn0);
    idisp = [0_i32; 11];
    ifail = 1;
    m28y12(
        &mut state,
        10,
        34,
        &mut a_th,
        120,
        &mut irn_th,
        120,
        &mut icn_th,
        0.1,
        &mut ikeep,
        &mut iw,
        &mut w,
        true,
        true,
        [false; 4],
        &mut idisp,
        &mut ifail,
        0.05,
    )
    .unwrap();
    assert_eq!(ifail, o.int("M28Y12_IRR_THR.ifail"));
    assert_eq!(idisp, o.ivec("M28Y12_IRR_THR.idisp").as_slice());
    assert_bits_eq(&o, "M28Y12_IRR_THR.w", &w);

    let mut rhs_th: [f64; 10] = std::array::from_fn(|i| {
        f64::from(u32::try_from(i + 1).unwrap()) * 0.25 - 1.0
    });
    m28cys(
        10,
        &a_th,
        120,
        &icn_th,
        &mut ikeep,
        &mut rhs_th,
        &mut w,
        1,
        &[idisp[0], idisp[1]],
        &mut resid,
    )
    .unwrap();
    assert_bits_eq(&o, "M28Y12_IRR_THR.fwd_x", &rhs_th);
}

#[test]
fn m28y12_duplicates_errors_and_singular_paths_match_mesasdk() {
    let o = Oracle::load();
    let mut state = NagState::default();
    let mut a = vec![0.0_f64; 20];
    let mut icn = vec![0_i32; 20];
    let mut irn = vec![0_i32; 20];
    let mut ikeep = vec![0_i32; 15];
    let mut iw = vec![0_i32; 24];
    let mut w = vec![0.0_f64; 3];
    let mut idisp = [0_i32; 11];

    // Duplicate summed when abort[3] = false.
    irn[..6].copy_from_slice(&[1, 1, 2, 2, 3, 3]);
    icn[..6].copy_from_slice(&[1, 1, 2, 3, 2, 3]);
    a[..6].copy_from_slice(&[2.0, 3.0, 4.0, 1.0, -0.5, 5.0]);
    let mut ifail = 1_i32;
    m28y12(
        &mut state, 3, 6, &mut a, 20, &mut irn, 20, &mut icn, 0.1, &mut ikeep,
        &mut iw, &mut w, true, true, [false; 4], &mut idisp, &mut ifail, 0.0,
    )
    .unwrap();
    assert_eq!(ifail, o.int("M28Y12_DUP_OK.ifail"));
    assert_eq!(idisp, o.ivec("M28Y12_DUP_OK.idisp").as_slice());
    assert_bits_eq(&o, "M28Y12_DUP_OK.w", &w);
    assert_bits_eq(&o, "M28Y12_DUP_OK.a_head", &a[..5]);

    // Duplicate abort -> 13.
    irn[..6].copy_from_slice(&[1, 1, 2, 2, 3, 3]);
    icn[..6].copy_from_slice(&[1, 1, 2, 3, 2, 3]);
    a[..6].copy_from_slice(&[2.0, 3.0, 4.0, 1.0, -0.5, 5.0]);
    ifail = 11;
    m28y12(
        &mut state,
        3,
        6,
        &mut a,
        20,
        &mut irn,
        20,
        &mut icn,
        0.1,
        &mut ikeep,
        &mut iw,
        &mut w,
        true,
        true,
        [false, false, false, true],
        &mut idisp,
        &mut ifail,
        0.0,
    )
    .unwrap();
    assert_eq!(ifail, o.int("M28Y12_DUP_ABORT.ifail"));

    // Argument validation codes 8..12.
    for (n, nz, licn, lirn, r, c, key) in [
        (0, 6, 20, 20, 1, 1, "M28Y12_ERR.n"),
        (3, 0, 20, 20, 1, 1, "M28Y12_ERR.nz"),
        (3, 6, 2, 20, 1, 1, "M28Y12_ERR.licn"),
        (3, 6, 20, 2, 1, 1, "M28Y12_ERR.lirn"),
        (3, 2, 20, 20, 9, 1, "M28Y12_ERR.oob"),
    ] {
        irn[..2].copy_from_slice(&[1, r]);
        icn[..2].copy_from_slice(&[1, c]);
        ifail = 1;
        m28y12(
            &mut state, n, nz, &mut a, licn, &mut irn, lirn, &mut icn, 0.1,
            &mut ikeep, &mut iw, &mut w, true, false, [false; 4], &mut idisp,
            &mut ifail, 0.0,
        )
        .unwrap();
        assert_eq!(ifail, o.int(key));
    }

    // Structurally singular (ifail = -1, abort = true -> 1).
    a.fill(0.0);
    icn.fill(0);
    irn.fill(0);
    irn[..3].copy_from_slice(&[1, 1, 2]);
    icn[..3].copy_from_slice(&[1, 2, 2]);
    a[..3].copy_from_slice(&[2.0, 1.0, 3.0]);
    idisp = [0_i32; 11];
    ifail = 1;
    m28y12(
        &mut state, 3, 3, &mut a, 20, &mut irn, 20, &mut icn, 0.1, &mut ikeep,
        &mut iw, &mut w, true, true, [false; 4], &mut idisp, &mut ifail, 0.0,
    )
    .unwrap();
    assert_eq!(ifail, o.int("M28Y12_STRUCT_SING.ifail"));
    assert_eq!(idisp, o.ivec("M28Y12_STRUCT_SING.idisp").as_slice());
    let mut resid = 0.0_f64;
    let mut rhs = [1.0, 2.0, 5.0];
    m28cys(
        3,
        &a,
        20,
        &icn,
        &mut ikeep,
        &mut rhs,
        &mut w,
        1,
        &[idisp[0], idisp[1]],
        &mut resid,
    )
    .unwrap();
    assert_bits_eq(&o, "M28Y12_STRUCT_SING.fwd_x", &rhs);
    assert_bits_eq(&o, "M28Y12_STRUCT_SING.fwd_r", &[resid]);

    rhs = [1.0, 2.0, 5.0];
    m28cys(
        3,
        &a,
        20,
        &icn,
        &mut ikeep,
        &mut rhs,
        &mut w,
        2,
        &[idisp[0], idisp[1]],
        &mut resid,
    )
    .unwrap();
    assert_bits_eq(&o, "M28Y12_STRUCT_SING.tr_x", &rhs);
    assert_bits_eq(&o, "M28Y12_STRUCT_SING.tr_r", &[resid]);

    // Abort on structural singularity -> 1 (and hard failure when isave = 0).
    a[..3].copy_from_slice(&[2.0, 1.0, 3.0]);
    irn[..3].copy_from_slice(&[1, 1, 2]);
    icn[..3].copy_from_slice(&[1, 2, 2]);
    ifail = 1;
    m28y12(
        &mut state,
        3,
        3,
        &mut a,
        20,
        &mut irn,
        20,
        &mut icn,
        0.1,
        &mut ikeep,
        &mut iw,
        &mut w,
        true,
        false,
        [true, false, false, false],
        &mut idisp,
        &mut ifail,
        0.0,
    )
    .unwrap();
    assert_eq!(ifail, o.int("M28Y12_STRUCT_ABORT.ifail"));

    ifail = 0;
    let err = m28y12(
        &mut state, 0, 3, &mut a, 20, &mut irn, 20, &mut icn, 0.1, &mut ikeep,
        &mut iw, &mut w, true, false, [false; 4], &mut idisp, &mut ifail, 0.0,
    )
    .unwrap_err();
    assert_eq!(
        err,
        StellaError::NagFailure {
            routine: "M28Y12",
            code: 8,
        }
    );

    // Abort on numerical singularity -> ifail = 2 (exits before m28aux.f:580).
    a.fill(0.0);
    icn.fill(0);
    irn.fill(0);
    irn[..4].copy_from_slice(&[1, 1, 2, 2]);
    icn[..4].copy_from_slice(&[1, 2, 1, 2]);
    a[..4].copy_from_slice(&[2.0, 4.0, 1.0, 2.0]);
    let mut ik2 = [0_i32; 10];
    let mut iw2 = [0_i32; 16];
    let mut w2 = [0.0_f64; 2];
    ifail = 1;
    m28y12(
        &mut state,
        2,
        4,
        &mut a,
        20,
        &mut irn,
        20,
        &mut icn,
        0.1,
        &mut ik2,
        &mut iw2,
        &mut w2,
        true,
        false,
        [false, true, false, false],
        &mut idisp,
        &mut ifail,
        0.0,
    )
    .unwrap();
    assert_eq!(ifail, o.int("M28Y12_NUM_SING_ABORT.ifail"));
}

#[test]
fn upstream_out_of_bounds_2159_all_four_sites() {
    // 1. M30Y12 (via M28Y12): 2x2 zero pivot with abort[1] = false leaves
    //    lastc[0] = -2 and triggers NEXTC(-2) (#2159, m28aux.f:258,580-582).
    let mut state = NagState::default();
    let mut a = vec![0.0_f64; 20];
    let mut icn = vec![0_i32; 20];
    let mut irn = vec![0_i32; 20];
    irn[..4].copy_from_slice(&[1, 1, 2, 2]);
    icn[..4].copy_from_slice(&[1, 2, 1, 2]);
    a[..4].copy_from_slice(&[2.0, 4.0, 1.0, 2.0]);
    let mut ik2 = [0_i32; 10];
    let mut iw2 = [0_i32; 16];
    let mut w2 = [0.0_f64; 2];
    let mut idisp = [0_i32; 11];
    let mut ifail = 1_i32;
    let err_m30 = m28y12(
        &mut state, 2, 4, &mut a, 20, &mut irn, 20, &mut icn, 0.1, &mut ik2,
        &mut iw2, &mut w2, true, true, [false; 4], &mut idisp, &mut ifail, 0.0,
    )
    .unwrap_err();
    assert!(matches!(
        err_m30,
        StellaError::UpstreamOutOfBounds {
            routine: "M30Y12",
            index: -2,
            issue: "#2159",
            ..
        }
    ));
    assert_eq!(&icn[..4], &[1, -2, 1, -2]);

    // 2. F01BRQ: negative icn from m28aux.f:567 hits W(-2) (f01brqt.f:45-46).
    let fac_a = [4.0, 2.0, -0.5, 0.0];
    let fac_icn = [1, -2, 1, -2];
    let mut w_q = [0.0_f64; 2];
    let err_q =
        f01brq(2, &fac_icn, &fac_a, 4, &[2, 2], &[0, 1], &mut w_q).unwrap_err();
    assert!(matches!(
        err_q,
        StellaError::UpstreamOutOfBounds {
            routine: "F01BRQ",
            index: -2,
            issue: "#2159",
            ..
        }
    ));

    // 3. M30CYS (via M28CYS): forward U back-sub reads W(-2) (m28aux.f:1001).
    let mut ikeep_bad = [2, 2, 1, 2, 2, 1, 0, 1, -1, 2];
    let mut rhs = [1.0, 3.0];
    let mut resid = 0.0_f64;
    let err_cys = m28cys(
        2,
        &fac_a,
        4,
        &fac_icn,
        &mut ikeep_bad,
        &mut rhs,
        &mut w_q,
        1,
        &[1, 4],
        &mut resid,
    )
    .unwrap_err();
    assert!(matches!(
        err_cys,
        StellaError::UpstreamOutOfBounds {
            routine: "M30CYS",
            index: -2,
            issue: "#2159",
            ..
        }
    ));

    // 4. M30CYN (via M28CYN): use a nonzero row-2 pivot so execution reaches
    //    row 1's forward U back-sub read of W(-2) (m28aux.f:1173) before the
    //    m28aux.f:1183 overflow guard triggers on a zero pivot.
    let fac_a_cyn = [4.0, 2.0, -0.5, 1.0];
    let mut ikeep_bad2 = [2, 2, 1, 2, 2, 1, 0, 1, -1, 2];
    let mut rhs2 = [1.0, 3.0];
    let err_cyn = m28cyn(
        2,
        &fac_a_cyn,
        4,
        &fac_icn,
        &mut ikeep_bad2,
        &mut rhs2,
        &mut w_q,
        1,
        &[1, 4],
        &mut resid,
        &mut ifail,
    )
    .unwrap_err();
    assert!(matches!(
        err_cyn,
        StellaError::UpstreamOutOfBounds {
            routine: "M30CYN",
            index: -2,
            issue: "#2159",
            ..
        }
    ));
}

#[test]
fn m28bys_m28dys_and_m30bys_stale_w_match_mesasdk() {
    let o = Oracle::load();
    let n = 6;
    let nz = 15;
    let licn = 48;
    let lirn = 48;
    let mut iv = [6, 4, 2, 5, 1, 3, 6, 5, 4, 3, 2, 1, 5, 4, 6];
    let mut jv = [5, 3, 1, 5, 2, 4, 6, 6, 4, 3, 2, 1, 2, 1, 3];
    let a_new = [
        0.75, -0.25, 1.5, 6.0, -0.5, 0.25, 7.0, 1.25, 5.5, 4.5, 5.0, 3.5, 0.1,
        -0.4, 0.9,
    ];
    let mut state = NagState::default();
    let mut a = vec![0.0_f64; licn];
    let mut icn = vec![0_i32; licn];
    let mut irn = vec![0_i32; lirn];
    let mut ikeep = vec![0_i32; 5 * n];
    let mut iw = vec![0_i32; 8 * n];
    let mut w = vec![0.0_f64; n];
    let mut idisp = [0_i32; 11];
    let mut ifail = 1_i32;
    a[..nz].copy_from_slice(&a_new);
    icn[..nz].copy_from_slice(&jv);
    irn[..nz].copy_from_slice(&iv);
    m28y12(
        &mut state, 6, 15, &mut a, 48, &mut irn, 48, &mut icn, 0.1, &mut ikeep,
        &mut iw, &mut w, true, true, [false; 4], &mut idisp, &mut ifail, 0.0,
    )
    .unwrap();
    let id2 = [idisp[0], idisp[1]];

    // Normal refactorization.
    for (dst, &src) in a[..nz].iter_mut().zip(a_new.iter()) {
        *dst = src * 1.25 + 0.125;
    }
    let mut rmin = 0.0_f64;
    ifail = 1;
    m28bys(
        &mut state,
        6,
        15,
        &mut a,
        48,
        &iv,
        &jv,
        &mut icn,
        &ikeep,
        &mut iw[..5 * n],
        &mut w,
        true,
        1.0e-2,
        &mut rmin,
        false,
        &id2,
        &mut ifail,
    )
    .unwrap();
    assert_eq!(ifail, o.int("M28BYS_OK.ifail"));
    assert_bits_eq(&o, "M28BYS_OK.rmin", &[rmin]);
    assert_bits_eq(&o, "M28BYS_OK.w", &w);
    assert_bits_eq(&o, "M28BYS_OK.a_head", &a[..15]);

    let mut rhs = [1.0, -1.0, 2.0, -2.0, 3.0, -3.0];
    let mut resid = 0.0_f64;
    m28cys(
        6, &a, 48, &icn, &mut ikeep, &mut rhs, &mut w, 1, &id2, &mut resid,
    )
    .unwrap();
    assert_bits_eq(&o, "M28BYS_OK.cys_fwd_x", &rhs);

    // Subthreshold pivot: noisy skips P01ABF (returns 7), silent calls it.
    a[..nz].copy_from_slice(&a_new);
    a[10] = 1.0e-3;
    ifail = 11;
    m28bys(
        &mut state,
        6,
        15,
        &mut a,
        48,
        &iv,
        &jv,
        &mut icn,
        &ikeep,
        &mut iw[..5 * n],
        &mut w,
        true,
        0.5,
        &mut rmin,
        false,
        &id2,
        &mut ifail,
    )
    .unwrap();
    assert_eq!(ifail, o.int("M28BYS_SUB.noisy_ifail"));
    assert_bits_eq(&o, "M28BYS_SUB.rmin", &[rmin]);

    a[..nz].copy_from_slice(&a_new);
    a[10] = 1.0e-3;
    ifail = 1;
    m28bys(
        &mut state,
        6,
        15,
        &mut a,
        48,
        &iv,
        &jv,
        &mut icn,
        &ikeep,
        &mut iw[..5 * n],
        &mut w,
        true,
        0.5,
        &mut rmin,
        false,
        &id2,
        &mut ifail,
    )
    .unwrap();
    assert_eq!(ifail, o.int("M28BYS_SUB.silent_ifail"));

    // Zero pivot with noisy ifail stores iw[0] = ir (m28aux.f:711).
    a[..nz].copy_from_slice(&a_new);
    a[11] = 0.0;
    a[2] = 0.0;
    a[4] = 0.0;
    iw[0] = -999;
    ifail = 11;
    m28bys(
        &mut state,
        6,
        15,
        &mut a,
        48,
        &iv,
        &jv,
        &mut icn,
        &ikeep,
        &mut iw[..5 * n],
        &mut w,
        true,
        0.0,
        &mut rmin,
        false,
        &id2,
        &mut ifail,
    )
    .unwrap();
    assert_eq!(ifail, o.int("M28BYS_ZERO.ifail"));
    assert_eq!(iw[0], o.int("M28BYS_ZERO.iw11"));

    // Off-pattern (5), out-of-bounds (4), duplicate (8).
    a[..nz].copy_from_slice(&a_new);
    iv[0] = 1;
    jv[0] = 6;
    ifail = 1;
    m28bys(
        &mut state,
        6,
        15,
        &mut a,
        48,
        &iv,
        &jv,
        &mut icn,
        &ikeep,
        &mut iw[..5 * n],
        &mut w,
        false,
        0.0,
        &mut rmin,
        false,
        &id2,
        &mut ifail,
    )
    .unwrap();
    assert_eq!(ifail, o.int("M28BYS_ERR.offpat"));

    iv[0] = 99;
    ifail = 1;
    m28bys(
        &mut state,
        6,
        15,
        &mut a,
        48,
        &iv,
        &jv,
        &mut icn,
        &ikeep,
        &mut iw[..5 * n],
        &mut w,
        false,
        0.0,
        &mut rmin,
        false,
        &id2,
        &mut ifail,
    )
    .unwrap();
    assert_eq!(ifail, o.int("M28BYS_ERR.oob"));

    iv[0] = 6;
    jv[0] = 5;
    iv[1] = 6;
    jv[1] = 5;
    ifail = 1;
    m28bys(
        &mut state,
        6,
        15,
        &mut a,
        48,
        &iv,
        &jv,
        &mut icn,
        &ikeep,
        &mut iw[..5 * n],
        &mut w,
        false,
        0.0,
        &mut rmin,
        true,
        &id2,
        &mut ifail,
    )
    .unwrap();
    assert_eq!(ifail, o.int("M28BYS_ERR.dup"));

    // Invalid M28BYS args: 1, 2, 3.
    for (nn, nzz, lcc, key) in [
        (0, 15, 48, "M28BYS_ERR.n"),
        (6, 0, 48, "M28BYS_ERR.nz"),
        (6, 15, 2, "M28BYS_ERR.licn"),
    ] {
        ifail = 1;
        m28bys(
            &mut state,
            nn,
            nzz,
            &mut a,
            lcc,
            &iv,
            &jv,
            &mut icn,
            &ikeep,
            &mut iw[..5 * n],
            &mut w,
            false,
            0.0,
            &mut rmin,
            false,
            &id2,
            &mut ifail,
        )
        .unwrap();
        assert_eq!(ifail, o.int(key));
    }

    // Direct M30BYS test preserving inverted clear-list quirk (m28aux.f:767).
    let mut ab = [2.0, 1.0, 3.0, 4.0, 5.0, 7.0, 2.0, 6.0, 7.0, 0.0];
    let icnb = [1, 3, 4, 1, 2, 4, 1, 3, 4, 0];
    let mut wb = [0.0_f64; 4];
    let mut iwb = [0_i32; 8];
    let mut ifb = 0_i32;
    m30bys(
        4,
        &icnb,
        &mut ab,
        10,
        &[3, 3, 2, 1],
        &[0, 1, 1, 0],
        &[1, 9],
        &[1, 2, 3, 4],
        &[1, 2, 3, 4],
        &mut wb,
        &mut iwb,
        0.0,
        &mut rmin,
        &mut ifb,
    );
    assert_eq!(ifb, o.int("M30BYS_DIRECT.ifail"));
    assert_bits_eq(&o, "M30BYS_DIRECT.a", &ab[..9]);
    assert_bits_eq(&o, "M30BYS_DIRECT.w", &wb);
}

#[test]
fn m28cyn_overflow_guards_and_unrestored_ip_match_mesasdk() {
    let o = Oracle::load();
    let mut resid = 0.0_f64;
    let mut w = [0.0_f64; 2];
    let mut ifail = 0_i32;

    // Off-diagonal overflow (m28aux.f:1130): leaves ip[n-1] negated.
    let mut ikeep_off = [1, 1, 1, 2, 1, 2, 0, 0, 0, 1];
    let mut rhs = [1.0e295, 1.0];
    m28cyn(
        2,
        &[1.0e10, 1.0, 1.0, 0.0],
        4,
        &[1, 1, 2, 0],
        &mut ikeep_off,
        &mut rhs,
        &mut w,
        1,
        &[2, 3],
        &mut resid,
        &mut ifail,
    )
    .unwrap();
    assert_eq!(ifail, o.int("M28CYN_OVF_OFF.ifail"));
    assert_eq!(ikeep_off[3], o.int("M28CYN_OVF_OFF.ip2"));

    // L-factor overflow (m28aux.f:1146): leaves ip[n-1] negated.
    let mut ikeep_l = [1, 2, 1, 2, 1, 2, 0, 1, -1, 0];
    rhs = [1.0e295, 1.0];
    m28cyn(
        2,
        &[1.0, 1.0e10, 1.0, 0.0],
        4,
        &[1, 1, 2, 0],
        &mut ikeep_l,
        &mut rhs,
        &mut w,
        1,
        &[1, 3],
        &mut resid,
        &mut ifail,
    )
    .unwrap();
    assert_eq!(ifail, o.int("M28CYN_OVF_L.ifail"));
    assert_eq!(ikeep_l[3], o.int("M28CYN_OVF_L.ip2"));

    // U-pivot overflow (m28aux.f:1183): leaves ip[n-1] negated.
    let mut ikeep_u = [1, 1, 1, 2, 1, 2, 0, 0, -1, 0];
    rhs = [1.0e40, 1.0];
    m28cyn(
        2,
        &[1.0e-100, 1.0, 0.0, 0.0],
        4,
        &[1, 2, 0, 0],
        &mut ikeep_u,
        &mut rhs,
        &mut w,
        1,
        &[1, 2],
        &mut resid,
        &mut ifail,
    )
    .unwrap();
    assert_eq!(ifail, o.int("M28CYN_OVF_U.ifail"));
    assert_eq!(ikeep_u[3], o.int("M28CYN_OVF_U.ip2"));

    // Transpose mtype = 2 omits overflow guards upstream.
    ikeep_u[3] = 2;
    rhs = [1.0e40, 1.0];
    ifail = 9;
    m28cyn(
        2,
        &[1.0e-100, 1.0, 0.0, 0.0],
        4,
        &[1, 2, 0, 0],
        &mut ikeep_u,
        &mut rhs,
        &mut w,
        2,
        &[1, 2],
        &mut resid,
        &mut ifail,
    )
    .unwrap();
    assert_eq!(ifail, o.int("M28CYN_TR_NO_OVF.ifail"));
    assert_bits_eq(&o, "M28CYN_TR_NO_OVF.x", &rhs);
}

#[test]
fn nag_io_words_burnc_and_vtime_match_mesasdk() {
    let o = Oracle::load();
    let mut state = NagState::default();
    let mut nerr = 0_i32;
    let mut nadv = 0_i32;
    x04aaf(&mut state, 0, &mut nerr);
    x04abf(&mut state, 0, &mut nadv);
    assert_eq!([nerr, nadv], o.ivec("X04.defaults").as_slice());

    nerr = 9;
    x04aaf(&mut state, 1, &mut nerr);
    nerr = 0;
    x04aaf(&mut state, 0, &mut nerr);
    nadv = 12;
    x04abf(&mut state, 1, &mut nadv);
    nadv = 0;
    x04abf(&mut state, 0, &mut nadv);
    assert_eq!([nerr, nadv], o.ivec("X04.set").as_slice());

    assert_eq!(x04baf(6, "hello   "), 5);
    assert_eq!(x04baf(6, "     "), 1);
    assert_eq!(x04baf(-1, "hello"), 0);

    assert_eq!(
        p01abf(&mut state, 1, 5, "M28Y12", 0, &[]),
        Ok(o.int("P01ABF.soft"))
    );
    assert_eq!(
        p01abf(&mut state, 1, 0, "M28Y12", 0, &[]),
        Ok(o.int("P01ABF.zero"))
    );
    assert_eq!(
        p01abf(&mut state, 0, 5, "M28Y12", 0, &[]),
        Err(StellaError::NagFailure {
            routine: "M28Y12",
            code: 5,
        })
    );
    assert_eq!(state.hard_failures, 1);
    assert_eq!(
        p01abz(&mut state, "M28BYS", 6),
        Err(StellaError::NagFailure {
            routine: "M28BYS",
            code: 6,
        })
    );
    assert_eq!(state.hard_failures, 2);

    let ws = words("   alpha  beta\tgamma   delta   ");
    assert_eq!(ws.len(), usize::try_from(o.int("WORDS.count")).unwrap());
    for (idx_w, key) in ["WORDS.w1", "WORDS.w2", "WORDS.w3"].iter().enumerate()
    {
        let (len_s, word) = o.raw(key).split_once(':').unwrap();
        assert_eq!(ws[idx_w].len(), len_s.parse::<usize>().unwrap());
        assert_eq!(ws[idx_w], word);
    }

    let long_input = format!("{} end", "a".repeat(135));
    let wl = words(&long_input);
    let long_exp = o.ivec("WORDS.long");
    assert_eq!(wl.len(), usize::try_from(long_exp[0]).unwrap());
    assert_eq!(
        [
            i32::try_from(wl[0].len()).unwrap(),
            i32::try_from(wl[1].len()).unwrap(),
            i32::try_from(wl[2].len()).unwrap(),
        ],
        long_exp[1..4]
    );
    assert_eq!(wl[1], "aaa");
    assert_eq!(wl[2], "end");

    burnc();
    bas_tat("ignored");
    dat_tim("d", "t");
    assert_eq!(ltime(42), o.int("LTIME.val"));
    assert_eq!(RUN_TIME_SECONDS, 86_400.0_f32);
    assert_eq!(
        tremain_with_elapsed(0.0_f32, 12.5_f32).to_bits(),
        o.f32_bits("TREMAIN.f32")
    );
    let t0 = vtime();
    let t1 = second(0.0_f32);
    assert!(t0 >= 0.0_f32 && t1 >= t0);
    let rem = tremain(0.0_f32);
    assert!(rem <= RUN_TIME_SECONDS);
    let (d, t) = format_unix_datetime(0);
    assert_eq!((d.as_str(), t.as_str()), ("1970/ 1/ 1", " 0: 0: 0"));
}
