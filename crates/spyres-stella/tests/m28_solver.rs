// SPDX-License-Identifier: GPL-3.0-or-later
//! Exact IEEE-754 bit-level checks for STELLA S1c-1 (`#172`): sparse LU
//! solver (`m28y12`, `m30y12`, `m28bys`, `m30bys`, `m28dys`, `m28cys`,
//! `m30cys`, `m28cyn`, `m30cyn`), Harwell/NAG helpers (`f01brq`..`f01brz`,
//! `p01abf`, `p01abz`, `x04aaf`, `x04abf`, `x04baf`), and utilities (`words`,
//! `burnc`, `vtime`).
//!
//! Reference hex vectors were captured from standalone MESASDK `gfortran`
//! (GCC 15.2.0) drivers compiled with `-O2 -ffixed-line-length-132 -w
//! -fno-automatic` against MESA 26.4.1 `stella/strad/*.f` and `stella/src/*.f`.

#![allow(clippy::similar_names, clippy::too_many_lines)]

use spyres_stella::{
    bas_tat, burnc, dat_tim, f01brq, f01brr, f01brs, f01brv, f01brx, f01bry,
    f01brz, format_unix_datetime, ltime, m28bys, m28cyn, m28cys, m28y12,
    m30bys, p01abf, p01abz, second, tremain, tremain_with_elapsed, vtime,
    words, x04aaf, x04abf, x04baf, NagState, StellaError, RUN_TIME_SECONDS,
};

fn assert_bits_eq(label: &str, got: &[f64], expected: &[u64]) {
    assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
    for (i, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
        assert_eq!(
            g.to_bits(),
            e,
            "{label}[{i}]: got 0x{:016X} ({g:e}), expected 0x{e:016X} ({:e})",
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
    // F01BRZ: sort by row index.
    let mut irn = [3, 1, 5, 2, 1, 4, 3, 5, 2, 4];
    let mut icn = [2, 4, 5, 2, 1, 3, 3, 4, 1, 4];
    let mut a = [2.5, -1.25, 7.0, 3.0, 4.5, -0.5, 6.25, 1.5, 0.75, 8.0];
    let mut jptr = [0_i32; 5];
    f01brz(5, 10, &mut a, &mut icn, &mut jptr, &mut irn);
    assert_bits_eq(
        "f01brz.a",
        &a,
        &[
            0x4012_0000_0000_0000,
            0xBFF4_0000_0000_0000,
            0x3FE8_0000_0000_0000,
            0x4008_0000_0000_0000,
            0x4004_0000_0000_0000,
            0x4019_0000_0000_0000,
            0xBFE0_0000_0000_0000,
            0x4020_0000_0000_0000,
            0x401C_0000_0000_0000,
            0x3FF8_0000_0000_0000,
        ],
    );
    assert_eq!(icn, [1, 4, 1, 2, 2, 3, 3, 4, 5, 4]);
    assert_eq!(jptr, [1, 3, 5, 7, 9]);
    assert_eq!(irn, [0; 10]);

    // F01BRX / F01BRW: transversal on matrix with zero diagonal.
    let lenr = [2, 2, 2, 2, 2];
    let ip = [1, 3, 5, 7, 9];
    let icn_x = [2, 3, 1, 4, 2, 5, 3, 4, 1, 5];
    let mut iperm = [0_i32; 5];
    let mut iw5 = [0_i32; 25];
    let mut numnz = 0_i32;
    f01brx(5, &icn_x, 20, &ip, &lenr, &mut iperm, &mut numnz, &mut iw5);
    assert_eq!(numnz, 5);
    assert_eq!(iperm, [5, 1, 4, 2, 3]);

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
    assert_eq!(num, 4);
    assert_eq!(ior, [2, 1, 3, 4, 5]);
    assert_eq!(ib, [1, 3, 4, 5, 5]);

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
    assert_eq!(ifail, 0);
    assert_eq!(idisp_y, [3, 14, 0, 0, 0, 0, 0, 5, 4, 2]);
    assert_eq!(lenr_y, [2, 2, 1, 1, 1]);
    assert_eq!(lenoff_y, [0, 0, 0, 1, 1]);
    assert_eq!(ip_y, [2, -1, -3, -4, 5]);
    assert_eq!(iq_y, [2, 1, 3, 4, 5]);
    assert_bits_eq(
        "f01bry.a",
        &a_y,
        &[
            0xBFF0_0000_0000_0000,
            0x4000_0000_0000_0000,
            0x4000_0000_0000_0000,
            0x4014_0000_0000_0000,
            0x4008_0000_0000_0000,
            0xBFF0_0000_0000_0000,
            0x4018_0000_0000_0000,
            0x4000_0000_0000_0000,
            0x401C_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x4000_0000_0000_0000,
            0x4014_0000_0000_0000,
            0x4010_0000_0000_0000,
            0x3FF0_0000_0000_0000,
            0x4008_0000_0000_0000,
            0x4018_0000_0000_0000,
            0x401C_0000_0000_0000,
        ],
    );
    assert_eq!(
        icn_y,
        [1, 4, 0, 0, 0, 1, 0, 4, 0, 0, 0, 0, 0, 2, 1, 2, 1, 3, 4, 5]
    );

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
    assert_eq!(ifail, 7);
    assert_eq!(idisp_t, [10, 0, 0, 0, 0, 0, 0, 5, 4, 1]);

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
    assert_eq!(lenr_r, [2, 2, 1, 1]);
    assert_eq!(icn_r, [3, 4, 3, 1, 1, 2]);
    assert_bits_eq(
        "f01brr.a",
        &a_r,
        &[
            0x4010_0000_0000_0000,
            0x4014_0000_0000_0000,
            0x3FF0_0000_0000_0000,
            0x4000_0000_0000_0000,
            0x4018_0000_0000_0000,
            0x4008_0000_0000_0000,
        ],
    );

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
    assert_eq!((iactiv, iup), (6, 1));
    assert_eq!(iptr_s, [6, 9]);
    assert_eq!(icn_s, [0, 0, 1, 2, 0, 1, 2, 3, 4, 5]);
    assert_bits_eq(
        "f01brs_real.a",
        &a_s,
        &[
            0x3FF8_0000_0000_0000,
            0x4008_0000_0000_0000,
            0x4012_0000_0000_0000,
            0x4018_0000_0000_0000,
            0x401E_0000_0000_0000,
            0x4012_0000_0000_0000,
            0x4018_0000_0000_0000,
            0x4022_0000_0000_0000,
            0x4028_0000_0000_0000,
            0x402B_0000_0000_0000,
        ],
    );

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
    assert_eq!((iactiv, iup), (6, 5));
    assert_eq!(iptr_si, [6, 9]);
    assert_eq!(icn_si, [0, 1, 0, 2, 3, 1, 2, 3, 4, 5]);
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
    );
    assert_bits_eq(
        "f01brq.w",
        &w_q,
        &[
            0x3FF2_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x3FF8_0000_0000_0000,
        ],
    );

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
    assert_eq!(numnz, 1);
    assert_eq!(iperm_s, [1, 2, 3]);
}

#[test]
fn m28y12_and_solves_reducible_block_and_noblk_match_mesasdk() {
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
    assert_eq!(ifail, 0);
    assert_eq!(idisp, [4, 15, 0, 0, 6, 15, 17, 6, 3, 2, 94]);
    assert_eq!(
        ikeep,
        [
            2, 2, 2, 2, 2, 2, 2, -1, 4, -3, 6, 5, 2, 1, 4, 3, 6, 5, 0, 1, 0, 1,
            0, 1, 0, 0, 1, 0, 1, 1,
        ]
    );
    assert_bits_eq(
        "red_blk.w",
        &w,
        &[
            0x4019_4000_0000_0000,
            0x0000_0000_0000_0000,
            0x3FE0_0000_0000_0000,
            0x3FF4_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
        ],
    );
    assert_bits_eq(
        "red_blk.a_head",
        &a[..15],
        &[
            0xBFE3_3333_3333_3333,
            0x3FE9_9999_9999_999A,
            0x3FC9_9999_9999_999A,
            0x4010_0000_0000_0000,
            0x3FF4_0000_0000_0000,
            0x3FC8_0000_0000_0000,
            0x4005_E000_0000_0000,
            0x4012_0000_0000_0000,
            0xBFD3_3333_3333_3333,
            0xBFB6_C16C_16C1_6C17,
            0x400C_369D_0369_D037,
            0x4018_0000_0000_0000,
            0x3FE0_0000_0000_0000,
            0xBFD0_0000_0000_0000,
            0x4013_8000_0000_0000,
        ],
    );
    assert_eq!(&icn[..15], &[2, 4, 1, 1, 2, 1, 2, 3, 4, 3, 4, 5, 6, 5, 6]);

    let id2 = [idisp[0], idisp[1]];
    let mut resid = -1.0_f64;
    let mut rhs = rhs_orig;
    m28cys(
        6, &a, 48, &icn, &mut ikeep, &mut rhs, &mut w, 1, &id2, &mut resid,
    );
    assert_bits_eq(
        "cys_fwd_x",
        &rhs,
        &[
            0x3FCD_41D4_1D41_D41D,
            0xBFE2_4924_9249_2492,
            0x3FEF_3E80_3F1F_8781,
            0x3FCA_7477_5EB0_794E,
            0xBFD5_5F35_6E29_4C77,
            0x3FD6_C855_7414_A23C,
        ],
    );
    assert_eq!(resid.to_bits(), 0);

    rhs = rhs_orig;
    m28cys(
        6, &a, 48, &icn, &mut ikeep, &mut rhs, &mut w, 2, &id2, &mut resid,
    );
    assert_bits_eq(
        "cys_tr_x",
        &rhs,
        &[
            0x3FE3_0694_95CE_EDA1,
            0xBFD7_E4F8_BED9_D75A,
            0x3FEC_2ECE_0E45_10D5,
            0x3FA0_CE7F_EBB4_8758,
            0xBFD3_6B36_B36B_36B4,
            0x3FE1_1811_8118_1181,
        ],
    );
    assert_eq!(resid.to_bits(), 0);

    rhs = rhs_orig;
    ifail = 9;
    m28cyn(
        6, &a, 48, &icn, &mut ikeep, &mut rhs, &mut w, 1, &id2, &mut resid,
        &mut ifail,
    );
    assert_eq!(ifail, 0);
    assert_bits_eq(
        "cyn_fwd_x",
        &rhs,
        &[
            0x3FCD_41D4_1D41_D41D,
            0xBFE2_4924_9249_2492,
            0x3FEF_3E80_3F1F_8781,
            0x3FCA_7477_5EB0_794E,
            0xBFD5_5F35_6E29_4C77,
            0x3FD6_C855_7414_A23C,
        ],
    );
    assert_eq!(resid.to_bits(), 0);

    rhs = rhs_orig;
    ifail = 9;
    m28cyn(
        6, &a, 48, &icn, &mut ikeep, &mut rhs, &mut w, 2, &id2, &mut resid,
        &mut ifail,
    );
    assert_eq!(ifail, 0);
    assert_bits_eq(
        "cyn_tr_x",
        &rhs,
        &[
            0x3FE3_0694_95CE_EDA1,
            0xBFD7_E4F8_BED9_D75A,
            0x3FEC_2ECE_0E45_10D5,
            0x3FA0_CE7F_EBB4_8758,
            0xBFD3_6B36_B36B_36B4,
            0x3FE1_1811_8118_1181,
        ],
    );
    assert_eq!(resid.to_bits(), 0);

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
    assert_eq!(ifail, 0);
    assert_eq!(idisp, [1, 16, 0, 0, 6, 16, 20, 91, 92, 93, 94]);
    assert_bits_eq(
        "red_noblk.w",
        &w,
        &[
            0x4019_510A_D33C_8FF2,
            0x3FF4_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x3FF8_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x3FE9_9999_9999_999A,
        ],
    );
    rhs = rhs_orig;
    let id2_nb = [idisp[0], idisp[1]];
    m28cys(
        6, &a, 48, &icn, &mut ikeep, &mut rhs, &mut w, 1, &id2_nb, &mut resid,
    );
    assert_bits_eq(
        "red_noblk.cys_fwd_x",
        &rhs,
        &[
            0x3FCD_41D4_1D41_D41D,
            0xBFE2_4924_9249_2492,
            0x3FEF_3E80_3F1F_8781,
            0x3FCA_7477_5EB0_794E,
            0xBFD5_5F35_6E29_4C77,
            0x3FD6_C855_7414_A23D,
        ],
    );
}

#[test]
fn m28y12_gc_both_arrays_and_drop_threshold_match_mesasdk() {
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
    assert_eq!(ifail, 0);
    assert_eq!(idisp, [1, 48, 1, 3, 10, 36, 57, 10, 1, 10, 0]);
    assert_bits_eq(
        "irr_gc_ok.w",
        &w,
        &[
            0x4057_68FE_A46D_896A,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x4018_8000_0000_0000,
            0x3FE0_0000_0000_0000,
            0x4017_7777_7777_7777,
            0x4019_0000_0000_0000,
            0x3FEB_3333_3333_3333,
            0x4004_4A52_BC46_C029,
        ],
    );
    assert_bits_eq(
        "irr_gc_ok.a_head",
        &a[..48],
        &[
            0x4016_8000_0000_0000,
            0x3FEB_3333_3333_3333,
            0xBFE8_0000_0000_0000,
            0x4014_8000_0000_0000,
            0xBFE1_9999_9999_999A,
            0x3FEC_CCCC_CCCC_CCCD,
            0xBFEE_6666_6666_6666,
            0x4018_8000_0000_0000,
            0x3FEE_6666_6666_6666,
            0xBFC3_E93E_93E9_3E94,
            0xBFE9_9999_9999_999A,
            0x4017_7777_7777_7777,
            0xBFC0_ECA8_641F_DB97,
            0x401A_50D7_9435_E50E,
            0x4044_A2B1_DA46_102C,
            0x3FE0_0000_0000_0000,
            0x4019_0000_0000_0000,
            0x4015_8000_0000_0000,
            0xBFE4_CCCC_CCCC_CCCD,
            0x3FE9_9999_9999_999A,
            0x3FF2_8000_0000_0000,
            0x3F96_5496_8077_1877,
            0xBF60_9E34_776A_7D5F,
            0x401B_2222_2222_2222,
            0xBFD9_B430_53F2_43FC,
            0xBFC3_666D_C4F4_C107,
            0x4018_8B90_ACA2_E859,
            0x3FC1_7BA1_17BA_117B,
            0x401D_6000_0000_0000,
            0xC01A_0233_F85A_9977,
            0xC044_5FE2_EF09_A65F,
            0x4004_4A52_BC46_C029,
            0x3F8D_A842_64CF_A4C0,
            0x3FBF_DB97_530E_CA86,
            0x3FE4_35E5_0D79_435E,
            0xBFB7_FED3_207F_F9BA,
            0xBFC2_87CB_50A5_8213,
            0x3F8C_2DCA_68EA_7D0B,
            0x3F63_D2B6_52C2_DF96,
            0x4016_CA93_4096_0BF8,
            0xBFBD_7E01_AF96_B619,
            0xBFC3_5B29_35B2_935B,
            0x3F93_D969_55BF_3231,
            0x3FBC_1D79_6206_4515,
            0x3F94_8B88_33F6_C870,
            0x3F78_8D92_152A_725C,
            0x3F8A_B871_3E5E_E89B,
            0x4015_B4E9_C344_D624,
        ],
    );
    assert_eq!(
        &icn[..48],
        &[
            1, 9, 7, 2, 10, 7, 3, 5, 8, 1, 4, 7, 9, 3, 5, 6, 8, 6, 9, 10, 4, 5,
            6, 7, 10, 9, 8, 2, 4, 7, 8, 10, 9, 1, 3, 5, 6, 7, 8, 9, 10, 2, 5,
            6, 7, 8, 9, 10,
        ]
    );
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
    );
    assert_bits_eq(
        "irr_gc_ok.cys_fwd_x",
        &rhs,
        &[
            0xBFD5_73E6_8C7D_005E,
            0xBFB6_2C98_FEC6_E55A,
            0xBFB5_17CF_8B60_76BC,
            0xBF93_2A38_4AE7_71AC,
            0x3FBD_EFC7_D7B1_FD87,
            0x3FC8_36CB_D5B6_68BF,
            0x3FCE_68FA_5A04_677E,
            0x3FD6_A37B_E738_9D30,
            0x3FDA_CB04_900A_ADA4,
            0x3FDA_F64F_3711_ABE3,
        ],
    );
    assert_eq!(resid.to_bits(), 0);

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
    assert_eq!(ifail, 5);
    assert_eq!(idisp, [1, 15, 0, 8, 10, 36, 57, 10, 1, 10, 0]);
    assert_bits_eq(
        "irr_gc_fail5.a_head",
        &a55[..15],
        &[
            0x3FBF_DB97_530E_CA86,
            0x3FE4_35E5_0D79_435E,
            0xBFB7_FED3_207F_F9BA,
            0xBFC2_87CB_50A5_8213,
            0x3F8C_2DCA_68EA_7D0B,
            0x3F63_D2B6_52C2_DF96,
            0x4016_CA93_4096_0BF8,
            0xBFBD_7E01_AF96_B619,
            0xBFC3_5B29_35B2_935B,
            0x3F93_D969_55BF_3231,
            0x3FBC_1D79_6206_4515,
            0x3F94_8B88_33F6_C870,
            0x3F78_8D92_152A_725C,
            0x3F8A_B871_3E5E_E89B,
            0x4015_B4E9_C344_D624,
        ],
    );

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
    assert_eq!(ifail, 0);
    assert_eq!(idisp, [1, 47, 0, 0, 10, 36, 56, 10, 1, 10, 0]);
    assert_bits_eq(
        "irr_thr.w",
        &w,
        &[
            0x4057_68FE_A46D_896A,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x4018_8000_0000_0000,
            0x3FE0_0000_0000_0000,
            0x4017_7777_7777_7777,
            0x4019_0000_0000_0000,
            0x3FEB_3333_3333_3333,
            0x4004_34B6_7044_7BC6,
        ],
    );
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
    );
    assert_bits_eq(
        "irr_thr.fwd_x",
        &rhs_th,
        &[
            0xBFC5_73E3_1D8C_E4FD,
            0xBFA6_2C64_64A2_C851,
            0xBFA5_17D6_9CFD_F171,
            0xBF83_2A1F_248E_9640,
            0x3FAD_EFC0_C057_CB24,
            0x3FB8_36B4_CE3D_8F24,
            0x3FBE_6850_F38A_77E4,
            0x3FC6_A123_74D1_4515,
            0x3FCA_CB5F_83B4_0ECC,
            0x3FCA_F641_2B02_9701,
        ],
    );
}

#[test]
fn m28y12_duplicates_errors_and_singular_paths_match_mesasdk() {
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
    assert_eq!(ifail, 0);
    assert_eq!(idisp, [1, 5, 0, 0, 3, 6, 7, 3, 2, 2, 0]);
    assert_bits_eq(
        "dup_ok.w",
        &w,
        &[
            0x4014_6666_6666_6666,
            0x0000_0000_0000_0000,
            0x3FE0_0000_0000_0000,
        ],
    );
    assert_bits_eq(
        "dup_ok.a_head",
        &a[..5],
        &[
            0x4014_0000_0000_0000,
            0x4014_0000_0000_0000,
            0xBFE0_0000_0000_0000,
            0xBFC9_9999_9999_999A,
            0x4010_6666_6666_6666,
        ],
    );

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
    assert_eq!(ifail, 13);

    // Argument validation codes 8..12.
    for (n, nz, licn, lirn, r, c, want) in [
        (0, 6, 20, 20, 1, 1, 8),
        (3, 0, 20, 20, 1, 1, 9),
        (3, 6, 2, 20, 1, 1, 10),
        (3, 6, 20, 2, 1, 1, 11),
        (3, 2, 20, 20, 9, 1, 12),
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
        assert_eq!(ifail, want);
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
    assert_eq!(ifail, -1);
    assert_eq!(idisp, [2, 3, 0, 0, 2, 3, 3, 2, 3, 1, 0]);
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
    );
    assert_bits_eq(
        "struct_sing.fwd_x",
        &rhs,
        &[
            0x3FC5_5555_5555_5556,
            0x3FE5_5555_5555_5555,
            0x0000_0000_0000_0000,
        ],
    );
    assert_eq!(resid.to_bits(), 0x4014_0000_0000_0000);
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
    );
    assert_bits_eq(
        "struct_sing.tr_x",
        &rhs,
        &[
            0x3FE0_0000_0000_0000,
            0x3FE0_0000_0000_0000,
            0x0000_0000_0000_0000,
        ],
    );
    assert_eq!(resid.to_bits(), 0x4014_0000_0000_0000);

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
    assert_eq!(ifail, 1);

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
            code: 8
        }
    );

    // Numerically singular 2x2 block -> ifail = -2, idisp[10] = 2.
    a.fill(0.0);
    icn.fill(0);
    irn.fill(0);
    irn[..4].copy_from_slice(&[1, 1, 2, 2]);
    icn[..4].copy_from_slice(&[1, 2, 1, 2]);
    a[..4].copy_from_slice(&[2.0, 4.0, 1.0, 2.0]);
    idisp = [0_i32; 11];
    ifail = 1;
    let mut ik2 = [0_i32; 10];
    let mut iw2 = [0_i32; 16];
    let mut w2 = [0.0_f64; 2];
    m28y12(
        &mut state, 2, 4, &mut a, 20, &mut irn, 20, &mut icn, 0.1, &mut ik2,
        &mut iw2, &mut w2, true, true, [false; 4], &mut idisp, &mut ifail, 0.0,
    )
    .unwrap();
    assert_eq!(ifail, -2);
    assert_eq!(idisp, [1, 4, 0, 0, 2, 4, 6, 2, 1, 2, 2]);
    // Upstream m28aux.f:258 omits IRANK = IRANK - 1, leaving icn = [1, -2, 1, -2].
    // Subsequent M30CYS reads out-of-bounds W(-2) in Fortran (stack-dependent:
    // -1.25 in the main driver, -0.75 in a standalone probe); check rhs2[0]=+inf
    // and negative icn explicitly.
    assert_eq!(&icn[..4], &[1, -2, 1, -2]);
    let mut rhs2 = [1.0, 3.0];
    m28cys(
        2,
        &a,
        20,
        &icn,
        &mut ik2,
        &mut rhs2,
        &mut w2,
        1,
        &[idisp[0], idisp[1]],
        &mut resid,
    );
    assert_eq!(rhs2[0].to_bits(), 0x7FF0_0000_0000_0000);
    assert_eq!(resid.to_bits(), 0);

    // Abort on numerical singularity -> ifail = 2 (exits before line 580).
    a.fill(0.0);
    icn.fill(0);
    irn.fill(0);
    irn[..4].copy_from_slice(&[1, 1, 2, 2]);
    icn[..4].copy_from_slice(&[1, 2, 1, 2]);
    a[..4].copy_from_slice(&[2.0, 4.0, 1.0, 2.0]);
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
    assert_eq!(ifail, 2);
}

#[test]
fn m28bys_m28dys_and_m30bys_stale_w_match_mesasdk() {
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
    assert_eq!(ifail, 0);
    assert_eq!(rmin.to_bits(), 0x3F84_7AE1_47AE_147B);
    assert_bits_eq(
        "bys_ok.w",
        &w,
        &[
            0x4022_82B4_481C_D857,
            0x0000_0000_0000_0000,
            0x3FF1_0000_0000_0000,
            0x4000_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
        ],
    );
    assert_bits_eq(
        "bys_ok.a_head",
        &a[..15],
        &[
            0xBFD8_0000_0000_0000,
            0x3FF4_0000_0000_0000,
            0x3FD0_0000_0000_0000,
            0x4019_8000_0000_0000,
            0x4000_0000_0000_0000,
            0x3FB4_1414_1414_1414,
            0x4012_A0A0_A0A0_A0A1,
            0x401C_0000_0000_0000,
            0xBFC8_0000_0000_0000,
            0xBFB0_0000_0000_0000,
            0x4017_0C00_0000_0000,
            0x4021_C000_0000_0000,
            0x3FF1_0000_0000_0000,
            0xBFC8_5689_039B_0AD1,
            0x401D_B120_7361_5A24,
        ],
    );
    let mut rhs = [1.0, -1.0, 2.0, -2.0, 3.0, -3.0];
    let mut resid = 0.0_f64;
    m28cys(
        6, &a, 48, &icn, &mut ikeep, &mut rhs, &mut w, 1, &id2, &mut resid,
    );
    assert_bits_eq(
        "bys_ok.cys_fwd_x",
        &rhs,
        &[
            0x3FC9_549D_5F64_C87D,
            0xBFCC_0677_A574_F39A,
            0x3FD7_8D73_CA85_F4D5,
            0xBFD0_F9F1_D372_DAEE,
            0x3FE0_0141_A87F_250B,
            0xBFDC_C881_61B6_B7F9,
        ],
    );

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
    assert_eq!(ifail, 7);
    assert_eq!(rmin.to_bits(), 0x3F45_D867_C3EC_E2A5);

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
    assert_eq!(ifail, 7);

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
    assert_eq!(ifail, 6);
    assert_eq!(iw[0], 2);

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
    assert_eq!(ifail, 5);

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
    assert_eq!(ifail, 4);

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
    assert_eq!(ifail, 8);

    // Invalid M28BYS args: 1, 2, 3.
    for (nn, nzz, lcc, want) in [(0, 15, 48, 1), (6, 0, 48, 2), (6, 15, 2, 3)] {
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
        assert_eq!(ifail, want);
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
    assert_eq!(ifb, 0);
    assert_bits_eq(
        "m30bys_direct.a",
        &ab[..9],
        &[
            0x4000_0000_0000_0000,
            0x3FF0_0000_0000_0000,
            0x4008_0000_0000_0000,
            0xC000_0000_0000_0000,
            0x4014_0000_0000_0000,
            0x3FF0_0000_0000_0000,
            0xBFF0_0000_0000_0000,
            0x4014_0000_0000_0000,
            0x401C_0000_0000_0000,
        ],
    );
    assert_bits_eq(
        "m30bys_direct.w",
        &wb,
        &[
            0xBFF0_0000_0000_0000,
            0x4014_0000_0000_0000,
            0x4014_0000_0000_0000,
            0xC000_0000_0000_0000,
        ],
    );
}

#[test]
fn m28cyn_overflow_guards_and_unrestored_ip_match_mesasdk() {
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
    );
    assert_eq!((ifail, ikeep_off[3]), (13, -2));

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
    );
    assert_eq!((ifail, ikeep_l[3]), (13, -2));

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
    );
    assert_eq!((ifail, ikeep_u[3]), (13, -2));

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
    );
    assert_eq!(ifail, 0);
    assert_bits_eq(
        "cyn_tr_no_ovf.x",
        &rhs,
        &[0x5D00_CB70_D24B_7379, 0x3FF0_0000_0000_0000],
    );
}

#[test]
fn nag_io_words_burnc_and_vtime_match_mesasdk() {
    let mut state = NagState::default();
    let mut nerr = 0_i32;
    let mut nadv = 0_i32;
    x04aaf(&mut state, 0, &mut nerr);
    x04abf(&mut state, 0, &mut nadv);
    assert_eq!((nerr, nadv), (6, 6));

    nerr = 9;
    x04aaf(&mut state, 1, &mut nerr);
    nerr = 0;
    x04aaf(&mut state, 0, &mut nerr);
    nadv = 12;
    x04abf(&mut state, 1, &mut nadv);
    nadv = 0;
    x04abf(&mut state, 0, &mut nadv);
    assert_eq!((nerr, nadv), (9, 12));

    assert_eq!(x04baf(6, "hello   "), 5);
    assert_eq!(x04baf(6, "     "), 1);
    assert_eq!(x04baf(-1, "hello"), 0);

    assert_eq!(p01abf(&mut state, 1, 5, "M28Y12", 0, &[]), Ok(5));
    assert_eq!(p01abf(&mut state, 1, 0, "M28Y12", 0, &[]), Ok(0));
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
    assert_eq!(ws, vec!["alpha", "beta\tgamma", "delta"]);

    let long_input = format!("{} end", "a".repeat(135));
    let wl = words(&long_input);
    assert_eq!(wl.len(), 3);
    assert_eq!((wl[0].len(), wl[1].len(), wl[2].len()), (132, 3, 3));
    assert_eq!(wl[1], "aaa");
    assert_eq!(wl[2], "end");

    burnc();
    bas_tat("ignored");
    dat_tim("d", "t");
    assert_eq!(ltime(42), 0);
    assert_eq!(RUN_TIME_SECONDS, 86_400.0_f32);
    assert_eq!(
        tremain_with_elapsed(0.0_f32, 12.5_f32).to_bits(),
        0x47A8_C640
    );
    let t0 = vtime();
    let t1 = second(0.0_f32);
    assert!(t0 >= 0.0_f32 && t1 >= t0);
    let rem = tremain(0.0_f32);
    assert!(rem <= RUN_TIME_SECONDS);
    let (d, t) = format_unix_datetime(0);
    assert_eq!((d.as_str(), t.as_str()), ("1970/ 1/ 1", " 0: 0: 0"));
}
