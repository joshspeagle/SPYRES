// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-exact (`0`-ULP `.to_bits()`) MESA `26.4.1` Round-2-A oracle suite for
//! `spyres-interp2d` (`#1589`), consuming 100% of
//! `benchmarks/fortran_mesa/interp_2d_r2_oracles/mesa_26_4_1_interp_2d_r2_oracles.tsv`.

#![forbid(unsafe_code)]
#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_lines
)]

use std::collections::BTreeMap;

use spyres_interp2d::exact::akima::{
    do_rgbi3p, do_rgsf3p, rglctn, rgpd3p, rgplnl,
};
use spyres_interp2d::exact::bicub_db::{
    bcspeval_db, bcspevfn_db, bcspevxy_db, bcspline_db, cspline_db,
    do_mkbicub_db, evbicub_db, fvbicub_db, herm2ev_db, herm2fcn_db,
    herm2fcn_mesa_db, herm2xy_db, ibc_ck_db, mkspline_db, splinck_db,
    v_spline_db, zonfind_db,
};
use spyres_interp2d::exact::bicub_sg::{
    bcspevfn, bcspevxy, cspline, do_mkbicub, evbicub, fvbicub, herm2fcn,
    herm2xy, ibc_ck, mkspline, splinck, v_spline, zonfind,
};
use spyres_interp2d::exact::bipm::{do_evbipm, do_mkbipm};
use spyres_interp2d::exact::lib_api::{
    interp_cs2grd, interp_cs2val, interp_cshep2, interp_evbicub_db,
    interp_evbicub_sg, interp_evbipm, interp_mkbicub_db, interp_mkbicub_sg,
    interp_mkbipm, interp_mkspline_db, interp_rgbi3p, interp_rgsf3p,
};
use spyres_interp2d::exact::renka::{
    cs2hes, do_cs2grd, do_cs2val, do_cshep2, getnp2, givens, rotate, setup2,
    store2,
};
use spyres_math::{cos, exp, pow2, pow3, sin};

const TSV: &str = include_str!(
    "../../../benchmarks/fortran_mesa/interp_2d_r2_oracles/mesa_26_4_1_interp_2d_r2_oracles.tsv"
);

#[derive(Debug, Clone)]
struct OracleRow {
    row_id: usize,
    kind: String,
    hex64: u64,
}

struct OracleFeed {
    rows: BTreeMap<(String, String, String), OracleRow>,
    seen: BTreeMap<(String, String, String), bool>,
}

impl OracleFeed {
    fn load() -> Self {
        let mut rows = BTreeMap::new();
        let mut seen = BTreeMap::new();
        for line in TSV.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty()
                || trimmed.starts_with('#')
                || trimmed.starts_with("row_id\t")
            {
                continue;
            }
            let cols: Vec<&str> = line.split('\t').collect();
            assert_eq!(cols.len(), 7, "unexpected TSV column count: {line:?}");
            let row_id: usize = cols[0].parse().expect("row_id");
            let key = (
                cols[1].to_string(),
                cols[2].to_string(),
                cols[4].to_string(),
            );
            let hex64 = u64::from_str_radix(cols[5].trim(), 16).expect("hex64");
            let row = OracleRow {
                row_id,
                kind: cols[3].to_string(),
                hex64,
            };
            assert!(rows.insert(key.clone(), row).is_none(), "dup key {key:?}");
            seen.insert(key, false);
        }
        assert_eq!(rows.len(), 1516, "expected 1516 TSV rows");
        Self { rows, seen }
    }

    fn take(
        &mut self,
        sec: &str,
        lbl: &str,
        out: &str,
        expected_kind: &str,
    ) -> u64 {
        let key = (sec.to_string(), lbl.to_string(), out.to_string());
        let row = self
            .rows
            .get(&key)
            .unwrap_or_else(|| panic!("missing oracle row {key:?}"));
        assert_eq!(row.kind, expected_kind, "kind mismatch for {key:?}");
        let flag = self.seen.get_mut(&key).expect("seen flag");
        assert!(!*flag, "oracle row consumed twice: {key:?}");
        *flag = true;
        row.hex64
    }

    fn check_dp(&mut self, sec: &str, lbl: &str, out: &str, actual: f64) {
        let exp_bits = self.take(sec, lbl, out, "f64");
        let got_bits = actual.to_bits();
        assert_eq!(
            got_bits,
            exp_bits,
            "[{sec}/{lbl}/{out}] f64 mismatch: got={actual:.17e} (0x{got_bits:016x}) exp={:.17e} (0x{exp_bits:016x})",
            f64::from_bits(exp_bits)
        );
    }

    fn check_sp(&mut self, sec: &str, lbl: &str, out: &str, actual: f32) {
        let exp_bits = self.take(sec, lbl, out, "f32");
        let got_bits = u64::from(actual.to_bits());
        assert_eq!(
            got_bits,
            exp_bits,
            "[{sec}/{lbl}/{out}] f32 mismatch: got={actual:.9e} (0x{got_bits:08x}) exp={:.9e} (0x{exp_bits:08x})",
            f32::from_bits(exp_bits as u32)
        );
    }

    fn check_i32(&mut self, sec: &str, lbl: &str, out: &str, actual: i32) {
        let exp_bits = self.take(sec, lbl, out, "i32");
        let got_bits = u64::from(actual.cast_unsigned());
        assert_eq!(
            got_bits, exp_bits,
            "[{sec}/{lbl}/{out}] i32 mismatch: got={actual} (0x{got_bits:08x}) exp=0x{exp_bits:08x}"
        );
    }

    fn assert_all_consumed(&self) {
        let unconsumed: Vec<_> = self
            .seen
            .iter()
            .filter_map(|(k, v)| (!*v).then_some((self.rows[k].row_id, k)))
            .collect();
        assert!(
            unconsumed.is_empty(),
            "unconsumed oracle rows ({}): {:?}",
            unconsumed.len(),
            &unconsumed[..unconsumed.len().min(10)]
        );
    }
}

fn verify_bicub_1d_and_utils(feed: &mut OracleFeed) {
    feed.check_i32(
        "ibc_ck_db",
        "m1_ok",
        "ier",
        ibc_ck_db(-1, "test", "x", -1, 7, 0),
    );
    feed.check_i32(
        "ibc_ck_db",
        "m2_err",
        "ier",
        ibc_ck_db(-2, "test", "x", -1, 7, 0),
    );
    feed.check_i32(
        "ibc_ck_db",
        "8_err",
        "ier",
        ibc_ck_db(8, "test", "x", -1, 7, 0),
    );

    feed.check_i32("ibc_ck_sg", "7_ok", "ier", ibc_ck(7, "test", "x", 0, 7, 0));
    feed.check_i32(
        "ibc_ck_sg",
        "m1_err",
        "ier",
        ibc_ck(-1, "test", "x", 0, 7, 0),
    );

    let xd7 = [0.0_f64, 0.2, 0.5, 1.1, 1.8, 2.7, 4.0];
    let xd_tol = [0.0_f64, 1.0005, 2.0, 3.0, 4.0];
    let xd_bad = [0.0_f64, 1.0, 1.0, 2.0];

    let (il, ier) = splinck_db(&xd7[..1], 1, 1.0e-3);
    feed.check_i32("splinck_db", "n1", "ilinx", il);
    feed.check_i32("splinck_db", "n1", "ier", ier);
    let (il, ier) = splinck_db(&xd_tol, 5, 1.0e-3);
    feed.check_i32("splinck_db", "tol_unif", "ilinx", il);
    feed.check_i32("splinck_db", "tol_unif", "ier", ier);
    let (il, _) = splinck_db(&xd_tol, 5, 1.0e-4);
    feed.check_i32("splinck_db", "tol_nu", "ilinx", il);
    let (_, ier) = splinck_db(&xd_bad, 4, 1.0e-3);
    feed.check_i32("splinck_db", "bad_dup", "ier", ier);

    let xs7: [f32; 7] = xd7.map(|v| v as f32);
    let xs_tol: [f32; 5] = xd_tol.map(|v| v as f32);
    let xs_bad: [f32; 4] = xd_bad.map(|v| v as f32);
    let (il, _) = splinck(&xs7[..1], 1, 1.0e-3);
    feed.check_i32("splinck_sg", "n1", "ilinx", il);
    let (il, _) = splinck(&xs_tol, 5, 1.0e-3);
    feed.check_i32("splinck_sg", "tol_unif", "ilinx", il);
    let (il, _) = splinck(&xs_tol, 5, 1.0e-4);
    feed.check_i32("splinck_sg", "tol_nu", "ilinx", il);
    let (_, ier) = splinck(&xs_bad, 4, 1.0e-3);
    feed.check_i32("splinck_sg", "bad_dup", "ier", ier);

    // zonfind_db / zonfind
    feed.check_i32(
        "zonfind_db",
        "oob_hint",
        "idx",
        zonfind_db(&xd7, 7, 1.5, -5),
    );
    feed.check_i32(
        "zonfind_db",
        "step_left",
        "idx",
        zonfind_db(&xd7, 7, 1.5, 5),
    );
    feed.check_i32(
        "zonfind_db",
        "bisect_left",
        "idx",
        zonfind_db(&xd7, 7, 0.0, 5),
    );
    feed.check_i32(
        "zonfind_db",
        "left_to_1",
        "idx",
        zonfind_db(&xd7, 7, 0.0, 6),
    );
    feed.check_i32(
        "zonfind_db",
        "step_right",
        "idx",
        zonfind_db(&xd7, 7, 1.5, 2),
    );
    feed.check_i32(
        "zonfind_db",
        "bisect_right",
        "idx",
        zonfind_db(&xd7, 7, 3.5, 1),
    );
    feed.check_i32(
        "zonfind_db",
        "bisect_right_hi",
        "idx",
        zonfind_db(&xd7, 7, 5.0, 4),
    );
    feed.check_i32(
        "zonfind_db",
        "fallthrough_1408",
        "idx",
        zonfind_db(&xd7, 7, 4.5, 5),
    );
    feed.check_i32("zonfind_db", "in_cell", "idx", zonfind_db(&xd7, 7, 0.7, 3));

    feed.check_i32("zonfind_sg", "oob_hint", "idx", zonfind(&xs7, 7, 1.5, -5));
    feed.check_i32("zonfind_sg", "step_left", "idx", zonfind(&xs7, 7, 1.5, 5));
    feed.check_i32(
        "zonfind_sg",
        "bisect_left",
        "idx",
        zonfind(&xs7, 7, 0.0, 5),
    );
    feed.check_i32(
        "zonfind_sg",
        "bisect_right",
        "idx",
        zonfind(&xs7, 7, 3.5, 1),
    );
    feed.check_i32(
        "zonfind_sg",
        "bisect_right_hi",
        "idx",
        zonfind(&xs7, 7, 5.0, 4),
    );
    feed.check_i32(
        "zonfind_sg",
        "fallthrough_1408",
        "idx",
        zonfind(&xs7, 7, 4.5, 5),
    );

    let bc_pairs = [
        (-1, -1),
        (0, 0),
        (1, 2),
        (3, 4),
        (5, 6),
        (7, 0),
        (2, 1),
        (4, 3),
        (6, 7),
    ];
    let mut fspl2 = [0.0_f64; 14];
    let mut fspl4 = [0.0_f64; 28];
    let mut wk = [0.0_f64; 20];
    let mut fspl2_s = [0.0_f32; 14];
    let mut fspl4_s = [0.0_f32; 28];
    let mut wk_s = [0.0_f32; 20];

    for (ibc1, ibc2) in bc_pairs {
        let lbl = format!("bc_{ibc1}_{ibc2}");
        fspl2.fill(0.0);
        for idx in 0..7 {
            fspl2[2 * idx] = sin(xd7[idx]) + 0.1 * pow2(xd7[idx]);
        }
        if ibc1 == -1 {
            fspl2[2 * 6] = fspl2[0];
        }
        let (il, ier) =
            interp_mkspline_db(&xd7, 7, &mut fspl2, ibc1, 0.75, ibc2, -0.45);
        feed.check_i32("mkspline_db", &lbl, "ilinx", il);
        feed.check_i32("mkspline_db", &lbl, "ier", ier);
        for idx in 0..7 {
            let plbl = format!("{lbl}_p{}", idx + 1);
            feed.check_dp("mkspline_db", &plbl, "f2", fspl2[2 * idx + 1]);
        }

        fspl4.fill(0.0);
        for idx in 0..7 {
            fspl4[4 * idx] = sin(xd7[idx]) + 0.1 * pow2(xd7[idx]);
        }
        if ibc1 == -1 {
            fspl4[4 * 6] = fspl4[0];
        }
        if ibc1 == 1 {
            fspl4[1] = 0.75;
        }
        if ibc1 == 2 {
            fspl4[2] = 0.75;
        }
        if ibc2 == 1 {
            fspl4[4 * 6 + 1] = -0.45;
        }
        if ibc2 == 2 {
            fspl4[4 * 6 + 2] = -0.45;
        }
        v_spline_db(ibc1, ibc2, 7, &xd7, &mut fspl4, &mut wk);
        for idx in 0..7 {
            let plbl = format!("{lbl}_p{}", idx + 1);
            feed.check_dp("v_spline_db", &plbl, "c2", fspl4[4 * idx + 1]);
            feed.check_dp("v_spline_db", &plbl, "c3", fspl4[4 * idx + 2]);
            feed.check_dp("v_spline_db", &plbl, "c4", fspl4[4 * idx + 3]);
        }

        // _sg
        fspl2_s.fill(0.0);
        for idx in 0..7 {
            fspl2_s[2 * idx] = (sin(xd7[idx]) + 0.1 * pow2(xd7[idx])) as f32;
        }
        if ibc1 == -1 {
            fspl2_s[2 * 6] = fspl2_s[0];
        }
        let (_, ier) = mkspline(&xs7, 7, &mut fspl2_s, ibc1, 0.75, ibc2, -0.45);
        feed.check_i32("mkspline_sg", &lbl, "ier", ier);
        for idx in 0..7 {
            let plbl = format!("{lbl}_p{}", idx + 1);
            feed.check_sp("mkspline_sg", &plbl, "f2", fspl2_s[2 * idx + 1]);
        }

        fspl4_s.fill(0.0);
        for idx in 0..7 {
            fspl4_s[4 * idx] = (sin(xd7[idx]) + 0.1 * pow2(xd7[idx])) as f32;
        }
        if ibc1 == -1 {
            fspl4_s[4 * 6] = fspl4_s[0];
        }
        if ibc1 == 1 {
            fspl4_s[1] = 0.75;
        }
        if ibc1 == 2 {
            fspl4_s[2] = 0.75;
        }
        if ibc2 == 1 {
            fspl4_s[4 * 6 + 1] = -0.45;
        }
        if ibc2 == 2 {
            fspl4_s[4 * 6 + 2] = -0.45;
        }
        v_spline(ibc1, ibc2, 7, &xs7, &mut fspl4_s, &mut wk_s);
        for idx in 0..7 {
            let plbl = format!("{lbl}_p{}", idx + 1);
            feed.check_sp("v_spline_sg", &plbl, "c2", fspl4_s[4 * idx + 1]);
            feed.check_sp("v_spline_sg", &plbl, "c3", fspl4_s[4 * idx + 2]);
            feed.check_sp("v_spline_sg", &plbl, "c4", fspl4_s[4 * idx + 3]);
        }
    }

    let xd2 = [0.0_f64, 1.5];
    let xd3 = [0.0_f64, 0.4, 1.5];
    let mut f2 = [0.0_f64; 8];
    f2[0] = 1.0;
    f2[4] = 4.0;
    let (_, ier) = cspline_db(&xd2, 2, &mut f2, 0, 0.0, 0, 0.0, &mut wk, 20);
    feed.check_i32("cspline_db", "n2_nak", "ier", ier);
    feed.check_dp("cspline_db", "n2_nak", "c2_1", f2[1]);
    feed.check_dp("cspline_db", "n2_nak", "c2_2", f2[5]);

    let mut f3 = [0.0_f64; 12];
    f3[0] = 1.0;
    f3[4] = 2.2;
    f3[8] = 5.0;
    let (_, ier) = cspline_db(&xd3, 3, &mut f3, 7, 0.0, 6, 0.0, &mut wk, 20);
    feed.check_i32("cspline_db", "n3_76", "ier", ier);
    feed.check_dp("cspline_db", "n3_76", "c3_1", f3[2]);
    feed.check_dp("cspline_db", "n3_76", "c4_2", f3[7]);

    let (_, ier) = cspline_db(&xd7, 7, &mut fspl4, 0, 0.0, 0, 0.0, &mut wk, 5);
    feed.check_i32("cspline_db", "err_wk", "ier", ier);
    let mut f4 = [0.0_f64; 16];
    let (_, ier) = cspline_db(&xd_bad, 4, &mut f4, 0, 0.0, 0, 0.0, &mut wk, 20);
    feed.check_i32("cspline_db", "err_x", "ier", ier);
    let (_, ier) =
        cspline_db(&xd7, 7, &mut fspl4, -2, 0.0, 0, 0.0, &mut wk, 20);
    feed.check_i32("cspline_db", "err_bc", "ier", ier);

    let xs2 = xd2.map(|v| v as f32);
    let xs3 = xd3.map(|v| v as f32);
    let mut f2s = [0.0_f32; 8];
    f2s[0] = 1.0;
    f2s[4] = 4.0;
    let (_, ier) = cspline(&xs2, 2, &mut f2s, 0, 0.0, 0, 0.0, &mut wk_s, 20);
    feed.check_i32("cspline_sg", "n2_nak", "ier", ier);
    feed.check_sp("cspline_sg", "n2_nak", "c2_1", f2s[1]);

    let mut f3s = [0.0_f32; 12];
    f3s[0] = 1.0;
    f3s[4] = 2.2;
    f3s[8] = 5.0;
    let _ = cspline(&xs3, 3, &mut f3s, 7, 0.0, 6, 0.0, &mut wk_s, 20);
    feed.check_sp("cspline_sg", "n3_76", "c3_1", f3s[2]);

    let (_, ier) = cspline(&xs7, 7, &mut fspl4_s, 0, 0.0, 0, 0.0, &mut wk_s, 5);
    feed.check_i32("cspline_sg", "err_wk", "ier", ier);
    let (_, ier) = mkspline(&xs_bad, 4, &mut fspl2_s[..8], 0, 0.0, 0, 0.0);
    feed.check_i32("mkspline_sg", "err_x", "ier", ier);
    let (_, ier) = mkspline_db(&xd_bad, 4, &mut fspl2[..8], 0, 0.0, 0, 0.0);
    feed.check_i32("mkspline_db", "err_x", "ier", ier);
}

fn verify_bicub_2d_db(feed: &mut OracleFeed) {
    let (nx, ny) = (6_usize, 7_usize);
    let xu: Vec<f64> = (0..nx).map(|i| -1.0 + 0.5 * (i as f64)).collect();
    let yu: Vec<f64> = (0..ny).map(|j| 0.4 * (j as f64)).collect();
    let xnu = [-1.0_f64, -0.4, 0.1, 0.8, 1.9, 3.5];
    let ynu = [0.0_f64, 0.3, 0.9, 1.8, 3.1, 4.7, 7.0];

    let bcx1: Vec<f64> = ynu.iter().map(|&y| 0.5 * cos(y)).collect();
    let bcx2: Vec<f64> = ynu.iter().map(|&y| -0.3 * sin(y)).collect();
    let bcy1: Vec<f64> = xnu.iter().map(|&x| 0.4 * x).collect();
    let bcy2: Vec<f64> = xnu.iter().map(|&x| -0.2 * x).collect();

    let mut bc44 = vec![0.0_f64; 16 * nx * ny];
    for j in 0..ny {
        for i in 0..nx {
            let idx = 16 * (i + nx * j);
            bc44[idx] = sin(xnu[i]) * cos(ynu[j])
                + 0.2 * pow2(xnu[i])
                + 0.05 * pow3(ynu[j]);
        }
    }
    let mut wk_bc = vec![0.0_f64; 4 * nx * ny + 5 * ny];
    let nwk = wk_bc.len() as i32;
    let (ilinx, iliny, ier) = bcspline_db(
        &xnu, nx as i32, &ynu, ny as i32, &mut bc44, nx as i32, 1, &bcx1, 2,
        &bcx2, 1, &bcy1, 2, &bcy2, &mut wk_bc, nwk,
    );
    feed.check_i32("bcspline_db", "iflg2_12", "ilinx", ilinx);
    feed.check_i32("bcspline_db", "iflg2_12", "iliny", iliny);
    feed.check_i32("bcspline_db", "iflg2_12", "ier", ier);
    let idx_bc = |a: usize, b: usize, i: usize, j: usize| {
        (a - 1) + 4 * ((b - 1) + 4 * ((i - 1) + nx * (j - 1)))
    };
    feed.check_dp(
        "bcspline_db",
        "iflg2_12",
        "c44_22",
        bc44[idx_bc(4, 4, 2, 2)],
    );
    feed.check_dp(
        "bcspline_db",
        "iflg2_12",
        "c23_45",
        bc44[idx_bc(2, 3, 4, 5)],
    );

    let mut bc_copy = bc44.clone();
    let (_, _, ier) = bcspline_db(
        &xnu,
        nx as i32,
        &ynu,
        ny as i32,
        &mut bc_copy,
        nx as i32,
        1,
        &bcx1,
        2,
        &bcx2,
        1,
        &bcy1,
        2,
        &bcy2,
        &mut wk_bc,
        10,
    );
    feed.check_i32("bcspline_db", "err_wk", "ier", ier);
    let (_, _, ier) = bcspline_db(
        &xnu[..3],
        3,
        &ynu,
        ny as i32,
        &mut bc_copy,
        nx as i32,
        0,
        &bcx1,
        0,
        &bcx2,
        0,
        &bcy1,
        0,
        &bcy2,
        &mut wk_bc,
        nwk,
    );
    feed.check_i32("bcspline_db", "err_nx3", "ier", ier);

    // bcspeval_db sequential calls starting from (0, 0)
    let ict = [1_i32; 6];
    let mut fval = [0.0_f64; 6];
    let ier = bcspeval_db(
        0.35, 1.25, &ict, &mut fval, &xnu, nx as i32, &ynu, ny as i32, ilinx,
        iliny, &bc44, nx as i32,
    );
    feed.check_i32("bcspeval_db", "pt1", "ier", ier);
    for k in 0..6 {
        feed.check_dp("bcspeval_db", &format!("pt1_c{}", k + 1), "v", fval[k]);
    }
    let _ = bcspeval_db(
        0.55, 1.50, &ict, &mut fval, &xnu, nx as i32, &ynu, ny as i32, ilinx,
        iliny, &bc44, nx as i32,
    );
    feed.check_dp("bcspeval_db", "pt2_samecell", "f", fval[0]);
    feed.check_dp("bcspeval_db", "pt2_samecell", "d2xy", fval[5]);
    let _ = bcspeval_db(
        2.5, 5.1, &ict, &mut fval, &xnu, nx as i32, &ynu, ny as i32, ilinx,
        iliny, &bc44, nx as i32,
    );
    feed.check_dp("bcspeval_db", "pt3_jump", "f", fval[0]);
    let _ = bcspeval_db(
        -0.7, 0.1, &ict, &mut fval, &xnu, nx as i32, &ynu, ny as i32, ilinx,
        iliny, &bc44, nx as i32,
    );
    feed.check_dp("bcspeval_db", "pt4_back", "f", fval[0]);
    let ier = bcspeval_db(
        5.0, 0.1, &ict, &mut fval, &xnu, nx as i32, &ynu, ny as i32, ilinx,
        iliny, &bc44, nx as i32,
    );
    feed.check_i32("bcspeval_db", "pt5_oob", "ier", ier);

    // bcspevxy_db
    let (i, j, dx, dy, ier) = bcspevxy_db(
        xu[0] - 1.0e-7,
        yu[ny - 1] + 1.0e-7,
        &xu,
        nx as i32,
        &yu,
        ny as i32,
        1,
        1,
        0,
        0,
    );
    feed.check_i32("bcspevxy_db", "unif_clamp", "i", i);
    feed.check_i32("bcspevxy_db", "unif_clamp", "j", j);
    feed.check_dp("bcspevxy_db", "unif_clamp", "dx", dx);
    feed.check_dp("bcspevxy_db", "unif_clamp", "dy", dy);
    feed.check_i32("bcspevxy_db", "unif_clamp", "ier", ier);

    let (i, j, dx, dy, _) =
        bcspevxy_db(1.2, 2.3, &xnu, nx as i32, &ynu, ny as i32, 2, 2, 3, 4);
    feed.check_i32("bcspevxy_db", "nu_step", "i", i);
    feed.check_i32("bcspevxy_db", "nu_step", "j", j);
    feed.check_dp("bcspevxy_db", "nu_step", "dx", dx);
    feed.check_dp("bcspevxy_db", "nu_step", "dy", dy);

    let ict_modes: [[i32; 6]; 7] = [
        [-1, 0, 0, 0, 0, 0],
        [1, 1, 1, 1, 1, 1],
        [0, 1, 0, 1, 0, 1],
        [3, 1, 1, 1, 1, 0],
        [4, 1, 1, 1, 0, 0],
        [5, 1, 1, 0, 0, 0],
        [6, 1, 0, 0, 0, 0],
    ];
    let iv = [1, 3, 5];
    let jv = [1, 4, 6];
    let dxv = [0.15_f64, 0.45, 0.80];
    let dyv = [0.05_f64, 0.35, 1.10];
    for (m_idx, ict_m) in ict_modes.iter().enumerate() {
        let mut fv_vec = [0.0_f64; 24];
        bcspevfn_db(
            ict_m,
            3,
            4,
            &mut fv_vec,
            &iv,
            &jv,
            &dxv,
            &dyv,
            &bc44,
            nx as i32,
            ny as i32,
        );
        for k in 0..6 {
            for i in 0..3 {
                let lbl = format!("m{}_v{}_c{}", m_idx + 1, i + 1, k + 1);
                feed.check_dp("bcspevfn_db", &lbl, "fv", fv_vec[i + 4 * k]);
            }
        }
    }

    // do_mkbicub_db / interp_mkbicub_db
    let mut f1 = vec![0.0_f64; 4 * nx * ny];
    for j in 0..ny {
        for i in 0..nx {
            f1[4 * (i + nx * j)] =
                sin(xnu[i]) * cos(ynu[j]) + 0.2 * pow2(xnu[i]);
        }
    }
    let (ilinx, iliny, ier) = interp_mkbicub_db(
        &xnu, nx as i32, &ynu, ny as i32, &mut f1, nx as i32, 1, &bcx1, 2,
        &bcx2, 1, &bcy1, 2, &bcy2,
    );
    feed.check_i32("mkbicub_db", "nu_12", "ilinx", ilinx);
    feed.check_i32("mkbicub_db", "nu_12", "iliny", iliny);
    feed.check_i32("mkbicub_db", "nu_12", "ier", ier);
    feed.check_dp("mkbicub_db", "nu_12", "c4_23", f1[3 + 4 * (1 + nx * 2)]);

    let mut f1_per = vec![0.0_f64; 4 * nx * ny];
    for j in 0..ny {
        for i in 0..nx {
            f1_per[4 * (i + nx * j)] = cos(xu[i]) + sin(yu[j]);
        }
        f1_per[4 * ((nx - 1) + nx * j)] = f1_per[4 * (nx * j)];
    }
    for i in 0..nx {
        f1_per[4 * (i + nx * (ny - 1))] = f1_per[4 * i];
    }
    let (ilx2, ily2, ier) = do_mkbicub_db(
        &xu,
        nx as i32,
        &yu,
        ny as i32,
        &mut f1_per,
        nx as i32,
        -1,
        &bcx1,
        0,
        &bcx2,
        -1,
        &bcy1,
        0,
        &bcy2,
    );
    feed.check_i32("mkbicub_db", "unif_per", "ilinx", ilx2);
    feed.check_i32("mkbicub_db", "unif_per", "ier", ier);
    feed.check_dp("mkbicub_db", "unif_per", "c2_11", f1_per[1]);
    feed.check_dp(
        "mkbicub_db",
        "unif_per",
        "c4_34",
        f1_per[3 + 4 * (2 + nx * 3)],
    );

    let mut f1_err = vec![0.0_f64; 4 * nx * ny];
    let (_, _, ier) = do_mkbicub_db(
        &xu,
        nx as i32,
        &yu,
        ny as i32,
        &mut f1_err,
        nx as i32,
        -2,
        &bcx1,
        0,
        &bcx2,
        0,
        &bcy1,
        0,
        &bcy2,
    );
    feed.check_i32("mkbicub_db", "err_bc", "ier", ier);

    let xp = [0.2_f64, 0.5, 0.85];
    let yp = [0.1_f64, 0.6, 0.9];
    let hx = [xnu[1] - xnu[0], xnu[3] - xnu[2], xnu[5] - xnu[4]];
    let hxi = [1.0 / hx[0], 1.0 / hx[1], 1.0 / hx[2]];
    let hy = [ynu[1] - ynu[0], ynu[4] - ynu[3], ynu[6] - ynu[5]];
    let hyi = [1.0 / hy[0], 1.0 / hy[1], 1.0 / hy[2]];
    for (m_idx, ict_m) in ict_modes.iter().enumerate() {
        let mut fv_vec = [0.0_f64; 24];
        fvbicub_db(
            ict_m,
            3,
            4,
            &mut fv_vec,
            &iv,
            &jv,
            &xp,
            &yp,
            &hx,
            &hxi,
            &hy,
            &hyi,
            &f1,
            nx as i32,
            ny as i32,
        );
        for k in 0..6 {
            for i in 0..3 {
                let lbl = format!("m{}_v{}_c{}", m_idx + 1, i + 1, k + 1);
                feed.check_dp("fvbicub_db", &lbl, "fv", fv_vec[i + 4 * k]);
            }
        }
    }

    let ier = interp_evbicub_db(
        0.25, 1.35, &xu, nx as i32, &yu, ny as i32, ilx2, ily2, &f1_per,
        nx as i32, &ict, &mut fval,
    )
    .expect("uniform interp_evbicub_db");
    feed.check_i32("interp_evbicub_db", "unif_mid", "ier", ier);
    for k in 0..6 {
        feed.check_dp(
            "interp_evbicub_db",
            &format!("unif_mid_c{}", k + 1),
            "v",
            fval[k],
        );
    }
    let _ = evbicub_db(
        0.25, 1.35, &xu, nx as i32, &yu, ny as i32, ilx2, ily2, &f1_per,
        nx as i32, &ict, &mut fval,
    )
    .expect("uniform evbicub_db");
    feed.check_dp("evbicub_db", "unif_mid", "f", fval[0]);
    feed.check_dp("evbicub_db", "unif_mid", "d2xy", fval[5]);
    let ier = evbicub_db(
        xu[nx - 1] + 1.0,
        1.0,
        &xu,
        nx as i32,
        &yu,
        ny as i32,
        ilx2,
        ily2,
        &f1_per,
        nx as i32,
        &ict,
        &mut fval,
    )
    .expect("oob evbicub_db");
    feed.check_i32("evbicub_db", "oob", "ier", ier);

    let _ = interp_evbicub_db(
        0.45, 1.35, &xnu, nx as i32, &ynu, ny as i32, 2, 2, &f1, nx as i32,
        &ict, &mut fval,
    )
    .expect("nu offknot interp_evbicub_db");
    feed.check_dp("interp_evbicub_db", "nu_offknot", "f", fval[0]);
    feed.check_dp("interp_evbicub_db", "nu_offknot", "d2x", fval[3]);

    let mut fval4 = [0.0_f64; 4];
    let ier = herm2ev_db(
        0.25,
        1.35,
        &xu,
        nx as i32,
        &yu,
        ny as i32,
        1,
        1,
        &f1_per,
        nx as i32,
        &[1, 1, 1, 1],
        &mut fval4,
    )
    .expect("uniform herm2ev_db");
    feed.check_i32("herm2ev_db", "unif_mid", "ier", ier);
    for k in 0..4 {
        feed.check_dp(
            "herm2ev_db",
            &format!("unif_mid_c{}", k + 1),
            "v",
            fval4[k],
        );
    }
    let _ = herm2ev_db(
        0.45,
        1.35,
        &xnu,
        nx as i32,
        &ynu,
        ny as i32,
        2,
        2,
        &f1,
        nx as i32,
        &[1, 1, 1, 1],
        &mut fval4,
    )
    .expect("nu offknot herm2ev_db");
    feed.check_dp("herm2ev_db", "nu_offknot", "f", fval4[0]);
    feed.check_dp("herm2ev_db", "nu_offknot", "d2xy", fval4[3]);

    let ict4_list = [[1, 1, 1, 1], [1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 0, 1]];
    for (m_idx, ict4) in ict4_list.iter().enumerate() {
        let mut fv4 = [0.0_f64; 16];
        herm2fcn_db(
            ict4, 3, 4, &mut fv4, &iv, &jv, &xp, &yp, &hx, &hxi, &hy, &hyi,
            &f1, nx as i32, ny as i32,
        );
        for k in 0..4 {
            for i in 0..3 {
                let lbl = format!("m{}_v{}_c{}", m_idx + 1, i + 1, k + 1);
                feed.check_dp("herm2fcn_db", &lbl, "fv", fv4[i + 4 * k]);
            }
        }
        fv4.fill(0.0);
        herm2fcn_mesa_db(
            ict4, 3, 4, &mut fv4, &iv, &jv, &xp, &yp, &hx, &hxi, &hy, &hyi,
            &f1, nx as i32, ny as i32,
        );
        for k in 0..4 {
            for i in 0..3 {
                let lbl = format!("m{}_v{}_c{}", m_idx + 1, i + 1, k + 1);
                feed.check_dp("herm2fcn_mesa_db", &lbl, "fv", fv4[i + 4 * k]);
            }
        }
    }

    let (hi, hj, hxp, _, _, hhxi, _, _, _) = herm2xy_db(
        xnu[2], ynu[3], &xnu, nx as i32, &ynu, ny as i32, 2, 2, 4, 5,
    );
    feed.check_i32("herm2xy_db", "knot_hint45", "i", hi);
    feed.check_i32("herm2xy_db", "knot_hint45", "j", hj);
    feed.check_dp("herm2xy_db", "knot_hint45", "xp", hxp);
    feed.check_dp("herm2xy_db", "knot_hint45", "hxi", hhxi);
    let (_, _, _, _, _, _, _, _, ier) = herm2xy_db(
        xnu[1],
        ynu[ny - 1] + 1.0,
        &xnu,
        nx as i32,
        &ynu,
        ny as i32,
        2,
        2,
        1,
        1,
    );
    feed.check_i32("herm2xy_db", "oob_y_hi", "ier", ier);
    let (_, _, _, hyp, _, _, _, _, ier) = herm2xy_db(
        xnu[1],
        ynu[0] - 1.0e-7,
        &xnu,
        nx as i32,
        &ynu,
        ny as i32,
        2,
        2,
        1,
        1,
    );
    feed.check_i32("herm2xy_db", "clamp_y_lo", "ier", ier);
    feed.check_dp("herm2xy_db", "clamp_y_lo", "yp", hyp);
}

fn verify_bicub_2d_sg(feed: &mut OracleFeed) {
    let (nx, ny) = (6_usize, 7_usize);
    let xu: Vec<f32> = (0..nx).map(|i| -1.0 + 0.5 * (i as f32)).collect();
    let yu: Vec<f32> = (0..ny).map(|j| 0.4 * (j as f32)).collect();
    let xnu = [-1.0_f32, -0.4, 0.1, 0.8, 1.9, 3.5];
    let ynu = [0.0_f32, 0.3, 0.9, 1.8, 3.1, 4.7, 7.0];

    let bcx1: Vec<f32> = ynu
        .iter()
        .map(|&y| (0.5 * cos(f64::from(y))) as f32)
        .collect();
    let bcx2: Vec<f32> = ynu
        .iter()
        .map(|&y| (-0.3 * sin(f64::from(y))) as f32)
        .collect();
    let bcy1: Vec<f32> = xnu.iter().map(|&x| 0.4 * x).collect();
    let bcy2: Vec<f32> = xnu.iter().map(|&x| -0.2 * x).collect();

    let mut f1 = vec![0.0_f32; 4 * nx * ny];
    for j in 0..ny {
        for i in 0..nx {
            let (xd, yd) = (f64::from(xnu[i]), f64::from(ynu[j]));
            f1[4 * (i + nx * j)] = (sin(xd) * cos(yd) + 0.2 * pow2(xd)) as f32;
        }
    }
    let (ilinx, iliny, ier) = interp_mkbicub_sg(
        &xnu, nx as i32, &ynu, ny as i32, &mut f1, nx as i32, 1, &bcx1, 2,
        &bcx2, 1, &bcy1, 2, &bcy2,
    );
    feed.check_i32("mkbicub_sg", "nu_12", "ilinx", ilinx);
    feed.check_i32("mkbicub_sg", "nu_12", "iliny", iliny);
    feed.check_i32("mkbicub_sg", "nu_12", "ier", ier);
    feed.check_sp("mkbicub_sg", "nu_12", "c4_23", f1[3 + 4 * (1 + nx * 2)]);

    let mut f1_per = vec![0.0_f32; 4 * nx * ny];
    for j in 0..ny {
        for i in 0..nx {
            f1_per[4 * (i + nx * j)] =
                (cos(f64::from(xu[i])) + sin(f64::from(yu[j]))) as f32;
        }
        f1_per[4 * ((nx - 1) + nx * j)] = f1_per[4 * (nx * j)];
    }
    for i in 0..nx {
        f1_per[4 * (i + nx * (ny - 1))] = f1_per[4 * i];
    }
    let (ilx2, ily2, ier) = do_mkbicub(
        &xu,
        nx as i32,
        &yu,
        ny as i32,
        &mut f1_per,
        nx as i32,
        -1,
        &bcx1,
        0,
        &bcx2,
        -1,
        &bcy1,
        0,
        &bcy2,
    );
    feed.check_i32("mkbicub_sg", "unif_per", "ier", ier);
    feed.check_sp("mkbicub_sg", "unif_per", "c2_11", f1_per[1]);

    let (i, j, dx, _, _) = bcspevxy(
        xu[0] - 1.0e-7,
        yu[ny - 1] + 1.0e-7,
        &xu,
        nx as i32,
        &yu,
        ny as i32,
        1,
        1,
        0,
        0,
    );
    feed.check_i32("bcspevxy_sg", "unif_clamp", "i", i);
    feed.check_i32("bcspevxy_sg", "unif_clamp", "j", j);
    feed.check_sp("bcspevxy_sg", "unif_clamp", "dx", dx);
    let (i, _, _, dy, _) =
        bcspevxy(0.5, 2.2, &xnu, nx as i32, &ynu, ny as i32, 2, 2, 4, 5);
    feed.check_i32("bcspevxy_sg", "nu_step", "i", i);
    feed.check_sp("bcspevxy_sg", "nu_step", "dy", dy);

    let mut bc44 = vec![0.0_f32; 16 * nx * ny];
    for j in 0..ny {
        for i in 0..nx {
            for k in 0..4 {
                for m in 0..4 {
                    let idx = m + 4 * (k + 4 * (i + nx * j));
                    bc44[idx] = 0.1 * ((m + 1) + 2 * (k + 1)) as f32
                        + 0.02 * (i as f32 - j as f32);
                }
            }
        }
    }
    let ict_modes: [[i32; 6]; 7] = [
        [-1, 0, 0, 0, 0, 0],
        [1, 1, 1, 1, 1, 1],
        [0, 1, 0, 1, 0, 1],
        [3, 1, 1, 1, 1, 0],
        [4, 1, 1, 1, 0, 0],
        [5, 1, 1, 0, 0, 0],
        [6, 1, 0, 0, 0, 0],
    ];
    let iv = [1, 3, 5];
    let jv = [1, 4, 6];
    let dxv = [0.15_f32, 0.45, 0.80];
    let dyv = [0.05_f32, 0.35, 1.10];
    for (m_idx, ict_m) in ict_modes.iter().enumerate() {
        let mut fv_vec = [0.0_f32; 24];
        bcspevfn(
            ict_m,
            3,
            4,
            &mut fv_vec,
            &iv,
            &jv,
            &dxv,
            &dyv,
            &bc44,
            nx as i32,
            ny as i32,
        );
        for k in 0..6 {
            for i in 0..3 {
                let lbl = format!("m{}_v{}_c{}", m_idx + 1, i + 1, k + 1);
                feed.check_sp("bcspevfn_sg", &lbl, "fv", fv_vec[i + 4 * k]);
            }
        }
    }

    let xp = [0.2_f32, 0.5, 0.85];
    let yp = [0.1_f32, 0.6, 0.9];
    let hx = [xnu[1] - xnu[0], xnu[3] - xnu[2], xnu[5] - xnu[4]];
    let hxi = [1.0 / hx[0], 1.0 / hx[1], 1.0 / hx[2]];
    let hy = [ynu[1] - ynu[0], ynu[4] - ynu[3], ynu[6] - ynu[5]];
    let hyi = [1.0 / hy[0], 1.0 / hy[1], 1.0 / hy[2]];
    for (m_idx, ict_m) in ict_modes.iter().enumerate() {
        let mut fv_vec = [0.0_f32; 24];
        fvbicub(
            ict_m,
            3,
            4,
            &mut fv_vec,
            &iv,
            &jv,
            &xp,
            &yp,
            &hx,
            &hxi,
            &hy,
            &hyi,
            &f1,
            nx as i32,
            ny as i32,
        );
        for k in 0..6 {
            for i in 0..3 {
                let lbl = format!("m{}_v{}_c{}", m_idx + 1, i + 1, k + 1);
                feed.check_sp("fvbicub_sg", &lbl, "fv", fv_vec[i + 4 * k]);
            }
        }
    }

    let ict4_list = [[1, 1, 1, 1], [1, 0, 1, 0], [0, 1, 0, 1]];
    for (m_idx, ict4) in ict4_list.iter().enumerate() {
        let mut fv4 = [0.0_f32; 16];
        herm2fcn(
            ict4, 3, 4, &mut fv4, &iv, &jv, &xp, &yp, &hx, &hxi, &hy, &hyi,
            &f1, nx as i32, ny as i32,
        );
        for k in 0..4 {
            for i in 0..3 {
                let lbl = format!("m{}_v{}_c{}", m_idx + 1, i + 1, k + 1);
                feed.check_sp("herm2fcn_sg", &lbl, "fv", fv4[i + 4 * k]);
            }
        }
    }

    let ict = [1_i32; 6];
    let mut fval = [0.0_f32; 6];
    let ier = interp_evbicub_sg(
        0.25, 1.35, &xu, nx as i32, &yu, ny as i32, ilx2, ily2, &f1_per,
        nx as i32, &ict, &mut fval,
    )
    .expect("uniform interp_evbicub_sg");
    feed.check_i32("interp_evbicub_sg", "unif_mid", "ier", ier);
    for k in 0..6 {
        feed.check_sp(
            "interp_evbicub_sg",
            &format!("unif_mid_c{}", k + 1),
            "v",
            fval[k],
        );
    }
    let _ = evbicub(
        0.25, 1.35, &xu, nx as i32, &yu, ny as i32, ilx2, ily2, &f1_per,
        nx as i32, &ict, &mut fval,
    )
    .expect("uniform evbicub");
    feed.check_sp("evbicub_sg", "unif_mid", "f", fval[0]);
    feed.check_sp("evbicub_sg", "unif_mid", "d2xy", fval[5]);

    let _ = interp_evbicub_sg(
        0.45, 1.35, &xnu, nx as i32, &ynu, ny as i32, 2, 2, &f1, nx as i32,
        &ict, &mut fval,
    )
    .expect("nu offknot interp_evbicub_sg");
    feed.check_sp("interp_evbicub_sg", "nu_offknot", "f", fval[0]);

    let (hi, hj, hxp, _, _, _, _, _, _) =
        herm2xy(xnu[2], ynu[3], &xnu, nx as i32, &ynu, ny as i32, 2, 2, 4, 5);
    feed.check_i32("herm2xy_sg", "knot_hint45", "i", hi);
    feed.check_i32("herm2xy_sg", "knot_hint45", "j", hj);
    feed.check_sp("herm2xy_sg", "knot_hint45", "xp", hxp);
    let (_, _, _, _, _, _, _, _, ier) = herm2xy(
        xnu[1],
        ynu[ny - 1] + 1.0,
        &xnu,
        nx as i32,
        &ynu,
        ny as i32,
        2,
        2,
        1,
        1,
    );
    feed.check_i32("herm2xy_sg", "oob_y_hi", "ier", ier);
}

fn verify_bipm(feed: &mut OracleFeed) {
    let (nx, ny, nf2) = (5_usize, 6_usize, 7_usize);
    let x = [-1.0_f64, -0.2, 0.5, 1.4, 3.0];
    let y = [10.0_f64, 15.0, 22.0, 35.0, 50.0, 80.0];
    let mut f1 = vec![0.0_f64; 4 * nf2 * ny];
    for j in 0..ny {
        for i in 0..nx {
            f1[4 * (i + nf2 * j)] =
                exp(-0.3 * x[i]) * sin(0.05 * y[j]) + 0.1 * pow2(x[i]);
        }
    }
    let ier = interp_mkbipm(&x, nx, ny, &mut f1, nf2);
    feed.check_i32("bipm_db", "mk", "ier", ier);

    let qpts = [
        (-1.0_f64, 10.0),
        (0.1, 12.0),
        (0.5, 25.0),
        (2.1, 42.0),
        (2.9, 65.0),
        (3.0, 20.0),
    ];
    for (i, &(qx, qy)) in qpts.iter().enumerate() {
        let mut z = -999.0;
        let ier = if (i + 1) % 2 == 1 {
            interp_evbipm(qx, qy, &x, nx, &y, ny, &f1, nf2, &mut z)
        } else {
            do_evbipm(qx, qy, &x, nx, &y, ny, &f1, nf2, &mut z)
        };
        let lbl = format!("q{}", i + 1);
        feed.check_i32("bipm_db", &lbl, "ier", ier);
        if ier == 0 {
            feed.check_dp("bipm_db", &lbl, "z", z);
        }
    }
    let mut x_bad = x;
    x_bad[2] = x_bad[1];
    let ier = do_mkbipm(&x_bad, nx, ny, &mut f1, nf2);
    feed.check_i32("bipm_db", "err_dup", "ier", ier);

    // _sg
    let xs = x.map(|v| v as f32);
    let ys = y.map(|v| v as f32);
    let mut f1s = vec![0.0_f32; 4 * nf2 * ny];
    for j in 0..ny {
        for i in 0..nx {
            f1s[4 * (i + nf2 * j)] =
                (exp(-0.3 * x[i]) * sin(0.05 * y[j]) + 0.1 * pow2(x[i])) as f32;
        }
    }
    let ier = interp_mkbipm(&xs, nx, ny, &mut f1s, nf2);
    feed.check_i32("bipm_sg", "mk", "ier", ier);
    for (i, &(qx, qy)) in qpts.iter().enumerate() {
        let mut zs = -999.0_f32;
        let ier = if (i + 1) % 2 == 1 {
            interp_evbipm(
                qx as f32, qy as f32, &xs, nx, &ys, ny, &f1s, nf2, &mut zs,
            )
        } else {
            do_evbipm(
                qx as f32, qy as f32, &xs, nx, &ys, ny, &f1s, nf2, &mut zs,
            )
        };
        let lbl = format!("q{}", i + 1);
        feed.check_i32("bipm_sg", &lbl, "ier", ier);
        if ier == 0 {
            feed.check_sp("bipm_sg", &lbl, "z", zs);
        }
    }
    let mut xs_bad = xs;
    xs_bad[2] = xs_bad[1];
    let ier = do_mkbipm(&xs_bad, nx, ny, &mut f1s, nf2);
    feed.check_i32("bipm_sg", "err_dup", "ier", ier);
}

fn verify_akima(feed: &mut OracleFeed) {
    let xd5 = [-1.0_f64, -0.3, 0.4, 1.3, 2.5];
    let yd4 = [0.0_f64, 0.7, 1.9, 3.2];
    let mut zd54 = vec![0.0_f64; 20];
    for j in 0..4 {
        for i in 0..5 {
            zd54[i + 5 * j] = sin(xd5[i]) * cos(yd4[j]) + 0.25 * pow2(xd5[i])
                - 0.1 * pow2(yd4[j]);
        }
    }
    let mut wk54 = vec![0.0_f64; 60];
    let xi60: Vec<f64> = (0..60).map(|k| -1.4 + 0.072 * (k as f64)).collect();
    let yi60: Vec<f64> = (0..60).map(|k| -0.5 + 0.075 * (k as f64)).collect();
    let mut zi60 = vec![0.0_f64; 60];
    let ier = interp_rgbi3p(
        1, 5, 4, &xd5, &yd4, &zd54, 60, &xi60, &yi60, &mut zi60, &mut wk54,
    );
    feed.check_i32("akima_db", "curved_5x4_p60", "ier", ier);
    for k in (1..=60).step_by(5) {
        feed.check_dp("akima_db", &format!("p{k}"), "zi", zi60[k - 1]);
    }
    feed.check_dp("akima_db", "p60", "zi", zi60[59]);

    let xs_o = [-1.2_f64, -0.3, 0.6, 1.8, 2.8];
    let ys_o = [-0.2_f64, 0.9, 2.5, 3.6];
    let mut zs_o = vec![0.0_f64; 20];
    let ier = interp_rgsf3p(
        2, 5, 4, &xd5, &yd4, &zd54, 5, &xs_o, 4, &ys_o, &mut zs_o, &mut wk54,
    );
    feed.check_i32("akima_db", "surf_5x4", "ier", ier);
    feed.check_dp("akima_db", "surf_5x4", "z11", zs_o[0]);
    feed.check_dp("akima_db", "surf_5x4", "z32", zs_o[2 + 5]);
    feed.check_dp("akima_db", "surf_5x4", "z54", zs_o[4 + 5 * 3]);

    for j in 0..4 {
        for i in 0..5 {
            zd54[i + 5 * j] = 2.0 + 1.5 * xd5[i] - 0.8 * yd4[j];
        }
    }
    let _ = do_rgbi3p(
        1,
        5,
        4,
        &xd5,
        &yd4,
        &zd54,
        10,
        &xi60[..10],
        &yi60[..10],
        &mut zi60[..10],
        &mut wk54,
    );
    feed.check_dp("akima_db", "planar_5x4", "z5", zi60[4]);

    let xd2 = [0.0_f64, 1.0];
    let yd2 = [0.0_f64, 2.0];
    let zd22 = [1.0_f64, 2.0, 3.0, 5.0];
    let mut wk22 = [0.0_f64; 12];
    let _ = do_rgbi3p(
        1,
        2,
        2,
        &xd2,
        &yd2,
        &zd22,
        4,
        &[-0.5, 0.4, 1.5, 0.5],
        &[-0.5, 0.9, 2.5, 2.5],
        &mut zi60[..4],
        &mut wk22,
    );
    for k in 0..4 {
        feed.check_dp("akima_db", &format!("g22_p{}", k + 1), "zi", zi60[k]);
    }

    let xd3 = [0.0_f64, 0.7, 2.0];
    let yd3 = [0.0_f64, 1.1, 2.5];
    let mut zd33 = [0.0_f64; 9];
    for j in 0..3 {
        for i in 0..3 {
            zd33[i + 3 * j] =
                pow2(xd3[i]) + 0.5 * pow2(yd3[j]) + xd3[i] * yd3[j];
        }
    }
    let mut wk33 = [0.0_f64; 27];
    let mut inxi = [0_i32; 51];
    let mut inyi = [0_i32; 51];
    rgpd3p(3, 3, &xd3, &yd3, &zd33, &mut wk33);
    rglctn(
        3,
        3,
        &xd3,
        &yd3,
        3,
        &[-0.1, 0.5, 2.1],
        &[0.5, 1.1, 2.6],
        &mut inxi,
        &mut inyi,
    );
    rgplnl(
        3,
        3,
        &xd3,
        &yd3,
        &zd33,
        &wk33,
        3,
        &[-0.1, 0.5, 2.1],
        &[0.5, 1.1, 2.6],
        &inxi,
        &inyi,
        &mut zi60[..3],
    );
    feed.check_i32("akima_db", "g33_loc", "ix1", inxi[0]);
    feed.check_i32("akima_db", "g33_loc", "iy2", inyi[1]);
    feed.check_dp("akima_db", "g33_direct", "z1", zi60[0]);
    feed.check_dp("akima_db", "g33_direct", "z2", zi60[1]);
    feed.check_dp("akima_db", "g33_direct", "z3", zi60[2]);

    let x_bad = [0.0_f64, 0.0, 1.0];
    let mut zi1 = [0.0_f64];
    feed.check_i32(
        "akima_db",
        "err_nxd",
        "ier",
        do_rgbi3p(
            1,
            1,
            3,
            &xd3,
            &yd3,
            &zd33,
            1,
            &[0.5],
            &[0.5],
            &mut zi1,
            &mut wk33,
        ),
    );
    feed.check_i32(
        "akima_db",
        "err_nyd",
        "ier",
        do_rgbi3p(
            1,
            3,
            1,
            &xd3,
            &yd3,
            &zd33,
            1,
            &[0.5],
            &[0.5],
            &mut zi1,
            &mut wk33,
        ),
    );
    feed.check_i32(
        "akima_db",
        "err_xd",
        "ier",
        do_rgbi3p(
            1,
            3,
            3,
            &x_bad,
            &yd3,
            &zd33,
            1,
            &[0.5],
            &[0.5],
            &mut zi1,
            &mut wk33,
        ),
    );
    feed.check_i32(
        "akima_db",
        "err_yd",
        "ier",
        do_rgbi3p(
            1,
            3,
            3,
            &xd3,
            &x_bad,
            &zd33,
            1,
            &[0.5],
            &[0.5],
            &mut zi1,
            &mut wk33,
        ),
    );
    feed.check_i32(
        "akima_db",
        "err_nxi",
        "ier",
        do_rgsf3p(
            1,
            3,
            3,
            &xd3,
            &yd3,
            &zd33,
            0,
            &xs_o[..1],
            1,
            &ys_o[..1],
            &mut zs_o[..1],
            &mut wk33,
        ),
    );
    feed.check_i32(
        "akima_db",
        "err_nyi",
        "ier",
        do_rgsf3p(
            1,
            3,
            3,
            &xd3,
            &yd3,
            &zd33,
            1,
            &xs_o[..1],
            0,
            &ys_o[..1],
            &mut zs_o[..1],
            &mut wk33,
        ),
    );

    // _sg twin
    let xd5_s = xd5.map(|v| v as f32);
    let yd4_s = yd4.map(|v| v as f32);
    let mut zd54_s = vec![0.0_f32; 20];
    for j in 0..4 {
        for i in 0..5 {
            zd54_s[i + 5 * j] = (sin(xd5[i]) * cos(yd4[j])
                + 0.25 * pow2(xd5[i])
                - 0.1 * pow2(yd4[j])) as f32;
        }
    }
    let mut wk54_s = vec![0.0_f32; 60];
    let xi60_s: Vec<f32> = xi60.iter().map(|&v| v as f32).collect();
    let yi60_s: Vec<f32> = yi60.iter().map(|&v| v as f32).collect();
    let mut zi60_s = vec![0.0_f32; 60];
    let ier = interp_rgbi3p(
        1,
        5,
        4,
        &xd5_s,
        &yd4_s,
        &zd54_s,
        60,
        &xi60_s,
        &yi60_s,
        &mut zi60_s,
        &mut wk54_s,
    );
    feed.check_i32("akima_sg", "curved_5x4_p60", "ier", ier);
    for k in (1..=60).step_by(5) {
        feed.check_sp("akima_sg", &format!("p{k}"), "zi", zi60_s[k - 1]);
    }
    feed.check_sp("akima_sg", "p60", "zi", zi60_s[59]);

    let xs_os = xs_o.map(|v| v as f32);
    let ys_os = ys_o.map(|v| v as f32);
    let mut zs_os = vec![0.0_f32; 20];
    let ier = interp_rgsf3p(
        2,
        5,
        4,
        &xd5_s,
        &yd4_s,
        &zd54_s,
        5,
        &xs_os,
        4,
        &ys_os,
        &mut zs_os,
        &mut wk54_s,
    );
    feed.check_i32("akima_sg", "surf_5x4", "ier", ier);
    feed.check_sp("akima_sg", "surf_5x4", "z11", zs_os[0]);
    feed.check_sp("akima_sg", "surf_5x4", "z54", zs_os[4 + 5 * 3]);

    let xd2_s = xd2.map(|v| v as f32);
    let yd2_s = yd2.map(|v| v as f32);
    let zd22_s = zd22.map(|v| v as f32);
    let mut wk22_s = [0.0_f32; 12];
    let _ = do_rgbi3p(
        1,
        2,
        2,
        &xd2_s,
        &yd2_s,
        &zd22_s,
        4,
        &[-0.5, 0.4, 1.5, 0.5],
        &[-0.5, 0.9, 2.5, 2.5],
        &mut zi60_s[..4],
        &mut wk22_s,
    );
    feed.check_sp("akima_sg", "g22_p2", "zi", zi60_s[1]);

    let xd3_s = xd3.map(|v| v as f32);
    let yd3_s = yd3.map(|v| v as f32);
    let zd33_s = zd33.map(|v| v as f32);
    let mut wk33_s = [0.0_f32; 27];
    rgpd3p(3, 3, &xd3_s, &yd3_s, &zd33_s, &mut wk33_s);
    rglctn(
        3,
        3,
        &xd3_s,
        &yd3_s,
        3,
        &[-0.1, 0.5, 2.1],
        &[0.5, 1.1, 2.6],
        &mut inxi,
        &mut inyi,
    );
    rgplnl(
        3,
        3,
        &xd3_s,
        &yd3_s,
        &zd33_s,
        &wk33_s,
        3,
        &[-0.1, 0.5, 2.1],
        &[0.5, 1.1, 2.6],
        &inxi,
        &inyi,
        &mut zi60_s[..3],
    );
    feed.check_sp("akima_sg", "g33_direct", "z2", zi60_s[1]);
    let _ = do_rgsf3p(
        1,
        3,
        3,
        &xd3_s,
        &yd3_s,
        &zd33_s,
        3,
        &[0.1, 0.8, 1.9],
        2,
        &[0.2, 1.8],
        &mut zs_os[..6],
        &mut wk33_s,
    );
    feed.check_sp("akima_sg", "g33_surf", "z22", zs_os[1 + 3]);
    let x_bad_s = x_bad.map(|v| v as f32);
    let mut zi1_s = [0.0_f32];
    feed.check_i32(
        "akima_sg",
        "err_xd",
        "ier",
        do_rgbi3p(
            1,
            3,
            3,
            &x_bad_s,
            &yd3_s,
            &zd33_s,
            1,
            &[0.5],
            &[0.5],
            &mut zi1_s,
            &mut wk33_s,
        ),
    );
}

fn verify_renka(feed: &mut OracleFeed) {
    let (n, nr, n15) = (35_usize, 4_usize, 15_usize);
    let mut x = vec![0.0_f64; n];
    let mut y = vec![0.0_f64; n];
    let mut f = vec![0.0_f64; n];
    let mut seed: u64 = 987_654_321;
    for k in 0..n {
        seed = (seed * 1_103_515_245 + 12_345) % 2_147_483_648;
        x[k] = (seed as f64) / 2_147_483_648.0;
        seed = (seed * 1_103_515_245 + 12_345) % 2_147_483_648;
        y[k] = (seed as f64) / 2_147_483_648.0;
        f[k] = sin(2.0 * x[k]) * cos(3.0 * y[k]) + 0.5 * pow3(x[k])
            - 0.3 * pow2(y[k]);
    }
    let mut lcell = vec![0_i32; nr * nr];
    let mut lnext = vec![0_i32; n];
    let (mut xmin, mut ymin, mut dx, mut dy, mut rmax) =
        (0.0_f64, 0.0, 0.0, 0.0, 0.0);
    let mut rw = vec![0.0_f64; n];
    let mut a = vec![0.0_f64; 9 * n];
    let ier = interp_cshep2(
        n, &x, &y, &f, 17, 20, nr, &mut lcell, &mut lnext, &mut xmin,
        &mut ymin, &mut dx, &mut dy, &mut rmax, &mut rw, &mut a,
    );
    feed.check_i32("renka_db", "fit_35", "ier", ier);
    feed.check_dp("renka_db", "fit_35", "rmax", rmax);
    feed.check_dp("renka_db", "fit_35", "rw1", rw[0]);
    feed.check_dp("renka_db", "fit_35", "a5_1", a[4]);
    feed.check_dp("renka_db", "fit_35", "a9_35", a[8 + 9 * 34]);

    let qx = [0.42_f64, 0.77, x[4], 5.0, 0.12];
    let qy = [0.63_f64, 0.21, y[4], 5.0, 0.88];
    for k in 0..5 {
        let lbl = format!("eval_{}", k + 1);
        let (val, ier) = if k % 2 == 0 {
            interp_cs2val(
                qx[k], qy[k], n, &x, &y, &f, nr, &lcell, &lnext, xmin, ymin,
                dx, dy, rmax, &rw, &a,
            )
        } else {
            do_cs2val(
                qx[k], qy[k], n, &x, &y, &f, nr, &lcell, &lnext, xmin, ymin,
                dx, dy, rmax, &rw, &a,
            )
        };
        feed.check_i32("renka_db", &lbl, "val_ier", ier);
        feed.check_dp("renka_db", &lbl, "val", val);
        let (mut c, mut cx, mut cy) = (0.0, 0.0, 0.0);
        let ier = if k % 2 == 0 {
            interp_cs2grd(
                qx[k], qy[k], n, &x, &y, &f, nr, &lcell, &lnext, xmin, ymin,
                dx, dy, rmax, &rw, &a, &mut c, &mut cx, &mut cy,
            )
        } else {
            do_cs2grd(
                qx[k], qy[k], n, &x, &y, &f, nr, &lcell, &lnext, xmin, ymin,
                dx, dy, rmax, &rw, &a, &mut c, &mut cx, &mut cy,
            )
        };
        feed.check_i32("renka_db", &lbl, "grd_ier", ier);
        feed.check_dp("renka_db", &lbl, "grd_c", c);
        feed.check_dp("renka_db", &lbl, "grd_cx", cx);
        feed.check_dp("renka_db", &lbl, "grd_cy", cy);
        let mut h = [0.0_f64; 6];
        let ier = cs2hes(
            qx[k], qy[k], n, &x, &y, &f, nr, &lcell, &lnext, xmin, ymin, dx,
            dy, rmax, &rw, &a, &mut h,
        );
        feed.check_i32("renka_db", &lbl, "hes_ier", ier);
        feed.check_dp("renka_db", &lbl, "hes_c", h[0]);
        feed.check_dp("renka_db", &lbl, "hes_cxx", h[3]);
        feed.check_dp("renka_db", &lbl, "hes_cxy", h[4]);
        feed.check_dp("renka_db", &lbl, "hes_cyy", h[5]);
    }

    let mut x15: Vec<f64> = (0..n15).map(|k| 0.05 * (k as f64)).collect();
    let mut y15: Vec<f64> = (0..n15)
        .map(|k| 0.1 * x15[k] + 2.0e-2 * sin(3.0 * ((k + 1) as f64)))
        .collect();
    let f15: Vec<f64> = (0..n15).map(|k| pow2(x15[k]) + y15[k]).collect();
    let mut lcell15 = vec![0_i32; nr * nr];
    let mut lnext15 = vec![0_i32; n15];
    let mut rw15 = vec![0.0_f64; n15];
    let mut a15 = vec![0.0_f64; 9 * n15];
    let ier = do_cshep2(
        n15,
        &x15,
        &y15,
        &f15,
        12,
        12,
        nr,
        &mut lcell15,
        &mut lnext15,
        &mut xmin,
        &mut ymin,
        &mut dx,
        &mut dy,
        &mut rmax,
        &mut rw15,
        &mut a15,
    );
    feed.check_i32("renka_db", "lmax_stab", "ier", ier);
    feed.check_dp("renka_db", "lmax_stab", "rw1", rw15[0]);
    if ier == 0 {
        feed.check_dp("renka_db", "lmax_stab", "a1_1", a15[0]);
    }

    let xcol: Vec<f64> = (1..=n15).map(|k| k as f64).collect();
    let ycol: Vec<f64> = (1..=n15).map(|k| 2.0 * (k as f64) + 1.0).collect();
    let fcol = xcol.clone();
    let ier = do_cshep2(
        n15,
        &xcol,
        &ycol,
        &fcol,
        10,
        10,
        nr,
        &mut lcell15,
        &mut lnext15,
        &mut xmin,
        &mut ymin,
        &mut dx,
        &mut dy,
        &mut rmax,
        &mut rw15,
        &mut a15,
    );
    feed.check_i32("renka_db", "err_collinear", "ier", ier);

    x15[1] = x15[0];
    y15[1] = y15[0];
    let ier = do_cshep2(
        n15,
        &x15,
        &y15,
        &f15,
        10,
        10,
        nr,
        &mut lcell15,
        &mut lnext15,
        &mut xmin,
        &mut ymin,
        &mut dx,
        &mut dy,
        &mut rmax,
        &mut rw15,
        &mut a15,
    );
    feed.check_i32("renka_db", "err_dup", "ier", ier);
    let ier = do_cshep2(
        n15,
        &x15,
        &y15,
        &f15,
        5,
        10,
        nr,
        &mut lcell15,
        &mut lnext15,
        &mut xmin,
        &mut ymin,
        &mut dx,
        &mut dy,
        &mut rmax,
        &mut rw15,
        &mut a15,
    );
    feed.check_i32("renka_db", "err_nc", "ier", ier);

    let ier = store2(
        n, &x, &y, nr, &mut lcell, &mut lnext, &mut xmin, &mut ymin, &mut dx,
        &mut dy,
    );
    feed.check_i32("renka_db", "store2_ok", "ier", ier);
    for k in 1..=5 {
        let (mut np, mut dsq) = (0_i32, 0.0_f64);
        getnp2(
            0.42, 0.63, &x, &y, nr, &lcell, &mut lnext, xmin, ymin, dx, dy,
            &mut np, &mut dsq,
        );
        let lbl = format!("getnp2_{k}");
        feed.check_i32("renka_db", &lbl, "np", np);
        feed.check_dp("renka_db", &lbl, "dsq", dsq);
    }
    let mut srow = [0.0_f64; 10];
    setup2(0.4, 0.5, 1.2, 0.6, 0.7, 1.9, 2.0, 4.0, 8.0, 1.5, &mut srow);
    feed.check_dp("renka_db", "setup2_in", "r1", srow[0]);
    feed.check_dp("renka_db", "setup2_in", "r10", srow[9]);
    setup2(0.4, 0.5, 1.2, 5.0, 5.0, 1.9, 2.0, 4.0, 8.0, 1.5, &mut srow);
    feed.check_dp("renka_db", "setup2_out", "r1", srow[0]);

    let (mut ga, mut gb, mut gc, mut gs) = (3.0_f64, 4.0, 0.0, 0.0);
    givens(&mut ga, &mut gb, &mut gc, &mut gs);
    feed.check_dp("renka_db", "givens_lt", "a", ga);
    feed.check_dp("renka_db", "givens_lt", "b", gb);
    feed.check_dp("renka_db", "givens_lt", "c", gc);
    feed.check_dp("renka_db", "givens_lt", "s", gs);
    (ga, gb) = (5.0, -2.0);
    givens(&mut ga, &mut gb, &mut gc, &mut gs);
    feed.check_dp("renka_db", "givens_gt", "a", ga);
    feed.check_dp("renka_db", "givens_gt", "c", gc);

    let mut vx = [1.0_f64, 2.0, 3.0, 4.0];
    let mut vy = [-1.0_f64, 0.5, 2.5, -3.0];
    rotate(4, gc, gs, &mut vx, &mut vy);
    feed.check_dp("renka_db", "rotate", "x3", vx[2]);
    feed.check_dp("renka_db", "rotate", "y4", vy[3]);

    // _sg twins
    let xs: Vec<f32> = x.iter().map(|&v| v as f32).collect();
    let ys: Vec<f32> = y.iter().map(|&v| v as f32).collect();
    let fs: Vec<f32> = (0..n)
        .map(|k| {
            (sin(2.0 * x[k]) * cos(3.0 * y[k]) + 0.5 * pow3(x[k])
                - 0.3 * pow2(y[k])) as f32
        })
        .collect();
    let (mut xmins, mut ymins, mut dxs, mut dys, mut rmaxs) =
        (0.0_f32, 0.0, 0.0, 0.0, 0.0);
    let mut rws = vec![0.0_f32; n];
    let mut as_arr = vec![0.0_f32; 9 * n];
    let ier = interp_cshep2(
        n,
        &xs,
        &ys,
        &fs,
        17,
        20,
        nr,
        &mut lcell,
        &mut lnext,
        &mut xmins,
        &mut ymins,
        &mut dxs,
        &mut dys,
        &mut rmaxs,
        &mut rws,
        &mut as_arr,
    );
    feed.check_i32("renka_sg", "fit_35", "ier", ier);
    feed.check_sp("renka_sg", "fit_35", "rmax", rmaxs);
    feed.check_sp("renka_sg", "fit_35", "a5_1", as_arr[4]);

    for k in 0..5 {
        let lbl = format!("eval_{}", k + 1);
        let (vals, ier) = interp_cs2val(
            qx[k] as f32,
            qy[k] as f32,
            n,
            &xs,
            &ys,
            &fs,
            nr,
            &lcell,
            &lnext,
            xmins,
            ymins,
            dxs,
            dys,
            rmaxs,
            &rws,
            &as_arr,
        );
        feed.check_i32("renka_sg", &lbl, "val_ier", ier);
        feed.check_sp("renka_sg", &lbl, "val", vals);
        let (mut cs, mut cxs, mut cys) = (0.0_f32, 0.0, 0.0);
        let ier = interp_cs2grd(
            qx[k] as f32,
            qy[k] as f32,
            n,
            &xs,
            &ys,
            &fs,
            nr,
            &lcell,
            &lnext,
            xmins,
            ymins,
            dxs,
            dys,
            rmaxs,
            &rws,
            &as_arr,
            &mut cs,
            &mut cxs,
            &mut cys,
        );
        feed.check_i32("renka_sg", &lbl, "grd_ier", ier);
        feed.check_sp("renka_sg", &lbl, "grd_cx", cxs);
        let mut hs = [0.0_f32; 6];
        let ier = cs2hes(
            qx[k] as f32,
            qy[k] as f32,
            n,
            &xs,
            &ys,
            &fs,
            nr,
            &lcell,
            &lnext,
            xmins,
            ymins,
            dxs,
            dys,
            rmaxs,
            &rws,
            &as_arr,
            &mut hs,
        );
        feed.check_i32("renka_sg", &lbl, "hes_ier", ier);
        feed.check_sp("renka_sg", &lbl, "hes_cxx", hs[3]);
        feed.check_sp("renka_sg", &lbl, "hes_cyy", hs[5]);
    }

    let x15s: Vec<f32> = (0..n15).map(|k| 0.05 * (k as f32)).collect();
    let y15s: Vec<f32> = (0..n15)
        .map(|k| {
            (0.1 * f64::from(x15s[k]) + 2.0e-2 * sin(3.0 * ((k + 1) as f64)))
                as f32
        })
        .collect();
    let f15s: Vec<f32> =
        (0..n15).map(|k| x15s[k] * x15s[k] + y15s[k]).collect();
    let mut rw15s = vec![0.0_f32; n15];
    let mut a15s = vec![0.0_f32; 9 * n15];
    let ier = do_cshep2(
        n15,
        &x15s,
        &y15s,
        &f15s,
        12,
        12,
        nr,
        &mut lcell15,
        &mut lnext15,
        &mut xmins,
        &mut ymins,
        &mut dxs,
        &mut dys,
        &mut rmaxs,
        &mut rw15s,
        &mut a15s,
    );
    feed.check_i32("renka_sg", "lmax_stab", "ier", ier);
    if ier == 0 {
        feed.check_sp("renka_sg", "lmax_stab", "a1_1", a15s[0]);
    }

    let xcols: Vec<f32> = xcol.iter().map(|&v| v as f32).collect();
    let ycols: Vec<f32> = ycol.iter().map(|&v| v as f32).collect();
    let fcols: Vec<f32> = fcol.iter().map(|&v| v as f32).collect();
    let ier = do_cshep2(
        n15,
        &xcols,
        &ycols,
        &fcols,
        10,
        10,
        nr,
        &mut lcell15,
        &mut lnext15,
        &mut xmins,
        &mut ymins,
        &mut dxs,
        &mut dys,
        &mut rmaxs,
        &mut rw15s,
        &mut a15s,
    );
    feed.check_i32("renka_sg", "err_collinear", "ier", ier);

    let ier = store2(
        n, &xs, &ys, nr, &mut lcell, &mut lnext, &mut xmins, &mut ymins,
        &mut dxs, &mut dys,
    );
    feed.check_i32("renka_sg", "store2_ok", "ier", ier);
    let (mut np, mut dsqs) = (0_i32, 0.0_f32);
    getnp2(
        0.42, 0.63, &xs, &ys, nr, &lcell, &mut lnext, xmins, ymins, dxs, dys,
        &mut np, &mut dsqs,
    );
    feed.check_i32("renka_sg", "getnp2_1", "np", np);
    feed.check_sp("renka_sg", "getnp2_1", "dsq", dsqs);

    let mut srows = [0.0_f32; 10];
    setup2(0.4, 0.5, 1.2, 0.6, 0.7, 1.9, 2.0, 4.0, 8.0, 1.5, &mut srows);
    feed.check_sp("renka_sg", "setup2_in", "r1", srows[0]);

    let (mut gsa, mut gsb, mut gsc, mut gss) = (3.0_f32, 4.0, 0.0, 0.0);
    givens(&mut gsa, &mut gsb, &mut gsc, &mut gss);
    feed.check_sp("renka_sg", "givens_lt", "a", gsa);
    feed.check_sp("renka_sg", "givens_lt", "c", gsc);

    let mut vxs = [1.0_f32, 2.0, 3.0, 4.0];
    let mut vys = [-1.0_f32, 0.5, 2.5, -3.0];
    rotate(4, gsc, gss, &mut vxs, &mut vys);
    feed.check_sp("renka_sg", "rotate", "x3", vxs[2]);
}

#[test]
fn test_mesa_26_4_1_interp_2d_r2_oracles_exact() {
    let mut feed = OracleFeed::load();
    verify_bicub_1d_and_utils(&mut feed);
    verify_bicub_2d_db(&mut feed);
    verify_bicub_2d_sg(&mut feed);
    verify_bipm(&mut feed);
    verify_akima(&mut feed);
    verify_renka(&mut feed);
    feed.assert_all_consumed();
}
