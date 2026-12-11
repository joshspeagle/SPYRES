// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-for-bit replay of MESA `26.4.1` ADIPLS solver-path oracle runs
//! (`benchmarks/fortran_mesa/adipls_solver_oracles/`, driver linked against
//! MESA's compiled `libadipls.a`; `#1301`, `#171`) for `setbcs`.

#![allow(
    clippy::many_single_char_names,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::similar_names,
    clippy::cast_sign_loss,
    clippy::too_many_lines
)]
use spyres_adipls::{
    mchcf1, mchcff, order, parse_adipls_pruned_in, setbcs, shtint, signew_full,
    stevft, AmdlAa, BcsDat, Cincnt, Cnrkbc, Csexpc, FrqRecord, FrqStream,
    OrderState, RhsDat, SetbcsSaved, SignewCommon, SignewState,
};

const ORACLE_HEX: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../benchmarks/fortran_mesa/adipls_solver_oracles/mesa_26_4_1_adipls_solver.hex"
));

/// One `<tag> <n> <hex>...` record.
fn records() -> Vec<(String, Vec<f64>)> {
    ORACLE_HEX
        .lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .map(|line| {
            let mut it = line.split_whitespace();
            let tag = it.next().expect("tag").to_string();
            let n: usize = it.next().expect("count").parse().expect("count");
            let vals: Vec<f64> = it
                .map(|w| {
                    f64::from_bits(u64::from_str_radix(w, 16).expect("hex"))
                })
                .collect();
            assert_eq!(vals.len(), n, "{tag}");
            (tag, vals)
        })
        .collect()
}

fn same(label: &str, got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len(), "{label} length");
    for (n, (g, w)) in got.iter().zip(want).enumerate() {
        assert_eq!(g.to_bits(), w.to_bits(), "{label}[{n}]");
    }
}

fn flat(m: &[[f64; 4]; 4]) -> Vec<f64> {
    // Fortran column-major (i, j) -> j * 4 + i.
    let mut v = vec![0.0_f64; 16];
    for i in 0..4 {
        for j in 0..4 {
            v[j * 4 + i] = m[i][j];
        }
    }
    v
}

#[test]
fn setbcs_matches_mesa_libadipls_bit_for_bit() {
    const NN: usize = 12;
    const IY: usize = 8;
    let recs: Vec<(String, Vec<f64>)> = records()
        .into_iter()
        .filter(|(t, _)| {
            !matches!(
                t.as_str(),
                "SREC"
                    | "SCALL"
                    | "SOUT"
                    | "OX"
                    | "OY"
                    | "OP"
                    | "OR"
                    | "MIN"
                    | "MCI"
                    | "MOUT"
                    | "TX"
                    | "TIN"
                    | "TAA"
                    | "TOUT"
                    | "SHT"
                    | "SHY"
            )
        })
        .collect();
    assert_eq!(recs.len(), 76 * 8);
    // The driver calls `setbcs` for every case in one process, so its
    // `save`d locals run on from case to case (`setbcs.n.d.f:95`).
    let mut setbcs_saved = SetbcsSaved::default();
    let mut k = 0;
    let mut ncase = 0;
    while k < recs.len() {
        let (tin, r) = (&recs[k].0, &recs[k].1);
        assert_eq!(tin, "IN");
        let aa_flat = &recs[k + 1].1;
        let (el, ell, alb, els, sig, anres) =
            (r[0], r[1], r[2], r[3], r[4], r[5]);
        let mut data = [0.0_f64; 8];
        data.copy_from_slice(&r[6..14]);
        let nibc = r[14] as usize;
        let ibotbc = r[15] as i32;
        let istnrk = r[16] as i32;
        let ig = r[17] as usize;
        let ii = r[18] as usize;
        let icncbc = r[19] as i32;
        let mut istsb1 = r[20] as i32;
        let icow = r[21] as i32;
        let (fctsbc, fcttbc) = (r[22], r[23]);
        let x: Vec<f64> = (1..=NN)
            .map(|n| {
                f64::from(u8::try_from(n - 1).unwrap())
                    / f64::from(u8::try_from(NN - 1).unwrap())
            })
            .collect();
        let mut aa = AmdlAa::new_unset(NN);
        for row in 1..=10 {
            let vals: Vec<f64> =
                (0..NN).map(|n| aa_flat[n * 10 + row - 1]).collect();
            aa.set_row(row, vals).unwrap();
        }
        let rhs = RhsDat {
            el,
            ell,
            alb,
            els,
            el1: el - 1.0,
            sig,
            anres,
            perfac: 0.0,
            data,
        };
        let mut bcs = BcsDat {
            fctsbc,
            fcttbc,
            istsbc: 1,
            ibotbc,
        };
        let input =
            parse_adipls_pruned_in(crate::core_171::BASE_PRUNED_IN).unwrap();
        let mut cincnt = Cincnt::from_input(&input);
        cincnt.icow = icow;
        let mut csexpc = Csexpc::default();
        let mut cnrkbc = Cnrkbc::default();
        let mut kdgbcs = 0_i32;
        let mut y = vec![0.0_f64; IY * (NN + 1)];
        let (mut nd, mut ny) = (0_usize, 0_usize);
        setbcs(
            &x,
            &mut y,
            IY,
            NN,
            nibc,
            icncbc,
            &mut istsb1,
            ii,
            ig,
            &mut nd,
            &mut ny,
            0,
            istnrk,
            &aa,
            &rhs,
            &mut bcs,
            &cincnt,
            &mut csexpc,
            &mut cnrkbc,
            &mut kdgbcs,
            &mut setbcs_saved,
        )
        .unwrap();
        let tag = format!("case {}", ncase + 1);
        same(&format!("{tag} y"), &y, &recs[k + 2].1);
        let s = [
            nd as f64,
            ny as f64,
            f64::from(istsb1),
            f64::from(kdgbcs),
            f64::from(bcs.ibotbc),
            f64::from(cnrkbc.isngbt),
            f64::from(cnrkbc.isngsf),
            f64::from(cnrkbc.ibotb1),
        ];
        same(&format!("{tag} scalars"), &s, &recs[k + 3].1);
        same(&format!("{tag} cbc"), &flat(&cnrkbc.cbc), &recs[k + 4].1);
        same(&format!("{tag} cavc"), &flat(&cnrkbc.cavc), &recs[k + 5].1);
        same(&format!("{tag} cavs"), &flat(&cnrkbc.cavs), &recs[k + 6].1);
        let c = &csexpc;
        let cs = [
            c.y11, c.y13, c.y21, c.y23, c.y31, c.y33, c.y41, c.y43, c.yt11,
            c.yt13, c.yt21, c.yt23, c.yt31, c.yt33, c.yt41, c.yt43, c.yt241,
            c.yt243, c.ytt41, c.ytt43,
        ];
        same(&format!("{tag} csexpc"), &cs, &recs[k + 7].1);
        k += 8;
        ncase += 1;
    }
    assert_eq!(ncase, 76);
}

/// `shtint` with `mdintg = 1` after `setbcs`, for cases with
/// `0 < data(7) < 1` and `ii = 4`: `y4` loses its `t**anres` term, a glibc
/// `pow` call (`shtint.c.d.f:150`), through three `geninh` regions.
#[test]
fn shtint_matches_mesa_libadipls_bit_for_bit() {
    const NN: usize = 12;
    const IY: usize = 8;
    let all = records();
    let mut nsht = 0;
    let mut k = 0;
    while k < all.len() {
        if all[k].0 != "IN" {
            k += 1;
            continue;
        }
        let r = &all[k].1;
        let aa_flat = &all[k + 1].1;
        let has_sht = all[k + 1..]
            .iter()
            .take_while(|(t, _)| t != "IN")
            .any(|(t, _)| t == "SHT");
        k += 1;
        if !has_sht {
            continue;
        }
        let (el, ell, alb, els, sig, anres) =
            (r[0], r[1], r[2], r[3], r[4], r[5]);
        let mut data = [0.0_f64; 8];
        data.copy_from_slice(&r[6..14]);
        let nibc = r[14] as usize;
        let ibotbc = r[15] as i32;
        let istnrk = r[16] as i32;
        let ig = r[17] as usize;
        let ii = r[18] as usize;
        let icncbc = r[19] as i32;
        let mut istsb1 = r[20] as i32;
        let icow = r[21] as i32;
        let (fctsbc, fcttbc) = (r[22], r[23]);
        let x: Vec<f64> = (1..=NN)
            .map(|n| {
                f64::from(u8::try_from(n - 1).unwrap())
                    / f64::from(u8::try_from(NN - 1).unwrap())
            })
            .collect();
        let mut aa = AmdlAa::new_unset(NN);
        for row in 1..=10 {
            let vals: Vec<f64> =
                (0..NN).map(|n| aa_flat[n * 10 + row - 1]).collect();
            aa.set_row(row, vals).unwrap();
        }
        let mut rhs = RhsDat {
            el,
            ell,
            alb,
            els,
            el1: el - 1.0,
            sig,
            anres,
            perfac: 0.0,
            data,
        };
        let mut bcs = BcsDat {
            fctsbc,
            fcttbc,
            istsbc: 1,
            ibotbc,
        };
        let input =
            parse_adipls_pruned_in(crate::core_171::BASE_PRUNED_IN).unwrap();
        let mut cincnt = Cincnt::from_input(&input);
        cincnt.icow = icow;
        let mut csexpc = Csexpc::default();
        let mut cnrkbc = Cnrkbc::default();
        let mut kdgbcs = 0_i32;
        let mut setbcs_saved = SetbcsSaved::default();
        let mut y = vec![0.0_f64; IY * (NN + 1)];
        let (mut nd, mut ny) = (0_usize, 0_usize);
        setbcs(
            &x,
            &mut y,
            IY,
            NN,
            nibc,
            icncbc,
            &mut istsb1,
            ii,
            ig,
            &mut nd,
            &mut ny,
            0,
            istnrk,
            &aa,
            &rhs,
            &mut bcs,
            &cincnt,
            &mut csexpc,
            &mut cnrkbc,
            &mut kdgbcs,
            &mut setbcs_saved,
        )
        .unwrap();
        let (mut nrkint_state, mut sigsol_state) = (
            spyres_adipls::NrkintState::default(),
            spyres_adipls::SigsolState::default(),
        );
        let mut xcache = spyres_adipls::XlmultCache::default();
        let mut order_state = OrderState::default();
        let mut pg_state = spyres_adipls::SignwPgState::default();
        let mut csummm = spyres_adipls::Csummm::zeroed();
        let mut slog = Vec::new();
        let mut rot = spyres_adipls::RotDat::default();
        let cprcns = spyres_adipls::Cprcns::default();
        let mut ctx = spyres_adipls::SolverContext {
            rhs: &mut rhs,
            rot: &mut rot,
            bcs: &mut bcs,
            cincnt: &mut cincnt,
            csexpc: &mut csexpc,
            cnrkbc: &mut cnrkbc,
            cprcns: &cprcns,
            kdgbcs: &mut kdgbcs,
            setbcs_saved: &mut setbcs_saved,
            cgrav: spyres_const::STANDARD_CGRAV,
            order_state: &mut order_state,
            sigsol_state: &mut sigsol_state,
            nrkint_state: &mut nrkint_state,
            xlmult_cache: &mut xcache,
            signw_pg_state: &mut pg_state,
            csummm: &mut csummm,
            iordtr: 0,
            npout: 0,
            status_log: &mut slog,
        };
        let (mut det, mut ddsol) = (0.0_f64, 7.0_f64);
        let mut ds1 = [0.0_f64; 16];
        let (mut iord, mut icry) = (0_i32, 0_i32);
        shtint(
            &x, &mut y, IY, 1, nibc, NN, 4, nd, ny, 1, ii, ig, 7, 1, &mut det,
            &mut ddsol, &mut ds1, &mut iord, &mut icry, &aa, &mut ctx,
        )
        .unwrap();
        let sht = &all[k..].iter().find(|(t, _)| t == "SHT").unwrap().1;
        let shy = &all[k..].iter().find(|(t, _)| t == "SHY").unwrap().1;
        let mut got = vec![det, ddsol, f64::from(iord), f64::from(icry)];
        got.extend_from_slice(&ds1);
        same(&format!("shtint {nsht} scalars"), &got, sht);
        same(&format!("shtint {nsht} y"), &y, shy);
        nsht += 1;
    }
    assert_eq!(nsht, 9);
}

#[test]
fn signew_summary_file_modes_match_mesa_libadipls_bit_for_bit() {
    let recs = records();
    let mut stream = FrqStream::default();
    for (t, v) in recs.iter().filter(|(t, _)| t == "SREC") {
        assert_eq!(t, "SREC");
        stream.records.push(FrqRecord::Doubles(v.clone()));
    }
    assert_eq!(stream.records.len(), 8);
    let calls: Vec<&Vec<f64>> = recs
        .iter()
        .filter(|(t, _)| t == "SCALL")
        .map(|(_, v)| v)
        .collect();
    let outs: Vec<&Vec<f64>> = recs
        .iter()
        .filter(|(t, _)| t == "SOUT")
        .map(|(_, v)| v)
        .collect();
    assert_eq!(calls.len(), 28);
    assert_eq!(outs.len(), 28);
    let mut st = SignewState::default();
    let mut iordtr = -99_i64;
    for (k, (c, o)) in calls.iter().zip(outs.iter()).enumerate() {
        let cm = SignewCommon {
            epsprc: 1.0e-13,
            epsofl: 1.0 / 1.0e-37_f64,
            cgrav: 6.674_28e-8,
            data1: 1.989e33,
            data2: 6.957e10,
            eltrw: (c[10], c[11]),
            sgtrw: (c[8], c[9]),
        };
        let mut el = c[7];
        let out = signew_full(
            c[0] as i32,
            c[1] as i32,
            c[2] as i32,
            c[3] as i64,
            c[4],
            c[5],
            c[6] as i64,
            &mut el,
            &cm,
            &mut st,
            &mut stream,
            &mut iordtr,
        )
        .unwrap();
        let sig = if out.icry == 1 { out.sig.unwrap() } else { 0.0 };
        let got = [sig, f64::from(out.icry), el, iordtr as f64];
        same(&format!("signew call {}", k + 1), &got, o);
    }
}

#[test]
fn order_matches_mesa_libadipls_bit_for_bit() {
    let recs = records();
    let of = |tag: &str| -> Vec<&Vec<f64>> {
        recs.iter()
            .filter(|(t, _)| t == tag)
            .map(|(_, v)| v)
            .collect()
    };
    let (xs, ys, ps, rs) = (of("OX"), of("OY"), of("OP"), of("OR"));
    assert_eq!(xs.len(), 22);
    let mut st = OrderState::default();
    let aa = AmdlAa::new_unset(41);
    for k in 0..xs.len() {
        let p = ps[k];
        let mut data = [0.0_f64; 8];
        data[6] = 0.0;
        let mut iord = 7_i32;
        order(
            xs[k],
            ys[k],
            &data,
            &aa,
            p[0],
            p[1],
            p[2] as i32,
            p[3] as i32,
            8,
            &mut iord,
            p[4] as usize,
            p[5] as usize,
            p[6] as i32,
            p[7] as i32,
            &mut st,
            p[8],
            6.674_28e-8,
        )
        .unwrap();
        same(&format!("order call {}", k + 1), &[f64::from(iord)], rs[k]);
    }
}

#[test]
fn mchcff_matches_mesa_libadipls_bit_for_bit() {
    let recs = records();
    let of = |tag: &str| -> Vec<&Vec<f64>> {
        recs.iter()
            .filter(|(t, _)| t == tag)
            .map(|(_, v)| v)
            .collect()
    };
    let (ins, cis, outs) = (of("MIN"), of("MCI"), of("MOUT"));
    assert_eq!(ins.len(), 36);
    assert_eq!(cis.len(), 36);
    assert_eq!(outs.len(), 36);
    for k in 0..ins.len() {
        let mut ds = [0.0_f64; 16];
        ds.copy_from_slice(ins[k]);
        let mut c = [0.37_f64; 4];
        let mut is = cis[k][0] as i32;
        let mut js = cis[k][1] as i32;
        let mut err = -7.0_f64;
        mchcff(&ds, &mut c, &mut is, &mut js, cis[k][2] as i32, &mut err)
            .unwrap();
        let got = [c[0], c[1], c[2], c[3], f64::from(is), f64::from(js), err];
        same(&format!("mchcff case {}", k + 1), &got, outs[k]);
        if cis[k][2] as i32 == 0 {
            // `mchcf1` called directly gives the same coefficients.
            let mut c1 = [0.37_f64; 4];
            let e1 =
                mchcf1(&ds, &mut c1, cis[k][0] as usize, cis[k][1] as usize);
            same(
                &format!("mchcf1 case {}", k + 1),
                &[c1[0], c1[1], c1[2], c1[3], e1],
                &[outs[k][0], outs[k][1], outs[k][2], outs[k][3], outs[k][6]],
            );
        }
    }
}

#[test]
fn stevft_matches_mesa_libadipls_bit_for_bit() {
    let recs = records();
    let of = |tag: &str| -> Vec<&Vec<f64>> {
        recs.iter()
            .filter(|(t, _)| t == tag)
            .map(|(_, v)| v)
            .collect()
    };
    let (txs, tins, taas, touts) = (of("TX"), of("TIN"), of("TAA"), of("TOUT"));
    assert_eq!(txs.len(), 30);
    assert_eq!(tins.len(), 30);
    assert_eq!(taas.len(), 30);
    assert_eq!(touts.len(), 30);
    let input =
        parse_adipls_pruned_in(crate::core_171::BASE_PRUNED_IN).unwrap();
    for k in 0..txs.len() {
        let p = tins[k];
        let nn = p[0] as usize;
        let mut aa = AmdlAa::new_unset(nn);
        for row in [1_usize, 2, 4] {
            let v: Vec<f64> =
                (0..nn).map(|n| taas[k][n * 10 + row - 1]).collect();
            aa.set_row(row, v).unwrap();
        }
        let mut cincnt = Cincnt::from_input(&input);
        cincnt.xmnevn = p[6];
        cincnt.xfit = p[7];
        cincnt.irsevn = p[8] as i32;
        let rhs = RhsDat {
            el: 0.0,
            ell: p[9],
            alb: 0.0,
            els: 0.0,
            el1: 0.0,
            sig: p[10],
            anres: 0.0,
            perfac: 0.0,
            data: [0.0; 8],
        };
        let mut nfit = p[2] as usize;
        let mut nev1 = 3_i64;
        let mut xfit1 = 0.0_f64;
        stevft(
            txs[k],
            nn,
            p[1] as usize,
            &mut nfit,
            p[3] as usize,
            p[4] != 0.0,
            p[5] != 0.0,
            &mut nev1,
            &mut xfit1,
            &aa,
            &rhs,
            &cincnt,
        )
        .unwrap();
        same(
            &format!("stevft case {}", k + 1),
            &[nev1 as f64, nfit as f64, xfit1],
            touts[k],
        );
    }
}
