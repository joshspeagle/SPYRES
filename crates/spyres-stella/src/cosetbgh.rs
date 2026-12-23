#![allow(clippy::excessive_precision, clippy::missing_panics_doc)]
// SPDX-License-Identifier: GPL-3.0-or-later
//! BDF/Adams coefficient selection and history rescaling from
//! `stella/strad/cosetbgh.f:1-210` (`#172`).

use crate::error::StellaError;
use crate::strad_state::StradState;

/// `PERST(12, 2, 3)` stored column-major (`cosetbgh.f:6-9`).
const PERST: [[[f64; 12]; 2]; 3] = [
    [
        [
            1.0, 1.0, 2.0, 1.0, 0.3158, 0.07407, 0.01391, 2.182e-3, 2.945e-4,
            3.492e-5, 3.692e-6, 3.524e-7,
        ],
        [
            1.0,
            1.0,
            0.5,
            0.166_666_67,
            0.041_666_667,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
        ],
    ],
    [
        [
            2.0, 12.0, 24.0, 37.89, 53.33, 70.08, 87.97, 106.9, 126.7, 147.4,
            168.8, 191.0,
        ],
        [
            2.0,
            4.5,
            7.333_333_3,
            10.416_667,
            13.7,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
        ],
    ],
    [
        [
            12.0, 24.0, 37.89, 53.33, 70.08, 87.97, 106.9, 126.7, 147.4, 168.8,
            191.0, 1.0,
        ],
        [
            3.0,
            6.0,
            9.166_666_7,
            12.5,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
        ],
    ],
];

/// Port of `SUBROUTINE COSET(METH, NQ, EL, TQ, MAXORD, IDOUB)`
/// (`stella/strad/cosetbgh.f:1-193`).
///
/// Matches the upstream literals and control flow, including leaving untouched
/// `EL` / `TQ` slots at their caller-provided values.
///
/// # Errors
/// Returns [`StellaError::UpstreamOutOfBounds`] if `meth == 3` accesses `hnt`
/// outside `1..=7` or `el` outside `1..=13`, or if `nq` is out of range for
/// `PERST` (`1..=12` for `meth` 1 or 2).
#[allow(clippy::too_many_lines)]
pub fn coset(
    hnt: &[f64; 7],
    meth: i32,
    nq: i32,
    el: &mut [f64; 13],
    tq: &mut [f64; 4],
    maxord: i32,
    idoub: i32,
) -> Result<(), StellaError> {
    match meth {
        1 => {
            if !(1..=12).contains(&nq) {
                return Err(StellaError::UpstreamOutOfBounds {
                    routine: "coset",
                    index: i64::from(nq),
                    issue: "#1759",
                    detail: "PERST(NQ, 1, K) requires 1 <= NQ <= 12 (cosetbgh.f:13,118)".to_string(),
                });
            }
            match nq {
                1 => {
                    el[0] = 1.0;
                }
                2 => {
                    el[0] = 5.0e-1;
                    el[2] = 5.0e-1;
                }
                3 => {
                    el[0] = 4.166_666_666_666_667e-01;
                    el[2] = 7.5e-1;
                    el[3] = 1.666_666_666_666_667e-01;
                }
                4 => {
                    el[0] = 3.75e-1;
                    el[2] = 9.166_666_666_666_667e-01;
                    el[3] = 3.333_333_333_333_333e-01;
                    el[4] = 4.166_666_666_666_667e-02;
                }
                5 => {
                    el[0] = 3.486_111_111_111_111e-01;
                    el[2] = 1.041_666_666_666_667e0;
                    el[3] = 4.861_111_111_111_111e-01;
                    el[4] = 1.041_666_666_666_667e-01;
                    el[5] = 8.333_333_333_333_333e-03;
                }
                6 => {
                    el[0] = 3.298_611_111_111_11e-01;
                    el[2] = 1.141_666_666_666_667e0;
                    el[3] = 6.25e-1;
                    el[4] = 1.770_833_333_333_333e-01;
                    el[5] = 2.5e-2;
                    el[6] = 1.388_888_888_888_889e-03;
                }
                7 => {
                    el[0] = 3.155_919_312_169_312e-01;
                    el[2] = 1.225e0;
                    el[3] = 7.518_518_518_518_518e-01;
                    el[4] = 2.552_083_333_333_333e-01;
                    el[5] = 4.861_111_111_111_111e-02;
                    el[6] = 4.861_111_111_111_111e-03;
                    el[7] = 1.984_126_984_126_984e-04;
                }
                8 => {
                    el[0] = 3.042_245_370_370_370e-01;
                    el[2] = 1.296_428_571_428_571e0;
                    el[3] = 8.685_185_185_185_185e-01;
                    el[4] = 3.357_638_888_888_889e-01;
                    el[5] = 7.777_777_777_777_778e-02;
                    el[6] = 1.064_814_814_814_815e-02;
                    el[7] = 7.936_507_936_507_937e-04;
                    el[8] = 2.480_158_730_158_73e-05;
                }
                9 => {
                    el[0] = 2.948_680_004_409_171e-01;
                    el[2] = 1.358_928_571_428_571e0;
                    el[3] = 9.765_542_328_042_328e-01;
                    el[4] = 4.171_875e-1;
                    el[5] = 1.113_541_666_666_667e-01;
                    el[6] = 1.875e-2;
                    el[7] = 1.934_523_809_523_810e-03;
                    el[8] = 1.116_071_428_571_429e-04;
                    el[9] = 2.755_731_922_398_589e-06;
                }
                10 => {
                    el[0] = 2.869_754_464_285_714e-01;
                    el[2] = 1.414_484_126_984_127e0;
                    el[3] = 1.077_215_608_465_608e0;
                    el[4] = 4.985_670_194_003_527e-01;
                    el[5] = 0.148_437_5e0;
                    el[6] = 2.906_057_098_765_432e-02;
                    el[7] = 3.720_238_095_238_095e-03;
                    el[8] = 2.996_858_465_608_466e-04;
                    el[9] = 1.377_865_961_199_295e-05;
                    el[10] = 2.755_731_922_398_589e-07;
                }
                11 => {
                    el[0] = 2.801_895_964_439_367e-01;
                    el[2] = 1.464_484_126_984_127e0;
                    el[3] = 1.171_514_550_264_550e0;
                    el[4] = 5.793_581_900_352_734e-01;
                    el[5] = 1.883_228_615_520_282e-01;
                    el[6] = 4.143_036_265_432_099e-02;
                    el[7] = 6.211_144_179_894_180e-03;
                    el[8] = 6.252_066_798_941_799e-04;
                    el[9] = 4.041_740_152_851_264e-05;
                    el[10] = 1.515_652_557_319_224e-06;
                    el[11] = 2.505_210_838_544_172e-08;
                }
                12 => {
                    el[0] = 2.742_655_400_315_991e-01;
                    el[2] = 1.509_938_672_438_672e0;
                    el[3] = 1.260_271_164_021_164e0;
                    el[4] = 6.592_341_820_987_654e-01;
                    el[5] = 2.304_580_026_455_026e-01;
                    el[6] = 5.569_724_610_523_222e-02;
                    el[7] = 9.439_484_126_984_127e-03;
                    el[8] = 1.119_274_966_931_217e-03;
                    el[9] = 9.093_915_343_915_344e-05;
                    el[10] = 4.822_530_864_197_531e-06;
                    el[11] = 1.503_126_503_126_503e-07;
                    el[12] = 2.087_675_698_786_810e-09;
                }
                _ => unreachable!(),
            }
            let nq_idx = usize::try_from(nq - 1).expect("checked 1..=12");
            for k in 0..3 {
                tq[k] = PERST[k][0][nq_idx];
            }
        }
        2 => {
            if !(1..=12).contains(&nq) {
                return Err(StellaError::UpstreamOutOfBounds {
                    routine: "coset",
                    index: i64::from(nq),
                    issue: "#1759",
                    detail: "PERST(NQ, 2, K) requires 1 <= NQ <= 12 (cosetbgh.f:122,150)".to_string(),
                });
            }
            match nq {
                1 => {
                    el[0] = 1.0;
                }
                2 => {
                    el[0] = 6.666_666_666_666_667e-01;
                    el[2] = 3.333_333_333_333_333e-01;
                }
                3 => {
                    el[0] = 5.454_545_454_545_455e-01;
                    el[2] = el[0];
                    el[3] = 9.090_909_090_909_091e-02;
                }
                4 => {
                    el[0] = 0.48e0;
                    el[2] = 0.7e0;
                    el[3] = 0.2e0;
                    el[4] = 2.0e-2;
                }
                5 => {
                    el[0] = 4.379_562_043_795_620e-01;
                    el[2] = 8.211_678_832_116_788e-01;
                    el[3] = 3.102_189_781_021_898e-01;
                    el[4] = 5.474_452_554_744_526e-02;
                    el[5] = 3.649_635_036_496_350e-03;
                }
                _ => {
                    // cosetbgh.f:122-148 computed goto falls through to 09974.
                }
            }
            let nq_idx = usize::try_from(nq - 1).expect("checked 1..=12");
            for k in 0..3 {
                tq[k] = PERST[k][1][nq_idx];
            }
        }
        3 => {
            if nq == 1 {
                el[0] = 1.0;
                for k in 0..2 {
                    tq[k] = PERST[k][0][0];
                }
            } else {
                if !(2..=5).contains(&nq) {
                    return Err(StellaError::UpstreamOutOfBounds {
                        routine: "coset",
                        index: i64::from(nq),
                        issue: "#1759",
                        detail: "METH=3 PC(6)/XX(6)/HNT(7) requires 1 <= NQ <= 5 (cosetbgh.f:160-188)".to_string(),
                    });
                }
                let nq_u = usize::try_from(nq).expect("checked 2..=5");
                let mut pc = [0.0_f64; 6];
                let mut xx = [0.0_f64; 6];
                pc[0] = 1.0;
                xx[0] = 1.0;
                for j in 2..=nq_u {
                    xx[j - 1] = hnt[j - 1] / hnt[0] + 1.0;
                }
                for inq in 1..=nq_u {
                    pc[inq] = 0.0;
                    for ib in 1..=inq {
                        let i = inq + 2 - ib;
                        pc[i - 1] = pc[i - 2] + xx[inq - 1] * pc[i - 1];
                    }
                    pc[0] *= xx[inq - 1];
                }
                for i in 1..=(nq_u + 1) {
                    el[i - 1] = pc[i - 1] / pc[1];
                }
                tq[0] = xx[nq_u - 1] / pc[0];
                tq[1] = (xx[nq_u - 1] + 1.0) / el[0];
            }
            if idoub == 1 && nq != maxord {
                if !(1..=5).contains(&nq) {
                    return Err(StellaError::UpstreamOutOfBounds {
                        routine: "coset",
                        index: i64::from(nq),
                        issue: "#1759",
                        detail: "METH=3 IDOUB=1 reads HNT(NQ+2) requiring 1 <= NQ <= 5 (cosetbgh.f:186)".to_string(),
                    });
                }
                let nq_u = usize::try_from(nq).expect("checked 1..=5");
                let mut p1 = 1.0_f64;
                let mut p2 = 1.0_f64;
                for i in 2..=nq_u {
                    p1 *= hnt[i - 1] + hnt[0];
                    p2 *= hnt[i];
                }
                let p3 = hnt[0] * p1 * (hnt[nq_u] + hnt[0])
                    / (hnt[1] * p2 * hnt[nq_u + 1]);
                tq[2] = f64::from(nq + 2) / (p3 * el[0]);
            }
        }
        _ => {
            // cosetbgh.f:10-11 falls through to 09996 for METH outside 1..=3.
        }
    }
    el[1] = 1.0;
    tq[3] = 0.5 / f64::from(nq + 2);
    Ok(())
}

/// Port of `SUBROUTINE RESCAL(Y, NYDIM, RH, RMAX, RC, LNQ)`
/// (`stella/strad/cosetbgh.f:194-210`).
///
/// # Errors
/// Returns [`StellaError::UpstreamOutOfBounds`] if `N` is negative, exceeds
/// `nydim`, or `lnq` pushes `Y(I, J)` past `state.y`.
pub fn rescal(
    state: &mut StradState,
    nydim: usize,
    rh: &mut f64,
    rmax: f64,
    rc: &mut f64,
    lnq: i32,
) -> Result<(), StellaError> {
    let abs_h = state.h.abs();
    *rh = (*rh).max(state.hmin / abs_h);
    *rh = (*rh).min(state.hmax / abs_h).min(rmax);
    let n_eq = usize::try_from(state.n_eq).map_err(|_| {
        StellaError::UpstreamOutOfBounds {
            routine: "rescal",
            index: i64::from(state.n_eq),
            issue: "#1759",
            detail: "negative N in RESCAL (cosetbgh.f:203)".to_string(),
        }
    })?;
    if n_eq > nydim {
        return Err(StellaError::UpstreamOutOfBounds {
            routine: "rescal",
            index: i64::from(state.n_eq),
            issue: "#1759",
            detail: format!(
                "N ({n_eq}) exceeds NYDIM ({nydim}) in RESCAL (cosetbgh.f:203)"
            ),
        });
    }
    let mut r1 = 1.0_f64;
    if lnq >= 2 {
        let lnq_u = usize::try_from(lnq).expect("checked >= 2");
        if (lnq_u - 1) * nydim + n_eq > state.y.len() {
            return Err(StellaError::UpstreamOutOfBounds {
                routine: "rescal",
                index: i64::from(lnq),
                issue: "#1759",
                detail:
                    "Y(I, J) exceeds state.y buffer in RESCAL (cosetbgh.f:204)"
                        .to_string(),
            });
        }
        for j in 2..=lnq_u {
            r1 *= *rh;
            let col_off = (j - 1) * nydim;
            for i in 0..n_eq {
                state.y[col_off + i] *= r1;
            }
        }
    }
    state.h *= *rh;
    *rc *= *rh;
    Ok(())
}
