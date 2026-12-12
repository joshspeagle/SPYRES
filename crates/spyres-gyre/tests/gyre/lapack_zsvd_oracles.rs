// SPDX-License-Identifier: GPL-3.0-only
//! Bit-for-bit replay of the `ZGESVD` port and the LAPACK routines ported
//! with it against the MESA SDK `x86_64-linux-26.6.1` crmath-slot liblapack
//! (`tests/data/mesa_26_4_1_gyre_lapack_zsvd_oracles.tsv`, produced by
//! `benchmarks/fortran_mesa/gyre_lapack_zsvd_oracles/gen_gyre_lapack_zsvd_oracles.f90`).
//!
//! The generator writes no inputs: each record reseeds a 64-bit xorshift
//! generator with `SEED0 + 7919 * id` and draws its inputs in a documented
//! order, which this test repeats. Outputs are IEEE-754 words; an array of
//! more than 64 words is one rotate-and-xor hash word over all its words,
//! recomputed here from the port's output. Every word is compared on all
//! 64 bits, and every record of the file is replayed.
//!
//! Records: `ZGESVD` for every `JOBU`/`JOBVT` pair, paths 1-10 and 1t-10t,
//! workspace sizes on both sides of each variant threshold, blocked sizes
//! (`min(m, n) > 128`), `ZLASCL` scaling of tiny and huge `A`, `A = 0` and
//! a quick return; `DLASQ1` (and through it `DLASQ2`-`DLASQ6`), `DLASRT`,
//! `ZLANGE` (all norms, `ZLASSQ` scaling ranges), `ZLASR` (all
//! side/pivot/direction triples), `ZGEBRD` (upper and lower bidiagonal,
//! blocked and unblocked), `ZGEQRF`+`ZUNGQR`, `ZGELQF`+`ZUNGLQ`, `ZUNMQR` and
//! `ZUNMLQ` (all sides and transposes, blocked and unblocked), `ZLARFT` and
//! `ZLARFB` (all variants) and `ZGEMM` (all transposes).

#![allow(
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::many_single_char_names
)]

use std::path::PathBuf;

use spyres_gyre::fcomplex::Cplx;
use spyres_gyre::lapack::dlasq::{dlasq1, dlasrt};
use spyres_gyre::lapack::zaux::{zlange, zlasr};
use spyres_gyre::lapack::zblas::zgemm;
use spyres_gyre::lapack::zgesvd::zgesvd_full;
use spyres_gyre::lapack::zqr::{
    zgelqf, zgeqrf, zlarfb, zlarft, zunmlq, zunmqr,
};
use spyres_gyre::lapack::zsvd::{zgebrd, zunglq, zungqr};

const SEED0: u64 = 88_172_645_463_325_252;

/// The generator's `rnd()` stream for one record.
struct Rng(u64);

impl Rng {
    fn new(id: u64) -> Self {
        Self(SEED0 + 7919 * id)
    }

    fn rnd(&mut self) -> f64 {
        let mut s = self.0;
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        self.0 = s;
        // REAL(SHIFTR(state, 11)) * 2**-53 * 2 - 1
        ((s >> 11) as f64) * f64::from_bits(0x3CA0_0000_0000_0000) * 2.0 - 1.0
    }

    fn reals(&mut self, n: usize) -> Vec<f64> {
        (0..n).map(|_| self.rnd()).collect()
    }

    fn cplxs(&mut self, n: usize) -> Vec<Cplx> {
        (0..n)
            .map(|_| {
                let re = self.rnd();
                let im = self.rnd();
                Cplx::new(re, im)
            })
            .collect()
    }
}

/// `SCALE(1._RD, e)`: `2**e`, normal or subnormal.
fn pow2(e: i32) -> f64 {
    if e >= -1022 {
        f64::from_bits(((1023 + e) as u64) << 52)
    } else {
        f64::from_bits(1_u64 << (e + 1074))
    }
}

/// The generator's output words for a real array.
fn words_r(x: &[f64]) -> Vec<u64> {
    if x.len() <= 64 {
        return x.iter().map(|v| v.to_bits()).collect();
    }
    let mut h: u64 = 0;
    for (k, v) in x.iter().enumerate() {
        h = (h ^ v.to_bits().rotate_left((k % 61 + 1) as u32)).rotate_left(13);
    }
    vec![h]
}

fn words_c(z: &[Cplx]) -> Vec<u64> {
    let r: Vec<f64> = z.iter().flat_map(|c| [c.re, c.im]).collect();
    words_r(&r)
}

fn word_i(i: i64) -> u64 {
    i as u64
}

struct Rec {
    name: String,
    id: u64,
    params: Vec<String>,
    want: Vec<u64>,
}

fn records() -> Vec<Rec> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/mesa_26_4_1_gyre_lapack_zsvd_oracles.tsv");
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    text.lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .map(|l| {
            let f: Vec<&str> = l.split('\t').collect();
            assert_eq!(f.len(), 4, "record {l}");
            Rec {
                name: f[0].to_string(),
                id: f[1].parse().unwrap(),
                params: f[2].split_whitespace().map(str::to_string).collect(),
                want: f[3]
                    .split_whitespace()
                    .map(|w| u64::from_str_radix(w, 16).unwrap())
                    .collect(),
            }
        })
        .collect()
}

fn p_u(r: &Rec, i: usize) -> usize {
    r.params[i].parse().unwrap()
}

fn p_i(r: &Rec, i: usize) -> i32 {
    r.params[i].parse().unwrap()
}

fn p_c(r: &Rec, i: usize) -> u8 {
    r.params[i].as_bytes()[0]
}

fn p_l(r: &Rec, i: usize) -> bool {
    r.params[i] == "T"
}

/// Replays the records named `name` that `select` accepts; panics listing
/// the mismatches. Returns the number replayed.
fn replay(
    name: &str,
    select: impl Fn(&Rec) -> bool,
    run: impl Fn(&Rec) -> Vec<u64>,
) -> usize {
    let recs: Vec<Rec> = records()
        .into_iter()
        .filter(|r| r.name == name && select(r))
        .collect();
    assert!(!recs.is_empty(), "no {name} records");
    let mut bad = Vec::new();
    for r in &recs {
        let got = run(r);
        if got != r.want {
            let at = got
                .iter()
                .zip(&r.want)
                .position(|(g, w)| g != w)
                .unwrap_or(got.len().min(r.want.len()));
            bad.push(format!(
                "{name} id {} [{}]: word {at} of {} (got {:?}, want {:?})",
                r.id,
                r.params.join(" "),
                r.want.len(),
                got.get(at).map(|w| format!("{w:016X}")),
                r.want.get(at).map(|w| format!("{w:016X}")),
            ));
        }
    }
    assert!(
        bad.is_empty(),
        "{} of {} {name} records differ:\n{}",
        bad.len(),
        recs.len(),
        bad.iter().take(20).cloned().collect::<Vec<_>>().join("\n")
    );
    recs.len()
}

fn run_zgesvd(r: &Rec) -> Vec<u64> {
    let (jobu, jobvt) = (p_c(r, 0), p_c(r, 1));
    let (m, n, lda, ldu, ldvt, lwork) = (
        p_u(r, 2),
        p_u(r, 3),
        p_u(r, 4),
        p_u(r, 5),
        p_u(r, 6),
        p_u(r, 7),
    );
    let (sexp, zero) = (p_i(r, 8), p_l(r, 9));
    let mn = m.min(n);
    let mut g = Rng::new(r.id);
    let mut a = g.cplxs(lda * n.max(1));
    if zero {
        a.fill(Cplx::new(0.0, 0.0));
    }
    if sexp != 0 {
        let f = pow2(sexp);
        for z in &mut a {
            *z = Cplx::new(z.re * f, z.im * f);
        }
    }
    let mut u: Vec<Cplx> = (1..=ldu * m.max(1))
        .map(|k| Cplx::new(k as f64, -(k as f64)))
        .collect();
    let mut vt: Vec<Cplx> = (1..=ldvt * n.max(1))
        .map(|k| Cplx::new(-(k as f64), k as f64))
        .collect();
    let mut s: Vec<f64> = (1..=mn.max(1)).map(|k| -(k as f64)).collect();
    let mut rwork = vec![0.0; (5 * mn).max(1)];
    let res = zgesvd_full(
        jobu, jobvt, m, n, &mut a, lda, &mut s, &mut u, ldu, &mut vt, ldvt,
        lwork, &mut rwork,
    )
    .unwrap_or_else(|e| panic!("ZGESVD id {}: {e:?}", r.id));
    let mut w = vec![word_i(res.info as i64), res.work1.to_bits()];
    w.extend(words_r(&s[..mn]));
    w.extend(words_c(&a));
    w.extend(words_c(&u));
    w.extend(words_c(&vt));
    w
}

#[test]
fn zgesvd_small_shapes_match_mesa_sdk_bit_for_bit() {
    let k = replay("ZGESVD", |r| p_u(r, 2).max(p_u(r, 3)) < 100, run_zgesvd);
    assert!(k > 400, "{k} records");
}

#[test]
fn zgesvd_blocked_tall_300x130_matches_mesa_sdk_bit_for_bit() {
    replay("ZGESVD", |r| p_u(r, 2) == 300, run_zgesvd);
}

#[test]
fn zgesvd_blocked_wide_130x300_matches_mesa_sdk_bit_for_bit() {
    replay("ZGESVD", |r| p_u(r, 3) == 300, run_zgesvd);
}

#[test]
fn zgesvd_blocked_path_10_and_10t_match_mesa_sdk_bit_for_bit() {
    replay("ZGESVD", |r| p_u(r, 2).max(p_u(r, 3)) == 150, run_zgesvd);
}

#[test]
fn dlasq1_singular_values_of_bidiagonals_match_mesa_sdk_bit_for_bit() {
    replay(
        "DLASQ1",
        |_| true,
        |r| {
            let (n, kind) = (p_u(r, 0), p_u(r, 1));
            let mut g = Rng::new(r.id);
            let mut d = g.reals(n);
            let mut e = g.reals(n);
            match kind {
                1 => e.fill(0.0),
                2 => {
                    if n >= 2 {
                        d[1] = 0.0;
                    }
                    if n >= 4 {
                        d[3] = 0.0;
                    }
                }
                3 => {
                    for k in 1..=n {
                        let f = pow2(-(k as i32));
                        d[k - 1] *= f;
                        e[k - 1] *= f;
                    }
                }
                4 => {
                    d.fill(1.0);
                    for x in &mut e {
                        *x *= 1.0e-20;
                    }
                }
                _ => {}
            }
            let mut work = vec![0.0; 4 * n];
            let info = dlasq1(n, &mut d, &mut e, &mut work).unwrap();
            let mut w = vec![word_i(i64::from(info))];
            w.extend(words_r(&d));
            w.extend(words_r(&e));
            w
        },
    );
}

#[test]
fn dlasrt_sorts_match_mesa_sdk_bit_for_bit() {
    replay(
        "DLASRT",
        |_| true,
        |r| {
            let (id, n) = (p_c(r, 0), p_u(r, 1));
            let mut g = Rng::new(r.id);
            let mut d: Vec<f64> =
                g.reals(n).into_iter().map(|x| (10.0 * x).trunc()).collect();
            dlasrt(id, n, &mut d).unwrap();
            let mut w = vec![word_i(0)];
            w.extend(words_r(&d));
            w
        },
    );
}

#[test]
fn zlange_all_norms_match_mesa_sdk_bit_for_bit() {
    replay(
        "ZLANGE",
        |_| true,
        |r| {
            let (norm, m, n, sa, sb) =
                (p_c(r, 0), p_u(r, 1), p_u(r, 2), p_i(r, 3), p_i(r, 4));
            let lda = m + 2;
            let mut g = Rng::new(r.id);
            let mut a = g.cplxs(lda * n);
            for (k, z) in a.iter_mut().enumerate() {
                let f = if k % 2 == 0 { pow2(sa) } else { pow2(sb) };
                *z = Cplx::new(z.re * f, z.im * f);
            }
            vec![zlange(norm, m, n, &a, lda).unwrap().to_bits()]
        },
    );
}

#[test]
fn zlasr_all_pivots_and_directions_match_mesa_sdk_bit_for_bit() {
    replay(
        "ZLASR",
        |_| true,
        |r| {
            let (side, pivot, direct, m, n) =
                (p_c(r, 0), p_c(r, 1), p_c(r, 2), p_u(r, 3), p_u(r, 4));
            let len = if side == b'L' { m - 1 } else { n - 1 };
            let mut g = Rng::new(r.id);
            let c = g.reals(len);
            let s = g.reals(len);
            let mut a = g.cplxs((m + 1) * n);
            zlasr(side, pivot, direct, m, n, &c, &s, &mut a, m + 1).unwrap();
            words_c(&a)
        },
    );
}

#[test]
fn zgebrd_blocked_and_lower_bidiagonal_match_mesa_sdk_bit_for_bit() {
    replay(
        "ZGEBRD",
        |_| true,
        |r| {
            let (m, n, lw) = (p_u(r, 0), p_u(r, 1), p_u(r, 2));
            let mn = m.min(n);
            let mut g = Rng::new(r.id);
            let mut a = g.cplxs((m + 1) * n);
            let z = Cplx::new(0.0, 0.0);
            let (mut tq, mut tp) = (vec![z; mn], vec![z; mn]);
            let (mut d, mut e) = (vec![0.0; mn], vec![0.0; mn]);
            zgebrd(m, n, &mut a, m + 1, &mut d, &mut e, &mut tq, &mut tp, lw)
                .unwrap();
            let mut w = vec![word_i(0)];
            w.extend(words_c(&a));
            w.extend(words_r(&d));
            w.extend(words_r(&e[..mn - 1]));
            w.extend(words_c(&tq));
            w.extend(words_c(&tp));
            w
        },
    );
}

#[test]
fn zgeqrf_zungqr_and_zgelqf_zunglq_match_mesa_sdk_bit_for_bit() {
    replay(
        "ZQR",
        |_| true,
        |r| {
            let (lq, m, n, k, lwf, lwg) = (
                p_l(r, 0),
                p_u(r, 1),
                p_u(r, 2),
                p_u(r, 3),
                p_u(r, 4),
                p_u(r, 5),
            );
            let mut g = Rng::new(r.id);
            let mut a = g.cplxs((m + 1) * n);
            let mut tau = vec![Cplx::new(0.0, 0.0); m.min(n)];
            if lq {
                zgelqf(m, n, &mut a, m + 1, &mut tau, lwf).unwrap();
            } else {
                zgeqrf(m, n, &mut a, m + 1, &mut tau, lwf).unwrap();
            }
            let mut w = vec![word_i(0)];
            w.extend(words_c(&a));
            w.extend(words_c(&tau));
            if lq {
                zunglq(m, n, k, &mut a, m + 1, &tau, lwg).unwrap();
            } else {
                zungqr(m, n, k, &mut a, m + 1, &tau, lwg).unwrap();
            }
            w.push(word_i(0));
            w.extend(words_c(&a));
            w
        },
    );
}

#[test]
fn zunmqr_and_zunmlq_all_sides_and_transposes_match_mesa_sdk_bit_for_bit() {
    replay(
        "ZUNM",
        |_| true,
        |r| {
            let (lq, side, trans) = (p_l(r, 0), p_c(r, 1), p_c(r, 2));
            let (m, n, k, lwork) = (p_u(r, 3), p_u(r, 4), p_u(r, 5), p_u(r, 6));
            let nq = if side == b'L' { m } else { n };
            let lwf = lwork.max(64 * nq.max(k)).max(1);
            let mut g = Rng::new(r.id);
            let mut tau = vec![Cplx::new(0.0, 0.0); k];
            let (mut a, lda) = if lq {
                let lda = k + 1;
                let mut a = g.cplxs(lda * nq);
                zgelqf(k, nq, &mut a, lda, &mut tau, lwf).unwrap();
                (a, lda)
            } else {
                let lda = nq + 1;
                let mut a = g.cplxs(lda * k);
                zgeqrf(nq, k, &mut a, lda, &mut tau, lwf).unwrap();
                (a, lda)
            };
            let mut c = g.cplxs((m + 1) * n);
            if lq {
                zunmlq(
                    side,
                    trans,
                    m,
                    n,
                    k,
                    &mut a,
                    lda,
                    &tau,
                    &mut c,
                    m + 1,
                    lwork,
                )
                .unwrap();
            } else {
                zunmqr(
                    side,
                    trans,
                    m,
                    n,
                    k,
                    &mut a,
                    lda,
                    &tau,
                    &mut c,
                    m + 1,
                    lwork,
                )
                .unwrap();
            }
            let mut w = vec![word_i(0)];
            w.extend(words_c(&c));
            w
        },
    );
}

#[test]
fn zlarft_all_variants_match_mesa_sdk_bit_for_bit() {
    replay(
        "ZLARFT",
        |_| true,
        |r| {
            let (direct, storev, n, k) =
                (p_c(r, 0), p_c(r, 1), p_u(r, 2), p_u(r, 3));
            let mut g = Rng::new(r.id);
            let (v, ldv) = if storev == b'C' {
                (g.cplxs((n + 1) * k), n + 1)
            } else {
                (g.cplxs((k + 1) * n), k + 1)
            };
            let mut tau = g.cplxs(k);
            tau[1] = Cplx::new(0.0, 0.0);
            let mut t = g.cplxs((k + 1) * k);
            zlarft(direct, storev, n, k, &v, ldv, &tau, &mut t, k + 1).unwrap();
            words_c(&t)
        },
    );
}

#[test]
fn zlarfb_all_variants_match_mesa_sdk_bit_for_bit() {
    replay(
        "ZLARFB",
        |_| true,
        |r| {
            let (side, trans, direct, storev) =
                (p_c(r, 0), p_c(r, 1), p_c(r, 2), p_c(r, 3));
            let (m, n, k) = (p_u(r, 4), p_u(r, 5), p_u(r, 6));
            let nv = if side == b'L' { m } else { n };
            let mut g = Rng::new(r.id);
            let (v, ldv) = if storev == b'C' {
                (g.cplxs((nv + 1) * k), nv + 1)
            } else {
                (g.cplxs((k + 1) * nv), k + 1)
            };
            let t = g.cplxs((k + 1) * k);
            let mut c = g.cplxs((m + 1) * n);
            let mut work = vec![Cplx::new(0.0, 0.0); 9 * k];
            zlarfb(
                side,
                trans,
                direct,
                storev,
                m,
                n,
                k,
                &v,
                ldv,
                &t,
                k + 1,
                &mut c,
                m + 1,
                &mut work,
                9,
            )
            .unwrap();
            words_c(&c)
        },
    );
}

#[test]
fn zgemm_all_transposes_match_mesa_sdk_bit_for_bit() {
    replay(
        "ZGEMM",
        |_| true,
        |r| {
            let (ta, tb, kd) = (p_c(r, 0), p_c(r, 1), p_u(r, 2));
            let (m, n, k) = (5, 4, 6);
            let mut g = Rng::new(r.id);
            let mut alpha = g.cplxs(1)[0];
            let mut beta = g.cplxs(1)[0];
            match kd {
                1 => beta = Cplx::new(0.0, 0.0),
                2 => alpha = Cplx::new(0.0, 0.0),
                3 => beta = Cplx::new(1.0, 0.0),
                _ => {}
            }
            let (ar, ac) = if ta == b'N' { (m, k) } else { (k, m) };
            let (br, bc) = if tb == b'N' { (k, n) } else { (n, k) };
            let a = g.cplxs((ar + 1) * ac);
            let b = g.cplxs((br + 1) * bc);
            let mut c = g.cplxs((m + 1) * n);
            zgemm(
                ta,
                tb,
                m,
                n,
                k,
                alpha,
                &a,
                ar + 1,
                &b,
                br + 1,
                beta,
                &mut c,
                m + 1,
            )
            .unwrap();
            words_c(&c)
        },
    );
}

#[test]
fn every_oracle_record_is_replayed_by_a_test() {
    let known = [
        "ZGESVD", "DLASQ1", "DLASRT", "ZLANGE", "ZLASR", "ZGEBRD", "ZQR",
        "ZUNM", "ZLARFT", "ZLARFB", "ZGEMM",
    ];
    let recs = records();
    for r in &recs {
        assert!(
            known.contains(&r.name.as_str()),
            "unreplayed record {}",
            r.name
        );
        if r.name == "ZGESVD" {
            let (m, n) = (p_u(r, 2), p_u(r, 3));
            assert!(
                m.max(n) < 100 || m == 300 || n == 300 || m.max(n) == 150,
                "{m} {n}"
            );
        }
    }
    let ids: Vec<u64> = recs.iter().map(|r| r.id).collect();
    assert_eq!(ids, (1..=recs.len() as u64).collect::<Vec<_>>());
}
