// SPDX-License-Identifier: GPL-3.0-only
//! Bit-for-bit check of the blocked `ZGEHRD` (`ZLAHR2`, `ZLARFB`, `ZLARFT`)
//! and of `ZHSEQR` through the multishift `ZLAQR0` (`ZLAQR1`-`ZLAQR5`,
//! `ZTREXC`, `ZLARTG`, `ZUNMHR`, `ZUNMQR`) against the MESA SDK
//! `x86_64-linux-26.6.1` crmath-slot liblapack
//! (`tests/data/mesa_26_4_1_gyre_lapack_zeig_oracles.tsv`, produced by
//! `benchmarks/fortran_mesa/gyre_lapack_zeig_oracles/gen_gyre_lapack_zeig_oracles.f90`).
//!
//! The generator builds its inputs from a seed with an xorshift generator
//! that is reproduced here bit for bit; each record carries a digest of the
//! inputs, checked first. Vectors (`TAU`, `W`) and `WORK(1)` are compared on
//! all 64 bits, matrices (`A`, `H`, `Z`, `VL`, `VR`) through one digest of
//! the IEEE-754 bits per column, and `INFO` exactly. Every record is read.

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
use spyres_gyre::lapack::ix;
use spyres_gyre::lapack::zeig::{zgeev, zgehrd, zhseqr};

const ZERO: Cplx = Cplx::new(0.0, 0.0);

/// The generator's xorshift sequence (`next_u64`, `rnd_u`, `rnd_c`).
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(2_685_821_657_736_338_717)
    }

    fn rnd_u(&mut self) -> f64 {
        // REAL(SHIFTR(r, 11), RD)*2**(-53)*2 - 1: every step is exact.
        let k = (self.next_u64() >> 11) as f64;
        k * f64::from_bits(0x3CA0_0000_0000_0000) * 2.0 - 1.0
    }

    fn rnd_c(&mut self) -> Cplx {
        let re = self.rnd_u();
        let im = self.rnd_u();
        Cplx::new(re, im)
    }
}

/// `d = IEOR(ISHFTC(d, 7), bits)` over the real and imaginary parts.
fn fold(mut d: u64, z: &[Cplx]) -> u64 {
    for v in z {
        d = d.rotate_left(7) ^ v.re.to_bits();
        d = d.rotate_left(7) ^ v.im.to_bits();
    }
    d
}

fn col_digests(a: &[Cplx], n: usize) -> Vec<u64> {
    (1..=n)
        .map(|j| fold(0, &a[ix(1, j, n)..=ix(n, j, n)]))
        .collect()
}

fn dense(seed: u64, n: usize) -> Vec<Cplx> {
    let mut rng = Rng(seed);
    (0..n * n).map(|_| rng.rnd_c()).collect()
}

/// `2**(-k)`, exact.
fn pow2m(k: usize) -> f64 {
    let mut s = 1.0;
    for _ in 0..k {
        s *= 0.5;
    }
    s
}

/// The generator's `hess` (kinds 1-4); returns `H` and the generator.
fn hess(
    seed: u64,
    kind: usize,
    n: usize,
    ilo: usize,
    ihi: usize,
) -> (Vec<Cplx>, Rng) {
    let mut rng = Rng(seed);
    let mut h = vec![ZERO; n * n];
    if kind == 2 {
        for i in 1..n {
            h[ix(i + 1, i, n)] = Cplx::new(1.0, 0.0);
        }
        h[ix(1, n, n)] = Cplx::new(1.0, 0.0);
    } else {
        for j in 1..=n {
            for i in 1..=(j + 1).min(n) {
                let mut v = rng.rnd_c();
                if kind == 3 {
                    v = v.mul_real(pow2m((i - 1) / 8));
                }
                h[ix(i, j, n)] = v;
            }
        }
        if kind == 4 {
            for i in 1..n {
                if i < ilo || i >= ihi || i == n / 2 {
                    h[ix(i + 1, i, n)] = ZERO;
                }
            }
        }
    }
    (h, rng)
}

fn hexu(s: &str) -> u64 {
    u64::from_str_radix(s, 16).unwrap()
}

fn words(s: &str) -> Vec<u64> {
    s.split(' ').filter(|w| !w.is_empty()).map(hexu).collect()
}

fn bits(z: &[Cplx]) -> Vec<u64> {
    z.iter()
        .flat_map(|v| [v.re.to_bits(), v.im.to_bits()])
        .collect()
}

fn data_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/mesa_26_4_1_gyre_lapack_zeig_oracles.tsv")
}

/// Compare one record; returns a description of the first mismatch.
#[allow(clippy::similar_names)] // JOBVL / JOBVR mirror the ZGEEV arguments.
fn check(sec: &str, params: &[&str], cols: &[&str]) -> Result<(), String> {
    let in_digest = hexu(cols[0]);
    let want_real = words(cols[1]);
    let want_dig = words(cols[2]);
    let want_info: usize = cols[3].trim().parse().unwrap();
    let num = |i: usize| params[i].parse::<i64>().unwrap();
    let (got_in, got_real, got_dig, got_info) = match sec {
        "ZGEHRD" => {
            let (seed, n, ilo, ihi, lwork) = (
                num(0) as u64,
                num(1) as usize,
                num(2) as usize,
                num(3) as usize,
                num(4) as isize,
            );
            let mut a = dense(seed, n);
            let din = fold(0, &a);
            let mut tau = vec![ZERO; n.saturating_sub(1).max(1)];
            let work1 = zgehrd(n, ilo, ihi, &mut a, n, &mut tau, lwork)
                .map_err(|e| format!("{e}"))?;
            let mut real = Vec::new();
            let mut dig = Vec::new();
            if lwork != -1 {
                real.extend(bits(&tau));
                dig = col_digests(&a, n);
            }
            real.extend(bits(&[work1]));
            (din, real, dig, 0)
        }
        "ZHSEQR" => {
            let (seed, kind, job, compz, n, ilo, ihi, lwork) = (
                num(0) as u64,
                num(1) as usize,
                params[2].as_bytes()[0],
                params[3].as_bytes()[0],
                num(4) as usize,
                num(5) as usize,
                num(6) as usize,
                num(7) as isize,
            );
            let (mut h, mut rng) = hess(seed, kind, n, ilo, ihi);
            let mut z = vec![ZERO; n * n];
            if compz == b'V' {
                for v in &mut z {
                    *v = rng.rnd_c();
                }
            }
            let din = fold(fold(0, &h), &z);
            let mut w = vec![ZERO; n];
            let (work1, info) = zhseqr(
                job, compz, n, ilo, ihi, &mut h, n, &mut w, &mut z, n, lwork,
            )
            .map_err(|e| format!("{e}"))?;
            let mut real = Vec::new();
            let mut dig = Vec::new();
            if lwork != -1 {
                real.extend(bits(&w));
                dig = col_digests(&h, n);
                if compz != b'N' {
                    dig.extend(col_digests(&z, n));
                }
            }
            real.extend(bits(&[work1]));
            (din, real, dig, info)
        }
        "ZGEEV" => {
            let (seed, jobvl, jobvr, n, lwork) = (
                num(0) as u64,
                params[1].as_bytes()[0],
                params[2].as_bytes()[0],
                num(3) as usize,
                num(4) as usize,
            );
            let mut a = dense(seed, n);
            let din = fold(0, &a);
            let mut vl = vec![ZERO; n * n];
            let mut vr = vec![ZERO; n * n];
            let out = zgeev(
                jobvl, jobvr, n, &mut a, n, &mut vl, n, &mut vr, n, lwork,
            )
            .map_err(|e| format!("{e}"))?;
            let mut real = bits(&out.w);
            real.extend(bits(&[out.work1]));
            let mut dig = col_digests(&a, n);
            if jobvl == b'V' {
                dig.extend(col_digests(&vl, n));
            }
            if jobvr == b'V' {
                dig.extend(col_digests(&vr, n));
            }
            (din, real, dig, out.info)
        }
        _ => return Err(format!("unknown section {sec}")),
    };
    if got_in != in_digest {
        return Err("input digest differs (generator not reproduced)".into());
    }
    if let Some(i) = (0..want_real.len().max(got_real.len()))
        .find(|&i| want_real.get(i) != got_real.get(i))
    {
        return Err(format!(
            "real output word {i}: got {:016X?}, want {:016X?} (of {})",
            got_real.get(i),
            want_real.get(i),
            want_real.len()
        ));
    }
    if let Some(j) = (0..want_dig.len().max(got_dig.len()))
        .find(|&j| want_dig.get(j) != got_dig.get(j))
    {
        return Err(format!(
            "column digest {j} differs (of {})",
            want_dig.len()
        ));
    }
    if got_info != want_info {
        return Err(format!("INFO {got_info}, want {want_info}"));
    }
    Ok(())
}

#[test]
fn zgehrd_and_zhseqr_records_match_sdk_lapack_bit_for_bit() {
    let text = std::fs::read_to_string(data_path()).expect("read records");
    let mut checked = 0;
    let mut failures = Vec::new();
    for line in text
        .lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
    {
        let f: Vec<&str> = line.split('\t').collect();
        assert_eq!(f.len(), 7, "malformed record: {line}");
        let params: Vec<&str> = f[2].split(' ').collect();
        if let Err(e) = check(f[0], &params, &f[3..]) {
            failures.push(format!("{} {} ({}): {e}", f[0], f[1], f[2]));
        }
        checked += 1;
    }
    assert_eq!(checked, 21, "record count");
    assert!(
        failures.is_empty(),
        "{} mismatches:\n{}",
        failures.len(),
        failures.join("\n")
    );
}
