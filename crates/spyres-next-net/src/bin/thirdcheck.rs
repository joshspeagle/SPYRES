#![allow(clippy::cast_lossless, clippy::many_single_char_names)]
//! Lab check (#2228): `spyres_next_num::roots` against crlibm `pow` on
//! random inputs. Usage: `thirdcheck <n_millions> <seed>`; prints mismatches,
//! fallback counts and the time per call of both.
use spyres_next_num::roots::third_power as third_power_rn;
use spyres_next_num::{Exact, MathPolicy};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let n: u64 = a[1].parse::<u64>().unwrap() * 1_000_000;
    let mut s: u64 = a[2].parse().unwrap();
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let (mut bad, mut fall) = ([0u64; 2], [0u64; 2]);
    for i in 0..n {
        let u = next();
        // Half log-uniform over the whole range, half near 1 (network values).
        let x = if i % 2 == 0 {
            let e = (u >> 52) % 1790; // 1e-270..1e270 ~ 2^-897..2^897
            f64::from_bits(
                ((e + 1023 - 895) << 52) | (u & 0x000f_ffff_ffff_ffff),
            )
        } else {
            f64::from_bits(
                ((u >> 60) + 1018) << 52 | (u & 0x000f_ffff_ffff_ffff),
            )
        };
        for (j, recip) in [false, true].into_iter().enumerate() {
            let c = if recip { -1.0 / 3.0 } else { 1.0 / 3.0 };
            match third_power_rn(x, recip) {
                Some(v) => {
                    if v.to_bits() != Exact::pow(x, c).to_bits() {
                        bad[j] += 1;
                        if bad[j] < 10 {
                            println!(
                                "MISMATCH recip={recip} x={x:e} ({:016x})",
                                x.to_bits()
                            );
                        }
                    }
                }
                None => fall[j] += 1,
            }
        }
    }
    println!(
        "inputs {n}: mismatches cbrt {} rcbrt {}; fallbacks cbrt {} rcbrt {}",
        bad[0], bad[1], fall[0], fall[1]
    );
    // Timing on the inputs the network sees (values near 1..1e3).
    let xs: Vec<f64> =
        (0..1_000_000).map(|i| 1.0 + (i as f64) * 1.7e-3).collect();
    let t = std::time::Instant::now();
    let mut acc = 0.0;
    for _ in 0..20 {
        for &x in &xs {
            acc += std::hint::black_box(third_power_rn(
                std::hint::black_box(x),
                true,
            ))
            .unwrap_or(0.0);
        }
    }
    let t1 = t.elapsed().as_secs_f64() / 2e7 * 1e9;
    let t = std::time::Instant::now();
    for _ in 0..20 {
        for &x in &xs {
            acc += Exact::pow(std::hint::black_box(x), -1.0 / 3.0);
        }
    }
    let t2 = t.elapsed().as_secs_f64() / 2e7 * 1e9;
    println!(
        "ns per call: third_power_rn {t1:.1}, crlibm pow {t2:.1} ({acc:e})"
    );
}
