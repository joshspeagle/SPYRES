// SPDX-License-Identifier: GPL-3.0-or-later
//! Tests of the N-species block solve (`#2228`).

use std::sync::Arc;

use spyres_next_micro::pool::Pool;

use super::{solve, solve_dyn, BlockFailure, BlockSystem, Kernel};
use crate::dense::{lu_factor_n, lu_solve_n};

/// A system of `nz` zones: unmixed zones `0..40`, a mixed chain `40..140`,
/// unmixed `140..200`, a second chain `200..260`, then unmixed. Blocks are
/// diagonally dominant with random off-diagonal entries.
#[allow(clippy::cast_precision_loss)]
fn system(n: usize, nz: usize, seed: u64) -> BlockSystem {
    let mut s = seed | 1;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    };
    let mut b = vec![0.0; nz * n * n];
    for k in 0..nz {
        for j in 0..n {
            for i in 0..n {
                b[k * n * n + j * n + i] = if i == j {
                    1.0 + 0.1 * next()
                } else {
                    0.1 * next()
                };
            }
        }
    }
    let a: Vec<f64> = (0..=nz)
        .map(|k| {
            if (41..140).contains(&k) || (201..260).contains(&k) {
                50.0 * (1.0 + next())
            } else {
                0.0
            }
        })
        .collect();
    let lo = (0..nz).map(|k| a[k]).collect();
    let up = (0..nz).map(|k| a[k + 1]).collect();
    let r = (0..nz * n).map(|_| next()).collect();
    BlockSystem { n, b, lo, up, r }
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// The block Thomas solve of `compose.rs` (`Composer::advance`, the loop
/// after "Block Thomas without cancellation"), copied with its operations
/// in the same order, as the bit reference.
fn compose_reference<const N: usize, const NN: usize>(
    sys: &BlockSystem,
) -> Vec<f64> {
    let nz = sys.n_zones();
    let mut sblk: Vec<[f64; NN]> = (0..nz)
        .map(|k| sys.b[k * NN..(k + 1) * NN].try_into().unwrap())
        .collect();
    let mut r: Vec<[f64; N]> = (0..nz)
        .map(|k| sys.r[k * N..(k + 1) * N].try_into().unwrap())
        .collect();
    let (lo, up) = (&sys.lo, &sys.up);
    let mut dinv = vec![[0.0; NN]; nz];
    let mut piv = [0usize; N];
    for k in 0..nz {
        if k > 0 {
            let (prev, cur) = sblk.split_at_mut(k);
            let (p, sp) = (&dinv[k - 1], &prev[k - 1]);
            for j in 0..N {
                for i in 0..N {
                    let mut v = 0.0;
                    for l in 0..N {
                        v += p[l * N + i] * sp[j * N + l];
                    }
                    cur[0][j * N + i] += lo[k] * v;
                }
            }
            let mut add = [0.0; N];
            for j in 0..N {
                for i in 0..N {
                    add[i] += p[j * N + i] * r[k - 1][j];
                }
            }
            for i in 0..N {
                r[k][i] += lo[k] * add[i];
            }
        }
        let mut lu = sblk[k];
        for i in 0..N {
            lu[i * N + i] += up[k];
        }
        lu_factor_n::<N, NN>(&mut lu, &mut piv).unwrap();
        let mut inv = [0.0; NN];
        for j in 0..N {
            let mut e = [0.0; N];
            e[j] = 1.0;
            lu_solve_n::<N, NN>(&lu, &piv, &mut e);
            inv[j * N..(j + 1) * N].copy_from_slice(&e);
        }
        dinv[k] = inv;
    }
    let mut d = vec![[0.0; N]; nz];
    for k in (0..nz).rev() {
        let next = if k + 1 < nz { d[k + 1] } else { [0.0; N] };
        let mut rhs = r[k];
        for j in 0..N {
            for i in 0..N {
                rhs[i] -= sblk[k][j * N + i] * next[j];
            }
        }
        let mut dk = next;
        for j in 0..N {
            for i in 0..N {
                dk[i] += dinv[k][j * N + i] * rhs[j];
            }
        }
        d[k] = dk;
    }
    d.into_iter().flatten().collect()
}

/// Largest residual of `D_k d_k - lo_k d_{k-1} - up_k d_{k+1} = r_k`.
fn residual(sys: &BlockSystem, d: &[f64]) -> f64 {
    let (n, nz) = (sys.n, sys.n_zones());
    let mut worst: f64 = 0.0;
    for k in 0..nz {
        for i in 0..n {
            let mut v = 0.0;
            for j in 0..n {
                v += sys.b[k * n * n + j * n + i] * d[k * n + j];
            }
            v += (sys.lo[k] + sys.up[k]) * d[k * n + i];
            if k > 0 {
                v -= sys.lo[k] * d[(k - 1) * n + i];
            }
            if k + 1 < nz {
                v -= sys.up[k] * d[(k + 1) * n + i];
            }
            worst = worst.max((v - sys.r[k * n + i]).abs());
        }
    }
    worst
}

#[test]
fn inverse_kernel_gives_the_bits_of_the_compose_solve_with_unmixed_faces() {
    let s8 = Arc::new(system(8, 300, 0x5eed_0008));
    let d8 = solve(&s8, Kernel::Inverse, None).unwrap();
    assert_eq!(bits(&d8), bits(&compose_reference::<8, 64>(&s8)));
    let s22 = Arc::new(system(22, 300, 0x5eed_0022));
    let d22 = solve(&s22, Kernel::Inverse, None).unwrap();
    assert_eq!(bits(&d22), bits(&compose_reference::<22, 484>(&s22)));
}

#[test]
fn serial_and_1_2_4_threads_give_the_same_bits_for_both_kernels() {
    let pools: Vec<Pool> = [1, 2, 4].into_iter().map(Pool::new).collect();
    for n in [8, 22, 5] {
        let sys = Arc::new(system(n, 700, 0xabc0 + n as u64));
        for kernel in [Kernel::Inverse, Kernel::Lu] {
            let serial = solve(&sys, kernel, None).unwrap();
            for p in &pools {
                let par = solve(&sys, kernel, Some(p)).unwrap();
                assert_eq!(bits(&serial), bits(&par), "n {n} {kernel:?}");
            }
        }
    }
}

#[test]
fn fixed_and_run_time_sizes_give_the_same_bits() {
    for n in [8, 18, 21, 22] {
        let sys = Arc::new(system(n, 300, 0xf1d0 + n as u64));
        for kernel in [Kernel::Inverse, Kernel::Lu] {
            let fixed = solve(&sys, kernel, None).unwrap();
            let dyn_ = solve_dyn(&sys, kernel, None).unwrap();
            assert_eq!(bits(&fixed), bits(&dyn_), "n {n} {kernel:?}");
        }
    }
}

#[test]
fn both_kernels_solve_the_system_and_agree() {
    for n in [8, 22, 5] {
        let sys = Arc::new(system(n, 300, 0x7e57 + n as u64));
        let di = solve(&sys, Kernel::Inverse, None).unwrap();
        let dl = solve(&sys, Kernel::Lu, None).unwrap();
        let (ri, rl) = (residual(&sys, &di), residual(&sys, &dl));
        assert!(ri < 1e-12 && rl < 1e-12, "n {n}: residuals {ri:e} {rl:e}");
        let diff = di
            .iter()
            .zip(&dl)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(diff < 1e-12, "n {n}: kernels differ by {diff:e}");
    }
}

fn run_all(sys: &BlockSystem) -> Vec<Result<Vec<f64>, BlockFailure>> {
    let sys = Arc::new(sys.clone());
    let pool = Pool::new(4);
    let mut out = Vec::new();
    for kernel in [Kernel::Inverse, Kernel::Lu] {
        out.push(solve(&sys, kernel, None));
        out.push(solve(&sys, kernel, Some(&pool)));
    }
    out
}

#[test]
fn nan_in_an_unmixed_zone_is_reported_at_that_zone() {
    let mut sys = system(8, 300, 0x0a11);
    sys.b[17 * 64 + 4] = f64::NAN;
    for e in run_all(&sys) {
        let e = e.unwrap_err();
        assert!(
            matches!(
                e,
                BlockFailure::NonFinite(17) | BlockFailure::Singular(17)
            ),
            "{e:?}"
        );
    }
}

#[test]
fn nan_in_the_mixed_chain_is_reported_at_that_zone() {
    let mut sys = system(8, 300, 0x0a12);
    sys.r[90 * 8 + 1] = f64::NAN;
    for e in run_all(&sys) {
        assert_eq!(e.unwrap_err(), BlockFailure::NonFinite(90));
    }
}

#[test]
fn singular_block_is_reported_at_its_zone() {
    let mut sys = system(8, 300, 0x0a13);
    sys.b[280 * 64..281 * 64].fill(0.0);
    for e in run_all(&sys) {
        assert_eq!(e.unwrap_err(), BlockFailure::Singular(280));
    }
}

#[test]
fn lu_kernel_does_not_cancel_a_large_neighbour_across_an_unmixed_face() {
    // Zones 0..40 are unmixed; a huge right-hand side in zone 31 must not
    // leave rounding of its size in zone 30.
    let mut sys = system(8, 300, 0x00b1_605e);
    sys.r[31 * 8..32 * 8].iter_mut().for_each(|v| *v *= 1e12);
    let sys = Arc::new(sys);
    let n = 8;
    let local = solve(&sys, Kernel::Lu, None).unwrap();
    // Zone 30 alone: B_30 d = r_30 (lo_30 = up_30 = 0).
    let alone = BlockSystem {
        n,
        b: sys.b[30 * 64..31 * 64].to_vec(),
        lo: vec![0.0],
        up: vec![0.0],
        r: sys.r[30 * 8..31 * 8].to_vec(),
    };
    let want = solve(&Arc::new(alone), Kernel::Lu, None).unwrap();
    assert_eq!(bits(&local[30 * 8..31 * 8]), bits(&want));
}
