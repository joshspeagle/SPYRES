// SPDX-License-Identifier: GPL-3.0-or-later
//! Tests of the N-species block solve (`#2228`).

use std::sync::Arc;

use spyres_next_micro::pool::Pool;

use super::{
    solve, solve_with, BlockFailure, BlockSystem, DecayBlock, Factored, Kernel,
    Settings,
};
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
    BlockSystem {
        n,
        b: b.into(),
        lo,
        up,
        r,
    }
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
    for n in [4, 8, 9, 10, 11, 12, 13, 16, 18, 21, 22, 24, 25, 26, 29] {
        let sys = Arc::new(system(n, 300, 0xf1d0 + n as u64));
        for kernel in [Kernel::Inverse, Kernel::Lu] {
            let fixed = solve(&sys, kernel, None).unwrap();
            let set = Settings {
                force_dyn: true,
                ..Settings::new(kernel)
            };
            let dyn_ = solve_with(&sys, &set, None).unwrap().d;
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

#[test]
fn blocks_in_parts_give_the_bits_of_one_flat_array() {
    for n in [8, 22] {
        let flat = system(n, 700, 0xb10c + n as u64);
        let nn = n * n;
        let all = flat.b[0..flat.b.len()].to_vec();
        // Parts of 16 blocks, the last one short, as the composer makes them.
        let parts: Vec<Vec<f64>> =
            all.chunks(16 * nn).map(<[f64]>::to_vec).collect();
        let split = BlockSystem {
            b: super::Blocks::from_parts(parts, nn),
            ..flat.clone()
        };
        assert_eq!(split.b.len(), all.len());
        for k in [0, 15, 16, 17, 699] {
            assert_eq!(
                bits(&split.b[k * nn..(k + 1) * nn]),
                bits(&all[k * nn..(k + 1) * nn])
            );
        }
        for (a, b) in run_all(&flat).into_iter().zip(run_all(&split)) {
            assert_eq!(bits(&a.unwrap()), bits(&b.unwrap()), "n {n}");
        }
    }
}

#[test]
#[should_panic(expected = "crosses a part boundary")]
fn a_range_across_two_parts_is_refused() {
    let b = super::Blocks::from_parts(vec![vec![0.0; 4], vec![0.0; 4]], 4);
    let _ = &b[2..6];
}

#[test]
#[should_panic(expected = "must not be longer")]
fn a_last_part_longer_than_the_others_is_refused() {
    let _ = super::Blocks::from_parts(vec![vec![0.0; 4], vec![0.0; 8]], 4);
}

#[test]
#[should_panic(expected = "whole blocks")]
fn a_part_that_is_not_whole_blocks_is_refused() {
    let _ = super::Blocks::from_parts(vec![vec![0.0; 6], vec![0.0; 6]], 4);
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
        b: sys.b[30 * 64..31 * 64].to_vec().into(),
        lo: vec![0.0],
        up: vec![0.0],
        r: sys.r[30 * 8..31 * 8].to_vec(),
    };
    let want = solve(&Arc::new(alone), Kernel::Lu, None).unwrap();
    assert_eq!(bits(&local[30 * 8..31 * 8]), bits(&want));
}

/// Planted quiet zones: the unmixed zones 0..40, both ends of the chain
/// 40..140 (40..60 and 120..140) and all of the chain 200..260 get blocks
/// `I + E` with row sums of `|E|` at most `rho`.
#[allow(clippy::cast_precision_loss)]
fn plant_quiet(sys: &mut BlockSystem, rho: f64, seed: u64) -> Vec<bool> {
    let n = sys.n;
    let mut s = seed | 1;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    let quiet: Vec<bool> = (0..sys.n_zones())
        .map(|k| k < 60 || (120..140).contains(&k) || (200..260).contains(&k))
        .collect();
    for (k, &q) in quiet.iter().enumerate() {
        if !q {
            continue;
        }
        let blk = &mut sys.b[k * n * n..(k + 1) * n * n];
        for j in 0..n {
            for i in 0..n {
                // Row sum of |E| is at most n * rho / n = rho.
                let e = rho / n as f64 * (2.0 * next() - 1.0);
                blk[j * n + i] = if i == j { 1.0 + e } else { e };
            }
        }
    }
    quiet
}

fn quiet_settings(delta: f64) -> Settings {
    Settings {
        quiet: Some(delta),
        ..Settings::new(Kernel::Lu)
    }
}

#[test]
fn quiet_zones_are_counted_and_give_the_same_bits_at_1_2_4_threads() {
    let pools: Vec<Pool> = [1, 2, 4].into_iter().map(Pool::new).collect();
    for n in [8, 22, 5] {
        let mut sys = system(n, 700, 0x9e7 + n as u64);
        let planted = plant_quiet(&mut sys, 0.9e-2, 0x77 + n as u64);
        let sys = Arc::new(sys);
        let set = quiet_settings(1e-2);
        let serial = solve_with(&sys, &set, None).unwrap();
        assert_eq!(serial.quiet_zones, planted.iter().filter(|q| **q).count());
        for p in &pools {
            let par = solve_with(&sys, &set, Some(p)).unwrap();
            assert_eq!(bits(&serial.d), bits(&par.d), "n {n}");
        }
        let fixed_dyn = solve_with(
            &sys,
            &Settings {
                force_dyn: true,
                ..set.clone()
            },
            None,
        )
        .unwrap();
        assert_eq!(bits(&serial.d), bits(&fixed_dyn.d), "n {n}");
        // One-ended elimination solves the same system.
        let one = solve_with(
            &sys,
            &Settings {
                two_ended: false,
                ..set
            },
            None,
        )
        .unwrap();
        let diff = max_diff(&serial.d, &one.d);
        assert!(diff < 1e-12, "n {n}: one- and two-ended differ by {diff:e}");
    }
}

fn max_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

/// Matrix-vector product of the full system.
fn apply(sys: &BlockSystem, d: &[f64]) -> Vec<f64> {
    let (n, nz) = (sys.n, sys.n_zones());
    let mut out = vec![0.0; nz * n];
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
            out[k * n + i] = v;
        }
    }
    out
}

#[test]
fn iteration_with_quiet_zones_contracts_by_at_most_delta_per_step() {
    // d_{m+1} = d_m + M^{-1} (r - A d_m): the error shrinks by
    // ||M^{-1} (A - M)||, at most delta when M^{-1} is bounded by 1.
    let delta = 1e-2;
    let mut sys = system(8, 300, 0x00c0_7ac7);
    plant_quiet(&mut sys, delta, 0x5);
    let exact = solve(&Arc::new(sys.clone()), Kernel::Lu, None).unwrap();
    let mut d = vec![0.0; exact.len()];
    let err = |d: &[f64]| {
        d.iter()
            .zip(&exact)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max)
    };
    let e0 = err(&d);
    let mut e_prev = e0;
    for it in 0..4 {
        let ad = apply(&sys, &d);
        let res: Vec<f64> = sys.r.iter().zip(&ad).map(|(r, a)| r - a).collect();
        let step = BlockSystem {
            r: res,
            ..sys.clone()
        };
        let c =
            solve_with(&Arc::new(step), &quiet_settings(delta), None).unwrap();
        for (v, s) in d.iter_mut().zip(&c.d) {
            *v += s;
        }
        let e = err(&d);
        assert!(
            e <= delta * e_prev || e < 1e-15,
            "iteration {it}: {e:e} after {e_prev:e}"
        );
        e_prev = e;
    }
    assert!(
        e_prev <= delta * delta * delta * delta * e0,
        "{e_prev:e} from {e0:e}"
    );
}

#[test]
fn zone_exactly_at_delta_is_quiet_and_just_above_is_not() {
    let n = 8;
    let mut sys = system(n, 300, 0xde17a);
    let delta = 1e-2;
    let mut set_block = |k: usize, rho: f64| {
        let blk = &mut sys.b[k * n * n..(k + 1) * n * n];
        blk.fill(0.0);
        for i in 0..n {
            blk[i * n + i] = 1.0;
        }
        // Row 0 carries rho in one entry, the rest stay at the identity.
        blk[3 * n] = rho;
    };
    set_block(10, delta);
    set_block(11, f64::from_bits(delta.to_bits() + 1));
    let sys = Arc::new(sys);
    let q = solve_with(&sys, &quiet_settings(delta), None).unwrap();
    assert_eq!(q.quiet_zones, 1);
    // A zone with a NaN in its block is never quiet; it fails loudly.
    let mut bad = (*sys).clone();
    bad.b[10 * n * n + 1] = f64::NAN;
    let e =
        solve_with(&Arc::new(bad), &quiet_settings(delta), None).unwrap_err();
    assert!(
        matches!(e, BlockFailure::NonFinite(10) | BlockFailure::Singular(10)),
        "{e:?}"
    );
}

#[test]
fn nan_in_the_lower_half_of_a_chain_is_reported_at_that_zone() {
    let mut sys = system(8, 300, 0x0a14);
    sys.r[125 * 8 + 3] = f64::NAN;
    for e in run_all(&sys) {
        assert_eq!(e.unwrap_err(), BlockFailure::NonFinite(125));
    }
}

/// Decay species of the 22-species tests and their exact block
/// `C = I - dt Lambda` for a chain a -> b -> c with mass conserved
/// (columns sum to 1), `dt lambda` far from small.
fn decay_22() -> DecayBlock {
    let (l1, l2) = (5.0, 0.4);
    DecayBlock {
        species: vec![19, 20, 21],
        block: vec![1.0 + l1, -l1, 0.0, 0.0, 1.0 + l2, -l2, 0.0, 0.0, 1.0],
    }
}

/// Planted quiet zones (as [`plant_quiet`]) whose blocks are exactly
/// `I` with the decay block on its species, plus off-decay entries with
/// row and column sums at most `rho`.
#[allow(clippy::cast_precision_loss)]
fn plant_decay(sys: &mut BlockSystem, dec: &DecayBlock, rho: f64) -> usize {
    let n = sys.n;
    let a = dec.species.len();
    let mut count = 0;
    let mut s: u64 = 0x2468_ace1;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    for k in 0..sys.n_zones() {
        if !(k < 60 || (120..140).contains(&k) || (200..260).contains(&k)) {
            continue;
        }
        count += 1;
        let blk = &mut sys.b[k * n * n..(k + 1) * n * n];
        for j in 0..n {
            for i in 0..n {
                let e = rho / n as f64 * (2.0 * next() - 1.0);
                blk[j * n + i] = if i == j { 1.0 + e } else { e };
            }
        }
        for (v, &j) in dec.species.iter().enumerate() {
            for (u, &i) in dec.species.iter().enumerate() {
                blk[j * n + i] = dec.block[v * a + u];
            }
        }
    }
    count
}

fn decay_settings(delta: f64) -> Settings {
    Settings {
        decay: Some(decay_22()),
        ..quiet_settings(delta)
    }
}

#[test]
fn decay_block_zones_are_solved_exactly_when_nothing_else_is_dropped() {
    let mut sys = system(22, 300, 0xdeca_0001);
    let planted = plant_decay(&mut sys, &decay_22(), 0.0);
    let sys = Arc::new(sys);
    let full = solve(&sys, Kernel::Lu, None).unwrap();
    let q = solve_with(&sys, &decay_settings(1e-2), None).unwrap();
    assert_eq!(q.quiet_zones, planted);
    let diff = max_diff(&full, &q.d);
    assert!(
        diff < 1e-12,
        "decay path differs from the full solve by {diff:e}"
    );
    // Without the decay block none of these zones is quiet.
    let plain = solve_with(&sys, &quiet_settings(1e-2), None).unwrap();
    assert_eq!(plain.quiet_zones, 0);
}

#[test]
fn a_decay_entry_one_ulp_off_sends_its_zone_to_the_dense_path() {
    let n = 22;
    let mut sys = system(n, 300, 0xdeca_0002);
    let planted = plant_decay(&mut sys, &decay_22(), 0.0);
    // Zone 130 (quiet chain end): the co56 <- ni56 entry one ULP off.
    let at = 130 * n * n + 19 * n + 20;
    sys.b[at] = f64::from_bits(sys.b[at].to_bits() + 1);
    let sys = Arc::new(sys);
    let q = solve_with(&sys, &decay_settings(1e-2), None).unwrap();
    assert_eq!(q.quiet_zones, planted - 1);
    let full = solve(&sys, Kernel::Lu, None).unwrap();
    assert!(max_diff(&full, &q.d) < 1e-12);
}

#[test]
fn decay_path_gives_the_same_bits_at_1_2_4_threads_and_contracts_by_delta() {
    let delta = 1e-2;
    let mut sys = system(22, 700, 0xdeca_0003);
    plant_decay(&mut sys, &decay_22(), 0.9 * delta);
    let set = decay_settings(delta);
    let arc = Arc::new(sys.clone());
    let serial = solve_with(&arc, &set, None).unwrap();
    for t in [1, 2, 4] {
        let par = solve_with(&arc, &set, Some(&Pool::new(t))).unwrap();
        assert_eq!(bits(&serial.d), bits(&par.d), "{t} threads");
    }
    let exact = solve(&arc, Kernel::Lu, None).unwrap();
    let mut d = vec![0.0; exact.len()];
    let e0 = max_diff(&d, &exact);
    let mut e_prev = e0;
    for it in 0..3 {
        let ad = apply(&sys, &d);
        let res: Vec<f64> = sys.r.iter().zip(&ad).map(|(r, a)| r - a).collect();
        let step = BlockSystem {
            r: res,
            ..sys.clone()
        };
        let c = solve_with(&Arc::new(step), &set, None).unwrap();
        for (v, s) in d.iter_mut().zip(&c.d) {
            *v += s;
        }
        let e = max_diff(&d, &exact);
        assert!(
            e <= delta * e_prev || e < 1e-15,
            "iteration {it}: {e:e} after {e_prev:e}"
        );
        e_prev = e;
    }
}

#[test]
fn with_a_decay_block_a_zone_within_delta_everywhere_is_still_quiet() {
    // Blocks I + E with row sums of |E| below delta, decay part not C.
    let mut sys = system(22, 300, 0xdeca_0004);
    let planted = plant_quiet(&mut sys, 0.9e-2, 0x41);
    let n_planted = planted.iter().filter(|q| **q).count();
    let q = solve_with(&Arc::new(sys), &decay_settings(1e-2), None).unwrap();
    assert_eq!(q.quiet_zones, n_planted);
}

#[test]
fn reused_buffers_poisoned_with_nan_give_the_bits_of_fresh_ones_across_zone_counts(
) {
    use super::two_ended::{poison_pool, FRESH, RETURNED};
    use std::sync::atomic::Ordering;
    let delta = 1e-2;
    let mut quiet = system(22, 300, 0x5eed_0001);
    plant_decay(&mut quiet, &decay_22(), 0.9 * delta);
    let cases: Vec<(Arc<BlockSystem>, Settings)> = vec![
        (Arc::new(quiet), decay_settings(delta)),
        (
            Arc::new(system(22, 270, 0x5eed_0002)),
            Settings::new(Kernel::Lu),
        ),
        (
            Arc::new(system(8, 300, 0x5eed_0003)),
            Settings::new(Kernel::Lu),
        ),
        (
            Arc::new(system(22, 700, 0x5eed_0004)),
            Settings::new(Kernel::Lu),
        ),
    ];
    let pool = Pool::new(4);
    let run = |c: &(Arc<BlockSystem>, Settings), par: bool| {
        solve_with(&c.0, &c.1, par.then_some(&pool)).unwrap().d
    };
    FRESH.store(true, Ordering::SeqCst);
    let reference: Vec<[Vec<u64>; 2]> = cases
        .iter()
        .map(|c| [bits(&run(c, false)), bits(&run(c, true))])
        .collect();
    FRESH.store(false, Ordering::SeqCst);
    // Each case after another of a different zone count or species count,
    // twice over, with every pooled buffer set to NaN before each solve.
    for round in 0..2 {
        for (i, c) in cases.iter().enumerate() {
            for (j, par) in [false, true].into_iter().enumerate() {
                poison_pool();
                let before = RETURNED.load(Ordering::SeqCst);
                assert_eq!(
                    bits(&run(c, par)),
                    reference[i][j],
                    "case {i}, parallel {par}, round {round}"
                );
                assert!(
                    RETURNED.load(Ordering::SeqCst) > before,
                    "no buffer was returned for reuse"
                );
            }
        }
    }
}

#[test]
fn kept_factors_solve_the_system_for_further_right_hand_sides() {
    for n in [8, 13, 22] {
        let sys = Arc::new(system(n, 300, 11));
        let pool = Pool::new(2);
        let serial = Factored::new(&sys, None).expect("factor");
        let pooled = Factored::new(&sys, Some(&pool)).expect("factor");
        for c in 0..4 {
            let r = system(n, 300, 100 + c).r;
            let x = serial.solve(&r);
            assert_eq!(bits(&x), bits(&pooled.solve(&r)));
            let one = BlockSystem {
                n,
                b: sys.b.clone(),
                lo: sys.lo.clone(),
                up: sys.up.clone(),
                r,
            };
            assert!(residual(&one, &x) < 1e-10, "n={n}");
        }
    }
}
