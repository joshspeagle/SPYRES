//! The dense LU factorization and solve of the split burn's integrator
//! (`spyres-mtx`'s `my_getf2` and `my_getrs1`, MESA's
//! `mtx/public/mtx_solve_routines.inc`) with the products of a zero factor
//! left out, the same bits.
//!
//! An update `a - p` with `p` a signed zero leaves `a` unchanged except
//! for `a = -0.0, p = -0.0`, which gives `+0.0`; a NaN `a` stays the same
//! quiet NaN. The product `p = u v` of a signed zero with a finite number
//! is the zero of sign `sign(u) xor sign(v)`. So where one factor is zero
//! and the other finite, the update is replaced by that sign rule, and
//! entries with a zero factor and a non-finite other factor are formed as
//! before. A matrix holding a NaN, which could be a signalling one that the
//! update would quiet, goes to the frozen routines whole.
//!
//! The factorization records which entries of `L` and `U` are not zero;
//! the solve then visits only those, which holds the same bits while the
//! right-hand side holds no `-0.0` and its multiplier `b(k)` is finite: a
//! difference is `-0.0` only when its first operand is, so no `-0.0`
//! appears in an entry still to be updated, and `b(i) - (+-0)` is `b(i)`.
//! A right-hand side with a `-0.0` or a non-finite entry after the row
//! interchanges goes to the frozen solve.

use spyres_math::{f_div_mesa, f_mul_mesa, f_sub_mesa};
use spyres_mtx::mtx_solve::{my_getf2, my_getrs1};

/// The largest order the kernels take; larger systems use the frozen
/// routines.
pub const MAX_N: usize = 64;

const NEG_ZERO: u64 = 0x8000_0000_0000_0000;

/// The entries of `L` and `U` that are not zero, per column as bit masks
/// over the rows, from the last [`getf2`]. `valid` is false when the
/// frozen factorization ran.
#[derive(Debug, Clone)]
pub struct LuPattern {
    valid: bool,
    /// Rows `i > k` of the nonzero `L(i, k)`.
    lo: [u64; MAX_N],
    /// Rows `i < k` of the nonzero `U(i, k)`.
    up: [u64; MAX_N],
}

impl Default for LuPattern {
    fn default() -> Self {
        Self {
            valid: false,
            lo: [0; MAX_N],
            up: [0; MAX_N],
        }
    }
}

/// `p = u v` is a signed zero (one factor zero, the other finite): `a - p`
/// by the sign rule.
#[inline]
fn sub_zero_product(a: f64, u: f64, v: f64) -> f64 {
    if a.to_bits() == NEG_ZERO && (u.is_sign_negative() != v.is_sign_negative())
    {
        0.0
    } else {
        a
    }
}

/// The set bits of `m`, lowest first.
#[inline]
fn bits(mut m: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if m == 0 {
            None
        } else {
            let i = m.trailing_zeros() as usize;
            m &= m - 1;
            Some(i)
        }
    })
}

/// Rows `lo..m` as a mask.
#[inline]
fn rows_from(lo: usize, m: usize) -> u64 {
    let all = if m == 64 { u64::MAX } else { (1u64 << m) - 1 };
    all & !((1u64 << lo) - 1)
}

/// [`my_getf2`] on the column-major `m x m` matrix `a` (first extent `m`),
/// the same `a`, `ipiv` and `info`, recording the nonzero pattern of the
/// factors in `pat`.
///
/// Each column keeps the mask of its `-0.0` entries, the only entries an
/// update by a zero product can change (to `+0.0`); entries with a zero
/// factor are not visited otherwise. A difference is `-0.0` only when its
/// first operand is, so updates only clear bits of the mask.
///
/// # Errors
/// As [`my_getf2`].
#[allow(clippy::many_single_char_names, clippy::too_many_lines)]
pub fn getf2(
    m: usize,
    a: &mut [f64],
    ipiv: &mut [i32],
    info: &mut i32,
    pat: &mut LuPattern,
) -> Result<(), String> {
    pat.valid = false;
    if m == 0 || m > MAX_N || m > 63 || a.len() < m * m || ipiv.len() < m {
        return my_getf2(m, a, m, ipiv, info).map_err(|e| e.to_string());
    }
    let mut negz = [0u64; MAX_N];
    let mut nan = false;
    for c in 0..m {
        let mut z = 0u64;
        for (i, v) in a[c * m..(c + 1) * m].iter().enumerate() {
            z |= u64::from(v.to_bits() == NEG_ZERO) << i;
            nan |= v.is_nan();
        }
        negz[c] = z;
    }
    if nan {
        return my_getf2(m, a, m, ipiv, info).map_err(|e| e.to_string());
    }
    let ix = |i: usize, j: usize| i + j * m;
    let mut aj = [0.0_f64; MAX_N];
    let mut nz = [0u8; MAX_N];
    for j in 0..m {
        *info = 0;
        // `maxloc(abs(a(j:m, j)))`: the first largest, NaNs skipped.
        let mut best: Option<usize> = None;
        let mut max_val = 0.0_f64;
        for r in j..m {
            let v = a[ix(r, j)].abs();
            if v.is_nan() {
                continue;
            }
            if best.is_none() || v > max_val {
                max_val = v;
                best = Some(r);
            }
        }
        let jp = best.unwrap_or(j);
        ipiv[j] = i32::try_from(jp + 1).map_err(|e| e.to_string())?;
        if a[ix(jp, j)] != 0.0 {
            if jp != j {
                for c in 0..m {
                    a.swap(ix(j, c), ix(jp, c));
                }
                for z in &mut negz[(j + 1)..m] {
                    if ((*z >> j) ^ (*z >> jp)) & 1 == 1 {
                        *z ^= (1u64 << j) | (1u64 << jp);
                    }
                }
            }
            if j + 1 < m {
                let da = f_div_mesa(1.0, a[ix(j, j)]);
                let n = m - 1 - j;
                for i in 1..=n {
                    let idx = ix(j + i, j);
                    a[idx] = if n % 2 == 1 && i == n {
                        f_mul_mesa(da, a[idx])
                    } else {
                        f_mul_mesa(a[idx], da)
                    };
                }
            }
        } else if *info == 0 {
            *info = i32::try_from(j + 1).map_err(|e| e.to_string())?;
        }
        if j + 1 < m {
            let n = m - 1 - j;
            let below = rows_from(j + 1, m);
            let mut aj_finite = true;
            let mut zmask = 0u64;
            let mut nnz = 0;
            for i in (j + 1)..m {
                let v = a[ix(i, j)];
                aj[i] = v;
                aj_finite &= v.is_finite();
                if v == 0.0 {
                    zmask |= 1u64 << i;
                } else {
                    // `i < MAX_N <= 255`.
                    #[allow(clippy::cast_possible_truncation)]
                    {
                        nz[nnz] = i as u8;
                    }
                    nnz += 1;
                }
            }
            for jj in (j + 1)..m {
                let ajjj = a[ix(j, jj)];
                let col = jj * m;
                if ajjj == 0.0 && aj_finite {
                    for i in bits(negz[jj] & below) {
                        a[col + i] = sub_zero_product(a[col + i], aj[i], ajjj);
                        if a[col + i].to_bits() != NEG_ZERO {
                            negz[jj] &= !(1u64 << i);
                        }
                    }
                    continue;
                }
                let (rows, zero_rows): (&[u8], u64) = if ajjj.is_finite() {
                    (&nz[..nnz], zmask)
                } else {
                    (&[], 0)
                };
                if ajjj.is_finite() {
                    for &r in rows {
                        let i = r as usize;
                        let prod = if n % 2 == 1 && i == m - 1 {
                            f_mul_mesa(ajjj, aj[i])
                        } else {
                            f_mul_mesa(aj[i], ajjj)
                        };
                        a[col + i] = f_sub_mesa(a[col + i], prod);
                    }
                    for i in bits(negz[jj] & zero_rows) {
                        a[col + i] = sub_zero_product(a[col + i], aj[i], ajjj);
                    }
                } else {
                    for i in (j + 1)..m {
                        let prod = if n % 2 == 1 && i == m - 1 {
                            f_mul_mesa(ajjj, aj[i])
                        } else {
                            f_mul_mesa(aj[i], ajjj)
                        };
                        a[col + i] = f_sub_mesa(a[col + i], prod);
                    }
                }
                for i in bits(negz[jj] & below) {
                    if a[col + i].to_bits() != NEG_ZERO {
                        negz[jj] &= !(1u64 << i);
                    }
                }
            }
        }
    }
    for k in 0..m {
        let mut lo = 0u64;
        let mut up = 0u64;
        for (i, v) in a[k * m..(k + 1) * m].iter().enumerate() {
            let b = u64::from(*v != 0.0) << i;
            if i > k {
                lo |= b;
            } else if i < k {
                up |= b;
            }
        }
        pat.lo[k] = lo;
        pat.up[k] = up;
    }
    pat.valid = true;
    Ok(())
}

/// [`my_getrs1`] with the factors of [`getf2`] and their pattern `pat`:
/// the same `b` and result.
///
/// # Errors
/// As [`my_getrs1`].
pub fn getrs1(
    n: usize,
    a: &[f64],
    ipiv: &[i32],
    b: &mut [f64],
    pat: &LuPattern,
) -> Result<i32, String> {
    let frozen =
        |b: &mut [f64]| my_getrs1(n, a, n, ipiv, b).map_err(|e| e.to_string());
    if !pat.valid
        || n == 0
        || n > MAX_N
        || b.len() < n
        || ipiv.len() < n
        || a.len() < n * n
    {
        return frozen(b);
    }
    let mut t = [0.0_f64; MAX_N];
    t[..n].copy_from_slice(&b[..n]);
    for i in 0..n {
        match usize::try_from(ipiv[i]) {
            Ok(p) if p >= 1 && p <= n => t.swap(i, p - 1),
            _ => return frozen(b),
        }
    }
    if t[..n]
        .iter()
        .any(|v| !v.is_finite() || v.to_bits() == NEG_ZERO)
    {
        return frozen(b);
    }
    let a = &a[..n * n];
    for k in 0..n {
        let bk = t[k];
        if bk != 0.0 {
            let col = &a[k * n..(k + 1) * n];
            let rows = if bk.is_finite() {
                pat.lo[k]
            } else {
                rows_from(k + 1, n)
            };
            for i in bits(rows) {
                let prod = if i == k + 1 {
                    f_mul_mesa(bk, col[i])
                } else {
                    f_mul_mesa(col[i], bk)
                };
                t[i] = f_sub_mesa(t[i], prod);
            }
        }
    }
    for k in (0..n).rev() {
        if t[k] != 0.0 {
            let col = &a[k * n..(k + 1) * n];
            t[k] = f_div_mesa(t[k], col[k]);
            let bk = t[k];
            let rows = if bk.is_finite() {
                pat.up[k]
            } else {
                rows_from(0, k)
            };
            for i in bits(rows) {
                let prod = if i == 0 {
                    f_mul_mesa(bk, col[i])
                } else {
                    f_mul_mesa(col[i], bk)
                };
                t[i] = f_sub_mesa(t[i], prod);
            }
        }
    }
    b[..n].copy_from_slice(&t[..n]);
    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::{getf2, getrs1, LuPattern};
    use spyres_mtx::mtx_solve::{my_getf2, my_getrs1};

    /// A small deterministic generator (64-bit LCG, high bits).
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            #[allow(clippy::cast_precision_loss)]
            {
                (self.0 >> 11) as f64 / (1u64 << 53) as f64
            }
        }
    }

    /// An entry: a signed zero, a value over many decades of either sign,
    /// a tiny value whose products underflow, or a huge one whose
    /// products overflow.
    fn entry(r: &mut Lcg, zeros: f64) -> f64 {
        let u = r.next();
        let s = if r.next() < 0.5 { -1.0 } else { 1.0 };
        if u < zeros {
            s * 0.0
        } else if u < zeros + 0.02 {
            s * 1e-200 * r.next()
        } else if u < zeros + 0.03 {
            s * 1e200 * r.next()
        } else {
            {
                // `2^e (1 + u)` with `e` in `[-20, 20)`.
                #[allow(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss
                )]
                let e = (1003.0 + 40.0 * r.next()) as u64;
                s * f64::from_bits(e << 52) * (1.0 + r.next())
            }
        }
    }

    /// The factors, pivots, `info` and solutions of [`getf2`] and
    /// [`getrs1`] are the frozen `my_getf2` and `my_getrs1` bit for bit on
    /// matrices of orders 1 to 22 with 0 to 90% signed zeros (the split
    /// burn's `1 - h J` has `-0.0` wherever `J` is `+0.0`), unit
    /// diagonals or none, singular columns, entries that underflow or
    /// overflow in products, a NaN, and right-hand sides with zeros of
    /// either sign and non-finite entries.
    #[test]
    fn lu_without_zero_products_matches_the_frozen_lu_bit_for_bit() {
        let mut r = Lcg(0x5eed_2368);
        let mut pat = LuPattern::default();
        let mut cases = 0;
        for trial in 0..4000 {
            let m = 1 + trial % 22;
            let zeros = 0.9 * r.next();
            let mut a: Vec<f64> =
                (0..m * m).map(|_| entry(&mut r, zeros)).collect();
            if trial % 3 == 0 {
                for i in 0..m {
                    a[i * m + i] += 1.0;
                }
            }
            if trial % 17 == 0 {
                let c = trial % m;
                for i in 0..m {
                    a[c * m + i] = if r.next() < 0.5 { 0.0 } else { -0.0 };
                }
            }
            if trial % 211 == 0 {
                a[trial % (m * m)] = f64::NAN;
            }
            let (mut a0, mut a1) = (a.clone(), a.clone());
            let (mut p0, mut p1) = (vec![0i32; m], vec![0i32; m]);
            let (mut i0, mut i1) = (0, 0);
            my_getf2(m, &mut a0, m, &mut p0, &mut i0).unwrap();
            getf2(m, &mut a1, &mut p1, &mut i1, &mut pat).unwrap();
            assert_eq!(i0, i1, "info, trial {trial}");
            assert_eq!(p0, p1, "pivots, trial {trial}");
            for (k, (x, y)) in a0.iter().zip(&a1).enumerate() {
                assert_eq!(
                    x.to_bits(),
                    y.to_bits(),
                    "factor {k}, trial {trial}"
                );
            }
            for rhs in 0..4 {
                let mut b: Vec<f64> =
                    (0..m).map(|_| entry(&mut r, 0.4)).collect();
                if rhs == 3 {
                    b[trial % m] = f64::INFINITY;
                }
                let (mut b0, mut b1) = (b.clone(), b.clone());
                let s0 = my_getrs1(m, &a0, m, &p0, &mut b0).unwrap();
                let s1 = getrs1(m, &a1, &p1, &mut b1, &pat).unwrap();
                assert_eq!(s0, s1);
                for (k, (x, y)) in b0.iter().zip(&b1).enumerate() {
                    assert_eq!(
                        x.to_bits(),
                        y.to_bits(),
                        "solution {k}, rhs {rhs}, trial {trial}"
                    );
                }
                cases += 1;
            }
        }
        assert_eq!(cases, 16_000);
    }
}
