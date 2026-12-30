// SPDX-License-Identifier: GPL-3.0-only
//! GYRE Hough eigenvalues of Laplace's tidal equation under the traditional
//! approximation (`tar/tar_eigen_m.fypp`).
//!
//! Upstream's `real(RQ)` is `binary128` ([`Quad`]). `LA_STEVR`
//! (LAPACK95 `DSTEVR`) is [`crate::lapack::stevr::la_stevr_index`]. `IEEE` is defined in MESA's build
//! (`gyre/gyre/Makefile:40`), so infinite eigenvalues are `+/-Inf`; the
//! halting-mode save and restore (`save_ieee_state_`,
//! `restore_ieee_state_`) have no numerical effect and are not ported.

#![allow(clippy::struct_field_names, clippy::missing_panics_doc)]

use spyres_math::Quad;

use crate::lapack::stevr::la_stevr_index;
use crate::powi::powi_const;
use crate::GyreError;

/// `Q_TRANS = 1E4_RD` (`:366`).
const Q_TRANS: f64 = 1e4;

/// Extra root digits `qsqrt` develops beyond the 113 it keeps.
const P: u32 = 60;

/// `sqrt(EPSILON(0._RD))` (`2**-26`, exact).
const SQRT_EPS: f64 = f64::from_bits(0x3E50_0000_0000_0000);

/// `EPSILON(0._RQ)`, `2**-112`.
fn eps_q() -> Quad {
    Quad::from_bits(0x3F8F_u128 << 112)
}

fn qi(i: i32) -> Quad {
    Quad::from(i)
}

/// libquadmath `sqrtq`: the correctly rounded `binary128` square root.
///
/// The radicand's significand is processed two bits at a time (restoring
/// digit recurrence), carrying an exact remainder as the sticky bit.
#[must_use]
pub fn qsqrt(x: Quad) -> Quad {
    const FRAC: u32 = 112;
    const BIAS: i32 = 16383;
    let bits = x.to_bits();
    if x.is_nan() || (x.is_sign_negative() && bits << 1 != 0) {
        return Quad::NAN;
    }
    if bits << 1 == 0 || x.is_infinite() {
        return x;
    }
    let e_field = i32::try_from((bits >> FRAC) & 0x7fff).expect("15 bits");
    let frac = bits & ((1_u128 << FRAC) - 1);
    // value = sig * 2**ex with sig in [2**112, 2**113)
    let (mut sig, mut ex) = if e_field == 0 {
        let s = FRAC - frac.ilog2();
        (frac << s, 1 - BIAS - 112 - i32::try_from(s).expect("small"))
    } else {
        (frac | (1_u128 << FRAC), e_field - BIAS - 112)
    };
    if ex % 2 != 0 {
        sig <<= 1;
        ex -= 1;
    }
    // 57 pairs from the 114-bit radicand, then P zero pairs.
    let (mut root, mut rem) = (0_u128, 0_u128);
    for i in 0..(57 + P) {
        let pair = if i < 57 {
            (sig >> (112 - 2 * i)) & 3
        } else {
            0
        };
        rem = (rem << 2) | pair;
        let trial = (root << 2) | 1;
        if rem >= trial {
            rem -= trial;
            root = (root << 1) | 1;
        } else {
            root <<= 1;
        }
    }
    let len = root.ilog2() + 1;
    let shift = len - 113;
    let mut m = root >> shift;
    let guard = (root >> (shift - 1)) & 1;
    let sticky = (root & ((1_u128 << (shift - 1)) - 1)) != 0 || rem != 0;
    let mut lead = i32::try_from(112 + shift).expect("small") + ex / 2
        - i32::try_from(P).expect("small");
    if guard == 1 && (sticky || m & 1 == 1) {
        m += 1;
        if m == 1_u128 << 113 {
            m >>= 1;
            lead += 1;
        }
    }
    let biased = u128::try_from(lead + BIAS).expect("normal result");
    Quad::from_bits((biased << FRAC) | (m - (1_u128 << FRAC)))
}

/// Floating element of the `A` matrix: `real(RD)` or `real(RQ)`.
trait AElem: Copy + PartialEq {
    fn int(i: i32) -> Self;
    fn zero() -> Self;
    fn from_rd(q: f64) -> Self;
    fn add(self, b: Self) -> Self;
    fn mul(self, b: Self) -> Self;
    fn div(self, b: Self) -> Self;
    fn neg(self) -> Self;
    fn sqrt(self) -> Self;
}

impl AElem for f64 {
    fn int(i: i32) -> Self {
        f64::from(i)
    }
    fn zero() -> Self {
        0.0
    }
    fn from_rd(q: f64) -> Self {
        q
    }
    fn add(self, b: Self) -> Self {
        self + b
    }
    fn mul(self, b: Self) -> Self {
        self * b
    }
    fn div(self, b: Self) -> Self {
        self / b
    }
    fn neg(self) -> Self {
        -self
    }
    fn sqrt(self) -> Self {
        f64::sqrt(self)
    }
}

impl AElem for Quad {
    fn int(i: i32) -> Self {
        Quad::from(i)
    }
    fn zero() -> Self {
        Quad::ZERO
    }
    fn from_rd(q: f64) -> Self {
        Quad::from_f64(q)
    }
    fn add(self, b: Self) -> Self {
        self + b
    }
    fn mul(self, b: Self) -> Self {
        self * b
    }
    fn div(self, b: Self) -> Self {
        self / b
    }
    fn neg(self) -> Self {
        -self
    }
    fn sqrt(self) -> Self {
        qsqrt(self)
    }
}

/// The ten arrays `assemble_A_` fills (`A_1` ... `A_E`).
struct AMatrix<T> {
    a_1: Vec<T>,
    a_2n: Vec<T>,
    a_2d: Vec<T>,
    a_3n: Vec<T>,
    a_3d: Vec<T>,
    a_4n: Vec<T>,
    a_4d: Vec<T>,
    a_5: Vec<T>,
    a_d: Vec<T>,
    a_e: Vec<T>,
}

/// `lambda(q, m, k)` (`:54-69`): the `(m, k)` Hough eigenvalue.
///
/// # Errors
///
/// Errors of [`lambda_matrix`].
pub fn lambda(q: f64, m: i32, k: i32) -> Result<f64, GyreError> {
    lambda_matrix(q, m, k, "BISECT")
}

/// `lambda_matrix_` (`:73-163`).
///
/// # Errors
///
/// Errors of [`lambda_a`].
pub fn lambda_matrix(
    q: f64,
    m: i32,
    k: i32,
    algo: &str,
) -> Result<f64, GyreError> {
    if m == 0 && k == 0 {
        return Ok(0.0);
    }
    let parity = k % 2 == 0;
    let mut n;
    if k >= 0 {
        n = if parity { k / 2 + 1 } else { (k + 1) / 2 + 1 };
        if f64::from(m) * q < 0.0 {
            n += xi(q, m, n, parity);
        }
    } else {
        n = if parity {
            k.abs() / 2
        } else {
            (k - 1).abs() / 2
        };
    }
    let mut lam_a;
    loop {
        lam_a = lambda_a(q, m, k, n, algo)?;
        if lam_a != 0.0 {
            break;
        }
        n *= 2;
    }
    loop {
        let cmp = lambda_a(q, m, k, 2 * n, algo)?;
        if cmp != 0.0 {
            if lam_a == cmp {
                break;
            }
            lam_a = cmp;
        }
        n *= 2;
    }
    Ok(1.0 / lam_a)
}

/// `lambda_A_` (`:167-192`).
///
/// # Errors
///
/// `unrecognized algo` (`@:ABORT`) and the errors of the chosen algorithm.
pub fn lambda_a(
    q: f64,
    m: i32,
    k: i32,
    n: i32,
    algo: &str,
) -> Result<f64, GyreError> {
    match algo {
        "LAPACK" => lambda_a_lapack(q, m, k, n),
        "BISECT" => lambda_a_bisect(q, m, k, n),
        _ => Err(GyreError::Abort("unrecognized algo")),
    }
}

/// `lambda_A_lapack_` (`:196-357`).
///
/// # Errors
///
/// `LA_STEVR` stops (`crate::lapack::stevr::la_stevr_index`); `pure
/// Rossby mode encountered` (`@:ABORT`).
pub fn lambda_a_lapack(
    q: f64,
    m: i32,
    k: i32,
    n: i32,
) -> Result<f64, GyreError> {
    let parity = k % 2 == 0;
    let mut i = if k >= 0 {
        if parity {
            n - k / 2
        } else {
            n - (k - 1) / 2
        }
    } else if parity {
        k.abs() / 2
    } else {
        (k - 1).abs() / 2
    };
    i = (i - xi(q, m, n, parity) - 1).rem_euclid(n) + 1;
    let mut a = assemble_a::<f64>(q, m, n, parity);
    let nn = usize::try_from(n).expect("n >= 1");
    let iu = usize::try_from(i).expect("i >= 1");
    a.a_e[nn - 1] = 0.0;
    if a.a_5[0] == 0.0 {
        // A(1,1) infinite, causing a +inf eigenvalue
        if n > 1 && i < n {
            // LA_STEVR(A_D(2:), A_E(2:), W(:n-1), IL=i, IU=i)
            let mut w = vec![0.0; nn - 1];
            la_stevr_index(&mut a.a_d[1..], &mut a.a_e[1..], &mut w, iu)?;
            Ok(w[0])
        } else {
            Ok(f64::INFINITY)
        }
    } else if a.a_2d[0] == 0.0 && a.a_2n[0] != 0.0 {
        // A(1,1) infinite, causing a -inf eigenvalue
        if n > 1 && i > 1 {
            // LA_STEVR(A_D(2:), A_E(2:), W(2:), IL=i-1, IU=i-1)
            let mut w = vec![0.0; nn - 1];
            la_stevr_index(&mut a.a_d[1..], &mut a.a_e[1..], &mut w, iu - 1)?;
            Ok(w[0])
        } else {
            Ok(f64::NEG_INFINITY)
        }
    } else if a.a_3d[nn - 1] == 0.0 && a.a_3n[nn - 1] != 0.0 {
        // A(n,n) infinite, causing a -inf eigenvalue
        if n > 1 && i > 1 {
            // LA_STEVR(A_D(:n-1), A_E(:n-1), W(2:), IL=i-1, IU=i-1)
            let mut w = vec![0.0; nn - 1];
            la_stevr_index(
                &mut a.a_d[..nn - 1],
                &mut a.a_e[..nn - 1],
                &mut w,
                iu - 1,
            )?;
            Ok(w[0])
        } else {
            Ok(f64::NEG_INFINITY)
        }
    } else {
        // Scan for a 2x2 block of infinite components
        let mut j_inf = 0;
        for j in 1..nn {
            if a.a_3d[j - 1] == 0.0 && a.a_3n[j - 1] != 0.0 {
                j_inf = j;
                break;
            }
        }
        if j_inf != 0 {
            // `print *, q, m, k, j_inf` (list-directed; the text form here
            // is Rust's, not libgfortran's)
            println!(" {q:e} {m} {k} {j_inf}");
            Err(GyreError::Abort("pure Rossby mode encountered"))
        } else {
            // LA_STEVR(A_D, A_E, W, IL=i, IU=i)
            let mut w = vec![0.0; nn];
            la_stevr_index(&mut a.a_d, &mut a.a_e, &mut w, iu)?;
            Ok(w[0])
        }
    }
}

/// `lambda_A_bisect_` (`:361-591`).
///
/// # Errors
///
/// Errors of [`lambda_a_lapack`] (the estimate), `empty matrix`,
/// `P_m not equal to P_a or P_b`.
pub fn lambda_a_bisect(
    q: f64,
    m: i32,
    k: i32,
    n: i32,
) -> Result<f64, GyreError> {
    let lambda_est = if q.abs() < Q_TRANS {
        lambda_a_lapack(q, m, k, n)?
    } else {
        let qt = Q_TRANS.copysign(q);
        1.0 / (lambda_asymp(q, m, k)?
            + (1.0 / lambda_a_lapack(qt, m, k, n)? - lambda_asymp(qt, m, k)?)
                / powi_const(q, 2)?)
    };
    // The Rossby test of upstream (:395); with IEEE the estimate is +/-Inf,
    // so it only fires for a literal +/-HUGE.
    if lambda_est == f64::MAX || lambda_est == -f64::MAX {
        return Ok(lambda_est);
    }
    let parity = k % 2 == 0;
    let a = assemble_a::<Quad>(q, m, n, parity);
    let nn = usize::try_from(n).expect("n >= 1");
    if a.a_5[0] == Quad::ZERO
        || (a.a_2d[0] == Quad::ZERO && a.a_2n[0] != Quad::ZERO)
    {
        bisect_lambda(&a.a_d[1..], &a.a_e[1..], lambda_est)
    } else if a.a_3d[nn - 1] == Quad::ZERO && a.a_3n[nn - 1] != Quad::ZERO {
        bisect_lambda(&a.a_d[..nn - 1], &a.a_e[..nn - 1], lambda_est)
    } else {
        bisect_lambda(&a.a_d, &a.a_e, lambda_est)
    }
}

/// `bisect_lambda_` (`:454-549`).
fn bisect_lambda(
    a_d: &[Quad],
    a_e: &[Quad],
    lambda_est: f64,
) -> Result<f64, GyreError> {
    assert_eq!(a_e.len(), a_d.len(), "CHECK_BOUNDS: SIZE(A_E)");
    let (mut lambda_a, mut lambda_b);
    if lambda_est > 0.0 {
        lambda_a = Quad::from_f64(lambda_est * (1.0 - SQRT_EPS));
        lambda_b = Quad::from_f64(lambda_est * (1.0 + SQRT_EPS));
    } else {
        lambda_a = Quad::from_f64(lambda_est * (1.0 + SQRT_EPS));
        lambda_b = Quad::from_f64(lambda_est * (1.0 - SQRT_EPS));
    }
    let (mut p_a, mut p_b);
    loop {
        p_a = bisect_p(a_d, a_e, lambda_a)?;
        p_b = bisect_p(a_d, a_e, lambda_b)?;
        if p_b == p_a + 1 {
            break;
        } else if p_b > p_a + 1 {
            // Multiple eigenvalues: a bogus value, so that the caller
            // retries at larger n.
            return Ok(0.0);
        }
        let dlambda = lambda_b - lambda_a;
        lambda_a -= dlambda * 0.5;
        lambda_b += dlambda * 0.5;
    }
    loop {
        if lambda_a.to_f64() == lambda_b.to_f64() {
            return Ok(lambda_a.to_f64());
        }
        let lambda_m = (lambda_a + lambda_b) * 0.5;
        let p_m = bisect_p(a_d, a_e, lambda_m)?;
        if p_m == p_a {
            lambda_a = lambda_m;
        } else if p_m == p_b {
            lambda_b = lambda_m;
        } else {
            return Err(GyreError::Abort("P_m not equal to P_a or P_b"));
        }
    }
}

/// `bisect_P_` (`:553-589`): the number of eigenvalues below `lambda`.
fn bisect_p(
    a_d: &[Quad],
    a_e: &[Quad],
    lambda: Quad,
) -> Result<i32, GyreError> {
    assert_eq!(a_e.len(), a_d.len(), "CHECK_BOUNDS: SIZE(A_E)");
    if a_d.is_empty() {
        return Err(GyreError::Assert("empty matrix"));
    }
    let mut q = vec![Quad::ZERO; a_d.len()];
    q[0] = a_d[0] - lambda;
    for i in 1..a_d.len() {
        q[i] = if q[i - 1] != Quad::ZERO {
            (a_d[i] - lambda) - (a_e[i - 1] * a_e[i - 1]) / q[i - 1]
        } else {
            (a_d[i] - lambda) - a_e[i - 1].abs() / eps_q()
        };
    }
    let count = q.iter().filter(|&&v| v < Quad::ZERO).count();
    Ok(i32::try_from(count).expect("small"))
}

/// `lambda_asymp_` (`:595-750`): asymptotic expansions (Townsend 2020).
///
/// # Errors
///
/// `invalid k for prograde modes` (`@:ABORT`).
pub fn lambda_asymp(q: f64, m: i32, k: i32) -> Result<f64, GyreError> {
    if f64::from(m) * q >= 0.0 {
        if k >= 0 {
            let s = k - 1;
            Ok(if s >= 0 {
                lambda_asymp_grav(q, m, s)
            } else {
                lambda_asymp_kelv(q, m)
            })
        } else {
            Err(GyreError::Abort("invalid k for prograde modes"))
        }
    } else if k >= -1 {
        Ok(lambda_asymp_grav(q, m, k + 1))
    } else {
        Ok(lambda_asymp_ross(q, m, -k - 1))
    }
}

fn q3(x: Quad) -> Quad {
    let x2 = x * x;
    x * x2
}

/// `lambda_asymp_grav_` (`:648-687`).
fn lambda_asymp_grav(q: f64, m: i32, s: i32) -> f64 {
    let w = Quad::ONE / Quad::from_f64(q);
    let i2 = Quad::from_f64(0.5) * qi(2 * s + 1);
    let i4 = Quad::from_f64(0.75) * qi(2 * s * (s + 1) + 1);
    let a0 = qi(2 * s + 1);
    let a1 = qi(m) / a0;
    let a2 = qi(m * m) / a0 - qi(m) * a1 / (a0 * a0)
        + qi(2) / a0 * (i4 - a0 * i2)
        + i2
        - i4 / a0;
    let a3 = qi(m) * (a1 * a1 - a0 * a2) / q3(a0)
        - qi(m * m) * a1 / (a0 * a0)
        - qi(2) * a1 / (a0 * a0) * (i4 - a0 * i2)
        - qi(m) / (a0 * a0) * i2
        + a1 / (a0 * a0) * i4;
    let alpha = a0 + a1 * w + a2 * (w * w) + a3 * q3(w);
    (alpha * alpha / (w * w)).to_f64()
}

/// `lambda_asymp_kelv_` (`:689-717`).
fn lambda_asymp_kelv(q: f64, m: i32) -> f64 {
    let w = Quad::ONE / Quad::from_f64(q);
    let a0 = qi(m.abs());
    let a1 = Quad::from_f64(-0.25);
    let alpha = a0 + a1 * w;
    (alpha * alpha).to_f64()
}

/// `lambda_asymp_ross_` (`:719-748`).
fn lambda_asymp_ross(q: f64, m: i32, s: i32) -> f64 {
    let w = Quad::ONE / Quad::from_f64(q);
    let den = 2 * s + 1;
    let a0 = qi(m) / qi(den);
    let a1 = qi(-1 - 4 * (1 + m * m) * s * (s + 1)) / qi(den * den * den);
    let alpha = a0 + a1 * w;
    (alpha * alpha).to_f64()
}

/// `assemble_A_r_` / `assemble_A_q_` (`:756-883`).
fn assemble_a<T: AElem>(q: f64, m: i32, n: i32, parity: bool) -> AMatrix<T> {
    let nn = usize::try_from(n).expect("n >= 1");
    let z = T::zero;
    let mut a = AMatrix {
        a_1: vec![z(); nn],
        a_2n: vec![z(); nn],
        a_2d: vec![z(); nn],
        a_3n: vec![z(); nn],
        a_3d: vec![z(); nn],
        a_4n: vec![z(); nn],
        a_4d: vec![z(); nn],
        a_5: vec![z(); nn],
        a_d: vec![z(); nn],
        a_e: vec![z(); nn],
    };
    let q_ = T::from_rd(q);
    let q2 = q_.mul(q_);
    let mut l_j = if parity { m.abs() } else { m.abs() + 1 };
    let sq = |x: T| x.mul(x);
    for j in 0..nn {
        if l_j == m.abs() {
            let sgn = if m >= 0 { 1 } else { -1 };
            a.a_1[j] = T::int(1).add(T::int(sgn).mul(q_).div(T::int(l_j + 1)));
            a.a_2n[j] = z();
        } else {
            a.a_1[j] = T::int(1)
                .add(T::int(m).mul(q_).div(T::int(l_j).mul(T::int(l_j + 1))));
            a.a_2n[j] = q2
                .mul(sq(T::int(l_j - 1)))
                .mul(T::int(l_j + 1))
                .mul(sq(j_lm::<T>(l_j, m)))
                .div(T::int(l_j))
                .neg();
        }
        a.a_2d[j] = T::int(l_j - 1).mul(T::int(l_j)).add(T::int(m).mul(q_));
        a.a_3n[j] = q2
            .mul(T::int(l_j))
            .mul(sq(T::int(l_j + 2)))
            .mul(sq(j_lm::<T>(l_j + 1, m)))
            .div(T::int(l_j + 1))
            .neg();
        a.a_3d[j] = T::int(l_j + 1).mul(T::int(l_j + 2)).add(T::int(m).mul(q_));
        a.a_4n[j] = q2
            .mul(j_lm::<T>(l_j + 1, m))
            .mul(j_lm::<T>(l_j + 2, m))
            .neg();
        a.a_4d[j] = a.a_3d[j];
        a.a_5[j] = T::int(l_j).mul(T::int(l_j + 1));
        l_j += 2;
    }
    for j in 0..nn - 1 {
        let a_2 = if a.a_2n[j] != z() {
            a.a_2n[j].div(a.a_2d[j])
        } else {
            z()
        };
        let a_3 = if a.a_3n[j] != z() {
            a.a_3n[j].div(a.a_3d[j])
        } else {
            z()
        };
        let a_4 = if a.a_4n[j] != z() {
            a.a_4n[j].div(a.a_4d[j])
        } else {
            z()
        };
        if a.a_5[j] != z() {
            a.a_d[j] = a.a_1[j].add(a_2).add(a_3).div(a.a_5[j]);
        }
        a.a_e[j] = a_4;
    }
    let l = nn - 1;
    let a_2 = if a.a_2n[l] != z() {
        a.a_2n[l].div(a.a_2d[l])
    } else {
        z()
    };
    let a_3 = if a.a_3n[l] != z() && parity {
        a.a_3n[l].div(a.a_3d[l])
    } else {
        z()
    };
    if a.a_5[l] != z() {
        a.a_d[l] = a.a_1[l].add(a_2).add(a_3).div(a.a_5[l]);
    }
    a
}

/// `J_lm_r_` / `J_lm_q_` (`:887-912`).
fn j_lm<T: AElem>(l: i32, m: i32) -> T {
    if m.abs() >= l {
        T::zero()
    } else {
        T::int(l - m)
            .mul(T::int(l + m))
            .div(T::int(2 * l - 1).mul(T::int(2 * l + 1)))
            .sqrt()
    }
}

/// `Xi_` (`:918-954`): the permutation constant (Townsend 1997).
#[must_use]
pub fn xi(q: f64, m: i32, n: i32, parity: bool) -> i32 {
    let mut xi = 0;
    if -f64::from(m) * q > 0.0 {
        let mut l_j = if parity { m.abs() } else { m.abs() + 1 };
        for _ in 1..=n {
            if -f64::from(m) * q > f64::from(l_j + 1) * f64::from(l_j + 2) {
                xi += 1;
            }
            l_j += 2;
        }
        if !parity
            && -f64::from(m) * q > f64::from(m.abs()) * f64::from(m.abs() + 1)
        {
            xi += 1;
        }
    }
    xi
}
