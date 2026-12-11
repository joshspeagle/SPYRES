//! Compensated summation, binary search, sorting, and quadratic interpolation.
//!
//! Ports utility solvers from `num/public/num_lib.f90`, including Knuth
//! `two_sum`, Neumaier compensated summation, ascending and descending
//! `binary_search`, index permutation sorting `qsort_index`, linear
//! root-finding `find0`, and quadratic maximum interpolation
//! `find_max_quadratic`.

use spyres_autodiff::{f_max_mesa, f_min_mesa};
use spyres_math::{f_add_mesa, f_div_mesa, f_mul_mesa, f_sub_mesa};

/// Exact Knuth 2Sum transformation returning `(sum, error)` such that
/// $s + e = a + b$ in exact real arithmetic without extended-precision
/// hardware.
#[must_use]
pub fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let v = s - a;
    let e = (a - (s - v)) + (b - v);
    (s, e)
}

/// Evaluates the Neumaier compensated sum of `values` in `f64`.
///
/// Tracks the low-order rounding residual in a separate accumulator `comp`
/// regardless of the relative magnitudes of the running sum and the next term.
#[must_use]
pub fn neumaier_sum(values: &[f64]) -> f64 {
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    for &x in values {
        let t = sum + x;
        if sum.abs() >= x.abs() {
            comp += (sum - t) + x;
        } else {
            comp += (x - t) + sum;
        }
        sum = t;
    }
    sum + comp
}

fn binary_search_1based_impl<T, Le, Lt>(
    vec: &[T],
    val: T,
    hint: isize,
    le: Le,
    lt: Lt,
) -> isize
where
    T: Copy + PartialEq,
    Le: Fn(T, T) -> bool,
    Lt: Fn(T, T) -> bool,
{
    let n = vec.len();
    let n_isize = n as isize;
    if lt(val, vec[0]) {
        return 0;
    }
    if val == vec[0] {
        return 1;
    }
    if le(vec[n - 1], val) {
        return n_isize;
    }

    if hint > 0 && hint < n_isize {
        let h = hint as usize;
        if le(vec[h - 1], val) && lt(val, vec[h]) {
            return hint;
        }
    }

    let mut first = 1_isize;
    let mut last = n_isize - 1;
    let mut loc = -1_isize;
    while first <= last {
        let mid = isize::midpoint(first, last);
        let m = mid as usize;
        if le(vec[m - 1], val) {
            if lt(val, vec[m]) {
                loc = mid;
                break;
            }
            first = mid + 1;
        } else {
            last = mid - 1;
        }
    }
    loc
}

/// 1-based monotonic search matching MESA `binary_search`
/// (`num/public/num_binary_search.dek:12-89`).
///
/// Direction is chosen from `vec[n - 1] < vec[0]` (decreasing) vs the `else`
/// branch (increasing, including when either endpoint is `NaN`).
/// - If `vec.len() <= 1`, returns `vec.len() as isize`.
/// - For increasing `vec`: returns `0` if `val < vec[0]`, `1` if
///   `val == vec[0]`, `n as isize` if `val >= vec[n - 1]`, or `loc` in
///   `1..=n - 1` with `vec[loc - 1] <= val < vec[loc]`.
/// - For decreasing `vec`: returns `0` if `val > vec[0]`, `1` if
///   `val == vec[0]`, `n as isize` if `val <= vec[n - 1]`, or `loc` in
///   `1..=n - 1` with `vec[loc - 1] >= val > vec[loc]`.
/// - Returns `-1` if bisection terminates without finding an interval (for
///   example on `NaN` queries or `NaN` elements visited in `vec`).
///
/// When `0 < hint && hint < vec.len() as isize`, probes interval `hint`
/// (`vec[hint - 1]` and `vec[hint]`) directly before bisecting.
#[must_use]
pub fn binary_search_1based(vec: &[f64], val: f64, hint: isize) -> isize {
    let n = vec.len();
    if n <= 1 {
        return n as isize;
    }
    if vec[n - 1] < vec[0] {
        binary_search_1based_impl(vec, val, hint, |a, b| a >= b, |a, b| a > b)
    } else {
        binary_search_1based_impl(vec, val, hint, |a, b| a <= b, |a, b| a < b)
    }
}

/// Generic 1-based search shared by the three precision variants.
fn binary_search_generic<T: Copy + PartialOrd>(
    vec: &[T],
    val: T,
    hint: isize,
) -> isize {
    let n = vec.len();
    if n <= 1 {
        return n as isize;
    }
    if vec[n - 1] < vec[0] {
        binary_search_1based_impl(vec, val, hint, |a, b| a >= b, |a, b| a > b)
    } else {
        binary_search_1based_impl(vec, val, hint, |a, b| a <= b, |a, b| a < b)
    }
}

/// `binary_search_sg` (`num/public/num_binary_search.dek:102-179`): the
/// `real(sp)` variant of [`binary_search_1based`].
#[must_use]
pub fn binary_search_sg(vec: &[f32], val: f32, hint: isize) -> isize {
    binary_search_generic(vec, val, hint)
}

/// `binary_search_qp` (`num/public/num_binary_search.dek:182-259`): the
/// `real(qp)` variant of [`binary_search_1based`].
#[must_use]
pub fn binary_search_qp(
    vec: &[spyres_math::Quad],
    val: spyres_math::Quad,
    hint: isize,
) -> isize {
    binary_search_generic(vec, val, hint)
}

/// Locates the 0-based interval index `k` in `vec`, delegating to
/// [`binary_search_1based`] (`num/public/num_binary_search.dek:12-89`).
///
/// Maps `loc > 0` to `Some(loc - 1)` (`0..=n - 1`) and `loc <= 0` (`0` when
/// `n == 0` or `val` lies before `vec[0]`, and `-1` when bisection exits on
/// `NaN`) to `None`.
///
/// When `hint` is `Some(h)` with `h + 1 < vec.len()`, probes interval `h`
/// (`vec[h]` and `vec[h + 1]`) directly before bisecting.
#[must_use]
pub fn binary_search(
    vec: &[f64],
    val: f64,
    hint: Option<usize>,
) -> Option<usize> {
    let hint_1 = hint.map_or(0_isize, |h| {
        h.checked_add(1)
            .and_then(|v| isize::try_from(v).ok())
            .unwrap_or(0)
    });
    let loc = binary_search_1based(vec, val, hint_1);
    if loc > 0 {
        Some((loc - 1) as usize)
    } else {
        None
    }
}

/// Returns the 0-based permutation indices sorting `vals` in non-decreasing
/// order (`vals[idx[k]] <= vals[idx[k + 1]]`): `qsort`
/// (`num/public/num_lib.f90:450-455`), which calls
/// [`crate::qsort::sortp_dp`].
#[must_use]
pub fn qsort_index(vals: &[f64]) -> Vec<usize> {
    let n = vals.len();
    let mut index = vec![0_i32; n];
    crate::qsort::sortp_dp(n, &mut index, vals);
    index.iter().map(|&i| (i - 1) as usize).collect()
}

/// `qsort_strings` (`num/public/num_lib.f90:457-462`).
pub fn qsort_strings(index: &mut [i32], n: usize, strings: &[&str]) {
    crate::qsort::sortp_string(n, index, strings);
}

/// `qsort_string_index` (`num/public/num_lib.f90:464-470`).
pub fn qsort_string_index(
    index: &mut [i32],
    n: usize,
    string_index: &[i32],
    strings: &[&str],
) {
    crate::qsort::sortp_string_index(n, index, string_index, strings);
}

/// Evaluates linear interpolation between `(x1, y1)` and `(x2, y2)` at `x`.
#[must_use]
pub fn linear_interp(x1: f64, y1: f64, x2: f64, y2: f64, x: f64) -> f64 {
    if x2 == x1 {
        return f64::midpoint(y1, y2);
    }
    y1 + (y2 - y1) * (x - x1) / (x2 - x1)
}

/// Finds the abscissa $x$ where the line through $(x_1, y_1)$ and $(x_2, y_2)$
/// crosses zero (`find0` in `num/public/num_lib.f90:517-534`).
///
/// Mirrors upstream MESA `26.4.1` verbatim:
/// - Computes `a = (x1 * y2) - (x2 * y1)` and `b = y2 - y1` with no early
///   `y1 == 0` / `y2 == 0` short-circuit or finiteness error.
/// - Falls back to `0.5 * (x1 + x2)` when `b == 0.0` or when
///   `|a| >= |b| * 1.0e99` while `y1` and `y2` do not share a strict sign.
/// - Extrapolates linearly (`a / b`) when `y1 * y2 > 0.0` and `b != 0.0`.
/// - Clamps `x` to `[min(x1, x2), max(x1, x2)]` only when `y1 * y2 <= 0.0`,
///   propagating `NaN` and `Inf` directly.
// `0.5 * (x1 + x2)` matches Fortran `0.5d0*(xx1 + xx2)` overflow semantics;
// `f64::midpoint` would avoid overflow and diverge from MESA 26.4.1.
#[allow(clippy::manual_midpoint)]
#[must_use]
pub fn find0(x1: f64, y1: f64, x2: f64, y2: f64) -> f64 {
    // Verbatim `num/public/num_lib.f90:521-533`.
    let a = f_sub_mesa(f_mul_mesa(x1, y2), f_mul_mesa(x2, y1));
    let b = f_sub_mesa(y2, y1);
    let mut x = if ((a.abs() >= f_mul_mesa(b.abs(), 1.0e99))
        && ((y1 >= 0.0 && y2 <= 0.0) || (y1 <= 0.0 && y2 >= 0.0)))
        || b == 0.0
    {
        f_mul_mesa(0.5, f_add_mesa(x1, x2))
    } else {
        f_div_mesa(a, b)
    };
    if y1 * y2 <= 0.0 {
        // `num_lib.f90:531-532` as `num_lib.o` evaluates them
        // (`__num_lib_MOD_find0+0x98..0xa8`): `minsd x1,x2`, `maxsd x1,x2`,
        // `minsd max,x`, `maxsd min,that`.
        let lo = f_min_mesa(x1, x2);
        let hi = f_max_mesa(x1, x2);
        x = f_max_mesa(lo, f_min_mesa(hi, x));
    }
    x
}

/// Finds the location and value `(xmax, ymax, ierr)` of the maximum of the
/// quadratic fit to `(x1, y1)`, `(x2, y2)`, and `(x3, y3)`
/// (`find_max_quadratic` in `num/public/num_lib.f90:558-578`).
///
/// Computes `dx1`, `dx2`, `a`, `b`, `c`, `dxmax`, `xmax`, and `ymax` in
/// upstream's exact expression order, then applies upstream's three tests
/// (`ymax < y2`, `y2 < max(y1, y2)` per deferred upstream bug `#671`, and
/// strict monotonicity of `(x1, x2, x3)`), setting `ierr = -1` when any test
/// fails while still returning the computed `(xmax, ymax)`.
#[must_use]
pub fn find_max_quadratic(
    x1: f64,
    y1: f64,
    x2: f64,
    y2: f64,
    x3: f64,
    y3: f64,
) -> (f64, f64, i32) {
    let mut ierr = 0_i32;
    // Operand order of each `+ - * /` as `__num_lib_MOD_find_max_quadratic`
    // of `num_lib.o` evaluates it (`subsd`/`mulsd`/`divsd`/`addsd dst, src`,
    // offsets from the symbol; `f_*_mesa(dst, src)`), which fixes the NaN bits.
    let dx1 = f_sub_mesa(x2, x1); // +0x1e
    let dx2 = f_sub_mesa(x3, x2); // +0x31
    let dy23 = f_sub_mesa(y2, y3); // +0x36
    let dy21 = f_sub_mesa(y2, y1); // +0x3f
    let y3dx1 = f_mul_mesa(y3, dx1); // +0x43
    let r = f_div_mesa(dx1, dx2); // +0x51
    let sdx = f_add_mesa(dx1, dx2); // +0x56
    let r_dy23 = f_mul_mesa(r, dy23); // +0x5b
    let q1 = f_div_mesa(dy21, dx1); // +0x65
    let q2 = f_div_mesa(dy21, sdx); // +0x6a
    let t3 = f_div_mesa(r_dy23, sdx); // +0x6f
    let q12 = f_add_mesa(q2, q1); // +0x74
    let y2dx1 = f_mul_mesa(y2, dx1); // +0x7e
    let dx1dx2 = f_mul_mesa(dx1, dx2); // +0x83
    let den = f_mul_mesa(dx1dx2, sdx); // +0x88
                                       // f(dx) = a + b dx + c dx^2; dx = x - x1 (`num/public/num_lib.f90:568-574`)
    let a = y1;
    let b = f_add_mesa(t3, q12); // +0x92
    let dx2y1 = f_mul_mesa(dx2, y1); // +0x9b
    let m1 = f_sub_mesa(dx2y1, y2dx1); // +0x9f
    let y2dx2 = f_mul_mesa(y2, dx2); // +0xa9
    let m2 = f_sub_mesa(m1, y2dx2); // +0xb3
    let num = f_add_mesa(m2, y3dx1); // +0xb8
    let c = f_div_mesa(num, den); // +0xbd
    let two_c = f_add_mesa(c, c); // +0xc5 (`2*c`)
    let t = f_div_mesa(b, two_c); // +0xc9
    let dxmax = -t; // +0xd3 (`xorpd`)
                    // `xmax = dxmax + x1` with `dxmax = -b/(2c)` is `subsd x1, t` (+0xdb).
    let xmax = f_sub_mesa(x1, t);
    let cd = f_mul_mesa(c, dxmax); // +0xe0
    let bcd = f_add_mesa(cd, b); // +0xee
    let prod = f_mul_mesa(bcd, dxmax); // +0xf2
    let ymax = f_add_mesa(prod, a); // +0xf6
    if ymax < y2 {
        ierr = -1;
    }
    // Deferred upstream bug #671: `num/public/num_lib.f90:576` tests
    // `y2 < max(y1, y2)` rather than `y2 < max(y1, y3)`. Reproduce verbatim
    // until v0.1.0.
    if y2 < f_max_mesa(y1, y2) {
        ierr = -1;
    }
    if !((x1 < x2 && x2 < x3) || (x1 > x2 && x2 > x3)) {
        ierr = -1;
    }
    (xmax, ymax, ierr)
}
