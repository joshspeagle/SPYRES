//! Compensated summation, binary search, sorting, and quadratic interpolation.
//!
//! Ports utility solvers from `num/public/num_lib.f90`, including Knuth
//! `two_sum`, Neumaier compensated summation, ascending and descending
//! `binary_search`, index permutation sorting `qsort_index`, linear
//! root-finding `find0`, quadratic root-finding `find0_quadratic`, and
//! quadratic maximum interpolation `find_max_quadratic`.

use crate::NumError;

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
    let a = (x1 * y2) - (x2 * y1);
    let b = y2 - y1;
    let mut x = if ((a.abs() >= b.abs() * 1.0e99)
        && ((y1 >= 0.0 && y2 <= 0.0) || (y1 <= 0.0 && y2 >= 0.0)))
        || b == 0.0
    {
        0.5 * (x1 + x2)
    } else {
        a / b
    };
    if y1 * y2 <= 0.0 {
        let hi = x1.max(x2);
        let lo = x1.min(x2);
        if x > hi {
            x = hi;
        }
        if x < lo {
            x = lo;
        }
    }
    x
}

/// Finds the root of the quadratic polynomial passing through $(x_1, y_1)$,
/// $(x_2, y_2)$, and $(x_3, y_3)$ ($x_1 < x_2 < x_3$ or $x_1 > x_2 > x_3$)
/// that lies within the interval $[x_1, x_3]$ when $y_1$ and $y_3$ bracket
/// zero.
///
/// # Errors
///
/// Returns [`NumError::InvalidParameter`] if the abscissas are not strictly
/// ordered or $y_1, y_3$ do not bracket zero.
pub fn find0_quadratic(
    x1: f64,
    y1: f64,
    x2: f64,
    y2: f64,
    x3: f64,
    y3: f64,
) -> Result<(f64, f64), NumError> {
    if !y1.is_finite() || !y2.is_finite() || !y3.is_finite() {
        return Err(NumError::NonFiniteValue(
            "non-finite ordinate in find0_quadratic",
        ));
    }
    if !((x1 < x2 && x2 < x3) || (x1 > x2 && x2 > x3)) {
        return Err(NumError::InvalidParameter(
            "x1, x2, x3 must be strictly monotonic in find0_quadratic",
        ));
    }
    if y1 == 0.0 {
        return Ok((x1, 0.0));
    }
    if y2 == 0.0 {
        return Ok((x2, 0.0));
    }
    if y3 == 0.0 {
        return Ok((x3, 0.0));
    }
    if (y1 > 0.0 && y3 > 0.0) || (y1 < 0.0 && y3 < 0.0) {
        return Err(NumError::InvalidParameter(
            "y1 and y3 must bracket zero in find0_quadratic",
        ));
    }
    let dx12 = x2 - x1;
    let dx23 = x3 - x2;
    let dx13 = x3 - x1;
    let b = (y2 - y1) / dx12;
    let c = ((y3 - y2) / dx23 - b) / dx13;
    // Newton form: p(x) = y1 + b*(x - x1) + c*(x - x1)*(x - x2)
    // Expanded in dx = x - x1: c*dx^2 + (b - c*dx12)*dx + y1 = 0
    let a_q = c;
    let b_q = b - c * dx12;
    let c_q = y1;
    if a_q.abs() < 1e-15 * b_q.abs() {
        if !x1.is_finite() || !x3.is_finite() {
            return Err(NumError::NonFiniteValue(
                "non-finite abscissa in find0_quadratic",
            ));
        }
        return Ok((find0(x1, y1, x3, y3), 0.0));
    }
    let disc = b_q * b_q - 4.0 * a_q * c_q;
    if disc < 0.0 {
        return Err(NumError::InvalidParameter("negative discriminant"));
    }
    let s = disc.sqrt();
    let xmin = x1.min(x3);
    let xmax = x1.max(x3);
    for sign in [1.0_f64, -1.0_f64] {
        let dx = (-b_q + sign * s) / (2.0 * a_q);
        let cand = x1 + dx;
        if cand >= xmin - 1e-12 && cand <= xmax + 1e-12 {
            let y_cand = y1 + b * (cand - x1) + c * (cand - x1) * (cand - x2);
            return Ok((cand.clamp(xmin, xmax), y_cand));
        }
    }
    Err(NumError::BracketingFailed(
        "no quadratic root inside [x1, x3]",
    ))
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
    let dx1 = x2 - x1;
    let dx2 = x3 - x2;
    // f(dx) = a + b dx + c dx^2; dx = x - x1 (`num/public/num_lib.f90:568-574`)
    let a = y1;
    let b = (y2 - y1) / dx1
        + (y2 - y1) / (dx1 + dx2)
        + (dx1 / dx2) * (y2 - y3) / (dx1 + dx2);
    let c =
        (dx2 * y1 - dx1 * y2 - dx2 * y2 + dx1 * y3) / (dx1 * dx2 * (dx1 + dx2));
    let dxmax = -(b / (2.0 * c));
    let xmax = dxmax + x1;
    let ymax = a + dxmax * (b + dxmax * c);
    if ymax < y2 {
        ierr = -1;
    }
    // Deferred upstream bug #671: `num/public/num_lib.f90:576` tests
    // `y2 < max(y1, y2)` rather than `y2 < max(y1, y3)`. Reproduce verbatim
    // until v0.1.0.
    if y2 < y1.max(y2) {
        ierr = -1;
    }
    if !((x1 < x2 && x2 < x3) || (x1 > x2 && x2 > x3)) {
        ierr = -1;
    }
    (xmax, ymax, ierr)
}

/// Solves for the two-piece linear expansion coefficients $(a_0, a_1, a_2)$
/// at $x$ on a monotonic 3-point grid $(x_0, x_1, x_2)$ such that
/// $f(x) = a_0 f(x_0) + a_1 f(x_1) + a_2 f(x_2)$ (`two_piece_linear_coeffs`
/// in `num/public/num_lib.f90:580-613`).
///
/// Ported in upstream's order of operations: on the segment containing `x`
/// the weight of the *far* node is computed first, as
/// `min(1, max(0, (x - x0)/(x1 - x0)))` or `min(1, max(0, (x - x1)/(x2 - x1)))`,
/// and the near node takes `1 - weight`. A query outside `[x0, x2]` takes the
/// nearest endpoint's coefficients, as upstream does.
///
/// # Errors
///
/// Returns [`NumError::InvalidParameter`] if `(x0, x1, x2)` is not strictly
/// monotonic (upstream `ierr = -1`), or if `x` is NaN, where upstream falls
/// through every branch and leaves the coefficients unset (`#169`, deferred `#696`).
pub fn two_piece_linear_coeffs(
    x: f64,
    x0: f64,
    x1: f64,
    x2: f64,
) -> Result<(f64, f64, f64), NumError> {
    let unset = || {
        NumError::InvalidParameter(
            "two_piece_linear_coeffs: x is NaN, coefficients unset upstream",
        )
    };
    if x0 < x1 && x1 < x2 {
        if x <= x0 {
            Ok((1.0, 0.0, 0.0))
        } else if x >= x2 {
            Ok((0.0, 0.0, 1.0))
        } else if x <= x1 {
            let a1 = 1.0_f64.min(0.0_f64.max((x - x0) / (x1 - x0)));
            Ok((1.0 - a1, a1, 0.0))
        } else if x < x2 {
            let a2 = 1.0_f64.min(0.0_f64.max((x - x1) / (x2 - x1)));
            Ok((0.0, 1.0 - a2, a2))
        } else {
            Err(unset())
        }
    } else if x0 > x1 && x1 > x2 {
        if x >= x0 {
            Ok((1.0, 0.0, 0.0))
        } else if x <= x2 {
            Ok((0.0, 0.0, 1.0))
        } else if x >= x1 {
            let a1 = 1.0_f64.min(0.0_f64.max((x - x0) / (x1 - x0)));
            Ok((1.0 - a1, a1, 0.0))
        } else if x > x2 {
            let a2 = 1.0_f64.min(0.0_f64.max((x - x1) / (x2 - x1)));
            Ok((0.0, 1.0 - a2, a2))
        } else {
            Err(unset())
        }
    } else {
        Err(NumError::InvalidParameter(
            "two_piece_linear_coeffs: (x0, x1, x2) not strictly monotonic",
        ))
    }
}
