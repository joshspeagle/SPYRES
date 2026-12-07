// SPDX-License-Identifier: GPL-3.0-only
//! ForUM 1.0.4 helpers that GYRE 8.1 calls (`forum/forum/src/lib/order_m.fypp`
//! in MESA 26.4.1): `sort_indices`, `unique_indices` and `locate` for
//! arrays of any ordered type (`integer(IS/ID)`, `real(RS/RD)` and, through
//! [`FStr`], `character(*)`). ForUM's `reallocate` is plain resizing that keeps the
//! leading elements; ports use `Vec::resize`.
//!
//! Indices are Fortran-style (1-based) to keep the algorithms verbatim.

/// A Fortran `character(*)` value: comparisons pad the shorter operand with
/// blanks and compare bytes in the ASCII collating sequence, as gfortran's
/// `_gfortran_compare_string` does.
#[derive(Debug, Clone, Copy)]
pub struct FStr<'a>(pub &'a str);

impl FStr<'_> {
    fn order(self, other: Self) -> std::cmp::Ordering {
        let (a, b) = (self.0.as_bytes(), other.0.as_bytes());
        for i in 0..a.len().max(b.len()) {
            let ca = a.get(i).copied().unwrap_or(b' ');
            let cb = b.get(i).copied().unwrap_or(b' ');
            if ca != cb {
                return ca.cmp(&cb);
            }
        }
        std::cmp::Ordering::Equal
    }
}

impl PartialEq for FStr<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.order(*other).is_eq()
    }
}

impl PartialOrd for FStr<'_> {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.order(*other))
    }
}

/// `sort_indices(x [, descend])`: Knuth's list merge sort (Algorithm L,
/// TAOCP Vol. 3), stable for ties, labels and variables as upstream.
///
/// Returns 1-based indices that sort `x` ascending (or the reverse when
/// `descend`).
///
/// # Panics
///
/// Panics if `x` has more than `i32::MAX - 2` elements.
#[must_use]
#[allow(clippy::many_single_char_names)]
pub fn sort_indices<T: PartialOrd + Copy>(x: &[T], descend: bool) -> Vec<i32> {
    let n = x.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![1];
    }
    let ni = i32::try_from(n).expect("array too long");
    // L(0:N+1)
    let mut l = vec![0_i32; n + 2];
    let at = |i: i32| usize::try_from(i).expect("negative index");
    let xv = |i: i32| x[at(i) - 1];
    // L1: prepare two lists
    l[0] = 1;
    for i in 1..=ni - 2 {
        l[at(i)] = -(i + 2);
    }
    l[n - 1] = 0;
    l[n] = 0;
    l[n + 1] = 2;
    // L2: begin new pass
    'l2: loop {
        let mut s: i32 = 0;
        let mut t: i32 = ni + 1;
        let mut p = l[at(s)];
        let mut q = l[at(t)];
        if q == 0 {
            break 'l2;
        }
        // L3: compare K_p : K_q
        loop {
            if xv(p) > xv(q) {
                // L6: advance q
                l[at(s)] = isign(q, l[at(s)]);
                s = q;
                q = l[at(q)];
                if q > 0 {
                    continue;
                }
                // L7: complete the sublist
                l[at(s)] = p;
                s = t;
                loop {
                    t = p;
                    p = l[at(p)];
                    if p <= 0 {
                        break;
                    }
                }
            } else {
                // L4: advance p
                l[at(s)] = isign(p, l[at(s)]);
                s = p;
                p = l[at(p)];
                if p > 0 {
                    continue;
                }
                // L5: complete the sublist
                l[at(s)] = q;
                s = t;
                loop {
                    t = q;
                    q = l[at(q)];
                    if q <= 0 {
                        break;
                    }
                }
            }
            // L8: end of pass?
            p = -p;
            q = -q;
            if q == 0 {
                l[at(s)] = isign(p, l[at(s)]);
                l[at(t)] = 0;
                break;
            }
        }
    }
    let mut idx = vec![0_i32; n];
    idx[0] = l[0];
    for i in 1..n {
        idx[i] = l[at(idx[i - 1])];
    }
    if descend {
        idx.reverse();
    }
    idx
}

/// Fortran integer `SIGN(a, b)`: `|a|` with the sign of `b` (`b = 0` counts
/// as positive).
#[inline]
fn isign(a: i32, b: i32) -> i32 {
    if b >= 0 {
        a.abs()
    } else {
        -a.abs()
    }
}

/// Fortran `MINVAL(x)` for a rank-1 real array as `gyre_mesa_m.o` compiles it
/// in `get_modes` (+0x1b99 to +0x1c16): the first element that is not NaN
/// seeds the result, each later element `e` replaces it only when
/// `e < result` (`minsd`, so a NaN element keeps the result), an all-NaN
/// array gives the quiet NaN `0x7ff8000000000000`, and an empty array gives
/// `+HUGE`.
#[must_use]
pub fn minval(x: &[f64]) -> f64 {
    if x.is_empty() {
        return f64::MAX;
    }
    let Some(i) = x.iter().position(|v| !v.is_nan()) else {
        return f64::from_bits(0x7ff8_0000_0000_0000);
    };
    let mut r = x[i];
    for &e in &x[i + 1..] {
        r = if e < r { e } else { r };
    }
    r
}

/// Fortran `MAXVAL(x)` for a rank-1 real array as `gyre_mesa_m.o` compiles it
/// in `get_modes` (+0x1c1e to +0x1c94): as [`minval`] with `maxsd`, and an
/// empty array gives `-HUGE`.
#[must_use]
pub fn maxval(x: &[f64]) -> f64 {
    if x.is_empty() {
        return -f64::MAX;
    }
    let Some(i) = x.iter().position(|v| !v.is_nan()) else {
        return f64::from_bits(0x7ff8_0000_0000_0000);
    };
    let mut r = x[i];
    for &e in &x[i + 1..] {
        r = if e > r { e } else { r };
    }
    r
}

/// `unique_indices(x [, descend])`.
///
/// # Panics
///
/// Panics if `x` has more than `i32::MAX - 2` elements.
#[must_use]
#[allow(clippy::float_cmp)]
pub fn unique_indices<T: PartialOrd + Copy>(
    x: &[T],
    descend: bool,
) -> Vec<i32> {
    let mut idx = sort_indices(x, false);
    if idx.is_empty() {
        return idx;
    }
    let at = |i: i32| usize::try_from(i - 1).expect("bad index");
    let mut n = 1_usize;
    for i in 1..idx.len() {
        if x[at(idx[i])] != x[at(idx[n - 1])] {
            n += 1;
            idx[n - 1] = idx[i];
        }
    }
    idx.truncate(n);
    if descend {
        idx.reverse();
    }
    idx
}

/// `locate(x, x_loc, i_loc [, right])`: bracketing search in ascending `x`
/// starting from the guess `i_loc` (1-based, updated in place):
/// `x(i_loc) <= x_loc < x(i_loc+1)` (left) or
/// `x(i_loc-1) < x_loc <= x(i_loc)` (right); `0` below, `n+1` above.
///
/// # Panics
///
/// Panics if `x` is empty or has more than `i32::MAX - 1` elements.
pub fn locate<T: PartialOrd + Copy>(
    x: &[T],
    x_loc: T,
    i_loc: &mut i32,
    right: bool,
) {
    let n = i32::try_from(x.len()).expect("array too long");
    let xv = |i: i32| x[usize::try_from(i - 1).expect("bad index")];
    if x_loc < xv(1) {
        *i_loc = 0;
    } else if x_loc > xv(n) {
        *i_loc = n + 1;
    } else if right {
        locate_r(x, n, x_loc, i_loc);
    } else {
        locate_l(x, n, x_loc, i_loc);
    }
}

fn locate_l<T: PartialOrd + Copy>(x: &[T], n: i32, x_loc: T, i_loc: &mut i32) {
    let xv = |i: i32| x[usize::try_from(i - 1).expect("bad index")];
    let (mut i_lo, mut i_hi);
    if *i_loc < 1 || *i_loc > n {
        i_lo = 0;
        i_hi = n + 1;
    } else {
        let mut di = 1;
        if x_loc >= xv(*i_loc) {
            i_lo = *i_loc;
            loop {
                i_hi = i_lo + di;
                if i_hi > n {
                    i_hi = n + 1;
                    break;
                }
                if x_loc < xv(i_hi) {
                    break;
                }
                i_lo = i_hi;
                di *= 2;
            }
        } else {
            i_hi = *i_loc;
            loop {
                i_lo = i_hi - di;
                if i_lo < 1 {
                    i_lo = 0;
                    break;
                }
                if x_loc >= xv(i_lo) {
                    break;
                }
                i_hi = i_lo;
                di *= 2;
            }
        }
    }
    while i_hi - i_lo > 1 {
        let i_mid = (i_hi + i_lo) / 2;
        if x_loc >= xv(i_mid) {
            i_lo = i_mid;
        } else {
            i_hi = i_mid;
        }
    }
    *i_loc = i_lo;
}

fn locate_r<T: PartialOrd + Copy>(x: &[T], n: i32, x_loc: T, i_loc: &mut i32) {
    let xv = |i: i32| x[usize::try_from(i - 1).expect("bad index")];
    let (mut i_lo, mut i_hi);
    if *i_loc < 1 || *i_loc > n {
        i_lo = 0;
        i_hi = n + 1;
    } else {
        let mut di = 1;
        if x_loc <= xv(*i_loc) {
            i_hi = *i_loc;
            loop {
                i_lo = i_hi - di;
                if i_lo < 1 {
                    i_lo = 0;
                    break;
                }
                if x_loc > xv(i_lo) {
                    break;
                }
                i_hi = i_lo;
                di *= 2;
            }
        } else {
            i_lo = *i_loc;
            loop {
                i_hi = i_lo + di;
                if i_hi > n {
                    i_hi = n + 1;
                    break;
                }
                if x_loc <= xv(i_hi) {
                    break;
                }
                i_lo = i_hi;
                di *= 2;
            }
        }
    }
    while i_hi - i_lo > 1 {
        let i_mid = (i_hi + i_lo) / 2;
        if x_loc <= xv(i_mid) {
            i_hi = i_mid;
        } else {
            i_lo = i_mid;
        }
    }
    *i_loc = i_hi;
}

/// `locate_uniform(x_0, dx, x_loc, i_loc [, right])`
/// (`order_m.fypp:509-550`, `real(RD)` instance): index of `x_loc` on the
/// uniform grid `x_0 + (i-1)*dx`.
///
/// `CEILING` and `FLOOR` return default integers; a quotient outside that
/// range is undefined upstream and panics here.
///
/// # Panics
///
/// Panics if `(x_loc - x_0)/dx` is not finite or exceeds the `i32` range.
#[must_use]
pub fn locate_uniform(x_0: f64, dx: f64, x_loc: f64, right: bool) -> i32 {
    let q = (x_loc - x_0) / dx;
    let to_i = |v: f64| -> i32 {
        assert!(v.abs() < f64::from(i32::MAX), "locate_uniform out of range");
        // The range check above makes the truncating conversion exact.
        #[allow(clippy::cast_possible_truncation)]
        {
            v as i32
        }
    };
    let mut i_loc;
    if right {
        i_loc = to_i(q.ceil()) + 1;
        if x_0 + f64::from(i_loc - 2) * dx >= x_loc {
            i_loc -= 1;
        }
        if x_0 + f64::from(i_loc - 1) * dx < x_loc {
            i_loc += 1;
        }
    } else {
        i_loc = to_i(q.floor()) + 1;
        if x_0 + f64::from(i_loc - 1) * dx > x_loc {
            i_loc -= 1;
        }
        if x_0 + f64::from(i_loc) * dx <= x_loc {
            i_loc += 1;
        }
    }
    i_loc
}
