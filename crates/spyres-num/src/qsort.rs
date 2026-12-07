//! Quicksort plus insertion sort over an index array
//! (`num/private/mod_qsort.f90` and its `qsort_inline.inc`).
//!
//! `qsort_inline.inc` is a body that each `sortp_*` procedure includes with
//! its own `init`, `less_than`, `swap` and `rshift`; here that body is
//! [`qsort_inline`] over the [`QsortOps`] trait, and each `sortp_*` function
//! supplies the four operations. All indices are 1-based as upstream's.

#![allow(clippy::manual_midpoint)]

use std::cmp::Ordering;

/// `QSORT_STACK_SIZE` (`qsort_inline.inc:84`).
const QSORT_STACK_SIZE: usize = 32;
/// `QSORT_THRESHOLD` (`qsort_inline.inc:84`).
const QSORT_THRESHOLD: isize = 10;

/// The four internal procedures `qsort_inline.inc` requires.
pub trait QsortOps {
    /// `init()`.
    fn init(&mut self);
    /// `less_than(a, b)` for 1-based positions.
    fn less_than(&self, a: isize, b: isize) -> bool;
    /// `swap(a, b)`.
    fn swap(&mut self, a: isize, b: isize);
    /// `rshift(left, right)`.
    fn rshift(&mut self, left: isize, right: isize);
}

/// The body of `qsort_inline.inc:78-193` for `array_size` elements.
///
/// # Panics
///
/// Panics if the partition stack of 32 entries overflows, as upstream's
/// fixed-size array would be overrun.
pub fn qsort_inline<S: QsortOps>(array_size: usize, ops: &mut S) {
    let array_size = array_size as isize;
    let mut stack = [(0_isize, 0_isize); QSORT_STACK_SIZE];
    ops.init();

    if array_size > QSORT_THRESHOLD {
        let mut low = 1_isize;
        let mut high = array_size;
        let mut stack_top = 0_usize;
        loop {
            let mut mid = (low + high) / 2;
            if ops.less_than(mid, low) {
                ops.swap(mid, low);
            }
            if ops.less_than(high, mid) {
                ops.swap(high, mid);
                if ops.less_than(mid, low) {
                    ops.swap(mid, low);
                }
            }
            let mut left = low + 1;
            let mut right = high - 1;

            loop {
                while ops.less_than(left, mid) {
                    left += 1;
                }
                while ops.less_than(mid, right) {
                    right -= 1;
                }
                if left < right {
                    ops.swap(left, right);
                    if mid == left {
                        mid = right;
                    } else if mid == right {
                        mid = left;
                    }
                    left += 1;
                    right -= 1;
                } else {
                    if left == right {
                        left += 1;
                        right -= 1;
                    }
                    break;
                }
            }

            let right_size = right - low;
            let left_size = high - left;
            if right_size <= QSORT_THRESHOLD {
                if left_size <= QSORT_THRESHOLD {
                    if stack_top < 1 {
                        break;
                    }
                    (low, high) = stack[stack_top - 1];
                    stack_top -= 1;
                } else {
                    low = left;
                }
            } else if left_size <= QSORT_THRESHOLD {
                high = right;
            } else if right_size > left_size {
                stack_top += 1;
                stack[stack_top - 1] = (low, right);
                low = left;
            } else {
                stack_top += 1;
                stack[stack_top - 1] = (left, high);
                high = right;
            }
        }
    }

    let low = 1_isize;
    let high = array_size;
    let mut left = low;
    let mut right = low + 1;
    while right <= (low + QSORT_THRESHOLD).min(high) {
        if ops.less_than(right, left) {
            left = right;
        }
        right += 1;
    }
    if left != low {
        ops.swap(left, low);
    }

    right = low + 2;
    while right <= high {
        left = right - 1;
        if ops.less_than(right, left) {
            while ops.less_than(right, left - 1) {
                left -= 1;
            }
            ops.rshift(left, right);
        }
        right += 1;
    }
}

/// Compare two Fortran `character(len=*)` values: the shorter is padded
/// with blanks.
#[must_use]
pub fn fortran_str_cmp(a: &str, b: &str) -> Ordering {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    let n = a.len().max(b.len());
    for i in 0..n {
        let ca = a.get(i).copied().unwrap_or(b' ');
        let cb = b.get(i).copied().unwrap_or(b' ');
        if ca != cb {
            return ca.cmp(&cb);
        }
    }
    Ordering::Equal
}

/// `index` as `index(1:array_size)`, 1-based positions on a 0-based vector.
struct IndexOps<'a, L: Fn(&[i32], isize, isize) -> bool> {
    index: &'a mut [i32],
    array_size: usize,
    lt: L,
}

impl<L: Fn(&[i32], isize, isize) -> bool> QsortOps for IndexOps<'_, L> {
    fn init(&mut self) {
        for i in 1..=self.array_size {
            self.index[i - 1] = i as i32;
        }
    }

    fn less_than(&self, a: isize, b: isize) -> bool {
        (self.lt)(self.index, a, b)
    }

    fn swap(&mut self, a: isize, b: isize) {
        self.index.swap((a - 1) as usize, (b - 1) as usize);
    }

    fn rshift(&mut self, left: isize, right: isize) {
        let hold = self.index[(right - 1) as usize];
        let mut i = right;
        while i > left {
            self.index[(i - 1) as usize] = self.index[(i - 2) as usize];
            i -= 1;
        }
        self.index[(left - 1) as usize] = hold;
    }
}

/// `sortp_string` (`mod_qsort.f90:17-63`): `index(1:array_size)` receives
/// the 1-based permutation sorting `string`, ties in index order.
pub fn sortp_string(array_size: usize, index: &mut [i32], string: &[&str]) {
    let lt = |idx: &[i32], a: isize, b: isize| {
        let ia = idx[(a - 1) as usize];
        let ib = idx[(b - 1) as usize];
        let (sa, sb) = (string[(ia - 1) as usize], string[(ib - 1) as usize]);
        if fortran_str_cmp(sa, sb) == Ordering::Equal {
            ia < ib
        } else {
            fortran_str_cmp(sa, sb) == Ordering::Less
        }
    };
    qsort_inline(
        array_size,
        &mut IndexOps {
            index,
            array_size,
            lt,
        },
    );
}

/// `sortp_string_index` (`mod_qsort.f90:66-113`): sorts indices into a
/// string array (`str_index` holds 1-based string positions).
pub fn sortp_string_index(
    array_size: usize,
    index: &mut [i32],
    str_index: &[i32],
    string: &[&str],
) {
    let lt = |idx: &[i32], a: isize, b: isize| {
        let ka = str_index[(idx[(a - 1) as usize] - 1) as usize];
        let kb = str_index[(idx[(b - 1) as usize] - 1) as usize];
        let (sa, sb) = (string[(ka - 1) as usize], string[(kb - 1) as usize]);
        if fortran_str_cmp(sa, sb) == Ordering::Equal {
            ka < kb
        } else {
            fortran_str_cmp(sa, sb) == Ordering::Less
        }
    };
    qsort_inline(
        array_size,
        &mut IndexOps {
            index,
            array_size,
            lt,
        },
    );
}

/// `sortp_dp` (`mod_qsort.f90:116-158`): `index(1:array_size)` receives the
/// 1-based permutation sorting `value` (`less_than` is `<` on the values).
pub fn sortp_dp(array_size: usize, index: &mut [i32], value: &[f64]) {
    let lt = |idx: &[i32], a: isize, b: isize| {
        value[(idx[(a - 1) as usize] - 1) as usize]
            < value[(idx[(b - 1) as usize] - 1) as usize]
    };
    qsort_inline(
        array_size,
        &mut IndexOps {
            index,
            array_size,
            lt,
        },
    );
}
