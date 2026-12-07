// SPDX-License-Identifier: GPL-3.0-or-later
//! IEEE-754 finiteness guards and Fortran string/line utilities.

/// Return `true` when `x` is `NaN` or $\pm\infty$ (`!x.is_finite()`).
///
/// Matches upstream MESA `utils_lib::is_bad`.
///
/// # Examples
/// ```
/// use spyres_utils::is_bad;
///
/// assert!(!is_bad(1.0));
/// assert!(is_bad(f64::NAN));
/// assert!(is_bad(f64::INFINITY));
/// ```
#[must_use]
pub const fn is_bad(x: f64) -> bool {
    !x.is_finite()
}

/// Return `true` if any element in `xs` is `NaN` or $\pm\infty$.
#[must_use]
pub fn is_bad_slice(xs: &[f64]) -> bool {
    xs.iter().copied().any(is_bad)
}

/// Replace any `NaN` or $\pm\infty$ element in `xs` with `replacement`.
///
/// Uses explicit conditional selection (`if x.is_finite()`) rather than
/// multiplicative masking so `NaN` values never propagate through `0.0 * NaN`.
///
/// # Examples
/// ```
/// use spyres_utils::replace_bad_nums;
///
/// let cleaned = replace_bad_nums(&[1.0, f64::NAN, -2.0], 0.0);
/// assert_eq!(cleaned, vec![1.0, 0.0, -2.0]);
/// ```
#[must_use]
pub fn replace_bad_nums(xs: &[f64], replacement: f64) -> Vec<f64> {
    xs.iter()
        .map(|&x| if x.is_finite() { x } else { replacement })
        .collect()
}

/// Replace underscore characters (`'_'`) with spaces after trimming trailing
/// ASCII `' '` blanks (`len_trim`), matching upstream MESA
/// `utils_lib::remove_underbars` (`utils/public/utils_lib.f90:551-564`, #1119).
#[must_use]
pub fn remove_underbars(s: &str) -> String {
    s.trim_end_matches(' ').replace('_', " ")
}

/// `split_line` (`utils/public/utils_lib.f90:1104-1138`) with
/// `size(out) == num`: the `num` entries of `out`, each with its Fortran
/// blank padding removed.
///
/// The loop is upstream's, on bytes: a run of blanks is skipped one at a
/// time without moving the token start, so an entry can keep blanks from
/// such a run (they read as padding and are removed here). A leading blank
/// gives an empty first entry, and a final token with no blank after it
/// loses its last character (`line(kstart:k-1)` at `k >= len(line)`).
///
/// # Errors
///
/// Upstream reads `line(k:k)` with `k > len(line)` when `line` holds fewer
/// than `num` tokens (or is empty), outside the string, which has no defined
/// value (#169, deferred #681). That returns an error.
pub fn split_line(line: &str, num: usize) -> Result<Vec<String>, String> {
    let bytes = line.as_bytes();
    let len = bytes.len();
    let at = |k: usize| -> Result<u8, String> {
        bytes.get(k - 1).copied().ok_or_else(|| {
            format!(
                "split_line reads line({k}:{k}) past len(line) = {len} \
                 (utils/public/utils_lib.f90:1120-1128, #681)"
            )
        })
    };
    let mut out = Vec::with_capacity(num);
    let mut k = 1_usize;
    let mut kstart = 1_usize;
    for _ in 0..num {
        loop {
            if k < len && at(k)? == b' ' && at(k + 1)? == b' ' {
                k += 1;
                continue;
            }
            if at(k)? == b' ' || k >= len {
                let piece = &bytes[kstart - 1..k - 1];
                let s = String::from_utf8_lossy(piece);
                out.push(s.trim_end_matches(' ').to_owned());
                k += 1;
                kstart = k;
                break;
            }
            k += 1;
        }
    }
    Ok(out)
}
