//! Line-for-line transcriptions of MESA `26.4.1` `interp_2d`
//! (`interp_2d/private/{akima760,bicub,bipm,renka790}_{db,sg}` and
//! `interp_2d/public/interp_2d_lib_{db,sg}.f90`), written once over
//! [`Real`] (`f64` for the `_db` files, `f32` for the `_sg` files).
//!
//! The routines keep upstream's calling convention: Fortran arrays are flat
//! column-major slices (`ZD(NXD,NYD)` is `zd[(ix-1) + nxd*(iy-1)]`), `IER` is
//! returned, and nothing is validated that upstream does not validate. Index
//! arguments are 1-based in the comments and 0-based in the slices.

pub mod akima;
pub mod bipm;
pub mod renka;

pub use spyres_interp1d::exact::Real;

/// Fortran `E11.3` edit descriptor (`0.ddd` mantissa, `E+ee` exponent,
/// right-justified in 11 columns).
#[must_use]
pub fn e11_3(x: f64) -> String {
    let body = if x == 0.0 {
        "0.000E+00".to_string()
    } else {
        let s = format!("{:.2e}", x.abs());
        let (m, e) = s.split_once('e').unwrap_or((&s, "0"));
        let e: i32 = e.parse().unwrap_or(0) + 1;
        let digits: String = m.chars().filter(char::is_ascii_digit).collect();
        let sign = if e < 0 { '-' } else { '+' };
        format!("0.{digits}E{sign}{:02}", e.abs())
    };
    let signed = if x < 0.0 { format!("-{body}") } else { body };
    format!("{signed:>11}")
}

/// `binary_search` / `binary_search_sg` (`num/public/num_binary_search.dek`),
/// generic over the kind. `vec` is `vec(1:n)`; the result is 1-based.
#[must_use]
pub fn binary_search<T: Real>(n: i32, vec: &[T], hint: i32, val: T) -> i32 {
    if n <= 1 {
        return n;
    }
    let at = |i: i32| vec[i as usize - 1];
    let (mut first, mut last, mut loc);
    if at(n) < at(1) {
        // decreasing values
        if val > at(1) {
            return 0;
        } else if val == at(1) {
            return 1;
        } else if val <= at(n) {
            return n;
        }
        if hint > 0 && hint < n && at(hint) >= val && val > at(hint + 1) {
            return hint;
        }
        first = 1;
        last = n - 1;
        loc = -1;
        while first <= last {
            let mid = i32::midpoint(first, last);
            if at(mid) >= val {
                if val > at(mid + 1) {
                    loc = mid;
                    break;
                }
                first = mid + 1;
            } else {
                last = mid - 1;
            }
        }
    } else {
        // increasing values
        if val < at(1) {
            return 0;
        } else if val == at(1) {
            return 1;
        } else if val >= at(n) {
            return n;
        }
        if hint > 0 && hint < n && at(hint) <= val && val < at(hint + 1) {
            return hint;
        }
        first = 1;
        last = n - 1;
        loc = -1;
        while first <= last {
            let mid = i32::midpoint(first, last);
            if at(mid) <= val {
                if val < at(mid + 1) {
                    loc = mid;
                    break;
                }
                first = mid + 1;
            } else {
                last = mid - 1;
            }
        }
    }
    loc
}
