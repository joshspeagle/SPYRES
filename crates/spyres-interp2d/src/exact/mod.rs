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
pub mod bicub_db;
pub mod bicub_sg;
pub mod bipm;
pub mod lib_api;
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

/// Fortran `max(a, b)` for two reals: `a` when `a > b`, else `b` (the
/// `maxsd` operand order; NaN and signed-zero behaviour is not checked
/// against the reference object).
#[must_use]
#[inline]
pub fn fmax<T: PartialOrd + Copy>(a: T, b: T) -> T {
    if a > b {
        a
    } else {
        b
    }
}

/// Fortran `min(a, b)` for two reals: `a` when `a < b`, else `b`.
#[must_use]
#[inline]
pub fn fmin<T: PartialOrd + Copy>(a: T, b: T) -> T {
    if a < b {
        a
    } else {
        b
    }
}

/// Fortran `max(a, b)` for two integers.
#[must_use]
#[inline]
pub fn imax(a: i32, b: i32) -> i32 {
    if a > b {
        a
    } else {
        b
    }
}

/// Fortran `min(a, b)` for two integers.
#[must_use]
#[inline]
pub fn imin(a: i32, b: i32) -> i32 {
    if a < b {
        a
    } else {
        b
    }
}

/// An upstream path with no defined behaviour (an unset variable read or a
/// literal constant assigned through a dummy argument). The text names the
/// upstream lines; there is no substitute behaviour.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UndefinedUpstream(pub &'static str);

impl std::fmt::Display for UndefinedUpstream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "undefined upstream behaviour: {}", self.0)
    }
}

impl std::error::Error for UndefinedUpstream {}

/// `zonfind_db` / `zonfind` (`bicub_db.f:3397-3485`, `bicub_sg.f`): locate
/// the cell `x(i) <= zxget <= x(i+1)`, starting from the hint `i`. `x` is
/// `x(1:nx)`; the result is the updated 1-based `i`. The `GOTO 10` bisection
/// is the `loop` below. The upper-search fall-through sets the loop
/// variable `ij`, not `i` (`ij=nxm`, `bicub_db.f:3452`, `bicub_sg.f:2712`), so
/// `i` is returned unchanged (as upstream).
#[must_use]
pub fn zonfind_impl<T: Real>(x: &[T], nx: i32, zxget: T, i: i32) -> i32 {
    let at = |k: i32| x[(k - 1) as usize];
    // Deferred bug #1408: the fall-through sets `ij`, not `i` (bicub_db.f:3452).
    let nxm = nx - 1;
    let (mut i1, mut i2);
    'to10: {
        if i < 1 || i > nxm {
            i1 = 1;
            i2 = nx - 1;
            break 'to10;
        }
        if at(i) > zxget {
            let dx = at(i + 1) - at(i);
            if (at(i) - zxget) > T::int(4) * dx {
                i1 = 1;
                i2 = i - 1;
                break 'to10;
            }
            i2 = i - 1;
            for ij in (1..=i2).rev() {
                if at(ij) <= zxget && zxget <= at(ij + 1) {
                    return ij;
                }
            }
            return 1;
        } else if at(i + 1) < zxget {
            let dx = at(i + 1) - at(i);
            if (zxget - at(i + 1)) > T::int(4) * dx {
                i1 = i + 1;
                i2 = nxm;
                break 'to10;
            }
            i2 = i + 1;
            for ij in i2..=nxm {
                if at(ij) <= zxget && zxget <= at(ij + 1) {
                    return ij;
                }
            }
            return i;
        }
        return i;
    }
    loop {
        if i1 == i2 {
            return i1;
        }
        let ii = i32::midpoint(i1, i2);
        if zxget < at(ii) {
            i2 = ii - 1;
        } else if zxget > at(ii + 1) {
            i1 = ii + 1;
        } else {
            return ii;
        }
    }
}

/// Whether the cell found by `herm2xy` can depend on its incoming cell
/// hint, which `evbicub`, `herm2ev` and `interp_evbicub` leave unset
/// (`bicub_db.f:1334,2008`, `bicub_sg.f:901`, `interp_2d_lib_db.f90:165`,
/// `interp_2d_lib_sg.f90:702`; deferred bug #1410). Callers test it only after
/// the range check has passed (`ier == 0`, `bicub_db.f:2124`). On a uniform
/// axis (`ilin == 1`) the hint is never read. Otherwise a hint that is out of
/// range or whose cell does not contain `xget` is overwritten by the search,
/// so the result depends on it only when `xget` equals an interior knot,
/// where two cells are valid, or is `NaN`, which passes the range test and
/// makes every comparison false so that `zonfind` returns the incoming hint
/// (`bicub_db.f:3456-3457`).
#[must_use]
#[allow(clippy::eq_op)]
pub fn hint_matters<T: Real>(x: &[T], nx: i32, xget: T, ilin: i32) -> bool {
    ilin != 1 && (xget != xget || (1..nx - 1).any(|k| x[k as usize] == xget))
}

/// Whether a `NaN` query reaches `INT(NaN)` in `herm2xy` on a uniform axis
/// (`bicub_db.f:2132,2152`, `bicub_sg.f` at the same statements): `NaN` passes
/// the range checks, then `INT` yields `-2147483648` and `x(i)` is read out of
/// bounds, which is undefined upstream.
#[must_use]
#[allow(clippy::eq_op)]
pub fn nan_hits_int<T: Real>(xget: T, yget: T, ilinx: i32, iliny: i32) -> bool {
    (ilinx == 1 && xget != xget) || (iliny == 1 && yget != yget)
}

/// The explicit error for [`nan_hits_int`] (#1242: measured as SIGSEGV with
/// the `kapcn_logr_nan` probe).
#[must_use]
pub fn nan_int_error() -> UndefinedUpstream {
    UndefinedUpstream(
        "a NaN query on a uniform axis reaches INT(NaN) in herm2xy \
         (bicub_db.f:2132,2152), which indexes x or y at -2147483648 (#1242)",
    )
}
