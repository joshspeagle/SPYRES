// SPDX-License-Identifier: GPL-3.0-or-later
//! Safe Rust port of STELLA's NAG error and unit-number helpers (`#172`).
//!
//! Covers:
//! - `stella/strad/p01abf.f` (`P01ABF`)
//! - `stella/strad/p01abz.f` (`P01ABZ`)
//! - `stella/strad/x04aaf.f` (`X04AAF`)
//! - `stella/strad/x04abf.f` (`X04ABF`)
//! - `stella/strad/x04baf.f` (`X04BAF`)
//!
//! Upstream `X04AAF` and `X04ABF` keep `NERR1 = 6` and `NADV1 = 6` in `SAVE`
//! storage; here they live on [`NagState`] so callers own all mutable state
//! explicitly with no global statics. Upstream `X04BAF` has its `WRITE`
//! statement commented out (`x04baf.f:26`), so it performs trailing-blank
//! trimming without emitting output. Upstream `P01ABZ` executes `STOP`
//! (`p01abz.f:12`), which [`p01abf`] maps to [`StellaError::NagFailure`] so
//! library callers receive an error instead of terminating the process.

use crate::StellaError;

/// Persistent unit numbers owned by `X04AAF` (`NERR1`) and `X04ABF` (`NADV1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NagState {
    /// Current error message unit number (`x04aaf.f:17`, default `6`).
    pub nerr: i32,
    /// Current advisory message unit number (`x04abf.f:17`, default `6`).
    pub nadv: i32,
    /// Count of `P01ABZ` hard-failure stops triggered on this state.
    pub hard_failures: usize,
}

impl Default for NagState {
    fn default() -> Self {
        Self {
            nerr: 6,
            nadv: 6,
            hard_failures: 0,
        }
    }
}

/// `X04AAF(I, NERR)` (`stella/strad/x04aaf.f:1-22`).
///
/// - `i == 0`: sets `*nerr` to the stored error unit number.
/// - `i == 1`: stores `*nerr` as the current error unit number.
pub fn x04aaf(state: &mut NagState, i: i32, nerr: &mut i32) {
    if i == 0 {
        *nerr = state.nerr;
    }
    if i == 1 {
        state.nerr = *nerr;
    }
}

/// `X04ABF(I, NADV)` (`stella/strad/x04abf.f:1-22`).
///
/// - `i == 0`: sets `*nadv` to the stored advisory unit number.
/// - `i == 1`: stores `*nadv` as the current advisory unit number.
pub fn x04abf(state: &mut NagState, i: i32, nadv: &mut i32) {
    if i == 0 {
        *nadv = state.nadv;
    }
    if i == 1 {
        state.nadv = *nadv;
    }
}

/// `X04BAF(NOUT, REC)` (`stella/strad/x04baf.f:1-31`).
///
/// Upstream computes the trimmed length (leaving at least 1 character when
/// `rec` is all blanks) and skips output because `WRITE` is commented out at
/// `x04baf.f:26`. Returns the trimmed slice length computed for `nout >= 0`,
/// or `0` when `nout < 0`.
#[must_use]
pub fn x04baf(nout: i32, rec: &str) -> usize {
    if nout < 0 {
        return 0;
    }
    let bytes = rec.as_bytes();
    let mut i = bytes.len();
    while i >= 2 {
        if bytes[i - 1] != b' ' {
            return i;
        }
        i -= 1;
    }
    i
}

/// `P01ABZ` (`stella/strad/p01abz.f:1-13`): converts upstream `STOP` into an
/// error value instead of terminating the process.
///
/// # Errors
///
/// Always returns [`StellaError::NagFailure`].
pub fn p01abz(
    state: &mut NagState,
    routine: &'static str,
    code: i32,
) -> Result<(), StellaError> {
    state.hard_failures += 1;
    Err(StellaError::NagFailure { routine, code })
}

/// `P01ABF(IFAIL, IERROR, SRNAME, NREC, REC)` (`stella/strad/p01abf.f:1-82`).
///
/// Preserves upstream control flow:
/// - `ierror == 0`: returns `Ok(0)`.
/// - `ierror != 0` with noisy `ifail` (`-1`, `0`, `-13`, or `ifail > 0` with
///   tens digit nonzero): invokes `x04aaf` and `x04baf` on `rec[..nrec]`,
///   and when `ifail != -13` and `|ifail % 10| != 1` triggers [`p01abz`]
///   (`Err(StellaError::NagFailure)`).
/// - Otherwise returns `Ok(ierror)`.
///
/// Note upstream quirks preserved for `#1759` tracking (`#2165`):
/// - `p01abf.f:61`: `WRITE (MESS, 99999)` is commented out, leaving `MESS`
///   blank/zeroed before `X04BAF` (which is itself a no-op at `x04baf.f:26`).
/// - `p01abf.f:69`: `ELSE` is commented out, so soft-failure advisory output
///   is unconditional inside the `ifail != -13` branch (also a no-op).
///
/// # Errors
///
/// Returns [`StellaError::NagFailure`] when upstream calls `P01ABZ` (`STOP`).
pub fn p01abf(
    state: &mut NagState,
    ifail: i32,
    ierror: i32,
    srname: &'static str,
    nrec: usize,
    rec: &[&str],
) -> Result<i32, StellaError> {
    if ierror != 0 {
        let noisy = ifail == -1
            || ifail == 0
            || ifail == -13
            || (ifail > 0 && (ifail / 10) % 10 != 0);
        if noisy {
            let mut nerr = 0_i32;
            x04aaf(state, 0, &mut nerr);
            for line in rec.iter().take(nrec) {
                let _ = x04baf(nerr, line);
            }
            if ifail != -13 {
                // p01abf.f:61: WRITE(MESS,99999) is commented out upstream.
                let _ = x04baf(nerr, "");
                if (ifail % 10).abs() != 1 {
                    let _ = x04baf(
                        nerr,
                        " ** NAG hard failure - execution terminated",
                    );
                    p01abz(state, srname, ierror)?;
                }
                // p01abf.f:69: ELSE is commented out upstream (no-op X04BAF).
                let _ = x04baf(nerr, " ** NAG soft failure - control returned");
            }
        }
    }
    Ok(ierror)
}
