// SPDX-License-Identifier: GPL-3.0-only
//! GYRE status codes (`common/status_m.fypp`).

/// `STAT_OK`.
pub const STAT_OK: i32 = 0;
/// `STAT_INVALID_ARGUMENT`.
pub const STAT_INVALID_ARGUMENT: i32 = 1;
/// `STAT_OMEGA_DOMAIN`.
pub const STAT_OMEGA_DOMAIN: i32 = 2;
/// `STAT_ITER_MAX`.
pub const STAT_ITER_MAX: i32 = 3;

/// `stat_str(stat)` (`status_m.fypp:45-69`): a string representation of
/// the status.
#[must_use]
pub fn stat_str(stat: i32) -> &'static str {
    match stat {
        STAT_OK => "OK",
        STAT_INVALID_ARGUMENT => "invalid argument",
        STAT_OMEGA_DOMAIN => "out-of-domain frequency",
        STAT_ITER_MAX => "maximum iterations exceeded",
        _ => "unrecognized stat",
    }
}
