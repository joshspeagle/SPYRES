// SPDX-License-Identifier: GPL-3.0-or-later
//! Safe Rust port of `stella/src/vtimef90.f` (`#172`).
//!
//! Upstream `VTIME` calls `SECOND(0.0)` which wraps Fortran `cpu_time`
//! (`vtimef90.f:1-11`). Without `unsafe`, [`second`] and [`vtime`] measure
//! monotonic wall-clock elapsed time in `f32` seconds from first invocation
//! using a process-local [`std::time::Instant`]. Replacing Fortran `cpu_time`
//! with wall clock is accepted because the only consumers in `xstella6_mesa`
//! are the masked `RUN_TIME(s)` line (`mesa.res:194759`) and the stored but
//! untested `MTIM`/`LTIM` locals (`stradsep5tt.f:211,1219-1220`).
//! [`tremain_with_elapsed`] separates the `86400.0 - (xtime - beg_time)`
//! arithmetic (`vtimef90.f:12-18`) for deterministic testing. Upstream
//! stub/debug helpers are tracked under `#1759` (`#2165`).

use std::sync::OnceLock;
use std::time::Instant;

/// Upstream `PARAMETER (RunTime = 86400.)` (`vtimef90.f:13`).
pub const RUN_TIME_SECONDS: f32 = 86_400.0_f32;

fn process_epoch() -> Instant {
    static START: OnceLock<Instant> = OnceLock::new();
    *START.get_or_init(Instant::now)
}

/// `SECOND(T)` (`stella/src/vtimef90.f:7-11`): monotonic elapsed seconds.
#[must_use]
pub fn second(_t: f32) -> f32 {
    process_epoch().elapsed().as_secs_f32()
}

/// `VTIME(XTIME)` (`stella/src/vtimef90.f:1-6`): calls `SECOND(0.0)`.
#[must_use]
pub fn vtime() -> f32 {
    second(0.0_f32)
}

/// Deterministic arithmetic core of `Tremain` (`stella/src/vtimef90.f:12-18`):
/// `RunTime - (xtime - beg_time)` in `f32`.
#[must_use]
pub fn tremain_with_elapsed(xtime: f32, beg_time: f32) -> f32 {
    RUN_TIME_SECONDS - (xtime - beg_time)
}

/// `Tremain(RTime, BegTime)` (`stella/src/vtimef90.f:12-18`).
#[must_use]
pub fn tremain(beg_time: f32) -> f32 {
    tremain_with_elapsed(vtime(), beg_time)
}

/// `DateTime(Date, Time)` (`stella/src/vtimef90.f:19-41`).
///
/// Formats a UTC `YYYY/MM/DD` date and `HH:MM:SS` time (space-padded to match
/// Fortran `I4,'/',I2,'/',I2` and `I2,':',I2,':',I2` width rules at
/// `vtimef90.f:35,39`).
#[must_use]
pub fn date_time() -> (String, String) {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0_u64, |d| d.as_secs());
    format_unix_datetime(secs)
}

/// Format UTC Unix timestamp seconds matching `vtimef90.f:35,39` layouts.
#[must_use]
pub fn format_unix_datetime(unix_secs: u64) -> (String, String) {
    let days = unix_secs / 86_400;
    let sod = unix_secs % 86_400;
    let hour = sod / 3_600;
    let minute = (sod % 3_600) / 60;
    let sec = sod % 60;

    // Howard Hinnant's civil-from-days algorithm (UTC proleptic Gregorian).
    let z = i64::try_from(days).unwrap_or(0) + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let mut year = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    if month <= 2 {
        year += 1;
    }
    let date = format!("{year:4}/{month:2}/{day:2}");
    let time = format!("{hour:2}:{minute:2}:{sec:2}");
    (date, time)
}

/// `BasTat(string)` (`stella/src/vtimef90.f:42-45`): upstream no-op.
pub const fn bas_tat(_string: &str) {}

/// `DatTim(d, t)` (`stella/src/vtimef90.f:46-49`): upstream no-op.
pub const fn dat_tim(_d: &str, _t: &str) {}

/// `Ltime(itim)` (`stella/src/vtimef90.f:50-53`): always returns `0`.
#[must_use]
pub const fn ltime(_itim: i32) -> i32 {
    0
}
