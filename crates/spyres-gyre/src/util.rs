// SPDX-License-Identifier: GPL-3.0-only
//! GYRE's log level (`gyre/gyre/src/common/util_m.fypp:45,108-158`) and the
//! Fortran edit descriptors GYRE's log output uses.
//!
//! `log_level_m` is a `character(64), save` module variable that nothing
//! initialises, so it starts as NUL bytes and matches no level until
//! `set_log_level` runs (`gyre_mesa_m` `init` sets `'WARN'`).
//!
//! [`FLine`] builds one formatted record as libgfortran writes it with the
//! edit descriptors `A`, `Aw`, `nX`, `I0`, `Iw`, `Ew.d` and `Fw.d`, under
//! the options of MESA's executables (`-fno-sign-zero`, `utils/makefile_header`
//! `FCbasic2`: a value that prints as zero carries no minus sign).

use std::sync::atomic::{AtomicU8, Ordering};
use std::time::Instant;

use crate::GyreError;

/// `log_level_m`: 0 unset, 1 `DEBUG`, 2 `INFO`, 3 `WARN`.
static LOG_LEVEL: AtomicU8 = AtomicU8::new(0);

/// `set_log_level(log_level)` (`common/util_m.fypp:108-128`).
///
/// # Errors
///
/// [`GyreError::Abort`] for a level other than `DEBUG`, `INFO`, `WARN`.
pub fn set_log_level(log_level: &str) -> Result<(), GyreError> {
    let v = match log_level {
        "DEBUG" => 1,
        "INFO" => 2,
        "WARN" => 3,
        _ => return Err(GyreError::Abort("Invalid log_level")),
    };
    LOG_LEVEL.store(v, Ordering::Relaxed);
    Ok(())
}

/// `check_log_level(log_level)` (`common/util_m.fypp:132-158`).
///
/// # Errors
///
/// [`GyreError::Abort`] for a level other than `DEBUG`, `INFO`, `WARN`.
pub fn check_log_level(log_level: &str) -> Result<bool, GyreError> {
    let cur = LOG_LEVEL.load(Ordering::Relaxed);
    Ok(match log_level {
        "DEBUG" => cur == 1,
        "INFO" => cur == 1 || cur == 2,
        "WARN" => cur == 1 || cur == 2 || cur == 3,
        _ => return Err(GyreError::Abort("invalid log_level")),
    })
}

/// `check_log_level` for the literal levels GYRE passes, which are always
/// valid.
pub(crate) fn log_on(log_level: &'static str) -> bool {
    check_log_level(log_level).unwrap_or(false)
}

/// `SYSTEM_CLOCK(count, count_rate)` with default integers: gfortran counts
/// milliseconds (`count_rate = 1000`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct SystemClock(Instant);

impl SystemClock {
    /// `call SYSTEM_CLOCK(c_beg, c_rate)`.
    pub(crate) fn start() -> Self {
        Self(Instant::now())
    }

    /// `REAL(c_end-c_beg, RD)/c_rate`.
    pub(crate) fn elapsed(self) -> f64 {
        let ms =
            i32::try_from(self.0.elapsed().as_millis()).unwrap_or(i32::MAX);
        f64::from(ms) / 1000.0
    }
}

/// The records of a sequential formatted file opened with
/// `STATUS='OLD'`, read as `read(unit, *) x` reads them.
#[derive(Debug, Clone)]
pub(crate) struct ListReader {
    records: Vec<String>,
    next: usize,
}

impl ListReader {
    /// `open(NEWUNIT=unit, FILE=path, STATUS='OLD')`.
    pub(crate) fn open(path: &str) -> Result<Self, GyreError> {
        let text = std::fs::read_to_string(path.trim_end())
            .map_err(|_| GyreError::Abort("cannot open file (STATUS='OLD')"))?;
        Ok(Self {
            records: text.lines().map(str::to_string).collect(),
            next: 0,
        })
    }

    /// The number of records, as `read(unit, *, END=100)` with no items
    /// counts them.
    pub(crate) fn n_records(&self) -> usize {
        self.records.len()
    }

    /// `rewind(unit)`.
    pub(crate) fn rewind(&mut self) {
        self.next = 0;
    }

    /// `read(unit, *) x` for one real `x`: list-directed input starting at
    /// the next record, skipping blank records; the rest of the record is
    /// discarded.
    ///
    /// # Errors
    ///
    /// End of file (a Fortran runtime error), an unreadable value, and a
    /// null value or slash, which would leave `x` holding memory upstream
    /// never set ([`GyreError::UndefinedUpstream`]).
    pub(crate) fn read_real(&mut self) -> Result<f64, GyreError> {
        loop {
            let Some(rec) = self.records.get(self.next) else {
                return Err(GyreError::Abort("End of file"));
            };
            self.next += 1;
            let t = rec.trim_start_matches([' ', '\t']);
            if t.is_empty() {
                continue;
            }
            let end = t.find([' ', '\t', ',', '/']).unwrap_or(t.len());
            let mut tok = &t[..end];
            if let Some((r, v)) = tok.split_once('*') {
                if r.parse::<u32>().is_ok() {
                    tok = v;
                }
            }
            if tok.is_empty() {
                return Err(GyreError::UndefinedUpstream {
                    what: "list-directed null value leaves the element unset",
                    at: "search/scan_m.fypp:257-259",
                });
            }
            return spyres_math::str_to_double(tok).map_err(|_| {
                GyreError::Abort("Bad real number in list input")
            });
        }
    }
}

/// One formatted output record.
#[derive(Debug, Default, Clone)]
pub(crate) struct FLine(String);

impl FLine {
    pub(crate) fn new() -> Self {
        Self(String::new())
    }

    /// `A` (no width).
    pub(crate) fn a(mut self, s: &str) -> Self {
        self.0.push_str(s);
        self
    }

    /// `Aw`: right-justified in `w`, or the leftmost `w` characters.
    pub(crate) fn aw(mut self, s: &str, w: usize) -> Self {
        let n = s.chars().count();
        if n >= w {
            self.0.extend(s.chars().take(w));
        } else {
            self.0.extend(std::iter::repeat_n(' ', w - n));
            self.0.push_str(s);
        }
        self
    }

    /// `nX`.
    pub(crate) fn x(mut self, n: usize) -> Self {
        self.0.extend(std::iter::repeat_n(' ', n));
        self
    }

    /// `I0`.
    pub(crate) fn i0(mut self, i: i32) -> Self {
        self.0.push_str(&i.to_string());
        self
    }

    /// `Iw`.
    pub(crate) fn iw(self, i: i32, w: usize) -> Self {
        let s = i.to_string();
        self.field(&s, w)
    }

    /// `Ew.d` with the default scale factor and exponent width: the form
    /// `0.<d digits>E+ee`, or `0.<d digits>+eee` for three-digit exponents.
    pub(crate) fn e(self, v: f64, w: usize, d: usize) -> Self {
        let s = if let Some(s) = nonfinite(v, w) {
            s
        } else {
            let (digits, exp10) = if v == 0.0 {
                ("0".repeat(d), 0)
            } else {
                let t = format!("{:.*e}", d - 1, v.abs());
                let (m, e) = t.split_once('e').expect("exponent");
                let e: i32 = e.parse().expect("exponent value");
                (m.replace('.', ""), e + 1)
            };
            let all_zero = digits.bytes().all(|b| b == b'0');
            let sign = if v.is_sign_negative() && !all_zero {
                "-"
            } else {
                ""
            };
            let mag = exp10.unsigned_abs();
            let esign = if exp10 < 0 { '-' } else { '+' };
            let ex = if mag <= 99 {
                format!("E{esign}{mag:02}")
            } else {
                format!("{esign}{mag:03}")
            };
            let body = format!("0.{digits}{ex}");
            if sign.len() + body.len() > w && sign.len() + body.len() - 1 <= w {
                // No room for the optional leading zero.
                format!("{sign}{}", &body[1..])
            } else {
                format!("{sign}{body}")
            }
        };
        self.field(&s, w)
    }

    /// `Fw.d`.
    pub(crate) fn f(self, v: f64, w: usize, d: usize) -> Self {
        let s = if let Some(s) = nonfinite(v, w) {
            s
        } else {
            let t = format!("{:.*}", d, v.abs());
            let all_zero = t.bytes().all(|b| b == b'0' || b == b'.');
            let sign = if v.is_sign_negative() && !all_zero {
                "-"
            } else {
                ""
            };
            let full = format!("{sign}{t}");
            if full.len() > w && t.starts_with("0.") {
                // No room for the optional leading zero.
                format!("{sign}{}", &t[1..])
            } else {
                full
            }
        };
        self.field(&s, w)
    }

    fn field(mut self, s: &str, w: usize) -> Self {
        if s.len() > w {
            self.0.extend(std::iter::repeat_n('*', w));
        } else {
            self.0.extend(std::iter::repeat_n(' ', w - s.len()));
            self.0.push_str(s);
        }
        self
    }

    /// Write the record to `OUTPUT_UNIT`.
    pub(crate) fn write(self) {
        println!("{}", self.0);
    }

    /// Write the record followed by the empty record of a trailing `/`.
    pub(crate) fn write_slash(self) {
        println!("{}", self.0);
        println!();
    }

    /// The record text.
    #[cfg(test)]
    pub(crate) fn text(&self) -> &str {
        &self.0
    }
}

/// libgfortran's text for an infinity or NaN in a field of width `w`.
fn nonfinite(v: f64, w: usize) -> Option<String> {
    if v.is_nan() {
        Some("NaN".to_string())
    } else if v.is_infinite() {
        let neg = v < 0.0;
        Some(match (neg, w) {
            (false, w) if w >= 8 => "Infinity".to_string(),
            (true, w) if w >= 9 => "-Infinity".to_string(),
            (false, _) => "Inf".to_string(),
            (true, _) => "-Inf".to_string(),
        })
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::FLine;

    #[test]
    fn edit_descriptors_follow_libgfortran_forms() {
        assert_eq!(
            FLine::new().e(1234.5, 24, 16).text(),
            "  0.1234500000000000E+04"
        );
        assert_eq!(FLine::new().e(-0.0, 11, 4).text(), " 0.0000E+00");
        assert_eq!(FLine::new().e(1.0e-300, 11, 4).text(), " 0.1000-299");
        assert_eq!(FLine::new().f(1.23456, 10, 3).text(), "     1.235");
        assert_eq!(FLine::new().f(-0.0001, 10, 3).text(), "     0.000");
        assert_eq!(FLine::new().f(0.5, 6, 4).text(), "0.5000");
        assert_eq!(FLine::new().iw(-12, 7).text(), "    -12");
        assert_eq!(FLine::new().aw("n_pg", 7).text(), "   n_pg");
        assert_eq!(FLine::new().aw("Re(omega)", 3).text(), "Re(");
        assert_eq!(FLine::new().f(123_456.0, 6, 4).text(), "******");
    }
}
