// SPDX-License-Identifier: GPL-3.0-or-later
//! Formatted output of ADIPLS: `write(istdou, ...)`, `write(istdpr, ...)`
//! and the other formatted `WRITE` statements (`#171`).
//!
//! ADIPLS keeps its print units in `common/cstdio/ istdin, istdou, istdpr,
//! istder` (`adipls/adipack.c/gensr/blstio.f:13-16`), and its routines write
//! to them wherever they are. In this port a call of [`AdiplsSolver`] opens
//! a print context ([`with_print`]); while it is open, [`wfmt`] and
//! [`wlist`] format each statement with the gfortran engine of
//! `spyres-utils` and keep the records in statement order, and [`take`]
//! hands them to the unit table of the call, which writes them to their
//! files. Outside a context (a routine called on its own) the units are
//! `0`, so every `if (istdpr > 0)` write is skipped, and records of the other
//! writes are dropped.
//!
//! gfortran's `sign_zero` is a runtime option the main program sets from
//! its own compile flags. In `astero`, the `star` main program is built with
//! `-fno-sign-zero`, so `-0.0` prints without its sign. The standalone
//! `adipls.c.d.x` is built with plain `gfortran -std=legacy`
//! (`adipls/make/makefile_adipls:77-80`), so there it keeps its sign
//! ([`SignZeroGuard`]).
//!
//! [`AdiplsSolver`]: crate::AdiplsSolver

use std::cell::RefCell;
use std::collections::HashMap;

use spyres_utils::fortran_format::{FortranFormat, FortranValue};
use spyres_utils::fortran_write::write_list_directed;

/// gfortran's `sign_zero` runtime option of a library call: MESA `26.4.1`
/// builds its programs with `-fno-sign-zero` (`utils/makefile_header:132`),
/// so `-0.0` prints without its minus sign (as `0.00000E+00` in the
/// `sigout` solution tables of `ttt.adipls.prt`).
const SIGN_ZERO_LIBRARY: bool = false;

use crate::adipls_ofiles::{UnitForm, UnitWrite};
use crate::error::AdiplsError;

/// The print state of one ADIPLS call.
#[derive(Debug, Default)]
struct Context {
    /// `istdou` of `common/cstdio/`.
    istdou: i32,
    /// `istdpr` of `common/cstdio/`.
    istdpr: i32,
    /// Records written so far and not yet taken.
    records: Vec<UnitWrite>,
}

thread_local! {
    static CONTEXT: RefCell<Option<Context>> = const { RefCell::new(None) };
    static FORMATS: RefCell<HashMap<(&'static str, bool), FortranFormat>> =
        RefCell::new(HashMap::new());
    static SIGN_ZERO: std::cell::Cell<bool> =
        const { std::cell::Cell::new(SIGN_ZERO_LIBRARY) };
}

/// Sets gfortran's `sign_zero` for the output of this thread while it is
/// alive, as the main program `runadi` of `adipls.c.d.x` does
/// (`adipls/adipack.c/adipls/main.c.d.f`, built without
/// `-fno-sign-zero`), and restores the previous value when dropped.
pub(crate) struct SignZeroGuard {
    previous: bool,
}

impl SignZeroGuard {
    /// Print `-0.0` with its sign (`sign_zero = true`) until dropped.
    pub(crate) fn standalone() -> Self {
        Self {
            previous: SIGN_ZERO.with(|c| c.replace(true)),
        }
    }
}

impl Drop for SignZeroGuard {
    fn drop(&mut self) {
        SIGN_ZERO.with(|c| c.set(self.previous));
    }
}

/// Run `f` with a print context whose units are `istdou` and `istdpr`, and
/// return its result with the records not yet taken. A context already open
/// on this thread is kept for the duration and restored afterwards.
pub(crate) fn with_print<T>(
    istdou: i32,
    istdpr: i32,
    f: impl FnOnce() -> T,
) -> (T, Vec<UnitWrite>) {
    let outer = CONTEXT.with(|c| {
        c.borrow_mut().replace(Context {
            istdou,
            istdpr,
            records: Vec::new(),
        })
    });
    let out = f();
    let ctx = CONTEXT.with(|c| std::mem::replace(&mut *c.borrow_mut(), outer));
    (out, ctx.map_or_else(Vec::new, |c| c.records))
}

/// Whether a print context is open on this thread.
#[must_use]
pub(crate) fn active() -> bool {
    CONTEXT.with(|c| c.borrow().is_some())
}

/// `istdou` of `common/cstdio/`, `0` outside a print context.
#[must_use]
pub(crate) fn istdou() -> i32 {
    CONTEXT.with(|c| c.borrow().as_ref().map_or(0, |c| c.istdou))
}

/// `istdpr` of `common/cstdio/`, `0` outside a print context.
#[must_use]
pub(crate) fn istdpr() -> i32 {
    CONTEXT.with(|c| c.borrow().as_ref().map_or(0, |c| c.istdpr))
}

/// Set `istdpr` (`adipls.c.d.f:1256-1262`, `:2039-2041`).
pub(crate) fn set_istdpr(unit: i32) {
    CONTEXT.with(|c| {
        if let Some(c) = c.borrow_mut().as_mut() {
            c.istdpr = unit;
        }
    });
}

/// The records written since the last call, in statement order.
pub(crate) fn take() -> Vec<UnitWrite> {
    CONTEXT.with(|c| {
        c.borrow_mut()
            .as_mut()
            .map_or_else(Vec::new, |c| std::mem::take(&mut c.records))
    })
}

fn push(unit: i32, lines: Vec<String>) {
    CONTEXT.with(|c| {
        if let Some(c) = c.borrow_mut().as_mut() {
            c.records.extend(lines.into_iter().map(|s| UnitWrite {
                unit,
                form: UnitForm::Formatted,
                payload: s.into_bytes(),
            }));
        }
    });
}

fn engine_err(fmt: &str, e: &str) -> AdiplsError {
    AdiplsError::Io {
        path: None,
        message: format!("Fortran runtime error in format {fmt}: {e}"),
    }
}

/// `write(unit, fmt) items`: the formatted `WRITE` with format
/// specification `fmt` (the text of the `FORMAT` statement or of the
/// character constant, with its outer parentheses).
///
/// # Errors
/// The gfortran runtime error for an item whose type does not match its
/// edit descriptor.
///
/// # Panics
/// When `fmt` is not a valid format specification: every `fmt` is a
/// transcribed constant, so this is a defect in the port.
pub(crate) fn wfmt(
    unit: i32,
    fmt: &'static str,
    items: &[FortranValue<'_>],
) -> Result<(), AdiplsError> {
    if CONTEXT.with(|c| c.borrow().is_none()) {
        return Ok(());
    }
    let sign_zero = SIGN_ZERO.with(std::cell::Cell::get);
    let lines = FORMATS.with(|m| {
        let mut m = m.borrow_mut();
        let f = m.entry((fmt, sign_zero)).or_insert_with(|| {
            #[allow(clippy::expect_used)]
            FortranFormat::parse_statement(fmt)
                .expect("transcribed ADIPLS format")
                .with_sign_zero(sign_zero)
        });
        f.write_statement(items)
    });
    push(unit, lines.map_err(|e| engine_err(fmt, &e))?);
    Ok(())
}

/// `write(unit, *) items`: list-directed output.
///
/// # Errors
/// The gfortran runtime error for an integer outside the default kind.
pub(crate) fn wlist(
    unit: i32,
    items: &[FortranValue<'_>],
) -> Result<(), AdiplsError> {
    if CONTEXT.with(|c| c.borrow().is_none()) {
        return Ok(());
    }
    let line = write_list_directed(items, SIGN_ZERO.with(std::cell::Cell::get))
        .map_err(|e| engine_err("*", &e))?;
    push(unit, vec![line]);
    Ok(())
}

/// `write(istdou, fmt) items`, then `if(istdpr.ne.istdou.and.istdpr.gt.0)
/// write(istdpr, fmt) items`: the pattern of the ADIPLS warnings.
pub(crate) fn ou_pr(
    fmt: &'static str,
    items: &[FortranValue<'_>],
) -> Result<(), AdiplsError> {
    let (ou, pr) = (istdou(), istdpr());
    wfmt(ou, fmt, items)?;
    if pr != ou && pr > 0 {
        wfmt(pr, fmt, items)?;
    }
    Ok(())
}

/// A `usize` count as an integer item.
#[must_use]
pub(crate) fn fu(v: usize) -> FortranValue<'static> {
    fi(i32::try_from(v).unwrap_or(i32::MAX))
}

/// An `integer` item.
#[must_use]
pub(crate) fn fi(v: i32) -> FortranValue<'static> {
    FortranValue::Int(i64::from(v))
}

/// A `real(dp)` item.
#[must_use]
pub(crate) const fn fr(v: f64) -> FortranValue<'static> {
    FortranValue::Real(v)
}

/// A `character` item.
#[must_use]
pub(crate) const fn fs(v: &str) -> FortranValue<'_> {
    FortranValue::Str(v)
}

/// Fortran `nint` of a `real(dp)`: rounded half away from zero, saturating
/// at the default-integer range.
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub(crate) fn nint(v: f64) -> i32 {
    v.round() as i32
}
