// SPDX-License-Identifier: GPL-3.0-only
//! The gfortran `sin`, `cos`, `tan` and `atan` intrinsics that GYRE calls
//! on `real(RD)`; these compile to glibc 2.39 calls in the MESA `26.4.1`
//! reference build.
//!
//! OPEN QUESTION (reported to the project lead): the workspace has glibc
//! ports of `exp`, `pow`, `log`, `log10` and `hypot` only, so these four
//! route to the CRMATH routines of `spyres-math`. Those are correctly
//! rounded; glibc's are not guaranteed to be, so a result can differ in the
//! last bit. Every call site goes through this module, so a glibc port
//! replaces it in one place.

/// `sin(x)`.
#[must_use]
pub fn sin(x: f64) -> f64 {
    spyres_math::sin(x)
}

/// `cos(x)`.
#[must_use]
pub fn cos(x: f64) -> f64 {
    spyres_math::cos(x)
}

/// `tan(x)`.
#[must_use]
pub fn tan(x: f64) -> f64 {
    spyres_math::tan(x)
}

/// `atan(x)`.
#[must_use]
pub fn atan(x: f64) -> f64 {
    spyres_math::atan(x)
}
