// SPDX-License-Identifier: GPL-3.0-only
//! GYRE Chebyshev fits of the Hough eigenvalues (`tar/tar_fit_m.fypp`).
//!
//! `atan` is CRMATH's (real `atan_r_dp_`, complex `atan_c_dp_`), as in
//! `tar_fit_m.o`. The `.h5` table read and write go through the
//! [`H5Read`]/[`H5Write`] traits, as in `cheb_fit_m`.

#![allow(clippy::comparison_chain)]
// `!(q <= q_0)` keeps @:ASSERT's NaN behaviour.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

use crate::cheb_fit_m::{ChebFit, H5Read, H5Write};
use crate::fcomplex::Cplx;
use crate::intrinsics;
use crate::math_m::MathConstants;
use crate::powi::powi_const;
use crate::tar_eigen_m::lambda;
use crate::GyreError;

/// `tar_fit_t`.
#[derive(Debug, Clone)]
pub struct TarFit {
    cf: ChebFit,
    q_0: f64,
    /// Azimuthal order `m`.
    pub m: i32,
    /// Mode index `k`.
    pub k: i32,
}

impl TarFit {
    /// `tar_fit_t_tol_(m, k, cheb_tol)` (`:61-196`).
    ///
    /// # Errors
    ///
    /// `invalid m for Rossby waves` (`@:ABORT`, `:98`) and errors of
    /// [`lambda`] and the normalization functions.
    pub fn from_tol(m: i32, k: i32, cheb_tol: f64) -> Result<Self, GyreError> {
        let c = MathConstants::init();
        let (halfpi, pi) = (c.halfpi, c.pi);
        let err: std::cell::RefCell<Option<GyreError>> = None.into();
        let note = |e: GyreError| {
            let mut slot = err.borrow_mut();
            if slot.is_none() {
                *slot = Some(e);
            }
            0.0
        };
        let (q_0, cf);
        if k >= 0 {
            q_0 = 0.0;
            let f_grav = |x: f64| -> f64 {
                f_grav_(x, m, k, halfpi).unwrap_or_else(&note)
            };
            cf = ChebFit::from_tol(-1.0, 1.0, cheb_tol, f_grav, pi);
        } else {
            let l = m.abs() + k.abs() - 1;
            q_0 = -f64::from(l * (l + 1)) / f64::from(m);
            let f_ross = |x: f64| -> f64 {
                f_ross_(x, m, k, q_0, halfpi).unwrap_or_else(&note)
            };
            if m > 0 {
                cf = ChebFit::from_tol(-1.0, 0.0, cheb_tol, f_ross, pi);
            } else if m < 0 {
                cf = ChebFit::from_tol(0.0, 1.0, cheb_tol, f_ross, pi);
            } else {
                return Err(GyreError::Abort("invalid m for Rossby waves"));
            }
        }
        if let Some(e) = err.into_inner() {
            return Err(e);
        }
        Ok(Self { cf, q_0, m, k })
    }

    /// `read_(hi, tf)` (`:200-227`).
    ///
    /// # Errors
    ///
    /// Reader errors.
    pub fn read(hi: &mut dyn H5Read) -> Result<Self, GyreError> {
        let m = hi.read_attr_int("m")?;
        let k = hi.read_attr_int("k")?;
        let q_0 = hi.read_attr_real("q_0")?;
        let pi = MathConstants::init().pi;
        let mut comp = hi.group("cf")?;
        let cf = ChebFit::read(&mut *comp, pi)?;
        Ok(Self { cf, q_0, m, k })
    }

    /// `write_(hi, tf)` (`:231-258`).
    ///
    /// # Errors
    ///
    /// Writer errors.
    pub fn write(&self, hi: &mut dyn H5Write) -> Result<(), GyreError> {
        hi.write_attr_int("m", self.m)?;
        hi.write_attr_int("k", self.k)?;
        hi.write_attr_real("q_0", self.q_0)?;
        let mut comp = hi.group("cf")?;
        self.cf.write(&mut *comp)
    }

    /// `lambda_r_(this, q)` (`:262-310`).
    ///
    /// # Errors
    ///
    /// `invalid q for Rossby waves` (`@:ASSERT`), `invalid m for Rossby
    /// waves` and the normalization errors.
    pub fn lambda_r(&self, q: f64) -> Result<f64, GyreError> {
        let halfpi = MathConstants::init().halfpi;
        if self.k >= 0 {
            let x = intrinsics::atan(q) / halfpi;
            Ok(self.cf.eval_r(x) * lambda_norm_grav(q, self.m, self.k)?)
        } else {
            let x = intrinsics::atan(q - self.q_0) / halfpi;
            if self.m > 0 {
                if !(q <= self.q_0) {
                    return Err(GyreError::Assert(
                        "invalid q for Rossby waves",
                    ));
                }
            } else if self.m < 0 {
                if !(q >= self.q_0) {
                    return Err(GyreError::Assert(
                        "invalid q for Rossby waves",
                    ));
                }
            } else {
                return Err(GyreError::Abort("invalid m for Rossby waves"));
            }
            Ok(self.cf.eval_r(x) * lambda_norm_ross(q, self.m, self.k)?)
        }
    }

    /// `lambda_c_(this, q)` (`tar/tar_fit_m.fypp:314-362`): CRMATH's
    /// complex `atan` (`crate::crmath::atan_c`), the complex instance of
    /// `cf%eval`, and the normalization at `REAL(q)`.
    ///
    /// # Errors
    ///
    /// As [`Self::lambda_r`]; `atan` errors (the CRMATH `log` of zero).
    pub fn lambda_c(&self, q: Cplx) -> Result<Cplx, GyreError> {
        let halfpi = MathConstants::init().halfpi;
        if self.k >= 0 {
            let x = crate::crmath::atan_c(q)?.div_real(halfpi);
            Ok(self
                .cf
                .eval_c(x)
                .mul_real(lambda_norm_grav(q.re, self.m, self.k)?))
        } else {
            let x = crate::crmath::atan_c(Cplx::new(q.re - self.q_0, q.im))?
                .div_real(halfpi);
            if self.m > 0 {
                if !(q.re <= self.q_0) {
                    return Err(GyreError::Assert(
                        "invalid q for Rossby waves",
                    ));
                }
            } else if self.m < 0 {
                if !(q.re >= self.q_0) {
                    return Err(GyreError::Assert(
                        "invalid q for Rossby waves",
                    ));
                }
            } else {
                return Err(GyreError::Abort("invalid m for Rossby waves"));
            }
            Ok(self
                .cf
                .eval_c(x)
                .mul_real(lambda_norm_ross(q.re, self.m, self.k)?))
        }
    }
}

/// `f_grav_` (`:102-150`).
fn f_grav_(x: f64, m: i32, k: i32, halfpi: f64) -> Result<f64, GyreError> {
    let sq = |y: f64| y * y;
    if m == 0 && k == 0 {
        Ok(1.0)
    } else if x == -1.0 {
        if m <= 0 {
            if k == 0 {
                Ok(0.0)
            } else {
                Ok(sq(2.0 * f64::from(k - 1) + 1.0))
            }
        } else {
            Ok(sq(2.0 * f64::from(k + 1) + 1.0))
        }
    } else if x == 1.0 {
        if m < 0 {
            Ok(sq(2.0 * f64::from(k + 1) + 1.0))
        } else if k == 0 {
            Ok(0.0)
        } else {
            Ok(sq(2.0 * f64::from(k - 1) + 1.0))
        }
    } else {
        let q = intrinsics::tan(halfpi * x);
        Ok(lambda(q, m, k)? / lambda_norm_grav(q, m, k)?)
    }
}

/// `f_ross_` (`:154-180`).
fn f_ross_(
    x: f64,
    m: i32,
    k: i32,
    q_0: f64,
    halfpi: f64,
) -> Result<f64, GyreError> {
    if x == 0.0 || (m > 0 && x == -1.0) || (m < 0 && x == 1.0) {
        Ok(if x == 0.0 { 0.0 } else { 1.0 })
    } else {
        let q = intrinsics::tan(halfpi * x) + q_0;
        Ok(lambda(q, m, k)? / lambda_norm_ross(q, m, k)?)
    }
}

/// `lambda_norm_grav_(q, m, k)` (`:366-398`).
///
/// # Errors
///
/// `invalid k for gravity waves` (`@:ABORT`).
pub fn lambda_norm_grav(q: f64, m: i32, k: i32) -> Result<f64, GyreError> {
    if m == 0 && k == 0 {
        Ok(0.0)
    } else if k >= 0 {
        let l = m.abs() + k;
        Ok(powi_const(q, 2)? + f64::from(l * (l + 1)))
    } else {
        Err(GyreError::Abort("invalid k for gravity waves"))
    }
}

/// `lambda_norm_ross_(q, m, k)` (`:402-436`).
///
/// # Errors
///
/// `invalid k for Rossby waves` and `invalid m*q for Rossby waves`
/// (`@:ABORT`).
pub fn lambda_norm_ross(q: f64, m: i32, k: i32) -> Result<f64, GyreError> {
    if f64::from(m) * q < 0.0 {
        if k < -1 {
            let s = -k - 1;
            let d = 2 * s + 1;
            Ok(powi_const(f64::from(m), 2)? / f64::from(d * d))
        } else if k == -1 {
            Ok(powi_const(q, 2)?)
        } else {
            Err(GyreError::Abort("invalid k for Rossby waves"))
        }
    } else {
        Err(GyreError::Abort("invalid m*q for Rossby waves"))
    }
}
