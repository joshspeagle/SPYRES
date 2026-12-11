// SPDX-License-Identifier: GPL-3.0-only
//! Double-precision complex arithmetic exactly as gfortran 15.2.0 expands it
//! for GYRE 8.1 and the MESA SDK `26.6.1` LAPACK.
//!
//! gfortran compiles Fortran with `-fcx-fortran-rules`, so the middle end
//! lowers complex arithmetic inline (`tree-complex.cc`), with no NaN or
//! infinity recovery and no library calls. The expansions below transcribe
//! the GIMPLE that GCC 15.2.0 emits at `-O2 -ffp-contract=off` (GYRE's
//! flags) for each operand pattern. `benchmarks/fortran_mesa/gyre_g1_vectors/`
//! records the GIMPLE and the generator checks every function here bit for
//! bit, including signed zeros:
//!
//! - `a*b` (both complex): `(ar*br - ai*bi, ar*bi + ai*br)`.
//! - `a*r` and `r*a` (one operand real): the real operand is widened to
//!   `(r, 0)` and the full product is kept, so the zero terms `ai*0`,
//!   `ar*0` stay in the expansion.
//! - `a/b`: Smith's method (`expand_complex_div_wide`), branching on
//!   `|br| < |bi|`.
//! - `a/r`: the same Smith expansion with `bi = 0`; GCC drops the branch
//!   (`|r| < 0` is false) but keeps the `0/r` ratio terms.
//! - `r/b`: Smith's method with `ai = 0`.
//! - `z**2`: `(zr*zr - zi*zi, (zr*zi)*2)`; `z**(-1)` is `1/z`.
//!
//! Every routine here is an IEEE-754 operation sequence; Rust never
//! contracts `a*b + c` into a fused multiply-add, which matches
//! `-ffp-contract=off` and the FMA-free reference objects.

use spyres_math::{f_add_mesa, f_div_mesa, f_mul_mesa, f_sub_mesa};
use std::ops::{Add, Div, Mul, Neg, Sub};

/// A double-precision complex number with gfortran's arithmetic semantics.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Cplx {
    /// Real part.
    pub re: f64,
    /// Imaginary part.
    pub im: f64,
}

impl Cplx {
    /// `CMPLX(re, im, RD)`.
    #[must_use]
    #[inline]
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    /// `CMPLX(re, KIND=RD)`: imaginary part `+0`.
    #[must_use]
    #[inline]
    pub const fn from_real(re: f64) -> Self {
        Self { re, im: 0.0 }
    }

    /// `CONJG(z)`.
    #[must_use]
    #[inline]
    pub fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    /// Fortran `z == w`: componentwise IEEE equality (`-0 == +0`).
    #[must_use]
    #[inline]
    #[allow(clippy::float_cmp)]
    pub fn feq(self, other: Self) -> bool {
        self.re == other.re && self.im == other.im
    }

    /// Fortran `z == 0._RD`: both parts compare equal to zero.
    #[must_use]
    #[inline]
    pub fn is_zero(self) -> bool {
        self.re == 0.0 && self.im == 0.0
    }

    /// `z*r` with `r` real (`(zr*r ... )`, GIMPLE: `r*zr - zi*0`, `zr*0 + r*zi`).
    #[must_use]
    #[inline]
    pub fn mul_real(self, r: f64) -> Self {
        Self {
            re: f_sub_mesa(f_mul_mesa(r, self.re), f_mul_mesa(self.im, 0.0)),
            im: f_add_mesa(f_mul_mesa(self.re, 0.0), f_mul_mesa(r, self.im)),
        }
    }

    /// `r*z` with `r` real; same expansion as [`Cplx::mul_real`].
    #[must_use]
    #[inline]
    pub fn real_mul(r: f64, z: Self) -> Self {
        z.mul_real(r)
    }

    /// `z/r` with `r` real: Smith's bottom branch with `bi = 0`
    /// (`ratio = 0/r`, `div = r + 0*ratio`).
    #[must_use]
    #[inline]
    pub fn div_real(self, r: f64) -> Self {
        let ratio = f_div_mesa(0.0, r);
        let div = f_add_mesa(r, f_mul_mesa(ratio, 0.0));
        let tr = f_add_mesa(self.re, f_mul_mesa(self.im, ratio));
        let ti = f_sub_mesa(self.im, f_mul_mesa(self.re, ratio));
        Self {
            re: f_div_mesa(tr, div),
            im: f_div_mesa(ti, div),
        }
    }

    /// `r/z` with `r` real: Smith's method with `ai = 0`.
    #[must_use]
    #[inline]
    pub fn real_div(r: f64, b: Self) -> Self {
        if b.re.abs() < b.im.abs() {
            let ratio = f_div_mesa(b.re, b.im);
            let div = f_add_mesa(b.im, f_mul_mesa(b.re, ratio));
            let tr = f_add_mesa(f_mul_mesa(r, ratio), 0.0);
            let ti = f_sub_mesa(f_mul_mesa(ratio, 0.0), r);
            Self {
                re: f_div_mesa(tr, div),
                im: f_div_mesa(ti, div),
            }
        } else {
            let ratio = f_div_mesa(b.im, b.re);
            let div = f_add_mesa(b.re, f_mul_mesa(b.im, ratio));
            let tr = f_add_mesa(r, f_mul_mesa(ratio, 0.0));
            let ti = f_sub_mesa(0.0, f_mul_mesa(r, ratio));
            Self {
                re: f_div_mesa(tr, div),
                im: f_div_mesa(ti, div),
            }
        }
    }

    /// `z**2` (`tree-ssa-math-opts` complex square).
    #[must_use]
    #[inline]
    pub fn powi2(self) -> Self {
        Self {
            re: f_sub_mesa(
                f_mul_mesa(self.re, self.re),
                f_mul_mesa(self.im, self.im),
            ),
            im: f_mul_mesa(f_mul_mesa(self.re, self.im), 2.0),
        }
    }

    /// `z**(-1)`, expanded as `1/z`.
    #[must_use]
    #[inline]
    pub fn powi_m1(self) -> Self {
        Self::real_div(1.0, self)
    }
}

impl Add for Cplx {
    type Output = Self;
    #[inline]
    fn add(self, b: Self) -> Self {
        Self {
            re: f_add_mesa(self.re, b.re),
            im: f_add_mesa(self.im, b.im),
        }
    }
}

impl Sub for Cplx {
    type Output = Self;
    #[inline]
    fn sub(self, b: Self) -> Self {
        Self {
            re: f_sub_mesa(self.re, b.re),
            im: f_sub_mesa(self.im, b.im),
        }
    }
}

impl Neg for Cplx {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self {
            re: -self.re,
            im: -self.im,
        }
    }
}

impl Mul for Cplx {
    type Output = Self;
    /// `(ar*br - ai*bi, ar*bi + ai*br)`.
    #[inline]
    fn mul(self, b: Self) -> Self {
        let t1 = f_mul_mesa(self.re, b.re);
        let t2 = f_mul_mesa(self.im, b.im);
        let t3 = f_mul_mesa(self.re, b.im);
        let t4 = f_mul_mesa(self.im, b.re);
        Self {
            re: f_sub_mesa(t1, t2),
            im: f_add_mesa(t3, t4),
        }
    }
}

impl Div for Cplx {
    type Output = Self;
    /// Smith's method as `expand_complex_div_wide` emits it.
    #[inline]
    fn div(self, b: Self) -> Self {
        if b.re.abs() < b.im.abs() {
            let ratio = f_div_mesa(b.re, b.im);
            let div = f_add_mesa(b.im, f_mul_mesa(b.re, ratio));
            let tr = f_add_mesa(self.im, f_mul_mesa(self.re, ratio));
            let ti = f_sub_mesa(f_mul_mesa(self.im, ratio), self.re);
            Self {
                re: f_div_mesa(tr, div),
                im: f_div_mesa(ti, div),
            }
        } else {
            let ratio = f_div_mesa(b.im, b.re);
            let div = f_add_mesa(b.re, f_mul_mesa(b.im, ratio));
            let tr = f_add_mesa(self.re, f_mul_mesa(self.im, ratio));
            let ti = f_sub_mesa(self.im, f_mul_mesa(self.re, ratio));
            Self {
                re: f_div_mesa(tr, div),
                im: f_div_mesa(ti, div),
            }
        }
    }
}
