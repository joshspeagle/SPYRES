// SPDX-License-Identifier: GPL-3.0-only
//! GYRE Chebyshev fits (`math/cheb_fit_m.fypp`): `cheb_fit_t`.
//!
//! The HDF5 `read_` and `write_` routines go through the minimal
//! [`H5Read`] and [`H5Write`] traits, since the crate has no HDF5 backend.

#![allow(
    clippy::too_many_arguments,
    clippy::ref_option,
    clippy::missing_panics_doc
)]

use crate::fcomplex::Cplx;
use crate::powi::powi_var;
use crate::GyreError;

/// The `hdf5io_t` reads `cheb_fit_m` and `tar_fit_m` perform.
pub trait H5Read {
    /// `hi%read_attr(name, x)` for a real scalar.
    ///
    /// # Errors
    ///
    /// Backend errors.
    fn read_attr_real(&mut self, name: &str) -> Result<f64, GyreError>;
    /// `hi%read_attr(name, i)` for an integer scalar.
    ///
    /// # Errors
    ///
    /// Backend errors.
    fn read_attr_int(&mut self, name: &str) -> Result<i32, GyreError>;
    /// `hi%alloc_read_dset(name, f)` for a rank-1 real dataset.
    ///
    /// # Errors
    ///
    /// Backend errors.
    fn alloc_read_dset(&mut self, name: &str) -> Result<Vec<f64>, GyreError>;
    /// `hdf5io_t(hi, name)`: the sub-group reader.
    ///
    /// # Errors
    ///
    /// Backend errors.
    fn group(&mut self, name: &str) -> Result<Box<dyn H5Read + '_>, GyreError>;
}

/// The `hdf5io_t` writes `cheb_fit_m` and `tar_fit_m` perform.
pub trait H5Write {
    /// `hi%write_attr(name, x)` for a real scalar.
    ///
    /// # Errors
    ///
    /// Backend errors.
    fn write_attr_real(&mut self, name: &str, x: f64) -> Result<(), GyreError>;
    /// `hi%write_attr(name, i)` for an integer scalar.
    ///
    /// # Errors
    ///
    /// Backend errors.
    fn write_attr_int(&mut self, name: &str, i: i32) -> Result<(), GyreError>;
    /// `hi%write_dset(name, f)` for a rank-1 real dataset.
    ///
    /// # Errors
    ///
    /// Backend errors.
    fn write_dset(&mut self, name: &str, f: &[f64]) -> Result<(), GyreError>;
    /// `hdf5io_t(hi, name)`: the sub-group writer.
    ///
    /// # Errors
    ///
    /// Backend errors.
    fn group(&mut self, name: &str)
        -> Result<Box<dyn H5Write + '_>, GyreError>;
}

/// `cheb_fit_t`: a Chebyshev fit on `[x_a, x_b]`.
#[derive(Debug, Clone, PartialEq)]
pub struct ChebFit {
    /// Extremal points of `T_n`, `u(1:n+1)`.
    pub u: Vec<f64>,
    /// Function values at the extremal points.
    pub f: Vec<f64>,
    /// Expansion coefficients.
    pub c: Vec<f64>,
    /// Lower end of the interval.
    pub x_a: f64,
    /// Upper end of the interval.
    pub x_b: f64,
    /// Degree `n`.
    pub n: i32,
}

/// `(-1._RD)**k` with a run-time exponent.
fn m1_pow(k: i32) -> f64 {
    powi_var(-1.0, k)
}

/// `u_ext_(n)` (`cheb_fit_m.fypp:474-499`); `pi` is `PI`.
fn u_ext(n: i32, pi: f64) -> Vec<f64> {
    let mut u = Vec::new();
    for j in 1..=(n + 1) {
        if j == 1 {
            u.push(1.0);
        } else if j == n + 1 {
            u.push(-1.0);
        } else {
            u.push(spyres_math::cos(f64::from(j - 1) * pi / f64::from(n)));
        }
    }
    u
}

/// `c_from_f_(f)` (`cheb_fit_m.fypp:375-427`): the DCT-I of `f`.
fn c_from_f(f: &[f64], pi: f64) -> Vec<f64> {
    let n = i32::try_from(f.len()).expect("length fits default integer") - 1;
    let mut c = vec![0.0_f64; f.len()];
    for k in 1..=(n + 1) {
        let ku = usize::try_from(k - 1).expect("k >= 1");
        c[ku] = 0.0;
        for j in 1..=(n + 1) {
            let (v, w);
            if j == 1 {
                v = 1.0;
                w = 0.5;
            } else if j == n + 1 {
                v = m1_pow(k - 1);
                w = 0.5;
            } else {
                v = spyres_math::cos(
                    f64::from((j - 1) * (k - 1)) * pi / f64::from(n),
                );
                w = 1.0;
            }
            let ju = usize::try_from(j - 1).expect("j >= 1");
            c[ku] += w * v * f[ju];
        }
        if k == 1 || k == n + 1 {
            c[ku] /= f64::from(n);
        } else {
            c[ku] = 2.0 * c[ku] / f64::from(n);
        }
    }
    c
}

/// `f_from_c_(c)` (`cheb_fit_m.fypp:431-470`).
fn f_from_c(c: &[f64], pi: f64) -> Vec<f64> {
    let n = i32::try_from(c.len()).expect("length fits default integer") - 1;
    let mut f = vec![0.0_f64; c.len()];
    for j in 1..=(n + 1) {
        let ju = usize::try_from(j - 1).expect("j >= 1");
        f[ju] = 0.0;
        for k in 1..=(n + 1) {
            let v = if k == 1 {
                1.0
            } else if k == n + 1 {
                m1_pow(j - 1)
            } else {
                spyres_math::cos(
                    f64::from((j - 1) * (k - 1)) * pi / f64::from(n),
                )
            };
            let ku = usize::try_from(k - 1).expect("k >= 1");
            f[ju] += v * c[ku];
        }
    }
    f
}

impl ChebFit {
    /// `cheb_fit_t_func_(x_a, x_b, n, func)` (`cheb_fit_m.fypp:79-118`):
    /// sample `func` at the `n+1` extremal points of `T_n`.
    pub fn from_func<F: FnMut(f64) -> f64>(
        x_a: f64,
        x_b: f64,
        n: i32,
        mut func: F,
        pi: f64,
    ) -> Self {
        let u = u_ext(n, pi);
        let mut f = Vec::with_capacity(u.len());
        for &uj in &u {
            let x = 0.5 * ((1.0 + uj) * x_a + (1.0 - uj) * x_b);
            f.push(func(x));
        }
        Self::from_vals(x_a, x_b, &f, Some(&u), pi)
    }

    /// `cheb_fit_t_tol_(x_a, x_b, tol, func)` (`cheb_fit_m.fypp:122-181`):
    /// double the degree from 16 until at least 8 trailing coefficients
    /// fall below the tolerance.
    pub fn from_tol<F: FnMut(f64) -> f64>(
        x_a: f64,
        x_b: f64,
        tol: f64,
        mut func: F,
        pi: f64,
    ) -> Self {
        const N_0: i32 = 16;
        const M: i32 = 8;
        let mut n = N_0;
        let mut j;
        loop {
            let cb = Self::from_func(x_a, x_b, n, &mut func, pi);
            // MAXVAL(abs(cb%c))
            let mut max_c = f64::NEG_INFINITY;
            for &ck in &cb.c {
                if ck.abs() > max_c {
                    max_c = ck.abs();
                }
            }
            let toler =
                (tol + 2.0 * f64::from(n).sqrt() * f64::EPSILON) * max_c;
            j = n + 1;
            while j >= 1 {
                let ju = usize::try_from(j - 1).expect("j >= 1");
                if cb.c[ju].abs() > toler {
                    break;
                }
                j -= 1;
            }
            if n + 1 - j >= M {
                break;
            }
            n *= 2;
        }
        Self::from_func(x_a, x_b, j, func, pi)
    }

    /// `cheb_fit_t_vals_(x_a, x_b, f, u)` (`cheb_fit_m.fypp:185-218`).
    ///
    /// # Panics
    ///
    /// Panics if `u` is present with a size different from `f`
    /// (`@:CHECK_BOUNDS`).
    #[must_use]
    pub fn from_vals(
        x_a: f64,
        x_b: f64,
        f: &[f64],
        u: Option<&[f64]>,
        pi: f64,
    ) -> Self {
        let n =
            i32::try_from(f.len()).expect("length fits default integer") - 1;
        let u_v = if let Some(u) = u {
            assert_eq!(u.len(), f.len(), "CHECK_BOUNDS: SIZE(u)");
            u.to_vec()
        } else {
            u_ext(n, pi)
        };
        Self {
            u: u_v,
            f: f.to_vec(),
            c: c_from_f(f, pi),
            x_a,
            x_b,
            n,
        }
    }

    /// `cheb_fit_t_coeffs_(x_a, x_b, c, u)` (`cheb_fit_m.fypp:222-255`).
    ///
    /// # Panics
    ///
    /// Panics if `u` is present with a size different from `c`
    /// (`@:CHECK_BOUNDS`).
    #[must_use]
    pub fn from_coeffs(
        x_a: f64,
        x_b: f64,
        c: &[f64],
        u: Option<&[f64]>,
        pi: f64,
    ) -> Self {
        let n =
            i32::try_from(c.len()).expect("length fits default integer") - 1;
        let u_v = if let Some(u) = u {
            assert_eq!(u.len(), c.len(), "CHECK_BOUNDS: SIZE(u)");
            u.to_vec()
        } else {
            u_ext(n, pi)
        };
        Self {
            u: u_v,
            f: f_from_c(c, pi),
            c: c.to_vec(),
            x_a,
            x_b,
            n,
        }
    }

    /// `read_(hi, cb)` (`cheb_fit_m.fypp:259-281`).
    ///
    /// # Errors
    ///
    /// Backend errors.
    pub fn read(hi: &mut dyn H5Read, pi: f64) -> Result<Self, GyreError> {
        let x_a = hi.read_attr_real("x_a")?;
        let x_b = hi.read_attr_real("x_b")?;
        let f = hi.alloc_read_dset("f")?;
        Ok(Self::from_vals(x_a, x_b, &f, None, pi))
    }

    /// `write_(hi, cb)` (`cheb_fit_m.fypp:285-301`).
    ///
    /// # Errors
    ///
    /// Backend errors.
    pub fn write(&self, hi: &mut dyn H5Write) -> Result<(), GyreError> {
        hi.write_attr_real("x_a", self.x_a)?;
        hi.write_attr_real("x_b", self.x_b)?;
        hi.write_dset("f", &self.f)
    }

    /// `eval_r_(this, x)` (`cheb_fit_m.fypp:307-369`, `real(RD)` instance):
    /// the second barycentric interpolation formula.
    #[must_use]
    pub fn eval_r(&self, x: f64) -> f64 {
        let u = if x == self.x_a {
            1.0
        } else if x == self.x_b {
            -1.0
        } else {
            (2.0 * x - (self.x_a + self.x_b)) / (self.x_a - self.x_b)
        };
        let mut s_n = 0.0;
        let mut s_d = 0.0;
        for j in 1..=(self.n + 1) {
            let ju = usize::try_from(j - 1).expect("j >= 1");
            let u_j = self.u[ju];
            if u == u_j {
                return self.f[ju];
            }
            let w = if j == 1 || j == self.n + 1 {
                0.5 * m1_pow(j - 1)
            } else {
                m1_pow(j - 1)
            };
            s_n += w * self.f[ju] / (u - u_j);
            s_d += w / (u - u_j);
        }
        s_n / s_d
    }

    /// `eval_c_(this, x)` (`cheb_fit_m.fypp:307-369`, `complex(RD)`
    /// instance), with gfortran's mixed real/complex expansions.
    #[must_use]
    pub fn eval_c(&self, x: Cplx) -> Cplx {
        let xa = Cplx::from_real(self.x_a);
        let xb = Cplx::from_real(self.x_b);
        let u = if x.feq(xa) {
            Cplx::from_real(1.0)
        } else if x.feq(xb) {
            Cplx::from_real(-1.0)
        } else {
            (Cplx::real_mul(2.0, x) - Cplx::from_real(self.x_a + self.x_b))
                .div_real(self.x_a - self.x_b)
        };
        let mut s_n = Cplx::from_real(0.0);
        let mut s_d = Cplx::from_real(0.0);
        for j in 1..=(self.n + 1) {
            let ju = usize::try_from(j - 1).expect("j >= 1");
            let u_j = self.u[ju];
            if u.feq(Cplx::from_real(u_j)) {
                return Cplx::from_real(self.f[ju]);
            }
            let w = if j == 1 || j == self.n + 1 {
                0.5 * m1_pow(j - 1)
            } else {
                m1_pow(j - 1)
            };
            let d = u - Cplx::from_real(u_j);
            s_n = s_n + Cplx::real_div(w * self.f[ju], d);
            s_d = s_d + Cplx::real_div(w, d);
        }
        s_n / s_d
    }
}
