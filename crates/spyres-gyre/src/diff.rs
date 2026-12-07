// SPDX-License-Identifier: GPL-3.0-only
//! GYRE difference equations (`diff/diff_factory_m.fypp`,
//! `diff/colloc_diff_m.fypp`, `diff/magnus_diff_m.fypp`,
//! `diff/trapz_diff_m.fypp`, `diff/mirk_diff_m.fypp`), written once over
//! the element type `T` of GYRE's `${T}$` templates ([`Scalar`]) and the
//! equations `eqns_${S}$` ([`Eqns`]).
//!
//! Matrices are column-major `Vec<T>` of `n_e * n_e` elements.

use crate::context::Context;
use crate::grid::Point;
use crate::linalg::{commutator, diagonal_matrix};
use crate::scalar::Scalar;
use crate::GyreError;

/// `(E_l, E_r, scl)` of a difference-equation build.
pub type DiffResult<T> =
    Result<(Vec<T>, Vec<T>, <T as Scalar>::Ext), GyreError>;

/// `eqns_${S}$` (`diff/eqns_m.fypp`): the oscillation equations a
/// difference scheme discretizes.
pub trait Eqns<T: Scalar> {
    /// The state (`state_rt`/`state_ct`): the frequency.
    type State: Copy;
    /// `n_e`.
    fn n_e(&self) -> usize;
    /// `stencil(pt)`.
    ///
    /// # Errors
    ///
    /// Model evaluation errors.
    fn stencil(
        &mut self,
        cx: &Context<'_>,
        pt: &[Point],
    ) -> Result<(), GyreError>;
    /// `A(i, st)`, `i` 0-based.
    ///
    /// # Errors
    ///
    /// Context and model errors.
    fn a(
        &self,
        cx: &Context<'_>,
        i: usize,
        st: Self::State,
    ) -> Result<Vec<T>, GyreError>;
    /// `xA(i, st)`, `i` 0-based.
    ///
    /// # Errors
    ///
    /// Context and model errors.
    fn xa(
        &self,
        cx: &Context<'_>,
        i: usize,
        st: Self::State,
    ) -> Result<Vec<T>, GyreError>;
}

/// The scheme of `diff_factory_m.fypp:63-98`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiffScheme {
    /// `MAGNUS_GL2`, `MAGNUS_GL4` or `MAGNUS_GL6` (`n_s` = 1, 2, 3).
    Magnus(usize),
    /// `COLLOC_GL2`, `COLLOC_GL4` or `COLLOC_GL6` (`n_s` = 1, 2, 3).
    Colloc(usize),
    /// `TRAPZ`.
    Trapz,
    /// `MIRK`.
    Mirk,
}

/// `select case (nm_p%diff_scheme)` of `diff_${S}$_`
/// (`diff_factory_m.fypp:63-98`).
///
/// # Errors
///
/// [`GyreError::Abort`] for an invalid `diff_scheme`.
pub fn diff_scheme(name: &str) -> Result<DiffScheme, GyreError> {
    match name {
        "MAGNUS_GL2" => Ok(DiffScheme::Magnus(1)),
        "MAGNUS_GL4" => Ok(DiffScheme::Magnus(2)),
        "MAGNUS_GL6" => Ok(DiffScheme::Magnus(3)),
        "COLLOC_GL2" => Ok(DiffScheme::Colloc(1)),
        "COLLOC_GL4" => Ok(DiffScheme::Colloc(2)),
        "COLLOC_GL6" => Ok(DiffScheme::Colloc(3)),
        "TRAPZ" => Ok(DiffScheme::Trapz),
        "MIRK" => Ok(DiffScheme::Mirk),
        _ => Err(GyreError::Abort("invalid diff_scheme")),
    }
}

/// `GL2_C_I`, `GL4_C_I`, `GL6_C_I` (`colloc_diff_m.fypp:46-76`, identical
/// in `magnus_diff_m.fypp:46-56`).
fn gl_c_i(n_s: usize) -> Vec<f64> {
    match n_s {
        1 => vec![0.5],
        2 => {
            let r = 3.0_f64.sqrt() / 6.0;
            vec![0.5 - r, 0.5 + r]
        }
        _ => {
            let r = 15.0_f64.sqrt() / 10.0;
            vec![0.5 - r, 0.5, 0.5 + r]
        }
    }
}

/// `GL4_A_IJ`, `GL4_B_I`, `GL6_A_IJ`, `GL6_B_I` (`colloc_diff_m.fypp:48-76`):
/// `(a_ij column-major n_s x n_s, b_i)`.
fn gl_butcher(n_s: usize) -> (Vec<f64>, Vec<f64>) {
    if n_s == 2 {
        let r = 3.0_f64.sqrt() / 6.0;
        (vec![0.25, 0.25 + r, 0.25 - r, 0.25], vec![0.5, 0.5])
    } else {
        let s15 = 15.0_f64.sqrt();
        (
            vec![
                5.0 / 36.0,
                5.0 / 36.0 + s15 / 24.0,
                5.0 / 36.0 + s15 / 30.0,
                2.0 / 9.0 - s15 / 15.0,
                2.0 / 9.0,
                2.0 / 9.0 + s15 / 15.0,
                5.0 / 36.0 - s15 / 30.0,
                5.0 / 36.0 - s15 / 24.0,
                5.0 / 36.0,
            ],
            vec![5.0 / 18.0, 4.0 / 9.0, 5.0 / 18.0],
        )
    }
}

fn ew2<T: Scalar>(a: &[T], b: &[T], f: impl Fn(T, T) -> T) -> Vec<T> {
    a.iter().zip(b.iter()).map(|(&x, &y)| f(x, y)).collect()
}

fn add<T: Scalar>(a: &[T], b: &[T]) -> Vec<T> {
    ew2(a, b, T::add)
}

fn sub<T: Scalar>(a: &[T], b: &[T]) -> Vec<T> {
    ew2(a, b, T::sub)
}

fn scale<T: Scalar>(r: f64, a: &[T]) -> Vec<T> {
    a.iter().map(|&x| T::real_mul(r, x)).collect()
}

fn div_r<T: Scalar>(a: &[T], r: f64) -> Vec<T> {
    a.iter().map(|&x| x.div_r(r)).collect()
}

fn neg<T: Scalar>(a: &[T]) -> Vec<T> {
    a.iter().map(|&x| x.neg()).collect()
}

/// `identity_matrix(n)` (`linalg_m.fypp:772-791`) as `T` (real operand
/// widened where `T` is complex), column-major.
fn identity<T: Scalar>(n: usize) -> Vec<T> {
    let mut m = vec![T::from_r(0.0); n * n];
    for j in 0..n {
        m[j + j * n] = T::from_r(1.0);
    }
    m
}

/// `-identity_matrix(n)` as `T` (`-0.0` off the diagonal).
fn neg_identity<T: Scalar>(n: usize) -> Vec<T> {
    let mut m = vec![T::from_r(-0.0); n * n];
    for j in 0..n {
        m[j + j * n] = T::from_r(-1.0);
    }
    m
}

/// A difference-equation builder over equations `E`: `diff_${S}$`
/// (`diff_m.fypp`) for the schemes of [`DiffScheme`].
#[derive(Debug, Clone)]
pub struct Diff<E> {
    eq: E,
    scheme: DiffScheme,
    n_e: usize,
    n_s: usize,
    dx: f64,
    reverse: bool,
    w: Vec<f64>,
    x_m: f64,
    origin: bool,
}

impl<E> Diff<E> {
    /// The equations (stenciled at the scheme's points).
    #[must_use]
    pub fn eqns(&self) -> &E {
        &self.eq
    }

    /// Whether this is a collocation scheme (`select type ... class is
    /// (colloc_diff_ct)`).
    #[must_use]
    pub fn is_colloc(&self) -> bool {
        matches!(self.scheme, DiffScheme::Colloc(_))
    }

    /// Whether this is a Magnus scheme (`class is (magnus_diff_ct)`).
    #[must_use]
    pub fn is_magnus(&self) -> bool {
        matches!(self.scheme, DiffScheme::Magnus(_))
    }
}

impl<E> Diff<E> {
    /// `diff_${S}$(eq, pt_a, pt_b, nm_p)` for the scheme `scheme`
    /// (`diff_factory_m.fypp:63-98`), with the `TRAPZ` weights `w`
    /// (`SPREAD(0.5_RD, DIM=1, NCOPIES=eq%n_e)` when `None`; `nad_diff_t_`
    /// passes its own, `nad_diff_m.fypp:101-102`). The constructors are
    /// `colloc_diff_${S}$_` (`colloc_diff_m.fypp:121-177`),
    /// `magnus_diff_${S}$_` (`magnus_diff_m.fypp:95-141`),
    /// `trapz_diff_${S}$_` (`trapz_diff_m.fypp:75-98`) and
    /// `mirk_diff_${S}$_` (`mirk_diff_m.fypp:70-97`).
    ///
    /// # Errors
    ///
    /// Stencil errors; [`GyreError::Assert`] for a mismatched weight size.
    pub fn new<T: Scalar>(
        mut eq: E,
        cx: &Context<'_>,
        pt_a: Point,
        pt_b: Point,
        scheme: DiffScheme,
        w: Option<&[f64]>,
    ) -> Result<Self, GyreError>
    where
        E: Eqns<T>,
    {
        let n_e = eq.n_e();
        let mut n_s = 0;
        let dx;
        let mut reverse = false;
        let mut weights = Vec::new();
        let mut x_m = 0.0;
        let mut origin = false;
        match scheme {
            DiffScheme::Colloc(ns) => {
                n_s = ns;
                let c_i = gl_c_i(ns);
                reverse = pt_a.x >= 0.5;
                let x0;
                if reverse {
                    dx = pt_a.x - pt_b.x;
                    x0 = pt_b.x;
                } else {
                    dx = pt_b.x - pt_a.x;
                    x0 = pt_a.x;
                }
                let pt: Vec<Point> = c_i
                    .iter()
                    .map(|&c| Point {
                        s: pt_a.s,
                        x: x0 + c * dx,
                    })
                    .collect();
                eq.stencil(cx, &pt)?;
            }
            DiffScheme::Magnus(ns) => {
                n_s = ns;
                let c_i = gl_c_i(ns);
                dx = pt_b.x - pt_a.x;
                let pt: Vec<Point> = c_i
                    .iter()
                    .map(|&c| Point {
                        s: pt_a.s,
                        x: pt_a.x + c * dx,
                    })
                    .collect();
                eq.stencil(cx, &pt)?;
            }
            DiffScheme::Trapz => {
                weights = match w {
                    Some(w) => w.to_vec(),
                    None => vec![0.5; n_e],
                };
                if weights.len() != n_e {
                    return Err(GyreError::Assert("array size mismatch"));
                }
                dx = pt_b.x - pt_a.x;
                x_m = 0.5 * (pt_a.x + pt_b.x);
                eq.stencil(cx, &[pt_a, pt_b])?;
            }
            DiffScheme::Mirk => {
                const C_I: [f64; 3] = [0.0, 0.5, 1.0];
                dx = pt_b.x - pt_a.x;
                let pt: Vec<Point> = C_I
                    .iter()
                    .map(|&c| Point {
                        s: pt_a.s,
                        x: pt_a.x + c * dx,
                    })
                    .collect();
                eq.stencil(cx, &pt)?;
                origin = pt_a.x == 0.0;
            }
        }
        Ok(Self {
            eq,
            scheme,
            n_e,
            n_s,
            dx,
            reverse,
            w: weights,
            x_m,
            origin,
        })
    }

    /// `build(st, E_l, E_r, scl)` of the scheme.
    ///
    /// # Errors
    ///
    /// Equation, `MATMUL`, LAPACK and eigendecomposition errors.
    pub fn build<T: Scalar>(
        &self,
        cx: &Context<'_>,
        st: E::State,
    ) -> DiffResult<T>
    where
        E: Eqns<T>,
    {
        match self.scheme {
            DiffScheme::Colloc(1) => self.build_gl2(cx, st),
            DiffScheme::Colloc(2) => self.build_gl_irk(cx, st, 2),
            DiffScheme::Colloc(_) => self.build_gl_irk(cx, st, 3),
            DiffScheme::Magnus(_) => self.build_magnus(cx, st),
            DiffScheme::Trapz => self.build_trapz(cx, st),
            DiffScheme::Mirk => self.build_mirk(cx, st),
        }
    }

    /// `build_GL2_${S}$_` (`colloc_diff_m.fypp:216-244`).
    fn build_gl2<T: Scalar>(
        &self,
        cx: &Context<'_>,
        st: E::State,
    ) -> DiffResult<T>
    where
        E: Eqns<T>,
    {
        let a = self.eq.a(cx, 0, st)?;
        let h = scale(0.5 * self.dx, &a);
        let id = identity::<T>(self.n_e);
        let (e_l, e_r) = if self.reverse {
            (sub(&h, &id), add(&h, &id))
        } else {
            (add(&h, &id), sub(&h, &id))
        };
        Ok((e_l, e_r, T::ext_r(1.0)))
    }

    /// `build_GL4_${S}$_`, `build_GL6_${S}$_` and `build_irk_${S}$_`
    /// (`colloc_diff_m.fypp:181-387`).
    fn build_gl_irk<T: Scalar>(
        &self,
        cx: &Context<'_>,
        st: E::State,
        n_s: usize,
    ) -> DiffResult<T>
    where
        E: Eqns<T>,
    {
        let (a_ij, b_i) = gl_butcher(n_s);
        let (e_a, e_b) = self.build_irk(cx, st, &a_ij, &b_i)?;
        let scl = T::ext_r(1.0);
        if self.reverse {
            Ok((e_b, e_a, scl))
        } else {
            Ok((e_a, e_b, scl))
        }
    }

    fn build_irk<T: Scalar>(
        &self,
        cx: &Context<'_>,
        st: E::State,
        a_ij: &[f64],
        b_i: &[f64],
    ) -> Result<(Vec<T>, Vec<T>), GyreError>
    where
        E: Eqns<T>,
    {
        let n_e = self.n_e;
        let n_s = self.n_s;
        let nm = n_s * n_e;
        // Evaluate the RHS matrices
        let mut a = Vec::with_capacity(n_s);
        for i in 0..n_s {
            a.push(self.eq.a(cx, i, st)?);
        }
        // Set up the linear system
        let mut m = vec![T::from_r(0.0); nm * nm];
        let mut b = vec![T::from_r(0.0); nm * n_e];
        for i in 0..n_s {
            let i_a = i * n_e;
            for j in 0..n_s {
                let j_a = j * n_e;
                // M(i_a:i_b,j_a:j_b) = -dx*a_ij(i,j)*A(:,:,i)
                let f = self.dx * a_ij[i + j * n_s];
                for c in 0..n_e {
                    for r in 0..n_e {
                        let mut v = T::real_mul(f, a[i][r + c * n_e]).neg();
                        if i == j {
                            v = v.add(T::from_r(if r == c {
                                1.0
                            } else {
                                0.0
                            }));
                        }
                        m[(i_a + r) + (j_a + c) * nm] = v;
                    }
                }
            }
            for c in 0..n_e {
                for r in 0..n_e {
                    b[(i_a + r) + c * nm] = a[i][r + c * n_e];
                }
            }
        }
        // Solve the linear system
        let x = T::linear_solve(nm, n_e, &m, &b)?;
        // Build the difference equations
        let mut e_a = identity::<T>(n_e);
        for i in 0..n_s {
            let i_a = i * n_e;
            let f = self.dx * b_i[i];
            for c in 0..n_e {
                for r in 0..n_e {
                    let k = x[(i_a + r) + c * nm];
                    e_a[r + c * n_e] = e_a[r + c * n_e].add(T::real_mul(f, k));
                }
            }
        }
        Ok((e_a, neg_identity::<T>(n_e)))
    }

    /// `build_${S}$_` of `magnus_diff_${S}$` with the `dOmega_GL*_${S}$_`
    /// slope matrices (`magnus_diff_m.fypp:145-340`).
    fn build_magnus<T: Scalar>(
        &self,
        cx: &Context<'_>,
        st: E::State,
    ) -> DiffResult<T>
    where
        E: Eqns<T>,
    {
        let n = self.n_e;
        let mut domega = match self.n_s {
            1 => self.eq.a(cx, 0, st)?,
            2 => {
                let a1 = self.eq.a(cx, 0, st)?;
                let a2 = self.eq.a(cx, 1, st)?;
                let da1 = scale(0.5, &add(&a1, &a2));
                let da2 = scale(3.0_f64.sqrt(), &sub(&a2, &a1));
                let c = commutator(&da1, &da2, n)?;
                sub(&da1, &div_r(&scale(self.dx, &c), 12.0))
            }
            _ => {
                let a1 = self.eq.a(cx, 0, st)?;
                let a2 = self.eq.a(cx, 1, st)?;
                let a3 = self.eq.a(cx, 2, st)?;
                let da1 = a2.clone();
                let da2 = div_r(&scale(15.0_f64.sqrt(), &sub(&a3, &a1)), 3.0);
                let da3 = div_r(
                    &scale(10.0, &add(&sub(&a3, &scale(2.0, &a2)), &a1)),
                    3.0,
                );
                let dc1 = scale(self.dx, &commutator(&da1, &da2, n)?);
                let t = add(&scale(2.0, &da3), &dc1);
                let dc2 = neg(&div_r(
                    &scale(self.dx, &commutator(&da1, &t, n)?),
                    60.0,
                ));
                let l = add(&sub(&neg(&scale(20.0, &da1)), &da3), &dc1);
                let r = add(&da2, &dc2);
                let c = commutator(&l, &r, n)?;
                add(
                    &add(&da1, &div_r(&da3, 12.0)),
                    &div_r(&scale(self.dx, &c), 240.0),
                )
            }
        };
        T::magnus_build(n, self.dx, &mut domega)
    }

    /// `build_${S}$_` of `trapz_diff_${S}$` (`trapz_diff_m.fypp:102-129`).
    fn build_trapz<T: Scalar>(
        &self,
        cx: &Context<'_>,
        st: E::State,
    ) -> DiffResult<T>
    where
        E: Eqns<T>,
    {
        let n = self.n_e;
        let xa1 = self.eq.xa(cx, 0, st)?;
        let xa2 = self.eq.xa(cx, 1, st)?;
        let one_m_w: Vec<f64> = self.w.iter().map(|&w| 1.0 - w).collect();
        let id = identity::<T>(n);
        // `diagonal_matrix(1-w)` resolves to the real instance of the generic
        // for both element types; the real matrix is widened by MATMUL.
        let d1 = diagonal_matrix(
            &one_m_w.iter().map(|&x| T::from_r(x)).collect::<Vec<T>>(),
        );
        let d2 = diagonal_matrix(
            &self.w.iter().map(|&x| T::from_r(x)).collect::<Vec<T>>(),
        );
        let m1 = T::matmul(&d1, &xa1, n, n, n)?;
        let m2 = T::matmul(&d2, &xa2, n, n, n)?;
        let xm_id = scale(self.x_m, &id);
        let e_l = sub(&neg(&xm_id), &scale(self.dx, &m1));
        let e_r = sub(&xm_id, &scale(self.dx, &m2));
        Ok((e_l, e_r, T::ext_r(1.0)))
    }

    /// `build_${S}$_` of `mirk_diff_${S}$` (`mirk_diff_m.fypp:101-142`).
    fn build_mirk<T: Scalar>(
        &self,
        cx: &Context<'_>,
        st: E::State,
    ) -> DiffResult<T>
    where
        E: Eqns<T>,
    {
        let n = self.n_e;
        if self.origin {
            // If we're at the origin, fudge things to avoid evaluating A there
            return Ok((neg_identity::<T>(n), identity::<T>(n), T::ext_r(1.0)));
        }
        let a1 = self.eq.a(cx, 0, st)?;
        let a2 = self.eq.a(cx, 1, st)?;
        let a3 = self.eq.a(cx, 2, st)?;
        let dx2 = self.dx * self.dx;
        let m21 = T::matmul(&a2, &a1, n, n, n)?;
        let m23 = T::matmul(&a2, &a3, n, n, n)?;
        let e_l = sub(
            &sub(
                &sub(&neg_identity::<T>(n), &div_r(&scale(self.dx, &a1), 6.0)),
                &div_r(&scale(self.dx, &a2), 3.0),
            ),
            &div_r(&scale(dx2, &m21), 12.0),
        );
        let e_r = add(
            &sub(
                &sub(&identity::<T>(n), &div_r(&scale(self.dx, &a3), 6.0)),
                &div_r(&scale(self.dx, &a2), 3.0),
            ),
            &div_r(&scale(dx2, &m23), 12.0),
        );
        Ok((e_l, e_r, T::ext_r(1.0)))
    }
}
