// SPDX-License-Identifier: GPL-3.0-only
//! GYRE eigendecomposition wrappers (`matrix/linalg_m.fypp:111-416`) and
//! Magnus difference-equation builders (`diff/magnus_diff_m.fypp`).

use crate::crmath::{exp_c, sqrt_c};
use crate::ext_complex::ExtC;
use crate::ext_real::ExtR;
use crate::fcomplex::Cplx;
use crate::forum::sort_indices;
use crate::grid::Point;
use crate::lapack::eig::dgeev;
use crate::lapack::zblas::{zcopy, zgemm, zscal};
use crate::lapack::zeig::zgeev;
use crate::GyreError;
use spyres_math::{f_add_mesa, f_div_mesa, f_mul_mesa, f_sub_mesa};

const GL2_C_I: [f64; 1] = [0.5];

/// `GL4_C_I` (`magnus_diff_m.fypp:49-51`).
fn gl4_c_i() -> [f64; 2] {
    let r = 3.0_f64.sqrt() / 6.0;
    [0.5 - r, 0.5 + r]
}

/// `GL6_C_I` (`magnus_diff_m.fypp:53-56`).
fn gl6_c_i() -> [f64; 3] {
    let r = 15.0_f64.sqrt() / 10.0;
    [0.5 - r, 0.5, 0.5 + r]
}

/// `c/q` with real `c` and `q = -qp` as the reference build compiles
/// `lambda(2) = c/q` in `eigen_decompose_2_r_` (`linalg_m.fypp:378`): the
/// negation is folded into the Smith division of `c` by `qp`, with the
/// branch on `|Im qp| > |Re qp|` (`comisd`/`ja` at `linalg_m.o`
/// `eigen_decompose_r_+0x11e2` and `+0x11ef`), the numerators `(r*(-0) - c, r*c)` and
/// `(-c*r, c + (-0)*r)` of the two branches (`+0x11f5..0x1238`,
/// `+0x1530..0x1578`) and the divisor `Re qp + Im qp * r`.
///
/// Every operation goes through the x86 NaN helpers with the object's
/// destination operand first (#1606): `+0x1530..0x1573` (`r = Re/Im`,
/// `Re*r`, `(-c)*r`, `Im + Re*r`, `(-0)*r + c`) and `+0x11f5..0x1233`
/// (`r = Im/Re`, `Im*r`, `r*(-0)`, `r*c`, `Re + Im*r`, `r*(-0) - c`).
fn real_div_neg(c: f64, qp: Cplx) -> Cplx {
    if qp.im.abs() > qp.re.abs() {
        let r = f_div_mesa(qp.re, qp.im);
        let den = f_add_mesa(qp.im, f_mul_mesa(qp.re, r));
        Cplx::new(
            f_div_mesa(f_mul_mesa(-c, r), den),
            f_div_mesa(f_add_mesa(f_mul_mesa(-0.0, r), c), den),
        )
    } else {
        let r = f_div_mesa(qp.im, qp.re);
        let den = f_add_mesa(qp.re, f_mul_mesa(qp.im, r));
        Cplx::new(
            f_div_mesa(f_sub_mesa(f_mul_mesa(r, -0.0), c), den),
            f_div_mesa(f_mul_mesa(r, c), den),
        )
    }
}

/// `c/q` with complex `c` and `q = -qp` as the reference build compiles
/// `lambda(2) = c/q` in `eigen_decompose_2_c_` (`linalg_m.fypp:378`): the
/// negation is folded into the Smith division by `qp`, with the numerators
/// `((-ci)*r - cr, (-ci) - (-cr)*r)` for `|Im qp| <= |Re qp|` (`linalg_m.o`
/// `eigen_decompose_c_+0x107c..0x10ce`) and `((-cr)*r - ci, (-ci)*r + cr)`
/// otherwise (`+0x1370..0x13bd`), `r` and the divisor as in
/// [`real_div_neg`].
///
/// Every operation goes through the x86 NaN helpers with the object's
/// destination operand first (#1606): `+0x1370..0x13bd` (`r = Re/Im`,
/// `r*Re`, `Im + r*Re`, `r*(-cr) - ci`, `r*(-ci) + cr`) and
/// `+0x109c..0x10ce` (`r = Im/Re`, `Im*r`, `Im*r + Re`, `(-ci)*r - cr`,
/// `(-ci) - (-cr)*r`).
fn cplx_div_neg(c: Cplx, qp: Cplx) -> Cplx {
    if qp.im.abs() > qp.re.abs() {
        let r = f_div_mesa(qp.re, qp.im);
        let den = f_add_mesa(qp.im, f_mul_mesa(r, qp.re));
        Cplx::new(
            f_div_mesa(f_sub_mesa(f_mul_mesa(r, -c.re), c.im), den),
            f_div_mesa(f_add_mesa(f_mul_mesa(r, -c.im), c.re), den),
        )
    } else {
        let r = f_div_mesa(qp.im, qp.re);
        let den = f_add_mesa(f_mul_mesa(qp.im, r), qp.re);
        Cplx::new(
            f_div_mesa(f_sub_mesa(f_mul_mesa(-c.im, r), c.re), den),
            f_div_mesa(f_sub_mesa(-c.im, f_mul_mesa(-c.re, r)), den),
        )
    }
}

/// Closed-form eigendecomposition of a `2 x 2` column-major real matrix
/// (`eigen_decompose_2_r_`, `linalg_m.fypp:332-416`).
#[must_use]
pub fn eigen_decompose_2_r(a: &[f64; 4]) -> ([Cplx; 2], [Cplx; 4], [Cplx; 4]) {
    let c = Cplx::from_real;
    let b = spyres_math::f_sub_mesa(-a[0], a[3]);
    let c_det = spyres_math::f_sub_mesa(
        spyres_math::f_mul_mesa(a[0], a[3]),
        spyres_math::f_mul_mesa(a[2], a[1]),
    );
    let s = sqrt_c(Cplx::new(
        spyres_math::f_sub_mesa(
            spyres_math::f_mul_mesa(b, b),
            spyres_math::f_mul_mesa(4.0, c_det),
        ),
        0.0,
    ));
    // q = -0.5_RD*(...) is -(0.5*(...)): the widened product, then the sign
    // flip (xorpd .LC1 after the mulsd chain, linalg_m.o eigen_decompose_r_
    // +0x1181..0x11c8)
    let qp = Cplx::real_mul(0.5, c(b) + Cplx::real_mul(1.0_f64.copysign(b), s));
    let q = -qp;
    let lambda = [q, real_div_neg(c_det, qp)];

    let mut vl = [c(a[1]), c(a[1]), lambda[0] - c(a[0]), lambda[1] - c(a[0])];
    let vr = [c(a[2]), lambda[0] - c(a[0]), c(a[2]), lambda[1] - c(a[0])];
    for i in 0..2 {
        let norm =
            Cplx::new(0.0, 0.0) + vl[i] * vr[2 * i] + vl[i + 2] * vr[2 * i + 1];
        vl[i] = vl[i] / norm;
        vl[i + 2] = vl[i + 2] / norm;
    }
    (lambda, vl, vr)
}

/// Closed-form eigendecomposition of a `2 x 2` column-major complex matrix
/// (`eigen_decompose_2_c_`, `linalg_m.fypp:332-416`).
#[must_use]
pub fn eigen_decompose_2_c(a: &[Cplx; 4]) -> ([Cplx; 2], [Cplx; 4], [Cplx; 4]) {
    let b = -a[0] - a[3];
    let c_det = a[0] * a[3] - a[2] * a[1];
    let s = sqrt_c(b.powi2() - Cplx::real_mul(4.0, c_det));
    let sgn = 1.0_f64.copysign((b.conj() * s).re);
    // As the real case: -(0.5*(...)) (xorpd .LC29 after the mulpd by
    // .LC34/.LC35, linalg_m.o eigen_decompose_c_ +0x1010..0x1051)
    let qp = Cplx::real_mul(0.5, b + Cplx::real_mul(sgn, s));
    let q = -qp;
    let lambda = [q, cplx_div_neg(c_det, qp)];

    let mut vl = [a[1], a[1], lambda[0] - a[0], lambda[1] - a[0]];
    let vr = [a[2], lambda[0] - a[0], a[2], lambda[1] - a[0]];
    for i in 0..2 {
        let norm =
            Cplx::new(0.0, 0.0) + vl[i] * vr[2 * i] + vl[i + 2] * vr[2 * i + 1];
        vl[i] = vl[i] / norm;
        vl[i + 2] = vl[i + 2] / norm;
    }
    (lambda, vl, vr)
}

fn reconstruct_eigenvectors(
    n: usize,
    wr: &[f64],
    wi: &[f64],
    v_r: &[f64],
) -> Result<Vec<Cplx>, GyreError> {
    let mut v = vec![Cplx::new(0.0, 0.0); n * n];
    let mut i = 0;
    while i < n {
        if wi[i] == 0.0 {
            for r in 0..n {
                v[r + n * i] = Cplx::from_real(v_r[r + n * i]);
            }
            i += 1;
        } else if i + 1 == n {
            // `lambda_re(i+1)` with `i = n` reads past the end of the
            // array (`matrix/linalg_m.fypp:218-219`): undefined upstream.
            return Err(GyreError::UndefinedUpstream {
                what: "reconstruct_eigenvector_ reads lambda_re(n+1)",
                at: "matrix/linalg_m.fypp:218-219",
            });
        } else if wr[i] == wr[i + 1] && wi[i] == -wi[i + 1] {
            for r in 0..n {
                let z = Cplx::new(v_r[r + n * i], v_r[r + n * (i + 1)]);
                v[r + n * i] = z;
                v[r + n * (i + 1)] = z.conj();
            }
            i += 2;
        } else {
            return Err(GyreError::Abort(
                "Complex eigenvalue does not have conjugate pair",
            ));
        }
    }
    Ok(v)
}

/// The `sort` block of `eigen_decompose_r_`/`eigen_decompose_c_`
/// (`matrix/linalg_m.fypp:178-187` and `:309-318`): `ind =
/// sort_indices(key)`, then `lambda(ind)`, `V_l(ind,:)`, `V_r(:,ind)`.
fn sort_eigenpairs(
    n: usize,
    key: &[f64],
    lambda: &mut Vec<Cplx>,
    vl: &mut Vec<Cplx>,
    vr: &mut Vec<Cplx>,
) {
    let ind = sort_indices(key, false);
    let mut l_s = vec![Cplx::new(0.0, 0.0); n];
    let mut vl_s = vec![Cplx::new(0.0, 0.0); n * n];
    let mut vr_s = vec![Cplx::new(0.0, 0.0); n * n];
    for (new_i, &idx_1) in ind.iter().enumerate() {
        let old_i = usize::try_from(idx_1 - 1).unwrap_or(0);
        l_s[new_i] = lambda[old_i];
        for c in 0..n {
            vl_s[new_i + n * c] = vl[old_i + n * c];
            vr_s[c + n * new_i] = vr[c + n * old_i];
        }
    }
    *lambda = l_s;
    *vl = vl_s;
    *vr = vr_s;
}

/// Result of [`eigen_decompose_r`] / [`eigen_decompose_c`].
#[derive(Debug, Clone)]
pub struct EigenDecomp {
    /// Eigenvalues `lambda(1..n)`.
    pub lambda: Vec<Cplx>,
    /// Left eigenvectors `V_l(1..n, 1..n)` column-major, normalized to `V_r`.
    pub vl: Vec<Cplx>,
    /// Right eigenvectors `V_r(1..n, 1..n)` column-major.
    pub vr: Vec<Cplx>,
}

/// `eigen_decompose_r_` (`linalg_m.fypp:111-244`). Overwrites `a`.
///
/// # Errors
///
/// [`GyreError::LapackInfo`] if `DGEEV` returns nonzero `info`, or
/// [`GyreError::Abort`] if complex eigenvalues lack a conjugate pair.
pub fn eigen_decompose_r(
    n: usize,
    a: &mut [f64],
    sort: bool,
) -> Result<EigenDecomp, GyreError> {
    if n == 2 {
        let arr: [f64; 4] = [a[0], a[1], a[2], a[3]];
        let (l2, vl2, vr2) = eigen_decompose_2_r(&arr);
        let mut lambda = l2.to_vec();
        let mut vl = vl2.to_vec();
        let mut vr = vr2.to_vec();
        if sort {
            // The key is `lambda_re`, which only `XGEEV` sets: on the n = 2
            // path it keeps its `-finit-real=snan` fill (`linalg_m.o`
            // `eigen_decompose_r_` +0xa2df, `.LC11` = 7FF4000000000000),
            // so `sort_indices` orders signalling NaNs (`#1491`).
            let key = [f64::from_bits(0x7FF4_0000_0000_0000); 2];
            sort_eigenpairs(n, &key, &mut lambda, &mut vl, &mut vr);
        }
        return Ok(EigenDecomp { lambda, vl, vr });
    }

    let mut vl_r = vec![0.0_f64; n * n];
    let mut vr_r = vec![0.0_f64; n * n];
    let out = dgeev(b'V', b'V', n, a, n, &mut vl_r, n, &mut vr_r, n, 4 * n)?;
    if out.info != 0 {
        return Err(GyreError::LapackInfo {
            routine: "XGEEV",
            info: i64::try_from(out.info).unwrap_or(i64::MAX),
        });
    }
    let mut lambda: Vec<Cplx> = out
        .wr
        .iter()
        .zip(out.wi.iter())
        .map(|(&re, &im)| Cplx::new(re, im))
        .collect();
    let vl_cols = reconstruct_eigenvectors(n, &out.wr, &out.wi, &vl_r)?;
    let mut vr = reconstruct_eigenvectors(n, &out.wr, &out.wi, &vr_r)?;
    let mut vl = vec![Cplx::new(0.0, 0.0); n * n];
    for c in 0..n {
        for r in 0..n {
            vl[r + n * c] = vl_cols[c + n * r].conj();
        }
    }
    for i in 0..n {
        let mut norm = Cplx::new(0.0, 0.0);
        for k in 0..n {
            norm = norm + vl[i + n * k] * vr[k + n * i];
        }
        for k in 0..n {
            vl[i + n * k] = vl[i + n * k] / norm;
        }
    }
    if sort {
        sort_eigenpairs(n, &out.wr, &mut lambda, &mut vl, &mut vr);
    }
    Ok(EigenDecomp { lambda, vl, vr })
}

/// `eigen_decompose_c_` (`linalg_m.fypp:248-326`). Overwrites `a`.
///
/// # Errors
///
/// [`GyreError::LapackInfo`] if `ZGEEV` returns nonzero `info`.
pub fn eigen_decompose_c(
    n: usize,
    a: &mut [Cplx],
    sort: bool,
) -> Result<EigenDecomp, GyreError> {
    if n == 2 {
        let arr: [Cplx; 4] = [a[0], a[1], a[2], a[3]];
        let (l2, vl2, vr2) = eigen_decompose_2_c(&arr);
        let mut lambda = l2.to_vec();
        let mut vl = vl2.to_vec();
        let mut vr = vr2.to_vec();
        if sort {
            let key: Vec<f64> = lambda.iter().map(|z| z.re).collect();
            sort_eigenpairs(n, &key, &mut lambda, &mut vl, &mut vr);
        }
        return Ok(EigenDecomp { lambda, vl, vr });
    }

    let mut vl_raw = vec![Cplx::new(0.0, 0.0); n * n];
    let mut vr = vec![Cplx::new(0.0, 0.0); n * n];
    let out = zgeev(b'V', b'V', n, a, n, &mut vl_raw, n, &mut vr, n, 2 * n)?;
    if out.info != 0 {
        return Err(GyreError::LapackInfo {
            routine: "XGEEV",
            info: i64::try_from(out.info).unwrap_or(i64::MAX),
        });
    }
    let mut lambda = out.w;
    let mut vl = vec![Cplx::new(0.0, 0.0); n * n];
    for c in 0..n {
        for r in 0..n {
            vl[r + n * c] = vl_raw[c + n * r].conj();
        }
    }
    for i in 0..n {
        let mut norm = Cplx::new(0.0, 0.0);
        for k in 0..n {
            norm = norm + vl[i + n * k] * vr[k + n * i];
        }
        for k in 0..n {
            vl[i + n * k] = vl[i + n * k] / norm;
        }
    }
    if sort {
        let key: Vec<f64> = lambda.iter().map(|z| z.re).collect();
        sort_eigenpairs(n, &key, &mut lambda, &mut vl, &mut vr);
    }
    Ok(EigenDecomp { lambda, vl, vr })
}

/// Stencil setup for `magnus_diff_t` (`magnus_diff_m.fypp:95-141`).
/// Returns `(dx, pt)`.
///
/// # Errors
///
/// [`GyreError::Abort`] for unknown schemes.
pub fn magnus_stencil(
    pt_a: Point,
    pt_b: Point,
    scheme: &str,
) -> Result<(f64, Vec<Point>), GyreError> {
    let c4 = gl4_c_i();
    let c6 = gl6_c_i();
    let c_i: &[f64] = match scheme {
        "GL2" => &GL2_C_I,
        "GL4" => &c4,
        "GL6" => &c6,
        _ => return Err(GyreError::Abort("invalid scheme")),
    };
    let dx = pt_b.x - pt_a.x;
    let pt = c_i
        .iter()
        .map(|&c| Point {
            s: pt_a.s,
            x: pt_a.x + c * dx,
        })
        .collect();
    Ok((dx, pt))
}

fn reconstruct_eigenvectors_into(
    n: usize,
    wr: &[f64],
    wi: &[f64],
    v_r: &[f64],
    v: &mut Vec<Cplx>,
) -> Result<(), GyreError> {
    v.clear();
    v.resize(n * n, Cplx::new(0.0, 0.0));
    let mut i = 0;
    while i < n {
        if wi[i] == 0.0 {
            for r in 0..n {
                v[r + n * i] = Cplx::new(v_r[r + n * i], 0.0);
            }
            i += 1;
        } else if i + 1 < n && wr[i] == wr[i + 1] && wi[i] == -wi[i + 1] {
            for r in 0..n {
                let re = v_r[r + n * i];
                let im = v_r[r + n * (i + 1)];
                v[r + n * i] = Cplx::new(re, im);
                v[r + n * (i + 1)] = Cplx::new(re, -im);
            }
            i += 2;
        } else {
            return Err(GyreError::Abort(
                "Complex eigenvalue does not have conjugate pair",
            ));
        }
    }
    Ok(())
}

/// Reusable thread-local scratch buffers for `magnus_build_{r,c}` (zero
/// per-interval heap allocations, zero arithmetic change).
#[derive(Default)]
struct MagnusScratch {
    vl_r: Vec<f64>,
    vr_r: Vec<f64>,
    vl_cols: Vec<Cplx>,
    vl_raw: Vec<Cplx>,
    lambda: Vec<Cplx>,
    vl: Vec<Cplx>,
    vr: Vec<Cplx>,
    v_pos: Vec<Cplx>,
    v_neg: Vec<Cplx>,
    e_l_c: Vec<Cplx>,
    e_r_c: Vec<Cplx>,
}

thread_local! {
    static MAGNUS_SCRATCH: std::cell::RefCell<MagnusScratch> =
        std::cell::RefCell::new(MagnusScratch::default());
}

#[allow(clippy::too_many_arguments)]
fn fill_magnus_blocks(
    n_e: usize,
    dx: f64,
    lambda: &[Cplx],
    v_l: &[Cplx],
    v_r: &[Cplx],
    v_pos: &mut Vec<Cplx>,
    v_neg: &mut Vec<Cplx>,
    e_l: &mut Vec<Cplx>,
    e_r: &mut Vec<Cplx>,
) -> Result<Cplx, GyreError> {
    let nn = n_e * n_e;
    v_pos.resize(nn, Cplx::new(0.0, 0.0));
    v_neg.resize(nn, Cplx::new(0.0, 0.0));
    e_l.resize(nn, Cplx::new(0.0, 0.0));
    e_r.resize(nn, Cplx::new(0.0, 0.0));
    for i in 0..n_e {
        let s = i * n_e;
        let e = s + n_e;
        zcopy(n_e, &v_r[s..e], 1, &mut v_pos[s..e], 1);
        if lambda[i].re >= 0.0 {
            // exp(-lambda(i)*dx) = -(lambda*dx): complex product, then sign flip
            // (xorpd .LC15 after the widened multiply, magnus_diff_m.o
            // build_ct_+0x784, build_rt_+0x813)
            let arg = -lambda[i].mul_real(dx);
            zscal(n_e, exp_c(arg), &mut v_pos[s..e], 1);
        }
    }
    for i in 0..n_e {
        let s = i * n_e;
        let e = s + n_e;
        zcopy(n_e, &v_r[s..e], 1, &mut v_neg[s..e], 1);
        if lambda[i].re < 0.0 {
            let arg = lambda[i].mul_real(dx);
            zscal(n_e, exp_c(arg), &mut v_neg[s..e], 1);
        }
    }
    zgemm(
        b'N',
        b'N',
        n_e,
        n_e,
        n_e,
        Cplx::new(-1.0, 0.0),
        v_neg,
        n_e,
        v_l,
        n_e,
        Cplx::new(0.0, 0.0),
        e_l,
        n_e,
    )?;
    zgemm(
        b'N',
        b'N',
        n_e,
        n_e,
        n_e,
        Cplx::new(1.0, 0.0),
        v_pos,
        n_e,
        v_l,
        n_e,
        Cplx::new(0.0, 0.0),
        e_r,
        n_e,
    )?;
    let mut sum = Cplx::new(0.0, 0.0);
    for &lam in lambda {
        if lam.re >= 0.0 {
            sum = sum + lam;
        }
    }
    Ok(sum.mul_real(dx))
}

/// Real `magnus_diff_t%build` (`magnus_diff_m.fypp:145-256`) from `dOmega`.
///
/// # Errors
///
/// Eigendecomposition errors.
pub fn magnus_build_r(
    n_e: usize,
    dx: f64,
    domega: &mut [f64],
) -> Result<(Vec<f64>, Vec<f64>, ExtR), GyreError> {
    MAGNUS_SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        let nn = n_e * n_e;
        let p_dg = crate::mesa::prof::start();
        if n_e == 2 {
            let arr: [f64; 4] = [domega[0], domega[1], domega[2], domega[3]];
            let (l2, vl2, vr2) = eigen_decompose_2_r(&arr);
            sc.lambda.clear();
            sc.lambda.extend_from_slice(&l2);
            sc.vl.clear();
            sc.vl.extend_from_slice(&vl2);
            sc.vr.clear();
            sc.vr.extend_from_slice(&vr2);
        } else {
            sc.vl_r.clear();
            sc.vl_r.resize(nn, 0.0);
            sc.vr_r.clear();
            sc.vr_r.resize(nn, 0.0);
            let sc_ref = &mut *sc;
            let out = dgeev(
                b'V',
                b'V',
                n_e,
                domega,
                n_e,
                &mut sc_ref.vl_r,
                n_e,
                &mut sc_ref.vr_r,
                n_e,
                4 * n_e,
            )?;
            if out.info != 0 {
                return Err(GyreError::LapackInfo {
                    routine: "XGEEV",
                    info: i64::try_from(out.info).unwrap_or(i64::MAX),
                });
            }
            sc.lambda.clear();
            for (&re, &im) in out.wr.iter().zip(out.wi.iter()) {
                sc.lambda.push(Cplx::new(re, im));
            }
            let sc_ref = &mut *sc;
            reconstruct_eigenvectors_into(
                n_e,
                &out.wr,
                &out.wi,
                &sc_ref.vl_r,
                &mut sc_ref.vl_cols,
            )?;
            reconstruct_eigenvectors_into(
                n_e,
                &out.wr,
                &out.wi,
                &sc_ref.vr_r,
                &mut sc_ref.vr,
            )?;
            sc_ref.vl.clear();
            sc_ref.vl.resize(nn, Cplx::new(0.0, 0.0));
            for c in 0..n_e {
                for r in 0..n_e {
                    sc_ref.vl[r + n_e * c] = sc_ref.vl_cols[c + n_e * r].conj();
                }
            }
            for i in 0..n_e {
                let mut norm = Cplx::new(0.0, 0.0);
                for k in 0..n_e {
                    norm =
                        norm + sc_ref.vl[i + n_e * k] * sc_ref.vr[k + n_e * i];
                }
                for k in 0..n_e {
                    sc_ref.vl[i + n_e * k] = sc_ref.vl[i + n_e * k] / norm;
                }
            }
        }
        crate::mesa::prof::add_dgeev(p_dg);
        let sc_ref = &mut *sc;
        let arg = fill_magnus_blocks(
            n_e,
            dx,
            &sc_ref.lambda,
            &sc_ref.vl,
            &sc_ref.vr,
            &mut sc_ref.v_pos,
            &mut sc_ref.v_neg,
            &mut sc_ref.e_l_c,
            &mut sc_ref.e_r_c,
        )?;
        let e_l = sc_ref.e_l_c.iter().map(|z| z.re).collect();
        let e_r = sc_ref.e_r_c.iter().map(|z| z.re).collect();
        let scl = ExtR::from_real(arg.re).exp();
        Ok((e_l, e_r, scl))
    })
}

/// Complex `magnus_diff_t%build` (`magnus_diff_m.fypp:145-256`) from `dOmega`.
///
/// # Errors
///
/// Eigendecomposition errors.
pub fn magnus_build_c(
    n_e: usize,
    dx: f64,
    domega: &mut [Cplx],
) -> Result<(Vec<Cplx>, Vec<Cplx>, ExtC), GyreError> {
    MAGNUS_SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        let nn = n_e * n_e;
        let p_zg = crate::mesa::prof::start();
        if n_e == 2 {
            let arr: [Cplx; 4] = [domega[0], domega[1], domega[2], domega[3]];
            let (l2, vl2, vr2) = eigen_decompose_2_c(&arr);
            sc.lambda.clear();
            sc.lambda.extend_from_slice(&l2);
            sc.vl.clear();
            sc.vl.extend_from_slice(&vl2);
            sc.vr.clear();
            sc.vr.extend_from_slice(&vr2);
        } else {
            sc.vl_raw.clear();
            sc.vl_raw.resize(nn, Cplx::new(0.0, 0.0));
            sc.vr.clear();
            sc.vr.resize(nn, Cplx::new(0.0, 0.0));
            let sc_ref = &mut *sc;
            let out = zgeev(
                b'V',
                b'V',
                n_e,
                domega,
                n_e,
                &mut sc_ref.vl_raw,
                n_e,
                &mut sc_ref.vr,
                n_e,
                2 * n_e,
            )?;
            if out.info != 0 {
                return Err(GyreError::LapackInfo {
                    routine: "XGEEV",
                    info: i64::try_from(out.info).unwrap_or(i64::MAX),
                });
            }
            sc_ref.lambda = out.w;
            sc_ref.vl.clear();
            sc_ref.vl.resize(nn, Cplx::new(0.0, 0.0));
            for c in 0..n_e {
                for r in 0..n_e {
                    sc_ref.vl[r + n_e * c] = sc_ref.vl_raw[c + n_e * r].conj();
                }
            }
            for i in 0..n_e {
                let mut norm = Cplx::new(0.0, 0.0);
                for k in 0..n_e {
                    norm =
                        norm + sc_ref.vl[i + n_e * k] * sc_ref.vr[k + n_e * i];
                }
                for k in 0..n_e {
                    sc_ref.vl[i + n_e * k] = sc_ref.vl[i + n_e * k] / norm;
                }
            }
        }
        crate::mesa::prof::add_zgeev(p_zg);
        let sc_ref = &mut *sc;
        let arg = fill_magnus_blocks(
            n_e,
            dx,
            &sc_ref.lambda,
            &sc_ref.vl,
            &sc_ref.vr,
            &mut sc_ref.v_pos,
            &mut sc_ref.v_neg,
            &mut sc_ref.e_l_c,
            &mut sc_ref.e_r_c,
        )?;
        let e_l = sc_ref.e_l_c.clone();
        let e_r = sc_ref.e_r_c.clone();
        let scl = ExtC::from_cplx(arg).exp();
        Ok((e_l, e_r, scl))
    })
}
