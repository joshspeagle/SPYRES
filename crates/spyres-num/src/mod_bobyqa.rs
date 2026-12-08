//! Powell's `BOBYQA` bound-constrained derivative-free minimizer, transcribed
//! line by line from MESA `26.4.1` `num/private/mod_bobyqa.f` (`do_BOBYQA`,
//! `BOBYQB`, `ALTMOV`, `PRELIM`, `RESCUE`, `TRSBOX`, `UPDATE`) and
//! `num/public/num_bobyqa.dek`.
//!
//! Upstream partitions one workspace array `W` between all of its arrays and
//! passes overlapping pieces of it to the subroutines, and `BOBYQB` reads one
//! `ZMAT` column past its end (see the notes at the `NTRITS > 0` block). This
//! transcription therefore keeps the storage association: every array lives
//! in one `&mut [f64]` addressed by 0-based offsets with Fortran's
//! column-major layout, and Fortran subscripts stay 1-based in the code.
//!
//! `PRINT` statements are omitted; every MESA caller passes `IPRINT = 0`.

#![allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cognitive_complexity,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::missing_errors_doc,
    clippy::manual_midpoint
)]

use crate::NumError;
use spyres_math::{f_max_mesa, f_min_mesa};

/// Result of [`do_bobyqa`].
#[derive(Debug, Clone)]
pub struct DoBobyqaResult {
    /// `X(1:N)` on return.
    pub x_min: Vec<f64>,
    /// `F` on return (`BOBYQB`'s last `F`, reset to `FVAL(KOPT)` when that is
    /// not above `FSAVE`).
    pub f_min: f64,
    /// `NF` at the return.
    pub num_evals: usize,
}

/// 0-based offsets into `W` of the arrays `do_BOBYQA` passes to `BOBYQB`
/// (`mod_bobyqa.f:71-86`).
#[derive(Clone, Copy)]
#[doc(hidden)]
pub struct Layout {
    /// Offset of `XBASE`.
    pub xbase: usize,
    /// Offset of `XPT`.
    pub xpt: usize,
    /// Offset of `FVAL`.
    pub fval: usize,
    /// Offset of `XOPT`.
    pub xopt: usize,
    /// Offset of `GOPT`.
    pub gopt: usize,
    /// Offset of `HQ`.
    pub hq: usize,
    /// Offset of `PQ`.
    pub pq: usize,
    /// Offset of `BMAT`.
    pub bmat: usize,
    /// Offset of `ZMAT`.
    pub zmat: usize,
    /// Offset of `SL`.
    pub sl: usize,
    /// Offset of `SU`.
    pub su: usize,
    /// Offset of `XNEW`.
    pub xnew: usize,
    /// Offset of `XALT`.
    pub xalt: usize,
    /// Offset of `D`.
    pub d: usize,
    /// Offset of `VLAG`.
    pub vlag: usize,
    /// Offset of `W`.
    pub w: usize,
}

/// Fortran `DMAX1(A, B)` compiled to SSE `maxsd src=B, dst=A` (`mod_bobyqa.o`).
#[inline]
fn dmax1(a: f64, b: f64) -> f64 {
    f_max_mesa(a, b)
}

/// Fortran `DMIN1(A, B)` compiled to SSE `minsd src=B, dst=A` (`mod_bobyqa.o`).
#[inline]
fn dmin1(a: f64, b: f64) -> f64 {
    f_min_mesa(a, b)
}

fn need_w(w: &[f64], end: usize) -> Result<(), NumError> {
    if end > w.len() {
        // #169: upstream touches W past its end here.
        return Err(NumError::InvalidParameter(
            "BOBYQA workspace W is too short: upstream writes past its end \
             here (#169)",
        ));
    }
    Ok(())
}

/// Length of `W` documented by upstream: `(NPT+5)*(NPT+N)+3*N*(N+5)/2`
/// (`mod_bobyqa.f:48-49`).
#[must_use]
pub fn bobyqa_workspace_len(n: usize, npt: usize) -> usize {
    (npt + 5) * (npt + n) + 3 * n * (n + 5) / 2
}

/// `bobyqa` (`num_bobyqa.dek:22-34`) with a workspace of the documented
/// length: calls [`do_bobyqa`].
pub fn bobyqa_port<F>(
    n: usize,
    npt: usize,
    x: &mut [f64],
    xl: &[f64],
    xu: &[f64],
    rhobeg: f64,
    rhoend: f64,
    maxfun: usize,
    max_valid_value: f64,
    calfun: F,
) -> Result<DoBobyqaResult, NumError>
where
    F: FnMut(&[f64]) -> Result<f64, NumError>,
{
    let mut w = vec![0.0_f64; bobyqa_workspace_len(n, npt)];
    do_bobyqa(
        n,
        npt,
        x,
        xl,
        xu,
        rhobeg,
        rhoend,
        maxfun,
        &mut w,
        calfun,
        max_valid_value,
    )
}

/// `do_BOBYQA` (`mod_bobyqa.f:6-137`) with `IPRINT = 0`.
///
/// # Errors
///
/// An error where upstream prints a message and returns (`NPT` outside
/// `[N+2, (N+1)(N+2)/2]`, `mod_bobyqa.f:59-63`; a bound difference below
/// `2*RHOBEG`, `:98-102`), where `W` is shorter than upstream touches
/// (#169), or from `calfun`.
pub fn do_bobyqa<F>(
    n: usize,
    npt: usize,
    x: &mut [f64],
    xl: &[f64],
    xu: &[f64],
    rhobeg: f64,
    rhoend: f64,
    maxfun: usize,
    w: &mut [f64],
    mut calfun: F,
    max_valid_value: f64,
) -> Result<DoBobyqaResult, NumError>
where
    F: FnMut(&[f64]) -> Result<f64, NumError>,
{
    if x.len() < n || xl.len() < n || xu.len() < n {
        return Err(NumError::InvalidParameter(
            "bobyqa: X, XL and XU must hold at least N elements",
        ));
    }
    let np = n + 1;
    if npt < n + 2 || npt > ((n + 2) * np) / 2 {
        return Err(NumError::InvalidParameter(
            "Return from BOBYQA because NPT is not in the required interval",
        ));
    }
    // mod_bobyqa.f:71-86 (1-based starts)
    let ndim = npt + n;
    let ixb = 1;
    let ixp = ixb + n;
    let ifv = ixp + n * npt;
    let ixo = ifv + npt;
    let igo = ixo + n;
    let ihq = igo + n;
    let ipq = ihq + (n * np) / 2;
    let ibmat = ipq + npt;
    let izmat = ibmat + ndim * n;
    let isl = izmat + npt * (npt - np);
    let isu = isl + n;
    let ixn = isu + n;
    let ixa = ixn + n;
    let id = ixa + n;
    let ivl = id + n;
    let iw = ivl + ndim;
    need_w(w, iw - 1 + 3 * ndim)?;
    let zero = 0.0_f64;
    for j in 1..=n {
        let temp = xu[j - 1] - xl[j - 1];
        if temp < rhobeg + rhobeg {
            return Err(NumError::InvalidParameter(
                "Return from BOBYQA because one of the differences XU(I)-XL(I) \
                 is less than 2*RHOBEG.",
            ));
        }
        let jsl = isl + j - 1;
        let jsu = jsl + n;
        w[jsl - 1] = xl[j - 1] - x[j - 1];
        w[jsu - 1] = xu[j - 1] - x[j - 1];
        if w[jsl - 1] >= -rhobeg {
            if w[jsl - 1] >= zero {
                x[j - 1] = xl[j - 1];
                w[jsl - 1] = zero;
                w[jsu - 1] = temp;
            } else {
                x[j - 1] = xl[j - 1] + rhobeg;
                w[jsl - 1] = -rhobeg;
                w[jsu - 1] = dmax1(xu[j - 1] - x[j - 1], rhobeg);
            }
        } else if w[jsu - 1] <= rhobeg {
            if w[jsu - 1] <= zero {
                x[j - 1] = xu[j - 1];
                w[jsl - 1] = -temp;
                w[jsu - 1] = zero;
            } else {
                x[j - 1] = xu[j - 1] - rhobeg;
                w[jsl - 1] = dmin1(xl[j - 1] - x[j - 1], -rhobeg);
                w[jsu - 1] = rhobeg;
            }
        }
    }
    let o = Layout {
        xbase: ixb - 1,
        xpt: ixp - 1,
        fval: ifv - 1,
        xopt: ixo - 1,
        gopt: igo - 1,
        hq: ihq - 1,
        pq: ipq - 1,
        bmat: ibmat - 1,
        zmat: izmat - 1,
        sl: isl - 1,
        su: isu - 1,
        xnew: ixn - 1,
        xalt: ixa - 1,
        d: id - 1,
        vlag: ivl - 1,
        w: iw - 1,
    };
    let (f, nf) = bobyqb(
        n,
        npt,
        x,
        xl,
        xu,
        rhobeg,
        rhoend,
        maxfun,
        w,
        o,
        ndim,
        &mut calfun,
        max_valid_value,
    )?;
    Ok(DoBobyqaResult {
        x_min: x[..n].to_vec(),
        f_min: f,
        num_evals: nf,
    })
}

/// Statement labels of `BOBYQB` that are targets of `GOTO`.
#[derive(Clone, Copy)]
enum Lb {
    L20,
    L60,
    L90,
    L190,
    L210,
    L230,
    L360,
    L650,
    L680,
    L720,
}

/// `BOBYQB` (`mod_bobyqa.f:140-888`). Returns `(F, NF)` at the return.
///
/// # Errors
///
/// Propagates objective or workspace errors.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn bobyqb<F>(
    n: usize,
    npt: usize,
    x: &mut [f64],
    xl: &[f64],
    xu: &[f64],
    rhobeg: f64,
    rhoend: f64,
    maxfun: usize,
    w: &mut [f64],
    o: Layout,
    ndim: usize,
    calfun: &mut F,
    max_valid_value: f64,
) -> Result<(f64, usize), NumError>
where
    F: FnMut(&[f64]) -> Result<f64, NumError>,
{
    let xbase = move |j: usize| o.xbase + j - 1;
    let xpt = move |k: usize, j: usize| o.xpt + (k - 1) + (j - 1) * npt;
    let fval = move |k: usize| o.fval + k - 1;
    let xopt = move |j: usize| o.xopt + j - 1;
    let gopt = move |i: usize| o.gopt + i - 1;
    let hq = move |i: usize| o.hq + i - 1;
    let pq = move |k: usize| o.pq + k - 1;
    let bmat = move |i: usize, j: usize| o.bmat + (i - 1) + (j - 1) * ndim;
    let zmat = move |k: usize, j: usize| o.zmat + (k - 1) + (j - 1) * npt;
    let sl = move |i: usize| o.sl + i - 1;
    let su = move |i: usize| o.su + i - 1;
    let xnew = move |i: usize| o.xnew + i - 1;
    let xalt = move |i: usize| o.xalt + i - 1;
    let d = move |i: usize| o.d + i - 1;
    let vlag = move |i: usize| o.vlag + i - 1;
    let wk = move |i: usize| o.w + i - 1;

    let half = 0.5_f64;
    let one = 1.0_f64;
    let ten = 10.0_f64;
    let tenth = 0.1_f64;
    let two = 2.0_f64;
    let zero = 0.0_f64;
    let np = n + 1;
    let nptm = npt - np;
    let nh = (n * np) / 2;
    let maxfun_i = maxfun as isize;
    let npt_i = npt as isize;

    let (nf0, kopt0) =
        prelim(n, npt, x, xl, xu, rhobeg, maxfun, w, o, ndim, calfun)?;
    let mut nf: isize = nf0;
    let mut kopt: usize = kopt0;
    let mut xoptsq = zero;
    for i in 1..=n {
        w[xopt(i)] = w[xpt(kopt, i)];
        xoptsq += spyres_math::pow2(w[xopt(i)]);
    }
    let mut fsave = w[fval(1)];
    let mut f = zero;

    // Scalars of BOBYQB that are assigned on only some paths are tracked as
    // `Option` where upstream could read them before assignment.
    let mut kbase: usize = 0;
    let mut rho = zero;
    let mut delta = zero;
    let mut nresc: isize = 0;
    let mut ntrits: isize = 0;
    let mut diffa = zero;
    let mut diffb = zero;
    let mut diffc = 0.0_f64;
    let mut itest: usize = 0;
    let mut nfsav: isize = 0;
    let mut dsq = zero;
    let mut crvmin;
    let mut dnorm = zero;
    let mut distsq = zero;
    let mut knew: usize = 0;
    let mut adelt = zero;
    let mut alpha = zero;
    let mut cauchy = zero;
    let mut denom = zero;
    let mut beta = zero;
    let mut ratio = zero;
    let mut vquad;
    let mut fopt;
    let mut diff;
    let mut ih: usize;
    let mut temp;
    let mut sum;

    let mut lbl = if nf < npt_i {
        Lb::L720
    } else {
        kbase = 1;
        rho = rhobeg;
        delta = rho;
        nresc = nf;
        ntrits = 0;
        diffa = zero;
        diffb = zero;
        itest = 0;
        nfsav = nf;
        Lb::L20
    };

    loop {
        match lbl {
            Lb::L20 => {
                if kopt != kbase {
                    ih = 0;
                    for j in 1..=n {
                        for i in 1..=j {
                            ih += 1;
                            if i < j {
                                w[gopt(j)] += w[hq(ih)] * w[xopt(i)];
                            }
                            w[gopt(i)] += w[hq(ih)] * w[xopt(j)];
                        }
                    }
                    if nf > npt_i {
                        for k in 1..=npt {
                            temp = zero;
                            for j in 1..=n {
                                temp += w[xpt(k, j)] * w[xopt(j)];
                            }
                            temp *= w[pq(k)];
                            for i in 1..=n {
                                w[gopt(i)] += temp * w[xpt(k, i)];
                            }
                        }
                    }
                }
                lbl = Lb::L60;
            }
            Lb::L60 => {
                let (dsq_t, crvmin_t) = trsbox(
                    n,
                    npt,
                    w,
                    o,
                    delta,
                    o.w,
                    o.w + n,
                    o.w + 2 * n,
                    o.w + 3 * n,
                    o.w + 4 * n,
                )?;
                dsq = dsq_t;
                crvmin = crvmin_t;
                dnorm = dmin1(delta, dsq.sqrt());
                if dnorm < half * rho {
                    ntrits = -1;
                    distsq = spyres_math::pow2(ten * rho);
                    if nf <= nfsav + 2 {
                        lbl = Lb::L650;
                        continue;
                    }
                    // mod_bobyqa.f:278. DIFFC is set at :593 by every
                    // CALFUN that does not exit, and nf > nfsav + 2 needs
                    // three of them since :229, so it is never unset here.
                    let dc = diffc;
                    let errbig = dmax1(dmax1(diffa, diffb), dc);
                    let frhosq = 0.125_f64 * rho * rho;
                    if crvmin > zero && errbig > frhosq * crvmin {
                        lbl = Lb::L650;
                        continue;
                    }
                    let bdtol = errbig / rho;
                    let mut to650 = false;
                    for j in 1..=n {
                        let mut bdtest = bdtol;
                        if w[xnew(j)] == w[sl(j)] {
                            bdtest = w[wk(j)];
                        }
                        if w[xnew(j)] == w[su(j)] {
                            bdtest = -w[wk(j)];
                        }
                        if bdtest < bdtol {
                            let mut curv = w[hq((j + j * j) / 2)];
                            for k in 1..=npt {
                                curv +=
                                    w[pq(k)] * spyres_math::pow2(w[xpt(k, j)]);
                            }
                            bdtest += half * curv * rho;
                            if bdtest < bdtol {
                                to650 = true;
                                break;
                            }
                        }
                    }
                    lbl = if to650 { Lb::L650 } else { Lb::L680 };
                    continue;
                }
                ntrits += 1;
                lbl = Lb::L90;
            }
            Lb::L90 => {
                if dsq <= 1.0e-3 * xoptsq {
                    let fracsq = 0.25_f64 * xoptsq;
                    let mut sumpq = zero;
                    for k in 1..=npt {
                        sumpq += w[pq(k)];
                        sum = -half * xoptsq;
                        for i in 1..=n {
                            sum += w[xpt(k, i)] * w[xopt(i)];
                        }
                        w[wk(npt + k)] = sum;
                        temp = fracsq - half * sum;
                        for i in 1..=n {
                            w[wk(i)] = w[bmat(k, i)];
                            w[vlag(i)] = sum * w[xpt(k, i)] + temp * w[xopt(i)];
                            let ip = npt + i;
                            for j in 1..=i {
                                w[bmat(ip, j)] = w[bmat(ip, j)]
                                    + w[wk(i)] * w[vlag(j)]
                                    + w[vlag(i)] * w[wk(j)];
                            }
                        }
                    }
                    for jj in 1..=nptm {
                        let mut sumz = zero;
                        let mut sumw = zero;
                        for k in 1..=npt {
                            sumz += w[zmat(k, jj)];
                            w[vlag(k)] = w[wk(npt + k)] * w[zmat(k, jj)];
                            sumw += w[vlag(k)];
                        }
                        for j in 1..=n {
                            sum = (fracsq * sumz - half * sumw) * w[xopt(j)];
                            for k in 1..=npt {
                                sum += w[vlag(k)] * w[xpt(k, j)];
                            }
                            w[wk(j)] = sum;
                            for k in 1..=npt {
                                w[bmat(k, j)] += sum * w[zmat(k, jj)];
                            }
                        }
                        for i in 1..=n {
                            let ip = i + npt;
                            temp = w[wk(i)];
                            for j in 1..=i {
                                w[bmat(ip, j)] += temp * w[wk(j)];
                            }
                        }
                    }
                    ih = 0;
                    for j in 1..=n {
                        w[wk(j)] = -half * sumpq * w[xopt(j)];
                        for k in 1..=npt {
                            w[wk(j)] += w[pq(k)] * w[xpt(k, j)];
                            w[xpt(k, j)] -= w[xopt(j)];
                        }
                        for i in 1..=j {
                            ih += 1;
                            w[hq(ih)] = w[hq(ih)]
                                + w[wk(i)] * w[xopt(j)]
                                + w[xopt(i)] * w[wk(j)];
                            w[bmat(npt + i, j)] = w[bmat(npt + j, i)];
                        }
                    }
                    for i in 1..=n {
                        w[xbase(i)] += w[xopt(i)];
                        w[xnew(i)] -= w[xopt(i)];
                        w[sl(i)] -= w[xopt(i)];
                        w[su(i)] -= w[xopt(i)];
                        w[xopt(i)] = zero;
                    }
                    xoptsq = zero;
                }
                lbl = if ntrits == 0 { Lb::L210 } else { Lb::L230 };
            }
            Lb::L190 => {
                nfsav = nf;
                kbase = kopt;
                let (nf_r, kopt_r) = rescue(
                    n,
                    npt,
                    xl,
                    xu,
                    maxfun,
                    w,
                    o,
                    ndim,
                    nf,
                    delta,
                    kopt,
                    o.w,
                    o.w + 2 * n,
                    o.w + ndim + n,
                    calfun,
                )?;
                nf = nf_r;
                kopt = kopt_r;
                xoptsq = zero;
                if kopt != kbase {
                    for i in 1..=n {
                        w[xopt(i)] = w[xpt(kopt, i)];
                        xoptsq += spyres_math::pow2(w[xopt(i)]);
                    }
                }
                if nf < 0 {
                    nf = maxfun_i;
                    lbl = Lb::L720;
                    continue;
                }
                nresc = nf;
                if nfsav < nf {
                    nfsav = nf;
                    lbl = Lb::L20;
                    continue;
                }
                if ntrits > 0 {
                    lbl = Lb::L60;
                    continue;
                }
                lbl = Lb::L210;
            }
            Lb::L210 => {
                let (al, ca) = altmov(
                    n,
                    npt,
                    w,
                    o,
                    ndim,
                    kopt,
                    knew,
                    adelt,
                    o.w,
                    o.w + n,
                    o.w + ndim,
                )?;
                alpha = al;
                cauchy = ca;
                for i in 1..=n {
                    w[d(i)] = w[xnew(i)] - w[xopt(i)];
                }
                lbl = Lb::L230;
            }
            Lb::L230 => {
                for k in 1..=npt {
                    let mut suma = zero;
                    let mut sumb = zero;
                    sum = zero;
                    for j in 1..=n {
                        suma += w[xpt(k, j)] * w[d(j)];
                        sumb += w[xpt(k, j)] * w[xopt(j)];
                        sum += w[bmat(k, j)] * w[d(j)];
                    }
                    w[wk(k)] = suma * (half * suma + sumb);
                    w[vlag(k)] = sum;
                    w[wk(npt + k)] = suma;
                }
                beta = zero;
                for jj in 1..=nptm {
                    sum = zero;
                    for k in 1..=npt {
                        sum += w[zmat(k, jj)] * w[wk(k)];
                    }
                    beta -= sum * sum;
                    for k in 1..=npt {
                        w[vlag(k)] += sum * w[zmat(k, jj)];
                    }
                }
                dsq = zero;
                let mut bsum = zero;
                let mut dx = zero;
                for j in 1..=n {
                    dsq += spyres_math::pow2(w[d(j)]);
                    sum = zero;
                    for k in 1..=npt {
                        sum += w[wk(k)] * w[bmat(k, j)];
                    }
                    bsum += sum * w[d(j)];
                    let jp = npt + j;
                    for i in 1..=n {
                        sum += w[bmat(jp, i)] * w[d(i)];
                    }
                    w[vlag(jp)] = sum;
                    bsum += sum * w[d(j)];
                    dx += w[d(j)] * w[xopt(j)];
                }
                beta = dx * dx + dsq * (xoptsq + dx + dx + half * dsq) + beta
                    - bsum;
                w[vlag(kopt)] += one;
                if ntrits == 0 {
                    denom = spyres_math::pow2(w[vlag(knew)]) + alpha * beta;
                    if denom < cauchy && cauchy > zero {
                        for i in 1..=n {
                            w[xnew(i)] = w[xalt(i)];
                            w[d(i)] = w[xnew(i)] - w[xopt(i)];
                        }
                        cauchy = zero;
                        lbl = Lb::L230;
                        continue;
                    }
                    if denom <= half * spyres_math::pow2(w[vlag(knew)]) {
                        if nf > nresc {
                            lbl = Lb::L190;
                            continue;
                        }
                        lbl = Lb::L720;
                        continue;
                    }
                } else {
                    let delsq = delta * delta;
                    let mut scaden = zero;
                    let mut biglsq = zero;
                    knew = 0;
                    for k in 1..=npt {
                        if k == kopt {
                            continue;
                        }
                        let mut hdiag = zero;
                        for jj in 1..=nptm {
                            hdiag += spyres_math::pow2(w[zmat(k, jj)]);
                        }
                        let den = beta * hdiag + spyres_math::pow2(w[vlag(k)]);
                        distsq = zero;
                        for j in 1..=n {
                            distsq +=
                                spyres_math::pow2(w[xpt(k, j)] - w[xopt(j)]);
                        }
                        temp = dmax1(one, spyres_math::pow2(distsq / delsq));
                        if temp * den > scaden {
                            scaden = temp * den;
                            knew = k;
                            denom = den;
                        }
                        biglsq =
                            dmax1(biglsq, temp * spyres_math::pow2(w[vlag(k)]));
                    }
                    if scaden <= half * biglsq {
                        if nf > nresc {
                            lbl = Lb::L190;
                            continue;
                        }
                        lbl = Lb::L720;
                        continue;
                    }
                }
                lbl = Lb::L360;
            }
            Lb::L360 => {
                for i in 1..=n {
                    x[i - 1] = dmin1(
                        dmax1(xl[i - 1], w[xbase(i)] + w[xnew(i)]),
                        xu[i - 1],
                    );
                    if w[xnew(i)] == w[sl(i)] {
                        x[i - 1] = xl[i - 1];
                    }
                    if w[xnew(i)] == w[su(i)] {
                        x[i - 1] = xu[i - 1];
                    }
                }
                if nf >= maxfun_i {
                    lbl = Lb::L720;
                    continue;
                }
                nf += 1;
                f = calfun(&x[..n])?;
                if ntrits == -1 {
                    fsave = f;
                    lbl = Lb::L720;
                    continue;
                }
                fopt = w[fval(kopt)];
                vquad = zero;
                ih = 0;
                for j in 1..=n {
                    vquad += w[d(j)] * w[gopt(j)];
                    for i in 1..=j {
                        ih += 1;
                        temp = w[d(i)] * w[d(j)];
                        if i == j {
                            temp *= half;
                        }
                        vquad += w[hq(ih)] * temp;
                    }
                }
                for k in 1..=npt {
                    vquad +=
                        half * w[pq(k)] * spyres_math::pow2(w[wk(npt + k)]);
                }
                diff = f - fopt - vquad;
                diffc = diffb;
                diffb = diffa;
                diffa = diff.abs();
                if dnorm > rho {
                    nfsav = nf;
                }
                if ntrits > 0 {
                    if vquad >= zero {
                        lbl = Lb::L720;
                        continue;
                    }
                    let r = (f - fopt) / vquad;
                    ratio = r;
                    if r <= tenth {
                        delta = dmin1(half * delta, dnorm);
                    } else if r <= 0.7_f64 {
                        delta = dmax1(half * delta, dnorm);
                    } else {
                        delta = dmax1(half * delta, dnorm + dnorm);
                    }
                    if delta <= 1.5_f64 * rho {
                        delta = rho;
                    }
                    if f < fopt {
                        let ksav = knew;
                        let densav = denom;
                        let delsq = delta * delta;
                        let mut scaden = zero;
                        let mut biglsq = zero;
                        knew = 0;
                        for k in 1..=npt {
                            let mut hdiag = zero;
                            for jj in 1..=nptm {
                                hdiag += spyres_math::pow2(w[zmat(k, jj)]);
                            }
                            let den =
                                beta * hdiag + spyres_math::pow2(w[vlag(k)]);
                            distsq = zero;
                            for j in 1..=n {
                                distsq += spyres_math::pow2(
                                    w[xpt(k, j)] - w[xnew(j)],
                                );
                            }
                            temp =
                                dmax1(one, spyres_math::pow2(distsq / delsq));
                            if temp * den > scaden {
                                scaden = temp * den;
                                knew = k;
                                denom = den;
                            }
                            biglsq = dmax1(
                                biglsq,
                                temp * spyres_math::pow2(w[vlag(k)]),
                            );
                        }
                        if scaden <= half * biglsq {
                            knew = ksav;
                            denom = densav;
                        }
                    }
                }
                update(n, npt, w, o, ndim, o.w, beta, denom, knew)?;
                ih = 0;
                let pqold = w[pq(knew)];
                w[pq(knew)] = zero;
                for i in 1..=n {
                    temp = pqold * w[xpt(knew, i)];
                    for j in 1..=i {
                        ih += 1;
                        w[hq(ih)] += temp * w[xpt(knew, j)];
                    }
                }
                for jj in 1..=nptm {
                    temp = diff * w[zmat(knew, jj)];
                    for k in 1..=npt {
                        w[pq(k)] += temp * w[zmat(k, jj)];
                    }
                }
                w[fval(knew)] = f;
                for i in 1..=n {
                    w[xpt(knew, i)] = w[xnew(i)];
                    w[wk(i)] = w[bmat(knew, i)];
                }
                for k in 1..=npt {
                    let mut suma = zero;
                    for jj in 1..=nptm {
                        suma += w[zmat(knew, jj)] * w[zmat(k, jj)];
                    }
                    let mut sumb = zero;
                    for j in 1..=n {
                        sumb += w[xpt(k, j)] * w[xopt(j)];
                    }
                    temp = suma * sumb;
                    for i in 1..=n {
                        w[wk(i)] += temp * w[xpt(k, i)];
                    }
                }
                for i in 1..=n {
                    w[gopt(i)] += diff * w[wk(i)];
                }
                if f < fopt {
                    kopt = knew;
                    xoptsq = zero;
                    ih = 0;
                    for j in 1..=n {
                        w[xopt(j)] = w[xnew(j)];
                        xoptsq += spyres_math::pow2(w[xopt(j)]);
                        for i in 1..=j {
                            ih += 1;
                            if i < j {
                                w[gopt(j)] += w[hq(ih)] * w[d(i)];
                            }
                            w[gopt(i)] += w[hq(ih)] * w[d(j)];
                        }
                    }
                    for k in 1..=npt {
                        temp = zero;
                        for j in 1..=n {
                            temp += w[xpt(k, j)] * w[d(j)];
                        }
                        temp *= w[pq(k)];
                        for i in 1..=n {
                            w[gopt(i)] += temp * w[xpt(k, i)];
                        }
                    }
                }
                if ntrits > 0 {
                    for k in 1..=npt {
                        w[vlag(k)] = w[fval(k)] - w[fval(kopt)];
                        w[wk(k)] = zero;
                    }
                    // mod_bobyqa.f:734-742: upstream's loop ends before the update of W, so the
                    // update below uses the final SUM and J = NPTM+1: it reads
                    // ZMAT column NPTM+1, which lies in W past ZMAT.
                    // Deferred bug #1374 (ZMAT(:,NPTM+1) is the SL segment of W).
                    sum = zero;
                    for j in 1..=nptm {
                        sum = zero;
                        for k in 1..=npt {
                            sum += w[zmat(k, j)] * w[vlag(k)];
                        }
                    }
                    for k in 1..=npt {
                        let jcol = nptm + 1;
                        w[wk(k)] += sum * w[zmat(k, jcol)];
                    }
                    for k in 1..=npt {
                        sum = zero;
                        for j in 1..=n {
                            sum += w[xpt(k, j)] * w[xopt(j)];
                        }
                        w[wk(k + npt)] = w[wk(k)];
                        w[wk(k)] = sum * w[wk(k)];
                    }
                    let mut gqsq = zero;
                    let mut gisq = zero;
                    for i in 1..=n {
                        sum = zero;
                        for k in 1..=npt {
                            sum += w[bmat(k, i)] * w[vlag(k)]
                                + w[xpt(k, i)] * w[wk(k)];
                        }
                        if w[xopt(i)] == w[sl(i)] {
                            gqsq += spyres_math::pow2(dmin1(zero, w[gopt(i)]));
                            gisq += spyres_math::pow2(dmin1(zero, sum));
                        } else if w[xopt(i)] == w[su(i)] {
                            gqsq += spyres_math::pow2(dmax1(zero, w[gopt(i)]));
                            gisq += spyres_math::pow2(dmax1(zero, sum));
                        } else {
                            gqsq += spyres_math::pow2(w[gopt(i)]);
                            gisq += sum * sum;
                        }
                        w[vlag(npt + i)] = sum;
                    }
                    itest += 1;
                    if gqsq < ten * gisq {
                        itest = 0;
                    }
                    let mut do_replace = itest >= 3;
                    if !do_replace {
                        for k in 1..=npt {
                            if w[fval(k)] > max_valid_value {
                                do_replace = true;
                                break;
                            }
                        }
                    }
                    if do_replace {
                        for i in 1..=npt.max(nh) {
                            if i <= n {
                                w[gopt(i)] = w[vlag(npt + i)];
                            }
                            if i <= npt {
                                w[pq(i)] = w[wk(npt + i)];
                            }
                            if i <= nh {
                                w[hq(i)] = zero;
                            }
                            itest = 0;
                        }
                    }
                }
                if ntrits == 0 {
                    lbl = Lb::L60;
                    continue;
                }
                if f <= fopt + tenth * vquad {
                    lbl = Lb::L60;
                    continue;
                }
                distsq = dmax1(
                    spyres_math::pow2(two * delta),
                    spyres_math::pow2(ten * rho),
                );
                lbl = Lb::L650;
            }
            Lb::L650 => {
                knew = 0;
                for k in 1..=npt {
                    sum = zero;
                    for j in 1..=n {
                        sum += spyres_math::pow2(w[xpt(k, j)] - w[xopt(j)]);
                    }
                    if sum > distsq {
                        knew = k;
                        distsq = sum;
                    }
                }
                if knew > 0 {
                    let dist = distsq.sqrt();
                    if ntrits == -1 {
                        delta = dmin1(tenth * delta, half * dist);
                        if delta <= 1.5_f64 * rho {
                            delta = rho;
                        }
                    }
                    ntrits = 0;
                    adelt = dmax1(dmin1(tenth * dist, delta), rho);
                    dsq = adelt * adelt;
                    lbl = Lb::L90;
                    continue;
                }
                if ntrits == -1 {
                    lbl = Lb::L680;
                    continue;
                }
                // RATIO is always set on a pass that reaches
                // here (ntrits > 0 only: mod_bobyqa.f:600-607, :801, :832-838).
                if ratio > zero {
                    lbl = Lb::L60;
                    continue;
                }
                if dmax1(delta, dnorm) > rho {
                    lbl = Lb::L60;
                    continue;
                }
                lbl = Lb::L680;
            }
            Lb::L680 => {
                if rho > rhoend {
                    delta = half * rho;
                    let r = rho / rhoend;
                    ratio = r;
                    if r <= 16.0_f64 {
                        rho = rhoend;
                    } else if r <= 250.0_f64 {
                        rho = r.sqrt() * rhoend;
                    } else {
                        rho *= tenth;
                    }
                    delta = dmax1(delta, rho);
                    ntrits = 0;
                    nfsav = nf;
                    lbl = Lb::L60;
                    continue;
                }
                if ntrits == -1 {
                    lbl = Lb::L360;
                    continue;
                }
                lbl = Lb::L720;
            }
            Lb::L720 => {
                if w[fval(kopt)] <= fsave {
                    for i in 1..=n {
                        x[i - 1] = dmin1(
                            dmax1(xl[i - 1], w[xbase(i)] + w[xopt(i)]),
                            xu[i - 1],
                        );
                        if w[xopt(i)] == w[sl(i)] {
                            x[i - 1] = xl[i - 1];
                        }
                        if w[xopt(i)] == w[su(i)] {
                            x[i - 1] = xu[i - 1];
                        }
                    }
                    f = w[fval(kopt)];
                }
                return Ok((f, nf.max(0) as usize));
            }
        }
    }
}

/// `ALTMOV` (`mod_bobyqa.f:891-1185`). `glag`, `hcol` and `ww` are 0-based
/// offsets in `w` of `GLAG(N)`, `HCOL(NPT)` and `W(2N)`. Returns
/// `(ALPHA, CAUCHY)`; `XNEW` and `XALT` are written in place.
///
/// # Errors
///
/// Returns an error if workspace bounds are insufficient.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn altmov(
    n: usize,
    npt: usize,
    w: &mut [f64],
    o: Layout,
    ndim: usize,
    kopt: usize,
    knew: usize,
    adelt: f64,
    glag: usize,
    hcol: usize,
    ww: usize,
) -> Result<(f64, f64), NumError> {
    let xpt = move |k: usize, j: usize| o.xpt + (k - 1) + (j - 1) * npt;
    let xopt = move |j: usize| o.xopt + j - 1;
    let bmat = move |i: usize, j: usize| o.bmat + (i - 1) + (j - 1) * ndim;
    let zmat = move |k: usize, j: usize| o.zmat + (k - 1) + (j - 1) * npt;
    let sl = move |i: usize| o.sl + i - 1;
    let su = move |i: usize| o.su + i - 1;
    let xnew = move |i: usize| o.xnew + i - 1;
    let xalt = move |i: usize| o.xalt + i - 1;
    let glag = move |i: usize| glag + i - 1;
    let hcol = move |k: usize| hcol + k - 1;
    let wv = move |i: usize| ww + i - 1;

    let half = 0.5_f64;
    let one = 1.0_f64;
    let zero = 0.0_f64;
    let cnst = one + 2.0_f64.sqrt();
    for k in 1..=npt {
        w[hcol(k)] = zero;
    }
    for j in 1..(npt - n) {
        let temp = w[zmat(knew, j)];
        for k in 1..=npt {
            w[hcol(k)] += temp * w[zmat(k, j)];
        }
    }
    let alpha = w[hcol(knew)];
    let ha = half * alpha;
    for i in 1..=n {
        w[glag(i)] = w[bmat(knew, i)];
    }
    for k in 1..=npt {
        let mut temp = zero;
        for j in 1..=n {
            temp += w[xpt(k, j)] * w[xopt(j)];
        }
        temp *= w[hcol(k)];
        for i in 1..=n {
            w[glag(i)] += temp * w[xpt(k, i)];
        }
    }
    let mut presav = zero;
    let mut ksav: Option<usize> = None;
    let mut stpsav = zero;
    let mut ibdsav: isize = 0;
    let mut step = zero;
    for k in 1..=npt {
        if k == kopt {
            continue;
        }
        let mut dderiv = zero;
        let mut distsq = zero;
        for i in 1..=n {
            let temp = w[xpt(k, i)] - w[xopt(i)];
            dderiv += w[glag(i)] * temp;
            distsq += temp * temp;
        }
        let mut subd = adelt / distsq.sqrt();
        let mut slbd = -subd;
        let mut ilbd: isize = 0;
        let mut iubd: isize = 0;
        let sumin = dmin1(one, subd);
        for i in 1..=n {
            let temp = w[xpt(k, i)] - w[xopt(i)];
            if temp > zero {
                if slbd * temp < w[sl(i)] - w[xopt(i)] {
                    slbd = (w[sl(i)] - w[xopt(i)]) / temp;
                    ilbd = -(i as isize);
                }
                if subd * temp > w[su(i)] - w[xopt(i)] {
                    subd = dmax1(sumin, (w[su(i)] - w[xopt(i)]) / temp);
                    iubd = i as isize;
                }
            } else if temp < zero {
                if slbd * temp > w[su(i)] - w[xopt(i)] {
                    slbd = (w[su(i)] - w[xopt(i)]) / temp;
                    ilbd = i as isize;
                }
                if subd * temp < w[sl(i)] - w[xopt(i)] {
                    subd = dmax1(sumin, (w[sl(i)] - w[xopt(i)]) / temp);
                    iubd = -(i as isize);
                }
            }
        }
        let mut vlag;
        let mut isbd;
        let mut temp;
        if k == knew {
            let diff = dderiv - one;
            step = slbd;
            vlag = slbd * (dderiv - slbd * diff);
            isbd = ilbd;
            temp = subd * (dderiv - subd * diff);
            if temp.abs() > vlag.abs() {
                step = subd;
                vlag = temp;
                isbd = iubd;
            }
            let tempd = half * dderiv;
            let tempa = tempd - diff * slbd;
            let tempb = tempd - diff * subd;
            if tempa * tempb < zero {
                temp = tempd * tempd / diff;
                if temp.abs() > vlag.abs() {
                    step = tempd / diff;
                    vlag = temp;
                    isbd = 0;
                }
            }
        } else {
            step = slbd;
            vlag = slbd * (one - slbd);
            isbd = ilbd;
            temp = subd * (one - subd);
            if temp.abs() > vlag.abs() {
                step = subd;
                vlag = temp;
                isbd = iubd;
            }
            if subd > half && vlag.abs() < 0.25_f64 {
                step = half;
                vlag = 0.25_f64;
                isbd = 0;
            }
            vlag *= dderiv;
        }
        temp = step * (one - step) * distsq;
        let predsq = vlag * vlag * (vlag * vlag + ha * temp * temp);
        if predsq > presav {
            presav = predsq;
            ksav = Some(k);
            stpsav = step;
            ibdsav = isbd;
        }
    }
    // mod_bobyqa.f:1070-1074. KSAV is unset upstream when no PREDSQ exceeds
    // PRESAV (undefined behaviour, #1393, #169).
    let ksav = ksav.ok_or(NumError::InvalidParameter(
        "ALTMOV read KSAV before setting it: no PREDSQ exceeded PRESAV (#1393, #169)",
    ))?;
    for i in 1..=n {
        let temp = w[xopt(i)] + stpsav * (w[xpt(ksav, i)] - w[xopt(i)]);
        w[xnew(i)] = dmax1(w[sl(i)], dmin1(w[su(i)], temp));
    }
    if ibdsav < 0 {
        let i = (-ibdsav) as usize;
        w[xnew(i)] = w[sl(i)];
    }
    if ibdsav > 0 {
        let i = ibdsav as usize;
        w[xnew(i)] = w[su(i)];
    }
    let bigstp = adelt + adelt;
    let mut iflag = 0_i32;
    let mut cauchy;
    let mut csave = zero;
    loop {
        // label 100
        let mut wfixsq = zero;
        let mut ggfree = zero;
        for i in 1..=n {
            w[wv(i)] = zero;
            let tempa = dmin1(w[xopt(i)] - w[sl(i)], w[glag(i)]);
            let tempb = dmax1(w[xopt(i)] - w[su(i)], w[glag(i)]);
            if tempa > zero || tempb < zero {
                w[wv(i)] = bigstp;
                ggfree += spyres_math::pow2(w[glag(i)]);
            }
        }
        if ggfree == zero {
            cauchy = zero;
            return Ok((alpha, cauchy));
        }
        // label 120
        loop {
            let temp = adelt * adelt - wfixsq;
            if temp > zero {
                let wsqsav = wfixsq;
                step = (temp / ggfree).sqrt();
                ggfree = zero;
                for i in 1..=n {
                    if w[wv(i)] == bigstp {
                        let t = w[xopt(i)] - step * w[glag(i)];
                        if t <= w[sl(i)] {
                            w[wv(i)] = w[sl(i)] - w[xopt(i)];
                            wfixsq += spyres_math::pow2(w[wv(i)]);
                        } else if t >= w[su(i)] {
                            w[wv(i)] = w[su(i)] - w[xopt(i)];
                            wfixsq += spyres_math::pow2(w[wv(i)]);
                        } else {
                            ggfree += spyres_math::pow2(w[glag(i)]);
                        }
                    }
                }
                if wfixsq > wsqsav && ggfree > zero {
                    continue;
                }
            }
            break;
        }
        let mut gw = zero;
        for i in 1..=n {
            if w[wv(i)] == bigstp {
                w[wv(i)] = -step * w[glag(i)];
                w[xalt(i)] =
                    dmax1(w[sl(i)], dmin1(w[su(i)], w[xopt(i)] + w[wv(i)]));
            } else if w[wv(i)] == zero {
                w[xalt(i)] = w[xopt(i)];
            } else if w[glag(i)] > zero {
                w[xalt(i)] = w[sl(i)];
            } else {
                w[xalt(i)] = w[su(i)];
            }
            gw += w[glag(i)] * w[wv(i)];
        }
        let mut curv = zero;
        for k in 1..=npt {
            let mut temp = zero;
            for j in 1..=n {
                temp += w[xpt(k, j)] * w[wv(j)];
            }
            curv += w[hcol(k)] * temp * temp;
        }
        if iflag == 1 {
            curv = -curv;
        }
        if curv > -gw && curv < -cnst * gw {
            let scale = -gw / curv;
            for i in 1..=n {
                let temp = w[xopt(i)] + scale * w[wv(i)];
                w[xalt(i)] = dmax1(w[sl(i)], dmin1(w[su(i)], temp));
            }
            cauchy = spyres_math::pow2(half * gw * scale);
        } else {
            cauchy = spyres_math::pow2(gw + half * curv);
        }
        if iflag == 0 {
            for i in 1..=n {
                w[glag(i)] = -w[glag(i)];
                w[wv(n + i)] = w[xalt(i)];
            }
            csave = cauchy;
            iflag = 1;
            continue;
        }
        break;
    }
    if csave > cauchy {
        for i in 1..=n {
            w[xalt(i)] = w[wv(n + i)];
        }
        cauchy = csave;
    }
    Ok((alpha, cauchy))
}

/// `PRELIM` (`mod_bobyqa.f:1188-1350`). Returns `(NF, KOPT)`.
///
/// # Errors
///
/// Propagates objective errors.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn prelim<F>(
    n: usize,
    npt: usize,
    x: &mut [f64],
    xl: &[f64],
    xu: &[f64],
    rhobeg: f64,
    maxfun: usize,
    w: &mut [f64],
    o: Layout,
    ndim: usize,
    calfun: &mut F,
) -> Result<(isize, usize), NumError>
where
    F: FnMut(&[f64]) -> Result<f64, NumError>,
{
    let xbase = move |j: usize| o.xbase + j - 1;
    let xpt = move |k: usize, j: usize| o.xpt + (k - 1) + (j - 1) * npt;
    let fval = move |k: usize| o.fval + k - 1;
    let gopt = move |i: usize| o.gopt + i - 1;
    let hq = move |i: usize| o.hq + i - 1;
    let pq = move |k: usize| o.pq + k - 1;
    let bmat = move |i: usize, j: usize| o.bmat + (i - 1) + (j - 1) * ndim;
    let zmat = move |k: usize, j: usize| o.zmat + (k - 1) + (j - 1) * npt;
    let sl = move |i: usize| o.sl + i - 1;
    let su = move |i: usize| o.su + i - 1;

    let half = 0.5_f64;
    let one = 1.0_f64;
    let two = 2.0_f64;
    let zero = 0.0_f64;
    let rhosq = rhobeg * rhobeg;
    let recip = one / rhosq;
    let np = n + 1;
    for j in 1..=n {
        w[xbase(j)] = x[j - 1];
        for k in 1..=npt {
            w[xpt(k, j)] = zero;
        }
        for i in 1..=ndim {
            w[bmat(i, j)] = zero;
        }
    }
    for ih in 1..=(n * np) / 2 {
        w[hq(ih)] = zero;
    }
    for k in 1..=npt {
        w[pq(k)] = zero;
        for j in 1..=(npt - np) {
            w[zmat(k, j)] = zero;
        }
    }
    let mut nf: usize = 0;
    let mut kopt: usize = 0;
    let mut stepa = zero;
    let mut stepb = zero;
    let mut ipt: usize = 0;
    let mut jpt: usize = 0;
    let mut fbeg = zero;
    loop {
        let nfm = nf;
        let nfx = nf as isize - n as isize;
        nf += 1;
        if nfm <= 2 * n {
            if nfm >= 1 && nfm <= n {
                stepa = rhobeg;
                if w[su(nfm)] == zero {
                    stepa = -stepa;
                }
                w[xpt(nf, nfm)] = stepa;
            } else if nfm > n {
                let nfx = nfx as usize;
                stepa = w[xpt(nf - n, nfx)];
                stepb = -rhobeg;
                if w[sl(nfx)] == zero {
                    stepb = dmin1(two * rhobeg, w[su(nfx)]);
                }
                if w[su(nfx)] == zero {
                    stepb = dmax1(-two * rhobeg, w[sl(nfx)]);
                }
                w[xpt(nf, nfx)] = stepb;
            }
        } else {
            let mut itemp = (nfm - np) / n;
            jpt = nfm - itemp * n - n;
            ipt = jpt + itemp;
            if ipt > n {
                itemp = jpt;
                jpt = ipt - n;
                ipt = itemp;
            }
            w[xpt(nf, ipt)] = w[xpt(ipt + 1, ipt)];
            w[xpt(nf, jpt)] = w[xpt(jpt + 1, jpt)];
        }
        for j in 1..=n {
            x[j - 1] =
                dmin1(dmax1(xl[j - 1], w[xbase(j)] + w[xpt(nf, j)]), xu[j - 1]);
            if w[xpt(nf, j)] == w[sl(j)] {
                x[j - 1] = xl[j - 1];
            }
            if w[xpt(nf, j)] == w[su(j)] {
                x[j - 1] = xu[j - 1];
            }
        }
        let f = calfun(&x[..n])?;
        w[fval(nf)] = f;
        if nf == 1 {
            fbeg = f;
            kopt = 1;
        } else if f < w[fval(kopt)] {
            kopt = nf;
        }
        if nf <= 2 * n + 1 {
            if nf >= 2 && nf <= n + 1 {
                w[gopt(nfm)] = (f - fbeg) / stepa;
                if npt < nf + n {
                    w[bmat(1, nfm)] = -one / stepa;
                    w[bmat(nf, nfm)] = one / stepa;
                    w[bmat(npt + nfm, nfm)] = -half * rhosq;
                }
            } else if nf >= n + 2 {
                let nfx = nfx as usize;
                let ih = (nfx * (nfx + 1)) / 2;
                let temp = (f - fbeg) / stepb;
                let diff = stepb - stepa;
                w[hq(ih)] = two * (temp - w[gopt(nfx)]) / diff;
                w[gopt(nfx)] = (w[gopt(nfx)] * stepb - temp * stepa) / diff;
                if stepa * stepb < zero && f < w[fval(nf - n)] {
                    w[fval(nf)] = w[fval(nf - n)];
                    w[fval(nf - n)] = f;
                    if kopt == nf {
                        kopt = nf - n;
                    }
                    w[xpt(nf - n, nfx)] = stepb;
                    w[xpt(nf, nfx)] = stepa;
                }
                w[bmat(1, nfx)] = -(stepa + stepb) / (stepa * stepb);
                w[bmat(nf, nfx)] = -half / w[xpt(nf - n, nfx)];
                w[bmat(nf - n, nfx)] = -w[bmat(1, nfx)] - w[bmat(nf, nfx)];
                w[zmat(1, nfx)] = two.sqrt() / (stepa * stepb);
                w[zmat(nf, nfx)] = half.sqrt() / rhosq;
                w[zmat(nf - n, nfx)] = -w[zmat(1, nfx)] - w[zmat(nf, nfx)];
            }
        } else {
            let nfx = nfx as usize;
            let ih = (ipt * (ipt - 1)) / 2 + jpt;
            w[zmat(1, nfx)] = recip;
            w[zmat(nf, nfx)] = recip;
            w[zmat(ipt + 1, nfx)] = -recip;
            w[zmat(jpt + 1, nfx)] = -recip;
            let temp = w[xpt(nf, ipt)] * w[xpt(nf, jpt)];
            w[hq(ih)] = (fbeg - w[fval(ipt + 1)] - w[fval(jpt + 1)] + f) / temp;
        }
        if nf < npt && nf < maxfun {
            continue;
        }
        return Ok((nf as isize, kopt));
    }
}

/// Labels of `RESCUE` that are `GOTO` targets.
#[derive(Clone, Copy)]
enum Rl {
    L80,
    L120,
    L260,
}

/// `RESCUE` (`mod_bobyqa.f:1353-1769`). `ptsaux` (2 by N), `ptsid` (NPT) and
/// `wr` (the first NDIM+NPT elements) are 0-based offsets in `w`. Returns
/// `(NF, KOPT)`; `NF` is `-1` when `MAXFUN` prevents further progress.
///
/// # Errors
///
/// Propagates objective or workspace errors.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn rescue<F>(
    n: usize,
    npt: usize,
    xl: &[f64],
    xu: &[f64],
    maxfun: usize,
    w: &mut [f64],
    o: Layout,
    ndim: usize,
    nf_in: isize,
    delta: f64,
    kopt_in: usize,
    ptsaux: usize,
    ptsid: usize,
    wr: usize,
    calfun: &mut F,
) -> Result<(isize, usize), NumError>
where
    F: FnMut(&[f64]) -> Result<f64, NumError>,
{
    need_w(w, wr + ndim + npt)?;
    let xbase = move |j: usize| o.xbase + j - 1;
    let xpt = move |k: usize, j: usize| o.xpt + (k - 1) + (j - 1) * npt;
    let fval = move |k: usize| o.fval + k - 1;
    let xopt = move |j: usize| o.xopt + j - 1;
    let gopt = move |i: usize| o.gopt + i - 1;
    let hq = move |i: usize| o.hq + i - 1;
    let pq = move |k: usize| o.pq + k - 1;
    let bmat = move |i: usize, j: usize| o.bmat + (i - 1) + (j - 1) * ndim;
    let zmat = move |k: usize, j: usize| o.zmat + (k - 1) + (j - 1) * npt;
    let sl = move |i: usize| o.sl + i - 1;
    let su = move |i: usize| o.su + i - 1;
    let vlag = move |i: usize| o.vlag + i - 1;
    let pa = move |r: usize, j: usize| ptsaux + (r - 1) + (j - 1) * 2;
    let pid = move |k: usize| ptsid + k - 1;
    let wv = move |i: usize| wr + i - 1;

    let half = 0.5_f64;
    let one = 1.0_f64;
    let zero = 0.0_f64;
    let np = n + 1;
    let sfrac = half / (np as f64);
    let nptm = npt - np;
    let mut nf = nf_in;
    let mut kopt = kopt_in;
    let mut sumpq = zero;
    let mut winc = zero;
    for k in 1..=npt {
        let mut distsq = zero;
        for j in 1..=n {
            w[xpt(k, j)] -= w[xopt(j)];
            distsq += spyres_math::pow2(w[xpt(k, j)]);
        }
        sumpq += w[pq(k)];
        w[wv(ndim + k)] = distsq;
        winc = dmax1(winc, distsq);
        for j in 1..=nptm {
            w[zmat(k, j)] = zero;
        }
    }
    let mut ih = 0;
    for j in 1..=n {
        w[wv(j)] = half * sumpq * w[xopt(j)];
        for k in 1..=npt {
            w[wv(j)] += w[pq(k)] * w[xpt(k, j)];
        }
        for i in 1..=j {
            ih += 1;
            w[hq(ih)] =
                w[hq(ih)] + w[wv(i)] * w[xopt(j)] + w[wv(j)] * w[xopt(i)];
        }
    }
    for j in 1..=n {
        w[xbase(j)] += w[xopt(j)];
        w[sl(j)] -= w[xopt(j)];
        w[su(j)] -= w[xopt(j)];
        w[xopt(j)] = zero;
        w[pa(1, j)] = dmin1(delta, w[su(j)]);
        w[pa(2, j)] = dmax1(-delta, w[sl(j)]);
        if w[pa(1, j)] + w[pa(2, j)] < zero {
            let temp = w[pa(1, j)];
            w[pa(1, j)] = w[pa(2, j)];
            w[pa(2, j)] = temp;
        }
        if w[pa(2, j)].abs() < half * w[pa(1, j)].abs() {
            w[pa(2, j)] = half * w[pa(1, j)];
        }
        for i in 1..=ndim {
            w[bmat(i, j)] = zero;
        }
    }
    let fbase = w[fval(kopt)];
    w[pid(1)] = sfrac;
    for j in 1..=n {
        let jp = j + 1;
        let jpn = jp + n;
        w[pid(jp)] = (j as f64) + sfrac;
        if jpn <= npt {
            w[pid(jpn)] = (j as f64) / (np as f64) + sfrac;
            let temp = one / (w[pa(1, j)] - w[pa(2, j)]);
            w[bmat(jp, j)] = -temp + one / w[pa(1, j)];
            w[bmat(jpn, j)] = temp + one / w[pa(2, j)];
            w[bmat(1, j)] = -w[bmat(jp, j)] - w[bmat(jpn, j)];
            w[zmat(1, j)] = 2.0_f64.sqrt() / (w[pa(1, j)] * w[pa(2, j)]).abs();
            w[zmat(jp, j)] = w[zmat(1, j)] * w[pa(2, j)] * temp;
            w[zmat(jpn, j)] = -w[zmat(1, j)] * w[pa(1, j)] * temp;
        } else {
            w[bmat(1, j)] = -one / w[pa(1, j)];
            w[bmat(jp, j)] = one / w[pa(1, j)];
            w[bmat(j + npt, j)] = -half * spyres_math::pow2(w[pa(1, j)]);
        }
    }
    if npt >= n + np {
        for k in (2 * np)..=npt {
            // IW is an INTEGER: the real quotient is truncated.
            let iw = (((k - np) as f64 - half) / (n as f64)) as usize;
            let ip = k - np - iw * n;
            let mut iq = ip + iw;
            if iq > n {
                iq -= n;
            }
            w[pid(k)] = (ip as f64) + (iq as f64) / (np as f64) + sfrac;
            let temp = one / (w[pa(1, ip)] * w[pa(1, iq)]);
            w[zmat(1, k - np)] = temp;
            w[zmat(ip + 1, k - np)] = -temp;
            w[zmat(iq + 1, k - np)] = -temp;
            w[zmat(k, k - np)] = temp;
        }
    }
    let mut nrem = npt;
    let mut kold: usize = 1;
    let mut knew: usize = kopt;
    let mut beta = zero;
    let mut denom = zero;
    let mut dsqmin;
    let mut lbl = Rl::L80;
    loop {
        match lbl {
            Rl::L80 => {
                for j in 1..=n {
                    let temp = w[bmat(kold, j)];
                    w[bmat(kold, j)] = w[bmat(knew, j)];
                    w[bmat(knew, j)] = temp;
                }
                for j in 1..=nptm {
                    let temp = w[zmat(kold, j)];
                    w[zmat(kold, j)] = w[zmat(knew, j)];
                    w[zmat(knew, j)] = temp;
                }
                w[pid(kold)] = w[pid(knew)];
                w[pid(knew)] = zero;
                w[wv(ndim + knew)] = zero;
                nrem -= 1;
                if knew != kopt {
                    let temp = w[vlag(kold)];
                    w[vlag(kold)] = w[vlag(knew)];
                    w[vlag(knew)] = temp;
                    update(n, npt, w, o, ndim, wr, beta, denom, knew)?;
                    if nrem == 0 {
                        return Ok((nf, kopt));
                    }
                    for k in 1..=npt {
                        w[wv(ndim + k)] = w[wv(ndim + k)].abs();
                    }
                }
                lbl = Rl::L120;
            }
            Rl::L120 => {
                dsqmin = zero;
                for k in 1..=npt {
                    if w[wv(ndim + k)] > zero
                        && (dsqmin == zero || w[wv(ndim + k)] < dsqmin)
                    {
                        knew = k;
                        dsqmin = w[wv(ndim + k)];
                    }
                }
                if dsqmin == zero {
                    lbl = Rl::L260;
                    continue;
                }
                for j in 1..=n {
                    w[wv(npt + j)] = w[xpt(knew, j)];
                }
                for k in 1..=npt {
                    let mut sum = zero;
                    if k == kopt {
                        // do nothing
                    } else if w[pid(k)] == zero {
                        for j in 1..=n {
                            sum += w[wv(npt + j)] * w[xpt(k, j)];
                        }
                    } else {
                        let ip = w[pid(k)] as usize;
                        if ip > 0 {
                            sum = w[wv(npt + ip)] * w[pa(1, ip)];
                        }
                        let iq = ((np as f64) * w[pid(k)] - ((ip * np) as f64))
                            as usize;
                        if iq > 0 {
                            let iw = if ip == 0 { 2 } else { 1 };
                            sum += w[wv(npt + iq)] * w[pa(iw, iq)];
                        }
                    }
                    w[wv(k)] = half * sum * sum;
                }
                for k in 1..=npt {
                    let mut sum = zero;
                    for j in 1..=n {
                        sum += w[bmat(k, j)] * w[wv(npt + j)];
                    }
                    w[vlag(k)] = sum;
                }
                beta = zero;
                for j in 1..=nptm {
                    let mut sum = zero;
                    for k in 1..=npt {
                        sum += w[zmat(k, j)] * w[wv(k)];
                    }
                    beta -= sum * sum;
                    for k in 1..=npt {
                        w[vlag(k)] += sum * w[zmat(k, j)];
                    }
                }
                let mut bsum = zero;
                let mut distsq = zero;
                for j in 1..=n {
                    let mut sum = zero;
                    for k in 1..=npt {
                        sum += w[bmat(k, j)] * w[wv(k)];
                    }
                    let jp = j + npt;
                    bsum += sum * w[wv(jp)];
                    for ip in (npt + 1)..=ndim {
                        sum += w[bmat(ip, j)] * w[wv(ip)];
                    }
                    bsum += sum * w[wv(jp)];
                    w[vlag(jp)] = sum;
                    distsq += spyres_math::pow2(w[xpt(knew, j)]);
                }
                beta = half * distsq * distsq + beta - bsum;
                w[vlag(kopt)] += one;
                denom = zero;
                let mut vlmxsq = zero;
                for k in 1..=npt {
                    if w[pid(k)] != zero {
                        let mut hdiag = zero;
                        for j in 1..=nptm {
                            hdiag += spyres_math::pow2(w[zmat(k, j)]);
                        }
                        let den = beta * hdiag + spyres_math::pow2(w[vlag(k)]);
                        if den > denom {
                            kold = k;
                            denom = den;
                        }
                    }
                    vlmxsq = dmax1(vlmxsq, spyres_math::pow2(w[vlag(k)]));
                }
                if denom <= 1.0e-2_f64 * vlmxsq {
                    w[wv(ndim + knew)] = -w[wv(ndim + knew)] - winc;
                    lbl = Rl::L120;
                    continue;
                }
                lbl = Rl::L80;
            }
            Rl::L260 => {
                for kpt in 1..=npt {
                    if w[pid(kpt)] == zero {
                        continue;
                    }
                    if nf >= maxfun as isize {
                        nf = -1;
                        return Ok((nf, kopt));
                    }
                    ih = 0;
                    for j in 1..=n {
                        w[wv(j)] = w[xpt(kpt, j)];
                        w[xpt(kpt, j)] = zero;
                        let temp = w[pq(kpt)] * w[wv(j)];
                        for i in 1..=j {
                            ih += 1;
                            w[hq(ih)] += temp * w[wv(i)];
                        }
                    }
                    w[pq(kpt)] = zero;
                    let ip = w[pid(kpt)] as usize;
                    let iq = ((np as f64) * w[pid(kpt)] - ((ip * np) as f64))
                        as usize;
                    let mut xp = zero;
                    let mut xq = zero;
                    if ip > 0 {
                        xp = w[pa(1, ip)];
                        w[xpt(kpt, ip)] = xp;
                    }
                    if iq > 0 {
                        xq = w[pa(1, iq)];
                        if ip == 0 {
                            xq = w[pa(2, iq)];
                        }
                        w[xpt(kpt, iq)] = xq;
                    }
                    let mut vquad = fbase;
                    let mut ihp = 0;
                    if ip > 0 {
                        ihp = (ip + ip * ip) / 2;
                        vquad += xp * (w[gopt(ip)] + half * xp * w[hq(ihp)]);
                    }
                    if iq > 0 {
                        let ihq = (iq + iq * iq) / 2;
                        vquad += xq * (w[gopt(iq)] + half * xq * w[hq(ihq)]);
                        if ip > 0 {
                            let iw = ihp.max(ihq) - ip.abs_diff(iq);
                            vquad += xp * xq * w[hq(iw)];
                        }
                    }
                    for k in 1..=npt {
                        let mut temp = zero;
                        if ip > 0 {
                            temp += xp * w[xpt(k, ip)];
                        }
                        if iq > 0 {
                            temp += xq * w[xpt(k, iq)];
                        }
                        vquad += half * w[pq(k)] * temp * temp;
                    }
                    for i in 1..=n {
                        w[wv(i)] = dmin1(
                            dmax1(xl[i - 1], w[xbase(i)] + w[xpt(kpt, i)]),
                            xu[i - 1],
                        );
                        if w[xpt(kpt, i)] == w[sl(i)] {
                            w[wv(i)] = xl[i - 1];
                        }
                        if w[xpt(kpt, i)] == w[su(i)] {
                            w[wv(i)] = xu[i - 1];
                        }
                    }
                    nf += 1;
                    let xcall: Vec<f64> = (1..=n).map(|i| w[wv(i)]).collect();
                    let f = calfun(&xcall)?;
                    w[fval(kpt)] = f;
                    if f < w[fval(kopt)] {
                        kopt = kpt;
                    }
                    let diff = f - vquad;
                    for i in 1..=n {
                        w[gopt(i)] += diff * w[bmat(kpt, i)];
                    }
                    for k in 1..=npt {
                        let mut sum = zero;
                        for j in 1..=nptm {
                            sum += w[zmat(k, j)] * w[zmat(kpt, j)];
                        }
                        let temp = diff * sum;
                        if w[pid(k)] == zero {
                            w[pq(k)] += temp;
                        } else {
                            let ip = w[pid(k)] as usize;
                            let iq = ((np as f64) * w[pid(k)]
                                - ((ip * np) as f64))
                                as usize;
                            let ihq = (iq * iq + iq) / 2;
                            if ip == 0 {
                                w[hq(ihq)] +=
                                    temp * spyres_math::pow2(w[pa(2, iq)]);
                            } else {
                                let ihp = (ip * ip + ip) / 2;
                                w[hq(ihp)] +=
                                    temp * spyres_math::pow2(w[pa(1, ip)]);
                                if iq > 0 {
                                    w[hq(ihq)] +=
                                        temp * spyres_math::pow2(w[pa(1, iq)]);
                                    let iw = ihp.max(ihq) - iq.abs_diff(ip);
                                    w[hq(iw)] +=
                                        temp * w[pa(1, ip)] * w[pa(1, iq)];
                                }
                            }
                        }
                    }
                    w[pid(kpt)] = zero;
                }
                return Ok((nf, kopt));
            }
        }
    }
}

/// Labels of `TRSBOX` that are `GOTO` targets.
#[derive(Clone, Copy)]
enum Tl {
    L20,
    L30,
    L50,
    L90,
    L100,
    L120,
    L150,
    L190,
    L210,
}

/// `TRSBOX` (`mod_bobyqa.f:1772-2163`). `gnew`, `xbdi`, `s`, `hs` and
/// `hred` are 0-based offsets in `w` of the N-vectors of the same names.
/// Returns `(DSQ, CRVMIN)`; `XNEW` and `D` are written in place.
///
/// # Errors
///
/// Returns an error if workspace bounds are insufficient.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn trsbox(
    n: usize,
    npt: usize,
    w: &mut [f64],
    o: Layout,
    delta: f64,
    gnew: usize,
    xbdi: usize,
    s: usize,
    hs: usize,
    hred: usize,
) -> Result<(f64, f64), NumError> {
    need_w(w, hred + n)?;
    let xpt = move |k: usize, j: usize| o.xpt + (k - 1) + (j - 1) * npt;
    let xopt = move |j: usize| o.xopt + j - 1;
    let gopt = move |i: usize| o.gopt + i - 1;
    let hq = move |i: usize| o.hq + i - 1;
    let pq = move |k: usize| o.pq + k - 1;
    let sl = move |i: usize| o.sl + i - 1;
    let su = move |i: usize| o.su + i - 1;
    let xnew = move |i: usize| o.xnew + i - 1;
    let d = move |i: usize| o.d + i - 1;
    let gn = move |i: usize| gnew + i - 1;
    let xb = move |i: usize| xbdi + i - 1;
    let sv = move |i: usize| s + i - 1;
    let hsv = move |i: usize| hs + i - 1;
    let hr = move |i: usize| hred + i - 1;

    let half = 0.5_f64;
    let one = 1.0_f64;
    let onemin = -1.0_f64;
    let zero = 0.0_f64;

    let mut iterc: usize = 0;
    let mut nact: usize = 0;
    for i in 1..=n {
        w[xb(i)] = zero;
        if w[xopt(i)] <= w[sl(i)] {
            if w[gopt(i)] >= zero {
                w[xb(i)] = onemin;
            }
        } else if w[xopt(i)] >= w[su(i)] && w[gopt(i)] <= zero {
            w[xb(i)] = one;
        }
        if w[xb(i)] != zero {
            nact += 1;
        }
        w[d(i)] = zero;
        w[gn(i)] = w[gopt(i)];
    }
    let mut delsq = delta * delta;
    let mut qred = zero;
    let mut crvmin = onemin;

    let mut beta = zero;
    let mut stepsq = zero;
    let mut gredsq = zero;
    let mut itermax: usize = 0;
    let mut blen;
    let mut stplen;
    let mut iact: usize;
    let mut ggsav = zero;
    let mut shs;
    let mut sdec;
    let mut itcsav: usize = 0;
    let mut dredsq = zero;
    let mut dredg = zero;
    let mut sredg = zero;
    let mut angbd = zero;
    let mut xsav = zero;
    let mut iactb: usize = 0;
    let mut dhs;
    let mut dhd;
    let mut isav: usize;
    let mut iu: usize;
    let mut temp;
    let mut rdprev = zero;
    let mut rdnext = zero;
    let mut redmax;
    let mut angt = zero;
    let mut sth;
    let mut cth;

    let mut lbl = Tl::L20;
    loop {
        match lbl {
            Tl::L20 => {
                beta = zero;
                lbl = Tl::L30;
            }
            Tl::L30 => {
                stepsq = zero;
                for i in 1..=n {
                    if w[xb(i)] != zero {
                        w[sv(i)] = zero;
                    } else if beta == zero {
                        w[sv(i)] = -w[gn(i)];
                    } else {
                        w[sv(i)] = beta * w[sv(i)] - w[gn(i)];
                    }
                    stepsq += spyres_math::pow2(w[sv(i)]);
                }
                if stepsq == zero {
                    lbl = Tl::L190;
                    continue;
                }
                if beta == zero {
                    gredsq = stepsq;
                    itermax = iterc + n - nact;
                }
                if gredsq * delsq <= 1.0e-4_f64 * qred * qred {
                    lbl = Tl::L190;
                    continue;
                }
                lbl = Tl::L210;
            }
            Tl::L50 => {
                let mut resid = delsq;
                let mut ds = zero;
                shs = zero;
                for i in 1..=n {
                    if w[xb(i)] == zero {
                        resid -= spyres_math::pow2(w[d(i)]);
                        ds += w[sv(i)] * w[d(i)];
                        shs += w[sv(i)] * w[hsv(i)];
                    }
                }
                if resid <= zero {
                    lbl = Tl::L90;
                    continue;
                }
                temp = (stepsq * resid + ds * ds).sqrt();
                if ds < zero {
                    blen = (temp - ds) / stepsq;
                } else {
                    blen = resid / (temp + ds);
                }
                stplen = blen;
                if shs > zero {
                    stplen = dmin1(blen, gredsq / shs);
                }
                iact = 0;
                for i in 1..=n {
                    if w[sv(i)] != zero {
                        let xsum = w[xopt(i)] + w[d(i)];
                        if w[sv(i)] > zero {
                            temp = (w[su(i)] - xsum) / w[sv(i)];
                        } else {
                            temp = (w[sl(i)] - xsum) / w[sv(i)];
                        }
                        if temp < stplen {
                            stplen = temp;
                            iact = i;
                        }
                    }
                }
                sdec = zero;
                if stplen > zero {
                    iterc += 1;
                    temp = shs / stepsq;
                    if iact == 0 && temp > zero {
                        crvmin = dmin1(crvmin, temp);
                        if crvmin == onemin {
                            crvmin = temp;
                        }
                    }
                    let gg = gredsq;
                    ggsav = gg;
                    gredsq = zero;
                    for i in 1..=n {
                        w[gn(i)] += stplen * w[hsv(i)];
                        if w[xb(i)] == zero {
                            gredsq += spyres_math::pow2(w[gn(i)]);
                        }
                        w[d(i)] += stplen * w[sv(i)];
                    }
                    sdec = dmax1(stplen * (gg - half * stplen * shs), zero);
                    qred += sdec;
                }
                if iact > 0 {
                    nact += 1;
                    w[xb(iact)] = one;
                    if w[sv(iact)] < zero {
                        w[xb(iact)] = onemin;
                    }
                    delsq -= spyres_math::pow2(w[d(iact)]);
                    if delsq <= zero {
                        lbl = Tl::L90;
                    } else {
                        lbl = Tl::L20;
                    }
                    continue;
                }
                if stplen < blen {
                    if iterc == itermax {
                        lbl = Tl::L190;
                        continue;
                    }
                    if sdec <= 0.01_f64 * qred {
                        lbl = Tl::L190;
                        continue;
                    }
                    // GGSAV is set before this point whenever sdec > 0
                    // (mod_bobyqa.f:1923, :1958).
                    beta = gredsq / ggsav;
                    lbl = Tl::L30;
                    continue;
                }
                lbl = Tl::L90;
            }
            Tl::L90 => {
                crvmin = zero;
                lbl = Tl::L100;
            }
            Tl::L100 => {
                if nact + 1 >= n {
                    lbl = Tl::L190;
                    continue;
                }
                dredsq = zero;
                dredg = zero;
                gredsq = zero;
                for i in 1..=n {
                    if w[xb(i)] == zero {
                        dredsq += spyres_math::pow2(w[d(i)]);
                        dredg += w[d(i)] * w[gn(i)];
                        gredsq += spyres_math::pow2(w[gn(i)]);
                        w[sv(i)] = w[d(i)];
                    } else {
                        w[sv(i)] = zero;
                    }
                }
                itcsav = iterc;
                lbl = Tl::L210;
            }
            Tl::L120 => {
                iterc += 1;
                temp = gredsq * dredsq - dredg * dredg;
                if temp <= 1.0e-4_f64 * qred * qred {
                    lbl = Tl::L190;
                    continue;
                }
                temp = temp.sqrt();
                for i in 1..=n {
                    if w[xb(i)] == zero {
                        w[sv(i)] = (dredg * w[d(i)] - dredsq * w[gn(i)]) / temp;
                    } else {
                        w[sv(i)] = zero;
                    }
                }
                sredg = -temp;
                angbd = one;
                iactb = 0;
                let mut to100 = false;
                for i in 1..=n {
                    if w[xb(i)] == zero {
                        let tempa = w[xopt(i)] + w[d(i)] - w[sl(i)];
                        let tempb = w[su(i)] - w[xopt(i)] - w[d(i)];
                        if tempa <= zero {
                            nact += 1;
                            w[xb(i)] = onemin;
                            to100 = true;
                            break;
                        } else if tempb <= zero {
                            nact += 1;
                            w[xb(i)] = one;
                            to100 = true;
                            break;
                        }
                        let ssq = spyres_math::pow2(w[d(i)])
                            + spyres_math::pow2(w[sv(i)]);
                        temp = ssq - spyres_math::pow2(w[xopt(i)] - w[sl(i)]);
                        if temp > zero {
                            temp = temp.sqrt() - w[sv(i)];
                            if angbd * temp > tempa {
                                angbd = tempa / temp;
                                iactb = i;
                                xsav = onemin;
                            }
                        }
                        temp = ssq - spyres_math::pow2(w[su(i)] - w[xopt(i)]);
                        if temp > zero {
                            temp = temp.sqrt() + w[sv(i)];
                            if angbd * temp > tempb {
                                angbd = tempb / temp;
                                iactb = i;
                                xsav = one;
                            }
                        }
                    }
                }
                lbl = if to100 { Tl::L100 } else { Tl::L210 };
            }
            Tl::L150 => {
                shs = zero;
                dhs = zero;
                dhd = zero;
                for i in 1..=n {
                    if w[xb(i)] == zero {
                        shs += w[sv(i)] * w[hsv(i)];
                        dhs += w[d(i)] * w[hsv(i)];
                        dhd += w[d(i)] * w[hr(i)];
                    }
                }
                redmax = zero;
                isav = 0;
                let mut redsav = zero;
                iu = (17.0_f64 * angbd + 3.1_f64) as usize;
                for i in 1..=iu {
                    angt = angbd * (i as f64) / (iu as f64);
                    sth = (angt + angt) / (one + angt * angt);
                    temp = shs + angt * (angt * dhd - dhs - dhs);
                    let rednew =
                        sth * (angt * dredg - sredg - half * sth * temp);
                    if rednew > redmax {
                        redmax = rednew;
                        isav = i;
                        rdprev = redsav;
                    } else if i == isav + 1 {
                        rdnext = rednew;
                    }
                    redsav = rednew;
                }
                if isav == 0 {
                    lbl = Tl::L190;
                    continue;
                }
                if isav < iu {
                    temp =
                        (rdnext - rdprev) / (redmax + redmax - rdprev - rdnext);
                    angt = angbd * ((isav as f64) + half * temp) / (iu as f64);
                }
                cth = (one - angt * angt) / (one + angt * angt);
                sth = (angt + angt) / (one + angt * angt);
                temp = shs + angt * (angt * dhd - dhs - dhs);
                sdec = sth * (angt * dredg - sredg - half * sth * temp);
                if sdec <= zero {
                    lbl = Tl::L190;
                    continue;
                }
                dredg = zero;
                gredsq = zero;
                for i in 1..=n {
                    w[gn(i)] =
                        w[gn(i)] + (cth - one) * w[hr(i)] + sth * w[hsv(i)];
                    if w[xb(i)] == zero {
                        w[d(i)] = cth * w[d(i)] + sth * w[sv(i)];
                        dredg += w[d(i)] * w[gn(i)];
                        gredsq += spyres_math::pow2(w[gn(i)]);
                    }
                    w[hr(i)] = cth * w[hr(i)] + sth * w[hsv(i)];
                }
                qred += sdec;
                if iactb > 0 && isav == iu {
                    nact += 1;
                    w[xb(iactb)] = xsav;
                    lbl = Tl::L100;
                    continue;
                }
                if sdec > 0.01_f64 * qred {
                    lbl = Tl::L120;
                    continue;
                }
                lbl = Tl::L190;
            }
            Tl::L190 => {
                let mut dsq = zero;
                for i in 1..=n {
                    w[xnew(i)] =
                        dmax1(dmin1(w[xopt(i)] + w[d(i)], w[su(i)]), w[sl(i)]);
                    if w[xb(i)] == onemin {
                        w[xnew(i)] = w[sl(i)];
                    }
                    if w[xb(i)] == one {
                        w[xnew(i)] = w[su(i)];
                    }
                    w[d(i)] = w[xnew(i)] - w[xopt(i)];
                    dsq += spyres_math::pow2(w[d(i)]);
                }
                return Ok((dsq, crvmin));
            }
            Tl::L210 => {
                let mut ih = 0;
                for j in 1..=n {
                    w[hsv(j)] = zero;
                    for i in 1..=j {
                        ih += 1;
                        if i < j {
                            w[hsv(j)] += w[hq(ih)] * w[sv(i)];
                        }
                        w[hsv(i)] += w[hq(ih)] * w[sv(j)];
                    }
                }
                for k in 1..=npt {
                    if w[pq(k)] != zero {
                        let mut t = zero;
                        for j in 1..=n {
                            t += w[xpt(k, j)] * w[sv(j)];
                        }
                        t *= w[pq(k)];
                        for i in 1..=n {
                            w[hsv(i)] += t * w[xpt(k, i)];
                        }
                    }
                }
                if crvmin != zero {
                    lbl = Tl::L50;
                } else if iterc > itcsav {
                    lbl = Tl::L150;
                } else {
                    for i in 1..=n {
                        w[hr(i)] = w[hsv(i)];
                    }
                    lbl = Tl::L120;
                }
            }
        }
    }
}

/// `UPDATE` (`mod_bobyqa.f:2166-2241`). `wr` is the 0-based offset in `w`
/// of its working array `W(NDIM)`; `VLAG` is `o.vlag`.
///
/// # Errors
///
/// Returns an error if workspace bounds are insufficient.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn update(
    n: usize,
    npt: usize,
    w: &mut [f64],
    o: Layout,
    ndim: usize,
    wr: usize,
    beta: f64,
    denom: f64,
    knew: usize,
) -> Result<(), NumError> {
    need_w(w, wr + ndim)?;
    let bmat = move |i: usize, j: usize| o.bmat + (i - 1) + (j - 1) * ndim;
    let zmat = move |k: usize, j: usize| o.zmat + (k - 1) + (j - 1) * npt;
    let vlag = move |i: usize| o.vlag + i - 1;
    let wv = move |i: usize| wr + i - 1;
    let one = 1.0_f64;
    let zero = 0.0_f64;
    let nptm = npt - n - 1;
    let mut ztest = zero;
    for k in 1..=npt {
        for j in 1..=nptm {
            ztest = dmax1(ztest, w[zmat(k, j)].abs());
        }
    }
    ztest *= 1.0e-20_f64;
    for j in 2..=nptm {
        if w[zmat(knew, j)].abs() > ztest {
            let mut temp = (spyres_math::pow2(w[zmat(knew, 1)])
                + spyres_math::pow2(w[zmat(knew, j)]))
            .sqrt();
            let tempa = w[zmat(knew, 1)] / temp;
            let tempb = w[zmat(knew, j)] / temp;
            for i in 1..=npt {
                temp = tempa * w[zmat(i, 1)] + tempb * w[zmat(i, j)];
                w[zmat(i, j)] = tempa * w[zmat(i, j)] - tempb * w[zmat(i, 1)];
                w[zmat(i, 1)] = temp;
            }
        }
        w[zmat(knew, j)] = zero;
    }
    for i in 1..=npt {
        w[wv(i)] = w[zmat(knew, 1)] * w[zmat(i, 1)];
    }
    let alpha = w[wv(knew)];
    let tau = w[vlag(knew)];
    w[vlag(knew)] -= one;
    let temp = denom.sqrt();
    let tempb = w[zmat(knew, 1)] / temp;
    let tempa = tau / temp;
    for i in 1..=npt {
        w[zmat(i, 1)] = tempa * w[zmat(i, 1)] - tempb * w[vlag(i)];
    }
    for j in 1..=n {
        let jp = npt + j;
        w[wv(jp)] = w[bmat(knew, j)];
        let tempa = (alpha * w[vlag(jp)] - tau * w[wv(jp)]) / denom;
        let tempb = (-beta * w[wv(jp)] - tau * w[vlag(jp)]) / denom;
        for i in 1..=jp {
            w[bmat(i, j)] =
                w[bmat(i, j)] + tempa * w[vlag(i)] + tempb * w[wv(i)];
            if i > npt {
                w[bmat(jp, i - npt)] = w[bmat(i, j)];
            }
        }
    }
    Ok(())
}
