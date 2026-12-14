// SPDX-License-Identifier: GPL-3.0-or-later
//! Variational frequency integration (`varfrq.n.d.f`).

use spyres_math::libm_pow;

use crate::error::AdiplsError;
use crate::gensr::{derive, derivk, vintk, DerivkCache, VintkCache};
use crate::model::AmdlAa;
use crate::print::{self, fr};
use crate::rhs::{sp_radial_eps, Cprcns, RhsDat};
use crate::tap::{AdiplsTapEvent, AdiplsTapObserver, NoopTapObserver};

/// Variational integration controls matching `common/varcon/`
/// (`adipls/adipack.c/adipls/adipls.c.d.f:62`,
/// `adipls/adipack.c/adipls/varfrq.n.d.f:50`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Varcon {
    /// Variational formulation (`1` p-mode, `2` g-mode, `3` nonradial for
    /// radial modes; `ivarf`).
    pub ivarf: i32,
    /// Diagnostic print frequency (`npvarf`).
    pub npvarf: i32,
    /// Active differentiation/integration order parameter (`kvarfc`).
    pub kvarfc: i32,
}

impl Default for Varcon {
    fn default() -> Self {
        Self {
            ivarf: 1,
            npvarf: 0,
            kvarfc: 2,
        }
    }
}

/// Persistent mesh/coefficient cache for [`varfrq`] (`save` variables and
/// `cderst`/`cintst` caches in `adipls/adipack.c/adipls/varfrq.n.d.f:56-84`).
#[derive(Debug, Clone)]
pub struct VarfrqCache {
    xpfrst: f64,
    xphalf: f64,
    xplast: f64,
    nnp: usize,
    kvarfp: i32,
    kvarfi: i32,
    derivk_cache: DerivkCache,
    vintk_cache: VintkCache,
    wrk: [Vec<f64>; 8],
    vintk_a: Vec<f64>,
    vintk_y: Vec<f64>,
}

impl Default for VarfrqCache {
    fn default() -> Self {
        Self {
            xpfrst: -1.0_f64,
            xphalf: -1.0_f64,
            xplast: -1.0_f64,
            nnp: 0,
            kvarfp: 0,
            kvarfi: 0,
            derivk_cache: DerivkCache::default(),
            vintk_cache: VintkCache::default(),
            wrk: std::array::from_fn(|_| Vec::new()),
            vintk_a: Vec::new(),
            vintk_y: Vec::new(),
        }
    }
}

/// Compute variational squared dimensionless frequency `sigv`, matching
/// `varfrq` (`adipls/adipack.c/adipls/varfrq.n.d.f:1-427`).
///
/// Routes non-integer powers through [`spyres_math::libm_pow`] per
/// `#171` and preserves all single-precision literal thresholds in
/// `adipls_sp_literals_reached.tsv`.
///
/// # Errors
/// Returns [`AdiplsError::Solver`] when `nn < 2` (`varfrq.n.d.f:76,81`,
/// #1483), [`AdiplsError::Solver`] (upstream `stop`) if `ivarf` is not in `1..=3`
/// in the nonradial branch, or propagates [`AdiplsError`] from `aa`. Slice
/// lengths are the caller's contract and are not checked.
#[allow(clippy::too_many_arguments)]
pub fn varfrq(
    x: &[f64],
    y: &[f64],
    data: &[f64; 8],
    aa: &AmdlAa,
    sig: f64,
    iy: usize,
    nn: usize,
    istsbc: i32,
    rhs: &RhsDat,
    cprcns: &Cprcns,
    varcon: &mut Varcon,
    cache: &mut VarfrqCache,
) -> Result<f64, AdiplsError> {
    let mut obs = NoopTapObserver;
    varfrq_with_observer(
        x, y, data, aa, sig, iy, nn, istsbc, rhs, cprcns, varcon, cache,
        &mut obs,
    )
}

/// Compute variational squared dimensionless frequency `sigv` and emit
/// [`AdiplsTapEvent::Varfrq`], matching `varfrq`
/// (`adipls/adipack.c/adipls/varfrq.n.d.f:1-427`).
///
/// # Errors
/// Returns [`AdiplsError::Solver`] when `nn < 2` (`varfrq.n.d.f:76,81`,
/// #1483), [`AdiplsError::Solver`] (upstream `stop`) if `ivarf` is not in `1..=3`
/// in the nonradial branch, or propagates [`AdiplsError`] from `aa`. Slice
/// lengths are the caller's contract and are not checked.
///
/// # Panics
///
/// When `y` is shorter than `(nn - 1) * iy + 2` (caller contract).
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::float_cmp
)]
pub fn varfrq_with_observer(
    x: &[f64],
    y: &[f64],
    data: &[f64; 8],
    aa: &AmdlAa,
    sig: f64,
    iy: usize,
    nn: usize,
    istsbc: i32,
    rhs: &RhsDat,
    cprcns: &Cprcns,
    varcon: &mut Varcon,
    cache: &mut VarfrqCache,
    observer: &mut (impl AdiplsTapObserver + ?Sized),
) -> Result<f64, AdiplsError> {
    // `varfrq.n.d.f:76,81` read `x(nn/2)` (x(0) for nn = 1) on every call, and
    // `:169` reads `wrk(2, nn-1)` when `an > 0` (`:168`) (#1483). The slice lengths are the caller's
    // dimension contract (`y(iy, nn)`, `aa(ia, nn)`).
    if nn < 2 {
        return Err(AdiplsError::Solver {
            routine: "varfrq",
            message: "nn < 2 reads x(nn/2) outside the mesh (varfrq.n.d.f:76,81, #1483)"
                .to_string(),
        });
    }
    if y.len() < (nn - 1) * iy + 2 {
        return Err(AdiplsError::Solver {
            routine: "varfrq",
            message: format!(
                "y({}) does not cover y(1:2, nn) for nn = {nn}, iy = {iy}; \
                 upstream reads past the array (varfrq.n.d.f:101-153, #169)",
                y.len()
            ),
        });
    }

    let el = rhs.el;
    let ell = rhs.ell;
    let els = rhs.els;

    // Upstream reads `y(3, n)` when `el > 1e-6` or `ivarf = 2`
    // (`varfrq.n.d.f:124,238`). With `iy = 2` that element is `y(1, n+1)` by
    // storage sequence, which the flat indexing below reproduces; the caller
    // passes `iy >= 3` and `y.len() >= (nn-1)*iy + 3` (the solver's `iy` is 4).
    if (el >= sp_radial_eps() || varcon.ivarf == 2)
        && y.len() < (nn - 1) * iy + 3
    {
        return Err(AdiplsError::Solver {
            routine: "varfrq",
            message: format!(
                "y({}) does not hold y(3, nn) for iy = {iy}, nn = {nn}; \
                 upstream reads past the array (varfrq.n.d.f:124,238, #169)",
                y.len()
            ),
        });
    }

    if varcon.kvarfc == 1 || varcon.kvarfc > 3 {
        varcon.kvarfc = 2;
    }

    let x_half = x[nn / 2 - 1];
    if cache.xpfrst != x[0]
        || cache.xphalf != x_half
        || cache.xplast != x[nn - 1]
        || cache.nnp != nn
        || cache.kvarfp != varcon.kvarfc
    {
        cache.kvarfi = varcon.kvarfc;
        cache.kvarfp = varcon.kvarfc;
        cache.xpfrst = x[0];
        cache.xphalf = x_half;
        cache.xplast = x[nn - 1];
        cache.nnp = nn;
    }

    let VarfrqCache {
        kvarfi,
        derivk_cache,
        vintk_cache,
        wrk,
        vintk_a,
        vintk_y,
        ..
    } = cache;
    for row in wrk.iter_mut() {
        row.clear();
        row.resize(nn, 0.0_f64);
    }

    let kvarfi_isize = isize::try_from(*kvarfi).unwrap_or(0);
    if derivk(x, y, &mut wrk[0], 1, nn, iy, 1, kvarfi_isize, derivk_cache)? == 0
    {
        return Err(AdiplsError::Solver {
                routine: "varfrq",
                message: "vintk/derivk failed (ii = 0) and left wrk rows of \
                          common/worksp holding earlier values, which this \
                          port does not keep (varfrq.n.d.f, vintk.new.d.f:156-170, \
                          derivk.new.d.f:120-180, #169)"
                    .to_string(),
            });
    }

    if el > sp_radial_eps() && varcon.ivarf == 3 {
        varcon.ivarf = 1;
    }

    let a1 = aa.row(1)?;
    let a2 = aa.row(2)?;
    let a3 = aa.row(3)?;
    let a4 = aa.row(4)?;
    let a5 = aa.row(5)?;
    let a10 = aa.row(10)?;

    let mut sigv;

    if el <= sp_radial_eps() && varcon.ivarf != 3 {
        // Radial variational integral (`varfrq.n.d.f:281-366`).
        let usegam = a3[0] > f64::from(0.1_f32);
        if usegam {
            derive(x, a3, &mut wrk[2], nn, 1, 1, 1, 1);
        }
        let sp_1e10 = f64::from(1.0e-10_f32);
        let mut vg = 0.0_f64;
        for n in 1..nn {
            let xx = x[n];
            let qtx = (a1[n] * xx) * xx;
            let mut z1 = y[n * iy];
            let mut qxu = (a10[n] * qtx) * a5[n];
            wrk[1][n] = (z1 * z1) * qxu;
            qxu *= qtx;
            vg = a2[n];
            if vg == 0.0_f64 {
                vg = cprcns.epsofl;
            }
            if usegam {
                z1 /= xx;
                let d1 = wrk[0][n] - z1;
                let gm1 = a3[n];
                let mut dgm1 = wrk[2][n];
                if dgm1.abs() < sp_1e10 {
                    dgm1 = 0.0_f64;
                }
                wrk[2][n] = ((d1 * d1) / vg
                    + ((3.0_f64 * gm1 - 4.0_f64) * z1) * z1)
                    * qxu;
                wrk[3][n] =
                    (((((-3.0_f64 * qxu) * xx) * dgm1) * z1) * z1) / (vg * gm1);
            } else {
                z1 = (2.0_f64 * z1) / xx;
                let d1 = wrk[0][n] + z1;
                wrk[2][n] = ((d1 * d1) * qxu) / vg;
                wrk[3][n] = (z1 * z1) * qxu;
            }
        }
        for slot in wrk.iter_mut().take(7).skip(1) {
            slot[0] = 0.0_f64;
        }

        let (in_rows, out_rows) = wrk.split_at_mut(4);
        let (out45, rest) = out_rows.split_at_mut(2);
        let (out4, out5) = out45.split_at_mut(1);
        vintk_rows_3(
            x,
            [&in_rows[1], &in_rows[2], &in_rows[3]],
            &mut [&mut out4[0], &mut out5[0], &mut rest[0]],
            nn,
            kvarfi_isize,
            vintk_cache,
            vintk_a,
            vintk_y,
        )?;
        *kvarfi = 0;

        let nn0 = nn - 1;
        let pr = print::istdpr();
        if usegam {
            let z1 = y[nn0 * iy];
            let ajs = (z1
                * ((3.0_f64 / vg - 1.0_f64) * z1 + sig * y[nn0 * iy + 1]))
                * a5[nn0];
            let dj = (ajs + wrk[5][nn0]) + wrk[6][nn0];
            sigv = dj / wrk[4][nn0];
            if pr > 0 {
                print::wfmt(
                    pr,
                    "(//' radial variational integral.'//'  sigv =',1pe15.7,/' (der.of gamma1 part)/total =',e13.5/' (surface term)/total =',e13.5)",
                    &[fr(sigv), fr(wrk[6][nn0] / dj), fr(ajs / dj)],
                )?;
            }
        } else {
            let mut dj = wrk[5][nn0] - wrk[6][nn0];
            let mut ajs = 0.0_f64;
            if istsbc != 0 {
                let z1 = y[nn0 * iy];
                ajs = (z1 * (sig * y[nn0 * iy + 1] - z1)) * a5[nn0];
                dj += ajs;
                ajs /= dj;
            }
            sigv = dj / wrk[4][nn0];
            if pr > 0 {
                print::wfmt(
                    pr,
                    "(//' radial variational integral.'//'  sigv =',1pe15.7,'.   (neg. part)/total =',e13.5)",
                    &[fr(sigv), fr(wrk[6][nn0] / dj)],
                )?;
            }
            // `ajs` is set whenever `istsbc == 1` (`varfrq.n.d.f:352-357`).
            if istsbc == 1 && pr > 0 {
                print::wfmt(
                    pr,
                    "(/' isothermal atmosphere. (surface term)/total =',1pe13.5)",
                    &[fr(ajs)],
                )?;
            }
        }
        if varcon.npvarf > 0 && pr > 0 {
            print::wfmt(
                pr,
                "(///' radial case in varfrq.'/' n, x,',' integrands(1-3)',' and integrals(1-3) from second integration:'/)",
                &[],
            )?;
            let cols = [1, 2, 3, 4, 5, 6];
            print_varfrq_table(x, &wrk[..], nn, varcon.npvarf, &cols, pr)?;
        }
    } else {
        // Nonradial variational integral (`varfrq.n.d.f:101-255`).
        let xlim = libm_pow(cprcns.epsufl, 1.0_f64 / (1.0_f64 + el));

        for n in 1..nn {
            let xx = x[n];
            let y1n = y[n * iy];
            if (el > 1.0_f64 && xx < xlim) || y1n.abs() <= cprcns.eprufl {
                for row in wrk.iter_mut().take(7).skip(2) {
                    row[n] = 0.0_f64;
                }
            } else {
                let y2n = y[n * iy + 1];
                let (d1, z2) = match varcon.ivarf {
                    1 => (wrk[0][n] + (2.0_f64 * y1n - y2n) / xx, y2n),
                    2 => {
                        let d1 = (a2[n]
                            * ((y1n - y2n / (els * a1[n])) - y[n * iy + 2]))
                            / xx;
                        let z2 = 2.0_f64 * y1n + xx * (wrk[0][n] - d1);
                        (d1, z2)
                    }
                    3 => (wrk[0][n] + (2.0_f64 * y1n) / xx, y2n),
                    other => {
                        print::ou_pr(
                            "(/' ***** Error in s/r varfrq. ivarf =',i5,' not allowed.')",
                            &[print::fi(other)],
                        )?;
                        return Err(AdiplsError::Solver {
                            routine: "varfrq",
                            message: format!(
                                "ivarf = {other} not allowed; upstream \
                                 stops (varfrq.n.d.f:130-134)"
                            ),
                        });
                    }
                };
                let d2 = d1 - ((a2[n] + a4[n]) * y1n) / xx;
                let qxu = ((a1[n] * a5[n]) * xx) * xx;
                wrk[2][n] = (d2 * libm_pow(xx, el)) * qxu;
                wrk[3][n] = d1;
                wrk[4][n] = d2;
                wrk[5][n] = qxu;
                wrk[6][n] = z2;
            }
        }

        for row in wrk.iter_mut().take(6).skip(1) {
            row[0] = 0.0_f64;
        }
        wrk[6][0] = (el + 1.0_f64) * y[0];

        let an = data[6];
        if an > 0.0_f64 && an <= 1.0_f64 {
            wrk[2][nn - 1] = wrk[2][nn - 2];
        }

        let (wrk2_in, wrk1_out) = {
            let (left, right) = wrk.split_at_mut(2);
            (&right[0], &mut left[1])
        };
        if vintk(x, wrk2_in, wrk1_out, 1, nn, 1, 1, kvarfi_isize, vintk_cache)
            == 0
        {
            return Err(AdiplsError::Solver {
                routine: "varfrq",
                message: "vintk/derivk failed (ii = 0) and left wrk rows of \
                          common/worksp holding earlier values, which this \
                          port does not keep (varfrq.n.d.f, vintk.new.d.f:156-170, \
                          derivk.new.d.f:120-180, #169)"
                    .to_string(),
            });
        }

        if an > 0.0_f64 {
            wrk[1][nn - 1] =
                wrk[1][nn - 2] + ((1.0_f64 - x[nn - 2]) * wrk[2][nn - 2]) / an;
        }

        *kvarfi = 0;

        let elli = if el > sp_radial_eps() {
            1.0_f64 / ell
        } else {
            0.0_f64
        };
        wrk[7][0] = 0.0_f64;
        let mut xl1 = 0.0_f64;
        let mut z1 = 0.0_f64;
        let mut z2 = 0.0_f64;

        for n in 0..nn {
            z1 = y[n * iy];
            z2 = wrk[6][n];
            let xx = x[n];

            if el > 1.0_f64 && (xx < xlim || z1.abs() < cprcns.eprufl) {
                wrk[5][n] = 0.0_f64;
                wrk[6][n] = 0.0_f64;
                wrk[7][n] = 0.0_f64;
            } else {
                let xd1 = wrk[3][n] * xx;
                let qxu = wrk[5][n];
                let mut vg = a2[n];
                if vg == 0.0_f64 {
                    vg = cprcns.epsofl;
                }
                wrk[5][n] = qxu * (z1 * z1 + (z2 * z2) * elli);
                if n > 0 {
                    xl1 = libm_pow(xx, -1.0_f64 - el);
                }
                wrk[6][n] = ((wrk[1][n] * wrk[4][n]) * xl1) * qxu;
                if n > 0 {
                    wrk[7][n] = ((((xd1 * xd1) / vg - (2.0_f64 * xd1) * z1)
                        + ((a2[n] + a4[n]) * z1) * z1)
                        * qxu)
                        * a1[n];
                }
            }
        }

        if an > 0.0_f64 && an <= 1.0_f64 {
            wrk[7][nn - 1] = wrk[7][nn - 2];
        }

        let (left, right) = wrk.split_at_mut(5);
        let (out2_3, out4) = left.split_at_mut(4);
        let (out2_slice, out3_slice) = out2_3.split_at_mut(3);
        vintk_rows_3(
            x,
            [&right[0], &right[1], &right[2]],
            &mut [&mut out2_slice[2], &mut out3_slice[0], &mut out4[0]],
            nn,
            0,
            vintk_cache,
            vintk_a,
            vintk_y,
        )?;

        if an > 0.0_f64 {
            wrk[4][nn - 1] =
                wrk[4][nn - 2] + ((1.0_f64 - x[nn - 2]) * wrk[7][nn - 2]) / an;
        }

        let nn0 = nn - 1;
        let el21 = 2.0_f64 * el + 1.0_f64;
        let akv = wrk[4][nn0] - (2.0_f64 * wrk[3][nn0]) / el21;
        let uz = a5[nn0] * z1;
        let pprs = if el < sp_radial_eps() {
            sig * z2
        } else {
            z2 / els + y[nn0 * iy + 2]
        };
        let aks = uz * (pprs - (uz - 2.0_f64 * wrk[1][nn0]) / el21);
        sigv = (akv + aks) / wrk[2][nn0];
        let pr = print::istdpr();
        if pr > 0 {
            if varcon.ivarf == 3 {
                print::wfmt(
                    pr,
                    "(//' variational integral. non-radial formulation',' for radial mode.')",
                    &[],
                )?;
            } else {
                print::wfmt(
                    pr,
                    "(//' variational integral, formulation',i3)",
                    &[print::fi(varcon.ivarf)],
                )?;
            }
            print::wfmt(
                pr,
                "(/' sigv =',1pe15.7,'.  as/av =',e13.5)",
                &[fr(sigv), fr(aks / akv)],
            )?;
        }
        if varcon.npvarf > 0 && pr > 0 {
            print::wfmt(
                pr,
                "(///' non-radial case in varfrq.'/' n, x,',' integral from first integration, integrands(1-3)',' and integrals(1-3) from second integration:'/)",
                &[],
            )?;
            let cols = [1, 5, 6, 7, 2, 3, 4];
            print_varfrq_table(x, &wrk[..], nn, varcon.npvarf, &cols, pr)?;
        }
    }

    sigv = sigv.abs();
    observer.on_tap(AdiplsTapEvent::Varfrq { sig, sigv });
    Ok(sigv)
}

/// The `npvarf` integrand table of `varfrq` (format 125,
/// `varfrq.n.d.f:259-267, 378-386`): rows `n = 1, nn, nd` of `n, x(n)` and
/// the 0-based `wrk` rows `cols`.
fn print_varfrq_table(
    x: &[f64],
    wrk: &[Vec<f64>],
    nn: usize,
    npvarf: i32,
    cols: &[usize],
    pr: i32,
) -> Result<(), AdiplsError> {
    let nn_i = i32::try_from(nn).unwrap_or(i32::MAX);
    let nd = usize::try_from((nn_i / npvarf).max(1)).unwrap_or(1);
    for n in (0..nn).step_by(nd) {
        let mut items = vec![print::fu(n + 1), fr(x[n])];
        items.extend(cols.iter().map(|&i| fr(wrk[i][n])));
        print::wfmt(pr, "(i5,0pf10.5,1p8e13.5)", &items)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn vintk_rows_3(
    x: &[f64],
    src: [&[f64]; 3],
    dst: &mut [&mut [f64]; 3],
    nn: usize,
    karg: isize,
    cache: &mut VintkCache,
    a_buf: &mut Vec<f64>,
    y_buf: &mut Vec<f64>,
) -> Result<(), AdiplsError> {
    a_buf.clear();
    a_buf.resize(3 * nn, 0.0_f64);
    y_buf.clear();
    y_buf.resize(3 * nn, 0.0_f64);
    for n in 0..nn {
        let base = n * 3;
        a_buf[base] = src[0][n];
        a_buf[base + 1] = src[1][n];
        a_buf[base + 2] = src[2][n];
    }
    y_buf[0] = dst[0][0];
    y_buf[1] = dst[1][0];
    y_buf[2] = dst[2][0];
    if vintk(x, a_buf, y_buf, 3, nn, 3, 3, karg, cache) == 0 {
        return Err(AdiplsError::Solver {
            routine: "varfrq",
            message: "vintk/derivk failed (ii = 0) and left wrk rows of \
                      common/worksp holding earlier values, which this \
                      port does not keep (varfrq.n.d.f, vintk.new.d.f:156-170, \
                      derivk.new.d.f:120-180, #169)"
                .to_string(),
        });
    }
    for n in 0..nn {
        let base = n * 3;
        dst[0][n] = y_buf[base];
        dst[1][n] = y_buf[base + 1];
        dst[2][n] = y_buf[base + 2];
    }
    Ok(())
}
