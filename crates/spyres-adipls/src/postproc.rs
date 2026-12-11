// SPDX-License-Identifier: GPL-3.0-or-later
//! Safe Rust ports of MESA 26.4.1 ADIPLS mode post-processing routines
//! (`#171`, Package A2b):
//!
//! - [`kiner`] / [`kiner_with_observer`]
//!   (`adipls/adipack.c/adipls/kiner.n.d.f:1-85`)
//! - [`varfrq`] / [`varfrq_with_observer`]
//!   (`adipls/adipack.c/adipls/varfrq.n.d.f:1-427`)
//! - [`setobs_st`] (`adipls/adipack.c/adipls/setobs_st.c.d.f:1-150`)
//! - [`setssm`] (`adipls/adipack.c/adipls/setssm.n.d.f:1-59`)
//! - [`sigout`] and [`DefaultSigoutHandler`]
//!   (`adipls/adipack.c/adipls/sigout.c.d.f:1-418`,
//!   `adipls/adipack.c/gensr/ofiles.c.f:205-232, 317-353`)

use std::borrow::Cow;

use spyres_const::PI4;

use crate::adipls_kernels::{gm1ker, Gm1kerOutput};
use crate::adipls_misc::nrtssl;
use crate::adipls_nrkint::{rhsnrm, RhsnrmMesh};
use crate::adipls_ofiles::{Cofile, UnfItem, UnitWrite};
use crate::adipls_rotation::{rotker, Delta2State};
use crate::error::AdiplsError;
use crate::gensr::{
    aramax, derive, derivk, lir, notwin, notwni, vinta_checked, vintk,
    DerivkCache, LirState, VintkCache,
};
use crate::model::AmdlAa;
use crate::output::{AdiModeStore, Csummm, ObsSt};
use crate::parser::{
    AdiFileUnit, AdiplsDsnControls, AdiplsInput, AdiplsOutControls,
};
use crate::print::{self, fi, fr};
use crate::rhs::{sp_radial_eps, Cprcns, RhsDat};
use crate::solve::order_print;
use crate::tap::{
    AdiplsTapEvent, AdiplsTapObserver, NoopTapObserver, SigoutArgs,
    SigoutHandler,
};
use spyres_math::{f_add_mesa, f_div_mesa, f_mul_mesa, f_sqrt_mesa, libm_pow};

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

/// Result returned by [`kiner`] and [`kiner_with_observer`]
/// (`adipls/adipack.c/adipls/kiner.n.d.f:83`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KinerOutput {
    /// Normalization squared displacement `ynorm`.
    pub ynorm: f64,
    /// Normalized dimensionless kinetic energy `ekin`.
    pub ekin: f64,
}

/// Compute dimensionless mode kinetic energy integral `ekin` and normalization
/// `ynorm`, matching `kiner` (`adipls/adipack.c/adipls/kiner.n.d.f:1-85`).
///
/// # Errors
/// Returns [`AdiplsError::Solver`] when `nn == 0` (`kiner.n.d.f:83`, #1483),
/// [`AdiplsError::InvalidModel`] when upstream leaves `wrk(2, nn)` or `SAVE`
/// `yi(1:2)` unset on a `vinta` early exit or `lir` `-1` return (`#1191`,
/// `#169`), or propagates [`AdiplsError::UnsetAmdlRow`] /
/// [`AdiplsError::InvalidAmdlIndex`] from `aa`. Slice lengths are the
/// caller's contract and are not checked.
#[allow(clippy::too_many_arguments)]
pub fn kiner(
    x: &[f64],
    y: &[f64],
    aa: &AmdlAa,
    el: f64,
    iy: usize,
    nn: usize,
    iplneq: i32,
    iekinr: i32,
    eprufl: f64,
) -> Result<KinerOutput, AdiplsError> {
    let mut obs = NoopTapObserver;
    kiner_with_observer(x, y, aa, el, iy, nn, iplneq, iekinr, eprufl, &mut obs)
}

/// Compute mode kinetic energy integral and emit [`AdiplsTapEvent::Kiner`],
/// matching `kiner` (`adipls/adipack.c/adipls/kiner.n.d.f:1-85`).
///
/// # Errors
/// Returns [`AdiplsError::Solver`] when `nn == 0` (`kiner.n.d.f:83`, #1483),
/// [`AdiplsError::InvalidModel`] when upstream leaves `wrk(2, nn)` or `SAVE`
/// `yi(1:2)` unset on a `vinta` early exit or `lir` `-1` return (`#1191`,
/// `#169`), or propagates [`AdiplsError`] from `aa`. Slice lengths are the
/// caller's contract and are not checked.
///
/// # Panics
///
/// When `y` is shorter than `(nn - 1) * iy + 2` (caller contract).
#[allow(clippy::too_many_arguments, clippy::similar_names)]
pub fn kiner_with_observer(
    x: &[f64],
    y: &[f64],
    aa: &AmdlAa,
    el: f64,
    iy: usize,
    nn: usize,
    iplneq: i32,
    iekinr: i32,
    eprufl: f64,
    observer: &mut (impl AdiplsTapObserver + ?Sized),
) -> Result<KinerOutput, AdiplsError> {
    kiner_with_state(
        x,
        y,
        aa,
        el,
        iy,
        nn,
        iplneq,
        iekinr,
        eprufl,
        &mut LirState::default(),
        observer,
    )
}

/// [`kiner_with_observer`] with the scan cursor of its `lir` call supplied by
/// the caller, which upstream keeps between calls (`lir.d.f:41`).
///
/// # Errors
/// As [`kiner_with_observer`].
///
/// # Panics
/// As [`kiner_with_observer`].
#[allow(clippy::too_many_arguments, clippy::similar_names)]
pub fn kiner_with_state(
    x: &[f64],
    y: &[f64],
    aa: &AmdlAa,
    el: f64,
    iy: usize,
    nn: usize,
    iplneq: i32,
    iekinr: i32,
    eprufl: f64,
    lir_state: &mut LirState,
    observer: &mut (impl AdiplsTapObserver + ?Sized),
) -> Result<KinerOutput, AdiplsError> {
    // `kiner.n.d.f:83` reads `wrk(2, nn)` before `common/worksp/` is set when
    // `nn = 0` (#1483); `:73` tests `y1`, which is `save`d and so unset only
    // on the first call. The slice lengths below are the caller's
    // dimension contract (`y(iy, nn)`, `aa(ia, nn)`).
    if nn == 0 {
        return Err(AdiplsError::Solver {
            routine: "kiner",
            message:
                "nn = 0 reads wrk(2,0) outside worksp (kiner.n.d.f:83, #1483)"
                    .to_string(),
        });
    }
    assert!(
        y.len() >= (nn - 1) * iy + 2,
        "kiner: y({}) must cover nn = {nn}, iy = {iy}",
        y.len()
    );

    let mut wrk1 = vec![0.0_f64; nn];
    let mut wrk2 = vec![0.0_f64; nn];
    let (elli, mut y1) = compute_kiner_integrand(
        x, y, aa, el, iy, nn, iplneq, eprufl, &mut wrk1,
    )?;

    if !vinta_checked(x, &wrk1, &mut wrk2, nn, 1, 1) {
        // `kiner.n.d.f:19, 68, 83`, `vinta.d.f:51-52, 66, 96` (`#1191`,
        // `#169`): `vinta` exits early without setting `wrk(2, nn)`,
        // so upstream reads stale `common/worksp/` memory.
        return Err(AdiplsError::InvalidModel {
            message: format!(
                "kiner vinta early exit on non-monotonic or degenerate grid \
                 (nn={nn}, x[0]={}, x[nn-1]={}) leaves wrk(2, nn) unset \
                 (#1191, #169)",
                x[0],
                x[nn - 1],
            ),
        });
    }

    let ynorm = if iekinr == 1 {
        let mut yi = [0.0_f64; 2];
        let inter = lir(1.0_f64, x, &mut yi, y, 2, iy, nn, 1, lir_state);
        if inter < 0 {
            // `kiner.n.d.f:25, 76-82`, `lir.d.f:51, 60, 68, 101-102` (`#1191`,
            // `#169`): `lir` returns `-1` without setting `yi(1:2)`,
            // so upstream reads unset/stale `SAVE` `.bss` memory.
            return Err(AdiplsError::InvalidModel {
                message: format!(
                    "kiner iekinr=1 with lir inter={inter} \
                     (nn={nn}, x[0]={}, x[nn-1]={}) leaves SAVE yi unset \
                     (#1191, #169)",
                    x[0],
                    x[nn - 1],
                ),
            });
        }
        if el <= sp_radial_eps() {
            yi[0] * yi[0]
        } else {
            // `kiner.n.d.o` +0x6a8..+0x6b8: `yi(2)` is the destination of
            // both products and the product of the sum (#1606).
            f_add_mesa(
                f_mul_mesa(yi[1], f_mul_mesa(yi[1], elli)),
                yi[0] * yi[0],
            )
        }
    } else {
        if y1 == 0.0_f64 {
            y1 = 1.0_f64;
        }
        y1 * y1
    };

    // `kiner.n.d.o` +0x6f8, +0x6fc: `ynorm` is the destination of the
    // product.
    let ekin = f_div_mesa(wrk2[nn - 1], f_mul_mesa(ynorm, PI4));
    observer.on_tap(AdiplsTapEvent::Kiner { el, ynorm, ekin });
    Ok(KinerOutput { ynorm, ekin })
}

#[allow(clippy::too_many_arguments, clippy::similar_names)]
fn compute_kiner_integrand(
    x: &[f64],
    y: &[f64],
    aa: &AmdlAa,
    el: f64,
    iy: usize,
    nn: usize,
    iplneq: i32,
    eprufl: f64,
    wrk1: &mut [f64],
) -> Result<(f64, f64), AdiplsError> {
    let mut y1 = 0.0_f64;
    let mut elli = 0.0_f64;

    if iplneq == 1 {
        elli = 1.0_f64 / (el * el);
        let a5 = aa.row(5)?;
        for n in 0..nn {
            y1 = y[n * iy];
            let mut y2 = y[n * iy + 1];
            if y1.abs() < eprufl {
                y1 = 0.0_f64;
            }
            if y2.abs() < eprufl {
                y2 = 0.0_f64;
            }
            // `kiner.n.d.o` +0x1ce..+0x214: `elli*y2` (destination `elli`,
            // `Inf*0` at `el = 0`), then `y2*(...)`, the sum keeps it as
            // destination and `aa(5,n)` is the destination of the last
            // product (#1606).
            wrk1[n] = f_mul_mesa(
                a5[n],
                f_add_mesa(f_mul_mesa(y2, f_mul_mesa(elli, y2)), y1 * y1),
            );
        }
    } else if el > sp_radial_eps() {
        elli = 1.0_f64 / (el * (el + 1.0_f64));
        let a1 = aa.row(1)?;
        let a5 = aa.row(5)?;
        let a10 = aa.row(10)?;
        for n in 0..nn {
            y1 = y[n * iy];
            let mut y2 = y[n * iy + 1];
            if y1.abs() < eprufl {
                y1 = 0.0_f64;
            }
            if y2.abs() < eprufl {
                y2 = 0.0_f64;
            }
            let xx = x[n];
            // `kiner.n.d.o` +0x384..+0x43a: `elli*(y2*y2)` with `elli` as
            // destination, the running product as destination of each
            // factor, and `xx` as destination of the last one (#1606).
            let sum = f_add_mesa(f_mul_mesa(elli, y2 * y2), y1 * y1);
            wrk1[n] = f_mul_mesa(
                xx,
                f_mul_mesa(
                    f_mul_mesa(
                        f_mul_mesa(f_mul_mesa(sum, a1[n]), a5[n]),
                        a10[n],
                    ),
                    xx,
                ),
            );
        }
    } else {
        let a1 = aa.row(1)?;
        let a5 = aa.row(5)?;
        let a10 = aa.row(10)?;
        for n in 0..nn {
            let xx = x[n];
            y1 = y[n * iy];
            // `kiner.n.d.o` +0x4da..+0x568: same order as the nonradial case.
            wrk1[n] = f_mul_mesa(
                xx,
                f_mul_mesa(
                    f_mul_mesa(
                        f_mul_mesa(f_mul_mesa(y1 * y1, a1[n]), a5[n]),
                        a10[n],
                    ),
                    xx,
                ),
            );
        }
    }

    Ok((elli, y1))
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

/// Record `write(idsrkr) cs, nn, (x(n), rotker(n), n=1,nn)` of `rotker`
/// (`rotker.c.d.f`).
#[derive(Debug, Clone, PartialEq)]
pub struct RotkerRecord {
    /// Grand summary `cs(1:50)` with `cs(36) = beta`.
    pub cs: [f64; 50],
    /// Number of points `nn`.
    pub nn: usize,
    /// Mesh `x(1:nn)`.
    pub x: Vec<f64>,
    /// Rotational kernel.
    pub kernel: Vec<f64>,
}

/// Rotational splitting quantities matching `common/crot_split/`
/// (`adipls/adipack.c/adipls/setobs_st.c.d.f:54`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CrotSplit {
    /// Ledoux factor $\beta$.
    pub beta: f64,
    /// Splitting coefficients `split(1:4)`.
    pub split: [f64; 4],
}

/// Accumulation state for `common/cobs_param/` across modes of one ADIPLS
/// call (`adipls/adipack.c/adipls/setobs_st.c.d.f:64-105`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ObsStState {
    /// Mode observation flag `icobs_st = icobs_st0 + 10 * icobs_st1`.
    pub icobs_st: i32,
    /// Frequency source selector `icobs_st0` (`1`, `4`, `5`, `6`, ...).
    pub icobs_st0: i32,
    /// Rotational splitting selector `icobs_st1` (`0`, `1`, `11`).
    pub icobs_st1: i32,
    /// Accumulated `obs_st(1:10, 1:nobs_st)` records.
    pub records: Vec<ObsSt>,
}

impl ObsStState {
    /// Clear accumulated observations and flag (`nobs_st = 0`).
    pub fn clear(&mut self) {
        self.icobs_st = 0;
        self.icobs_st0 = 0;
        self.icobs_st1 = 0;
        self.records.clear();
    }
}

/// Append one [`ObsSt`] record from grand summary `csummm(1:50)` into
/// `state`, matching `setobs_st` (`adipls/adipack.c/adipls/setobs_st.c.d.f:1-150`).
///
/// # Errors
/// Returns [`AdiplsError::InvalidCsummmIndex`] on summary access failure.
/// When `state.records.len() >= nobs_stmx` the mode is not stored and the
/// last stored record is returned, as upstream leaves `nobs_st` unchanged
/// (`setobs_st.c.d.f:109-121`); with no stored record that read is out of
/// bounds and returns [`AdiplsError::Solver`].
#[allow(clippy::too_many_arguments)]
pub fn setobs_st(
    csummm: &Csummm,
    iriche: i32,
    iper: i32,
    ispcpr: i32,
    irotkr: i32,
    nobs_stmx: usize,
    perfac: f64,
    crot_split: &CrotSplit,
    state: &mut ObsStState,
) -> Result<ObsSt, AdiplsError> {
    if state.records.is_empty() {
        let ic0 = if ispcpr == 0 || ispcpr == 5 {
            if iriche == 1 {
                5
            } else if iper == 1 {
                1
            } else {
                6
            }
        } else if ispcpr == 1 {
            if iper == 1 {
                1
            } else {
                6
            }
        } else {
            ispcpr
        };

        let ic1 = if irotkr == 11 {
            1
        } else if irotkr == 21 {
            11
        } else {
            0
        };
        state.icobs_st0 = ic0;
        state.icobs_st1 = ic1;
        state.icobs_st = ic0 + 10 * ic1;
    }

    if state.records.len() >= nobs_stmx {
        // `setobs_st.c.d.f:109-121`: upstream prints an error and returns
        // without storing the mode; `nobs_st` still points at the last stored
        // record, which the caller then reads (`spcout_adi`).
        return state.records.last().copied().ok_or_else(|| {
            AdiplsError::Solver {
                routine: "setobs_st",
                message: "nobs_stmx = 0: obs_st(., nobs_st = 0) is read out \
                          of bounds (setobs_st.c.d.f:109-121, #169)"
                    .to_string(),
            }
        });
    }

    let mut obs = [0.0_f64; 10];
    obs[0] = csummm.get_f64(18)?;
    obs[1] = csummm.get_f64(19)?;
    obs[3] = csummm.get_f64(24)?;
    obs[2] = if state.icobs_st0 == 5 {
        1000.0_f64 * csummm.get_f64(37)?
    } else if state.icobs_st0 == 1 {
        1000.0_f64 * csummm.get_f64(27)?
    } else if state.icobs_st0 == 6 {
        f_sqrt_mesa(csummm.get_f64(21)?) / (60.0e-6_f64 * perfac)
    } else {
        f_sqrt_mesa(csummm.get_f64(20)?) / (60.0e-6_f64 * perfac)
    };

    if irotkr == 11 {
        obs[4] = crot_split.beta;
        obs[5] = crot_split.split[0];
    }
    if irotkr == 21 {
        obs[4] = crot_split.beta;
        obs[5] = crot_split.split[0];
        obs[6] = crot_split.split[1];
        obs[7] = crot_split.split[2];
    }

    let rec = ObsSt::from_array(obs);
    state.records.push(rec);
    Ok(rec)
}

/// Seven-word short summary record `ssummm(1:7)` matching `setssm`
/// (`adipls/adipack.c/adipls/setssm.n.d.f:1-59`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ssummm {
    /// Real short-summary fields `ssummm(1:5)`: `[el, iord, sig, ekin, frq_mHz]`.
    pub ss: [f64; 5],
    /// Equivalenced integer fields `issumm(1:2) = [icase, iorign]`.
    pub iss: [i32; 2],
}

/// Word 7 of the records `ssummm` and `ssmmod` that `sigout` writes to
/// `idsssm` (`sigout.c.d.f:365-366`; both arrays are `dimension (7)` locals
/// of `sigout`, `sigout.c.d.f:19`). `setssm` sets words 1 to 6 only
/// (`setssm.n.d.f:26-56`), so upstream writes an unset stack word there:
/// `ssmmod(7)` holds a stack address and `ssummm(7)` changes from run to
/// run (measured in `benchmarks/fortran_mesa/adipls_ssm_word7`). The project
/// lead chose to write `0`, and the artifact comparison masks these two
/// words (`#171`, Deferred bug #1654).
const SSM_WORD7: u64 = 0;

impl Ssummm {
    /// The 7 words `sigout` writes for `ssummm` (`sigout.c.d.f:366`): `ss(1:5)`,
    /// `issumm(1:2)` in word 6 by `equivalence (ssummm(6),issumm(1))`
    /// (`sigout.c.d.f:67`, little-endian), and word 7 (`SSM_WORD7`).
    #[must_use]
    pub fn record_words(&self) -> [u64; 7] {
        let mut w = [0_u64; 7];
        for (wi, v) in w.iter_mut().zip(self.ss) {
            *wi = v.to_bits();
        }
        // `as` reinterprets the two's-complement bits of each `integer`.
        #[allow(clippy::cast_sign_loss)]
        let (lo, hi) = (self.iss[0] as u32, self.iss[1] as u32);
        w[5] = u64::from(lo) | (u64::from(hi) << 32);
        w[6] = SSM_WORD7;
        w
    }
}

impl SsmModelRecord {
    /// The 7 words `sigout` writes for `ssmmod` (`sigout.c.d.f:365`):
    /// `ssmod(1:6)` from `setssm` and word 7 (`SSM_WORD7`).
    #[must_use]
    pub fn record_words(&self) -> [u64; 7] {
        let d = self.data_1_to_4;
        [
            self.header_minus_one.to_bits(),
            self.xmod.to_bits(),
            d[0].to_bits(),
            d[1].to_bits(),
            d[2].to_bits(),
            d[3].to_bits(),
            SSM_WORD7,
        ]
    }
}

/// Short-summary model header record `ssmod(1:6)` emitted when `irmod == 1`
/// (`adipls/adipack.c/adipls/setssm.n.d.f:50-56`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SsmModelRecord {
    /// Sentinel `-1.0` (`ssmod(1)`).
    pub header_minus_one: f64,
    /// Model index `xmod` (`ssmod(2) = cs(1)`).
    pub xmod: f64,
    /// First four AMDL header scalars `data(1:4)` (`ssmod(3:6) = cs(2:5)`).
    pub data_1_to_4: [f64; 4],
}

/// Combined output of one [`setssm`] call
/// (`adipls/adipack.c/adipls/setssm.n.d.f:1-59`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SetssmOutput {
    /// Short summary record `ssummm`.
    pub ssummm: Ssummm,
    /// Model change flag `irmod`.
    pub irmod: i32,
    /// Model header record when `irmod == 1`.
    pub model_record: Option<SsmModelRecord>,
}

/// Persistent model-change tracker for [`setssm`]
/// (`csmodp(2:5)` in `adipls/adipack.c/adipls/setssm.n.d.f:21-24`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SetssmState {
    csmodp: [f64; 4],
}

impl Default for SetssmState {
    fn default() -> Self {
        Self {
            csmodp: [-1.0_f64; 4],
        }
    }
}

/// Convert grand summary `csummm(1:50)` into short summary `ssummm` and emit
/// an optional model record when model header scalars `cs(2:5)` change,
/// matching `setssm` (`adipls/adipack.c/adipls/setssm.n.d.f:1-59`).
///
/// # Errors
/// Returns [`AdiplsError::InvalidCsummmIndex`] on summary access failure.
pub fn setssm(
    csummm: &Csummm,
    state: &mut SetssmState,
) -> Result<SetssmOutput, AdiplsError> {
    let mut ss = [0.0_f64; 5];
    ss[0] = csummm.get_f64(18)?;
    ss[1] = csummm.get_f64(19)?;
    ss[2] = csummm.get_f64(21)?;
    if ss[2] <= 0.0_f64 {
        ss[2] = csummm.get_f64(20)?;
    }
    ss[3] = csummm.get_f64(24)?;
    ss[4] = csummm.get_f64(27)?;
    if ss[4] <= 0.0_f64 {
        ss[4] = 16.666_666_667_f64 / csummm.get_f64(25)?;
    }
    let ics = csummm.icsumm();
    let iss = [ics[4], ics[5]];

    let sp_1e5 = f64::from(1.0e-5_f32);
    let mut irmod = 0_i32;
    for (i, &cs_prev) in state.csmodp.iter().enumerate() {
        let csi = csummm.get_f64(i + 2)?;
        if csi != 0.0_f64 && (cs_prev / csi - 1.0_f64).abs() > sp_1e5 {
            irmod = 1;
        }
    }

    let model_record = if irmod == 1 {
        let mut data_1_to_4 = [0.0_f64; 4];
        for i in 0..4 {
            let csi = csummm.get_f64(i + 2)?;
            state.csmodp[i] = csi;
            data_1_to_4[i] = csi;
        }
        Some(SsmModelRecord {
            header_minus_one: -1.0_f64,
            xmod: csummm.get_f64(1)?,
            data_1_to_4,
        })
    } else {
        None
    };

    Ok(SetssmOutput {
        ssummm: Ssummm { ss, iss },
        irmod,
        model_record,
    })
}

/// The `save`d state of the post-processing routines that outlives an
/// `adipls` call: the `varfrq` mesh cache (`varfrq.n.d.f:56-59`), `csmodp` of
/// `setssm` (`setssm.n.d.f:23-24`) and the scan cursor `n` of `lir`
/// (`lir.d.f:41`) that `kiner` uses. A handler built for each call gets the
/// state of the previous call through
/// [`SigoutHandler::install_saved`] and
/// gives it back through
/// [`take_saved`](crate::SigoutHandler::take_saved).
#[derive(Debug, Clone, Default)]
pub struct HandlerSaved {
    /// `varfrq` cache.
    pub varfrq_cache: VarfrqCache,
    /// `setssm` model-change tracker.
    pub ssm_state: SetssmState,
    /// `lir` scan cursor used by `kiner`. `kiner` calls `lir` with
    /// `l = 1`, which resets the cursor to its start (`lir.d.f`), so the
    /// saved value is never read on that path and has no observable effect;
    /// it is carried for completeness.
    pub lir_state: LirState,
    /// `common/varcon/` as `varfrq` leaves it (`ivarf` set to 1 for
    /// nonradial modes, `varfrq.n.d.f:72`); `None` until a call has run,
    /// which starts from the parsed input. Only `ivarf` is installed into
    /// the next call: `kvarfc` is set from `kvarf` again for every model
    /// input (`adipls.c.d.f:1598`).
    pub varcon: Option<Varcon>,
}

/// Mode post-processing state carried across modes within one
/// [`AdiplsSolver`](crate::driver::AdiplsSolver) call (`sigout` + `varfrq` +
/// `setssm` + `setobs_st` + `spcout_adi`).
#[derive(Debug, Clone)]
pub struct SigoutState {
    /// Output controls (`common/coutpt/` + `common/cmdtst/`).
    pub out: AdiplsOutControls,
    /// Dataset unit numbers (`common/cdadsg/`).
    pub dsn: AdiplsDsnControls,
    /// File units configured in `adipls.c.pruned.in` (`common/cofile/`).
    pub files: Vec<AdiFileUnit>,
    /// Maximum stored modes (`nobs_stmx = 20000`).
    pub nobs_stmx: usize,
    /// Scan eigenfunction output flag (`nfmscn`).
    pub nfmscn: i32,
    /// NRKM verification flag (`itssol`).
    pub itssol: i32,
    /// Variational frequency controls (`common/varcon/`).
    pub varcon: Varcon,
    /// Cached mesh/coefficient state for [`varfrq`].
    pub varfrq_cache: VarfrqCache,
    /// Rotational splitting buffer (`common/crot_split/`).
    pub crot_split: CrotSplit,
    /// Static `f3int` of `delta2` (`#1320`), installed by the solver before
    /// each call and taken back after it.
    pub delta2_state: Delta2State,
    /// Records written to `idsrkr` by `rotker`.
    pub rotker_records: Vec<RotkerRecord>,
    /// Records written to `idsgkr` by `gm1ker`.
    pub gm1ker_records: Vec<Gm1kerOutput>,
    /// Mode observation buffer (`common/cobs_param/`).
    pub obs_state: ObsStState,
    /// Short-summary model-change state (`setssm`).
    pub ssm_state: SetssmState,
    /// Scan cursor of the `lir` call in `kiner` (`lir.d.f:41`).
    pub lir_state: LirState,
    /// Short-summary records emitted via [`setssm`].
    pub ssm_records: Vec<SetssmOutput>,
    /// Final mode records populated via [`spcout_adi`](crate::output::spcout_adi).
    pub mode_store: AdiModeStore,
    /// `common/cofile/` after the call's opens (`adipls.c.d.f:1503-1522`),
    /// installed by the solver; `None` for a state built without one, where
    /// [`Self::nscfil`] replays the open sequence instead.
    pub cofile: Option<Cofile>,
    /// `nfmesh` of `common/coutpt/`: 1 for every library call, which always
    /// sets `nwmod = 1` (`adipls.c.d.f:1546`, `:1577-1584`); cleared after the
    /// mesh record of `nfmode = 2, 3` (`sigout.c.d.f:334-340`).
    pub nfmesh: i32,
    /// Records `sigout`, `rotker` and `gm1ker` write to Fortran units, in
    /// statement order, for the solver to write to disk.
    pub unit_writes: Vec<UnitWrite>,
}

impl SigoutState {
    /// Construct initial post-processing state from parsed [`AdiplsInput`] and
    /// effective per-call kernel flags (`coutpt`).
    #[must_use]
    pub fn new(
        input: &AdiplsInput,
        irotkr: i32,
        nprtkr: i32,
        igm1kr: i32,
        npgmkr: i32,
        nfmscn: i32,
        nobs_stmx: usize,
    ) -> Self {
        let mut out = input.out;
        out.nfmode %= 10;
        out.irotkr = irotkr;
        out.nprtkr = nprtkr;
        out.igm1kr = igm1kr;
        out.npgmkr = npgmkr;

        Self {
            out,
            dsn: input.dsn,
            files: input.files.clone(),
            nobs_stmx,
            nfmscn,
            itssol: input.dgn.itssol,
            varcon: Varcon {
                ivarf: out.ivarf,
                npvarf: out.npvarf,
                kvarfc: out.kvarf,
            },
            varfrq_cache: VarfrqCache::default(),
            crot_split: CrotSplit::default(),
            delta2_state: Delta2State::default(),
            rotker_records: Vec::new(),
            gm1ker_records: Vec::new(),
            obs_state: ObsStState::default(),
            ssm_state: SetssmState::default(),
            lir_state: LirState::default(),
            ssm_records: Vec::new(),
            mode_store: AdiModeStore::new(),
            cofile: None,
            nfmesh: 1,
            unit_writes: Vec::new(),
        }
    }

    /// Replicate ADIPLS `nscfil(unit)` (`adipls/adipack.c/adipls/adipls.c.d.f:
    /// 1256-1262, 1508-1522` and `adipls/adipack.c/gensr/ofiles.c.f:103-110,
    /// 205-232, 317-374`): returns `true` iff `unit > 0`, mapped in `files`,
    /// opened by ADIPLS (as opposed to an unactivated optional unit such as
    /// `4 '0'` when `nfmode == 0`), and not mapped to a 2nd+ `/dev/null`
    /// scratch slot.
    #[must_use]
    pub fn nscfil(&self, unit: i32) -> bool {
        if let Some(cofile) = &self.cofile {
            return cofile.nscfil(unit);
        }
        if unit <= 0 {
            return false;
        }
        let Some(target_idx) = self.files.iter().position(|e| e.unit == unit)
        else {
            return false;
        };

        let nfmode_lo = self.out.nfmode % 10;
        let open_units = [
            (self.out.istdpr > 0 && self.out.istdpr != 6)
                .then_some(self.out.istdpr),
            (self.dsn.idslog > 0).then_some(self.dsn.idslog),
            (self.dsn.idsgsm > 0).then_some(self.dsn.idsgsm),
            (self.dsn.idsssm > 0).then_some(self.dsn.idsssm),
            (nfmode_lo >= 1 && self.dsn.idsefn > 0).then_some(self.dsn.idsefn),
            (self.out.irotkr >= 1 && self.dsn.idsrkr > 0)
                .then_some(self.dsn.idsrkr),
            (self.out.igm1kr == 1 && self.dsn.idsgkr > 0)
                .then_some(self.dsn.idsgkr),
        ];

        let mut null_count = 0_usize;
        let mut target_open = false;
        for open_unit in open_units.into_iter().flatten() {
            let Some(idx) = self.files.iter().position(|e| e.unit == open_unit)
            else {
                continue;
            };
            let is_dev_null = self.files[idx].path == "/dev/null";
            if is_dev_null {
                null_count = (null_count + 1).min(9);
            }
            let open_state = !is_dev_null || null_count == 1;
            if idx == target_idx {
                target_open = open_state;
            }
        }
        target_open
    }

    /// `opnfil` (`adipls/adipack.c/gensr/ofiles.c.f:165-203`): unit `unit` is listed in
    /// `common/cofile/`.
    #[must_use]
    pub fn opnfil(&self, unit: i32) -> bool {
        self.cofile.as_ref().map_or_else(
            || self.files.iter().any(|e| e.unit == unit),
            |c| c.opnfil(unit),
        )
    }
}

/// Default Package A2b [`SigoutHandler`] wrapping [`sigout`] and
/// [`SigoutState`].
#[derive(Debug, Clone)]
pub struct DefaultSigoutHandler {
    /// Accumulated post-processing outputs and state.
    pub state: SigoutState,
}

impl DefaultSigoutHandler {
    /// Create a handler from parsed [`AdiplsInput`] and effective per-call
    /// `coutpt` kernel controls.
    #[must_use]
    pub fn new(
        input: &AdiplsInput,
        irotkr: i32,
        nprtkr: i32,
        igm1kr: i32,
        npgmkr: i32,
        nfmscn: i32,
        nobs_stmx: usize,
    ) -> Self {
        Self {
            state: SigoutState::new(
                input, irotkr, nprtkr, igm1kr, npgmkr, nfmscn, nobs_stmx,
            ),
        }
    }
}

impl SigoutHandler for DefaultSigoutHandler {
    fn on_sigout(
        &mut self,
        args: &mut SigoutArgs<'_>,
    ) -> Result<(), AdiplsError> {
        sigout(args, &mut self.state)
    }

    fn install_delta2(&mut self, state: Delta2State) -> Option<Delta2State> {
        self.state.delta2_state = state;
        None
    }

    fn take_delta2(&mut self) -> Option<Delta2State> {
        Some(std::mem::take(&mut self.state.delta2_state))
    }

    fn install_saved(&mut self, saved: HandlerSaved) -> Option<HandlerSaved> {
        self.state.varfrq_cache = saved.varfrq_cache;
        self.state.ssm_state = saved.ssm_state;
        self.state.lir_state = saved.lir_state;
        // Only `ivarf` persists: `kvarfc = kvarf` is reset for every model
        // input (`adipls.c.d.f:1598`, also `:1526-1529`).
        if let Some(varcon) = saved.varcon {
            self.state.varcon.ivarf = varcon.ivarf;
        }
        None
    }

    fn install_cofile(&mut self, cofile: &Cofile) {
        self.state.cofile = Some(cofile.clone());
    }

    fn take_unit_writes(&mut self) -> Vec<UnitWrite> {
        std::mem::take(&mut self.state.unit_writes)
    }

    fn take_saved(&mut self) -> Option<HandlerSaved> {
        Some(HandlerSaved {
            varfrq_cache: std::mem::take(&mut self.state.varfrq_cache),
            ssm_state: self.state.ssm_state,
            lir_state: self.state.lir_state,
            varcon: Some(self.state.varcon),
        })
    }
}

/// The record `write(ids) cs,nn,(x(n),k(n),n=1,nn)` of `rotker`
/// (`rotker.c.d.f:116`) and `gm1ker` (`gm1ker.n.d.f:111`).
fn kernel_record(
    unit: i32,
    cs: &[f64; 50],
    x: &[f64],
    kernel: &[f64],
    nn: usize,
) -> Result<UnitWrite, AdiplsError> {
    let nn_i =
        i32::try_from(nn).map_err(|_| AdiplsError::ConversionOverflow {
            field: "nn",
            value: f64::from(u32::MAX),
        })?;
    if x.len() < nn || kernel.len() < nn {
        return Err(AdiplsError::InvalidModel {
            message: format!(
                "kernel record of {nn} points from shorter arrays"
            ),
        });
    }
    let mut xk = Vec::with_capacity(2 * nn);
    for n in 0..nn {
        xk.push(x[n]);
        xk.push(kernel[n]);
    }
    Ok(UnitWrite::unformatted(
        unit,
        &[UnfItem::F64s(cs), UnfItem::I32(nn_i), UnfItem::F64s(&xk)],
    ))
}

/// The solution table of `sigout` (`sigout.c.d.f:170-195`) on `istdpr`.
#[allow(clippy::similar_names)]
fn print_solution(
    args: &SigoutArgs<'_>,
    radial: bool,
    pr: i32,
    nout: i32,
    nprcen: i32,
) -> Result<(), AdiplsError> {
    // `ndout=max0(1,nnw/nout)`.
    let nnw = i32::try_from(args.nnw).unwrap_or(i32::MAX);
    let ndout = (nnw / nout).max(1);
    let nw1 = i32::try_from(args.nw1).unwrap_or(i32::MAX);
    let nn = i32::try_from(args.nn).unwrap_or(i32::MAX);
    if radial {
        print::wfmt(
            pr,
            "(///' complete solution. n,x,y(1-2),energy normalized',' vertical displacement:'/)",
            &[],
        )?;
    } else {
        print::wfmt(
            pr,
            "(///' complete solution. n,x,y(1-4),energy normalized',' vertical and horizontal displacements:'/)",
            &[],
        )?;
    }
    for n in nw1..=nn {
        if (n - nw1) % ndout != 0 && n != nn && n > nprcen {
            continue;
        }
        let k = usize::try_from(n - 1).unwrap_or(0);
        let col = &args.y[k * args.iy..k * args.iy + 8];
        if radial {
            print::wfmt(
                pr,
                "(i5,f11.7,1p2e13.5,5x,e13.5)",
                &[fi(n), fr(args.x[k]), fr(col[0]), fr(col[1]), fr(col[6])],
            )?;
        } else {
            print::wfmt(
                pr,
                "(i5,f11.7,1p4e13.5,5x,2e13.5)",
                &[
                    fi(n),
                    fr(args.x[k]),
                    fr(col[0]),
                    fr(col[1]),
                    fr(col[2]),
                    fr(col[3]),
                    fr(col[6]),
                    fr(col[7]),
                ],
            )?;
        }
    }
    Ok(())
}

/// The eigenfunction records of `sigout` on unit `idsefn`
/// (`sigout.c.d.f:325-353`), for `n = nw1..nn`:
/// - `nfmode = 1`: `csummm, nnw, (x(n), y(1:4,n), y(7:8,n))`;
/// - otherwise first, while `nfmesh /= 0`, the mesh `nnw, x(n)` (and
///   `nfmesh = 0`), then `csummm, y(1:2,n)` for `nfmode = 2` or
///   `csummm, y(7:8,n)` otherwise.
///
/// For a radial mode `sigout` sets only `y(7,.)` (`iwn = 1`, `:145-150`), so
/// `y(8,.)` is what `common/yyyyyy/` held from earlier modes (zero at load).
fn efn_records(
    args: &SigoutArgs<'_>,
    state: &mut SigoutState,
) -> Result<(), AdiplsError> {
    let unit = state.dsn.idsefn;
    let (nw1, nn, iy) = (args.nw1, args.nn, args.iy);
    let nfmode = state.out.nfmode;
    if iy < 8 || args.y.len() < nn * iy || args.x.len() < nn || nw1 == 0 {
        return Err(AdiplsError::InvalidModel {
            message: format!(
                "eigenfunction record needs y(8,{nn}) with iy = {iy} \
                 (sigout.c.d.f:331-344)"
            ),
        });
    }
    let nnw_i = i32::try_from(nn + 1 - nw1).map_err(|_| {
        AdiplsError::ConversionOverflow {
            field: "nnw",
            value: f64::from(u32::MAX),
        }
    })?;
    let y = |i: usize, n: usize| args.y[(n - 1) * iy + i - 1];
    let cs = args.csummm.words();
    if nfmode == 1 {
        let mut vals = Vec::with_capacity((nn + 1 - nw1) * 7);
        for n in nw1..=nn {
            vals.push(args.x[n - 1]);
            for i in [1, 2, 3, 4, 7, 8] {
                vals.push(y(i, n));
            }
        }
        state.unit_writes.push(UnitWrite::unformatted(
            unit,
            &[UnfItem::Bits(cs), UnfItem::I32(nnw_i), UnfItem::F64s(&vals)],
        ));
    } else {
        if state.nfmesh != 0 {
            let pr = print::istdpr();
            if pr > 0 {
                print::wlist(pr, &[print::fs("nfmesh ="), fi(state.nfmesh)])?;
                print::wlist(
                    pr,
                    &[
                        print::fs("write mode mesh, nw1, nn ="),
                        print::fu(nw1),
                        print::fu(nn),
                    ],
                )?;
            }
            state.unit_writes.push(UnitWrite::unformatted(
                unit,
                &[UnfItem::I32(nnw_i), UnfItem::F64s(&args.x[nw1 - 1..nn])],
            ));
            state.nfmesh = 0;
        }
        let (i1, i2) = if nfmode == 2 { (1, 2) } else { (7, 8) };
        let mut vals = Vec::with_capacity((nn + 1 - nw1) * 2);
        for n in nw1..=nn {
            vals.push(y(i1, n));
            vals.push(y(i2, n));
        }
        state.unit_writes.push(UnitWrite::unformatted(
            unit,
            &[UnfItem::Bits(cs), UnfItem::F64s(&vals)],
        ));
        let pr = print::istdpr();
        if nfmode != 2 && pr > 0 {
            print::wlist(
                pr,
                &[
                    print::fs("write amde, nw1, nn ="),
                    print::fu(nw1),
                    print::fu(nn),
                ],
            )?;
        }
    }
    // `call flush(idsefn)`, then `idsn = 4` and format 195 (`:349-351`).
    let pr = print::istdpr();
    if pr > 0 {
        print::wfmt(
            pr,
            "(//'  mode written on disc, dsn =',i4,' for case ',i2)",
            &[fi(4), fi(nfmode)],
        )?;
    }
    Ok(())
}

/// Post-process one solved (or scanned) adiabatic oscillation mode:
/// normalize eigenfunction, compute energy-normalized peak, compute kinetic
/// energy via [`kiner_with_observer`], compute variational frequency via
/// [`varfrq_with_observer`] when `iper == 1`, apply mode window filters,
/// update `csummm`, emit short summary via [`setssm`], store observation via
/// [`setobs_st`], and record [`ModeRecord`](crate::output::ModeRecord) via
/// [`spcout_adi`](crate::output::spcout_adi), matching `sigout`
/// (`adipls/adipack.c/adipls/sigout.c.d.f:1-418`).
///
/// # Errors
/// Returns:
/// - [`AdiplsError::InvalidModel`] for the undefined `y(8,.)` of a radial
///   mode in the eigenfunction record (#169).
/// - [`AdiplsError`] from [`kiner_with_observer`], [`varfrq_with_observer`],
///   [`setssm`], [`setobs_st`], or `spcout_adi`.
#[allow(clippy::too_many_lines, clippy::float_cmp, clippy::similar_names)]
pub fn sigout(
    args: &mut SigoutArgs<'_>,
    state: &mut SigoutState,
) -> Result<(), AdiplsError> {
    let radial = args.rhs.el <= sp_radial_eps();
    let (ou, pr) = (print::istdou(), print::istdpr());
    if pr > 0 {
        print::wfmt(pr, "(//' squared frequency =',f17.10)", &[fr(args.sig)])?;
    }
    // sigout.c.d.f:77; `maxsd` with destination `abs(sig)` (offset 0x125 of
    // `sigout_`): ties and NaN return `epsufl`.
    let sa = args.sig.abs();
    let per = args.rhs.perfac
        / f_sqrt_mesa(if sa > args.cprcns.epsufl {
            sa
        } else {
            args.cprcns.epsufl
        });
    args.csummm.set_f64(25, per)?;
    if pr > 0 {
        print::wfmt(pr, "(/' period =',1pe13.5,'  minutes')", &[fr(per)])?;
    }

    let nn_col = (args.nn - 1) * args.iy;
    let mut fcy = args.y[nn_col];
    if !radial
        && args.cincnt.icow == 0
        && fcy.abs() < f64::from(1.0e-5_f32) * args.y[nn_col + 2].abs()
    {
        fcy = args.y[nn_col + 2];
    }
    let fcy1 = fcy;
    fcy = 1.0_f64;
    if fcy1 != 0.0_f64 {
        fcy = f64::from(1.0_f32) / fcy1;
    }
    if (fcy - 1.0_f64).abs() >= f64::from(1.0e-8_f32) {
        for n in args.nw1..=args.nn {
            let base = (n - 1) * args.iy;
            for i in 0..args.ii {
                args.y[base + i] *= fcy;
            }
        }
    }

    if state.itssol == 1 {
        // `sigout.c.d.f:99-113`: test the solution with the `nrkint` right-hand
        // side. `el1` and `anres` of `common/rhsdat/` are set to zero here and
        // rewritten before their next use (`sigint`, `shtint`, `rhsnrm`), so
        // the callback works on a copy. The tables `nrtssl` prints are not
        // reproduced.
        if pr > 0 {
            print::wfmt(pr, "(//' test solution with s/r rhsnrk:'/)", &[])?;
        }
        let mut rhs_t = *args.rhs;
        rhs_t.el1 = 0.0_f64;
        rhs_t.anres = 0.0_f64;
        let mesh = RhsnrmMesh {
            nibcc: args.nrkint.nibcc,
            nev1c: args.nrkint.nev1c,
            nfitc: args.nrkint.nfitc,
            nev11: args.nrkint.nev11,
            nev12: args.nrkint.nev12,
            nfit11: args.nrkint.nfit11,
            nfit12: args.nrkint.nfit12,
            iasnc: args.nrkint.iasnc,
        };
        let ii = args.ii;
        let mut rhs_err: Option<AdiplsError> = None;
        let _ = nrtssl(
            &args.x[args.nibc - 1..],
            &args.y[(args.nibc - 1) * args.iy..],
            &[],
            &[],
            &[],
            |xv, yv, _zk, _ap, _aq, f, fd, _h, _hd, ia, n, _mode| {
                if rhs_err.is_none() {
                    if let Err(e) = rhsnrm(
                        &mesh,
                        xv,
                        yv,
                        f,
                        fd,
                        ia,
                        n,
                        ii,
                        &mut rhs_t,
                        args.aa,
                        args.rot,
                        args.cincnt,
                        args.csexpc,
                    ) {
                        rhs_err = Some(e);
                    }
                }
            },
            ii,
            0,
            args.nn - args.nibc,
            args.iy,
        );
        if let Some(e) = rhs_err {
            return Err(e);
        }
    }

    if args.cincnt.iplneq == 1 {
        let a5 = args.aa.row(5)?;
        for n in args.nw1..=args.nn {
            let n0 = n - 1;
            args.y[n0 * args.iy + 5] = f_sqrt_mesa(a5[n0]);
        }
    } else {
        let a1 = args.aa.row(1)?;
        let a5 = args.aa.row(5)?;
        let a10 = args.aa.row(10)?;
        for n in args.nw1..=args.nn {
            let n0 = n - 1;
            let xn = args.x[n0];
            let efac = ((((xn * xn) * xn) * a1[n0]) * a5[n0]) * a10[n0];
            if efac < 0.0_f64 {
                // `125 format` (`sigout.c.d.f:127-133, 384-385`).
                let f125 = "(' ***** negative energy factor. n, x, aa(1-5,10) =',i5,f10.5,1p6e11.3)";
                let mut items =
                    vec![fi(i32::try_from(n).unwrap_or(i32::MAX)), fr(xn)];
                for i in 1..=5 {
                    items.push(fr(args.aa.get(i, n0)?));
                }
                items.push(fr(a10[n0]));
                print::wfmt(ou, f125, &items)?;
                if pr != ou && pr > 0 {
                    print::wfmt(pr, f125, &items)?;
                }
            }
            args.y[n0 * args.iy + 5] = if efac < 0.0_f64 {
                0.0_f64
            } else {
                f_sqrt_mesa(efac)
            };
        }
    }

    let iwn = if radial { 1_usize } else { 2_usize };
    let mut fct = 1.0_f64;
    for i in 1..=iwn {
        let kwn0 = 5 + i;
        if i == 2 {
            fct = 1.0_f64 / f_sqrt_mesa(args.rhs.ell);
        }
        for n in args.nw1..=args.nn {
            let base = (n - 1) * args.iy;
            args.y[base + kwn0] =
                (fct * args.y[base + (i - 1)]) * args.y[base + 5];
        }
    }

    let nw1_off = (args.nw1 - 1) * args.iy;
    let (xrmx, mut drmx, _d2drmx) = aramax(
        &args.x[args.nw1 - 1..],
        &args.y[nw1_off + 6..],
        args.iy,
        args.nnw,
    );
    if pr > 0 {
        print::wfmt(
            pr,
            "(//' maximum of energy normalized vertical displacement is',1pe13.5,' and occurs at x =',0pf12.7//' renormalized to have maximum value 1')",
            &[fr(drmx), fr(xrmx)],
        )?;
    }
    args.csummm.set_f64(34, drmx)?;
    args.csummm.set_f64(35, xrmx)?;
    if drmx == 0.0_f64 {
        drmx = 1.0_f64;
    }
    let fct_norm = 1.0_f64 / drmx;
    for k0 in 6..(6 + iwn) {
        for n in args.nw1..=args.nn {
            let base = (n - 1) * args.iy;
            args.y[base + k0] *= fct_norm;
        }
    }
    let nout = state.out.nout;
    if nout > 0 && pr > 0 {
        print_solution(args, radial, pr, nout, state.out.nprcen)?;
    }
    // `call order(..., iord, nnw, 1, mdintg, -1)` prints the order
    // (`sigout.c.d.f:199-201`).
    order_print(args.rhs.el, args.iord, -1, args.rot.irotsl, args.rot.em)?;
    if ou != pr {
        print::wfmt(ou, "(' mode order =',i4)", &[fi(args.iord)])?;
    }

    let (xmx, dmx, _d2dmx) = aramax(
        &args.x[args.nw1 - 1..],
        &args.y[nw1_off..],
        args.iy,
        args.nnw,
    );
    if pr > 0 {
        print::wfmt(
            pr,
            "(/' max/surface displacement =',1pe13.5,' and is found at x =',0pf10.7)",
            &[fr(dmx), fr(xmx)],
        )?;
    }
    args.csummm.set_f64(22, dmx)?;
    args.csummm.set_f64(23, xmx)?;

    let aa_nw1: Cow<'_, AmdlAa> = if args.nw1 == 1 {
        Cow::Borrowed(args.aa)
    } else {
        Cow::Owned(args.aa.slice_from(args.nw1 - 1)?)
    };
    let x_nw1 = &args.x[args.nw1 - 1..args.nw1 - 1 + args.nnw];
    let y_nw1 = &args.y[nw1_off..];

    let kiner_out = kiner_with_state(
        x_nw1,
        y_nw1,
        aa_nw1.as_ref(),
        args.rhs.el,
        args.iy,
        args.nnw,
        args.cincnt.iplneq,
        args.cincnt.iekinr,
        args.cprcns.eprufl,
        &mut state.lir_state,
        args.observer,
    )?;
    if pr > 0 {
        print::wfmt(
            pr,
            "(/' normalized dimensionless kinetic energy =',1pe13.5)",
            &[fr(kiner_out.ekin)],
        )?;
    }
    args.csummm.set_f64(24, kiner_out.ekin)?;

    if state.out.iper == 1 {
        let sigv = varfrq_with_observer(
            x_nw1,
            y_nw1,
            &args.rhs.data,
            aa_nw1.as_ref(),
            args.sig,
            args.iy,
            args.nnw,
            args.istsb1,
            args.rhs,
            args.cprcns,
            &mut state.varcon,
            &mut state.varfrq_cache,
            args.observer,
        )?;
        // `maxsd` with destination `abs(sigv)` (offset 0x175c of `sigout_`).
        let sva = sigv.abs();
        let perv = args.rhs.perfac
            / f_sqrt_mesa(if sva > args.cprcns.epsufl {
                sva
            } else {
                args.cprcns.epsufl
            });
        let frqv = 16.666_666_666_667_f64 / perv;
        if pr > 0 {
            print::wfmt(
                pr,
                "(/' period from eigenvalue    =',f12.6,' minutes'//' period from var. integral =',f12.6,' minutes'//' freqv. from var. integral =',f12.6,' mhz')",
                &[fr(per), fr(perv), fr(frqv)],
            )?;
        }
        if ou != pr {
            print::wfmt(
                ou,
                "(' Variational frequency =',1pe13.5,' mHz')",
                &[fr(frqv)],
            )?;
        }
        args.csummm.set_f64(26, perv)?;
        args.csummm.set_f64(27, frqv)?;
    }

    if args.isigcv <= 0 {
        return Ok(());
    }

    let mut icase = 10 * state.out.iper
        + 100 * args.rot.irotsl
        + 10_000 * args.istsb1
        + 100_000 * args.cincnt.iplneq
        + 1_000_000 * args.cincnt.iturpr;
    if args.cincnt.icow == 2 {
        icase += 1;
    } else if args.cincnt.icow == 3 {
        icase += 2;
    }
    if args.rhs.alb != 1.0_f64 || args.bcs.fctsbc != 0.0_f64 {
        icase += 1000;
    }
    let mut ics = args.csummm.icsumm();
    ics[4] = icase;
    args.csummm.set_icsumm(ics);

    if args.rot.irotsl == 1 {
        args.csummm.set_f64(38, args.rot.em)?;
    } else {
        args.csummm.set_f64(38, 0.0_f64)?;
    }

    let frmuhz = 16_666.666_667_f64 / per;
    let flmuhz = frmuhz / (args.rhs.el + 0.5_f64);
    let o = &state.out;
    let window = if o.icaswn >= 0 && icase != o.icaswn {
        Some((
            "(/' ***** Warning: icase =',i10,' .ne. target case =',i10/'       No output to file.')",
            vec![fi(icase), fi(o.icaswn)],
        ))
    } else if notwin(o.sigwn1, o.sigwn2, args.sig) {
        Some((
            "(/' ***** Warning: sigma**2 =',1pe13.5,' not in window',2e13.5/'       No output to file.')",
            vec![fr(args.sig), fr(o.sigwn1), fr(o.sigwn2)],
        ))
    } else if notwin(o.frqwn1, o.frqwn2, frmuhz) {
        Some((
            "(/' ***** Warning: nu (microHz) =',1pe13.5,' not in window',2e13.5/'       No output to file.')",
            vec![fr(frmuhz), fr(o.frqwn1), fr(o.frqwn2)],
        ))
    } else if notwni(o.iorwn1, o.iorwn2, args.iord) {
        Some((
            "(/' ***** Warning: order =',i5,' not in window',2i5/'       No output to file.')",
            vec![fi(args.iord), fi(o.iorwn1), fi(o.iorwn2)],
        ))
    } else if notwin(o.frlwn1, o.frlwn2, flmuhz) {
        Some((
            "(/' ***** Warning: nu/L (microHz) =',1pe13.5,' not in window',2e13.5/'       No output to file.')",
            vec![fr(flmuhz), fr(o.frlwn1), fr(o.frlwn2)],
        ))
    } else {
        None
    };
    if let Some((f, items)) = window {
        print::wfmt(ou, f, &items)?;
        if ou != pr && pr > 0 {
            print::wfmt(pr, f, &items)?;
        }
        return Ok(());
    }

    for (idx, &dval) in args.rhs.data.iter().enumerate() {
        args.csummm.set_f64(2 + idx, dval)?;
    }
    args.csummm.set_f64(15, args.bcs.fctsbc)?;
    args.csummm.set_f64(16, args.bcs.fcttbc)?;
    args.csummm.set_f64(17, args.rhs.alb)?;
    args.csummm.set_f64(18, args.rhs.el)?;
    args.csummm.set_f64(20, args.sig)?;
    args.csummm.set_f64(19, f64::from(args.iord))?;

    if args.rot.irotsl == 1 {
        let nn0 = args.nn - 1;
        let om2 = 1.5_f64
            * (args.aa.get(10, nn0)? - 1.0_f64)
            * args.aa.get(1, nn0)?;
        args.csummm.set_f64(13, om2)?;
    }

    for i in 0..4 {
        args.csummm.set_f64(30 + i, args.y[nn_col + i])?;
    }

    let mut ics = args.csummm.icsumm();
    ics[2] = if args.cincnt.iriche == 1 {
        args.mdintg + 10
    } else {
        args.mdintg
    };
    ics[3] = state.varcon.ivarf;
    ics[5] = 3;
    ics[6] = args.cincnt.iekinr;
    args.csummm.set_icsumm(ics);

    if state.out.irotkr > 0 || state.out.igm1kr == 1 {
        // Kernels see the model from `nw1` on, `aa(1:5, .)` only; the
        // rotation rates are not shifted (`common/comgrp/`, zero where never
        // set) and `csumma` is the grand summary (`sigout.c.d.f:315-322`).
        let ia = 5_usize;
        let nnw = args.nnw;
        let mut aa_flat = vec![0.0_f64; ia * args.nn];
        for i in 1..=ia {
            let row = args.aa.row(i)?;
            for n in 0..args.nn {
                aa_flat[n * ia + i - 1] = row[n];
            }
        }
        let aa_w = &aa_flat[(args.nw1 - 1) * ia..];
        let x_w = &args.x[args.nw1 - 1..];
        let y_w = &args.y[(args.nw1 - 1) * args.iy..];
        let mut cs = [0.0_f64; 50];
        for (i, c) in cs.iter_mut().enumerate() {
            *c = args.csummm.get_f64(i + 1)?;
        }
        if state.out.irotkr > 0 {
            let mut omgrtp = args.rot.omgrtp.clone();
            if omgrtp.len() < nnw {
                omgrtp.resize(nnw, 0.0_f64);
            }
            let out = rotker(
                &cs,
                x_w,
                y_w,
                aa_w,
                &omgrtp,
                args.rhs.el,
                args.sig,
                args.iy,
                ia,
                nnw,
                state.out.irotkr,
                state.crot_split.beta,
                &mut state.delta2_state,
            )?;
            state.crot_split.beta = out.beta;
            state.crot_split.split[..3].copy_from_slice(&out.split);
            for (i, c) in out.cs.iter().enumerate() {
                args.csummm.set_f64(i + 1, *c)?;
                cs[i] = *c;
            }
            // `if(opnfil(idsrkr).and.nscfil(idsrkr)) write(idsrkr)
            // cs,nn,(x(n),w(1,n),n=1,nn)` (`rotker.c.d.f:114-116`).
            let idsrkr = state.dsn.idsrkr;
            if out.record_written
                && state.opnfil(idsrkr)
                && state.nscfil(idsrkr)
            {
                state.unit_writes.push(kernel_record(
                    idsrkr,
                    &out.cs,
                    x_w,
                    &out.kernel,
                    nnw,
                )?);
            }
            if out.record_written {
                state.rotker_records.push(RotkerRecord {
                    cs: out.cs,
                    nn: nnw,
                    x: x_w[..nnw].to_vec(),
                    kernel: out.kernel,
                });
            }
        }
        if state.out.igm1kr == 1 {
            let rec = gm1ker(
                x_w,
                y_w,
                aa_w,
                args.sig,
                args.iy,
                ia,
                nnw,
                args.rhs.el,
                args.rhs.ell,
                args.rhs.els,
                args.cprcns.epsufl,
                args.cprcns.eprufl,
                &cs,
                &mut state.varcon,
            )?;
            // `write(idsgkr) cs,nn,(x(n),wrk(1,n),n=1,nn)`, unconditional
            // (`gm1ker.n.d.f:111`).
            state.unit_writes.push(kernel_record(
                state.dsn.idsgkr,
                &rec.cs,
                &rec.x,
                &rec.kernel,
                rec.nn,
            )?);
            state.gm1ker_records.push(rec);
        }
    }
    // Mode on disc (`sigout.c.d.f:325-353`). The reference build calls
    // `nscfil(idsefn)` even when the left operand of `.and.` is false: its
    // `stfile` message (`idsefn  not found` for the astero parameter files,
    // which name no unit 4) is in `adipls.stdout` after every mode
    // (`benchmarks/fortran_mesa/adipls_text_outputs`).
    let efn_open = state.nscfil(state.dsn.idsefn);
    if ((state.out.nfmode >= 1 && args.isolcv != -1) || state.nfmscn == 1)
        && efn_open
    {
        efn_records(args, state)?;
    }

    // Grand summary (`sigout.c.d.f:355-359`).
    if state.dsn.idsgsm > 0 && state.nscfil(state.dsn.idsgsm) {
        state.unit_writes.push(UnitWrite::unformatted(
            state.dsn.idsgsm,
            &[UnfItem::Bits(args.csummm.words())],
        ));
    }

    // Short summary (`sigout.c.d.f:363-367`).
    if state.dsn.idsssm > 0 && state.nscfil(state.dsn.idsssm) {
        let ssm = setssm(args.csummm, &mut state.ssm_state)?;
        if let Some(model) = ssm.model_record {
            state.unit_writes.push(UnitWrite::unformatted(
                state.dsn.idsssm,
                &[UnfItem::Bits(&model.record_words())],
            ));
        }
        state.unit_writes.push(UnitWrite::unformatted(
            state.dsn.idsssm,
            &[UnfItem::Bits(&ssm.ssummm.record_words())],
        ));
        state.ssm_records.push(ssm);
    }

    let obs = setobs_st(
        args.csummm,
        args.cincnt.iriche,
        state.out.iper,
        state.out.ispcpr,
        state.out.irotkr,
        state.nobs_stmx,
        args.rhs.perfac,
        &state.crot_split,
        &mut state.obs_state,
    )?;

    if state.out.ispcpr != 0 {
        state.mode_store.push_from_spcout(&obs, args.csummm)?;
    }

    Ok(())
}
