// SPDX-License-Identifier: GPL-3.0-or-later
//! OP monochromatic opacities in the star module (`#286`).
//!
//! Ported for `op_mono_method = 'mombarg'` (package P2):
//!
//! - the Mombarg grid setup of `set_micro_vars`
//!   (`star/private/micro.f90:104-149`), with its process-global
//!   `initialize_kap_grid` and `fk_pcg_old` (`micro.f90:38-39`):
//!   [`prepare_op_mono`];
//! - `frac_op_mono` with its `auto_diff` partials
//!   (`star/private/kap_support.f90:138-201`): [`frac_op_mono`];
//! - the OP mono part of `get_kap` (`star/private/kap_support.f90:204-524`):
//!   the `k < 2` rule (`:309-313`), the `'mombarg'` branch (`:413-441`), the
//!   `ierr` fallback (`:446-466`) and the blend in $\ln\kappa$ (`:503-523`):
//!   [`get_kap_op_mono`] and [`blend_op_mono`].
//!
//! The opacity itself is `spyres_kap::op_mono::mombarg`, with `kap_lib`'s
//! process-global state.
//!
//! Where upstream reads values it never set, SPYRES returns an explicit
//! error instead (`#169`), citing the deferred issue:
//!
//! - `kap_op` when $\log T \le 3.5$ or $\ge 8$ with a positive fraction
//!   (`star/private/kap_support.f90:414`, read at `:451-466`): `#904`;
//! - `kap_op` after `call_compute_kappa_mombarg` fails inside
//!   `compute_kappa` (`kap_lib.f90:818-826`): upstream still stores
//!   `fk_old`, `logT_cntr_old` and `logRho_cntr_old`, which a later call near
//!   the cell reads, and that store is not ported: `#906`. Failures of
//!   `compute_kappa_fast` (`kap/public/kap_lib.f90:834-839`) and of the electron
//!   conduction (`kap/private/kap_eval.f90:731-781`) leave upstream's state
//!   defined, and retry like the `'hu'` path (`kap_op` is
//!   `7FF4000000000000`, `#1491`). `interpolate_kappa` sets `ierr = 0` and
//!   has no failure path (`kap/private/op_eval_mombarg.f90:1157`);
//! - cell `k > 3000` in the per-cell cache (`kap_lib.f90:36-39, 807-830`):
//!   `#905`; no `ii_min`/`jj_min` branch (`op_eval_mombarg.f90:713-731,
//!   1009-1026`): `#903` (both raised in `spyres_kap`);
//! - `kap_fracs` when the fraction is 1 (`star/private/kap_support.f90:451-456`,
//!   `micro.f90:569, 605-608`): the unset local, `7FF4000000000000`, is
//!   copied to `s% kap_frac_*` (`#907`, `#1491`).
//!
//! Ported for `op_mono_method = 'hu'` (package P3): the OP4STARS load of
//! `prepare_kap` (`star/private/micro.f90:104-109`,
//! `star/private/kap_support.f90:37-117`) and of element diffusion
//! (`star/private/diffusion.f90:192-201`), and the `'hu'` branch of `get_kap`
//! (`star/private/kap_support.f90:319-411`, with the fallback of `:446-466`).
//! The opacity is `spyres_kap::op_mono::hu`.
//!
//! Where `kap_get_op_mono` returns an `ierr` without setting `kap`, `get_kap`
//! reads the unset `kap_op` (`:459`). MESA's build initialises it to a
//! signalling NaN (`-finit-real=snan`), so `is_bad(kap_op)` returns
//! `ierr = 1`, a retry; SPYRES reproduces that for `'hu'` (`#286`,
//! deferred `#918`; the `findne` failures of `star/radiative_levitation` take
//! this path; see [`get_kap_op_mono`]). `'mombarg'` stays an explicit error
//! (`#906`).
//!
//! The `'hu'` radiative accelerations of element diffusion are
//! `crate::diffusion::procs::calc_g_rad_hu` (package P4).
//!
//! `use_op_mono_alt_get_kap` selects `op_mono_alt_get_kap` inside
//! `kap_get_op_mono` (`kap/public/kap_lib.f90:392-396`). With
//! `use_other_kap`, `'hu'` calls `s% other_kap_get_op_mono`; SPYRES installs
//! no such routine, so it reproduces upstream's default
//! `null_other_kap_get_op_mono` (`star/other/other_kap.f90:79-108`).
//!
//! Not ported: the `'mombarg'` radiative accelerations
//! (`calc_g_rad_mombarg`, `star/private/diffusion_procs.f90:1141-1150`) and
//! the `'hu'` opacity of the atmosphere (`get_kap` with `k = 0`,
//! `star/private/atm_support.f90:1263`), whose callers have no composition
//! at hand; both return [`StarError::InvalidInput`] containing
//! [`OP_MONO_NOT_PORTED`].

use std::path::Path;
use std::sync::{Mutex, PoisonError};

use spyres_chem::NuclideCatalog;
use spyres_const::LN10;
use spyres_kap::op_mono::mombarg::{maxval_masked, mixture_fk};
use spyres_kap::op_mono::{
    call_load_op_master, get_op_mono_args, kap_get_op_mono_with_alt,
    loaded_master_grid, loaded_op4stars, mombarg_state, Op4Stars, OpMonoError,
    NEL,
};
use spyres_kap::KapConfig;
use spyres_utils::is_bad;
use spyres_utils::nan::UNSET_LOCAL_REAL_64;

use crate::controls::op_mono::{
    OpMonoControls, OpMonoMethod, ENV_OP_MONO_DATA_CACHE_FILENAME,
    ENV_OP_MONO_DATA_PATH, ENV_OP_MONO_MASTER_GRID,
};
use crate::controls::StarError;
use crate::state::model::StarModel;

/// Marker carried by every "not ported" error of this module.
pub const OP_MONO_NOT_PORTED: &str = "OP mono opacity not ported yet (#2000)";

/// Data bundle with the OP4STARS 1.3 `mono` directory (`'hu'`).
pub const OP4STARS_BUNDLE: &str = "op_mono_op4stars";
/// Data bundle with the Mombarg master grid (`'mombarg'`).
pub const MASTER_GRID_BUNDLE: &str = "op_mono_master_grid";

/// The subset of `auto_diff_real_2var_order1` that `frac_op_mono` and the
/// `get_kap` blend use, with var1 $= \ln\rho$ and var2 $= \ln T$
/// (`auto_diff/private/auto_diff_real_2var_order1_module.f90`).
///
/// Each operation evaluates its value and partials with the operands in the
/// order the Fortran operator functions use, so results are bit-identical.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ad2 {
    /// `val`.
    pub val: f64,
    /// `d1val1`: derivative with respect to $\ln\rho$.
    pub d1val1: f64,
    /// `d1val2`: derivative with respect to $\ln T$.
    pub d1val2: f64,
}

impl Ad2 {
    /// `assign_from_real_dp` (`:397-403`).
    #[must_use]
    pub const fn constant(x: f64) -> Self {
        Self {
            val: x,
            d1val1: 0.0,
            d1val2: 0.0,
        }
    }

    /// `x - y` with `y` real, `sub_self_real` (`:1125-1132`).
    #[must_use]
    pub fn sub_real(self, y: f64) -> Self {
        Self {
            val: self.val - y,
            d1val1: self.d1val1,
            d1val2: self.d1val2,
        }
    }

    /// `z - x` with `z` real, `sub_real_self` (`:1134-1141`):
    /// `val = -x%val + z`.
    #[must_use]
    pub fn real_sub(z: f64, x: Self) -> Self {
        Self {
            val: -x.val + z,
            d1val1: -x.d1val1,
            d1val2: -x.d1val2,
        }
    }

    /// `x + z` or `z + x` with `z` real, `add_self_real` / `add_real_self`
    /// (`:1076-1092`): `val = x%val + z`.
    #[must_use]
    pub fn add_real(self, z: f64) -> Self {
        Self {
            val: self.val + z,
            d1val1: self.d1val1,
            d1val2: self.d1val2,
        }
    }

    /// `x + y`, `add_self` (`:1067-1074`).
    #[must_use]
    pub fn plus(self, y: Self) -> Self {
        Self {
            val: self.val + y.val,
            d1val1: self.d1val1 + y.d1val1,
            d1val2: self.d1val2 + y.d1val2,
        }
    }

    /// `x * y`, `mul_self` (`:1165-1172`):
    /// `d = x%d*y%val + x%val*y%d`.
    #[must_use]
    pub fn times(self, y: Self) -> Self {
        Self {
            val: self.val * y.val,
            d1val1: self.d1val1 * y.val + self.val * y.d1val1,
            d1val2: self.d1val2 * y.val + self.val * y.d1val2,
        }
    }

    /// `z * x` with `z` real, `mul_real_self` (`:1183-1190`):
    /// `val = x%val*z`.
    #[must_use]
    pub fn real_mul(z: f64, x: Self) -> Self {
        Self {
            val: x.val * z,
            d1val1: x.d1val1 * z,
            d1val2: x.d1val2 * z,
        }
    }

    /// `x / y` with `y` real, `div_self_real` (`:1225-1234`):
    /// `q0 = powm1(y) = 1/y`, `val = q0*x%val`.
    #[must_use]
    pub fn div_real(self, y: f64) -> Self {
        let q0 = 1.0 / y;
        Self {
            val: q0 * self.val,
            d1val1: q0 * self.d1val1,
            d1val2: q0 * self.d1val2,
        }
    }

    /// `-x`, `unary_minus_self` (`:665-671`).
    #[must_use]
    pub fn negated(self) -> Self {
        Self {
            val: -self.val,
            d1val1: -self.d1val1,
            d1val2: -self.d1val2,
        }
    }
}

/// The OP mono blend fraction $\beta(\log_{10} T)$ with its partials
/// (`frac_op_mono`, `star/private/kap_support.f90:138-201`).
///
/// $\beta = 1$ where OP mono is fully on and $0$ where it is fully off, with a
/// quintic blend of the linear ramp between the `full_on` and `full_off`
/// limits. `d1val2` is $\partial\beta/\partial\ln T$ (`log10_T% d1val2 =
/// 1d0/ln10`); `d1val1` is zero.
///
/// # Errors
/// [`StarError::InvalidInput`] when the four `*_logT_op_mono_full_*`
/// controls are out of order, where upstream calls `mesa_error`
/// (`star/private/kap_support.f90:157-165`).
pub fn frac_op_mono(c: &OpMonoControls, log_t: f64) -> Result<Ad2, StarError> {
    let high_full_off = c.high_logt_op_mono_full_off;
    let high_full_on = c.high_logt_op_mono_full_on;
    let low_full_off = c.low_logt_op_mono_full_off;
    let low_full_on = c.low_logt_op_mono_full_on;

    if high_full_off < high_full_on
        || high_full_on < low_full_on
        || low_full_on < low_full_off
    {
        return Err(StarError::InvalidInput(format!(
            "OP mono controls must satisfy high_logT_op_mono_full_off >= \
             high_logT_op_mono_full_on >= low_logT_op_mono_full_on >= \
             low_logT_op_mono_full_off; got {high_full_off}, {high_full_on}, \
             {low_full_on}, {low_full_off} (fraction_of_op_mono, \
             star/private/kap_support.f90:157-165)"
        )));
    }

    // `:167-170`: OP mono is ignored if either high limit is not positive.
    if high_full_off <= 0.0 || high_full_on <= 0.0 {
        return Ok(Ad2::constant(0.0));
    }

    // `:172-174`.
    let log10_t = Ad2 {
        val: log_t,
        d1val1: 0.0,
        d1val2: 1.0 / LN10,
    };

    // `alfa` is the fraction of standard opacity
    // (`star/private/kap_support.f90:176-194`). `log10_T` is an auto_diff
    // value upstream, so each division is `div_self_real`, `q0*x` with
    // `q0 = powm1(y) = 1/y` (`auto_diff_real_2var_order1_module.f90:1225-1234`;
    // [`Ad2::div_real`]); its value is bit-identical to `x * (1/y)`.
    let alfa = if log10_t.val >= high_full_off || log10_t.val <= low_full_off {
        Ad2::constant(1.0)
    } else if log10_t.val <= high_full_on && log10_t.val >= low_full_on {
        Ad2::constant(0.0)
    } else if log10_t.val > high_full_on {
        if high_full_off - high_full_on > 1.0e-10 {
            log10_t
                .sub_real(high_full_on)
                .div_real(high_full_off - high_full_on)
        } else {
            Ad2::constant(1.0)
        }
    } else if low_full_on - low_full_off > 1.0e-10 {
        log10_t
            .sub_real(low_full_on)
            .div_real(low_full_off - low_full_on)
    } else {
        Ad2::constant(1.0)
    };

    // `:196-199`: `alfa = -alfa*alfa*alfa*(-10d0 + alfa*(15d0 - 6d0*alfa))`,
    // i.e. `-(((alfa*alfa)*alfa)*(...))`, then `beta = 1d0 - alfa`.
    let inner = alfa
        .times(Ad2::real_sub(15.0, Ad2::real_mul(6.0, alfa)))
        .add_real(-10.0);
    let alfa = alfa.times(alfa).times(alfa).times(inner).negated();
    Ok(Ad2::real_sub(1.0, alfa))
}

/// Blend fraction `get_kap` uses for cell `k` (1-based, `0` for the
/// atmosphere) at $\log_{10} T$ (`star/private/kap_support.f90:309-313`):
/// `'mombarg'` is never used for `k < 2`.
///
/// # Errors
/// As [`frac_op_mono`].
pub fn op_mono_beta_for_cell(
    c: &OpMonoControls,
    k: usize,
    log_t: f64,
) -> Result<Ad2, StarError> {
    if c.is_mombarg() && k < 2 {
        return Ok(Ad2::constant(0.0));
    }
    frac_op_mono(c, log_t)
}

/// `fraction_of_op_mono(s, k)` (`star/private/kap_support.f90:120-135`):
/// the value of the blend fraction of cell `k` (1-based), from
/// `frac_op_mono(s, s% lnd(k)/ln10, s% lnT(k)/ln10)`.
///
/// For `op_mono_method = 'mombarg'` and `k < 2` upstream sets `beta = 0d0`
/// and then overwrites it with `frac% val`, where the `auto_diff` local
/// `frac` was never assigned (`:128-133`). A derived-type component is not
/// initialised by `-finit-real=snan`, so there is no defined value to
/// reproduce and SPYRES returns an explicit error (`#169`, deferred
/// `#1687`).
///
/// # Errors
/// As [`frac_op_mono`], and [`StarError::InvalidInput`] for the unset read
/// above.
pub fn fraction_of_op_mono(
    model: &StarModel,
    k: usize,
) -> Result<f64, StarError> {
    let c = &model.controls.op_mono;
    if c.is_mombarg() && k < 2 {
        return Err(StarError::InvalidInput(format!(
            "fraction_of_op_mono at cell {k}: op_mono_method = 'mombarg' \
             with k < 2 returns frac% val of the auto_diff local frac, \
             which upstream never sets (star/private/kap_support.f90:128-133, \
             #169, #1687)"
        )));
    }
    Ok(frac_op_mono(c, model.ln_t[k - 1] / LN10)?.val)
}

/// The OP mono branch of `get_kap` for a caller that has no composition at
/// hand, the atmosphere (`k = 0`, `star/private/atm_support.f90:1263`)
/// (`star/private/kap_support.f90:309-444`).
///
/// Returns `Ok(())` when the blend fraction is zero, so the standard opacity
/// applies alone; this is always so for `'mombarg'` at `k < 2`.
///
/// # Errors
/// [`StarError::InvalidInput`] when the fraction is `NaN` (`#1858`,
/// where upstream reads unset `lnkap_op` in the blend) or positive (`'hu'` is
/// not ported, and a `'mombarg'` cell `k >= 2` must go through
/// [`get_kap_op_mono`]).
pub fn check_get_kap_op_mono(
    c: &OpMonoControls,
    k: usize,
    log_t: f64,
) -> Result<(), StarError> {
    let beta = op_mono_beta_for_cell(c, k, log_t)?.val;
    if beta.is_nan() {
        return Err(StarError::InvalidInput(format!(
            "get_kap at cell {k}, logT = {log_t}: OP mono blend fraction \
             is NaN; upstream skips beta > 0, fails beta == 0, and reads \
             unset lnkap_op in the blend (star/private/kap_support.f90:317, \
             506-523, #1858)"
        )));
    }
    if beta > 0.0 {
        let method = c.method()?;
        let call = match method {
            OpMonoMethod::Hu => {
                "kap_get_op_mono (star/private/kap_support.f90:319-411), which \
                 needs the cell composition (s% xa(:,1), atm_support.f90:1263)"
            }
            OpMonoMethod::Mombarg => {
                "call_compute_kappa_mombarg (star/private/kap_support.f90:413-441), \
                 which needs the cell composition"
            }
        };
        return Err(not_ported(&format!(
            "get_kap at cell {k}, logT = {log_t}: op_mono_method = '{}' \
             blends OP mono with fraction {beta} through {call}",
            method.as_str()
        )));
    }
    Ok(())
}

/// One cell's inputs to the OP mono part of `get_kap`.
#[derive(Debug, Clone, Copy)]
pub struct OpMonoCell<'a> {
    /// Cell `k`, 1-based (`0` for the atmosphere).
    pub k: usize,
    /// $\log_{10}\rho$.
    pub log_rho: f64,
    /// $\log_{10} T$.
    pub log_t: f64,
    /// Mean ionic charge, for electron conduction.
    pub zbar: f64,
    /// Mass fractions `xa(1:species)` of the cell.
    pub xa: &'a [f64],
    /// `(chem_isos% name, chem_isos% W)` of each species.
    pub species: &'a [(&'a str, f64)],
    /// `(chem_isos% Z, chem_isos% Z_plus_N)` of each species (`'hu'`).
    pub z_and_a: &'a [(i32, i32)],
    /// `s% op_mono_factors(1:species)` (`'hu'`).
    pub factors: &'a [f64],
    /// `use_other_kap`, which makes `'hu'` call `other_kap_get_op_mono`
    /// (`star/private/kap_support.f90:392-397`).
    pub use_other_kap: bool,
}

/// What the OP mono part of `get_kap` leaves for the rest of it
/// (`star/private/kap_support.f90:309-466`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum OpMonoKap {
    /// $\beta = 0$, or the `ierr` fallback (`:446-450`): the standard
    /// opacity alone.
    Standard,
    /// $\beta = 1$: the OP mono opacity alone; `get_kap` returns before the
    /// standard opacity and leaves `kap_fracs` unset (`:451-456`).
    OpMono {
        /// $\kappa$.
        kap: f64,
        /// $\partial\ln\kappa/\partial\ln\rho$.
        dlnkap_dlnd: f64,
        /// $\partial\ln\kappa/\partial\ln T$.
        dlnkap_dlnt: f64,
    },
    /// $0 < \beta < 1$: blend with the standard opacity in $\ln\kappa$
    /// ([`blend_op_mono`]).
    Blend {
        /// $\beta$ with its partials.
        beta: Ad2,
        /// `lnkap_op`: $\ln\kappa_{\mathrm{OP}}$ with its partials.
        lnkap_op: Ad2,
    },
}

/// The OP mono part of `get_kap` for one cell, after the
/// `use_simple_es_for_kap` return (`star/private/kap_support.f90:309-466`).
///
/// # Errors
/// - [`StarError::InvalidInput`] for out-of-order controls, when blend
///   fraction $\beta$ is `NaN` (`#1858`, where upstream skips
///   $\beta > 0$ and $\beta = 0$ and reads unset `lnkap_op` in the blend,
///   `star/private/kap_support.f90:317, 506-523`), for `'hu'`
///   (not ported), and wherever upstream reads values it never set
///   (`#169`): `kap_op` when $\log T \le 3.5$ or $\ge 8$ with
///   $\beta > 0$ (`:414`, `#904`), and `kap_op` after
///   cell `k > 3000` (`#905`) and an unset `ii_min`/`jj_min` (`#903`).
///   When `logT` is outside `3.5 < logT < 8` the `kap_op` read is
///   preceded by `if (ierr /= 0)` on the integer `ierr`, which
///   `get_kap` never sets on that path (`:447`, `#904`).
/// - [`StarError::MicrophysicsError`] where upstream returns `ierr = 1`
///   for a bad or non-positive `kap_op` (`:458-466`), which leads to a retry.
pub fn get_kap_op_mono(
    c: &OpMonoControls,
    kap_cfg: &KapConfig,
    cell: &OpMonoCell<'_>,
) -> Result<OpMonoKap, StarError> {
    get_kap_op_mono_with_hook(c, kap_cfg, cell, None)
}

/// [`get_kap_op_mono`] with an optional `other_kap_get_op_mono` hook
/// (`star/private/kap_support.f90:392-397`).
pub fn get_kap_op_mono_with_hook(
    c: &OpMonoControls,
    kap_cfg: &KapConfig,
    cell: &OpMonoCell<'_>,
    other_hook: Option<&crate::micro::other_hooks::OtherKapGetOpMonoHandle>,
) -> Result<OpMonoKap, StarError> {
    let k = cell.k;
    let log_t = cell.log_t;
    let beta = op_mono_beta_for_cell(c, k, log_t)?;
    if beta.val.is_nan() {
        return Err(StarError::InvalidInput(format!(
            "get_kap at cell {k}, logT = {log_t}: OP mono blend fraction \
             is NaN; upstream skips beta > 0, fails beta == 0, and reads \
             unset lnkap_op in the blend (star/private/kap_support.f90:317, \
             506-523, #1858)"
        )));
    }
    if beta.val <= 0.0 {
        return Ok(OpMonoKap::Standard);
    }
    match c.method()? {
        OpMonoMethod::Hu => get_kap_op_mono_hu(c, kap_cfg, cell, beta, other_hook),
        OpMonoMethod::Mombarg => {
            // `:414`: only `3.5 < logT < 8` sets `kap_op`; outside it
            // upstream reads `kap_op` unset (#169, #904).
            if !(log_t > 3.5 && log_t < 8.0) {
                return Err(StarError::InvalidInput(format!(
                    "get_kap at cell {k}: op_mono_method = 'mombarg' with \
                     OP mono fraction {} at logT = {log_t}, outside 3.5 < logT \
                     < 8, where upstream leaves kap_op unset and then reads it \
                     (star/private/kap_support.f90:414-466, #169, \
                     #904)",
                    beta.val
                )));
            }
            // `:415-434`.
            let fk = mixture_fk(
                cell.species
                    .iter()
                    .zip(cell.xa)
                    .map(|(&(name, w), &x)| (name, w, x)),
            );
            // #169, #910: upstream would read the unassociated
            // `sig` pointer.
            let grid = loaded_master_grid().ok_or_else(|| {
                StarError::InvalidInput(format!(
                    "get_kap at cell {k}: call_compute_kappa_mombarg \
                     (star/private/kap_support.f90:435-438) before the \
                     Mombarg master grid was loaded (#169, #910)"
                ))
            })?;
            let res = match mombarg_state().call_compute_kappa_mombarg(
                &grid,
                kap_cfg,
                k,
                &fk,
                log_t,
                cell.log_rho,
                cell.zbar,
            ) {
                Ok(r) => r,
                Err(e) => {
                    return mombarg_failure(k, log_t, cell.log_rho, beta, e);
                }
            };
            op_mono_tail(
                k,
                log_t,
                cell.log_rho,
                beta,
                res.ierr,
                res.kap,
                res.dlnkap_dlnrho,
                res.dlnkap_dlnt,
            )
        }
    }
}

/// The `'hu'` branch of `get_kap` (`star/private/kap_support.f90:319-411`)
/// and its fallback (`:446-473`), for a cell with blend fraction `beta > 0`.
///
/// `ierr` handling, as upstream:
/// - `get_op_mono_args` failing returns its `ierr` from `get_kap` (`:323-326`)
///   after printing "error in get_op_mono_args": a
///   [`StarError::MicrophysicsError`], so a retry.
/// - `kap_get_op_mono` failing sets `beta = 0` (`:447-451`), but `get_kap`
///   still tests `kap_op` (`:459-467`). When `combine_rad_with_conduction`
///   failed, `kap_op` holds its bad value or a good one (only a partial was
///   bad), and the test passes or fails on it. When the OP evaluation itself
///   failed (`findne`'s density range, `ierr = 101`, and the other
///   `eval_op_ev` codes), `kap_op` is the local upstream never set. MESA's
///   build (`-finit-real=snan`, `utils/makefile_header`) makes it a
///   signalling NaN on every call, so `is_bad(kap_op)` gives `ierr = 1`.
///   SPYRES returns that `ierr = 1` (a retry), the value the reference
///   build reads (measured by the `get_kap` oracle in
///   `benchmarks/fortran_mesa/op_mono_hu_kap/`); this is an exception to
///   `#169` for the `'hu'` path (`#286`, deferred `#918`).
///   `star/radiative_levitation` reaches it 51 times in MESA's run.
///   The `'mombarg'` failures (`#906`) go through the same upstream block
///   (`:447-461`); those whose upstream state is defined (the fast branch
///   and the electron conduction, not the `compute_kappa` branch, `#906`)
///   return the same retry (`#1491`).
fn get_kap_op_mono_hu(
    c: &OpMonoControls,
    kap_cfg: &KapConfig,
    cell: &OpMonoCell<'_>,
    beta: Ad2,
    other_hook: Option<&crate::micro::other_hooks::OtherKapGetOpMonoHandle>,
) -> Result<OpMonoKap, StarError> {
    let k = cell.k;
    let log_t = cell.log_t;
    let (z, a): (Vec<i32>, Vec<i32>) = cell.z_and_a.iter().copied().unzip();
    // `:320-326`.
    let args = get_op_mono_args(
        cell.xa,
        c.op_mono_min_x_to_include,
        &z,
        &a,
        cell.factors,
    )
    .map_err(|e| match e {
        OpMonoError::Ierr(ierr, msg) => {
            println!(
                " error in get_op_mono_args, ierr = {}",
                spyres_kap::op_mono::fortran_write::int(ierr)
            );
            StarError::MicrophysicsError(format!(
                "get_kap at cell {k}: get_op_mono_args returned ierr = {ierr} \
                 ({msg}; star/private/kap_support.f90:320-326)"
            ))
        }
        other => {
            StarError::InvalidInput(format!("get_kap at cell {k}: {other}"))
        }
    })?;
    // `:328-383`: the per-thread work arrays, or a local allocation after
    // loading the data; either way the OP4STARS data are loaded.
    let data = match loaded_op4stars() {
        Some(d) => d,
        None => load_op_mono_data(
            c,
            "get_kap (star/private/kap_support.f90:364-370)",
        )?,
    };
    if cell.use_other_kap {
        // `:392-397`: `s% other_kap_get_op_mono`.
        if let Some(hook) = other_hook {
            let hook_args = crate::micro::other_hooks::OtherKapGetOpMonoArgs {
                zbar: cell.zbar,
                log10_rho: cell.log_rho,
                log10_t: log_t,
                use_op_mono_alt_get_kap: c.use_op_mono_alt_get_kap,
                nel: args.nel,
                izzp: &args.izzp,
                fap: &args.fap,
                fac: &args.fac,
                screening: true,
            };
            let out = hook.0.call(&hook_args);
            return op_mono_tail(
                k,
                log_t,
                cell.log_rho,
                beta,
                out.ierr,
                out.kap,
                out.dlnkap_dlnrho,
                out.dlnkap_dlnt,
            );
        }
        return op_mono_tail(k, log_t, cell.log_rho, beta, -1, 0.0, 0.0, 0.0);
    }
    // `:391, 399-403`: `kap_get_op_mono`, which calls `op_mono_alt_get_kap`
    // when `use_op_mono_alt_get_kap` is set (`kap/public/kap_lib.f90:392-396`).
    let res = kap_get_op_mono_with_alt(
        &data,
        kap_cfg,
        cell.zbar,
        cell.log_rho,
        log_t,
        c.use_op_mono_alt_get_kap,
        &args,
        true,
    );
    let (kap_op, dlnkap_op_dlnrho, dlnkap_op_dlnt, ierr) = match res {
        Ok(r) => (r.kap, r.dlnkap_dlnrho, r.dlnkap_dlnt, r.ierr),
        Err(OpMonoError::Ierr(ierr, msg)) => {
            // `:447-461`: `kap_op` unset, a NaN in MESA's build, so
            // `is_bad(kap_op)` returns `ierr = 1` (see the function docs).
            return Err(StarError::MicrophysicsError(format!(
                "get_kap: OP mono opacity at cell {k} (logT = {log_t}, \
                 logRho = {}): kap_get_op_mono returned ierr = {ierr} ({msg}) \
                 without setting kap_op, which MESA's -finit-real=snan build \
                 leaves a NaN, so is_bad(kap_op) gives ierr = 1 \
                 (star/private/kap_support.f90:446-461; #286, #918)",
                cell.log_rho
            )));
        }
        Err(e) => {
            return Err(StarError::InvalidInput(format!(
                "get_kap at cell {k}: kap_get_op_mono: {e}"
            )));
        }
    };
    op_mono_tail(
        k,
        log_t,
        cell.log_rho,
        beta,
        ierr,
        kap_op,
        dlnkap_op_dlnrho,
        dlnkap_op_dlnt,
    )
}

/// `star/private/kap_support.f90:446-473`, after the OP mono call returned
/// with `kap_op` set: the `ierr` fallback, the `beta = 1` return, the
/// `kap_op` tests and the packing of `lnkap_op`.
#[allow(clippy::too_many_arguments)]
fn op_mono_tail(
    k: usize,
    log_t: f64,
    log_rho: f64,
    mut beta: Ad2,
    ierr: i32,
    kap_op: f64,
    dlnkap_op_dlnrho: f64,
    dlnkap_op_dlnt: f64,
) -> Result<OpMonoKap, StarError> {
    if ierr != 0 {
        // `:447-451`: fall back to the standard opacity.
        beta = Ad2::constant(0.0);
    } else if beta.val == 1.0 {
        return Ok(OpMonoKap::OpMono {
            kap: kap_op,
            dlnkap_dlnd: dlnkap_op_dlnrho,
            dlnkap_dlnt: dlnkap_op_dlnt,
        });
    }
    // `:459-467`.
    if is_bad(kap_op) || kap_op <= 0.0 {
        return Err(StarError::MicrophysicsError(format!(
            "get_kap: OP mono opacity kap_op = {kap_op} at cell {k} \
             (logT = {log_t}, logRho = {log_rho}), ierr = 1 \
             (star/private/kap_support.f90:458-466)"
        )));
    }
    if beta.val == 0.0 {
        return Ok(OpMonoKap::Standard);
    }
    // `:469-471`.
    let lnkap_op = Ad2 {
        val: spyres_math::log(kap_op),
        d1val1: dlnkap_op_dlnrho,
        d1val2: dlnkap_op_dlnt,
    };
    Ok(OpMonoKap::Blend { beta, lnkap_op })
}

/// The blend of the standard opacity with OP mono in $\ln\kappa$
/// (`star/private/kap_support.f90:503-523`):
/// `lnkap = (1d0-beta)*lnkap + beta*lnkap_op`, `kap = exp(lnkap% val)`.
///
/// Returns `(kap, dlnkap_dlnd, dlnkap_dlnT)`.
#[must_use]
pub fn blend_op_mono(
    beta: Ad2,
    lnkap_op: Ad2,
    kap: f64,
    dlnkap_dlnd: f64,
    dlnkap_dlnt: f64,
) -> (f64, f64, f64) {
    let lnkap = Ad2 {
        val: spyres_math::log(kap),
        d1val1: dlnkap_dlnd,
        d1val2: dlnkap_dlnt,
    };
    let lnkap = Ad2::real_sub(1.0, beta)
        .times(lnkap)
        .plus(beta.times(lnkap_op));
    (spyres_math::exp(lnkap.val), lnkap.d1val1, lnkap.d1val2)
}

/// `get_kap` after `call_compute_kappa_mombarg` failed: an
/// [`OpMonoError::Ierr`] is the retry of [`mombarg_ierr_retry`], and any
/// other error (a failed `compute_kappa`, `#906`; `#903`, `#905`, `#910`;
/// a stop) is the explicit error of [`mombarg_error`].
fn mombarg_failure(
    k: usize,
    log_t: f64,
    log_rho: f64,
    beta: Ad2,
    e: OpMonoError,
) -> Result<OpMonoKap, StarError> {
    match e {
        OpMonoError::Ierr(ierr, _) => {
            mombarg_ierr_retry(k, log_t, log_rho, beta, ierr)
        }
        other => Err(mombarg_error(k, &other)),
    }
}

/// `get_kap` after `call_compute_kappa_mombarg` returned `ierr /= 0` with
/// upstream's state fully defined (the `compute_kappa_fast` branch,
/// `kap/public/kap_lib.f90:834-839`, and the electron conduction; `interpolate_kappa`
/// cannot fail, and a `compute_kappa` failure is an explicit error, `#906`).
/// The call did not set `kap_op` or its partials, locals that
/// `-finit-real=snan` leaves `7FF4000000000000` (`star/private/kap_support.f90:446-466`,
/// `#1491`): `ierr /= 0` zeroes `beta`, then `is_bad(kap_op)` gives
/// `ierr = 1`, a retry.
fn mombarg_ierr_retry(
    k: usize,
    log_t: f64,
    log_rho: f64,
    beta: Ad2,
    ierr: i32,
) -> Result<OpMonoKap, StarError> {
    let unset = f64::from_bits(UNSET_LOCAL_REAL_64);
    op_mono_tail(k, log_t, log_rho, beta, ierr, unset, unset, unset)
}

/// A Mombarg failure that `get_kap` does not retry; the kap-level message
/// names its issue (#903, #905, #906, #910) or #286.
fn mombarg_error(k: usize, e: &OpMonoError) -> StarError {
    StarError::InvalidInput(format!("get_kap at cell {k}: {e}"))
}

/// The `kap_fracs` of a cell for which `get_kap` returns before setting
/// them, because the OP mono fraction is 1
/// (`star/private/kap_support.f90:451-456`). They are the local
/// `kap_fracs` of `do_kap_for_cell` (`micro.f90:569`), which
/// `-finit-real=snan` leaves `7FF4000000000000`, and `:605-608` copies
/// them to `s% kap_frac_*` (`#907`, `#1491`).
#[must_use]
pub const fn kap_fracs_unset() -> [f64; 4] {
    [f64::from_bits(UNSET_LOCAL_REAL_64); 4]
}

/// `(name, W)` of each species of `chem_id`, from the nuclide catalog.
///
/// # Errors
/// [`StarError::InvalidInput`] for an unknown `chem_id`.
pub fn species_names_and_weights(
    chem_id: &[usize],
) -> Result<Vec<(&'static str, f64)>, StarError> {
    let catalog = NuclideCatalog::builtin_ref();
    chem_id
        .iter()
        .map(|&cid| {
            catalog
                .get_by_id(cid)
                .map(|e| (e.name.as_str(), e.w))
                .ok_or_else(|| {
                    StarError::InvalidInput(format!("unknown chem_id {cid}"))
                })
        })
        .collect()
}

/// `(chem_isos% Z, chem_isos% Z_plus_N)` of each species of `chem_id`, from
/// the nuclide catalog (`kap/public/kap_lib.f90:642, 663`).
///
/// # Errors
/// [`StarError::InvalidInput`] for an unknown `chem_id`.
pub fn species_z_and_a(
    chem_id: &[usize],
) -> Result<Vec<(i32, i32)>, StarError> {
    let catalog = NuclideCatalog::builtin_ref();
    chem_id
        .iter()
        .map(|&cid| {
            let e = catalog.get_by_id(cid).ok_or_else(|| {
                StarError::InvalidInput(format!("unknown chem_id {cid}"))
            })?;
            let z = i32::try_from(e.z).map_err(|_| {
                StarError::InvalidInput(format!("chem_id {cid}: Z = {}", e.z))
            })?;
            let a = i32::try_from(e.z_plus_n).map_err(|_| {
                StarError::InvalidInput(format!(
                    "chem_id {cid}: Z_plus_N = {}",
                    e.z_plus_n
                ))
            })?;
            Ok((z, a))
        })
        .collect()
}

/// Whether OP mono can take part in the opacities: a `'mombarg'` grid setup
/// in `set_micro_vars`, or a blend fraction that can be positive. Upstream
/// evaluates these with side effects on process-global state (the kappa grid
/// and the per-cell cache), so SPYRES's microphysics cache must not stand
/// in for an evaluation.
#[must_use]
pub fn op_mono_may_be_active(c: &OpMonoControls) -> bool {
    (c.is_mombarg()
        && c.high_logt_op_mono_full_on - c.low_logt_op_mono_full_on > 0.0)
        // The negation of frac_op_mono's early return
        // (`star/private/kap_support.f90:167-170`), so a NaN limit, which
        // passes that return upstream, also counts as possibly active.
        || !(c.high_logt_op_mono_full_off <= 0.0
            || c.high_logt_op_mono_full_on <= 0.0)
}

/// `initialize_kap_grid` and `fk_pcg_old` of `star/private/micro.f90:38-39`,
/// process-global as upstream.
#[derive(Debug)]
struct MicroGridState {
    initialize_kap_grid: bool,
    fk_pcg_old: [f64; NEL],
}

static MICRO_GRID: Mutex<MicroGridState> = Mutex::new(MicroGridState {
    initialize_kap_grid: true,
    fk_pcg_old: [0.0; NEL],
});

/// OP mono setup of `set_micro_vars` before the opacities
/// (`star/private/micro.f90:104-149`).
///
/// - `'hu'`: `prepare_kap` → `setup_for_op_mono(check_if_need = .true.)`
///   (`star/private/kap_support.f90:37-117`) loads the OP4STARS data when the
///   controls enable OP mono and some cell has a positive blend fraction.
/// - `'mombarg'`: when `high_logT_op_mono_full_on - low_logT_op_mono_full_on
///   > 0`, the first call loads the master grid and computes the kappa grid
///   for the centre composition (`micro.f90:110-149`).
///
/// The per-thread work arrays `setup_for_op_mono` allocates
/// (`star/private/kap_support.f90:91-115`) have no counterpart: SPYRES's
/// `'hu'` opacity uses per-call arrays, and every call writes all it reads
/// (`spyres_kap::op_mono::hu`).
///
/// # Errors
/// [`StarError::InvalidInput`] when upstream would load OP mono data here and
/// they are absent (naming the missing control, environment variable and
/// bundle) or fail to load.
pub fn prepare_op_mono(model: &StarModel) -> Result<(), StarError> {
    let c = &model.controls.op_mono;
    if c.is_hu() {
        // `star/private/micro.f90:106-109`.
        prepare_kap(model)
    } else if c.is_mombarg() {
        if c.high_logt_op_mono_full_on - c.low_logt_op_mono_full_on > 0.0 {
            prepare_mombarg_grid(model)
        } else {
            Ok(())
        }
    } else {
        // `star/private/micro.f90:106-150`: unknown `op_mono_method` skips
        // OP mono setup here and fails only if `get_kap` reaches dispatch.
        Ok(())
    }
}

/// `prepare_kap` (`star/private/kap_support.f90:37-48`):
/// `setup_for_op_mono(s, .true., ierr)`.
///
/// # Errors
/// As [`setup_for_op_mono`].
pub fn prepare_kap(model: &StarModel) -> Result<(), StarError> {
    setup_for_op_mono(model, true)
}

/// `setup_for_op_mono` (`star/private/kap_support.f90:51-117`).
///
/// Returns at once when the OP mono data are already set up
/// (`s% op_mono_n > 0`, `:66`); SPYRES keeps the loaded OP4STARS data
/// process-wide, so that is [`loaded_op4stars`]. With `check_if_need`, it
/// returns when the controls switch OP mono off (`:68-70`) or no cell has a
/// positive [`fraction_of_op_mono`] (`:71-79`), and otherwise loads the data
/// (`:81-87`).
///
/// The per-thread work arrays upstream allocates next (`:89-115`) have no
/// counterpart: SPYRES's `'hu'` opacity uses per-call arrays, and every call
/// writes all it reads (`spyres_kap::op_mono::hu`).
///
/// # Errors
/// As [`fraction_of_op_mono`], and [`StarError::InvalidInput`] when the data
/// are absent or fail to load.
pub fn setup_for_op_mono(
    model: &StarModel,
    check_if_need: bool,
) -> Result<(), StarError> {
    if loaded_op4stars().is_some() {
        return Ok(());
    }
    let c = &model.controls.op_mono;
    if check_if_need {
        if c.high_logt_op_mono_full_off < 0.0
            || c.low_logt_op_mono_full_off > 99.0
        {
            return Ok(());
        }
        let mut need_op = false;
        for k in 1..=model.nz {
            if fraction_of_op_mono(model, k)? > 0.0 {
                need_op = true;
                break;
            }
        }
        if !need_op {
            return Ok(());
        }
    }
    load_op_mono_data(
        c,
        "setup_for_op_mono (star/private/kap_support.f90:81-87)",
    )
    .map(|_| ())
}

/// The Mombarg grid setup of `set_micro_vars`
/// (`star/private/micro.f90:110-148`): `fk(17)` from the centre composition
/// `xa(:, nz)`, then on the first call the master-grid load and the kappa
/// grid for the initial mixture, and later a new grid whenever
/// `delta = MAXVAL(ABS(fk - fk_pcg_old)/fk_pcg_old) > 1d-4`.
///
/// `MAXVAL` skips the `NaN` of absent species (`0/0`) and is `NaN` only when
/// every entry is; `NaN > 1d-4` is false.
fn prepare_mombarg_grid(model: &StarModel) -> Result<(), StarError> {
    let c = &model.controls.op_mono;
    let nz = model.nz;
    let species = model.species;
    if nz == 0 {
        return Ok(());
    }
    let names = species_names_and_weights(&model.chem_id)?;
    let xa_c = &model.xa[(nz - 1) * species..nz * species];
    let fk =
        mixture_fk(names.iter().zip(xa_c).map(|(&(name, w), &x)| (name, w, x)));
    let mut st = MICRO_GRID.lock().unwrap_or_else(PoisonError::into_inner);
    let mut ratios = [0.0_f64; NEL];
    for (r, (&f, &old)) in ratios.iter_mut().zip(fk.iter().zip(&st.fk_pcg_old))
    {
        *r = (f - old).abs() / old;
    }
    let delta = maxval_masked(&ratios, &[true; NEL]);

    if st.initialize_kap_grid {
        let grid = load_op_master(
            c,
            "the kappa grid setup (star/private/micro.f90:136-141)",
        )?;
        println!(" Computing kappa grid for initial mixture.");
        mombarg_state()
            .call_compute_kappa_grid_mombarg(&grid, &fk)
            .map_err(|e| grid_error(&e))?;
        st.fk_pcg_old = fk;
        st.initialize_kap_grid = false;
    } else if delta > 1.0e-4 {
        println!(" Computing kappa grid for core mixture.");
        println!("   {delta:.16E}");
        let grid = loaded_master_grid().ok_or_else(|| {
            StarError::InvalidInput(String::from(
                "Mombarg kappa grid recompute (star/private/micro.f90:142-148) \
                 without a loaded master grid (#286)",
            ))
        })?;
        mombarg_state()
            .call_compute_kappa_grid_mombarg(&grid, &fk)
            .map_err(|e| grid_error(&e))?;
        st.fk_pcg_old = fk;
    }
    Ok(())
}

fn grid_error(e: &OpMonoError) -> StarError {
    StarError::InvalidInput(format!(
        "call_compute_kappa_grid_mombarg (kap/public/kap_lib.f90:854-866): \
         {e} (#286)"
    ))
}

/// The OP4STARS load of element diffusion
/// (`star/private/diffusion.f90:192-201`): `'hu'` loads the data when the
/// surface cell is at or below `diffusion_max_T_for_radaccel`.
///
/// # Errors
/// [`StarError::InvalidInput`] when the condition holds and the data are
/// absent (naming the missing control, environment variable and bundle) or
/// fail to load.
pub fn check_diffusion_op_mono_load(
    c: &OpMonoControls,
    t_surface: f64,
    max_t_for_radaccel: f64,
) -> Result<(), StarError> {
    if t_surface <= max_t_for_radaccel && c.is_hu() {
        return load_op_mono_data(
            c,
            "do_solve_diffusion (star/private/diffusion.f90:192-201)",
        )
        .map(|_| ());
    }
    Ok(())
}

/// The radiative-acceleration dispatch of `setup_struct_info`
/// (`star/private/diffusion_procs.f90:1141-1163`), reached with
/// `kmax_rad_accel` cells below `diffusion_max_T_for_radaccel`.
///
/// # Errors
/// Always [`StarError::InvalidInput`] with [`OP_MONO_NOT_PORTED`]; used for
/// `calc_g_rad_mombarg`, which is not ported (`calc_g_rad_hu` is
/// `crate::diffusion::procs::calc_g_rad_hu`).
pub fn calc_g_rad_not_ported(
    c: &OpMonoControls,
    kmax_rad_accel: usize,
) -> StarError {
    let routine = match c.method() {
        Ok(OpMonoMethod::Mombarg) => "calc_g_rad_mombarg",
        Ok(OpMonoMethod::Hu) => "calc_g_rad_hu",
        Err(err) => return err,
    };
    not_ported(&format!(
        "radiative accelerations for diffusion through {routine} \
         (star/private/diffusion_procs.f90:1141-1163, kmax_rad_accel = \
         {kmax_rad_accel}); set diffusion_max_T_for_radaccel = 0 to disable \
         radiative levitation"
    ))
}

/// `load_op_mono_data` -> `op_dload` (`kap/public/kap_lib.f90:420-430`,
/// `kap/private/op_load.f:33-394`), through the load-once guard of
/// [`spyres_kap::op_mono::load_op_mono_data_with_cache`] (`#1207`, `#286`).
///
/// Upstream reads `op_mono_data_cache_filename` when it can open it
/// (`kap/private/op_load.f:96-99, 342-394`), and otherwise opens
/// `<op_mono_data_path>/m01.index`, failing with `ierr = -1` when it cannot
/// (`:136-141`), and writes the binary cache if `op_mono_data_cache_filename`
/// is non-blank (`:101-118`). Prints `op_dload`'s diagnostic lines (`:130`,
/// `:347`) to standard output when loading.
///
/// The `kap_is_initialized` test of `load_op_mono_data` (`:425-428`) always
/// passes in a star run (`star_init` calls `kap_init`) and is not mirrored.
///
/// # Errors
/// [`StarError::InvalidInput`] naming the control, environment variable and
/// bundle when neither cache nor data are readable, or with the loader's error.
fn load_op_mono_data(
    c: &OpMonoControls,
    site: &str,
) -> Result<std::sync::Arc<Op4Stars>, StarError> {
    if let Some(d) = loaded_op4stars() {
        return Ok(d);
    }
    let cache = c.op_mono_data_cache_filename.trim_end();
    let cache_path = (!cache.is_empty()).then(|| Path::new(cache));
    let cache_readable =
        cache_path.is_some_and(|p| std::fs::File::open(p).is_ok());
    let path = c.op_mono_data_path.trim_end();
    let index = format!("{path}/m01.index");
    if !cache_readable
        && (path.is_empty() || std::fs::File::open(&index).is_err())
    {
        let what = if path.is_empty() {
            format!(
                "op_mono_data_path is blank and ${ENV_OP_MONO_DATA_PATH} \
                 is unset"
            )
        } else {
            format!("cannot open '{index}'")
        };
        let cache_note = if cache.is_empty() {
            String::new()
        } else {
            format!(
                "; cache op_mono_data_cache_filename = '{cache}' is not \
                 readable"
            )
        };
        return Err(StarError::InvalidInput(format!(
            "{site}: OP mono data for op_mono_method = 'hu' is missing: \
             {what}{cache_note} (op_dload, kap/private/op_load.f:96-141). \
             Set &controls::op_mono_data_path, or leave it blank and set \
             ${ENV_OP_MONO_DATA_PATH} (and optionally \
             ${ENV_OP_MONO_DATA_CACHE_FILENAME}), to the OP4STARS_1.3/mono \
             directory of the '{OP4STARS_BUNDLE}' data bundle \
             (spyres data fetch --bundle {OP4STARS_BUNDLE})"
        )));
    }
    if cache_readable {
        println!("reading OP cache file {cache}");
    } else {
        println!(" loading OP mono data...");
    }
    let d = spyres_kap::op_mono::load_op_mono_data_with_cache(
        Path::new(path),
        cache_path,
    )
    .map_err(|e| {
        println!(" error while loading OP data, ierr = {}", ierr_of(&e));
        StarError::InvalidInput(format!(
            "{site}: load_op_mono_data (kap/public/kap_lib.f90:420-430) \
             failed for '{path}': {e}"
        ))
    })?;
    if !cache_readable {
        println!(" done loading OP mono data");
    }
    Ok(d)
}

/// The list-directed `ierr` upstream prints for a loader failure
/// (`star/private/kap_support.f90:84-86`).
fn ierr_of(e: &OpMonoError) -> String {
    let code = match e {
        OpMonoError::Ierr(code, _) => *code,
        _ => -1,
    };
    spyres_kap::op_mono::fortran_write::int(code)
}

/// `call_load_op_master` → `load_op_master`
/// (`kap/public/kap_lib.f90:432-440`,
/// `kap/private/op_load_master.f90:33-78`), which opens
/// `emesh_data_for_op_mono_path` for reading. The first load in the process
/// is kept and returned to every later call (`op_load_master.f90:30,50`).
fn load_op_master(
    c: &OpMonoControls,
    site: &str,
) -> Result<std::sync::Arc<spyres_kap::op_mono::MasterGrid>, StarError> {
    if let Some(grid) = loaded_master_grid() {
        return Ok(grid);
    }
    let grid = c.emesh_data_for_op_mono_path.trim_end();
    if grid.is_empty() || !is_readable_file(Path::new(grid)) {
        let what = if grid.is_empty() {
            format!(
                "emesh_data_for_op_mono_path is blank and \
                 ${ENV_OP_MONO_MASTER_GRID} is unset"
            )
        } else {
            format!("cannot open '{grid}'")
        };
        return Err(StarError::InvalidInput(format!(
            "{site}: OP mono master grid for op_mono_method = 'mombarg' is \
             missing: {what} (load_op_master, \
             kap/private/op_load_master.f90:58). Set \
             &controls::emesh_data_for_op_mono_path, or leave it blank and set \
             ${ENV_OP_MONO_MASTER_GRID}, to OP_mono_master_grid_MESA_emesh.txt \
             from the '{MASTER_GRID_BUNDLE}' data bundle \
             (spyres data fetch --bundle {MASTER_GRID_BUNDLE})"
        )));
    }
    call_load_op_master(Path::new(grid)).map_err(|e| {
        StarError::InvalidInput(format!(
            "{site}: call_load_op_master (kap/public/kap_lib.f90:432-440) \
             failed for '{grid}': {e}"
        ))
    })
}

fn is_readable_file(path: &Path) -> bool {
    path.is_file() && std::fs::File::open(path).is_ok()
}

fn not_ported(detail: &str) -> StarError {
    StarError::InvalidInput(format!("{OP_MONO_NOT_PORTED}: {detail}"))
}

#[cfg(test)]
#[path = "../unit_tests/inline/micro_op_mono.rs"]
mod tests;
