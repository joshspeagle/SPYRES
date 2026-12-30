// SPDX-License-Identifier: GPL-3.0-or-later
//! OP monochromatic opacities (`op_mono_method = 'hu'` and `'mombarg'`) over
//! the frozen `spyres-kap` kernels (`#2225`, mirroring
//! `crates/spyres-star/src/micro/op_mono.rs` verbatim).
//!
//! No `std::env` lookups happen here: callers (`spyres-next-lab`) populate
//! blank data paths from `MESA_OP_MONO_DATA_PATH`,
//! `MESA_OP_MONO_DATA_CACHE_FILENAME`, and `MESA_OP_MONO_MASTER_GRID`
//! (`star/job/run_star_support.f90:407-417`).
//!
//! Memory note: `OP_mono_master_grid_MESA_emesh.txt` (`'mombarg'`) stores
//! `sig` and `eumesh` at `2.24 GB` each (`4.48 GB` RAM total;
//! `spyres-kap/src/op_mono/master_grid.rs:46`).

use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};

use spyres_chem::composition::{get_composition_info_from_props, SpeciesProps};
use spyres_chem::NuclideCatalog;
use spyres_kap::op_mono::mombarg::{maxval_masked, mixture_fk};
use spyres_kap::op_mono::{
    call_load_op_master, get_op_mono_args, kap_get_op_mono_with_alt,
    load_op_mono_data_with_cache, loaded_master_grid, loaded_op4stars,
    mombarg_state, op_mono_get_radacc, MasterGrid, Op4Stars, OpMonoArgs,
    OpMonoError, NEL,
};
use spyres_kap::KapConfig;
use spyres_next_num::{Exact, MathPolicy};

use crate::consts::LN10;

/// Signalling NaN `-finit-real=snan` gives unset Fortran locals (`#1491`).
const UNSET_LOCAL_REAL_64: u64 = 0x7FF4_0000_0000_0000;

/// Method for OP monochromatic opacities (`op_mono_method`,
/// `star/defaults/controls.defaults:7727-7735`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpMonoMethod {
    /// `'hu'`: brute-force OP4STARS evaluation (Seaton 2005 / Hu).
    Hu,
    /// `'mombarg'`: Mombarg master-grid interpolation.
    Mombarg,
}

impl OpMonoMethod {
    /// Parses `op_mono_method` (case-sensitive, trailing blanks ignored).
    ///
    /// # Errors
    /// When `name` is neither `'hu'` nor `'mombarg'`.
    pub fn from_control(name: &str) -> Result<Self, String> {
        match name.trim_end_matches(' ') {
            "hu" => Ok(Self::Hu),
            "mombarg" => Ok(Self::Mombarg),
            other => Err(format!(
                "op_mono_method = '{other}' is not one of 'hu', 'mombarg' \
                 (star/private/kap_support.f90:442-444)"
            )),
        }
    }

    /// Control string name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Hu => "hu",
            Self::Mombarg => "mombarg",
        }
    }
}

/// OP monochromatic opacity settings (`&controls`,
/// `star/defaults/controls.defaults:7666-7817`).
#[derive(Debug, Clone, PartialEq)]
pub struct OpMonoConfig {
    /// Directory of OP4STARS `mono` files (`op_mono_data_path`).
    pub op_mono_data_path: String,
    /// Binary cache file for OP4STARS (`op_mono_data_cache_filename`).
    pub op_mono_data_cache_filename: String,
    /// `'hu'` or `'mombarg'` (`op_mono_method`, default `'hu'`).
    pub op_mono_method: String,
    /// Path to `OP_mono_master_grid_MESA_emesh.txt`
    /// (`emesh_data_for_op_mono_path`).
    pub emesh_data_for_op_mono_path: String,
    /// `high_logT_op_mono_full_off` (default `-99`).
    pub high_logt_op_mono_full_off: f64,
    /// `high_logT_op_mono_full_on` (default `-99`).
    pub high_logt_op_mono_full_on: f64,
    /// `low_logT_op_mono_full_off` (default `-99`).
    pub low_logt_op_mono_full_off: f64,
    /// `low_logT_op_mono_full_on` (default `-99`).
    pub low_logt_op_mono_full_on: f64,
    /// Skip species below this mass fraction (`op_mono_min_X_to_include`,
    /// default `1e-20`).
    pub op_mono_min_x_to_include: f64,
    /// Use `op_mono_alt_get_kap` inside `'hu'` (`use_op_mono_alt_get_kap`,
    /// default `false`).
    pub use_op_mono_alt_get_kap: bool,
}

impl Default for OpMonoConfig {
    fn default() -> Self {
        Self {
            op_mono_data_path: String::new(),
            op_mono_data_cache_filename: String::new(),
            op_mono_method: String::from("hu"),
            emesh_data_for_op_mono_path: String::new(),
            high_logt_op_mono_full_off: -99.0,
            high_logt_op_mono_full_on: -99.0,
            low_logt_op_mono_full_off: -99.0,
            low_logt_op_mono_full_on: -99.0,
            op_mono_min_x_to_include: 1.0e-20,
            use_op_mono_alt_get_kap: false,
        }
    }
}

impl OpMonoConfig {
    /// Parses [`Self::op_mono_method`].
    ///
    /// # Errors
    /// When `op_mono_method` is neither `'hu'` nor `'mombarg'`.
    pub fn method(&self) -> Result<OpMonoMethod, String> {
        OpMonoMethod::from_control(&self.op_mono_method)
    }

    /// Whether `op_mono_method == 'hu'` (trailing blanks ignored).
    #[must_use]
    pub fn is_hu(&self) -> bool {
        self.op_mono_method.trim_end_matches(' ') == "hu"
    }

    /// Whether `op_mono_method == 'mombarg'` (trailing blanks ignored).
    #[must_use]
    pub fn is_mombarg(&self) -> bool {
        self.op_mono_method.trim_end_matches(' ') == "mombarg"
    }

    /// Whether OP mono can take part in opacity evaluation
    /// (mirrors `spyres_star::micro::op_mono::op_mono_may_be_active`).
    #[must_use]
    pub fn is_active(&self) -> bool {
        (self.is_mombarg()
            && self.high_logt_op_mono_full_on - self.low_logt_op_mono_full_on
                > 0.0)
            || !(self.high_logt_op_mono_full_off <= 0.0
                || self.high_logt_op_mono_full_on <= 0.0)
    }
}

/// First-order 2-variable dual (`var1 = ln rho`, `var2 = ln T`) reproducing
/// Fortran `auto_diff_real_2var_order1` operation order bit-for-bit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ad2 {
    /// Value.
    pub val: f64,
    /// Partial with respect to `ln rho`.
    pub d1val1: f64,
    /// Partial with respect to `ln T`.
    pub d1val2: f64,
}

impl Ad2 {
    /// Constant value with zero partials.
    #[must_use]
    pub const fn constant(x: f64) -> Self {
        Self {
            val: x,
            d1val1: 0.0,
            d1val2: 0.0,
        }
    }

    #[must_use]
    fn sub_real(self, y: f64) -> Self {
        Self {
            val: self.val - y,
            d1val1: self.d1val1,
            d1val2: self.d1val2,
        }
    }

    #[must_use]
    fn real_sub(z: f64, x: Self) -> Self {
        Self {
            val: -x.val + z,
            d1val1: -x.d1val1,
            d1val2: -x.d1val2,
        }
    }

    #[must_use]
    fn add_real(self, z: f64) -> Self {
        Self {
            val: self.val + z,
            d1val1: self.d1val1,
            d1val2: self.d1val2,
        }
    }

    #[must_use]
    fn plus(self, y: Self) -> Self {
        Self {
            val: self.val + y.val,
            d1val1: self.d1val1 + y.d1val1,
            d1val2: self.d1val2 + y.d1val2,
        }
    }

    #[must_use]
    fn times(self, y: Self) -> Self {
        Self {
            val: self.val * y.val,
            d1val1: self.d1val1 * y.val + self.val * y.d1val1,
            d1val2: self.d1val2 * y.val + self.val * y.d1val2,
        }
    }

    #[must_use]
    fn real_mul(z: f64, x: Self) -> Self {
        Self {
            val: x.val * z,
            d1val1: x.d1val1 * z,
            d1val2: x.d1val2 * z,
        }
    }

    #[must_use]
    fn div_real(self, y: f64) -> Self {
        let q0 = 1.0 / y;
        Self {
            val: q0 * self.val,
            d1val1: q0 * self.d1val1,
            d1val2: q0 * self.d1val2,
        }
    }

    #[must_use]
    fn negated(self) -> Self {
        Self {
            val: -self.val,
            d1val1: -self.d1val1,
            d1val2: -self.d1val2,
        }
    }
}

/// OP mono blend fraction `beta(log10 T)` with partials
/// (`frac_op_mono`, `star/private/kap_support.f90:138-201`).
///
/// # Errors
/// When the four `*_logT_op_mono_full_*` limits are out of order.
pub fn frac_op_mono(c: &OpMonoConfig, log_t: f64) -> Result<Ad2, String> {
    let high_full_off = c.high_logt_op_mono_full_off;
    let high_full_on = c.high_logt_op_mono_full_on;
    let low_full_off = c.low_logt_op_mono_full_off;
    let low_full_on = c.low_logt_op_mono_full_on;
    if high_full_off < high_full_on
        || high_full_on < low_full_on
        || low_full_on < low_full_off
    {
        return Err(format!(
            "OP mono controls must satisfy high_logT_op_mono_full_off >= \
             high_logT_op_mono_full_on >= low_logT_op_mono_full_on >= \
             low_logT_op_mono_full_off; got {high_full_off}, {high_full_on}, \
             {low_full_on}, {low_full_off} (kap_support.f90:157-165)"
        ));
    }
    if high_full_off <= 0.0 || high_full_on <= 0.0 {
        return Ok(Ad2::constant(0.0));
    }
    let log10_t = Ad2 {
        val: log_t,
        d1val1: 0.0,
        d1val2: 1.0 / LN10,
    };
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
    let inner = alfa
        .times(Ad2::real_sub(15.0, Ad2::real_mul(6.0, alfa)))
        .add_real(-10.0);
    let alfa = alfa.times(alfa).times(alfa).times(inner).negated();
    Ok(Ad2::real_sub(1.0, alfa))
}

/// Cell-aware blend fraction (`k_1based < 2` is always `0` for `'mombarg'`,
/// `star/private/kap_support.f90:309-313`).
///
/// # Errors
/// As [`frac_op_mono`].
pub fn op_mono_beta_for_cell(
    c: &OpMonoConfig,
    k_1based: usize,
    log_t: f64,
) -> Result<Ad2, String> {
    if c.is_mombarg() && k_1based < 2 {
        return Ok(Ad2::constant(0.0));
    }
    frac_op_mono(c, log_t)
}

/// Result of the OP mono branch before/around the standard opacity call.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum OpMonoKap {
    /// Use the standard opacity alone (`beta == 0` or `ierr != 0` fallback).
    Standard,
    /// Use the OP mono opacity alone (`beta == 1`).
    OpMono {
        /// Rosseland opacity (cm^2 g^-1).
        kap: f64,
        /// `d ln kap / d ln rho`.
        dlnkap_dlnd: f64,
        /// `d ln kap / d ln T`.
        dlnkap_dlnt: f64,
    },
    /// Blend standard opacity with `lnkap_op` via [`blend_op_mono`].
    Blend {
        /// Blend fraction with partials.
        beta: Ad2,
        /// `ln(kap_op)` with partials.
        lnkap_op: Ad2,
    },
}

/// Blends standard opacity with OP mono in `ln kap`
/// (`star/private/kap_support.f90:503-523`), returning
/// `(kap, dlnkap_dlnd, dlnkap_dlnt)`.
#[must_use]
pub fn blend_op_mono(
    beta: Ad2,
    lnkap_op: Ad2,
    kap: f64,
    dlnkap_dlnd: f64,
    dlnkap_dlnt: f64,
) -> (f64, f64, f64) {
    let lnkap = Ad2 {
        val: Exact::ln(kap),
        d1val1: dlnkap_dlnd,
        d1val2: dlnkap_dlnt,
    };
    let lnkap = Ad2::real_sub(1.0, beta)
        .times(lnkap)
        .plus(beta.times(lnkap_op));
    (Exact::exp(lnkap.val), lnkap.d1val1, lnkap.d1val2)
}

/// Process-global `initialize_kap_grid` / `fk_pcg_old`
/// (`star/private/micro.f90:38-39`).
#[derive(Debug)]
struct MicroGridState {
    initialize_kap_grid: bool,
    fk_pcg_old: [f64; NEL],
}

static MICRO_GRID: Mutex<MicroGridState> = Mutex::new(MicroGridState {
    initialize_kap_grid: true,
    fk_pcg_old: [0.0; NEL],
});

/// Prepared OP mono runtime metadata attached to [`crate::OracleKap`].
#[derive(Debug)]
pub struct OpMonoRuntime {
    cfg: OpMonoConfig,
    props: SpeciesProps,
    species_names: Vec<(&'static str, f64)>,
    z: Vec<i32>,
    a: Vec<i32>,
    factors: Vec<f64>,
}

impl OpMonoRuntime {
    /// Builds metadata for `chem_id` under `cfg` without loading data files
    /// yet (loading happens lazily on first active zone or `prepare_mombarg`).
    ///
    /// # Errors
    /// When `chem_id` holds an unknown species or `op_mono_method` is invalid.
    pub fn new(cfg: &OpMonoConfig, chem_id: &[usize]) -> Result<Self, String> {
        let _ = cfg.method()?;
        let catalog = NuclideCatalog::builtin_ref();
        let props = SpeciesProps::from_catalog(catalog, chem_id)
            .map_err(|e| format!("op_mono species properties: {e}"))?;
        let mut species_names = Vec::with_capacity(chem_id.len());
        let mut z = Vec::with_capacity(chem_id.len());
        let mut a = Vec::with_capacity(chem_id.len());
        for &cid in chem_id {
            let entry = catalog
                .get_by_id(cid)
                .ok_or_else(|| format!("op_mono: unknown chem_id {cid}"))?;
            species_names.push((entry.name.as_str(), entry.w));
            let zi = i32::try_from(entry.z).map_err(|_| {
                format!("op_mono: chem_id {cid}: Z = {}", entry.z)
            })?;
            let ai = i32::try_from(entry.z_plus_n).map_err(|_| {
                format!("op_mono: chem_id {cid}: Z+N = {}", entry.z_plus_n)
            })?;
            z.push(zi);
            a.push(ai);
        }
        // `default_set_op_mono_factors` (`star/private/net.f90:676-683`): all 1.
        let factors = vec![1.0; chem_id.len()];
        Ok(Self {
            cfg: cfg.clone(),
            props,
            species_names,
            z,
            a,
            factors,
        })
    }

    /// The underlying configuration.
    #[must_use]
    pub const fn config(&self) -> &OpMonoConfig {
        &self.cfg
    }

    /// Replaces the per-species multiplicative opacity factors
    /// (`op_mono_factors`, set by `set_op_mono_factors`).
    ///
    /// # Errors
    /// When `factors.len()` does not match the species count or any factor is
    /// negative or non-finite.
    pub fn with_factors(mut self, factors: Vec<f64>) -> Result<Self, String> {
        if factors.len() != self.factors.len() {
            return Err(format!(
                "op_mono_factors length {} does not match {} species",
                factors.len(),
                self.factors.len()
            ));
        }
        if let Some((i, &v)) = factors
            .iter()
            .enumerate()
            .find(|(_, v)| !v.is_finite() || **v < 0.0)
        {
            return Err(format!(
                "op_mono_factors[{i}] = {v} must be finite and non-negative"
            ));
        }
        self.factors = factors;
        Ok(self)
    }

    /// Per-species multiplicative opacity factors (`op_mono_factors`).
    #[must_use]
    pub fn factors(&self) -> &[f64] {
        &self.factors
    }

    /// Evaluates radiative accelerations (`cm s^-2`) for `class_z` classes
    /// using `op_mono_method = 'hu'` (`set1_g_rad_hu`,
    /// `star/private/diffusion_procs.f90:1555-1635`).
    ///
    /// Returns a vector of length `class_z.len()`, zero for classes outside
    /// `iz_rad`. If `op_mono_get_radacc` reports `ierr == 101` (`logRho` out
    /// of table range), returns all zeros matching MESA's early return.
    ///
    /// # Errors
    /// When `op_mono_method != 'hu'`, input shapes disagree, data are missing,
    /// or `op_mono_get_radacc` fails with an error other than `ierr == 101`.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_radacc_hu(
        &self,
        class_x: &[f64],
        class_a: &[f64],
        class_z: &[i32],
        class_factors: &[f64],
        iz_rad: &[i32],
        flux: f64,
        log_t: f64,
        log_rho: f64,
        screening: bool,
    ) -> Result<Vec<f64>, String> {
        if !self.cfg.is_hu() {
            return Err(format!(
                "radiative accelerations support op_mono_method = 'hu' only, \
                 got '{}'",
                self.cfg.op_mono_method
            ));
        }
        let nc = class_z.len();
        if class_x.len() != nc
            || class_a.len() != nc
            || class_factors.len() != nc
        {
            return Err(format!(
                "eval_radacc_hu shape mismatch: nc={nc}, x={}, a={}, factors={}",
                class_x.len(),
                class_a.len(),
                class_factors.len()
            ));
        }
        let mut g_rad = vec![0.0_f64; nc];
        if iz_rad.is_empty() {
            return Ok(g_rad);
        }
        let mut fap = vec![0.0_f64; nc];
        let mut tot = 0.0_f64;
        for i in 0..nc {
            let v = class_x[i] / class_a[i];
            fap[i] = v;
            tot += v;
        }
        if !(tot > 0.0 && tot.is_finite()) {
            return Err(format!(
                "eval_radacc_hu: invalid total number fraction sum {tot}"
            ));
        }
        for v in &mut fap {
            *v /= tot;
        }
        let args = OpMonoArgs {
            nel: nc,
            izzp: class_z.to_vec(),
            fap,
            fac: class_factors.to_vec(),
        };
        let data = self.load_hu()?;
        let res = match op_mono_get_radacc(
            &data, iz_rad, &args, flux, log_t, log_rho, screening,
        ) {
            Ok(r) => r,
            Err(OpMonoError::Ierr(101, _)) => return Ok(g_rad),
            Err(e) => {
                return Err(format!(
                    "op_mono_get_radacc (logT={log_t}, logRho={log_rho}): {e}"
                ));
            }
        };
        for (&zr, &lg) in iz_rad.iter().zip(&res.grl1) {
            if let Some(i) = class_z.iter().position(|&z| z == zr) {
                g_rad[i] = Exact::exp(lg * LN10);
            }
        }
        Ok(g_rad)
    }

    /// Initializes or refreshes the Mombarg kappa grid from centre mass
    /// fractions `xa_center` (`star/private/micro.f90:110-148`). No-op for
    /// `'hu'` or when `high_logT_op_mono_full_on - low_logT_op_mono_full_on <= 0`.
    ///
    /// # Errors
    /// When the master grid is missing or fails to load/build.
    pub fn prepare_mombarg(&self, xa_center: &[f64]) -> Result<(), String> {
        if !self.cfg.is_mombarg()
            || self.cfg.high_logt_op_mono_full_on
                - self.cfg.low_logt_op_mono_full_on
                <= 0.0
        {
            return Ok(());
        }
        let fk = mixture_fk(
            self.species_names
                .iter()
                .zip(xa_center)
                .map(|(&(name, w), &x)| (name, w, x)),
        );
        let mut st = MICRO_GRID.lock().unwrap_or_else(PoisonError::into_inner);
        let mut ratios = [0.0_f64; NEL];
        for (r, (&f, &old)) in
            ratios.iter_mut().zip(fk.iter().zip(&st.fk_pcg_old))
        {
            *r = (f - old).abs() / old;
        }
        let delta = maxval_masked(&ratios, &[true; NEL]);
        if st.initialize_kap_grid {
            let grid = self.load_master()?;
            mombarg_state()
                .call_compute_kappa_grid_mombarg(&grid, &fk)
                .map_err(|e| format!("call_compute_kappa_grid_mombarg: {e}"))?;
            st.fk_pcg_old = fk;
            st.initialize_kap_grid = false;
        } else if delta > 1.0e-4 {
            let grid = loaded_master_grid().ok_or_else(|| {
                String::from(
                    "Mombarg kappa grid recompute without loaded master grid",
                )
            })?;
            mombarg_state()
                .call_compute_kappa_grid_mombarg(&grid, &fk)
                .map_err(|e| format!("call_compute_kappa_grid_mombarg: {e}"))?;
            st.fk_pcg_old = fk;
        }
        Ok(())
    }

    /// Evaluates the OP mono branch for one zone (`zone` is 0-based;
    /// `k_1based = zone + 1`).
    ///
    /// # Errors
    /// When controls are invalid, data are missing, or the kernel fails.
    pub fn eval_zone(
        &self,
        kap_cfg: &KapConfig,
        xa: &[f64],
        log_rho: f64,
        log_t: f64,
        zone: usize,
    ) -> Result<OpMonoKap, String> {
        let k = zone + 1;
        let beta = op_mono_beta_for_cell(&self.cfg, k, log_t)?;
        if beta.val.is_nan() {
            return Err(format!(
                "cell {k}, logT = {log_t}: OP mono blend fraction is NaN"
            ));
        }
        if beta.val <= 0.0 {
            return Ok(OpMonoKap::Standard);
        }
        let zbar = get_composition_info_from_props(&self.props, xa, true).zbar;
        match self.cfg.method()? {
            OpMonoMethod::Hu => {
                self.eval_hu(kap_cfg, k, log_rho, log_t, zbar, xa, beta)
            }
            OpMonoMethod::Mombarg => {
                self.eval_mombarg(kap_cfg, k, log_rho, log_t, zbar, xa, beta)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_hu(
        &self,
        kap_cfg: &KapConfig,
        k: usize,
        log_rho: f64,
        log_t: f64,
        zbar: f64,
        xa: &[f64],
        beta: Ad2,
    ) -> Result<OpMonoKap, String> {
        let args = get_op_mono_args(
            xa,
            self.cfg.op_mono_min_x_to_include,
            &self.z,
            &self.a,
            &self.factors,
        )
        .map_err(|e| format!("cell {k}: get_op_mono_args: {e}"))?;
        let data = self.load_hu()?;
        let res = kap_get_op_mono_with_alt(
            &data,
            kap_cfg,
            zbar,
            log_rho,
            log_t,
            self.cfg.use_op_mono_alt_get_kap,
            &args,
            true,
        )
        .map_err(|e| {
            format!(
                "cell {k} (logT={log_t}, logRho={log_rho}): \
                 kap_get_op_mono: {e}"
            )
        })?;
        op_mono_tail(
            k,
            log_t,
            log_rho,
            beta,
            res.ierr,
            res.kap,
            res.dlnkap_dlnrho,
            res.dlnkap_dlnt,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_mombarg(
        &self,
        kap_cfg: &KapConfig,
        k: usize,
        log_rho: f64,
        log_t: f64,
        zbar: f64,
        xa: &[f64],
        beta: Ad2,
    ) -> Result<OpMonoKap, String> {
        if !(log_t > 3.5 && log_t < 8.0) {
            return Err(format!(
                "cell {k}: op_mono_method = 'mombarg' with beta = {} at \
                 logT = {log_t} outside 3.5 < logT < 8 (kap_support.f90:414)",
                beta.val
            ));
        }
        let fk = mixture_fk(
            self.species_names
                .iter()
                .zip(xa)
                .map(|(&(name, w), &x)| (name, w, x)),
        );
        let grid = loaded_master_grid().ok_or_else(|| {
            format!(
                "cell {k}: call_compute_kappa_mombarg before master grid load"
            )
        })?;
        let res = match mombarg_state().call_compute_kappa_mombarg(
            &grid, kap_cfg, k, &fk, log_t, log_rho, zbar,
        ) {
            Ok(r) => r,
            Err(OpMonoError::Ierr(ierr, _)) => {
                let unset = f64::from_bits(UNSET_LOCAL_REAL_64);
                return op_mono_tail(
                    k, log_t, log_rho, beta, ierr, unset, unset, unset,
                );
            }
            Err(e) => {
                return Err(format!("cell {k}: mombarg: {e}"));
            }
        };
        op_mono_tail(
            k,
            log_t,
            log_rho,
            beta,
            res.ierr,
            res.kap,
            res.dlnkap_dlnrho,
            res.dlnkap_dlnt,
        )
    }

    fn load_hu(&self) -> Result<Arc<Op4Stars>, String> {
        if let Some(d) = loaded_op4stars() {
            return Ok(d);
        }
        let cache = self.cfg.op_mono_data_cache_filename.trim_end();
        let cache_path = (!cache.is_empty()).then(|| Path::new(cache));
        let cache_readable =
            cache_path.is_some_and(|p| std::fs::File::open(p).is_ok());
        let path = self.cfg.op_mono_data_path.trim_end();
        let index = format!("{path}/m01.index");
        if !cache_readable
            && (path.is_empty() || std::fs::File::open(&index).is_err())
        {
            return Err(format!(
                "OP mono data for op_mono_method = 'hu' missing \
                 (op_mono_data_path = '{path}', cache = '{cache}'); set \
                 op_mono_data_path / MESA_OP_MONO_DATA_PATH (and optionally \
                 op_mono_data_cache_filename / \
                 MESA_OP_MONO_DATA_CACHE_FILENAME)"
            ));
        }
        load_op_mono_data_with_cache(Path::new(path), cache_path)
            .map_err(|e| format!("load_op_mono_data('{path}'): {e}"))
    }

    fn load_master(&self) -> Result<Arc<MasterGrid>, String> {
        if let Some(g) = loaded_master_grid() {
            return Ok(g);
        }
        let grid = self.cfg.emesh_data_for_op_mono_path.trim_end();
        if grid.is_empty() || !Path::new(grid).is_file() {
            return Err(format!(
                "OP mono master grid for op_mono_method = 'mombarg' missing \
                 (emesh_data_for_op_mono_path = '{grid}'); set it or \
                 MESA_OP_MONO_MASTER_GRID"
            ));
        }
        call_load_op_master(Path::new(grid))
            .map_err(|e| format!("call_load_op_master('{grid}'): {e}"))
    }
}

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
) -> Result<OpMonoKap, String> {
    if ierr != 0 {
        beta = Ad2::constant(0.0);
    } else if beta.val.to_bits() == 1.0_f64.to_bits() {
        return Ok(OpMonoKap::OpMono {
            kap: kap_op,
            dlnkap_dlnd: dlnkap_op_dlnrho,
            dlnkap_dlnt: dlnkap_op_dlnt,
        });
    }
    if !kap_op.is_finite() || kap_op <= 0.0 {
        return Err(format!(
            "OP mono kap_op = {kap_op} at cell {k} (logT={log_t}, \
             logRho={log_rho}), ierr = 1 (kap_support.f90:458-466)"
        ));
    }
    if beta.val == 0.0 {
        return Ok(OpMonoKap::Standard);
    }
    let lnkap_op = Ad2 {
        val: Exact::ln(kap_op),
        d1val1: dlnkap_op_dlnrho,
        d1val2: dlnkap_op_dlnt,
    };
    Ok(OpMonoKap::Blend { beta, lnkap_op })
}

#[cfg(test)]
mod tests {
    use super::{OpMonoConfig, OpMonoRuntime};

    #[test]
    fn with_factors_validates_and_stores_factors() {
        let cfg = OpMonoConfig::default();
        let chem = crate::species_of_net("basic.net").expect("basic.net");
        let ids: Vec<usize> = chem.iter().map(|s| s.chem_id).collect();
        let rt = OpMonoRuntime::new(&cfg, &ids).expect("runtime");
        assert_eq!(rt.factors().len(), ids.len());
        assert!(rt.factors().iter().all(|&f| f == 1.0));
        let mut custom = vec![1.0; ids.len()];
        custom[0] = 1.75;
        let rt2 = rt.with_factors(custom.clone()).expect("with_factors");
        assert_eq!(rt2.factors(), custom.as_slice());
        let bad_len = OpMonoRuntime::new(&cfg, &ids)
            .expect("rt")
            .with_factors(vec![1.0]);
        assert!(bad_len.is_err());
        let mut bad_val = vec![1.0; ids.len()];
        bad_val[0] = -0.5;
        assert!(OpMonoRuntime::new(&cfg, &ids)
            .expect("rt")
            .with_factors(bad_val)
            .is_err());
    }

    #[test]
    fn eval_radacc_hu_rejects_mombarg_and_bad_shapes() {
        let cfg = OpMonoConfig {
            op_mono_method: String::from("mombarg"),
            ..OpMonoConfig::default()
        };
        let chem = crate::species_of_net("basic.net").expect("basic.net");
        let ids: Vec<usize> = chem.iter().map(|s| s.chem_id).collect();
        let rt = OpMonoRuntime::new(&cfg, &ids).expect("runtime");
        assert!(rt
            .eval_radacc_hu(
                &[1.0],
                &[1.0],
                &[1],
                &[1.0],
                &[],
                1.0,
                5.0,
                -5.0,
                true,
            )
            .is_err());
        let hu =
            OpMonoRuntime::new(&OpMonoConfig::default(), &ids).expect("hu");
        assert!(hu
            .eval_radacc_hu(
                &[1.0, 0.0],
                &[1.0],
                &[1],
                &[1.0],
                &[],
                1.0,
                5.0,
                -5.0,
                true,
            )
            .is_err());
    }
}
