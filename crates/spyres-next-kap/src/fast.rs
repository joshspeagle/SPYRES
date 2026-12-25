// SPDX-License-Identifier: GPL-3.0-or-later
//! The fast opacity: the frozen `kap_get` with its per-call lookups done once
//! per provider and the common zone handled directly (#2225).
//!
//! A zone takes the direct route when the Compton blend is exactly zero, the
//! temperature is at or above the high-T table bound, the density is above
//! the table floor, and the Type 2 fraction is zero. Every other zone (low-T,
//! the T blend, Type 2, Compton, configurations this module does not handle)
//! is passed to the frozen functions on the same inputs.
//!
//! Stages:
//! - K1 (bit-identical): species properties, element classes, the Compton and
//!   temperature blend bounds, the Type 1 table set and the C/O fractions are
//!   found once; per zone, the direct route repeats the frozen operations.
//! - K4 (bit-identical): conduction through [`Conduction`].

// Names follow the frozen code; negated comparisons send NaN to the frozen
// route on purpose.
#![allow(
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::neg_cmp_op_on_partial_ord
)]

use spyres_autodiff::{f_max_mesa, f_min_mesa, AutoDiffReal2VarOrder1 as Ad};
use spyres_chem::{
    get_composition_info_from_props, NuclideCatalog, SpeciesProps,
};
use spyres_kap::fixed::{
    get_kap_for_x, get_kap_for_x_z_cubic, get_kap_for_x_z_linear,
};
use spyres_kap::loader::{kap_tables, KapXTable, KapZTable};
use spyres_kap::{get_kap_results, KapConfig, KapError, KapEvalOutput};
use spyres_math::{
    exp10, f_add_mesa, f_div_mesa, f_mul_mesa, f_sub_mesa, log10, safe_log10,
};

use rayon::prelude::*;

use crate::bicubic::{self, accumulate, Cell};
use crate::conduction::Conduction;
use spyres_kap::spline::locate_log;

const KAP_MIN_LOG_RHO: f64 = -40.0;

/// Zones per rayon task in [`FastKap::eval_zones`].
pub const CHUNK: usize = 64;

/// Which element a species adds to (`xc`, `xn`, `xo`, `xne`), if any.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Class {
    C,
    N,
    O,
    Ne,
    Other,
}

/// Zone inputs besides composition: `log10 rho`, `log10 T`, and
/// `(value, d/dln rho, d/dln T)` of `ln free_e` and `eta`.
#[derive(Debug, Clone, Copy)]
pub struct Thermo {
    /// `log10(rho / g cm^-3)`.
    pub log_rho: f64,
    /// `log10(T / K)`.
    pub log_t: f64,
    /// `ln free_e` and its partials in `ln rho`, `ln T`.
    pub lnfree_e: [f64; 3],
    /// `eta` and its partials in `ln rho`, `ln T`.
    pub eta: [f64; 3],
}

/// Counts of the routes zones took (diagnostic).
#[derive(Debug, Default, Clone, Copy)]
pub struct Routes {
    /// Direct route.
    pub direct: u64,
    /// Frozen route.
    pub frozen: u64,
}

/// The fast opacity for one species list and one configuration.
pub struct FastKap {
    cfg: KapConfig,
    props: SpeciesProps,
    class: Vec<Class>,
    /// `None` when the configuration is not one the direct route handles.
    direct: Option<Direct>,
}

struct Direct {
    t_hi: f64,
    t_lo: f64,
    r_lo: f64,
    r_hi: f64,
    lower_bdy: f64,
    upper_bdy: f64,
    /// `(fC, fO)` of the first C/O table, when Type 2 opacities are used and
    /// the table set exists.
    co_frac: Option<(f64, f64)>,
    z_tables: &'static [KapZTable],
    cond: Conduction,
    log10_kap_min: f64,
    /// Rounding-level stages (K2, K3, K5) on.
    rounding: bool,
    /// Every Type 1 table of the set shares one grid (K3 applies).
    one_grid: bool,
}

impl std::fmt::Debug for FastKap {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FastKap")
            .field("cfg", &self.cfg)
            .field("species", &self.class.len())
            .field("direct", &self.direct.is_some())
            .finish_non_exhaustive()
    }
}

impl FastKap {
    /// A provider for species `chem_id` under `cfg`.
    ///
    /// # Errors
    ///
    /// When a species is unknown or the tables cannot be loaded.
    pub fn new(cfg: &KapConfig, chem_id: &[usize]) -> Result<Self, KapError> {
        let catalog = NuclideCatalog::builtin_ref();
        let props =
            SpeciesProps::from_catalog(catalog, chem_id).map_err(|_| {
                KapError::InvalidComposition("invalid chem_id in kap_get")
            })?;
        let class = chem_id
            .iter()
            .map(|&c| match catalog.get_by_id(c).map(|i| i.z) {
                Some(6) => Class::C,
                Some(7) => Class::N,
                Some(8) => Class::O,
                Some(10) => Class::Ne,
                _ => Class::Other,
            })
            .collect();
        let direct = Direct::new(cfg, true)?;
        Ok(Self {
            cfg: cfg.clone(),
            props,
            class,
            direct,
        })
    }

    /// As [`FastKap::new`] with only the bit-identical stages (K1, K4): the
    /// result equals the frozen `kap_get` bit for bit.
    ///
    /// # Errors
    ///
    /// As [`FastKap::new`].
    pub fn new_exact(
        cfg: &KapConfig,
        chem_id: &[usize],
    ) -> Result<Self, KapError> {
        let mut k = Self::new(cfg, chem_id)?;
        if let Some(d) = &mut k.direct {
            d.rounding = false;
        }
        Ok(k)
    }

    /// Probe (timing): the combined Type 1 table value at `(z, x)`.
    #[doc(hidden)]
    #[must_use]
    pub fn probe_fixed_combined(
        &self,
        z: f64,
        x: f64,
        log_rho: f64,
        log_t: f64,
    ) -> f64 {
        let d = self.direct.as_ref().expect("direct route");
        d.fixed_metal_combined(
            &self.cfg,
            z.min(self.cfg.zbase),
            x,
            log_rho,
            log_t,
        )
        .unwrap()
        .map_or(0.0, |r| r.0)
    }

    /// Probe (timing): the composition and the Compton blend.
    #[doc(hidden)]
    #[must_use]
    pub fn probe_front(&self, xa: &[f64], log_rho: f64, log_t: f64) -> f64 {
        let d = self.direct.as_ref().expect("direct route");
        let c = self.composition(xa);
        c.zbar
            + d.compton_blend(log_rho, log_t).val
            + d.type2(&self.cfg, c.xh, c.xz, c.cno.0, c.cno.2)
                .unwrap()
                .unwrap()
                .1
    }

    /// The configuration.
    #[must_use]
    pub fn config(&self) -> &KapConfig {
        &self.cfg
    }

    /// `kap_get` for one zone: mass fractions `xa` (in `chem_id` order) and
    /// `th`.
    ///
    /// # Errors
    ///
    /// As the frozen `kap_get`.
    pub fn eval(
        &self,
        xa: &[f64],
        th: &Thermo,
        routes: &mut Routes,
    ) -> Result<KapEvalOutput, KapError> {
        self.eval_inner(xa, th, routes, false)
    }

    /// `(kap, dlnkap/dln rho, dlnkap/dln T)` for one zone, as [`FastKap::eval`]
    /// without `log10 kap` and the regime fractions.
    ///
    /// # Errors
    ///
    /// As the frozen `kap_get`.
    pub fn eval_kap(
        &self,
        xa: &[f64],
        th: &Thermo,
        routes: &mut Routes,
    ) -> Result<[f64; 3], KapError> {
        let o = self.eval_inner(xa, th, routes, true)?;
        Ok([o.kap, o.dlnkap_dln_rho, o.dlnkap_dln_t])
    }

    /// [`FastKap::eval_kap`] over zones: `xa` row-major `(zones, species)`,
    /// `th` and `out` one entry per zone. With more than one rayon thread
    /// the zones run in chunks of [`CHUNK`]; each zone's result does not
    /// depend on the chunking or the thread count.
    ///
    /// # Errors
    ///
    /// The first failing zone's error, in zone order.
    ///
    /// # Panics
    ///
    /// When the slice lengths disagree.
    pub fn eval_zones(
        &self,
        xa: &[f64],
        th: &[Thermo],
        out: &mut [[f64; 3]],
    ) -> Result<Routes, KapError> {
        let ns = self.class.len();
        assert!(
            xa.len() == th.len() * ns && out.len() == th.len(),
            "zone slice lengths"
        );
        let run = |lo: usize,
                   out: &mut [[f64; 3]]|
         -> Result<Routes, KapError> {
            let mut r = Routes::default();
            for (k, o) in out.iter_mut().enumerate() {
                let z = lo + k;
                *o =
                    self.eval_kap(&xa[z * ns..(z + 1) * ns], &th[z], &mut r)?;
            }
            Ok(r)
        };
        if rayon::current_num_threads() == 1 || th.len() <= CHUNK {
            return run(0, out);
        }
        let parts: Vec<Result<Routes, KapError>> = out
            .par_chunks_mut(CHUNK)
            .enumerate()
            .map(|(c, o)| run(c * CHUNK, o))
            .collect();
        let mut r = Routes::default();
        for p in parts {
            let p = p?;
            r.direct += p.direct;
            r.frozen += p.frozen;
        }
        Ok(r)
    }

    /// With `lean`, a direct-route result has `log10_kap` NaN and the
    /// fractions unset.
    fn eval_inner(
        &self,
        xa: &[f64],
        th: &Thermo,
        routes: &mut Routes,
        lean: bool,
    ) -> Result<KapEvalOutput, KapError> {
        if xa.len() != self.class.len() {
            return Err(KapError::InvalidComposition(
                "chem_id.len() != xa.len()",
            ));
        }
        let comp = self.composition(xa);
        let (xc, xn, xo, xne) = comp.cno;
        let frozen = |routes: &mut Routes| {
            routes.frozen += 1;
            get_kap_results(
                &self.cfg,
                comp.zbar,
                comp.xh,
                comp.xz,
                xc,
                xn,
                xo,
                xne,
                th.log_rho,
                th.log_t,
                th.lnfree_e[0],
                th.lnfree_e[1],
                th.lnfree_e[2],
                th.eta[0],
                th.eta[1],
                th.eta[2],
            )
        };
        let Some(d) = &self.direct else {
            return frozen(routes);
        };
        match d.eval(
            &self.cfg, comp.zbar, comp.xh, comp.xz, xc, xo, th.log_rho,
            th.log_t, lean,
        )? {
            Some(out) => {
                routes.direct += 1;
                Ok(out)
            }
            None => frozen(routes),
        }
    }
}

/// The composition moments `kap_get` uses.
#[derive(Debug, Clone, Copy)]
struct Comp {
    zbar: f64,
    xh: f64,
    xz: f64,
    cno: (f64, f64, f64, f64),
}

impl FastKap {
    /// `zbar`, `xh`, `xz` as `get_composition_info` (same operations, in the
    /// same order, without the moments `kap_get` does not use), and the
    /// C, N, O, Ne sums as `kap_get_with_hooks`.
    fn composition(&self, xa: &[f64]) -> Comp {
        let mut cno = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
        for (&c, &x_i) in self.class.iter().zip(xa) {
            match c {
                Class::C => cno.0 += x_i,
                Class::N => cno.1 += x_i,
                Class::O => cno.2 += x_i,
                Class::Ne => cno.3 += x_i,
                Class::Other => {}
            }
        }
        let p = &self.props;
        if p.z.is_empty() {
            let m = get_composition_info_from_props(p, xa, true);
            return Comp {
                zbar: m.zbar,
                xh: m.xh,
                xz: m.xz,
                cno,
            };
        }
        let (mut xh, mut xhe, mut sumx, mut sumy, mut sum_yz) =
            (0.0, 0.0, 0.0, 0.0, 0.0);
        for (i, &xi) in xa.iter().enumerate() {
            let yi = f_div_mesa(xi, p.a[i]);
            if p.z_int[i] == 1 {
                xh = f_add_mesa(xh, xi);
            } else if p.z_int[i] == 2 {
                xhe = f_add_mesa(xhe, xi);
            }
            sumx = f_add_mesa(sumx, xi);
            sumy = f_add_mesa(sumy, yi);
            sum_yz = f_add_mesa(sum_yz, f_mul_mesa(yi, p.z[i]));
        }
        let raw_xz = f_sub_mesa(1.0, f_add_mesa(xh, xhe));
        let clamped_hi = if raw_xz < 1.0 { raw_xz } else { 1.0 };
        let xz = if clamped_hi > 0.0 { clamped_hi } else { 0.0 };
        let abar = f_div_mesa(sumx, sumy);
        Comp {
            zbar: f_mul_mesa(sum_yz, abar),
            xh,
            xz,
            cno,
        }
    }
}

impl Direct {
    fn new(cfg: &KapConfig, rounding: bool) -> Result<Option<Self>, KapError> {
        if !cfg.include_electron_conduction
            || !cfg.use_blouin_conductive_opacities
        {
            return Ok(None);
        }
        let tables = kap_tables()?;
        let (t_hi, r_lo) = tables.compton_blend_bounds(cfg)?;
        let (high_t_min, low_t_max) = tables.temp_blend_bounds(cfg)?;
        let lower_bdy = f_max_mesa(high_t_min, cfg.kap_blend_log_t_lower_bdy);
        let upper_bdy = f_min_mesa(low_t_max, cfg.kap_blend_log_t_upper_bdy);
        let prefix = cfg.kap_option.prefix();
        let Some(set) = tables.fixed_sets.iter().find(|s| s.prefix == prefix)
        else {
            return Ok(None);
        };
        let zt = &set.z_tables;
        if zt.is_empty() || (zt.len() > 1 && zt[0].z >= zt[1].z) {
            return Ok(None);
        }
        let co_prefix = cfg.kap_co_option.prefix();
        let co_frac = if cfg.use_type2_opacities {
            tables
                .co_sets
                .iter()
                .find(|s| s.prefix == co_prefix)
                .and_then(|s| s.z_tables.first())
                .map(|t| (t.zfrac_c, t.zfrac_o))
        } else {
            None
        };
        Ok(Some(Self {
            t_hi,
            t_lo: t_hi - 0.5,
            r_lo,
            r_hi: r_lo + 0.5,
            lower_bdy,
            upper_bdy,
            co_frac,
            z_tables: zt,
            cond: Conduction::new()?,
            log10_kap_min: log10(1.0e-30),
            rounding,
            one_grid: one_grid(zt),
        }))
    }

    /// The Compton blend (`get_kap_results_with_hooks`).
    fn compton_blend(&self, log_rho: f64, log_t: f64) -> Ad {
        let log_rho_ad = Ad {
            val: log_rho,
            d1: [1.0, 0.0],
        };
        let log_t_ad = Ad {
            val: log_t,
            d1: [0.0, 1.0],
        };
        let log_r_ad = log_rho_ad - log_t_ad * 3.0 + 18.0;
        let blend_log_t = if log_t_ad.val >= self.t_hi {
            Ad::from(1.0)
        } else if log_t_ad.val > self.t_lo {
            smootherstep((log_t_ad - self.t_lo) / (self.t_hi - self.t_lo))
        } else {
            Ad::from(0.0)
        };
        let blend_log_r = if log_r_ad.val <= self.r_lo {
            Ad::from(1.0)
        } else if log_r_ad.val <= self.r_hi {
            smootherstep((self.r_hi - log_r_ad) / (self.r_hi - self.r_lo))
        } else {
            Ad::from(0.0)
        };
        let one = Ad::from(1.0);
        one - (one - blend_log_t) * (one - blend_log_r)
    }

    /// The direct route, or `None` for the frozen route.
    #[allow(
        clippy::too_many_arguments,
        clippy::similar_names,
        clippy::fn_params_excessive_bools
    )]
    fn eval(
        &self,
        cfg: &KapConfig,
        zbar: f64,
        x: f64,
        z: f64,
        xc: f64,
        xo: f64,
        log_rho: f64,
        log_t: f64,
        lean: bool,
    ) -> Result<Option<KapEvalOutput>, KapError> {
        let blend = self.compton_blend(log_rho, log_t);
        // NaN inputs fail these tests and go to the frozen route.
        if !(blend.val <= 0.0)
            || !(log_rho >= KAP_MIN_LOG_RHO)
            || !(log_t > self.lower_bdy)
            || !(log_t >= self.upper_bdy)
        {
            return Ok(None);
        }
        let Some((frac_type2, z_type1)) = self.type2(cfg, x, z, xc, xo)? else {
            return Ok(None);
        };
        if self.rounding {
            return self.eval_rounding(
                cfg, zbar, x, z_type1, frac_type2, blend, log_rho, log_t, lean,
            );
        }
        // `get_kap_high_t_results` with `alfa = frac_type2 = 0`, `beta = 1`.
        let alfa = frac_type2;
        let beta = f_sub_mesa(1.0, alfa);
        let (lk, dlnkap_beta_dr, dlnkap_beta_dt) =
            self.fixed_metal(cfg, z_type1, x, log_rho, log_t)?;
        let kap_beta = exp10(lk);
        let (kap_alfa, dlnkap_alfa_dr, dlnkap_alfa_dt) = (0.0, 0.0, 0.0);
        let a_k = f_mul_mesa(kap_alfa, alfa);
        let b_k = f_mul_mesa(beta, kap_beta);
        let kap_ht = f_add_mesa(a_k, b_k);
        let (kr, dlnkr_dr, dlnkr_dt) = if kap_ht < 1.0e-30 {
            (1.0e-30, 0.0, 0.0)
        } else {
            (
                kap_ht,
                f_div_mesa(
                    f_add_mesa(
                        f_mul_mesa(dlnkap_alfa_dr, a_k),
                        f_mul_mesa(dlnkap_beta_dr, b_k),
                    ),
                    kap_ht,
                ),
                f_div_mesa(
                    f_add_mesa(
                        f_mul_mesa(a_k, dlnkap_alfa_dt),
                        f_mul_mesa(b_k, dlnkap_beta_dt),
                    ),
                    kap_ht,
                ),
            )
        };
        // `get_kap_results_blend_t` (high-T branch, density not clipped),
        // then `get_kap_results_with_hooks` with `blend = 0`.
        let one_m_blend = f_sub_mesa(1.0, blend.val);
        let mut kap_fracs = [0.0_f64; spyres_kap::NUM_KAP_FRACS];
        kap_fracs[spyres_kap::I_FRAC_COMPTON] = blend.val;
        kap_fracs[spyres_kap::I_FRAC_LOW_T] = f_mul_mesa(0.0, one_m_blend);
        kap_fracs[spyres_kap::I_FRAC_HIGH_T] = f_mul_mesa(1.0, one_m_blend);
        kap_fracs[spyres_kap::I_FRAC_TYPE2] = frac_type2;
        let logkap_compton = Ad::from(self.log10_kap_min);
        let logkap_rad_tbl = Ad {
            val: log10(kr),
            d1: [dlnkr_dr, dlnkr_dt],
        };
        let one = Ad::from(1.0);
        let logkap_rad =
            blend * logkap_compton + (one - blend) * logkap_rad_tbl;
        let kap_rad = exp10(logkap_rad.val);
        let (kap, dlnkap_dln_rho, dlnkap_dln_t) = self.combine(
            log_rho,
            log_t,
            zbar,
            kap_rad,
            logkap_rad.d1[0],
            logkap_rad.d1[1],
        )?;
        Ok(Some(KapEvalOutput {
            kap,
            log10_kap: safe_log10(kap),
            dlnkap_dln_rho,
            dlnkap_dln_t,
            kap_fracs,
        }))
    }

    /// The direct route to rounding (K2, K3, K5): one bicubic on the
    /// combined Type 1 coefficients, `kap_rad = exp10(log kap)` without the
    /// `log10`/`exp10` round trips and normalisations that are identities
    /// when the Compton blend and the Type 2 fraction are zero, and the
    /// closed-form conduction.
    #[allow(clippy::too_many_arguments)]
    fn eval_rounding(
        &self,
        cfg: &KapConfig,
        zbar: f64,
        x: f64,
        z_type1: f64,
        frac_type2: f64,
        blend: Ad,
        log_rho: f64,
        log_t: f64,
        lean: bool,
    ) -> Result<Option<KapEvalOutput>, KapError> {
        let (lk, d_rho, d_t) =
            match self.fixed_metal_combined(cfg, z_type1, x, log_rho, log_t)? {
                Some(r) => r,
                None => self.fixed_metal(cfg, z_type1, x, log_rho, log_t)?,
            };
        let kap_rad = exp10(lk);
        if !(kap_rad >= 1.0e-30) {
            return Ok(None);
        }
        let (kap_ec, dec_r, dec_t) = self.cond.eval_fast(
            zbar,
            log_rho,
            log_t,
            Some((lk, d_rho, d_t)),
        )?;
        if !kap_ec.is_finite() {
            return Err(KapError::NumericalFailure(
                "non-finite kap_ec in combine_rad_with_conduction",
            ));
        }
        let kap = 1.0 / (1.0 / kap_rad + 1.0 / kap_ec);
        let (wr, we) = (kap / kap_rad, kap / kap_ec);
        let dlnkap_dln_rho = wr * d_rho + we * dec_r;
        let dlnkap_dln_t = wr * d_t + we * dec_t;
        if !kap.is_finite()
            || !dlnkap_dln_rho.is_finite()
            || !dlnkap_dln_t.is_finite()
        {
            return Ok(None);
        }
        let mut kap_fracs = [0.0_f64; spyres_kap::NUM_KAP_FRACS];
        if lean {
            return Ok(Some(KapEvalOutput {
                kap,
                log10_kap: f64::NAN,
                dlnkap_dln_rho,
                dlnkap_dln_t,
                kap_fracs,
            }));
        }
        kap_fracs[spyres_kap::I_FRAC_COMPTON] = blend.val;
        kap_fracs[spyres_kap::I_FRAC_HIGH_T] = 1.0;
        kap_fracs[spyres_kap::I_FRAC_TYPE2] = frac_type2;
        Ok(Some(KapEvalOutput {
            kap,
            log10_kap: safe_log10(kap),
            dlnkap_dln_rho,
            dlnkap_dln_t,
            kap_fracs,
        }))
    }

    /// `get1_kap_fixed_metal_results` (linear in `X` and `Z`) as one bicubic
    /// on the weighted sum of the bracketing tables' coefficients (K3), or
    /// `None` where the frozen dispatch must be used (cubic interpolation,
    /// tables on different grids, `X` outside `[0, 1]` or not finite, or a
    /// point outside the table).
    fn fixed_metal_combined(
        &self,
        cfg: &KapConfig,
        z: f64,
        x: f64,
        log_rho: f64,
        log_t: f64,
    ) -> Result<Option<(f64, f64, f64)>, KapError> {
        if !self.one_grid
            || cfg.cubic_interpolation_in_x
            || cfg.cubic_interpolation_in_z
        {
            return Ok(None);
        }
        if !(0.0..=1.0).contains(&x) || !z.is_finite() {
            return Ok(None);
        }
        let zt = self.z_tables;
        let n = zt.len();
        let mut zw = [(0usize, 0.0f64); 2];
        let nz = if n == 1 || z >= zt[n - 1].z {
            zw[0] = (n - 1, 1.0);
            1
        } else if z <= zt[0].z {
            zw[0] = (0, 1.0);
            1
        } else {
            let Some(iz) = (0..n - 1).find(|&i| z < zt[i + 1].z) else {
                return Ok(None);
            };
            let (z0, z1) = (zt[iz].z, zt[iz + 1].z);
            if z <= z0 {
                zw[0] = (iz, 1.0);
                1
            } else if z >= z1 {
                zw[0] = (iz + 1, 1.0);
                1
            } else {
                let beta = (z - z1) / (z0 - z1);
                zw = [(iz, beta), (iz + 1, 1.0 - beta)];
                2
            }
        };
        let g = &zt[0].x_tables[0];
        let log_r_in = log_rho - 3.0 * log_t + 18.0;
        if !(log_t <= g.log_t_max
            && log_t >= g.log_t_min
            && log_r_in >= g.log_r_min)
        {
            return Ok(None);
        }
        let (log_r, clipped) = if log_r_in > g.log_r_max {
            (g.log_r_max, true)
        } else {
            (log_r_in, false)
        };
        let (_, ili_r, ili_t) = g.spline_data()?;
        let (i, log_r, r0, r1) = locate_log(
            g.log_r_min,
            g.log_r_max,
            *ili_r,
            &g.log_rs,
            log_r,
            true,
        )?;
        let (j, log_tl, t0, t1) = locate_log(
            g.log_t_min,
            g.log_t_max,
            *ili_t,
            &g.log_ts,
            log_t,
            true,
        )?;
        let ny = g.log_ts.len();
        let mut c: Cell = [[0.0; 4]; 4];
        for &(iz, wz) in &zw[..nz] {
            let (xw, nx) = x_weights(&zt[iz].x_tables, x);
            for &(ix, wx) in &xw[..nx] {
                let (coeffs, _, _) = zt[iz].x_tables[ix].spline_data()?;
                accumulate(&mut c, coeffs, ny, i, j, wz * wx);
            }
        }
        let (lk, mut fx, fy) = bicubic::eval(&c, r0, log_r, r1, t0, log_tl, t1);
        if clipped {
            fx = 0.0;
        }
        Ok(Some((lk, fx, fy - 3.0 * fx)))
    }

    /// `(frac_type2, z_type1)` as in `get_kap_high_t_results`, or `None` when
    /// the Type 2 fraction is not zero.
    fn type2(
        &self,
        cfg: &KapConfig,
        x: f64,
        z: f64,
        xc: f64,
        xo: f64,
    ) -> Result<Option<(f64, f64)>, KapError> {
        if !cfg.use_type2_opacities {
            return Ok(Some((0.0, z)));
        }
        let zbase = cfg.zbase;
        if zbase < 0.0 {
            return Err(KapError::InvalidComposition(
                "must supply zbase for Type 2 opacities",
            ));
        }
        let z_type1 = if cfg.use_zbase_for_type1 {
            f_min_mesa(zbase, z)
        } else {
            z
        };
        let mut frac_t2 = 1.0_f64;
        if let Some((fc, fo)) = self.co_frac {
            let mut dxc =
                f_max_mesa(f_sub_mesa(xc, f_mul_mesa(fc, zbase)), 0.0);
            let mut dxo =
                f_max_mesa(f_sub_mesa(xo, f_mul_mesa(fo, zbase)), 0.0);
            let frac_x = if x >= cfg.kap_type2_full_off_x {
                0.0
            } else if x <= cfg.kap_type2_full_on_x {
                1.0
            } else {
                f_div_mesa(
                    f_sub_mesa(cfg.kap_type2_full_off_x, x),
                    f_sub_mesa(
                        cfg.kap_type2_full_off_x,
                        cfg.kap_type2_full_on_x,
                    ),
                )
            };
            let dz = f_sub_mesa(z, zbase);
            let frac_dz = if dz <= cfg.kap_type2_full_off_dz {
                0.0
            } else if dz >= cfg.kap_type2_full_on_dz {
                1.0
            } else {
                f_div_mesa(
                    f_sub_mesa(cfg.kap_type2_full_off_dz, dz),
                    f_sub_mesa(
                        cfg.kap_type2_full_off_dz,
                        cfg.kap_type2_full_on_dz,
                    ),
                )
            };
            frac_t2 = f_mul_mesa(f_mul_mesa(frac_t2, frac_x), frac_dz);
            #[allow(clippy::float_cmp)]
            if frac_t2 == 0.0 {
                dxc = 0.0;
                dxo = 0.0;
            }
            if !dxc.is_finite() || !dxo.is_finite() {
                return Ok(None);
            }
        }
        // `frac_t2` stays 1 when the C/O set is missing (as frozen); only a
        // zero fraction takes the direct route. `-0.0` is not produced: all
        // factors are >= 0 or NaN.
        #[allow(clippy::float_cmp)]
        Ok((frac_t2 == 0.0 && frac_t2.to_bits() == 0)
            .then_some((frac_t2, z_type1)))
    }

    /// `get1_kap_fixed_metal_results` with the table set found once.
    fn fixed_metal(
        &self,
        cfg: &KapConfig,
        z: f64,
        x: f64,
        log_rho: f64,
        log_t: f64,
    ) -> Result<(f64, f64, f64), KapError> {
        let zt = self.z_tables;
        let n = zt.len();
        if n == 1 || z >= zt[n - 1].z {
            return get_kap_for_x(cfg, &zt[n - 1], x, log_rho, log_t);
        }
        if z <= zt[0].z {
            return get_kap_for_x(cfg, &zt[0], x, log_rho, log_t);
        }
        let iz = (0..n - 1).find(|&i| z < zt[i + 1].z).ok_or(KapError::OutOfBounds(
            "non-finite or unbracketed Z in Get1_kap_fixed_metal_Results (#169, #1252)",
        ))?;
        let (z0, z1) = (zt[iz].z, zt[iz + 1].z);
        if z1 <= z0 {
            return Err(KapError::NumericalFailure(
                "non-increasing Z bracket in Get1_kap_fixed_metal_Results",
            ));
        }
        if z <= z0 {
            return get_kap_for_x(cfg, &zt[iz], x, log_rho, log_t);
        }
        if z >= z1 {
            return get_kap_for_x(cfg, &zt[iz + 1], x, log_rho, log_t);
        }
        if n >= 4 && cfg.cubic_interpolation_in_z {
            get_kap_for_x_z_cubic(cfg, zt, iz, z, x, log_rho, log_t)
        } else {
            get_kap_for_x_z_linear(cfg, zt, iz, z, z0, z1, x, log_rho, log_t)
        }
    }

    /// `combine_rad_with_conduction_with_hooks` (conduction on, no hooks).
    fn combine(
        &self,
        log_rho: f64,
        log_t: f64,
        zbar: f64,
        kap_rad: f64,
        dlnkap_rad_dln_rho: f64,
        dlnkap_rad_dln_t: f64,
    ) -> Result<(f64, f64, f64), KapError> {
        let (kap_ec, dlnkap_ec_dln_rho, dlnkap_ec_dln_t) =
            self.cond.eval(zbar, log_rho, log_t)?;
        if !kap_ec.is_finite() {
            return Err(KapError::NumericalFailure(
                "non-finite kap_ec in combine_rad_with_conduction",
            ));
        }
        let kap = f_div_mesa(
            1.0,
            f_add_mesa(f_div_mesa(1.0, kap_rad), f_div_mesa(1.0, kap_ec)),
        );
        let dlnkap_dln_rho = f_add_mesa(
            f_mul_mesa(f_div_mesa(kap, kap_rad), dlnkap_rad_dln_rho),
            f_mul_mesa(f_div_mesa(kap, kap_ec), dlnkap_ec_dln_rho),
        );
        let dlnkap_dln_t = f_add_mesa(
            f_mul_mesa(f_div_mesa(kap, kap_rad), dlnkap_rad_dln_t),
            f_mul_mesa(f_div_mesa(kap, kap_ec), dlnkap_ec_dln_t),
        );
        if !kap.is_finite() {
            return Err(KapError::NumericalFailure(
                "non-finite kap in combine_rad_with_conduction",
            ));
        }
        if !dlnkap_dln_rho.is_finite() {
            return Err(KapError::NumericalFailure(
                "non-finite dlnkap_dlnRho in combine_rad_with_conduction",
            ));
        }
        if !dlnkap_dln_t.is_finite() {
            return Err(KapError::NumericalFailure(
                "non-finite dlnkap_dlnT in combine_rad_with_conduction",
            ));
        }
        Ok((kap, dlnkap_dln_rho, dlnkap_dln_t))
    }
}

/// The `(table, weight)` pairs of `get_kap_for_x` (linear in `X`) for `x`
/// in `[0, 1]` and tables of increasing `X`.
fn x_weights(xt: &[KapXTable], x: f64) -> ([(usize, f64); 2], usize) {
    let m = xt.len();
    if m == 1 || x <= xt[0].x {
        return ([(0, 1.0), (0, 0.0)], 1);
    }
    if x >= xt[m - 1].x {
        return ([(m - 1, 1.0), (0, 0.0)], 1);
    }
    let ix = (0..m - 1).find(|&i| x < xt[i + 1].x).unwrap_or(m - 1);
    if ix == m - 1 {
        return ([(m - 1, 1.0), (0, 0.0)], 1);
    }
    let (x0, x1) = (xt[ix].x, xt[ix + 1].x);
    if x0 >= x {
        ([(ix, 1.0), (0, 0.0)], 1)
    } else if x1 <= x {
        ([(ix + 1, 1.0), (0, 0.0)], 1)
    } else {
        let beta = (x - x1) / (x0 - x1);
        ([(ix, beta), (ix + 1, 1.0 - beta)], 2)
    }
}

/// Every `X` table of every `Z` table has the same `log R` and `log T`
/// grid and bounds; `Z` and each table's `X` increase.
#[allow(clippy::float_cmp)]
fn one_grid(zt: &[KapZTable]) -> bool {
    let g = &zt[0].x_tables[0];
    zt.windows(2).all(|w| w[0].z < w[1].z)
        && zt.iter().all(|z| {
            !z.x_tables.is_empty()
                && z.x_tables.windows(2).all(|w| w[0].x < w[1].x)
                && z.x_tables.iter().all(|t| {
                    t.log_rs == g.log_rs
                        && t.log_ts == g.log_ts
                        && t.log_r_min == g.log_r_min
                        && t.log_r_max == g.log_r_max
                        && t.log_t_min == g.log_t_min
                        && t.log_t_max == g.log_t_max
                })
        })
}

/// `quintic_smootherstep` (`kap/private/kap_eval.f90`).
fn smootherstep(u: Ad) -> Ad {
    let u2 = u * u;
    let u3 = u2 * u;
    -(u3 * ((u * (u * (-6.0) + 15.0)) - 10.0))
}
