// SPDX-License-Identifier: GPL-3.0-only
//! The narrow MESA-facing interface, equivalent to GYRE's `gyre_mesa_m`
//! (`gyre/gyre/src/lib/gyre_mesa_m.fypp`): `init`, `set_constant`,
//! `set_model` and `get_modes`.
//!
//! Upstream keeps the parameters and the model in module `SAVE`
//! variables; here they live in one [`GyreMesa`] value. The bracket-search
//! mode counter `id_m` stays process-wide (`search.rs`).

use crate::ad::AdBvp;
use crate::constants::GyreConstants;
use crate::context::Context;
use crate::contour_search_m::contour_search;
use crate::ext_real::ExtR;
use crate::fcomplex::Cplx;
use crate::forum::{maxval, minval};
use crate::grid::Grid;
use crate::grid_refine::refine_grid;
use crate::minmod_search_m::minmod_search;
use crate::mode::Mode;
use crate::model::{read_mesa_model, EvolModel};
use crate::nad::NadBvp;
use crate::par::{
    select_par_1, select_par_v, GridPar, GyrePars, ModePar, ModelPar, NumPar,
    OscPar, RotPar, ScanPar,
};
use crate::prox::prox_search_limited;
use crate::rad::{GyreTap, NoTap, RadBvp};
use crate::search::{bracket_search, build_scan, check_scan, RealBvp};
use crate::GyreError;

/// Lightweight opt-in profiler gated on `GYRE_PROF=1` (zero output and a
/// single cached branch when unset).
pub(crate) mod prof {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::OnceLock;
    use std::time::Instant;

    static ENABLED: OnceLock<bool> = OnceLock::new();
    static AD_SCAN_NS: AtomicU64 = AtomicU64::new(0);
    static AD_ROOT_NS: AtomicU64 = AtomicU64::new(0);
    static FACTOR_R_CALLS: AtomicU64 = AtomicU64::new(0);
    static FACTOR_R_NS: AtomicU64 = AtomicU64::new(0);
    static FACTOR_C_CALLS: AtomicU64 = AtomicU64::new(0);
    static FACTOR_C_NS: AtomicU64 = AtomicU64::new(0);
    static DGEEV_CALLS: AtomicU64 = AtomicU64::new(0);
    static DGEEV_NS: AtomicU64 = AtomicU64::new(0);
    static ZGEEV_CALLS: AtomicU64 = AtomicU64::new(0);
    static ZGEEV_NS: AtomicU64 = AtomicU64::new(0);

    #[inline]
    pub(crate) fn enabled() -> bool {
        *ENABLED.get_or_init(|| {
            std::env::var_os("GYRE_PROF").is_some_and(|v| v == "1")
        })
    }

    #[inline]
    fn elapsed_ns(t0: Instant) -> u64 {
        u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX)
    }

    pub(crate) fn reset() {
        AD_SCAN_NS.store(0, Ordering::Relaxed);
        AD_ROOT_NS.store(0, Ordering::Relaxed);
        FACTOR_R_CALLS.store(0, Ordering::Relaxed);
        FACTOR_R_NS.store(0, Ordering::Relaxed);
        FACTOR_C_CALLS.store(0, Ordering::Relaxed);
        FACTOR_C_NS.store(0, Ordering::Relaxed);
        DGEEV_CALLS.store(0, Ordering::Relaxed);
        DGEEV_NS.store(0, Ordering::Relaxed);
        ZGEEV_CALLS.store(0, Ordering::Relaxed);
        ZGEEV_NS.store(0, Ordering::Relaxed);
    }

    #[inline]
    pub(crate) fn start() -> Option<Instant> {
        enabled().then(Instant::now)
    }

    #[inline]
    pub(crate) fn add_ad_scan(t0: Option<Instant>) {
        if let Some(t) = t0 {
            AD_SCAN_NS.fetch_add(elapsed_ns(t), Ordering::Relaxed);
        }
    }

    #[inline]
    pub(crate) fn add_ad_root(t0: Option<Instant>) {
        if let Some(t) = t0 {
            AD_ROOT_NS.fetch_add(elapsed_ns(t), Ordering::Relaxed);
        }
    }

    #[inline]
    pub(crate) fn add_factor(is_cplx: bool, t0: Option<Instant>) {
        if let Some(t) = t0 {
            let ns = elapsed_ns(t);
            if is_cplx {
                FACTOR_C_CALLS.fetch_add(1, Ordering::Relaxed);
                FACTOR_C_NS.fetch_add(ns, Ordering::Relaxed);
            } else {
                FACTOR_R_CALLS.fetch_add(1, Ordering::Relaxed);
                FACTOR_R_NS.fetch_add(ns, Ordering::Relaxed);
            }
        }
    }

    #[inline]
    pub(crate) fn add_dgeev(t0: Option<Instant>) {
        if let Some(t) = t0 {
            DGEEV_CALLS.fetch_add(1, Ordering::Relaxed);
            DGEEV_NS.fetch_add(elapsed_ns(t), Ordering::Relaxed);
        }
    }

    #[inline]
    pub(crate) fn add_zgeev(t0: Option<Instant>) {
        if let Some(t) = t0 {
            ZGEEV_CALLS.fetch_add(1, Ordering::Relaxed);
            ZGEEV_NS.fetch_add(elapsed_ns(t), Ordering::Relaxed);
        }
    }

    #[allow(clippy::cast_precision_loss)]
    fn ms(ns: u64) -> f64 {
        (ns as f64) * 1.0e-6
    }

    #[allow(clippy::cast_precision_loss, clippy::too_many_arguments)]
    pub(crate) fn report(
        l: i32,
        n_gr: usize,
        n_scan: usize,
        n_ad: usize,
        n_nad: usize,
        setup_ns: u64,
        ad_ns: u64,
        nad_ns: u64,
        total_ns: u64,
    ) {
        let ad_scan = AD_SCAN_NS.load(Ordering::Relaxed);
        let ad_root = AD_ROOT_NS.load(Ordering::Relaxed);
        let fr_n = FACTOR_R_CALLS.load(Ordering::Relaxed);
        let fr_ns = FACTOR_R_NS.load(Ordering::Relaxed);
        let fc_n = FACTOR_C_CALLS.load(Ordering::Relaxed);
        let fc_ns = FACTOR_C_NS.load(Ordering::Relaxed);
        let dg_n = DGEEV_CALLS.load(Ordering::Relaxed);
        let dg_ns = DGEEV_NS.load(Ordering::Relaxed);
        let zg_n = ZGEEV_CALLS.load(Ordering::Relaxed);
        let zg_ns = ZGEEV_NS.load(Ordering::Relaxed);
        eprintln!(
            "GYRE_PROF l={l} n_gr={n_gr} n_scan={n_scan} n_ad={n_ad} \
             n_nad={n_nad} setup_ms={:.2} ad_ms={:.2} ad_scan_ms={:.2} \
             ad_root_ms={:.2} nad_ms={:.2} total_ms={:.2} \
             factor_r={fr_n}({:.2}ms) factor_c={fc_n}({:.2}ms) \
             dgeev={dg_n}({:.2}ms) zgeev={zg_n}({:.2}ms)",
            ms(setup_ns),
            ms(ad_ns),
            ms(ad_scan),
            ms(ad_root),
            ms(nad_ns),
            ms(total_ns),
            ms(fr_ns),
            ms(fc_ns),
            ms(dg_ns),
            ms(zg_ns),
        );
    }

    pub(crate) fn elapsed_since(t0: Option<Instant>) -> u64 {
        t0.map_or(0, elapsed_ns)
    }
}

/// `[l, n_p, n_g, n_pg, n]` of a mode (the `MODE_AD`/`MODE_NAD` taps).
fn mode_ints(md: &Mode<'_>) -> [i64; 5] {
    [
        i64::from(md.wave.l),
        i64::from(md.n_p),
        i64::from(md.n_g),
        i64::from(md.n_pg),
        i64::try_from(md.wave.n).unwrap_or(i64::MAX),
    ]
}

/// Which parameter sets `get_par` is asked for (the `PRESENT` flags).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ParSel {
    /// `model_par`.
    pub model: bool,
    /// `mode_par`.
    pub mode: bool,
    /// `rot_par`.
    pub rot: bool,
    /// `num_par`.
    pub num: bool,
    /// `grid_par`.
    pub grid: bool,
    /// `scan_par`.
    pub scan: bool,
}

/// GYRE's MESA library state.
#[derive(Debug, Clone)]
pub struct GyreMesa {
    /// Constants (`set_constant`).
    pub constants: GyreConstants,
    /// Parameters read by `init`.
    pub pars: GyrePars,
    model: Option<EvolModel>,
}

impl GyreMesa {
    /// `init(file)` (`gyre_mesa_m.fypp:82-112`) from the input file's text:
    /// `init_math`, then the seven `read_*_par` calls.
    ///
    /// # Errors
    ///
    /// Namelist errors.
    pub fn init(gyre_in: &str) -> Result<Self, GyreError> {
        // `call set_log_level('WARN')` (`lib/gyre_mesa_m.fypp:92`).
        crate::util::set_log_level("WARN")?;
        Ok(Self {
            constants: GyreConstants::new(),
            pars: GyrePars::parse(gyre_in)?,
            model: None,
        })
    }

    /// `set_constant(name, value)` for a real constant.
    ///
    /// # Errors
    ///
    /// Unknown constant names.
    pub fn set_constant(
        &mut self,
        name: &str,
        value: f64,
    ) -> Result<(), GyreError> {
        self.constants.set_real(name, value)
    }

    /// `set_constant(name, value)` for a character constant.
    ///
    /// # Errors
    ///
    /// Unknown constant names.
    pub fn set_constant_str(
        &mut self,
        name: &str,
        value: &str,
    ) -> Result<(), GyreError> {
        self.constants.set_char(name, value)
    }

    /// `set_model(global_data, point_data, version)`
    /// (`gyre_mesa_m.fypp:224-240`). `point_data[k]` holds the columns of
    /// point `k` (`point_data(:, k+1)` upstream).
    ///
    /// # Errors
    ///
    /// Model construction errors.
    pub fn set_model(
        &mut self,
        global_data: &[f64],
        point_data: &[Vec<f64>],
        version: i32,
    ) -> Result<(), GyreError> {
        self.model = None;
        self.model = Some(EvolModel::from_mesa(
            &self.pars.model,
            global_data,
            point_data,
            version,
            &self.constants,
        )?);
        Ok(())
    }

    /// `get_par(model_par, mode_par, osc_par, rot_par, num_par, grid_par,
    /// scan_par)` (`gyre_mesa_m.fypp:137-162`): a copy of the parameter
    /// sets. Upstream guards the `osc_par` copy with `PRESENT(model_par)`
    /// (line 152, a copy-paste slip) and `PRESENT` of an absent optional is
    /// not defined, so `osc` is returned only when `model` is requested.
    #[must_use]
    pub fn get_par(&self, want: ParSel) -> GyrePars {
        let p = &self.pars;
        GyrePars {
            model: if want.model {
                p.model.clone()
            } else {
                ModelPar::default()
            },
            mode: if want.mode {
                p.mode.clone()
            } else {
                Vec::new()
            },
            // Upstream bug reproduced: #1359 (gyre_mesa_m.fypp:152).
            osc: if want.model {
                p.osc.clone()
            } else {
                Vec::new()
            },
            rot: if want.rot { p.rot.clone() } else { Vec::new() },
            num: if want.num { p.num.clone() } else { Vec::new() },
            grid: if want.grid {
                p.grid.clone()
            } else {
                Vec::new()
            },
            scan: if want.scan {
                p.scan.clone()
            } else {
                Vec::new()
            },
        }
    }

    /// `set_par(...)` (`gyre_mesa_m.fypp:166-191`): `None` is an absent
    /// optional argument. Upstream guards the `osc_par` assignment with
    /// `PRESENT(model_par)` (line 181), which is reproduced (#1359); with `model`
    /// present and `osc` absent upstream reads an absent argument, so that
    /// case is an explicit error.
    ///
    /// # Errors
    ///
    /// [`GyreError::Assert`] for `model` present without `osc`.
    #[allow(clippy::too_many_arguments)]
    pub fn set_par(
        &mut self,
        model: Option<ModelPar>,
        mode: Option<Vec<ModePar>>,
        osc: Option<Vec<OscPar>>,
        rot: Option<Vec<RotPar>>,
        num: Option<Vec<NumPar>>,
        grid: Option<Vec<GridPar>>,
        scan: Option<Vec<ScanPar>>,
    ) -> Result<(), GyreError> {
        if let Some(m) = model {
            // Upstream bug reproduced: #1359 (gyre_mesa_m.fypp:181).
            let o = osc.ok_or(GyreError::Assert(
                "set_par: osc_par absent while model_par is present (gyre_mesa_m.fypp:181, #1359)",
            ))?;
            self.pars.model = m;
            self.pars.osc = o;
        }
        if let Some(v) = mode {
            self.pars.mode = v;
        }
        if let Some(v) = rot {
            self.pars.rot = v;
        }
        if let Some(v) = num {
            self.pars.num = v;
        }
        if let Some(v) = grid {
            self.pars.grid = v;
        }
        if let Some(v) = scan {
            self.pars.scan = v;
        }
        Ok(())
    }

    /// `read_model(file)` (`gyre_mesa_m.fypp:195-220`) from the file's
    /// contents; `file` is recorded in the model parameters.
    ///
    /// # Errors
    ///
    /// Errors of `read_mesa_model`.
    pub fn read_model(
        &mut self,
        file: &str,
        contents: &str,
    ) -> Result<(), GyreError> {
        self.model = None;
        self.pars.model.file = file.chars().take(256).collect();
        self.model = Some(read_mesa_model(
            &self.pars.model,
            contents,
            &self.constants,
        )?);
        Ok(())
    }

    /// The current model.
    #[must_use]
    pub fn model(&self) -> Option<&EvolModel> {
        self.model.as_ref()
    }

    /// `get_modes(l, user_sub, ipar, rpar)` (`gyre_mesa_m.fypp:244-482`).
    /// `user_sub` returns the upstream `retcode`, which `gyre_mesa_m` ignores.
    ///
    /// # Errors
    ///
    /// Upstream `ASSERT`/`ABORT`s and the errors of every stage.
    pub fn get_modes(
        &mut self,
        l: i32,
        user_sub: &mut dyn FnMut(&Mode<'_>) -> Result<i32, GyreError>,
    ) -> Result<(), GyreError> {
        self.get_modes_tapped_limited(l, None, user_sub, &mut NoTap)
    }

    /// [`Self::get_modes`] that stops the nonadiabatic `AD` proximity search
    /// once `max_modes` modes have been passed to `user_sub` (when `Some`).
    /// Preserves every printed mode, order, and value bit-for-bit.
    ///
    /// # Errors
    ///
    /// As [`Self::get_modes`].
    pub fn get_modes_limited(
        &mut self,
        l: i32,
        max_modes: Option<usize>,
        user_sub: &mut dyn FnMut(&Mode<'_>) -> Result<i32, GyreError>,
    ) -> Result<(), GyreError> {
        self.get_modes_tapped_limited(l, max_modes, user_sub, &mut NoTap)
    }

    /// [`Self::get_modes`] with an observer of intermediate values.
    ///
    /// # Errors
    ///
    /// As [`Self::get_modes`].
    pub fn get_modes_tapped(
        &mut self,
        l: i32,
        user_sub: &mut dyn FnMut(&Mode<'_>) -> Result<i32, GyreError>,
        tap: &mut dyn GyreTap,
    ) -> Result<(), GyreError> {
        self.get_modes_tapped_limited(l, None, user_sub, tap)
    }

    /// [`Self::get_modes_tapped`] with an optional early-stop cap on emitted
    /// nonadiabatic modes in the `AD` proximity search.
    ///
    /// # Errors
    ///
    /// As [`Self::get_modes`].
    #[allow(clippy::too_many_lines)]
    pub fn get_modes_tapped_limited(
        &mut self,
        l: i32,
        max_modes: Option<usize>,
        user_sub: &mut dyn FnMut(&Mode<'_>) -> Result<i32, GyreError>,
        tap: &mut dyn GyreTap,
    ) -> Result<(), GyreError> {
        // gyre_mesa_m.fypp:280 then :284: the model assertion comes first
        let ml = self
            .model
            .as_ref()
            .ok_or(GyreError::Assert("No model provided"))?;
        if self.constants.gyre_dir.is_empty() {
            return Err(GyreError::Assert(
                "The GYRE_DIR environment variable is not set",
            ));
        }
        let k = &self.constants;
        let pars = &self.pars;
        for (i, md_p) in pars.mode.iter().enumerate() {
            if md_p.l != l {
                continue;
            }
            let p_on = prof::enabled();
            if p_on {
                prof::reset();
            }
            let p_tot = prof::start();
            let p_setup = prof::start();
            tap.mode_par(md_p.l, i + 1);
            let os_p = select_par_1(&pars.osc, &md_p.tag)?;
            let rt_p = select_par_1(&pars.rot, &md_p.tag)?;
            let nm_p = select_par_1(&pars.num, &md_p.tag)?;
            let gr_p = select_par_1(&pars.grid, &md_p.tag)?;
            let sc_p = select_par_v(&pars.scan, &md_p.tag)?;

            // gr = grid_t(ml_m, gr_p_sel) (grid_scaffold_m.fypp:54-82)
            let mut gr = match gr_p.scaffold_src.as_str() {
                "MODEL" => Grid::nest(&ml.gr, gr_p.x_i, gr_p.x_o),
                "FILE" => Grid::from_file(
                    &gr_p.file,
                    &gr_p.file_format,
                    &ml.gr,
                    gr_p.x_i,
                    gr_p.x_o,
                )?,
                _ => return Err(GyreError::Abort("invalid scaffold_src")),
            };
            let cx = Context::new(ml, k, &gr, md_p, &os_p, &rt_p)?;
            let omega_re = build_scan(&cx, &sc_p, "REAL")?;
            let omega_im = build_scan(&cx, &sc_p, "IMAG")?;
            refine_grid(&mut gr, &cx, &omega_re, &gr_p, &os_p)?;
            tap.grid_scan(&gr, &omega_re);
            let (omega_min, omega_max) = if nm_p.restrict_roots {
                (minval(&omega_re), maxval(&omega_re))
            } else {
                (-f64::MAX, f64::MAX)
            };
            check_scan(&cx, &gr, &omega_re, md_p)?;
            let setup_ns = prof::elapsed_since(p_setup);
            let nonad = os_p.nonadiabatic;
            // Adiabatic modes stored for the nonadiabatic search
            // (omega_ad(:n_ad), id_ad(:n_ad); gyre_mesa_m.fypp:336-340).
            let mut omega_ad: Vec<Cplx> = Vec::new();
            let mut id_ad: Vec<i32> = Vec::new();
            let p_ad = prof::start();
            if os_p.adiabatic {
                if md_p.l == 0 && os_p.reduce_order {
                    let mut bp = RadBvp::new(&cx, &gr, md_p, &nm_p, &os_p)?;
                    run_ad_bracket(
                        &mut bp,
                        md_p,
                        &nm_p,
                        &omega_re,
                        omega_min,
                        omega_max,
                        nonad,
                        &mut omega_ad,
                        &mut id_ad,
                        user_sub,
                        tap,
                    )?;
                } else {
                    let mut bp = AdBvp::new(&cx, &gr, md_p, &nm_p, &os_p)?;
                    run_ad_bracket(
                        &mut bp,
                        md_p,
                        &nm_p,
                        &omega_re,
                        omega_min,
                        omega_max,
                        nonad,
                        &mut omega_ad,
                        &mut id_ad,
                        user_sub,
                        tap,
                    )?;
                }
            }
            let ad_ns = prof::elapsed_since(p_ad);
            let p_nad = prof::start();
            let mut n_nad = 0_usize;
            if nonad {
                let mut bp = NadBvp::new(&cx, &gr, md_p, &nm_p, &os_p)?;
                let mut mode_taps: Vec<(Cplx, [i64; 5])> = Vec::new();
                // process_mode_nad (gyre_mesa_m.fypp:450-470)
                let mut process = |md: &Mode<'_>,
                                   _n_iter: i32,
                                   _chi: ExtR|
                 -> Result<(), GyreError> {
                    n_nad += 1;
                    mode_taps.push((md.wave.omega, mode_ints(md)));
                    let _retcode = user_sub(md)?;
                    Ok(())
                };
                // gyre/gyre/src/lib/gyre_mesa_m.fypp:371-398
                match nm_p.nad_search.as_str() {
                    "AD" => {
                        if !os_p.adiabatic {
                            return Err(GyreError::Assert(
                                "No adiabatic modes to start from",
                            ));
                        }
                        prox_search_limited(
                            &mut bp,
                            &omega_ad,
                            &id_ad,
                            omega_min,
                            omega_max,
                            &nm_p,
                            max_modes,
                            tap,
                            &mut process,
                        )?;
                    }
                    "MINMOD" => {
                        if omega_re.len() > 2 {
                            minmod_search(
                                &mut bp,
                                &omega_re,
                                omega_min,
                                omega_max,
                                &nm_p,
                                tap,
                                &mut process,
                            )?;
                        }
                    }
                    "CONTOUR" => {
                        if omega_re.len() > 2 && omega_im.len() > 2 {
                            let i_md = i32::try_from(i + 1).map_err(|_| {
                                GyreError::Abort("too many mode parameters")
                            })?;
                            contour_search(
                                &mut bp,
                                &omega_re,
                                &omega_im,
                                omega_min,
                                omega_max,
                                i_md,
                                &nm_p,
                                tap,
                                &mut process,
                            )?;
                        }
                    }
                    _ => return Err(GyreError::Abort("Invalid nad_start")),
                }
                drop(process);
                for (w, ints) in mode_taps {
                    tap.mode_nad(w, ints);
                }
            }
            if p_on {
                let nad_ns = prof::elapsed_since(p_nad);
                let total_ns = prof::elapsed_since(p_tot);
                prof::report(
                    l,
                    gr.n(),
                    omega_re.len(),
                    omega_ad.len(),
                    n_nad,
                    setup_ns,
                    ad_ns,
                    nad_ns,
                    total_ns,
                );
            }
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn run_ad_bracket<'a, B: RealBvp<'a>>(
    bp: &mut B,
    md_p: &ModePar,
    nm_p: &NumPar,
    omega_re: &[f64],
    omega_min: f64,
    omega_max: f64,
    nonad: bool,
    omega_ad: &mut Vec<Cplx>,
    id_ad: &mut Vec<i32>,
    user_sub: &mut dyn FnMut(&Mode<'_>) -> Result<i32, GyreError>,
    tap: &mut dyn GyreTap,
) -> Result<(), GyreError> {
    match nm_p.ad_search.as_str() {
        "BRACKET" => {
            if omega_re.len() > 2 {
                let n_pg_min = md_p.n_pg_min;
                let n_pg_max = md_p.n_pg_max;
                let mut mode_taps: Vec<(Cplx, [i64; 5])> = Vec::new();
                // process_mode_ad (gyre_mesa_m.fypp:408-446)
                let mut process = |md: &Mode<'_>,
                                   _n_iter: i32,
                                   _chi: ExtR|
                 -> Result<(), GyreError> {
                    if md.n_pg < n_pg_min || md.n_pg > n_pg_max {
                        return Ok(());
                    }
                    mode_taps.push((md.wave.omega, mode_ints(md)));
                    if nonad {
                        omega_ad.push(md.wave.omega);
                        id_ad.push(md.wave.id);
                    } else {
                        let _retcode = user_sub(md)?;
                    }
                    Ok(())
                };
                bracket_search(
                    bp,
                    omega_re,
                    omega_min,
                    omega_max,
                    nm_p,
                    tap,
                    &mut process,
                )?;
                drop(process);
                for (w, ints) in mode_taps {
                    tap.mode_ad(w, ints);
                }
            }
            Ok(())
        }
        _ => Err(GyreError::Abort("Invalid ad_search")),
    }
}

/// Parsed MESA-format `.gyre` model `(global_data, point_data, version)`.
pub type MesaModelInputs = (Vec<f64>, Vec<Vec<f64>>, i32);

/// Parses a MESA-format `.gyre` model string into `(global_data, point_data, version)`
/// matching `gyre/test/src/test_gyre.f90:66-108`.
///
/// Accepts only version `1` (`4` or `5` header fields), `19`, or `100`
/// (`5` header fields), and requires exactly `18` data columns per point row.
///
/// # Errors
/// Returns [`GyreError::Abort`] if the header, version (`Unrecognized MESA
/// file version`), point count, column count, row index, or numeric tokens are
/// malformed.
pub fn parse_mesa_model_inputs(
    contents: &str,
) -> Result<MesaModelInputs, GyreError> {
    const TEST_GYRE_POINT_COLS: usize = 18;
    let mut lines = contents.lines().filter(|l| !l.trim().is_empty());
    let head_line = lines
        .next()
        .ok_or(GyreError::Abort("Empty MESA GYRE model file"))?;
    let head: Vec<&str> = head_line.split_whitespace().collect();
    if head.len() != 4 && head.len() != 5 {
        return Err(GyreError::Abort("Malformed MESA GYRE model header"));
    }
    let n: usize = head[0].parse().map_err(|_| {
        GyreError::Abort("Invalid mesh count in MESA GYRE header")
    })?;
    let global_data = vec![
        crate::model::parse_real(head[1])?,
        crate::model::parse_real(head[2])?,
        crate::model::parse_real(head[3])?,
    ];
    let version: i32 = if head.len() == 4 {
        1
    } else {
        head[4].parse().map_err(|_| {
            GyreError::Abort("Invalid version in MESA GYRE header")
        })?
    };
    if !matches!(version, 1 | 19 | 100) {
        return Err(GyreError::Abort("Unrecognized MESA file version"));
    }

    let mut point_data = Vec::with_capacity(n);
    for expected_k in 1..=n {
        let row_line = lines
            .next()
            .ok_or(GyreError::Abort("Unexpected EOF in MESA GYRE model"))?;
        let cols: Vec<&str> = row_line.split_whitespace().collect();
        if cols.len() != TEST_GYRE_POINT_COLS + 1 {
            return Err(GyreError::Abort(
                "Expected 18 point_data columns in MESA GYRE model row",
            ));
        }
        let k_chk: usize = cols[0].parse().map_err(|_| {
            GyreError::Abort("Invalid zone index in MESA GYRE row")
        })?;
        if k_chk != expected_k {
            return Err(GyreError::Abort(
                "Non-sequential zone index in MESA GYRE row",
            ));
        }
        let mut row = Vec::with_capacity(TEST_GYRE_POINT_COLS);
        for tok in &cols[1..] {
            row.push(crate::model::parse_real(tok)?);
        }
        point_data.push(row);
    }

    Ok((global_data, point_data, version))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_model(header: &str, n_cols: usize) -> String {
        let cols = (1..=n_cols)
            .map(|c| format!("{c}.0"))
            .collect::<Vec<_>>()
            .join(" ");
        format!("{header}\n1 {cols}\n")
    }

    #[test]
    fn parse_mesa_model_inputs_accepts_versions_1_19_100_with_18_cols() {
        for (hdr, expected_ver) in [
            ("1 1.0 2.0 3.0", 1),
            ("1 1.0 2.0 3.0 1", 1),
            ("1 1.0 2.0 3.0 19", 19),
            ("1 1.0 2.0 3.0 100", 100),
        ] {
            let (glob, pts, ver) =
                parse_mesa_model_inputs(&sample_model(hdr, 18))
                    .expect("accepted version");
            assert_eq!(glob, vec![1.0, 2.0, 3.0]);
            assert_eq!(ver, expected_ver);
            assert_eq!(pts.len(), 1);
            assert_eq!(pts[0].len(), 18);
        }
    }

    #[test]
    fn parse_mesa_model_inputs_rejects_unsupported_versions_and_col_counts() {
        for bad_hdr in
            ["1 1.0 2.0 3.0 2", "1 1.0 2.0 3.0 101", "1 1.0 2.0 3.0 120"]
        {
            let err = parse_mesa_model_inputs(&sample_model(bad_hdr, 18))
                .expect_err("must reject version");
            assert!(
                matches!(
                    err,
                    GyreError::Abort("Unrecognized MESA file version")
                ),
                "unexpected error for {bad_hdr}: {err:?}"
            );
        }
        for bad_cols in [17, 19] {
            let err = parse_mesa_model_inputs(&sample_model(
                "1 1.0 2.0 3.0 19",
                bad_cols,
            ))
            .expect_err("must reject wrong column count");
            assert!(
                matches!(err, GyreError::Abort(_)),
                "unexpected error for {bad_cols} cols: {err:?}"
            );
        }
    }
}
