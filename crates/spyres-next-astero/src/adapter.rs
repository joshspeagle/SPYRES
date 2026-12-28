// SPDX-License-Identifier: GPL-3.0-or-later
//! Observable extraction, `inlist` / parameter-table forwarding to
//! `spyres-astero`, and clean-state per-trial configuration mapping.

use std::path::Path;

use spyres_astero::inlist::controls::{
    AsteroParamSet, AsteroSearchControls, MAX_CONSTRAINTS,
};
use spyres_astero::inlist::parser::parse_astero_search_controls;
use spyres_next_engine::state::{Derived, State};
use spyres_next_num::{Exact, MathPolicy};
use spyres_next_star::consts::{G, L_SUN, M_SUN, R_SUN, YEAR};
use spyres_next_star::mlt::MixClass;
use spyres_next_star::overshoot::{
    BdyLoc, OvershootSet, Scheme, ZoneLoc, ZoneType,
};
use spyres_next_star::photosphere::{photosphere, teff_and_l};
use spyres_next_star::physics::face_masses;
use spyres_next_star::report::{Report, ReportControls};
use spyres_next_star::species::Species;
use spyres_next_star::StarConfig;

/// MESA `26.4.1` `star/defaults/controls.defaults:7875` `nu_max_sun` (`uHz`).
pub const STAR_NU_MAX_SUN: f64 = 3078.0;
/// MESA `26.4.1` `star/defaults/controls.defaults:7876` `delta_nu_sun` (`uHz`).
pub const STAR_DELTA_NU_SUN: f64 = 134.91;
/// MESA `26.4.1` `star/defaults/controls.defaults:7877` `astero_Teff_sun` (`K`).
pub const STAR_TEFF_SUN_ASTERO: f64 = 5772.0;

/// Surface-averaged mass fractions matching MESA's `surface_avg_x` over
/// `surface_avg_abundance_dq` (`star/private/star_utils.f90:3611-3629`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurfaceAbundances {
    /// `s% surface_h1`.
    pub h1: f64,
    /// `s% surface_he3`.
    pub he3: f64,
    /// `s% surface_he4`.
    pub he4: f64,
}

impl SurfaceAbundances {
    /// Extracts `surface_h1`, `surface_he3`, and `surface_he4` from `state`
    /// `surface_avg_x` over `surface_avg_abundance_dq`.
    #[must_use]
    pub fn from_state(
        state: &State,
        species: &Species,
        surface_avg_abundance_dq: f64,
    ) -> Self {
        let ctl = ReportControls {
            surface_avg_abundance_dq,
            ..ReportControls::default()
        };
        let rep = Report::new(state, species, &[], ctl);
        Self {
            h1: rep.surface_avg_x(Some(species.h1)),
            he3: rep.surface_avg_x(species.index("he3")),
            he4: rep.surface_avg_x(Some(species.he4)),
        }
    }

    /// Surface `(X, Y, Z)` matching the standard `astero` extras formula:
    /// `X = max(surface_h1, 1e-10)`, `Y = surface_he3 + surface_he4`,
    /// `Z = clamp(1 - X - Y, 1e-99, 1)`.
    #[must_use]
    pub fn xyz(self) -> (f64, f64, f64) {
        let x = self.h1.max(1.0e-10);
        let y = self.he3 + self.he4;
        let z = (1.0 - x - y).clamp(1.0e-99, 1.0);
        (x, y, z)
    }

    /// Surface `Z / X` matching MESA's `set_constraint_value('surface_Z_div_X')`.
    #[must_use]
    pub fn z_div_x(self) -> f64 {
        let (x, _, z) = self.xyz();
        z / x
    }

    /// Surface `Y` matching MESA's `set_constraint_value('surface_He')`.
    #[must_use]
    pub fn surface_he(self) -> f64 {
        self.he3 + self.he4
    }

    /// `[M/H] = log10((Z/X) / (Z/X)_sun)` matching
    /// `set_constraint_value('M_H')`.
    #[must_use]
    pub fn m_h(self, z_div_x_solar: f64) -> f64 {
        spyres_math::log10(self.z_div_x() / z_div_x_solar)
    }
}

/// Scalar stellar observables handed to `spyres-astero` with MESA's exact
/// definitions (`star/private/report.f90:329-364`,
/// `star/private/star_utils.f90:1094-1207`,
/// `astero/private/extras_support.f90:155-156, 671-695`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AsteroObservables {
    /// Total stellar mass `mstar / M_sun`.
    pub mass_msun: f64,
    /// Photospheric radius `R_phot / R_sun`.
    pub radius_rsun: f64,
    /// `log10(R_phot / R_sun)`.
    pub log_r: f64,
    /// Photospheric luminosity `L_phot / L_sun`.
    pub lum_lsun: f64,
    /// `log10(L_phot / L_sun)`.
    pub log_l: f64,
    /// Photospheric black-body effective temperature `Teff` (K).
    pub teff_k: f64,
    /// Surface gravity `log10(G * mstar / R_phot^2)` (cgs).
    pub log_g: f64,
    /// Surface mass fractions (`h1`, `he3`, `he4`).
    pub surface: SurfaceAbundances,
    /// Surface metallicity ratio `Z / X`.
    pub surface_z_div_x: f64,
    /// Stellar age in Julian years (`yr`).
    pub age_yr: f64,
    /// Large frequency separation `delta_nu` (`uHz`).
    pub delta_nu_uhz: f64,
    /// Frequency of maximum oscillation power `nu_max` (`uHz`).
    pub nu_max_uhz: f64,
    /// Optional base radius of the surface convection zone (`R_sun`).
    pub rcz_rsun: Option<f64>,
}

/// Options governing solar reference constants and `delta_nu` formula in
/// [`AsteroObservables::from_slices`] and [`AsteroObservables::from_state`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObservableOptions {
    /// Use scaled-solar `delta_nu` instead of the asymptotic acoustic integral
    /// (`get_delta_nu_from_scaled_solar`, default `false`).
    pub delta_nu_from_scaled_solar: bool,
    /// Solar reference `delta_nu_sun` (`uHz`).
    pub delta_nu_sun: f64,
    /// Solar reference `nu_max_sun` (`uHz`).
    pub nu_max_sun: f64,
    /// Solar reference `Teff_sun` (K).
    pub teff_sun: f64,
    /// `surface_avg_abundance_dq` (`controls.defaults:847`).
    pub surface_avg_abundance_dq: f64,
    /// `(tau_factor, tau_base)` for photosphere placement.
    pub tau: (f64, f64),
}

impl Default for ObservableOptions {
    fn default() -> Self {
        Self {
            delta_nu_from_scaled_solar: false,
            delta_nu_sun: STAR_DELTA_NU_SUN,
            nu_max_sun: STAR_NU_MAX_SUN,
            teff_sun: STAR_TEFF_SUN_ASTERO,
            surface_avg_abundance_dq: 1.0e-8,
            tau: (1.0, 2.0 / 3.0),
        }
    }
}

/// Computes `(acoustic_radius_s, delta_nu_uhz, nu_max_uhz)` matching frozen
/// `spyres_star::io::report::eval_astero_report_scalars`
/// (`star/private/report.f90:329-354`).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn eval_astero_scalars_exact(
    r_cm: &[f64],
    r_center_cm: f64,
    csound: &[f64],
    mstar_g: f64,
    r_phot_cm: f64,
    l_phot_erg_s: f64,
    teff_phot_k: f64,
    opts: &ObservableOptions,
) -> (f64, f64, f64) {
    let nz = r_cm.len().min(csound.len());
    if nz == 0 {
        return (0.0, 0.0, 0.0);
    }
    let dr_div_cs: Vec<f64> = (0..nz)
        .map(|k| {
            let dr = if k + 1 == nz {
                r_cm[k] - r_center_cm
            } else {
                r_cm[k] - r_cm[k + 1]
            };
            dr / csound[k].max(1.0e-99)
        })
        .collect();
    let mut acoustic_r = 0.0;
    if r_phot_cm >= r_cm[0] {
        acoustic_r = dr_div_cs.iter().sum::<f64>()
            + (r_phot_cm - r_cm[0]) / csound[0].max(1.0e-99);
    } else {
        for k in 1..nz {
            if r_phot_cm > r_cm[k] {
                acoustic_r = dr_div_cs[k..nz].iter().sum::<f64>()
                    + (r_phot_cm - r_cm[k]) / csound[k - 1].max(1.0e-99);
                break;
            }
        }
    }
    let star_mass = mstar_g / M_SUN;
    let r_rsun = r_phot_cm / R_SUN;
    let l_lsun = l_phot_erg_s / L_SUN;
    let delta_nu = if !opts.delta_nu_from_scaled_solar {
        if acoustic_r > 0.0 {
            1.0e6 / (2.0 * acoustic_r)
        } else {
            0.0
        }
    } else if l_lsun > 0.0 && opts.teff_sun > 0.0 {
        opts.delta_nu_sun
            * star_mass.max(0.0).sqrt()
            * spyres_math::pow3(teff_phot_k / opts.teff_sun)
            / spyres_math::pow(l_lsun, 0.75)
    } else {
        0.0
    };
    let nu_max = if r_rsun > 0.0 && opts.teff_sun > 0.0 {
        opts.nu_max_sun * star_mass
            / (r_rsun
                * r_rsun
                * (teff_phot_k.max(0.0) / opts.teff_sun).sqrt().max(1.0e-99))
    } else {
        0.0
    };
    (acoustic_r, delta_nu, nu_max)
}

/// Locates the base of the outermost convective zone between `0.25 Rsun` and
/// `0.9 Rsun`, matching `set_constraint_value('Rcz')`.
#[must_use]
pub fn find_rcz_rsun(r_cm: &[f64], mix_class: &[MixClass]) -> Option<f64> {
    let nz = r_cm.len().min(mix_class.len());
    for i in 0..nz.saturating_sub(1) {
        if mix_class[i + 1] != MixClass::Convective
            && mix_class[i] == MixClass::Convective
            && r_cm[i + 1] > 0.25 * R_SUN
            && r_cm[i] < 0.9 * R_SUN
        {
            return Some(r_cm[i] / R_SUN);
        }
    }
    None
}

impl AsteroObservables {
    /// Constructs observables from explicit profile slices (pure, useful for
    /// exact oracle tests against frozen `spyres-star`).
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn from_slices(
        r_cm: &[f64],
        r_center_cm: f64,
        csound: &[f64],
        mstar_g: f64,
        r_phot_cm: f64,
        l_phot_erg_s: f64,
        teff_k: f64,
        age_s: f64,
        surface: SurfaceAbundances,
        mix_class: Option<&[MixClass]>,
        opts: &ObservableOptions,
    ) -> Self {
        let mass_msun = mstar_g / M_SUN;
        let radius_rsun = r_phot_cm / R_SUN;
        let lum_lsun = l_phot_erg_s / L_SUN;
        let log_r = spyres_math::log10(radius_rsun.max(1.0e-99));
        let log_l = spyres_math::log10(lum_lsun.max(1.0e-99));
        let g_phot = G * mstar_g / (r_phot_cm * r_phot_cm).max(1.0e-99);
        let log_g = spyres_math::log10(g_phot.max(1.0e-99));
        let (_, delta_nu_uhz, nu_max_uhz) = eval_astero_scalars_exact(
            r_cm,
            r_center_cm,
            csound,
            mstar_g,
            r_phot_cm,
            l_phot_erg_s,
            teff_k,
            opts,
        );
        let rcz_rsun = mix_class.and_then(|mc| find_rcz_rsun(r_cm, mc));
        Self {
            mass_msun,
            radius_rsun,
            log_r,
            lum_lsun,
            log_l,
            teff_k,
            log_g,
            surface,
            surface_z_div_x: surface.z_div_x(),
            age_yr: age_s / YEAR,
            delta_nu_uhz,
            nu_max_uhz,
            rcz_rsun,
        }
    }

    /// Extracts observables directly from a `spyres-next-engine` [`State`]
    /// and its evaluated [`Derived`] microphysics.
    #[must_use]
    pub fn from_state(
        state: &State,
        derived: &Derived,
        species: &Species,
        mix_class: Option<&[MixClass]>,
        opts: &ObservableOptions,
    ) -> Self {
        let nz = state.n_zones();
        let r_cm: Vec<f64> =
            state.ln_r.iter().map(|v| Exact::exp(*v)).collect();
        let m_faces = face_masses(&state.dm);
        let mstar_g = m_faces.first().copied().unwrap_or(0.0) + state.inner.m;
        let rmid = spyres_next_star::rotation_hook::rmid::<Exact>(
            &r_cm,
            state.inner.r,
        );
        let kap = &derived.kap.kap.val;
        let ph = photosphere::<Exact>(
            &r_cm,
            &m_faces,
            &state.dm,
            kap,
            &rmid,
            opts.tau,
            (state.inner.r, state.inner.m),
        );
        let (teff_k, l_phot_erg_s) = teff_and_l::<Exact>(state, kap, opts.tau);
        let csound: Vec<f64> = (0..nz)
            .map(|k| {
                let p = Exact::exp(derived.eos.ln_p.val[k]);
                let rho = Exact::exp(state.ln_rho[k]);
                let g1 = derived.eos.gamma1.val[k];
                (g1 * p / rho.max(1.0e-99)).max(0.0).sqrt()
            })
            .collect();
        let surface = SurfaceAbundances::from_state(
            state,
            species,
            opts.surface_avg_abundance_dq,
        );
        Self::from_slices(
            &r_cm,
            state.inner.r,
            &csound,
            mstar_g,
            ph.r,
            l_phot_erg_s,
            teff_k,
            state.age,
            surface,
            mix_class,
            opts,
        )
    }

    /// Evaluates one named `astero` constraint (`constraint_name(i)`).
    ///
    /// # Errors
    /// Returns an error string when `name` is unknown or requires unavailable
    /// data (e.g. `Rcz` without mixing classes).
    pub fn constraint_value(
        &self,
        name: &str,
        z_div_x_solar: f64,
    ) -> Result<f64, String> {
        match name.trim() {
            "Teff" | "teff" => Ok(self.teff_k),
            "log_g" | "logg" => Ok(self.log_g),
            "log_L" | "logL" => Ok(self.log_l),
            "log_R" | "logR" | "log_radius" => Ok(self.log_r),
            "radius" | "photosphere_r" => Ok(self.radius_rsun),
            "star_mass" | "mass" => Ok(self.mass_msun),
            "star_age" | "age" => Ok(self.age_yr),
            "surface_Z_div_X" => Ok(self.surface_z_div_x),
            "surface_He" => Ok(self.surface.surface_he()),
            "M_H" => Ok(self.surface.m_h(z_div_x_solar)),
            "Fe_H" => Ok(self.surface.m_h(z_div_x_solar)),
            "Rcz" => self.rcz_rsun.ok_or_else(|| {
                "constraint 'Rcz' requested without convective-zone profile"
                    .to_owned()
            }),
            "delta_nu" => Ok(self.delta_nu_uhz),
            "nu_max" => Ok(self.nu_max_uhz),
            other => Err(format!("unsupported astero constraint '{other}'")),
        }
    }

    /// Fills `constraint_values[0..MAX_CONSTRAINTS]` in `ctrl.constraint_names`
    /// index order (`0.0` for unnamed slots, matching
    /// `best_constraint_value(1:max_constraints) = 0` at
    /// `astero/private/astero_run_support.f90:1110` and
    /// `extras_support.f90:206`).
    ///
    /// # Errors
    /// Propagates errors from [`Self::constraint_value`] for active constraints.
    pub fn fill_constraints(
        &self,
        ctrl: &AsteroSearchControls,
    ) -> Result<[f64; MAX_CONSTRAINTS], String> {
        let mut out = [0.0_f64; MAX_CONSTRAINTS];
        let (constraint_names, indexed_constraints) =
            crate::controls_ext::extract_constraints(ctrl);
        for (i, raw) in constraint_names.iter().enumerate() {
            let name = raw.trim();
            if name.is_empty() {
                continue;
            }
            if indexed_constraints[i].include {
                out[i] = self.constraint_value(name, ctrl.z_div_x_solar)?;
            } else if let Ok(v) =
                self.constraint_value(name, ctrl.z_div_x_solar)
            {
                out[i] = v;
            }
        }
        Ok(out)
    }
}

/// Parses `inlist_astero_search_controls` (and optional `inlist`) from
/// `case_dir` directly via [`spyres_astero::inlist::parser`].
///
/// # Errors
/// Propagates parser errors as strings.
pub fn parse_search_controls(
    case_dir: &Path,
) -> Result<AsteroSearchControls, String> {
    parse_astero_search_controls(case_dir).map_err(|e| e.to_string())
}

/// Reads candidate parameter rows from `filename_for_parameters` via
/// [`AsteroSearchControls::read_parameters_from_file`].
///
/// # Errors
/// Propagates file/parse errors as strings.
pub fn read_parameter_table(
    ctrl: &AsteroSearchControls,
    case_dir: &Path,
) -> Result<Vec<AsteroParamSet>, String> {
    ctrl.read_parameters_from_file(case_dir)
        .map_err(|e| e.to_string())
}

/// Resolved initial composition `(X, Y_he3, Y_he4, Z)` derived from an
/// [`AsteroParamSet`] and `AsteroSearchControls` using MESA's `set_param`
/// convention (`Y = Y0 + dYdZ * Z`, `Z/X = (Z/X)_sun * 10^[Fe/H]`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResolvedComposition {
    /// Hydrogen mass fraction `h1`.
    pub h1: f64,
    /// Helium-3 mass fraction `he3`.
    pub he3: f64,
    /// Helium-4 mass fraction `he4`.
    pub he4: f64,
    /// Metal mass fraction `Z = 1 - X - Y`.
    pub z: f64,
}

/// Computes `(h1, he3, he4, z)` from `params` and `ctrl`, matching MESA's
/// `set_param` handling of `initial_Y` and `initial_FeH`.
#[must_use]
pub fn resolve_initial_composition(
    params: &AsteroParamSet,
    ctrl: &AsteroSearchControls,
) -> ResolvedComposition {
    let z_div_x = ctrl.z_div_x_solar * spyres_math::exp10(params.initial_feh);
    let (x, y) = if ctrl.y_depends_on_z {
        let c = 1.0 + z_div_x * (1.0 + ctrl.dydz);
        (
            (1.0 - ctrl.y0) / c,
            (ctrl.y0 + z_div_x * (ctrl.dydz + ctrl.y0)) / c,
        )
    } else {
        let y = params.initial_y;
        ((1.0 - y) / (1.0 + z_div_x), y)
    };
    let he3 = ctrl.y_frac_he3 * y;
    let he4 = y - he3;
    let z = (1.0 - x - y).clamp(0.0, 1.0);
    ResolvedComposition { h1: x, he3, he4, z }
}

/// Applies `params` onto a freshly cloned [`StarConfig`] (never mutating a
/// shared trial config), updating mixing length, exponential overshoot,
/// semiconvection, thermohaline, and diffusion class factors only when those
/// controls are present in `ctrl`'s parameter table (preserving star-inlist
/// settings such as `do_element_diffusion` when `my_param3`/`diffusion` is not
/// a search parameter).
#[must_use]
pub fn apply_param_set_to_config(
    base: &StarConfig,
    params: &AsteroParamSet,
    ctrl: &AsteroSearchControls,
) -> StarConfig {
    let mut cfg = base.clone();
    let (param_names, _) = crate::controls_ext::extract_params(ctrl);
    let any_named = param_names.iter().any(|n| !n.trim().is_empty());
    let has_param = |targets: &[&str]| {
        param_names.iter().any(|n| {
            let low = n.trim().to_ascii_lowercase();
            targets.iter().any(|t| low == *t)
        })
    };

    if !any_named || has_param(&["alpha"]) {
        cfg.conv.alpha = params.alpha;
    }

    if !any_named || has_param(&["f_ov"]) {
        cfg.overshoot.sets.clear();
        if params.f_ov > 0.0 {
            cfg.overshoot.sets.push(OvershootSet {
                scheme: Scheme::Exponential,
                zone_type: ZoneType::Any,
                zone_loc: ZoneLoc::Any,
                bdy_loc: BdyLoc::Any,
                f: params.f_ov,
                f0: ctrl.f0_ov_div_f_ov * params.f_ov,
                d0: 0.0,
                delta0: 1.0,
            });
        }
    }

    if let spyres_next_star::mlt::Criterion::Ledoux(ref mut led) =
        cfg.conv.criterion
    {
        if has_param(&["my_param1", "semiconv"]) {
            led.alpha_semiconvection = params.my_param1;
        }
        if has_param(&["my_param2", "thermohal"]) {
            led.thermohaline_coeff = params.my_param2;
        }
    }

    if has_param(&["my_param3", "diffusion"]) {
        if let Some(ref mut diff) = cfg.diffusion {
            for fac in &mut diff.face.class_factor {
                *fac = params.my_param3;
            }
        }
    }

    cfg
}

/// Enforces clean per-trial isolation (`#1457(c)`): every call to
/// [`Self::run_trial`] receives a freshly cloned [`StarConfig`] derived from
/// an immutable base template and constructs fresh trial state through `build`,
/// carrying zero mutable caches from one trial star to the next.
pub struct CleanTrialRunner<F> {
    base_cfg: StarConfig,
    next_trial_id: usize,
    run_fn: F,
}

impl<F> CleanTrialRunner<F> {
    /// Creates a new runner rooted at the immutable template `base_cfg`.
    #[must_use]
    pub fn new(base_cfg: StarConfig, run_fn: F) -> Self {
        Self {
            base_cfg,
            next_trial_id: 1,
            run_fn,
        }
    }

    /// Number of trials dispatched so far.
    #[must_use]
    pub const fn dispatched_trials(&self) -> usize {
        self.next_trial_id.saturating_sub(1)
    }

    /// Dispatches one isolated trial with a brand-new `StarConfig` and
    /// `ResolvedComposition`.
    ///
    /// # Errors
    /// Propagates errors returned by `run_fn`.
    pub fn run_trial<T>(
        &mut self,
        params: &AsteroParamSet,
        ctrl: &AsteroSearchControls,
    ) -> Result<T, String>
    where
        F: FnMut(
            usize,
            StarConfig,
            ResolvedComposition,
            &AsteroParamSet,
        ) -> Result<T, String>,
    {
        let trial_id = self.next_trial_id;
        self.next_trial_id += 1;
        let fresh_cfg = apply_param_set_to_config(&self.base_cfg, params, ctrl);
        let comp = resolve_initial_composition(params, ctrl);
        (self.run_fn)(trial_id, fresh_cfg, comp, params)
    }
}
