// SPDX-License-Identifier: GPL-3.0-or-later
//! `RSP` configuration parameters matching MESA `26.4.1` defaults and a
//! general network-isotope resolver (`#2407`).

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use spyres_chem::NuclideCatalog;
use spyres_kap::{KapCoOption, KapConfig, KapLowTOption, KapOption};

/// Resolves the 1-based `chem_id` indices of a MESA `.net` file under
/// `nets_dir` by expanding `include '...'`, `add_iso(s)(...)`, and
/// `remove_iso(s)(...)` directives and sorting by ascending `chem_id`.
///
/// # Errors
/// Returns an error if a file cannot be read, an include cycle is detected,
/// any isotope name is unknown to [`NuclideCatalog`], or the resolved isotope
/// set is empty.
pub fn chem_ids_from_net_name(
    net_name: &str,
    nets_dir: &Path,
) -> Result<Vec<usize>, String> {
    let trimmed = net_name.trim();
    if trimmed.is_empty() {
        return Err("RSP network name must be non-empty".to_owned());
    }
    let mut visited = BTreeSet::new();
    let mut ids = BTreeSet::new();
    let catalog = NuclideCatalog::builtin_ref();
    collect_net_isos(trimmed, nets_dir, catalog, &mut visited, &mut ids)?;
    if ids.is_empty() {
        return Err(format!("network {trimmed:?} contains no isotopes"));
    }
    Ok(ids.into_iter().collect())
}

fn apply_iso_directive(
    kw: &str,
    is_add: bool,
    body: &str,
    path: &Path,
    catalog: &NuclideCatalog,
    ids: &mut BTreeSet<usize>,
) -> Result<(), String> {
    for tok in body.split(|c: char| c.is_whitespace() || c == ',') {
        let name = tok.trim().trim_matches(|c| c == '\'' || c == '"');
        if name.is_empty() {
            continue;
        }
        let cid = catalog.get_nuclide_index(name).ok_or_else(|| {
            format!(
                "unknown isotope {name:?} in network '{}' ({kw})",
                path.display()
            )
        })?;
        if is_add {
            ids.insert(cid);
        } else {
            ids.remove(&cid);
        }
    }
    Ok(())
}

fn collect_net_isos(
    file_name: &str,
    nets_dir: &Path,
    catalog: &NuclideCatalog,
    visited: &mut BTreeSet<PathBuf>,
    ids: &mut BTreeSet<usize>,
) -> Result<(), String> {
    let path = {
        let p = Path::new(file_name);
        if p.is_absolute() {
            p.to_path_buf()
        } else {
            nets_dir.join(p)
        }
    };
    if !visited.insert(path.clone()) {
        return Ok(());
    }
    let text = fs::read_to_string(&path).map_err(|e| {
        format!("failed to read network file '{}': {e}", path.display())
    })?;
    let mut stripped = String::with_capacity(text.len());
    for line in text.lines() {
        stripped.push_str(line.split('!').next().unwrap_or(""));
        stripped.push('\n');
    }

    let mut rest = stripped.as_str();
    while let Some(s) = Some(rest.trim_start()).filter(|s| !s.is_empty()) {
        let lower = s.to_ascii_lowercase();
        if let Some(after) = lower
            .strip_prefix("include")
            .map(|_| s["include".len()..].trim_start())
        {
            if let Some(q) =
                after.chars().next().filter(|&c| c == '\'' || c == '"')
            {
                let body = &after[q.len_utf8()..];
                if let Some(end) = body.find(q) {
                    collect_net_isos(
                        body[..end].trim(),
                        nets_dir,
                        catalog,
                        visited,
                        ids,
                    )?;
                    rest = &body[(end + q.len_utf8())..];
                    continue;
                }
            }
        }
        let found = [
            ("add_isos_and_reactions", true),
            ("add_isos", true),
            ("add_iso", true),
            ("remove_isos", false),
            ("remove_iso", false),
        ]
        .into_iter()
        .find(|(kw, _)| lower.starts_with(kw));
        if let Some((kw, is_add)) = found {
            if let Some(inner) = s[kw.len()..].trim_start().strip_prefix('(') {
                let end = inner.find(')').ok_or_else(|| {
                    format!("unclosed '{kw}(' in network '{}'", path.display())
                })?;
                apply_iso_directive(
                    kw,
                    is_add,
                    &inner[..end],
                    &path,
                    catalog,
                    ids,
                )?;
                rest = &inner[(end + 1)..];
                continue;
            }
        }
        let skip = s
            .find(|c: char| c.is_whitespace() || c == '(')
            .unwrap_or(s.len());
        let after = &s[skip..];
        if let Some(end) = after.strip_prefix('(').and_then(|i| i.find(')')) {
            rest = &after[(end + 2)..];
            continue;
        }
        rest = if skip == 0 { &s[1..] } else { after };
    }
    Ok(())
}

/// Kuhfuss / Smolec & Moskalik (2008) convection, artificial-viscosity, and
/// time-centering controls for `RSP1` (`controls.defaults:3063-3374`).
#[derive(Debug, Clone, PartialEq)]
#[allow(clippy::doc_markdown)] // LaTeX math subscripts (e.g. `\alpha_c`).
pub struct TurbParams {
    /// Mixing-length parameter $\alpha$ (`1.5`).
    pub alfa: f64,
    /// Convective flux multiplier $\alpha_c$ (`1.0`).
    pub alfac: f64,
    /// Turbulent source multiplier $\alpha_s$ (`1.0`).
    pub alfas: f64,
    /// Turbulent dissipation multiplier $\alpha_d$ (`1.0`).
    pub alfad: f64,
    /// Turbulent pressure multiplier $\alpha_p$ (`0.0`).
    pub alfap: f64,
    /// Turbulent kinetic-flux multiplier $\alpha_t$ (`0.0`).
    pub alfat: f64,
    /// Eddy-viscosity multiplier $\alpha_m$ (`0.25`).
    pub alfam: f64,
    /// Radiative turbulent damping multiplier $\gamma_r$ (`0.0`).
    pub gammar: f64,
    /// Richtmyer-Morton artificial viscosity $C_q$ (`4.0`).
    pub cq: f64,
    /// Artificial-viscosity Mach threshold $z_{\mathrm{sh}}$ (`0.1`).
    pub zsh: f64,
    /// Flux-limiter scale `RSP_efl0` (`1e2`).
    pub efl0: f64,
    /// Energy/momentum time weight $\theta$ (`0.5`).
    pub theta: f64,
    /// Turbulent-pressure time weight $\theta_t$ (`0.5`).
    pub thetat: f64,
    /// Radiation-energy time weight $\theta_e$ (`0.5`).
    pub thetae: f64,
    /// Artificial-viscosity time weight $\theta_q$ (`1.0`).
    pub thetaq: f64,
    /// Eddy-viscosity time weight $\theta_u$ (`1.0`).
    pub thetau: f64,
    /// Radiative luminosity time weight $w_r$ (`0.6667`).
    pub wtr: f64,
    /// Convective luminosity time weight $w_c$ (`0.6667`).
    pub wtc: f64,
    /// Turbulent luminosity time weight $w_t$ (`0.6667`).
    pub wtt: f64,
    /// Turbulent source/sink time weight $\gamma$ (`1.0`).
    pub gam: f64,
    /// Divisor setting `IBOTOM = nz / nz_div_ibotom` (`30.0`).
    pub nz_div_ibotom: f64,
    /// Optical-depth threshold for damping $L_t$ near the surface (`2e2`).
    pub min_tau_for_turbulent_flux: f64,
}

impl Default for TurbParams {
    fn default() -> Self {
        Self {
            alfa: 1.5,
            alfac: 1.0,
            alfas: 1.0,
            alfad: 1.0,
            alfap: 0.0,
            alfat: 0.0,
            alfam: 0.25,
            gammar: 0.0,
            cq: 4.0,
            zsh: 0.1,
            efl0: 1.0e2,
            theta: 0.5,
            thetat: 0.5,
            thetae: 0.5,
            thetaq: 1.0,
            thetau: 1.0,
            wtr: 0.6667,
            wtc: 0.6667,
            wtt: 0.6667,
            gam: 1.0,
            nz_div_ibotom: 30.0,
            min_tau_for_turbulent_flux: 2.0e2,
        }
    }
}

/// Complete parameter set for one `RSP1` envelope build and evolution run
/// (`controls.defaults:3165-3447`, `star_job.defaults:699,725`,
/// `kap.defaults:41,91,118,162`).
#[derive(Debug, Clone, PartialEq)]
#[allow(clippy::struct_excessive_bools, clippy::doc_markdown)] // Mirrors MESA's RSP flags; LaTeX math.
pub struct RspParams {
    /// Total stellar mass in $M_\odot$ (`RSP_mass`).
    pub mass: f64,
    /// Equilibrium effective temperature in $\mathrm{K}$ (`RSP_Teff`).
    pub teff: f64,
    /// Equilibrium luminosity in $L_\odot$ (`RSP_L`).
    pub lum: f64,
    /// Homogeneous hydrogen mass fraction $X$ (`RSP_X`).
    pub x: f64,
    /// Homogeneous metallicity $Z$ (`RSP_Z`).
    pub z: f64,
    /// Base metallicity for opacity tables (`Zbase`).
    pub zbase: f64,
    /// Solar-abundance scale ID (`initial_zfracs`, default `3` = GS98).
    pub initial_zfracs: usize,
    /// Initial $^3\mathrm{He}$ mass fraction (`< 0` uses solar He3/He4 ratio).
    pub initial_he3: f64,
    /// Dump missing trace metals into the heaviest species (`false` in MESA `RSP`).
    pub initial_dump_missing_heaviest: bool,
    /// Total static envelope zones (`RSP_nz`, default `150`).
    pub nz: usize,
    /// Outer uniform-mass zones (`RSP_nz_outer`, default `40`).
    pub nz_outer: usize,
    /// Anchor temperature in $\mathrm{K}$ (`RSP_T_anchor`, default `11e3`).
    pub t_anchor: f64,
    /// Inner boundary temperature in $\mathrm{K}$ (`RSP_T_inner`, default `2e6`).
    pub t_inner: f64,
    /// Surface cell mass factor $\Delta m_N / \Delta m_{\mathrm{outer}}$ (`2.0`).
    pub dq_1_factor: f64,
    /// Maximum outer mass-shooting tries (`100`).
    pub max_outer_dm_tries: usize,
    /// Maximum inner geometric mass-scale tries (`100`).
    pub max_inner_scale_tries: usize,
    /// Relative tolerance on $T_{\mathrm{anchor}}$ (`1e-8`).
    pub t_anchor_tolerance: f64,
    /// Relative tolerance on $T_{\mathrm{inner}}$ (`1e-8`).
    pub t_inner_tolerance: f64,
    /// Run `RELAX_ENV` after static build (`true`).
    pub relax_initial_model: bool,
    /// Ramp $\alpha_p$ before $\alpha_t$ during `RELAX_ENV` (`true`).
    pub relax_alfap_before_alfat: bool,
    /// Maximum `RELAX_ENV` tries (`1000`).
    pub relax_max_tries: usize,
    /// Outer secant tolerance on $\Delta m_N$ in `RELAX_ENV` (`1e-6`).
    pub relax_dm_tolerance: f64,
    /// Adjust inner geometric mass distribution during `RELAX_ENV` (`true`).
    pub relax_adjust_inner_mass_distribution: bool,
    /// Initial `LINA` kick surface velocity in $\mathrm{km\,s^{-1}}$ (`0.1`).
    pub kick_vsurf_km_per_sec: f64,
    /// First-overtone fraction in initial kick (`0.0`).
    pub fraction_1st_overtone: f64,
    /// Second-overtone fraction in initial kick (`0.0`).
    pub fraction_2nd_overtone: f64,
    /// Linear velocity perturbation in $\mathrm{km\,s^{-1}}$ (`0.0`).
    pub avel: f64,
    /// Random velocity perturbation in $\mathrm{km\,s^{-1}}$ (`0.0`).
    pub arnd: f64,
    /// Number of `LINA` radial modes (`RSP_nmodes`, default `3`).
    pub nmodes: usize,
    /// Mode index setting `PERIODLIN` (`1` = 1st mode in MESA 1-based indexing).
    pub mode_for_setting_periodlin: usize,
    /// Fallback linear period in $\mathrm{s}$ (`34560.0`).
    pub default_periodlin: f64,
    /// Target timesteps per pulsation cycle (`600`).
    pub target_steps_per_cycle: usize,
    /// Exponential moving-average weight for updating `grekm_avg_abs` (`0.1`).
    pub grekm_avg_abs_frac_new: f64,
    /// Initial timestep factor (`1e-2`).
    pub initial_dt_factor: f64,
    /// Mach threshold $|v|/c_s$ triggering the Courant limit (`0.8`).
    pub v_div_cs_threshold_for_dt_limit: f64,
    /// Courant factor $\Delta t_{\max} / \min(\Delta r / c_s)$ (`2.0`).
    pub max_dt_times_min_dr_div_cs: f64,
    /// Radiative diffusion timestep factor (`-1.0` disables).
    pub max_dt_times_min_rad_diff_time: f64,
    /// Hard cap on $\Delta t$ in $\mathrm{s}$ (`-1.0` disables).
    pub max_dt: f64,
    /// General `max_timestep_factor` (`1.2`).
    pub max_timestep_factor: f64,
    /// Include radiation pressure in $P_{\mathrm{surf}}$ (`false`).
    pub use_prad_for_psurf: bool,
    /// Use iterated grey atmosphere for $P_{\mathrm{surf}}$ (`false`).
    pub use_atm_grey_with_kap_for_psurf: bool,
    /// Optical depth for grey-atmosphere $P_{\mathrm{surf}}$ (`3e-3`).
    pub tau_surf_for_atm_grey_with_kap: f64,
    /// Hold $P_{\mathrm{surf}}$ fixed at its initial value (`true`).
    pub fixed_psurf: bool,
    /// Explicit $P_{\mathrm{surf}}$ in $\mathrm{dyn\,cm^{-2}}$ (`0.0`).
    pub psurf: f64,
    /// Multiplier setting $P_{\mathrm{surf}} = f \cdot P_1(0)$ (`-1.0`).
    pub set_psurf_to_multiple_of_initial_p1: f64,
    /// Surface optical depth $\tau_{\mathrm{surf}}$ (`0.001`).
    pub surface_tau: f64,
    /// Maximum relative correction tolerance for `HYD` (`1e-8`).
    pub tol_max_corr: f64,
    /// Maximum Newton iterations per try (`100`).
    pub max_iters_per_try: usize,
    /// Maximum step-halving retries per step (`50`).
    pub max_retries_per_step: usize,
    /// Check/refine `LINA` frequencies (`true`).
    pub do_check_omega: bool,
    /// Minimum peak-to-peak radius change (`R_sun`) required to count a cycle
    /// (`RSP_min_deltaR_for_periods`, default `-1.0` = disabled).
    pub min_deltar_for_periods: f64,
    /// Optional hard cap on completed pulsation cycles
    /// (`RSP_max_num_periods`, default `None`).
    pub max_num_periods: Option<usize>,
    /// Analytic opacity test factor (`-1.0` disables).
    pub kap_density_factor: f64,
    /// Global multiplicative opacity factor (`1.0`).
    pub opacity_factor: f64,
    /// Lower $\log_{10} T$ bound where `opacity_factor` is off (`-1.0`).
    pub min_logt_for_opacity_factor_off: f64,
    /// Lower $\log_{10} T$ bound where `opacity_factor` is full (`-1.0`).
    pub min_logt_for_opacity_factor_on: f64,
    /// Upper $\log_{10} T$ bound where `opacity_factor` is full (`-1.0`).
    pub max_logt_for_opacity_factor_on: f64,
    /// Upper $\log_{10} T$ bound where `opacity_factor` is off (`-1.0`).
    pub max_logt_for_opacity_factor_off: f64,
    /// Fixed-metal opacity table option (`gs98` default).
    pub kap_option: KapOption,
    /// C/O-enhanced opacity table option (`gs98_co` default).
    pub kap_co_option: KapCoOption,
    /// Low-temperature opacity table option (`lowT_fa05_gs98` default).
    pub kap_low_t_option: KapLowTOption,
    /// Convection, viscosity, and time-centering parameters.
    pub turb: TurbParams,
}

impl Default for RspParams {
    fn default() -> Self {
        Self::mesa_defaults()
    }
}

impl RspParams {
    /// Returns exact MESA `26.4.1` defaults from `controls.defaults`,
    /// `star_job.defaults`, and `kap.defaults`. Physical envelope parameters
    /// (`mass`, `teff`, `lum`, `x`, `z`, `zbase`) carry MESA's `-1.0`
    /// sentinel and must be supplied by the caller before creating a model.
    #[must_use]
    pub fn mesa_defaults() -> Self {
        Self {
            mass: -1.0,
            teff: -1.0,
            lum: -1.0,
            x: -1.0,
            z: -1.0,
            zbase: -1.0,
            initial_zfracs: 3,
            initial_he3: -1.0,
            initial_dump_missing_heaviest: false,
            nz: 150,
            nz_outer: 40,
            t_anchor: 11.0e3,
            t_inner: 2.0e6,
            dq_1_factor: 2.0,
            max_outer_dm_tries: 100,
            max_inner_scale_tries: 100,
            t_anchor_tolerance: 1.0e-8,
            t_inner_tolerance: 1.0e-8,
            relax_initial_model: true,
            relax_alfap_before_alfat: true,
            relax_max_tries: 1000,
            relax_dm_tolerance: 1.0e-6,
            relax_adjust_inner_mass_distribution: true,
            kick_vsurf_km_per_sec: 0.1,
            fraction_1st_overtone: 0.0,
            fraction_2nd_overtone: 0.0,
            avel: 0.0,
            arnd: 0.0,
            nmodes: 3,
            mode_for_setting_periodlin: 1,
            default_periodlin: 34_560.0,
            target_steps_per_cycle: 600,
            grekm_avg_abs_frac_new: 0.1,
            initial_dt_factor: 1.0e-2,
            v_div_cs_threshold_for_dt_limit: 0.8,
            max_dt_times_min_dr_div_cs: 2.0,
            max_dt_times_min_rad_diff_time: -1.0,
            max_dt: -1.0,
            max_timestep_factor: 1.2,
            use_prad_for_psurf: false,
            use_atm_grey_with_kap_for_psurf: false,
            tau_surf_for_atm_grey_with_kap: 3.0e-3,
            fixed_psurf: true,
            psurf: 0.0,
            set_psurf_to_multiple_of_initial_p1: -1.0,
            surface_tau: 0.001,
            tol_max_corr: 1.0e-8,
            max_iters_per_try: 100,
            max_retries_per_step: 50,
            do_check_omega: true,
            min_deltar_for_periods: -1.0,
            max_num_periods: None,
            kap_density_factor: -1.0,
            opacity_factor: 1.0,
            min_logt_for_opacity_factor_off: -1.0,
            min_logt_for_opacity_factor_on: -1.0,
            max_logt_for_opacity_factor_on: -1.0,
            max_logt_for_opacity_factor_off: -1.0,
            kap_option: KapOption::Gs98,
            kap_co_option: KapCoOption::Gs98Co,
            kap_low_t_option: KapLowTOption::LowTFa05Gs98,
            turb: TurbParams::default(),
        }
    }

    /// Returns the index `IBOTOM = floor(nz / nz_div_ibotom)`.
    #[must_use]
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::cast_sign_loss
    )]
    pub fn ibotom(&self) -> usize {
        ((self.nz as f64) / self.turb.nz_div_ibotom).floor() as usize
    }

    /// Constructs the matching [`KapConfig`] for this parameter set.
    #[must_use]
    pub fn kap_config(&self) -> KapConfig {
        KapConfig {
            kap_option: self.kap_option,
            kap_co_option: self.kap_co_option,
            kap_low_t_option: self.kap_low_t_option,
            zbase: self.zbase,
            ..KapConfig::default()
        }
    }
}
