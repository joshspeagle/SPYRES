// SPDX-License-Identifier: GPL-3.0-or-later
//! Minimal `&binary_job` / `&binary_controls` inlist intake for
//! `spyres-next-lab::binary_run` (`#2205`).
//!
//! Uses `spyres_schema::parse_namelist_file` directly (no frozen crate edits),
//! rejects unknown keys loudly, and tracks controls that are parsed cleanly
//! but not yet wired into coupled stellar evolution.

use std::path::Path;

use spyres_const::{MSUN, RSUN};
use spyres_next_binary::driver::BinaryControls;
use spyres_next_binary::rlof::{ImplicitSolverType, MdotScheme, RlofControls};
use spyres_next_binary::tides::{SyncMode, SyncType};
use spyres_next_binary::timestep::BinaryTimestepControls;
use spyres_schema::ControlValue;

const DAY_S: f64 = 86_400.0;
const MAX_EXTRA_INLISTS: usize = 5;
const MAX_INLIST_DEPTH: usize = 10;

/// Parsed `&binary_job` and `&binary_controls` settings for a binary run.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, PartialEq)]
pub struct BinaryInlistConfig {
    /// Stellar inlist filenames `[inlist1, inlist2]` (`inlist_names`).
    pub inlist_names: [String; 2],
    /// Evolve both stars simultaneously (`evolve_both_stars`).
    pub evolve_both_stars: bool,
    /// Plotting flag ignored by headless runs (`pgbinary_flag`).
    pub pgbinary_flag: bool,
    /// Apply `new_ignore_rlof_flag` at startup
    /// (`change_initial_ignore_rlof_flag`).
    pub change_initial_ignore_rlof_flag: bool,
    /// Initial `ignore_rlof_flag` value when
    /// `change_initial_ignore_rlof_flag` is `true`
    /// (`new_ignore_rlof_flag`).
    pub new_ignore_rlof_flag: bool,
    /// Star 1 initial mass (`Msun`; `m1`).
    pub m1_msun: f64,
    /// Star 2 / companion initial mass (`Msun`; `m2`).
    pub m2_msun: f64,
    /// Initial orbital period (`days`; `< 0` selects separation).
    pub initial_period_in_days: f64,
    /// Initial orbital separation (`Rsun`; used when period `< 0`).
    pub initial_separation_in_rsuns: f64,
    /// Initial orbital eccentricity (`initial_eccentricity`).
    pub initial_eccentricity: f64,
    /// Mass-transfer scheme (`mdot_scheme`).
    pub mdot_scheme: String,
    /// Mass lost from donor vicinity (`mass_transfer_alpha`).
    pub mass_transfer_alpha: f64,
    /// Mass lost from accretor vicinity (`mass_transfer_beta`).
    pub mass_transfer_beta: f64,
    /// Mass lost from circumbinary coplanar toroid (`mass_transfer_delta`).
    pub mass_transfer_delta: f64,
    /// Circumbinary toroid radius parameter (`mass_transfer_gamma`).
    pub mass_transfer_gamma: f64,
    /// Limit accretion retention by Eddington rate
    /// (`limit_retention_by_mdot_edd`).
    pub limit_retention_by_mdot_edd: bool,
    /// Use electron-scattering opacity `0.2 * (1 + X_surf)` for `mdot_edd`
    /// (`use_es_opacity_for_mdot_edd`, default `true`).
    pub use_es_opacity_for_mdot_edd: bool,
    /// Override radiative efficiency `eta` when `> 0`
    /// (`use_this_for_mdot_edd_eta`).
    pub use_this_for_mdot_edd_eta: f64,
    /// Override Eddington rate (`Msun yr^-1`) when `> 0`
    /// (`use_this_for_mdot_edd`).
    pub use_this_for_mdot_edd_msun_yr: f64,
    /// Dimensionless Kerr spin parameter for point-mass BH accretor
    /// (`initial_bh_spin`, clamped to `[0, 1]`).
    pub initial_bh_spin: f64,
    /// Enable Bondi-Hoyle-Lyttleton wind accretion from star 1
    /// (`do_wind_mass_transfer_1`).
    pub do_wind_mass_transfer_1: bool,
    /// BHL wind efficiency parameter (`wind_BH_alpha_1`, default `1.5`).
    pub wind_bh_alpha_1: f64,
    /// BHL wind velocity factor (`wind_BH_beta_1`, default `0.125`).
    pub wind_bh_beta_1: f64,
    /// Maximum wind transfer fraction (`max_wind_transfer_fraction_1`, default
    /// `0.5`).
    pub max_wind_transfer_fraction_1: f64,
    /// Keep star 1 as donor outside `"contact"` (`keep_donor_fixed`,
    /// MESA default `.true.`).
    pub keep_donor_fixed: bool,
    /// Maximum `|mtransfer_rate|` (`Msun yr^-1`) allowing a donor switch
    /// (`mdot_limit_donor_switch`, MESA default `1e-20`).
    pub mdot_limit_donor_switch: f64,
    /// Logging flag for implicit RLOF solver progress
    /// (`report_rlo_solver_progress`).
    pub report_rlo_solver_progress: bool,
    /// Radiation-corrected transfer rate flag
    /// (`use_radiation_corrected_transfer_rate`).
    pub use_radiation_corrected_transfer_rate: bool,
    /// Gravitational-wave angular-momentum loss (`do_jdot_gr`).
    pub do_jdot_gr: bool,
    /// Magnetic-braking angular-momentum loss (`do_jdot_mb`).
    pub do_jdot_mb: bool,
    /// System mass-loss angular-momentum loss (`do_jdot_ml`).
    pub do_jdot_ml: bool,
    /// Spin-orbit angular-momentum exchange (`do_jdot_ls`).
    pub do_jdot_ls: bool,
    /// Missing accretor wind angular-momentum loss (`do_jdot_missing_wind`,
    /// default `false`).
    pub do_jdot_missing_wind: bool,
    /// Compute specific angular momentum of accreted material following
    /// A.3.3 of de Mink et al. (2013) (`do_j_accretion`, default `false`).
    pub do_j_accretion: bool,
    /// Tidal synchronization flag (`do_tidal_sync`).
    pub do_tidal_sync: bool,
    /// Initial orbit synchronization for star 1 (`do_initial_orbit_sync_1`).
    pub do_initial_orbit_sync_1: bool,
    /// Tidal synchronization timescale law (`sync_type_1`).
    pub sync_type_1: SyncType,
    /// Tidal angular-momentum deposition mode (`sync_mode_1`).
    pub sync_mode_1: SyncMode,
    /// Tidal strength multiplier (`Ftid_1`, default `1.0`).
    pub f_tid_1: f64,
    /// Initial orbit synchronization for star 2 (`do_initial_orbit_sync_2`).
    pub do_initial_orbit_sync_2: bool,
    /// Tidal synchronization timescale law for star 2 (`sync_type_2`).
    pub sync_type_2: SyncType,
    /// Tidal angular-momentum deposition mode for star 2 (`sync_mode_2`).
    pub sync_mode_2: SyncMode,
    /// Tidal strength multiplier for star 2 (`Ftid_2`, default `1.0`).
    pub f_tid_2: f64,
    /// Terminate on initial Roche-lobe overflow
    /// (`terminate_if_initial_overflow`, default `true`).
    pub terminate_if_initial_overflow: bool,
    /// Enable Roche tidal deformation (`use_tidal_deformation`,
    /// default `false`; reported unsupported when `.true.`).
    pub use_tidal_deformation: bool,
    /// `varcontrol_case_a` (default `-1.0`).
    pub varcontrol_case_a: f64,
    /// `varcontrol_case_b` (default `-1.0`).
    pub varcontrol_case_b: f64,
    /// `varcontrol_ms` (default `-1.0`).
    pub varcontrol_ms: f64,
    /// `varcontrol_post_ms` (default `-1.0`).
    pub varcontrol_post_ms: f64,
    /// Inert terminal output cadence (`terminal_interval`).
    pub terminal_interval: i64,
    /// Convective tidal damping exponent (`tidal_reduction`, default `2.0`).
    pub tidal_reduction: f64,
    /// Soft/hard binary timestep controls.
    pub timestep: BinaryTimestepControls,
    /// Implicit RLOF solver controls.
    pub rlof: RlofControls,
    /// Terminate when accretor relative gap reaches this value
    /// (`accretor_overflow_terminate`, default `0.0`).
    pub accretor_overflow_terminate: f64,
    /// Controls parsed cleanly that are not yet wired into coupled evolution.
    pub unsupported_controls: Vec<String>,
}

impl Default for BinaryInlistConfig {
    fn default() -> Self {
        Self {
            inlist_names: ["inlist1".to_owned(), "inlist2".to_owned()],
            evolve_both_stars: true,
            pgbinary_flag: false,
            change_initial_ignore_rlof_flag: false,
            new_ignore_rlof_flag: false,
            m1_msun: 1.0,
            m2_msun: 0.8,
            initial_period_in_days: 0.5,
            initial_separation_in_rsuns: 100.0,
            initial_eccentricity: 0.0,
            mdot_scheme: "Ritter".to_owned(),
            mass_transfer_alpha: 0.0,
            mass_transfer_beta: 0.0,
            mass_transfer_delta: 0.0,
            mass_transfer_gamma: 0.0,
            limit_retention_by_mdot_edd: false,
            use_es_opacity_for_mdot_edd: true,
            use_this_for_mdot_edd_eta: -1.0,
            use_this_for_mdot_edd_msun_yr: -1.0,
            initial_bh_spin: 0.0,
            do_wind_mass_transfer_1: false,
            wind_bh_alpha_1: 1.5,
            wind_bh_beta_1: 0.125,
            max_wind_transfer_fraction_1: 0.5,
            keep_donor_fixed: true,
            mdot_limit_donor_switch: 1.0e-20,
            report_rlo_solver_progress: false,
            use_radiation_corrected_transfer_rate: false,
            do_jdot_gr: true,
            do_jdot_mb: true,
            do_jdot_ml: true,
            do_jdot_ls: true,
            do_jdot_missing_wind: false,
            do_j_accretion: false,
            do_tidal_sync: false,
            do_initial_orbit_sync_1: false,
            sync_type_1: SyncType::HutConv,
            sync_mode_1: SyncMode::Uniform,
            f_tid_1: 1.0,
            do_initial_orbit_sync_2: false,
            sync_type_2: SyncType::HutConv,
            sync_mode_2: SyncMode::Uniform,
            f_tid_2: 1.0,
            terminate_if_initial_overflow: true,
            use_tidal_deformation: false,
            varcontrol_case_a: -1.0,
            varcontrol_case_b: -1.0,
            varcontrol_ms: -1.0,
            varcontrol_post_ms: -1.0,
            terminal_interval: 10,
            tidal_reduction: 2.0,
            timestep: BinaryTimestepControls::default(),
            rlof: RlofControls::default(),
            accretor_overflow_terminate: 0.0,
            unsupported_controls: Vec::new(),
        }
    }
}

impl BinaryInlistConfig {
    /// Returns component masses `[m1, m2]` in grams.
    #[must_use]
    pub fn masses_g(&self) -> [f64; 2] {
        [self.m1_msun * MSUN, self.m2_msun * MSUN]
    }

    /// Returns initial separation in `cm` when `initial_period_in_days < 0`.
    #[must_use]
    pub fn initial_separation_cm(&self) -> Option<f64> {
        if self.initial_period_in_days < 0.0 {
            Some(self.initial_separation_in_rsuns * RSUN)
        } else {
            None
        }
    }

    /// Returns initial period in `s` when `initial_period_in_days >= 0`.
    #[must_use]
    pub fn initial_period_s(&self) -> Option<f64> {
        if self.initial_period_in_days >= 0.0 {
            Some(self.initial_period_in_days * DAY_S)
        } else {
            None
        }
    }

    /// Returns the effective initial `ignore_rlof_flag` (`true` only when
    /// both `change_initial_ignore_rlof_flag` and `new_ignore_rlof_flag` are
    /// `true`).
    #[must_use]
    pub const fn ignore_rlof_flag(&self) -> bool {
        self.change_initial_ignore_rlof_flag && self.new_ignore_rlof_flag
    }

    /// Converts parsed inlist settings to [`BinaryControls`].
    #[must_use]
    pub fn to_binary_controls(&self) -> BinaryControls {
        let mut rlof = self.rlof.clone();
        rlof.mdot_scheme =
            if self.mdot_scheme.eq_ignore_ascii_case("roche_lobe") {
                MdotScheme::RocheLobe
            } else if self.mdot_scheme.eq_ignore_ascii_case("kolb") {
                MdotScheme::Kolb
            } else if self.mdot_scheme.eq_ignore_ascii_case("contact") {
                MdotScheme::Contact
            } else {
                MdotScheme::Ritter
            };
        BinaryControls {
            do_jdot_gr: self.do_jdot_gr,
            do_jdot_mb: self.do_jdot_mb,
            do_jdot_ml: self.do_jdot_ml,
            do_jdot_ls: self.do_jdot_ls,
            do_jdot_missing_wind: self.do_jdot_missing_wind,
            do_j_accretion: self.do_j_accretion,
            mass_transfer_alpha: self.mass_transfer_alpha,
            mass_transfer_beta: self.mass_transfer_beta,
            mass_transfer_delta: self.mass_transfer_delta,
            mass_transfer_gamma: self.mass_transfer_gamma,
            is_point_mass_companion: !self.evolve_both_stars,
            ignore_rlof_flag: self.ignore_rlof_flag(),
            limit_retention_by_mdot_edd: self.limit_retention_by_mdot_edd,
            use_es_opacity_for_mdot_edd: self.use_es_opacity_for_mdot_edd,
            use_this_for_mdot_edd_eta: self.use_this_for_mdot_edd_eta,
            use_this_for_mdot_edd_msun_yr: self.use_this_for_mdot_edd_msun_yr,
            initial_bh_spin: self.initial_bh_spin,
            use_radiation_corrected_transfer_rate: self
                .use_radiation_corrected_transfer_rate,
            do_wind_mass_transfer_1: self.do_wind_mass_transfer_1,
            wind_bh_alpha_1: self.wind_bh_alpha_1,
            wind_bh_beta_1: self.wind_bh_beta_1,
            max_wind_transfer_fraction_1: self.max_wind_transfer_fraction_1,
            keep_donor_fixed: self.keep_donor_fixed,
            mdot_limit_donor_switch: self.mdot_limit_donor_switch,
            report_rlo_solver_progress: self.report_rlo_solver_progress,
            do_tidal_sync: self.do_tidal_sync,
            do_initial_orbit_sync_1: self.do_initial_orbit_sync_1,
            sync_type_1: self.sync_type_1,
            sync_mode_1: self.sync_mode_1,
            f_tid_1: self.f_tid_1,
            do_initial_orbit_sync_2: self.do_initial_orbit_sync_2,
            sync_type_2: self.sync_type_2,
            sync_mode_2: self.sync_mode_2,
            f_tid_2: self.f_tid_2,
            terminate_if_initial_overflow: self.terminate_if_initial_overflow,
            varcontrol_case_a: self.varcontrol_case_a,
            varcontrol_case_b: self.varcontrol_case_b,
            varcontrol_ms: self.varcontrol_ms,
            varcontrol_post_ms: self.varcontrol_post_ms,
            tidal_reduction: self.tidal_reduction,
            timestep: self.timestep,
            rlof,
            accretor_overflow_terminate: self.accretor_overflow_terminate,
            use_tidal_deformation: self.use_tidal_deformation,
            initial_period_in_days: self.initial_period_in_days,
            ..BinaryControls::default()
        }
    }

    /// Recomputes [`BinaryInlistConfig::unsupported_controls`] from the
    /// active values of parsed settings.
    pub fn refresh_unsupported(&mut self) {
        self.unsupported_controls.clear();
        if !self.mdot_scheme.eq_ignore_ascii_case("Ritter")
            && !self.mdot_scheme.eq_ignore_ascii_case("roche_lobe")
            && !self.mdot_scheme.eq_ignore_ascii_case("Kolb")
            && !self.mdot_scheme.eq_ignore_ascii_case("contact")
        {
            self.unsupported_controls
                .push(format!("mdot_scheme = '{}'", self.mdot_scheme));
        }
    }
}

fn expect_f64(
    group: &str,
    name: &str,
    line: usize,
    v: &ControlValue,
) -> Result<f64, String> {
    match v {
        ControlValue::Float(x) => Ok(*x),
        #[allow(clippy::cast_precision_loss)]
        ControlValue::Integer(n) => Ok(*n as f64),
        other => Err(format!(
            "line {line}: &{group} {name}: expected real, got {other:?}"
        )),
    }
}

fn expect_u32(
    group: &str,
    name: &str,
    line: usize,
    v: &ControlValue,
) -> Result<u32, String> {
    match v {
        ControlValue::Integer(n) if *n >= 0 => u32::try_from(*n).map_err(|_| {
            format!("line {line}: &{group} {name}: integer out of u32 range: {n}")
        }),
        other => Err(format!(
            "line {line}: &{group} {name}: expected non-negative integer, got {other:?}"
        )),
    }
}

fn expect_bool(
    group: &str,
    name: &str,
    line: usize,
    v: &ControlValue,
) -> Result<bool, String> {
    match v {
        ControlValue::Logical(b) => Ok(*b),
        other => Err(format!(
            "line {line}: &{group} {name}: expected logical, got {other:?}"
        )),
    }
}

fn expect_str(
    group: &str,
    name: &str,
    line: usize,
    v: &ControlValue,
) -> Result<String, String> {
    match v {
        ControlValue::String(s) => Ok(s.clone()),
        other => Err(format!(
            "line {line}: &{group} {name}: expected string, got {other:?}"
        )),
    }
}

/// Parses a binary `inlist` or `inlist_project` file containing
/// `&binary_job` and `&binary_controls` namelists, following
/// `read_extra_binary_{job,controls}_inlist(1..5)` chains relative to the
/// root file's directory and ignoring `&pgbinary` plotting namelists.
///
/// # Errors
/// Returns an error string if the file cannot be read, exceeds nesting depth,
/// contains malformed namelist syntax, sets an unknown key, or assigns a
/// value of the wrong type.
#[allow(clippy::too_many_lines)]
pub fn parse_binary_inlist_file(
    path: &Path,
) -> Result<BinaryInlistConfig, String> {
    let base_dir = path.parent().unwrap_or_else(|| Path::new(".")).to_owned();
    let mut cfg = BinaryInlistConfig::default();
    let mut saw_controls = false;
    parse_binary_inlist_recursive(
        &base_dir,
        path,
        0,
        None,
        &mut cfg,
        &mut saw_controls,
    )?;
    if !saw_controls {
        return Err(format!(
            "{}: missing &binary_controls namelist",
            path.display()
        ));
    }
    cfg.refresh_unsupported();
    Ok(cfg)
}

#[allow(clippy::too_many_lines)]
fn parse_binary_inlist_recursive(
    base_dir: &Path,
    path: &Path,
    depth: usize,
    only_group: Option<&str>,
    cfg: &mut BinaryInlistConfig,
    saw_controls: &mut bool,
) -> Result<(), String> {
    if depth >= MAX_INLIST_DEPTH {
        return Err(format!(
            "{}: exceeded maximum extra binary inlist nesting depth ({MAX_INLIST_DEPTH})",
            path.display()
        ));
    }
    let blocks = spyres_schema::parse_namelist_file(path)
        .map_err(|e| format!("{}: {e}", path.display()))?;

    for block in blocks {
        let group = block.name.to_ascii_lowercase();
        // `&pgbinary` is plotting-only and accepted/ignored headless.
        if group != "binary_job" && group != "binary_controls" {
            continue;
        }
        if let Some(want) = only_group {
            if group != want {
                continue;
            }
        }
        if let Some((n, _, line)) = block.null_assignments.first() {
            return Err(format!(
                "{}:{line}: &{group} {n}: null assignment is not allowed",
                path.display()
            ));
        }
        if group == "binary_controls" {
            *saw_controls = true;
        }
        let mut extra_flags = [false; MAX_EXTRA_INLISTS];
        let mut extra_names: [Option<String>; MAX_EXTRA_INLISTS] =
            Default::default();
        let read_extra_key = format!("read_extra_{group}_inlist");
        let extra_name_key = format!("extra_{group}_inlist_name");

        for a in block.assignments {
            let name = a.name.to_ascii_lowercase();
            let line = a.line_number;
            let sub = a.subscript.as_deref().map(str::trim);
            if name == read_extra_key {
                let idx = sub
                    .and_then(|s| s.parse::<usize>().ok())
                    .filter(|&i| (1..=MAX_EXTRA_INLISTS).contains(&i))
                    .ok_or_else(|| {
                        format!(
                            "{}:{line}: &{group} {name}({sub:?}) must be 1..={MAX_EXTRA_INLISTS}",
                            path.display()
                        )
                    })?;
                extra_flags[idx - 1] =
                    expect_bool(&group, &name, line, &a.value)?;
                continue;
            }
            if name == extra_name_key {
                let idx = sub
                    .and_then(|s| s.parse::<usize>().ok())
                    .filter(|&i| (1..=MAX_EXTRA_INLISTS).contains(&i))
                    .ok_or_else(|| {
                        format!(
                            "{}:{line}: &{group} {name}({sub:?}) must be 1..={MAX_EXTRA_INLISTS}",
                            path.display()
                        )
                    })?;
                extra_names[idx - 1] =
                    Some(expect_str(&group, &name, line, &a.value)?);
                continue;
            }
            match (group.as_str(), name.as_str()) {
                ("binary_job", "inlist_names") => {
                    let s = expect_str(&group, &name, line, &a.value)?;
                    match sub {
                        Some("1") => cfg.inlist_names[0] = s,
                        Some("2") => cfg.inlist_names[1] = s,
                        other => {
                            return Err(format!(
                                "{}:{line}: &binary_job inlist_names({other:?}) must be index 1 or 2",
                                path.display()
                            ));
                        }
                    }
                }
                ("binary_job", "evolve_both_stars") => {
                    cfg.evolve_both_stars =
                        expect_bool(&group, &name, line, &a.value)?;
                }
                ("binary_job", "pgbinary_flag") => {
                    cfg.pgbinary_flag =
                        expect_bool(&group, &name, line, &a.value)?;
                }
                ("binary_job", "change_initial_ignore_rlof_flag") => {
                    cfg.change_initial_ignore_rlof_flag =
                        expect_bool(&group, &name, line, &a.value)?;
                }
                ("binary_job", "new_ignore_rlof_flag") => {
                    cfg.new_ignore_rlof_flag =
                        expect_bool(&group, &name, line, &a.value)?;
                }
                ("binary_controls", "m1") => {
                    cfg.m1_msun = expect_f64(&group, &name, line, &a.value)?;
                }
                ("binary_controls", "m2") => {
                    cfg.m2_msun = expect_f64(&group, &name, line, &a.value)?;
                }
                ("binary_controls", "initial_period_in_days") => {
                    cfg.initial_period_in_days =
                        expect_f64(&group, &name, line, &a.value)?;
                }
                ("binary_controls", "initial_separation_in_rsuns") => {
                    cfg.initial_separation_in_rsuns =
                        expect_f64(&group, &name, line, &a.value)?;
                }
                ("binary_controls", "initial_eccentricity") => {
                    cfg.initial_eccentricity =
                        expect_f64(&group, &name, line, &a.value)?;
                }
                ("binary_controls", "mdot_scheme") => {
                    cfg.mdot_scheme =
                        expect_str(&group, &name, line, &a.value)?;
                }
                ("binary_controls", "mass_transfer_alpha") => {
                    cfg.mass_transfer_alpha =
                        expect_f64(&group, &name, line, &a.value)?;
                }
                ("binary_controls", "mass_transfer_beta") => {
                    cfg.mass_transfer_beta =
                        expect_f64(&group, &name, line, &a.value)?;
                }
                ("binary_controls", "mass_transfer_delta") => {
                    cfg.mass_transfer_delta =
                        expect_f64(&group, &name, line, &a.value)?;
                }
                ("binary_controls", "mass_transfer_gamma") => {
                    cfg.mass_transfer_gamma =
                        expect_f64(&group, &name, line, &a.value)?;
                }
                ("binary_controls", "limit_retention_by_mdot_edd") => {
                    cfg.limit_retention_by_mdot_edd =
                        expect_bool(&group, &name, line, &a.value)?;
                }
                ("binary_controls", "use_es_opacity_for_mdot_edd") => {
                    cfg.use_es_opacity_for_mdot_edd =
                        expect_bool(&group, &name, line, &a.value)?;
                }
                ("binary_controls", "use_this_for_mdot_edd_eta") => {
                    cfg.use_this_for_mdot_edd_eta =
                        expect_f64(&group, &name, line, &a.value)?;
                }
                ("binary_controls", "use_this_for_mdot_edd") => {
                    cfg.use_this_for_mdot_edd_msun_yr =
                        expect_f64(&group, &name, line, &a.value)?;
                }
                ("binary_controls", "initial_bh_spin") => {
                    cfg.initial_bh_spin =
                        expect_f64(&group, &name, line, &a.value)?;
                }
                ("binary_controls", "do_wind_mass_transfer_1") => {
                    cfg.do_wind_mass_transfer_1 =
                        expect_bool(&group, &name, line, &a.value)?;
                }
                ("binary_controls", "wind_bh_alpha_1") => {
                    cfg.wind_bh_alpha_1 =
                        expect_f64(&group, &name, line, &a.value)?;
                }
                ("binary_controls", "wind_bh_beta_1") => {
                    cfg.wind_bh_beta_1 =
                        expect_f64(&group, &name, line, &a.value)?;
                }
                ("binary_controls", "max_wind_transfer_fraction_1") => {
                    cfg.max_wind_transfer_fraction_1 =
                        expect_f64(&group, &name, line, &a.value)?;
                }
                ("binary_controls", "keep_donor_fixed") => {
                    cfg.keep_donor_fixed =
                        expect_bool(&group, &name, line, &a.value)?;
                }
                ("binary_controls", "mdot_limit_donor_switch") => {
                    cfg.mdot_limit_donor_switch =
                        expect_f64(&group, &name, line, &a.value)?;
                }
                ("binary_controls", "report_rlo_solver_progress") => {
                    cfg.report_rlo_solver_progress =
                        expect_bool(&group, &name, line, &a.value)?;
                }
                ("binary_controls", "implicit_scheme_tiny_factor") => {
                    cfg.rlof.implicit_scheme_tiny_factor =
                        expect_f64(&group, &name, line, &a.value)?;
                }
                ("binary_controls", "cur_mdot_frac") => {
                    cfg.rlof.cur_mdot_frac =
                        expect_f64(&group, &name, line, &a.value)?;
                }
                ("binary_controls", "max_explicit_abs_mdot") => {
                    cfg.rlof.max_explicit_abs_mdot_msun_yr =
                        expect_f64(&group, &name, line, &a.value)?;
                }
                (
                    "binary_controls",
                    "use_radiation_corrected_transfer_rate",
                ) => {
                    cfg.use_radiation_corrected_transfer_rate =
                        expect_bool(&group, &name, line, &a.value)?;
                }
                ("binary_controls", "do_jdot_gr") => {
                    cfg.do_jdot_gr =
                        expect_bool(&group, &name, line, &a.value)?;
                }
                ("binary_controls", "do_jdot_mb") => {
                    cfg.do_jdot_mb =
                        expect_bool(&group, &name, line, &a.value)?;
                }
                ("binary_controls", "do_jdot_ml") => {
                    cfg.do_jdot_ml =
                        expect_bool(&group, &name, line, &a.value)?;
                }
                ("binary_controls", "do_jdot_ls") => {
                    cfg.do_jdot_ls =
                        expect_bool(&group, &name, line, &a.value)?;
                }
                ("binary_controls", "do_jdot_missing_wind") => {
                    cfg.do_jdot_missing_wind =
                        expect_bool(&group, &name, line, &a.value)?;
                }
                ("binary_controls", "do_j_accretion") => {
                    cfg.do_j_accretion =
                        expect_bool(&group, &name, line, &a.value)?;
                }
                ("binary_controls", "do_tidal_sync") => {
                    cfg.do_tidal_sync =
                        expect_bool(&group, &name, line, &a.value)?;
                }
                ("binary_controls", "do_initial_orbit_sync_1") => {
                    cfg.do_initial_orbit_sync_1 =
                        expect_bool(&group, &name, line, &a.value)?;
                }
                ("binary_controls", "ftid_1") => {
                    cfg.f_tid_1 = expect_f64(&group, &name, line, &a.value)?;
                }
                ("binary_controls", "do_initial_orbit_sync_2") => {
                    cfg.do_initial_orbit_sync_2 =
                        expect_bool(&group, &name, line, &a.value)?;
                }
                ("binary_controls", "ftid_2") => {
                    cfg.f_tid_2 = expect_f64(&group, &name, line, &a.value)?;
                }
                ("binary_controls", "sync_type_2") => {
                    let s = expect_str(&group, &name, line, &a.value)?;
                    cfg.sync_type_2 = match s.to_ascii_lowercase().as_str() {
                        "hut_conv" => SyncType::HutConv,
                        "hut_rad" => SyncType::HutRad,
                        "orb_period" => SyncType::OrbPeriod,
                        "instantaneous" => SyncType::Instantaneous,
                        "none" => SyncType::None,
                        other => {
                            return Err(format!(
                                "{}:{line}: &binary_controls sync_type_2: unsupported `{other}`",
                                path.display()
                            ));
                        }
                    };
                }
                ("binary_controls", "sync_mode_2") => {
                    let s = expect_str(&group, &name, line, &a.value)?;
                    cfg.sync_mode_2 = match s.to_ascii_lowercase().as_str() {
                        "uniform" => SyncMode::Uniform,
                        other => {
                            return Err(format!(
                                "{}:{line}: &binary_controls sync_mode_2: unsupported `{other}`",
                                path.display()
                            ));
                        }
                    };
                }
                ("binary_controls", "terminate_if_initial_overflow") => {
                    cfg.terminate_if_initial_overflow =
                        expect_bool(&group, &name, line, &a.value)?;
                }
                ("binary_controls", "use_tidal_deformation") => {
                    cfg.use_tidal_deformation =
                        expect_bool(&group, &name, line, &a.value)?;
                }
                ("binary_controls", "varcontrol_case_a") => {
                    cfg.varcontrol_case_a =
                        expect_f64(&group, &name, line, &a.value)?;
                }
                ("binary_controls", "varcontrol_case_b") => {
                    cfg.varcontrol_case_b =
                        expect_f64(&group, &name, line, &a.value)?;
                }
                ("binary_controls", "varcontrol_ms") => {
                    cfg.varcontrol_ms =
                        expect_f64(&group, &name, line, &a.value)?;
                }
                ("binary_controls", "varcontrol_post_ms") => {
                    cfg.varcontrol_post_ms =
                        expect_f64(&group, &name, line, &a.value)?;
                }
                ("binary_controls", "terminal_interval") => {
                    cfg.terminal_interval =
                        i64::from(expect_u32(&group, &name, line, &a.value)?);
                }
                ("binary_controls", "tidal_reduction") => {
                    cfg.tidal_reduction =
                        expect_f64(&group, &name, line, &a.value)?;
                }
                ("binary_controls", "sync_type_1") => {
                    let s = expect_str(&group, &name, line, &a.value)?;
                    cfg.sync_type_1 = match s.to_ascii_lowercase().as_str() {
                        "hut_conv" => SyncType::HutConv,
                        "hut_rad" => SyncType::HutRad,
                        "orb_period" => SyncType::OrbPeriod,
                        "instantaneous" => SyncType::Instantaneous,
                        "none" => SyncType::None,
                        other => {
                            return Err(format!(
                                "{}:{line}: &binary_controls sync_type_1: unsupported `{other}`",
                                path.display()
                            ));
                        }
                    };
                }
                ("binary_controls", "sync_mode_1") => {
                    let s = expect_str(&group, &name, line, &a.value)?;
                    cfg.sync_mode_1 = match s.to_ascii_lowercase().as_str() {
                        "uniform" => SyncMode::Uniform,
                        other => {
                            return Err(format!(
                                "{}:{line}: &binary_controls sync_mode_1: unsupported `{other}`",
                                path.display()
                            ));
                        }
                    };
                }
                ("binary_controls", "fr") => {
                    cfg.timestep.fr =
                        expect_f64(&group, &name, line, &a.value)?;
                }
                ("binary_controls", "fr_limit") => {
                    cfg.timestep.fr_limit =
                        expect_f64(&group, &name, line, &a.value)?;
                }
                ("binary_controls", "fj") => {
                    cfg.timestep.fj =
                        expect_f64(&group, &name, line, &a.value)?;
                }
                ("binary_controls", "fa") => {
                    cfg.timestep.fa =
                        expect_f64(&group, &name, line, &a.value)?;
                }
                ("binary_controls", "fm") => {
                    cfg.timestep.fm =
                        expect_f64(&group, &name, line, &a.value)?;
                }
                ("binary_controls", "fm_limit") => {
                    cfg.timestep.fm_limit =
                        expect_f64(&group, &name, line, &a.value)?;
                }
                ("binary_controls", "dt_softening_factor") => {
                    cfg.timestep.dt_softening_factor =
                        expect_f64(&group, &name, line, &a.value)?;
                }
                ("binary_controls", "fe") => {
                    cfg.timestep.fe =
                        expect_f64(&group, &name, line, &a.value)?;
                }
                ("binary_controls", "fdm") => {
                    cfg.timestep.fdm =
                        expect_f64(&group, &name, line, &a.value)?;
                }
                ("binary_controls", "max_tries_to_achieve") => {
                    cfg.rlof.max_tries_to_achieve =
                        expect_u32(&group, &name, line, &a.value)?;
                }
                ("binary_controls", "implicit_scheme_tolerance") => {
                    cfg.rlof.implicit_scheme_tolerance =
                        expect_f64(&group, &name, line, &a.value)?;
                }
                ("binary_controls", "roche_min_mdot") => {
                    cfg.rlof.roche_min_mdot_msun_yr =
                        expect_f64(&group, &name, line, &a.value)?;
                }
                ("binary_controls", "min_mdot_for_implicit") => {
                    cfg.rlof.min_mdot_for_implicit_msun_yr =
                        expect_f64(&group, &name, line, &a.value)?;
                }
                ("binary_controls", "accretor_overflow_terminate") => {
                    cfg.accretor_overflow_terminate =
                        expect_f64(&group, &name, line, &a.value)?;
                }
                ("binary_controls", "min_change_factor") => {
                    cfg.rlof.min_change_factor =
                        expect_f64(&group, &name, line, &a.value)?;
                }
                ("binary_controls", "max_change_factor") => {
                    cfg.rlof.max_change_factor =
                        expect_f64(&group, &name, line, &a.value)?;
                }
                ("binary_controls", "initial_change_factor") => {
                    cfg.rlof.initial_change_factor =
                        expect_f64(&group, &name, line, &a.value)?;
                }
                ("binary_controls", "change_factor_fraction") => {
                    cfg.rlof.change_factor_fraction =
                        expect_f64(&group, &name, line, &a.value)?;
                }
                ("binary_controls", "implicit_lambda") => {
                    cfg.rlof.implicit_lambda =
                        expect_f64(&group, &name, line, &a.value)?;
                }
                ("binary_controls", "solver_type") => {
                    let s = expect_str(&group, &name, line, &a.value)?;
                    cfg.rlof.solver_type = match s.to_ascii_lowercase().as_str()
                    {
                        "both" => ImplicitSolverType::Both,
                        "cubic" => ImplicitSolverType::Cubic,
                        "bisect" => ImplicitSolverType::Bisect,
                        other => {
                            return Err(format!(
                                "{}:{line}: &binary_controls solver_type: unsupported `{other}`",
                                path.display()
                            ));
                        }
                    };
                }
                _ => {
                    return Err(format!(
                        "{}:{line}: unsupported or unknown &{group} key `{name}`",
                        path.display()
                    ));
                }
            }
        }
        for (flag, maybe_name) in extra_flags.iter().zip(extra_names.iter()) {
            if *flag {
                if let Some(rel) = maybe_name {
                    let next = base_dir.join(rel);
                    parse_binary_inlist_recursive(
                        base_dir,
                        &next,
                        depth + 1,
                        Some(group.as_str()),
                        cfg,
                        saw_controls,
                    )?;
                }
            }
        }
    }
    Ok(())
}
