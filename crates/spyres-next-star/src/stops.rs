// SPDX-License-Identifier: GPL-3.0-or-later
//! Stop conditions of a run (`#2225`): MESA's `do_check_limits`
//! (`star/private/do_one_utils.f90:565-1423`), as one table in MESA's
//! order.
//!
//! MESA tests its limits on each try that the step controller would
//! accept, before acceptance (`star/job/run_star_support.f90:210-213`):
//! first the run's energy error (`do_one_utils.f90:713-724`), then one
//! `else if` chain (`:769-1234`) in which only the first condition that
//! holds acts, then each loop over central mass-fraction limits
//! (`:1249-1300`), which acts on its first element that holds. A
//! condition that holds either stops the run at once or goes through
//! `compare_to_target` (`:1427-1446`): when the value is farther from its
//! limit than `when_to_stop_atol + when_to_stop_rtol max(|value|,
//! |limit|)`, the try is redone with half the step; otherwise the run
//! stops. At MESA's default tolerances (`1d99`,
//! `controls.defaults:971-972`) every condition that holds stops the run.
//!
//! [`Stops::check`] applies the table to a [`Measure`] of one state. The
//! run asks it twice: on the try the controller would accept
//! ([`Phase::Try`], quantities of the state only), where a redo becomes a
//! rejected try of half the step; and on the accepted state with its
//! history row ([`Phase::Accepted`]), where a stop ends the run. The two
//! agree on every condition the try can measure, because the accepted
//! state is the try's.
//!
//! Only the controls of [`KINDS`] are applied; a case that sets any other
//! stop condition is refused at intake.

use std::fmt;

use spyres_next_engine::state::State;
use spyres_next_num::{Exact, MathPolicy};

use crate::consts::{FOUR_PI, LN10, L_SUN, M_SUN, R_SUN, SIGMA_SB, YEAR};
use crate::error::ToyError as StarError;
use crate::report::{Report, ReportControls};
use crate::species::Species;

/// A quantity a stop condition reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Quantity {
    /// `star_age` (yr).
    StarAge,
    /// `time/secday` (d).
    TimeDays,
    /// `time` (s).
    TimeSeconds,
    /// `model_number`.
    ModelNumber,
    /// `log_center_temperature`: `center_value(lnT)/ln10`.
    LogCenterT,
    /// `log_center_density`: `center_value(lnd)/ln10`.
    LogCenterRho,
    /// `log_max_temperature`: the largest `lnT/ln10` of any cell.
    LogMaxT,
    /// `log_surface_radius`: `log10(R_surf / R_sun)` (`do_one_utils.f90:1025`).
    LogRsurf,
    /// `center_gamma`: `center_value(gam)`, the plasma coupling
    /// ([`Report::center_gamma`], `do_one_utils.f90:651`).
    CenterGamma,
    /// `star_mass` (Msun).
    StarMass,
    /// `remnant_mass` (Msun, `do_one_utils.f90:885`).
    RemnantMass,
    /// `star_mass - he_core_mass` (Msun, `do_one_utils.f90:912`).
    EnvelopeMass,
    /// `he_core_mass` (Msun).
    HeCoreMass,
    /// `co_core_mass` (Msun).
    CoCoreMass,
    /// `center_he4` when `center_h1 < 1e-4`, else `+inf`
    /// (`HB_limit`, `do_one_utils.f90:874-875`).
    CenterHe4ForHb,
    /// `he_core_mass - co_core_mass` (Msun) when `he_core_mass >= co_core_mass`,
    /// `co_core_mass > 0`, and `center_he4 < 1e-4`, else `+inf`
    /// (`he_layer_mass_lower_limit`, `do_one_utils.f90:942-949`).
    HeLayerMass,
    /// `Teff` (K).
    Teff,
    /// `log10(Teff)`.
    LogTeff,
    /// `log_surface_luminosity`: `log10(L(1)/Lsun)`.
    LogL,
    /// `log_surface_pressure`: `lnPeos(1)/ln10`, the outer cell's EOS
    /// pressure (`do_one_utils.f90:649`).
    LogSurfP,
    /// `power_nuc_burn` (Lsun).
    PowerNuc,
    /// `power_h_burn` (Lsun).
    PowerH,
    /// `power_he_burn` (Lsun).
    PowerHe,
    /// `L_nuc_burn_total / L_phot` (`do_one_utils.f90:658-659`).
    LnucDivL,
    /// `v_surf / sqrt(2 * cgrav(1) * m(1) / r_phot)` (`do_one_utils.f90:637-643`).
    VSurfDivVEsc,
    /// `center_avg_x` of the species with this network index.
    CenterAvgX(usize),
    /// The star's total mass of the species with this network index
    /// (Msun), `dot_product(dm, xa(j,:))/Msun`, or -1 for a species not
    /// in the network (`get_species_mass`, `do_one_utils.f90:1450-1462`).
    SpeciesMass(Option<usize>),
    /// `abs(cumulative_energy_error / total_energy)`.
    RelRunEErr,
    /// `R_center` (cm, `do_one_utils.f90:1097`).
    CenterR,
    /// `fe_core_infall` (cm s^-1, [`Report::fe_core_infall`]).
    FeCoreInfall,
    /// `abs(error_in_energy_conservation / total_energy_end)` of the step
    /// (`do_one_utils.f90:1102`).
    RelStepEErr,
    /// `stop_at_phase_TP_AGB` (`1.0` when active, `0.0` otherwise).
    PhaseTpAgb,
    /// `stop_at_phase_C_Burn` (`1.0` when active, `0.0` otherwise).
    PhaseCBurn,
    /// `stop_at_phase_Ne_Burn` (`1.0` when active, `0.0` otherwise).
    PhaseNeBurn,
    /// `stop_at_phase_O_Burn` (`1.0` when active, `0.0` otherwise).
    PhaseOBurn,
}

impl Quantity {
    /// Whether the quantity is measured from the state alone, and so on
    /// a try before acceptance ([`Phase::Try`]).
    #[must_use]
    pub const fn of_state(self) -> bool {
        !matches!(
            self,
            Self::PowerNuc
                | Self::LogSurfP
                | Self::PowerH
                | Self::PowerHe
                | Self::LnucDivL
                | Self::RelRunEErr
                | Self::RelStepEErr
                | Self::PhaseTpAgb
                | Self::PhaseCBurn
                | Self::PhaseNeBurn
                | Self::PhaseOBurn
        )
    }
}

/// Why a quantity has no value.
#[derive(Debug, Clone, PartialEq)]
pub enum Unmeasured {
    /// Not measured in this phase ([`Quantity::of_state`]).
    NotInPhase,
    /// Measuring failed.
    Failed(String),
}

/// The quantities of one state.
pub trait Measure {
    /// The value of `q`.
    ///
    /// # Errors
    /// When `q` is not measured here or measuring it fails.
    fn value(&self, q: Quantity) -> Result<f64, Unmeasured>;
}

/// MESA's test of a condition against its limit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Test {
    /// `>=` the limit.
    AtLeast,
    /// `<=` the limit.
    AtMost,
    /// `>` the limit.
    Above,
    /// `<` the limit.
    Below,
    /// `<=` the limit and not negative: a species outside the network
    /// (mass -1) never holds (`do_one_utils.f90:893-894`).
    AtMostNonNegative,
}

impl Test {
    fn holds(self, v: f64, limit: f64) -> bool {
        match self {
            Self::AtLeast => v >= limit,
            Self::AtMost => v <= limit,
            Self::Above => v > limit,
            Self::Below => v < limit,
            Self::AtMostNonNegative => v >= 0.0 && v <= limit,
        }
    }

    const fn symbol(self) -> &'static str {
        match self {
            Self::AtLeast => ">=",
            Self::AtMost | Self::AtMostNonNegative => "<=",
            Self::Above => ">",
            Self::Below => "<",
        }
    }
}

/// What a condition that holds does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Action {
    /// `compare_to_target`: redo with half the step when farther from the
    /// limit than the tolerances, else stop.
    Compare,
    /// Stop at once.
    Stop,
    /// Stop when the step's relative energy error
    /// ([`Quantity::RelStepEErr`]) is below
    /// [`Stops::hard_limit_rel_e_err`]; otherwise only print, which ends
    /// the `else if` chain without stopping, and the central loops still
    /// run (`fe_core_infall_limit`, `do_one_utils.f90:1101-1113`, `1267`).
    StopIfEnergy,
}

/// A stop control of [`KINDS`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Kind {
    /// The control's MESA name, lower case.
    pub control: &'static str,
    /// The first line of its test in `do_one_utils.f90` (MESA 26.4.1).
    pub line: u32,
    /// Its test.
    pub test: Test,
    /// What it does when it holds.
    pub action: Action,
}

const fn k(control: &'static str, line: u32, test: Test, a: Action) -> Kind {
    Kind {
        control,
        line,
        test,
        action: a,
    }
}

use Action::{Compare, Stop, StopIfEnergy};
use Test::{Above, AtLeast, AtMost, AtMostNonNegative, Below};

/// The stop controls applied, in MESA's order (`do_one_utils.f90`). The
/// conditions between them that are not listed are refused at intake
/// when a case sets them.
pub const KINDS: &[Kind] = &[
    k("max_abs_rel_run_e_err", 713, Above, Stop),
    k("max_age", 769, AtLeast, Compare),
    k("max_age_in_days", 773, AtLeast, Compare),
    k("max_age_in_seconds", 777, AtLeast, Compare),
    k("max_model_number", 798, AtLeast, Stop),
    k("log_center_temp_upper_limit", 827, AtLeast, Compare),
    k("log_center_temp_lower_limit", 831, AtMost, Compare),
    k("log_center_density_lower_limit", 853, AtMost, Compare),
    k("log_center_density_upper_limit", 858, AtLeast, Compare),
    k("gamma_center_limit", 862, Above, Compare),
    k("log_max_temp_upper_limit", 866, AtLeast, Compare),
    k("log_max_temp_lower_limit", 870, AtMost, Compare),
    k("hb_limit", 874, Below, Compare),
    k("star_mass_min_limit", 877, AtMost, Compare),
    k("star_mass_max_limit", 881, AtLeast, Compare),
    k("remnant_mass_min_limit", 885, AtMost, Compare),
    // With the species of `star_species_mass_<min|max>_limit_iso`.
    k(
        "star_species_mass_min_limit",
        893,
        AtMostNonNegative,
        Compare,
    ),
    k("star_species_mass_max_limit", 899, AtLeast, Compare),
    k("envelope_mass_limit", 912, Below, Compare),
    k("he_core_mass_limit", 922, AtLeast, Compare),
    k("co_core_mass_limit", 926, AtLeast, Compare),
    k("he_layer_mass_lower_limit", 946, Below, Compare),
    k("teff_lower_limit", 958, AtMost, Compare),
    k("teff_upper_limit", 962, AtLeast, Compare),
    k("log_teff_lower_limit", 1005, AtMost, Compare),
    k("log_teff_upper_limit", 1009, AtLeast, Compare),
    k("log_rsurf_upper_limit", 1025, AtLeast, Compare),
    k("log_psurf_lower_limit", 1029, AtMost, Compare),
    k("log_psurf_upper_limit", 1033, AtLeast, Compare),
    k("log_l_lower_limit", 1045, AtMost, Compare),
    k("log_l_upper_limit", 1049, AtLeast, Compare),
    k("power_nuc_burn_upper_limit", 1061, AtLeast, Compare),
    k("power_h_burn_upper_limit", 1065, AtLeast, Compare),
    k("power_he_burn_upper_limit", 1069, AtLeast, Compare),
    k("power_nuc_burn_lower_limit", 1077, Below, Compare),
    k("power_h_burn_lower_limit", 1081, Below, Compare),
    k("power_he_burn_lower_limit", 1085, Below, Compare),
    k("center_r_lower_limit", 1097, Below, Compare),
    k("fe_core_infall_limit", 1101, Above, StopIfEnergy),
    k("v_surf_div_v_esc_limit", 1155, AtLeast, Compare),
    // `stop_near_zams`, with `Lnuc_div_L_zams_limit` as its limit.
    k("stop_near_zams", 1166, AtLeast, Stop),
    k("stop_at_phase_tp_agb", 1222, AtLeast, Stop),
    k("stop_at_phase_c_burn", 1228, AtLeast, Stop),
    k("stop_at_phase_ne_burn", 1234, AtLeast, Stop),
    k("stop_at_phase_o_burn", 1240, AtLeast, Stop),
    k("xa_central_lower_limit", 1249, Below, Compare),
    k("xa_central_upper_limit", 1276, Above, Compare),
];

/// Maps a control name from [`KINDS`] (or `max_number_retries`) to MESA
/// `26.4.1`'s exact `termination_code_str`
/// (`star/private/star_private_def.f90:85-204`,
/// `star/private/do_one_utils.f90:713-1280`).
#[must_use]
pub fn mesa_termination_code(control: &str) -> Option<&'static str> {
    let key = control.to_ascii_lowercase();
    Some(match key.as_str() {
        "max_abs_rel_run_e_err" => "exceeded max abs rel_run_E_err",
        "max_age" | "max_age_in_days" | "max_age_in_seconds" => "max_age",
        "max_model_number" => "max_model_number",
        "max_number_retries" => "max_number_retries",
        "log_center_temp_upper_limit" => "log_center_temp_upper_limit",
        "log_center_temp_lower_limit" => "log_center_temp_lower_limit",
        "log_center_density_lower_limit" => "log_center_density_lower_limit",
        "log_center_density_upper_limit" => "log_center_density_upper_limit",
        "gamma_center_limit" => "gamma_center_limit",
        "log_max_temp_upper_limit" => "log_max_temp_upper_limit",
        "log_max_temp_lower_limit" => "log_max_temp_lower_limit",
        "hb_limit" => "HB_limit",
        "star_mass_min_limit" => "star_mass_min_limit",
        "star_mass_max_limit" => "star_mass_max_limit",
        "remnant_mass_min_limit" => "remnant_mass_min_limit",
        "star_species_mass_min_limit" => "star_species_mass_min_limit",
        "star_species_mass_max_limit" => "star_species_mass_max_limit",
        "envelope_mass_limit" => "envelope_mass_limit",
        "he_core_mass_limit" => "he_core_mass_limit",
        "co_core_mass_limit" => "co_core_mass_limit",
        "he_layer_mass_lower_limit" => "he_layer_mass_lower_limit",
        "teff_lower_limit" => "Teff_lower_limit",
        "teff_upper_limit" => "Teff_upper_limit",
        "log_teff_lower_limit" => "log_Teff_lower_limit",
        "log_teff_upper_limit" => "log_Teff_upper_limit",
        "log_rsurf_upper_limit" => "log_Rsurf_upper_limit",
        "log_psurf_lower_limit" => "log_Psurf_lower_limit",
        "log_psurf_upper_limit" => "log_Psurf_upper_limit",
        "log_l_lower_limit" => "log_L_lower_limit",
        "log_l_upper_limit" => "log_L_upper_limit",
        "power_nuc_burn_upper_limit" => "power_nuc_burn_upper_limit",
        "power_h_burn_upper_limit" => "power_h_burn_upper_limit",
        "power_he_burn_upper_limit" => "power_he_burn_upper_limit",
        "power_nuc_burn_lower_limit" => "power_nuc_burn_lower_limit",
        "power_h_burn_lower_limit" => "power_h_burn_lower_limit",
        "power_he_burn_lower_limit" => "power_he_burn_lower_limit",
        "center_r_lower_limit" => "center_R_lower_limit",
        "fe_core_infall_limit" => "fe_core_infall_limit",
        "v_surf_div_v_esc_limit" => "v_surf_div_v_esc_limit",
        "stop_near_zams" => "Lnuc_div_L_zams_limit",
        "stop_at_phase_tp_agb" => "phase_TP_AGB",
        "stop_at_phase_c_burn" => "phase_C_Burn",
        "stop_at_phase_ne_burn" => "phase_Ne_Burn",
        "stop_at_phase_o_burn" => "phase_O_Burn",
        "xa_central_lower_limit" => "xa_central_lower_limit",
        "xa_central_upper_limit" => "xa_central_upper_limit",
        _ => return None,
    })
}

/// Where a condition sits in `do_check_limits`: each group acts on its
/// first condition that holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Group {
    Energy,
    Chain,
    CentralLower,
    CentralUpper,
}

impl Kind {
    fn group(&self) -> Group {
        match self.control {
            "max_abs_rel_run_e_err" => Group::Energy,
            "xa_central_lower_limit" => Group::CentralLower,
            "xa_central_upper_limit" => Group::CentralUpper,
            _ => Group::Chain,
        }
    }

    /// The quantity it tests (`sp`: the species of a central limit).
    fn quantity(&self, sp: usize) -> Quantity {
        use Quantity as Q;
        let c = self.control;
        match c {
            "max_abs_rel_run_e_err" => Q::RelRunEErr,
            "max_age" => Q::StarAge,
            "max_age_in_days" => Q::TimeDays,
            "max_age_in_seconds" => Q::TimeSeconds,
            "max_model_number" => Q::ModelNumber,
            "stop_near_zams" => Q::LnucDivL,
            "v_surf_div_v_esc_limit" => Q::VSurfDivVEsc,
            "stop_at_phase_tp_agb" => Q::PhaseTpAgb,
            "stop_at_phase_c_burn" => Q::PhaseCBurn,
            "stop_at_phase_ne_burn" => Q::PhaseNeBurn,
            "stop_at_phase_o_burn" => Q::PhaseOBurn,
            "hb_limit" => Q::CenterHe4ForHb,
            "envelope_mass_limit" => Q::EnvelopeMass,
            "he_core_mass_limit" => Q::HeCoreMass,
            "co_core_mass_limit" => Q::CoCoreMass,
            "he_layer_mass_lower_limit" => Q::HeLayerMass,
            "remnant_mass_min_limit" => Q::RemnantMass,
            "center_r_lower_limit" => Q::CenterR,
            "fe_core_infall_limit" => Q::FeCoreInfall,
            "gamma_center_limit" => Q::CenterGamma,
            _ if c.starts_with("xa_central") => Q::CenterAvgX(sp),
            _ if c.starts_with("log_center_temp") => Q::LogCenterT,
            _ if c.starts_with("log_center_density") => Q::LogCenterRho,
            _ if c.starts_with("log_max_temp") => Q::LogMaxT,
            _ if c.starts_with("star_species_mass") => Q::SpeciesMass(Some(sp)),
            _ if c.starts_with("star_mass") => Q::StarMass,
            _ if c.starts_with("teff") => Q::Teff,
            _ if c.starts_with("log_teff") => Q::LogTeff,
            _ if c.starts_with("log_rsurf") => Q::LogRsurf,
            _ if c.starts_with("log_l_") => Q::LogL,
            _ if c.starts_with("log_psurf") => Q::LogSurfP,
            _ if c.starts_with("power_nuc") => Q::PowerNuc,
            _ if c.starts_with("power_h_") => Q::PowerH,
            _ => Q::PowerHe,
        }
    }

    /// Whether MESA applies the control at `limit`: the energy, age and
    /// mass limits only when positive, `max_model_number` when not
    /// negative, a central lower limit above zero and an upper limit
    /// strictly between zero and one (`:713`, `:769-777`, `:798`, `:877`,
    /// `:881`, `:1250`, `:1277-1278`).
    fn on_at(&self, limit: f64) -> bool {
        match self.control {
            "max_model_number" => limit >= 0.0,
            "xa_central_upper_limit" => limit > 0.0 && limit < 1.0,
            "max_abs_rel_run_e_err"
            | "max_age"
            | "max_age_in_days"
            | "max_age_in_seconds"
            | "star_mass_min_limit"
            | "star_mass_max_limit"
            | "hb_limit"
            | "he_layer_mass_lower_limit"
            | "xa_central_lower_limit" => limit > 0.0,
            _ => true,
        }
    }
}

/// One condition in force.
#[derive(Debug, Clone, PartialEq)]
pub struct Condition {
    /// Rank in [`KINDS`] (MESA's order), then `j` within a central loop.
    rank: (usize, usize),
    kind: Kind,
    /// The control as the case names it (with `(j)` and the species for a
    /// central limit).
    pub name: String,
    /// The quantity tested.
    pub quantity: Quantity,
    /// The limit.
    pub limit: f64,
}

impl Condition {
    /// The condition's MESA control name (lower case, without `(j)`).
    #[must_use]
    pub const fn control(&self) -> &'static str {
        self.kind.control
    }

    fn describe(&self, v: f64) -> String {
        format!(
            "{}: {v} {} {} (do_one_utils.f90:{})",
            self.name,
            self.kind.test.symbol(),
            self.limit,
            self.kind.line
        )
    }
}

/// The phase in which [`Stops::check`] is asked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    /// On the try the controller would accept: only a redo is acted on.
    Try,
    /// On the accepted state with its history row.
    Accepted,
}

/// What [`Stops::check`] found.
#[derive(Debug, Clone, PartialEq)]
pub enum Verdict {
    /// No condition holds (or, on a try, none decided).
    Continue,
    /// Redo the try with half the step (`compare_to_target`).
    Redo(String),
    /// Stop the run.
    Stop(String),
}

/// A stop condition the table cannot hold, or a failed measurement.
#[derive(Debug, Clone, PartialEq)]
pub struct StopError(pub String);

impl fmt::Display for StopError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for StopError {}

/// The stop conditions of a run, in MESA's order.
#[derive(Debug, Clone, PartialEq)]
pub struct Stops {
    conditions: Vec<Condition>,
    /// Central limits named by species, before the network is known:
    /// `(lower, j, species, limit)` ([`Stops::push_central_named`]).
    named: Vec<(bool, usize, String, f64)>,
    /// Species-mass limits before the network is known: `(min, species,
    /// limit)` ([`Stops::push_species_mass_named`]).
    named_mass: Vec<(bool, String, f64)>,
    /// `when_to_stop_rtol`.
    pub rtol: f64,
    /// `when_to_stop_atol`.
    pub atol: f64,
    /// `hard_limit_for_rel_error_in_energy_conservation`
    /// (`controls.defaults`, `1d-3`): the energy gate of
    /// [`Action::StopIfEnergy`].
    pub hard_limit_rel_e_err: f64,
}

impl Default for Stops {
    /// No conditions, MESA's default tolerances.
    fn default() -> Self {
        Self::with_tolerances(1e99, 1e99)
    }
}

impl Stops {
    /// No conditions, with `when_to_stop_rtol` and `when_to_stop_atol`.
    #[must_use]
    pub const fn with_tolerances(rtol: f64, atol: f64) -> Self {
        Self {
            conditions: Vec::new(),
            named: Vec::new(),
            named_mass: Vec::new(),
            rtol,
            atol,
            hard_limit_rel_e_err: 1e-3,
        }
    }

    fn kind(control: &str) -> Result<(usize, Kind), StopError> {
        KINDS
            .iter()
            .position(|r| r.control == control)
            .map(|i| (i, KINDS[i]))
            .ok_or_else(|| {
                StopError(format!("{control}: not a stop of the table"))
            })
    }

    /// Whether any active condition tests `phase_TP_AGB`.
    #[must_use]
    pub fn wants_burn_he_conv(&self) -> bool {
        self.conditions
            .iter()
            .any(|c| c.quantity == Quantity::PhaseTpAgb)
    }

    /// Adds `control` at `limit` where MESA applies it at that value
    /// (for `stop_near_zams`, `limit` is `Lnuc_div_L_zams_limit`); returns
    /// whether it was added. A central limit needs [`Stops::push_central`].
    ///
    /// # Errors
    /// For a control not in [`KINDS`], a central limit, or a control
    /// already present.
    pub fn push(
        &mut self,
        control: &str,
        limit: f64,
    ) -> Result<bool, StopError> {
        let (rank, kind) = Self::kind(control)?;
        if !matches!(kind.group(), Group::Chain | Group::Energy)
            || control.starts_with("star_species_mass")
        {
            return Err(StopError(format!(
                "{control} names its species: Stops::push_central or \
                 Stops::push_species_mass_named"
            )));
        }
        if self.conditions.iter().any(|c| c.kind == kind) {
            return Err(StopError(format!("{control} given twice")));
        }
        let on = kind.on_at(limit);
        if on {
            self.insert(Condition {
                rank: (rank, 0),
                kind,
                name: control.to_owned(),
                quantity: kind.quantity(0),
                limit,
            });
        }
        Ok(on)
    }

    /// Adds element `j` of `xa_central_lower_limit` (`lower`) or
    /// `xa_central_upper_limit` for `species`, at network index `sp`
    /// (`None`: not in the network, which MESA skips, `:1261`); returns
    /// whether it was added.
    pub fn push_central(
        &mut self,
        lower: bool,
        j: usize,
        species: &str,
        sp: Option<usize>,
        limit: f64,
    ) -> bool {
        let control = if lower {
            "xa_central_lower_limit"
        } else {
            "xa_central_upper_limit"
        };
        let Ok((rank, kind)) = Self::kind(control) else {
            return false;
        };
        let (Some(sp), true) = (sp, kind.on_at(limit)) else {
            return false;
        };
        self.insert(Condition {
            rank: (rank, j),
            kind,
            name: format!("{control}({j}) {species}"),
            quantity: kind.quantity(sp),
            limit,
        });
        true
    }

    /// As [`Stops::push_central`] for a species known by name only,
    /// placed when the network is known ([`Stops::resolve`]).
    pub fn push_central_named(
        &mut self,
        lower: bool,
        j: usize,
        species: &str,
        limit: f64,
    ) {
        self.named.push((lower, j, species.to_owned(), limit));
    }

    /// Adds `star_species_mass_min_limit` (`min`) or
    /// `star_species_mass_max_limit` at `limit` for the species named by
    /// its `_iso` control, placed when the network is known
    /// ([`Stops::resolve`]). MESA tests both at every value
    /// (`do_one_utils.f90:893-902`); at their defaults (no species, limit
    /// 0) neither can hold, and the caller need not add them.
    pub fn push_species_mass_named(
        &mut self,
        min: bool,
        species: &str,
        limit: f64,
    ) {
        self.named_mass.push((min, species.to_owned(), limit));
    }

    /// Places the central limits named by species with the network
    /// index `index` gives (`None`: not in the network, which MESA skips,
    /// `:1261`), and the species-mass limits (`None`: mass -1, as MESA's
    /// `get_species_mass`). Returns the central species skipped.
    pub fn resolve(
        &mut self,
        index: impl Fn(&str) -> Option<usize>,
    ) -> Vec<String> {
        for (min, species, limit) in std::mem::take(&mut self.named_mass) {
            let control = if min {
                "star_species_mass_min_limit"
            } else {
                "star_species_mass_max_limit"
            };
            let Ok((rank, kind)) = Self::kind(control) else {
                continue;
            };
            self.insert(Condition {
                rank: (rank, 0),
                kind,
                name: format!("{control} {species}"),
                quantity: Quantity::SpeciesMass(index(&species)),
                limit,
            });
        }
        let mut skipped = Vec::new();
        for (lower, j, species, limit) in std::mem::take(&mut self.named) {
            let sp = index(&species);
            if sp.is_none() {
                skipped.push(species.clone());
            }
            self.push_central(lower, j, &species, sp, limit);
        }
        skipped
    }

    fn insert(&mut self, c: Condition) {
        let at = self.conditions.partition_point(|d| d.rank <= c.rank);
        self.conditions.insert(at, c);
    }

    /// The conditions in force, in MESA's order.
    #[must_use]
    pub fn conditions(&self) -> &[Condition] {
        &self.conditions
    }

    /// Whether the tolerances let `compare_to_target` ask for a redo.
    #[must_use]
    pub fn can_redo(&self) -> bool {
        self.rtol < 1e98 || self.atol < 1e98
    }

    /// Conditions that can ask for a redo but read a quantity not of the
    /// state: a try cannot measure them, so a case with finite tolerances
    /// and any of them is refused.
    #[must_use]
    pub fn redo_without_state(&self) -> Vec<&str> {
        if !self.can_redo() {
            return Vec::new();
        }
        self.conditions
            .iter()
            .filter(|c| c.kind.action == Compare && !c.quantity.of_state())
            .map(|c| c.name.as_str())
            .collect()
    }

    /// The step after `dt_next` (s) from `time` (s) when an age limit
    /// clips it, as MESA's `pick_next_timestep` does so that the run
    /// lands on `max_age`, `max_age_in_days` or `max_age_in_seconds`, the
    /// first of them the step would pass (`evolve.f90:2079-2088`); zero or
    /// less means the age is reached and MESA stops before the step
    /// (`evolve.f90:1830-1836`).
    #[must_use]
    pub fn age_cap(&self, time: f64, dt_next: f64) -> Option<f64> {
        let limit = |control: &str, unit: f64| {
            self.conditions
                .iter()
                .find(|c| c.kind.control == control)
                .map(|c| c.limit * unit)
        };
        [
            limit("max_age", YEAR),
            limit("max_age_in_days", SECDAY),
            limit("max_age_in_seconds", 1.0),
        ]
        .into_iter()
        .flatten()
        .find(|end| time + dt_next > *end)
        .map(|end| (end - time).max(0.0))
    }

    /// Applies the table to `m` in `phase`.
    ///
    /// # Errors
    /// When measuring a quantity fails, or (on the accepted state) a
    /// quantity is not measured.
    pub fn check(
        &self,
        m: &dyn Measure,
        phase: Phase,
    ) -> Result<Verdict, StopError> {
        // The first condition that holds decides: the chain acts on its
        // first, and a central loop is reached only when nothing before
        // it acted (`:1245`, `:1274`) and exits on its first element.
        // Set when `fe_core_infall_limit` held but its energy gate did not:
        // the rest of the chain is skipped (`do_one_utils.f90:1110-1113`).
        let mut chain_ended = false;
        for c in &self.conditions {
            let group = c.kind.group();
            if chain_ended && group == Group::Chain {
                continue;
            }
            let v = match (m.value(c.quantity), phase) {
                (Ok(v), _) => v,
                // On a try the run's energy error is not measured: the
                // chain decides the redo (MESA would stop first when the
                // error is over its limit; the accepted state then stops
                // after the redo).
                (Err(Unmeasured::NotInPhase), Phase::Try)
                    if group == Group::Energy =>
                {
                    continue
                }
                // Any other unmeasured condition leaves the try
                // undecided: it is accepted and the accepted state
                // decides, so a try is never redone where MESA stops.
                (Err(Unmeasured::NotInPhase), Phase::Try) => {
                    return Ok(Verdict::Continue)
                }
                (Err(Unmeasured::NotInPhase), Phase::Accepted) => {
                    return Err(StopError(format!(
                        "{}: {:?} is not measured",
                        c.name, c.quantity
                    )))
                }
                (Err(Unmeasured::Failed(e)), _) => {
                    return Err(StopError(format!("{}: {e}", c.name)))
                }
            };
            if !c.kind.test.holds(v, c.limit) {
                continue;
            }
            let what = c.describe(v);
            if c.kind.action == Stop {
                return Ok(Verdict::Stop(what));
            }
            if c.kind.action == StopIfEnergy {
                let e = match (m.value(Quantity::RelStepEErr), phase) {
                    (Ok(e), _) => e,
                    (Err(Unmeasured::NotInPhase), Phase::Try) => {
                        return Ok(Verdict::Continue)
                    }
                    (Err(Unmeasured::NotInPhase), Phase::Accepted) => {
                        return Err(StopError(format!(
                            "{}: the step's energy error is not measured",
                            c.name
                        )))
                    }
                    (Err(Unmeasured::Failed(e)), _) => {
                        return Err(StopError(format!("{}: {e}", c.name)))
                    }
                };
                if e < self.hard_limit_rel_e_err {
                    return Ok(Verdict::Stop(what));
                }
                chain_ended = true;
                continue;
            }
            // `compare_to_target` (`do_one_utils.f90:1427-1446`).
            let err = (v - c.limit).abs()
                / (self.atol + self.rtol * v.abs().max(c.limit.abs()));
            return Ok(if err > 1.0 {
                Verdict::Redo(format!("{what}, redo with half the step"))
            } else {
                Verdict::Stop(what)
            });
        }
        Ok(Verdict::Continue)
    }
}

/// MESA's `secday` (s, `const/public/const_def.f90`).
const SECDAY: f64 = 86_400.0;

/// The quantities of a star state for [`Stops::check`].
///
/// On a try ([`StateMeasure::of_try`]) only the quantities of the state
/// are measured; on the accepted state ([`StateMeasure::accepted`]) also
/// the burning powers, from the network output of the row's evaluation,
/// and the run's energy error. `Teff`, `L` and the mass are those of the
/// history row (`Teff` from `L` and `R` of the surface cell, the mass
/// without the inner boundary), so a stop agrees with the row it ends on.
#[derive(Debug)]
pub struct StateMeasure<'a> {
    report: Report<'a>,
    species: &'a Species,
    state: &'a State,
    /// `sum dm eps_nuc` (erg s^-1) of the accepted state; `None` on a try.
    lnuc: Option<f64>,
    /// `ln P` of the outer cell from the accepted state's evaluation;
    /// `None` on a try.
    ln_p_surf: Option<f64>,
    /// `|cumulative_energy_error / total_energy|`, or why it is not
    /// measured; `None` on a try.
    rel_run_e_err: Option<Result<f64, String>>,
    /// `|error_in_energy_conservation / total_energy_end|` of the step, or
    /// why it is not measured; `None` on a try.
    rel_step_e_err: Option<Result<f64, String>>,
    /// `Teff` at the photosphere inside the model, when the run can have
    /// one ([`StateMeasure::with_phot`]).
    phot: Option<&'a crate::photosphere::PhotTeff>,
    /// Whether any convective region is a helium-burning convective region,
    /// for `stop_at_phase_TP_AGB` ([`StateMeasure::with_burn_he_conv`]).
    burn_he_conv: Option<bool>,
    /// Whether this is the first model of a run (`doing_first_model_of_run`,
    /// `star_utils.f90:2920`), where `phase_of_evolution` is `Starting` and no
    /// phase stop may fire.
    first_model: bool,
    /// Surface gravitational constant `cgrav(1)` (cm^3 g^-1 s^-2).
    cgrav_surf: f64,
}

impl<'a> StateMeasure<'a> {
    /// The quantities of a try's state.
    #[must_use]
    pub fn of_try(
        state: &'a State,
        species: &'a Species,
        ctl: ReportControls,
    ) -> Self {
        Self {
            report: Report::new(state, species, &[], ctl),
            species,
            state,
            lnuc: None,
            ln_p_surf: None,
            rel_run_e_err: None,
            rel_step_e_err: None,
            phot: None,
            burn_he_conv: None,
            first_model: false,
            cgrav_surf: crate::consts::G,
        }
    }

    /// Supplies the surface gravitational constant `cgrav(1)`
    /// (cm^3 g^-1 s^-2) for `v_surf_div_v_esc_limit`.
    #[must_use]
    pub const fn with_cgrav_surf(mut self, cgrav_surf: f64) -> Self {
        self.cgrav_surf = cgrav_surf;
        self
    }

    /// Supplies whether any convective region is a helium-burning region
    /// for `stop_at_phase_TP_AGB`.
    #[must_use]
    pub const fn with_burn_he_conv(
        mut self,
        burn_he_conv: Option<bool>,
    ) -> Self {
        self.burn_he_conv = burn_he_conv;
        self
    }

    /// Marks the first model of a run (`doing_first_model_of_run`,
    /// `star_utils.f90:2920`), suppressing all `stop_at_phase_*` checks.
    #[must_use]
    pub const fn with_first_model(mut self, first_model: bool) -> Self {
        self.first_model = first_model;
        self
    }

    /// Reads `Teff` at the photosphere inside the model from `phot` when
    /// `tau_factor < 1`, as MESA's `s% Teff` is (`set_phot_info`,
    /// `star_utils.f90:1094-1106`).
    #[must_use]
    pub const fn with_phot(
        mut self,
        phot: Option<&'a crate::photosphere::PhotTeff>,
    ) -> Self {
        self.phot = phot;
        self
    }

    /// MESA's `Teff` (K) at the photosphere inside the model; `None` when
    /// it is the surface face's ([`Self::teff4`]).
    fn phot_teff(&self) -> Result<Option<f64>, Unmeasured> {
        self.phot.map_or(Ok(None), |p| {
            p.of(self.state)
                .map(|v| v.map(|(teff, _)| teff))
                .map_err(Unmeasured::Failed)
        })
    }

    /// The quantities of the accepted state, with the network output of
    /// its evaluation (`eps_nuc` per cell, erg g^-1 s^-1, and the category
    /// powers, [`Report::new`]), the outer cell's `ln P` from it, and the
    /// run's and the step's relative energy errors.
    #[must_use]
    pub fn accepted(
        state: &'a State,
        species: &'a Species,
        ctl: ReportControls,
        (eps_nuc, eps_cats, ln_p_surf): (&[f64], &'a [f64], f64),
        (rel_run_e_err, rel_step_e_err): (
            Result<f64, String>,
            Result<f64, String>,
        ),
    ) -> Self {
        let lnuc = state.dm.iter().zip(eps_nuc).map(|(dm, e)| dm * e).sum();
        Self {
            report: Report::new(state, species, eps_cats, ctl),
            species,
            state,
            lnuc: Some(lnuc),
            ln_p_surf: Some(ln_p_surf),
            rel_run_e_err: Some(rel_run_e_err),
            rel_step_e_err: Some(rel_step_e_err),
            phot: None,
            burn_he_conv: None,
            first_model: false,
            cgrav_surf: crate::consts::G,
        }
    }

    /// `L(1) / (4 pi R(1)^2 sigma)` (K^4), as the history row forms it
    /// with `tau_factor >= 1`; below 1 MESA's `Teff` is at the photosphere
    /// inside the model ([`Self::phot_teff`]).
    fn teff4(&self) -> f64 {
        let r = Exact::exp(self.state.ln_r[0]);
        self.state.lum[0] / (FOUR_PI * r * r * SIGMA_SB)
    }
}

impl Measure for StateMeasure<'_> {
    fn value(&self, q: Quantity) -> Result<f64, Unmeasured> {
        let failed = |e: StarError| Unmeasured::Failed(e.to_string());
        let s = self.state;
        Ok(match q {
            Quantity::StarAge => s.age / YEAR,
            Quantity::TimeDays => s.age / SECDAY,
            Quantity::TimeSeconds => s.age,
            #[allow(clippy::cast_precision_loss)]
            Quantity::ModelNumber => s.model_number as f64,
            Quantity::LogCenterT => self.report.log_center_temperature(),
            Quantity::LogCenterRho => self.report.log_center_density(),
            Quantity::CenterGamma => self.report.center_gamma(),
            Quantity::LogMaxT => {
                s.ln_t.iter().copied().fold(f64::NEG_INFINITY, f64::max) / LN10
            }
            Quantity::LogRsurf => Exact::log10(Exact::exp(s.ln_r[0]) / R_SUN),
            Quantity::StarMass => s.dm.iter().sum::<f64>() / M_SUN,
            Quantity::EnvelopeMass => {
                (s.dm.iter().sum::<f64>() / M_SUN)
                    - self.report.he_core_mass().map_err(failed)?
            }
            Quantity::HeCoreMass => {
                self.report.he_core_mass().map_err(failed)?
            }
            Quantity::CoCoreMass => {
                self.report.co_core_mass().map_err(failed)?
            }
            Quantity::CenterHe4ForHb => {
                let Some(he4) = self.species.index("he4") else {
                    return Ok(f64::INFINITY);
                };
                let h1 = self
                    .species
                    .index("h1")
                    .map_or(0.0, |j| self.report.center_avg_x(Some(j)));
                if h1 < 1e-4 {
                    self.report.center_avg_x(Some(he4))
                } else {
                    f64::INFINITY
                }
            }
            Quantity::HeLayerMass => {
                let Some(he4) = self.species.index("he4") else {
                    return Ok(f64::INFINITY);
                };
                let he_core = self.report.he_core_mass().map_err(failed)?;
                let co_core = self.report.co_core_mass().map_err(failed)?;
                let center_he4 = self.report.center_avg_x(Some(he4));
                if he_core >= co_core && co_core > 0.0 && center_he4 < 1e-4 {
                    he_core - co_core
                } else {
                    f64::INFINITY
                }
            }
            Quantity::Teff => match self.phot_teff()? {
                Some(t) => t,
                None => Exact::exp(0.25 * Exact::ln(self.teff4())),
            },
            Quantity::LogTeff => match self.phot_teff()? {
                Some(t) => Exact::log10(t),
                None => 0.25 * Exact::log10(self.teff4()),
            },
            Quantity::LogL => Exact::log10(s.lum[0] / L_SUN),
            Quantity::LogSurfP => {
                self.ln_p_surf.ok_or(Unmeasured::NotInPhase)? / LN10
            }
            Quantity::CenterAvgX(j) => self.report.center_avg_x(Some(j)),
            Quantity::SpeciesMass(None) => -1.0,
            Quantity::SpeciesMass(Some(j)) => {
                let mut sum = 0.0;
                for (k, dm) in s.dm.iter().enumerate() {
                    sum += dm * s.x.get(j, k);
                }
                sum / M_SUN
            }
            Quantity::PowerNuc => {
                self.lnuc.ok_or(Unmeasured::NotInPhase)? / L_SUN
            }
            // `L_nuc_burn_total / L_phot`, zero when `L_phot <= 0`
            // (`do_one_utils.f90:658-664`).
            Quantity::LnucDivL => {
                let lnuc = self.lnuc.ok_or(Unmeasured::NotInPhase)?;
                if s.lum[0] > 0.0 {
                    (lnuc / L_SUN) / (s.lum[0] / L_SUN)
                } else {
                    0.0
                }
            }
            // `v_surf / sqrt(2 * cgrav(1) * m(1) / (photosphere_r * Rsun))`
            // (`do_one_utils.f90:614, 637-643`).
            Quantity::VSurfDivVEsc => {
                let v_surf = s
                    .vel
                    .as_deref()
                    .and_then(|v| v.first().copied())
                    .unwrap_or(0.0);
                let r_phot = match self.phot {
                    Some(p) => {
                        match p.radius_of(s).map_err(Unmeasured::Failed)? {
                            Some(r) => r,
                            None => Exact::exp(s.ln_r[0]),
                        }
                    }
                    None => Exact::exp(s.ln_r[0]),
                };
                let m_surf = s.inner.m + s.dm.iter().sum::<f64>();
                if r_phot <= 0.0 || self.cgrav_surf <= 0.0 || m_surf <= 0.0 {
                    0.0
                } else {
                    v_surf / (2.0 * self.cgrav_surf * m_surf / r_phot).sqrt()
                }
            }
            Quantity::PowerH | Quantity::PowerHe => {
                if self.lnuc.is_none() {
                    return Err(Unmeasured::NotInPhase);
                }
                let p = if q == Quantity::PowerH {
                    self.report.power_h_burn()
                } else {
                    self.report.power_he_burn()
                };
                p.map_err(failed)?
            }
            Quantity::RelRunEErr => match &self.rel_run_e_err {
                None => return Err(Unmeasured::NotInPhase),
                Some(Ok(v)) => *v,
                Some(Err(e)) => return Err(Unmeasured::Failed(e.clone())),
            },
            Quantity::RelStepEErr => match &self.rel_step_e_err {
                None => return Err(Unmeasured::NotInPhase),
                Some(Ok(v)) => *v,
                Some(Err(e)) => return Err(Unmeasured::Failed(e.clone())),
            },
            Quantity::CenterR => s.inner.r,
            Quantity::FeCoreInfall => {
                self.report.fe_core_infall().map_err(failed)?
            }
            Quantity::RemnantMass => self.report.remnant_mass(),
            Quantity::PhaseTpAgb => {
                if self.lnuc.is_none() {
                    return Err(Unmeasured::NotInPhase);
                }
                if self.first_model {
                    return Ok(0.0);
                }
                let he_conv =
                    self.burn_he_conv.ok_or(Unmeasured::NotInPhase)?;
                let phase =
                    self.report.phase_of_evolution(he_conv).map_err(failed)?;
                f64::from(phase == crate::report::EvolutionPhase::TpAgb)
            }
            Quantity::PhaseCBurn
            | Quantity::PhaseNeBurn
            | Quantity::PhaseOBurn => {
                if self.lnuc.is_none() {
                    return Err(Unmeasured::NotInPhase);
                }
                if self.first_model {
                    return Ok(0.0);
                }
                let phase =
                    self.report.phase_of_evolution(false).map_err(failed)?;
                let want = match q {
                    Quantity::PhaseCBurn => {
                        crate::report::EvolutionPhase::CBurn
                    }
                    Quantity::PhaseNeBurn => {
                        crate::report::EvolutionPhase::NeBurn
                    }
                    _ => crate::report::EvolutionPhase::OBurn,
                };
                f64::from(phase == want)
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phase_of_evolution_and_phase_stops_match_mesa() {
        use crate::report::{any_burn_he_conv_region, EvolutionPhase};
        use spyres_next_engine::micro::NUM_EPS_CATEGORIES;
        use spyres_next_engine::state::SpeciesMajor;

        let sp = Species::of_net_name("basic.net").expect("basic.net");
        let ns = sp.n();
        let i_h1 = sp.index("h1").expect("h1");
        let i_he4 = sp.index("he4").expect("he4");
        let i_c12 = sp.index("c12").expect("c12");
        let i_o16 = sp.index("o16").expect("o16");
        let nz = 4_usize;
        // Surface cell has 0.05 Msun He-rich envelope so he_core - co_core = 0.05 <= 0.1.
        let dm = vec![0.05 * M_SUN, 0.30 * M_SUN, 0.30 * M_SUN, 0.35 * M_SUN];
        let mut x = SpeciesMajor::zeros(ns, nz);
        for k in 0..nz {
            x.set(i_h1, k, 0.0);
            x.set(i_he4, k, if k == 0 { 0.5 } else { 1.0e-6 });
            x.set(i_c12, k, if k == 0 { 0.2 } else { 0.4 });
            x.set(i_o16, k, if k == 0 { 0.3 } else { 0.6 });
        }
        let s = State {
            dm: dm.clone(),
            ln_rho: vec![10.0; nz],
            ln_t: vec![8.0 * LN10; nz],
            ln_r: vec![12.0 * LN10; nz],
            lum: vec![1.0e3 * L_SUN; nz],
            x,
            ..State::default()
        };
        let mut cats = vec![0.0_f64; nz * NUM_EPS_CATEGORIES];
        let rep = Report::new(&s, &sp, &cats, ReportControls::default());
        assert_eq!(
            rep.phase_of_evolution(false).unwrap(),
            EvolutionPhase::Other
        );
        assert_eq!(
            rep.phase_of_evolution(true).unwrap(),
            EvolutionPhase::TpAgb
        );

        // `any_burn_he_conv_region` marks He-burning conv region and lets burn_z dominate.
        let classes = vec![
            crate::mlt::MixClass::None,
            crate::mlt::MixClass::Convective,
            crate::mlt::MixClass::Convective,
            crate::mlt::MixClass::None,
        ];
        assert!(any_burn_he_conv_region(
            &s,
            &sp,
            &classes,
            &crate::mixinfo::BurnRegions::default()
        ));
        let mut hot = s.clone();
        hot.ln_t = vec![9.0 * LN10; nz];
        // `check_region` scans `k_top..=(k_bot + 1)` (`mix_info.f90:707`),
        // which includes cell `0` above `classes[1] = Convective`; clear its
        // He so `max_y < max_y_for_z (1e-4)` and `burn_z` dominates.
        hot.x.set(i_he4, 0, 1.0e-6);
        assert!(!any_burn_he_conv_region(
            &hot,
            &sp,
            &classes,
            &crate::mixinfo::BurnRegions::default()
        ));

        // C-burn beats TP-AGB; O-burn beats C-burn.
        cats[16] = 1.0e3 * L_SUN / dm[0]; // icc -> 1000 Lsun
        let rep_c = Report::new(&s, &sp, &cats, ReportControls::default());
        assert_eq!(
            rep_c.phase_of_evolution(true).unwrap(),
            EvolutionPhase::CBurn
        );
        let mut st = Stops::default();
        assert!(st.push("stop_at_phase_tp_agb", 1.0).unwrap());
        assert!(st.push("stop_at_phase_c_burn", 1.0).unwrap());
        assert!(st.wants_burn_he_conv());
        let m = StateMeasure::accepted(
            &s,
            &sp,
            ReportControls::default(),
            (&vec![0.0; nz], &cats, 10.0),
            (Err(String::new()), Err(String::new())),
        )
        .with_burn_he_conv(Some(true));
        match st.check(&m, Phase::Accepted).unwrap() {
            Verdict::Stop(msg) => assert!(msg.contains("stop_at_phase_c_burn")),
            other => panic!("expected c_burn stop, got {other:?}"),
        }
        // On the first model of a run (`doing_first_model_of_run`),
        // `phase_of_evolution` is `phase_starting` and no phase stop fires.
        let m_first = m.with_first_model(true);
        assert_eq!(
            st.check(&m_first, Phase::Accepted).unwrap(),
            Verdict::Continue
        );
    }

    /// Every quantity NaN (holding no test), except those named.
    struct Fixed(Vec<(Quantity, Result<f64, Unmeasured>)>);

    impl Measure for Fixed {
        fn value(&self, q: Quantity) -> Result<f64, Unmeasured> {
            self.0
                .iter()
                .find(|(p, _)| *p == q)
                .map_or(Ok(f64::NAN), |(_, v)| v.clone())
        }
    }

    /// Only `q` at `v`, with the step's energy error measured and zero,
    /// so that `fe_core_infall_limit`'s gate passes.
    fn one(q: Quantity, v: f64) -> Fixed {
        Fixed(vec![(q, Ok(v)), (Quantity::RelStepEErr, Ok(0.0))])
    }

    fn stops_of(control: &str, limit: f64) -> Stops {
        let mut s = Stops::default();
        if control.starts_with("star_species_mass") {
            let min = control.contains("min");
            s.push_species_mass_named(min, "x", limit);
            s.resolve(|_| Some(0));
        } else {
            assert!(s.push(control, limit).expect("push"));
        }
        s
    }

    fn is_stop(v: &Verdict) -> bool {
        matches!(v, Verdict::Stop(_))
    }

    fn chain_and_energy() -> impl Iterator<Item = &'static Kind> {
        KINDS
            .iter()
            .filter(|r| matches!(r.group(), Group::Chain | Group::Energy))
    }

    /// At MESA's default tolerances, each condition stops on the side of
    /// its limit where its test holds and not on the other.
    #[test]
    fn each_condition_stops_on_its_side_of_the_limit_only() {
        for r in chain_and_energy() {
            let s = stops_of(r.control, 0.5);
            let q = r.quantity(0);
            let (inside, outside) = match r.test {
                AtLeast | Above => (0.75, 0.25),
                AtMost | AtMostNonNegative | Below => (0.25, 0.75),
            };
            let a = Phase::Accepted;
            let got = s.check(&one(q, inside), a).expect("inside");
            assert!(is_stop(&got), "{}: {got:?}", r.control);
            let got = s.check(&one(q, outside), a).expect("outside");
            assert_eq!(got, Verdict::Continue, "{}", r.control);
        }
    }

    #[test]
    fn at_the_limit_the_inclusive_tests_hold_and_the_strict_do_not() {
        for r in chain_and_energy() {
            let s = stops_of(r.control, 0.5);
            let got = s
                .check(&one(r.quantity(0), 0.5), Phase::Accepted)
                .expect("at");
            let inclusive =
                matches!(r.test, AtLeast | AtMost | AtMostNonNegative);
            assert_eq!(is_stop(&got), inclusive, "{}: {got:?}", r.control);
        }
    }

    #[test]
    fn central_limits_test_their_species_on_each_side() {
        let mut s = Stops::default();
        assert!(s.push_central(true, 1, "he4", Some(2), 1e-4));
        assert!(s.push_central(false, 1, "c12", Some(3), 0.05));
        let x = |he: f64, c: f64| {
            Fixed(vec![
                (Quantity::CenterAvgX(2), Ok(he)),
                (Quantity::CenterAvgX(3), Ok(c)),
            ])
        };
        let a = Phase::Accepted;
        assert_eq!(s.check(&x(2e-4, 0.01), a).unwrap(), Verdict::Continue);
        let got = s.check(&x(5e-5, 0.01), a).unwrap();
        assert!(matches!(&got, Verdict::Stop(w) if w.contains("he4")));
        let got = s.check(&x(2e-4, 0.06), a).unwrap();
        assert!(matches!(&got, Verdict::Stop(w) if w.contains("c12")));
        // At the limit: both tests are strict.
        assert_eq!(s.check(&x(1e-4, 0.05), a).unwrap(), Verdict::Continue);
    }

    #[test]
    fn limits_off_at_their_mesa_values_are_not_added() {
        let mut s = Stops::default();
        assert!(!s.push("max_age", 0.0).unwrap());
        assert!(!s.push("max_model_number", -1.0).unwrap());
        assert!(!s.push("star_mass_max_limit", 0.0).unwrap());
        assert!(!s.push("max_abs_rel_run_e_err", -1.0).unwrap());
        assert!(!s.push_central(true, 1, "he4", Some(2), 0.0));
        assert!(!s.push_central(false, 1, "c12", Some(3), 1.0));
        assert!(!s.push_central(true, 2, "fe56", None, 0.1));
        assert_eq!(s.conditions().len(), 0);
        assert!(s.push("max_model_number", 0.0).unwrap());
        assert!(s.push("max_model_number", 5.0).is_err());
        assert!(s.push("fe_core_mass_limit", 1.0).is_err());
        assert!(s.push("xa_central_lower_limit", 1.0).is_err());
    }

    #[test]
    fn the_chain_acts_on_its_first_condition_in_mesa_order() {
        // Pushed out of order and both hold; max_age comes first in MESA
        // and, far from its limit, asks for a redo though log L sits on
        // its own limit.
        let mut s = Stops::with_tolerances(0.0, 1e-3);
        s.push("log_l_upper_limit", 0.7).unwrap();
        s.push("max_age", 1e9).unwrap();
        let m = Fixed(vec![
            (Quantity::LogL, Ok(0.7)),
            (Quantity::StarAge, Ok(2e9)),
        ]);
        let got = s.check(&m, Phase::Accepted).unwrap();
        assert!(matches!(&got, Verdict::Redo(w) if w.starts_with("max_age")));
        // The chain comes before the central loops.
        let mut s = Stops::default();
        assert!(s.push_central(true, 1, "h1", Some(0), 0.5));
        s.push("log_l_upper_limit", 0.7).unwrap();
        let m = Fixed(vec![
            (Quantity::LogL, Ok(0.8)),
            (Quantity::CenterAvgX(0), Ok(0.1)),
        ]);
        let got = s.check(&m, Phase::Accepted).unwrap();
        assert!(matches!(&got, Verdict::Stop(w) if w.starts_with("log_l")));
    }

    #[test]
    fn compare_to_target_redoes_beyond_the_tolerances_and_stops_within() {
        // MESA's err = |v - t| / (atol + rtol max(|v|, |t|)).
        let mut s = Stops::with_tolerances(1e-3, 1e-3);
        s.push("log_center_density_upper_limit", 8.5).unwrap();
        let q = Quantity::LogCenterRho;
        // At v = 8.51 the tolerance is 9.51e-3 < 0.01: a redo.
        let got = s.check(&one(q, 8.51), Phase::Accepted).unwrap();
        assert!(matches!(got, Verdict::Redo(_)), "{got:?}");
        // At v = 8.509 it is 9.509e-3 > 9e-3: a stop.
        let got = s.check(&one(q, 8.509), Phase::Accepted).unwrap();
        assert!(is_stop(&got), "{got:?}");
        // At MESA's default tolerances, always a stop.
        let s = stops_of("log_center_density_upper_limit", 8.5);
        assert!(is_stop(&s.check(&one(q, 100.0), Phase::Accepted).unwrap()));
    }

    #[test]
    fn a_stop_condition_is_never_redone() {
        let mut s = Stops::with_tolerances(0.0, 1e-30);
        s.push("max_model_number", 10.0).unwrap();
        let m = one(Quantity::ModelNumber, 20.0);
        assert!(is_stop(&s.check(&m, Phase::Accepted).unwrap()));
    }

    #[test]
    fn on_a_try_quantities_not_of_the_state_leave_it_undecided() {
        let mut s = Stops::default();
        s.push("stop_near_zams", 0.9).unwrap();
        let m = Fixed(vec![(Quantity::LnucDivL, Err(Unmeasured::NotInPhase))]);
        assert_eq!(s.check(&m, Phase::Try).unwrap(), Verdict::Continue);
        assert!(s.check(&m, Phase::Accepted).is_err());
        let e = Err(Unmeasured::Failed("x".into()));
        let m = Fixed(vec![(Quantity::LnucDivL, e)]);
        assert!(s.check(&m, Phase::Try).is_err());
    }

    #[test]
    fn finite_tolerances_with_a_quantity_not_of_the_state_are_named() {
        let mut s = Stops::with_tolerances(1e-3, 1e-3);
        s.push("power_h_burn_upper_limit", 10.0).unwrap();
        s.push("stop_near_zams", 0.9).unwrap();
        s.push("log_center_temp_lower_limit", 6.0).unwrap();
        assert_eq!(s.redo_without_state(), vec!["power_h_burn_upper_limit"]);
        let mut s = Stops::default();
        s.push("power_h_burn_upper_limit", 10.0).unwrap();
        assert_eq!(s.redo_without_state().len(), 0);
    }

    #[test]
    fn the_energy_error_comes_before_the_chain_and_stops() {
        let mut s = Stops::with_tolerances(0.0, 1e-30);
        s.push("max_age", 1.0).unwrap();
        s.push("max_abs_rel_run_e_err", 1e-3).unwrap();
        let m = Fixed(vec![
            (Quantity::RelRunEErr, Ok(2e-3)),
            (Quantity::StarAge, Ok(100.0)),
        ]);
        let got = s.check(&m, Phase::Accepted).unwrap();
        assert!(matches!(&got, Verdict::Stop(w) if w.starts_with("max_abs")));
        // On a try it is not measured, and the chain decides its redo.
        let m = Fixed(vec![
            (Quantity::RelRunEErr, Err(Unmeasured::NotInPhase)),
            (Quantity::StarAge, Ok(100.0)),
        ]);
        let got = s.check(&m, Phase::Try).unwrap();
        assert!(matches!(&got, Verdict::Redo(w) if w.starts_with("max_age")));
    }

    #[test]
    fn named_central_limits_are_placed_by_the_network() {
        let mut s = Stops::default();
        s.push_central_named(true, 2, "he4", 1e-4);
        s.push_central_named(true, 1, "si28", 0.5);
        assert_eq!(s.conditions().len(), 0);
        let skipped = s.resolve(|n| (n == "he4").then_some(2));
        assert_eq!(skipped, vec!["si28".to_owned()]);
        assert_eq!(s.conditions().len(), 1);
        assert_eq!(s.conditions()[0].quantity, Quantity::CenterAvgX(2));
    }

    #[test]
    fn envelope_mass_limit_stops_below_target_as_mesa() {
        let mut s = Stops::default();
        assert!(s.push("envelope_mass_limit", 0.25).unwrap());
        let at = |m: f64, he: f64| {
            let meas = Fixed(vec![(Quantity::EnvelopeMass, Ok(m - he))]);
            s.check(&meas, Phase::Accepted).unwrap()
        };
        assert_eq!(at(1.0, 0.5), Verdict::Continue);
        assert_eq!(at(1.0, 0.75), Verdict::Continue);
        match at(1.0, 0.875) {
            Verdict::Stop(msg) => {
                assert!(msg.contains("envelope_mass_limit"), "{msg}");
                assert!(msg.contains("912"), "{msg}");
            }
            other => panic!("expected Stop, got {other:?}"),
        }
    }

    #[test]
    fn species_mass_limits_follow_the_star_mass_limits_and_test_as_mesa() {
        let mut s = Stops::default();
        assert!(s.push("star_species_mass_max_limit", 0.3).is_err());
        s.push_species_mass_named(false, "ne20", 0.3);
        s.push_species_mass_named(true, "he4", 1e-3);
        s.push("he_core_mass_limit", 1.0).unwrap();
        s.push("star_mass_max_limit", 9.0).unwrap();
        s.resolve(|n| match n {
            "he4" => Some(2),
            "ne20" => Some(6),
            _ => None,
        });
        let names: Vec<&str> =
            s.conditions().iter().map(|c| c.name.as_str()).collect();
        assert_eq!(
            names,
            [
                "star_mass_max_limit",
                "star_species_mass_min_limit he4",
                "star_species_mass_max_limit ne20",
                "he_core_mass_limit",
            ]
        );
        let at = |he: f64, ne: f64| {
            let m = Fixed(vec![
                (Quantity::StarMass, Ok(1.2)),
                (Quantity::SpeciesMass(Some(2)), Ok(he)),
                (Quantity::SpeciesMass(Some(6)), Ok(ne)),
                (Quantity::HeCoreMass, Ok(0.5)),
            ]);
            s.check(&m, Phase::Accepted).unwrap()
        };
        assert_eq!(at(0.1, 0.1), Verdict::Continue);
        let stop = |v: Verdict, w: &str| {
            assert!(
                matches!(&v, Verdict::Stop(x) if x.starts_with(w)),
                "{v:?}"
            );
        };
        stop(at(1e-3, 0.1), "star_species_mass_min_limit he4");
        stop(at(0.1, 0.3), "star_species_mass_max_limit ne20");
        // The minimum first, as MESA's `else if` chain.
        stop(at(0.0, 0.5), "star_species_mass_min_limit he4");
        // A species outside the network has mass -1: the minimum never
        // holds, the maximum holds only at a limit of -1 or less.
        let mut s = Stops::default();
        s.push_species_mass_named(true, "o20", 1e-3);
        s.push_species_mass_named(false, "o20", -1.0);
        s.resolve(|_| None);
        let m = Fixed(vec![(Quantity::SpeciesMass(None), Ok(-1.0))]);
        let v = s.check(&m, Phase::Accepted).unwrap();
        assert!(
            matches!(&v, Verdict::Stop(x) if x.starts_with("star_species_mass_max")),
            "{v:?}"
        );
    }

    #[test]
    fn an_age_limit_clips_the_step_that_would_pass_it() {
        let mut s = Stops::default();
        assert_eq!(s.age_cap(0.0, 1e20), None);
        s.push("max_age_in_seconds", 100.0).unwrap();
        s.push("max_age", 1.0).unwrap();
        // max_age (1 yr) comes first, though the seconds limit is nearer.
        assert_eq!(s.age_cap(10.0, YEAR), Some(YEAR - 10.0));
        // A step that ends at or before every limit is not clipped.
        assert_eq!(s.age_cap(10.0, 90.0), None);
        // Only the seconds limit is passed: it clips.
        assert_eq!(s.age_cap(10.0, 100.0), Some(90.0));
        // Past the age: zero, MESA stops.
        assert_eq!(s.age_cap(2.0 * YEAR, 1.0), Some(0.0));
    }

    #[test]
    fn the_table_is_in_mesa_order() {
        for w in KINDS.windows(2) {
            assert!(w[0].line < w[1].line, "{:?}", w[1]);
        }
    }

    /// `fe_core_infall_limit` stops only when the step's energy error is
    /// below the hard limit (`do_one_utils.f90:1101-1109`); otherwise it
    /// ends the chain without stopping (`:1110-1113`), and the central
    /// loops still act (`:1267`).
    #[test]
    fn the_infall_stop_needs_the_energy_gate_and_otherwise_ends_the_chain() {
        let mut s = Stops::default();
        assert!(s.push("fe_core_infall_limit", 1e7).unwrap());
        assert!(s.push("stop_near_zams", 0.9).unwrap());
        s.push_central(true, 1, "si28", Some(4), 0.5);
        s.hard_limit_rel_e_err = 1e-2;
        let q = |infall, e, lnuc_l, xc| {
            Fixed(vec![
                (Quantity::FeCoreInfall, Ok(infall)),
                (Quantity::RelStepEErr, e),
                (Quantity::LnucDivL, Ok(lnuc_l)),
                (Quantity::CenterAvgX(4), Ok(xc)),
            ])
        };
        let acc = Phase::Accepted;
        // Below the limit: nothing.
        let v = s.check(&q(9.9e6, Ok(1e-3), 0.0, 0.9), acc).unwrap();
        assert_eq!(v, Verdict::Continue);
        // Above, gate passed: stop.
        let v = s.check(&q(1.1e7, Ok(1e-3), 0.0, 0.9), acc).unwrap();
        assert!(is_stop(&v), "{v:?}");
        assert!(format!("{v:?}").contains("do_one_utils.f90:1101"));
        // Above, gate failed: the later chain condition is skipped ...
        let v = s.check(&q(1.1e7, Ok(2e-2), 1.0, 0.9), acc).unwrap();
        assert_eq!(v, Verdict::Continue);
        // ... and without the infall it acts.
        let v = s.check(&q(0.0, Ok(2e-2), 1.0, 0.9), acc).unwrap();
        assert!(is_stop(&v), "{v:?}");
        // The central loop still acts after a failed gate.
        let v = s.check(&q(1.1e7, Ok(2e-2), 1.0, 0.1), acc).unwrap();
        assert!(is_stop(&v), "{v:?}");
        assert!(format!("{v:?}").contains("xa_central_lower_limit"));
        // On a try the gate is not measured: undecided.
        let v = s
            .check(&q(1.1e7, Err(Unmeasured::NotInPhase), 0.0, 0.9), Phase::Try)
            .unwrap();
        assert_eq!(v, Verdict::Continue);
        // On the accepted state it must be measured.
        assert!(s
            .check(&q(1.1e7, Err(Unmeasured::NotInPhase), 0.0, 0.9), acc)
            .is_err());
    }

    #[test]
    fn hb_limit_and_he_layer_mass_lower_limit_honor_mesa_guards() {
        use spyres_next_engine::state::SpeciesMajor;

        let sp = Species::new(
            vec![
                "h1".to_owned(),
                "he4".to_owned(),
                "c12".to_owned(),
                "o16".to_owned(),
            ],
            vec![1.0, 4.0, 12.0, 16.0],
            vec![1.0, 2.0, 6.0, 8.0],
        )
        .expect("species");
        let make_state = |xc_h1: f64, xc_he4: f64, co_frac: f64| {
            let nz = 10;
            let mut x = SpeciesMajor::zeros(4, nz);
            for k in 0..nz {
                // Surface first: inner cells set core composition.
                let q_center = (nz - 1 - k) as f64 / (nz as f64);
                let (h, he, c) = if q_center < co_frac {
                    (0.0, 0.0, 1.0)
                } else if q_center < 0.7 {
                    (0.0, xc_he4, 1.0 - xc_he4)
                } else {
                    (xc_h1, 1.0 - xc_h1, 0.0)
                };
                x.set(0, k, h);
                x.set(1, k, he);
                x.set(2, k, c);
            }
            State {
                ln_rho: vec![1.0; nz],
                ln_t: vec![15.0; nz],
                ln_r: vec![20.0; nz],
                lum: vec![1e33; nz],
                dm: vec![0.1 * M_SUN; nz],
                x,
                ..State::default()
            }
        };

        // hb_limit = 0 is off; > 0 fires iff center_h1 < 1e-4 && center_he4 < limit.
        let mut s_hb = Stops::default();
        assert!(!s_hb.push("hb_limit", 0.0).expect("off"));
        assert!(s_hb.push("hb_limit", 0.98).expect("on"));
        let st_h_rich = {
            let mut st = make_state(0.5, 0.5, 0.0);
            st.x.set(0, 9, 0.5);
            st.x.set(1, 9, 0.5);
            st
        };
        let m_h_rich =
            StateMeasure::of_try(&st_h_rich, &sp, ReportControls::default());
        assert_eq!(
            s_hb.check(&m_h_rich, Phase::Accepted).unwrap(),
            Verdict::Continue
        );
        let st_hb = make_state(0.0, 0.95, 0.0);
        let m_hb = StateMeasure::of_try(&st_hb, &sp, ReportControls::default());
        let v_hb = s_hb.check(&m_hb, Phase::Accepted).unwrap();
        assert!(
            matches!(&v_hb, Verdict::Stop(x) if x.starts_with("hb_limit:") && x.contains("do_one_utils.f90:874")),
            "{v_hb:?}"
        );

        // he_layer_mass_lower_limit = 0 is off; > 0 needs co_core > 0 and center_he4 < 1e-4.
        let mut s_he = Stops::default();
        assert!(!s_he.push("he_layer_mass_lower_limit", 0.0).expect("off"));
        assert!(s_he.push("he_layer_mass_lower_limit", 0.45).expect("on"));
        // co_core == 0 -> must continue.
        let st_no_co = make_state(0.7, 0.9, 0.0);
        let m_no_co =
            StateMeasure::of_try(&st_no_co, &sp, ReportControls::default());
        assert_eq!(
            s_he.check(&m_no_co, Phase::Accepted).unwrap(),
            Verdict::Continue
        );
        // co_core = 0.5, he_core = 0.7 -> layer = 0.2 < 0.45, center_he4 = 0 < 1e-4 -> Stop.
        let st_thin_he = make_state(0.7, 0.9, 0.5);
        let mut st_thin_he_c = st_thin_he;
        // Center cell has pure C12 (center_he4 = 0) and he_core = 0.7, co_core = 0.5.
        st_thin_he_c.x.set(1, 9, 0.0);
        st_thin_he_c.x.set(2, 9, 1.0);
        let m_thin =
            StateMeasure::of_try(&st_thin_he_c, &sp, ReportControls::default());
        let v_he = s_he.check(&m_thin, Phase::Accepted).unwrap();
        assert!(
            matches!(&v_he, Verdict::Stop(x) if x.starts_with("he_layer_mass_lower_limit:") && x.contains("do_one_utils.f90:946")),
            "{v_he:?}"
        );
    }

    #[test]
    fn every_stop_kind_maps_to_exact_mesa_termination_code_str() {
        let expected = [
            ("max_abs_rel_run_e_err", "exceeded max abs rel_run_E_err"),
            ("max_age", "max_age"),
            ("max_age_in_days", "max_age"),
            ("max_age_in_seconds", "max_age"),
            ("max_model_number", "max_model_number"),
            ("log_center_temp_upper_limit", "log_center_temp_upper_limit"),
            ("log_center_temp_lower_limit", "log_center_temp_lower_limit"),
            (
                "log_center_density_lower_limit",
                "log_center_density_lower_limit",
            ),
            (
                "log_center_density_upper_limit",
                "log_center_density_upper_limit",
            ),
            ("gamma_center_limit", "gamma_center_limit"),
            ("log_max_temp_upper_limit", "log_max_temp_upper_limit"),
            ("log_max_temp_lower_limit", "log_max_temp_lower_limit"),
            ("hb_limit", "HB_limit"),
            ("star_mass_min_limit", "star_mass_min_limit"),
            ("star_mass_max_limit", "star_mass_max_limit"),
            ("remnant_mass_min_limit", "remnant_mass_min_limit"),
            ("star_species_mass_min_limit", "star_species_mass_min_limit"),
            ("star_species_mass_max_limit", "star_species_mass_max_limit"),
            ("envelope_mass_limit", "envelope_mass_limit"),
            ("he_core_mass_limit", "he_core_mass_limit"),
            ("co_core_mass_limit", "co_core_mass_limit"),
            ("he_layer_mass_lower_limit", "he_layer_mass_lower_limit"),
            ("teff_lower_limit", "Teff_lower_limit"),
            ("teff_upper_limit", "Teff_upper_limit"),
            ("log_teff_lower_limit", "log_Teff_lower_limit"),
            ("log_teff_upper_limit", "log_Teff_upper_limit"),
            ("log_rsurf_upper_limit", "log_Rsurf_upper_limit"),
            ("log_psurf_lower_limit", "log_Psurf_lower_limit"),
            ("log_psurf_upper_limit", "log_Psurf_upper_limit"),
            ("log_l_lower_limit", "log_L_lower_limit"),
            ("log_l_upper_limit", "log_L_upper_limit"),
            ("power_nuc_burn_upper_limit", "power_nuc_burn_upper_limit"),
            ("power_h_burn_upper_limit", "power_h_burn_upper_limit"),
            ("power_he_burn_upper_limit", "power_he_burn_upper_limit"),
            ("power_nuc_burn_lower_limit", "power_nuc_burn_lower_limit"),
            ("power_h_burn_lower_limit", "power_h_burn_lower_limit"),
            ("power_he_burn_lower_limit", "power_he_burn_lower_limit"),
            ("center_r_lower_limit", "center_R_lower_limit"),
            ("fe_core_infall_limit", "fe_core_infall_limit"),
            ("v_surf_div_v_esc_limit", "v_surf_div_v_esc_limit"),
            ("stop_near_zams", "Lnuc_div_L_zams_limit"),
            ("stop_at_phase_tp_agb", "phase_TP_AGB"),
            ("stop_at_phase_c_burn", "phase_C_Burn"),
            ("stop_at_phase_ne_burn", "phase_Ne_Burn"),
            ("stop_at_phase_o_burn", "phase_O_Burn"),
            ("xa_central_lower_limit", "xa_central_lower_limit"),
            ("xa_central_upper_limit", "xa_central_upper_limit"),
        ];
        assert_eq!(expected.len(), KINDS.len());
        for (kind, &(control, want)) in KINDS.iter().zip(&expected) {
            assert_eq!(kind.control, control);
            assert_eq!(
                super::mesa_termination_code(kind.control),
                Some(want),
                "wrong MESA code for {}",
                kind.control
            );
        }
        assert_eq!(
            super::mesa_termination_code("max_number_retries"),
            Some("max_number_retries")
        );
        assert_eq!(super::mesa_termination_code("unknown_control"), None);
    }

    #[test]
    fn v_surf_div_v_esc_limit_uses_cgrav_and_surface_velocity() {
        let sp = Species::new(
            vec!["h1".to_owned(), "he4".to_owned()],
            vec![1.0, 4.0],
            vec![1.0, 2.0],
        )
        .unwrap();
        let r = 1.0e11_f64;
        let m = 2.0_f64 * M_SUN;
        let cgrav = 2.0 * crate::consts::G;
        let v_esc = (2.0 * cgrav * m / r).sqrt();
        let st = State {
            ln_r: vec![r.ln()],
            dm: vec![m],
            vel: Some(vec![0.15 * v_esc]),
            ..State::default()
        };
        let mut stops = Stops::default();
        assert!(stops.push("v_surf_div_v_esc_limit", 0.1).unwrap());
        let m_low_g = StateMeasure::of_try(&st, &sp, ReportControls::default())
            .with_cgrav_surf(cgrav);
        let v = stops.check(&m_low_g, Phase::Accepted).unwrap();
        assert!(
            matches!(&v, Verdict::Stop(s) if s.starts_with("v_surf_div_v_esc_limit:") && s.contains("do_one_utils.f90:1155")),
            "{v:?}"
        );
        // Without velocity, v_surf_div_v_esc is 0 (do_one_utils.f90:614).
        let st_no_v = State {
            ln_r: vec![r.ln()],
            dm: vec![m],
            vel: None,
            ..State::default()
        };
        let m_no_v =
            StateMeasure::of_try(&st_no_v, &sp, ReportControls::default())
                .with_cgrav_surf(cgrav);
        assert_eq!(
            stops.check(&m_no_v, Phase::Accepted).unwrap(),
            Verdict::Continue
        );
    }
}
