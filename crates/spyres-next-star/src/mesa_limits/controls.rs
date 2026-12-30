// SPDX-License-Identifier: GPL-3.0-or-later
//! The `&controls` entries MESA `26.4.1`'s timestep limits read, with
//! their defaults (`star/defaults/controls.defaults`), and the reader that
//! takes them from a case's inlists (lab, `#2226`).
//!
//! Every control is a field named as in MESA, lower case. A control is
//! *honoured* when [`super::MesaLimits`] evaluates it exactly as
//! `timestep.f90` does, *off* when the rule does not evaluate it but its
//! value (or a gate it depends on) switches it off, and *not applied* when
//! the rule leaves it out by decision, with the reason recorded. Anything
//! else is refused by [`MesaLimitControls::finish`], naming the control and
//! the quantity the engine does not have. Names this module does not know
//! are returned as [`LimitClaim::NotMine`], for the case intake to class.

use spyres_next_engine::error::ConfigError;

/// A typed namelist value as a case's reader gives it: the Fortran kinds
/// of a `&controls` member (`#2225`).
#[derive(Debug, Clone, PartialEq)]
pub enum MesaValue {
    /// `logical`.
    Logical(bool),
    /// `integer`.
    Integer(i64),
    /// `real(dp)`.
    Real(f64),
    /// `character`.
    Text(String),
}

/// `max_dX_limit_ctrls` (`star_data/public/star_data_def.inc:388`).
pub const MAX_DX: usize = 100;

/// How [`MesaLimitControls::set`] took one `&controls` entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LimitClaim {
    /// A timestep control: stored. Its class is in
    /// [`MesaLimitControls::entries`]; combinations are checked by
    /// [`MesaLimitControls::finish`].
    Taken,
    /// Not a timestep control.
    NotMine,
}

/// The class of one control in the run record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LimitClass {
    /// Evaluated as `timestep.f90` does.
    Honoured,
    /// Not evaluated; the value, or a gate it depends on, switches it off.
    Off,
    /// Not evaluated by decision; the reason is given.
    NotApplied(&'static str),
    /// Not evaluated, and on: [`MesaLimitControls::finish`] refuses it.
    Refused(&'static str),
}

/// One control for the run record.
#[derive(Debug, Clone, PartialEq)]
pub struct LimitEntry {
    /// MESA's name, lower case (array entries as `name(i)`).
    pub name: String,
    /// The value, as text.
    pub value: String,
    /// How the rule treats it.
    pub class: LimitClass,
}

/// Which elements of an array control an inlist entry sets (1-based, as
/// in Fortran).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Index {
    Scalar,
    Range(usize, usize),
}

trait Control {
    fn assign(&mut self, index: Index, value: &MesaValue)
        -> Result<(), String>;
    fn show(&self, name: &'static str, out: &mut Vec<(String, String)>);
}

/// MESA's integer timestep controls, held here as `f64`
/// (`star_data/private/star_controls.inc` at tag 26.4.1): a real value
/// for one of them is refused, as Fortran's namelist read refuses it.
const INTEGER_CONTROLS: &[&str] = &[
    "retry_hold",
    "neg_mass_fraction_hold",
    "solver_iters_timestep_limit",
    "gold_solver_iters_timestep_limit",
    "burn_steps_limit",
    "burn_steps_hard_limit",
    "diffusion_steps_limit",
    "diffusion_steps_hard_limit",
    "diffusion_iters_limit",
    "diffusion_iters_hard_limit",
    "min_k_for_dt_div_min_dr_div_cs_limit",
];

/// A real control's value: a real, or an integer as Fortran accepts it.
#[allow(clippy::cast_precision_loss)]
fn parse_real(v: &MesaValue) -> Result<f64, String> {
    match v {
        MesaValue::Real(x) => Ok(*x),
        MesaValue::Integer(i) => Ok(*i as f64),
        other => Err(format!("not a real: {other:?}")),
    }
}

fn parse_flag(v: &MesaValue) -> Result<bool, String> {
    match v {
        MesaValue::Logical(b) => Ok(*b),
        other => Err(format!("not a logical: {other:?}")),
    }
}

fn parse_string(v: &MesaValue) -> Result<String, String> {
    match v {
        MesaValue::Text(s) => Ok(s.trim().to_string()),
        other => Err(format!("not a string: {other:?}")),
    }
}

impl Control for f64 {
    fn assign(
        &mut self,
        index: Index,
        value: &MesaValue,
    ) -> Result<(), String> {
        if index != Index::Scalar {
            return Err("not an array".to_string());
        }
        *self = parse_real(value)?;
        Ok(())
    }
    fn show(&self, name: &'static str, out: &mut Vec<(String, String)>) {
        out.push((name.to_string(), format!("{self:e}")));
    }
}

impl Control for bool {
    fn assign(
        &mut self,
        index: Index,
        value: &MesaValue,
    ) -> Result<(), String> {
        if index != Index::Scalar {
            return Err("not an array".to_string());
        }
        *self = parse_flag(value)?;
        Ok(())
    }
    fn show(&self, name: &'static str, out: &mut Vec<(String, String)>) {
        out.push((name.to_string(), self.to_string()));
    }
}

/// Sets elements `lo..=hi` (1-based) of an array control. An
/// unsubscripted assignment sets element 1, as gfortran's namelist read
/// does for a single value.
fn assign_range<T>(
    a: &mut [T],
    index: Index,
    value: &MesaValue,
    parse: impl Fn(&MesaValue) -> Result<T, String>,
) -> Result<(), String>
where
    T: Clone,
{
    let (lo, hi) = match index {
        Index::Scalar => (1, 1),
        Index::Range(lo, hi) => (lo, hi),
    };
    if lo == 0 || hi > a.len() || lo > hi {
        return Err(format!("index outside 1..{}", a.len()));
    }
    let v = parse(value)?;
    for x in &mut a[lo - 1..hi] {
        *x = v.clone();
    }
    Ok(())
}

/// Shows only the elements of an array that differ from its first
/// default-like run, keeping the record short: element 1 always, then any
/// element unlike its predecessor.
fn show_array<T: PartialEq>(
    a: &[T],
    name: &'static str,
    fmt: impl Fn(&T) -> String,
    out: &mut Vec<(String, String)>,
) {
    for (i, x) in a.iter().enumerate() {
        if i == 0 || a[i - 1] != *x {
            out.push((format!("{name}({})", i + 1), fmt(x)));
        }
    }
}

impl Control for [f64; MAX_DX] {
    fn assign(
        &mut self,
        index: Index,
        value: &MesaValue,
    ) -> Result<(), String> {
        assign_range(self, index, value, parse_real)
    }
    fn show(&self, name: &'static str, out: &mut Vec<(String, String)>) {
        show_array(self, name, |x| format!("{x:e}"), out);
    }
}

impl Control for [bool; MAX_DX] {
    fn assign(
        &mut self,
        index: Index,
        value: &MesaValue,
    ) -> Result<(), String> {
        assign_range(self, index, value, parse_flag)
    }
    fn show(&self, name: &'static str, out: &mut Vec<(String, String)>) {
        show_array(self, name, ToString::to_string, out);
    }
}

impl Control for Vec<String> {
    fn assign(
        &mut self,
        index: Index,
        value: &MesaValue,
    ) -> Result<(), String> {
        assign_range(self, index, value, parse_string)
    }
    fn show(&self, name: &'static str, out: &mut Vec<(String, String)>) {
        show_array(self, name, |s| format!("'{s}'"), out);
    }
}

macro_rules! controls {
    ($( $(#[$doc:meta])* $field:ident : $ty:ty = $default:expr ; )*) => {
        /// The timestep controls, with MESA `26.4.1`'s defaults
        /// (`star/defaults/controls.defaults`). Field names are MESA's,
        /// lower case; integer controls are held as `f64`. Each field is
        /// documented under its MESA name in `controls.defaults`.
        #[allow(clippy::struct_excessive_bools, missing_docs)]
        #[derive(Debug, Clone, PartialEq)]
        pub struct MesaLimitControls {
            $( $(#[$doc])* pub $field: $ty, )*
        }

        impl Default for MesaLimitControls {
            fn default() -> Self {
                Self { $( $field: $default, )* }
            }
        }

        impl MesaLimitControls {
            fn assign(
                &mut self,
                name: &str,
                index: Index,
                value: &MesaValue,
            ) -> Option<Result<(), String>> {
                match name {
                    $( stringify!($field) => {
                        Some(Control::assign(&mut self.$field, index, value))
                    } )*
                    _ => None,
                }
            }

            fn values(&self) -> Vec<(String, String)> {
                let mut out = Vec::new();
                $( Control::show(&self.$field, stringify!($field), &mut out); )*
                out
            }
        }
    };
}

fn dx_species() -> Vec<String> {
    let mut v = vec![String::new(); MAX_DX];
    v[0] = "h1".to_string();
    v[1] = "he4".to_string();
    v
}

fn first_two(a: f64, rest: f64) -> [f64; MAX_DX] {
    let mut v = [rest; MAX_DX];
    v[0] = a;
    v[1] = a;
    v
}

controls! {
    // Controller (`timestep.f90:93-381`, `evolve.f90:2051-2075, 2222`).
    varcontrol_target: f64 = 1e-3;
    min_allowed_varcontrol_target: f64 = 1e-4;
    varcontrol_dt_limit_ratio_hard_max: f64 = 1e99;
    time_delta_coeff: f64 = 1.0;
    max_timestep_factor: f64 = 1.2;
    max_timestep_factor_at_high_t: f64 = 1.1;
    min_logt_for_max_timestep_factor_at_high_t: f64 = 1e99;
    min_timestep_factor: f64 = ENGINE_MIN_TIMESTEP_FACTOR; // MESA: 0.8 (#2236)
    use_dt_low_pass_controller: bool = true;
    max_years_for_timestep: f64 = 0.0;
    max_timestep: f64 = 0.0;
    force_timestep: f64 = 0.0;
    timestep_factor_for_retries: f64 = 0.5;
    retry_hold: f64 = 1.0;
    neg_mass_fraction_hold: f64 = 2.0;
    never_skip_hard_limits: bool = true;
    relax_hard_limits_after_retry: bool = false;
    timestep_dt_factor: f64 = 0.9;
    mix_factor: f64 = 1.0;
    dxdt_nuc_factor: f64 = 1.0;
    use_other_timestep_limit: bool = false;
    // Step counts.
    solver_iters_timestep_limit: f64 = 7.0;
    gold_solver_iters_timestep_limit: f64 = 14.0;
    burn_steps_limit: f64 = 10000.0;
    burn_steps_hard_limit: f64 = 20000.0;
    diffusion_steps_limit: f64 = 500.0;
    diffusion_steps_hard_limit: f64 = 700.0;
    diffusion_iters_limit: f64 = 600.0;
    diffusion_iters_hard_limit: f64 = 800.0;
    // check_dX.
    dx_limit_species: Vec<String> = dx_species();
    dx_limit_min_x: [f64; MAX_DX] = [1e99; MAX_DX];
    dx_limit: [f64; MAX_DX] = [1e99; MAX_DX];
    dx_hard_limit: [f64; MAX_DX] = [1e99; MAX_DX];
    dx_decreases_only: [bool; MAX_DX] = [true; MAX_DX];
    dx_div_x_limit_min_x: [f64; MAX_DX] = dx_min_x(); // (1) MESA: 1e-3 (#2236)
    dx_div_x_limit: [f64; MAX_DX] = first_two(0.9, 1e99);
    dx_div_x_hard_limit: [f64; MAX_DX] = [1e99; MAX_DX];
    dx_div_x_at_high_t_limit: [f64; MAX_DX] = [1e99; MAX_DX];
    dx_div_x_at_high_t_hard_limit: [f64; MAX_DX] = [1e99; MAX_DX];
    dx_div_x_at_high_t_limit_lgt_min: [f64; MAX_DX] = [1e99; MAX_DX];
    dx_mix_dist_limit: f64 = 1e-4;
    set_min_d_mix: bool = false;
    // check_dL_div_L.
    dl_div_l_limit: f64 = -1.0;
    dl_div_l_hard_limit: f64 = -1.0;
    dl_div_l_limit_min_l: f64 = 1e99;
    // Whole-star changes.
    delta_lgp_limit: f64 = 1.0;
    delta_lgp_hard_limit: f64 = -1.0;
    delta_lgp_limit_min_lgp: f64 = 1e99;
    delta_lgrho_limit: f64 = 1.0;
    delta_lgrho_hard_limit: f64 = -1.0;
    delta_lgrho_limit_min_lgrho: f64 = 1e99;
    delta_lgt_limit: f64 = 0.5;
    delta_lgt_hard_limit: f64 = -1.0;
    delta_lgt_limit_min_lgt: f64 = 1e99;
    delta_lge_limit: f64 = 0.1;
    delta_lge_hard_limit: f64 = -1.0;
    delta_lge_limit_min_lge: f64 = 1e99;
    delta_lgr_limit: f64 = 0.5;
    delta_lgr_hard_limit: f64 = -1.0;
    delta_lgr_limit_min_lgr: f64 = 1e99;
    // Burning luminosities (check_lgL, check_lgL_nuc_cat_change).
    delta_lgl_nuc_cat_limit: f64 = -1.0;
    delta_lgl_nuc_cat_hard_limit: f64 = -1.0;
    lgl_nuc_cat_burn_min: f64 = -1.0;
    lgl_nuc_mix_dist_limit: f64 = 1e-6;
    delta_lgl_h_limit: f64 = -1.0;
    delta_lgl_h_hard_limit: f64 = -1.0;
    lgl_h_burn_min: f64 = 1.5;
    lgl_h_drop_factor: f64 = 1.0;
    lgl_h_burn_relative_limit: f64 = 3.0;
    delta_lgl_he_limit: f64 = 0.025;
    delta_lgl_he_hard_limit: f64 = -1.0;
    lgl_he_burn_min: f64 = 2.5;
    lgl_he_drop_factor: f64 = 1.0;
    lgl_he_burn_relative_limit: f64 = 3.0;
    delta_lgl_z_limit: f64 = -1.0;
    delta_lgl_z_hard_limit: f64 = -1.0;
    lgl_z_burn_min: f64 = 2.5;
    lgl_z_drop_factor: f64 = 1.0;
    lgl_z_burn_relative_limit: f64 = 3.0;
    delta_lgl_power_photo_limit: f64 = -1.0;
    delta_lgl_power_photo_hard_limit: f64 = -1.0;
    lgl_power_photo_burn_min: f64 = 10.0;
    lgl_power_photo_drop_factor: f64 = 10.0;
    min_lgt_for_lgl_power_photo_limit: f64 = 9.0;
    delta_lgl_nuc_limit: f64 = -1.0;
    delta_lgl_nuc_hard_limit: f64 = -1.0;
    delta_lgl_nuc_at_high_t_limit: f64 = -1.0;
    delta_lgl_nuc_at_high_t_hard_limit: f64 = -1.0;
    delta_lgl_nuc_at_high_t_limit_lgt_min: f64 = 1e99;
    lgl_nuc_burn_min: f64 = 0.5;
    lgl_nuc_drop_factor: f64 = 10.0;
    max_lgt_for_lgl_nuc_limit: f64 = 1e99;
    // Surface and centre.
    delta_lgteff_limit: f64 = 0.01;
    delta_lgteff_hard_limit: f64 = -1.0;
    delta_lgrho_cntr_limit: f64 = 0.05;
    delta_lgrho_cntr_hard_limit: f64 = -1.0;
    delta_lgp_cntr_limit: f64 = -1.0;
    delta_lgp_cntr_hard_limit: f64 = -1.0;
    delta_lgt_cntr_limit: f64 = 0.01;
    delta_lgt_cntr_hard_limit: f64 = -1.0;
    delta_lgt_cntr_limit_only_after_near_zams: bool = true;
    lnuc_div_l_zams_limit: f64 = 0.9;
    delta_lgt_max_limit: f64 = -1.0;
    delta_lgt_max_hard_limit: f64 = -1.0;
    delta_lgt_max_limit_lgt_min: f64 = 9.0;
    delta_lgt_max_limit_only_after_near_zams: bool = false;
    delta_lgt_max_at_high_t_limit: f64 = -1.0;
    delta_lgt_max_at_high_t_hard_limit: f64 = -1.0;
    delta_lgt_max_at_high_t_limit_lgt_min: f64 = -1.0;
    delta_ye_hight_limit: f64 = 99.0;
    delta_ye_hight_hard_limit: f64 = -1.0;
    mint_for_hight_ye_limit: f64 = 7e9;
    delta_log_eps_nuc_limit: f64 = -1.0;
    delta_log_eps_nuc_hard_limit: f64 = -1.0;
    // Centre abundances.
    delta_dx_div_x_cntr_limit: f64 = 0.1;
    delta_dx_div_x_cntr_hard_limit: f64 = -1.0;
    delta_dx_div_x_cntr_min: f64 = -5.0;
    delta_dx_div_x_cntr_max: f64 = 0.0;
    delta_dx_div_x_drop_only: bool = false;
    delta_lg_xh_cntr_limit: f64 = 0.05;
    delta_lg_xh_cntr_hard_limit: f64 = -1.0;
    delta_lg_xh_cntr_min: f64 = -6.0;
    delta_lg_xh_cntr_max: f64 = 0.0;
    delta_lg_xh_drop_only: bool = false;
    delta_lg_xhe_cntr_limit: f64 = 0.1;
    delta_lg_xhe_cntr_hard_limit: f64 = -1.0;
    delta_lg_xhe_cntr_min: f64 = -6.0;
    delta_lg_xhe_cntr_max: f64 = 0.0;
    delta_lg_xhe_drop_only: bool = false;
    delta_lg_xc_cntr_limit: f64 = 0.1;
    delta_lg_xc_cntr_hard_limit: f64 = -1.0;
    delta_lg_xc_cntr_min: f64 = -5.0;
    delta_lg_xc_cntr_max: f64 = 0.0;
    delta_lg_xc_drop_only: bool = false;
    delta_lg_xne_cntr_limit: f64 = 1e99;
    delta_lg_xne_cntr_hard_limit: f64 = -1.0;
    delta_lg_xne_cntr_min: f64 = -5.0;
    delta_lg_xne_cntr_max: f64 = 0.0;
    delta_lg_xne_drop_only: bool = false;
    delta_lg_xo_cntr_limit: f64 = 1e99;
    delta_lg_xo_cntr_hard_limit: f64 = -1.0;
    delta_lg_xo_cntr_min: f64 = -5.0;
    delta_lg_xo_cntr_max: f64 = 0.0;
    delta_lg_xo_drop_only: bool = false;
    delta_lg_xsi_cntr_limit: f64 = 1e99;
    delta_lg_xsi_cntr_hard_limit: f64 = -1.0;
    delta_lg_xsi_cntr_min: f64 = -5.0;
    delta_lg_xsi_cntr_max: f64 = 0.0;
    delta_lg_xsi_drop_only: bool = false;
    delta_xh_cntr_limit: f64 = 0.01;
    delta_xh_cntr_hard_limit: f64 = -1.0;
    delta_xh_drop_only: bool = false;
    delta_xhe_cntr_limit: f64 = 0.01;
    delta_xhe_cntr_hard_limit: f64 = -1.0;
    delta_xhe_drop_only: bool = false;
    delta_xc_cntr_limit: f64 = 0.01;
    delta_xc_cntr_hard_limit: f64 = -1.0;
    delta_xc_drop_only: bool = false;
    delta_xne_cntr_limit: f64 = 0.01;
    delta_xne_cntr_hard_limit: f64 = -1.0;
    delta_xne_drop_only: bool = false;
    delta_xo_cntr_limit: f64 = 0.01;
    delta_xo_cntr_hard_limit: f64 = -1.0;
    delta_xo_drop_only: bool = false;
    delta_xsi_cntr_limit: f64 = 0.01;
    delta_xsi_cntr_hard_limit: f64 = -1.0;
    delta_xsi_drop_only: bool = false;
    // Mass, rotation, luminosity, HR, energy, burning drops.
    delta_lg_star_mass_limit: f64 = 5e-3;
    delta_lg_star_mass_hard_limit: f64 = -1.0;
    delta_mdot_limit: f64 = -1.0;
    delta_mdot_hard_limit: f64 = -1.0;
    delta_mdot_atol: f64 = 1e-3;
    delta_mdot_rtol: f64 = 0.5;
    adjust_j_q_limit: f64 = 0.99;
    adjust_j_q_hard_limit: f64 = 0.98;
    delta_lgl_limit: f64 = 0.1;
    delta_lgl_hard_limit: f64 = -1.0;
    delta_lgl_limit_l_min: f64 = -100.0;
    dt_div_dt_cell_collapse_limit: f64 = -1.0;
    dt_div_dt_cell_collapse_hard_limit: f64 = -1.0;
    dt_div_min_dr_div_cs_limit: f64 = -1.0;
    dt_div_min_dr_div_cs_hard_limit: f64 = -1.0;
    min_k_for_dt_div_min_dr_div_cs_limit: f64 = 20.0;
    min_q_for_dt_div_min_dr_div_cs_limit: f64 = 0.005;
    max_q_for_dt_div_min_dr_div_cs_limit: f64 = 0.995;
    check_remnant_only_for_dt_div_min_dr_div_cs_limit: bool = false;
    min_abs_u_div_cs_for_dt_div_min_dr_div_cs_limit: f64 = 0.8;
    min_abs_du_div_cs_for_dt_div_min_dr_div_cs_limit: f64 = 0.01;
    delta_hr_limit: f64 = -1.0;
    delta_hr_hard_limit: f64 = -1.0;
    delta_hr_ds_l: f64 = 1.0;
    delta_hr_ds_teff: f64 = 1.0;
    limit_for_rel_error_in_energy_conservation: f64 = 1e-4;
    hard_limit_for_rel_error_in_energy_conservation: f64 = 1e-3;
    dx_nuc_drop_limit: f64 = 5e-2;
    dx_nuc_drop_hard_limit: f64 = 1e99;
    dx_nuc_drop_limit_at_high_t: f64 = -1.0;
    dx_nuc_drop_min_x_limit: f64 = 1e-4;
    dx_nuc_drop_max_a_limit: f64 = 52.0;
    dx_nuc_drop_min_yrs_for_dt: f64 = 1e-9;
}

/// Splits `name(i)`, `name(i:j)`, `name(i:)` and `name(:)` (array length
/// `MAX_DX`) into the name and the 1-based range.
#[cfg(test)]
fn split_index(name: &str) -> Result<(String, Index), String> {
    let Some((base, rest)) = name.split_once('(') else {
        return Ok((name.to_string(), Index::Scalar));
    };
    let inner = rest
        .strip_suffix(')')
        .ok_or_else(|| "bad array index".to_string())?;
    let num = |s: &str, d: usize| -> Result<usize, String> {
        let s = s.trim();
        if s.is_empty() {
            Ok(d)
        } else {
            s.parse().map_err(|_| "bad array index".to_string())
        }
    };
    let (lo, hi) = if let Some((a, b)) = inner.split_once(':') {
        (num(a, 1)?, num(b, MAX_DX)?)
    } else {
        let i = num(inner, 0)?;
        (i, i)
    };
    Ok((base.trim().to_string(), Index::Range(lo, hi)))
}

/// A Fortran literal as a typed value (tests): a logical, a quoted
/// string, an integer, or a real (`d` or `e` exponent).
#[cfg(test)]
fn literal_value(t: &str) -> Option<MesaValue> {
    let l = t.to_ascii_lowercase();
    match l.as_str() {
        ".true." | ".t." | "t" => return Some(MesaValue::Logical(true)),
        ".false." | ".f." | "f" => return Some(MesaValue::Logical(false)),
        _ => {}
    }
    for q in ['\'', '"'] {
        if let Some(inner) = t.strip_prefix(q).and_then(|r| r.strip_suffix(q)) {
            return Some(MesaValue::Text(inner.to_string()));
        }
    }
    if let Ok(i) = l.parse::<i64>() {
        return Some(MesaValue::Integer(i));
    }
    l.replace('d', "e").parse().ok().map(MesaValue::Real)
}

/// Controls whose quantity the engine lacks, with the test that they are
/// off and the quantity named in the refusal.
type OffRule = (
    &'static [&'static str],
    fn(&MesaLimitControls) -> bool,
    &'static str,
);

/// `lim <= 0 and hard <= 0`: `check_change` then returns before using the
/// quantity (`timestep.f90:754-758`).
const fn both_off(lim: f64, hard: f64) -> bool {
    lim <= 0.0 && hard <= 0.0
}

/// A `_min_lg*` gate at or above 99 leaves no cell to check: no stellar
/// `log10` of `P`, `rho`, `T`, `E` or `R` (cgs) comes near it.
const LG_GATE_OFF: f64 = 99.0;

const OFF_RULES: &[OffRule] = &[
    (
        &[
            "delta_lgp_limit",
            "delta_lgp_hard_limit",
            "delta_lgp_limit_min_lgp",
        ],
        |c| {
            both_off(c.delta_lgp_limit, c.delta_lgp_hard_limit)
                || c.delta_lgp_limit_min_lgp >= LG_GATE_OFF
        },
        "the EOS pressure of each cell is not passed to the limits",
    ),
    (
        &[
            "delta_lge_limit",
            "delta_lge_hard_limit",
            "delta_lge_limit_min_lge",
        ],
        |c| {
            both_off(c.delta_lge_limit, c.delta_lge_hard_limit)
                || c.delta_lge_limit_min_lge >= LG_GATE_OFF
        },
        "the specific internal energy of each cell is not passed to the limits",
    ),
    (
        &["delta_lgp_cntr_limit", "delta_lgp_cntr_hard_limit"],
        |c| both_off(c.delta_lgp_cntr_limit, c.delta_lgp_cntr_hard_limit),
        "the central EOS pressure is not passed to the limits",
    ),
    (
        &["delta_lgl_nuc_cat_limit", "delta_lgl_nuc_cat_hard_limit"],
        |c| both_off(c.delta_lgl_nuc_cat_limit, c.delta_lgl_nuc_cat_hard_limit),
        "luminosity by burning category is not passed to the limits",
    ),
    (
        &["delta_mdot_limit", "delta_mdot_hard_limit"],
        |c| both_off(c.delta_mdot_limit, c.delta_mdot_hard_limit),
        "the mass-loss rate is not passed to the limits",
    ),
    (
        &[
            "dt_div_dt_cell_collapse_limit",
            "dt_div_dt_cell_collapse_hard_limit",
        ],
        |c| {
            both_off(
                c.dt_div_dt_cell_collapse_limit,
                c.dt_div_dt_cell_collapse_hard_limit,
            )
        },
        "cell collapse times (velocities) are not passed to the limits",
    ),
    (
        &["check_remnant_only_for_dt_div_min_dr_div_cs_limit"],
        |c| !c.check_remnant_only_for_dt_div_min_dr_div_cs_limit,
        "the remnant mass (star_utils.f90, get_remnant_mass) is not computed",
    ),
    (
        &["mix_factor"],
        #[allow(clippy::float_cmp)] // MESA's own default, exactly 1
        |c| c.mix_factor == 1.0 || c.mix_factor == 0.0,
        "a factor other than 0 or 1 scales every face's sig \
         (mix_info.f90:1419); the limits return at 0 only \
         (timestep.f90:501, 1492, 1527)",
    ),
    (
        &["dxdt_nuc_factor"],
        #[allow(clippy::float_cmp)] // MESA's own default, exactly 1
        |c| c.dxdt_nuc_factor == 1.0 || c.dxdt_nuc_factor == 0.0,
        "a factor other than 0 or 1: dX_nuc_drop is checked only at those",
    ),
];

/// Controls left out by decision, with the reason for the run record
/// (`#2226`); `star_run` names each in `run.txt`.
const NOT_APPLIED: &[(&str, &str)] = &[
    (
        "solver_iters_timestep_limit",
        "counts MESA's Newton iterations; the engine's solver differs",
    ),
    (
        "gold_solver_iters_timestep_limit",
        "counts MESA's Newton iterations; the engine's solver differs",
    ),
    (
        "diffusion_steps_limit",
        "element diffusion only (not in the engine yet)",
    ),
    (
        "diffusion_steps_hard_limit",
        "element diffusion only (not in the engine yet)",
    ),
    (
        "diffusion_iters_limit",
        "element diffusion only (not in the engine yet)",
    ),
    (
        "diffusion_iters_hard_limit",
        "element diffusion only (not in the engine yet)",
    ),
];

/// Controls that `timestep.f90` reads and the rule does not, other than
/// whole limits ([`OFF_RULES`], [`NOT_APPLIED`]): thresholds and factors
/// of limits the rule refuses while on. Generated from `star/private/timestep.f90` at
/// tag 26.4.1 (every `s% name` that `controls.defaults` defines, less the
/// names the rule reads). Refused away from their defaults (`#2226`).
const AT_DEFAULT_ONLY: &[&str] = &[
    "delta_mdot_atol",
    "delta_mdot_rtol",
    "lgl_nuc_cat_burn_min",
    "lgl_nuc_mix_dist_limit",
];

impl MesaLimitControls {
    /// The names of [`AT_DEFAULT_ONLY`] away from their defaults.
    fn off_default(&self) -> Vec<&'static str> {
        let (now, def) = (self.values(), Self::default().values());
        AT_DEFAULT_ONLY
            .iter()
            .copied()
            .filter(|n| {
                let get = |v: &[(String, String)]| {
                    v.iter().find(|(k, _)| k == n).map(|(_, x)| x.clone())
                };
                get(&now) != get(&def)
            })
            .collect()
    }

    /// Applies one `&controls` entry from a case's inlist: `name` in any
    /// case, `element` the 1-based element of an array control as the
    /// namelist reader resolved it (`None` for a scalar, or element 1 of
    /// an array), and the typed value.
    ///
    /// # Errors
    ///
    /// [`ConfigError::InvalidSetting`] for a timestep control given a
    /// value of the wrong type (a real for an integer control included), a
    /// subscript on a scalar, or an index outside the array.
    pub fn set(
        &mut self,
        name: &str,
        element: Option<usize>,
        value: &MesaValue,
    ) -> Result<LimitClaim, ConfigError> {
        let base = name.trim().to_ascii_lowercase();
        let bad = |why: String| ConfigError::InvalidSetting {
            name: "mesa_timestep_limits",
            value: match element {
                Some(i) => format!("{base}({i}) = {value:?}: {why}"),
                None => format!("{base} = {value:?}: {why}"),
            },
        };
        let index = element.map_or(Index::Scalar, |k| Index::Range(k, k));
        // Every name in INTEGER_CONTROLS is a field (checked by a test).
        if INTEGER_CONTROLS.contains(&base.as_str())
            && matches!(value, MesaValue::Real(_))
        {
            return Err(bad("an integer control".to_string()));
        }
        match self.assign(&base, index, value) {
            None => Ok(LimitClaim::NotMine),
            Some(r) => r.map(|()| LimitClaim::Taken).map_err(bad),
        }
    }

    /// Test helper: `name` as written in an inlist (index or range kept,
    /// e.g. `dX_limit(3:)`) and a Fortran literal (a trailing comma is
    /// dropped), applied element by element through [`Self::set`].
    #[cfg(test)]
    pub(crate) fn set_text(
        &mut self,
        name: &str,
        literal: &str,
    ) -> Result<LimitClaim, ConfigError> {
        let lower = name.trim().to_ascii_lowercase();
        let bad = |why: String| ConfigError::InvalidSetting {
            name: "mesa_timestep_limits",
            value: format!("{lower} = {literal}: {why}"),
        };
        let v = literal_value(literal.trim().trim_end_matches(',').trim())
            .ok_or_else(|| bad("unreadable literal".to_string()))?;
        let (base, index) = split_index(&lower).map_err(bad)?;
        match index {
            Index::Scalar => self.set(&base, None, &v),
            Index::Range(lo, hi) => {
                let mut claim = LimitClaim::NotMine;
                for k in lo..=hi {
                    claim = self.set(&base, Some(k), &v)?;
                }
                Ok(claim)
            }
        }
    }

    /// Checks the controls together, once every entry is set: refuses a
    /// limit the rule does not evaluate while it is on, naming the control
    /// and the quantity the engine lacks, a control of `timestep.f90` the
    /// rule does not read away from its default, and a `varcontrol_target`
    /// below
    /// `min_allowed_varcontrol_target` (MESA stops there,
    /// `timestep.f90:2264-2269`).
    ///
    /// # Errors
    ///
    /// [`ConfigError::InvalidSetting`] with every refused control.
    pub fn finish(&self) -> Result<(), ConfigError> {
        let mut why: Vec<String> = Vec::new();
        for (names, off, quantity) in OFF_RULES {
            if !off(self) {
                why.push(format!("{}: {quantity}", names.join(", ")));
            }
        }
        for n in self.off_default() {
            why.push(format!(
                "{n}: not read by the rule, accepted only at its default"
            ));
        }
        if self.varcontrol_target < self.min_allowed_varcontrol_target {
            why.push(format!(
                "varcontrol_target {:e} < min_allowed_varcontrol_target {:e}",
                self.varcontrol_target, self.min_allowed_varcontrol_target
            ));
        }
        if why.is_empty() {
            Ok(())
        } else {
            Err(ConfigError::InvalidSetting {
                name: "mesa_timestep_limits",
                value: format!("not transcribed and on: {}", why.join("; ")),
            })
        }
    }

    /// Whether both `delta_log_eps_nuc_limit` and
    /// `delta_log_eps_nuc_hard_limit` are off.
    #[must_use]
    pub const fn dlog_eps_nuc_off(&self) -> bool {
        both_off(
            self.delta_log_eps_nuc_limit,
            self.delta_log_eps_nuc_hard_limit,
        )
    }

    /// Every timestep control with its value and class, defaults included,
    /// for the run record. Arrays list element 1 and every element unlike
    /// its predecessor.
    #[must_use]
    pub fn entries(&self) -> Vec<LimitEntry> {
        self.values()
            .into_iter()
            .map(|(name, value)| {
                let base = name.split('(').next().unwrap_or(&name);
                let class = self.class_of(base);
                LimitEntry { name, value, class }
            })
            .collect()
    }

    fn class_of(&self, base: &str) -> LimitClass {
        if let Some((_, why)) = NOT_APPLIED.iter().find(|(n, _)| *n == base) {
            return LimitClass::NotApplied(why);
        }
        if AT_DEFAULT_ONLY.contains(&base) {
            return if self.off_default().contains(&base) {
                LimitClass::Refused("not read by the rule, default only")
            } else {
                LimitClass::Off
            };
        }
        if let Some((_, off, q)) =
            OFF_RULES.iter().find(|(ns, _, _)| ns.contains(&base))
        {
            return if off(self) {
                LimitClass::Off
            } else {
                LimitClass::Refused(q)
            };
        }
        LimitClass::Honoured
    }

    /// `max_timestep_factor`, or `max_timestep_factor_at_high_T` above
    /// `min_logT_for_max_timestep_factor_at_high_T` (`timestep.f90:
    /// 334-338`), for a new model whose largest `log10 T` is `lg_t_max`.
    #[must_use]
    pub fn growth_factor(&self, lg_t_max: f64) -> f64 {
        if lg_t_max > self.min_logt_for_max_timestep_factor_at_high_t {
            self.max_timestep_factor_at_high_t
        } else {
            self.max_timestep_factor
        }
    }

    /// Notes for `run.txt` naming the two engine timestep defaults that
    /// differ from MESA `26.4.1` (`#2236`), with the active value in this run.
    ///
    /// A case or user inlist value always replaces the engine default.
    #[must_use]
    pub fn default_departures_note(&self) -> Vec<String> {
        let entry = |name: &str,
                     val: f64,
                     engine: f64,
                     mesa: &str,
                     val_s: String,
                     engine_s: &str| {
            let extra = if val.to_bits() == engine.to_bits() {
                String::new()
            } else {
                format!("; engine default {engine_s}")
            };
            format!(
                "timestep default differs from MESA (#2236): \
                 {name} = {val_s} (MESA {mesa}{extra})"
            )
        };
        vec![
            entry(
                "min_timestep_factor",
                self.min_timestep_factor,
                ENGINE_MIN_TIMESTEP_FACTOR,
                "0.8",
                format!("{}", self.min_timestep_factor),
                "0.5",
            ),
            entry(
                "dX_div_X_limit_min_X(1)",
                self.dx_div_x_limit_min_x[0],
                ENGINE_DX_DIV_X_LIMIT_MIN_X1,
                "1e-3",
                format!("{:e}", self.dx_div_x_limit_min_x[0]),
                "3e-3",
            ),
        ]
    }
}

/// Engine default for `min_timestep_factor` (`#2236`; MESA `26.4.1`: `0.8`).
pub const ENGINE_MIN_TIMESTEP_FACTOR: f64 = 0.5;
/// Engine default for `dX_div_X_limit_min_X(1)` (`#2236`; MESA `26.4.1`:
/// `1e-3`). Element `(2)` (`he4`) stays `1e-3` and `(3:)` stay `1e99`.
pub const ENGINE_DX_DIV_X_LIMIT_MIN_X1: f64 = 3e-3;

fn dx_min_x() -> [f64; MAX_DX] {
    let mut v = [1e99; MAX_DX];
    v[0] = ENGINE_DX_DIV_X_LIMIT_MIN_X1;
    v[1] = 1e-3;
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_takes_reals_flags_strings_and_array_ranges() {
        let mut c = MesaLimitControls::default();
        assert_eq!(
            c.set_text("delta_XHe_cntr_limit", "0.02d0,"),
            Ok(LimitClaim::Taken)
        );
        assert_eq!(c.delta_xhe_cntr_limit, 0.02);
        c.set_text("use_dt_low_pass_controller", ".false.").unwrap();
        assert!(!c.use_dt_low_pass_controller);
        c.set_text("dX_limit_species(3)", "'c12'").unwrap();
        assert_eq!(c.dx_limit_species[2], "c12");
        c.set_text("dX_div_X_limit(3:)", "0.5d0").unwrap();
        assert_eq!(c.dx_div_x_limit[2], 0.5);
        assert_eq!(c.dx_div_x_limit[MAX_DX - 1], 0.5);
        assert_eq!(c.dx_div_x_limit[1], 0.9);
        c.set_text("dX_decreases_only(:)", ".false.").unwrap();
        assert!(c.dx_decreases_only.iter().all(|b| !b));
    }

    #[test]
    fn set_returns_not_mine_for_other_controls_and_refuses_bad_values() {
        let mut c = MesaLimitControls::default();
        assert_eq!(
            c.set_text("mesh_delta_coeff", "0.5"),
            Ok(LimitClaim::NotMine)
        );
        // min_xa_hard_limit belongs to the mass-fraction limits.
        assert_eq!(
            c.set_text("min_xa_hard_limit", "-1d-4"),
            Ok(LimitClaim::NotMine)
        );
        assert!(c.set_text("delta_lgTeff_limit", "abc").is_err());
        // Unsubscripted, an array control sets element 1, as gfortran.
        c.set_text("dX_div_X_limit", "0.5").unwrap();
        assert_eq!(c.dx_div_x_limit[0], 0.5);
        assert_eq!(c.dx_div_x_limit[1], 0.9);
        assert!(c.set_text("dX_div_X_limit(0)", "0.5").is_err());
        assert!(c.set_text("dX_div_X_limit(101)", "0.5").is_err());
        assert!(c.set_text("delta_lgTeff_limit(1)", "0.5").is_err());
        assert!(c.set_text("dX_limit_species(1)", "h1").is_err());
    }

    #[test]
    fn set_refuses_a_value_of_the_wrong_type_and_a_subscript_on_a_scalar() {
        let mut c = MesaLimitControls::default();
        let f = |x: f64| MesaValue::Real(x);
        let msg =
            |r: Result<LimitClaim, ConfigError>| r.unwrap_err().to_string();
        // A logical, a string or a real where they do not belong.
        assert!(msg(c.set(
            "delta_lgTeff_limit",
            None,
            &MesaValue::Logical(true)
        ))
        .contains("not a real"));
        assert!(msg(c.set(
            "use_dt_low_pass_controller",
            None,
            &MesaValue::Integer(1)
        ))
        .contains("not a logical"));
        assert!(msg(c.set("dX_limit_species", Some(3), &f(1.0)))
            .contains("not a string"));
        assert!(msg(c.set("solver_iters_timestep_limit", None, &f(7.0)))
            .contains("an integer control"));
        // An integer is a valid real, as in Fortran.
        c.set("delta_lgTeff_limit", None, &MesaValue::Integer(1))
            .unwrap();
        assert_eq!(c.delta_lgteff_limit, 1.0);
        c.set("solver_iters_timestep_limit", None, &MesaValue::Integer(9))
            .unwrap();
        assert_eq!(c.solver_iters_timestep_limit, 9.0);
        // A subscript on a scalar, and an element outside the array.
        assert!(msg(c.set("delta_lgTeff_limit", Some(1), &f(0.5)))
            .contains("not an array"));
        assert!(msg(c.set("dX_div_X_limit", Some(0), &f(0.5)))
            .contains("index outside"));
        // Every integer control is a field of this table.
        let names: Vec<String> = MesaLimitControls::default()
            .values()
            .into_iter()
            .map(|v| v.0)
            .collect();
        for n in INTEGER_CONTROLS {
            assert!(names.iter().any(|k| k == n), "{n}");
        }
    }

    #[test]
    fn finish_accepts_the_defaults_and_values_that_switch_limits_off() {
        let mut c = MesaLimitControls::default();
        c.finish().unwrap();
        // delta_lgRho_limit is transcribed; delta_lgP_limit is not, but
        // with its gate at 1d99 it checks no cell.
        c.set_text("delta_lgP_limit", "0.1").unwrap();
        c.finish().unwrap();
        c.set_text("delta_lgP_limit_min_lgP", "5").unwrap();
        let e = c.finish().unwrap_err().to_string();
        assert!(
            e.contains("delta_lgp_limit") && e.contains("pressure"),
            "{e}"
        );
        let mut c = MesaLimitControls::default();
        c.set_text("delta_lgL_nuc_cat_limit", "0.1").unwrap();
        assert!(c
            .finish()
            .unwrap_err()
            .to_string()
            .contains("burning category"));
        c.set_text("delta_lgL_nuc_cat_limit", "-1").unwrap();
        c.finish().unwrap();
        c.set_text("varcontrol_target", "1d-5").unwrap();
        assert!(c.finish().is_err());
    }

    #[test]
    fn entries_list_defaults_with_classes() {
        let mut c = MesaLimitControls::default();
        c.set_text("delta_lgP_limit_min_lgP", "5").unwrap();
        let e = c.entries();
        let get = |n: &str| e.iter().find(|x| x.name == n).unwrap().class;
        assert_eq!(get("delta_lgteff_limit"), LimitClass::Honoured);
        assert!(matches!(get("delta_lgp_limit"), LimitClass::Refused(_)));
        assert_eq!(get("delta_lgl_nuc_cat_limit"), LimitClass::Off);
        assert_eq!(get("delta_lgl_nuc_limit"), LimitClass::Honoured);
        assert_eq!(get("lgl_he_burn_min"), LimitClass::Honoured);
        assert!(matches!(
            get("solver_iters_timestep_limit"),
            LimitClass::NotApplied(_)
        ));
        assert!(e.iter().any(|x| x.name == "dx_div_x_limit(3)"));
    }

    /// Every control that `star/private/timestep.f90` (tag 26.4.1) reads
    /// and `controls.defaults` defines, generated by listing the names it
    /// reads through the star pointer.
    const TIMESTEP_F90_CONTROLS: &[&str] = &[
        "adjust_j_q_hard_limit",
        "adjust_j_q_limit",
        "burn_steps_hard_limit",
        "burn_steps_limit",
        "delta_dx_div_x_cntr_hard_limit",
        "delta_dx_div_x_cntr_limit",
        "delta_dx_div_x_cntr_max",
        "delta_dx_div_x_cntr_min",
        "delta_dx_div_x_drop_only",
        "delta_hr_ds_l",
        "delta_hr_ds_teff",
        "delta_hr_hard_limit",
        "delta_hr_limit",
        "delta_lg_star_mass_hard_limit",
        "delta_lg_star_mass_limit",
        "delta_lg_xc_cntr_hard_limit",
        "delta_lg_xc_cntr_limit",
        "delta_lg_xc_cntr_max",
        "delta_lg_xc_cntr_min",
        "delta_lg_xc_drop_only",
        "delta_lg_xh_cntr_hard_limit",
        "delta_lg_xh_cntr_limit",
        "delta_lg_xh_cntr_max",
        "delta_lg_xh_cntr_min",
        "delta_lg_xh_drop_only",
        "delta_lg_xhe_cntr_hard_limit",
        "delta_lg_xhe_cntr_limit",
        "delta_lg_xhe_cntr_max",
        "delta_lg_xhe_cntr_min",
        "delta_lg_xhe_drop_only",
        "delta_lg_xne_cntr_hard_limit",
        "delta_lg_xne_cntr_limit",
        "delta_lg_xne_cntr_max",
        "delta_lg_xne_cntr_min",
        "delta_lg_xne_drop_only",
        "delta_lg_xo_cntr_hard_limit",
        "delta_lg_xo_cntr_limit",
        "delta_lg_xo_cntr_max",
        "delta_lg_xo_cntr_min",
        "delta_lg_xo_drop_only",
        "delta_lg_xsi_cntr_hard_limit",
        "delta_lg_xsi_cntr_limit",
        "delta_lg_xsi_cntr_max",
        "delta_lg_xsi_cntr_min",
        "delta_lg_xsi_drop_only",
        "delta_lge_hard_limit",
        "delta_lge_limit",
        "delta_lge_limit_min_lge",
        "delta_lgl_h_hard_limit",
        "delta_lgl_h_limit",
        "delta_lgl_hard_limit",
        "delta_lgl_he_hard_limit",
        "delta_lgl_he_limit",
        "delta_lgl_limit",
        "delta_lgl_limit_l_min",
        "delta_lgl_nuc_at_high_t_hard_limit",
        "delta_lgl_nuc_at_high_t_limit",
        "delta_lgl_nuc_at_high_t_limit_lgt_min",
        "delta_lgl_nuc_cat_hard_limit",
        "delta_lgl_nuc_cat_limit",
        "delta_lgl_nuc_hard_limit",
        "delta_lgl_nuc_limit",
        "delta_lgl_power_photo_hard_limit",
        "delta_lgl_power_photo_limit",
        "delta_lgl_z_hard_limit",
        "delta_lgl_z_limit",
        "delta_lgp_cntr_hard_limit",
        "delta_lgp_cntr_limit",
        "delta_lgp_hard_limit",
        "delta_lgp_limit",
        "delta_lgp_limit_min_lgp",
        "delta_lgr_hard_limit",
        "delta_lgr_limit",
        "delta_lgr_limit_min_lgr",
        "delta_lgrho_cntr_hard_limit",
        "delta_lgrho_cntr_limit",
        "delta_lgrho_hard_limit",
        "delta_lgrho_limit",
        "delta_lgrho_limit_min_lgrho",
        "delta_lgt_cntr_hard_limit",
        "delta_lgt_cntr_limit",
        "delta_lgt_cntr_limit_only_after_near_zams",
        "delta_lgt_hard_limit",
        "delta_lgt_limit",
        "delta_lgt_limit_min_lgt",
        "delta_lgt_max_at_high_t_hard_limit",
        "delta_lgt_max_at_high_t_limit",
        "delta_lgt_max_at_high_t_limit_lgt_min",
        "delta_lgt_max_hard_limit",
        "delta_lgt_max_limit",
        "delta_lgt_max_limit_lgt_min",
        "delta_lgt_max_limit_only_after_near_zams",
        "delta_lgteff_hard_limit",
        "delta_lgteff_limit",
        "delta_log_eps_nuc_hard_limit",
        "delta_log_eps_nuc_limit",
        "delta_mdot_atol",
        "delta_mdot_hard_limit",
        "delta_mdot_limit",
        "delta_mdot_rtol",
        "delta_xc_cntr_hard_limit",
        "delta_xc_cntr_limit",
        "delta_xc_drop_only",
        "delta_xh_cntr_hard_limit",
        "delta_xh_cntr_limit",
        "delta_xh_drop_only",
        "delta_xhe_cntr_hard_limit",
        "delta_xhe_cntr_limit",
        "delta_xhe_drop_only",
        "delta_xne_cntr_hard_limit",
        "delta_xne_cntr_limit",
        "delta_xne_drop_only",
        "delta_xo_cntr_hard_limit",
        "delta_xo_cntr_limit",
        "delta_xo_drop_only",
        "delta_xsi_cntr_hard_limit",
        "delta_xsi_cntr_limit",
        "delta_xsi_drop_only",
        "delta_ye_hight_hard_limit",
        "delta_ye_hight_limit",
        "diffusion_iters_hard_limit",
        "diffusion_iters_limit",
        "diffusion_steps_hard_limit",
        "diffusion_steps_limit",
        "dl_div_l_hard_limit",
        "dl_div_l_limit",
        "dl_div_l_limit_min_l",
        "do_adjust_j_lost",
        "do_element_diffusion",
        "dt_div_dt_cell_collapse_hard_limit",
        "dt_div_dt_cell_collapse_limit",
        "dt_div_min_dr_div_cs_hard_limit",
        "dt_div_min_dr_div_cs_limit",
        "dx_decreases_only",
        "dx_div_x_at_high_t_hard_limit",
        "dx_div_x_at_high_t_limit",
        "dx_div_x_at_high_t_limit_lgt_min",
        "dx_div_x_hard_limit",
        "dx_div_x_limit",
        "dx_div_x_limit_min_x",
        "dx_hard_limit",
        "dx_limit",
        "dx_limit_min_x",
        "dx_limit_species",
        "dx_mix_dist_limit",
        "dx_nuc_drop_hard_limit",
        "dx_nuc_drop_limit",
        "dx_nuc_drop_limit_at_high_t",
        "dx_nuc_drop_max_a_limit",
        "dx_nuc_drop_min_x_limit",
        "dx_nuc_drop_min_yrs_for_dt",
        "dxdt_nuc_factor",
        "force_timestep",
        "gold_solver_iters_timestep_limit",
        "hard_limit_for_rel_error_in_energy_conservation",
        "lgl_h_burn_min",
        "lgl_h_burn_relative_limit",
        "lgl_h_drop_factor",
        "lgl_he_burn_min",
        "lgl_he_burn_relative_limit",
        "lgl_he_drop_factor",
        "lgl_nuc_burn_min",
        "lgl_nuc_cat_burn_min",
        "lgl_nuc_drop_factor",
        "lgl_nuc_mix_dist_limit",
        "lgl_power_photo_burn_min",
        "lgl_power_photo_drop_factor",
        "lgl_z_burn_min",
        "lgl_z_burn_relative_limit",
        "lgl_z_drop_factor",
        "limit_for_rel_error_in_energy_conservation",
        "lnuc_div_l_zams_limit",
        "max_lgt_for_lgl_nuc_limit",
        "max_timestep_factor",
        "max_timestep_factor_at_high_t",
        "min_allowed_varcontrol_target",
        "min_center_ye_for_min_d_mix",
        "min_d_mix",
        "min_lgt_for_lgl_power_photo_limit",
        "min_logt_for_max_timestep_factor_at_high_t",
        "min_timestep_factor",
        "mint_for_hight_ye_limit",
        "mix_factor",
        "never_skip_hard_limits",
        "op_split_burn",
        "op_split_burn_min_t",
        "relax_hard_limits_after_retry",
        "report_dt_hard_limit_retries",
        "report_ierr",
        "report_min_dr_div_cs",
        "report_solver_dt_info",
        "set_min_d_mix",
        "solver_iters_timestep_limit",
        "stop_for_bad_nums",
        "time_delta_coeff",
        "timestep_dt_factor",
        "use_dt_low_pass_controller",
        "use_other_timestep_limit",
        "varcontrol_dt_limit_ratio_hard_max",
        "varcontrol_target",
    ];

    /// Read by `timestep.f90` but switches of other parts of the run
    /// (diffusion, operator-split burning, rotation, mixing floors) or
    /// reporting only: passed on to the other readers.
    const OTHER_READERS: &[&str] = &[
        "do_adjust_j_lost",
        "do_element_diffusion",
        "min_center_ye_for_min_d_mix",
        "min_d_mix",
        "op_split_burn",
        "op_split_burn_min_t",
        "report_dt_hard_limit_retries",
        "report_ierr",
        "report_min_dr_div_cs",
        "report_solver_dt_info",
        "stop_for_bad_nums",
    ];

    #[test]
    fn every_timestep_f90_control_is_claimed_or_left_to_its_reader() {
        let mut c = MesaLimitControls::default();
        let defaults = MesaLimitControls::default().values();
        for n in TIMESTEP_F90_CONTROLS {
            if OTHER_READERS.contains(n) {
                assert_eq!(
                    c.set(n, None, &MesaValue::Integer(1)).unwrap(),
                    LimitClaim::NotMine,
                    "{n}"
                );
                continue;
            }
            // Setting the shown default (an array's first shown element)
            // claims the name and changes nothing.
            let arr = format!("{n}(");
            let (key, v) = defaults
                .iter()
                .find(|(k, _)| k == n || k.starts_with(&arr))
                .unwrap_or_else(|| panic!("{n} has no default shown"));
            let base = key.split('(').next().unwrap_or(key);
            let typed = if INTEGER_CONTROLS.contains(&base) {
                #[allow(clippy::cast_possible_truncation)]
                MesaValue::Integer(v.parse::<f64>().unwrap() as i64)
            } else if v == "true" || v == "false" {
                MesaValue::Logical(v == "true")
            } else if let Some(t) = v.strip_prefix('\'') {
                MesaValue::Text(t.trim_end_matches('\'').to_string())
            } else {
                MesaValue::Real(v.parse().unwrap())
            };
            let sub = key.split_once('(').map(|(_, r)| {
                r.trim_end_matches(')').parse::<usize>().unwrap()
            });
            let claim = c.set(base, sub, &typed);
            assert!(
                matches!(claim, Ok(LimitClaim::Taken)),
                "{key} = {v}: {claim:?}"
            );
        }
        assert_eq!(c, MesaLimitControls::default());
    }

    #[test]
    fn untranscribed_thresholds_are_refused_away_from_their_defaults() {
        for n in AT_DEFAULT_ONLY {
            let mut c = MesaLimitControls::default();
            c.set_text(n, "0.123").unwrap();
            let e = c.finish().expect_err(n);
            assert!(e.to_string().contains(n), "{e}");
        }
    }

    #[test]
    fn engine_step_floor_defaults_and_mesa_overrides() {
        let mut c = MesaLimitControls::default();
        assert_eq!(c.min_timestep_factor, 0.5);
        assert_eq!(c.delta_lg_xh_cntr_min, -6.0);
        assert_eq!(c.dx_div_x_limit_min_x[0], 3e-3);
        assert_eq!(c.dx_div_x_limit_min_x[1], 1e-3);
        assert_eq!(c.dx_div_x_limit_min_x[2], 1e99);
        assert_eq!(
            c.default_departures_note(),
            vec![
                "timestep default differs from MESA (#2236): \
                 min_timestep_factor = 0.5 (MESA 0.8)",
                "timestep default differs from MESA (#2236): \
                 dX_div_X_limit_min_X(1) = 3e-3 (MESA 1e-3)",
            ]
        );
        // Explicit values override each one cleanly back to MESA's default.
        c.set_text("min_timestep_factor", "0.8d0").unwrap();
        c.set_text("dX_div_X_limit_min_X(1)", "1d-3").unwrap();
        assert_eq!(c.min_timestep_factor, 0.8);
        assert_eq!(c.delta_lg_xh_cntr_min, -6.0);
        assert_eq!(c.dx_div_x_limit_min_x[0], 1e-3);
        assert_eq!(c.dx_div_x_limit_min_x[1], 1e-3);
        assert_eq!(
            c.default_departures_note(),
            vec![
                "timestep default differs from MESA (#2236): \
                 min_timestep_factor = 0.8 (MESA 0.8; engine default 0.5)",
                "timestep default differs from MESA (#2236): \
                 dX_div_X_limit_min_X(1) = 1e-3 (MESA 1e-3; engine default 3e-3)",
            ]
        );
    }
}
