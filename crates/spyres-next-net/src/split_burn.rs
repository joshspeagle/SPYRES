// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA's operator-split one-zone burn (`#2205`, `#2222`): a cell burned
//! alone over the step at its start density and temperature, as
//! `burn1_zone` does for `op_split_burn` cells with
//! `T < op_split_burn_min_T_for_variable_T_solver`
//! (`star/private/struct_burn_mix.f90:1078-1107`: `num_times = 1`, constant
//! `log10 T` and `log10 rho`, `stptry = 0`).
//!
//! The integration is the frozen `spyres-net` port of MESA's `burn_1_zone`
//! (`net/private/net_burn.f90`, Bader-Deuflhard semi-implicit midpoint
//! extrapolation), called as a leaf kernel like the rate tables this crate
//! already borrows, so the burned composition and `burn_avg_epsnuc` are
//! MESA's.

use spyres_const::LN10;
use spyres_eos::{EosConfig, HelmTable};
use spyres_net::{burn_1_zone, Burn1ZoneInput};

pub use spyres_net::NetGeneralInfo;
use spyres_rates::ScreeningMode;

use crate::provider::CompiledNetwork;

/// MESA's controls of the split burn (`star/defaults/controls.defaults`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SplitBurnControls {
    /// `op_split_burn_eps`: the integrator's relative tolerance.
    pub eps: f64,
    /// `op_split_burn_odescal`: the integrator's error scale.
    pub odescal: f64,
    /// `burn_steps_hard_limit`: the integrator's step limit.
    pub max_steps: usize,
}

/// The network definition a star hands its one-zone burns: `net`'s, with
/// the star's strong-rate cut `[lo, lim]` (`log10 T`) and fake Fe56
/// electron-capture factor and its threshold temperature (K), which a
/// star sets on its network handle unconditionally
/// (`star/private/net.f90:741-748`, from `net_logTcut_lo`,
/// `net_logTcut_lim`, `fe56ec_fake_factor`,
/// `min_T_for_fe56ec_fake_factor`; defaults `-1`, `-1`, `1d-7`, `3d9`).
#[must_use]
pub fn star_net_info(
    net: &CompiledNetwork,
    [lo, lim]: [f64; 2],
    fe56ec_fake_factor: f64,
    min_t_for_fe56ec_fake_factor: f64,
) -> NetGeneralInfo {
    let mut g = net.general_info().clone();
    g.log_tcut_lo = lo;
    g.log_tcut_lim = lim;
    g.fe56ec_fake_factor = fe56ec_fake_factor;
    g.min_t_for_fe56ec_fake_factor = min_t_for_fe56ec_fake_factor;
    // MESA's `max_safe_logT_for_rates` is global to its rates module
    // (`rates_warning_init`, `rates/public/rates_lib.f90:99-107`), so the
    // one-zone burn uses the case's value too.
    g.max_safe_logt_for_rates = net.max_safe_logt();
    g
}

/// One cell's split burn.
#[derive(Debug, Clone, PartialEq)]
pub struct SplitBurnCell {
    /// Mass fractions at the end of the step, in network order (MESA
    /// copies them unclamped into `xa`, `struct_burn_mix.f90:1096`).
    pub x_end: Vec<f64>,
    /// `burn_avg_epsnuc` (erg g^-1 s^-1): the nuclear energy of the
    /// composition change over `dt`, less the reaction neutrinos
    /// (`net_burn.f90`, `avg_eps_nuc = burn_ergs / dt - eps_neu_total`).
    pub avg_eps_nuc: f64,
    /// Reaction neutrino losses of the last evaluation (erg g^-1 s^-1).
    pub eps_neu_total: f64,
    /// Accepted integrator steps (MESA's `burn_num_iters`).
    pub accepted: usize,
}

/// Burns one cell of mass fractions `x` (network order) for `dt` seconds
/// at fixed `ln T` and `ln rho`, which MESA divides by its `ln10`
/// (`2.3025850929940455d0`, one unit in the last place below the rounded
/// `ln 10`; `struct_burn_mix.f90:1082-1083`), with Chugunov screening and
/// per-reaction `rate_factors`, on the network `g` ([`star_net_info`]).
/// MESA also passes the cell's `eta` (`struct_burn_mix.f90:1084`), which
/// `net_1_zone_burn` ignores, taking `eta` from its own EOS call
/// (`net/private/net_burn.f90:77, 107, 449`, `#1230`); it is passed as 0.
///
/// # Errors
/// The integrator's failure, as text.
pub fn burn_cell(
    g: &NetGeneralInfo,
    rate_factors: &[f64],
    x: &[f64],
    ln_t: f64,
    ln_rho: f64,
    dt: f64,
    ctl: &SplitBurnControls,
) -> Result<SplitBurnCell, String> {
    let ht = HelmTable::builtin().map_err(|e| format!("HELM table: {e}"))?;
    let input = Burn1ZoneInput {
        t_start: 0.0,
        t_end: dt,
        starting_x: x,
        times: &[0.0],
        log10_ts: &[ln_t / LN10],
        log10_rhos: &[ln_rho / LN10],
        etas: &[0.0],
        dxdt_source_term: None,
        rate_factors,
        weak_rate_factor: 1.0,
        reaction_qs: &[],
        reaction_neu_qs: &[],
        screening_mode: ScreeningMode::Chugunov,
        stptry_in: 0.0,
        max_steps: ctl.max_steps.max(1),
        eps: ctl.eps,
        odescal: ctl.odescal,
    };
    let out = burn_1_zone(g, ht, &EosConfig::default(), &input)
        .map_err(|e| format!("split burn: {e}"))?;
    Ok(SplitBurnCell {
        x_end: out.ending_x,
        avg_eps_nuc: out.avg_eps_nuc,
        eps_neu_total: out.eps_neu_total,
        accepted: out.naccpt,
    })
}
