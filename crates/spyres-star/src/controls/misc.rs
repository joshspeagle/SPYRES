// SPDX-License-Identifier: GPL-3.0-or-later
//! `&controls` keys wired by the controls-reader sweep (`#1616`) on
//! [`crate::StarControls::misc`]: each is read and stored by
//! `star/private/ctrls_io.f90` and consumed at the upstream site cited on
//! its field. Defaults follow `star/defaults/controls.defaults` and
//! `star/defaults/controls_dev.defaults` at MESA `26.4.1`.

/// `&controls` keys stored by `store_controls`
/// (`star/private/ctrls_io.f90:767-2486`) and read at the cited sites.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct MiscControls {
    /// Velocity drag factor of the Riemann `u_flag` momentum equation
    /// (`v_drag_factor`, `0d0` default, `controls.defaults:8531`,
    /// `star/private/hydro_riemann.f90:140`).
    pub v_drag_factor: f64,
    /// Speed below which the Riemann drag does not act (`v_drag`, cm/s,
    /// `0d0` default, `controls.defaults:8532`,
    /// `star/private/hydro_riemann.f90:141`).
    pub v_drag: f64,
    /// Mass fraction $q$ below which the Riemann drag is off
    /// (`q_for_v_drag_full_off`, `0.95d0` default,
    /// `controls.defaults:8533`, `star/private/hydro_riemann.f90:142-148`).
    pub q_for_v_drag_full_off: f64,
    /// Mass fraction $q$ above which the Riemann drag is fully on
    /// (`q_for_v_drag_full_on`, `0.96d0` default,
    /// `controls.defaults:8534`, `star/private/hydro_riemann.f90:144-148`).
    pub q_for_v_drag_full_on: f64,
    /// Revise the EOS composition partials before the structure equations
    /// (`fix_d_eos_dxa_partials`, `.true.` default,
    /// `controls.defaults:7584`, `star/private/hydro_eqns.f90:131-137`).
    pub fix_d_eos_dxa_partials: bool,
    /// Lower $\log_{10} T$ of the blend that seeds new light isotopes after a
    /// net change (`lgT_lo_for_set_new_abundances`, `5.2d0` default,
    /// `controls.defaults:5750`, `star/private/adjust_xyz.f90:283`).
    pub lgt_lo_for_set_new_abundances: f64,
    /// Upper $\log_{10} T$ of that blend (`lgT_hi_for_set_new_abundances`,
    /// `5.5d0` default, `controls.defaults:5751`,
    /// `star/private/adjust_xyz.f90:284`).
    pub lgt_hi_for_set_new_abundances: f64,
    /// RSP2: `|Lt| > L*value` marks a cell as overshoot mixing
    /// (`RSP2_min_Lt_div_L_for_overshooting_mixing_type`, `1d-4` default,
    /// `controls_dev.defaults:44`, `star/private/mix_info.f90:137-139`).
    pub rsp2_min_lt_div_l_for_overshooting_mixing_type: f64,
    /// RSP2: `|Lc| > L*value` marks a cell as convective mixing
    /// (`RSP2_min_Lc_div_L_for_convective_mixing_type`, `1d-4` default,
    /// `controls_dev.defaults:45`, `star/private/mix_info.f90:140-142`).
    pub rsp2_min_lc_div_l_for_convective_mixing_type: f64,
    /// Network of a model built rather than read (`default_net_name`,
    /// `'basic.net'` default, `controls.defaults:6759`,
    /// `star/private/init.f90:934`).
    pub default_net_name: String,
    /// Call the `other_gradr_factor` hook in place of the default
    /// `gradr_factor` (`use_other_gradr_factor`, `.false.` default,
    /// `star/private/hydro_vars.f90:582-585`).
    pub use_other_gradr_factor: bool,
    /// Call the `other_energy_implicit` hook in `eval_equations` and skip
    /// `check_for_extra_heat` (`use_other_energy_implicit`, `.false.`
    /// default, `star/private/hydro_eqns.f90:141-149`,
    /// `star/private/evolve.f90:1641`).
    pub use_other_energy_implicit: bool,
}

impl Default for MiscControls {
    fn default() -> Self {
        Self {
            v_drag_factor: 0e0,
            v_drag: 0e0,
            q_for_v_drag_full_off: 0.95e0,
            q_for_v_drag_full_on: 0.96e0,
            fix_d_eos_dxa_partials: true,
            lgt_lo_for_set_new_abundances: 5.2e0,
            lgt_hi_for_set_new_abundances: 5.5e0,
            rsp2_min_lt_div_l_for_overshooting_mixing_type: 1e-4,
            rsp2_min_lc_div_l_for_convective_mixing_type: 1e-4,
            default_net_name: String::from("basic.net"),
            use_other_gradr_factor: false,
            use_other_energy_implicit: false,
        }
    }
}
