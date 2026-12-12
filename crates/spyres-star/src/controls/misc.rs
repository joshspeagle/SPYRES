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
    /// Zone count after `remesh_for_TDC_pulsations` (`TDC_hydro_nz`, `150`
    /// default, `controls.defaults:6548`,
    /// `star/private/tdc_hydro_support.f90:55`).
    pub tdc_hydro_nz: i64,
    /// Zones between `TDC_hydro_T_anchor` and the surface
    /// (`TDC_hydro_nz_outer`, `40` default, `controls.defaults:6549`,
    /// `star/private/tdc_hydro_support.f90:196`).
    pub tdc_hydro_nz_outer: i64,
    /// Anchor temperature of the TDC remesh (`TDC_hydro_T_anchor`, K,
    /// `11d3` default, `controls.defaults:6550`,
    /// `star/private/tdc_hydro_support.f90:167-169`).
    pub tdc_hydro_t_anchor: f64,
    /// Surface `dq` of the TDC remesh as a multiple of the cell below
    /// (`TDC_hydro_dq_1_factor`, `2d0` default, `controls.defaults:6551`,
    /// `star/private/tdc_hydro_support.f90:197`).
    pub tdc_hydro_dq_1_factor: f64,
    /// Logarithmic core zoning in the TDC remesh
    /// (`remesh_for_TDC_pulsations_log_core_zoning`, `.false.` default,
    /// `controls.defaults:6545`, `star/private/tdc_hydro_support.f90:207`).
    pub remesh_for_tdc_pulsations_log_core_zoning: bool,
    /// The four header lines of an FGONG file (`fgong_header(1:4)`,
    /// `controls.defaults:655-658`, `star/private/pulse_fgong.f90:691-693`).
    pub fgong_header: Vec<String>,
    /// Stop with the energy-conservation diagnostics at this model
    /// (`energy_conservation_dump_model_number`, `-1` default,
    /// `controls.defaults:11544`, `star/private/evolve.f90:1380-1594`).
    pub energy_conservation_dump_model_number: i64,
    /// Save a photo when the solver call number reaches this value less one
    /// (`solver_save_photo_call_number`, `-1` default,
    /// `controls.defaults:11554`, `star/private/evolve.f90:2345-2346`).
    pub solver_save_photo_call_number: i64,
    /// Call `other_pgstar_plots_info` from PGSTAR's window setup
    /// (`use_other_pgstar_plots`, `.false.` default,
    /// `star/private/pgstar_full.f90:1271-1272`). PGSTAR is headless in
    /// this port (`#173`), as in a build with `USE_PGSTAR = NO`, so nothing
    /// reads it.
    pub use_other_pgstar_plots: bool,
    /// Call `other_set_pgstar_controls` after reading `&pgstar`
    /// (`use_other_set_pgstar_controls`, `.false.` default,
    /// `star/private/pgstar_full.f90:108-109`); headless as above.
    pub use_other_set_pgstar_controls: bool,
    /// Hand `export_pulse_data` to an installed `other_export_pulse_data`
    /// (`use_other_export_pulse_data`, `.false.` default,
    /// `star/private/pulse.f90:67-71`).
    pub use_other_export_pulse_data: bool,
    /// Hand `get_pulse_data` to an installed `other_get_pulse_data`
    /// (`use_other_get_pulse_data`, `.false.` default,
    /// `star/private/pulse.f90:113-117`).
    pub use_other_get_pulse_data: bool,
    /// Call an installed `other_edit_pulse_data` on the pulse data
    /// (`use_other_edit_pulse_data`, `.false.` default,
    /// `star/private/pulse.f90:141-143`).
    pub use_other_edit_pulse_data: bool,
    /// Write the controls namelist after reading it (`save_controls_namelist`,
    /// `.false.` default, `controls.defaults:11949`,
    /// `star/private/ctrls_io.f90:604-611`).
    pub save_controls_namelist: bool,
    /// File for `save_controls_namelist` (`controls_namelist_name`, `''`
    /// default, `controls.defaults:11959`; `write_controls` writes
    /// `'dump_controls.txt'` for a blank name,
    /// `star/private/ctrls_io.f90:567`).
    pub controls_namelist_name: String,
    /// Effective temperature of `atm_option = 'fixed_Teff'`
    /// (`atm_fixed_Teff`, K, `0` default, `controls.defaults:4345`,
    /// `star/private/hydro_vars.f90:870`).
    pub atm_fixed_teff: f64,
    /// Surface temperature of `atm_option = 'fixed_Tsurf'` and
    /// `'fixed_Psurf_and_Tsurf'` (`atm_fixed_Tsurf`, K, `0` default,
    /// `controls.defaults:4355`, `star/private/hydro_vars.f90:887, 942`).
    pub atm_fixed_tsurf: f64,
    /// Surface pressure of `atm_option = 'fixed_Psurf'` and
    /// `'fixed_Psurf_and_Tsurf'` (`atm_fixed_Psurf`, dyn/cm^2, `-1` default,
    /// `controls.defaults:4365`, `star/private/hydro_vars.f90:913, 941`).
    pub atm_fixed_psurf: f64,
    /// Call `s% other_net_get` in place of `net_get` (`use_other_net_get`,
    /// `.false.` default, `controls.defaults:11758`,
    /// `star/private/net.f90:231-244`). Upstream's default,
    /// `null_other_net_get`, calls `net_get`.
    pub use_other_net_get: bool,
    /// Point the net's `net_other_net_derivs` at `s% other_net_derivs`
    /// (`use_other_net_derivs`, `.false.` default,
    /// `controls.defaults:11769`, `star/private/net.f90:84-91`); rejected
    /// with an `approx` net.
    pub use_other_net_derivs: bool,
    /// Real edit descriptor of `history.data` (`star_history_dbl_format`,
    /// `'(1pes40.16e3, 1x)'` default, `controls.defaults:275`,
    /// `star/private/history.f90:93`).
    pub star_history_dbl_format: String,
    /// Integer edit descriptor of `history.data` (`star_history_int_format`,
    /// `'(i40, 1x)'` default, `controls.defaults:285`,
    /// `star/private/history.f90:94`).
    pub star_history_int_format: String,
    /// Text edit descriptor of `history.data` (`star_history_txt_format`,
    /// `'(a40, 1x)'` default, `controls.defaults:295`,
    /// `star/private/history.f90:95`).
    pub star_history_txt_format: String,
    /// Real edit descriptor of `profileN.data` (`profile_dbl_format`,
    /// `'(1pes40.16e3, 1x)'` default, `controls.defaults:378`,
    /// `star/private/profile.f90:390`).
    pub profile_dbl_format: String,
    /// Integer edit descriptor of `profileN.data` (`profile_int_format`,
    /// `'(i40, 1x)'` default, `controls.defaults:388`,
    /// `star/private/profile.f90:391`).
    pub profile_int_format: String,
    /// Text edit descriptor of `profileN.data` (`profile_txt_format`,
    /// `'(a40, 1x)'` default, `controls.defaults:398`,
    /// `star/private/profile.f90:392`).
    pub profile_txt_format: String,
    /// Surface temperature factor (`Tsurf_factor`, `1` default,
    /// `controls.defaults:4702`): stored with the model
    /// (`star/private/write_model.f90:153-155`), restored from a model file
    /// or photo (`star/private/read_model.f90:317-325`,
    /// `star/private/photo_in.f90:101-105`), set by surface removal
    /// (`star/private/remove_shells.f90:1124-1130`) and written as the
    /// `Tsurf_factor` history column (`star/private/history.f90:1487-1488`).
    pub tsurf_factor: f64,
    /// Call `other_astero_freq_corr` in place of astero's surface
    /// correction (`use_other_astero_freq_corr`, `.false.` default,
    /// `controls.defaults:11792`,
    /// `astero/private/astero_support.f90:1276-1279`).
    pub use_other_astero_freq_corr: bool,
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
            tdc_hydro_nz: 150,
            tdc_hydro_nz_outer: 40,
            tdc_hydro_t_anchor: 11e3,
            tdc_hydro_dq_1_factor: 2e0,
            remesh_for_tdc_pulsations_log_core_zoning: false,
            fgong_header: vec![
                String::from("FGONG file"),
                String::from("Created by MESAstar"),
                String::new(),
                String::new(),
            ],
            energy_conservation_dump_model_number: -1,
            solver_save_photo_call_number: -1,
            use_other_pgstar_plots: false,
            use_other_set_pgstar_controls: false,
            use_other_export_pulse_data: false,
            use_other_get_pulse_data: false,
            use_other_edit_pulse_data: false,
            save_controls_namelist: false,
            controls_namelist_name: String::new(),
            atm_fixed_teff: 0e0,
            atm_fixed_tsurf: 0e0,
            atm_fixed_psurf: -1e0,
            use_other_net_get: false,
            use_other_net_derivs: false,
            star_history_dbl_format: String::from("(1pes40.16e3, 1x)"),
            star_history_int_format: String::from("(i40, 1x)"),
            star_history_txt_format: String::from("(a40, 1x)"),
            profile_dbl_format: String::from("(1pes40.16e3, 1x)"),
            profile_int_format: String::from("(i40, 1x)"),
            profile_txt_format: String::from("(a40, 1x)"),
            tsurf_factor: 1e0,
            use_other_astero_freq_corr: false,
        }
    }
}
