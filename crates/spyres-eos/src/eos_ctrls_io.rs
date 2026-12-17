// SPDX-License-Identifier: GPL-3.0-or-later
//! Verbatim ports of the `eos/private/eos_ctrls_io.f90` control routines
//! (`set_default_controls`, `store_controls`, `read_namelist`,
//! `read_controls_file`, `write_namelist`, `set_controls_for_writing`,
//! `get_eos_controls`, `set_eos_controls`).

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use spyres_math::{exp10, str_to_double};

use crate::blend_dt::EosConfig;
use crate::cms::config::CmsConfig;
use crate::eos_def_init::{EosDefState, FREEEOS_NUM_ZS};
use crate::helm::eval::HelmConfig;
use crate::pc::PcConfig;
use crate::skye::{SkyeConfig, SkyeSolidMixingRule};
use crate::tables_4d::{FreeEosConfig, OpalScvhConfig};
use crate::types::EosError;

/// Maximum nested `read_extra_eos_inlist` slots (`max_extra_inlists = 5`).
pub const MAX_EXTRA_EOS_INLISTS: usize = 5;

/// Complete EOS controls state combining [`EosConfig`] with the additional
/// namelist controls carried by upstream `EoS_General_Info`
/// (`eos/public/eos_def.f90:217-338`, `eos/defaults/eos.defaults:1-373`).
#[derive(Debug, Clone, PartialEq)]
pub struct EosControlsState {
    /// Core runtime evaluator configuration.
    pub config: EosConfig,
    /// Filename suffixes `suffix_for_FreeEOS_Z(1:15)`.
    pub suffix_for_free_eos_z: [String; FREEEOS_NUM_ZS],
    /// Derived electron coupling limit `10**log_Gamma_e_all_HELM`.
    pub gamma_e_all_helm: f64,
    /// Prefix for `eosDT` data files (`'mesa'`).
    pub eosdt_file_prefix: String,
    /// Enable custom `other_eos_component` hook.
    pub use_other_eos_component: bool,
    /// Enable custom `other_eos_results` post-hook.
    pub use_other_eos_results: bool,
    /// Debug logging flag `dbg`.
    pub dbg: bool,
    /// Debug lower $\log_{10} T$ bound.
    pub log_t_lo: f64,
    /// Debug upper $\log_{10} T$ bound.
    pub log_t_hi: f64,
    /// Debug lower $\log_{10} \rho$ bound.
    pub log_rho_lo: f64,
    /// Debug upper $\log_{10} \rho$ bound.
    pub log_rho_hi: f64,
    /// Debug lower $X$ bound.
    pub x_lo: f64,
    /// Debug upper $X$ bound.
    pub x_hi: f64,
    /// Debug lower $Z$ bound.
    pub z_lo: f64,
    /// Debug upper $Z$ bound.
    pub z_hi: f64,
    /// User string control array `eos_character_ctrl(1:10)`.
    pub eos_character_ctrl: [String; 10],
}

impl Default for EosControlsState {
    fn default() -> Self {
        let mut suffix_for_free_eos_z: [String; FREEEOS_NUM_ZS] =
            Default::default();
        suffix_for_free_eos_z[12] = String::from("_CO");
        suffix_for_free_eos_z[13] = String::from("_CO");
        suffix_for_free_eos_z[14] = String::from("_CO");
        Self {
            config: EosConfig {
                cms: CmsConfig::default(),
                skye: SkyeConfig::default(),
                pc: PcConfig::default(),
                free_eos: FreeEosConfig::default(),
                opal_scvh: OpalScvhConfig::default(),
                helm: HelmConfig::default(),
                ..EosConfig::default()
            },
            suffix_for_free_eos_z,
            gamma_e_all_helm: exp10(PcConfig::default().log_gamma_e_all_helm),
            eosdt_file_prefix: String::from("mesa"),
            use_other_eos_component: false,
            use_other_eos_results: false,
            dbg: false,
            log_t_lo: -1.0e99,
            log_t_hi: 1.0e99,
            log_rho_lo: -1.0e99,
            log_rho_hi: 1.0e99,
            x_lo: -1.0e99,
            x_hi: 1.0e99,
            z_lo: -1.0e99,
            z_hi: 1.0e99,
            eos_character_ctrl: Default::default(),
        }
    }
}

impl EosControlsState {
    /// Rejects non-bundled `eosDT_file_prefix` or `suffix_for_FreeEOS_Z`
    /// overrides (`eos/defaults/eos.defaults:121-124, 299`).
    ///
    /// # Errors
    /// Propagates [`crate::tables_4d::validate_bundled_eosdt_table_controls`].
    pub fn validate_bundled_table_controls(&self) -> Result<(), EosError> {
        crate::tables_4d::validate_bundled_eosdt_table_controls(
            &self.eosdt_file_prefix,
            &self.suffix_for_free_eos_z,
        )
    }
}

/// Namelist write/read buffer mirroring module-level Fortran `eos_ctrls_io`
/// globals (`eos/private/eos_ctrls_io.f90:32-139`).
#[derive(Debug, Clone, PartialEq)]
pub struct EosNamelistBuffer {
    /// Snapshot of all typed EOS controls.
    pub state: EosControlsState,
    /// Recursive extra-inlist flags `read_extra_eos_inlist(1:5)`.
    pub read_extra_eos_inlist: [bool; MAX_EXTRA_EOS_INLISTS],
    /// Recursive extra-inlist paths `extra_eos_inlist_name(1:5)`.
    pub extra_eos_inlist_name: [String; MAX_EXTRA_EOS_INLISTS],
}

impl Default for EosNamelistBuffer {
    fn default() -> Self {
        Self {
            state: EosControlsState::default(),
            read_extra_eos_inlist: [false; MAX_EXTRA_EOS_INLISTS],
            extra_eos_inlist_name: std::array::from_fn(|_| {
                String::from("undefined")
            }),
        }
    }
}

/// Resets namelist buffer `buf` to upstream `eos.defaults` values
/// (`eos/private/eos_ctrls_io.f90:360-362`).
pub fn set_default_controls(buf: &mut EosNamelistBuffer) {
    *buf = EosNamelistBuffer::default();
}

/// Copies all `&eos` namelist module controls from `buf` into `rq`
/// (`eos/private/eos_ctrls_io.f90:365-482`).
pub fn store_controls(rq: &mut EosControlsState, buf: &EosNamelistBuffer) {
    let src = &buf.state;

    // controls for HELM (`eos_ctrls_io.f90:367-372`)
    rq.config.opal_scvh.z_all_helm = src.config.opal_scvh.z_all_helm;
    rq.config.opal_scvh.log_t_all_helm = src.config.opal_scvh.log_t_all_helm;
    rq.config.opal_scvh.log_t_low_all_helm =
        src.config.opal_scvh.log_t_low_all_helm;
    rq.config.helm.coulomb_temp_cut = src.config.helm.coulomb_temp_cut;
    rq.config.helm.coulomb_den_cut = src.config.helm.coulomb_den_cut;

    // controls for OPAL_SCVH (`eos_ctrls_io.f90:373-382`)
    rq.config.use_opal_scvh = src.config.use_opal_scvh;
    rq.config.opal_scvh.log_t_low_all_scvh =
        src.config.opal_scvh.log_t_low_all_scvh;
    rq.config.opal_scvh.log_t_all_opal = src.config.opal_scvh.log_t_all_opal;
    rq.config.opal_scvh.log_rho1_opal_scvh_limit =
        src.config.opal_scvh.log_rho1_opal_scvh_limit;
    rq.config.opal_scvh.log_rho2_opal_scvh_limit =
        src.config.opal_scvh.log_rho2_opal_scvh_limit;
    rq.config.opal_scvh.log_rho_min_opal_scvh_limit =
        src.config.opal_scvh.log_rho_min_opal_scvh_limit;
    rq.config.opal_scvh.log_q_max_opal_scvh =
        src.config.opal_scvh.log_q_max_opal_scvh;
    rq.config.opal_scvh.log_q_min_opal_scvh =
        src.config.opal_scvh.log_q_min_opal_scvh;
    rq.config.opal_scvh.z_all_opal = src.config.opal_scvh.z_all_opal;

    // controls for FreeEOS (`eos_ctrls_io.f90:383-407`)
    rq.config.use_free_eos = src.config.use_free_eos;
    rq.config.free_eos.log_q_max_hi = src.config.free_eos.log_q_max_hi;
    rq.config.free_eos.log_q_max_lo = src.config.free_eos.log_q_max_lo;
    rq.config.free_eos.log_q_min_hi = src.config.free_eos.log_q_min_hi;
    rq.config.free_eos.log_q_min_lo = src.config.free_eos.log_q_min_lo;
    rq.config.free_eos.log_rho_min_hi = src.config.free_eos.log_rho_min_hi;
    rq.config.free_eos.log_rho_min_lo = src.config.free_eos.log_rho_min_lo;
    rq.config.free_eos.log_rho_max_hi = src.config.free_eos.log_rho_max_hi;
    rq.config.free_eos.log_rho_max_lo = src.config.free_eos.log_rho_max_lo;
    rq.config.free_eos.log_t_min_hi = src.config.free_eos.log_t_min_hi;
    rq.config.free_eos.log_t_min_lo = src.config.free_eos.log_t_min_lo;
    rq.config.free_eos.log_t_max_hi = src.config.free_eos.log_t_max_hi;
    rq.config.free_eos.log_t_max_lo = src.config.free_eos.log_t_max_lo;
    rq.config.free_eos.log_q_cut_lo_z_max =
        src.config.free_eos.log_q_cut_lo_z_max;
    rq.config.free_eos.log_q_cut_lo_z_hi =
        src.config.free_eos.log_q_cut_lo_z_hi;
    rq.config.free_eos.log_q_cut_lo_z_lo =
        src.config.free_eos.log_q_cut_lo_z_lo;
    rq.config.free_eos.log_q_cut_hi_z_hi =
        src.config.free_eos.log_q_cut_hi_z_hi;
    rq.config.free_eos.log_q_cut_hi_z_lo =
        src.config.free_eos.log_q_cut_hi_z_lo;
    rq.config.free_eos.log_rho_cut_hi = src.config.free_eos.log_rho_cut_hi;
    rq.config.free_eos.log_rho_cut_lo = src.config.free_eos.log_rho_cut_lo;
    rq.config.free_eos.log_t_cut_hi = src.config.free_eos.log_t_cut_hi;
    rq.config.free_eos.log_t_cut_lo = src.config.free_eos.log_t_cut_lo;
    rq.suffix_for_free_eos_z
        .clone_from(&src.suffix_for_free_eos_z);

    // controls for CMS (`eos_ctrls_io.f90:408-427`)
    rq.config.use_cms = src.config.use_cms;
    rq.config.cms.use_fixed_composition = src.config.cms.use_fixed_composition;
    rq.config.cms.fixed_composition_index =
        src.config.cms.fixed_composition_index;
    rq.config.cms.max_z_for_any_cms = src.config.cms.max_z_for_any_cms;
    rq.config.cms.max_z_for_all_cms = src.config.cms.max_z_for_all_cms;
    rq.config.cms.logq_max_for_any_cms = src.config.cms.logq_max_for_any_cms;
    rq.config.cms.logq_max_for_all_cms = src.config.cms.logq_max_for_all_cms;
    rq.config.cms.logq_min_for_any_cms = src.config.cms.logq_min_for_any_cms;
    rq.config.cms.logq_min_for_all_cms = src.config.cms.logq_min_for_all_cms;
    rq.config.cms.logrho_max_for_all_cms =
        src.config.cms.logrho_max_for_all_cms;
    rq.config.cms.logrho_max_for_any_cms =
        src.config.cms.logrho_max_for_any_cms;
    rq.config.cms.logrho_min_for_all_cms =
        src.config.cms.logrho_min_for_all_cms;
    rq.config.cms.logrho_min_for_any_cms =
        src.config.cms.logrho_min_for_any_cms;
    rq.config.cms.logt_max_for_all_cms = src.config.cms.logt_max_for_all_cms;
    rq.config.cms.logt_max_for_any_cms = src.config.cms.logt_max_for_any_cms;
    rq.config.cms.logt_min_for_all_cms = src.config.cms.logt_min_for_all_cms;
    rq.config.cms.logt_min_for_any_cms = src.config.cms.logt_min_for_any_cms;
    rq.config.cms.logt_max_for_all_cms_pure_he =
        src.config.cms.logt_max_for_all_cms_pure_he;
    rq.config.cms.logt_max_for_any_cms_pure_he =
        src.config.cms.logt_max_for_any_cms_pure_he;

    // controls for PC (`eos_ctrls_io.f90:428-439`)
    rq.config.use_pc = src.config.use_pc;
    rq.config.pc.mass_fraction_limit_for_pc =
        src.config.pc.mass_fraction_limit_for_pc;
    rq.config.pc.log_rho1_pc_limit = src.config.pc.log_rho1_pc_limit;
    rq.config.pc.log_rho2_pc_limit = src.config.pc.log_rho2_pc_limit;
    rq.config.pc.pc_use_gamma_limit_instead_of_t =
        src.config.pc.pc_use_gamma_limit_instead_of_t;
    rq.config.pc.log_t1_pc_limit = src.config.pc.log_t1_pc_limit;
    rq.config.pc.log_t2_pc_limit = src.config.pc.log_t2_pc_limit;
    rq.config.pc.log_gamma_e_all_helm = src.config.pc.log_gamma_e_all_helm;
    rq.config.pc.log_gamma_e_all_pc = src.config.pc.log_gamma_e_all_pc;
    rq.config.pc.pc_gamma_start_crystal = src.config.pc.pc_gamma_start_crystal;
    rq.config.pc.pc_gamma_full_crystal = src.config.pc.pc_gamma_full_crystal;

    // controls for Skye (`eos_ctrls_io.f90:440-451`)
    rq.config.use_skye = src.config.use_skye;
    rq.config.skye.skye_use_ion_offsets = src.config.skye.skye_use_ion_offsets;
    rq.config.skye.mass_fraction_limit_for_skye =
        src.config.skye.mass_fraction_limit_for_skye;
    rq.config.skye.skye_min_gamma_for_solid =
        src.config.skye.skye_min_gamma_for_solid;
    rq.config.skye.skye_max_gamma_for_liquid =
        src.config.skye.skye_max_gamma_for_liquid;
    rq.config.skye.skye_solid_mixing_rule =
        src.config.skye.skye_solid_mixing_rule;
    rq.config.skye.use_simple_skye_blends =
        src.config.skye.use_simple_skye_blends;
    rq.config.skye.log_rho_min_for_any_skye =
        src.config.skye.log_rho_min_for_any_skye;
    rq.config.skye.log_rho_min_for_all_skye =
        src.config.skye.log_rho_min_for_all_skye;
    rq.config.skye.log_t_min_for_any_skye =
        src.config.skye.log_t_min_for_any_skye;
    rq.config.skye.log_t_min_for_all_skye =
        src.config.skye.log_t_min_for_all_skye;

    // misc (`eos_ctrls_io.f90:453-460`)
    rq.config.helm.include_radiation = src.config.helm.include_radiation;
    rq.config.pc.include_radiation = src.config.pc.include_radiation;
    rq.config.cms.include_radiation = src.config.cms.include_radiation;
    rq.config.helm.include_elec_pos = src.config.helm.include_elec_pos;
    rq.config.free_eos.use_linear_interp_for_x =
        src.config.free_eos.use_linear_interp_for_x;
    rq.config.opal_scvh.use_linear_interp_for_x =
        src.config.opal_scvh.use_linear_interp_for_x;
    rq.config.eosdt_use_linear_interp_to_helm =
        src.config.eosdt_use_linear_interp_to_helm;
    rq.eosdt_file_prefix.clone_from(&src.eosdt_file_prefix);
    rq.config.okay_to_convert_ierr_to_skip =
        src.config.okay_to_convert_ierr_to_skip;
    rq.config.free_eos.tiny_fuzz = src.config.free_eos.tiny_fuzz;
    rq.config.opal_scvh.tiny_fuzz = src.config.opal_scvh.tiny_fuzz;

    // other eos (`eos_ctrls_io.f90:462-464`)
    rq.use_other_eos_component = src.use_other_eos_component;
    rq.use_other_eos_results = src.use_other_eos_results;

    // user inputs (`eos_ctrls_io.f90:466-470`)
    rq.config.eos_ctrl = src.config.eos_ctrl;
    rq.config.eos_integer_ctrl = src.config.eos_integer_ctrl;
    rq.config.eos_logical_ctrl = src.config.eos_logical_ctrl;
    rq.eos_character_ctrl.clone_from(&src.eos_character_ctrl);

    // debugging (`eos_ctrls_io.f90:472-481`)
    rq.dbg = src.dbg;
    rq.log_t_lo = src.log_t_lo;
    rq.log_t_hi = src.log_t_hi;
    rq.log_rho_lo = src.log_rho_lo;
    rq.log_rho_hi = src.log_rho_hi;
    rq.x_lo = src.x_lo;
    rq.x_hi = src.x_hi;
    rq.z_lo = src.z_lo;
    rq.z_hi = src.z_hi;
}

/// Populates namelist module buffer `buf` from `rq`
/// (`eos/private/eos_ctrls_io.f90:508-625`).
pub fn set_controls_for_writing(
    rq: &EosControlsState,
    buf: &mut EosNamelistBuffer,
) {
    buf.state = rq.clone();
}

fn fmt_bool(b: bool) -> &'static str {
    if b {
        "T"
    } else {
        "F"
    }
}

fn fmt_str(s: &str) -> String {
    format!("\"{s}\"")
}

/// Formats an `f64` using `libgfortran`'s `G0.17` / `-fno-sign-zero` namelist
/// representation so `write_namelist` and `get_eos_controls` match Fortran I/O.
fn fmt_f64(val: f64) -> String {
    if val.is_nan() {
        return String::from("NaN");
    }
    if val.is_infinite() {
        return String::from(if val.is_sign_negative() {
            "-Infinity"
        } else {
            "+Infinity"
        });
    }
    if val == 0.0 {
        return String::from("0.0000000000000000");
    }
    let sign = if val.is_sign_negative() { "-" } else { "" };
    let abs_v = val.abs();
    let s = format!("{abs_v:.16e}");
    let (mant, exp_s) =
        s.split_once('e').expect("scientific format contains e");
    let exp_i: i32 = exp_s.parse().expect("valid exponent");
    let mut digits = String::with_capacity(17);
    digits.push_str(&mant[..1]);
    digits.push_str(&mant[2..]);
    if exp_i == -1 {
        format!("{sign}0.{digits}")
    } else if (0..=16).contains(&exp_i) {
        let split = (exp_i + 1) as usize;
        format!("{sign}{}.{}", &digits[..split], &digits[split..])
    } else {
        format!("{sign}{}.{}E{exp_i:+04}", &digits[..1], &digits[1..])
    }
}

fn format_eos_namelist(buf: &EosNamelistBuffer) -> String {
    let s = &buf.state;
    let c = &s.config;
    let mut out = String::from("&EOS\n");
    let mut kv = |k: &str, v: &str| {
        let _ = writeln!(out, " {}={},", k.to_ascii_uppercase(), v);
    };

    kv("use_FreeEOS", fmt_bool(c.use_free_eos));
    kv("Z_all_HELM", &fmt_f64(c.opal_scvh.z_all_helm));
    kv("logT_all_HELM", &fmt_f64(c.opal_scvh.log_t_all_helm));
    kv(
        "logT_low_all_HELM",
        &fmt_f64(c.opal_scvh.log_t_low_all_helm),
    );
    kv("coulomb_temp_cut_HELM", &fmt_f64(c.helm.coulomb_temp_cut));
    kv("coulomb_den_cut_HELM", &fmt_f64(c.helm.coulomb_den_cut));
    kv("use_OPAL_SCVH", fmt_bool(c.use_opal_scvh));
    kv(
        "logT_low_all_SCVH",
        &fmt_f64(c.opal_scvh.log_t_low_all_scvh),
    );
    kv("logT_all_OPAL", &fmt_f64(c.opal_scvh.log_t_all_opal));
    kv(
        "logRho1_OPAL_SCVH_limit",
        &fmt_f64(c.opal_scvh.log_rho1_opal_scvh_limit),
    );
    kv(
        "logRho2_OPAL_SCVH_limit",
        &fmt_f64(c.opal_scvh.log_rho2_opal_scvh_limit),
    );
    kv(
        "logRho_min_OPAL_SCVH_limit",
        &fmt_f64(c.opal_scvh.log_rho_min_opal_scvh_limit),
    );
    kv(
        "logQ_max_OPAL_SCVH",
        &fmt_f64(c.opal_scvh.log_q_max_opal_scvh),
    );
    kv(
        "logQ_min_OPAL_SCVH",
        &fmt_f64(c.opal_scvh.log_q_min_opal_scvh),
    );
    kv("Z_all_OPAL", &fmt_f64(c.opal_scvh.z_all_opal));

    kv("logQ_max_FreeEOS_hi", &fmt_f64(c.free_eos.log_q_max_hi));
    kv("logQ_max_FreeEOS_lo", &fmt_f64(c.free_eos.log_q_max_lo));
    kv("logQ_min_FreeEOS_hi", &fmt_f64(c.free_eos.log_q_min_hi));
    kv("logQ_min_FreeEOS_lo", &fmt_f64(c.free_eos.log_q_min_lo));
    kv("logRho_min_FreeEOS_hi", &fmt_f64(c.free_eos.log_rho_min_hi));
    kv("logRho_min_FreeEOS_lo", &fmt_f64(c.free_eos.log_rho_min_lo));
    kv("logRho_max_FreeEOS_hi", &fmt_f64(c.free_eos.log_rho_max_hi));
    kv("logRho_max_FreeEOS_lo", &fmt_f64(c.free_eos.log_rho_max_lo));
    kv("logT_min_FreeEOS_hi", &fmt_f64(c.free_eos.log_t_min_hi));
    kv("logT_min_FreeEOS_lo", &fmt_f64(c.free_eos.log_t_min_lo));
    kv("logT_max_FreeEOS_hi", &fmt_f64(c.free_eos.log_t_max_hi));
    kv("logT_max_FreeEOS_lo", &fmt_f64(c.free_eos.log_t_max_lo));
    kv(
        "logQ_cut_FreeEOS_lo_Z_max",
        &fmt_f64(c.free_eos.log_q_cut_lo_z_max),
    );
    kv(
        "logQ_cut_lo_Z_FreeEOS_hi",
        &fmt_f64(c.free_eos.log_q_cut_lo_z_hi),
    );
    kv(
        "logQ_cut_lo_Z_FreeEOS_lo",
        &fmt_f64(c.free_eos.log_q_cut_lo_z_lo),
    );
    kv(
        "logQ_cut_hi_Z_FreeEOS_hi",
        &fmt_f64(c.free_eos.log_q_cut_hi_z_hi),
    );
    kv(
        "logQ_cut_hi_Z_FreeEOS_lo",
        &fmt_f64(c.free_eos.log_q_cut_hi_z_lo),
    );
    kv("logRho_cut_FreeEOS_hi", &fmt_f64(c.free_eos.log_rho_cut_hi));
    kv("logRho_cut_FreeEOS_lo", &fmt_f64(c.free_eos.log_rho_cut_lo));
    kv("logT_cut_FreeEOS_hi", &fmt_f64(c.free_eos.log_t_cut_hi));
    kv("logT_cut_FreeEOS_lo", &fmt_f64(c.free_eos.log_t_cut_lo));
    for (idx, val) in s.suffix_for_free_eos_z.iter().enumerate() {
        kv(&format!("suffix_for_FreeEOS_Z({})", idx + 1), &fmt_str(val));
    }

    kv("use_CMS", fmt_bool(c.use_cms));
    kv(
        "CMS_use_fixed_composition",
        fmt_bool(c.cms.use_fixed_composition),
    );
    kv(
        "CMS_fixed_composition_index",
        &format!("{}", c.cms.fixed_composition_index),
    );
    kv("max_Z_for_any_CMS", &fmt_f64(c.cms.max_z_for_any_cms));
    kv("max_Z_for_all_CMS", &fmt_f64(c.cms.max_z_for_all_cms));
    kv("logQ_max_for_any_CMS", &fmt_f64(c.cms.logq_max_for_any_cms));
    kv("logQ_max_for_all_CMS", &fmt_f64(c.cms.logq_max_for_all_cms));
    kv("logQ_min_for_any_CMS", &fmt_f64(c.cms.logq_min_for_any_cms));
    kv("logQ_min_for_all_CMS", &fmt_f64(c.cms.logq_min_for_all_cms));
    kv(
        "logRho_max_for_all_CMS",
        &fmt_f64(c.cms.logrho_max_for_all_cms),
    );
    kv(
        "logRho_max_for_any_CMS",
        &fmt_f64(c.cms.logrho_max_for_any_cms),
    );
    kv(
        "logRho_min_for_all_CMS",
        &fmt_f64(c.cms.logrho_min_for_all_cms),
    );
    kv(
        "logRho_min_for_any_CMS",
        &fmt_f64(c.cms.logrho_min_for_any_cms),
    );
    kv("logT_max_for_all_CMS", &fmt_f64(c.cms.logt_max_for_all_cms));
    kv("logT_max_for_any_CMS", &fmt_f64(c.cms.logt_max_for_any_cms));
    kv("logT_min_for_all_CMS", &fmt_f64(c.cms.logt_min_for_all_cms));
    kv("logT_min_for_any_CMS", &fmt_f64(c.cms.logt_min_for_any_cms));
    kv(
        "logT_max_for_all_CMS_pure_He",
        &fmt_f64(c.cms.logt_max_for_all_cms_pure_he),
    );
    kv(
        "logT_max_for_any_CMS_pure_He",
        &fmt_f64(c.cms.logt_max_for_any_cms_pure_he),
    );

    kv("use_PC", fmt_bool(c.use_pc));
    kv(
        "mass_fraction_limit_for_PC",
        &fmt_f64(c.pc.mass_fraction_limit_for_pc),
    );
    kv("logRho1_PC_limit", &fmt_f64(c.pc.log_rho1_pc_limit));
    kv("logRho2_PC_limit", &fmt_f64(c.pc.log_rho2_pc_limit));
    kv(
        "PC_use_Gamma_limit_instead_of_T",
        fmt_bool(c.pc.pc_use_gamma_limit_instead_of_t),
    );
    kv("logT1_PC_limit", &fmt_f64(c.pc.log_t1_pc_limit));
    kv("logT2_PC_limit", &fmt_f64(c.pc.log_t2_pc_limit));
    kv("log_Gamma_e_all_HELM", &fmt_f64(c.pc.log_gamma_e_all_helm));
    kv("log_Gamma_e_all_PC", &fmt_f64(c.pc.log_gamma_e_all_pc));
    kv(
        "PC_Gamma_start_crystal",
        &fmt_f64(c.pc.pc_gamma_start_crystal),
    );
    kv(
        "PC_Gamma_full_crystal",
        &fmt_f64(c.pc.pc_gamma_full_crystal),
    );

    kv("use_Skye", fmt_bool(c.use_skye));
    kv(
        "Skye_use_ion_offsets",
        fmt_bool(c.skye.skye_use_ion_offsets),
    );
    kv(
        "mass_fraction_limit_for_Skye",
        &fmt_f64(c.skye.mass_fraction_limit_for_skye),
    );
    kv(
        "Skye_min_gamma_for_solid",
        &fmt_f64(c.skye.skye_min_gamma_for_solid),
    );
    kv(
        "Skye_max_gamma_for_liquid",
        &fmt_f64(c.skye.skye_max_gamma_for_liquid),
    );
    let rule = match c.skye.skye_solid_mixing_rule {
        SkyeSolidMixingRule::Ogata => "Ogata",
        SkyeSolidMixingRule::Pc => "PC",
    };
    kv("Skye_solid_mixing_rule", &fmt_str(rule));
    kv(
        "use_simple_Skye_blends",
        fmt_bool(c.skye.use_simple_skye_blends),
    );
    kv(
        "logRho_min_for_any_Skye",
        &fmt_f64(c.skye.log_rho_min_for_any_skye),
    );
    kv(
        "logRho_min_for_all_Skye",
        &fmt_f64(c.skye.log_rho_min_for_all_skye),
    );
    kv(
        "logT_min_for_any_Skye",
        &fmt_f64(c.skye.log_t_min_for_any_skye),
    );
    kv(
        "logT_min_for_all_Skye",
        &fmt_f64(c.skye.log_t_min_for_all_skye),
    );

    kv("include_radiation", fmt_bool(c.helm.include_radiation));
    kv("include_elec_pos", fmt_bool(c.helm.include_elec_pos));
    kv(
        "eosDT_use_linear_interp_for_X",
        fmt_bool(c.free_eos.use_linear_interp_for_x),
    );
    kv(
        "eosDT_use_linear_interp_to_HELM",
        fmt_bool(c.eosdt_use_linear_interp_to_helm),
    );
    kv("eosDT_file_prefix", &fmt_str(&s.eosdt_file_prefix));
    kv(
        "okay_to_convert_ierr_to_skip",
        fmt_bool(c.okay_to_convert_ierr_to_skip),
    );
    kv("tiny_fuzz", &fmt_f64(c.free_eos.tiny_fuzz));
    kv(
        "use_other_eos_component",
        fmt_bool(s.use_other_eos_component),
    );
    kv("use_other_eos_results", fmt_bool(s.use_other_eos_results));
    kv("dbg", fmt_bool(s.dbg));
    kv("logT_lo", &fmt_f64(s.log_t_lo));
    kv("logT_hi", &fmt_f64(s.log_t_hi));
    kv("logRho_lo", &fmt_f64(s.log_rho_lo));
    kv("logRho_hi", &fmt_f64(s.log_rho_hi));
    kv("X_lo", &fmt_f64(s.x_lo));
    kv("X_hi", &fmt_f64(s.x_hi));
    kv("Z_lo", &fmt_f64(s.z_lo));
    kv("Z_hi", &fmt_f64(s.z_hi));

    for i in 0..MAX_EXTRA_EOS_INLISTS {
        kv(
            &format!("read_extra_eos_inlist({})", i + 1),
            fmt_bool(buf.read_extra_eos_inlist[i]),
        );
        kv(
            &format!("extra_eos_inlist_name({})", i + 1),
            &fmt_str(&buf.extra_eos_inlist_name[i]),
        );
    }
    for i in 0..10 {
        kv(&format!("eos_ctrl({})", i + 1), &fmt_f64(c.eos_ctrl[i]));
        kv(
            &format!("eos_integer_ctrl({})", i + 1),
            &format!("{}", c.eos_integer_ctrl[i]),
        );
        kv(
            &format!("eos_logical_ctrl({})", i + 1),
            fmt_bool(c.eos_logical_ctrl[i]),
        );
        kv(
            &format!("eos_character_ctrl({})", i + 1),
            &fmt_str(&s.eos_character_ctrl[i]),
        );
    }
    out.push_str("/\n");
    out
}

/// Writes the active `&eos` controls namelist to `filename`
/// (`eos/private/eos_ctrls_io.f90:485-505`).
///
/// # Errors
/// Returns [`EosError::TableIo`] if writing `filename` fails.
pub fn write_namelist(
    rq: &EosControlsState,
    filename: &Path,
) -> Result<(), EosError> {
    let mut buf = EosNamelistBuffer::default();
    set_controls_for_writing(rq, &mut buf);
    let text = format_eos_namelist(&buf);
    fs::write(filename, text).map_err(|e| EosError::TableIo {
        context: "eos_ctrls_io::write_namelist",
        detail: format!("failed to write {}: {e}", filename.display()),
    })
}

/// Queries a scalar or element control by name from the formatted `&eos`
/// namelist text using upstream's case-insensitive `NAME=` scan
/// (`eos/private/eos_ctrls_io.f90:628-671`).
///
/// # Errors
/// Returns [`EosError::InvalidState`] (`ierr = -1`) if `name` is not found in
/// the namelist output.
pub fn get_eos_controls(
    rq: &EosControlsState,
    name: &str,
) -> Result<String, EosError> {
    let mut buf = EosNamelistBuffer::default();
    set_controls_for_writing(rq, &mut buf);
    let text = format_eos_namelist(&buf);
    let upper = format!("{}=", name.trim().to_ascii_uppercase());
    for line in text.lines() {
        let trimmed = line.trim_end();
        if let Some(ind) = trimmed.find(&upper) {
            let start = ind + upper.len();
            let raw = if let Some(rest) = trimmed.get(start..) {
                rest.strip_suffix(',').unwrap_or(rest)
            } else {
                ""
            };
            let cleaned: String = raw
                .chars()
                .map(|ch| if ch == '"' { ' ' } else { ch })
                .collect();
            return Ok(cleaned.trim().to_string());
        }
    }
    Err(EosError::InvalidState {
        context: "get_eos_controls",
        detail: format!("control {name:?} not found in &eos namelist"),
    })
}

fn parse_fortran_bool(raw: &str, name: &str) -> Result<bool, EosError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        ".true." | "true" | "t" => Ok(true),
        ".false." | "false" | "f" => Ok(false),
        _ => Err(EosError::InvalidState {
            context: "eos_ctrls_io",
            detail: format!("invalid logical value {raw:?} for {name}"),
        }),
    }
}

fn parse_fortran_f64(raw: &str, name: &str) -> Result<f64, EosError> {
    str_to_double(raw.trim()).map_err(|_| EosError::InvalidState {
        context: "eos_ctrls_io",
        detail: format!("invalid real value {raw:?} for {name}"),
    })
}

fn parse_fortran_str(raw: &str) -> String {
    let t = raw.trim();
    if ((t.starts_with('\'') && t.ends_with('\''))
        || (t.starts_with('"') && t.ends_with('"')))
        && t.len() >= 2
    {
        return t[1..t.len() - 1].to_string();
    }
    t.to_string()
}

fn parse_indexed_key(key: &str) -> (&str, Option<usize>, bool) {
    if let (Some(open), Some(close)) = (key.find('('), key.rfind(')')) {
        if open < close {
            let base = key[..open].trim();
            let inner = key[open + 1..close].trim();
            if inner == ":" {
                return (base, None, true);
            }
            if let Ok(idx1) = inner.parse::<usize>() {
                if idx1 >= 1 {
                    return (base, Some(idx1 - 1), false);
                }
            }
        }
    }
    (key.trim(), None, false)
}

fn apply_kv(
    buf: &mut EosNamelistBuffer,
    key: &str,
    val: &str,
) -> Result<(), EosError> {
    let (base, idx_opt, all) = parse_indexed_key(key);
    let lower = base.to_ascii_lowercase();
    let s = &mut buf.state;
    let c = &mut s.config;

    match lower.as_str() {
        "use_freeeos" => c.use_free_eos = parse_fortran_bool(val, key)?,
        "z_all_helm" => c.opal_scvh.z_all_helm = parse_fortran_f64(val, key)?,
        "logt_all_helm" => {
            c.opal_scvh.log_t_all_helm = parse_fortran_f64(val, key)?;
        }
        "logt_low_all_helm" => {
            c.opal_scvh.log_t_low_all_helm = parse_fortran_f64(val, key)?;
        }
        "coulomb_temp_cut_helm" => {
            c.helm.coulomb_temp_cut = parse_fortran_f64(val, key)?;
        }
        "coulomb_den_cut_helm" => {
            c.helm.coulomb_den_cut = parse_fortran_f64(val, key)?;
        }
        "use_opal_scvh" => c.use_opal_scvh = parse_fortran_bool(val, key)?,
        "logt_low_all_scvh" => {
            c.opal_scvh.log_t_low_all_scvh = parse_fortran_f64(val, key)?;
        }
        "logt_all_opal" => {
            c.opal_scvh.log_t_all_opal = parse_fortran_f64(val, key)?;
        }
        "logrho1_opal_scvh_limit" => {
            c.opal_scvh.log_rho1_opal_scvh_limit = parse_fortran_f64(val, key)?;
        }
        "logrho2_opal_scvh_limit" => {
            c.opal_scvh.log_rho2_opal_scvh_limit = parse_fortran_f64(val, key)?;
        }
        "logrho_min_opal_scvh_limit" => {
            c.opal_scvh.log_rho_min_opal_scvh_limit =
                parse_fortran_f64(val, key)?;
        }
        "logq_max_opal_scvh" => {
            c.opal_scvh.log_q_max_opal_scvh = parse_fortran_f64(val, key)?;
        }
        "logq_min_opal_scvh" => {
            c.opal_scvh.log_q_min_opal_scvh = parse_fortran_f64(val, key)?;
        }
        "z_all_opal" => c.opal_scvh.z_all_opal = parse_fortran_f64(val, key)?,
        "logq_max_freeeos_hi" => {
            c.free_eos.log_q_max_hi = parse_fortran_f64(val, key)?;
        }
        "logq_max_freeeos_lo" => {
            c.free_eos.log_q_max_lo = parse_fortran_f64(val, key)?;
        }
        "logq_min_freeeos_hi" => {
            c.free_eos.log_q_min_hi = parse_fortran_f64(val, key)?;
        }
        "logq_min_freeeos_lo" => {
            c.free_eos.log_q_min_lo = parse_fortran_f64(val, key)?;
        }
        "logrho_min_freeeos_hi" => {
            c.free_eos.log_rho_min_hi = parse_fortran_f64(val, key)?;
        }
        "logrho_min_freeeos_lo" => {
            c.free_eos.log_rho_min_lo = parse_fortran_f64(val, key)?;
        }
        "logrho_max_freeeos_hi" => {
            c.free_eos.log_rho_max_hi = parse_fortran_f64(val, key)?;
        }
        "logrho_max_freeeos_lo" => {
            c.free_eos.log_rho_max_lo = parse_fortran_f64(val, key)?;
        }
        "logt_min_freeeos_hi" => {
            c.free_eos.log_t_min_hi = parse_fortran_f64(val, key)?;
        }
        "logt_min_freeeos_lo" => {
            c.free_eos.log_t_min_lo = parse_fortran_f64(val, key)?;
        }
        "logt_max_freeeos_hi" => {
            c.free_eos.log_t_max_hi = parse_fortran_f64(val, key)?;
        }
        "logt_max_freeeos_lo" => {
            c.free_eos.log_t_max_lo = parse_fortran_f64(val, key)?;
        }
        "logq_cut_freeeos_lo_z_max" => {
            c.free_eos.log_q_cut_lo_z_max = parse_fortran_f64(val, key)?;
        }
        "logq_cut_lo_z_freeeos_hi" => {
            c.free_eos.log_q_cut_lo_z_hi = parse_fortran_f64(val, key)?;
        }
        "logq_cut_lo_z_freeeos_lo" => {
            c.free_eos.log_q_cut_lo_z_lo = parse_fortran_f64(val, key)?;
        }
        "logq_cut_hi_z_freeeos_hi" => {
            c.free_eos.log_q_cut_hi_z_hi = parse_fortran_f64(val, key)?;
        }
        "logq_cut_hi_z_freeeos_lo" => {
            c.free_eos.log_q_cut_hi_z_lo = parse_fortran_f64(val, key)?;
        }
        "logrho_cut_freeeos_hi" => {
            c.free_eos.log_rho_cut_hi = parse_fortran_f64(val, key)?;
        }
        "logrho_cut_freeeos_lo" => {
            c.free_eos.log_rho_cut_lo = parse_fortran_f64(val, key)?;
        }
        "logt_cut_freeeos_hi" => {
            c.free_eos.log_t_cut_hi = parse_fortran_f64(val, key)?;
        }
        "logt_cut_freeeos_lo" => {
            c.free_eos.log_t_cut_lo = parse_fortran_f64(val, key)?;
        }
        "suffix_for_freeeos_z" => {
            let v = parse_fortran_str(val);
            if all {
                s.suffix_for_free_eos_z.fill(v);
            } else if let Some(idx) = idx_opt {
                if idx < FREEEOS_NUM_ZS {
                    s.suffix_for_free_eos_z[idx] = v;
                }
            }
        }
        "use_cms" => c.use_cms = parse_fortran_bool(val, key)?,
        "cms_use_fixed_composition" => {
            c.cms.use_fixed_composition = parse_fortran_bool(val, key)?;
        }
        "cms_fixed_composition_index" => {
            c.cms.fixed_composition_index =
                val.trim().parse::<isize>().map_err(|_| {
                    EosError::InvalidState {
                        context: "eos_ctrls_io",
                        detail: format!(
                            "invalid integer {val:?} for CMS_fixed_composition_index"
                        ),
                    }
                })?;
        }
        "max_z_for_any_cms" => {
            c.cms.max_z_for_any_cms = parse_fortran_f64(val, key)?;
        }
        "max_z_for_all_cms" => {
            c.cms.max_z_for_all_cms = parse_fortran_f64(val, key)?;
        }
        "logq_max_for_any_cms" => {
            c.cms.logq_max_for_any_cms = parse_fortran_f64(val, key)?;
        }
        "logq_max_for_all_cms" => {
            c.cms.logq_max_for_all_cms = parse_fortran_f64(val, key)?;
        }
        "logq_min_for_any_cms" => {
            c.cms.logq_min_for_any_cms = parse_fortran_f64(val, key)?;
        }
        "logq_min_for_all_cms" => {
            c.cms.logq_min_for_all_cms = parse_fortran_f64(val, key)?;
        }
        "logrho_max_for_all_cms" => {
            c.cms.logrho_max_for_all_cms = parse_fortran_f64(val, key)?;
        }
        "logrho_max_for_any_cms" => {
            c.cms.logrho_max_for_any_cms = parse_fortran_f64(val, key)?;
        }
        "logrho_min_for_all_cms" => {
            c.cms.logrho_min_for_all_cms = parse_fortran_f64(val, key)?;
        }
        "logrho_min_for_any_cms" => {
            c.cms.logrho_min_for_any_cms = parse_fortran_f64(val, key)?;
        }
        "logt_max_for_all_cms" => {
            c.cms.logt_max_for_all_cms = parse_fortran_f64(val, key)?;
        }
        "logt_max_for_any_cms" => {
            c.cms.logt_max_for_any_cms = parse_fortran_f64(val, key)?;
        }
        "logt_min_for_all_cms" => {
            c.cms.logt_min_for_all_cms = parse_fortran_f64(val, key)?;
        }
        "logt_min_for_any_cms" => {
            c.cms.logt_min_for_any_cms = parse_fortran_f64(val, key)?;
        }
        "logt_max_for_all_cms_pure_he" => {
            c.cms.logt_max_for_all_cms_pure_he = parse_fortran_f64(val, key)?;
        }
        "logt_max_for_any_cms_pure_he" => {
            c.cms.logt_max_for_any_cms_pure_he = parse_fortran_f64(val, key)?;
        }
        "use_pc" => c.use_pc = parse_fortran_bool(val, key)?,
        "mass_fraction_limit_for_pc" => {
            c.pc.mass_fraction_limit_for_pc = parse_fortran_f64(val, key)?;
        }
        "logrho1_pc_limit" => {
            c.pc.log_rho1_pc_limit = parse_fortran_f64(val, key)?;
        }
        "logrho2_pc_limit" => {
            c.pc.log_rho2_pc_limit = parse_fortran_f64(val, key)?;
        }
        "pc_use_gamma_limit_instead_of_t" => {
            c.pc.pc_use_gamma_limit_instead_of_t =
                parse_fortran_bool(val, key)?;
        }
        "logt1_pc_limit" => {
            c.pc.log_t1_pc_limit = parse_fortran_f64(val, key)?;
        }
        "logt2_pc_limit" => {
            c.pc.log_t2_pc_limit = parse_fortran_f64(val, key)?;
        }
        "log_gamma_e_all_helm" => {
            c.pc.log_gamma_e_all_helm = parse_fortran_f64(val, key)?;
        }
        "log_gamma_e_all_pc" => {
            c.pc.log_gamma_e_all_pc = parse_fortran_f64(val, key)?;
        }
        "pc_gamma_start_crystal" => {
            c.pc.pc_gamma_start_crystal = parse_fortran_f64(val, key)?;
        }
        "pc_gamma_full_crystal" => {
            c.pc.pc_gamma_full_crystal = parse_fortran_f64(val, key)?;
        }
        "use_skye" => c.use_skye = parse_fortran_bool(val, key)?,
        "skye_use_ion_offsets" => {
            c.skye.skye_use_ion_offsets = parse_fortran_bool(val, key)?;
        }
        "mass_fraction_limit_for_skye" => {
            c.skye.mass_fraction_limit_for_skye = parse_fortran_f64(val, key)?;
        }
        "skye_min_gamma_for_solid" => {
            c.skye.skye_min_gamma_for_solid = parse_fortran_f64(val, key)?;
        }
        "skye_max_gamma_for_liquid" => {
            c.skye.skye_max_gamma_for_liquid = parse_fortran_f64(val, key)?;
        }
        "skye_solid_mixing_rule" => {
            let txt = parse_fortran_str(val);
            c.skye.skye_solid_mixing_rule = match txt.trim() {
                "Ogata" => SkyeSolidMixingRule::Ogata,
                "PC" => SkyeSolidMixingRule::Pc,
                other => {
                    return Err(EosError::InvalidState {
                        context: "eos_ctrls_io",
                        detail: format!(
                            "invalid Skye_solid_mixing_rule {other:?}"
                        ),
                    });
                }
            };
        }
        "use_simple_skye_blends" => {
            c.skye.use_simple_skye_blends = parse_fortran_bool(val, key)?;
        }
        "logrho_min_for_any_skye" => {
            c.skye.log_rho_min_for_any_skye = parse_fortran_f64(val, key)?;
        }
        "logrho_min_for_all_skye" => {
            c.skye.log_rho_min_for_all_skye = parse_fortran_f64(val, key)?;
        }
        "logt_min_for_any_skye" => {
            c.skye.log_t_min_for_any_skye = parse_fortran_f64(val, key)?;
        }
        "logt_min_for_all_skye" => {
            c.skye.log_t_min_for_all_skye = parse_fortran_f64(val, key)?;
        }
        "include_radiation" => {
            let v = parse_fortran_bool(val, key)?;
            c.helm.include_radiation = v;
            c.pc.include_radiation = v;
            c.cms.include_radiation = v;
        }
        "include_elec_pos" => {
            c.helm.include_elec_pos = parse_fortran_bool(val, key)?;
        }
        "eosdt_use_linear_interp_for_x" => {
            let v = parse_fortran_bool(val, key)?;
            c.free_eos.use_linear_interp_for_x = v;
            c.opal_scvh.use_linear_interp_for_x = v;
        }
        "eosdt_use_linear_interp_to_helm" => {
            c.eosdt_use_linear_interp_to_helm = parse_fortran_bool(val, key)?;
        }
        "eosdt_file_prefix" => s.eosdt_file_prefix = parse_fortran_str(val),
        "okay_to_convert_ierr_to_skip" => {
            c.okay_to_convert_ierr_to_skip = parse_fortran_bool(val, key)?;
        }
        "tiny_fuzz" => {
            let v = parse_fortran_f64(val, key)?;
            c.free_eos.tiny_fuzz = v;
            c.opal_scvh.tiny_fuzz = v;
        }
        "use_other_eos_component" => {
            s.use_other_eos_component = parse_fortran_bool(val, key)?;
        }
        "use_other_eos_results" => {
            s.use_other_eos_results = parse_fortran_bool(val, key)?;
        }
        "dbg" => s.dbg = parse_fortran_bool(val, key)?,
        "logt_lo" => s.log_t_lo = parse_fortran_f64(val, key)?,
        "logt_hi" => s.log_t_hi = parse_fortran_f64(val, key)?,
        "logrho_lo" => s.log_rho_lo = parse_fortran_f64(val, key)?,
        "logrho_hi" => s.log_rho_hi = parse_fortran_f64(val, key)?,
        "x_lo" => s.x_lo = parse_fortran_f64(val, key)?,
        "x_hi" => s.x_hi = parse_fortran_f64(val, key)?,
        "z_lo" => s.z_lo = parse_fortran_f64(val, key)?,
        "z_hi" => s.z_hi = parse_fortran_f64(val, key)?,
        "read_extra_eos_inlist" => {
            let v = parse_fortran_bool(val, key)?;
            if all {
                buf.read_extra_eos_inlist.fill(v);
            } else if let Some(idx) = idx_opt {
                if idx < MAX_EXTRA_EOS_INLISTS {
                    buf.read_extra_eos_inlist[idx] = v;
                }
            }
        }
        "extra_eos_inlist_name" => {
            let v = parse_fortran_str(val);
            if all {
                buf.extra_eos_inlist_name.fill(v);
            } else if let Some(idx) = idx_opt {
                if idx < MAX_EXTRA_EOS_INLISTS {
                    buf.extra_eos_inlist_name[idx] = v;
                }
            }
        }
        "eos_ctrl" => {
            let v = parse_fortran_f64(val, key)?;
            if all {
                c.eos_ctrl.fill(v);
            } else if let Some(idx) = idx_opt {
                if idx < 10 {
                    c.eos_ctrl[idx] = v;
                }
            }
        }
        "eos_integer_ctrl" => {
            let v = val.trim().parse::<i64>().map_err(|_| {
                EosError::InvalidState {
                    context: "eos_ctrls_io",
                    detail: format!("invalid integer {val:?} for {key}"),
                }
            })?;
            if all {
                c.eos_integer_ctrl.fill(v);
            } else if let Some(idx) = idx_opt {
                if idx < 10 {
                    c.eos_integer_ctrl[idx] = v;
                }
            }
        }
        "eos_logical_ctrl" => {
            let v = parse_fortran_bool(val, key)?;
            if all {
                c.eos_logical_ctrl.fill(v);
            } else if let Some(idx) = idx_opt {
                if idx < 10 {
                    c.eos_logical_ctrl[idx] = v;
                }
            }
        }
        "eos_character_ctrl" => {
            let v = parse_fortran_str(val);
            if all {
                s.eos_character_ctrl.fill(v);
            } else if let Some(idx) = idx_opt {
                if idx < 10 {
                    s.eos_character_ctrl[idx] = v;
                }
            }
        }
        _ => {
            return Err(EosError::InvalidState {
                context: "eos_ctrls_io",
                detail: format!("unknown &eos namelist item {key:?}"),
            });
        }
    }
    Ok(())
}

fn strip_fortran_comment(line: &str) -> &str {
    let mut quote: Option<char> = None;
    for (idx, ch) in line.char_indices() {
        match quote {
            Some(q) if ch == q => quote = None,
            None if ch == '\'' || ch == '"' => quote = Some(ch),
            None if ch == '!' => return &line[..idx],
            Some(_) | None => {}
        }
    }
    line
}

fn parse_eos_namelist_text(
    text: &str,
    buf: &mut EosNamelistBuffer,
) -> Result<bool, EosError> {
    let mut in_eos = false;
    let mut found_eos = false;
    for raw_line in text.lines() {
        let clean = strip_fortran_comment(raw_line).trim();
        if clean.is_empty() {
            continue;
        }
        if !in_eos {
            let lower = clean.to_ascii_lowercase();
            if lower.starts_with("&eos")
                && (lower.len() == 4
                    || !lower.as_bytes()[4].is_ascii_alphanumeric())
            {
                in_eos = true;
                found_eos = true;
                let rest = clean[4..].trim();
                if let Some(body) = rest.strip_suffix('/') {
                    parse_eos_statements(body, buf)?;
                    in_eos = false;
                } else if !rest.is_empty() {
                    parse_eos_statements(rest, buf)?;
                }
            }
            continue;
        }
        if let Some(before) = clean.strip_suffix('/') {
            if !before.trim().is_empty() {
                parse_eos_statements(before, buf)?;
            }
            in_eos = false;
        } else if clean == "/" {
            in_eos = false;
        } else {
            parse_eos_statements(clean, buf)?;
        }
    }
    Ok(found_eos)
}

fn parse_eos_statements(
    body: &str,
    buf: &mut EosNamelistBuffer,
) -> Result<(), EosError> {
    let mut parts = Vec::new();
    let mut start = 0;
    let mut quote: Option<char> = None;
    for (idx, ch) in body.char_indices() {
        match quote {
            Some(q) if ch == q => quote = None,
            None if ch == '\'' || ch == '"' => quote = Some(ch),
            None if ch == ',' => {
                parts.push(&body[start..idx]);
                start = idx + 1;
            }
            Some(_) | None => {}
        }
    }
    if start < body.len() {
        parts.push(&body[start..]);
    }
    for stmt in parts {
        let t = stmt.trim();
        if t.is_empty() {
            continue;
        }
        let Some((lhs, rhs)) = t.split_once('=') else {
            return Err(EosError::InvalidState {
                context: "eos_ctrls_io",
                detail: format!("malformed namelist assignment {t:?}"),
            });
        };
        apply_kv(buf, lhs.trim(), rhs.trim())?;
    }
    Ok(())
}

/// Applies a single `name = val` namelist assignment onto `rq`
/// (`eos/private/eos_ctrls_io.f90:673-694`).
///
/// # Errors
/// Returns [`EosError::InvalidState`] if parsing or applying the assignment fails.
pub fn set_eos_controls(
    rq: &mut EosControlsState,
    name: &str,
    val: &str,
) -> Result<(), EosError> {
    let mut buf = EosNamelistBuffer::default();
    set_controls_for_writing(rq, &mut buf);
    let tmp = format!("&eos {}={} /", name.trim(), val.trim());
    let _ = parse_eos_namelist_text(&tmp, &mut buf)?;
    buf.state.validate_bundled_table_controls()?;
    store_controls(rq, &buf);
    Ok(())
}

/// Recursively reads `&eos` namelist overrides from `filename`, honoring
/// `read_extra_eos_inlist` / `extra_eos_inlist_name` up to nesting `level < 10`
/// (`eos/private/eos_ctrls_io.f90:287-357`).
///
/// # Errors
/// Returns [`EosError::InvalidState`] when `level >= 10`, namelist syntax is
/// invalid, or `eosDT_file_prefix` / `suffix_for_FreeEOS_Z` selects unbundled
/// tables, or [`EosError::TableIo`] when a nested (`level > 1`) inlist cannot
/// be opened.
pub fn read_controls_file(
    rq: &mut EosControlsState,
    filename: &Path,
    level: usize,
) -> Result<(), EosError> {
    let mut buf = EosNamelistBuffer::default();
    set_controls_for_writing(rq, &mut buf);
    read_controls_file_with_buf(&mut buf, filename, level)?;
    buf.state.validate_bundled_table_controls()?;
    store_controls(rq, &buf);
    Ok(())
}

fn read_controls_file_with_buf(
    buf: &mut EosNamelistBuffer,
    filename: &Path,
    level: usize,
) -> Result<(), EosError> {
    if level >= 10 {
        return Err(EosError::InvalidState {
            context: "read_controls_file",
            detail: String::from(
                "too many levels of nested extra controls inlist files",
            ),
        });
    }
    let name_str = filename.to_string_lossy();
    if name_str.trim().is_empty() {
        return Ok(());
    }
    match fs::read_to_string(filename) {
        Ok(text) => {
            let found = parse_eos_namelist_text(&text, buf)?;
            if !found {
                return Ok(());
            }
        }
        Err(err) => {
            if level == 1 {
                return Ok(());
            }
            return Err(EosError::TableIo {
                context: "read_controls_file",
                detail: format!(
                    "Failed to open eos namelist file {}: {err}",
                    filename.display()
                ),
            });
        }
    }

    for i in 0..MAX_EXTRA_EOS_INLISTS {
        let read_extra = buf.read_extra_eos_inlist[i];
        buf.read_extra_eos_inlist[i] = false;
        let extra = std::mem::replace(
            &mut buf.extra_eos_inlist_name[i],
            String::from("undefined"),
        );
        if read_extra {
            read_controls_file_with_buf(buf, Path::new(&extra), level + 1)?;
        }
    }
    Ok(())
}

/// Loads default EOS controls, reads `inlist`, updates `gamma_e_all_helm`, and
/// checks `FreeEOS_XZ_struct.zs[14] == 1.0`
/// (`eos/private/eos_ctrls_io.f90:268-284`).
///
/// # Errors
/// Propagates [`read_controls_file`] failures or returns
/// [`EosError::InvalidState`] if `FreeEOS_XZ_struct` endpoint metallicity is not
/// `1.0`.
pub fn read_namelist(
    def: &EosDefState,
    inlist: &Path,
) -> Result<EosControlsState, EosError> {
    let mut rq = EosControlsState::default();
    read_controls_file(&mut rq, inlist, 1)?;
    rq.gamma_e_all_helm = exp10(rq.config.pc.log_gamma_e_all_helm);
    if def.free_eos_xz_struct.zs.get(FREEEOS_NUM_ZS - 1).copied() != Some(1.0) {
        return Err(EosError::InvalidState {
            context: "read_namelist",
            detail: String::from(
                "expect FreeEOS_XZ_struct% Zs(num_FreeEOS_Zs) == 1d0",
            ),
        });
    }
    Ok(rq)
}

#[cfg(test)]
mod tests {
    use super::{
        get_eos_controls, read_controls_file, read_namelist,
        set_default_controls, set_eos_controls, store_controls, write_namelist,
        EosControlsState, EosNamelistBuffer,
    };
    use crate::eos_def_init::eos_def_init;
    use std::path::Path;

    #[test]
    fn smoke_eos_ctrls_io_roundtrip() {
        let def = eos_def_init();
        let mut rq = read_namelist(&def, Path::new("")).unwrap();
        assert!((rq.gamma_e_all_helm - spyres_math::exp10(-1.8)).abs() < 1e-12);

        let mut buf = EosNamelistBuffer::default();
        buf.state.config.use_pc = true;
        buf.state.use_other_eos_component = true;
        buf.state.eosdt_file_prefix = String::from("custom_eos");
        buf.state.eos_character_ctrl[2] = String::from("tag");
        buf.state.dbg = true;
        buf.state.log_t_lo = 3.5;
        store_controls(&mut rq, &buf);
        assert!(rq.config.use_pc);
        assert!(rq.use_other_eos_component);
        assert_eq!(rq.eosdt_file_prefix, "custom_eos");
        assert_eq!(rq.eos_character_ctrl[2], "tag");
        assert!(rq.dbg);
        assert_eq!(rq.log_t_lo, 3.5);

        set_default_controls(&mut buf);
        store_controls(&mut rq, &buf);
        assert!(!rq.config.use_pc);
        assert!(!rq.use_other_eos_component);
        assert_eq!(rq.eosdt_file_prefix, "mesa");
        assert!(!rq.dbg);
        assert_eq!(rq.log_t_lo, -1.0e99);

        set_eos_controls(&mut rq, "use_PC", ".true.").unwrap();
        assert!(rq.config.use_pc);
        let val = get_eos_controls(&rq, "use_PC").unwrap();
        assert_eq!(val, "T");

        let tmp = std::env::temp_dir().join("spyres_eos_ctrls_smoke.nml");
        write_namelist(&rq, &tmp).unwrap();
        let mut reloaded = EosControlsState::default();
        read_controls_file(&mut reloaded, &tmp, 1).unwrap();
        assert!(reloaded.config.use_pc);
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn reject_custom_eosdt_prefix_and_freeeos_suffix_overrides() {
        let def = eos_def_init();
        let mut rq = EosControlsState::default();

        let err_prefix =
            set_eos_controls(&mut rq, "eosDT_file_prefix", "'custom'")
                .expect_err("custom eosDT_file_prefix must fail");
        assert!(err_prefix.to_string().contains("eosDT_file_prefix"));
        assert_eq!(rq.eosdt_file_prefix, "mesa");

        let err_suffix_low =
            set_eos_controls(&mut rq, "suffix_for_FreeEOS_Z(1)", "'_ALT'")
                .expect_err("custom low-Z suffix must fail");
        assert!(err_suffix_low.to_string().contains("suffix_for_FreeEOS_Z"));
        assert_eq!(rq.suffix_for_free_eos_z[0], "");

        let err_suffix_co =
            set_eos_controls(&mut rq, "suffix_for_FreeEOS_Z(13)", "''")
                .expect_err("clearing _CO suffix must fail");
        assert!(err_suffix_co.to_string().contains("suffix_for_FreeEOS_Z"));
        assert_eq!(rq.suffix_for_free_eos_z[12], "_CO");

        let bad_inlist =
            std::env::temp_dir().join("spyres_eos_bad_prefix_override.nml");
        std::fs::write(
            &bad_inlist,
            "&eos\n  eosDT_file_prefix = 'other_tables'\n/\n",
        )
        .expect("write bad inlist");
        let err_read = read_namelist(&def, &bad_inlist)
            .expect_err("read_namelist with custom prefix must fail");
        assert!(err_read.to_string().contains("eosDT_file_prefix"));
        let err_file = read_controls_file(&mut rq, &bad_inlist, 1)
            .expect_err("read_controls_file with custom prefix must fail");
        assert!(err_file.to_string().contains("eosDT_file_prefix"));
        let _ = std::fs::remove_file(&bad_inlist);
    }
}
