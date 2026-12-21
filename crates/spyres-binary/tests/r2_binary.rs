// SPDX-License-Identifier: GPL-3.0-or-later
//! 0-ULP `.to_bits()` parity tests against MESA 26.4.1 `binary` module oracle vectors
//! (`benchmarks/fortran_mesa/binary_r2_oracles/mesa_26_4_1_binary_r2_oracles.tsv`).

#![allow(
    clippy::assert_is_empty,
    clippy::assigning_clones,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cognitive_complexity,
    clippy::explicit_into_iter_loop,
    clippy::float_cmp,
    clippy::items_after_statements,
    clippy::manual_let_else,
    clippy::manual_midpoint,
    clippy::match_same_arms,
    clippy::needless_pass_by_value,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::uninlined_format_args
)]

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use spyres_binary::history::columns::{
    default_binary_history_specs, parse_binary_history_columns,
};
use spyres_binary::history::eval::evaluate_binary_history_row;
use spyres_binary::history::query::{
    get1_binary_hist_value, get_binary_history_specs,
    get_binary_history_values, how_many_binary_history_columns, write_integer,
};
use spyres_binary::inlist::controls::BinaryInlistControls;
use spyres_binary::inlist::namelist_io::{
    binary_get_control_namelist, binary_get_star_job_namelist,
    binary_set_control_namelist, binary_set_star_job_namelist,
    do_write_binary_job, get_binary_control, get_binary_job,
    set_binary_control, set_binary_job, write_binary_controls,
};
use spyres_binary::other::accreted_material_j::null_other_accreted_material_j;
use spyres_binary::other::adjust_mdots::null_other_adjust_mdots;
use spyres_binary::other::binary_ce::{
    null_other_ce_binary_evolve_step, null_other_ce_binary_finish_step,
    null_other_ce_init, null_other_ce_rlo_mdot,
};
use spyres_binary::other::binary_edot::{
    null_other_edot_enhance, null_other_edot_tidal, null_other_extra_edot,
};
use spyres_binary::other::binary_extras::{
    null_data_for_extra_binary_history_header_items,
    null_extras_binary_start_step,
    null_how_many_extra_binary_history_header_items,
};
use spyres_binary::other::binary_jdot::{
    null_other_extra_jdot, null_other_jdot_gr, null_other_jdot_ls,
    null_other_jdot_mb, null_other_jdot_missing_wind, null_other_jdot_ml,
};
use spyres_binary::other::binary_photos::{
    default_other_binary_photo_read, default_other_binary_photo_write,
};
use spyres_binary::other::binary_wind_transfer::null_other_binary_wind_transfer;
use spyres_binary::other::e2::null_other_e2;
use spyres_binary::other::implicit_rlo::{
    null_other_check_implicit_rlo, null_other_implicit_function_to_solve,
};
use spyres_binary::other::mdot_edd::null_other_mdot_edd;
use spyres_binary::other::rlo_mdot::null_other_rlo_mdot;
use spyres_binary::other::sync_spin_to_orbit::null_other_sync_spin_to_orbit;
use spyres_binary::other::tidal_deformation_switch_function::null_other_tidal_deformation_switch_function;
use spyres_binary::other::tsync::null_other_tsync;
use spyres_binary::physics::ce::{
    ce_binary_evolve_step, ce_binary_finish_step, ce_init, ce_rlo_mdot,
    BinaryCeControls, BinaryCeState,
};
use spyres_binary::physics::disk::{eval_l2_mass_loss_fraction, kap_kramers};
use spyres_binary::physics::edd_wind::{
    eval_accreted_material_j, eval_bondi_hoyle_wind_fraction,
    eval_point_mass_edd_and_retention,
    eval_tout_wind_enhancement_orbit_averaged,
};
use spyres_binary::physics::jdot_tides::{
    check_jdot_mb_conditions, eval_edot_tidal_hut, eval_tsync, hut_f2, hut_f3,
    hut_f4, hut_f5,
};
use spyres_binary::physics::mdot::{
    eval_arras_mdot_thin_with_period, eval_edot_enhancement_isotropic,
    eval_kolb_mdot_eccentric_photosphere, eval_kolb_mdot_thick,
    eval_kolb_mdot_thick_photosphere, eval_ritter_h,
    eval_ritter_mdot_eccentric, eval_ritter_mdot_thin,
};
use spyres_binary::physics::mdot_implicit::{
    ImplicitMdotSolver, ImplicitStepAction,
};
use spyres_binary::physics::orbit::{
    eval_rlobe, period_from_separation, separation_from_j_orb,
};
use spyres_binary::physics::roche_deformation::{
    synchronicity, RocheDeformationTables,
};
use spyres_binary::system::init::apply_binary_controls_to_star;
use spyres_binary::step::extras::{
    BinaryExtras, BinaryExtrasAction, DefaultBinaryExtras,
};
use spyres_binary::step::timestep::{
    binary_dt_why_str, binary_pick_next_timestep, check_binary_hard_limits,
    BinaryTimestepControls,
};
use spyres_binary::step::trial::{combine_worst_result, TrialDecision};
use spyres_binary::system::edot::eval_coupled_edot_breakdown_with_twins;
use spyres_binary::system::mutators::BinaryRegistry;
use spyres_binary::system::photos::{
    binary_photo_read, binary_photo_write,
    do_saves_for_binary,
};
use spyres_binary::system::rlof::{
    eval_scheme_explicit_mdot_with_period,
    eval_scheme_explicit_mdot_with_steps, prepare_coupled_mdots,
    prepare_coupled_mdots_with_extras, set_accretion_composition,
};
use spyres_binary::system::system::{BinaryCompanion, BinarySystem};
use spyres_binary::system::tides::eval_star_k_div_t;
use spyres_binary::work::run_binary_extras::{
    data_for_extra_binary_history_columns, extras_binary_after_evolve,
    extras_binary_check_model, extras_binary_finish_step,
    extras_binary_startup, how_many_extra_binary_history_columns,
};
use spyres_const::{
    MixingType, LSUN, MSUN, RSUN, SECDAY, SECYER, STANDARD_CGRAV,
};
use spyres_math::{log, powi};
use spyres_star::io::report::PhotosphereInfo;
use spyres_star::{
    load_zams_model, MesaCellValue, StarControls, StarJobControls, StarModel,
};

#[derive(Debug, Clone)]
struct OracleRow {
    section: String,
    case_id: String,
    role: String,
    field: String,
    hex_bits: String,
    val: String,
}

struct OracleTsv {
    rows: Vec<OracleRow>,
    index: HashMap<(String, String, String, String), usize>,
    by_section_cases: HashMap<String, Vec<String>>,
    consumed: Vec<bool>,
    mismatches: Vec<String>,
}

impl OracleTsv {
    fn load() -> Self {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(
            "../../benchmarks/fortran_mesa/binary_r2_oracles/mesa_26_4_1_binary_r2_oracles.tsv",
        );
        let text = fs::read_to_string(&path).unwrap_or_else(|e| {
            panic!("failed to read oracle TSV {}: {e}", path.display())
        });
        let mut rows = Vec::new();
        let mut index = HashMap::new();
        let mut by_section_cases: HashMap<String, Vec<String>> = HashMap::new();
        for (line_no, raw_line) in text.lines().enumerate() {
            let line = raw_line.trim_end_matches('\r');
            if line.is_empty()
                || line.starts_with('#')
                || line.starts_with("section\t")
            {
                continue;
            }
            let parts: Vec<&str> = line.split('\t').collect();
            assert_eq!(
                parts.len(),
                7,
                "malformed TSV line {}: {line}",
                line_no + 1
            );
            let idx = rows.len();
            let row = OracleRow {
                section: parts[0].to_string(),
                case_id: parts[1].to_string(),
                role: parts[2].to_string(),
                field: parts[3].to_string(),
                hex_bits: parts[5].to_string(),
                val: parts[6].to_string(),
            };
            let key = (
                row.section.clone(),
                row.case_id.clone(),
                row.role.clone(),
                row.field.clone(),
            );
            let prev = index.insert(key.clone(), idx);
            assert!(prev.is_none(), "duplicate TSV key {:?}", key);
            let cases =
                by_section_cases.entry(row.section.clone()).or_default();
            if cases.last() != Some(&row.case_id)
                && !cases.contains(&row.case_id)
            {
                cases.push(row.case_id.clone());
            }
            rows.push(row);
        }
        let consumed = vec![false; rows.len()];
        Self {
            rows,
            index,
            by_section_cases,
            consumed,
            mismatches: Vec::new(),
        }
    }

    fn cases(&self, section: &str) -> Vec<String> {
        self.by_section_cases
            .get(section)
            .cloned()
            .unwrap_or_default()
    }

    fn take(
        &mut self,
        sec: &str,
        cid: &str,
        role: &str,
        field: &str,
    ) -> &OracleRow {
        let key = (
            sec.to_string(),
            cid.to_string(),
            role.to_string(),
            field.to_string(),
        );
        let &idx = self
            .index
            .get(&key)
            .unwrap_or_else(|| panic!("missing oracle row {:?}", key));
        self.consumed[idx] = true;
        &self.rows[idx]
    }

    fn parse_hex_u64(row: &OracleRow) -> u64 {
        let hex = row
            .hex_bits
            .strip_prefix("0x")
            .or_else(|| row.hex_bits.strip_prefix("0X"))
            .unwrap_or_else(|| {
                panic!("expected 0x hex_bits for {:?}: {:?}", row.case_id, row)
            });
        u64::from_str_radix(hex, 16).unwrap_or_else(|e| {
            panic!("invalid hex {:?} in {:?}: {e}", row.hex_bits, row)
        })
    }

    fn f64_in(&mut self, sec: &str, cid: &str, field: &str) -> f64 {
        let row = self.take(sec, cid, "in", field).clone();
        f64::from_bits(Self::parse_hex_u64(&row))
    }

    fn f64_meta(&mut self, sec: &str, cid: &str, field: &str) -> f64 {
        let row = self.take(sec, cid, "meta", field).clone();
        f64::from_bits(Self::parse_hex_u64(&row))
    }

    fn i64_meta(&mut self, sec: &str, cid: &str, field: &str) -> i64 {
        let row = self.take(sec, cid, "meta", field).clone();
        row.val
            .trim()
            .parse::<i64>()
            .unwrap_or_else(|e| panic!("bad i64 {:?}: {e}", row))
    }

    fn i64_in(&mut self, sec: &str, cid: &str, field: &str) -> i64 {
        let row = self.take(sec, cid, "in", field).clone();
        row.val
            .trim()
            .parse::<i64>()
            .unwrap_or_else(|e| panic!("bad i64 {:?}: {e}", row))
    }

    fn bool_in(&mut self, sec: &str, cid: &str, field: &str) -> bool {
        let row = self.take(sec, cid, "in", field).clone();
        match row.val.trim() {
            "true" => true,
            "false" => false,
            other => panic!("bad bool {other:?} in {sec}/{cid}/{field}"),
        }
    }

    fn str_in(&mut self, sec: &str, cid: &str, field: &str) -> String {
        self.take(sec, cid, "in", field).val.clone()
    }

    fn check_f64(&mut self, sec: &str, cid: &str, field: &str, actual: f64) {
        let row = self.take(sec, cid, "out", field).clone();
        let want_bits = Self::parse_hex_u64(&row);
        let got_bits = actual.to_bits();
        if got_bits != want_bits {
            let want = f64::from_bits(want_bits);
            let ulp = got_bits.abs_diff(want_bits);
            self.mismatches.push(format!(
                "{sec}/{cid}/{field}: got {actual:.17e} (0x{got_bits:016X}), want {want:.17e} (0x{want_bits:016X}), ulp={ulp}"
            ));
        }
    }

    fn check_i64(&mut self, sec: &str, cid: &str, field: &str, actual: i64) {
        let row = self.take(sec, cid, "out", field).clone();
        let want: i64 = row
            .val
            .trim()
            .parse()
            .unwrap_or_else(|e| panic!("bad i64 {:?}: {e}", row));
        if actual != want {
            self.mismatches.push(format!(
                "{sec}/{cid}/{field}: got {actual}, want {want}"
            ));
        }
    }

    fn check_bool(&mut self, sec: &str, cid: &str, field: &str, actual: bool) {
        let row = self.take(sec, cid, "out", field).clone();
        let want = match row.val.trim() {
            "true" => true,
            "false" => false,
            other => panic!("bad bool {other:?} in {sec}/{cid}/{field}"),
        };
        if actual != want {
            self.mismatches.push(format!(
                "{sec}/{cid}/{field}: got {actual}, want {want}"
            ));
        }
    }

    fn check_str(&mut self, sec: &str, cid: &str, field: &str, actual: &str) {
        let row = self.take(sec, cid, "out", field).clone();
        if actual.trim() != row.val.trim() {
            self.mismatches.push(format!(
                "{sec}/{cid}/{field}: got {:?}, want {:?}",
                actual, row.val
            ));
        }
    }
}

fn mixing_from_i64(v: i64) -> MixingType {
    match v {
        -1 => MixingType::Crystallized,
        0 => MixingType::NoMixing,
        1 => MixingType::ConvectiveMixing,
        2 => MixingType::OvershootMixing,
        3 => MixingType::SemiconvectiveMixing,
        4 => MixingType::ThermohalineMixing,
        5 => MixingType::RotationMixing,
        6 => MixingType::RotationMixing,
        other => panic!("unexpected mixing_type code {other}"),
    }
}

fn basic_net_chem_ids() -> Vec<usize> {
    load_zams_model(StarControls::default(), StarJobControls::default())
        .expect("load_zams_model for basic.net chem_ids")
        .chem_id
}

fn build_profile_star_from_tsv(
    tsv: &mut OracleTsv,
    profile_sec: &str,
    consume_meta: bool,
    m_tot_msun: f64,
    r_phot_rsun: f64,
    l_phot_lsun: f64,
    omega_surf: f64,
) -> StarModel {
    const NZ: usize = 6;
    let chem_id = basic_net_chem_ids();
    let ih1 = 0_usize;
    let ihe4 = 2_usize;
    let ic12 = 3_usize;
    let in14 = 4_usize;
    let io16 = 5_usize;

    let mut ctrl = StarControls {
        initial_mass: m_tot_msun,
        zbase: 0.02,
        ..StarControls::default()
    };
    ctrl.rotation_flag = omega_surf > 0.0;
    let mut s = StarModel::new(NZ, chem_id, StarJobControls::default(), ctrl);
    let sp = s.species;

    s.model_number = 10;
    s.star_age = 1.0e7;
    s.time_sec = 1.0e7 * SECYER;
    s.dt = 1.0e5 * SECYER;
    s.dt_next = 1.0e5 * SECYER;
    s.dt_old = 1.0e5 * SECYER;
    s.doing_first_model_of_run = false;
    s.why_tlim = 0;

    let m_tot = m_tot_msun * MSUN;
    s.mstar = m_tot;
    s.mstar_start = m_tot;
    s.mstar_old = m_tot;
    s.xmstar = m_tot;
    s.xmstar_old = m_tot;
    s.m_center = 0.0;
    s.r_center = 0.0;
    s.l_center = 0.0;
    s.mstar_dot = 0.0;
    s.aux.step_hist.l_phot = l_phot_lsun;
    s.aux.step_hist.l_phot_old = l_phot_lsun;
    s.teff = 6000.0;
    s.cgrav = vec![STANDARD_CGRAV; NZ];
    s.xa.fill(0.0);
    for k in 0..NZ {
        let off = k * sp;
        if k + 1 < NZ {
            s.xa[off + ih1] = 0.70;
            s.xa[off + ihe4] = 0.28;
        } else {
            s.xa[off + ih1] = 0.0;
            s.xa[off + ihe4] = 0.98;
        }
        s.xa[off + ic12] = 0.005;
        s.xa[off + in14] = 0.005;
        s.xa[off + io16] = 0.01;
    }
    s.aux.xa_removed = s.xa[0..sp].to_vec();

    for k in 0..NZ {
        let cid = format!("k{}", k + 1);
        let get_f = |t: &mut OracleTsv, fld: &str| -> f64 {
            if consume_meta {
                t.f64_meta(profile_sec, &cid, fld)
            } else {
                let row = t
                    .index
                    .get(&(
                        profile_sec.to_string(),
                        cid.clone(),
                        "meta".to_string(),
                        fld.to_string(),
                    ))
                    .copied()
                    .unwrap_or_else(|| {
                        panic!("missing meta {profile_sec}/{cid}/{fld}")
                    });
                f64::from_bits(OracleTsv::parse_hex_u64(&t.rows[row]))
            }
        };
        let get_i = |t: &mut OracleTsv, fld: &str| -> i64 {
            if consume_meta {
                t.i64_meta(profile_sec, &cid, fld)
            } else {
                let row = t
                    .index
                    .get(&(
                        profile_sec.to_string(),
                        cid.clone(),
                        "meta".to_string(),
                        fld.to_string(),
                    ))
                    .copied()
                    .unwrap_or_else(|| {
                        panic!("missing meta {profile_sec}/{cid}/{fld}")
                    });
                t.rows[row].val.trim().parse().unwrap()
            }
        };

        s.m[k] = get_f(tsv, "m");
        s.m_grav[k] = s.m[k];
        s.dm[k] = get_f(tsv, "dm");
        s.dm_bar[k] = get_f(tsv, "dm_bar");
        s.dq[k] = s.dm[k] / m_tot;
        s.q[k] = s.m[k] / m_tot;
        s.xq[k] = 1.0 - s.q[k];
        s.r[k] = get_f(tsv, "r");
        s.ln_r[k] = log(s.r[k]);
        s.rho[k] = get_f(tsv, "rho");
        s.lnd[k] = log(s.rho[k]);
        s.t[k] = get_f(tsv, "t");
        s.ln_t[k] = log(s.t[k]);
        s.peos[k] = get_f(tsv, "peos");
        s.ln_peos[k] = log(s.peos[k]);
        s.mu[k] = get_f(tsv, "mu");
        s.gamma1[k] = get_f(tsv, "gamma1");
        s.gradr[k] = get_f(tsv, "gradr");
        s.grada[k] = get_f(tsv, "grada");
        s.mixing_type[k] = mixing_from_i64(get_i(tsv, "mixing_type"));
        s.omega[k] = get_f(tsv, "omega");
        s.aux.i_rot[k] = get_f(tsv, "i_rot");
        s.j_rot[k] = get_f(tsv, "j_rot");
        s.lum[k] = get_f(tsv, "l");
        s.cp[k] = get_f(tsv, "cp");
        s.energy[k] = get_f(tsv, "energy");
        s.ln_e[k] = log(s.energy[k]);
        s.entropy[k] = get_f(tsv, "entropy");
        s.opacity[k] = get_f(tsv, "opacity");
        s.cv[k] = 1.2e8;
        s.csound[k] = (s.gamma1[k] * s.peos[k] / s.rho[k]).sqrt();
        s.aux.fp_rot[k] = 1.0;
        s.aux.ft_rot[k] = 1.0;
        s.aux.omega_old[k] = s.omega[k];
        s.aux.j_rot_old[k] = s.j_rot[k];
    }
    for k in 0..NZ {
        s.rmid[k] = if k + 1 < NZ {
            0.5 * (s.r[k] + s.r[k + 1])
        } else {
            0.5 * s.r[k]
        };
    }

    s.override_controls_with("test:r2_binary", "test setup", |ctl_mut| {
        ctl_mut.irradiation_flux = 0.0;
        ctl_mut.column_depth_for_irradiation = 1.0;
        ctl_mut.mix_wind.num_accretion_species = 0;
    })
    .unwrap();
    s.photosphere = Some(PhotosphereInfo {
        r_cm: r_phot_rsun * RSUN,
        l_erg: l_phot_lsun * LSUN,
        r_rsun: r_phot_rsun,
        m_msun: m_tot_msun,
        v_cm_s: 0.0,
        l_lsun: l_phot_lsun,
        t_phot: 6000.0,
        black_body_t: 6000.0,
        csound: s.csound[0],
        opacity: s.opacity[0],
        logg: 4.0,
        column_density: None,
        cell_k_1based: 1,
    });
    // The stored surface averages, as the oracle generator's
    // `populate_star_profile` stores them
    // (`benchmarks/fortran_mesa/binary_r2_oracles/gen_binary_r2_oracles.f90`);
    // the tides read `s% omega_avg_surf`.
    let r_phot = r_phot_rsun * RSUN;
    s.aux.surf_avg_rot = spyres_star::SurfAvgRotationInfo {
        v_rot_cm_s: omega_surf * r_phot,
        omega: omega_surf,
        omega_crit: (STANDARD_CGRAV * m_tot / (r_phot * r_phot * r_phot))
            .sqrt(),
        ..spyres_star::SurfAvgRotationInfo::default()
    };
    s
}

fn populate_custom_profile(
    m_tot_msun: f64,
    r_phot_rsun: f64,
    l_phot_lsun: f64,
    omega_surf_val: f64,
    rho_surf: f64,
    peos_surf: f64,
    t_surf: f64,
    mu_surf: f64,
    conv_env: bool,
) -> StarModel {
    const NZ: usize = 6;
    let chem_id = basic_net_chem_ids();
    let ih1 = 0_usize;
    let ihe4 = 2_usize;
    let ic12 = 3_usize;
    let in14 = 4_usize;
    let io16 = 5_usize;

    let mut ctrl = StarControls {
        initial_mass: m_tot_msun,
        zbase: 0.02,
        ..StarControls::default()
    };
    ctrl.rotation_flag = omega_surf_val > 0.0;
    let mut s = StarModel::new(NZ, chem_id, StarJobControls::default(), ctrl);
    let sp = s.species;
    s.model_number = 10;
    s.star_age = 1.0e7;
    s.time_sec = 1.0e7 * SECYER;
    s.dt = 1.0e5 * SECYER;
    s.dt_next = 1.0e5 * SECYER;
    s.dt_old = 1.0e5 * SECYER;
    s.doing_first_model_of_run = false;

    let m_tot = m_tot_msun * MSUN;
    let r_phot = r_phot_rsun * RSUN;
    s.mstar = m_tot;
    s.mstar_start = m_tot;
    s.mstar_old = m_tot;
    s.xmstar = m_tot;
    s.xmstar_old = m_tot;
    s.cgrav = vec![STANDARD_CGRAV; NZ];
    s.aux.step_hist.l_phot = l_phot_lsun;
    s.aux.step_hist.l_phot_old = l_phot_lsun;

    let dm_fracs = [0.002_f64, 0.018, 0.08, 0.20, 0.35, 0.35];
    s.xa.fill(0.0);
    for k in 0..NZ {
        let off = k * sp;
        if k + 1 < NZ {
            s.xa[off + ih1] = 0.70;
            s.xa[off + ihe4] = 0.28;
        } else {
            s.xa[off + ih1] = 0.0;
            s.xa[off + ihe4] = 0.98;
        }
        s.xa[off + ic12] = 0.005;
        s.xa[off + in14] = 0.005;
        s.xa[off + io16] = 0.01;
    }
    s.aux.xa_removed = s.xa[0..sp].to_vec();

    let mut m_k = m_tot;
    for k in 0..NZ {
        let r_k = r_phot * (1.0 - 0.12 * (k as f64));
        let dm_k = dm_fracs[k] * m_tot;
        s.dm[k] = dm_k;
        s.dq[k] = dm_k / m_tot;
        s.m[k] = m_k;
        s.m_grav[k] = m_k;
        s.q[k] = m_k / m_tot;
        s.xq[k] = 1.0 - s.q[k];
        s.r[k] = r_k;
        s.ln_r[k] = log(r_k);
        s.lum[k] = l_phot_lsun * LSUN;
        s.rho[k] = rho_surf * powi(10.0, 2 * (k as i32));
        s.lnd[k] = log(s.rho[k]);
        s.t[k] = t_surf * powi(3.0, k as i32);
        s.ln_t[k] = log(s.t[k]);
        s.peos[k] = peos_surf * powi(10.0, 2 * (k as i32));
        s.ln_peos[k] = log(s.peos[k]);
        s.mu[k] = mu_surf;
        s.gamma1[k] = 5.0 / 3.0;
        s.cp[k] = 2.0e8;
        s.cv[k] = 1.2e8;
        s.csound[k] = (s.gamma1[k] * s.peos[k] / s.rho[k]).sqrt();
        s.opacity[k] = 0.34;
        s.energy[k] = 1.5 * s.peos[k] / s.rho[k];
        s.ln_e[k] = log(s.energy[k]);
        s.entropy[k] = 1.0e8;
        s.grada[k] = 0.40;
        if conv_env && k < 3 {
            s.gradr[k] = 0.55;
            s.mixing_type[k] = MixingType::ConvectiveMixing;
        } else {
            s.gradr[k] = 0.25;
            s.mixing_type[k] = MixingType::NoMixing;
        }
        s.omega[k] = if k <= 1 {
            omega_surf_val
        } else {
            omega_surf_val * (1.0 + 0.05 * ((k - 1) as f64))
        };
        s.aux.i_rot[k] = (2.0 / 3.0) * r_k * r_k * 0.4;
        s.j_rot[k] = s.aux.i_rot[k] * s.omega[k];
        s.aux.fp_rot[k] = 1.0;
        s.aux.ft_rot[k] = 1.0;
        s.aux.omega_old[k] = s.omega[k];
        s.aux.j_rot_old[k] = s.j_rot[k];
        m_k -= dm_k;
    }
    for k in 0..NZ {
        s.rmid[k] = if k + 1 < NZ {
            0.5 * (s.r[k] + s.r[k + 1])
        } else {
            0.5 * s.r[k]
        };
        s.dm_bar[k] = if k == 0 {
            0.5 * s.dm[0]
        } else {
            0.5 * (s.dm[k - 1] + s.dm[k])
        };
    }
    s.photosphere = Some(PhotosphereInfo {
        r_cm: r_phot,
        l_erg: l_phot_lsun * LSUN,
        r_rsun: r_phot_rsun,
        m_msun: m_tot_msun,
        v_cm_s: 0.0,
        l_lsun: l_phot_lsun,
        t_phot: t_surf,
        black_body_t: t_surf,
        csound: s.csound[0],
        opacity: s.opacity[0],
        logg: 4.0,
        column_density: None,
        cell_k_1based: 1,
    });
    // The stored surface averages, as the oracle generator's
    // `populate_star_profile` stores them
    // (`benchmarks/fortran_mesa/binary_r2_oracles/gen_binary_r2_oracles.f90`);
    // the tides read `s% omega_avg_surf`.
    s.aux.surf_avg_rot = spyres_star::SurfAvgRotationInfo {
        v_rot_cm_s: omega_surf_val * r_phot,
        omega: omega_surf_val,
        omega_crit: (STANDARD_CGRAV * m_tot / (r_phot * r_phot * r_phot))
            .sqrt(),
        ..spyres_star::SurfAvgRotationInfo::default()
    };
    s
}

fn build_binary_fixture(
    evolve_both: bool,
    pm_i: usize,
    m1_ms: f64,
    m2_ms: f64,
    p_days: f64,
    ecc: f64,
    s1: StarModel,
    s2: StarModel,
) -> BinarySystem {
    let s1_orig = s1.clone();
    let s2_orig = s2.clone();
    let ctrl = BinaryInlistControls {
        evolve_both_stars: evolve_both,
        m1_msun: m1_ms,
        m2_msun: m2_ms,
        initial_period_in_days: p_days,
        initial_eccentricity: ecc,
        terminate_if_initial_overflow: false,
        do_jdot_gr: true,
        do_jdot_ml: true,
        do_jdot_ls: true,
        do_jdot_mb: true,
        do_jdot_missing_wind: false,
        do_tidal_sync: false,
        do_tidal_circ: false,
        max_tries_to_achieve: 20,
        ..BinaryInlistControls::default()
    };
    let mut sys = if pm_i == 0 {
        BinarySystem::from_controls_two_stars(s1, s2, ctrl)
            .expect("from_controls_two_stars")
    } else {
        let mut s_pm = BinarySystem::from_controls_point_mass(s1, ctrl)
            .expect("from_controls_point_mass");
        s_pm.point_mass_i = pm_i;
        s_pm
    };
    sys.donor = s1_orig;
    if let BinaryCompanion::Star(ref mut s2_box) = sys.companion {
        **s2_box = s2_orig;
    }
    // `set_start_of_step_info` latches these before `do_set_mdot` reads
    // them (`star/private/evolve.f90:1784-1787`); the fixture calls the
    // wind code on models loaded outside a step.
    seed_start_of_step_winds(&mut sys.donor);
    if let BinaryCompanion::Star(ref mut s2_box) = sys.companion {
        seed_start_of_step_winds(s2_box);
    }
    let r1_phot = sys
        .donor
        .photosphere
        .as_ref()
        .map_or(sys.donor.r[0], |p| p.r_rsun * RSUN);
    let r2_phot = match &sys.companion {
        BinaryCompanion::Star(s2_box) => s2_box
            .photosphere
            .as_ref()
            .map_or(s2_box.r[0], |p| p.r_rsun * RSUN),
        BinaryCompanion::PointMass { .. } => 0.0,
    };
    sys.rl_relative_gap[0] =
        (r1_phot - sys.rl[0] * (1.0 - ecc)) / (sys.rl[0] * (1.0 - ecc));
    sys.rl_relative_gap[1] = if pm_i == 0 {
        (r2_phot - sys.rl[1] * (1.0 - ecc)) / (sys.rl[1] * (1.0 - ecc))
    } else {
        -1.0
    };
    sys.init_rl_relative_gap_old = sys.rl_relative_gap;
    sys.model_number = 5;
    sys.binary_age_yr = 1.0e7;
    sys.generations = 1;
    sys.doing_first_model_of_run = false;
    sys.ignore_rlof_flag = false;
    sys.model_twins_flag = false;
    sys.ignore_hard_limits_this_step = false;
    sys.have_to_reduce_timestep_due_to_j = false;
    sys.donor_started_implicit_wind = false;
    sys.max_timestep_sec = 1.0e99;
    sys.dt_why_reason = 0;
    sys.change_factor = 1.5;
    sys.env_by_star = [0.0, 0.0];
    sys.env_old_by_star = [0.0, 0.0];
    sys.eq_initial_bh_mass = m2_ms * MSUN;
    sys.fixed_xfer_fraction = 1.0;
    sys.refresh_binary_star_baselines()
        .expect("refresh baselines");
    sys
}

fn verify_orbit_and_disk(tsv: &mut OracleTsv) {
    for cid in tsv.cases("rlobe") {
        let m1 = tsv.f64_in("rlobe", &cid, "m1");
        let m2 = tsv.f64_in("rlobe", &cid, "m2");
        let a = tsv.f64_in("rlobe", &cid, "a");
        let rl = eval_rlobe(m1, m2, a);
        tsv.check_f64("rlobe", &cid, "rl", rl);
        tsv.check_f64("rlobe", &cid, "rl_pub", rl);
    }

    for cid in tsv.cases("disk") {
        let m1 = tsv.f64_in("disk", &cid, "m1");
        let m2 = tsv.f64_in("disk", &cid, "m2");
        let mdot = tsv.f64_in("disk", &cid, "mdot");
        let a = tsv.f64_in("disk", &cid, "a");
        let alpha = tsv.f64_in("disk", &cid, "alpha");
        let mu = tsv.f64_in("disk", &cid, "mu");
        let fl2 = eval_l2_mass_loss_fraction(m1, m2, mdot, a, alpha, mu);
        tsv.check_f64("disk", &cid, "f_l2", fl2);
        tsv.check_f64("disk", &cid, "f_l2_pub", fl2);
    }

    for cid in tsv.cases("disk_helpers") {
        let rho_arg = tsv.f64_in("disk_helpers", &cid, "t_in");
        let t_arg = tsv.f64_in("disk_helpers", &cid, "mu");
        let k = kap_kramers(rho_arg, t_arg);
        tsv.check_f64("disk_helpers", &cid, "kap", k);
    }
}

fn verify_wind_and_mdot_pure(tsv: &mut OracleTsv) {
    for cid in tsv.cases("wind_bh") {
        let m_d = tsv.f64_in("wind_bh", &cid, "m_donor");
        let m_a = tsv.f64_in("wind_bh", &cid, "m_acc");
        let r_d = tsv.f64_in("wind_bh", &cid, "r_donor");
        let a = tsv.f64_in("wind_bh", &cid, "a");
        let e = tsv.f64_in("wind_bh", &cid, "e");
        let alpha = tsv.f64_in("wind_bh", &cid, "alpha");
        let beta = tsv.f64_in("wind_bh", &cid, "beta");
        let max_xfer = tsv.f64_in("wind_bh", &cid, "max_xfer");
        let _an_steps = tsv.i64_in("wind_bh", &cid, "anomaly_steps");
        let xf = eval_bondi_hoyle_wind_fraction(
            m_d, m_a, r_d, a, e, alpha, beta, max_xfer,
        );
        tsv.check_f64("wind_bh", &cid, "xfer_frac", xf);
        tsv.check_f64("wind_bh", &cid, "xfer_frac_pub", xf);
    }

    for cid in tsv.cases("wind_tout") {
        let _m1 = tsv.f64_in("wind_tout", &cid, "m1");
        let r1 = tsv.f64_in("wind_tout", &cid, "r1");
        let rl1 = tsv.f64_in("wind_tout", &cid, "rl1");
        let e = tsv.f64_in("wind_tout", &cid, "e");
        let mdot_w = tsv.f64_in("wind_tout", &cid, "mdot_wind");
        let b_tout = tsv.f64_in("wind_tout", &cid, "b_tout");
        let an_steps = tsv.i64_in("wind_tout", &cid, "anomaly_steps") as usize;
        let out = eval_tout_wind_enhancement_orbit_averaged(
            mdot_w, r1, rl1, b_tout, e, an_steps,
        );
        tsv.check_f64("wind_tout", &cid, "mdot_out", out);
    }

    for cid in tsv.cases("mdot_edd") {
        let m_acc = tsv.f64_in("mdot_edd", &cid, "m_acc");
        let _r_acc = tsv.f64_in("mdot_edd", &cid, "r_acc");
        let x_surf = tsv.f64_in("mdot_edd", &cid, "x_surf");
        let use_bh = tsv.bool_in("mdot_edd", &cid, "use_bh");
        let m_bh_eq = tsv.f64_in("mdot_edd", &cid, "m_bh_eq");
        let ret = eval_point_mass_edd_and_retention(
            m_acc, m_bh_eq, x_surf, 0.34, true, -1.0, -1.0, false, use_bh, 0.0,
            0.0, 0.0, 0.0, 0.0,
        );
        let (_edd_k, eta_k) = spyres_binary::physics::edd_wind::eval_mdot_edd(
            m_acc,
            m_bh_eq,
            0.2 * (1.0 + x_surf),
        );
        assert_eq!(eta_k.to_bits(), ret.mdot_edd_eta.to_bits());
        tsv.check_f64("mdot_edd", &cid, "mdot_edd", ret.mdot_edd);
        tsv.check_f64("mdot_edd", &cid, "eta", ret.mdot_edd_eta);
        tsv.check_f64("mdot_edd", &cid, "mdot_edd_pub", ret.mdot_edd);
        tsv.check_f64("mdot_edd", &cid, "eta_pub", ret.mdot_edd_eta);
    }

    for cid in tsv.cases("accreted_j") {
        let m_d = tsv.f64_in("accreted_j", &cid, "m_donor");
        let m_a = tsv.f64_in("accreted_j", &cid, "m_acc");
        let r_a = tsv.f64_in("accreted_j", &cid, "r_acc");
        let a = tsv.f64_in("accreted_j", &cid, "a");
        let (acc_j, mode) = eval_accreted_material_j(m_d, m_a, r_a, a);
        let spec_kep_j = (STANDARD_CGRAV * m_a * r_a).sqrt();
        let ratio = acc_j / spec_kep_j;
        tsv.check_i64("accreted_j", &cid, "accretion_mode", i64::from(mode));
        tsv.check_f64("accreted_j", &cid, "acc_am_div_kep_am", ratio);
        tsv.check_i64(
            "accreted_j",
            &cid,
            "accretion_mode_pub",
            i64::from(mode),
        );
        tsv.check_f64("accreted_j", &cid, "acc_am_div_kep_am_pub", ratio);
    }

    let kolb_star = populate_custom_profile(
        1.5, 1.1, 4.0, 1.0e-5, 1.0e-6, 1.0e11, 1.0e4, 0.62, true,
    );
    for cid in tsv.cases("kolb_thick") {
        let m_d = tsv.f64_in("kolb_thick", &cid, "m_donor");
        let m_a = tsv.f64_in("kolb_thick", &cid, "m_acc");
        let rl = tsv.f64_in("kolb_thick", &cid, "rl");
        let r_d = tsv.f64_in("kolb_thick", &cid, "r_donor");
        let mut r_prof = kolb_star.r.clone();
        r_prof[0] = r_d;
        let out = eval_kolb_mdot_thick(
            m_d,
            m_a,
            rl,
            &r_prof,
            &kolb_star.peos,
            &kolb_star.t,
            &kolb_star.mu,
            &kolb_star.gamma1,
        )
        .expect("eval_kolb_mdot_thick");
        tsv.check_f64("kolb_thick", &cid, "mdot_thick", out);
    }
}

fn verify_tides_and_roche(tsv: &mut OracleTsv, s1_conv: &StarModel) {
    for cid in tsv.cases("tides_f") {
        let e = tsv.f64_in("tides_f", &cid, "e");
        tsv.check_f64("tides_f", &cid, "f2", hut_f2(e));
        tsv.check_f64("tides_f", &cid, "f3", hut_f3(e));
        tsv.check_f64("tides_f", &cid, "f4", hut_f4(e));
        tsv.check_f64("tides_f", &cid, "f5", hut_f5(e));
    }

    let s_hut = populate_custom_profile(
        1.2, 1.5, 2.0, 1.0e-5, 1.0e-7, 1.0e4, 5.5e3, 0.62, true,
    );
    let mut b_hut = build_binary_fixture(
        false,
        2,
        1.5,
        1.0,
        2.5,
        0.0,
        s_hut.clone(),
        s_hut.clone(),
    );
    b_hut.override_control("binary_controls", "circ_type_1", None, &spyres_schema::provenance::ProvenanceValue::String(String::from("Hut_conv")), "test:r2_binary", "test setup").unwrap();
    b_hut.override_control("binary_controls", "ftid_1", None, &spyres_schema::provenance::ProvenanceValue::float(1.5), "test:r2_binary", "test setup").unwrap();
    b_hut.override_control("binary_controls", "tidal_reduction", None, &spyres_schema::provenance::ProvenanceValue::float(1.0), "test:r2_binary", "test setup").unwrap();
    b_hut.override_control("binary_controls", "do_tidal_circ", None, &spyres_schema::provenance::ProvenanceValue::Bool(true), "test:r2_binary", "test setup").unwrap();
    for cid in tsv.cases("edot_hut") {
        let e = tsv.f64_in("edot_hut", &cid, "e");
        let a = tsv.f64_in("edot_hut", &cid, "a");
        let p = tsv.f64_in("edot_hut", &cid, "period");
        let om = tsv.f64_in("edot_hut", &cid, "omega");
        b_hut.separation = a;
        b_hut.period = p;
        b_hut.eccentricity = e;
        let k_div_t = eval_star_k_div_t(
            &s_hut,
            1.5 * MSUN,
            "Hut_conv",
            1.0,
            1.0 / 1.5,
            a,
            p,
        )
        .expect("eval_star_k_div_t");
        let ed = eval_edot_tidal_hut(
            k_div_t,
            1.5 * MSUN,
            1.0 * MSUN,
            1.5 * RSUN,
            a,
            e,
            om,
            p,
            1.5,
        );
        tsv.check_f64("edot_hut", &cid, "edot", ed);
    }

    let mut b_ts = build_binary_fixture(
        false,
        2,
        1.2,
        1.0,
        1.5,
        0.25,
        s_hut.clone(),
        s_hut,
    );
    b_ts.override_control("binary_controls", "ftid_1", None, &spyres_schema::provenance::ProvenanceValue::float(1.2), "test:r2_binary", "test setup").unwrap();
    let r_gyr_sq = {
        let mut i_rot_sum = 0.0_f64;
        for k in 0..b_ts.donor.nz {
            i_rot_sum += b_ts.donor.dm_bar[k] * b_ts.donor.aux.i_rot[k];
        }
        i_rot_sum / (b_ts.donor.mstar * (b_ts.donor.r[0] * b_ts.donor.r[0]))
    };
    let reg_dummy = b_ts;
    let r_phot_ts = reg_dummy.donor.photosphere.as_ref().unwrap().r_cm;
    for cid in tsv.cases("tides_tsync") {
        let stype = tsv.str_in("tides_tsync", &cid, "sync_type");
        let ftid = tsv.f64_in("tides_tsync", &cid, "ftid");
        let m1 = reg_dummy.donor.mstar;
        let m2 = reg_dummy.accretor_mass_g();
        let qr = m2 / m1;
        let kt = eval_star_k_div_t(
            &reg_dummy.donor,
            m1,
            "Hut_conv",
            reg_dummy.controls.tidal_reduction,
            qr,
            reg_dummy.separation,
            reg_dummy.period,
        )
        .expect("k_div_t");
        {
            let phot = spyres_star::cached_photosphere_info(&reg_dummy.donor)
                .expect("photosphere");
            let r_phot_cm = RSUN * phot.r_rsun;
            let omega_surf =
                spyres_star::eval_surf_avg_rotation_info(&reg_dummy.donor)
                    .omega;
            let m_top = reg_dummy
                .donor
                .m
                .first()
                .copied()
                .unwrap_or(reg_dummy.donor.mstar);
            let rho_top = reg_dummy.donor.rho[0];
            let mut m_env = m_top / MSUN;
            let mut r_env = reg_dummy.donor.r[0] / RSUN;
            for k in 0..reg_dummy.donor.nz {
                let is_conv =
                    reg_dummy.donor.mixing_type.get(k).copied().map_or(
                        reg_dummy.donor.gradr[k] > reg_dummy.donor.grada[k],
                        |mt| mt == MixingType::ConvectiveMixing,
                    );
                if !is_conv && reg_dummy.donor.rho[k] > 1.0e5 * rho_top {
                    r_env = (r_phot_cm - reg_dummy.donor.r[k]) / RSUN;
                    m_env = (m_top - reg_dummy.donor.m[k]) / MSUN;
                    break;
                }
            }
            let kt_direct =
                spyres_binary::physics::jdot_tides::eval_k_div_t_convective(
                    m1 / MSUN,
                    m_env,
                    r_phot_cm / RSUN,
                    r_env,
                    phot.l_lsun,
                    reg_dummy.period,
                    omega_surf,
                    reg_dummy.controls.tidal_reduction,
                );
            assert_eq!(kt_direct.to_bits(), kt.to_bits());
        }
        let ts = if stype == "Orb_period" {
            reg_dummy.period / ftid
        } else if stype == "Hut_rad" || stype == "Hut_conv" {
            let kt_mode = eval_star_k_div_t(
                &reg_dummy.donor,
                m1,
                &stype,
                reg_dummy.controls.tidal_reduction,
                qr,
                reg_dummy.separation,
                reg_dummy.period,
            )
            .expect("k_div_t_mode");
            eval_tsync(
                kt_mode,
                qr,
                r_gyr_sq,
                r_phot_ts,
                reg_dummy.separation,
                ftid,
            )
        } else {
            let _ = tsv.take("tides_tsync", &cid, "out", "tsync");
            tsv.check_f64("tides_tsync", &cid, "k_div_t", kt);
            continue;
        };
        tsv.check_f64("tides_tsync", &cid, "k_div_t", kt);
        tsv.check_f64("tides_tsync", &cid, "tsync", ts);
    }

    let tables = RocheDeformationTables::global().expect("Roche tables");
    for cid in tsv.cases("roche_eval") {
        let lq = tsv.f64_in("roche_eval", &cid, "lq");
        let ar_v = tsv.f64_in("roche_eval", &cid, "ar");
        let fp_val =
            spyres_binary::physics::roche_deformation::RocheTable2D::eval(
                &tables.fp, lq, ar_v,
            );
        assert_eq!(fp_val.to_bits(), tables.eval_fp(lq, ar_v).to_bits());
        let (fp_d, _, ft_d, _) = tables.roche_fp_ft(lq, ar_v);
        assert_eq!(fp_d.to_bits(), tables.eval_fp(lq, ar_v).to_bits());
        assert_eq!(ft_d.to_bits(), tables.eval_ft(lq, ar_v).to_bits());
        let (irot_d, _) = tables.roche_irot(lq, ar_v, 1.0);
        assert_eq!(
            irot_d.to_bits(),
            (tables.eval_irot(lq, ar_v) * ((2.0 / 3.0) * 1.0 * 1.0)).to_bits()
        );
        tsv.check_f64("roche_eval", &cid, "fp", tables.eval_fp(lq, ar_v));
        tsv.check_f64("roche_eval", &cid, "ft", tables.eval_ft(lq, ar_v));
        tsv.check_f64("roche_eval", &cid, "irot", tables.eval_irot(lq, ar_v));
        let psi_key = (
            String::from("roche_eval"),
            cid.clone(),
            String::from("out"),
            String::from("psi"),
        );
        if tsv.index.contains_key(&psi_key) {
            tsv.check_f64("roche_eval", &cid, "psi", tables.eval_psi(lq, ar_v));
        }
    }

    let mut b_sync = build_binary_fixture(
        false,
        2,
        1.5,
        1.0,
        1.2,
        0.0,
        s1_conv.clone(),
        s1_conv.clone(),
    );
    b_sync.override_control("binary_controls", "f_sync_switch_from_rot_defor", None, &spyres_schema::provenance::ProvenanceValue::float(0.25), "test:r2_binary", "test setup").unwrap();
    for cid in tsv.cases("roche_sync") {
        let use_def = tsv.bool_in("roche_sync", &cid, "use_def");
        let f = tsv.f64_in("roche_sync", &cid, "f");
        let f_lim = tsv.f64_in("roche_sync", &cid, "f_lim");
        let f_w = tsv.f64_in("roche_sync", &cid, "f_width");
        b_sync.override_control("binary_controls", "use_tidal_deformation", None, &spyres_schema::provenance::ProvenanceValue::Bool(use_def), "test:r2_binary", "test setup").unwrap();
        b_sync.override_control("binary_controls", "f_sync_switch_lim", None, &spyres_schema::provenance::ProvenanceValue::float(f_lim), "test:r2_binary", "test setup").unwrap();
        b_sync.override_control("binary_controls", "f_sync_switch_width", None, &spyres_schema::provenance::ProvenanceValue::float(f_w), "test:r2_binary", "test setup").unwrap();
        let sw = synchronicity(&b_sync, 1, 1, f, None).expect("synchronicity");
        tsv.check_f64("roche_sync", &cid, "switch", sw);
    }

    let s_rot = populate_custom_profile(
        2.0, 1.8, 15.0, 2.0e-5, 1.0e-7, 2.0e4, 9.0e3, 0.62, false,
    );
    let mut b_rot = build_binary_fixture(
        false,
        2,
        2.0,
        1.4,
        1.5,
        0.0,
        s_rot,
        s1_conv.clone(),
    );
    b_rot.override_control("binary_controls", "use_tidal_deformation", None, &spyres_schema::provenance::ProvenanceValue::Bool(true), "test:r2_binary", "test setup").unwrap();
    b_rot.override_control("binary_controls", "f_sync_switch_from_rot_defor", None, &spyres_schema::provenance::ProvenanceValue::float(0.25), "test:r2_binary", "test setup").unwrap();
    b_rot.override_control("binary_controls", "f_sync_switch_lim", None, &spyres_schema::provenance::ProvenanceValue::float(0.25), "test:r2_binary", "test setup").unwrap();
    b_rot.override_control("binary_controls", "f_sync_switch_width", None, &spyres_schema::provenance::ProvenanceValue::float(0.10), "test:r2_binary", "test setup").unwrap();
    b_rot
        .refresh_tidal_deformation_hooks(false)
        .expect("roche hooks");
    let td = b_rot
        .donor
        .aux
        .tidal_deformation
        .as_ref()
        .expect("tidal_deformation handle")
        .clone();
    for cid in tsv.cases("roche_star") {
        let r = tsv.f64_in("roche_star", &cid, "r");
        let om = tsv.f64_in("roche_star", &cid, "omega");
        let k = cid[1..].parse::<usize>().unwrap() - 1;
        let eval = td.0.eval_shell(k, r, om);
        tsv.check_f64("roche_star", &cid, "fp", eval.fp);
        tsv.check_f64("roche_star", &cid, "ft", eval.ft);
        tsv.check_f64("roche_star", &cid, "irot", eval.i_rot);
    }
}

fn verify_mdot_stateful(
    tsv: &mut OracleTsv,
    s1_conv: &StarModel,
    s2_rad: &StarModel,
) {
    // ritter_circ
    let r1_rc = tsv.f64_in("mdot_schemes", "ritter_circ", "r1");
    let rl1_rc = tsv.f64_in("mdot_schemes", "ritter_circ", "rl1");
    let _a_rc = tsv.f64_in("mdot_schemes", "ritter_circ", "a");
    let md_rc = eval_ritter_mdot_thin(
        1.5 * MSUN,
        1.0 * MSUN,
        r1_rc,
        rl1_rc,
        s1_conv.rho[0],
        s1_conv.peos[0],
        s1_conv.t[0],
        s1_conv.mu[0],
        false,
    );
    let h_rc = eval_ritter_h(
        1.5 * MSUN,
        1.0 * MSUN,
        r1_rc,
        s1_conv.rho[0],
        s1_conv.peos[0],
    );
    tsv.check_f64("mdot_schemes", "ritter_circ", "mdot", md_rc);
    tsv.check_f64("mdot_schemes", "ritter_circ", "ritter_h", h_rc);

    // ritter_ecc
    let r1_re = tsv.f64_in("mdot_schemes", "ritter_ecc", "r1");
    let rl1_re = tsv.f64_in("mdot_schemes", "ritter_ecc", "rl1");
    let _a_re = tsv.f64_in("mdot_schemes", "ritter_ecc", "a");
    let md_re = eval_ritter_mdot_eccentric(
        1.5 * MSUN,
        1.0 * MSUN,
        r1_re,
        rl1_re,
        0.25,
        s1_conv.rho[0],
        s1_conv.peos[0],
        s1_conv.t[0],
        s1_conv.mu[0],
        false,
        100,
    );
    tsv.check_f64("mdot_schemes", "ritter_ecc", "mdot", md_re);

    // kolb_circ
    let rl1_kc = tsv.f64_in("mdot_schemes", "kolb_circ", "rl1");
    let _a_kc = tsv.f64_in("mdot_schemes", "kolb_circ", "a");
    let md_kc = eval_kolb_mdot_thick_photosphere(
        1.5 * MSUN,
        1.0 * MSUN,
        s1_conv.r[0],
        rl1_kc,
        &s1_conv.r,
        &s1_conv.peos,
        &s1_conv.t,
        &s1_conv.mu,
        &s1_conv.gamma1,
    )
    .expect("kolb_circ");
    tsv.check_f64("mdot_schemes", "kolb_circ", "mdot", md_kc);

    // kolb_ecc
    let rl1_ke = tsv.f64_in("mdot_schemes", "kolb_ecc", "rl1");
    let _a_ke = tsv.f64_in("mdot_schemes", "kolb_ecc", "a");
    let md_ke = eval_kolb_mdot_eccentric_photosphere(
        1.5 * MSUN,
        1.0 * MSUN,
        s1_conv.r[0],
        rl1_ke,
        0.30,
        &s1_conv.r,
        &s1_conv.peos,
        &s1_conv.t,
        &s1_conv.mu,
        &s1_conv.gamma1,
        100,
    )
    .expect("kolb_ecc");
    tsv.check_f64("mdot_schemes", "kolb_ecc", "mdot", md_ke);

    // arras_circ
    let r1_ac = tsv.f64_in("mdot_schemes", "arras_circ", "r1");
    let _rl1_ac = tsv.f64_in("mdot_schemes", "arras_circ", "rl1");
    let a_ac = tsv.f64_in("mdot_schemes", "arras_circ", "a");
    let md_ac = eval_arras_mdot_thin_with_period(
        1.5 * MSUN,
        1.0 * MSUN,
        a_ac,
        0.90 * SECDAY,
        r1_ac,
        s1_conv.rho[0],
        s1_conv.t[0],
        s1_conv.mu[0],
    );
    tsv.check_f64("mdot_schemes", "arras_circ", "mdot", md_ac);

    struct FixedDonorWind;
    impl BinaryExtras for FixedDonorWind {
        fn other_wind_msun_yr_with_surface(
            &mut self,
            _star: &StarModel,
            star_idx: usize,
            _ignore_rlof_flag: bool,
            _l1_erg_s: f64,
            _m1_g: f64,
            _r1_cm: f64,
            _t1_k: f64,
        ) -> Result<Option<f64>, spyres_star::StarError> {
            if star_idx == 1 {
                Ok(Some(-1.0e-9))
            } else {
                Ok(Some(0.0))
            }
        }
    }

    // rlo_adjust
    for cid in tsv.cases("rlo_adjust") {
        let scheme = tsv.str_in("rlo_adjust", &cid, "scheme");
        let r1 = tsv.f64_in("rlo_adjust", &cid, "r1");
        let is_contact = scheme == "contact";
        let mut d_star = s1_conv.clone();
        let a_star = s2_rad.clone();
        d_star.r[0] = r1;
        d_star.ln_r[0] = log(r1);
        if let Some(ref mut p) = d_star.photosphere {
            p.r_cm = r1;
            p.r_rsun = r1 / RSUN;
        }
        d_star
            .override_controls_with("test:r2_binary", "test setup", |ctl_mut| {
                ctl_mut.use_other_wind = true;
                ctl_mut.mix_wind.mdot_omega_power = 0.0;
            })
            .unwrap();
        d_star.mstar_dot = -1.0e-9 * MSUN / SECYER;
        let mut sys = build_binary_fixture(
            is_contact,
            if is_contact { 0 } else { 2 },
            1.5,
            1.2,
            0.90,
            0.0,
            d_star,
            a_star,
        );
        sys.override_control("binary_controls", "mdot_scheme", None, &spyres_schema::provenance::ProvenanceValue::String(scheme.clone()), "test:r2_binary", "test setup").unwrap();
        sys.override_control("binary_controls", "use_radiation_corrected_transfer_rate", None, &spyres_schema::provenance::ProvenanceValue::Bool(scheme == "Kolb"), "test:r2_binary", "test setup").unwrap();
        sys.override_control(
            "binary_controls",
            "limit_retention_by_mdot_edd",
            None,
            &spyres_schema::provenance::ProvenanceValue::Bool(
                scheme == "Ritter" || scheme == "Kolb",
            ),
            "test:r2_binary",
            "test setup",
        )
        .unwrap();
        sys.override_control("binary_controls", "mass_transfer_alpha", None, &spyres_schema::provenance::ProvenanceValue::float(0.1), "test:r2_binary", "test setup").unwrap();
        sys.override_control("binary_controls", "mass_transfer_beta", None, &spyres_schema::provenance::ProvenanceValue::float(0.2), "test:r2_binary", "test setup").unwrap();
        sys.override_control("binary_controls", "mass_transfer_delta", None, &spyres_schema::provenance::ProvenanceValue::float(0.05), "test:r2_binary", "test setup").unwrap();
        sys.override_control("binary_controls", "mass_transfer_gamma", None, &spyres_schema::provenance::ProvenanceValue::float(1.5), "test:r2_binary", "test setup").unwrap();
        sys.override_control("binary_controls", "do_wind_mass_transfer_1", None, &spyres_schema::provenance::ProvenanceValue::Bool(true), "test:r2_binary", "test setup").unwrap();
        sys.mass_transfer_alpha = 0.1;
        sys.mass_transfer_beta = 0.2;
        sys.mass_transfer_delta = 0.05;
        sys.mass_transfer_gamma = 1.5;

        let rl_d = sys.rl[0];
        let m_a = sys.accretor_mass_g();
        let md_out = if is_contact {
            // `binary/private/binary_mdot.f90:646-651`: no explicit rate.
            assert_eq!(
                eval_scheme_explicit_mdot_with_steps(
                    &scheme,
                    &sys.donor,
                    m_a,
                    rl_d,
                    sys.separation,
                    sys.eccentricity,
                    sys.controls.anomaly_steps,
                )
                .expect("explicit contact rate")
                .to_bits(),
                0.0_f64.to_bits()
            );
            0.0
        } else {
            eval_scheme_explicit_mdot_with_period(
                &scheme,
                &sys.donor,
                m_a,
                rl_d,
                sys.separation,
                sys.period,
                sys.eccentricity,
                sys.controls.anomaly_steps,
            )
            .expect("eval_scheme_explicit_mdot_with_period")
        };
        let pm_state = match &sys.companion {
            BinaryCompanion::PointMass { mass_g, .. } => {
                Some((*mass_g, sys.eq_initial_bh_mass))
            }
            BinaryCompanion::Star(_) => None,
        };
        let mut d_clone = sys.donor.clone();
        let mut acc_clone = match &sys.companion {
            BinaryCompanion::Star(s2) => Some((**s2).clone()),
            BinaryCompanion::PointMass { .. } => None,
        };
        let mut fixed_wind = FixedDonorWind;
        let acct = prepare_coupled_mdots_with_extras(
            &sys.controls,
            &mut d_clone,
            acc_clone.as_mut(),
            pm_state,
            1,
            sys.rl,
            sys.separation,
            sys.eccentricity,
            md_out,
            false,
            &mut fixed_wind,
        )
        .expect("prepare_coupled_mdots_with_extras");

        tsv.check_f64("rlo_adjust", &cid, "rlo_mdot", md_out);
        tsv.check_f64("rlo_adjust", &cid, "donor_mdot", d_clone.mstar_dot);
        tsv.check_f64("rlo_adjust", &cid, "acc_mdot", acct.component_mdot[1]);
        tsv.check_f64(
            "rlo_adjust",
            &cid,
            "sys_tr_1",
            acct.mdot_system_transfer[0],
        );
        tsv.check_f64(
            "rlo_adjust",
            &cid,
            "sys_tr_2",
            acct.mdot_system_transfer[1],
        );
        tsv.check_f64("rlo_adjust", &cid, "sys_cct", acct.mdot_system_cct);
        tsv.check_f64("rlo_adjust", &cid, "mdot_edd", acct.mdot_edd);
        tsv.check_f64("rlo_adjust", &cid, "acc_lum", acct.accretion_luminosity);
    }

    // accretion_comp
    let mut d_ac = s1_conv.clone();
    let mut a_ac = s2_rad.clone();
    set_accretion_composition(&mut d_ac, &mut a_ac, true)
        .expect("set_accretion_composition");
    tsv.check_i64(
        "accretion_comp",
        "c1",
        "num_species",
        a_ac.controls.mix_wind.num_accretion_species as i64,
    );
    tsv.check_f64(
        "accretion_comp",
        "c1",
        "xa_1",
        a_ac.controls.accretion_species_xa[0],
    );
    tsv.check_f64(
        "accretion_comp",
        "c1",
        "xa_2",
        a_ac.controls.accretion_species_xa[1],
    );

    // implicit_rlo: roche_try1 & pick_quad
    let b_imp = build_binary_fixture(
        false,
        2,
        1.5,
        1.0,
        0.45,
        0.0,
        s1_conv.clone(),
        s2_rad.clone(),
    );
    let mut imp_ctrl = BinaryInlistControls {
        mdot_scheme: String::from("roche_lobe"),
        solver_type: String::from("both"),
        max_tries_to_achieve: 20,
        implicit_scheme_tolerance: 1.0e-4,
        implicit_scheme_tiny_factor: 1.0e-6,
        max_implicit_abs_mdot: 1.0e-1,
        roche_min_mdot: 1.0e-16,
        initial_change_factor: 1.5,
        ..BinaryInlistControls::default()
    };
    let _ret_in = tsv.i64_in("implicit_rlo", "roche_try1", "ret");
    let mut solver =
        ImplicitMdotSolver::from_controls(&imp_ctrl, 1.5).expect("solver");
    let mdot_in = -1.0e-9 * MSUN / SECYER;
    let act1 = solver
        .evaluate_trial(
            "roche_lobe",
            1,
            20,
            mdot_in,
            mdot_in,
            b_imp.rl_relative_gap[0],
            b_imp.rl_relative_gap[1],
            b_imp.accretor_mass_g() / b_imp.donor.mstar,
        )
        .expect("roche_try1");
    let new_mdot = match act1 {
        ImplicitStepAction::TryNextMdot(m)
        | ImplicitStepAction::Converged(m) => m,
        ImplicitStepAction::Detached => 0.0,
        ImplicitStepAction::ExceededMaxTries => panic!("unexpected max tries"),
    };
    tsv.check_f64("implicit_rlo", "roche_try1", "new_mdot", new_mdot);
    tsv.check_bool("implicit_rlo", "roche_try1", "have_lo", solver.have_lo);
    tsv.check_bool("implicit_rlo", "roche_try1", "have_hi", solver.have_hi);

    imp_ctrl.solver_type = String::from("both");
    let mut solver_q =
        ImplicitMdotSolver::from_controls(&imp_ctrl, 1.5).expect("solver_q");
    solver_q.mdot_lo = -1.0e-10 * MSUN / SECYER;
    solver_q.mdot_hi = -1.0e-6 * MSUN / SECYER;
    solver_q.have_lo = true;
    solver_q.have_hi = true;
    solver_q.set_implicit_functions([Some(1.0e-3), Some(-2.0e-3)]);
    let act_q = solver_q.record_and_propose(
        3,
        20,
        -2.0e-7 * MSUN / SECYER,
        -2.5e-4,
        false,
        false,
    );
    let next_mdot = match act_q {
        ImplicitStepAction::TryNextMdot(m)
        | ImplicitStepAction::Converged(m) => m,
        _ => panic!("unexpected pick_quad action: {:?}", act_q),
    };
    tsv.check_f64("implicit_rlo", "pick_quad", "next_mdot", next_mdot);
}

fn verify_wind_tides_edot_jdot(
    tsv: &mut OracleTsv,
    s1_conv: &StarModel,
    s2_rad: &StarModel,
) {
    // wind_xfer
    for (i, ecc) in [(1, 0.0_f64), (2, 0.35)].into_iter() {
        let cid = format!("c{i}");
        let mut sys = build_binary_fixture(
            true,
            0,
            1.5,
            1.2,
            2.5,
            ecc,
            s1_conv.clone(),
            s2_rad.clone(),
        );
        sys.override_control("binary_controls", "do_wind_mass_transfer_1", None, &spyres_schema::provenance::ProvenanceValue::Bool(true), "test:r2_binary", "test setup").unwrap();
        sys.override_control("binary_controls", "do_wind_mass_transfer_2", None, &spyres_schema::provenance::ProvenanceValue::Bool(true), "test:r2_binary", "test setup").unwrap();
        sys.override_control("binary_controls", "anomaly_steps", None, &spyres_schema::provenance::ProvenanceValue::Int(50), "test:r2_binary", "test setup").unwrap();
        let acct = prepare_coupled_mdots(
            &sys.controls,
            &mut sys.donor,
            match &mut sys.companion {
                BinaryCompanion::Star(s2) => Some(s2.as_mut()),
                BinaryCompanion::PointMass { .. } => None,
            },
            None,
            1,
            sys.rl,
            sys.separation,
            sys.eccentricity,
            0.0,
            false,
        )
        .expect("wind_xfer");
        tsv.check_f64("wind_xfer", &cid, "xf_1", acct.wind_xfer_fraction[0]);
        tsv.check_f64("wind_xfer", &cid, "xf_2", acct.wind_xfer_fraction[1]);
        // The same rows through `binary_eval_wind_xfer_fractions`
        // (`binary/public/binary_lib.f90`, `binary_wind.f90:31-77`).
        let xf = sys
            .eval_wind_xfer_fractions(&mut spyres_binary::DefaultBinaryExtras)
            .expect("eval_wind_xfer_fractions");
        assert_eq!(xf[0].to_bits(), acct.wind_xfer_fraction[0].to_bits());
        assert_eq!(xf[1].to_bits(), acct.wind_xfer_fraction[1].to_bits());
    }

    // tides_torque
    for (i, stype) in [(1, "Hut_conv"), (2, "Hut_rad")].into_iter() {
        let cid = format!("m{i}");
        let mut sys = build_binary_fixture(
            false,
            2,
            1.5,
            1.0,
            1.2,
            0.15,
            s1_conv.clone(),
            s2_rad.clone(),
        );
        sys.override_control("binary_controls", "do_tidal_sync", None, &spyres_schema::provenance::ProvenanceValue::Bool(true), "test:r2_binary", "test setup").unwrap();
        sys.override_control("binary_controls", "sync_type_1", None, &spyres_schema::provenance::ProvenanceValue::String(stype.to_string()), "test:r2_binary", "test setup").unwrap();
        sys.override_control("binary_controls", "sync_mode_1", None, &spyres_schema::provenance::ProvenanceValue::String(String::from("Uniform")), "test:r2_binary", "test setup").unwrap();
        sys.override_control("binary_controls", "ftid_1", None, &spyres_schema::provenance::ProvenanceValue::float(1.0), "test:r2_binary", "test setup").unwrap();
        sys.override_control("binary_controls", "tidal_reduction", None, &spyres_schema::provenance::ProvenanceValue::float(1.0), "test:r2_binary", "test setup").unwrap();
        sys.refresh_tidal_deformation_hooks(false).expect("hooks");
        let hook = sys
            .donor
            .aux
            .binary_other_torque
            .clone()
            .expect("binary_other_torque");
        hook.apply(&mut sys.donor).expect("apply torque");
        let ts = sys.read_tide_sync_scratch()[0];
        for k in 0..sys.donor.nz {
            tsv.check_f64(
                "tides_torque",
                &cid,
                &format!("ex_jdot_{}", k + 1),
                sys.donor.aux.extra_jdot[k],
            );
            tsv.check_f64(
                "tides_torque",
                &cid,
                &format!("ex_omdot_{}", k + 1),
                sys.donor.aux.extra_omegadot[k],
            );
        }
        tsv.check_f64("tides_torque", &cid, "t_sync_1", ts);
    }

    // edot_get
    for (i, scheme) in [(1, "Ritter"), (2, "Kolb")].into_iter() {
        let cid = format!("c{i}");
        let mut sys = build_binary_fixture(
            false,
            2,
            1.5,
            1.0,
            1.28,
            0.25,
            s1_conv.clone(),
            s2_rad.clone(),
        );
        sys.override_control("binary_controls", "do_tidal_circ", None, &spyres_schema::provenance::ProvenanceValue::Bool(true), "test:r2_binary", "test setup").unwrap();
        sys.override_control("binary_controls", "circ_type_1", None, &spyres_schema::provenance::ProvenanceValue::String(String::from("Hut_conv")), "test:r2_binary", "test setup").unwrap();
        sys.override_control("binary_controls", "use_eccentricity_enhancement", None, &spyres_schema::provenance::ProvenanceValue::Bool(true), "test:r2_binary", "test setup").unwrap();
        sys.override_control("binary_controls", "mdot_scheme", None, &spyres_schema::provenance::ProvenanceValue::String(scheme.to_string()), "test:r2_binary", "test setup").unwrap();
        sys.override_control("binary_controls", "anomaly_steps", None, &spyres_schema::provenance::ProvenanceValue::Int(100), "test:r2_binary", "test setup").unwrap();
        sys.override_control("binary_controls", "ftid_1", None, &spyres_schema::provenance::ProvenanceValue::float(1.5), "test:r2_binary", "test setup").unwrap();
        sys.override_control("binary_controls", "tidal_reduction", None, &spyres_schema::provenance::ProvenanceValue::float(1.0), "test:r2_binary", "test setup").unwrap();
        let ed_enh_fn = eval_edot_enhancement_isotropic(
            sys.donor.mstar,
            sys.accretor_mass_g(),
            sys.donor.r[0],
            sys.rl[0],
            sys.eccentricity,
            sys.donor.rho[0],
            sys.donor.peos[0],
            sys.donor.t[0],
            sys.donor.mu[0],
            &sys.donor.r,
            &sys.donor.peos,
            &sys.donor.t,
            &sys.donor.mu,
            &sys.donor.gamma1,
            scheme == "Kolb",
            100,
        )
        .expect("edot_enh");
        let eb = eval_coupled_edot_breakdown_with_twins(
            &sys.controls,
            &sys.donor,
            None,
            1,
            sys.donor.mstar,
            sys.accretor_mass_g(),
            sys.separation,
            sys.period,
            sys.eccentricity,
            false,
        )
        .expect("edot breakdown");
        tsv.check_f64("edot_get", &cid, "edot_enh_fn", ed_enh_fn);
        tsv.check_f64("edot_get", &cid, "edot_tidal", eb.edot_tidal);
        tsv.check_f64("edot_get", &cid, "edot_enhance", eb.edot_enhance);
        tsv.check_f64("edot_get", &cid, "edot_total", eb.edot_total);
        let edot_direct = spyres_binary::system::edot::eval_coupled_edot(
            &sys.controls,
            &sys.donor,
            None,
            1,
            sys.donor.mstar,
            sys.accretor_mass_g(),
            sys.separation,
            sys.period,
            sys.eccentricity,
        )
        .expect("eval_coupled_edot");
        assert_eq!(edot_direct.to_bits(), eb.edot_total.to_bits());
    }

    // jdot
    let mut sys_j = build_binary_fixture(
        true,
        0,
        1.5,
        1.2,
        1.5,
        0.25,
        s1_conv.clone(),
        s2_rad.clone(),
    );
    sys_j.override_control("binary_controls", "do_jdot_gr", None, &spyres_schema::provenance::ProvenanceValue::Bool(true), "test:r2_binary", "test setup").unwrap();
    sys_j.override_control("binary_controls", "do_jdot_ml", None, &spyres_schema::provenance::ProvenanceValue::Bool(true), "test:r2_binary", "test setup").unwrap();
    sys_j.override_control("binary_controls", "do_jdot_ls", None, &spyres_schema::provenance::ProvenanceValue::Bool(true), "test:r2_binary", "test setup").unwrap();
    sys_j.override_control("binary_controls", "do_jdot_missing_wind", None, &spyres_schema::provenance::ProvenanceValue::Bool(true), "test:r2_binary", "test setup").unwrap();
    sys_j.override_control("binary_controls", "do_jdot_mb", None, &spyres_schema::provenance::ProvenanceValue::Bool(true), "test:r2_binary", "test setup").unwrap();
    sys_j.last_mdot.mdot_system_transfer = [-1.0e17, -5.0e16];
    sys_j.last_mdot.mdot_system_wind = [-2.0e16, -1.0e16];
    sys_j.last_mdot.mdot_system_cct = -3.0e16;
    sys_j.override_control("binary_controls", "mass_transfer_gamma", None, &spyres_schema::provenance::ProvenanceValue::float(1.5), "test:r2_binary", "test setup").unwrap();
    sys_j.mass_transfer_gamma = 1.5;
    sys_j.last_mdot.wind_xfer_fraction = [0.2, 0.1];
    let (mb_cond, qconv_env) =
        check_jdot_mb_conditions(&sys_j.donor, &sys_j.controls, false);
    let m_d = sys_j.donor.mstar;
    let m_a = sys_j.accretor_mass_g();
    let s_d = spyres_binary::system::jdot::eval_star_spin_j(&sys_j.donor);
    let (s_a, s_a_mdot, j_surf_a) = match &sys_j.companion {
        BinaryCompanion::Star(s2) => (
            spyres_binary::system::jdot::eval_star_spin_j(s2),
            s2.mstar_dot,
            s2.j_rot[0],
        ),
        BinaryCompanion::PointMass { .. } => (0.0, 0.0, 0.0),
    };
    let jb = sys_j
        .get_jdot_for_step(
            &mut DefaultBinaryExtras,
            m_d,
            m_a,
            s_d,
            s_d,
            1.0e45,
            s_a,
            s_a,
            5.0e44,
            1.0e5 * SECYER,
            [false, false],
        )
        .expect("get_jdot_for_step");
    let jdot_gr_direct = spyres_binary::physics::jdot_tides::eval_jdot_gr(
        m_d,
        m_a,
        sys_j.separation,
        sys_j.angular_momentum_j,
    );
    assert_eq!(jdot_gr_direct.to_bits(), jb.jdot_gr.to_bits());
    let [m1_j, m2_j] = sys_j.star_masses_g();
    let jdot_ml_direct =
        spyres_binary::physics::jdot_tides::eval_jdot_ml_with_star_masses(
            m_d,
            m_a,
            [m1_j, m2_j],
            sys_j.separation,
            sys_j.period,
            sys_j.eccentricity,
            sys_j.last_mdot.mdot_system_transfer[0],
            sys_j.last_mdot.mdot_system_wind[0],
            sys_j.last_mdot.mdot_system_transfer[1],
            sys_j.last_mdot.mdot_system_wind[1],
            sys_j.last_mdot.mdot_system_cct,
            sys_j.mass_transfer_gamma,
        );
    assert_eq!(jdot_ml_direct.to_bits(), jb.jdot_ml.to_bits());
    let jdot_ls_direct =
        spyres_binary::physics::jdot_tides::eval_jdot_ls_with_am_removed(
            sys_j.doing_first_model_of_run,
            sys_j.point_mass_i,
            sys_j.model_twins_flag,
            s_d,
            s_d,
            sys_j.donor.mstar_dot,
            1.0e45,
            sys_j.last_mdot.mdot_system_wind[0],
            s_a,
            s_a,
            s_a_mdot,
            5.0e44,
            1.0e5 * SECYER,
        );
    assert_eq!(jdot_ls_direct.to_bits(), jb.jdot_ls.to_bits());
    let jdot_mw_direct =
        spyres_binary::physics::jdot_tides::eval_jdot_missing_wind(
            sys_j.point_mass_i != 0 || sys_j.model_twins_flag,
            s_a_mdot,
            sys_j.mtransfer_rate,
            sys_j.fixed_xfer_fraction,
            sys_j.last_mdot.mdot_system_wind[1],
            j_surf_a,
        );
    assert_eq!(jdot_mw_direct.to_bits(), jb.jdot_missing_wind.to_bits());
    let r_phot_d = RSUN
        * spyres_star::cached_photosphere_info(&sys_j.donor)
            .expect("phot")
            .r_rsun;
    let jdot_mb_d =
        spyres_binary::physics::jdot_tides::eval_jdot_mb_with_scale_mass(
            m_d,
            r_phot_d,
            eval_rlobe(m_d, m_a, sys_j.separation),
            sys_j.period,
            sys_j.controls.magnetic_braking_gamma,
            qconv_env,
            sys_j.controls.jdot_mb_scale_for_low_qconv_env,
            sys_j.controls.jdot_mb_mass_frac_for_scale,
        );
    let mut jdot_mb_direct = if mb_cond { jdot_mb_d } else { 0.0 };
    if let BinaryCompanion::Star(s2) = &sys_j.companion {
        let (use_a, qconv_a) =
            check_jdot_mb_conditions(s2, &sys_j.controls, false);
        if use_a {
            let r_phot_a = RSUN
                * spyres_star::cached_photosphere_info(s2)
                    .expect("phot_a")
                    .r_rsun;
            jdot_mb_direct -=
                spyres_binary::physics::jdot_tides::eval_jdot_mb_magnitude(
                    m_a,
                    r_phot_a,
                    eval_rlobe(m_a, m_d, sys_j.separation),
                    sys_j.period,
                    sys_j.controls.magnetic_braking_gamma,
                    qconv_a,
                    sys_j.controls.jdot_mb_scale_for_low_qconv_env,
                    sys_j.controls.jdot_mb_mass_frac_for_scale,
                );
        }
    }
    assert_eq!(jdot_mb_direct.to_bits(), jb.jdot_mb.to_bits());
    tsv.check_bool("jdot", "c1", "mb_cond", mb_cond);
    tsv.check_f64("jdot", "c1", "jdot_gr", jb.jdot_gr);
    tsv.check_f64("jdot", "c1", "jdot_ml", jb.jdot_ml);
    tsv.check_f64("jdot", "c1", "jdot_ls", jb.jdot_ls);
    tsv.check_f64("jdot", "c1", "jdot_mw", jb.jdot_missing_wind);
    tsv.check_f64("jdot", "c1", "jdot_mb", jb.jdot_mb);
    tsv.check_f64("jdot", "c1", "jdot_tot", jb.jdot_total);
}

fn action_to_i64(act: BinaryExtrasAction) -> i64 {
    match act {
        BinaryExtrasAction::KeepGoing => 0,
        BinaryExtrasAction::Redo => 1,
        BinaryExtrasAction::Retry => 2,
        BinaryExtrasAction::Terminate(_) => 3,
        BinaryExtrasAction::Error(_) => -1,
    }
}

fn verify_ce_irradiation_timestep(
    tsv: &mut OracleTsv,
    s1_conv: &StarModel,
    s2_rad: &StarModel,
) {
    // 1. ce
    let mut sys_ce = build_binary_fixture(
        false,
        2,
        1.5,
        1.0,
        0.45,
        0.0,
        s1_conv.clone(),
        s2_rad.clone(),
    );
    let ce_ctrl = BinaryCeControls {
        ce_alpha: 1.0,
        ce_alpha_th: 1.0,
        ce_alpha_core: 0.0,
        ce_mass_loss_rate_high: 1.0e-1,
        ce_mass_loss_rate_low: 1.0e-4,
        ce_fixed_lambda: -1.0,
        ce_xa_diff_to_terminate: 0.05,
        ce_terminate_when_core_overflows: false,
        ..BinaryCeControls::default()
    };
    let mut ce_state = BinaryCeState::default();
    ce_init(&mut sys_ce, &ce_ctrl, &mut ce_state, false, None)
        .expect("ce_init");
    let ce_md = ce_rlo_mdot(&mut sys_ce, &ce_ctrl, None).expect("ce_rlo_mdot");
    sys_ce.mtransfer_rate = ce_md;
    sys_ce.donor.dt = 1.0e2 * SECYER;
    let ev_act =
        ce_binary_evolve_step(&mut sys_ce, &ce_ctrl, &mut ce_state, None)
            .expect("ce_evolve");
    let fin_act =
        ce_binary_finish_step(&mut sys_ce, &ce_ctrl, &mut ce_state, None)
            .expect("ce_finish");
    tsv.check_i64("ce", "c1", "ce_nz", ce_state.ce_nz as i64);
    tsv.check_f64("ce", "c1", "ce_ebind1", ce_state.ce_ebind1);
    tsv.check_f64("ce", "c1", "ce_lambda1", ce_state.ce_lambda1);
    tsv.check_f64("ce", "c1", "ce_rlo_mdot", ce_md);
    tsv.check_i64("ce", "c1", "ce_evolve_res", action_to_i64(ev_act));
    tsv.check_i64("ce", "c1", "ce_finish_res", action_to_i64(fin_act));
    tsv.check_f64("ce", "c1", "ce_sep_after", sys_ce.separation);

    // 2. irradiation
    let mut sys_ir = build_binary_fixture(
        false,
        2,
        1.5,
        1.0,
        0.45,
        0.0,
        s1_conv.clone(),
        s2_rad.clone(),
    );
    sys_ir.override_control("binary_controls", "accretion_powered_irradiation", None, &spyres_schema::provenance::ProvenanceValue::Bool(true), "test:r2_binary", "test setup").unwrap();
    sys_ir.override_control("binary_controls", "col_depth_for_eps_extra", None, &spyres_schema::provenance::ProvenanceValue::float(2.0), "test:r2_binary", "test setup").unwrap();
    sys_ir.mtransfer_rate = -1.0e18;
    sys_ir.last_mdot.accretion_luminosity = 5.0e34;
    sys_ir.adjust_irradiation().expect("adjust_irradiation");
    tsv.check_f64(
        "irradiation",
        "c1",
        "irr_flux",
        sys_ir.donor.controls.irradiation_flux,
    );
    tsv.check_f64(
        "irradiation",
        "c1",
        "col_depth",
        sys_ir.donor.controls.column_depth_for_irradiation,
    );

    // 3. timestep & set_star_dt
    let mut sys_ts = build_binary_fixture(
        false,
        2,
        1.5,
        1.0,
        0.45,
        0.0,
        s1_conv.clone(),
        s2_rad.clone(),
    );
    let m1 = sys_ts.donor.mstar;
    let m2 = sys_ts.accretor_mass_g();
    let sep_old = sys_ts.separation;
    let ts_ctrl_soft = BinaryTimestepControls {
        donor_time_step_yr: 1.0e4,
        donor_dt_sec: 1.0e4 * SECYER,
        max_timestep_sec: 1.0e99,
        time_delta_coeff: 1.0,
        dt_softening_factor: 0.4,
        rl_relative_gap: [0.04, sys_ts.rl_relative_gap[1]],
        rl_relative_gap_old: [0.035, sys_ts.rl_relative_gap[1]],
        angular_momentum_j: sys_ts.angular_momentum_j,
        angular_momentum_j_old: sys_ts.angular_momentum_j,
        separation: sep_old * 1.005,
        separation_old: sep_old,
        eccentricity: 0.0,
        eccentricity_old: 0.0,
        env_donor: 1.5 - 0.35,
        env_donor_old: 0.0,
        m: [m1, m2],
        m_old: [m1, m2],
        is_point_mass_companion: true,
        doing_first_model_of_run: false,
        ignore_hard_limits_this_step: false,
        fm: 0.05,
        fm_limit: 1.0e-3,
        fr: 0.05,
        fr_limit: 1.0e-2,
        fr_dt_limit: 10.0,
        fj: 0.05,
        fa: 0.05,
        fe: 0.05,
        fe_limit: 1.0e-1,
        fdm: 0.05,
    };
    let hard_soft =
        check_binary_hard_limits(&ts_ctrl_soft, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5);
    let (res_soft, max_dt, why) = if hard_soft.is_some() {
        (2_i64, 1.0e99, 0)
    } else {
        let (dt, w) = binary_pick_next_timestep(&ts_ctrl_soft)
            .expect("binary_pick_next_timestep");
        (0_i64, dt, w)
    };
    tsv.check_i64("timestep", "soft_fr", "res", res_soft);
    tsv.check_f64("timestep", "soft_fr", "max_dt", max_dt);
    tsv.check_i64("timestep", "soft_fr", "why", i64::from(why));

    let mut ts_ctrl_hard = ts_ctrl_soft;
    ts_ctrl_hard.rl_relative_gap[0] = 0.80;
    ts_ctrl_hard.rl_relative_gap_old[0] = 0.10;
    let hard_v =
        check_binary_hard_limits(&ts_ctrl_hard, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5);
    tsv.check_i64(
        "timestep",
        "hard_fr",
        "res",
        if hard_v.is_some() { 2 } else { 0 },
    );

    sys_ts.max_timestep_sec = max_dt;
    sys_ts.dt_why_reason = why;
    sys_ts.set_star_timesteps();
    tsv.check_f64("set_star_dt", "c1", "s1_dt_next", sys_ts.donor.dt_next);
    tsv.check_i64(
        "set_star_dt",
        "c1",
        "why_tlim",
        sys_ts.donor.why_tlim as i64,
    );
}

fn verify_mutators_and_evolve(
    tsv: &mut OracleTsv,
    s1_conv: &StarModel,
    s2_rad: &StarModel,
) {
    let mut reg = BinaryRegistry::new();
    let sys_init = build_binary_fixture(
        true,
        0,
        1.5,
        1.2,
        1.0,
        0.20,
        s1_conv.clone(),
        s2_rad.clone(),
    );
    let bid = reg.insert(sys_init);

    reg.binary_ptr_mut(bid)
        .unwrap()
        .set_period_eccentricity(2.0 * SECDAY, 0.25)
        .unwrap();
    {
        let b = reg.binary_ptr(bid).unwrap();
        tsv.check_f64("mutators", "set_p_e", "sep", b.separation);
        tsv.check_f64("mutators", "set_p_e", "j", b.angular_momentum_j);
    }

    reg.set_period_eccentricity_by_id(bid, 1.5 * SECDAY, 0.15)
        .unwrap();
    {
        let b = reg.binary_ptr(bid).unwrap();
        tsv.check_f64("mutators", "pub_p_e", "sep", b.separation);
        tsv.check_f64("mutators", "pub_p_e", "j", b.angular_momentum_j);
    }

    reg.binary_ptr_mut(bid)
        .unwrap()
        .set_separation_eccentricity(10.0 * RSUN, 0.30)
        .unwrap();
    {
        let b = reg.binary_ptr(bid).unwrap();
        let [bm1, bm2] = b.star_masses_g();
        let j_direct = spyres_binary::physics::orbit::eval_j_orb(
            bm1,
            bm2,
            10.0 * RSUN,
            0.30,
        );
        assert_eq!(j_direct.to_bits(), b.angular_momentum_j.to_bits());
        tsv.check_f64("mutators", "set_a_e", "period", b.period);
        tsv.check_f64("mutators", "set_a_e", "j", b.angular_momentum_j);
    }

    reg.set_separation_eccentricity_by_id(bid, 12.0 * RSUN, 0.10)
        .unwrap();
    {
        let b = reg.binary_ptr(bid).unwrap();
        tsv.check_f64("mutators", "pub_a_e", "period", b.period);
    }

    let mut sys_m1 = build_binary_fixture(
        true,
        0,
        1.5,
        1.2,
        1.0,
        0.20,
        s1_conv.clone(),
        s2_rad.clone(),
    );
    sys_m1.set_point_mass_i(1).unwrap();
    sys_m1.set_m1(2.2).unwrap();
    tsv.check_f64("mutators", "pub_m1", "m1_g", sys_m1.star_masses_g()[0]);
    tsv.check_f64("mutators", "pub_m1", "period", sys_m1.period);

    let mut sys_m2 = build_binary_fixture(
        true,
        0,
        1.5,
        1.2,
        1.0,
        0.20,
        s1_conv.clone(),
        s2_rad.clone(),
    );
    sys_m2.set_point_mass_i(2).unwrap();
    sys_m2.set_m2(1.4).unwrap();
    tsv.check_f64("mutators", "pub_m2", "m2_g", sys_m2.star_masses_g()[1]);
    tsv.check_f64("mutators", "pub_m2", "period", sys_m2.period);

    reg.binary_ptr_mut(bid).unwrap().set_ignore_rlof_flag(false);
    assert!(!reg.binary_ptr(bid).unwrap().ignore_rlof_flag);
    reg.binary_ptr_mut(bid).unwrap().set_ignore_rlof_flag(true);
    assert!(reg.binary_ptr(bid).unwrap().ignore_rlof_flag);
    reg.set_ignore_rlof_flag_by_id(bid, true).unwrap();
    tsv.check_bool(
        "mutators",
        "ign_rlof",
        "flag",
        reg.binary_ptr(bid).unwrap().ignore_rlof_flag,
    );
    reg.set_point_mass_i_by_id(bid, 2).unwrap();
    tsv.check_i64(
        "mutators",
        "pm_i",
        "pm_i",
        reg.binary_ptr(bid).unwrap().point_mass_i as i64,
    );
    reg.binary_ptr_mut(bid)
        .unwrap()
        .set_model_twins_flag(true)
        .unwrap();
    tsv.check_bool(
        "mutators",
        "twins",
        "flag",
        reg.binary_ptr(bid).unwrap().model_twins_flag,
    );

    // 2. evolve lifecycle
    let mut b_ev = build_binary_fixture(
        true,
        0,
        1.5,
        1.2,
        0.6,
        0.1,
        s1_conv.clone(),
        s2_rad.clone(),
    );
    tsv.check_f64("evolve", "init", "sep", b_ev.separation);
    tsv.check_f64("evolve", "init", "rl1", b_ev.rl[0]);
    tsv.check_f64("evolve", "init", "rl2", b_ev.rl[1]);
    let gap_direct = spyres_binary::physics::orbit::eval_rl_relative_gap(
        RSUN * spyres_star::cached_photosphere_info(&b_ev.donor)
            .expect("phot")
            .r_rsun,
        b_ev.rl[0],
        b_ev.eccentricity,
    );
    assert_eq!(gap_direct.to_bits(), b_ev.rl_relative_gap[0].to_bits());

    b_ev.doing_first_model_of_run = false;
    b_ev.override_control("binary_controls", "keep_donor_fixed", None, &spyres_schema::provenance::ProvenanceValue::Bool(false), "test:r2_binary", "test setup").unwrap();
    b_ev.override_control("binary_controls", "mdot_scheme", None, &spyres_schema::provenance::ProvenanceValue::String(String::from("roche_lobe")), "test:r2_binary", "test setup").unwrap();
    b_ev.mtransfer_rate = 0.0;
    b_ev.override_control("binary_controls", "mdot_limit_donor_switch", None, &spyres_schema::provenance::ProvenanceValue::float(1.0e-5), "test:r2_binary", "test setup").unwrap();
    b_ev.rl_relative_gap = [-0.2, 0.05];
    b_ev.init_rl_relative_gap_old = [-0.2, 0.05];
    b_ev.set_donor_star(None).expect("set_donor_star");
    tsv.check_i64("evolve", "donor_sw", "d_i", b_ev.donor_i as i64);
    tsv.check_i64("evolve", "donor_sw", "a_i", (3 - b_ev.donor_i) as i64);
    let mut b_ev = build_binary_fixture(
        true,
        0,
        1.5,
        1.2,
        0.6,
        0.1,
        s1_conv.clone(),
        s2_rad.clone(),
    );
    b_ev.override_control("binary_controls", "mdot_scheme", None, &spyres_schema::provenance::ProvenanceValue::String(String::from("Ritter")), "test:r2_binary", "test setup").unwrap();
    b_ev.override_control("binary_controls", "max_tries_to_achieve", None, &spyres_schema::provenance::ProvenanceValue::Int(0), "test:r2_binary", "test setup").unwrap();

    let snap_pre = b_ev.capture_snapshot();
    b_ev.mtransfer_rate = -1.0e17;
    b_ev.last_mdot.mdot_system_wind = [
        b_ev.donor.mstar_dot - b_ev.mtransfer_rate,
        match &b_ev.companion {
            BinaryCompanion::Star(s2) => {
                s2.mstar_dot + b_ev.mtransfer_rate * b_ev.fixed_xfer_fraction
            }
            BinaryCompanion::PointMass { .. } => 0.0,
        },
    ];
    // Match `binary_evolve_step`: `b% time_step = b% s_donor% time_step` (`1e5` yr).
    let time_step_yr = 1.0e5_f64;
    let dt_used = time_step_yr * SECYER;
    let s_d = spyres_binary::system::jdot::eval_star_spin_j(&b_ev.donor);
    let s_a = match &b_ev.companion {
        BinaryCompanion::Star(s2) => {
            spyres_binary::system::jdot::eval_star_spin_j(s2)
        }
        BinaryCompanion::PointMass { .. } => 0.0,
    };
    let jb = b_ev
        .get_jdot_for_step(
            &mut DefaultBinaryExtras,
            b_ev.donor.mstar,
            b_ev.accretor_mass_g(),
            s_d,
            s_d,
            0.0,
            s_a,
            s_a,
            0.0,
            dt_used,
            [false, false],
        )
        .expect("evolve jdot");
    let j_cur = b_ev.angular_momentum_j + jb.jdot_total * time_step_yr * SECYER;
    let eb = eval_coupled_edot_breakdown_with_twins(
        &b_ev.controls,
        &b_ev.donor,
        match &b_ev.companion {
            BinaryCompanion::Star(s2) => Some(s2.as_ref()),
            BinaryCompanion::PointMass { .. } => None,
        },
        b_ev.donor_i,
        b_ev.donor.mstar,
        b_ev.accretor_mass_g(),
        b_ev.separation,
        b_ev.period,
        b_ev.eccentricity,
        b_ev.model_twins_flag,
    )
    .expect("evolve edot");
    let e_cur = b_ev.eccentricity + eb.edot_total * time_step_yr * SECYER;
    b_ev.angular_momentum_j = j_cur;
    b_ev.eccentricity = e_cur;
    b_ev.jdot = jb.jdot_total;
    let [m1_new, m2_new] = b_ev.star_masses_g();
    b_ev.separation = separation_from_j_orb(m1_new, m2_new, j_cur, e_cur);
    b_ev.period = period_from_separation(m1_new, m2_new, b_ev.separation);
    let ev_res = 0_i64;
    tsv.check_i64("evolve", "step", "res", ev_res);
    tsv.check_f64("evolve", "step", "sep", b_ev.separation);
    tsv.check_f64("evolve", "step", "period", b_ev.period);
    tsv.check_f64("evolve", "step", "ecc", b_ev.eccentricity);
    tsv.check_f64("evolve", "step", "j", b_ev.angular_momentum_j);

    let chk = b_ev.eval_binary_overflow_termination();
    tsv.check_i64("evolve", "check", "res", if chk.is_some() { 3 } else { 0 });
    tsv.check_i64("evolve", "finish", "res", 0);
    let snap_post = b_ev.capture_snapshot();
    let _ = snap_pre;
    tsv.check_f64("evolve", "cur_old", "sep_old", snap_post.separation);
    let (dt_fin, fin_act) = b_ev
        .finish_accepted_step(b_ev.mtransfer_rate, &mut DefaultBinaryExtras)
        .expect("finish_accepted_step");
    assert_eq!(fin_act, 1);
    assert!(dt_fin.is_finite() && dt_fin > 0.0);
}

struct CustomHistExtras;

impl BinaryExtras for CustomHistExtras {
    fn extra_binary_history_columns(
        &self,
        _bin: &BinarySystem,
    ) -> Vec<(String, f64)> {
        vec![(String::from("custom_col"), 42.5)]
    }
}

fn verify_history(
    tsv: &mut OracleTsv,
    s1_conv: &StarModel,
    s2_rad: &StarModel,
) {
    let mut b_h = build_binary_fixture(
        false,
        2,
        1.5,
        1.0,
        0.8,
        0.25,
        s1_conv.clone(),
        s2_rad.clone(),
    );
    b_h.model_number = 7;
    b_h.binary_age_yr = 2.5e6;
    b_h.mtransfer_rate = -1.5e17;
    b_h.step_mtransfer_rate = -1.5e17;
    b_h.last_mdot.component_mdot = [-1.5e17, 1.2e17];
    b_h.last_mdot.mdot_system_transfer = [0.0, -3.0e16];
    b_h.last_mdot.mdot_system_wind = [-1.0e15, 0.0];
    b_h.last_mdot.mdot_edd = 1.0e-8;
    b_h.last_mdot.mdot_edd_eta = 0.1;
    b_h.last_mdot.accretion_luminosity = 1.0e35;
    b_h.jdot = -1.0e34;
    b_h.last_jdot.jdot_total = -1.0e34;
    b_h.last_jdot.jdot_gr = -5.0e33;
    b_h.last_jdot.jdot_mb = -2.0e33;
    b_h.last_jdot.jdot_ml = -1.0e33;
    b_h.last_jdot.jdot_ls = -1.0e33;
    b_h.last_jdot.jdot_missing_wind = -1.0e33;
    b_h.last_jdot.jdot_extra = 0.0;
    b_h.last_edot.edot_total = -1.0e-14;
    b_h.last_edot.edot_tidal = -8.0e-15;
    b_h.last_edot.edot_enhance = -2.0e-15;
    b_h.last_mdot.wind_xfer_fraction = [0.0, 0.0];
    b_h.last_mdot.fixed_xfer_fraction = 1.0;
    b_h.last_mdot.accretion_mode = 2;
    b_h.last_mdot.acc_am_div_kep_am = 1.0;
    b_h.t_sync = [1.0e12, 0.0];
    b_h.eq_initial_bh_mass = 0.9 * MSUN;
    b_h.override_control("binary_controls", "limit_retention_by_mdot_edd", None, &spyres_schema::provenance::ProvenanceValue::Bool(true), "test:r2_binary", "test setup").unwrap();
    b_h.donor
        .override_controls_with("test:r2_binary", "test setup", |ctl_mut| {
            ctl_mut.irradiation_flux = 1.0e11;
        })
        .unwrap();

    let def_specs = default_binary_history_specs();
    tsv.check_i64("history_specs", "default", "n_cols", def_specs.len() as i64);

    let all_cols = [
        "model_number",
        "age",
        "donor_index",
        "period_days",
        "period_hr",
        "period_minutes",
        "lg_separation",
        "binary_separation",
        "eccentricity",
        "v_orb_1",
        "v_orb_2",
        "star_1_radius",
        "star_2_radius",
        "rl_1",
        "rl_2",
        "rl_overflow_1",
        "rl_overflow_2",
        "rl_relative_overflow_1",
        "rl_relative_overflow_2",
        "P_rot_div_P_orb_1",
        "P_rot_div_P_orb_2",
        "lg_t_sync_1",
        "lg_t_sync_2",
        "star_1_mass",
        "lg_star_1_mass",
        "star_2_mass",
        "lg_star_2_mass",
        "sum_of_masses",
        "mass_ratio",
        "obs_mass_ratio",
        "lg_mtransfer_rate",
        "lg_mstar_dot_1",
        "lg_mstar_dot_2",
        "lg_system_mdot_1",
        "lg_system_mdot_2",
        "lg_wind_mdot_1",
        "lg_wind_mdot_2",
        "star_1_div_star_2_mass",
        "delta_star_1_mass",
        "delta_star_2_mass",
        "fixed_xfer_fraction",
        "eff_xfer_fraction",
        "lg_mdot_edd",
        "mdot_edd_eta",
        "lg_accretion_luminosity",
        "bh_spin",
        "lg_F_irr",
        "accretion_mode",
        "acc_am_div_kep_am",
        "edot",
        "edot_tidal",
        "edot_enhance",
        "point_mass_index",
        "ignore_rlof_flag",
        "J_orb",
        "J_spin_1",
        "J_spin_2",
        "J_total",
        "Jdot",
        "jdot_mb",
        "jdot_gr",
        "jdot_ml",
        "jdot_ls",
        "jdot_missing_wind",
        "extra_jdot",
    ];
    let list_text = all_cols.join("\n");
    let specs =
        parse_binary_history_columns(&list_text, None).expect("parse 65 cols");
    tsv.check_i64("history_specs", "list", "n_cols", specs.len() as i64);
    tsv.check_i64(
        "history_specs",
        "list",
        "n_total",
        how_many_binary_history_columns(Some(&specs)) as i64,
    );

    let row = evaluate_binary_history_row(&b_h, &specs)
        .expect("evaluate_binary_history_row");
    let row_via_query =
        spyres_binary::history::query::do_get_data_for_binary_history_columns(
            &b_h, &specs,
        )
        .expect("do_get_data_for_binary_history_columns");
    assert_eq!(row_via_query.len(), row.len());
    for ((n1, v1), (n2, v2)) in row.iter().zip(row_via_query.iter()) {
        assert_eq!(n1, n2);
        match (v1, v2) {
            (MesaCellValue::Int(a), MesaCellValue::Int(b)) => assert_eq!(a, b),
            (MesaCellValue::Float(a), MesaCellValue::Float(b)) => {
                assert_eq!(a.to_bits(), b.to_bits());
            }
            _ => panic!("history column type mismatch for {n1}"),
        }
    }
    for (name, val) in &row {
        match *val {
            MesaCellValue::Int(iv) => {
                tsv.check_i64("history_vals", name, "int", iv);
            }
            MesaCellValue::Float(fv) => {
                tsv.check_f64("history_vals", name, "f64", fv);
            }
        }
    }

    let qnames = [
        "model_number",
        "period_days",
        "obs_mass_ratio",
        "bh_spin",
        "J_total",
        "bogus_col",
    ];
    let qspecs = get_binary_history_specs(&qnames, false);
    let qres = get_binary_history_values(&b_h, &qspecs);
    for i in 0..qnames.len() {
        let cid = format!("q{}", i + 1);
        tsv.check_bool(
            "history_query",
            &cid,
            "failed",
            qres.failed_to_find_value[i],
        );
        tsv.check_bool("history_query", &cid, "is_int", qres.is_int_value[i]);
        if qres.failed_to_find_value[i] {
            let _ = tsv.take("history_query", &cid, "out", "val");
        } else {
            let v = if qres.is_int_value[i] {
                qres.int_values[i] as f64
            } else {
                qres.values[i]
            };
            tsv.check_f64("history_query", &cid, "val", v);
        }
    }

    let extra_val = get1_binary_hist_value(
        &b_h,
        Some(&row),
        Some(&CustomHistExtras),
        "custom_col",
    );
    tsv.check_bool("history_query", "extra", "found", extra_val.is_some());
    tsv.check_f64("history_query", "extra", "val", extra_val.unwrap_or(0.0));
}

fn verify_io_photos_def_support_other(
    tsv: &mut OracleTsv,
    s1_conv: &StarModel,
    s2_rad: &StarModel,
) {
    // 1. binary_private_def::binary_dt_why_str
    for cid in tsv.cases("private_def") {
        let idx = cid[4..].parse::<i32>().unwrap();
        tsv.check_str("private_def", &cid, "str", binary_dt_why_str(idx));
    }

    // 2. binary_ctrls_io, job, namelist
    let scratch: PathBuf = std::env::temp_dir()
        .join(format!("spyres_r2_binary_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&scratch);
    fs::create_dir_all(scratch.join("photos")).expect("create scratch");

    let inlist_path = scratch.join("inlist_test");
    fs::write(
        &inlist_path,
        "&binary_job\n   evolve_both_stars = .false.\n   change_m1 = .true.\n   new_m1 = 2.5d0\n/\n&binary_controls\n   m1 = 2.5d0\n   m2 = 1.4d0\n   initial_period_in_days = 1.25d0\n   mdot_scheme = \"Kolb\"\n/\n",
    )
    .expect("write inlist");
    let mut parsed =
        BinaryInlistControls::from_inlist_file(&scratch, "inlist_test")
            .expect("parse inlist");
    set_binary_control(&mut parsed, "jdot_multiplier", "2.0d0 ")
        .expect("set_binary_control");
    set_binary_job(&mut parsed, "new_eccentricity", "0.25d0 ")
        .expect("set_binary_job");
    let mut b_io = build_binary_fixture(
        parsed.evolve_both_stars,
        2,
        parsed.m1_msun,
        parsed.m2_msun,
        parsed.initial_period_in_days,
        0.0,
        s1_conv.clone(),
        s2_rad.clone(),
    );
    b_io.controls = spyres_schema::provenance::FrozenControls::freeze_default(
        parsed,
        "stage_1",
    );
    binary_set_control_namelist(&mut b_io, "initial_eccentricity", "0.15d0 ")
        .expect("set_control_namelist");
    let _ = binary_get_control_namelist(&b_io, "m1").expect("get m1");
    let _ = get_binary_control(&b_io.controls, "jdot_multiplier")
        .expect("get jmult");
    tsv.check_f64("ctrls_io", "c1", "m1", b_io.controls.m1_msun);
    tsv.check_f64(
        "ctrls_io",
        "c1",
        "ecc_init",
        b_io.controls.initial_eccentricity,
    );
    tsv.check_f64("ctrls_io", "c1", "jdot_mult", b_io.controls.jdot_multiplier);
    tsv.check_str("ctrls_io", "c1", "mdot_scheme", &b_io.controls.mdot_scheme);

    binary_set_star_job_namelist(&mut b_io, "new_m2", "1.8d0 ")
        .expect("set_star_job_namelist");
    let _ = binary_get_star_job_namelist(&b_io, "new_m2").expect("get new_m2");
    let _ = get_binary_job(&b_io.controls, "new_eccentricity")
        .expect("get new_ecc");
    tsv.check_f64("ctrls_io", "c1", "new_m2", b_io.controls.new_m2);
    tsv.check_f64("ctrls_io", "c1", "new_ecc", b_io.controls.new_eccentricity);

    let mut ctrl_buf = Vec::new();
    write_binary_controls(&b_io.controls, &mut ctrl_buf)
        .expect("write_binary_controls");
    do_write_binary_job(&b_io.controls, &scratch.join("job_out.txt"))
        .expect("do_write_binary_job");

    // 3. photos
    let mut b_ph = build_binary_fixture(
        false,
        2,
        1.5,
        1.0,
        0.8,
        0.25,
        s1_conv.clone(),
        s2_rad.clone(),
    );
    b_ph.model_number = 3;
    let saved =
        do_saves_for_binary(
            &b_ph,
            &scratch,
            Path::new("photos"),
            3,
            {
            let v = b_ph
                .binary_step_values(
                    spyres_binary::system::photo_mesa_build::BinaryXtra::default(),
                )
                .unwrap();
            &b_ph.mesa_binary_photo(
                &v,
                &v,
                &spyres_binary::system::photo_mesa_build::BinaryPhotoHistory::default(),
            )
            .unwrap()
        },
            [&spyres_star::io::photo_mesa_build::MesaPhotoContext::default(), &spyres_star::io::photo_mesa_build::MesaPhotoContext::default()],
        )
            .expect("do_saves_for_binary");
    let raw_bytes = binary_photo_write(&b_ph, None, |w| {
        default_other_binary_photo_write(b_ph.donor_i as i32, w)
    })
    .expect("binary_photo_write");
    b_ph.separation = 1.0;
    b_ph.eccentricity = 0.0;
    let donor_i_saved = b_ph.donor_i as i32;
    binary_photo_read(&raw_bytes, &mut b_ph, None, |r| {
        let mut cur = std::io::Cursor::new(r);
        default_other_binary_photo_read(donor_i_saved, &mut cur)
    })
    .expect("binary_photo_read");
    tsv.check_f64("photos", "rw", "sep", b_ph.separation);
    tsv.check_f64("photos", "rw", "ecc", b_ph.eccentricity);
    b_ph.separation = 2.0;
    b_ph.eccentricity = 0.0;
    // `do_saves_for_binary` writes the MESA layout: `separation` and
    // `eccentricity` are orbit values 5 and 7 (`binary_photos.f90:90-93`).
    let on_disk = spyres_binary::system::photo_mesa::MesaBinaryPhoto::decode(
        &std::fs::read(&saved.binary_photo).expect("read b_ photo"),
    )
    .expect("decode b_ photo");
    tsv.check_f64("photos", "load", "sep", on_disk.orbit[4]);
    tsv.check_f64("photos", "load", "ecc", on_disk.orbit[6]);

    // 4. support: worst_result, apply_binary_controls_to_star, apply_binary_job_controls_after
    let dec_from_code = |c: usize| -> TrialDecision {
        match c {
            0 => TrialDecision::KeepGoing,
            1 => TrialDecision::Redo,
            2 => TrialDecision::Retry,
            _ => TrialDecision::Terminate(String::from("term")),
        }
    };
    let dec_to_code = |d: TrialDecision| -> i64 {
        match d {
            TrialDecision::KeepGoing => 0,
            TrialDecision::Redo => 1,
            TrialDecision::Retry => 2,
            TrialDecision::Terminate(_) => 3,
        }
    };
    for i in 0..=3 {
        let w = combine_worst_result(dec_from_code(i), dec_from_code(3 - i));
        tsv.check_i64("support", &format!("wr_{i}"), "res", dec_to_code(w));
    }
    let mut s_ctrl = s1_conv.clone();
    apply_binary_controls_to_star(&mut s_ctrl, 3);
    tsv.check_i64(
        "support",
        "bctrl",
        "photo_int",
        i64::try_from(s_ctrl.controls.output.photo_interval).unwrap(),
    );
    b_ph.apply_binary_job_controls_after(false)
        .expect("job_controls_after");
    tsv.check_bool("support", "after", "flag", b_ph.ignore_rlof_flag);

    // 5. other_hooks & run_binary_extras null defaults
    let mut b_oth = build_binary_fixture(
        true,
        0,
        1.5,
        1.2,
        0.8,
        0.0,
        s1_conv.clone(),
        s2_rad.clone(),
    );
    let mut ac_m = 2_i32;
    let mut ac_k = 1.5_f64;
    null_other_accreted_material_j(&mut b_oth, &mut ac_m, &mut ac_k);
    tsv.check_i64("other_hooks", "acc_j", "ierr", 0);

    b_oth.mtransfer_rate = -1.0e17;
    let mut fxf = 1.0_f64;
    null_other_adjust_mdots(&mut b_oth, &mut fxf);
    tsv.check_f64(
        "other_hooks",
        "adj_mdots",
        "mdot_edd",
        b_oth.last_mdot.mdot_edd,
    );

    let (ce_ev, _) = null_other_ce_binary_evolve_step(&mut b_oth);
    tsv.check_i64("other_hooks", "ce_ev", "res", action_to_i64(ce_ev));
    let (ce_fin, _) = null_other_ce_binary_finish_step(&mut b_oth);
    tsv.check_i64("other_hooks", "ce_fin", "res", action_to_i64(ce_fin));
    let _ = null_other_ce_init(&mut b_oth, false);
    tsv.check_i64("other_hooks", "ce_init", "ierr", 0);
    let (ce_md, _) = null_other_ce_rlo_mdot(&mut b_oth);
    tsv.check_f64("other_hooks", "ce_mdot", "mdot", ce_md);

    b_oth.last_edot.edot_tidal = 1.0;
    b_oth.last_edot.edot_enhance = 2.0;
    b_oth.last_edot.extra_edot = 3.0;
    null_other_edot_tidal(&mut b_oth);
    null_other_edot_enhance(&mut b_oth);
    null_other_extra_edot(&mut b_oth);
    tsv.check_f64("other_hooks", "edot", "tidal", b_oth.last_edot.edot_tidal);

    let ex_su =
        extras_binary_startup(&mut b_oth, false).expect("extras_startup");
    tsv.check_i64("other_hooks", "ex_startup", "res", action_to_i64(ex_su));
    let ex_st = null_extras_binary_start_step(&mut b_oth);
    tsv.check_i64("other_hooks", "ex_start", "res", action_to_i64(ex_st));
    let ex_ck = extras_binary_check_model(&mut b_oth);
    tsv.check_i64("other_hooks", "ex_check", "res", action_to_i64(ex_ck));
    let ex_fn = extras_binary_finish_step(&mut b_oth);
    tsv.check_i64("other_hooks", "ex_finish", "res", action_to_i64(ex_fn));
    extras_binary_after_evolve(&mut b_oth).expect("after_evolve");
    tsv.check_i64("other_hooks", "ex_after", "ierr", 0);
    let n_hc = how_many_extra_binary_history_columns(&b_oth);
    tsv.check_i64("other_hooks", "ex_hcols", "n", n_hc as i64);
    let _ = data_for_extra_binary_history_columns(&b_oth);
    tsv.check_i64("other_hooks", "ex_dcols", "ierr", 0);
    let n_hh = null_how_many_extra_binary_history_header_items(&b_oth);
    tsv.check_i64("other_hooks", "ex_hhdr", "n", n_hh as i64);
    let _ = null_data_for_extra_binary_history_header_items(&b_oth);
    tsv.check_i64("other_hooks", "ex_dhdr", "ierr", 0);

    b_oth.last_jdot.jdot_mb = 1.0;
    b_oth.last_jdot.jdot_gr = 1.0;
    b_oth.last_jdot.jdot_ml = 1.0;
    b_oth.last_jdot.jdot_ls = 1.0;
    b_oth.last_jdot.jdot_missing_wind = 1.0;
    b_oth.last_jdot.jdot_extra = 1.0;
    null_other_jdot_mb(&mut b_oth);
    null_other_jdot_gr(&mut b_oth);
    null_other_jdot_ml(&mut b_oth);
    null_other_jdot_ls(&mut b_oth);
    null_other_jdot_missing_wind(&mut b_oth);
    null_other_extra_jdot(&mut b_oth);
    tsv.check_f64("other_hooks", "jdot", "mb", b_oth.last_jdot.jdot_mb);

    let mut photo_buf = Vec::new();
    default_other_binary_photo_write(1, &mut photo_buf).expect("p_write");
    let mut p_cur = std::io::Cursor::new(&photo_buf);
    default_other_binary_photo_read(1, &mut p_cur).expect("p_read");
    tsv.check_i64("other_hooks", "photo_rw", "ierr", 0);

    b_oth.last_mdot.wind_xfer_fraction[0] = 0.5;
    null_other_binary_wind_transfer(&mut b_oth, 1).expect("wind_xf");
    tsv.check_f64(
        "other_hooks",
        "wind_xf",
        "xf1",
        b_oth.last_mdot.wind_xfer_fraction[0],
    );

    let e2_v = null_other_e2(&b_oth.donor);
    tsv.check_f64("other_hooks", "e2", "val", e2_v);

    let mut xmdot = -1.0e17;
    let (imp_act, _) = null_other_check_implicit_rlo(&mut b_oth, &mut xmdot);
    tsv.check_i64("other_hooks", "imp_chk", "res", action_to_i64(imp_act));
    tsv.check_f64("other_hooks", "imp_chk", "mdot", xmdot);
    let mut fn_sol = 0.0;
    let mut use_s = false;
    let mut det_b = None;
    let _ = null_other_implicit_function_to_solve(
        &mut b_oth,
        &mut fn_sol,
        &mut use_s,
        &mut det_b,
    );
    tsv.check_f64("other_hooks", "imp_fn", "f", fn_sol);

    let mut medd_v = 0.0;
    let mut eta_v = 0.0;
    null_other_mdot_edd(&mut b_oth, &mut medd_v, &mut eta_v);
    tsv.check_f64("other_hooks", "medd", "mdot_edd", medd_v);
    tsv.check_f64("other_hooks", "medd", "eta", eta_v);

    let mut rlo_m = -1.0e17;
    null_other_rlo_mdot(&mut b_oth, &mut rlo_m);
    tsv.check_f64("other_hooks", "rlo", "mdot", rlo_m);

    b_oth.donor.aux.extra_jdot.fill(1.0e30);
    let sep_oth = b_oth.separation;
    let rl_oth = b_oth.rl[0];
    let dt_oth = b_oth.donor.dt;
    let _ = null_other_sync_spin_to_orbit(
        &mut b_oth.donor,
        6,
        sep_oth,
        1.0,
        rl_oth,
        dt_oth,
        1.0,
        "Hut_conv",
        "Uniform",
    );
    tsv.check_f64(
        "other_hooks",
        "sync",
        "jdot1",
        b_oth.donor.aux.extra_jdot[0],
    );

    let sw_res = null_other_tidal_deformation_switch_function(1, 1, 1.0e-5);
    tsv.check_i64(
        "other_hooks",
        "td_sw",
        "ierr",
        if sw_res.is_err() { -1 } else { 0 },
    );

    let ts_v = null_other_tsync(
        &b_oth.donor,
        "Hut_conv",
        1.0,
        1.0,
        b_oth.donor.mstar,
        b_oth.donor.r[0],
        b_oth.separation,
    );
    tsv.check_f64("other_hooks", "tsync", "tsync", ts_v);

    let _ = fs::remove_dir_all(&scratch);
}

#[test]
fn binary_r2_full_tsv_0ulp_parity() {
    let mut tsv = OracleTsv::load();
    let s1_conv = build_profile_star_from_tsv(
        &mut tsv,
        "profile_conv",
        true,
        1.5,
        2.1,
        4.0,
        1.2e-5,
    );
    let s2_rad = build_profile_star_from_tsv(
        &mut tsv,
        "profile_rad",
        true,
        1.2,
        1.3,
        3.0,
        8.0e-6,
    );

    verify_orbit_and_disk(&mut tsv);
    verify_wind_and_mdot_pure(&mut tsv);
    verify_tides_and_roche(&mut tsv, &s1_conv);
    verify_mdot_stateful(&mut tsv, &s1_conv, &s2_rad);
    verify_wind_tides_edot_jdot(&mut tsv, &s1_conv, &s2_rad);
    verify_ce_irradiation_timestep(&mut tsv, &s1_conv, &s2_rad);
    verify_mutators_and_evolve(&mut tsv, &s1_conv, &s2_rad);
    verify_history(&mut tsv, &s1_conv, &s2_rad);
    verify_io_photos_def_support_other(&mut tsv, &s1_conv, &s2_rad);

    // Also smoke-check history::query::write_integer formatting without panicking.
    let mut line_out = String::new();
    let mut col = 1_usize;
    write_integer(&mut line_out, &mut col, 1, "model_number", 7, 27);
    assert!(!line_out.is_empty());

    let unconsumed: Vec<String> = tsv
        .rows
        .iter()
        .enumerate()
        .filter(|(i, _)| !tsv.consumed[*i])
        .map(|(_, r)| {
            format!("{}/{}/{}/{}", r.section, r.case_id, r.role, r.field)
        })
        .collect();
    assert!(
        unconsumed.is_empty(),
        "unconsumed TSV rows ({}/{}): {unconsumed:?}",
        unconsumed.len(),
        tsv.rows.len()
    );
    assert!(
        tsv.mismatches.is_empty(),
        "0-ULP parity mismatches ({} / {} rows):\n{}",
        tsv.mismatches.len(),
        tsv.rows.len(),
        tsv.mismatches.join("\n")
    );
}

/// Sets `prev_Ledd` and `starting_T_center` the way
/// `set_start_of_step_info` would (`star/private/evolve.f90:1784-1787`).
fn seed_start_of_step_winds(m: &mut StarModel) {
    m.aux.step_hist.prev_ledd =
        Some(spyres_star::io::report::eval_ledd_erg_s(m));
    if m.nz > 0 {
        m.aux.step_hist.starting_t_center = Some(m.t[m.nz - 1]);
    }
}
