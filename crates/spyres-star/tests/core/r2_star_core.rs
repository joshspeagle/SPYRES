// SPDX-License-Identifier: GPL-3.0-or-later
//! Round-2 `0`-ULP IEEE-754 hex oracle verification for the `star` core shard
//! (`#1592`): `star_private_def`, `star_utils`, `star/other/other_*`, and
//! `star_lib`.

#![forbid(unsafe_code)]
// Verbatim MESA arithmetic (`0.5d0*(a+b)` midpoints, 1-based cell loops over
// several parallel arrays, Fortran-style short names, full-precision decimal
// literals) and long sequential oracle sections mirror the Fortran driver.
#![allow(
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::manual_midpoint,
    clippy::unreadable_literal,
    clippy::needless_range_loop,
    clippy::cast_precision_loss,
    clippy::field_reassign_with_default
)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use spyres_chem::{NuclideCatalog, NUM_CATEGORIES};
use spyres_const::{CRAD, LSUN, M_SUN, RSUN, SECYER, STANDARD_CGRAV};
use spyres_eos::{I_LN_PGAS, NUM_EOS_BASIC_RESULTS};
use spyres_kap::NUM_KAP_FRACS;
use spyres_math::{log, log10, powi};
use spyres_net::NetGeneralInfo;
use spyres_neu::NeuFlags;
use spyres_rates::{ScreenInfo, Screening, ScreeningMode, TFactors};
use spyres_star::controls::{StarControls, StarError, StarJobControls};
use spyres_star::hydro::eqns::HenyeySystem;
use spyres_star::hydro::rotation::total_angular_momentum;
use spyres_star::inlist::runner::{ExtrasDirective, StarExtras};
use spyres_star::io::history::{default_star_history_specs, HistoryColumnSpec};
use spyres_star::io::profile::default_star_profile_specs;
use spyres_star::mesh::remove_surface_cut::remove_surface_at_cell_k;
use spyres_star::state::model::{StarModel, SurfPt};
use spyres_star::state::star_ad::{StarAdExt, StarAdOrder1};
use spyres_star::state::star_lib_ext::RemoveSurfaceEscBounds;
use spyres_star::state::star_lib_ext::{
    doing_a_restart, eval_tau_at_r, get_data_for_profile_columns, get_dt_next,
    get_model_number, get_result_reason, is_included_in_net,
    num_standard_history_columns, num_standard_profile_columns,
    replace_element_in_section, set_abundance_in_section,
    set_dir_for_logs_and_profiles, smooth_abundances_in_section,
    smooth_xa_by_boxcar_mass, star_age_from_saved_model,
    star_get_control_namelist, star_get_history_column_id,
    star_get_star_job_namelist, star_interp_xa_to_pt, star_limit_center_logp,
    star_number_from_saved_model, star_relax_dxdt_nuc_factor,
    star_relax_eps_nuc_factor, star_relax_l_center, star_relax_mass_change,
    star_relax_max_surf_dq, star_relax_opacity_factor, star_relax_opacity_max,
    star_relax_r_center, star_relax_to_xaccrete, star_relax_tsurf_factor,
    star_relax_v_center, star_remove_center_at_cell_k,
    star_remove_center_at_inner_max_abs_v, star_remove_center_by_c12_o16,
    star_remove_center_by_he4, star_remove_center_by_infall_kms,
    star_remove_center_by_logrho, star_remove_center_by_mass_gm,
    star_remove_center_by_radius_cm, star_remove_center_by_si28,
    star_remove_center_by_ye, star_remove_center_to_reduce_co56_ni56,
    star_remove_fe_core, star_remove_surface_at_he_core_boundary,
    star_remove_surface_by_density, star_remove_surface_by_mass_fraction_q,
    star_remove_surface_by_mass_gm, star_remove_surface_by_optical_depth,
    star_remove_surface_by_pressure, star_remove_surface_by_radius_cm,
    star_remove_surface_by_v_surf_div_cs,
    star_remove_surface_by_v_surf_div_v_escape,
    star_remove_surface_by_v_surf_km_s, star_replace_element,
    star_set_abundance, star_set_age, star_set_control_namelist,
    star_set_j_rot_flag, star_set_star_job_namelist, star_uniform_xa_from_file,
    star_write_controls, star_zero_alpha_rti, star_zero_inner_v_by_mass_gm,
    star_zones, uniform_mix_envelope_down_to_t, uniform_mix_section,
    write_star_job, write_star_job_id,
};
use spyres_star::state::star_lib_tdc::JRotFlagState;
use spyres_star::state::star_other_a::{
    default_other_adjust_mlt_gradt_fraction,
    default_other_after_set_mixing_info, default_other_after_solver_setmatrix,
    default_other_astero_freq_corr, default_other_brunt,
    default_other_build_initial_model, default_other_diffusion_factor,
    default_other_energy, default_other_energy_implicit,
    null_other_accreting_state, null_other_adjust_mdot, null_other_am_mixing,
    null_other_brunt_smoothing, null_other_close_gaps, null_other_d_mix,
    null_other_diffusion, null_other_diffusion_coefficients,
    null_other_eps_grav, null_other_eval_fp_ft, null_other_gradr_factor,
    null_other_j_for_adjust_j_lost,
};
use spyres_star::state::star_other_b::{
    default_other_mesh_delta_coeff_factor, default_other_momentum,
    default_other_momentum_implicit, default_other_net_derivs,
    default_other_opacity_factor, default_other_photo_read,
    default_other_photo_write, default_other_pressure, default_other_rate_get,
    default_other_remove_surface, default_other_screening,
    default_other_solver_monitor, default_other_torque,
    default_other_torque_implicit, how_many_other_mesh_fcns,
    null_how_many_other_mesh_fcns, null_other_kap_get,
    null_other_kap_get_op_mono, null_other_mesh_fcn_data,
    null_other_mlt_results, null_other_net_get, null_other_neu,
    null_other_overshooting_scheme, null_other_split_burn,
    null_other_surface_pt, null_other_timestep_limit, null_other_wind,
    other_mesh_fcn_data, MltResultsOut,
};
use spyres_star::state::star_private_def::{
    star_private_def_init, stardata_init, StarDataInitConfig,
};
use spyres_star::state::star_utils_ext::{
    cooling_time_scale, do_boxcar_mixing, eps_nuc_time_scale,
    eval_cell_section_total_energy, eval_integrated_total_energy_profile,
    foreach_cell, get_ladv, get_lconv, get_log_concentration, get_lrad,
    get_phi_joss, get_tau_at_r, lookup_nameofequ, lookup_nameofvar,
    qhse_time_scale, reset_epsnuc_vectors, save_eqn_dxa_partials,
    set_zero_alpha_rti, smooth_abundances, tau_eff,
};

const ORACLE_TSV: &str = include_str!(
    "../../../../benchmarks/fortran_mesa/star_core_r2_oracles/mesa_26_4_1_star_core_r2_oracles.tsv"
);

struct TestExtras;
impl StarExtras for TestExtras {}

#[derive(Debug, Clone)]
struct OracleRow {
    part: String,
    raw_bits_hex: String,
    decimal: String,
}

struct OracleTable {
    rows: BTreeMap<(String, String, String), OracleRow>,
    seen: BTreeSet<(String, String, String)>,
    failures: Vec<String>,
}

impl OracleTable {
    fn parse() -> Self {
        let mut rows = BTreeMap::new();
        let mut saw_header = false;
        for line in ORACLE_TSV.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            if !saw_header {
                saw_header = true;
                assert!(
                    trimmed.starts_with("case_id\t"),
                    "unexpected TSV header: {trimmed}"
                );
                continue;
            }
            let parts: Vec<&str> = line.split('\t').collect();
            assert_eq!(parts.len(), 6, "malformed TSV row: {line}");
            let key = (
                parts[0].to_owned(),
                parts[1].to_owned(),
                parts[2].to_owned(),
            );
            let row = OracleRow {
                part: parts[3].to_owned(),
                raw_bits_hex: parts[4].to_owned(),
                decimal: parts[5].to_owned(),
            };
            assert!(rows.insert(key, row).is_none(), "duplicate oracle key");
        }
        Self {
            rows,
            seen: BTreeSet::new(),
            failures: Vec::new(),
        }
    }

    fn has(&self, cid: &str, role: &str, field: &str) -> bool {
        self.rows.contains_key(&(
            cid.to_owned(),
            role.to_owned(),
            field.to_owned(),
        ))
    }

    fn get(&mut self, cid: &str, role: &str, field: &str) -> OracleRow {
        let key = (cid.to_owned(), role.to_owned(), field.to_owned());
        let row = self
            .rows
            .get(&key)
            .unwrap_or_else(|| panic!("missing oracle row {key:?}"))
            .clone();
        self.seen.insert(key);
        row
    }

    fn assert_r(&mut self, cid: &str, field: &str, actual: f64) {
        let row = self.get(cid, "out", field);
        assert_eq!(row.part, "val", "expected val part for {cid}.{field}");
        let hex = row
            .raw_bits_hex
            .strip_prefix("0x")
            .expect("0x prefix on hex");
        let exp_bits = u64::from_str_radix(hex, 16).expect("valid hex");
        let act_bits = actual.to_bits();
        if act_bits != exp_bits {
            self.failures.push(format!(
                "0-ULP mismatch for {cid}.{field}: actual={actual:.17e} (0x{act_bits:016X}), expected={} ({})",
                row.decimal, row.raw_bits_hex
            ));
        }
    }

    fn assert_r_idx(
        &mut self,
        cid: &str,
        field: &str,
        idx1: usize,
        actual: f64,
    ) {
        self.assert_r(cid, &format!("{field}_{idx1}"), actual);
    }

    fn assert_i(&mut self, cid: &str, field: &str, actual: i64) {
        let row = self.get(cid, "out", field);
        assert_eq!(row.part, "i64", "expected i64 part for {cid}.{field}");
        let exp: i64 = row.decimal.parse().expect("valid i64");
        if actual != exp {
            self.failures.push(format!(
                "int mismatch for {cid}.{field}: actual={actual}, expected={exp}"
            ));
        }
    }

    fn assert_b(&mut self, cid: &str, field: &str, actual: bool) {
        self.assert_i(cid, field, i64::from(actual));
    }

    fn assert_str(&mut self, cid: &str, field: &str, actual: &str) {
        let row = self.get(cid, "out", field);
        assert_eq!(row.part, "str", "expected str part for {cid}.{field}");
        if actual != row.decimal {
            self.failures.push(format!(
                "str mismatch for {cid}.{field}: actual={actual:?}, expected={:?}",
                row.decimal
            ));
        }
    }

    fn assert_ierr_ok(&mut self, cid: &str, field: &str, is_ok: bool) {
        let row = self.get(cid, "out", field);
        let exp: i64 = row.decimal.parse().expect("valid i64");
        if is_ok != (exp == 0) {
            self.failures.push(format!(
                "Result parity mismatch for {cid}.{field}: expected ierr={exp}, got is_ok={is_ok}"
            ));
        }
    }

    fn finish(self) {
        assert_eq!(
            self.seen.len(),
            self.rows.len(),
            "unconsumed oracle rows: {:?}",
            self.rows
                .keys()
                .filter(|k| !self.seen.contains(*k))
                .collect::<Vec<_>>()
        );
        assert!(
            self.failures.is_empty(),
            "{} oracle mismatch(es):\n{}",
            self.failures.len(),
            self.failures.join("\n")
        );
    }
}

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let path = std::env::temp_dir().join(format!(
            "spyres_star_core_{tag}_{}_{stamp}",
            std::process::id()
        ));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn build_synth_model() -> StarModel {
    let nz = 12_usize;
    let cat = NuclideCatalog::builtin_ref();
    let iso_names = ["h1", "he3", "he4", "c12", "n14", "o16", "ne20", "mg24"];
    let chem_ids: Vec<usize> = iso_names
        .iter()
        .map(|name| cat.get_nuclide_index(name).expect("known nuclide"))
        .collect();

    let mut ctrl = StarControls::default();
    ctrl.rti_flag = true;
    ctrl.u_flag = false;
    ctrl.zbase = 0.02;
    let mut model =
        StarModel::new(nz, chem_ids, StarJobControls::default(), ctrl);
    model.override_kap_config_with("test:r2_star_core", "test setup", |__cfg| {
        __cfg.zbase = 0.02;
    }).unwrap();
    model.generations = 1;
    model.layout.i_alpha_rti = Some(model.layout.nvar_hydro - 1);

    let dq_vals = [
        0.02, 0.03, 0.05, 0.08, 0.10, 0.12, 0.14, 0.14, 0.12, 0.10, 0.06, 0.04,
    ];
    model.model_number = 10;
    model.star_age = 1.25e9;
    model.time_sec = 1.25e9 * SECYER;
    model.dt = 1.0e12;
    model.dt_next = 2.0e12;
    model.m_center = 0.0;
    model.r_center = 0.0;
    model.l_center = 0.0;
    model.v_center = 0.0;
    model.mstar = M_SUN;
    model.xmstar = M_SUN;
    model.dq = dq_vals.to_vec();
    // `set_qs` (`star/private/star_utils.f90:712-752`).
    let mut q = std::mem::take(&mut model.q);
    let mut dq = std::mem::take(&mut model.dq);
    spyres_star::state::star_utils_mesh::set_qs(&model, nz, &mut q, &mut dq)
        .expect("set_qs");
    model.q = q;
    model.dq = dq;

    let nvar_h = model.layout.nvar_hydro;
    let species = model.species;
    model.energy.resize(nz, 0.0);
    model.aux.alpha_rti.resize(nz, 0.0);
    model.u.resize(nz, 0.0);
    model.v.resize(nz, 0.0);
    model.v_start.resize(nz, 0.0);
    model.aux.u_face_start.resize(nz, 0.0);
    model.tau.resize(nz, 0.0);
    model.j_rot.resize(nz, 0.0);
    model.aux.mixing.l_conv.resize(nz, 0.0);
    model.aux.rsp.lc_rsp.resize(nz, 0.0);
    model.cp.resize(nz, 0.0);
    model.opacity.resize(nz, 0.0);
    model.scale_height.resize(nz, 0.0);
    model.cgrav.resize(nz, 0.0);
    model.eps_nuc.resize(nz, 0.0);
    model.d_epsnuc_dlnd.resize(nz, 0.0);
    model.d_epsnuc_dlnt.resize(nz, 0.0);
    model.d_epsnuc_dx.resize(species * nz, 0.0);
    model
        .aux
        .eps_nuc_categories
        .resize(nz, [0.0; NUM_CATEGORIES]);
    model.dxdt_nuc.resize(species * nz, 0.0);
    model.d_dxdt_nuc_dlnd.resize(species * nz, 0.0);
    model.d_dxdt_nuc_dlnt.resize(species * nz, 0.0);
    model.d_dxdt_nuc_dx.resize(species * species * nz, 0.0);
    model.eps_nuc_neu_total.resize(nz, 0.0);
    model.pgas.resize(nz, 0.0);
    model.prad.resize(nz, 0.0);
    model.peos.resize(nz, 0.0);
    model.ln_peos.resize(nz, 0.0);
    model.eos_d_dlnt.resize(nz, [0.0; NUM_EOS_BASIC_RESULTS]);
    model.rmid.resize(nz, 0.0);
    model.aux.u_face_ad.resize(nz, StarAdOrder1::ZERO);
    model.ln_r.resize(nz, 0.0);
    model.ln_t.resize(nz, 0.0);
    model.lnd.resize(nz, 0.0);
    model.m_grav.resize(nz, 0.0);
    model.brunt_n2.resize(nz, 0.0);

    for k in 0..nz {
        let kf = f64::from(u32::try_from(k).expect("small k"));
        let rem = f64::from(u32::try_from(nz - 1 - k).expect("small rem"));
        model.dm[k] = model.dq[k] * model.xmstar;
        model.m[k] = model.m_center + model.q[k] * model.xmstar;
        model.m_grav[k] = model.m[k];
        model.dm_bar[k] = if k == 0 {
            0.5 * model.dm[0]
        } else {
            0.5 * (model.dm[k - 1] + model.dm[k])
        };
        let f_r = 1.0 - 0.075 * kf;
        model.r[k] = RSUN * f_r;
        let r_in = if k + 1 < nz {
            RSUN * (1.0 - 0.075 * (kf + 1.0))
        } else {
            model.r_center
        };
        model.rmid[k] = 0.5 * (model.r[k] + r_in);
        model.ln_r[k] = log(model.r[k]);
        model.t[k] = 6.0e3 * powi(2.0, i32::try_from(k).expect("small k"));
        model.ln_t[k] = log(model.t[k]);
        model.rho[k] = 1.0e-7 * powi(4.0, i32::try_from(k).expect("small k"));
        model.lnd[k] = log(model.rho[k]);
        model.prad[k] = (CRAD / 3.0) * powi(model.t[k], 4);
        model.pgas[k] = 1.0e5 * powi(3.0, i32::try_from(k).expect("small k"));
        model.peos[k] = model.pgas[k] + model.prad[k];
        model.ln_peos[k] = log(model.peos[k]);
        model.eos_d_dlnt[k][I_LN_PGAS] = 1.0;
        model.cp[k] = 2.5e8;
        model.opacity[k] = 0.4 + 0.05 * (kf + 1.0);
        model.scale_height[k] = 1.0e9 * f_r;
        model.cgrav[k] = STANDARD_CGRAV;
        model.eps_nuc[k] = 10.0 * (kf + 1.0);
        model.lum[k] = LSUN * (1.0 - 0.05 * kf);
        model.aux.mixing.l_conv[k] = 0.25 * model.lum[k];
        model.aux.rsp.lc_rsp[k] = 0.15 * model.lum[k];
        model.v[k] = 1.0e4 * rem;
        model.v_start[k] = 0.5 * model.v[k];
        model.u[k] = 2.0e4 * rem;
        model.aux.u_face_ad[k] = StarAdOrder1::constant(1.5e4 * rem);
        model.aux.u_face_start[k] = 1.0e4 * rem;
        model.tau[k] = 0.6666666666666666 + 10.0 * kf;
        model.j_rot[k] = 1.0e15 * f_r;
        model.energy[k] = 1.0e14 * (kf + 1.0);
        model.aux.alpha_rti[k] = 0.0;

        let xh_base = k * nvar_h;
        model.xh[xh_base + model.layout.i_lnd] = model.lnd[k];
        model.xh[xh_base + model.layout.i_lnt] = model.ln_t[k];
        model.xh[xh_base + model.layout.i_lnr] = model.ln_r[k];
        model.xh[xh_base + model.layout.i_lum] = model.lum[k];

        let mut row_xa = [
            0.72 - 0.03 * kf,
            0.001,
            0.259 + 0.03 * kf,
            0.004,
            0.002,
            0.010,
            0.002,
            0.002,
        ];
        let xsum: f64 = row_xa.iter().sum();
        for (j, val) in row_xa.iter_mut().enumerate() {
            *val /= xsum;
            model.xa[k * species + j] = *val;
        }
    }
    model
}

#[test]
fn star_core_r2_matches_mesa_26_4_1_hex_oracles_at_zero_ulp() {
    let mut table = OracleTable::parse();
    let tmp = TempDirGuard::new("r2");
    let data_dir = tmp.path.join("data");
    fs::create_dir_all(&data_dir).expect("mkdir data");
    fs::write(data_dir.join("version_number"), "r26.4.1\n")
        .expect("write version");

    let mut model = build_synth_model();

    verify_private_def_and_utils(&mut table, &mut model, &tmp.path);
    verify_other_hooks(&mut table, &mut model);
    verify_star_lib(&mut table, &mut model, &tmp.path);

    table.finish();
}

fn verify_private_def_and_utils(
    t: &mut OracleTable,
    m: &mut StarModel,
    work_dir: &Path,
) {
    let cfg = StarDataInitConfig {
        my_mesa_dir: work_dir.to_str().expect("utf8 work_dir"),
        ..Default::default()
    };
    let sd = stardata_init(&cfg);
    t.assert_ierr_ok("spd_init_1", "ierr_init", sd.is_ok());
    let sd = sd.expect("stardata_init");
    let tbl = star_private_def_init().expect("star_private_def_init");
    t.assert_i(
        "spd_init_1",
        "nvar_hydro_def",
        i64::try_from(m.layout.nvar_hydro).expect("i64"),
    );
    t.assert_i(
        "spd_init_1",
        "result_reason_max",
        i64::try_from(sd.result_reason_str.len()).expect("i64"),
    );
    t.assert_i(
        "spd_init_1",
        "t_code_max",
        i64::try_from(tbl.termination_code_str.len()).expect("i64"),
    );
    t.assert_i(
        "spd_init_1",
        "num_categories",
        i64::try_from(NUM_CATEGORIES).expect("i64"),
    );
    t.assert_i(
        "spd_init_1",
        "i_lnPgas",
        i64::try_from(I_LN_PGAS + 1).expect("i64"),
    );
    t.assert_str("spd_init_1", "term_max_age", &tbl.termination_code_str[0]);
    t.assert_str(
        "spd_init_1",
        "term_extras_chk",
        &tbl.termination_code_str[122],
    );
    t.assert_str("spd_init_1", "reason_max_age", &sd.result_reason_str[0]);

    // foreach_cell
    let nz = m.nz;
    m.eps_nuc.fill(0.0);
    let mut do1 = |model: &mut StarModel, k: usize| -> Result<(), StarError> {
        let kf = f64::from(u32::try_from(k + 1).expect("k+1"));
        model.eps_nuc[k] = kf * 1.25;
        Ok(())
    };
    let res_s = foreach_cell(m, 2, 2, false, &mut do1);
    t.assert_ierr_ok("su_foreach_1", "ierr_single", res_s.is_ok());
    t.assert_r("su_foreach_1", "scratch_3", m.eps_nuc[2]);
    let res_rev = foreach_cell(m, 4, 1, false, &mut do1);
    t.assert_ierr_ok("su_foreach_1", "ierr_rev", res_rev.is_ok());
    let res_seq = foreach_cell(m, 0, nz - 1, false, &mut do1);
    t.assert_ierr_ok("su_foreach_1", "ierr_seq", res_seq.is_ok());
    for k in 0..nz {
        t.assert_r_idx("su_foreach_1", "scratch_seq", k + 1, m.eps_nuc[k]);
    }
    m.eps_nuc.fill(0.0);
    let res_omp = foreach_cell(m, 0, nz - 1, true, &mut do1);
    t.assert_ierr_ok("su_foreach_1", "ierr_omp", res_omp.is_ok());
    for k in 0..nz {
        t.assert_r_idx("su_foreach_1", "scratch_omp", k + 1, m.eps_nuc[k]);
    }

    // smooth_abundances
    let xa_save = m.xa.clone();
    let sm = smooth_abundances(m, 2, 0, nz - 2);
    t.assert_ierr_ok("su_smooth_1", "ierr", sm.is_ok());
    for k in 0..nz {
        t.assert_r_idx("su_smooth_1", "xa1", k + 1, m.xa[k * m.species]);
        t.assert_r_idx("su_smooth_1", "xa3", k + 1, m.xa[k * m.species + 2]);
    }
    m.xa.clone_from(&xa_save);

    // do_boxcar_mixing
    let bm = do_boxcar_mixing(m, 0.20, 0.85, 0.15, 2);
    t.assert_ierr_ok("su_boxcar_1", "ierr", bm.is_ok());
    for k in 0..nz {
        t.assert_r_idx("su_boxcar_1", "xa1", k + 1, m.xa[k * m.species]);
        t.assert_r_idx("su_boxcar_1", "xa3", k + 1, m.xa[k * m.species + 2]);
    }
    m.xa.clone_from(&xa_save);

    // get_tau_at_r
    let tau_r1 = get_tau_at_r(m, 0.85 * m.r[0]);
    t.assert_ierr_ok("su_tau_r_1", "ierr", tau_r1.is_ok());
    t.assert_r("su_tau_r_1", "tau", tau_r1.expect("tau_r1"));
    let tau_r2 = get_tau_at_r(m, m.r[0] * 1.1);
    t.assert_ierr_ok("su_tau_r_2", "ierr_hi", tau_r2.is_ok());
    t.assert_r("su_tau_r_2", "tau_hi", tau_r2.expect("tau_r2"));

    // reset_epsnuc_vectors
    m.eps_nuc.fill(1.5e3);
    m.d_epsnuc_dlnd.fill(2.0);
    m.d_epsnuc_dlnt.fill(3.0);
    m.d_epsnuc_dx.fill(0.5);
    m.aux.eps_nuc_categories.fill([4.0; NUM_CATEGORIES]);
    m.dxdt_nuc.fill(1.0e-4);
    m.eps_nuc_neu_total.fill(10.0);
    m.d_dxdt_nuc_dlnd.fill(0.1);
    m.d_dxdt_nuc_dlnt.fill(0.2);
    reset_epsnuc_vectors(m).expect("reset_epsnuc_vectors");
    t.assert_r("su_reset_eps_1", "eps_nuc_1", m.eps_nuc[0]);
    t.assert_r(
        "su_reset_eps_1",
        "dxdt_nuc_1",
        m.dxdt_nuc[(nz - 1) * m.species],
    );
    t.assert_r(
        "su_reset_eps_1",
        "eps_cat_1",
        m.aux.eps_nuc_categories[0][0],
    );
    t.assert_r("su_reset_eps_1", "eps_neu_nz", m.eps_nuc_neu_total[nz - 1]);

    // save_eqn_dxa_partials
    let nvar = m.layout.nvar_total;
    let sp = m.species;
    let dxam1: Vec<f64> = (1..=sp).map(|j| 0.01 * (j as f64)).collect();
    let dxa00: Vec<f64> = (1..=sp).map(|j| -0.02 * (j as f64)).collect();
    let dxap1: Vec<f64> = (1..=sp).map(|j| 0.03 * (j as f64)).collect();
    let mut sys = HenyeySystem::new(nz, nvar, vec![1.0; nz * nvar]);
    let sdxa = save_eqn_dxa_partials(
        m, &mut sys, 3, 0, sp, &dxam1, &dxa00, &dxap1, "test",
    );
    t.assert_ierr_ok("su_save_dxa_1", "ierr", sdxa.is_ok());
    let nh = m.layout.nvar_hydro;
    let blk_sz = nvar * nvar;
    for j in 0..sp {
        let col = nh + j;
        t.assert_r_idx(
            "su_save_dxa_1",
            "ublk",
            j + 1,
            sys.ublk[3 * blk_sz + col],
        );
        t.assert_r_idx(
            "su_save_dxa_1",
            "dblk",
            j + 1,
            sys.dblk[3 * blk_sz + col],
        );
        t.assert_r_idx(
            "su_save_dxa_1",
            "lblk",
            j + 1,
            sys.lblk[3 * blk_sz + col],
        );
    }

    // tau_eff
    for k in 1..=3 {
        let idx = k * 3 - 2;
        t.assert_r_idx(
            "su_tau_eff_1",
            "tau_eff",
            idx,
            tau_eff(m, idx - 1).expect("tau_eff"),
        );
    }

    // get_Lrad, get_Lconv, get_Ladv
    m.override_controls_with("test:r2_star_core", "test setup", |__cfg| {
        __cfg.u_flag = false;
        __cfg.v_flag = true;
        __cfg.rsp_flag = false;
        __cfg.rsp2_flag = false;
    }).unwrap();
    for k in 0..4 {
        t.assert_r_idx(
            "su_lum_1",
            "lconv",
            k + 1,
            get_lconv(m, k).expect("lconv"),
        );
        t.assert_r_idx(
            "su_lum_1",
            "lrad",
            k + 1,
            get_lrad(m, k).expect("lrad"),
        );
        t.assert_r_idx(
            "su_lum_1",
            "ladv_v",
            k + 1,
            get_ladv(m, k).expect("ladv"),
        );
    }
    m.override_controls_with("test:r2_star_core", "test setup", |__cfg| {
        __cfg.u_flag = true;
    }).unwrap();
    t.assert_r("su_lum_1", "ladv_u3", get_ladv(m, 2).expect("ladv_u3"));
    m.override_controls_with("test:r2_star_core", "test setup", |__cfg| {
        __cfg.u_flag = false;
    }).unwrap();

    // eval_integrated_total_energy_profile & eval_cell_section_total_energy
    let mut e_prof = vec![0.0; nz];
    let res_in = eval_integrated_total_energy_profile(m, &mut e_prof, 1);
    t.assert_ierr_ok("su_energy_1", "ierr_inward", res_in.is_ok());
    for k in 0..nz {
        t.assert_r_idx("su_energy_1", "e_inward", k + 1, e_prof[k]);
    }
    let res_out = eval_integrated_total_energy_profile(m, &mut e_prof, -1);
    t.assert_ierr_ok("su_energy_1", "ierr_outward", res_out.is_ok());
    for k in 0..nz {
        t.assert_r_idx("su_energy_1", "e_outward", k + 1, e_prof[k]);
    }
    let sec = eval_cell_section_total_energy(m, 1, nz - 2).expect("sec");
    t.assert_r("su_energy_1", "cell_section", sec);

    // get_log_concentration, get_phi_Joss
    for j in 0..3 {
        t.assert_r_idx(
            "su_conc_1",
            "log_c",
            j + 1,
            get_log_concentration(m, j, 3).expect("conc"),
        );
    }
    for k in 1..=3 {
        let idx = k * 3;
        t.assert_r_idx(
            "su_phi_1",
            "phi_joss",
            idx,
            get_phi_joss(m, idx - 1).expect("phi"),
        );
    }

    // lookup_nameofvar, lookup_nameofequ
    t.assert_i(
        "su_lookup_1",
        "var_lnT",
        i64::try_from(lookup_nameofvar(m, "lnT")).expect("i64"),
    );
    t.assert_i(
        "su_lookup_1",
        "var_missing",
        i64::try_from(lookup_nameofvar(m, "no_such_var")).expect("i64"),
    );
    t.assert_i(
        "su_lookup_1",
        "equ_dlnT",
        i64::try_from(lookup_nameofequ(m, "equ_dlnT_dm")).expect("i64"),
    );
    t.assert_i(
        "su_lookup_1",
        "equ_missing",
        i64::try_from(lookup_nameofequ(m, "no_such_equ")).expect("i64"),
    );

    // time scales
    m.override_controls_with("test:r2_star_core", "test setup", |__cfg| {
        __cfg.v_flag = true;
    }).unwrap();
    t.assert_r(
        "su_tscales_1",
        "qhse_v",
        qhse_time_scale(m, 3).expect("qhse"),
    );
    m.override_controls_with("test:r2_star_core", "test setup", |__cfg| {
        __cfg.v_flag = false;
        __cfg.u_flag = true;
    }).unwrap();
    t.assert_r(
        "su_tscales_1",
        "qhse_u",
        qhse_time_scale(m, 3).expect("qhse"),
    );
    m.override_controls_with("test:r2_star_core", "test setup", |__cfg| {
        __cfg.u_flag = false;
    }).unwrap();
    t.assert_r(
        "su_tscales_1",
        "qhse_0",
        qhse_time_scale(m, 3).expect("qhse"),
    );
    m.eps_nuc[3] = 1.25e2;
    t.assert_r(
        "su_tscales_1",
        "eps_nuc_ts",
        eps_nuc_time_scale(m, 3).expect("eps"),
    );
    t.assert_r(
        "su_tscales_1",
        "cooling_ts",
        cooling_time_scale(m, 3).expect("cool"),
    );

    // set_zero_alpha_RTI
    m.override_controls_with("test:r2_star_core", "test setup", |__cfg| {
        __cfg.u_flag = true;
    }).unwrap();
    m.aux.alpha_rti.fill(0.5);
    let ia = m.layout.i_alpha_rti.expect("i_alpha_rti");
    for k in 0..nz {
        m.xh[k * nh + ia] = 0.5;
    }
    let rti_res = set_zero_alpha_rti(m);
    t.assert_ierr_ok("su_rti_1", "ierr", rti_res.is_ok());
    t.assert_r("su_rti_1", "alpha_1", m.aux.alpha_rti[0]);
    t.assert_r("su_rti_1", "xh_rti_nz", m.xh[(nz - 1) * nh + ia]);
    m.override_controls_with("test:r2_star_core", "test setup", |__cfg| {
        __cfg.u_flag = false;
    }).unwrap();

    // interp_xa_to_pt
    let x15 = star_interp_xa_to_pt(&m.xa, sp, 1, 4, nz, &m.dq, "oracle")
        .expect("x15");
    t.assert_r("su_interp_1", "xa_pt_1_5", x15);
    let x05 = star_interp_xa_to_pt(&m.xa, sp, 0, 4, nz, &m.dq, "oracle_zero")
        .expect("x05");
    t.assert_r("su_interp_1", "xa_pt_0_5", x05);

    // total_angular_momentum
    m.override_controls_with("test:r2_star_core", "test setup", |__cfg| {
        __cfg.rotation_flag = false;
    }).unwrap();
    t.assert_r("su_jrot_1", "j_off", total_angular_momentum(m));
    m.override_controls_with("test:r2_star_core", "test setup", |__cfg| {
        __cfg.rotation_flag = true;
    }).unwrap();
    t.assert_r("su_jrot_1", "j_on", total_angular_momentum(m));
    m.override_controls_with("test:r2_star_core", "test setup", |__cfg| {
        __cfg.rotation_flag = false;
    }).unwrap();
}

fn verify_other_hooks(t: &mut OracleTable, m: &mut StarModel) {
    let nz = m.nz;
    let (e_tot, _, _) = null_other_accreting_state(m);
    t.assert_ierr_ok("oth_acc_1", "ierr", true);
    t.assert_r("oth_acc_1", "e_tot", e_tot);

    t.assert_ierr_ok("oth_mdot_1", "ierr", null_other_adjust_mdot(m).is_ok());

    t.assert_ierr_ok(
        "oth_gradt_1",
        "ierr",
        default_other_adjust_mlt_gradt_fraction(m).is_ok(),
    );
    t.assert_r("oth_gradt_1", "f1", 0.0);

    t.assert_ierr_ok(
        "oth_mixinfo_1",
        "ierr",
        default_other_after_set_mixing_info(m).is_ok(),
    );
    t.assert_ierr_ok(
        "oth_setmat_1",
        "ierr",
        default_other_after_solver_setmatrix(m).is_ok(),
    );
    t.assert_ierr_ok("oth_am_1", "ierr", null_other_am_mixing(m).is_ok());
    t.assert_ierr_ok(
        "oth_astero_1",
        "ierr",
        default_other_astero_freq_corr(m).is_ok(),
    );

    m.brunt_n2.fill(1.0e-4);
    let r_brunt = default_other_brunt(m);
    t.assert_ierr_ok("oth_brunt_1", "ierr", r_brunt.is_ok());
    t.assert_r("oth_brunt_1", "brunt_1", m.brunt_n2[0]);

    t.assert_ierr_ok(
        "oth_bsm_1",
        "ierr",
        null_other_brunt_smoothing(m).is_ok(),
    );
    t.assert_ierr_ok(
        "oth_bim_1",
        "ierr",
        default_other_build_initial_model(m).is_ok(),
    );
    t.assert_ierr_ok(
        "oth_gaps_1",
        "ierr",
        null_other_close_gaps(m, 1, 0.1).is_ok(),
    );
    t.assert_ierr_ok("oth_dmix_1", "ierr", null_other_d_mix(m).is_ok());
    t.assert_ierr_ok(
        "oth_diff_1",
        "ierr",
        null_other_diffusion(m, 1.0e5).is_ok(),
    );

    let mut ddiff = vec![0.0; 4];
    let mut kdiff = vec![0.0; 4];
    let mut zdiff = vec![0.0; 4];
    let mut zdiff1 = vec![0.0; 4];
    let mut zdiff2 = vec![0.0; 4];
    let mut ath = vec![0.0; 4];
    null_other_diffusion_coefficients(
        m,
        0,
        2,
        2,
        1.0,
        1.0e7,
        &[1.0, 4.0],
        &[0.7, 0.3],
        &[1.0, 2.0],
        &[0.7, 0.3],
        &[1.0, 2.0],
        &[0.7, 0.075],
        &mut ddiff,
        &mut kdiff,
        &mut zdiff,
        &mut zdiff1,
        &mut zdiff2,
        &mut ath,
    );
    t.assert_r("oth_dcoeff_1", "ddiff_11", ddiff[0]);

    let mut dfac = vec![1.0; m.controls.diffusion.diffusion_num_classes * nz];
    t.assert_ierr_ok(
        "oth_dfac_1",
        "ierr",
        default_other_diffusion_factor(m, &mut dfac).is_ok(),
    );
    t.assert_r("oth_dfac_1", "v_1", dfac[0]);

    t.assert_ierr_ok("oth_eng_1", "ierr", default_other_energy(m).is_ok());
    t.assert_r("oth_eng_1", "extra_heat_1", 0.0);
    t.assert_ierr_ok(
        "oth_engimp_1",
        "ierr",
        default_other_energy_implicit(m).is_ok(),
    );
    t.assert_ierr_ok(
        "oth_epsg_1",
        "ierr",
        null_other_eps_grav(m, 0, 1.0e5).is_ok(),
    );

    let (mut fp, mut ft) = (StarAdOrder1::ZERO, StarAdOrder1::ZERO);
    let (mut rp, mut re) = (1.0e10, 1.0e10);
    let r_fp = null_other_eval_fp_ft(
        m, 0, 1.0e32, 1.0e10, 1.0, 0.0, &mut fp, &mut ft, &mut rp, &mut re,
        false,
    );
    t.assert_ierr_ok("oth_fpft_1", "ierr", r_fp.is_ok());
    t.assert_r("oth_fpft_1", "fp", fp.val);
    t.assert_r("oth_fpft_1", "ft", ft.val);

    let mut grf = vec![0.0; nz];
    t.assert_ierr_ok(
        "oth_gradr_1",
        "ierr",
        null_other_gradr_factor(m, &mut grf).is_ok(),
    );
    t.assert_r("oth_gradr_1", "gradr_1", grf[0]);

    let mut jl = 0.0;
    let r_jl = null_other_j_for_adjust_j_lost(m, 1.0e48, &mut jl);
    t.assert_ierr_ok("oth_jloss_1", "ierr", r_jl.is_ok());
    t.assert_r("oth_jloss_1", "j_lost", jl);

    let mut kfracs = [0.0; NUM_KAP_FRACS];
    let (mut kap, mut dkr, mut dkt) = (0.0, 0.0, 0.0);
    let mut dkxa = vec![0.0; m.species];
    let r_kap = null_other_kap_get(
        m,
        0,
        0,
        m.species,
        &m.chem_id,
        &m.net_iso,
        &m.xa[..m.species],
        -1.0,
        7.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        &mut kfracs,
        &mut kap,
        &mut dkr,
        &mut dkt,
        &mut dkxa,
    );
    t.assert_ierr_ok("oth_kap_1", "ierr", r_kap.is_ok());
    t.assert_r("oth_kap_1", "kap", kap);

    let r_km = null_other_kap_get_op_mono(
        0,
        1.1,
        -1.0,
        7.0,
        false,
        2,
        &[1, 2],
        &[0.9, 0.1],
        &[1.0, 1.0],
        false,
        &mut kap,
        &mut dkr,
        &mut dkt,
    );
    t.assert_ierr_ok("oth_kapmono_1", "ierr", r_km.is_ok());
    t.assert_r("oth_kapmono_1", "kap", kap);

    let mut mdc = vec![0.0; nz];
    t.assert_ierr_ok(
        "oth_meshdc_1",
        "ierr",
        default_other_mesh_delta_coeff_factor(m, &mut mdc).is_ok(),
    );
    t.assert_r("oth_meshdc_1", "factor_1", mdc[0]);

    t.assert_i(
        "oth_hm_mesh_null",
        "n",
        i64::try_from(null_how_many_other_mesh_fcns(m)).expect("i64"),
    );
    t.assert_i(
        "oth_hm_mesh",
        "n",
        i64::try_from(how_many_other_mesh_fcns(m)).expect("i64"),
    );
    let mut mnames = vec![String::new()];
    let mut mxa = vec![true];
    let mut mvals = vec![0.0; nz];
    t.assert_ierr_ok(
        "oth_mesh_null",
        "ierr",
        null_other_mesh_fcn_data(m, 1, &mut mnames, &mut mxa, &mut mvals)
            .is_ok(),
    );
    t.assert_ierr_ok(
        "oth_mesh_data",
        "ierr",
        other_mesh_fcn_data(m, 1, &mut mnames, &mut mxa, &mut mvals).is_ok(),
    );
    t.assert_b("oth_mesh_data", "is_xa", mxa[0]);
    t.assert_r("oth_mesh_data", "val_1", mvals[0]);
    t.assert_r("oth_mesh_data", "val_nz", mvals[nz - 1]);

    let ad_in = StarAdOrder1::constant(1.0);
    let mut mlt_out = MltResultsOut::default();
    let r_mlt = null_other_mlt_results(
        m,
        0,
        "Cox",
        ad_in,
        ad_in,
        ad_in,
        ad_in,
        ad_in,
        ad_in,
        ad_in,
        ad_in,
        ad_in,
        ad_in,
        ad_in,
        ad_in,
        ad_in,
        1,
        0.7,
        STANDARD_CGRAV,
        M_SUN,
        0.0,
        2.0,
        0.0,
        0.0,
        ad_in,
        &mut mlt_out,
    );
    t.assert_ierr_ok("oth_mlt_1", "ierr", r_mlt.is_ok());

    t.assert_ierr_ok("oth_mom_1", "ierr", default_other_momentum(m).is_ok());
    t.assert_r("oth_mom_1", "extra_grav_1", 0.0);
    t.assert_ierr_ok(
        "oth_momimp_1",
        "ierr",
        default_other_momentum_implicit(m).is_ok(),
    );
    t.assert_r("oth_momimp_1", "extra_grav_1", 0.0);

    let mut ierr_nd = Some(0);
    default_other_net_derivs(
        &mut [],
        &mut [],
        0.0,
        0.85,
        7.0,
        1.0e7,
        1.0,
        1.2,
        1.1,
        2,
        &[1.0, 1.0],
        false,
        true,
        &mut ierr_nd,
    );
    t.assert_i("oth_netd_1", "ierr", i64::from(ierr_nd.unwrap_or(-1)));

    let net_g = NetGeneralInfo::from_name("basic.net").expect("basic.net");
    let net_rf = vec![1.0; net_g.num_reactions];
    let net_rq = vec![0.0; 2048];
    let net_rnq = vec![0.0; 2048];
    let r_ng = null_other_net_get(
        m,
        0,
        &net_g,
        false,
        &m.xa[..m.species],
        1.5e7,
        log10(1.5e7),
        1.0e2,
        2.0,
        1.2,
        1.1,
        1.3,
        0.85,
        0.0,
        0.0,
        0.0,
        &net_rf,
        1.0,
        &net_rq,
        &net_rnq,
        Screening::new(ScreeningMode::NoScreening, None),
    );
    t.assert_ierr_ok("oth_netget_1", "ierr", r_ng.is_ok());
    t.assert_r(
        "oth_netget_1",
        "eps_nuc",
        r_ng.expect("net_get").eval.eps_nuc.unwrap(),
    );

    let neu_res = null_other_neu(
        m,
        0,
        1.0e8,
        8.0,
        1.0e2,
        2.0,
        4.0,
        2.0,
        7.5,
        NeuFlags::all(),
    );
    t.assert_ierr_ok("oth_neu_1", "ierr", neu_res.is_ok());
    t.assert_r("oth_neu_1", "loss_1", neu_res.expect("neu").total.val);

    let mut ex_op = vec![0.0; nz];
    t.assert_ierr_ok(
        "oth_opac_1",
        "ierr",
        default_other_opacity_factor(m, &mut ex_op).is_ok(),
    );
    t.assert_r("oth_opac_1", "extra_opac_1", ex_op[0]);

    let (mut ka, mut kb) = (0, 0);
    let (mut dv, mut vc) = ([0.0; 4], [0.0; 4]);
    let r_ov = null_other_overshooting_scheme(
        m, 0, 0, &mut ka, &mut kb, &mut dv, &mut vc,
    );
    t.assert_ierr_ok("oth_ov_1", "ierr", r_ov.is_ok());

    t.assert_ierr_ok(
        "oth_phr_1",
        "ierr",
        default_other_photo_read(m, 99).is_ok(),
    );
    default_other_photo_write(m, 99);
    t.assert_i("oth_phw_1", "ok", 1);

    let mut ep = vec![StarAdOrder1::constant(1.0); nz];
    t.assert_ierr_ok(
        "oth_pres_1",
        "ierr",
        default_other_pressure(m, &mut ep).is_ok(),
    );
    t.assert_r("oth_pres_1", "extra_p_1", ep[0].val);

    let tf = TFactors::from_temp(1.0e7);
    let mut raw_rate = 1.25e-5;
    t.assert_ierr_ok(
        "oth_rate_1",
        "ierr",
        default_other_rate_get("other", 1.0e7, &tf, &mut raw_rate).is_ok(),
    );
    t.assert_r("oth_rate_1", "raw_rate", raw_rate);

    let k_surf = default_other_remove_surface(m);
    t.assert_ierr_ok("oth_remsurf_1", "ierr", k_surf.is_ok());
    t.assert_i(
        "oth_remsurf_1",
        "k",
        i64::try_from(k_surf.expect("k_surf")).expect("i64"),
    );

    let sc = ScreenInfo::default();
    let (mut scr, mut dt_scr, mut dd_scr) = (1.0, 1.0, 1.0);
    t.assert_ierr_ok(
        "oth_scr_1",
        "ierr",
        default_other_screening(
            &sc,
            1.0,
            1.0,
            1.0,
            1.0,
            &mut scr,
            &mut dt_scr,
            &mut dd_scr,
        )
        .is_ok(),
    );
    t.assert_r("oth_scr_1", "screen", scr);

    t.assert_ierr_ok(
        "oth_mon_1",
        "ierr",
        default_other_solver_monitor(m, 1, true, 0.0, 0.0, 0.0, 0.0).is_ok(),
    );

    let (mut avg_e, mut neu_t) = (0.0, 0.0);
    let (mut nfcn, mut njac, mut nstep, mut nacc, mut nrej) = (0, 0, 0, 0, 0);
    let mut end_x = [0.0; 2];
    let mut ecat = [0.0; NUM_CATEGORIES];
    let r_sb = null_other_split_burn(
        m,
        0,
        0,
        0,
        2,
        2,
        0.0,
        1.0,
        &[0.7, 0.3],
        &[0.0, 1.0],
        &[0.0; 8],
        &[0.0; 8],
        &[0.0; 8],
        None,
        &[1.0, 1.0],
        1.0,
        &[0.0, 0.0],
        &[0.0, 0.0],
        0,
        1.0e-2,
        100,
        1.0e-6,
        1.0e-6,
        false,
        false,
        false,
        &mut end_x,
        &mut ecat,
        &mut avg_e,
        &mut neu_t,
        &mut nfcn,
        &mut njac,
        &mut nstep,
        &mut nacc,
        &mut nrej,
    );
    t.assert_ierr_ok("oth_split_1", "ierr", r_sb.is_ok());

    let mut surf = SurfPt {
        ln_t: 0.0,
        dlnt_dl: 0.0,
        dlnt_dlnr: 0.0,
        dlnt_dlnm: 0.0,
        dlnt_dlnkap: 0.0,
        ln_p: 0.0,
        dlnp_dl: 0.0,
        dlnp_dlnr: 0.0,
        dlnp_dlnm: 0.0,
        dlnp_dlnkap: 0.0,
    };
    let r_spt = null_other_surface_pt(m, true, &mut surf);
    t.assert_ierr_ok("oth_surfpt_1", "ierr", r_spt.is_ok());

    let mut dt_rat = 0.5;
    let dir_ts = null_other_timestep_limit(m, false, 1.0e5, &mut dt_rat);
    t.assert_i(
        "oth_tslim_1",
        "res",
        i64::from(matches!(dir_ts, ExtrasDirective::Terminate(_))),
    );
    t.assert_r("oth_tslim_1", "dt_ratio", dt_rat);

    t.assert_ierr_ok("oth_trq_1", "ierr", default_other_torque(m).is_ok());
    t.assert_r("oth_trq_1", "extra_jdot_1", 0.0);
    t.assert_r("oth_trq_1", "extra_odot_1", 0.0);

    t.assert_ierr_ok(
        "oth_trqimp_1",
        "ierr",
        default_other_torque_implicit(m).is_ok(),
    );
    t.assert_r("oth_trqimp_1", "extra_jdot_1", 0.0);
    t.assert_r("oth_trqimp_1", "extra_odot_1", 0.0);

    let r_wind = null_other_wind(m, LSUN, M_SUN, RSUN, 5.77e3, 0.7, 0.28, 0.02);
    t.assert_ierr_ok("oth_wind_1", "ierr", r_wind.is_ok());
    t.assert_r("oth_wind_1", "w", r_wind.unwrap_or(0.0));
}

fn verify_star_lib(t: &mut OracleTable, m: &mut StarModel, work_dir: &Path) {
    let mod_path = work_dir.join("oracle_saved.mod");
    fs::write(
        &mod_path,
        "34 ! file format version\n! MESA synthetic saved model\nmodel_number 42\nstar_age 1.2500000000000000D+09\n\n",
    )
    .expect("write mod");
    t.assert_b(
        "sl_restart_1",
        "exists",
        doing_a_restart(mod_path.to_str().expect("utf8")),
    );
    t.assert_b(
        "sl_restart_1",
        "missing",
        doing_a_restart(
            work_dir.join("does_not_exist.mod").to_str().expect("utf8"),
        ),
    );

    let mut mn = 0_usize;
    let r_mn =
        star_number_from_saved_model(mod_path.to_str().expect("utf8"), &mut mn);
    t.assert_ierr_ok("sl_saved_1", "ierr_num", r_mn.is_ok());
    t.assert_i(
        "sl_saved_1",
        "model_number",
        i64::try_from(mn).expect("i64"),
    );

    let mut sage = 0.0_f64;
    let r_sa =
        star_age_from_saved_model(mod_path.to_str().expect("utf8"), &mut sage);
    t.assert_ierr_ok("sl_saved_1", "ierr_age", r_sa.is_ok());
    t.assert_r("sl_saved_1", "star_age", sage);

    t.assert_i(
        "sl_hist_id_1",
        "model_number",
        i64::try_from(star_get_history_column_id("model_number")).expect("i64"),
    );
    t.assert_i(
        "sl_hist_id_1",
        "star_age",
        i64::try_from(star_get_history_column_id("star_age")).expect("i64"),
    );
    t.assert_i(
        "sl_hist_id_1",
        "log_Teff",
        i64::try_from(star_get_history_column_id("log_Teff")).expect("i64"),
    );
    t.assert_i(
        "sl_hist_id_1",
        "missing",
        i64::try_from(star_get_history_column_id("unknown_col_xyz"))
            .expect("i64"),
    );

    let hist_specs: Vec<HistoryColumnSpec> = default_star_history_specs();
    t.assert_i(
        "sl_cols_1",
        "n_hist",
        i64::try_from(num_standard_history_columns(&hist_specs[..1]))
            .expect("i64"),
    );
    let prof_specs = default_star_profile_specs();
    let n_prof = if t.has("sl_cols_1", "out", "ierr_prof") {
        let count = num_standard_profile_columns(m, &prof_specs);
        let p_res = get_data_for_profile_columns(m, &prof_specs);
        t.assert_ierr_ok("sl_cols_1", "ierr_prof", p_res.is_ok());
        count
    } else {
        num_standard_profile_columns(m, &[])
    };
    t.assert_i("sl_cols_1", "n_prof", i64::try_from(n_prof).expect("i64"));

    set_dir_for_logs_and_profiles(m, "LOGS_oracle");
    t.assert_ierr_ok("sl_basic_1", "ierr_dir", true);
    t.assert_str("sl_basic_1", "log_dir", &m.controls.output.log_directory);

    spyres_star::state::star_lib_ext::set_dt_next(m, 3.25e11);
    t.assert_ierr_ok("sl_basic_1", "ierr_set_dt", true);
    t.assert_ierr_ok("sl_basic_1", "ierr_get_dt", true);
    t.assert_r("sl_basic_1", "dt_next", get_dt_next(m));

    t.assert_ierr_ok("sl_basic_1", "ierr_mnum", true);
    t.assert_i(
        "sl_basic_1",
        "model_number",
        i64::try_from(get_model_number(m)).expect("i64"),
    );
    // The driver sets `s% result_reason = result_reason_normal` before
    // `get_result_reason` (oracle driver
    // `benchmarks/fortran_mesa/star_core_r2_oracles/star_core_r2_star_lib.inc`,
    // line 87).
    m.aux.step_hist.result_reason =
        spyres_star::state::aux_hooks::ResultReason::Normal;
    t.assert_ierr_ok("sl_basic_1", "ierr_rr", true);
    t.assert_i(
        "sl_basic_1",
        "result_reason",
        i64::from(get_result_reason(m)),
    );
    t.assert_ierr_ok("sl_basic_1", "ierr_nz", true);
    t.assert_i(
        "sl_basic_1",
        "nz",
        i64::try_from(star_zones(m)).expect("i64"),
    );

    star_set_age(m, 2.5e9);
    t.assert_ierr_ok("sl_basic_1", "ierr_age", true);
    t.assert_r("sl_basic_1", "star_age", m.star_age);
    t.assert_r("sl_basic_1", "time", m.time_sec);

    let cat = NuclideCatalog::builtin_ref();
    let ih1 = cat.get_nuclide_index("h1").expect("h1");
    let ihe4 = cat.get_nuclide_index("he4").expect("he4");
    let ic12 = cat.get_nuclide_index("c12").expect("c12");
    let io16 = cat.get_nuclide_index("o16").expect("o16");
    let ife56 = cat.get_nuclide_index("fe56").expect("fe56");
    let inc_h1 = is_included_in_net(m, ih1);
    t.assert_ierr_ok("sl_net_1", "ierr_h1", inc_h1.is_ok());
    t.assert_b("sl_net_1", "inc_h1", inc_h1.expect("h1"));
    let inc_fe56 = is_included_in_net(m, ife56);
    t.assert_ierr_ok("sl_net_1", "ierr_fe56", inc_fe56.is_ok());
    t.assert_b("sl_net_1", "inc_fe56", inc_fe56.expect("fe56"));

    let t_eval = eval_tau_at_r(m, 0.85 * m.r[0]);
    t.assert_ierr_ok("sl_tau_1", "ierr", t_eval.is_ok());
    t.assert_r("sl_tau_1", "tau", t_eval.expect("tau"));

    t.assert_r(
        "sl_interp_1",
        "xa_pt",
        star_interp_xa_to_pt(&m.xa, m.species, 1, 4, m.nz, &m.dq, "sl_interp")
            .expect("sl_interp"),
    );

    m.override_controls_with("test:r2_star_core", "test setup", |__cfg| {
        __cfg.u_flag = true;
    }).unwrap();
    m.aux.alpha_rti.fill(0.25);
    let ia = m.layout.i_alpha_rti.expect("i_alpha_rti");
    let nh = m.layout.nvar_hydro;
    for k in 0..m.nz {
        m.xh[k * nh + ia] = 0.25;
    }
    let r_z = star_zero_alpha_rti(m);
    t.assert_ierr_ok("sl_zero_1", "ierr_rti", r_z.is_ok());
    t.assert_r("sl_zero_1", "alpha_1", m.aux.alpha_rti[0]);
    m.override_controls_with("test:r2_star_core", "test setup", |__cfg| {
        __cfg.u_flag = false;
    }).unwrap();

    star_zero_inner_v_by_mass_gm(m, 0.35 * m.mstar);
    t.assert_ierr_ok("sl_zero_1", "ierr_v", true);
    for k in 0..m.nz {
        t.assert_r_idx("sl_zero_1", "v_after", k + 1, m.v[k]);
    }

    let mut jstate = JRotFlagState::default();
    let r_on = star_set_j_rot_flag(m, &mut jstate, true);
    t.assert_ierr_ok("sl_jrot_1", "ierr_on", r_on.is_ok());
    t.assert_b("sl_jrot_1", "flag_on", jstate.j_rot_flag);
    t.assert_i(
        "sl_jrot_1",
        "nvar_on",
        i64::try_from(m.layout.nvar_hydro).expect("i64"),
    );
    let r_off = star_set_j_rot_flag(m, &mut jstate, false);
    t.assert_ierr_ok("sl_jrot_1", "ierr_off", r_off.is_ok());
    t.assert_b("sl_jrot_1", "flag_off", jstate.j_rot_flag);
    t.assert_i(
        "sl_jrot_1",
        "nvar_off",
        i64::try_from(m.layout.nvar_hydro).expect("i64"),
    );

    // Namelists
    t.assert_ierr_ok(
        "sl_nml_1",
        "ierr_set_c",
        star_set_control_namelist(m, "initial_mass", "2.5d0").is_ok(),
    );
    let gc = star_get_control_namelist(m, "initial_mass");
    t.assert_ierr_ok("sl_nml_1", "ierr_get_c", gc.is_ok());
    let gc_val = gc.expect("initial_mass");
    let exp_mass = t
        .get("sl_nml_1", "out", "initial_mass")
        .decimal
        .trim()
        .parse::<f64>()
        .expect("expected f64");
    assert_eq!(
        gc_val.trim().parse::<f64>().expect("f64").to_bits(),
        exp_mass.to_bits()
    );

    t.assert_ierr_ok(
        "sl_nml_1",
        "ierr_set_sj",
        star_set_star_job_namelist(m, "set_initial_age", ".true.").is_ok(),
    );
    let gsj = star_get_star_job_namelist(m, "set_initial_age");
    t.assert_ierr_ok("sl_nml_1", "ierr_get_sj", gsj.is_ok());
    match gsj {
        Ok(s) => t.assert_str("sl_nml_1", "show_log", s.trim()),
        Err(e) => {
            let _ = t.get("sl_nml_1", "out", "show_log");
            t.failures.push(format!("sl_nml_1.show_log err: {e}"));
        }
    }

    t.assert_ierr_ok(
        "sl_nml_1",
        "ierr_wsj",
        write_star_job(m, work_dir.join("out_sj.nml").to_str().expect("utf8"))
            .is_ok(),
    );
    t.assert_ierr_ok(
        "sl_nml_1",
        "ierr_wsjid",
        write_star_job_id(
            m,
            work_dir.join("out_sjid.nml").to_str().expect("utf8"),
        )
        .is_ok(),
    );
    t.assert_ierr_ok(
        "sl_nml_1",
        "ierr_wctrl",
        star_write_controls(
            m,
            work_dir.join("out_ctrl.nml").to_str().expect("utf8"),
        )
        .is_ok(),
    );

    // Composition helpers
    let xa_path = work_dir.join("uniform_xa.txt");
    fs::write(&xa_path, "h1 0.70d0\nhe4 0.28d0\nc12 0.01d0\no16 0.01d0\n")
        .expect("write xa");
    t.assert_ierr_ok(
        "sl_xa_file_1",
        "ierr",
        star_uniform_xa_from_file(m, xa_path.to_str().expect("utf8")).is_ok(),
    );
    t.assert_r("sl_xa_file_1", "xa_h1_1", m.xa[0]);
    t.assert_r(
        "sl_xa_file_1",
        "xa_he4_nz",
        m.xa[(m.nz - 1) * m.species + 2],
    );

    *m = build_synth_model();
    t.assert_ierr_ok(
        "sl_rep_sec_1",
        "ierr",
        replace_element_in_section(m, ih1, ihe4, 2, 5).is_ok(),
    );
    for k in 0..6 {
        t.assert_r_idx("sl_rep_sec_1", "h1", k + 1, m.xa[k * m.species]);
        t.assert_r_idx("sl_rep_sec_1", "he4", k + 1, m.xa[k * m.species + 2]);
    }

    *m = build_synth_model();
    t.assert_ierr_ok(
        "sl_rep_all_1",
        "ierr",
        star_replace_element(m, ic12, io16).is_ok(),
    );
    t.assert_r("sl_rep_all_1", "c12_1", m.xa[3]);
    t.assert_r("sl_rep_all_1", "o16_1", m.xa[5]);

    *m = build_synth_model();
    t.assert_ierr_ok(
        "sl_setab_sec_1",
        "ierr",
        set_abundance_in_section(m, ihe4, 0.35, 3, 6).is_ok(),
    );
    for k in 1..7 {
        t.assert_r_idx("sl_setab_sec_1", "h1", k + 1, m.xa[k * m.species]);
        t.assert_r_idx("sl_setab_sec_1", "he4", k + 1, m.xa[k * m.species + 2]);
    }

    *m = build_synth_model();
    t.assert_ierr_ok(
        "sl_setab_all_1",
        "ierr",
        star_set_abundance(m, ihe4, 0.40).is_ok(),
    );
    t.assert_r("sl_setab_all_1", "h1_1", m.xa[0]);
    t.assert_r("sl_setab_all_1", "he4_1", m.xa[2]);

    *m = build_synth_model();
    t.assert_ierr_ok(
        "sl_mix_sec_1",
        "ierr",
        uniform_mix_section(m, 3, 7).is_ok(),
    );
    for k in 1..8 {
        t.assert_r_idx("sl_mix_sec_1", "h1", k + 1, m.xa[k * m.species]);
    }

    *m = build_synth_model();
    t.assert_ierr_ok(
        "sl_mix_env_1",
        "ierr",
        uniform_mix_envelope_down_to_t(m, 5.0e4).is_ok(),
    );
    for k in 0..6 {
        t.assert_r_idx("sl_mix_env_1", "h1", k + 1, m.xa[k * m.species]);
    }

    *m = build_synth_model();
    t.assert_ierr_ok(
        "sl_smooth_1",
        "ierr",
        smooth_abundances_in_section(m, 2, 0, m.nz - 2).is_ok(),
    );
    for k in 0..m.nz {
        t.assert_r_idx("sl_smooth_1", "h1", k + 1, m.xa[k * m.species]);
    }

    *m = build_synth_model();
    t.assert_ierr_ok(
        "sl_boxcar_1",
        "ierr",
        smooth_xa_by_boxcar_mass(m, 0.20, 0.85, 0.15, 2).is_ok(),
    );
    for k in 0..m.nz {
        t.assert_r_idx("sl_boxcar_1", "h1", k + 1, m.xa[k * m.species]);
    }

    // Relax helpers
    *m = build_synth_model();
    let mut extras = TestExtras;
    t.assert_ierr_ok(
        "sl_rlx_lc",
        "ierr",
        star_relax_l_center(m, m.l_center, 0.1, 1.0e5, &mut extras).is_ok(),
    );
    t.assert_ierr_ok(
        "sl_rlx_rc",
        "ierr",
        star_relax_r_center(m, m.r_center, 0.1, 1.0e5, &mut extras).is_ok(),
    );
    t.assert_ierr_ok(
        "sl_rlx_vc",
        "ierr",
        star_relax_v_center(m, m.v_center, 1.0e3, 1.0e5, &mut extras).is_ok(),
    );
    t.assert_ierr_ok(
        "sl_rlx_dxdt",
        "ierr",
        star_relax_dxdt_nuc_factor(
            m,
            m.controls.dxdt_nuc_factor,
            0.5,
            &mut extras,
        )
        .is_ok(),
    );
    t.assert_ierr_ok(
        "sl_rlx_eps",
        "ierr",
        star_relax_eps_nuc_factor(
            m,
            m.controls.eps_nuc_factor,
            0.5,
            &mut extras,
        )
        .is_ok(),
    );
    m.override_controls_with("test:r2_star_core", "test setup", |__cfg| {
        __cfg.opacity_max = 10.0;
    }).unwrap();
    t.assert_ierr_ok(
        "sl_rlx_opmax",
        "ierr",
        star_relax_opacity_max(m, m.controls.opacity_max, 0.5, &mut extras)
            .is_ok(),
    );
    t.assert_ierr_ok(
        "sl_rlx_sdq",
        "ierr",
        star_relax_max_surf_dq(
            m,
            m.controls.mix_wind.max_surface_cell_dq,
            0.5,
            &mut extras,
        )
        .is_ok(),
    );
    t.assert_ierr_ok(
        "sl_rlx_opfac",
        "ierr",
        star_relax_opacity_factor(
            m,
            m.controls.opacity_factor,
            0.1,
            &mut extras,
        )
        .is_ok(),
    );
    let ts_target = m.controls.misc.tsurf_factor;
    t.assert_ierr_ok(
        "sl_rlx_tsurf",
        "ierr",
        star_relax_tsurf_factor(m, ts_target, 0.1, &mut extras).is_ok(),
    );
    t.assert_ierr_ok(
        "sl_rlx_mdot",
        "ierr",
        star_relax_mass_change(m, 0, 0.0, 0.0, 1.0e5, &mut extras).is_ok(),
    );
    t.assert_ierr_ok(
        "sl_rlx_xacc",
        "ierr",
        star_relax_to_xaccrete(m, 0, &mut extras).is_ok(),
    );

    // Remove shells no-match / guard paths
    *m = build_synth_model();
    t.assert_ierr_ok(
        "sl_rem_c12o16",
        "ierr_nomatch",
        star_remove_center_by_c12_o16(m, 0.99, &mut extras).is_ok(),
    );
    t.assert_ierr_ok(
        "sl_rem_he4",
        "ierr_nomatch",
        star_remove_center_by_he4(m, 0.99, &mut extras).is_ok(),
    );
    t.assert_ierr_ok(
        "sl_rem_si28",
        "ierr_nomatch",
        star_remove_center_by_si28(m, 0.50, &mut extras).is_ok(),
    );
    t.assert_ierr_ok(
        "sl_rem_co56",
        "ierr_nomatch",
        star_remove_center_to_reduce_co56_ni56(m, 0.50, &mut extras).is_ok(),
    );
    t.assert_ierr_ok(
        "sl_rem_ye",
        "ierr_nomatch",
        star_remove_center_by_ye(m, 0.10, &mut extras).is_ok(),
    );
    m.override_controls_with("test:r2_star_core", "test setup", |__cfg| {
        __cfg.v_flag = true;
    }).unwrap();
    t.assert_ierr_ok(
        "sl_rem_infall",
        "ierr_nomatch",
        star_remove_center_by_infall_kms(m, 1.0e6, &mut extras).is_ok(),
    );
    m.override_controls_with("test:r2_star_core", "test setup", |__cfg| {
        __cfg.v_flag = false;
    }).unwrap();
    t.assert_ierr_ok(
        "sl_rem_logrho",
        "ierr_nomatch",
        star_remove_center_by_logrho(m, 20.0, &mut extras).is_ok(),
    );
    t.assert_ierr_ok(
        "sl_rem_logp",
        "ierr_nomatch",
        star_limit_center_logp(m, 40.0, &mut extras).is_ok(),
    );
    t.assert_ierr_ok(
        "sl_rem_fe",
        "ierr_noop",
        star_remove_fe_core(m, &mut extras).is_ok(),
    );

    t.assert_ierr_ok(
        "sl_rsurf_he",
        "ierr_nomatch",
        star_remove_surface_at_he_core_boundary(m, 0.99, None, &mut extras)
            .is_ok(),
    );
    t.assert_ierr_ok(
        "sl_rsurf_rho",
        "ierr_nomatch",
        star_remove_surface_by_density(m, 1.0e-20, None, &mut extras).is_ok(),
    );
    t.assert_ierr_ok(
        "sl_rsurf_p",
        "ierr_nomatch",
        star_remove_surface_by_pressure(m, 1.0e-20, None, &mut extras).is_ok(),
    );
    t.assert_ierr_ok(
        "sl_rsurf_tau",
        "ierr_nomatch",
        star_remove_surface_by_optical_depth(m, 1.0e-20, None, &mut extras)
            .is_ok(),
    );
    t.assert_ierr_ok(
        "sl_rsurf_r",
        "ierr_nomatch",
        star_remove_surface_by_radius_cm(m, 10.0 * RSUN, None, &mut extras)
            .is_ok(),
    );
    t.assert_ierr_ok(
        "sl_rsurf_m",
        "ierr_nomatch",
        star_remove_surface_by_mass_gm(m, 2.0 * M_SUN, None, &mut extras)
            .is_ok(),
    );
    t.assert_ierr_ok(
        "sl_rsurf_q",
        "ierr_noop",
        star_remove_surface_by_mass_fraction_q(m, 1.0, None, &mut extras)
            .is_ok(),
    );
    t.assert_ierr_ok(
        "sl_rsurf_vkms",
        "ierr_nomatch",
        star_remove_surface_by_v_surf_km_s(m, 1.0e6, None, &mut extras).is_ok(),
    );
    t.assert_ierr_ok(
        "sl_rsurf_vcs",
        "ierr_nomatch",
        star_remove_surface_by_v_surf_div_cs(m, 1.0e6, None, &mut extras)
            .is_ok(),
    );
    t.assert_ierr_ok(
        "sl_rsurf_vesc",
        "ierr_nomatch",
        star_remove_surface_by_v_surf_div_v_escape(
            m,
            1.0e6,
            RemoveSurfaceEscBounds::default(),
            None,
            &mut extras,
        )
        .is_ok(),
    );

    // Active inner & surface cuts
    let mut mc = build_synth_model();
    let r_ck = star_remove_center_at_cell_k(&mut mc, 9, &mut extras);
    if let Err(ref e) = r_ck {
        t.failures.push(format!("sl_rem_ck err: {e}"));
    }
    t.assert_ierr_ok("sl_rem_ck", "ierr", r_ck.is_ok());
    if r_ck.is_ok() {
        t.assert_i("sl_rem_ck", "nz", i64::try_from(mc.nz).expect("i64"));
        t.assert_r("sl_rem_ck", "m_center", mc.m_center);
        t.assert_r("sl_rem_ck", "r_center", mc.r_center);
        t.assert_r("sl_rem_ck", "xmstar", mc.xmstar);
        for k in 0..mc.nz {
            t.assert_r_idx("sl_rem_ck", "q", k + 1, mc.q[k]);
        }
    } else {
        for f in [
            "nz", "m_center", "r_center", "xmstar", "q_1", "q_2", "q_3", "q_4",
            "q_5", "q_6", "q_7", "q_8",
        ] {
            let _ = t.get("sl_rem_ck", "out", f);
        }
    }

    let mut mr = build_synth_model();
    let r_cut = 0.35 * mr.r[0];
    let r_rcm = star_remove_center_by_radius_cm(&mut mr, r_cut, &mut extras);
    if let Err(ref e) = r_rcm {
        t.failures.push(format!("sl_rem_rcm err: {e}"));
    }
    t.assert_ierr_ok("sl_rem_rcm", "ierr", r_rcm.is_ok());
    t.assert_i("sl_rem_rcm", "nz", i64::try_from(mr.nz).expect("i64"));
    t.assert_r("sl_rem_rcm", "m_center", mr.m_center);
    t.assert_r("sl_rem_rcm", "r_center", mr.r_center);

    let mut mm = build_synth_model();
    let m_cut = 0.25 * mm.mstar;
    let r_mgm = star_remove_center_by_mass_gm(&mut mm, m_cut, &mut extras);
    if let Err(ref e) = r_mgm {
        t.failures.push(format!("sl_rem_mgm err: {e}"));
    }
    t.assert_ierr_ok("sl_rem_mgm", "ierr", r_mgm.is_ok());
    t.assert_i("sl_rem_mgm", "nz", i64::try_from(mm.nz).expect("i64"));
    t.assert_r("sl_rem_mgm", "m_center", mm.m_center);

    let mut mv = build_synth_model();
    mv.override_controls_with("test:r2_star_core", "test setup", |__cfg| {
        __cfg.v_flag = true;
        __cfg.u_flag = false;
    }).unwrap();
    mv.v.fill(1.0e4);
    mv.v[9] = -2.5e6;
    let r_maxv = star_remove_center_at_inner_max_abs_v(&mut mv, &mut extras);
    if let Err(ref e) = r_maxv {
        t.failures.push(format!("sl_rem_maxv err: {e}"));
    }
    t.assert_ierr_ok("sl_rem_maxv", "ierr", r_maxv.is_ok());
    t.assert_i("sl_rem_maxv", "nz", i64::try_from(mv.nz).expect("i64"));
    t.assert_r("sl_rem_maxv", "m_center", mv.m_center);

    let mut ms = build_synth_model();
    let r_sck = remove_surface_at_cell_k(&mut ms, 4, None, &mut extras);
    if let Err(ref e) = r_sck {
        t.failures.push(format!("sl_rsurf_ck err: {e}"));
    }
    t.assert_ierr_ok("sl_rsurf_ck", "ierr", r_sck.is_ok());
    t.assert_i("sl_rsurf_ck", "nz", i64::try_from(ms.nz).expect("i64"));
    t.assert_r("sl_rsurf_ck", "mstar", ms.mstar);
    t.assert_r("sl_rsurf_ck", "xmstar", ms.xmstar);

    let mut mq = build_synth_model();
    let r_sq = star_remove_surface_by_mass_fraction_q(
        &mut mq,
        0.85,
        None,
        &mut extras,
    );
    if let Err(ref e) = r_sq {
        t.failures.push(format!("sl_rsurf_qcut err: {e}"));
    }
    t.assert_ierr_ok("sl_rsurf_qcut", "ierr", r_sq.is_ok());
    t.assert_i("sl_rsurf_qcut", "nz", i64::try_from(mq.nz).expect("i64"));
    t.assert_r("sl_rsurf_qcut", "mstar", mq.mstar);
}
