// SPDX-License-Identifier: GPL-3.0-or-later
//! Issue `#1591` (Phase B R2-B) zero-ULP bit-exact oracle suite for `star__io`
//! (`benchmarks/fortran_mesa/star_io_r2_oracles/mesa_26_4_1_star_io_r2_oracles.tsv`).

#![forbid(unsafe_code)]

use std::fs;
use std::io::{BufReader, Cursor};
use std::path::PathBuf;

use spyres_chem::NuclideCatalog;
use spyres_const::{MixingType, AVO, KERG, SECYER, STANDARD_CGRAV};
use spyres_net::NetGeneralInfo;
use spyres_star::controls::ctrls_io::{
    check_controls, get_control, set_control, set_controls_for_writing,
    write_controls, ControlsNamelistBuffer, ControlsUnwiredState,
};
use spyres_star::controls::star_job_ctrls_io::{
    check_star_job_controls, do_write_star_job, get_star_job, set_star_job,
    set_star_job_controls_for_writing, StarJobNamelistBuffer,
    StarJobUnwiredState,
};
use spyres_star::controls::{StarControls, StarJobControls};
use spyres_star::evolve::core_masses::eval_min_gamma1;
use spyres_star::inlist::parser::InlistLoadOptions;
use spyres_star::io::history::integrals::{apsidal_constant, get_int_k_r_dr};
use spyres_star::io::history::spec_codes::{
    history_spec_codes, START_OF_SPECIAL_CASES,
};
use spyres_star::io::history::{
    evaluate_star_history_row, evaluate_star_history_row_with_ctx,
    format_star_history_data_line_with_extra, format_star_history_file_header,
    format_star_history_file_header_with_extras, parse_star_history_columns,
    resolve_star_history_columns, star_get_history_output,
    IncrementalHistoryWriter, MesaCellValue,
};
use spyres_star::io::log_reader::read_profiles_info;
use spyres_star::io::model_io::{read_mod_str, write_mod_string};
use spyres_star::io::profile::{
    format_star_profile_text, format_star_profile_text_checked,
    get_model_profile_filename, parse_star_profile_columns_with_net,
    resolve_star_profile_columns, write_profile_info, ProfileEvalExtras,
    ProfilesIndex,
};
use spyres_star::io::profile_getval_extra::{
    self, do1_profile_spec, do_get_data_for_profile_columns,
    do_get_data_for_profile_columns_with_extras,
    do_get_num_standard_profile_columns, get_brunt_n_div_r_integral,
    get_dlog_eps_dlogp, get_dlogx_dlogp, get_k_r_integral, get_l_vel,
    get_profile_id, get_profile_val, if_rot, if_rot_ad,
    RAW_RATE_OFFSET as PROF_RAW_RATE_OFFSET,
};
use spyres_star::io::read_model_extra::{
    do_read_net_name, do_read_saved_model_age, do_read_saved_model_number,
    do_read_saved_model_properties, SavedModelProperties,
};
use spyres_star::io::report::scalars::{
    center_avg_x_by_name, eval_astero_report_scalars,
    eval_surf_avg_rotation_info, star_avg_x_slot,
};
use spyres_star::io::report::summaries::{
    eval_conv_and_mx_summary, eval_history_burning_regions,
    eval_history_mixing_regions,
};
use spyres_star::io::report::{
    center_value_eps_burn, eval_center_omega_div_omega_crit,
    eval_epsnuc_zones_checked, format_mesa_dbl, format_mesa_header_str,
    format_mesa_int, get_mixing_regions, set_mass_conv_core,
    set_mass_semiconv_core, set_phot_info, StepReportContext,
};
use spyres_star::io::report_extra::{
    clear_core_info, get_info_at_surface, get_mach1_location_info,
    get_mass_info,
};
use spyres_star::io::star_history_def::{
    do_get_history_id, history_column_names_init,
};
use spyres_star::io::star_profile_def::{
    do_get_profile_id, profile_column_names_init,
};
use spyres_star::rsp::config::Rsp2Controls;
use spyres_star::state::core_boundaries::{
    compute_core_masses, compute_power_categories, eval_set_core_info,
    get_info_at_q,
};
use spyres_star::{InlistBundle, StarModel};
use spyres_turb::mlt::MltOption;

const ORACLE_TSV: &str = include_str!(
    "../../../../benchmarks/fortran_mesa/star_io_r2_oracles/mesa_26_4_1_star_io_r2_oracles.tsv"
);

#[derive(Clone, Debug)]
struct OracleVal {
    hex: String,
    val: String,
}

type OracleTable =
    std::collections::BTreeMap<(String, String, String, String), OracleVal>;

fn parse_oracle_table() -> OracleTable {
    let mut map = std::collections::BTreeMap::new();
    for line in ORACLE_TSV.lines() {
        if line.is_empty()
            || line.starts_with('#')
            || line.starts_with("section\t")
        {
            continue;
        }
        let mut parts = line.splitn(6, '\t');
        let sec = parts.next().expect("section").to_owned();
        let cid = parts.next().expect("case_id").to_owned();
        let role = parts.next().expect("role").to_owned();
        let key = parts.next().expect("key").to_owned();
        let hex = parts.next().expect("hex").to_owned();
        let val = parts.next().expect("val").to_owned();
        map.insert((sec, cid, role, key), OracleVal { hex, val });
    }
    map
}

fn get_row<'a>(
    tab: &'a OracleTable,
    sec: &str,
    cid: &str,
    role: &str,
    key: &str,
) -> &'a OracleVal {
    tab.get(&(
        sec.to_owned(),
        cid.to_owned(),
        role.to_owned(),
        key.to_owned(),
    ))
    .unwrap_or_else(|| {
        panic!("missing oracle row ({sec}, {cid}, {role}, {key})")
    })
}

fn get_f64(
    tab: &OracleTable,
    sec: &str,
    cid: &str,
    role: &str,
    key: &str,
) -> f64 {
    let row = get_row(tab, sec, cid, role, key);
    let hex_str = row.hex.strip_prefix("0x").unwrap_or_else(|| {
        panic!(
            "expected hex prefix for ({sec}, {cid}, {role}, {key}): {:?}",
            row.hex
        )
    });
    let bits = u64::from_str_radix(hex_str, 16).unwrap_or_else(|e| {
        panic!("invalid hex for ({sec}, {cid}, {role}, {key}): {e}")
    });
    f64::from_bits(bits)
}

fn get_i64(
    tab: &OracleTable,
    sec: &str,
    cid: &str,
    role: &str,
    key: &str,
) -> i64 {
    let row = get_row(tab, sec, cid, role, key);
    row.val.trim().parse::<i64>().unwrap_or_else(|e| {
        panic!(
            "invalid i64 for ({sec}, {cid}, {role}, {key}): {:?} ({e})",
            row.val
        )
    })
}

fn get_bool(
    tab: &OracleTable,
    sec: &str,
    cid: &str,
    role: &str,
    key: &str,
) -> bool {
    let row = get_row(tab, sec, cid, role, key);
    match row.val.trim() {
        "T" => true,
        "F" => false,
        other => {
            panic!("invalid bool {other:?} for ({sec}, {cid}, {role}, {key})")
        }
    }
}

fn assert_bits_eq(label: &str, actual: f64, expected: f64) {
    let abits = actual.to_bits();
    let ebits = expected.to_bits();
    assert_eq!(
        abits, ebits,
        "{label}: bit mismatch actual={actual:e} (0x{abits:016X}) != expected={expected:e} (0x{ebits:016X})"
    );
}

struct TempDirGuard {
    root: PathBuf,
}

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        static SEQ: std::sync::atomic::AtomicU64 =
            std::sync::atomic::AtomicU64::new(0);
        let id = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "spyres_r2_star_io_{tag}_{}_{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("create temp dir");
        Self { root }
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn net_for_name(name: &str) -> NetGeneralInfo {
    NetGeneralInfo::from_name(name)
        .unwrap_or_else(|e| panic!("NetGeneralInfo::from_name({name}): {e}"))
}

fn mixing_from_code(code: i64) -> MixingType {
    let code_i32 = i32::try_from(code).unwrap_or(0);
    MixingType::from_code(code_i32).unwrap_or(MixingType::NoMixing)
}

fn init_snapshot_controls(
    tab: &OracleTable,
    sec: &str,
    cid: &str,
) -> StarControls {
    let mut ctrls = StarControls {
        v_flag: get_bool(tab, sec, cid, "in", "v_flag"),
        u_flag: get_bool(tab, sec, cid, "in", "u_flag"),
        rotation_flag: get_bool(tab, sec, cid, "in", "rotation_flag"),
        op_split_burn: get_bool(tab, sec, cid, "in", "op_split_burn"),
        op_split_burn_min_t: 1.0e7,
        use_ledoux_criterion: true,
        mixing_length_alpha: 2.0,
        tau_factor: 1.0,
        initial_mass: get_f64(tab, sec, cid, "in", "initial_mass"),
        initial_z: get_f64(tab, sec, cid, "in", "initial_z"),
        ..Default::default()
    };
    ctrls.output.burn_min1 = 50.0;
    ctrls.output.burn_min2 = 1000.0;
    ctrls.output.center_avg_value_dq = 0.1;
    ctrls.output.surface_avg_abundance_dq = 0.1;
    ctrls.output.gamma1_limit_max_q = 0.99;
    ctrls.output.gamma1_limit_max_v_div_vesc = 0.9;
    ctrls.output.nu_max_sun = 3090.0;
    ctrls.output.delta_nu_sun = 135.1;
    ctrls.output.astero_teff_sun = 5777.0;
    ctrls.output.get_delta_nu_from_scaled_solar = false;
    ctrls.output.delta_pg_traditional = false;
    ctrls.output.delta_pg_mode_freq = 0.0;
    ctrls.output.report_max_infall_inside_fe_core = false;
    ctrls.output.mixing_d_limit_for_log = 1.0e4;
    ctrls.ts_stop.he_core_boundary_h1_fraction = 0.1;
    ctrls.ts_stop.co_core_boundary_he4_fraction = 0.1;
    ctrls.ts_stop.one_core_boundary_he4_c12_fraction = 0.1;
    ctrls.ts_stop.fe_core_boundary_si28_fraction = 0.1;
    ctrls.ts_stop.neutron_rich_core_boundary_ye_max = 0.48;
    ctrls.ts_stop.min_boundary_fraction = 0.1;
    ctrls.ts_stop.fe_core_infall_mass = 0.1;
    ctrls.ts_stop.non_fe_core_infall_mass = 0.1;
    ctrls
}

fn populate_snapshot_scalars(
    tab: &OracleTable,
    sec: &str,
    cid: &str,
    m: &mut StarModel,
) {
    m.model_number =
        usize::try_from(get_i64(tab, sec, cid, "in", "model_number"))
            .expect("model_number");
    m.time_sec = get_f64(tab, sec, cid, "in", "time");
    m.dt = get_f64(tab, sec, cid, "in", "dt");
    m.star_age = m.time_sec / SECYER;
    m.mstar = get_f64(tab, sec, cid, "in", "mstar");
    m.xmstar = get_f64(tab, sec, cid, "in", "xmstar");
    m.m_center = get_f64(tab, sec, cid, "in", "M_center");
    m.r_center = get_f64(tab, sec, cid, "in", "R_center");
    m.l_center = get_f64(tab, sec, cid, "in", "L_center");
    m.v_center = get_f64(tab, sec, cid, "in", "v_center");
    m.mstar_dot = get_f64(tab, sec, cid, "in", "mstar_dot");
    m.num_retries = 2;
    m.total_num_solver_iterations = 15;
    m.total_num_solver_calls = 5;
    m.aux.num_hydro_merges = 1;
    m.aux.num_hydro_splits = 2;
    m.aux.cumulative_energy_error = 1.0e38;
    m.aux.step_hist.force_tsurf_factor = 1.0;
    m.aux.step_hist.total_internal_energy_end = 1.0e48;
    m.aux.step_hist.total_gravitational_energy_end = -2.0e48;
    m.aux.step_hist.total_radial_kinetic_energy_end = 1.0e42;
    m.aux.step_hist.total_turbulent_energy_end = 1.0e40;
    m.aux.step_hist.total_energy_end = -1.0e48;
    m.aux.k_below_const_q = 4;
    m.aux.k_const_mass = 6;
    m.k_below_just_added = 2;
}

fn populate_snapshot_cell_thermo(
    tab: &OracleTable,
    sec: &str,
    cid: &str,
    m: &mut StarModel,
    k: usize,
) {
    let k1 = k + 1;
    let f = |fld: &str| get_f64(tab, sec, cid, "in", &format!("{fld}:{k1}"));
    m.dq[k] = f("dq");
    m.q[k] = f("q");
    m.xq[k] = 1.0 - m.q[k];
    m.m[k] = f("m");
    m.m_grav[k] = m.m[k];
    m.dm[k] = f("dm");
    m.dm_bar[k] = f("dm_bar");
    m.r[k] = f("r");
    m.ln_r[k] = f("lnR");
    m.rmid[k] = f("rmid");
    m.lnd[k] = f("lnd");
    m.ln_t[k] = f("lnT");
    m.ln_peos[k] = f("lnPeos");
    m.rho[k] = f("rho");
    m.t[k] = f("T");
    m.peos[k] = f("Peos");
    m.pgas[k] = f("Pgas");
    m.prad[k] = f("Prad");
    m.ln_s[k] = f("lnS");
    m.entropy[k] = spyres_math::exp(m.ln_s[k]) / (AVO * KERG);
    m.lum[k] = f("L");
    m.v[k] = f("v");
    m.u[k] = f("u");
    m.aux.u_face_ad[k].val = m.u[k];
    m.omega[k] = f("omega");
    m.j_rot[k] = f("j_rot");
    m.aux.i_rot[k] = f("i_rot");
    m.aux.w_div_wc[k] = f("w_div_wc");
    // `r_equatorial` and `r_polar` as `set_rotation_info` left them in the
    // driver (`star/private/hydro_rotation.f90:556-572`); `omega_crit`
    // reads the stored value (#1616).
    m.aux.r_equatorial[k] = f("r_eq");
    m.aux.r_polar[k] = f("r_pol");
    m.aux.fp_rot[k] = f("fp_rot");
    m.aux.ft_rot[k] = f("ft_rot");
    m.csound[k] = f("csound");
    m.brunt_n2[k] = f("brunt_N2");
    m.aux.brunt_n2_composition_term[k] = f("brunt_N2_comp");
    m.gradr[k] = f("gradr");
    m.grada[k] = f("grada");
    m.aux.mixing.grada_face[k] = m.grada[k];
    m.gradl[k] = f("gradl");
    m.gradt[k] = f("gradT");
    m.opacity[k] = f("opacity");
    m.grav[k] = f("grav");
    m.cgrav[k] = STANDARD_CGRAV;
    m.scale_height[k] = f("scale_height");
    m.tau[k] = f("tau");
    m.gamma1[k] = f("gamma1");
    m.gamma3[k] = m.gamma1[k];
    m.cp[k] = f("cp");
    m.cv[k] = f("cv");
    m.chi_rho[k] = 1.0;
    m.chi_t[k] = 1.0;
    m.eta[k] = f("eta");
    m.abar[k] = f("abar");
    m.zbar[k] = f("zbar");
    m.mu[k] = f("mu");
    m.ye[k] = f("ye");
    m.lnfree_e[k] = f("lnfree_e");
    m.mlt_vc[k] = f("mlt_vc");
    m.conv_vel[k] = f("conv_vel");
    m.aux.mixing.l_conv[k] = f("L_conv");
    m.d_mix[k] = f("D_mix");
    m.aux.mixing.d_mix_non_rotation[k] = f("D_mix_non_rot");
    m.eps_nuc[k] = f("eps_nuc");
    m.aux.burn_avg_epsnuc[k] = f("burn_avg_epsnuc");
    m.ln_t_start[k] = spyres_math::log(f("T_start"));
    m.d_epsnuc_dlnt[k] = f("d_epsnuc_dlnT");
    m.d_epsnuc_dlnd[k] = f("d_epsnuc_dlnd");
    m.eps_nuc_neu_total[k] = f("eps_nuc_neu_tot");
    m.non_nuc_neu[k] = f("non_nuc_neu");
}

fn populate_snapshot_cell_chem_and_xh(
    tab: &OracleTable,
    sec: &str,
    cid: &str,
    m: &mut StarModel,
    k: usize,
    species: usize,
    nvar: usize,
) {
    let k1 = k + 1;
    let f = |fld: &str| get_f64(tab, sec, cid, "in", &format!("{fld}:{k1}"));
    let idx_pp = spyres_chem::category_id("pp") - 1;
    let idx_cno = spyres_chem::category_id("cno") - 1;
    let idx_3alf = spyres_chem::category_id("tri_alpha") - 1;
    m.aux.eps_nuc_categories[k][idx_pp] = f("eps_pp");
    m.aux.eps_nuc_categories[k][idx_cno] = f("eps_cno");
    m.aux.eps_nuc_categories[k][idx_3alf] = f("eps_3alf");
    let mix_code = get_i64(tab, sec, cid, "in", &format!("mixing_type:{k1}"));
    m.mixing_type[k] = mixing_from_code(mix_code);
    for j in 0..species {
        let j1 = j + 1;
        m.xa[k * species + j] =
            get_f64(tab, sec, cid, "in", &format!("xa:{k1}:{j1}"));
        m.xa_start[k * species + j] =
            get_f64(tab, sec, cid, "in", &format!("xa_start:{k1}:{j1}"));
    }
    let mut xh = 0.0;
    let mut yh = 0.0;
    for (j, nm) in m.iso_names.iter().enumerate() {
        let xv = m.xa[k * species + j];
        if nm == "h1" || nm == "h2" {
            xh += xv;
        } else if nm == "he3" || nm == "he4" {
            yh += xv;
        }
    }
    m.xh_mass[k] = xh;
    m.yhe_mass[k] = yh;
    m.z_mass[k] = (1.0 - xh - yh).max(0.0);

    let base = k * nvar;
    m.xh[base + m.layout.i_lnd] = m.lnd[k];
    m.xh[base + m.layout.i_lnt] = m.ln_t[k];
    m.xh[base + m.layout.i_lnr] = m.ln_r[k];
    m.xh[base + m.layout.i_lum] = m.lum[k];
    if let Some(i_v) = m.layout.i_v {
        m.xh[base + i_v] = m.v[k];
    }
    if let Some(i_u) = m.layout.i_u {
        m.xh[base + i_u] = m.u[k];
    }
}

fn build_snapshot_from_tsv(
    tab: &OracleTable,
    sec: &str,
    cid: &str,
) -> (StarModel, NetGeneralInfo) {
    let nz = usize::try_from(get_i64(tab, sec, cid, "in", "nz")).expect("nz");
    let species = usize::try_from(get_i64(tab, sec, cid, "in", "species"))
        .expect("species");
    let net_name = get_row(tab, sec, cid, "in", "net_name")
        .val
        .trim()
        .to_owned();
    let net = net_for_name(&net_name);
    let mut chem_id = Vec::with_capacity(species);
    for j in 0..species {
        let key = format!("chem_id:{}", j + 1);
        chem_id.push(
            usize::try_from(get_i64(tab, sec, cid, "in", &key))
                .expect("chem_id"),
        );
    }
    let mut job = StarJobControls::default();
    job.net_name.clone_from(&net_name);
    let ctrls = init_snapshot_controls(tab, sec, cid);
    let mut m = StarModel::new(nz, chem_id, job, ctrls);
    populate_snapshot_scalars(tab, sec, cid, &mut m);
    let nvar = m.layout.nvar_hydro;
    let _ = NuclideCatalog::builtin_ref();
    for k in 0..nz {
        populate_snapshot_cell_thermo(tab, sec, cid, &mut m, k);
        populate_snapshot_cell_chem_and_xh(
            tab, sec, cid, &mut m, k, species, nvar,
        );
    }
    m.xh_start.clone_from(&m.xh);
    m.lnd_start.clone_from(&m.lnd);
    m.ln_r_start.clone_from(&m.ln_r);
    m.lum_start.clone_from(&m.lum);
    m.v_start.clone_from(&m.v);
    m.u_start.clone_from(&m.u);
    spyres_star::do_report_summaries(&mut m).expect("do_report_summaries");
    let _ = set_phot_info(&mut m);
    (m, net)
}

fn check_history_defs(
    tab: &OracleTable,
) -> spyres_star::io::star_history_def::HistoryColumnRegistry {
    let hreg = history_column_names_init().expect("history registry");
    let hmax = usize::try_from(get_i64(
        tab,
        "hist_def",
        "init",
        "out",
        "h_col_id_max",
    ))
    .expect("hmax");
    assert_eq!(hreg.names.len(), hmax);
    for i in 1..=hmax {
        let name =
            &get_row(tab, "hist_def", "names", "out", &format!("col:{i}")).val;
        assert_eq!(hreg.names[i - 1], *name, "hist col:{i}");
        let id_back =
            get_i64(tab, "hist_def", "id_exact", "out", &format!("col:{i}"));
        assert_eq!(
            i64::try_from(do_get_history_id(&hreg, name)).expect("hid"),
            id_back,
            "hist id_exact:{i}"
        );
    }
    for i in 1..=18 {
        let key = format!("q:{i}");
        let tok = &get_row(tab, "hist_def", "lookup", "in", &key).val;
        let exp = get_i64(tab, "hist_def", "lookup", "out", &key);
        assert_eq!(
            i64::try_from(do_get_history_id(&hreg, tok)).expect("lookup hid"),
            exp,
            "hist lookup {key} ({tok})"
        );
    }
    hreg
}

fn check_profile_defs(tab: &OracleTable) {
    let preg = profile_column_names_init().expect("profile registry");
    let pmax = usize::try_from(get_i64(
        tab,
        "prof_def",
        "init",
        "out",
        "p_col_id_max",
    ))
    .expect("pmax");
    assert_eq!(preg.names.len(), pmax);
    for i in 1..=pmax {
        let name =
            &get_row(tab, "prof_def", "names", "out", &format!("col:{i}")).val;
        assert_eq!(preg.names[i - 1], *name, "prof col:{i}");
        let id_back =
            get_i64(tab, "prof_def", "id_exact", "out", &format!("col:{i}"));
        assert_eq!(
            i64::try_from(do_get_profile_id(&preg, name)).expect("pid"),
            id_back,
            "prof id_exact:{i}"
        );
    }
    for i in 1..=24 {
        let key = format!("q:{i}");
        let tok = &get_row(tab, "prof_def", "lookup", "in", &key).val;
        let exp = get_i64(tab, "prof_def", "lookup", "out", &key);
        assert_eq!(
            i64::try_from(do_get_profile_id(&preg, tok)).expect("lookup pid"),
            exp,
            "prof lookup {key} ({tok})"
        );
    }
}

const HISTORY_SPEC_CASES: &[&str] = &[
    "hspec_model_number",
    "hspec_mixing_regions",
    "hspec_mix_relr_regions",
    "hspec_burning_regions",
    "hspec_burn_relr_regions",
    "hspec_cat_pp",
    "hspec_cat_cno",
    "hspec_center_sp",
    "hspec_center_us",
    "hspec_surface_us",
    "hspec_average_sp",
    "hspec_total_mass_us",
    "hspec_log_total_mass_us",
    "hspec_log_average_sp",
    "hspec_log_center_us",
    "hspec_log_surface_sp",
    "hspec_max_eps_us",
    "hspec_cz_top_sp",
    "hspec_cz_us",
    "hspec_clog_sp",
    "hspec_clog_us",
    "hspec_raw_rate_sp",
    "hspec_screened_rate_us",
    "hspec_eps_nuc_rate_sp",
    "hspec_eps_neu_rate_us",
    "hspec_bad_iso",
    "hspec_bad_cat",
    "hspec_bad_rate",
    "hspec_bad_color",
    "hspec_bad_tok",
];

/// Single `history_columns.list` items through the production parser,
/// compared with upstream's integer specs (`do1_history_spec`,
/// `star/private/history_specs.f90:500-711`).
fn check_history_single_specs(
    tab: &OracleTable,
    snap: &StarModel,
    hreg: &spyres_star::io::star_history_def::HistoryColumnRegistry,
) {
    for &cid in HISTORY_SPEC_CASES {
        let input = get_row(tab, "hist_spec", cid, "in", "tok").val.clone();
        let exp_ierr = get_i64(tab, "hist_spec", cid, "out", "ierr");
        let exp_spec = get_i64(tab, "hist_spec", cid, "out", "spec");
        let exp_special = get_bool(tab, "hist_spec", cid, "out", "special");
        if exp_ierr != 0 {
            assert!(
                parse_star_history_columns(&input, None, snap).is_err(),
                "expected error for hspec {cid} ({input})"
            );
        } else if exp_special {
            // A region item is the history id with `special_case`; its
            // count follows it in the list (`history_specs.f90:322-394`).
            let id = do_get_history_id(hreg, input.trim());
            assert_eq!(i64::try_from(id).expect("id"), exp_spec);
            let codes =
                parse_star_history_columns(&format!("{input} 1"), None, snap)
                    .and_then(|specs| history_spec_codes(&specs))
                    .unwrap_or_else(|e| panic!("hspec {cid} ({input}): {e}"));
            assert_eq!(codes.len(), 2, "hspec {cid}");
            assert!(codes.iter().all(|&c| c > START_OF_SPECIAL_CASES));
        } else {
            let codes = parse_star_history_columns(&input, None, snap)
                .and_then(|specs| history_spec_codes(&specs))
                .unwrap_or_else(|e| panic!("hspec {cid} ({input}): {e}"));
            let codes: Vec<i64> = codes
                .into_iter()
                .map(|c| i64::try_from(c).expect("spec"))
                .collect();
            assert_eq!(codes, vec![exp_spec], "hspec {cid} ({input})");
        }
    }
}

fn check_history_specs_and_list(
    tab: &OracleTable,
    hreg: &spyres_star::io::star_history_def::HistoryColumnRegistry,
    guard: &TempDirGuard,
) -> StarModel {
    let (mut snap, _) = build_snapshot_from_tsv(tab, "hist_prof", "ms_16");
    check_history_single_specs(tab, &snap, hreg);

    let inc_path = guard.root.join("inc_history.list");
    let main_path = guard.root.join("main_history.list");
    fs::write(
        &inc_path,
        "! included history cols\nstar_mass\ncenter_h1\n\
         add_center_abundances\nadd_log_center_abundances\n",
    )
    .expect("write inc");
    let main_text = format!(
        "model_number\ninclude '{}'\nmodel_number ! duplicate ignored\n\
         add_raw_rates\nadd_screened_rates\n\
         add_eps_nuc_rates\nadd_eps_neu_rates\n\
         mixing_regions 3\nmix_relr_regions 2\nburning_regions 3\nburn_relr_regions 2\n",
        inc_path.display()
    );
    fs::write(&main_path, &main_text).expect("write main");
    // `set_history_columns` opens `history_columns_file` relative to the run
    // directory (`star/private/history_specs.f90:108-120`).
    let saved_file = snap.job.history_columns_file.clone();
    snap.override_job_with("test:r2_star_io", "test setup", |__cfg| {
        "main_history.list".clone_into(&mut __cfg.history_columns_file);
    }).unwrap();
    let specs = resolve_star_history_columns(&snap, Some(&guard.root))
        .expect("resolve_star_history_columns");
    snap.override_job_with("test:r2_star_io", "test setup", |__cfg| {
        __cfg.history_columns_file = saved_file;
    }).unwrap();
    let specs_res = history_spec_codes(&specs).expect("history_spec_codes");
    let exp_count = usize::try_from(get_i64(
        tab,
        "hist_spec_list",
        "main_set",
        "out",
        "count",
    ))
    .expect("count");
    assert_eq!(specs_res.len(), exp_count);
    for (idx, &sp) in specs_res.iter().enumerate() {
        let exp = get_i64(
            tab,
            "hist_spec_list",
            "main_set",
            "out",
            &format!("spec:{}", idx + 1),
        );
        assert_eq!(i64::try_from(sp).expect("sp"), exp);
    }
    snap
}

const PROFILE_SPEC_CASES: &[(&str, &str)] = &[
    ("pspec_zone", "zone"),
    ("pspec_xadot", "xadot h1"),
    ("pspec_xaprev", "xaprev he4"),
    ("pspec_ionization", "ionization c12"),
    ("pspec_typ_chg", "typical_charge o16"),
    ("pspec_edv", "edv h1"),
    ("pspec_ex_diff", "extra_diffusion_factor he4"),
    ("pspec_v_rad", "v_rad c12"),
    ("pspec_log_g_rad", "log_g_rad o16"),
    ("pspec_log_conc", "log_concentration h1"),
    ("pspec_diff_dX", "diffusion_dX he4"),
    ("pspec_diff_D", "diffusion_D c12"),
    ("pspec_log_iso", "log h1"),
    ("pspec_raw_rate", "raw_rate rpp_to_he3"),
    ("pspec_scr_rate", "screened_rate rpp_to_he3"),
    ("pspec_eps_nuc", "eps_nuc_rate rc12_to_n14"),
    ("pspec_eps_neu", "eps_neu_rate rn14_to_o16"),
    ("pspec_extra1", "extra 1"),
    ("pspec_extra100", "extra 100"),
    ("pspec_extra_bad", "extra 101"),
    ("pspec_iso_h1", "h1"),
    ("pspec_cat_pp", "pp"),
    ("pspec_bad_rate", "raw_rate bogus_rate"),
    ("pspec_bad_tok", "totally_unknown_prof_col"),
];

fn check_profile_specs_and_ids(tab: &OracleTable, net: &NetGeneralInfo) {
    for &(cid, input) in PROFILE_SPEC_CASES {
        let exp_ierr = get_i64(tab, "prof_spec", cid, "out", "ierr");
        let exp_spec = get_i64(tab, "prof_spec", cid, "out", "spec");
        let toks: Vec<&str> = input.split_whitespace().collect();
        let res = do1_profile_spec(&toks, net);
        if exp_ierr == 0 {
            let (sp, _) = res.unwrap_or_else(|e| panic!("pspec {cid}: {e}"));
            assert_eq!(i64::try_from(sp).expect("sp"), exp_spec, "pspec {cid}");
        } else {
            assert!(res.is_err(), "expected error for {cid}");
        }
    }
    assert_eq!(
        i64::try_from(
            profile_getval_extra::do1_rate(
                net,
                PROF_RAW_RATE_OFFSET,
                "rpp_to_he3"
            )
            .expect("do1_rate")
        )
        .expect("spec"),
        get_i64(tab, "prof_spec", "pspec_raw_rate", "out", "spec")
    );
    let extra_names = ["my_custom_prof_1", "my_custom_prof_2"];
    assert_eq!(
        i64::try_from(get_profile_id("zone", net, &extra_names).expect("zone"))
            .expect("i64"),
        get_i64(tab, "prof_id", "std_zone", "out", "id")
    );
    assert_eq!(
        i64::try_from(
            get_profile_id("xadot h1", net, &extra_names).expect("xadot")
        )
        .expect("i64"),
        get_i64(tab, "prof_id", "nuclide_xadot", "out", "id")
    );
    assert_eq!(
        i64::try_from(
            get_profile_id("my_custom_prof_2", net, &extra_names)
                .expect("extra2")
        )
        .expect("i64"),
        get_i64(tab, "prof_id", "extra_col_2", "out", "id")
    );
    assert!(get_profile_id("no_such_col", net, &extra_names).is_none());
    assert_eq!(get_i64(tab, "prof_id", "missing", "out", "id"), -1);
}

fn check_profile_specs_and_list(
    tab: &OracleTable,
    net: &NetGeneralInfo,
    snap: &StarModel,
    guard: &TempDirGuard,
) {
    check_profile_specs_and_ids(tab, net);
    let p_inc = guard.root.join("inc_profile.list");
    let p_main = guard.root.join("main_profile.list");
    fs::write(&p_inc, "zone\nmass\nadd_abundances\n").expect("write p_inc");
    fs::write(
        &p_main,
        format!(
            "include '{}'\nzone ! duplicate ignored\nlogT\nadd_log_abundances\n\
             add_reaction_categories\nadd_raw_rates\nadd_screened_rates\n\
             add_eps_nuc_rates\nadd_eps_neu_rates\n",
            p_inc.display()
        ),
    )
    .expect("write p_main");
    let p_text = fs::read_to_string(&p_main).expect("read p_main");
    let parsed_p = parse_star_profile_columns_with_net(
        &p_text,
        Some(&guard.root),
        Some(net),
    )
    .expect("parse profile columns");
    let mut snap_p = snap.clone();
    snap_p.override_job_with("test:r2_star_io", "test setup", |__cfg| {
        p_main
        .to_str()
        .expect("utf8")
        .clone_into(&mut __cfg.profile_columns_file);
    }).unwrap();
    let _resolved_p = resolve_star_profile_columns(&snap_p, Some(&guard.root))
        .expect("resolve");
    let exp_nstd = usize::try_from(get_i64(
        tab,
        "prof_spec_list",
        "main_set",
        "out",
        "num_std_cols",
    ))
    .expect("nstd");
    // With no rates stored by `save_rates` the rate columns have nothing to
    // read (upstream reads arrays it never set, #169), so this is an error.
    let no_rates = do_get_data_for_profile_columns(snap, &parsed_p, &[])
        .expect_err("rate columns without stored rates");
    assert!(no_rates.to_string().contains("save_rates"), "{no_rates}");
    // The rate columns read the arrays `save_rates` stores after a net
    // evaluation (`star/private/net.f90:790-811`); this snapshot has had
    // none, so give it zeroed arrays.
    let mut snap_rates = snap.clone();
    snap_rates.zone_rates.ensure(snap.nz, net.num_reactions);
    let pdata_list = do_get_data_for_profile_columns_with_extras(
        &snap_rates,
        &parsed_p,
        &[],
        &ProfileEvalExtras {
            net: Some(net),
            ..Default::default()
        },
    )
    .expect("pdata");
    assert_eq!(pdata_list.names.len(), exp_nstd);
    let spec_ids: Vec<usize> =
        get_i64(tab, "prof_spec_list", "main_set", "out", "spec_count")
            .try_into()
            .map(|n: usize| {
                (1..=n)
                    .map(|k| {
                        usize::try_from(get_i64(
                            tab,
                            "prof_spec_list",
                            "main_set",
                            "out",
                            &format!("spec:{k}"),
                        ))
                        .expect("spec")
                    })
                    .collect()
            })
            .expect("spec_count");
    assert_eq!(
        do_get_num_standard_profile_columns(
            Some(&spec_ids),
            snap.species,
            net.reactions.len(),
        ),
        exp_nstd
    );
}

#[test]
fn r2_star_io_defs_specs() {
    let tab = parse_oracle_table();
    let net = net_for_name("basic.net");
    let hreg = check_history_defs(&tab);
    check_profile_defs(&tab);
    let guard = TempDirGuard::new("defs");
    let snap = check_history_specs_and_list(&tab, &hreg, &guard);
    check_profile_specs_and_list(&tab, &net, &snap, &guard);
    let sm = star_get_history_output(&snap, "star_mass")
        .expect("defs_specs star_mass");
    assert_bits_eq(
        "defs_specs star_mass",
        sm,
        get_f64(&tab, "hist_eval", "ms_16", "out", "val:star_mass"),
    );
    let pid_m = get_profile_id("mass", &net, &[]).expect("defs_specs mass id");
    let pm =
        get_profile_val(&snap, pid_m, 1, &ProfileEvalExtras::default(), &[])
            .expect("defs_specs mass z1");
    assert_bits_eq(
        "defs_specs prof mass z1",
        pm,
        get_f64(&tab, "prof_eval", "ms_16", "out", "mass:z1"),
    );
}

fn check_report_cores_and_at_q(
    tab: &OracleTable,
    cid: &str,
    model: &StarModel,
) {
    let chk = |key: &str, actual: f64| {
        let exp = get_f64(tab, "report", cid, "out", key);
        assert_bits_eq(&format!("report {cid} {key}"), actual, exp);
    };
    let cores = compute_core_masses(model);
    let at_q = get_info_at_q(model, 0.525);
    let _set_c = eval_set_core_info(model, 8);
    let mut cleared = at_q;
    clear_core_info(&mut cleared);
    assert_eq!(cleared.kbdy_1based, 0);

    chk("he_core_mass", cores.he_core_mass);
    chk("co_core_mass", cores.co_core_mass);
    chk("one_core_mass", cores.one_core_mass);
    chk("fe_core_mass", cores.fe_core_mass);
    chk("neutron_rich_core_mass", cores.neutron_rich_core_mass);
    chk("he_core_radius", cores.he_bdy.radius_rsun);
    chk("he_core_lgT", cores.he_bdy.lg_t);
    chk("he_core_lgRho", cores.he_bdy.lg_rho);
    chk("he_core_L", cores.he_bdy.lum_lsun);
    chk("he_core_v", cores.he_bdy.vel_cms);
    chk("he_core_omega", cores.he_bdy.omega);
    chk(
        "he_core_omega_div_omega_crit",
        cores.he_bdy.omega_div_omega_crit,
    );
    for (key, idx) in [
        ("he_core_k", cores.he_core_k),
        ("co_core_k", cores.co_core_k),
        ("one_core_k", cores.one_core_k),
        ("fe_core_k", cores.fe_core_k),
        ("neutron_rich_core_k", cores.neutron_rich_core_k),
    ] {
        assert_eq!(
            idx.map_or(0, |k| i64::try_from(k + 1).expect("k")),
            get_i64(tab, "report", cid, "out", key)
        );
    }

    assert_eq!(
        i64::try_from(at_q.kbdy_1based).expect("k"),
        get_i64(tab, "report", cid, "out", "q525_kbdy")
    );
    chk("q525_m", at_q.mass_msun);
    chk("q525_r", at_q.radius_rsun);
    chk("q525_lgT", at_q.lg_t);
    chk("q525_lgRho", at_q.lg_rho);
    chk("q525_L", at_q.lum_lsun);
    chk("q525_v", at_q.vel_cms);
    chk("q525_lgP", at_q.lg_p);
    chk("q525_g", at_q.g_cms2);
    chk("q525_X", at_q.x);
    chk("q525_Y", at_q.y);
    chk("q525_scale_height", at_q.scale_height);
    chk("q525_dlnX_dr", at_q.dlnx_dr);
    chk("q525_dlnY_dr", at_q.dlny_dr);
    chk("q525_dlnRho_dr", at_q.dlnrho_dr);
    chk("q525_omega", at_q.omega);
    chk("q525_omega_div_omega_crit", at_q.omega_div_omega_crit);
}

fn check_report_powers_and_astero(
    tab: &OracleTable,
    cid: &str,
    model: &StarModel,
    ctx: &StepReportContext,
) {
    let chk = |key: &str, actual: f64| {
        let exp = get_f64(tab, "report", cid, "out", key);
        assert_bits_eq(&format!("report {cid} {key}"), actual, exp);
    };
    let powers = compute_power_categories(model).expect("powers");
    let min_g1 = eval_min_gamma1(model);
    let omega_div = eval_center_omega_div_omega_crit(model);
    let mx_summary = eval_conv_and_mx_summary(model);
    let cz_pairs: Vec<(f64, f64)> = Vec::new();
    let _mcc = set_mass_conv_core(model, &cz_pairs);
    let _mscc = set_mass_semiconv_core(mx_summary.mass_conv_core);
    let mass_info = get_mass_info(model, &model.dm).expect("mass_info");
    let surf_rot = eval_surf_avg_rotation_info(model);
    let (ac_r, dnu, nmax, dpg) = eval_astero_report_scalars(model, &ctx.phot);

    chk("power_h_burn", powers.power_h_burn);
    chk("power_he_burn", powers.power_he_burn);
    chk("power_z_burn", powers.power_z_burn);
    chk("power_photo", powers.power_photo);
    chk("power_nuc_burn", powers.power_nuc_burn);
    chk("power_nuc_neutrinos", powers.power_nuc_neutrinos);
    chk("power_nonnuc_neutrinos", powers.power_non_nuc_neu);
    chk("power_neutrinos", powers.power_neutrinos);
    chk("min_gamma1", min_g1);
    chk("center_omega_div_omega_crit", omega_div.expect("omega_div"));
    chk("mass_conv_core", mx_summary.mass_conv_core);
    chk("mass_semiconv_core", mx_summary.mass_semiconv_core);
    chk("conv_mx1_top", mx_summary.conv_mx_q[0]);
    chk("conv_mx1_bot", mx_summary.conv_mx_q[1]);
    chk("conv_mx2_top", mx_summary.conv_mx_q[2]);
    chk("conv_mx2_bot", mx_summary.conv_mx_q[3]);
    chk("mx1_top", mx_summary.mx_q[0]);
    chk("mx1_bot", mx_summary.mx_q[1]);
    chk("mx2_top", mx_summary.mx_q[2]);
    chk("mx2_bot", mx_summary.mx_q[3]);
    chk("star_mass_h1", mass_info.star_mass_h1);
    chk("star_mass_he3", mass_info.star_mass_he3);
    chk("star_mass_he4", mass_info.star_mass_he4);
    chk("star_mass_c12", mass_info.star_mass_c12);
    chk("star_mass_n14", mass_info.star_mass_n14);
    chk("star_mass_o16", mass_info.star_mass_o16);
    chk("star_mass_ne20", mass_info.star_mass_ne20);
    for nm in ["pp", "cno", "tri_alpha"] {
        let cid_cat = spyres_chem::category_id(nm);
        let cv =
            center_value_eps_burn(model, cid_cat - 1).expect("center burn");
        chk(&format!("center_eps_burn:{cid_cat}"), cv);
        chk(
            &format!("L_by_category:{cid_cat}"),
            ctx.cat_lum_lsun[cid_cat - 1],
        );
    }
    chk("photosphere_L", ctx.phot.l_lsun);
    chk("Teff", ctx.phot.black_body_t);
    chk("photosphere_r", ctx.phot.r_rsun);
    chk("photosphere_acoustic_r", ac_r);
    chk("delta_nu", dnu);
    chk("nu_max", nmax);
    chk("delta_Pg", dpg);
    chk("kh_timescale", ctx.kh_timescale_yr);
    chk("nuc_timescale", ctx.nuc_timescale_yr);
    chk("dynamic_timescale", ctx.dynamic_timescale_s);
    assert_bits_eq("surf_rot omega", surf_rot.omega, ctx.surf_rot.omega);
}

fn check_report_surface_and_regions(
    tab: &OracleTable,
    cid: &str,
    model: &StarModel,
) {
    let chk = |key: &str, actual: f64| {
        let exp = get_f64(tab, "report", cid, "out", key);
        assert_bits_eq(&format!("report {cid} {key}"), actual, exp);
    };
    let surf = get_info_at_surface(model).expect("surface");
    let mach1_vel = if model.controls.u_flag {
        Some(model.u.as_slice())
    } else {
        Some(model.v.as_slice())
    };
    let r_mid_4 = f64::midpoint(model.r[3], model.r[4]);
    let mach1 = get_mach1_location_info(model, false, 4, mach1_vel, r_mid_4)
        .expect("mach1");
    let regions = get_mixing_regions(model);
    let epsnuc_z = eval_epsnuc_zones_checked(model).expect("epsnuc_zones");

    chk("surf_bdy_time", surf.bdy_time);
    chk("surf_bdy_m", surf.bdy_m);
    chk("surf_bdy_r", surf.bdy_r);
    chk("surf_bdy_lgT", surf.bdy_lg_t);
    chk("surf_bdy_lgRho", surf.bdy_lg_rho);
    chk("surf_bdy_L", surf.bdy_l);
    chk("surf_bdy_v", surf.bdy_v);
    chk("surf_bdy_omega", surf.bdy_omega);
    chk(
        "surf_bdy_omega_div_omega_crit",
        surf.bdy_omega_div_omega_crit,
    );
    assert_eq!(
        i64::try_from(mach1.mach1_k).expect("k"),
        get_i64(tab, "report", cid, "out", "mach1_k")
    );
    if mach1.mach1_k > 0 {
        chk("mach1_mass", mach1.mach1_mass);
        chk("mach1_q", mach1.mach1_q);
        chk("mach1_radius", mach1.mach1_radius);
        chk("mach1_velocity", mach1.mach1_velocity);
        chk("mach1_csound", mach1.mach1_csound);
        chk("mach1_lgT", mach1.mach1_lg_t);
        chk("mach1_lgRho", mach1.mach1_lg_rho);
        chk("mach1_lgP", mach1.mach1_lg_p);
        chk("mach1_gamma1", mach1.mach1_gamma1);
        chk("mach1_entropy", mach1.mach1_entropy);
        chk("mach1_tau", mach1.mach1_tau);
    }
    for i in 0..3 {
        for z in 0..4 {
            chk(
                &format!("burn_zone_{}:{}", z + 1, i + 1),
                epsnuc_z[i * 4 + z],
            );
        }
    }
    assert_eq!(
        i64::try_from(regions.len()).expect("nreg"),
        get_i64(tab, "report", cid, "out", "num_mixing_regions")
    );
    for (m_idx, &(mtype, top0, bot0)) in regions.iter().enumerate() {
        let idx1 = m_idx + 1;
        assert_eq!(
            i64::from(mtype.code()),
            get_i64(tab, "report", cid, "out", &format!("mix_reg_type:{idx1}"))
        );
        assert_eq!(
            i64::try_from(top0 + 1).expect("top1"),
            get_i64(tab, "report", cid, "out", &format!("mix_reg_top:{idx1}"))
        );
        assert_eq!(
            i64::try_from(bot0 + 1).expect("bot1"),
            get_i64(tab, "report", cid, "out", &format!("mix_reg_bot:{idx1}"))
        );
    }
}

#[test]
fn r2_star_io_report_and_boundaries() {
    let tab = parse_oracle_table();
    for cid in ["ms_16", "rot_v_16", "core_u_16"] {
        let (mut model, _net) = build_snapshot_from_tsv(&tab, "report", cid);
        // `do_report` stores the surface averages before its readers
        // (`star/private/report.f90:211`).
        spyres_star::io::report::set_surf_avg_rotation_info(&mut model);
        let ctx = StepReportContext::compute_checked(&model)
            .unwrap_or_else(|e| panic!("StepReportContext {cid}: {e}"));
        check_report_cores_and_at_q(&tab, cid, &model);
        check_report_powers_and_astero(&tab, cid, &model, &ctx);
        check_report_surface_and_regions(&tab, cid, &model);
    }
    assert_ne!(format_mesa_dbl(1.5), "");
    assert_ne!(format_mesa_int(42), "");
    assert_ne!(format_mesa_header_str("star_mass"), "");
}

const HISTORY_TEST_COLS: &[&str] = &[
    "model_number",
    "num_zones",
    "star_age",
    "star_age_sec",
    "star_age_min",
    "star_age_hr",
    "star_age_day",
    "star_age_yr",
    "log_star_age",
    "log_star_age_sec",
    "star_mass",
    "log_star_mass",
    "delta_mass",
    "log_xmstar",
    "star_mdot",
    "log_abs_mdot",
    "time_step",
    "time_step_sec",
    "log_dt",
    "log_dt_sec",
    "time_step_days",
    "log_dt_days",
    "Tsurf_factor",
    "tau_factor",
    "log_tau_center",
    "tau_surface",
    "species",
    "m_center_gm",
    "r_center_cm",
    "r_center_km",
    "m_center",
    "r_center",
    "L_center",
    "log_L_center_ergs_s",
    "log_L_center",
    "v_center",
    "v_center_kms",
    "star_gravitational_mass",
    "star_mass_grav_div_mass",
    "mass_conv_core",
    "conv_mx1_top",
    "conv_mx1_bot",
    "conv_mx2_top",
    "conv_mx2_bot",
    "mx1_top",
    "mx1_bot",
    "mx2_top",
    "mx2_bot",
    "power_h_burn",
    "power_he_burn",
    "power_z_burn",
    "power_nuc_burn",
    "power_photo",
    "log_LH",
    "log_LHe",
    "log_LZ",
    "log_Lnuc",
    "Lnuc",
    "pp",
    "cno",
    "tri_alpha",
    "he_core_mass",
    "co_core_mass",
    "one_core_mass",
    "fe_core_mass",
    "neutron_rich_core_mass",
    "log_Teff",
    "log_L",
    "log_R",
    "log_g",
    "v_div_csound_surf",
    "log_cntr_P",
    "log_cntr_Rho",
    "log_cntr_T",
    "center_mu",
    "center_ye",
    "center_abar",
    "center_h1",
    "surface_h1",
    "average_h1",
    "log_average_h1",
    "total_mass_h1",
    "cz_log_xa_h1",
    "cz_top_log_xa_h1",
    "max_eps_nuc_log_xa_h1",
];

fn check_history_rows(
    tab: &OracleTable,
    cid: &str,
    model: &StarModel,
    ctx: &StepReportContext,
    specs: &[spyres_star::io::history::HistoryColumnSpec],
) -> Vec<(String, MesaCellValue)> {
    let row_a = evaluate_star_history_row(model, specs).expect("eval");
    let row_b = evaluate_star_history_row_with_ctx(model, specs, ctx)
        .expect("eval_ctx");
    assert_eq!(row_a.len(), HISTORY_TEST_COLS.len());
    assert_eq!(row_a.len(), row_b.len());
    for (idx, col) in HISTORY_TEST_COLS.iter().enumerate() {
        let is_int =
            get_bool(tab, "hist_eval", cid, "out", &format!("is_int:{col}"));
        match (&row_a[idx].1, &row_b[idx].1) {
            (MesaCellValue::Int(va), MesaCellValue::Int(vb)) => {
                assert!(is_int, "hist {cid} {col} expected float");
                assert_eq!(va, vb);
                let exp = get_i64(
                    tab,
                    "hist_eval",
                    cid,
                    "out",
                    &format!("val:{col}"),
                );
                assert_eq!(*va, exp, "hist_eval {cid} {col}");
            }
            (MesaCellValue::Float(va), MesaCellValue::Float(vb)) => {
                assert!(!is_int, "hist {cid} {col} expected int");
                assert_bits_eq(&format!("ctx match {cid} {col}"), *va, *vb);
                let exp = get_f64(
                    tab,
                    "hist_eval",
                    cid,
                    "out",
                    &format!("val:{col}"),
                );
                assert_bits_eq(&format!("hist_eval {cid} {col}"), *va, exp);
            }
            _ => panic!("mismatched cell variant for {cid} {col}"),
        }
    }
    row_a
}

/// The terminal `get1_hist_value` against the oracle rows
/// `get1_star_mass_ok` and `get1_missing_ok`.
fn check_get1_oracle_rows(tab: &OracleTable, cid: &str, model: &StarModel) {
    // `get1_hist_value` after `write_history_info`: no `pgstar` row, no
    // `run_star_extras` columns and no binary, so neither a star column nor an
    // unknown name is found (`star/private/history.f90:3266-3335`).
    let null_extras = spyres_star::inlist::runner::DefaultStarExtras;
    let sources =
        spyres_star::io::terminal::HistoryValueSources::single(&null_extras);
    for (name, key) in [
        ("star_mass", "get1_star_mass_ok"),
        ("no_such_hist_col", "get1_missing_ok"),
    ] {
        let found =
            spyres_star::io::terminal::get1_hist_value(model, name, &sources)
                .expect("get1_hist_value")
                .is_some();
        assert_eq!(
            found,
            get_bool(tab, "hist_data", cid, "out", key),
            "get1_hist_value {cid} {name}"
        );
    }
}

/// `get_history_specs` / `get_history_values`
/// (`star/private/history.f90:3220-3397`): one spec per name, `-1` for a
/// region count item, and the value `history_getval` gives.
fn check_history_query_specs(model: &StarModel) {
    let q_specs = spyres_star::io::history::get_history_specs(
        model,
        &["model_number", "burning_regions 2"],
        false,
    );
    assert!(q_specs[0].is_some() && q_specs[1].is_none());
    let q_vals = spyres_star::io::history::get_history_values(model, &q_specs)
        .expect("history values");
    let mn = i64::try_from(model.model_number).expect("model number");
    assert!(matches!(q_vals[0], Some(MesaCellValue::Int(v)) if v == mn));
    assert!(q_vals[1].is_none());
}

fn check_history_extras_and_writer(
    tab: &OracleTable,
    cid: &str,
    model: &mut StarModel,
    ctx: &StepReportContext,
    specs: &[spyres_star::io::history::HistoryColumnSpec],
    row_a: &[(String, MesaCellValue)],
) {
    let sm_val = star_get_history_output(model, "star_mass")
        .expect("star_get_history_output");
    assert_bits_eq(
        "star_get_history_output star_mass",
        sm_val,
        get_f64(tab, "hist_eval", cid, "out", "val:star_mass"),
    );
    check_get1_oracle_rows(tab, cid, model);
    let h1_id = NuclideCatalog::builtin_ref()
        .get_nuclide_index("h1")
        .expect("h1 nuclide");
    let h1_slot = model.net_iso.get(h1_id).copied().flatten();
    assert_bits_eq(
        "star_avg_x_slot h1",
        star_avg_x_slot(model, h1_slot),
        get_f64(tab, "hist_eval", cid, "out", "val:average_h1"),
    );
    let _ = center_avg_x_by_name(model, "h1");
    let nu_max = get_f64(tab, "hist_prof", cid, "in", "nu_max");
    for (col, el, nu_fac) in [
        ("int_k_r_dr_nu_max_Sl1", 1_i32, 1.0_f64),
        ("int_k_r_dr_2pt0_nu_max_Sl1", 1, 2.0),
        ("int_k_r_dr_0pt5_nu_max_Sl2", 2, 0.5),
    ] {
        let v = get_int_k_r_dr(model, el, nu_max, nu_fac).expect(col);
        assert_bits_eq(
            &format!("{cid} {col}"),
            v,
            get_f64(tab, "hist_eval", cid, "out", &format!("val:{col}")),
        );
    }
    let k2 = apsidal_constant(model, 2).expect("apsidal");
    let exp_k2 =
        get_f64(tab, "hist_eval", cid, "out", "val:apsidal_constant_k2");
    assert_bits_eq(&format!("{cid} apsidal_constant_k2"), k2, exp_k2);
    for gcol in ["grav_dark_L_polar", "grav_dark_Teff_equatorial"] {
        let gv = star_get_history_output(model, gcol).expect(gcol);
        assert_bits_eq(
            &format!("{cid} {gcol}"),
            gv,
            get_f64(tab, "hist_eval", cid, "out", &format!("val:{gcol}")),
        );
    }
    assert_eq!(
        eval_history_mixing_regions(model, &ctx.d_mix_non_rotation, 4)
            .expect("mixing regions")
            .len(),
        4
    );
    assert_eq!(eval_history_burning_regions(model, 4).len(), 4);

    check_history_query_specs(model);

    let guard = TempDirGuard::new("hist_write");
    let hpath = guard.root.join("history.data");
    let _hdr = format_star_history_file_header(model, specs);
    let _hdr_ex =
        format_star_history_file_header_with_extras(model, specs, &[], &[]);
    let _line = format_star_history_data_line_with_extra(row_a, &[]);
    let mut hw = IncrementalHistoryWriter::new(hpath.clone(), specs.to_vec());
    hw.write_step(model).expect("write_step");
    assert!(hpath.exists());
    // `do_name` defined every written column (`star/private/history.f90:
    // 584-595`); `get1_hist_value` finds an extra column only under a
    // defined name (`:3266-3337`).
    let first = specs[0].column_name();
    let extra = vec![(first.clone(), 7.5)];
    assert_eq!(
        spyres_star::io::history::names::get1_hist_value(
            model,
            &first,
            &extra,
            &[]
        ),
        Some(7.5)
    );
    let other = vec![(String::from("not_a_column"), 1.0)];
    assert_eq!(
        spyres_star::io::history::names::get1_hist_value(
            model,
            "not_a_column",
            &other,
            &[]
        ),
        None
    );
    model.override_controls_with("test:r2_star_io", "test setup", |__cfg| {
        __cfg.output.need_to_set_history_names_etc = true;
    }).unwrap();
    spyres_star::io::history::names::define_history_names(
        model,
        ["not_a_column"],
    );
    assert_eq!(
        spyres_star::io::history::names::get1_hist_value(
            model,
            "not_a_column",
            &other,
            &[]
        ),
        Some(1.0)
    );
}

#[test]
fn r2_star_io_history() {
    let tab = parse_oracle_table();
    let cols_text = HISTORY_TEST_COLS.join("\n");
    for cid in ["ms_16", "rot_v_16", "core_u_16"] {
        let (mut model, _net) = build_snapshot_from_tsv(&tab, "hist_prof", cid);
        model.override_controls_with("test:r2_star_io", "test setup", |__cfg| {
            __cfg.output.need_to_set_history_names_etc = true;
        }).unwrap();
        let ctx = StepReportContext::compute_checked(&model).expect("ctx");
        let specs = parse_star_history_columns(&cols_text, None, &model)
            .expect("parse");
        let row_a = check_history_rows(&tab, cid, &model, &ctx, &specs);
        check_history_extras_and_writer(
            &tab, cid, &mut model, &ctx, &specs, &row_a,
        );
    }
}

const PROFILE_TEST_COLS: &[&str] = &[
    "zone",
    "k",
    "L",
    "luminosity",
    "lum_erg_s",
    "log_abs_lum_erg_s",
    "log_Lrad_div_Ledd",
    "log_Lrad_div_L",
    "lum_rad",
    "lum_conv",
    "grav",
    "log_g",
    "r_div_g",
    "g_div_r",
    "net_nuclear_energy",
    "net_energy",
    "logL",
    "log_Ledd",
    "lum_div_Ledd",
    "log_L_div_Ledd",
    "signed_log_power",
    "log_abs_v",
    "v",
    "velocity",
    "v_kms",
    "vel_km_per_s",
    "radius_km",
    "radius_cm",
    "radius",
    "rmid",
    "logR",
    "log_q",
    "q",
    "dq",
    "log_dq",
    "pgas_div_p",
    "prad_div_pgas",
    "log_mass",
    "mass",
    "mass_grams",
    "mmid",
    "dm",
    "dm_bar",
    "logT",
    "logRho",
    "logP",
    "x_mass_fraction_H",
    "y_mass_fraction_He",
    "z_mass_fraction_metals",
    "pp",
    "cno",
    "tri_alpha",
    "brunt_N2",
    "brunt_N_div_r_integral",
    "k_r_integral",
    "conv_vel_div_L_vel",
    "dlog_h1_dlogP",
    "dlog_pp_dlogP",
    "omega",
    "log_j_rot",
    "w_div_w_crit_roche",
    "fp_rot",
    "ft_rot",
    "log_opacity",
    "csound",
];

fn check_profile_snapshot(tab: &OracleTable, cid: &str, p_text: &str) {
    let (model, net) = build_snapshot_from_tsv(tab, "hist_prof", cid);
    let extras = ProfileEvalExtras::default();
    let zones = [1_usize, 2, 8, 16];
    for &col in PROFILE_TEST_COLS {
        let pid = get_profile_id(col, &net, &[])
            .unwrap_or_else(|| panic!("get_profile_id({col})"));
        assert_eq!(
            i64::try_from(pid).expect("pid"),
            get_i64(tab, "prof_eval", cid, "out", &format!("pid:{col}")),
            "pid {cid} {col}"
        );
        for k1 in zones {
            let val = get_profile_val(&model, pid, k1, &extras, &[])
                .unwrap_or_else(|e| {
                    panic!("get_profile_val({col}, k={k1}): {e}")
                });
            let exp =
                get_f64(tab, "prof_eval", cid, "out", &format!("{col}:z{k1}"));
            assert_bits_eq(&format!("prof_eval {cid} {col} z{k1}"), val, exp);
        }
    }
    assert!(get_l_vel(&model, 8).is_ok());
    assert!(get_k_r_integral(&model, 8, 1, 1.0, 1.0).is_ok());
    assert!(get_brunt_n_div_r_integral(&model, 8).is_ok());
    assert!(get_dlogx_dlogp(&model, 8, 1).is_ok());
    assert!(get_dlog_eps_dlogp(&model, 8, 1).is_ok());
    let _ = if_rot(&model, &model.omega, 0, 0.0);
    let _ = if_rot_ad(&model, &model.aux.u_face_ad, 0, 0.0);

    let resolved =
        parse_star_profile_columns_with_net(p_text, None, Some(&net))
            .expect("parse profile");
    let mut model_p = model.clone();
    model_p.override_job_with("test:r2_star_io", "test setup", |__cfg| {
        __cfg.profile_columns_file = String::new();
    }).unwrap();
    let _resolved_default = resolve_star_profile_columns(&model_p, None);
    let pdata = do_get_data_for_profile_columns(&model, &resolved, &[])
        .expect("do_get_data_for_profile_columns");
    assert_eq!(
        pdata.names.len(),
        usize::try_from(get_i64(tab, "prof_data", cid, "out", "nstd"))
            .expect("nstd")
    );
    let ctx = StepReportContext::compute_checked(&model).expect("ctx");
    let guard = TempDirGuard::new("prof_write");
    let mut p_idx = ProfilesIndex::default();
    let fname =
        get_model_profile_filename(&guard.root, &model.controls.output, 1);
    let _txt =
        format_star_profile_text_checked(&model, &resolved).expect("fmt");
    let _txt_raw = format_star_profile_text(&model, &resolved);
    write_profile_info(&model, &resolved, &ctx, &fname, &[], &[], &extras)
        .expect("write_profile_info");
    // `do_save_profiles` zeroes unused v/u/omega and resets the priority
    // (`star/private/profile.f90:960-962, 1000`), so it takes a copy.
    let mut save_model = model.clone();
    let _saved_opt = p_idx
        .do_save_profiles(
            &mut save_model,
            &resolved,
            &ctx,
            &guard.root,
            &[],
            &[],
            &extras,
        )
        .expect("do_save_profiles");
    let _slot_no = p_idx.pick_model_profile_number(5).expect("pick");
    p_idx.make_room_for_profile_info(2, 5);
    let idx_path = guard.root.join("profiles.index");
    p_idx.write_profiles_list(&idx_path).expect("write index");
    let _reloaded = read_profiles_info(&idx_path, 5);
    let saved = p_idx
        .save_profile(&model, &resolved, &guard.root, 1)
        .expect("save_profile");
    assert!(saved.exists());
}

#[test]
fn r2_star_io_profile() {
    let tab = parse_oracle_table();
    let p_text = format!(
        "{}\nh1\nlog h1\nxadot h1\nxaprev h1\nlog_concentration h1\n",
        PROFILE_TEST_COLS.join("\n")
    );
    for cid in ["ms_16", "rot_v_16", "core_u_16"] {
        check_profile_snapshot(&tab, cid, &p_text);
    }
}

fn check_mod_io_cells(
    tab: &OracleTable,
    cid: &str,
    parsed: &StarModel,
    exp_nz: usize,
    exp_sp: usize,
) {
    for k in 1..=exp_nz {
        let k0 = k - 1;
        assert_bits_eq(
            &format!("{cid} rd_lnd:{k}"),
            parsed.lnd[k0],
            get_f64(tab, "mod_io", cid, "out", &format!("rd_lnd:{k}")),
        );
        assert_bits_eq(
            &format!("{cid} rd_lnT:{k}"),
            parsed.ln_t[k0],
            get_f64(tab, "mod_io", cid, "out", &format!("rd_lnT:{k}")),
        );
        assert_bits_eq(
            &format!("{cid} rd_lnR:{k}"),
            parsed.ln_r[k0],
            get_f64(tab, "mod_io", cid, "out", &format!("rd_lnR:{k}")),
        );
        assert_bits_eq(
            &format!("{cid} rd_L:{k}"),
            parsed.lum[k0],
            get_f64(tab, "mod_io", cid, "out", &format!("rd_L:{k}")),
        );
        assert_bits_eq(
            &format!("{cid} rd_dq:{k}"),
            parsed.dq[k0],
            get_f64(tab, "mod_io", cid, "out", &format!("rd_dq:{k}")),
        );
        assert_bits_eq(
            &format!("{cid} rd_xa1:{k}"),
            parsed.xa[k0 * exp_sp],
            get_f64(tab, "mod_io", cid, "out", &format!("rd_xa1:{k}")),
        );
        if parsed.controls.v_flag {
            assert_bits_eq(
                &format!("{cid} rd_v:{k}"),
                parsed.v[k0],
                get_f64(tab, "mod_io", cid, "out", &format!("rd_v:{k}")),
            );
        }
        if parsed.controls.rotation_flag {
            assert_bits_eq(
                &format!("{cid} rd_omega:{k}"),
                parsed.omega[k0],
                get_f64(tab, "mod_io", cid, "out", &format!("rd_omega:{k}")),
            );
            assert_bits_eq(
                &format!("{cid} rd_jrot:{k}"),
                parsed.j_rot[k0],
                get_f64(tab, "mod_io", cid, "out", &format!("rd_jrot:{k}")),
            );
        }
    }
}

fn check_mod_io_case(tab: &OracleTable, cid: &str) {
    let nlines =
        usize::try_from(get_i64(tab, "mod_io", cid, "modline", "nlines"))
            .expect("nlines");
    let mut mod_text = String::new();
    for l in 1..=nlines {
        mod_text.push_str(
            &get_row(tab, "mod_io", cid, "modline", &format!("line:{l}")).val,
        );
        mod_text.push('\n');
    }
    let guard = TempDirGuard::new("mod_io");
    let mod_path = guard.root.join(format!("{cid}.mod"));
    fs::write(&mod_path, &mod_text).expect("write .mod");
    let parsed = read_mod_str(
        &mod_text,
        StarControls::default(),
        StarJobControls::default(),
    )
    .unwrap_or_else(|e| panic!("read_mod_str {cid}: {e}"));
    let exp_nz = usize::try_from(get_i64(tab, "mod_io", cid, "out", "read_nz"))
        .expect("nz");
    let exp_sp =
        usize::try_from(get_i64(tab, "mod_io", cid, "out", "read_species"))
            .expect("species");
    assert_eq!(parsed.nz, exp_nz);
    assert_eq!(parsed.species, exp_sp);
    check_mod_io_cells(tab, cid, &parsed, exp_nz, exp_sp);

    let rt_str = write_mod_string(&parsed).expect("write_mod_string");
    let rt = read_mod_str(&rt_str, (*parsed.controls).clone(), (*parsed.job).clone())
        .expect("round-trip read_mod_str");
    assert_eq!(rt.nz, parsed.nz);
    for k in 0..rt.nz {
        assert_bits_eq(&format!("{cid} rt lnd:{k}"), rt.lnd[k], parsed.lnd[k]);
    }
    let mut props = SavedModelProperties {
        model_number: -1,
        star_age: -1.0,
        ..SavedModelProperties::default()
    };
    do_read_saved_model_properties(&mod_path, &mut props)
        .expect("do_read_saved_model_properties");
    let mut mod_num = -1_i64;
    do_read_saved_model_number(&mod_path, &mut mod_num)
        .expect("do_read_saved_model_number");
    let mut mod_age = -1.0_f64;
    do_read_saved_model_age(&mod_path, &mut mod_age)
        .expect("do_read_saved_model_age");
    assert_eq!(mod_num, props.model_number);
    assert_bits_eq("age match", mod_age, props.star_age);

    let after_hdr: String =
        mod_text.lines().skip(4).collect::<Vec<_>>().join("\n");
    let mut net_out = String::new();
    do_read_net_name(
        BufReader::new(Cursor::new(after_hdr.as_bytes())),
        &mut net_out,
    )
    .expect("do_read_net_name");
    assert_eq!(
        net_out,
        get_row(tab, "mod_io", cid, "out", "read_net_name").val
    );
}

fn check_ctrls_io_real(
    tab: &OracleTable,
    ctrls: &mut StarControls,
    job: &mut StarJobControls,
    unw: &mut ControlsUnwiredState,
    nml: &mut ControlsNamelistBuffer,
) {
    assert_eq!(
        check_controls("dedt").is_ok(),
        get_i64(tab, "ctrls_io", "check_dedt", "out", "ierr") == 0
    );
    assert_eq!(
        check_controls("eps_grav").is_ok(),
        get_i64(tab, "ctrls_io", "check_eps_grav", "out", "ierr") == 0
    );
    assert_eq!(
        check_controls("bogus").is_ok(),
        get_i64(tab, "ctrls_io", "check_bogus", "out", "ierr") == 0
    );
    set_control(ctrls, job, unw, nml, "initial_mass", "2.25d0")
        .expect("initial_mass");
    assert_bits_eq(
        "set_initial_mass",
        ctrls.initial_mass,
        get_f64(tab, "ctrls_io", "set_initial_mass", "out", "val"),
    );
    let _got_m =
        get_control(ctrls, job, unw, nml, "initial_mass").expect("get_m");
    set_control(ctrls, job, unw, nml, "mixing_length_alpha", "1.875d0")
        .expect("alpha");
    assert_bits_eq(
        "set_alpha_mlt",
        ctrls.mixing_length_alpha,
        get_f64(tab, "ctrls_io", "set_alpha_mlt", "out", "val"),
    );
    set_control(ctrls, job, unw, nml, "x_ctrl(4)", "3.5d0").expect("x_ctrl(4)");
    assert_bits_eq(
        "set_x_ctrl_4",
        ctrls.x_ctrl[3],
        get_f64(tab, "ctrls_io", "set_x_ctrl_4", "out", "val"),
    );
    set_control(ctrls, job, unw, nml, "overshoot_f(2)", "0.016d0")
        .expect("overshoot_f(2)");
    assert_bits_eq(
        "set_overshoot_f_2",
        ctrls.mix_wind.overshoot_sets[1].f,
        get_f64(tab, "ctrls_io", "set_overshoot_f_2", "out", "val"),
    );
}

fn check_ctrls_io(tab: &OracleTable, guard: &TempDirGuard) -> StarJobControls {
    let mut ctrls = StarControls::default();
    let mut job = StarJobControls::default();
    let mut unw = ControlsUnwiredState::default();
    let mut nml = ControlsNamelistBuffer::default();
    check_ctrls_io_real(tab, &mut ctrls, &mut job, &mut unw, &mut nml);
    set_control(
        &mut ctrls,
        &mut job,
        &mut unw,
        &mut nml,
        "MLT_option",
        "'Henyey'",
    )
    .expect("mlt_option");
    assert_eq!(ctrls.mlt_option, MltOption::Henyey);
    assert_eq!(
        get_control(&ctrls, &job, &unw, &mut nml, "MLT_option")
            .expect("get mlt")
            .trim(),
        get_row(tab, "ctrls_io", "get_mlt_option", "out", "str").val
    );
    set_control(
        &mut ctrls,
        &mut job,
        &mut unw,
        &mut nml,
        "max_model_number",
        "250",
    )
    .expect("max_model_number");
    assert_eq!(
        i64::try_from(ctrls.max_model_number.expect("max_model_number"))
            .expect("i64"),
        get_i64(tab, "ctrls_io", "set_max_model_number", "out", "val")
    );
    set_control(
        &mut ctrls,
        &mut job,
        &mut unw,
        &mut nml,
        "use_ledoux_criterion",
        ".true.",
    )
    .expect("ledoux");
    assert_eq!(
        ctrls.use_ledoux_criterion,
        get_bool(tab, "ctrls_io", "set_ledoux", "out", "val")
    );
    assert!(get_control(&ctrls, &job, &unw, &mut nml, "max_timestep").is_ok());
    assert!(
        get_control(&ctrls, &job, &unw, &mut nml, "no_such_control").is_err()
    );

    set_controls_for_writing(&ctrls, &job, &unw, &mut nml);
    write_controls(
        &ctrls,
        &job,
        &unw,
        &mut nml,
        &guard.root.join("controls.nml"),
    )
    .expect("write_controls");
    job
}

fn check_star_job_read_and_write(
    tab: &OracleTable,
    guard: &TempDirGuard,
    job: &StarJobControls,
    rsp2: &Rsp2Controls,
    sj_unw: &StarJobUnwiredState,
    sj_nml: &mut StarJobNamelistBuffer,
) {
    set_star_job_controls_for_writing(job, rsp2, sj_unw, sj_nml);
    do_write_star_job(
        job,
        rsp2,
        sj_unw,
        sj_nml,
        &guard.root.join("star_job.nml"),
    )
    .expect("do_write_star_job");

    let extra_sj = guard.root.join("extra_sj.inlist");
    fs::write(
        &extra_sj,
        "&star_job\n  new_net_name = 'approx21.net'\n  initial_zfracs = 3\n/\n",
    )
    .expect("write extra_sj");
    let read_sj = guard.root.join("read_sj.inlist");
    fs::write(
        &read_sj,
        "&star_job\n  change_net = .true.\n  read_extra_star_job_inlist(1) = .true.\n  \
         extra_star_job_inlist_name(1) = 'extra_sj.inlist'\n/\n",
    )
    .expect("write read_sj");
    let bundle = InlistBundle::from_file_in_case_dir_with_options(
        &guard.root,
        "read_sj.inlist",
        InlistLoadOptions::default(),
    )
    .expect("do_read_star_job");
    let sj_parsed = &bundle.job;
    assert_eq!(
        sj_parsed.change_net,
        get_bool(tab, "star_job_io", "do_read_star_job", "out", "change_net")
    );
    assert_eq!(
        sj_parsed.new_net_name,
        get_row(
            tab,
            "star_job_io",
            "do_read_star_job",
            "out",
            "new_net_name"
        )
        .val
    );
    assert_eq!(
        i64::from(sj_parsed.initial_zfracs),
        get_i64(
            tab,
            "star_job_io",
            "do_read_star_job",
            "out",
            "initial_zfracs"
        )
    );
}

fn check_star_job_guards(tab: &OracleTable, job: &mut StarJobControls) {
    job.write_profile_when_terminate = false;
    job.save_model_when_terminate = false;
    assert_eq!(
        check_star_job_controls(job).is_ok(),
        get_i64(tab, "star_job_io", "check_ok", "out", "ierr") == 0
    );
    job.write_profile_when_terminate = true;
    job.filename_for_profile_when_terminate.clear();
    assert!(check_star_job_controls(job).is_err());
    job.write_profile_when_terminate = false;
    job.save_model_when_terminate = true;
    job.save_model_filename.clear();
    assert!(check_star_job_controls(job).is_err());
    job.save_model_when_terminate = false;
}

fn check_star_job_io(
    tab: &OracleTable,
    guard: &TempDirGuard,
    mut job: StarJobControls,
) {
    check_star_job_guards(tab, &mut job);

    let mut rsp2 = Rsp2Controls::default();
    let mut sj_unw = StarJobUnwiredState::default();
    let mut sj_nml = StarJobNamelistBuffer::default();
    set_star_job(
        &mut job,
        &mut rsp2,
        &mut sj_unw,
        &mut sj_nml,
        "create_pre_main_sequence_model",
        ".true.",
    )
    .expect("set_pre_ms");
    assert_eq!(
        job.create_pre_ms_model,
        get_bool(tab, "star_job_io", "set_pre_ms", "out", "val")
    );
    assert_eq!(
        get_star_job(
            &job,
            &rsp2,
            &sj_unw,
            &mut sj_nml,
            "create_pre_main_sequence_model",
        )
        .expect("get_pre_ms"),
        get_row(tab, "star_job_io", "get_pre_ms", "out", "str").val
    );
    set_star_job(
        &mut job,
        &mut rsp2,
        &mut sj_unw,
        &mut sj_nml,
        "new_net_name",
        "'pp_cno_extras.net'",
    )
    .expect("set_new_net_name");
    assert_eq!(
        job.new_net_name.trim(),
        get_row(tab, "star_job_io", "set_new_net_name", "out", "val").val
    );
    assert_eq!(
        get_star_job(&job, &rsp2, &sj_unw, &mut sj_nml, "new_net_name")
            .expect("get_new_net_name")
            .trim(),
        get_row(tab, "star_job_io", "get_new_net_name", "out", "str").val
    );
    set_star_job(
        &mut job,
        &mut rsp2,
        &mut sj_unw,
        &mut sj_nml,
        "special_rate_factor(3)",
        "2.5d0",
    )
    .expect("set_special_rate_3");
    assert_bits_eq(
        "set_special_rate_3",
        job.special_rate_factor[2],
        get_f64(tab, "star_job_io", "set_special_rate_3", "out", "val"),
    );
    set_star_job(
        &mut job,
        &mut rsp2,
        &mut sj_unw,
        &mut sj_nml,
        "change_RSP2_flag",
        ".true.",
    )
    .expect("change_rsp2");
    assert_eq!(
        rsp2.change_rsp2_flag,
        get_bool(tab, "star_job_io", "set_change_rsp2", "out", "val")
    );
    assert!(
        get_star_job(&job, &rsp2, &sj_unw, &mut sj_nml, "initial_age").is_ok()
    );
    assert!(
        get_star_job(&job, &rsp2, &sj_unw, &mut sj_nml, "no_such_key").is_err()
    );
    check_star_job_read_and_write(
        tab,
        guard,
        &job,
        &rsp2,
        &sj_unw,
        &mut sj_nml,
    );
}

#[test]
fn r2_star_io_model_and_controls() {
    let tab = parse_oracle_table();
    for cid in ["ms_16", "rot_v_16_prev"] {
        check_mod_io_case(&tab, cid);
    }
    let guard = TempDirGuard::new("ctrls_nml");
    let job = check_ctrls_io(&tab, &guard);
    check_star_job_io(&tab, &guard, job);
}
