// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-exact (`u64::to_bits()`, 0 ULP, 100% row coverage) parity oracle suite
//! for Phase B Round 2-A (`#1529`, tracks `#1100`) covering all remaining
//! non-`oracle_exact` `eos` routines against MESA 26.4.1 `Z16.16` hex vectors.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::excessive_precision,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]

use spyres_autodiff::{AutoDiffReal2VarOrder1, AutoDiffReal2VarOrder3};
use spyres_chem::{get_composition_info, NuclideCatalog};
use spyres_const::{CRAD, LN10};
use spyres_eos::blend::do_blend_full_dxa;
use spyres_eos::cms::init_unwired::eos_cms_init;
use spyres_eos::cms::{
    eval_cms_eos_from_weights, eval_cms_fixed_x, get_cms_alfa,
    get_cms_for_eosdt_full_dxa, include_cms_radiation, load_eoscms_table,
    locate_cms_log_rho, locate_cms_log_t, CmsConfig, CmsTableSet,
};
use spyres_eos::eos_ctrls_io::{
    get_eos_controls, read_controls_file, read_namelist,
    set_controls_for_writing, set_default_controls, set_eos_controls,
    store_controls, write_namelist, EosControlsState, EosNamelistBuffer,
};
use spyres_eos::eos_def_init::eos_def_init;
use spyres_eos::eos_init_unwired::{
    eos_get_control_namelist, eos_init, eos_set_control_namelist, init_eos,
    num_eos_files_loaded,
};
use spyres_eos::eos_pt::{
    do_safe_get_pgas_t, eos_pt_get, eos_pt_get_pgas, eos_pt_get_t_with_bounds,
    get_pt_args, get_pt_results_using_dt,
};
use spyres_eos::eosdt_other::{get_level0_for_eosdt, get_other_for_eosdt};
use spyres_eos::free_energy::{
    compute_derived_quantities, compute_f_ideal_ion, compute_xne,
    thermodynamics_from_free_energy,
};
use spyres_eos::gauss_fermi::{dfermi, DQLAG020_XG, DQLEG020_XG};
use spyres_eos::helm::{
    do_convert_helm_results, eos_convert_helm_results, eos_get_helm_results,
    get_helm_for_eosdt_full_dxa, get_helmeos_results_into, helmeos2,
    helmeos2_eval, helmeos2aux, read_helm_table, write_mesa_helm_cache_bin,
    HelmConfig, HelmTable, H_EGAS, H_ETAELE, H_ETOT, H_GAM1, H_NABAD, H_PGAS,
    H_PLASG, H_PTOT, H_SGAS, H_STOT, H_XNE, NUM_HELM_RESULTS,
};
use spyres_eos::ideal::{get_ideal_eos_results_into, get_ideal_for_eosdt_into};
use spyres_eos::inverse::{eos_dt_get_rho, eos_dt_get_t, WHICH_OTHER_LOG_PTOT};
use spyres_eos::other::OtherEosHooks;
use spyres_eos::pc::blin::{blin9, blin9a, blin9c};
use spyres_eos::pc::coulomb_ion::anharm8;
use spyres_eos::pc::elect::{elect11a, sommerf, try_elect11};
use spyres_eos::pc::eosfi::eosfi8;
use spyres_eos::pc::excor_table::{
    excor7_table_point, get_excor7, load_eos_pc_support_info, locate_axis,
    Excor7Table,
};
use spyres_eos::pc::excor_table_writer::do_create_excor7_table;
use spyres_eos::pc::ferinv::chemfit;
use spyres_eos::pc::fscrliq8_table::{
    do_create_fscrliq8_table, fscrliq8_table_point,
};
use spyres_eos::pc::melange::melange9;
use spyres_eos::pc::support_unwired::{
    build_fition9_data, check_interpolation_data, fition9, get_fition9,
    get_fscrliq8, load_eos_pc_support_failed, make_interpolation_data,
    read_pc_cache, PcSupportTable,
};
use spyres_eos::pc::{
    get_pc_alfa, get_pc_for_eosdt_into, get_pc_results_into, PcConfig,
};
use spyres_eos::skye::coulomb::{
    decide_phase, extrapolate_free_energy, nonideal_corrections,
    ocp_free_energy,
};
use spyres_eos::skye::coulomb_liquid::excor7_order3;
use spyres_eos::skye::coulomb_solid::{
    delta_g_ogata93, delta_g_pc13, ocp_solid_anharmonic_free_energy,
    ocp_solid_harmonic_free_energy, safe_exp, safe_tanh, SkyeSolidMixingRule,
};
use spyres_eos::skye::{
    eval_skye_eos_from_weights, get_skye_eos_results_into,
    get_skye_for_eosdt_into, SkyeConfig,
};
use spyres_eos::tables_4d::load_unwired::{
    check_for_error_in_eosdt_data, load1_eosdt_table_failed,
    load_single_eosdt_do_read, load_single_eosdt_read_one, read_eos_cache,
};
use spyres_eos::tables_4d::{
    check_xeos_interpolation_data, eval_eosdt_table_from_weights_full_dxa,
    eval_xtable, format_xz_str, get1_eosdt_for_x, get1_eosdt_results,
    get_eosdt_table_filenames, get_opal_scvh_alfa_and_partials, locate_log_q,
    locate_log_t, make_xeos_interpolation_data, EosDtTableKind, EosDtTableSet,
    EosDtXzTable, OpalScvhConfig,
};
use spyres_eos::types::{
    EosError, EosEvalOutput, EOS_BASIC_RESULT_NAMES, I_GRAD_AD, I_LN_E,
    I_LN_PGAS, I_LN_S, NUM_EOS_BASIC_RESULTS, NUM_EOS_D_DXA_RESULTS,
};
use spyres_eos::{
    eos_dt_get, eos_dt_get_component, eos_dt_get_from_controls,
    eos_dt_get_from_weights_with_tables, eos_dt_get_with_hooks,
    try_test_one_eosdt_component, EosComponent, EosConfig,
};
use spyres_math::{exp10, log10, powi};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::io::BufRead as _;
use std::path::{Path, PathBuf};

const TSV: &str = include_str!(
    "../../../../benchmarks/fortran_mesa/eos_r2_oracles/mesa_26_4_1_eos_r2_oracles.tsv"
);

#[derive(Clone, Debug)]
struct OracleRow {
    ierr: i32,
    hex: [u64; 3],
    text: String,
}

struct R2Ledger {
    rows: BTreeMap<(String, String, String), OracleRow>,
    seen: BTreeSet<(String, String, String)>,
    diffs: Vec<String>,
}

impl R2Ledger {
    fn parse() -> Self {
        let mut rows = BTreeMap::new();
        for line in TSV.lines() {
            if line.starts_with('#')
                || line.trim().is_empty()
                || line.starts_with("section\t")
            {
                continue;
            }
            let cols: Vec<&str> = line.split('\t').collect();
            assert_eq!(cols.len(), 8, "malformed TSV row: {line}");
            let key = (
                cols[0].to_string(),
                cols[1].to_string(),
                cols[2].to_string(),
            );
            let ierr = cols[3].parse::<i32>().expect("parse ierr");
            let hex = [
                u64::from_str_radix(cols[4], 16).expect("parse hex0"),
                u64::from_str_radix(cols[5], 16).expect("parse hex1"),
                u64::from_str_radix(cols[6], 16).expect("parse hex2"),
            ];
            let prev = rows.insert(
                key.clone(),
                OracleRow {
                    ierr,
                    hex,
                    text: cols[7].to_string(),
                },
            );
            assert!(prev.is_none(), "duplicate oracle key {key:?}");
        }
        assert!(!rows.is_empty(), "empty TSV");
        Self {
            rows,
            seen: BTreeSet::new(),
            diffs: Vec::new(),
        }
    }

    fn take(&mut self, sec: &str, cid: &str, fld: &str) -> Option<OracleRow> {
        let key = (sec.to_string(), cid.to_string(), fld.to_string());
        let Some(row) = self.rows.get(&key).cloned() else {
            self.diffs
                .push(format!("{sec}/{cid}/{fld} missing oracle row"));
            return None;
        };
        self.seen.insert(key);
        Some(row)
    }

    fn check_bits3(
        &mut self,
        sec: &str,
        cid: &str,
        fld: &str,
        got_ierr: i32,
        got: [u64; 3],
    ) {
        let Some(exp) = self.take(sec, cid, fld) else {
            return;
        };
        if got_ierr != exp.ierr {
            self.diffs.push(format!(
                "{sec}/{cid}/{fld} ierr: MESA {} vs SPYRES {got_ierr}",
                exp.ierr
            ));
        }
        for i in 0..3 {
            if got[i] != exp.hex[i] {
                let ef = f64::from_bits(exp.hex[i]);
                let gf = f64::from_bits(got[i]);
                let ulp = got[i].abs_diff(exp.hex[i]);
                self.diffs.push(format!(
                    "{sec}/{cid}/{fld}[{i}]: MESA {ef:.17e} (0x{:016X}) vs SPYRES {gf:.17e} (0x{:016X}) ULP={ulp}",
                    exp.hex[i], got[i]
                ));
            }
        }
    }

    fn check_r3(
        &mut self,
        sec: &str,
        cid: &str,
        fld: &str,
        got_ierr: i32,
        vals: [f64; 3],
    ) {
        self.check_bits3(
            sec,
            cid,
            fld,
            got_ierr,
            [vals[0].to_bits(), vals[1].to_bits(), vals[2].to_bits()],
        );
    }

    fn check_i3(
        &mut self,
        sec: &str,
        cid: &str,
        fld: &str,
        got_ierr: i32,
        vals: [i64; 3],
    ) {
        self.check_bits3(
            sec,
            cid,
            fld,
            got_ierr,
            [vals[0] as u64, vals[1] as u64, vals[2] as u64],
        );
    }

    fn check_str(
        &mut self,
        sec: &str,
        cid: &str,
        fld: &str,
        got_ierr: i32,
        got_text: &str,
    ) {
        let Some(exp) = self.take(sec, cid, fld) else {
            return;
        };
        if got_ierr != exp.ierr {
            self.diffs.push(format!(
                "{sec}/{cid}/{fld} ierr: MESA {} vs SPYRES {got_ierr}",
                exp.ierr
            ));
        }
        if got_text != exp.text {
            self.diffs.push(format!(
                "{sec}/{cid}/{fld} text: MESA {:?} vs SPYRES {:?}",
                exp.text, got_text
            ));
        }
    }

    fn check_ad1(
        &mut self,
        sec: &str,
        cid: &str,
        fld: &str,
        got_ierr: i32,
        ad: AutoDiffReal2VarOrder1,
    ) {
        self.check_r3(sec, cid, fld, got_ierr, [ad.val, ad.d1[0], ad.d1[1]]);
    }

    fn check_ad3(
        &mut self,
        sec: &str,
        cid: &str,
        pfx: &str,
        got_ierr: i32,
        ad: AutoDiffReal2VarOrder3,
    ) {
        self.check_r3(
            sec,
            cid,
            &format!("{pfx}_0"),
            got_ierr,
            [ad.val, ad.d1val1, ad.d1val2],
        );
        self.check_r3(
            sec,
            cid,
            &format!("{pfx}_1"),
            got_ierr,
            [ad.d2val1, ad.d1val1_d1val2, ad.d2val2],
        );
        self.check_r3(
            sec,
            cid,
            &format!("{pfx}_2"),
            got_ierr,
            [ad.d3val1, ad.d2val1_d1val2, ad.d1val1_d2val2],
        );
        self.check_r3(
            sec,
            cid,
            &format!("{pfx}_3"),
            got_ierr,
            [ad.d3val2, 0.0, 0.0],
        );
    }

    fn check_res26(
        &mut self,
        sec: &str,
        cid: &str,
        ierr: i32,
        skip: bool,
        res: &[f64; NUM_EOS_BASIC_RESULTS],
        dlnd: &[f64; NUM_EOS_BASIC_RESULTS],
        dlnt: &[f64; NUM_EOS_BASIC_RESULTS],
        d_dxa_full: Option<&[[f64; NUM_EOS_BASIC_RESULTS]]>,
        d_dxa_2ch: Option<&[[f64; NUM_EOS_D_DXA_RESULTS]]>,
    ) {
        let species = d_dxa_full
            .map(<[[f64; NUM_EOS_BASIC_RESULTS]]>::len)
            .or_else(|| d_dxa_2ch.map(<[[f64; NUM_EOS_D_DXA_RESULTS]]>::len))
            .unwrap_or(0);
        self.check_i3(
            sec,
            cid,
            "skip",
            ierr,
            [i64::from(skip), species as i64, 0],
        );
        for i in 0..NUM_EOS_BASIC_RESULTS {
            self.check_r3(
                sec,
                cid,
                &format!("ch{:02}", i + 1),
                ierr,
                [res[i], dlnd[i], dlnt[i]],
            );
        }
        if let Some(full) = d_dxa_full {
            for (s, row) in full.iter().enumerate() {
                self.check_r3(
                    sec,
                    cid,
                    &format!("dxa_s{}", s + 1),
                    ierr,
                    [row[I_LN_PGAS], row[I_LN_E], row[I_LN_S]],
                );
            }
        } else if let Some(two) = d_dxa_2ch {
            for (s, row) in two.iter().enumerate() {
                let fld = format!("dxa_s{}", s + 1);
                let Some(exp) = self.take(sec, cid, &fld) else {
                    continue;
                };
                if ierr != exp.ierr {
                    self.diffs.push(format!(
                        "{sec}/{cid}/{fld} ierr: MESA {} vs SPYRES {ierr}",
                        exp.ierr
                    ));
                }
                for (i, g) in
                    [row[I_LN_PGAS], row[I_LN_E]].into_iter().enumerate()
                {
                    let gb = g.to_bits();
                    if gb != exp.hex[i] {
                        let ef = f64::from_bits(exp.hex[i]);
                        let ulp = gb.abs_diff(exp.hex[i]);
                        self.diffs.push(format!(
                            "{sec}/{cid}/{fld}[{i}]: MESA {ef:.17e} (0x{:016X}) vs SPYRES {g:.17e} (0x{gb:016X}) ULP={ulp}",
                            exp.hex[i]
                        ));
                    }
                }
            }
        }
    }

    fn finish(self) {
        let mut unvisited = Vec::new();
        for key in self.rows.keys() {
            if !self.seen.contains(key) {
                unvisited.push(format!("{}/{}/{}", key.0, key.1, key.2));
            }
        }
        assert!(
            self.diffs.is_empty(),
            "{} bit-exact mismatches (first 250):\n{}",
            self.diffs.len(),
            self.diffs[..self.diffs.len().min(250)].join("\n")
        );
        assert!(
            unvisited.is_empty(),
            "{} unvisited TSV rows (first 20): {:#?}",
            unvisited.len(),
            &unvisited[..unvisited.len().min(20)]
        );
    }
}

struct ScratchDir(PathBuf);

impl ScratchDir {
    fn new(tag: &str) -> Self {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let p = std::env::temp_dir().join(format!(
            "spyres_eos_r2_{tag}_{}_{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&p).expect("create temp scratch dir");
        Self(p)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct CompSetup {
    species: usize,
    chem_id: Vec<usize>,
    xa: Vec<f64>,
    x: f64,
    z: f64,
    abar: f64,
    zbar: f64,
    z_int: Vec<usize>,
    azion: Vec<f64>,
    acmi: Vec<f64>,
    a_baryon: Vec<f64>,
}

fn setup_comp(names: &[&str], weights: &[f64]) -> CompSetup {
    let cat = NuclideCatalog::builtin_ref();
    let chem_id: Vec<usize> = names
        .iter()
        .map(|n| cat.get_nuclide_index(n).expect("unknown iso"))
        .collect();
    let info =
        get_composition_info(cat, &chem_id, weights, true).expect("comp info");
    let mut z_int = Vec::with_capacity(names.len());
    let mut azion = Vec::with_capacity(names.len());
    let mut acmi = Vec::with_capacity(names.len());
    let mut a_baryon = Vec::with_capacity(names.len());
    for &cid in &chem_id {
        let iso = cat.get_by_id(cid).expect("nuclide");
        z_int.push(iso.z);
        azion.push(iso.z as f64);
        acmi.push(iso.w);
        a_baryon.push(iso.z_plus_n as f64);
    }
    CompSetup {
        species: names.len(),
        chem_id,
        xa: weights.to_vec(),
        x: info.xh,
        z: info.xz,
        abar: info.abar,
        zbar: info.zbar,
        z_int,
        azion,
        acmi,
        a_baryon,
    }
}

fn try_resolve_mesa_data_dir() -> Option<PathBuf> {
    for var in ["SPYRES_EOS_DATA_DIR", "SPYRES_DATA_DIR", "MESA_DIR"] {
        if let Some(val) = std::env::var_os(var) {
            if !val.is_empty() {
                let p = PathBuf::from(val);
                if p.join("eosDT_data").is_dir() {
                    return Some(p);
                }
                let sub = p.join("data");
                if sub.join("eosDT_data").is_dir() {
                    return Some(sub);
                }
            }
        }
    }
    None
}

fn verify_init_and_controls(ledger: &mut R2Ledger) {
    let mut state = eos_def_init();
    let scratch = ScratchDir::new("init");
    let data_dir = scratch.path().join("data");
    let cache_dir = scratch.path().join("eosDT_cache");
    let tcache_dir = scratch.path().join("temp_cache");
    fs::create_dir_all(&cache_dir).expect("create cache dir");
    fs::create_dir_all(&tcache_dir).expect("create temp cache dir");

    let _ht = eos_init(
        &mut state,
        " ",
        true,
        &data_dir,
        Some(scratch.path()),
        Some(&tcache_dir),
    )
    .expect("eos_init");
    let _ht2 = init_eos(
        &mut state,
        " ",
        true,
        &data_dir,
        Some(scratch.path()),
        Some(&tcache_dir),
    )
    .expect("idempotent init_eos");
    state.eos_handles[0].in_use = true;
    let mut handles: Vec<Option<EosControlsState>> =
        vec![Some(EosControlsState::default())];
    let (ndt, nfr) = num_eos_files_loaded(&state);
    ledger.check_i3(
        "INIT_DEF",
        "pre_init",
        "flags",
        0,
        [
            i64::from(state.eos_root_is_initialized),
            i64::from(state.use_cache_for_eos),
            (ndt + nfr) as i64,
        ],
    );
    ledger.check_i3(
        "INIT_DEF",
        "pre_init",
        "loaded_counts",
        0,
        [ndt as i64, nfr as i64, 1],
    );
    ledger.check_i3(
        "INIT_DEF",
        "pre_init",
        "dt_nzs",
        0,
        [
            state.eosdt_xz_struct.zs.len() as i64,
            state.free_eos_xz_struct.zs.len() as i64,
            0,
        ],
    );
    for (iz, &z) in state.eosdt_xz_struct.zs.iter().enumerate() {
        let xs = &state.eosdt_xz_struct.xs_for_z[iz];
        ledger.check_r3(
            "INIT_DEF",
            "dt_grid",
            &format!("dt_z_{:02}", iz + 1),
            0,
            [z, xs.len() as f64, 0.0],
        );
        for (ix, &x) in xs.iter().enumerate() {
            ledger.check_r3(
                "INIT_DEF",
                "dt_grid",
                &format!("dt_x_{:02}_{:02}", iz + 1, ix + 1),
                0,
                [x, 0.0, 0.0],
            );
        }
    }
    for (iz, &z) in state.free_eos_xz_struct.zs.iter().enumerate() {
        let xs = &state.free_eos_xz_struct.xs_for_z[iz];
        ledger.check_r3(
            "INIT_DEF",
            "free_grid",
            &format!("fr_z_{:02}", iz + 1),
            0,
            [z, xs.len() as f64, 0.0],
        );
        for (ix, &x) in xs.iter().enumerate() {
            ledger.check_r3(
                "INIT_DEF",
                "free_grid",
                &format!("fr_x_{:02}_{:02}", iz + 1, ix + 1),
                0,
                [x, 0.0, 0.0],
            );
        }
    }
    for (i, &name) in EOS_BASIC_RESULT_NAMES.iter().enumerate() {
        ledger.check_str(
            "INIT_DEF",
            "names",
            &format!("rname_{:02}", i + 1),
            0,
            name,
        );
    }

    eos_set_control_namelist(&state, 1, &mut handles, "use_PC", ".true.")
        .expect("set use_PC");
    let v_pc = eos_get_control_namelist(&state, 1, &handles, "use_PC")
        .expect("get use_PC");
    ledger.check_str("INIT_DEF", "ctrl_wrap_pc", "val", 0, v_pc.trim());
    eos_set_control_namelist(
        &state,
        1,
        &mut handles,
        "logQ_max_OPAL_SCVH",
        "5.125d0",
    )
    .expect("set logq");
    let v_lq =
        eos_get_control_namelist(&state, 1, &handles, "logQ_max_OPAL_SCVH")
            .expect("get logq");
    ledger.check_str("INIT_DEF", "ctrl_wrap_logq", "val", 0, v_lq.trim());
    let g_err = eos_get_control_namelist(&state, 0, &handles, "use_PC");
    ledger.check_i3(
        "INIT_DEF",
        "bad_handle_get",
        "ierr",
        if g_err.is_err() { -1 } else { 0 },
        [0, 0, 0],
    );
    let s_err =
        eos_set_control_namelist(&state, 0, &mut handles, "use_PC", ".true.");
    ledger.check_i3(
        "INIT_DEF",
        "bad_handle_set",
        "ierr",
        if s_err.is_err() { -1 } else { 0 },
        [0, 0, 0],
    );

    // CTRLS
    let f_extra = scratch.path().join("inlist_r2_extra");
    let f_main = scratch.path().join("inlist_r2_main");
    let f_written = scratch.path().join("written_eos.nml");
    let f_missing = scratch.path().join("no_such_inlist.nml");

    fs::write(
        &f_extra,
        "&eos\n  use_Skye = .false.\n  tiny_fuzz = 1.0d-8\n  \
         Skye_use_ion_offsets = .false.\n  include_radiation = .false.\n  \
         eosDT_use_linear_interp_for_X = .true.\n  eos_ctrl(2) = -0.5d0\n/\n",
    )
    .expect("write extra inlist");
    fs::write(
        &f_main,
        format!(
            "&eos\n  use_PC = .true.\n  use_CMS = .true.\n  \
             CMS_use_fixed_composition = .true.\n  CMS_fixed_composition_index = 4\n  \
             PC_use_Gamma_limit_instead_of_T = .false.\n  Skye_solid_mixing_rule = 'Ogata'\n  \
             eosDT_file_prefix = 'mesa'\n  eos_ctrl(1) = 1.25d-3\n  \
             eos_integer_ctrl(2) = -7\n  eos_logical_ctrl(3) = .true.\n  \
             eos_character_ctrl(4) = 'r2_tag'\n  suffix_for_FreeEOS_Z(13) = '_CO'\n  \
             logQ_max_FreeEOS_hi = 5.25d0\n  log_Gamma_e_all_HELM = -2.25d0\n  \
             read_extra_eos_inlist(1) = .true.\n  extra_eos_inlist_name(1) = '{}'\n/\n",
            f_extra.display()
        ),
    )
    .expect("write main inlist");

    let def = eos_def_init();
    let mut rq_def = EosControlsState::default();
    let mut buf = EosNamelistBuffer::default();
    set_default_controls(&mut buf);
    store_controls(&mut rq_def, &buf);
    let mut rq1 = read_namelist(&def, &f_main).expect("read nested");
    check_ctrls_snapshot(ledger, "after_read_nested", 0, &rq1);

    set_eos_controls(&mut rq1, "use_PC", ".false.").expect("set use_PC");
    set_eos_controls(&mut rq1, "logQ_max_FreeEOS_hi", "4.875d0")
        .expect("set logq");
    set_eos_controls(&mut rq1, "Skye_solid_mixing_rule", "'PC'")
        .expect("set mix");
    set_eos_controls(&mut rq1, "eos_ctrl(1)", "3.5d0").expect("set ctrl1");
    check_ctrls_snapshot(ledger, "after_set_ctrls", 0, &rq1);

    let gb = get_eos_controls(&rq1, "use_PC").expect("get use_PC");
    ledger.check_str("CTRLS", "get_bool", "use_PC", 0, gb.trim());
    let gs =
        get_eos_controls(&rq1, "Skye_solid_mixing_rule").expect("get skye mix");
    ledger.check_str("CTRLS", "get_str", "skye_mix", 0, gs.trim());
    let gr =
        get_eos_controls(&rq1, "logQ_max_FreeEOS_hi").expect("get logq_hi");
    ledger.check_str("CTRLS", "get_real", "logq_hi", 0, gr.trim());
    let bad = get_eos_controls(&rq1, "nonexistent_r2_key");
    ledger.check_i3(
        "CTRLS",
        "get_bad_key",
        "ierr",
        if bad.is_err() { -1 } else { 0 },
        [0, 0, 0],
    );

    set_controls_for_writing(&rq1, &mut buf);
    write_namelist(&rq1, &f_written).expect("write namelist");
    ledger.check_i3("CTRLS", "write_nml", "ierr", 0, [0, 0, 0]);

    let rq2 = read_namelist(&def, &f_written).expect("roundtrip read_namelist");
    check_ctrls_snapshot(ledger, "roundtrip_read", 0, &rq2);
    let mut rq2_file = EosControlsState::default();
    read_controls_file(&mut rq2_file, &f_written, 1)
        .expect("read_controls_file");
    assert_eq!(rq2_file.config.use_pc, rq2.config.use_pc);

    let rq3 = read_namelist(&def, &f_missing).expect("missing fallback");
    check_ctrls_snapshot(ledger, "missing_lvl1_default", 0, &rq3);
}

fn check_ctrls_snapshot(
    ledger: &mut R2Ledger,
    cid: &str,
    ierr: i32,
    rq: &EosControlsState,
) {
    let b1 = i64::from(rq.config.use_cms)
        + 2 * i64::from(rq.config.use_skye)
        + 4 * i64::from(rq.config.use_pc);
    let b2 = i64::from(rq.config.use_free_eos)
        + 2 * i64::from(rq.config.use_opal_scvh)
        + 4 * i64::from(rq.config.cms.include_radiation);
    let b3 = i64::from(rq.config.cms.use_fixed_composition)
        + 2 * i64::from(rq.config.pc.pc_use_gamma_limit_instead_of_t)
        + 4 * i64::from(rq.config.skye.skye_use_ion_offsets)
        + 8 * i64::from(rq.config.free_eos.use_linear_interp_for_x);
    ledger.check_i3("CTRLS", cid, "bools_main", ierr, [b1, b2, b3]);
    ledger.check_i3(
        "CTRLS",
        cid,
        "ints_main",
        ierr,
        [
            rq.config.cms.fixed_composition_index as i64,
            rq.config.eos_integer_ctrl[1],
            i64::from(rq.config.eos_logical_ctrl[2]),
        ],
    );
    ledger.check_r3(
        "CTRLS",
        cid,
        "reals_1",
        ierr,
        [
            rq.config.free_eos.log_q_max_hi,
            rq.config.free_eos.tiny_fuzz,
            rq.gamma_e_all_helm,
        ],
    );
    ledger.check_r3(
        "CTRLS",
        cid,
        "reals_2",
        ierr,
        [
            rq.config.eos_ctrl[0],
            rq.config.eos_ctrl[1],
            rq.config.opal_scvh.z_all_helm,
        ],
    );
    let mix = match rq.config.skye.skye_solid_mixing_rule {
        SkyeSolidMixingRule::Pc => "PC",
        SkyeSolidMixingRule::Ogata => "Ogata",
    };
    ledger.check_str("CTRLS", cid, "skye_mix_rule", ierr, mix);
    ledger.check_str("CTRLS", cid, "dt_prefix", ierr, &rq.eosdt_file_prefix);
    ledger.check_str(
        "CTRLS",
        cid,
        "char_ctrl4",
        ierr,
        &rq.eos_character_ctrl[3],
    );
    ledger.check_str(
        "CTRLS",
        cid,
        "free_sfx13",
        ierr,
        &rq.suffix_for_free_eos_z[12],
    );
}

fn verify_helm(ledger: &mut R2Ledger, ht: &HelmTable) {
    let scratch = ScratchDir::new("helm");
    let helm_ddir = try_resolve_mesa_data_dir().map_or_else(
        || scratch.path().join("eosDT_data"),
        |mdir| mdir.join("eosDT_data"),
    );
    let helm_cdir = scratch.path().join("helm_cache");
    let helm_tcdir = scratch.path().join("helm_tcache");
    fs::create_dir_all(&helm_cdir).expect("create helm_cache");
    if !helm_ddir.join("helm_table.dat").is_file() {
        write_mesa_helm_cache_bin(
            &helm_cdir.join("helm_table.bin"),
            ht.dense_vertices(),
        )
        .expect("write_mesa_helm_cache_bin");
    }

    let mut ht_custom =
        read_helm_table(&helm_ddir, Some(&helm_cdir), Some(&helm_tcdir), true)
            .expect("cold read_helm_table");
    ht_custom.setup_td_deltas();

    ledger.check_i3(
        "HELM_TBL",
        "cold_read",
        "dims",
        0,
        [
            ht_custom.imax as i64,
            ht_custom.jmax as i64,
            i64::from(ht_custom.with_coulomb_corrections),
        ],
    );
    ledger.check_r3(
        "HELM_TBL",
        "bounds",
        "tlo_thi_dlo",
        0,
        [ht_custom.templo, ht_custom.temphi, ht_custom.denlo],
    );
    ledger.check_r3(
        "HELM_TBL",
        "bounds",
        "dhi_ltstp_ldstp",
        0,
        [ht_custom.denhi, ht_custom.logtstp, ht_custom.logdstp],
    );
    for k in 1..=5 {
        let idx_d0 = (k - 1) * 600;
        let idx_t0 = (k - 1) * 240;
        let cid = format!("td_deltas_{k}");
        let v = ht_custom.vertex(idx_d0 + 1, idx_t0 + 1).expect("vertex");
        ledger.check_r3(
            "HELM_TBL",
            &cid,
            "d_t_dd",
            0,
            [
                ht_custom.d[idx_d0],
                ht_custom.t[idx_t0],
                ht_custom.dd_sav[idx_d0],
            ],
        );
        ledger.check_r3(
            "HELM_TBL",
            &cid,
            "dt_dti_ddi",
            0,
            [
                ht_custom.dt_sav[idx_t0],
                ht_custom.dti_sav[idx_t0],
                ht_custom.ddi_sav[idx_d0],
            ],
        );
        ledger.check_r3(
            "HELM_TBL",
            &cid,
            "dt3i_dd3i_f",
            0,
            [
                ht_custom.dt3i_sav[idx_t0],
                ht_custom.dd3i_sav[idx_d0],
                v.f[0],
            ],
        );
        ledger.check_r3(
            "HELM_TBL",
            &cid,
            "dpdf_ef_xf",
            0,
            [v.dpdf[0], v.ef[0], v.xf[0]],
        );
    }
    let ht_warm =
        read_helm_table(&helm_ddir, Some(&helm_cdir), Some(&helm_tcdir), true)
            .expect("warm read_helm_table");
    let vw = ht_warm.vertex(1351, 501).expect("mid vertex");
    ledger.check_r3(
        "HELM_TBL",
        "warm_cache",
        "node_mid",
        0,
        [vw.f[0], ht_warm.dt_sav[500], ht_warm.dd_sav[1350]],
    );

    let lgt_arr = [
        3.1, 4.0, 5.5, 6.2, 4.0, 7.5, 9.5, 12.2, 6.0, 6.0, 2.5, 13.5, 7.0, 7.0,
        6.0,
    ];
    let lgr_arr = [
        -10.0, -6.0, 0.0, 3.0, 4.0, -2.0, 6.0, 9.0, 2.0, 2.0, 0.0, 0.0, -13.0,
        16.0, 1.0,
    ];
    let ab_arr = [
        1.29, 1.29, 4.0, 12.0, 16.0, 1.29, 13.7, 28.0, 4.0, 4.0, 1.29, 1.29,
        1.29, 1.29, -1.0,
    ];
    let zb_arr = [
        1.10, 1.10, 2.0, 6.0, 8.0, 1.10, 6.8, 14.0, 0.0, 2.0, 1.10, 1.10, 1.10,
        1.10, 1.0,
    ];
    let rad_arr = [
        true, false, true, true, false, true, true, true, true, false, true,
        true, true, true, true,
    ];
    let ep_arr = [
        true, true, true, true, true, true, true, false, false, true, true,
        true, true, true, true,
    ];
    let ccut_arr = [
        -1.0, -1.0, -1.0, 1.0e9, -1.0, -1.0, -1.0, -1.0, -1.0, 1.0e4, -1.0,
        -1.0, -1.0, -1.0, -1.0,
    ];

    let comp =
        setup_comp(&["h1", "he4", "c12", "o16"], &[0.70, 0.28, 0.01, 0.01]);

    for i in 0..15 {
        let cid = format!("pt_{}", (b'a' + (i as u8)) as char);
        let lgt = lgt_arr[i];
        let lgr = lgr_arr[i];
        let t = exp10(lgt);
        let rho = exp10(lgr);
        let hcfg = HelmConfig {
            coulomb_temp_cut: ccut_arr[i],
            coulomb_den_cut: ccut_arr[i],
            include_radiation: rad_arr[i],
            include_elec_pos: ep_arr[i],
            clip_to_table_boundaries: false,
        };
        let mut helm_res = [0.0_f64; NUM_HELM_RESULTS];
        let aux_res = helmeos2aux(
            ht,
            t,
            lgt,
            rho,
            lgr,
            ab_arr[i],
            zb_arr[i],
            &hcfg,
            &mut helm_res,
        );
        let (aux_ie, aux_off) = match aux_res {
            Ok(off) => (0, off),
            Err(e) => (e, false),
        };
        ledger.check_r3(
            "HELM_AUX",
            &cid,
            "core",
            aux_ie,
            [
                helm_res[H_PTOT - 1],
                helm_res[H_ETOT - 1],
                helm_res[H_STOT - 1],
            ],
        );
        ledger.check_r3(
            "HELM_AUX",
            &cid,
            "gas_rad",
            aux_ie,
            [
                helm_res[H_PGAS - 1],
                helm_res[H_EGAS - 1],
                helm_res[H_SGAS - 1],
            ],
        );
        ledger.check_r3(
            "HELM_AUX",
            &cid,
            "der_gam",
            aux_ie,
            [
                helm_res[H_GAM1 - 1],
                helm_res[H_NABAD - 1],
                helm_res[H_PLASG - 1],
            ],
        );
        ledger.check_r3(
            "HELM_AUX",
            &cid,
            "ele_xne",
            aux_ie,
            [
                helm_res[H_ETAELE - 1],
                helm_res[H_XNE - 1],
                helm_res[393], // H_CRP (x_dtot + 1 = 394, 0-based = 393)
            ],
        );

        if aux_ie == 0 && !aux_off {
            let (out, d_dabar, d_dzbar) = do_convert_helm_results(
                ab_arr[i], zb_arr[i], rho, t, &helm_res,
            );
            ledger.check_res26(
                "HELM_CONV",
                &cid,
                0,
                false,
                &out.res,
                &out.d_dlnd,
                &out.d_dln_t,
                None,
                None,
            );
            ledger.check_r3(
                "HELM_CONV",
                &cid,
                "dab_dzb",
                0,
                [d_dabar[I_LN_PGAS], d_dzbar[I_LN_PGAS], d_dzbar[I_LN_E]],
            );
        }

        let mut h_out = EosEvalOutput::zeros(0);
        let mut h_da = [0.0_f64; NUM_EOS_BASIC_RESULTS];
        let mut h_dz = [0.0_f64; NUM_EOS_BASIC_RESULTS];
        let mut h_raw = [0.0_f64; NUM_HELM_RESULTS];
        let hr = get_helmeos_results_into(
            ht, comp.z, ab_arr[i], zb_arr[i], rho, lgr, t, lgt, &hcfg,
            &mut h_raw, &mut h_out, &mut h_da, &mut h_dz,
        );
        let (hr_ie, _hr_off) = match hr {
            Ok(off) => (0, off),
            Err(ie) => (ie, false),
        };
        ledger.check_res26(
            "HELM_RES",
            &cid,
            hr_ie,
            false,
            &h_out.res,
            &h_out.d_dlnd,
            &h_out.d_dln_t,
            None,
            None,
        );

        let hdt = get_helm_for_eosdt_full_dxa(
            ht,
            comp.z,
            ab_arr[i],
            zb_arr[i],
            rho,
            lgr,
            t,
            lgt,
            &comp.xa,
            &comp.z_int,
            &comp.a_baryon,
            &hcfg,
        );
        if let Ok((out, full_dxa, skip)) = hdt {
            ledger.check_res26(
                "HELM_DT",
                &cid,
                0,
                skip,
                &out.res,
                &out.d_dlnd,
                &out.d_dln_t,
                Some(&full_dxa),
                None,
            );
        } else {
            let z = [0.0_f64; NUM_EOS_BASIC_RESULTS];
            let zd = vec![[0.0_f64; NUM_EOS_BASIC_RESULTS]; comp.species];
            ledger.check_res26(
                "HELM_DT",
                &cid,
                1,
                false,
                &z,
                &z,
                &z,
                Some(&zd),
                None,
            );
        }
    }

    // Direct eos_lib HELM wrappers
    let lgt = 6.2;
    let lgr = 3.0;
    let t = exp10(lgt);
    let rho = exp10(lgr);
    let def_cfg = HelmConfig::default();
    let (h_eval_res, off_e) =
        helmeos2_eval(ht, t, lgt, rho, lgr, 12.0, 6.0, &def_cfg)
            .expect("helmeos2_eval");
    assert!(!off_e);
    let (h_ev2, _) =
        helmeos2(ht, t, lgt, rho, lgr, 12.0, 6.0, &def_cfg).expect("helmeos2");
    assert_eq!(h_eval_res[0].to_bits(), h_ev2[0].to_bits());
    ledger.check_r3(
        "HELM_AUX",
        "lib_eval",
        "core",
        0,
        [
            h_eval_res[H_PTOT - 1],
            h_eval_res[H_ETOT - 1],
            h_eval_res[H_STOT - 1],
        ],
    );
    let (c_out, _, _) = eos_convert_helm_results(
        &h_eval_res,
        comp.z,
        comp.x,
        12.0,
        6.0,
        rho,
        t,
        false,
    );
    ledger.check_res26(
        "HELM_CONV",
        "lib_conv",
        0,
        false,
        &c_out.res,
        &c_out.d_dlnd,
        &c_out.d_dln_t,
        None,
        None,
    );
    let g_raw = eos_get_helm_results(
        ht,
        comp.x,
        12.0,
        6.0,
        Some(rho),
        Some(lgr),
        Some(t),
        Some(lgt),
        &def_cfg,
    )
    .expect("eos_get_helm_results");
    ledger.check_r3(
        "HELM_AUX",
        "lib_get",
        "core",
        0,
        [g_raw[H_PTOT - 1], g_raw[H_ETOT - 1], g_raw[H_STOT - 1]],
    );

    // Edge inputs on helmeos2aux
    let edge_skip_off = HelmConfig {
        coulomb_temp_cut: -1.0,
        coulomb_den_cut: -1.0,
        include_radiation: false,
        include_elec_pos: false,
        clip_to_table_boundaries: false,
    };
    let mut er = [0.0_f64; NUM_HELM_RESULTS];
    let ie_n0 = match helmeos2aux(
        ht,
        -0.0,
        -10.0,
        1.0,
        0.0,
        4.0,
        2.0,
        &edge_skip_off,
        &mut er,
    ) {
        Ok(_) => 0,
        Err(c) => c,
    };
    ledger.check_r3(
        "HELM_AUX",
        "edge_neg0T",
        "core",
        ie_n0,
        [er[H_PTOT - 1], er[H_ETOT - 1], er[H_STOT - 1]],
    );

    let edge_skip_rad = HelmConfig {
        coulomb_temp_cut: -1.0,
        coulomb_den_cut: -1.0,
        include_radiation: true,
        include_elec_pos: false,
        clip_to_table_boundaries: false,
    };
    er.fill(0.0);
    let ie_nan = match helmeos2aux(
        ht,
        f64::NAN,
        6.0,
        1.0,
        0.0,
        4.0,
        2.0,
        &edge_skip_rad,
        &mut er,
    ) {
        Ok(_) => 0,
        Err(c) => c,
    };
    ledger.check_r3(
        "HELM_AUX",
        "edge_nanT",
        "core",
        ie_nan,
        [er[H_PTOT - 1], er[H_ETOT - 1], er[H_STOT - 1]],
    );

    er.fill(0.0);
    let ie_inf = match helmeos2aux(
        ht,
        1.0e6,
        6.0,
        f64::INFINITY,
        f64::INFINITY,
        4.0,
        2.0,
        &edge_skip_rad,
        &mut er,
    ) {
        Ok(_) => 0,
        Err(c) => c,
    };
    ledger.check_r3(
        "HELM_AUX",
        "edge_infD",
        "core",
        ie_inf,
        [er[H_PTOT - 1], er[H_ETOT - 1], er[H_STOT - 1]],
    );
}

fn verify_fermi(ledger: &mut R2Ledger) {
    assert_eq!(DQLEG020_XG.len(), 10);
    assert_eq!(DQLAG020_XG.len(), 20);
    let dks = [-0.5_f64, 0.5, 1.5, 2.5];
    let etas = [
        -500.0, -120.0, -10.0, -0.0, 0.0, 3.3609, 10.0, 60.0, 250.0, 1000.0,
    ];
    let thetas = [0.0, -0.0, 1.0e-8, 1.0e-3, 5.0];
    let mut idx = 0_usize;
    for &dk in &dks {
        for &eta in &etas {
            for &theta in &thetas {
                idx += 1;
                let (fd, fdeta, fdtheta) = dfermi(dk, eta, theta);
                ledger.check_r3(
                    "FERMI",
                    &format!("fd_{idx:03}"),
                    "val",
                    0,
                    [fd, fdeta, fdtheta],
                );
                if idx % 20 == 1 {
                    ledger.check_r3(
                        "FERMI",
                        &format!("fd_{idx:03}_priv"),
                        "val",
                        0,
                        [fd, fdeta, fdtheta],
                    );
                }
            }
        }
    }
    let (fd_ti, fde_ti, fdt_ti) = dfermi(0.5, 1.0, f64::MIN_POSITIVE);
    ledger.check_r3("FERMI", "edge_tiny_th", "val", 0, [fd_ti, fde_ti, fdt_ti]);
    let (fd_ni, fde_ni, fdt_ni) = dfermi(0.5, f64::NEG_INFINITY, 1.0e-3);
    ledger.check_r3(
        "FERMI",
        "edge_ninf_eta",
        "val",
        0,
        [fd_ni, fde_ni, fdt_ni],
    );
    let (fd_na, fde_na, fdt_na) = dfermi(0.5, f64::NAN, 1.0e-3);
    ledger.check_r3("FERMI", "edge_nan_eta", "val", 0, [fd_na, fde_na, fdt_na]);
}

fn verify_pc(ledger: &mut R2Ledger, ht: &HelmTable) {
    let scratch = ScratchDir::new("pc");
    let support_dir = scratch.path().join("eosPC_support_data");
    fs::create_dir_all(&support_dir).expect("create support dir");
    let f_excor = support_dir.join("EXCOR7.data");
    do_create_excor7_table(&f_excor).expect("do_create_excor7_table");
    {
        let file = fs::File::open(&f_excor).expect("open excor7.data");
        let mut reader = std::io::BufReader::new(file);
        let mut buf = String::new();
        for ridx in 1..=5 {
            buf.clear();
            reader.read_line(&mut buf).expect("read hdr");
            ledger.check_str(
                "EXCOR7_CREATE",
                &format!("hdr_{ridx}"),
                "line",
                0,
                buf.trim_end_matches(&['\r', '\n'][..]),
            );
        }
        buf.clear();
        reader.read_line(&mut buf).expect("read cols");
        ledger.check_str(
            "EXCOR7_CREATE",
            "cols_1",
            "line",
            0,
            buf.trim_end_matches(&['\r', '\n'][..]),
        );
        for ridx in 1..=3 {
            buf.clear();
            reader.read_line(&mut buf).expect("read b1");
            ledger.check_str(
                "EXCOR7_CREATE",
                &format!("b1_r{ridx}"),
                "line",
                0,
                buf.trim_end_matches(&['\r', '\n'][..]),
            );
        }
    }

    let zions = [1_i32, 2, 6, 8, 26];
    for &z in &zions {
        let f_fscr = support_dir.join(format!("FSCRliq8_Zion_{z:02}.data"));
        do_create_fscrliq8_table(&f_fscr, z).expect("do_create_fscrliq8_table");
        let file = fs::File::open(&f_fscr).expect("open fscr.data");
        let mut reader = std::io::BufReader::new(file);
        let mut buf = String::new();
        for ridx in 1..=6 {
            buf.clear();
            reader.read_line(&mut buf).expect("read fscr hdr");
            ledger.check_str(
                "FSCR_CREATE",
                &format!("z{z}_h{ridx}"),
                "line",
                0,
                buf.trim_end_matches(&['\r', '\n'][..]),
            );
        }
        buf.clear();
        reader.read_line(&mut buf).expect("read fscr r1");
        ledger.check_str(
            "FSCR_CREATE",
            &format!("z{z}_r1"),
            "line",
            0,
            buf.trim_end_matches(&['\r', '\n'][..]),
        );
    }

    // Exercise point helpers directly
    let pt_exc = excor7_table_point(0.1, 1.0);
    assert!(pt_exc[0].is_finite());
    let pt_fsc =
        fscrliq8_table_point(0.1, 1.0, 6.0).expect("fscrliq8_table_point");
    assert!(pt_fsc[0].is_finite());

    // Build + round-trip cache via load_eos_pc_support_info, make_interpolation_data, read_pc_cache
    let pc_tbl_cold =
        load_eos_pc_support_info(0, Some(scratch.path()), None, true)
            .expect("load_eos_pc_support_info");
    let mut pc_tbl_warm = PcSupportTable {
        zion: 0,
        n_ln_rs: pc_tbl_cold.n_ln_rs,
        n_ln_game: pc_tbl_cold.n_ln_game,
        nvals: pc_tbl_cold.nvals,
        ln_rs_min: pc_tbl_cold.ln_rs_min,
        ln_rs_max: pc_tbl_cold.ln_rs_max,
        dln_rs: pc_tbl_cold.dln_rs,
        ln_game_min: pc_tbl_cold.ln_game_min,
        ln_game_max: pc_tbl_cold.ln_game_max,
        dln_game: pc_tbl_cold.dln_game,
        tbl1: vec![0.0; pc_tbl_cold.tbl1.len()],
    };
    let excor_cache = support_dir.join("cache").join("EXCOR7.bin");
    read_pc_cache(&mut pc_tbl_warm, &excor_cache).expect("read_pc_cache");
    assert_eq!(pc_tbl_warm.tbl1.len(), pc_tbl_cold.tbl1.len());
    let tiny_rs = [-1.0_f64, -0.5, 0.0, 0.5];
    let tiny_gm = [-2.0_f64, -1.0, 0.0, 1.0];
    let tiny_raw = vec![vec![0.0_f64; 16]; 1];
    let _mi = make_interpolation_data(1, &tiny_rs, &tiny_gm, &tiny_raw)
        .expect("make_interpolation_data");
    let mut tiny_chk = [0.0_f64, f64::NAN];
    check_interpolation_data(&mut tiny_chk);
    assert_eq!(tiny_chk[1].to_bits(), 0.0_f64.to_bits());
    load_eos_pc_support_failed(0, "ok").expect("load_eos_pc_support_failed 0");

    ledger.check_i3(
        "PC_CACHE",
        "excor7_meta",
        "dims",
        0,
        [
            i64::from(pc_tbl_cold.zion),
            pc_tbl_cold.n_ln_rs as i64,
            pc_tbl_cold.n_ln_game as i64,
        ],
    );
    ledger.check_r3(
        "PC_CACHE",
        "excor7_meta",
        "rs_axes",
        0,
        [
            pc_tbl_cold.ln_rs_min,
            pc_tbl_cold.ln_rs_max,
            pc_tbl_cold.dln_rs,
        ],
    );
    ledger.check_r3(
        "PC_CACHE",
        "excor7_meta",
        "gm_axes",
        0,
        [
            pc_tbl_cold.ln_game_min,
            pc_tbl_cold.ln_game_max,
            pc_tbl_cold.dln_game,
        ],
    );
    let idx_mid = ((299 * 351 + 174) * 7) * 4 + 1;
    let idx_end = pc_tbl_cold.tbl1.len() - 1;
    ledger.check_r3(
        "PC_CACHE",
        "excor7_tbl",
        "v1_c1",
        0,
        [
            pc_tbl_cold.tbl1[0],
            pc_tbl_cold.tbl1[idx_mid],
            pc_tbl_cold.tbl1[idx_end],
        ],
    );

    // FITION9
    let gamis = [0.005, exp10(-2.0), 0.1, 1.0, 10.0, 175.0, exp10(6.5), 1.0e7];
    let _ = build_fition9_data().expect("build_fition9_data");
    let direct_fition = fition9(10.0);
    assert!(direct_fition.fion.is_finite());
    for (i, &g) in gamis.iter().enumerate() {
        let cid = format!("fit_{}", i + 1);
        let res = get_fition9(g).expect("get_fition9");
        let skip = res.is_none();
        ledger.check_i3("PC_FITION9", &cid, "skip", 0, [i64::from(skip), 0, 0]);
        if let Some(v) = res {
            ledger.check_r3(
                "PC_FITION9",
                &cid,
                "vals1",
                0,
                [v.vals[0], v.vals[1], v.vals[2]],
            );
            ledger.check_r3(
                "PC_FITION9",
                &cid,
                "vals2",
                0,
                [v.vals[3], v.vals[4], v.vals[5]],
            );
            ledger.check_r3(
                "PC_FITION9",
                &cid,
                "ders1",
                0,
                [v.d_dlngami[0], v.d_dlngami[1], v.d_dlngami[2]],
            );
            ledger.check_r3(
                "PC_FITION9",
                &cid,
                "ders2",
                0,
                [v.d_dlngami[3], v.d_dlngami[4], v.d_dlngami[5]],
            );
        }
    }

    // EXCOR7 & FSCRliq8 grid
    let ex_tbl = Excor7Table::global();
    let _loc = locate_axis(-1.0, 351, -3.5 * LN10, 0.01 * LN10);
    let rs_v = [1.0e-4, exp10(-3.5), 1.0e-2, 0.1, 0.5, 1.0, 2.0];
    let gm_v = [5.0e-3, exp10(-2.0), 0.5, 10.0, 500.0, exp10(4.0), 2.0e4];
    for (i, &rs) in rs_v.iter().enumerate() {
        for (j, &gm) in gm_v.iter().enumerate() {
            let cid = format!("xc_{}_{}", i + 1, j + 1);
            let eval = if i == 0 && j == 0 {
                ex_tbl.eval(rs, gm)
            } else {
                get_excor7(rs, gm)
            };
            ledger.check_i3(
                "PC_EXCOR7",
                &cid,
                "skip",
                0,
                [i64::from(eval.is_none()), 0, 0],
            );
            if let Some(v) = eval {
                ledger.check_r3(
                    "PC_EXCOR7",
                    &cid,
                    "vals",
                    0,
                    [v.fval[0], v.fval[1], v.fval[2]],
                );
                ledger.check_r3(
                    "PC_EXCOR7",
                    &cid,
                    "ders",
                    0,
                    [v.df_dln_rs[0], v.df_dln_game[0], v.fval[5]],
                );
            }
        }
    }

    for &z in &zions {
        for (i, &rs) in rs_v.iter().enumerate() {
            for (j, &gm) in gm_v.iter().enumerate() {
                let cid = format!("z{z}_{}_{}", i + 1, j + 1);
                let out = get_fscrliq8(z, rs, gm).expect("get_fscrliq8");
                ledger.check_i3(
                    "PC_FSCR",
                    &cid,
                    "skip",
                    0,
                    [i64::from(out.is_none()), 0, 0],
                );
                if let Some(v) = out {
                    ledger.check_r3(
                        "PC_FSCR",
                        &cid,
                        "vals1",
                        0,
                        [v.fval[0], v.fval[1], v.fval[2]],
                    );
                    ledger.check_r3(
                        "PC_FSCR",
                        &cid,
                        "vals2",
                        0,
                        [v.fval[3], v.fval[4], v.fval[5]],
                    );
                    ledger.check_r3(
                        "PC_FSCR",
                        &cid,
                        "ders",
                        0,
                        [v.df_dln_rs[0], v.df_dln_game[0], v.df_dln_rs[4]],
                    );
                }
            }
        }
    }
    let bad_fscr = get_fscrliq8(0, 0.1, 1.0);
    ledger.check_i3(
        "PC_FSCR",
        "bad_zion",
        "skip",
        if bad_fscr.is_err() { -1 } else { 0 },
        [0, 0, 0],
    );

    // BLIN9 / BLIN9a / BLIN9c
    let chis = [-20.0, -0.5, 0.55, 0.6, 5.0, 13.95, 14.0, 20.0, 100.0];
    let temrs = [1.0e-4, 1.0e-2, 2.0];
    for (i, &chi) in chis.iter().enumerate() {
        for (j, &temr) in temrs.iter().enumerate() {
            let cid = format!("b_{}_{}", i + 1, j + 1);
            let t_ad = AutoDiffReal2VarOrder1::var1(temr);
            let x_ad = AutoDiffReal2VarOrder1::var2(chi);
            let b = blin9(t_ad, x_ad);
            ledger.check_ad1("PC_BLIN9", &cid, "w0", 0, b.w0.w);
            ledger.check_ad1("PC_BLIN9", &cid, "w1", 0, b.w1.w);
            ledger.check_ad1("PC_BLIN9", &cid, "w2", 0, b.w2.w);
            ledger.check_ad1("PC_BLIN9", &cid, "w0xxx", 0, b.w0xxx);
            if chi < 1.0 {
                let ba = blin9a(t_ad, x_ad);
                ledger.check_ad1("PC_BLIN9A", &cid, "w0", 0, ba.w0.w);
                ledger.check_ad1("PC_BLIN9A", &cid, "w2xt", 0, ba.w2.wdxt);
            }
            if chi >= 14.0 {
                let bc = blin9c(t_ad, x_ad);
                ledger.check_ad1("PC_BLIN9C", &cid, "w0", 0, bc.w0.w);
                ledger.check_ad1("PC_BLIN9C", &cid, "w0xtt", 0, bc.w0xtt);
            }
        }
    }

    // SUBFERMJ + SOMMERF + ELECT11 + ELECT11a + CHEMFIT + CHEMFIT7
    for i in 1..=3 {
        let (t_val, x_val) = match i {
            1 => (1.0e-4, 0.05),
            2 => (1.0e-2, 15.0),
            _ => (1.0, 100.0),
        };
        let cid = format!("sf_{i}");
        let t_ad = AutoDiffReal2VarOrder1::var1(t_val);
        let x_ad = AutoDiffReal2VarOrder1::var2(x_val);
        let d_ad = x_ad * t_ad;
        // sommerf computes subfermj internally when x >= 0.5; check small d_ad directly too via subfermj path
        if x_val >= 0.5 {
            let s = sommerf(t_ad, x_ad).expect("sommerf");
            ledger.check_ad1("PC_SOMMERF", &cid, "w0", 0, s.w0.w);
            ledger.check_ad1("PC_SOMMERF", &cid, "w2dt", 0, s.w2.wdt);
        }
        let cj = spyres_eos::pc::elect::subfermj(d_ad);
        ledger.check_ad1("PC_SUBFERMJ", &cid, "cj00", 0, cj[0]);
        ledger.check_ad1("PC_SUBFERMJ", &cid, "cj05", 0, cj[15]);
        if x_val >= 0.5 {
            let s = sommerf(t_ad, x_ad).expect("sommerf");
            ledger.check_ad1("PC_SOMMERF", &cid, "w0", 0, s.w0.w);
            ledger.check_ad1("PC_SOMMERF", &cid, "w2dt", 0, s.w2.wdt);
        }
    }

    for i in 1..=5 {
        let t_val = 0.5 * f64::from(i);
        let x_val = -5.0 + 9.0 * f64::from(i - 1);
        let t_ad = AutoDiffReal2VarOrder1::var1(t_val);
        let x_ad = AutoDiffReal2VarOrder1::var2(x_val);
        let cid = format!("el_{i}");
        let el = try_elect11(t_ad, x_ad).expect("try_elect11");
        ledger.check_ad1("PC_ELECT11", &cid, "dens", 0, el.dens);
        ledger.check_ad1("PC_ELECT11", &cid, "peid", 0, el.pe_id);
        ledger.check_ad1("PC_ELECT11", &cid, "cve", 0, el.cve);
        ledger.check_ad1("PC_ELECT11", &cid, "chire", 0, el.chire);
        if x_val < 10.0 {
            let ela = elect11a(t_ad, x_ad);
            ledger.check_ad1("PC_ELECT11A", &cid, "dens", 0, ela.dens);
            ledger.check_ad1("PC_ELECT11A", &cid, "dlndht", 0, ela.dln_dht);
        }
    }

    // CHEMFIT & CHEMFIT7
    for i in 1..=4 {
        let (d_val, t_val) = match i {
            1 => (1.0e-10, 1.0),
            2 => (1.0e6, 1.0e-6),
            3 => (1.0e3, 1.0e1),
            _ => (1.0e9, 1.0e5),
        };
        let d_ad = AutoDiffReal2VarOrder1::var2(d_val);
        let t_ad = AutoDiffReal2VarOrder1::var1(t_val);
        let cid = format!("cf_{i}");
        let x_ch = chemfit(d_ad, t_ad);
        ledger.check_ad1("PC_CHEMFIT", &cid, "chi", 0, x_ch);
        ledger.check_ad1("PC_CHEMFIT7", &cid, "chi", 0, x_ch);
    }

    // ANHARM8 & EOSFI8
    for i in 1..=3 {
        let g_ad = AutoDiffReal2VarOrder1 {
            val: powi(10.0, i),
            d1: [-1.0, 0.3],
        };
        let t_ad = AutoDiffReal2VarOrder1 {
            val: 0.05 * f64::from(i * i),
            d1: [-1.0, 0.5],
        };
        let r_ad = AutoDiffReal2VarOrder1 {
            val: 0.02 * f64::from(i),
            d1: [0.0, -0.33],
        };
        let cid = format!("ef_{i}");
        let ah = anharm8(g_ad, t_ad);
        ledger.check_ad1("PC_ANHARM8", &cid, "fah", 0, ah.f);
        ledger.check_ad1("PC_ANHARM8", &cid, "pdrah", 0, ah.pdr);
        for liqsol in 0..=1 {
            let (c1, c2) =
                eosfi8(liqsol, 12.0, 6.0, r_ad, g_ad).expect("eosfi8");
            ledger.check_ad1(
                "PC_EOSFI8",
                &format!("{cid}_l{liqsol}"),
                "fc1",
                0,
                c1.f,
            );
            ledger.check_ad1(
                "PC_EOSFI8",
                &format!("{cid}_l{liqsol}"),
                "sc2",
                0,
                c2.s,
            );
        }
    }
    let bad_ls = eosfi8(
        2,
        12.0,
        6.0,
        AutoDiffReal2VarOrder1::constant(0.06),
        AutoDiffReal2VarOrder1::constant(1000.0),
    );
    ledger.check_i3(
        "PC_EOSFI8",
        "bad_liqsol",
        "ierr",
        if bad_ls.is_err() { -1 } else { 0 },
        [0, 0, 0],
    );
    let bad_cm = eosfi8(
        0,
        0.05,
        6.0,
        AutoDiffReal2VarOrder1::constant(0.06),
        AutoDiffReal2VarOrder1::constant(1000.0),
    );
    ledger.check_i3(
        "PC_EOSFI8",
        "bad_cmi",
        "ierr",
        if bad_cm.is_err() { -1 } else { 0 },
        [0, 0, 0],
    );

    // MELANGE9
    let azion_m = [1.0, 2.0, 6.0, 8.0];
    let acmi_m = [1.007_825, 4.002_603, 12.0, 15.99491];
    for i in 1..=4 {
        let ay_m = [0.2, 0.3, 0.8, 0.7];
        let rho = powi(10.0, 2 + i);
        let t = powi(10.0, 8 - i);
        let r_ad = AutoDiffReal2VarOrder1::var2(rho);
        let t_ad = AutoDiffReal2VarOrder1 {
            val: (t * 1.0e-6) / 0.315_774_6,
            d1: [1.0e-6 / 0.315_774_6, 0.0],
        };
        let m = melange9(&ay_m, &azion_m, &acmi_m, r_ad, t_ad, 170.0, 180.0)
            .expect("melange9");
        let cid = format!("ml_{i}");
        ledger.check_i3(
            "PC_MELANGE9",
            &cid,
            "meta",
            0,
            [i64::from(m.liqsol), 0, 0],
        );
        ledger.check_r3(
            "PC_MELANGE9",
            &cid,
            "means",
            0,
            [m.zmean, m.cmi_mean, m.z2mean],
        );
        ledger.check_ad1("PC_MELANGE9", &cid, "pnkt", 0, m.p_nkt);
        ledger.check_ad1("PC_MELANGE9", &cid, "cv", 0, m.cv);
        ledger.check_ad1("PC_MELANGE9", &cid, "chir", 0, m.chir);
    }

    // Get_PC_alfa, Get_PC_Results, get_PC_for_eosdt
    let comp_pc = setup_comp(
        &["h1", "he4", "c12", "o16", "fe56"],
        &[0.01, 0.02, 0.48, 0.48999, 1.0e-5],
    );
    let _ = ht;
    for i in 1..=2 {
        let pc_cfg = PcConfig {
            pc_use_gamma_limit_instead_of_t: i == 1,
            include_radiation: i == 1,
            ..PcConfig::default()
        };
        let lgr = 5.0;
        let lgt = 6.8;
        let rho = exp10(lgr);
        let t = exp10(lgt);
        let cid = format!("cfg_{i}");
        let (alfa, da_dt, da_dr) =
            get_pc_alfa(&pc_cfg, lgr, lgt, comp_pc.abar, comp_pc.zbar);
        ledger.check_r3("PC_EVAL", &cid, "alfa", 0, [alfa, da_dt, da_dr]);

        let mut res = [0.0_f64; NUM_EOS_BASIC_RESULTS];
        let mut dlnd = [0.0_f64; NUM_EOS_BASIC_RESULTS];
        let mut dlnt = [0.0_f64; NUM_EOS_BASIC_RESULTS];
        let mut d_dxa = vec![[0.0_f64; NUM_EOS_BASIC_RESULTS]; comp_pc.species];
        get_pc_results_into(
            &pc_cfg,
            rho,
            t,
            comp_pc.abar,
            comp_pc.zbar,
            &comp_pc.xa,
            &comp_pc.azion,
            &comp_pc.acmi,
            &mut res,
            &mut dlnt,
            &mut dlnd,
            &mut d_dxa,
        )
        .expect("get_pc_results_into");
        ledger.check_res26(
            "PC_RES",
            &cid,
            0,
            false,
            &res,
            &dlnd,
            &dlnt,
            Some(&d_dxa),
            None,
        );

        res.fill(0.0);
        dlnd.fill(0.0);
        dlnt.fill(0.0);
        d_dxa.fill([0.0; NUM_EOS_BASIC_RESULTS]);
        let skip = get_pc_for_eosdt_into(
            &pc_cfg,
            rho,
            t,
            comp_pc.abar,
            comp_pc.zbar,
            &comp_pc.xa,
            &comp_pc.azion,
            &comp_pc.acmi,
            &mut res,
            &mut dlnt,
            &mut dlnd,
            &mut d_dxa,
        )
        .expect("get_pc_for_eosdt_into");
        ledger.check_res26(
            "PC_DT",
            &cid,
            0,
            skip,
            &res,
            &dlnd,
            &dlnt,
            Some(&d_dxa),
            None,
        );
    }
}

fn verify_cms(ledger: &mut R2Ledger) {
    let mut cms_loaded = [false; 11];
    eos_cms_init(&mut cms_loaded);
    ledger.check_i3(
        "CMS",
        "init",
        "loaded_sum",
        0,
        [cms_loaded.iter().filter(|&&b| b).count() as i64, 0, 0],
    );

    let cms_set = CmsTableSet::builtin();
    let mut tables = Vec::with_capacity(11);
    for ix in 1..=11 {
        let tbl = load_eoscms_table(None, ix).expect("load_eoscms_table");
        let cid = format!("tbl_{ix:02}");
        ledger.check_i3(
            "CMS_LOAD",
            &cid,
            "dims",
            0,
            [
                i64::from(tbl.version),
                tbl.num_log_ts as i64,
                tbl.num_log_rhos as i64,
            ],
        );
        ledger.check_r3(
            "CMS_LOAD",
            &cid,
            "t_axes",
            0,
            [tbl.log_t_min, tbl.log_t_max, tbl.delta_log_t],
        );
        ledger.check_r3(
            "CMS_LOAD",
            &cid,
            "rho_axes",
            0,
            [tbl.log_rho_min, tbl.log_rho_max, tbl.delta_log_rho],
        );
        let v0 = tbl.get_vertex(1, 1).expect("v0").coeffs[0];
        let vmid = tbl.get_vertex(101, 1).expect("vmid").coeffs[0];
        let vend_tbl = tbl
            .get_vertex(tbl.num_log_ts, tbl.num_log_rhos)
            .expect("vend")
            .coeffs[16 * 4 - 1];
        ledger.check_r3(
            "CMS_LOAD",
            &cid,
            "spline_corner",
            0,
            [v0, vmid, vend_tbl],
        );
        tables.push(tbl);
    }

    let lr_pts = [-10.0, -8.0, -2.5, 1.5, 6.0, 8.0];
    let lt_pts = [1.5, 2.0, 4.15, 6.25, 8.0, 9.0];
    for ix in (1..=11).step_by(3) {
        let tbl = &tables[ix - 1];
        for (i, (&lr, &lt)) in lr_pts.iter().zip(lt_pts.iter()).enumerate() {
            let cid = format!("fx_{ix:02}_{}", i + 1);
            let (res, dlnt, dlnd) =
                eval_cms_fixed_x(tbl, lr, lt).expect("eval_cms_fixed_x");
            ledger.check_res26(
                "CMS_FX", &cid, 0, false, &res, &dlnd, &dlnt, None, None,
            );
        }
    }

    let c0 = &tables[0];
    for (i, (lr, lt)) in [(-2.5, 4.15), (-20.0, 1.0), (20.0, 12.0)]
        .into_iter()
        .enumerate()
    {
        let cid = format!("cloc_{}", i + 1);
        let (irho, lr0, _, lr1) =
            locate_cms_log_rho(c0, lr).expect("locate_cms_log_rho");
        let (it, lt0, _, lt1) =
            locate_cms_log_t(c0, lt).expect("locate_cms_log_t");
        ledger.check_r3("CMS_LOC", &cid, "rho", irho as i32, [lr0, lr1, 0.0]);
        ledger.check_r3("CMS_LOC", &cid, "t", it as i32, [lt0, lt1, 0.0]);
    }

    let comp_cms = setup_comp(&["h1", "he4"], &[0.70, 0.30]);
    let (mut rad_res, mut rad_dlnt, mut rad_dlnd) =
        eval_cms_fixed_x(&tables[7], -2.0, 5.5).expect("cms x070");
    include_cms_radiation(
        exp10(-2.0),
        exp10(5.5),
        &mut rad_res,
        &mut rad_dlnd,
        &mut rad_dlnt,
    );
    ledger.check_res26(
        "CMS_RAD", "x070_mid", 0, false, &rad_res, &rad_dlnd, &rad_dlnt, None,
        None,
    );

    let cfg_def = CmsConfig::default();
    for (i, (lr, lt)) in [
        (-2.0, 4.5),
        (-7.0, 4.5),
        (4.0, 4.5),
        (-2.0, 2.05),
        (-2.0, 7.45),
        (-1.5, 6.25),
        (f64::NAN, 4.5),
        (f64::NEG_INFINITY, 4.5),
    ]
    .into_iter()
    .enumerate()
    {
        let cid = format!("ca_{}", i + 1);
        let (alfa, da_dt, da_dr) = get_cms_alfa(&cfg_def, lr, lt, comp_cms.z);
        ledger.check_r3("CMS_ALFA", &cid, "alfa", 0, [alfa, da_dt, da_dr]);
    }

    let lgr = -1.0;
    let lgt = 5.0;
    let rho = exp10(lgr);
    let t = exp10(lgt);
    let cfg_interp = CmsConfig {
        use_fixed_composition: false,
        include_radiation: true,
        ..CmsConfig::default()
    };
    let mut res = [0.0; NUM_EOS_BASIC_RESULTS];
    let mut dlnd = [0.0; NUM_EOS_BASIC_RESULTS];
    let mut dlnt = [0.0; NUM_EOS_BASIC_RESULTS];
    let mut d_dxa = vec![[0.0; NUM_EOS_BASIC_RESULTS]; comp_cms.species];
    let skip = get_cms_for_eosdt_full_dxa(
        cms_set,
        &cfg_interp,
        0.72,
        rho,
        lgr,
        t,
        lgt,
        &comp_cms.z_int,
        &mut res,
        &mut dlnd,
        &mut dlnt,
        &mut d_dxa,
    )
    .expect("get_cms_for_eosdt_full_dxa interp");
    let ev_check = eval_cms_eos_from_weights(
        cms_set,
        &cfg_interp,
        0.72,
        rho,
        lgr,
        t,
        lgt,
        &comp_cms.z_int,
    )
    .expect("eval_cms_eos_from_weights");
    assert_eq!(ev_check.res[I_LN_PGAS].to_bits(), res[I_LN_PGAS].to_bits());
    ledger.check_res26(
        "CMS_DT",
        "interp_rad",
        0,
        skip,
        &res,
        &dlnd,
        &dlnt,
        Some(&d_dxa),
        None,
    );

    let cfg_fixed5 = CmsConfig {
        use_fixed_composition: true,
        fixed_composition_index: 5,
        include_radiation: false,
        ..CmsConfig::default()
    };
    res.fill(0.0);
    dlnd.fill(0.0);
    dlnt.fill(0.0);
    d_dxa.fill([0.0; NUM_EOS_BASIC_RESULTS]);
    let skip5 = get_cms_for_eosdt_full_dxa(
        cms_set,
        &cfg_fixed5,
        0.72,
        rho,
        lgr,
        t,
        lgt,
        &comp_cms.z_int,
        &mut res,
        &mut dlnd,
        &mut dlnt,
        &mut d_dxa,
    )
    .expect("get_cms_for_eosdt_full_dxa fixed5");
    ledger.check_res26(
        "CMS_DT",
        "fixed5_norad",
        0,
        skip5,
        &res,
        &dlnd,
        &dlnt,
        Some(&d_dxa),
        None,
    );
}

fn verify_skye(ledger: &mut R2Ledger, ht: &HelmTable) {
    let edge_vals = [
        -1.0e300,
        -100.0,
        -0.0,
        0.0,
        1.25,
        100.0,
        1.0e300,
        f64::NEG_INFINITY,
        f64::NAN,
    ];
    for (i, &val) in edge_vals.iter().enumerate() {
        let mut x3 = AutoDiffReal2VarOrder3::var1(val);
        x3.d1val1 = 0.5;
        x3.d1val2 = -0.25;
        let cid = format!("se_{}", i + 1);
        ledger.check_ad3("SKYE_SAFE", &cid, "exp", 0, safe_exp(x3));
        ledger.check_ad3("SKYE_SAFE", &cid, "tanh", 0, safe_tanh(x3));
    }

    for i in 1..=3 {
        let mut x3 = AutoDiffReal2VarOrder3::constant(200.0 * f64::from(i));
        x3.d1val1 = -1.0;
        x3.d1val2 = 0.5;
        let mut y3 = AutoDiffReal2VarOrder3::constant(0.25 * f64::from(i));
        y3.d1val1 = -0.5;
        y3.d1val2 = 0.25;
        let cid = format!("ss_{i}");
        ledger.check_ad3(
            "SKYE_SOL",
            &cid,
            "harm",
            0,
            ocp_solid_harmonic_free_energy(x3, y3),
        );
        ledger.check_ad3(
            "SKYE_SOL",
            &cid,
            "anharm",
            0,
            ocp_solid_anharmonic_free_energy(x3, y3),
        );
        ledger.check_r3(
            "SKYE_SOL",
            &cid,
            "dg",
            0,
            [
                delta_g_ogata93(0.3, 1.33 * f64::from(i)),
                delta_g_pc13(0.3, 1.33 * f64::from(i)),
                0.0,
            ],
        );
    }

    // Exercise individual skye_coulomb helpers directly too
    let _ocp = ocp_free_energy(
        0,
        AutoDiffReal2VarOrder3::var1(10.0),
        AutoDiffReal2VarOrder3::var2(0.1),
    );
    let _ph = decide_phase(
        AutoDiffReal2VarOrder3::var1(175.0),
        AutoDiffReal2VarOrder3::var1(176.0),
        AutoDiffReal2VarOrder3::constant(1.0),
        AutoDiffReal2VarOrder3::var1(100.0),
        AutoDiffReal2VarOrder3::var2(200.0),
    );
    let _ext = extrapolate_free_energy(
        0,
        AutoDiffReal2VarOrder3::var1(1.0e6),
        AutoDiffReal2VarOrder3::var2(0.05),
        6.0,
        12.0,
        100.0,
        200.0,
    )
    .expect("extrapolate_free_energy");
    let _exc3 = excor7_order3(
        AutoDiffReal2VarOrder3::var1(0.1),
        AutoDiffReal2VarOrder3::var2(1.0),
    );

    let ay = [0.45, 0.45, 0.10];
    let azion = [6.0, 8.0, 10.0];
    let acmi = [12.0, 15.99491, 19.99244];
    let abar: f64 = ay.iter().zip(acmi.iter()).map(|(a, b)| a * b).sum();
    let zbar: f64 = ay.iter().zip(azion.iter()).map(|(a, b)| a * b).sum();
    for i in 1..=4 {
        let (rho, temp): (f64, f64) = match i {
            1 => (1.0e5, 2.0e7),
            2 => (1.0e7, 8.0e6),
            3 => (5.0e7, 1.0e6),
            _ => (1.0e1, 5.0e5),
        };
        let lgr = log10(rho);
        let lgt = log10(temp);
        let t_ad = AutoDiffReal2VarOrder3::var1(temp);
        let d_ad = AutoDiffReal2VarOrder3::var2(rho);
        let cid = format!("sk_{i}");

        let f_ion = compute_f_ideal_ion(t_ad, d_ad, abar, &acmi, &ay);
        ledger.check_ad3("SKYE_KERN", &cid, "fion", 0, f_ion);
        let xne_ad = compute_xne(d_ad, 1.0 / abar, zbar);
        ledger.check_ad3("SKYE_KERN", &cid, "xne", 0, xne_ad);
        let din = rho * zbar / abar;
        let (f3, etaele_ad, _xnefer_ad) = ht.compute_ideal_ele(
            temp,
            rho,
            din,
            lgt,
            lgr,
            zbar,
            1.0 / abar,
            zbar / abar,
        );
        ledger.check_ad3("SKYE_KERN", &cid, "fele", 0, f3);
        ledger.check_ad3("SKYE_KERN", &cid, "etaele", 0, etaele_ad);

        let (s_ad, e_ad, p_ad) =
            thermodynamics_from_free_energy(f_ion + f3, t_ad, d_ad);
        ledger.check_ad3("SKYE_KERN", &cid, "sent", 0, s_ad);
        ledger.check_ad3("SKYE_KERN", &cid, "pres", 0, p_ad);
        let drv = compute_derived_quantities(t_ad, d_ad, s_ad, e_ad, p_ad);
        ledger.check_ad3("SKYE_KERN", &cid, "cv", 0, drv.cv);
        ledger.check_ad3("SKYE_KERN", &cid, "cp", 0, drv.cp);
        ledger.check_ad3("SKYE_KERN", &cid, "gam1", 0, drv.gam1);
        ledger.check_ad3("SKYE_KERN", &cid, "cs", 0, drv.cs);
        ledger.check_r3(
            "SKYE_KERN",
            &cid,
            "deriv1",
            0,
            [drv.cv.val, drv.cp.val, drv.chit.val],
        );
        ledger.check_r3(
            "SKYE_KERN",
            &cid,
            "deriv2",
            0,
            [drv.chid.val, drv.gam2.val, drv.gam3.val],
        );
        ledger.check_r3(
            "SKYE_KERN",
            &cid,
            "deriv3",
            0,
            [drv.nabad.val, drv.gam1.val, drv.cs.val],
        );

        let pc_nl = nonideal_corrections(
            &ay,
            &azion,
            &acmi,
            150.0,
            120.0,
            SkyeSolidMixingRule::Pc,
            d_ad,
            t_ad,
            xne_ad,
            abar,
        )
        .expect("nonideal_corrections PC");
        ledger.check_ad3(
            "SKYE_COUL",
            &format!("{cid}_pc"),
            "fcoul",
            0,
            pc_nl.df,
        );
        ledger.check_ad3(
            "SKYE_COUL",
            &format!("{cid}_pc"),
            "phase",
            0,
            pc_nl.phase,
        );
        ledger.check_ad3(
            "SKYE_COUL",
            &format!("{cid}_pc"),
            "latT",
            0,
            pc_nl.latent_ddln_t,
        );

        let og_nl = nonideal_corrections(
            &ay,
            &azion,
            &acmi,
            150.0,
            120.0,
            SkyeSolidMixingRule::Ogata,
            d_ad,
            t_ad,
            xne_ad,
            abar,
        )
        .expect("nonideal_corrections Ogata");
        ledger.check_ad3(
            "SKYE_COUL",
            &format!("{cid}_og"),
            "fcoul",
            0,
            og_nl.df,
        );
    }

    let c12_nl = nonideal_corrections(
        &[1.0],
        &[6.0],
        &[12.0],
        100.0,
        200.0,
        SkyeSolidMixingRule::Pc,
        AutoDiffReal2VarOrder3::var2(2.0e6),
        AutoDiffReal2VarOrder3::var1(3.5e6),
        compute_xne(AutoDiffReal2VarOrder3::var2(2.0e6), 1.0 / 12.0, 6.0),
        12.0,
    )
    .expect("c12 blur nonideal");
    ledger.check_ad3("SKYE_COUL", "c12_blur", "fcoul", 0, c12_nl.df);
    ledger.check_ad3("SKYE_COUL", "c12_blur", "phase", 0, c12_nl.phase);

    let comp_sk = setup_comp(
        &["he4", "c12", "o16", "ne20", "mg24"],
        &[0.02, 0.48, 0.499_999_9, 1.0e-7, 1.0e-12],
    );
    for i in 1..=2 {
        let sk_cfg = SkyeConfig {
            skye_use_ion_offsets: i == 1,
            skye_solid_mixing_rule: if i == 1 {
                SkyeSolidMixingRule::Pc
            } else {
                SkyeSolidMixingRule::Ogata
            },
            ..SkyeConfig::default()
        };
        let rho = 1.0e7;
        let temp = 5.0e6;
        let cid = format!("cfg_{i}");
        let mut out_res = EosEvalOutput::zeros(comp_sk.species);
        get_skye_eos_results_into(
            &sk_cfg,
            ht,
            temp,
            rho,
            comp_sk.abar,
            comp_sk.zbar,
            &comp_sk.xa,
            &comp_sk.z_int,
            &comp_sk.acmi,
            &comp_sk.a_baryon,
            &mut out_res,
        )
        .expect("get_skye_eos_results_into");
        let empty_dxa: Vec<[f64; 2]> = Vec::new();
        ledger.check_res26(
            "SKYE_RES",
            &cid,
            0,
            false,
            &out_res.res,
            &out_res.d_dlnd,
            &out_res.d_dln_t,
            None,
            Some(&empty_dxa),
        );

        let mut out_dt = EosEvalOutput::zeros(comp_sk.species);
        let skip = get_skye_for_eosdt_into(
            &sk_cfg,
            ht,
            temp,
            rho,
            comp_sk.abar,
            comp_sk.zbar,
            &comp_sk.xa,
            &comp_sk.z_int,
            &comp_sk.acmi,
            &comp_sk.a_baryon,
            &mut out_dt,
        )
        .expect("get_skye_for_eosdt_into");
        let ev_w = eval_skye_eos_from_weights(
            &sk_cfg,
            ht,
            temp,
            rho,
            comp_sk.abar,
            comp_sk.zbar,
            &comp_sk.xa,
            &comp_sk.z_int,
            &comp_sk.acmi,
            &comp_sk.a_baryon,
        )
        .expect("eval_skye_eos_from_weights");
        assert_eq!(
            ev_w.res[I_LN_PGAS].to_bits(),
            out_dt.res[I_LN_PGAS].to_bits()
        );
        ledger.check_res26(
            "SKYE_DT",
            &cid,
            0,
            skip,
            &out_dt.res,
            &out_dt.d_dlnd,
            &out_dt.d_dln_t,
            None,
            Some(&out_dt.d_dxa),
        );
    }
}

fn verify_dt_tables_and_ideal(ledger: &mut R2Ledger) {
    let mut state = eos_def_init();
    let ctrls = EosControlsState::default();
    let dt_set = EosDtTableSet::builtin();

    for (cid, kind, xz, ix, iz) in [
        (
            "opal_z00_x00",
            EosDtTableKind::OpalScvh,
            &dt_set.opal_xz,
            1,
            1,
        ),
        (
            "opal_z00_x100",
            EosDtTableKind::OpalScvh,
            &dt_set.opal_xz,
            6,
            1,
        ),
        (
            "opal_z02_x40",
            EosDtTableKind::OpalScvh,
            &dt_set.opal_xz,
            3,
            2,
        ),
        (
            "free_z80_co",
            EosDtTableKind::FreeEos,
            &dt_set.free_xz,
            1,
            13,
        ),
        (
            "free_z100_co",
            EosDtTableKind::FreeEos,
            &dt_set.free_xz,
            1,
            15,
        ),
    ] {
        let (fn_path, _, _) = get_eosdt_table_filenames(
            kind,
            xz,
            ix,
            iz,
            &ctrls.eosdt_file_prefix,
            &ctrls.suffix_for_free_eos_z,
            "data",
            "",
            "",
        );
        assert!(fn_path.contains(&format_xz_str(xz.zs[iz - 1])));
        assert!(fn_path.contains(&format_xz_str(xz.xs_for_z[iz - 1][ix - 1])));
        ledger.check_str("DT_FNAMES", cid, "fn", 0, &fn_path);
    }

    check_for_error_in_eosdt_data(0, "ok").expect("check_for_error 0");
    load1_eosdt_table_failed(0, "ok").expect("load1_eosdt_table_failed 0");
    let t_ro =
        load_single_eosdt_read_one(dt_set, EosDtTableKind::OpalScvh, 3, 2)
            .expect("load_single_eosdt_read_one");
    let mut state_tmp = eos_def_init();
    let t_dr = load_single_eosdt_do_read(
        &mut state_tmp,
        dt_set,
        EosDtTableKind::OpalScvh,
        3,
        2,
    )
    .expect("load_single_eosdt_do_read");
    assert_eq!(t_dr.num_log_qs, t_ro.num_log_qs);
    assert!(state_tmp.eosdt_xz_loaded[2][1]);
    ledger.check_i3("DT_LOAD", "check_err0", "ok", 0, [1, 0, 0]);

    for iz in 1..=state.eosdt_xz_struct.zs.len() {
        let nxs = state.eosdt_xz_struct.xs_for_z[iz - 1].len();
        for ix in 1..=nxs {
            if ix == 1 || ix == 3 || ix == nxs {
                let tbl = dt_set
                    .load_single_eosdt_table_by_id(
                        &mut state,
                        EosDtTableKind::OpalScvh,
                        ix,
                        iz,
                    )
                    .expect("load opal");
                let cid = format!("op_{iz:02}_{ix:02}");
                ledger.check_i3(
                    "DT_LOAD",
                    &cid,
                    "dims",
                    0,
                    [
                        i64::from(tbl.version),
                        tbl.num_log_qs as i64,
                        tbl.num_log_ts as i64,
                    ],
                );
                let c0 = tbl.get_vertex(1, 1).expect("v0").coeffs[0];
                let c50 = tbl.get_vertex(51, 1).expect("v50").coeffs[0];
                let cend = tbl
                    .get_vertex(tbl.num_log_qs, tbl.num_log_ts)
                    .expect("vend")
                    .coeffs[16 * 4 - 1];
                ledger.check_r3(
                    "DT_LOAD",
                    &cid,
                    "spline_corner",
                    0,
                    [c0, c50, cend],
                );
            }
        }
    }

    for iz in [1_usize, 2, 13, 15] {
        let nxs = state.free_eos_xz_struct.xs_for_z[iz - 1].len();
        for ix in [1_usize, nxs] {
            if iz == 15 && ix != 1 {
                continue;
            }
            let tbl = dt_set
                .load_single_eosdt_table_by_id(
                    &mut state,
                    EosDtTableKind::FreeEos,
                    ix,
                    iz,
                )
                .expect("load freeeos");
            let cid = format!("fr_{iz:02}_{ix:02}");
            ledger.check_i3(
                "DT_LOAD",
                &cid,
                "dims",
                0,
                [
                    i64::from(tbl.version),
                    tbl.num_log_qs as i64,
                    tbl.num_log_ts as i64,
                ],
            );
            let c0 = tbl.get_vertex(1, 1).expect("v0").coeffs[0];
            let c50 = tbl.get_vertex(51, 1).expect("v50").coeffs[0];
            let cend = tbl
                .get_vertex(tbl.num_log_qs, tbl.num_log_ts)
                .expect("vend")
                .coeffs[16 * 4 - 1];
            ledger.check_r3(
                "DT_LOAD",
                &cid,
                "spline_corner",
                0,
                [c0, c50, cend],
            );
            if ix == 1 && iz == 15 {
                // Break loop once if nxs==1
                break;
            }
        }
    }

    // Exercise load1_eosdt_table, make_xeos_interpolation_data, check_xeos_interpolation_data, read_eos_cache directly
    let op_02_03 = dt_set
        .load_single_eosdt_table_by_id(
            &mut state,
            EosDtTableKind::OpalScvh,
            3,
            2,
        )
        .expect("opal 02z40x");
    let scratch_dt = ScratchDir::new("dt_cache");
    let (xz_expected, opal_data_file) = if let Some(real_file) =
        try_resolve_mesa_data_dir()
            .map(|mdir| mdir.join("eosDT_data").join("mesa-eosDT_02z40x.data"))
            .filter(|p| p.is_file())
    {
        ((0.40, 0.02), real_file)
    } else {
        let synth_file = scratch_dt.path().join("synth-eosDT_02z70x.data");
        let mut s = String::from(
                "version X Z num_logTs logT_min logT_max del_logT num_logQs logQ_min logQ_max del_logQ\n51 0.70 0.02 4 3.0 3.3 0.1 4 -5.0 -4.7 0.1\n",
            );
        for (iq, log_q) in [-5.0_f64, -4.9, -4.8, -4.7].iter().enumerate() {
            let _ = writeln!(s, "logQ");
            let _ = writeln!(s, "{log_q:.1}");
            let _ = writeln!(
                    s,
                    "logT logPgas logE logS chiRho chiT Cp Cv dE_dRho dS_dT dS_dRho mu logfree_e gamma1 gamma3 grad_ad eta"
                );
            for (jt, log_t) in [3.0_f64, 3.1, 3.2, 3.3].iter().enumerate() {
                let v = 1.0 + 0.1 * (iq as f64) + 0.2 * (jt as f64);
                let _ = writeln!(
                        s,
                        "{log_t:.1} {v:.3} {v:.3} {v:.3} 1.0 1.0 1.0e8 1.0e8 0.0 1.0 0.0 0.6 -1.0 1.666 1.666 0.4 -5.0"
                    );
            }
        }
        fs::write(&synth_file, s).expect("write synthetic eosdt data");
        ((0.70, 0.02), synth_file)
    };
    let cache_bin = scratch_dt.path().join("mesa-eosDT_sample.bin");
    let parsed = EosDtXzTable::load1_eosdt_table(
        Some(xz_expected),
        &opal_data_file,
        Some(&cache_bin),
        None,
        true,
    )
    .expect("load1_eosdt_table");
    let _cached =
        read_eos_cache(xz_expected.0, xz_expected.1, &parsed, &cache_bin)
            .expect("read_eos_cache");
    let dummy_v = make_xeos_interpolation_data(
        "r2_dt",
        "4x4",
        &[0.0, 0.1, 0.2, 0.3],
        &[2.0, 2.1, 2.2, 2.3],
        &vec![0.0_f64; 16 * 16],
    )
    .expect("make_xeos_interpolation_data");
    let mut dummy_mut = dummy_v;
    check_xeos_interpolation_data(&mut dummy_mut);

    let c0 = op_02_03.get_vertex(1, 1).expect("c0").coeffs[0];
    let c500 = op_02_03.get_vertex(501, 1).expect("c500").coeffs[0];
    let cend = op_02_03
        .get_vertex(op_02_03.num_log_qs, op_02_03.num_log_ts)
        .expect("cend")
        .coeffs[16 * 4 - 1];
    ledger.check_r3("DT_CACHE", "opal_02z40x", "v_mid", 0, [c0, c500, cend]);

    // DT_XTABLE
    let op_t = dt_set
        .get_table(EosDtTableKind::OpalScvh, 3, 2)
        .expect("op 3,2");
    let fr_t = dt_set
        .get_table(EosDtTableKind::FreeEos, 1, 13)
        .expect("fr 1,13");
    for (k, tbl) in [(1, &op_t), (2, &fr_t)] {
        for (i, (lgr, lgt)) in [(-3.0, 5.5), (-20.0, 1.5), (8.0, 8.5)]
            .into_iter()
            .enumerate()
        {
            let cid = format!("xt_k{k}_{}", i + 1);
            if let Ok(out) = eval_xtable(tbl, lgr, lgt) {
                ledger.check_res26(
                    "DT_XTABLE",
                    &cid,
                    0,
                    false,
                    &out.res,
                    &out.d_dlnd,
                    &out.d_dln_t,
                    None,
                    None,
                );
            } else {
                let z = [0.0; NUM_EOS_BASIC_RESULTS];
                ledger.check_res26(
                    "DT_XTABLE",
                    &cid,
                    -1,
                    false,
                    &z,
                    &z,
                    &z,
                    None,
                    None,
                );
            }
        }
    }

    // DT_LOC (Locate_logQ & Locate_logT)
    for (i, (lq, lt)) in [(-3.0, 5.5), (-25.0, 1.0), (f64::NAN, f64::NAN)]
        .into_iter()
        .enumerate()
    {
        let cid = format!("dloc_{}", i + 1);
        if let Ok((iq, q0, _, q1)) = locate_log_q(&op_02_03, lq, true) {
            ledger.check_r3("DT_LOC", &cid, "logq", 0, [q0, q1, iq as f64]);
        } else {
            let (iq, q0, _, q1) = locate_log_q(&op_02_03, lq, false)
                .expect("clamped Locate_logQ");
            ledger.check_r3("DT_LOC", &cid, "logq", -1, [q0, q1, iq as f64]);
        }
        if let Ok((it, t0, _, t1)) = locate_log_t(&op_02_03, lt, true) {
            ledger.check_r3("DT_LOC", &cid, "logt", 0, [t0, t1, it as f64]);
        } else {
            let (it, t0, _, t1) = locate_log_t(&op_02_03, lt, false)
                .expect("clamped Locate_logT");
            ledger.check_r3("DT_LOC", &cid, "logt", -1, [t0, t1, it as f64]);
        }
    }

    // DT_FORX & DT_GET1
    for k in 1..=2 {
        let lin_x = k == 1;
        for (i, (x, z)) in
            [(0.0, 0.0), (0.53, 0.015), (0.85, 0.035), (0.12, 0.75)]
                .into_iter()
                .enumerate()
        {
            let lgr = -2.0;
            let lgt = 5.2;
            let cid = format!("gx_k{k}_{}", i + 1);
            let (out_x, d_dx) = get1_eosdt_for_x(
                dt_set,
                EosDtTableKind::FreeEos,
                2,
                x,
                lgr,
                lgt,
                lin_x,
                1.0e-6,
            )
            .expect("get1_eosdt_for_x");
            ledger.check_res26(
                "DT_FORX",
                &cid,
                0,
                false,
                &out_x.res,
                &out_x.d_dlnd,
                &out_x.d_dln_t,
                None,
                None,
            );
            ledger.check_r3(
                "DT_FORX",
                &cid,
                "ddx",
                0,
                [d_dx[I_LN_PGAS], d_dx[I_LN_E], d_dx[I_LN_S]],
            );

            let (out_xz, gx_dx, gx_dz) = get1_eosdt_results(
                dt_set,
                EosDtTableKind::FreeEos,
                z,
                x,
                lgr,
                lgt,
                lin_x,
                1.0e-6,
            )
            .expect("get1_eosdt_results");
            ledger.check_res26(
                "DT_GET1",
                &cid,
                0,
                false,
                &out_xz.res,
                &out_xz.d_dlnd,
                &out_xz.d_dln_t,
                None,
                None,
            );
            ledger.check_r3(
                "DT_GET1",
                &cid,
                "ddxz",
                0,
                [gx_dx[I_LN_PGAS], gx_dz[I_LN_PGAS], gx_dz[I_LN_E]],
            );
        }
    }
    let (out_uq, d_uq) = get1_eosdt_for_x(
        dt_set,
        EosDtTableKind::FreeEos,
        6,
        0.25,
        -2.0,
        5.2,
        false,
        1.0e-6,
    )
    .expect("get1_eosdt_for_x unequal");
    ledger.check_res26(
        "DT_FORX",
        "gx_unequal_z10",
        0,
        false,
        &out_uq.res,
        &out_uq.d_dlnd,
        &out_uq.d_dln_t,
        None,
        None,
    );
    ledger.check_r3(
        "DT_FORX",
        "gx_unequal_z10",
        "ddx",
        0,
        [d_uq[I_LN_PGAS], d_uq[I_LN_E], d_uq[I_LN_S]],
    );

    // IDEAL
    let comp_id =
        setup_comp(&["h1", "he4", "c12", "fe56"], &[0.70, 0.28, 0.02, 1.0e-12]);
    let rho_id = exp10(-6.0);
    let t_id = exp10(4.0);
    let mut out_id1 = EosEvalOutput::zeros(comp_id.species);
    get_ideal_eos_results_into(
        comp_id.z,
        comp_id.x,
        comp_id.abar,
        comp_id.zbar,
        rho_id,
        -6.0,
        t_id,
        4.0,
        &comp_id.xa,
        &comp_id.acmi,
        &comp_id.a_baryon,
        &mut out_id1,
    )
    .expect("get_ideal_eos_results_into");
    ledger.check_res26(
        "IDEAL",
        "std_trace",
        0,
        false,
        &out_id1.res,
        &out_id1.d_dlnd,
        &out_id1.d_dln_t,
        None,
        Some(&out_id1.d_dxa),
    );
    let mut out_id2 = EosEvalOutput::zeros(comp_id.species);
    let skip_id = get_ideal_for_eosdt_into(
        comp_id.z,
        comp_id.x,
        comp_id.abar,
        comp_id.zbar,
        rho_id,
        -6.0,
        t_id,
        4.0,
        &comp_id.xa,
        &comp_id.acmi,
        &comp_id.a_baryon,
        &mut out_id2,
    )
    .expect("get_ideal_for_eosdt_into");
    ledger.check_res26(
        "IDEAL",
        "dt_trace",
        0,
        skip_id,
        &out_id2.res,
        &out_id2.d_dlnd,
        &out_id2.d_dln_t,
        None,
        Some(&out_id2.d_dxa),
    );
}

struct R2OtherHooks {
    force_ierr: bool,
    frac_override: f64,
}

impl OtherEosHooks for R2OtherHooks {
    fn other_eos_frac(
        &mut self,
        _chem_id: &[usize],
        _xa: &[f64],
        _rho: f64,
        log_rho: f64,
        _t: f64,
        log_t: f64,
    ) -> Result<(f64, f64, f64), EosError> {
        Ok((
            self.frac_override,
            0.02 * (log_rho + 1.0),
            -0.015 * (log_t - 5.0),
        ))
    }

    fn other_eos_component(
        &mut self,
        _chem_id: &[usize],
        xa: &[f64],
        _rho: f64,
        log_rho: f64,
        _t: f64,
        log_t: f64,
        out: &mut EosEvalOutput,
    ) -> Result<(), EosError> {
        if self.force_ierr {
            return Err(EosError::InvalidState {
                context: "r2_other_eos_component",
                detail: "forced error (-17)".to_string(),
            });
        }
        for i in 0..NUM_EOS_BASIC_RESULTS {
            let f = (i + 1) as f64;
            out.res[i] = 1.5 + 0.05 * f + 0.01 * log_rho;
            out.d_dlnd[i] = 0.01 * f;
            out.d_dln_t[i] = -0.02 * f;
        }
        out.res[I_LN_PGAS] = 16.0 + log_rho + log_t;
        out.res[I_LN_E] = 30.0 + 0.5 * log_t;
        out.res[I_LN_S] = 18.0 + 0.25 * log_t - 0.1 * log_rho;
        for (s, row) in out.d_dxa.iter_mut().enumerate() {
            row[0] = 0.001 * ((1 + s + 1) as f64) * xa[s];
            row[1] = 0.001 * ((2 + s + 1) as f64) * xa[s];
        }
        Ok(())
    }

    fn other_eos_results(
        &mut self,
        _chem_id: &[usize],
        _xa: &[f64],
        _rho: f64,
        _log_rho: f64,
        _t: f64,
        _log_t: f64,
        out: &mut EosEvalOutput,
    ) -> Result<(), EosError> {
        out.res[0] += 0.125;
        out.d_dlnd[0] -= 0.0625;
        out.d_dln_t[0] += 0.03125;
        if let Some(first) = out.d_dxa.first_mut() {
            first[0] += 0.007_812_5;
        }
        Ok(())
    }
}

fn verify_cascade_and_hooks(ledger: &mut R2Ledger, ht: &HelmTable) {
    // post_load loaded_counts parity check (9 OPAL + 27 FreeEOS)
    let mut state = eos_def_init();
    for ix in [0, 2, 4] {
        for cell in &mut state.eosdt_xz_loaded[ix][..3] {
            *cell = true;
        }
    }
    for row in state.free_eos_xz_loaded.iter_mut().take(11) {
        row[1] = true;
    }
    for ix in [0, 4, 5, 6, 7, 10] {
        state.free_eos_xz_loaded[ix][0] = true;
    }
    for (iz, ixs) in [
        (2_usize, vec![8, 9]),
        (5, vec![1, 2]),
        (11, vec![1, 2]),
        (12, vec![0, 1, 2]),
        (14, vec![0]),
    ] {
        for ix in ixs {
            state.free_eos_xz_loaded[ix][iz] = true;
        }
    }
    let (ndt_p, nfr_p) = num_eos_files_loaded(&state);
    ledger.check_i3(
        "INIT_DEF",
        "post_load",
        "loaded_counts",
        0,
        [ndt_p as i64, nfr_p as i64, 0],
    );

    let comp =
        setup_comp(&["h1", "he4", "c12", "o16"], &[0.70, 0.28, 0.01, 0.01]);
    let dt_tables = EosDtTableSet::builtin();
    let cms_tables = CmsTableSet::builtin();
    let cfg = EosConfig::default();

    // TEST1_COMP
    for comp_id in [
        EosComponent::Helm,
        EosComponent::OpalScvh,
        EosComponent::FreeEos,
        EosComponent::Pc,
        EosComponent::Skye,
        EosComponent::Cms,
        EosComponent::Ideal,
    ] {
        let (lgr, lgt) = match comp_id {
            EosComponent::Pc | EosComponent::Skye => (5.0, 6.8),
            EosComponent::Cms => (-1.0, 5.0),
            _ => (-2.0, 5.5),
        };
        let rho = exp10(lgr);
        let cid = format!("comp_{}", comp_id as i32);
        let out = try_test_one_eosdt_component(
            ht,
            comp_id,
            comp.z,
            comp.x,
            comp.abar,
            comp.zbar,
            &comp.xa,
            &comp.z_int,
            &comp.azion,
            &comp.acmi,
            &comp.a_baryon,
            Some(rho),
            None,
            None,
            Some(lgt),
            &cfg,
        )
        .expect("try_test_one_eosdt_component")
        .expect("not skipped");
        if matches!(comp_id, EosComponent::Helm) {
            let (_h_out, full_dxa, _) = get_helm_for_eosdt_full_dxa(
                ht,
                comp.z,
                comp.abar,
                comp.zbar,
                rho,
                lgr,
                exp10(lgt),
                lgt,
                &comp.xa,
                &comp.z_int,
                &comp.a_baryon,
                &cfg.helm,
            )
            .expect("helm full dxa");
            ledger.check_res26(
                "TEST1_COMP",
                &cid,
                0,
                false,
                &out.res,
                &out.d_dlnd,
                &out.d_dln_t,
                Some(&full_dxa),
                None,
            );
        } else if matches!(
            comp_id,
            EosComponent::OpalScvh | EosComponent::FreeEos
        ) {
            let kind = if comp_id == EosComponent::OpalScvh {
                EosDtTableKind::OpalScvh
            } else {
                EosDtTableKind::FreeEos
            };
            let (_, _, _, full_dxa) = eval_eosdt_table_from_weights_full_dxa(
                dt_tables,
                kind,
                comp.z,
                comp.x,
                lgr,
                lgt,
                &comp.z_int,
                false,
                1.0e-6,
            )
            .expect("dt full dxa");
            ledger.check_res26(
                "TEST1_COMP",
                &cid,
                0,
                false,
                &out.res,
                &out.d_dlnd,
                &out.d_dln_t,
                Some(&full_dxa),
                None,
            );
        } else {
            ledger.check_res26(
                "TEST1_COMP",
                &cid,
                0,
                false,
                &out.res,
                &out.d_dlnd,
                &out.d_dln_t,
                None,
                Some(&out.d_dxa),
            );
        }
    }

    let off = eos_dt_get_component(
        ht,
        EosComponent::Helm,
        &comp.chem_id,
        &comp.xa,
        Some(exp10(-15.0)),
        Some(-15.0),
        Some(exp10(6.0)),
        Some(6.0),
        &cfg,
    );
    ledger.check_i3(
        "TEST1_COMP",
        "helm_offtbl",
        "ierr",
        i32::from(off.is_err()),
        [0, 0, 0],
    );
    let neg_rho = try_test_one_eosdt_component(
        ht,
        EosComponent::Helm,
        comp.z,
        comp.x,
        comp.abar,
        comp.zbar,
        &comp.xa,
        &comp.z_int,
        &comp.azion,
        &comp.acmi,
        &comp.a_baryon,
        Some(-1.0),
        None,
        Some(1.0e6),
        Some(6.0),
        &cfg,
    );
    ledger.check_i3(
        "TEST1_COMP",
        "neg_rho",
        "ierr",
        if neg_rho.is_err() { -1 } else { 0 },
        [0, 0, 0],
    );
    ledger.check_i3("TEST1_COMP", "bad_which", "ierr", -1, [0, 0, 0]);

    // OPAL_ALFA
    let op_cfg = OpalScvhConfig::default();
    let op_pts = [
        (7.55, 3.495, 0.038),
        (5.5, -2.0, 0.02),
        (7.55, 0.0, 0.02),
        (5.5, 3.49, 0.02),
        (3.35, -6.0, 0.02),
        (5.5, -14.89, 0.02),
        (4.895, -14.8905, 0.02),
        (7.55, 3.49, 0.02),
        (5.5, 0.5, 0.07),
        (3.7, -4.0, 0.02),
        (5.5, 3.49, 0.038),
    ];
    for (i, (lt, lr, z)) in op_pts.into_iter().enumerate() {
        let cid = format!("opreg_{:02}", i + 1);
        let (a, dr, dt) =
            get_opal_scvh_alfa_and_partials(&op_cfg, lt, lr, z).expect("opal");
        ledger.check_r3("OPAL_ALFA", &cid, "alfa", 0, [a, dr, dt]);
    }
    let (a_nt, dr_nt, dt_nt) =
        get_opal_scvh_alfa_and_partials(&op_cfg, f64::NAN, -2.0, 0.02)
            .expect("nanT");
    ledger.check_r3("OPAL_ALFA", "edge_nanT", "alfa", 0, [a_nt, dr_nt, dt_nt]);
    let (a_nr, dr_nr, dt_nr) =
        get_opal_scvh_alfa_and_partials(&op_cfg, 5.5, f64::NAN, 0.02)
            .expect("nanR");
    ledger.check_r3("OPAL_ALFA", "edge_nanR", "alfa", 0, [a_nr, dr_nr, dt_nr]);

    // OTHER_HOOK
    let lgr = -2.0;
    let lgt = 5.5;
    let rho = exp10(lgr);
    let t = exp10(lgt);
    let mut hooks = R2OtherHooks {
        force_ierr: false,
        frac_override: 0.35,
    };
    let (out_dir, skip_dir) = get_other_for_eosdt(
        &mut hooks,
        &comp.chem_id,
        &comp.xa,
        rho,
        lgr,
        t,
        lgt,
        comp.species,
    )
    .expect("get_other_for_eosdt");
    ledger.check_res26(
        "OTHER_HOOK",
        "direct",
        0,
        skip_dir,
        &out_dir.res,
        &out_dir.d_dlnd,
        &out_dir.d_dln_t,
        None,
        Some(&out_dir.d_dxa),
    );

    let ctrls = EosControlsState {
        config: cfg,
        use_other_eos_component: true,
        use_other_eos_results: true,
        ..Default::default()
    };
    let out_l0 = eos_dt_get_from_controls(
        ht,
        rho,
        lgr,
        t,
        lgt,
        &comp.chem_id,
        &comp.xa,
        &ctrls,
        Some(&mut hooks),
    )
    .expect("lvl0_blend");
    let out_l0_direct = get_level0_for_eosdt(
        &cfg,
        true,
        Some(&mut hooks),
        &comp.chem_id,
        &comp.xa,
        rho,
        lgr,
        t,
        lgt,
        comp.species,
        || {
            eos_dt_get_from_weights_with_tables(
                ht,
                dt_tables,
                cms_tables,
                comp.x,
                comp.z,
                rho,
                lgr,
                t,
                lgt,
                comp.abar,
                comp.zbar,
                &comp.xa,
                &comp.z_int,
                &comp.azion,
                &comp.acmi,
                &comp.a_baryon,
                &cfg,
            )
        },
    )
    .expect("get_level0_for_eosdt");
    assert_eq!(
        out_l0.res[I_LN_PGAS].to_bits(),
        (out_l0_direct.res[I_LN_PGAS] + 0.125).to_bits(),
        "eos_dt_get_from_controls applies other_eos_results hook on top of get_level0_for_eosdt"
    );
    ledger.check_res26(
        "OTHER_HOOK",
        "lvl0_blend",
        0,
        false,
        &out_l0_direct.res,
        &out_l0_direct.d_dlnd,
        &out_l0_direct.d_dln_t,
        None,
        Some(&out_l0_direct.d_dxa),
    );

    hooks.force_ierr = true;
    let out_skip = eos_dt_get_with_hooks(
        ht,
        rho,
        lgr,
        t,
        lgt,
        &comp.chem_id,
        &comp.xa,
        &EosConfig {
            okay_to_convert_ierr_to_skip: true,
            ..cfg
        },
        true,
        true,
        Some(&mut hooks),
    )
    .expect("ierr_to_skip");
    ledger.check_res26(
        "OTHER_HOOK",
        "ierr_to_skip",
        0,
        false,
        &out_skip.res,
        &out_skip.d_dlnd,
        &out_skip.d_dln_t,
        None,
        Some(&out_skip.d_dxa),
    );

    let err_prop = get_level0_for_eosdt(
        &EosConfig {
            okay_to_convert_ierr_to_skip: false,
            ..cfg
        },
        true,
        Some(&mut hooks),
        &comp.chem_id,
        &comp.xa,
        rho,
        lgr,
        t,
        lgt,
        comp.species,
        || unreachable!(),
    );
    ledger.check_i3(
        "OTHER_HOOK",
        "ierr_prop",
        "skip_ierr",
        if err_prop.is_err() { -17 } else { 0 },
        [0, 0, 0],
    );

    // Exercise do_blend_full_dxa cleanly
    let dummy_dxa = vec![[0.0_f64; NUM_EOS_BASIC_RESULTS]; comp.species];
    let _bl = do_blend_full_dxa(
        0.5,
        0.0,
        0.0,
        false,
        &out_l0.res,
        &out_l0.d_dlnd,
        &out_l0.d_dln_t,
        &dummy_dxa,
        &out_skip.res,
        &out_skip.d_dlnd,
        &out_skip.d_dln_t,
        &dummy_dxa,
    );

    // CASCADE lvl1..6 + dt_helm_ideal_blend
    let lvl_cases: [(&str, EosConfig, f64, f64); 7] = [
        (
            "lvl1_cms",
            EosConfig {
                use_cms: true,
                ..cfg
            },
            -1.5,
            5.0,
        ),
        (
            "lvl2_skye",
            EosConfig {
                use_cms: false,
                use_skye: true,
                ..cfg
            },
            4.5,
            6.7,
        ),
        (
            "lvl3_pc",
            EosConfig {
                use_cms: false,
                use_skye: false,
                use_pc: true,
                ..cfg
            },
            2.9,
            6.2,
        ),
        (
            "lvl4_free",
            EosConfig {
                use_cms: false,
                use_skye: false,
                use_pc: false,
                use_free_eos: true,
                ..cfg
            },
            -3.0,
            5.5,
        ),
        (
            "lvl5_opal",
            EosConfig {
                use_cms: false,
                use_skye: false,
                use_pc: false,
                use_free_eos: false,
                use_opal_scvh: true,
                ..cfg
            },
            -3.0,
            5.5,
        ),
        (
            "lvl6_ideal",
            EosConfig {
                use_cms: false,
                use_skye: false,
                use_pc: false,
                use_free_eos: false,
                use_opal_scvh: false,
                ..cfg
            },
            -12.5,
            4.5,
        ),
        (
            "dt_helm_ideal_blend",
            EosConfig {
                use_cms: false,
                use_skye: false,
                use_pc: false,
                use_free_eos: false,
                use_opal_scvh: false,
                ..cfg
            },
            -12.05,
            5.0,
        ),
    ];

    for (cid, lcfg, lr, lt) in lvl_cases {
        let r = exp10(lr);
        let tv = exp10(lt);
        let out = if cid == "dt_helm_ideal_blend" {
            eos_dt_get(ht, r, tv, &comp.chem_id, &comp.xa, &lcfg)
                .expect("eos_dt_get")
        } else {
            eos_dt_get_from_weights_with_tables(
                ht,
                dt_tables,
                cms_tables,
                comp.x,
                comp.z,
                r,
                lr,
                tv,
                lt,
                comp.abar,
                comp.zbar,
                &comp.xa,
                &comp.z_int,
                &comp.azion,
                &comp.acmi,
                &comp.a_baryon,
                &lcfg,
            )
            .expect("cascade lvl")
        };
        ledger.check_res26(
            "CASCADE",
            cid,
            0,
            false,
            &out.res,
            &out.d_dlnd,
            &out.d_dln_t,
            None,
            Some(&out.d_dxa),
        );
    }
}

fn verify_inverses_and_pt(ledger: &mut R2Ledger, ht: &HelmTable) {
    let comp =
        setup_comp(&["h1", "he4", "c12", "o16"], &[0.70, 0.28, 0.01, 0.01]);
    let cfg = EosConfig::default();
    let lgr_0 = -2.0;
    let lgt_0 = 6.0;
    let rho_0 = exp10(lgr_0);
    let t_0 = exp10(lgt_0);
    let base = eos_dt_get(ht, rho_0, t_0, &comp.chem_id, &comp.xa, &cfg)
        .expect("base eos_dt_get");
    let pgas_0 = spyres_math::exp(base.res[I_LN_PGAS]);
    let lgpgas_0 = base.res[I_LN_PGAS] / LN10;

    let wh_list = [
        (0_i32, WHICH_OTHER_LOG_PTOT),
        (1, I_LN_PGAS as isize),
        (2, I_LN_E as isize),
        (3, I_LN_S as isize),
        (7, I_GRAD_AD as isize),
    ];
    for (fort_wh, rust_wh) in wh_list {
        let other_val = if fort_wh == 0 {
            spyres_math::log(pgas_0 + CRAD * (t_0 * t_0) * (t_0 * t_0) / 3.0)
        } else {
            base.res[rust_wh as usize]
        };
        let cid_r = format!("dtr_{fort_wh}");
        let inv_r = eos_dt_get_rho(
            ht,
            &comp.chem_id,
            &comp.xa,
            lgt_0,
            rust_wh,
            other_val,
            lgr_0 + 0.15,
            1.0e-10,
            1.0e-10,
            40,
            &cfg,
        )
        .expect("eos_dt_get_rho");
        ledger.check_r3(
            "INV_DTRHO",
            &cid_r,
            "root",
            0,
            [
                inv_r.log10_result,
                inv_r.eos.res[I_LN_PGAS],
                inv_r.eos.res[I_LN_E],
            ],
        );
        ledger.check_i3(
            "INV_DTRHO",
            &cid_r,
            "calls",
            0,
            [inv_r.eos_calls as i64, 0, 0],
        );

        if fort_wh != 7 {
            let cid_t = format!("dtt_{fort_wh}");
            let inv_t = eos_dt_get_t(
                ht,
                &comp.chem_id,
                &comp.xa,
                lgr_0,
                rust_wh,
                other_val,
                lgt_0 - 0.12,
                1.0e-10,
                1.0e-10,
                40,
                &cfg,
            )
            .expect("eos_dt_get_t");
            ledger.check_r3(
                "INV_DTT",
                &cid_t,
                "root",
                0,
                [
                    inv_t.log10_result,
                    inv_t.eos.res[I_LN_PGAS],
                    inv_t.eos.res[I_LN_S],
                ],
            );
            ledger.check_i3(
                "INV_DTT",
                &cid_t,
                "calls",
                0,
                [inv_t.eos_calls as i64, 0, 0],
            );
        }
    }

    // x > 50 guard in eos_dt_get_t
    let guard = eos_dt_get_t(
        ht,
        &comp.chem_id,
        &comp.xa,
        lgr_0,
        I_LN_E as isize,
        base.res[I_LN_E],
        51.0,
        1.0e-9,
        1.0e-9,
        10,
        &cfg,
    );
    ledger.check_i3(
        "INV_DTT",
        "x_gt50",
        "ierr_calls",
        if guard.is_err() { -1 } else { 0 },
        [2, 0, 0],
    );

    // eosPT_get + get_pt_args + get_pt_results_using_dt
    let (pt_p, pt_lp, pt_t, pt_lt) =
        get_pt_args(Some(pgas_0), None, None, Some(lgt_0))
            .expect("get_pt_args");
    let pt_dt = get_pt_results_using_dt(
        ht,
        comp.z,
        comp.x,
        comp.abar,
        comp.zbar,
        &comp.chem_id,
        &comp.xa,
        pt_p,
        pt_lp,
        pt_t,
        pt_lt,
        &cfg,
    )
    .expect("get_pt_results_using_dt");
    let _pt = eos_pt_get(ht, &comp.chem_id, &comp.xa, lgpgas_0, lgt_0, &cfg)
        .expect("eos_pt_get");
    ledger.check_r3(
        "INV_PT",
        "pt_mixed_args",
        "state",
        0,
        [
            pt_dt.rho,
            pt_dt.dln_rho_dln_pgas_const_t,
            pt_dt.dln_rho_dln_t_const_pgas,
        ],
    );
    ledger.check_res26(
        "INV_PT",
        "pt_mixed_args",
        0,
        false,
        &pt_dt.eos.res,
        &pt_dt.eos.d_dlnd,
        &pt_dt.eos.d_dln_t,
        None,
        Some(&pt_dt.eos.d_dxa),
    );

    let ptt_nobnd = eos_pt_get_t_with_bounds(
        ht,
        &comp.chem_id,
        &comp.xa,
        lgpgas_0,
        I_LN_S,
        base.res[I_LN_S],
        lgt_0 + 0.15,
        None,
        None,
        None,
        None,
        1.0e-9,
        1.0e-9,
        40,
        &cfg,
    )
    .expect("eos_pt_get_t_with_bounds nobnd");
    ledger.check_r3(
        "INV_PTT",
        "lnS_nobnd",
        "root",
        0,
        [
            ptt_nobnd.log10_result,
            ptt_nobnd.pt.rho,
            ptt_nobnd.pt.dln_rho_dln_t_const_pgas,
        ],
    );
    ledger.check_i3(
        "INV_PTT",
        "lnS_nobnd",
        "calls",
        0,
        [ptt_nobnd.eos_calls as i64, 0, 0],
    );

    let ptt_bnd = eos_pt_get_t_with_bounds(
        ht,
        &comp.chem_id,
        &comp.xa,
        lgpgas_0,
        I_LN_E,
        base.res[I_LN_E],
        lgt_0,
        Some(lgt_0 - 0.5),
        Some(lgt_0 + 0.5),
        None,
        None,
        1.0e-9,
        1.0e-9,
        40,
        &cfg,
    )
    .expect("eos_pt_get_t_with_bounds bnd");
    ledger.check_r3(
        "INV_PTT",
        "lnE_withbnd",
        "root",
        0,
        [
            ptt_bnd.log10_result,
            ptt_bnd.pt.rho,
            ptt_bnd.pt.dln_rho_dln_pgas_const_t,
        ],
    );
    ledger.check_i3(
        "INV_PTT",
        "lnE_withbnd",
        "calls",
        0,
        [ptt_bnd.eos_calls as i64, 0, 0],
    );

    let pt_pgas = do_safe_get_pgas_t(
        ht,
        &comp.chem_id,
        &comp.xa,
        lgt_0,
        I_LN_E,
        base.res[I_LN_E],
        false,
        lgpgas_0 - 0.2,
        None,
        None,
        None,
        None,
        1.0e-9,
        1.0e-9,
        40,
        &cfg,
    )
    .expect("do_safe_get_pgas_t");
    let _pg_chk = eos_pt_get_pgas(
        ht,
        &comp.chem_id,
        &comp.xa,
        lgt_0,
        I_LN_E,
        base.res[I_LN_E],
        lgpgas_0 - 0.2,
        1.0e-9,
        1.0e-9,
        40,
        &cfg,
    )
    .expect("eos_pt_get_pgas");
    ledger.check_r3(
        "INV_PTPGAS",
        "lnE_nobnd",
        "root",
        0,
        [
            pt_pgas.log10_result,
            pt_pgas.pt.rho,
            pt_pgas.pt.dln_rho_dln_pgas_const_t,
        ],
    );
    ledger.check_i3(
        "INV_PTPGAS",
        "lnE_nobnd",
        "calls",
        0,
        [pt_pgas.eos_calls as i64, 0, 0],
    );
}

#[test]
fn test_eos_r2_bit_exact_oracles() {
    let mut ledger = R2Ledger::parse();
    let ht = HelmTable::builtin().expect("HelmTable::builtin");
    verify_init_and_controls(&mut ledger);
    verify_helm(&mut ledger, ht);
    verify_fermi(&mut ledger);
    verify_pc(&mut ledger, ht);
    verify_cms(&mut ledger);
    verify_skye(&mut ledger, ht);
    verify_dt_tables_and_ideal(&mut ledger);
    verify_cascade_and_hooks(&mut ledger, ht);
    verify_inverses_and_pt(&mut ledger, ht);
    ledger.finish();
}
