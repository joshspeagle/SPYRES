// SPDX-License-Identifier: GPL-3.0-or-later
//! Upstream Fortran MESA `26.4.1` `#1505` Round-1 exact IEEE-754 bit-for-bit
//! parity oracles covering all 7 EOS components (`HELM`, `OPAL/SCVH`, `FreeEOS`,
//! `PC`, `Skye`, `CMS`, `ideal`), `blend`, `gauss_fermi`, `eosPT`, inverse
//! solvers, `other_eos` stubs, and controls (`1442` TSV records).

#![allow(
    clippy::cast_precision_loss,
    clippy::excessive_precision,
    clippy::similar_names,
    clippy::too_many_lines
)]

use std::collections::{BTreeMap, BTreeSet};

use spyres_autodiff::{AutoDiffReal2VarOrder1, AutoDiffReal2VarOrder3};
use spyres_chem::{get_composition_info, NuclideCatalog};
use spyres_const::{CRAD, KERG, LN10, MP};
use spyres_eos::blend::{
    min_distance_from_point_to_line_segment, quadrant, winding_number,
};
use spyres_eos::blend_dt::eos_dt_get_with_logs;
use spyres_eos::cms::init_unwired::eos_cms_init;
use spyres_eos::eos_def_init::eos_def_init;
use spyres_eos::eos_init_unwired::{
    eos_get_control_namelist, eos_set_control_namelist, num_eos_files_loaded,
};
use spyres_eos::eos_pt::{
    compute_pt_partials, do_safe_get_pgas_t, eos_pt_get_pgas, eos_pt_get_t,
    eos_pt_get_t_with_bounds, pt_get_f_df,
};
use spyres_eos::eosdt_other::{get_level0_for_eosdt, get_other_for_eosdt};
use spyres_eos::helm::{
    dddpsi0, dddpsi1, dddpsi2, ddpsi0, ddpsi1, ddpsi2,
    do_convert_helm_results_into, dpsi0, dpsi1, dpsi2, psi0, psi1, psi2,
    xdddpsi0, xdddpsi1, xddpsi0, xddpsi1, xdpsi0, xdpsi1, xpsi0, xpsi1,
    H_ETAELE, H_ETOT, H_GAM1, H_NABAD, H_PTOT, H_STOT, H_XNE,
};
use spyres_eos::inverse::{WHICH_OTHER_EGAS, WHICH_OTHER_LOG_PTOT};
use spyres_eos::other::{
    null_other_eos_component, null_other_eos_frac, null_other_eos_results,
    DefaultOtherEos,
};
use spyres_eos::pc::blin::{blin9, blin9a};
use spyres_eos::pc::blin_c::blin9c;
use spyres_eos::pc::coulomb_ion::anharm8;
use spyres_eos::pc::do1_into;
use spyres_eos::pc::elect::{elect11, elect11a, sommerf};
use spyres_eos::pc::eosfi::eosfi8;
use spyres_eos::pc::ferinv::chemfit;
use spyres_eos::pc::melange::melange9;
use spyres_eos::pc::support_unwired::{get_fition9, get_fscrliq8};
use spyres_eos::skye::coulomb_liquid::{
    classical_ocp_liquid_free_energy, liquid_mixing_rule_correction,
    quantum_ocp_liquid_free_energy_correction,
};
use spyres_eos::skye::coulomb_solid::{
    delta_g_ogata93, delta_g_pc13, ocp_solid_anharmonic_free_energy,
    ocp_solid_harmonic_free_energy, solid_mixing_rule_correction,
};
use spyres_eos::tables_4d::get_eosdt_table_filenames;
use spyres_eos::{
    combine_two_eos_components, compute_derived_quantities,
    compute_f_ideal_ion, compute_f_rad, compute_xne, dfermi, do_blend_full_dxa,
    do_eos_interpolations, eos_convert_helm_results, eos_dt_get,
    eos_dt_get_from_weights_with_tables, eos_dt_get_rho, eos_dt_get_t,
    eos_get_helm_results, eos_pt_get, eval_cms_fixed_x, eval_free_eos,
    eval_opal_scvh_eos, eval_xtable, get1_eosdt_for_x, get1_eosdt_results,
    get_cms_alfa, get_cms_for_eosdt_full_dxa, get_free_eos_alfa,
    get_helm_for_eosdt_into, get_helmeos_results_into, get_ideal_alfa,
    get_ideal_eos_results_into, get_ideal_for_eosdt_into,
    get_opal_scvh_alfa_and_partials, get_pc_alfa, get_pc_for_eosdt_into,
    get_pc_results_into, get_skye_eos_results_into, get_skye_for_eosdt_into,
    h3, h5, helmeos2aux, ideal_eos_into, include_cms_radiation, is_contained,
    locate_log_q, locate_log_t, min_distance_to_polygon, nonideal_corrections,
    skye_eos_into, test_one_eosdt_component, thermodynamics_from_free_energy,
    CmsConfig, CmsTableSet, EosComponent, EosConfig, EosDtTableKind,
    EosDtTableSet, EosEvalOutput, HelmConfig, HelmTable, SkyeSolidMixingRule,
    CMS_NUM_XS, I_CHI_RHO, I_CHI_T, I_FRAC_HELM, I_LN_E, I_LN_PGAS, I_LN_S,
    NUM_EOS_BASIC_RESULTS, NUM_HELM_RESULTS,
};
use spyres_math::{exp10, pow, sin, with_numerics_mode, NumericsMode};

const TSV: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../benchmarks/fortran_mesa/eos_parity_1505_oracles/mesa_26_4_1_eos_parity_1505_oracles.tsv"
));

type Key = (String, String, String);

struct OracleHarness {
    recs: BTreeMap<Key, (i32, [u64; 3])>,
    strs: BTreeMap<Key, (i32, String)>,
    seen_recs: BTreeSet<Key>,
    seen_strs: BTreeSet<Key>,
    diffs: Vec<String>,
}

impl OracleHarness {
    fn parse() -> Self {
        let mut recs = BTreeMap::new();
        let mut strs = BTreeMap::new();
        let mut expected_count = None;

        for line in TSV.lines() {
            if let Some(rest) = line.strip_prefix("# record_count=") {
                expected_count =
                    Some(rest.trim().parse::<usize>().expect("record_count"));
                continue;
            }
            if line.starts_with('#') || line.trim().is_empty() {
                continue;
            }
            let cols: Vec<&str> = line.split('\t').collect();
            match cols[0] {
                "REC" => {
                    assert_eq!(cols.len(), 8, "bad REC line: {line}");
                    let key = (
                        cols[1].to_string(),
                        cols[2].to_string(),
                        cols[3].to_string(),
                    );
                    let ierr = cols[4].parse::<i32>().expect("REC ierr");
                    let hex0 =
                        u64::from_str_radix(cols[5], 16).expect("REC hex0");
                    let hex1 =
                        u64::from_str_radix(cols[6], 16).expect("REC hex1");
                    let hex2 =
                        u64::from_str_radix(cols[7], 16).expect("REC hex2");
                    let prev =
                        recs.insert(key.clone(), (ierr, [hex0, hex1, hex2]));
                    assert!(prev.is_none(), "duplicate REC key {key:?}");
                }
                "STR" => {
                    assert_eq!(cols.len(), 6, "bad STR line: {line}");
                    let key = (
                        cols[1].to_string(),
                        cols[2].to_string(),
                        cols[3].to_string(),
                    );
                    let ierr = cols[4].parse::<i32>().expect("STR ierr");
                    let prev =
                        strs.insert(key.clone(), (ierr, cols[5].to_string()));
                    assert!(prev.is_none(), "duplicate STR key {key:?}");
                }
                other => panic!("unexpected TSV prefix {other}: {line}"),
            }
        }

        let total = recs.len() + strs.len();
        assert_eq!(Some(total), expected_count, "TSV row count mismatch");
        Self {
            recs,
            strs,
            seen_recs: BTreeSet::new(),
            seen_strs: BTreeSet::new(),
            diffs: Vec::new(),
        }
    }

    fn rec(&mut self, sec: &str, cid: &str, fld: &str) -> (i32, [u64; 3]) {
        let key = (sec.to_string(), cid.to_string(), fld.to_string());
        let val = *self
            .recs
            .get(&key)
            .unwrap_or_else(|| panic!("missing REC row {key:?}"));
        self.seen_recs.insert(key);
        val
    }

    fn str_row(&mut self, sec: &str, cid: &str, fld: &str) -> (i32, String) {
        let key = (sec.to_string(), cid.to_string(), fld.to_string());
        let val = self
            .strs
            .get(&key)
            .unwrap_or_else(|| panic!("missing STR row {key:?}"))
            .clone();
        self.seen_strs.insert(key);
        val
    }

    fn check_r3_core(
        &mut self,
        sec: &str,
        cid: &str,
        fld: &str,
        got_ierr: Option<i32>,
        vals: [f64; 3],
    ) {
        let (exp_ierr, exp) = self.rec(sec, cid, fld);
        if let Some(got) = got_ierr {
            if got != exp_ierr {
                self.diffs.push(format!(
                    "{sec}/{cid}/{fld} ierr: MESA {exp_ierr} vs SPYRES {got}"
                ));
            }
        }
        for (i, g) in vals.into_iter().enumerate() {
            let gb = g.to_bits();
            if gb != exp[i] {
                let ef = f64::from_bits(exp[i]);
                let ulp = gb.abs_diff(exp[i]);
                self.diffs.push(format!(
                    "{sec}/{cid}/{fld}[{i}]: MESA {ef:.17e} (0x{:016X}) vs SPYRES {g:.17e} (0x{gb:016X}) ULP={ulp}",
                    exp[i]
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
        self.check_r3_core(sec, cid, fld, Some(got_ierr), vals);
    }

    /// Compares all 3 defined values bit-for-bit while rejecting/ignoring
    /// upstream `intent(out) ierr` when Fortran leaves it unassigned (RULES
    /// §1.4 UB; e.g., `#169`/`#1505` `other_eos` and `skye_ideal::compute_ideal_ele`).
    fn check_r3_undef_ierr(
        &mut self,
        sec: &str,
        cid: &str,
        fld: &str,
        vals: [f64; 3],
    ) {
        self.check_r3_core(sec, cid, fld, None, vals);
    }

    fn check_r1(
        &mut self,
        sec: &str,
        cid: &str,
        fld: &str,
        got_ierr: i32,
        v0: f64,
    ) {
        self.check_r3(sec, cid, fld, got_ierr, [v0, 0.0, 0.0]);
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
        fld: &str,
        got_ierr: i32,
        ad: AutoDiffReal2VarOrder3,
    ) {
        self.check_r3(
            sec,
            cid,
            &format!("{fld}_d1"),
            got_ierr,
            [ad.val, ad.d1val1, ad.d1val2],
        );
        self.check_r3(
            sec,
            cid,
            &format!("{fld}_d2"),
            got_ierr,
            [ad.d2val1, ad.d1val1_d1val2, ad.d2val2],
        );
        self.check_r3(
            sec,
            cid,
            &format!("{fld}_d3a"),
            got_ierr,
            [ad.d3val1, ad.d2val1_d1val2, ad.d1val1_d2val2],
        );
        self.check_r1(sec, cid, &format!("{fld}_d3b"), got_ierr, ad.d3val2);
    }

    /// Variant of [`Self::check_ad3`] for routines whose upstream `intent(out) ierr`
    /// is left unassigned (RULES §1.4 UB; compares only defined outputs).
    fn check_ad3_undef_ierr(
        &mut self,
        sec: &str,
        cid: &str,
        fld: &str,
        ad: AutoDiffReal2VarOrder3,
    ) {
        self.check_r3_undef_ierr(
            sec,
            cid,
            &format!("{fld}_d1"),
            [ad.val, ad.d1val1, ad.d1val2],
        );
        self.check_r3_undef_ierr(
            sec,
            cid,
            &format!("{fld}_d2"),
            [ad.d2val1, ad.d1val1_d1val2, ad.d2val2],
        );
        self.check_r3_undef_ierr(
            sec,
            cid,
            &format!("{fld}_d3a"),
            [ad.d3val1, ad.d2val1_d1val2, ad.d1val1_d2val2],
        );
        self.check_r3_undef_ierr(
            sec,
            cid,
            &format!("{fld}_d3b"),
            [ad.d3val2, 0.0, 0.0],
        );
    }

    fn check_res26(
        &mut self,
        sec: &str,
        cid: &str,
        got_ierr: i32,
        res: &[f64; NUM_EOS_BASIC_RESULTS],
        dlnd: &[f64; NUM_EOS_BASIC_RESULTS],
        dlnt: &[f64; NUM_EOS_BASIC_RESULTS],
    ) {
        for k in 0..NUM_EOS_BASIC_RESULTS {
            let fld = format!("ch{:02}", k + 1);
            self.check_r3(sec, cid, &fld, got_ierr, [res[k], dlnd[k], dlnt[k]]);
        }
    }

    /// Variant of [`Self::check_res26`] ignoring unassigned upstream `ierr`.
    fn check_res26_undef_ierr(
        &mut self,
        sec: &str,
        cid: &str,
        res: &[f64; NUM_EOS_BASIC_RESULTS],
        dlnd: &[f64; NUM_EOS_BASIC_RESULTS],
        dlnt: &[f64; NUM_EOS_BASIC_RESULTS],
    ) {
        for k in 0..NUM_EOS_BASIC_RESULTS {
            let fld = format!("ch{:02}", k + 1);
            self.check_r3_undef_ierr(
                sec,
                cid,
                &fld,
                [res[k], dlnd[k], dlnt[k]],
            );
        }
    }

    fn check_str(
        &mut self,
        sec: &str,
        cid: &str,
        fld: &str,
        got_ierr: i32,
        txt: &str,
    ) {
        let (exp_ierr, exp_txt) = self.str_row(sec, cid, fld);
        if got_ierr != exp_ierr || txt != exp_txt {
            self.diffs.push(format!(
                "{sec}/{cid}/{fld}: MESA ({exp_ierr}, {exp_txt:?}) vs SPYRES ({got_ierr}, {txt:?})"
            ));
        }
    }

    fn assert_section_ok(&self) {
        assert!(
            self.diffs.is_empty(),
            "{} parity departures:\n{}",
            self.diffs.len(),
            self.diffs.join("\n")
        );
    }

    fn assert_all_rows_consumed(&self) {
        let mut unconsumed = Vec::new();
        for k in self.recs.keys() {
            if !self.seen_recs.contains(k) {
                unconsumed.push(format!("REC\t{}\t{}\t{}", k.0, k.1, k.2));
            }
        }
        for k in self.strs.keys() {
            if !self.seen_strs.contains(k) {
                unconsumed.push(format!("STR\t{}\t{}\t{}", k.0, k.1, k.2));
            }
        }
        assert!(
            unconsumed.is_empty(),
            "{} unconsumed TSV rows:\n{}",
            unconsumed.len(),
            unconsumed.join("\n")
        );
    }
}

fn o1(v: f64, d1_0: f64, d1_1: f64) -> AutoDiffReal2VarOrder1 {
    AutoDiffReal2VarOrder1 {
        val: v,
        d1: [d1_0, d1_1],
    }
}

fn o3(v: f64, d1val1: f64, d1val2: f64) -> AutoDiffReal2VarOrder3 {
    AutoDiffReal2VarOrder3::new(
        v, d1val1, d1val2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    )
}

type SpeciesWeights = (Vec<usize>, Vec<usize>, Vec<f64>, Vec<f64>, Vec<f64>);

fn species_weights(cat: &NuclideCatalog, names: &[&str]) -> SpeciesWeights {
    let mut chem_id = Vec::with_capacity(names.len());
    let mut z_int = Vec::with_capacity(names.len());
    let mut azion = Vec::with_capacity(names.len());
    let mut acmi = Vec::with_capacity(names.len());
    let mut a_baryon = Vec::with_capacity(names.len());
    for name in names {
        let nuc = cat
            .get_by_name(name)
            .unwrap_or_else(|| panic!("nuclide {name}"));
        chem_id.push(nuc.chem_id);
        z_int.push(nuc.z);
        azion.push(nuc.z as f64);
        acmi.push(nuc.w);
        a_baryon.push(nuc.z_plus_n as f64);
    }
    (chem_id, z_int, azion, acmi, a_baryon)
}

fn make_7sp(cat: &NuclideCatalog) -> SpeciesWeights {
    species_weights(cat, &["h1", "he4", "c12", "n14", "o16", "ne20", "mg24"])
}

fn make_hhe_sp(cat: &NuclideCatalog) -> SpeciesWeights {
    species_weights(cat, &["h1", "he4"])
}

fn make_co_sp(cat: &NuclideCatalog) -> SpeciesWeights {
    species_weights(cat, &["c12", "o16"])
}

fn run_helm_poly_alloc_eval(h: &mut OracleHarness) {
    let zs = [
        0.0_f64,
        -0.0_f64,
        0.37_f64,
        1.0_f64,
        f64::from_bits(0x7FF8_0000_0000_0000),
        f64::INFINITY,
    ];
    let ztags = ["z_0", "z_neg0", "z_0p37", "z_1", "z_nan", "z_pinf"];
    for (&z, &tag) in zs.iter().zip(&ztags) {
        h.check_r3("HELM_POLY", tag, "psi0_2", 0, [psi0(z), psi1(z), psi2(z)]);
        h.check_r3(
            "HELM_POLY",
            tag,
            "dpsi0_2",
            0,
            [dpsi0(z), dpsi1(z), dpsi2(z)],
        );
        h.check_r3(
            "HELM_POLY",
            tag,
            "ddpsi0_2",
            0,
            [ddpsi0(z), ddpsi1(z), ddpsi2(z)],
        );
        h.check_r3(
            "HELM_POLY",
            tag,
            "dddpsi0_2",
            0,
            [dddpsi0(z), dddpsi1(z), dddpsi2(z)],
        );
        h.check_r3(
            "HELM_POLY",
            tag,
            "xpsi01_xd0",
            0,
            [xpsi0(z), xpsi1(z), xdpsi0(z)],
        );
        h.check_r3(
            "HELM_POLY",
            tag,
            "xd1_xdd01",
            0,
            [xdpsi1(z), xddpsi0(z), xddpsi1(z)],
        );
        h.check_r3(
            "HELM_POLY",
            tag,
            "xddd01",
            0,
            [xdddpsi0(z), xdddpsi1(z), 0.0],
        );
    }

    let mut fi = [0.0_f64; 36];
    for (idx, val) in fi.iter_mut().enumerate() {
        let kf = (idx + 1) as f64;
        *val = sin(kf * 0.71) * (kf + 0.5);
    }
    let fi16: [f64; 16] = fi[0..16].try_into().expect("16 elements");
    let wt = [0.31, 0.12, -0.04, 0.69, -0.17, 0.03];
    let wd = [0.41, 0.08, -0.02, 0.59, -0.11, 0.05];
    let wt3 = [0.31, 0.12, 0.69, -0.17];
    let wd3 = [0.41, 0.08, 0.59, -0.11];
    h.check_r3(
        "HELM_POLY",
        "tensor_h5_h3",
        "h5_h3",
        0,
        [h5(&fi, &wt, &wd), h3(&fi16, &wt3, &wd3), 0.0],
    );

    let ht = HelmTable::builtin().expect("HelmTable");
    let mut ht_clone = ht.clone();
    ht_clone.setup_td_deltas();
    h.check_r3(
        "HELM_ALLOC",
        "deltas_1",
        "dt_dd",
        0,
        [ht_clone.dt_sav[0], ht_clone.dd_sav[0], ht_clone.dt3i_sav[0]],
    );
    h.check_r3(
        "HELM_ALLOC",
        "deltas_end",
        "dt_dd",
        0,
        [
            ht_clone.dt_sav[ht_clone.jmax - 2],
            ht_clone.dd_sav[ht_clone.imax - 2],
            ht_clone.dd3i_sav[ht_clone.imax - 2],
        ],
    );

    let mut helm_res = [0.0_f64; NUM_HELM_RESULTS];
    let cfg = HelmConfig::default();
    let res_nom =
        helmeos2aux(ht, 1.0e8, 8.0, 1.0e4, 4.0, 12.0, 6.0, &cfg, &mut helm_res);
    let ierr_nom = match res_nom {
        Ok(_) => 0,
        Err(c) => c,
    };
    h.check_r3(
        "HELM_EVAL",
        "aux_nom_rad_ep",
        "p_e_s",
        ierr_nom,
        [
            helm_res[H_PTOT - 1],
            helm_res[H_ETOT - 1],
            helm_res[H_STOT - 1],
        ],
    );
    h.check_r3(
        "HELM_EVAL",
        "aux_nom_rad_ep",
        "gam1_nabad_eta",
        ierr_nom,
        [
            helm_res[H_GAM1 - 1],
            helm_res[H_NABAD - 1],
            helm_res[H_ETAELE - 1],
        ],
    );

    helm_res.fill(0.0);
    let cfg_no = HelmConfig {
        include_radiation: false,
        include_elec_pos: false,
        ..cfg
    };
    let ierr_no = match helmeos2aux(
        ht,
        1.0e8,
        8.0,
        1.0e4,
        4.0,
        12.0,
        6.0,
        &cfg_no,
        &mut helm_res,
    ) {
        Ok(_) => 0,
        Err(c) => c,
    };
    h.check_r3(
        "HELM_EVAL",
        "aux_norad_skip_ep",
        "p_e_s",
        ierr_no,
        [
            helm_res[H_PTOT - 1],
            helm_res[H_ETOT - 1],
            helm_res[H_STOT - 1],
        ],
    );

    helm_res.fill(42.0);
    let (off_v, ierr_off) = match helmeos2aux(
        ht,
        100.0,
        2.0,
        1.0e-20,
        -20.0,
        1.0,
        1.0,
        &cfg,
        &mut helm_res,
    ) {
        Ok(b) => (if b { 1.0 } else { 0.0 }, 0),
        Err(c) => (0.0, c),
    };
    h.check_r3(
        "HELM_EVAL",
        "aux_off_table",
        "off_p_h1",
        ierr_off,
        [off_v, helm_res[H_PTOT - 1], helm_res[0]],
    );

    helm_res.fill(0.0);
    let (off_neg, ierr_neg) = match helmeos2aux(
        ht,
        1.0e7,
        7.0,
        100.0,
        2.0,
        -1.0,
        1.0,
        &cfg,
        &mut helm_res,
    ) {
        Ok(b) => (if b { 1.0 } else { 0.0 }, 0),
        Err(c) => (0.0, c),
    };
    h.check_r3(
        "HELM_EVAL",
        "aux_neg_abar",
        "off_p",
        ierr_neg,
        [off_neg, helm_res[H_PTOT - 1], 0.0],
    );

    let cat = NuclideCatalog::builtin();
    let (cid, z_int, _azion, _acmi, a_baryon) = make_7sp(&cat);
    let xa = [0.70, 0.28, 0.01, 0.002, 0.005, 0.002, 0.001];
    let comp = get_composition_info(&cat, &cid, &xa, false).expect("comp");
    let rho = 1.0e4;
    let lrho = 4.0;
    let t = 1.0e8;
    let lt = 8.0;

    let mut out = EosEvalOutput {
        res: [-5.0; NUM_EOS_BASIC_RESULTS],
        d_dlnd: [-5.0; NUM_EOS_BASIC_RESULTS],
        d_dln_t: [-5.0; NUM_EOS_BASIC_RESULTS],
        d_dxa: vec![[0.0; 2]; 7],
    };
    let mut d_dabar = [1.0_f64; NUM_EOS_BASIC_RESULTS];
    let mut d_dzbar = [2.0_f64; NUM_EOS_BASIC_RESULTS];
    helm_res.fill(0.0);
    let ierr_gh = match get_helmeos_results_into(
        ht,
        comp.xz,
        comp.abar,
        comp.zbar,
        rho,
        lrho,
        t,
        lt,
        &cfg,
        &mut helm_res,
        &mut out,
        &mut d_dabar,
        &mut d_dzbar,
    ) {
        Ok(false | true) => 0,
        Err(c) => c,
    };
    h.check_res26(
        "HELM_EVAL",
        "get_helmeos_nom",
        ierr_gh,
        &out.res,
        &out.d_dlnd,
        &out.d_dln_t,
    );
    h.check_r3(
        "HELM_EVAL",
        "get_helmeos_nom",
        "dabar_dzbar_lne",
        ierr_gh,
        [d_dabar[I_LN_E], d_dzbar[I_LN_E], d_dabar[I_LN_PGAS]],
    );

    let cfg_cut = HelmConfig {
        coulomb_temp_cut: 1.0e20,
        coulomb_den_cut: 1.0e20,
        ..cfg
    };
    let hres = eos_get_helm_results(
        ht,
        comp.xh,
        comp.abar,
        comp.zbar,
        Some(rho),
        Some(lrho),
        Some(t),
        Some(lt),
        &cfg_cut,
    )
    .expect("eos_get_helm_results");
    h.check_r3(
        "HELM_EVAL",
        "eos_get_helm_nom",
        "ptot_xne",
        0,
        [hres[H_PTOT - 1], hres[H_XNE - 1], hres[H_ETOT - 1]],
    );

    let (conv_val, _, _) = eos_convert_helm_results(
        &hres, comp.xz, comp.xh, comp.abar, comp.zbar, rho, t, false,
    );
    let mut conv_full = EosEvalOutput {
        res: [-9.0; NUM_EOS_BASIC_RESULTS],
        d_dlnd: [-9.0; NUM_EOS_BASIC_RESULTS],
        d_dln_t: [-9.0; NUM_EOS_BASIC_RESULTS],
        d_dxa: vec![[-9.0; 2]; 7],
    };
    let mut da_c = [-9.0; NUM_EOS_BASIC_RESULTS];
    let mut dz_c = [-9.0; NUM_EOS_BASIC_RESULTS];
    do_convert_helm_results_into(
        &hres,
        comp.xz,
        comp.abar,
        comp.zbar,
        rho,
        t,
        &mut conv_full,
        &mut da_c,
        &mut dz_c,
    );
    for k in 0..16 {
        assert_eq!(conv_val.res[k].to_bits(), conv_full.res[k].to_bits());
    }
    h.check_res26(
        "HELM_EVAL",
        "convert_helm_full",
        0,
        &conv_full.res,
        &conv_full.d_dlnd,
        &conv_full.d_dln_t,
    );

    let mut conv_basic = EosEvalOutput {
        res: [-9.0; NUM_EOS_BASIC_RESULTS],
        d_dlnd: [-9.0; NUM_EOS_BASIC_RESULTS],
        d_dln_t: [-9.0; NUM_EOS_BASIC_RESULTS],
        d_dxa: vec![[-9.0; 2]; 7],
    };
    da_c.fill(-9.0);
    dz_c.fill(-9.0);
    do_convert_helm_results_into(
        &hres,
        comp.xz,
        comp.abar,
        comp.zbar,
        rho,
        t,
        &mut conv_basic,
        &mut da_c,
        &mut dz_c,
    );
    h.check_r3(
        "HELM_EVAL",
        "convert_helm_basic",
        "pgas_e_frac",
        0,
        [
            conv_basic.res[I_LN_PGAS],
            conv_basic.res[I_LN_E],
            conv_basic.res[I_FRAC_HELM],
        ],
    );

    let mut out_on = EosEvalOutput {
        res: [-3.0; NUM_EOS_BASIC_RESULTS],
        d_dlnd: [-3.0; NUM_EOS_BASIC_RESULTS],
        d_dln_t: [-3.0; NUM_EOS_BASIC_RESULTS],
        d_dxa: vec![[-3.0; 2]; 7],
    };
    let skip_on = get_helm_for_eosdt_into(
        ht,
        comp.xz,
        comp.abar,
        comp.zbar,
        rho,
        lrho,
        t,
        lt,
        &xa,
        &z_int,
        &a_baryon,
        &cfg,
        &mut out_on,
    )
    .expect("for_eosdt_on");
    h.check_res26(
        "HELM_EVAL",
        "for_eosdt_on",
        0,
        &out_on.res,
        &out_on.d_dlnd,
        &out_on.d_dln_t,
    );
    h.check_r3(
        "HELM_EVAL",
        "for_eosdt_on",
        "ddxa1_skip",
        0,
        [
            out_on.d_dxa[0][0],
            out_on.d_dxa[0][1],
            if skip_on { 1.0 } else { 0.0 },
        ],
    );

    let mut out_off = EosEvalOutput {
        res: [7.0; NUM_EOS_BASIC_RESULTS],
        d_dlnd: [7.0; NUM_EOS_BASIC_RESULTS],
        d_dln_t: [7.0; NUM_EOS_BASIC_RESULTS],
        d_dxa: vec![[7.0; 2]; 7],
    };
    let (skip_off, ierr_off_dt) = match get_helm_for_eosdt_into(
        ht,
        comp.xz,
        comp.abar,
        comp.zbar,
        1.0e-20,
        -20.0,
        100.0,
        2.0,
        &xa,
        &z_int,
        &a_baryon,
        &cfg,
        &mut out_off,
    ) {
        Ok(b) => (b, 0),
        Err(_) => (false, 1),
    };
    h.check_r3(
        "HELM_EVAL",
        "for_eosdt_off",
        "skip_pgas_frac",
        ierr_off_dt,
        [
            if skip_off { 1.0 } else { 0.0 },
            out_off.res[I_LN_PGAS],
            out_off.res[I_FRAC_HELM],
        ],
    );
}

fn run_gauss_fermi(h: &mut OracleHarness) {
    let dks = [-0.5, 0.5, 1.5, 2.5];
    let etas = [-15.0, -5.0, -1.0, 0.0, 3.3609, 15.0, 100.0, 600.0, -150.0];
    let thetas = [1.0e-6, 1.0e-2, 0.5, 10.0];
    for (ik, &dk) in dks.iter().enumerate() {
        for (ie, &eta) in etas.iter().enumerate() {
            for (it, &th) in thetas.iter().enumerate() {
                let cid = format!("k{}_e{}_t{}", ik + 1, ie + 1, it + 1);
                let (fd, fde, fdt) = dfermi(dk, eta, th);
                h.check_r3("FERMI", &cid, "dfermi", 0, [fd, fde, fdt]);
                h.check_r3("FERMI", &cid, "lib", 0, [fd, fde, fdt]);
            }
        }
    }
}

fn run_ideal_and_blend(h: &mut OracleHarness) {
    let cat = NuclideCatalog::builtin();
    let ht = HelmTable::builtin().expect("HelmTable");
    let (cid, z_int, azion, acmi, a_baryon) = make_7sp(&cat);
    let mut xa = [0.70, 0.28, 0.01, 0.002, 0.005, 0.002, 0.001];
    xa[6] = 1.0e-12;
    xa[5] = 1.0e-10;
    xa[0] = xa[0] + 0.003 - 1.0e-12 - 1.0e-10;
    let comp = get_composition_info(&cat, &cid, &xa, false).expect("comp");

    let mut out = EosEvalOutput {
        res: [-4.0; NUM_EOS_BASIC_RESULTS],
        d_dlnd: [-4.0; NUM_EOS_BASIC_RESULTS],
        d_dln_t: [-4.0; NUM_EOS_BASIC_RESULTS],
        d_dxa: vec![[-4.0; 2]; 7],
    };
    get_ideal_eos_results_into(
        comp.xz,
        comp.xh,
        comp.abar,
        comp.zbar,
        1.0e-10,
        -10.0,
        5.0e3,
        spyres_math::log10(5.0e3),
        &xa,
        &acmi,
        &a_baryon,
        &mut out,
    )
    .expect("get_ideal_eos_results_into");
    h.check_res26(
        "IDEAL",
        "trace_cut_res",
        0,
        &out.res,
        &out.d_dlnd,
        &out.d_dln_t,
    );

    let mut out_raw_ideal = EosEvalOutput::zeros(7);
    ideal_eos_into(
        5.0e3,
        1.0e-10,
        comp.xh,
        comp.abar,
        comp.zbar,
        &xa,
        &acmi,
        &a_baryon,
        &mut out_raw_ideal,
    )
    .expect("ideal_eos_into");
    for k in 0..16 {
        assert_eq!(out_raw_ideal.res[k].to_bits(), out.res[k].to_bits());
        assert_eq!(out_raw_ideal.d_dlnd[k].to_bits(), out.d_dlnd[k].to_bits());
        assert_eq!(
            out_raw_ideal.d_dln_t[k].to_bits(),
            out.d_dln_t[k].to_bits()
        );
    }

    let mut out2 = EosEvalOutput {
        res: [-4.0; NUM_EOS_BASIC_RESULTS],
        d_dlnd: [-4.0; NUM_EOS_BASIC_RESULTS],
        d_dln_t: [-4.0; NUM_EOS_BASIC_RESULTS],
        d_dxa: vec![[-4.0; 2]; 7],
    };
    let _skip = get_ideal_for_eosdt_into(
        comp.xz, comp.xh, comp.abar, comp.zbar, 1.0e-18, -18.0, 1.0e4, 4.0,
        &xa, &acmi, &a_baryon, &mut out2,
    )
    .expect("get_ideal_for_eosdt_into");
    h.check_res26(
        "IDEAL",
        "ultra_low_rho",
        0,
        &out2.res,
        &out2.d_dlnd,
        &out2.d_dln_t,
    );

    // Upstream ideal.f90 leaves intent(out) ierr uninitialized (#43, #1273);
    // Spyres rejects get_ideal_alfa explicitly. Consume TSV rows and assert Err.
    for (tag, lrho, lt) in [
        ("alfa_pure_ideal", -13.0, 3.0),
        ("alfa_blend", -11.5, 3.5),
        ("alfa_helm", 0.0, 6.0),
    ] {
        let (_, vals) = h.rec("IDEAL", tag, "alfa");
        assert_eq!(vals, [0, 0, 0]);
        assert!(
            get_ideal_alfa(lrho, lt, comp.xz, comp.abar, comp.zbar).is_err()
        );
    }

    let cfg = EosConfig::default();
    let dt_pure =
        eos_dt_get_with_logs(ht, 1.0e-13, -13.0, 1.0e3, 3.0, &cid, &xa, &cfg)
            .expect("eosdt_pure_ideal");
    h.check_res26(
        "IDEAL",
        "eosdt_pure_ideal",
        0,
        &dt_pure.res,
        &dt_pure.d_dlnd,
        &dt_pure.d_dln_t,
    );
    let dt_pure_w = eos_dt_get_from_weights_with_tables(
        ht,
        EosDtTableSet::builtin(),
        CmsTableSet::builtin(),
        comp.xh,
        comp.xz,
        1.0e-13,
        -13.0,
        1.0e3,
        3.0,
        comp.abar,
        comp.zbar,
        &xa,
        &z_int,
        &azion,
        &acmi,
        &a_baryon,
        &cfg,
    )
    .expect("eosdt_from_weights_ideal");
    h.check_res26(
        "IDEAL",
        "eosdt_pure_ideal",
        0,
        &dt_pure_w.res,
        &dt_pure_w.d_dlnd,
        &dt_pure_w.d_dln_t,
    );

    let dt_blend = eos_dt_get_with_logs(
        ht,
        exp10(-11.5),
        -11.5,
        exp10(3.2),
        3.2,
        &cid,
        &xa,
        &cfg,
    )
    .expect("eosdt_ideal_blend");
    h.check_res26(
        "IDEAL",
        "eosdt_ideal_blend",
        0,
        &dt_blend.res,
        &dt_blend.d_dlnd,
        &dt_blend.d_dln_t,
    );

    let poly = [[1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0], [1.0, -1.0]];
    let poly_cw = [[1.0, 1.0], [1.0, -1.0], [-1.0, -1.0], [-1.0, 1.0]];
    let pts = [
        [0.0, 0.0],
        [0.2, 0.3],
        [-0.5, 0.4],
        [-0.5, -0.4],
        [0.5, -0.4],
        [2.0, 0.2],
        [-2.5, 3.0],
        [1.0, -2.5],
        [0.0, 1.0],
    ];
    for (idx, &pt) in pts.iter().enumerate() {
        let k = idx + 1;
        let p_ad = [o1(pt[0], 1.0, 0.0), o1(pt[1], 0.0, 1.0)];
        let cont_ccw = is_contained(&poly, p_ad);
        let d_ad = min_distance_to_polygon(&poly, p_ad);
        h.check_ad1("EOS_BLEND", &format!("ccw_{k}"), "dist_cont", 0, d_ad);
        h.check_r1(
            "EOS_BLEND",
            &format!("ccw_{k}"),
            "contained",
            0,
            if cont_ccw { 1.0 } else { 0.0 },
        );
        let cont_cw = is_contained(&poly_cw, p_ad);
        h.check_r1(
            "EOS_BLEND",
            &format!("cw_{k}"),
            "contained",
            0,
            if cont_cw { 1.0 } else { 0.0 },
        );
    }

    let distinct_quads: BTreeSet<i32> = [
        quadrant([1.0, 1.0]),
        quadrant([-1.0, 1.0]),
        quadrant([-1.0, -1.0]),
        quadrant([1.0, -1.0]),
    ]
    .into_iter()
    .collect();
    assert_eq!(distinct_quads.len(), 4);
    for (idx, &pt) in pts.iter().enumerate() {
        let shifted = poly.map(|v| [v[0] - pt[0], v[1] - pt[1]]);
        let w = winding_number(&shifted);
        h.check_r1(
            "EOS_BLEND",
            &format!("ccw_{}", idx + 1),
            "contained",
            0,
            if w != 0 { 1.0 } else { 0.0 },
        );
    }
    let seg_mid = min_distance_from_point_to_line_segment(
        [-1.0, 1.0],
        [1.0, 1.0],
        [o1(pts[1][0], 1.0, 0.0), o1(pts[1][1], 0.0, 1.0)],
    );
    h.check_ad1("EOS_BLEND", "ccw_2", "dist_cont", 0, seg_mid);
    let seg_corner = min_distance_from_point_to_line_segment(
        [1.0, 1.0],
        [-1.0, 1.0],
        [o1(pts[6][0], 1.0, 0.0), o1(pts[6][1], 0.0, 1.0)],
    );
    h.check_ad1("EOS_BLEND", "ccw_7", "dist_cont", 0, seg_corner);

    let poly_tri_ccw = [[1.0, 1.0], [-2.0, -1.0], [1.0, -2.0]];
    let poly_tri_cw = [[1.0, 1.0], [1.0, -2.0], [-2.0, -1.0]];
    let p_origin = [o1(0.0, 1.0, 0.0), o1(0.0, 0.0, 1.0)];
    let w_ccw = winding_number(&poly_tri_ccw);
    let w_cw = winding_number(&poly_tri_cw);
    assert_eq!(w_ccw, -w_cw);
    h.check_r1(
        "EOS_BLEND",
        "tri_ccw_0",
        "contained",
        0,
        if w_ccw != 0 { 1.0 } else { 0.0 },
    );
    h.check_r1(
        "EOS_BLEND",
        "tri_cw_0",
        "contained",
        0,
        if w_cw != 0 { 1.0 } else { 0.0 },
    );

    // S1: real Get_Skye_alfa bounds & non-axis-aligned oblique triangle inside blend band.
    let abar_s = 13.71_f64;
    let zbar_s = 6.83_f64;
    let skye_w = 0.1_f64;
    let t_ion_l =
        f64::max(7.3, spyres_math::log10(1.0e5 * (zbar_s * zbar_s))) + skye_w;
    let rho_ion_l = f64::max(
        2.3,
        spyres_math::log10(((abar_s * zbar_s) * zbar_s) * zbar_s),
    ) + skye_w;
    let rad_log_s =
        spyres_math::log10(abar_s * MP * CRAD / (3.0 * KERG * (zbar_s + 1.0)))
            - 6.0;
    let skye_bounds: [[f64; 2]; 8] = [
        [ht.logdlo, 8.3],
        [ht.logdlo, t_ion_l],
        [rho_ion_l, t_ion_l],
        [rho_ion_l, ht.logtlo],
        [ht.logdhi, ht.logtlo],
        [ht.logdhi, ht.logthi],
        [3.0 * ht.logthi + rad_log_s, ht.logthi],
        [3.0 * 8.3 + rad_log_s, 8.3],
    ];
    #[allow(clippy::manual_midpoint)]
    let skye_pts = [
        [
            0.5 * (skye_bounds[6][0] + skye_bounds[7][0]) + 0.037,
            0.5 * (skye_bounds[6][1] + skye_bounds[7][1]) - 0.019,
        ],
        [
            0.5 * (skye_bounds[6][0] + skye_bounds[7][0]) - 0.041,
            0.5 * (skye_bounds[6][1] + skye_bounds[7][1]) + 0.023,
        ],
        [
            0.37 * skye_bounds[1][0] + 0.63 * skye_bounds[2][0],
            t_ion_l - 0.031,
        ],
        [rho_ion_l + 0.027, 0.41 * t_ion_l + 0.59 * ht.logtlo],
    ];
    for (idx, &pt) in skye_pts.iter().enumerate() {
        let p_ad = [o1(pt[0], 1.0, 0.0), o1(pt[1], 0.0, 1.0)];
        let cont = is_contained(&skye_bounds, p_ad);
        let dist = min_distance_to_polygon(&skye_bounds, p_ad);
        let tag = format!("skye_{}", idx + 1);
        h.check_ad1("EOS_BLEND", &tag, "dist_cont", 0, dist);
        h.check_r1(
            "EOS_BLEND",
            &tag,
            "contained",
            0,
            if cont { 1.0 } else { 0.0 },
        );
    }
    let seg_e78 = min_distance_from_point_to_line_segment(
        skye_bounds[6],
        skye_bounds[7],
        [o1(skye_pts[0][0], 1.0, 0.0), o1(skye_pts[0][1], 0.0, 1.0)],
    );
    h.check_ad1("EOS_BLEND", "skye_1", "dist_cont", 0, seg_e78);

    let poly_obl = [[-1.37, 0.83], [2.19, -1.71], [-0.43, -2.11]];
    let obl_pts = [[0.31, -0.27], [0.37, -0.49]];
    for (idx, &pt) in obl_pts.iter().enumerate() {
        let p_ad = [o1(pt[0], 1.0, 0.0), o1(pt[1], 0.0, 1.0)];
        let cont = is_contained(&poly_obl, p_ad);
        let dist = min_distance_to_polygon(&poly_obl, p_ad);
        let tag = format!("obl_{}", idx + 1);
        h.check_ad1("EOS_BLEND", &tag, "dist_cont", 0, dist);
        h.check_r1(
            "EOS_BLEND",
            &tag,
            "contained",
            0,
            if cont { 1.0 } else { 0.0 },
        );
    }
    let seg_obl = min_distance_from_point_to_line_segment(
        poly_obl[0],
        poly_obl[1],
        [o1(obl_pts[0][0], 1.0, 0.0), o1(obl_pts[0][1], 0.0, 1.0)],
    );
    h.check_ad1("EOS_BLEND", "obl_1", "dist_cont", 0, seg_obl);
    let _ = p_origin;

    let mut r1v = [0.0_f64; NUM_EOS_BASIC_RESULTS];
    let mut d1v = [0.0_f64; NUM_EOS_BASIC_RESULTS];
    let mut t1v = [0.0_f64; NUM_EOS_BASIC_RESULTS];
    let mut r2v = [0.0_f64; NUM_EOS_BASIC_RESULTS];
    let mut d2v = [0.0_f64; NUM_EOS_BASIC_RESULTS];
    let mut t2v = [0.0_f64; NUM_EOS_BASIC_RESULTS];
    for k in 0..NUM_EOS_BASIC_RESULTS {
        let kf = (k + 1) as f64;
        r1v[k] = 1.0 + 0.1 * kf;
        d1v[k] = 0.05 * kf;
        t1v[k] = -0.03 * kf;
        r2v[k] = 2.0 - 0.07 * kf;
        d2v[k] = -0.02 * kf;
        t2v[k] = 0.09 * kf;
    }
    let x1v = vec![[0.25_f64; NUM_EOS_BASIC_RESULTS]; 7];
    let x2v = vec![[-0.75_f64; NUM_EOS_BASIC_RESULTS]; 7];
    for (tag, lin) in [("do_blend_quintic", false), ("do_blend_linear", true)] {
        let (res, dlnd, dlnt, ddxa) = do_blend_full_dxa(
            0.37, 0.15, -0.22, lin, &r1v, &d1v, &t1v, &x1v, &r2v, &d2v, &t2v,
            &x2v,
        );
        h.check_res26("EOS_BLEND", tag, 0, &res, &dlnd, &dlnt);
        for (sp, dxa_sp) in ddxa.iter().enumerate() {
            for k in (0..24).step_by(3) {
                let fld = format!("dxa_s{}_c{:02}", sp + 1, k + 1);
                h.check_r3(
                    "EOS_BLEND",
                    tag,
                    &fld,
                    0,
                    [dxa_sp[k], dxa_sp[k + 1], dxa_sp[k + 2]],
                );
            }
            let fld = format!("dxa_s{}_c25", sp + 1);
            h.check_r3(
                "EOS_BLEND",
                tag,
                &fld,
                0,
                [dxa_sp[24], dxa_sp[25], 0.0],
            );
        }
    }
    let b1 = EosEvalOutput {
        res: r2v,
        d_dlnd: d2v,
        d_dln_t: t2v,
        d_dxa: vec![[-0.75; 2]; 7],
    };
    let b2 = EosEvalOutput {
        res: r1v,
        d_dlnd: d1v,
        d_dln_t: t1v,
        d_dxa: vec![[0.25; 2]; 7],
    };
    let comb = combine_two_eos_components(0.37, 0.15, -0.22, false, &b1, &b2);
    h.check_res26(
        "EOS_BLEND",
        "do_blend_quintic",
        0,
        &comb.res,
        &comb.d_dlnd,
        &comb.d_dln_t,
    );
    for (sp, dxa_sp) in comb.d_dxa.iter().enumerate() {
        let (exp_ierr, exp) = h.rec(
            "EOS_BLEND",
            "do_blend_quintic",
            &format!("dxa_s{}_c01", sp + 1),
        );
        assert_eq!(exp_ierr, 0);
        assert_eq!(dxa_sp[0].to_bits(), exp[0]);
        assert_eq!(dxa_sp[1].to_bits(), exp[1]);
    }
}

fn run_cms(h: &mut OracleHarness) {
    let mut cms_loaded = [true; CMS_NUM_XS];
    eos_cms_init(&mut cms_loaded);
    assert_eq!(cms_loaded, [false; CMS_NUM_XS]);
    let cat = NuclideCatalog::builtin();
    let ht = HelmTable::builtin().expect("HelmTable");
    let cms_tables = CmsTableSet::builtin();
    let cms_cfg = CmsConfig::default();

    let pts = [
        [-10.0, 1.0],
        [-7.5, 2.2],
        [-5.0, 3.5],
        [-1.0, 5.5],
        [1.0, 7.2],
        [3.0, 8.5],
        [6.0, 7.0],
        [12.0, 5.0],
        [-4.0, 6.0],
        [4.5, 2.5],
    ];
    for (idx, &[lr, lt]) in pts.iter().enumerate() {
        let cid = format!("alfa_{:02}", idx + 1);
        let (a, dat, dar) = get_cms_alfa(&cms_cfg, lr, lt, 0.0);
        h.check_r3("CMS", &cid, "alfa", 0, [a, dat, dar]);
    }

    let cms_act = CmsConfig {
        logt_min_for_any_cms: 2.0,
        logt_min_for_all_cms: 2.5,
        logt_max_for_all_cms: 6.5,
        logt_max_for_any_cms: 7.0,
        logrho_min_for_any_cms: -8.0,
        logrho_min_for_all_cms: -7.5,
        logrho_max_for_all_cms: 3.0,
        logrho_max_for_any_cms: 3.5,
        logq_min_for_any_cms: -12.0,
        logq_min_for_all_cms: -11.0,
        logq_max_for_all_cms: 4.0,
        logq_max_for_any_cms: 5.0,
        ..cms_cfg
    };
    let act_pts = [
        [-2.0, 1.5],
        [-2.0, 2.25],
        [-2.0, 4.0],
        [-2.0, 6.75],
        [-2.0, 7.5],
        [-8.5, 4.0],
        [-7.75, 4.0],
        [3.25, 4.0],
        [4.0, 4.0],
    ];
    for (idx, &[lr, lt]) in act_pts.iter().enumerate() {
        let cid = format!("alfa_act_{}", idx + 1);
        let (a, dat, dar) = get_cms_alfa(&cms_act, lr, lt, 0.0);
        h.check_r3("CMS", &cid, "alfa", 0, [a, dat, dar]);
    }
    for (tag, lr, lt) in [
        ("alfa_act_qlo", -19.0, 2.5),
        ("alfa_act_qls", -11.5, 6.0),
        ("alfa_act_qhi", -1.0, 2.8),
        ("alfa_act_qout", 0.0, 2.5),
    ] {
        let (a, dat, dar) = get_cms_alfa(&cms_act, lr, lt, 0.0);
        h.check_r3("CMS", tag, "alfa", 0, [a, dat, dar]);
    }

    let tbl0 = cms_tables.get_table(1).expect("CMS table 1");
    let (r1, dt1, dd1) =
        eval_cms_fixed_x(&tbl0, -1.0, 5.0).expect("fixed_ix1_nom");
    h.check_res26("CMS", "fixed_ix1_nom", 0, &r1, &dd1, &dt1);

    let (rlo, dtlo, ddlo) =
        eval_cms_fixed_x(&tbl0, -20.0, 1.0).expect("fixed_ix1_lo");
    h.check_r3(
        "CMS",
        "fixed_ix1_lo",
        "ch1",
        0,
        [rlo[I_LN_PGAS], ddlo[I_LN_PGAS], dtlo[I_LN_PGAS]],
    );

    let tbllast = cms_tables.get_table(11).expect("CMS table 11");
    let (rlast, dtlast, ddlast) =
        eval_cms_fixed_x(&tbllast, 2.0, 6.0).expect("fixed_ixlast_nom");
    h.check_res26("CMS", "fixed_ixlast_nom", 0, &rlast, &ddlast, &dtlast);

    h.check_r3(
        "CMS",
        "table_x1",
        "meta",
        0,
        [tbl0.log_rho_min, tbl0.log_t_min, tbl0.delta_log_rho],
    );

    let (cid2, z_int2, _azion2, _acmi2, _a2) = make_hhe_sp(&cat);
    let xa2 = [0.7, 0.3];
    let comp2 = get_composition_info(&cat, &cid2, &xa2, false).expect("comp2");

    let mut res_rad = [0.0_f64; NUM_EOS_BASIC_RESULTS];
    let mut dd_rad = [0.0_f64; NUM_EOS_BASIC_RESULTS];
    let mut dt_rad = [0.0_f64; NUM_EOS_BASIC_RESULTS];
    include_cms_radiation(10.0, 3.33e7, &mut res_rad, &mut dd_rad, &mut dt_rad);
    h.check_res26("CMS", "inc_rad_only", 0, &res_rad, &dd_rad, &dt_rad);

    let mut res_hhe = [0.0_f64; NUM_EOS_BASIC_RESULTS];
    let mut dd_hhe = [0.0_f64; NUM_EOS_BASIC_RESULTS];
    let mut dt_hhe = [0.0_f64; NUM_EOS_BASIC_RESULTS];
    let mut dxa_hhe = vec![[0.0_f64; NUM_EOS_BASIC_RESULTS]; 2];
    get_cms_for_eosdt_full_dxa(
        cms_tables,
        &cms_cfg,
        comp2.xh,
        10.0,
        1.0,
        1.0e5,
        5.0,
        &z_int2,
        &mut res_hhe,
        &mut dd_hhe,
        &mut dt_hhe,
        &mut dxa_hhe,
    )
    .expect("for_eosdt_hhe");
    h.check_res26("CMS", "for_eosdt_hhe", 0, &res_hhe, &dd_hhe, &dt_hhe);

    let cfg_lin = EosConfig {
        use_cms: true,
        ..EosConfig::default()
    };
    let _ = cfg_lin;
    // CMS table X-interpolation is controlled via eosDT_use_linear_interp_for_X in Fortran;
    // get_CMS_for_eosdt uses linear vs cubic depending on eosDT_use_linear_interp_for_X or CmsConfig.
    let cfg_cms_lin = CmsConfig {
        cubic_in_x: false,
        ..cms_cfg
    };
    let mut res_lin = [0.0_f64; NUM_EOS_BASIC_RESULTS];
    let mut dd_lin = [0.0_f64; NUM_EOS_BASIC_RESULTS];
    let mut dt_lin = [0.0_f64; NUM_EOS_BASIC_RESULTS];
    let mut dxa_lin = vec![[0.0_f64; NUM_EOS_BASIC_RESULTS]; 2];
    get_cms_for_eosdt_full_dxa(
        cms_tables,
        &cfg_cms_lin,
        comp2.xh,
        10.0,
        1.0,
        1.0e5,
        5.0,
        &z_int2,
        &mut res_lin,
        &mut dd_lin,
        &mut dt_lin,
        &mut dxa_lin,
    )
    .expect("for_eosdt_linearX");
    h.check_res26("CMS", "for_eosdt_linearX", 0, &res_lin, &dd_lin, &dt_lin);

    let cfg_cms_fixed = CmsConfig {
        use_fixed_composition: true,
        fixed_composition_index: 4,
        include_radiation: false,
        ..cms_cfg
    };
    res_lin.fill(0.0);
    dd_lin.fill(0.0);
    dt_lin.fill(0.0);
    dxa_lin.fill([0.0; NUM_EOS_BASIC_RESULTS]);
    get_cms_for_eosdt_full_dxa(
        cms_tables,
        &cfg_cms_fixed,
        comp2.xh,
        10.0,
        1.0,
        1.0e5,
        5.0,
        &z_int2,
        &mut res_lin,
        &mut dd_lin,
        &mut dt_lin,
        &mut dxa_lin,
    )
    .expect("for_eosdt_fixed_norad");
    h.check_res26(
        "CMS",
        "for_eosdt_fixed_norad",
        0,
        &res_lin,
        &dd_lin,
        &dt_lin,
    );

    let dt_cms =
        eos_dt_get_with_logs(ht, 10.0, 1.0, 1.0e5, 5.0, &cid2, &xa2, &cfg_lin)
            .expect("eosdt_pure_cms");
    h.check_res26(
        "CMS",
        "eosdt_pure_cms",
        0,
        &dt_cms.res,
        &dt_cms.d_dlnd,
        &dt_cms.d_dln_t,
    );

    let dt_cms_blend =
        eos_dt_get_with_logs(ht, 1.0e4, 4.0, 1.0e7, 7.0, &cid2, &xa2, &cfg_lin)
            .expect("eosdt_cms_helm_blend");
    h.check_res26(
        "CMS",
        "eosdt_cms_helm_blend",
        0,
        &dt_cms_blend.res,
        &dt_cms_blend.d_dlnd,
        &dt_cms_blend.d_dln_t,
    );
}

fn run_pc(h: &mut OracleHarness) {
    let ay3 = [0.5, 0.49, 0.01];
    let az3 = [6.0, 8.0, 10.0];
    let am3 = [12.0, 16.0, 20.0];
    let rho = o1(1.0e6, 0.0, 1.0);
    let t_liq = o1(1.0e8 * 1.0e-6 / 0.315_774_6, 1.0, 0.0);
    let ml = melange9(&ay3, &az3, &am3, rho, t_liq, 175.0, 210.0)
        .expect("melange_liq");
    h.check_ad1("PC_CORE", "melange_liq", "pnkt", 0, ml.p_nkt);
    h.check_ad1("PC_CORE", "melange_liq", "unkt", 0, ml.u_nkt);
    h.check_ad1("PC_CORE", "melange_liq", "snk", 0, ml.s_nk);
    h.check_ad1("PC_CORE", "melange_liq", "chir", 0, ml.chir);
    h.check_ad1("PC_CORE", "melange_liq", "chit", 0, ml.chit);

    let t_sol = o1(1.0e6 * 1.0e-6 / 0.315_774_6, 1.0, 0.0);
    let ms = melange9(&ay3, &az3, &am3, rho, t_sol, 175.0, 210.0)
        .expect("melange_sol");
    h.check_ad1("PC_CORE", "melange_sol", "pnkt", 0, ms.p_nkt);
    h.check_ad1("PC_CORE", "melange_sol", "cv", 0, ms.cv);

    let rs = o1(0.05, 0.0, 1.0);
    let g_liq = o1(15.0, 1.0, 0.0);
    let (e1_l, e2_l) = eosfi8(0, 12.0, 6.0, rs, g_liq).expect("eosfi8_liq");
    h.check_ad1("PC_CORE", "eosfi8_liq", "fc1", 0, e1_l.f);
    h.check_ad1("PC_CORE", "eosfi8_liq", "fc2", 0, e2_l.f);

    let g_sol = o1(220.0, 1.0, 0.0);
    let (e1_s, e2_s) = eosfi8(1, 12.0, 6.0, rs, g_sol).expect("eosfi8_sol");
    h.check_ad1("PC_CORE", "eosfi8_sol", "fc1", 0, e1_s.f);
    h.check_ad1("PC_CORE", "eosfi8_sol", "sc2", 0, e2_s.s);

    let ah = anharm8(g_sol, o1(1.2, 1.0, 0.0));
    h.check_ad1("PC_CORE", "anharm8", "fah", 0, ah.f);
    h.check_ad1("PC_CORE", "anharm8", "cvah", 0, ah.cv);

    let ch = chemfit(o1(1.0e4, 0.0, 1.0), o1(50.0, 1.0, 0.0));
    h.check_ad1("PC_CORE", "chemfit", "chi", 0, ch);

    let t_b = o1(1.0e-3, 1.0, 0.0);
    let c_sm = o1(-2.0, 0.0, 1.0);
    h.check_ad1("PC_CORE", "blin9_small", "w0", 0, blin9(t_b, c_sm).w0.w);
    h.check_ad1("PC_CORE", "blin9a_dir", "w2", 0, blin9a(t_b, c_sm).w2.w);
    h.check_ad1(
        "PC_CORE",
        "blin9_mid",
        "w0",
        0,
        blin9(t_b, o1(5.0, 0.0, 1.0)).w0.w,
    );
    h.check_ad1(
        "PC_CORE",
        "blin9_large_nr",
        "w0",
        0,
        blin9(t_b, o1(50.0, 0.0, 1.0)).w0.w,
    );
    h.check_ad1(
        "PC_CORE",
        "blin9c_rel",
        "w0",
        0,
        blin9c(o1(0.1, 1.0, 0.0), o1(50.0, 0.0, 1.0)).w0.w,
    );

    let t_el = o1(1.0e-2, 1.0, 0.0);
    h.check_ad1(
        "PC_CORE",
        "elect11_lo",
        "pe",
        0,
        elect11(t_el, o1(2.0, 0.0, 1.0)).pe_id,
    );
    h.check_ad1(
        "PC_CORE",
        "elect11a_dir",
        "fe",
        0,
        elect11a(t_el, o1(2.0, 0.0, 1.0)).fe_id,
    );
    h.check_ad1(
        "PC_CORE",
        "elect11_mid",
        "dens",
        0,
        elect11(t_el, o1(28.0, 0.0, 1.0)).dens,
    );
    h.check_ad1(
        "PC_CORE",
        "elect11_hi",
        "dens",
        0,
        elect11(t_el, o1(100.0, 0.0, 1.0)).dens,
    );
    let sm = sommerf(t_el, o1(100.0, 0.0, 1.0)).expect("sommerf");
    h.check_ad1("PC_CORE", "sommerf_dir", "w0", 0, sm.w0.w);
    let sm_small = sommerf(o1(1.0e-10, 1.0, 0.0), o1(1.0, 0.0, 1.0))
        .expect("sommerf_small_x0");
    h.check_ad1("PC_CORE", "sommerf_small_x0", "w0", 0, sm_small.w0.w);

    let fit_in = get_fition9(1.0).expect("fition9_in").expect("some");
    h.check_r3(
        "PC_SUP",
        "fition9_in",
        "f_df_u",
        0,
        [fit_in.vals[0], fit_in.d_dlngami[0], fit_in.vals[1]],
    );
    let fit_lo = get_fition9(1.0e-5).expect("fition9_lo").is_none();
    h.check_r1(
        "PC_SUP",
        "fition9_lo",
        "skip",
        0,
        if fit_lo { 1.0 } else { 0.0 },
    );
    let fit_hi = get_fition9(1.0e8).expect("fition9_hi").is_none();
    h.check_r1(
        "PC_SUP",
        "fition9_hi",
        "skip",
        0,
        if fit_hi { 1.0 } else { 0.0 },
    );

    let fscr_in = get_fscrliq8(6, 0.1, 1.0).expect("fscr8_in").expect("some");
    h.check_r3(
        "PC_SUP",
        "fscr8_in",
        "f_dr_dg",
        0,
        [
            fscr_in.fval[0],
            fscr_in.df_dln_rs[0],
            fscr_in.df_dln_game[0],
        ],
    );
    let fscr_out = get_fscrliq8(6, 1.0e5, 1.0).expect("fscr8_out").is_none();
    h.check_r1(
        "PC_SUP",
        "fscr8_out",
        "skip",
        0,
        if fscr_out { 1.0 } else { 0.0 },
    );

    let cat = NuclideCatalog::builtin();
    let ht = HelmTable::builtin().expect("HelmTable");
    let (cid, _z_int, azion, acmi, _a_baryon) = make_7sp(&cat);
    let xa7 = [0.0, 0.02, 0.49, 0.0, 0.49, 0.0, 0.0];
    let comp = get_composition_info(&cat, &cid, &xa7, false).expect("comp");

    let cfg = EosConfig {
        use_pc: true,
        ..EosConfig::default()
    };

    for (tag, lr, lt) in [
        ("alfa_gam_helm", 0.0, 7.0),
        ("alfa_gam_pc", 6.0, 6.5),
        ("alfa_gam_blend_ge", 6.0, 8.2),
        ("alfa_gam_blend_rho", 3.0, 6.0),
        ("alfa_gam_blend_t_rho", 2.9, 7.8),
    ] {
        let (a, dat, dar) = get_pc_alfa(&cfg.pc, lr, lt, comp.abar, comp.zbar);
        h.check_r3("PC_HI", tag, "alfa", 0, [a, dat, dar]);
    }

    let mut pc_t = cfg.pc;
    pc_t.pc_use_gamma_limit_instead_of_t = false;
    for (tag, lr, lt) in [
        ("alfa_t_helm", 0.0, 7.0),
        ("alfa_t_pc", 6.0, 6.0),
        ("alfa_t_blend_t", 6.0, 8.2),
        ("alfa_t_blend_rho", 3.0, 6.0),
    ] {
        let (a, dat, dar) = get_pc_alfa(&pc_t, lr, lt, comp.abar, comp.zbar);
        h.check_r3("PC_HI", tag, "alfa", 0, [a, dat, dar]);
    }

    let mut res = [0.0_f64; NUM_EOS_BASIC_RESULTS];
    let mut dlnd = [0.0_f64; NUM_EOS_BASIC_RESULTS];
    let mut dlnt = [0.0_f64; NUM_EOS_BASIC_RESULTS];
    let mut ddxa = vec![[0.0_f64; NUM_EOS_BASIC_RESULTS]; 7];
    get_pc_results_into(
        &cfg.pc, 1.0e6, 1.0e8, comp.abar, comp.zbar, &xa7, &azion, &acmi,
        &mut res, &mut dlnt, &mut dlnd, &mut ddxa,
    )
    .expect("results_liq");
    h.check_res26("PC_HI", "results_liq", 0, &res, &dlnd, &dlnt);

    let mut ay7 = [0.0_f64; 7];
    for j in 0..7 {
        if xa7[j] >= cfg.pc.mass_fraction_limit_for_pc {
            ay7[j] = xa7[j] / acmi[j];
        }
    }
    let mut res_do1 = [0.0_f64; NUM_EOS_BASIC_RESULTS];
    let mut dlnd_do1 = [0.0_f64; NUM_EOS_BASIC_RESULTS];
    let mut dlnt_do1 = [0.0_f64; NUM_EOS_BASIC_RESULTS];
    do1_into(
        &cfg.pc,
        1.0e6,
        1.0e8,
        comp.abar,
        comp.zbar,
        &mut ay7,
        &azion,
        &acmi,
        &mut res_do1,
        &mut dlnt_do1,
        &mut dlnd_do1,
    )
    .expect("do1_into");
    h.check_res26("PC_HI", "results_liq", 0, &res_do1, &dlnd_do1, &dlnt_do1);

    res.fill(0.0);
    dlnd.fill(0.0);
    dlnt.fill(0.0);
    ddxa.fill([0.0; NUM_EOS_BASIC_RESULTS]);
    get_pc_results_into(
        &cfg.pc, 1.0e6, 1.2e6, comp.abar, comp.zbar, &xa7, &azion, &acmi,
        &mut res, &mut dlnt, &mut dlnd, &mut ddxa,
    )
    .expect("results_melt_blend");
    h.check_res26("PC_HI", "results_melt_blend", 0, &res, &dlnd, &dlnt);

    let mut pc_norad = cfg.pc;
    pc_norad.include_radiation = false;
    res.fill(0.0);
    dlnd.fill(0.0);
    dlnt.fill(0.0);
    ddxa.fill([0.0; NUM_EOS_BASIC_RESULTS]);
    let _skip = get_pc_for_eosdt_into(
        &pc_norad, 1.0e7, 5.0e5, comp.abar, comp.zbar, &xa7, &azion, &acmi,
        &mut res, &mut dlnt, &mut dlnd, &mut ddxa,
    )
    .expect("for_eosdt_sol_norad");
    h.check_res26("PC_HI", "for_eosdt_sol_norad", 0, &res, &dlnd, &dlnt);

    let dt_pc =
        eos_dt_get_with_logs(ht, 1.0e6, 6.0, 1.0e7, 7.0, &cid, &xa7, &cfg)
            .expect("eosdt_pure_pc");
    h.check_res26(
        "PC_HI",
        "eosdt_pure_pc",
        0,
        &dt_pc.res,
        &dt_pc.d_dlnd,
        &dt_pc.d_dln_t,
    );
}

fn run_skye(h: &mut OracleHarness) {
    let t_ad = o3(1.0e7, 1.0, 0.0);
    let d_ad = o3(1.0e4, 0.0, 1.0);

    h.check_ad3(
        "SKYE_LIQ",
        "classical_ocp",
        "f",
        0,
        classical_ocp_liquid_free_energy(o3(15.0, 1.0, 0.0)),
    );
    h.check_ad3(
        "SKYE_LIQ",
        "quantum_ocp",
        "f",
        0,
        quantum_ocp_liquid_free_energy_correction(o3(2.5, 1.0, 0.0)),
    );
    h.check_ad3(
        "SKYE_LIQ",
        "mix_co",
        "f",
        0,
        liquid_mixing_rule_correction(
            o3(0.05, 0.0, 1.0),
            o3(2.0, 1.0, 0.0),
            7.0,
            50.0,
            134.8199,
            25.9073,
            163.65,
        ),
    );
    h.check_ad3(
        "SKYE_LIQ",
        "mix_tiny_rs",
        "f",
        0,
        liquid_mixing_rule_correction(
            o3(1.0e-12, 0.0, 1.0),
            o3(0.5, 1.0, 0.0),
            1.5,
            2.5,
            3.328,
            2.087,
            0.0,
        ),
    );
    h.check_ad3(
        "SKYE_LIQ",
        "mix_z0",
        "f",
        0,
        liquid_mixing_rule_correction(
            o3(0.05, 0.0, 1.0),
            o3(2.0, 1.0, 0.0),
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ),
    );
    h.check_ad3(
        "SKYE_LIQ",
        "mix_d1_c12",
        "f",
        0,
        liquid_mixing_rule_correction(
            o3(0.05, 0.0, 1.0),
            o3(2.0, 1.0, 0.0),
            6.0,
            36.0,
            pow(6.0, 2.5),
            pow(6.0, 5.0 / 3.0),
            6.0 * pow(7.0, 1.5),
        ),
    );
    h.check_ad3(
        "SKYE_LIQ",
        "mix_case_con",
        "f",
        0,
        liquid_mixing_rule_correction(
            o3(0.073, 0.0, 1.0),
            o3(3.17, 1.0, 0.0),
            8.98,
            82.44,
            251.508_539_178_918_23,
            39.286_530_467_652_18,
            293.321_104_400_536_74,
        ),
    );
    h.check_ad3(
        "SKYE_LIQ",
        "mix_case_he_co",
        "f",
        0,
        liquid_mixing_rule_correction(
            o3(0.19, 0.0, 1.0),
            o3(1.43, 1.0, 0.0),
            6.42,
            44.28,
            117.992_612_240_984_53,
            23.145_146_322_143_844,
            144.048_792_466_250_6,
        ),
    );

    let g_ad = o3(200.0, 0.0, 1.0);
    h.check_ad3(
        "SKYE_SOL",
        "harm_tiny_tpt",
        "f",
        0,
        ocp_solid_harmonic_free_energy(g_ad, o3(1.0e-7, 1.0, 0.0)),
    );
    h.check_ad3(
        "SKYE_SOL",
        "harm_mid_tpt",
        "f",
        0,
        ocp_solid_harmonic_free_energy(g_ad, o3(0.5, 1.0, 0.0)),
    );
    h.check_ad3(
        "SKYE_SOL",
        "harm_huge_tpt",
        "f",
        0,
        ocp_solid_harmonic_free_energy(g_ad, o3(2.0e5, 1.0, 0.0)),
    );
    h.check_ad3(
        "SKYE_SOL",
        "anharm",
        "f",
        0,
        ocp_solid_anharmonic_free_energy(g_ad, o3(1.2, 1.0, 0.0)),
    );
    h.check_r3(
        "SKYE_SOL",
        "deltaG_funcs",
        "ogata_pc",
        0,
        [delta_g_ogata93(0.4, 1.333), delta_g_pc13(0.4, 1.333), 0.0],
    );

    let ay2 = [0.5, 0.5];
    let az2_co = [6.0, 8.0];
    h.check_ad3(
        "SKYE_SOL",
        "solid_mix_ogata",
        "f",
        0,
        solid_mixing_rule_correction(
            SkyeSolidMixingRule::Ogata,
            &ay2,
            &az2_co,
            o3(15.0, 1.0, 0.0),
        ),
    );
    let az2_z0 = [0.0, 6.0];
    h.check_ad3(
        "SKYE_SOL",
        "solid_mix_with_z0",
        "f",
        0,
        solid_mixing_rule_correction(
            SkyeSolidMixingRule::Pc,
            &ay2,
            &az2_z0,
            o3(15.0, 1.0, 0.0),
        ),
    );

    let acmi2 = [12.0, 15.9949];
    let fion_ad = compute_f_ideal_ion(t_ad, d_ad, 14.0, &acmi2, &ay2);
    h.check_ad3("SKYE_IDEAL", "f_ideal_ion", "f", 0, fion_ad);
    let xne_ad = compute_xne(d_ad, 1.0 / 14.0, 7.0);
    h.check_ad3("SKYE_IDEAL", "compute_xne", "xne", 0, xne_ad);

    let ht = HelmTable::builtin().expect("HelmTable");
    let (fele_ad, eta_ad, _xne_tbl) = ht.compute_ideal_ele(
        t_ad.val,
        d_ad.val,
        7.0 / 14.0 * d_ad.val,
        spyres_math::log10(t_ad.val),
        spyres_math::log10(d_ad.val),
        7.0,
        1.0 / 14.0,
        7.0 / 14.0,
    );
    // Upstream skye_ideal.f90:86,194 leaves intent(out) ierr unassigned (RULES §1.4 UB).
    h.check_ad3_undef_ierr("SKYE_IDEAL", "ideal_ele", "f", fele_ad);
    h.check_ad3_undef_ierr("SKYE_IDEAL", "ideal_ele", "eta", eta_ad);

    let f_tot = fion_ad + fele_ad + compute_f_rad(t_ad, d_ad);
    let (s_ad, e_ad, p_ad) = thermodynamics_from_free_energy(f_tot, t_ad, d_ad);
    h.check_ad3("SKYE_THERM", "from_f", "s", 0, s_ad);
    h.check_ad3("SKYE_THERM", "from_f", "e", 0, e_ad);
    h.check_ad3("SKYE_THERM", "from_f", "p", 0, p_ad);

    let der = compute_derived_quantities(t_ad, d_ad, s_ad, e_ad, p_ad);
    h.check_ad3("SKYE_THERM", "derived", "gam1", 0, der.gam1);
    h.check_ad3("SKYE_THERM", "derived", "cs", 0, der.cs);

    let am2 = [12.0, 16.0];
    let ni = nonideal_corrections(
        &ay2,
        &az2_co,
        &am2,
        150.0,
        200.0,
        SkyeSolidMixingRule::Ogata,
        o3(1.0e7, 0.0, 1.0),
        o3(2.0e6, 1.0, 0.0),
        o3(3.0e30, 0.0, 0.5 * 6.022e23),
        14.0,
    )
    .expect("solid_ogata");
    h.check_ad3("SKYE_NONID", "solid_ogata", "df", 0, ni.df);
    h.check_ad3("SKYE_NONID", "solid_ogata", "phase", 0, ni.phase);

    let cat = NuclideCatalog::builtin();
    let (cid_co, z_co, _az_co, acmi_co, a_co) = make_co_sp(&cat);
    let xa_co = [0.5, 0.5];
    let comp_co =
        get_composition_info(&cat, &cid_co, &xa_co, false).expect("comp_co");
    let cfg = EosConfig::default();

    let mut out1 = EosEvalOutput::zeros(2);
    get_skye_eos_results_into(
        &cfg.skye,
        ht,
        5.0e6,
        1.0e6,
        comp_co.abar,
        comp_co.zbar,
        &xa_co,
        &z_co,
        &acmi_co,
        &a_co,
        &mut out1,
    )
    .expect("results_melt_pc");
    h.check_res26(
        "SKYE_HI",
        "results_melt_pc",
        0,
        &out1.res,
        &out1.d_dlnd,
        &out1.d_dln_t,
    );

    let mut out1_raw = EosEvalOutput::zeros(2);
    skye_eos_into(
        &cfg.skye,
        ht,
        5.0e6,
        1.0e6,
        comp_co.abar,
        comp_co.zbar,
        &xa_co,
        &z_co,
        &acmi_co,
        &a_co,
        &mut out1_raw,
    )
    .expect("skye_eos_into");
    for k in 0..16 {
        assert_eq!(out1_raw.res[k].to_bits(), out1.res[k].to_bits());
    }
    h.check_r3(
        "SKYE_HI",
        "results_melt_pc",
        "ch01",
        0,
        [out1_raw.res[0], out1_raw.d_dlnd[0], out1_raw.d_dln_t[0]],
    );

    let mut skye_og = cfg.skye;
    skye_og.skye_solid_mixing_rule = SkyeSolidMixingRule::Ogata;
    skye_og.skye_use_ion_offsets = false;
    let mut out2 = EosEvalOutput::zeros(2);
    let _skip = get_skye_for_eosdt_into(
        &skye_og,
        ht,
        2.0e6,
        1.0e7,
        comp_co.abar,
        comp_co.zbar,
        &xa_co,
        &z_co,
        &acmi_co,
        &a_co,
        &mut out2,
    )
    .expect("for_eosdt_sol_ogata_nooff");
    h.check_res26(
        "SKYE_HI",
        "for_eosdt_sol_ogata_nooff",
        0,
        &out2.res,
        &out2.d_dlnd,
        &out2.d_dln_t,
    );
}

fn run_eosdt_and_tables(h: &mut OracleHarness) {
    let cat = NuclideCatalog::builtin();
    let ht = HelmTable::builtin().expect("HelmTable");
    let dt_tables = EosDtTableSet::builtin();
    let (cid, z_int, azion, acmi, a_baryon) = make_7sp(&cat);
    let xa7 = [0.70, 0.28, 0.01, 0.002, 0.005, 0.002, 0.001];
    let comp = get_composition_info(&cat, &cid, &xa7, false).expect("comp");
    let cfg = EosConfig::default();

    for (k, comp_kind) in [
        (1, EosComponent::Helm),
        (2, EosComponent::OpalScvh),
        (3, EosComponent::FreeEos),
        (4, EosComponent::Pc),
        (5, EosComponent::Skye),
    ] {
        let out = test_one_eosdt_component(
            ht,
            comp_kind,
            comp.xz,
            comp.xh,
            comp.abar,
            comp.zbar,
            &xa7,
            &z_int,
            &azion,
            &acmi,
            &a_baryon,
            Some(1.0e-2),
            None,
            Some(1.0e6),
            None,
            &cfg,
        )
        .expect("test_comp");
        h.check_r3(
            "EOSDT_COMP",
            &format!("test_comp_{k}"),
            "ch1_pgas",
            0,
            [
                out.res[I_LN_PGAS],
                out.d_dlnd[I_LN_PGAS],
                out.d_dln_t[I_LN_PGAS],
            ],
        );
    }

    let out_opal_direct = eval_opal_scvh_eos(
        dt_tables,
        1.0e-2,
        1.0e6,
        &cid,
        &xa7,
        &cfg.opal_scvh,
    )
    .expect("eval_opal_scvh_eos");
    h.check_r3(
        "EOSDT_COMP",
        "test_comp_2",
        "ch1_pgas",
        0,
        [
            out_opal_direct.res[I_LN_PGAS],
            out_opal_direct.d_dlnd[I_LN_PGAS],
            out_opal_direct.d_dln_t[I_LN_PGAS],
        ],
    );

    let out_free_direct =
        eval_free_eos(dt_tables, 1.0e-2, 1.0e6, &cid, &xa7, &cfg.free_eos)
            .expect("eval_free_eos");
    h.check_r3(
        "EOSDT_COMP",
        "test_comp_3",
        "ch1_pgas",
        0,
        [
            out_free_direct.res[I_LN_PGAS],
            out_free_direct.d_dlnd[I_LN_PGAS],
            out_free_direct.d_dln_t[I_LN_PGAS],
        ],
    );

    let out_id = test_one_eosdt_component(
        ht,
        EosComponent::Ideal,
        comp.xz,
        comp.xh,
        comp.abar,
        comp.zbar,
        &xa7,
        &z_int,
        &azion,
        &acmi,
        &a_baryon,
        Some(1.0e-13),
        Some(-13.0),
        Some(1.0e4),
        Some(4.0),
        &cfg,
    )
    .expect("test_comp_7");
    h.check_r3(
        "EOSDT_COMP",
        "test_comp_7",
        "ch1_pgas",
        0,
        [
            out_id.res[I_LN_PGAS],
            out_id.d_dlnd[I_LN_PGAS],
            out_id.d_dln_t[I_LN_PGAS],
        ],
    );

    let mut lvl0_hook = DefaultOtherEos;
    let out_lvl0 = get_level0_for_eosdt(
        &cfg,
        true,
        Some(&mut lvl0_hook),
        &cid,
        &xa7,
        1.0e-2,
        -2.0,
        1.0e6,
        6.0,
        7,
        || Ok(EosEvalOutput::zeros(7)),
    )
    .expect("level0_null");
    let lvl0_skip = out_lvl0.res[I_LN_PGAS] == 0.0;
    h.check_r3(
        "EOSDT_COMP",
        "level0_null",
        "skip",
        0,
        [if lvl0_skip { 0.0 } else { 1.0 }, 0.0, 0.0],
    );

    let mut other_hook = DefaultOtherEos;
    let ierr_other = match get_other_for_eosdt(
        &mut other_hook,
        &cid,
        &xa7,
        1.0e-2,
        -2.0,
        1.0e6,
        6.0,
        7,
    ) {
        Ok((_, true | false)) => 0,
        Err(_) => -1,
    };
    h.check_r3(
        "EOSDT_COMP",
        "other_null",
        "skip",
        ierr_other,
        [0.0, 0.0, 0.0],
    );

    let (fn_free, _, _) = get_eosdt_table_filenames(
        EosDtTableKind::FreeEos,
        &dt_tables.free_xz,
        1,
        13,
        "mesa",
        &[],
        "MESA",
        "",
        "",
    );
    h.check_str("DT_LOAD", "filenames_free_iz13", "fname", 0, &fn_free);

    let (fn_opal, _, _) = get_eosdt_table_filenames(
        EosDtTableKind::OpalScvh,
        &dt_tables.opal_xz,
        2,
        1,
        "mesa",
        &[],
        "MESA",
        "",
        "",
    );
    h.check_str("DT_LOAD", "filenames_opal_ix2_iz1", "fname", 0, &fn_opal);

    let ep = dt_tables
        .get_table(EosDtTableKind::FreeEos, 1, 1)
        .expect("FreeEOS 1,1");
    let log_q = -2.0 - 2.0 * 6.0 + 12.0;
    let (iq, lq0, lq_clamped, lq1) =
        locate_log_q(&ep, log_q, true).expect("locate_log_q");
    let (it, lt0, lt_clamped, lt1) =
        locate_log_t(&ep, 6.0, true).expect("locate_log_t");
    h.check_r3(
        "DT_INTERP",
        "locate_q_t",
        "iq_q0_q1",
        0,
        [iq as f64, lq0, lq1],
    );
    h.check_r3(
        "DT_INTERP",
        "locate_q_t",
        "it_t0_t1",
        0,
        [it as f64, lt0, lt1],
    );
    let (fval, dfdx, dfdy) = do_eos_interpolations(
        ep.get_vertex(iq, it).expect("v00"),
        ep.get_vertex(iq + 1, it).expect("v10"),
        ep.get_vertex(iq, it + 1).expect("v01"),
        ep.get_vertex(iq + 1, it + 1).expect("v11"),
        lq0,
        lq_clamped,
        lq1,
        lt0,
        lt_clamped,
        lt1,
    );
    h.check_r3(
        "DT_INTERP",
        "do_eos_interp",
        "ch1_3",
        0,
        [fval[0], fval[1], fval[2]],
    );
    h.check_r3(
        "DT_INTERP",
        "do_eos_interp",
        "dfdx_dy_1",
        0,
        [dfdx[0], dfdy[0], fval[11]],
    );

    let xt_out = eval_xtable(&ep, -2.0, 6.0).expect("xtable_free_1_1");
    h.check_res26(
        "DT_INTERP",
        "xtable_free_1_1",
        0,
        &xt_out.res,
        &xt_out.d_dlnd,
        &xt_out.d_dln_t,
    );

    let (fx_c, dx_c) = get1_eosdt_for_x(
        dt_tables,
        EosDtTableKind::FreeEos,
        1,
        0.35,
        -2.0,
        6.0,
        false,
        cfg.free_eos.tiny_fuzz,
    )
    .expect("for_x_cubic");
    h.check_r3(
        "DT_INTERP",
        "for_x_cubic",
        "ch1_dX",
        0,
        [fx_c.res[0], fx_c.d_dlnd[0], dx_c[0]],
    );

    let (fx_l, dx_l) = get1_eosdt_for_x(
        dt_tables,
        EosDtTableKind::FreeEos,
        1,
        0.35,
        -2.0,
        6.0,
        true,
        cfg.free_eos.tiny_fuzz,
    )
    .expect("for_x_linear");
    h.check_r3(
        "DT_INTERP",
        "for_x_linear",
        "ch1_dX",
        0,
        [fx_l.res[0], fx_l.d_dlnd[0], dx_l[0]],
    );

    let (gz, gdx, gdz) = get1_eosdt_results(
        dt_tables,
        EosDtTableKind::FreeEos,
        0.03,
        0.65,
        -2.0,
        6.0,
        false,
        cfg.free_eos.tiny_fuzz,
    )
    .expect("get1_z_interp");
    h.check_r3(
        "DT_INTERP",
        "get1_z_interp",
        "ch1_dX_dZ",
        0,
        [gz.res[0], gdx[0], gdz[0]],
    );

    let free_pts = [
        [0.0, 6.0, 0.02],
        [0.0, 7.6, 0.02],
        [0.0, 8.2, 0.02],
        [-15.0, 5.0, 0.02],
        [4.0, 6.0, 0.02],
        [0.0, 6.0, 0.50],
        [0.0, 2.5, 0.02],
        [0.0, 6.0, 1.00],
    ];
    for (idx, &[lr, lt, z]) in free_pts.iter().enumerate() {
        let (a, dat, dar) = get_free_eos_alfa(&cfg.free_eos, lr, lt, z);
        h.check_r3(
            "DT_ALFA",
            &format!("free_{}", idx + 1),
            "alfa",
            0,
            [a, dat, dar],
        );
    }

    let opal_pts = [
        [-2.0, 5.0, 0.02],
        [4.5, 7.6, 0.02],
        [-8.0, 4.0, 0.02],
        [2.0, 4.0, 0.02],
        [-12.0, 6.0, 0.02],
        [6.0, 8.5, 0.02],
        [-2.0, 5.0, 0.08],
        [-2.0, 5.0, 0.50],
        [-2.0, 2.2, 0.02],
    ];
    for (idx, &[lr, lt, z]) in opal_pts.iter().enumerate() {
        let (a, dar, dat) =
            get_opal_scvh_alfa_and_partials(&cfg.opal_scvh, lt, lr, z)
                .expect("opal alfa");
        h.check_r3(
            "DT_ALFA",
            &format!("opal_{}", idx + 1),
            "alfa",
            0,
            [a, dar, dat],
        );
    }
}

fn run_eospt_and_inverse(h: &mut OracleHarness) {
    let cat = NuclideCatalog::builtin();
    let ht = HelmTable::builtin().expect("HelmTable");
    let (cid, _, _, _, _) = make_7sp(&cat);
    let xa7 = [0.70, 0.28, 0.01, 0.002, 0.005, 0.002, 0.001];
    let cfg = EosConfig::default();

    let fwd = eos_dt_get(ht, 1.0e-2, 1.0e6, &cid, &xa7, &cfg).expect("seed");
    let lpg = fwd.res[I_LN_PGAS] / LN10;
    let target_pgas = fwd.res[I_LN_PGAS];
    let target_e = fwd.res[I_LN_E];
    let target_s = fwd.res[I_LN_S];
    let t_seed = 1.0e6_f64;
    let rho_seed = 1.0e-2_f64;
    let target_egas = spyres_math::exp(target_e)
        - CRAD * t_seed * t_seed * t_seed * t_seed / rho_seed;
    let target_logptot = spyres_math::log10(
        spyres_math::exp(target_pgas)
            + CRAD * t_seed * t_seed * t_seed * t_seed / 3.0,
    );

    let dt_t = eos_dt_get_t(
        ht,
        &cid,
        &xa7,
        -2.0,
        I_LN_E.cast_signed(),
        target_e,
        5.8,
        1.0e-10,
        1.0e-10,
        40,
        &cfg,
    )
    .expect("dt_get_t_auto");
    h.check_r3(
        "INVERSE",
        "dt_get_t_auto",
        "lt_calls_pgas",
        0,
        [
            dt_t.log10_result,
            dt_t.eos_calls as f64,
            dt_t.eos.res[I_LN_PGAS],
        ],
    );

    let dt_r = eos_dt_get_rho(
        ht,
        &cid,
        &xa7,
        6.0,
        I_LN_PGAS.cast_signed(),
        target_pgas,
        -2.2,
        1.0e-10,
        1.0e-10,
        40,
        &cfg,
    )
    .expect("dt_get_rho_bnds");
    h.check_r3(
        "INVERSE",
        "dt_get_rho_bnds",
        "lr_calls_e",
        0,
        [
            dt_r.log10_result,
            dt_r.eos_calls as f64,
            dt_r.eos.res[I_LN_E],
        ],
    );

    let dt_reg = eos_dt_get_rho(
        ht,
        &cid,
        &xa7,
        6.0,
        WHICH_OTHER_EGAS,
        target_egas,
        -1.4,
        1.0e-10,
        1.0e-10,
        40,
        &cfg,
    )
    .expect("dt_get_rho_egas");
    h.check_r3(
        "INVERSE",
        "dt_get_rho_egas",
        "lr_calls_e",
        0,
        [
            dt_reg.log10_result,
            dt_reg.eos_calls as f64,
            dt_reg.eos.res[I_LN_E],
        ],
    );

    let dt_tlp = eos_dt_get_t(
        ht,
        &cid,
        &xa7,
        -2.0,
        WHICH_OTHER_LOG_PTOT,
        target_logptot,
        4.5,
        1.0e-10,
        1.0e-10,
        40,
        &cfg,
    )
    .expect("dt_get_t_logptot");
    h.check_r3(
        "INVERSE",
        "dt_get_t_logptot",
        "lt_calls_pgas",
        0,
        [
            dt_tlp.log10_result,
            dt_tlp.eos_calls as f64,
            dt_tlp.eos.res[I_LN_PGAS],
        ],
    );

    let pt_nom =
        eos_pt_get(ht, &cid, &xa7, lpg, 6.0, &cfg).expect("pt_get_nom");
    h.check_res26(
        "EOSPT",
        "pt_get_nom",
        0,
        &pt_nom.eos.res,
        &pt_nom.eos.d_dlnd,
        &pt_nom.eos.d_dln_t,
    );
    h.check_r3(
        "EOSPT",
        "pt_get_nom",
        "rho_partials",
        0,
        [
            pt_nom.log10_rho,
            pt_nom.dln_rho_dln_pgas_const_t,
            pt_nom.dln_rho_dln_t_const_pgas,
        ],
    );
    let (dpg_p, dt_p) = compute_pt_partials(
        spyres_math::exp10(lpg),
        pt_nom.rho,
        1.0e6,
        pt_nom.eos.res[I_CHI_RHO],
        pt_nom.eos.res[I_CHI_T],
    );
    h.check_r3(
        "EOSPT",
        "pt_get_nom",
        "rho_partials",
        0,
        [pt_nom.log10_rho, dpg_p, dt_p],
    );

    let pt_t = eos_pt_get_t(
        ht, &cid, &xa7, lpg, I_LN_S, target_s, 5.8, 1.0e-10, 1.0e-10, 40, &cfg,
    )
    .expect("pt_get_t_auto");
    h.check_r3(
        "EOSPT",
        "pt_get_t_auto",
        "lt_lr_calls",
        0,
        [pt_t.log10_result, pt_t.pt.log10_rho, pt_t.eos_calls as f64],
    );
    h.check_r3(
        "EOSPT",
        "pt_get_t_auto",
        "partials_e",
        0,
        [
            pt_t.pt.dln_rho_dln_pgas_const_t,
            pt_t.pt.dln_rho_dln_t_const_pgas,
            pt_t.pt.eos.res[I_LN_E],
        ],
    );

    let pt_tb = eos_pt_get_t_with_bounds(
        ht,
        &cid,
        &xa7,
        lpg,
        I_LN_E,
        target_e,
        5.7,
        Some(4.5),
        Some(7.5),
        None,
        None,
        1.0e-10,
        1.0e-10,
        40,
        &cfg,
    )
    .expect("eval_get_t_bnds");
    h.check_r3(
        "EOSPT",
        "eval_get_t_bnds",
        "lt_lr_calls",
        0,
        [
            pt_tb.log10_result,
            pt_tb.pt.log10_rho,
            pt_tb.eos_calls as f64,
        ],
    );

    let pt_safe = do_safe_get_pgas_t(
        ht,
        &cid,
        &xa7,
        lpg,
        I_LN_E,
        target_e,
        true,
        5.7,
        Some(4.5),
        Some(7.5),
        None,
        None,
        1.0e-10,
        1.0e-10,
        40,
        &cfg,
    )
    .expect("do_safe_get_pgas_t");
    h.check_r3(
        "EOSPT",
        "eval_get_t_bnds",
        "lt_lr_calls",
        0,
        [
            pt_safe.log10_result,
            pt_safe.pt.log10_rho,
            pt_safe.eos_calls as f64,
        ],
    );
    let mut pt_calls = 0usize;
    let mut last_pt = None;
    let (f_pt, _df_pt) = pt_get_f_df(
        ht,
        &cid,
        &xa7,
        lpg,
        I_LN_E,
        target_e,
        true,
        6.0,
        &mut pt_calls,
        &mut last_pt,
        &cfg,
    )
    .expect("pt_get_f_df");
    let pt_eval = last_pt.expect("last_pt");
    assert_eq!(
        f_pt.to_bits(),
        (pt_eval.eos.res[I_LN_E] - target_e).to_bits()
    );
    h.check_res26(
        "EOSPT",
        "pt_get_nom",
        0,
        &pt_eval.eos.res,
        &pt_eval.eos.d_dlnd,
        &pt_eval.eos.d_dln_t,
    );

    let pt_pg = eos_pt_get_pgas(
        ht,
        &cid,
        &xa7,
        6.0,
        I_LN_S,
        target_s,
        lpg - 0.3,
        1.0e-10,
        1.0e-10,
        40,
        &cfg,
    )
    .expect("eval_get_pgas_auto");
    h.check_r3(
        "EOSPT",
        "eval_get_pgas_auto",
        "lpg_lr_calls",
        0,
        [
            pt_pg.log10_result,
            pt_pg.pt.log10_rho,
            pt_pg.eos_calls as f64,
        ],
    );
}

fn run_other_and_controls(h: &mut OracleHarness) {
    let mut ierr_frac = Some(77_i32);
    let (frac, dfdr, dfdt) =
        null_other_eos_frac(&[1], &[1.0], 1.0, 0.0, 1.0e6, 6.0, &mut ierr_frac);
    assert_eq!(ierr_frac, Some(77));
    // Upstream other_eos.f90:50-88 leaves intent(out) ierr unassigned (RULES §1.4 UB; #169/#1505).
    h.check_r3_undef_ierr(
        "OTHER_CTRL",
        "null_frac",
        "frac",
        [frac, dfdr, dfdt],
    );

    let mut out_comp = EosEvalOutput {
        res: [3.0; NUM_EOS_BASIC_RESULTS],
        d_dlnd: [4.0; NUM_EOS_BASIC_RESULTS],
        d_dln_t: [5.0; NUM_EOS_BASIC_RESULTS],
        d_dxa: vec![[6.0; 2]; 7],
    };
    let mut ierr_comp = Some(77_i32);
    let _msg = null_other_eos_component(
        &[1],
        &[1.0],
        1.0,
        0.0,
        1.0e6,
        6.0,
        &mut out_comp,
        &mut ierr_comp,
    );
    let got_ierr_comp =
        ierr_comp.expect("null_other_eos_component assigns ierr");
    h.check_res26(
        "OTHER_CTRL",
        "null_comp",
        got_ierr_comp,
        &out_comp.res,
        &out_comp.d_dlnd,
        &out_comp.d_dln_t,
    );
    for (k, dxa_k) in out_comp.d_dxa.iter().enumerate() {
        h.check_r3(
            "OTHER_CTRL",
            "null_comp",
            &format!("dxa_s{}", k + 1),
            got_ierr_comp,
            [dxa_k[0], dxa_k[1], 0.0],
        );
    }

    let mut out_res = EosEvalOutput {
        res: [3.0; NUM_EOS_BASIC_RESULTS],
        d_dlnd: [4.0; NUM_EOS_BASIC_RESULTS],
        d_dln_t: [5.0; NUM_EOS_BASIC_RESULTS],
        d_dxa: vec![[6.0; 2]; 7],
    };
    let mut ierr_res = Some(77_i32);
    null_other_eos_results(
        &[1],
        &[1.0],
        1.0,
        0.0,
        1.0e6,
        6.0,
        &mut out_res,
        &mut ierr_res,
    );
    assert_eq!(ierr_res, Some(77));
    // Upstream other_eos.f90:139-178 leaves intent(out) ierr unassigned (RULES §1.4 UB; #169/#1505).
    h.check_res26_undef_ierr(
        "OTHER_CTRL",
        "null_results",
        &out_res.res,
        &out_res.d_dlnd,
        &out_res.d_dln_t,
    );
    for (k, dxa_k) in out_res.d_dxa.iter().enumerate() {
        h.check_r3_undef_ierr(
            "OTHER_CTRL",
            "null_results",
            &format!("dxa_s{}", k + 1),
            [dxa_k[0], dxa_k[1], 0.0],
        );
    }

    let mut state = eos_def_init();
    for row in state.eosdt_xz_loaded.iter_mut().take(5) {
        row[..2].fill(true);
    }
    for row in state.free_eos_xz_loaded.iter_mut().take(6) {
        row[..3].fill(true);
    }
    let (n_dt, n_fe) = num_eos_files_loaded(&state);
    h.check_r3(
        "OTHER_CTRL",
        "files_loaded",
        "counts",
        0,
        [n_dt as f64, n_fe as f64, 0.0],
    );
    h.check_r3(
        "OTHER_CTRL",
        "def_init_zs",
        "dt_zs",
        0,
        [
            state.eosdt_xz_struct.zs[0],
            state.eosdt_xz_struct.zs[1],
            state.eosdt_xz_struct.zs[2],
        ],
    );
    h.check_r3(
        "OTHER_CTRL",
        "def_init_nx",
        "free_nxs",
        0,
        [
            state.free_eos_xz_struct.xs_for_z[0].len() as f64,
            state.free_eos_xz_struct.xs_for_z[12].len() as f64,
            state.free_eos_xz_struct.zs[14],
        ],
    );

    state.eos_handles[0].in_use = true;
    let mut controls: [Option<spyres_eos::eos_ctrls_io::EosControlsState>; 10] =
        std::array::from_fn(|_| None);
    controls[0] = Some(spyres_eos::eos_ctrls_io::EosControlsState::default());
    eos_set_control_namelist(&state, 1, &mut controls, "use_CMS", ".true.")
        .expect("eos_set_control_namelist");
    let cval = eos_get_control_namelist(&state, 1, &controls, "use_CMS")
        .expect("eos_get_control_namelist");
    h.check_str("OTHER_CTRL", "ctrl_roundtrip", "use_CMS", 0, &cval);
}

#[test]
fn test_1505_helm_poly_alloc_eval_matches_mesa_0ulp() {
    with_numerics_mode(NumericsMode::Strict, || {
        let mut h = OracleHarness::parse();
        run_helm_poly_alloc_eval(&mut h);
        h.assert_section_ok();
    });
}

#[test]
fn test_1505_gauss_fermi_grid_matches_mesa_0ulp() {
    with_numerics_mode(NumericsMode::Strict, || {
        let mut h = OracleHarness::parse();
        run_gauss_fermi(&mut h);
        h.assert_section_ok();
    });
}

#[test]
fn test_1505_ideal_and_blend_matches_mesa_0ulp() {
    with_numerics_mode(NumericsMode::Strict, || {
        let mut h = OracleHarness::parse();
        run_ideal_and_blend(&mut h);
        h.assert_section_ok();
    });
}

#[test]
fn test_1505_cms_matches_mesa_0ulp() {
    with_numerics_mode(NumericsMode::Strict, || {
        let mut h = OracleHarness::parse();
        run_cms(&mut h);
        h.assert_section_ok();
    });
}

#[test]
fn test_1505_pc_matches_mesa_0ulp() {
    with_numerics_mode(NumericsMode::Strict, || {
        let mut h = OracleHarness::parse();
        run_pc(&mut h);
        h.assert_section_ok();
    });
}

#[test]
fn test_1505_skye_matches_mesa_0ulp() {
    with_numerics_mode(NumericsMode::Strict, || {
        let mut h = OracleHarness::parse();
        run_skye(&mut h);
        h.assert_section_ok();
    });
}

#[test]
fn test_1505_eosdt_tables_and_alfa_matches_mesa_0ulp() {
    with_numerics_mode(NumericsMode::Strict, || {
        let mut h = OracleHarness::parse();
        run_eosdt_and_tables(&mut h);
        h.assert_section_ok();
    });
}

#[test]
fn test_1505_eospt_and_inverse_matches_mesa_0ulp() {
    with_numerics_mode(NumericsMode::Strict, || {
        let mut h = OracleHarness::parse();
        run_eospt_and_inverse(&mut h);
        h.assert_section_ok();
    });
}

#[test]
fn test_1505_other_and_controls_matches_mesa_0ulp() {
    with_numerics_mode(NumericsMode::Strict, || {
        let mut h = OracleHarness::parse();
        run_other_and_controls(&mut h);
        h.assert_section_ok();
    });
}

#[test]
fn test_1505_all_oracle_rows_consumed() {
    with_numerics_mode(NumericsMode::Strict, || {
        let mut h = OracleHarness::parse();
        run_helm_poly_alloc_eval(&mut h);
        run_gauss_fermi(&mut h);
        run_ideal_and_blend(&mut h);
        run_cms(&mut h);
        run_pc(&mut h);
        run_skye(&mut h);
        run_eosdt_and_tables(&mut h);
        run_eospt_and_inverse(&mut h);
        run_other_and_controls(&mut h);
        h.assert_section_ok();
        h.assert_all_rows_consumed();
    });
}
