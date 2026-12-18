// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-exact (`to_bits()`) IEEE-754 hex oracle verification for `spyres-net`
//! against MESA r26.4.1 (`mesa_26_4_1_net_r2_oracles.tsv`).

#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]

use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use spyres_chem::{get_composition_info, NuclideCatalog, NUM_CATEGORIES};
use spyres_const::QCONV;
use spyres_math::{exp10, log10 as math_log10, sin as math_sin, Quad};
use spyres_net::approx21::Approx21Indices;
use spyres_net::approx21_dfdy::approx21_dfdy;
use spyres_net::approx21_dydt::{approx21_dydt, eval_fe56ec_fake_factor};
use spyres_net::approx21_eps::{
    approx21_d_epsneu_dy, approx21_eps_info, approx21_eval_ppii_fraction,
};
use spyres_net::approx21_eval::{
    approx21_dfdt_dfdrho, eval_net_approx21_procs,
};
use spyres_net::approx21_qs::{get_qs_rfe56ec, std_reaction_qs_tables};
use spyres_net::approx21_rates::{
    approx21_pa_pg_fractions, approx21_weak_rates,
};
use spyres_net::approx21_special::approx21_special_reactions;
use spyres_net::burn_stepper::{
    net_pzextr, netint, netint_with_hook, simpr, stifbs, StifbsState,
};
use spyres_net::derivs::{
    eval_net, eval_net_with_qs, eval_net_with_work, eval_net_with_work_and_qs,
    get_derivs, set_molar_abundances,
};
use spyres_net::derivs_support::{
    do_clean1, do_clean_up_fractions, do_in_out, do_in_out_neu,
    update_special_rates,
};
use spyres_net::initialize::{global_logttab, global_ttab};
use spyres_net::parser::ParsedNetDef;
use spyres_net::screen::{
    init_screening_tables, screen_net, try_init_screening_tables,
};
use spyres_net::types::NetGeneralInfo;
use spyres_net::unwired_api::{
    add_net_isos, add_net_reactions, approx21_num_mesa_reactions,
    approx21_num_reactions, approx21_species, check_balance, clean1,
    clean_up_fractions, do_net_set_eps_nuc_cancel,
    do_net_set_fe56ec_fake_factor, do_net_set_log_tcut, eval_neutrino_q,
    get_chem_id_table, get_net_iso_table, get_net_reaction_table,
    get_reaction_id_table, iso_b, net_add_iso, net_add_isos, net_add_reaction,
    net_add_reactions, net_init, net_num_isos, net_num_reactions,
    net_remove_iso, net_remove_isos, net_remove_reaction, net_remove_reactions,
    net_set_eps_nuc_cancel, net_set_fe56ec_fake_factor, net_set_log_tcut,
    net_start_def, neutrino_q, remove_net_isos, remove_net_reactions,
    start_net_def, NetHandle,
};
use spyres_net::weak_eval::{
    eval1_weak_rate, eval_co56_ec_rate, eval_ni56_ec_rate, get_weaklib_rates,
};
use spyres_net::work_state::{NetWorkOutputs, NetWorkState};
use spyres_net::{net_get, net_get_symbolic_d_dxdt_dx, net_get_with_qs};
use spyres_rates::{
    CoulombMuiOption, CoulombVsOption, EcaptureTables, OtherScreening,
    RatesCatalog, RatesError, ScreenEval, ScreenInfo, Screening, ScreeningMode,
    SpecialWeakRates,
};

const BITS_NEG_ZERO: u64 = 0x8000_0000_0000_0000;
const BITS_MIN_NORM: u64 = 0x0010_0000_0000_0000;
const BITS_MAX_FIN: u64 = 0x7FEF_FFFF_FFFF_FFFF;
const BITS_POS_INF: u64 = 0x7FF0_0000_0000_0000;
const BITS_NEG_INF: u64 = 0xFFF0_0000_0000_0000;
const BITS_POS_QNAN: u64 = 0x7FF8_0000_0000_0000;
const BITS_NEG_QNAN: u64 = 0xFFF8_0000_0000_0001;

#[derive(Clone, Debug)]
enum OraclePayload {
    Words([u64; 3]),
    Text(String),
}

#[derive(Clone, Debug)]
struct OracleRow {
    ierr: i32,
    payload: OraclePayload,
}

struct OracleTable {
    headers: HashMap<String, String>,
    rows: Vec<(String, String, String, OracleRow)>,
    index: HashMap<(String, String, String), usize>,
    consumed: Vec<bool>,
}

impl OracleTable {
    fn load(path: &PathBuf) -> Self {
        let raw = fs::read_to_string(path).unwrap_or_else(|e| {
            panic!("failed to read {}: {e}", path.display())
        });
        let mut headers = HashMap::new();
        let mut rows = Vec::new();
        let mut index = HashMap::new();
        let mut saw_col_hdr = false;
        for (lineno, line) in raw.lines().enumerate() {
            if let Some(rest) = line.strip_prefix('#') {
                if let Some((k, v)) = rest.trim().split_once('\t') {
                    headers.insert(k.trim().to_string(), v.trim().to_string());
                }
                continue;
            }
            if !saw_col_hdr {
                assert_eq!(
                    line,
                    "kind\tsection\tcase_id\tfield\tierr\tw0\tw1\tw2"
                );
                saw_col_hdr = true;
                continue;
            }
            let parts: Vec<&str> = line.split('\t').collect();
            let (kind, sec, cid, fld, ierr_s) =
                (parts[0], parts[1], parts[2], parts[3], parts[4]);
            let ierr: i32 = ierr_s.parse().unwrap_or_else(|e| {
                panic!("bad ierr at line {}: {ierr_s} ({e})", lineno + 1)
            });
            let payload = match kind {
                "REC" => {
                    assert_eq!(
                        parts.len(),
                        8,
                        "REC line {} wrong cols",
                        lineno + 1
                    );
                    let w0 = u64::from_str_radix(parts[5], 16).unwrap();
                    let w1 = u64::from_str_radix(parts[6], 16).unwrap();
                    let w2 = u64::from_str_radix(parts[7], 16).unwrap();
                    OraclePayload::Words([w0, w1, w2])
                }
                "STR" => {
                    assert_eq!(
                        parts.len(),
                        6,
                        "STR line {} wrong cols",
                        lineno + 1
                    );
                    OraclePayload::Text(parts[5].to_string())
                }
                other => panic!("unknown kind {other} at line {}", lineno + 1),
            };
            let idx = rows.len();
            let key = (sec.to_string(), cid.to_string(), fld.to_string());
            let prev = index.insert(key.clone(), idx);
            assert!(prev.is_none(), "duplicate oracle key: {key:?}");
            rows.push((
                sec.to_string(),
                cid.to_string(),
                fld.to_string(),
                OracleRow { ierr, payload },
            ));
        }
        let consumed = vec![false; rows.len()];
        Self {
            headers,
            rows,
            index,
            consumed,
        }
    }

    fn take(&mut self, sec: &str, cid: &str, fld: &str) -> OracleRow {
        let key = (sec.to_string(), cid.to_string(), fld.to_string());
        let &idx = self
            .index
            .get(&key)
            .unwrap_or_else(|| panic!("missing oracle key {key:?}"));
        assert!(!self.consumed[idx], "oracle key consumed twice: {key:?}");
        self.consumed[idx] = true;
        self.rows[idx].3.clone()
    }

    fn check_r3(
        &mut self,
        sec: &str,
        cid: &str,
        fld: &str,
        got_ierr: i32,
        got: [f64; 3],
        errs: &mut Vec<String>,
    ) {
        let row = self.take(sec, cid, fld);
        if got_ierr != row.ierr {
            errs.push(format!(
                "{sec}/{cid}/{fld}: ierr got {got_ierr} != exp {}",
                row.ierr
            ));
        }
        let OraclePayload::Words(exp) = row.payload else {
            errs.push(format!("{sec}/{cid}/{fld}: expected REC got STR"));
            return;
        };
        for k in 0..3 {
            let gb = got[k].to_bits();
            if gb != exp[k] {
                errs.push(format!(
                    "{sec}/{cid}/{fld}[{k}]: got {gb:016X} ({}) != exp {:016X} ({})",
                    got[k],
                    exp[k],
                    f64::from_bits(exp[k])
                ));
            }
        }
    }

    fn check_r1(
        &mut self,
        sec: &str,
        cid: &str,
        fld: &str,
        got_ierr: i32,
        got: f64,
        errs: &mut Vec<String>,
    ) {
        self.check_r3(sec, cid, fld, got_ierr, [got, 0.0, 0.0], errs);
    }

    fn check_str(
        &mut self,
        sec: &str,
        cid: &str,
        fld: &str,
        got_ierr: i32,
        got: &str,
        errs: &mut Vec<String>,
    ) {
        let row = self.take(sec, cid, fld);
        if got_ierr != row.ierr {
            errs.push(format!(
                "{sec}/{cid}/{fld}: ierr got {got_ierr} != exp {}",
                row.ierr
            ));
        }
        let OraclePayload::Text(exp) = row.payload else {
            errs.push(format!("{sec}/{cid}/{fld}: expected STR got REC"));
            return;
        };
        if got != exp {
            errs.push(format!("{sec}/{cid}/{fld}: got {got:?} != exp {exp:?}"));
        }
    }

    fn check_i3(
        &mut self,
        sec: &str,
        cid: &str,
        fld: &str,
        got_ierr: i32,
        a: i64,
        b: i64,
        c: i64,
        errs: &mut Vec<String>,
    ) {
        self.check_str(sec, cid, fld, got_ierr, &format!("{a}:{b}:{c}"), errs);
    }

    fn assert_all_consumed(&self) {
        let unconsumed: Vec<_> = self
            .rows
            .iter()
            .zip(self.consumed.iter())
            .filter(|(_, c)| !**c)
            .map(|((s, cid, f, _), _)| format!("{s}/{cid}/{f}"))
            .collect();
        assert!(
            unconsumed.is_empty(),
            "unconsumed TSV oracle rows ({}): {:?}",
            unconsumed.len(),
            &unconsumed[..unconsumed.len().min(20)]
        );
    }
}

fn oracle_tsv_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../benchmarks/fortran_mesa/net_r2_oracles/mesa_26_4_1_net_r2_oracles.tsv")
}

fn verify_util(tbl: &mut OracleTable, errs: &mut Vec<String>) {
    let nuclides = NuclideCatalog::builtin_ref();
    let iso_names = ["neut", "h1", "h2", "he3", "he4", "c12", "al26-1", "ni56"];
    for name in iso_names {
        let cid = nuclides.get_by_name(name).unwrap().chem_id;
        let val = iso_b(cid).unwrap();
        tbl.check_r1("UTIL", &format!("isob_{name}"), "isoB", 0, val, errs);
    }

    let pairs = [
        ("neuq_n13_c13", "n13", "c13"),
        ("neuq_o15_n15", "o15", "n15"),
        ("neuq_be7_li7", "be7", "li7"),
        ("neuq_ni56_co56", "ni56", "co56"),
        ("neuq_h1_neut", "h1", "neut"),
    ];
    for (cid, a, b) in pairs {
        let i1 = nuclides.get_by_name(a).unwrap().chem_id;
        let i2 = nuclides.get_by_name(b).unwrap().chem_id;
        let q1 = eval_neutrino_q(i1, i2).unwrap();
        let q2 = neutrino_q(i1, i2).unwrap();
        tbl.check_r3("UTIL", cid, "q", 0, [q1, q2, 0.0], errs);
    }

    tbl.check_i3(
        "UTIL",
        "a21_sizes_f",
        "nrat_nmesa_nsp",
        0,
        approx21_num_reactions(false) as i64,
        approx21_num_mesa_reactions(false) as i64,
        approx21_species(false) as i64,
        errs,
    );
    tbl.check_i3(
        "UTIL",
        "a21_sizes_t",
        "nrat_nmesa_nsp",
        0,
        approx21_num_reactions(true) as i64,
        approx21_num_mesa_reactions(true) as i64,
        approx21_species(true) as i64,
        errs,
    );

    let vals = [
        0.0_f64,
        f64::from_bits(BITS_NEG_ZERO),
        2.999_999_999e9,
        3.0e9,
        3.000_000_001e9,
        f64::from_bits(BITS_MIN_NORM),
        f64::from_bits(BITS_MAX_FIN),
        f64::from_bits(BITS_POS_INF),
        f64::from_bits(BITS_NEG_INF),
        f64::from_bits(BITS_POS_QNAN),
    ];
    for (k, &v) in vals.iter().enumerate() {
        let fval = eval_fe56ec_fake_factor(1.0e-4, 3.0e9, v);
        tbl.check_r3(
            "UTIL",
            &format!("fake_fac_{}", k + 1),
            "temp_val",
            0,
            [v, fval, 0.0],
            errs,
        );
    }

    let mut xa1 = [
        f64::from_bits(BITS_NEG_ZERO),
        -0.25,
        1.0e-100,
        0.35,
        1.4,
        0.0,
    ];
    let iv = clean1(6, &mut xa1, 5.0, 2.0).map_or(-1, |()| 0);
    tbl.check_r3(
        "UTIL",
        "clean1_clip",
        "x012",
        iv,
        [xa1[0], xa1[1], xa1[2]],
        errs,
    );
    tbl.check_r3(
        "UTIL",
        "clean1_clip",
        "x345",
        iv,
        [xa1[3], xa1[4], xa1[5]],
        errs,
    );

    let mut xa_dc = [0.2, 0.3, 0.5];
    let iv_dc = do_clean1(3, &mut xa_dc, 1, 2.0, 0.05).map_or(-1, |()| 0);
    tbl.check_r3("UTIL", "do_clean1_ok", "x012", iv_dc, xa_dc, errs);

    let mut xa_nan = [0.5, 0.5, f64::from_bits(BITS_POS_QNAN)];
    let iv_nan = clean1(3, &mut xa_nan, 1.0, 1.0).map_or(-1, |()| 0);
    tbl.check_r3("UTIL", "clean1_nan_le1", "x012", iv_nan, xa_nan, errs);

    let mut xa_tol = [0.1, 0.1, 0.1];
    let iv_tol = clean1(3, &mut xa_tol, 2.0, 0.1).map_or(-1, |()| 0);
    tbl.check_r1(
        "UTIL",
        "clean1_tol_err",
        "ierr_only",
        iv_tol,
        xa_tol[0],
        errs,
    );

    let mut xa_max = [3.0, 3.0, 3.0];
    let iv_max = clean1(3, &mut xa_max, 2.0, 0.5).map_or(-1, |()| 0);
    tbl.check_r1(
        "UTIL",
        "clean1_max_err",
        "ierr_only",
        iv_max,
        xa_max[0],
        errs,
    );

    let mut xa2 = [
        0.6,
        0.4,
        0.0,
        0.0,
        f64::from_bits(BITS_NEG_ZERO),
        0.5,
        0.49,
        0.01,
        0.25,
        0.25,
        0.25,
        0.25,
    ];
    let iv_cuf =
        clean_up_fractions(1, 3, 4, 3, &mut xa2, 2.0, 0.1).map_or(-1, |()| 0);
    for iz in 0..3 {
        let base = iz * 4;
        let cid = format!("cuf_z{}", iz + 1);
        tbl.check_r3(
            "UTIL",
            &cid,
            "x012",
            iv_cuf,
            [xa2[base], xa2[base + 1], xa2[base + 2]],
            errs,
        );
        tbl.check_r1("UTIL", &cid, "x3", iv_cuf, xa2[base + 3], errs);
    }
    let iv_docuf = do_clean_up_fractions(2, 2, 4, 3, &mut xa2, 1.0, 0.1)
        .map_or(-1, |()| 0);
    tbl.check_r3(
        "UTIL",
        "docuf_z2",
        "x012",
        iv_docuf,
        [xa2[4], xa2[5], xa2[6]],
        errs,
    );

    let g = NetGeneralInfo::from_name("basic.net").unwrap();
    check_balance(&g, 0, 12.0, 12.0).unwrap();
    check_balance(&g, 0, 12.0, 12.0 + 5.0e-7).unwrap();
    tbl.check_r1("UTIL", "check_balance_ok", "pass", 0, 1.0, errs);
}

fn verify_net_meta_case(
    tbl: &mut OracleTable,
    cid: &str,
    g: &NetGeneralInfo,
    errs: &mut Vec<String>,
) {
    let nuclides = NuclideCatalog::builtin_ref();
    let static_max = RatesCatalog::builtin().reactions.len();
    let niso = g.num_isos;
    let nrxn = g.num_reactions;
    tbl.check_i3(
        "INIT",
        cid,
        "counts",
        0,
        niso as i64,
        nrxn as i64,
        g.num_wk_reactions as i64,
        errs,
    );
    for (j, &ci) in g.chem_id.iter().enumerate() {
        let fld = format!("chem_{}", j + 1);
        tbl.check_str(
            "INIT",
            cid,
            &fld,
            0,
            &nuclides.get_by_id(ci).unwrap().name,
            errs,
        );
        tbl.check_r3(
            "INIT",
            cid,
            &format!("{fld}_z"),
            0,
            [g.z158[j], g.z52[j], g.mion[j]],
            errs,
        );
    }
    let check_rxn =
        |tbl: &mut OracleTable, fld: &str, j: usize, errs: &mut Vec<String>| {
            tbl.check_str("INIT", cid, fld, 0, &g.reactions[j].name, errs);
            let rev_id = g.reverse_id_for_kind_ne_other[j];
            let rev_cmp = if rev_id > static_max {
                -1
            } else {
                rev_id as i64
            };
            tbl.check_i3(
                "INIT",
                cid,
                &format!("{fld}_meta"),
                0,
                g.reaction_reaclib_kind[j] as i64,
                rev_cmp,
                g.reaction_max_z[j] as i64,
                errs,
            );
            if rev_id > static_max {
                let rev_name = g
                    .reactions
                    .iter()
                    .find(|r| r.id == rev_id)
                    .map_or("<missing>", |r| r.name.as_str());
                tbl.check_str(
                    "INIT",
                    cid,
                    &format!("{fld}_rev"),
                    0,
                    rev_name,
                    errs,
                );
            }
        };
    for j in 0..nrxn.min(12) {
        let fld = format!("rxn_{}", j + 1);
        check_rxn(tbl, &fld, j, errs);
    }
    if nrxn > 12 {
        let j = nrxn - 1;
        let fld = format!("rxn_last_{nrxn}");
        check_rxn(tbl, &fld, j, errs);
    }
}

fn build_rqs_tables(g: &NetGeneralInfo) -> (Vec<f64>, Vec<f64>) {
    let (base_qs, base_nqs) = std_reaction_qs_tables();
    let max_rxn_id = base_qs
        .len()
        .max(g.reactions.iter().map(|r| r.id).max().unwrap_or(0));
    let mut rqs = vec![0.0_f64; max_rxn_id];
    let mut rnqs = vec![0.0_f64; max_rxn_id];
    rqs[..base_qs.len()].copy_from_slice(&base_qs);
    rnqs[..base_nqs.len()].copy_from_slice(&base_nqs);
    for r in &g.reactions {
        if r.id > base_qs.len() && r.id <= max_rxn_id {
            rqs[r.id - 1] = r.std_q;
            rnqs[r.id - 1] = r.std_qneu;
        }
    }
    (rqs, rnqs)
}

fn verify_init(tbl: &mut OracleTable, errs: &mut Vec<String>) {
    let std_nets = [
        "basic.net",
        "h_burn.net",
        "pp_extras.net",
        "cno_extras.net",
        "co_burn_plus.net",
        "sagb_NeNa_MgAl.net",
        "mesa_28.net",
        "approx21.net",
        "approx21_cr60_plus_co56.net",
    ];
    for name in std_nets {
        let g = NetGeneralInfo::from_name(name).unwrap();
        verify_net_meta_case(tbl, &format!("std_{name}"), &g, errs);
    }

    let tmp_dir = std::env::temp_dir().join("spyres_net_r2_scratch_test");
    fs::create_dir_all(&tmp_dir).unwrap();
    let sub_p = tmp_dir.join("net_r2_sub.inc");
    let main_p = tmp_dir.join("net_r2_main.net");
    fs::write(
        &sub_p,
        "add_isos(neut, h1, he3, he4)\nadd_isos_and_reactions(c12, n14, o16, ne20)\n",
    )
    .unwrap();
    fs::write(
        &main_p,
        format!(
            "include '{}'\nadd_isos(mg 24 26)\nremove_isos(mg 25 25)\nremove_isos(ne20)\nadd_isos_and_reactions(c13)\nadd_reactions(r_c12_ag_o16)\nremove_reactions(r_c13_pg_n14)\n",
            sub_p.display()
        ),
    )
    .unwrap();
    let parsed_scratch = ParsedNetDef::parse_from_name_or_dir(
        main_p.to_str().unwrap(),
        Some(&tmp_dir),
    )
    .unwrap();
    let g_scratch = NetGeneralInfo::from_parsed(parsed_scratch).unwrap();
    verify_net_meta_case(tbl, "scratch_range", &g_scratch, errs);
    let _ = fs::remove_dir_all(&tmp_dir);

    let nuclides = NuclideCatalog::builtin_ref();
    let cats = RatesCatalog::builtin();
    let iso = |name: &str| nuclides.get_by_name(name).unwrap().chem_id;
    let rxn = |name: &str| cats.reaction_id_by_name(name).unwrap();

    net_init().unwrap();
    let mut h = NetHandle::new();
    start_net_def(&mut h).unwrap();
    net_start_def(&mut h).unwrap();
    net_add_iso(&mut h, iso("h1")).unwrap();
    net_add_iso(&mut h, iso("neut")).unwrap();
    net_add_isos(&mut h, &[iso("he3"), iso("he4"), iso("c12")]).unwrap();
    add_net_isos(&mut h, &[iso("o16")]).unwrap();
    net_add_iso(&mut h, iso("n14")).unwrap();
    net_remove_iso(&mut h, iso("neut")).unwrap();
    net_remove_isos(&mut h, &[iso("he3")]).unwrap();

    let mut h_tmp = NetHandle::new();
    start_net_def(&mut h_tmp).unwrap();
    add_net_isos(&mut h_tmp, &[iso("he4"), iso("c12")]).unwrap();
    remove_net_isos(&mut h_tmp, &[iso("he4")]).unwrap();
    add_net_reactions(&mut h_tmp, &[rxn("r_c12_ag_o16")]).unwrap();
    remove_net_reactions(&mut h_tmp, &[rxn("r_c12_ag_o16")]).unwrap();

    net_add_reaction(&mut h, rxn("r_c12_ag_o16")).unwrap();
    net_add_reactions(
        &mut h,
        &[rxn("r_o16_ga_c12"), rxn("r_he4_he4_he4_to_c12")],
    )
    .unwrap();
    net_add_reaction(&mut h, rxn("r_c12_to_he4_he4_he4")).unwrap();
    net_add_reaction(&mut h, rxn("r_c12_pg_n13")).unwrap();
    net_remove_reaction(&mut h, rxn("r_c12_pg_n13")).unwrap();
    net_remove_reactions(&mut h, &[rxn("r_o16_ga_c12")]).unwrap();
    net_add_reaction(&mut h, rxn("r_o16_ga_c12")).unwrap();

    net_set_fe56ec_fake_factor(&mut h, 2.5e-4, 2.8e9).unwrap();
    net_set_log_tcut(&mut h, 5.4, 5.6).unwrap();
    net_set_eps_nuc_cancel(&mut h, 9.1, 9.3).unwrap();
    h.finish_def().unwrap();
    h.setup_tables().unwrap();

    let niso = net_num_isos(&h).unwrap();
    let nrxn = net_num_reactions(&h).unwrap();
    {
        let g_dyn = h.info.as_ref().unwrap();
        tbl.check_i3(
            "INIT",
            "dyn_builder",
            "counts",
            0,
            niso as i64,
            nrxn as i64,
            g_dyn.num_wk_reactions as i64,
            errs,
        );
        tbl.check_r3(
            "INIT",
            "dyn_builder",
            "ctrls_a",
            0,
            [
                g_dyn.fe56ec_fake_factor,
                g_dyn.min_t_for_fe56ec_fake_factor,
                g_dyn.log_tcut_lo,
            ],
            errs,
        );
        tbl.check_r3(
            "INIT",
            "dyn_builder",
            "ctrls_b",
            0,
            [
                g_dyn.log_tcut_lim,
                h.log_t_lo_eps_nuc_cancel,
                h.log_t_hi_eps_nuc_cancel,
            ],
            errs,
        );
    }

    let mut chem_tbl = vec![0usize; niso];
    let mut niso_tbl = vec![0usize; nuclides.len()];
    let mut rxn_tbl = vec![0usize; nrxn];
    let mut nrxn_tbl = vec![0usize; cats.reactions.len()];
    get_chem_id_table(&h, &mut chem_tbl).unwrap();
    get_net_iso_table(&h, &mut niso_tbl).unwrap();
    get_reaction_id_table(&h, &mut rxn_tbl).unwrap();
    get_net_reaction_table(&h, &mut nrxn_tbl).unwrap();

    {
        let g_dyn = h.info.as_ref().unwrap();
        for (j, &ci) in chem_tbl.iter().enumerate() {
            let fld = format!("chem_{}", j + 1);
            tbl.check_str(
                "INIT",
                "dyn_builder",
                &fld,
                0,
                &nuclides.get_by_id(ci).unwrap().name,
                errs,
            );
            tbl.check_r3(
                "INIT",
                "dyn_builder",
                &format!("{fld}_props"),
                0,
                [g_dyn.z158[j], g_dyn.z52[j], g_dyn.mion[j]],
                errs,
            );
        }
        for (j, &ri) in rxn_tbl.iter().enumerate() {
            let fld = format!("rxn_{}", j + 1);
            tbl.check_str(
                "INIT",
                "dyn_builder",
                &fld,
                0,
                &cats.reaction_by_id(ri).unwrap().name,
                errs,
            );
            tbl.check_i3(
                "INIT",
                "dyn_builder",
                &format!("{fld}_meta"),
                0,
                g_dyn.reaction_reaclib_kind[j] as i64,
                g_dyn.reverse_id_for_kind_ne_other[j] as i64,
                g_dyn.reaction_max_z[j] as i64,
                errs,
            );
        }
    }

    do_net_set_fe56ec_fake_factor(&mut h, 5.0e-4, 3.2e9).unwrap();
    do_net_set_log_tcut(&mut h, 5.5, 5.8).unwrap();
    do_net_set_eps_nuc_cancel(&mut h, 9.4, 9.6).unwrap();
    let g_dyn2 = h.info.as_ref().unwrap();
    tbl.check_r3(
        "INIT",
        "dyn_builder",
        "do_ctrls_a",
        0,
        [
            g_dyn2.fe56ec_fake_factor,
            g_dyn2.min_t_for_fe56ec_fake_factor,
            g_dyn2.log_tcut_lo,
        ],
        errs,
    );
    tbl.check_r3(
        "INIT",
        "dyn_builder",
        "do_ctrls_b",
        0,
        [
            g_dyn2.log_tcut_lim,
            h.log_t_lo_eps_nuc_cancel,
            h.log_t_hi_eps_nuc_cancel,
        ],
        errs,
    );

    tbl.check_i3(
        "INIT",
        "dyn_builder",
        "tbl_checks",
        0,
        niso_tbl[iso("c12") - 1] as i64,
        niso_tbl[iso("neut") - 1] as i64,
        nrxn_tbl[rxn("r_c12_ag_o16") - 1] as i64,
        errs,
    );

    let ltt = global_logttab();
    let tt = global_ttab();
    tbl.check_r3(
        "INIT",
        "global_logttab",
        "lo_mid_hi",
        0,
        [ltt[0], ltt[5000], *ltt.last().unwrap()],
        errs,
    );
    tbl.check_r3(
        "INIT",
        "global_ttab",
        "lo_mid_hi",
        0,
        [tt[0], tt[5000], *tt.last().unwrap()],
        errs,
    );
    let bad_err =
        ParsedNetDef::parse_from_name("nonexistent_r2_net.net").is_err();
    tbl.check_i3(
        "INIT",
        "bad_net_file",
        "ierr_nonzero",
        i32::from(bad_err),
        i64::from(bad_err),
        0,
        0,
        errs,
    );
}

struct MyOtherScreening;

impl OtherScreening for MyOtherScreening {
    fn other_screening(
        &self,
        sc: &ScreenInfo,
        z1: f64,
        z2: f64,
        a1: f64,
        a2: f64,
    ) -> Result<ScreenEval, RatesError> {
        let scor = 1.0 + 0.01 * z1 * z2 / (sc.temp * 1.0e-8).max(1.0);
        let dscor_dt = 1.0e-10 * (a1 + a2);
        let dscor_dd = 1.0e-8 * sc.abar;
        Ok(ScreenEval {
            scor,
            dscor_dt,
            dscor_dd,
        })
    }
}

fn verify_screen(tbl: &mut OracleTable, errs: &mut Vec<String>) {
    let other_hook = MyOtherScreening;
    let modes: [(Screening<'_>, &str); 4] = [
        (ScreeningMode::Extended.into(), "extended"),
        (ScreeningMode::Salpeter.into(), "salpeter"),
        (ScreeningMode::Chugunov.into(), "chugunov"),
        (
            Screening::new(ScreeningMode::NoScreening, Some(&other_hook)),
            "other",
        ),
    ];
    let mut g = NetGeneralInfo::from_name("basic.net").unwrap();
    let ni = g.num_isos;
    let nr = g.num_reactions;
    let nuclides = NuclideCatalog::builtin_ref();
    let x = vec![1.0 / (ni as f64); ni];
    let rf = vec![1.0; nr];
    let comp = get_composition_info(nuclides, &g.chem_id, &x, true).unwrap();
    let lt = 8.1_f64;
    let lr = 5.5_f64;
    let temp = exp10(lt);
    let den = exp10(lr);
    let mut ws = NetWorkState::new(&g);
    let mut dydt_q = vec![[Quad::ZERO; 3]; ni];
    let _ = eval_net_with_work_and_qs(
        &g,
        &mut ws,
        &mut dydt_q,
        true,
        &x,
        temp,
        lt,
        den,
        lr,
        comp.abar,
        comp.zbar,
        comp.z2bar,
        comp.ye,
        0.5,
        0.0,
        0.0,
        &rf,
        1.0,
        &[],
        &[],
        ScreeningMode::Extended,
        false,
        false,
    )
    .unwrap();
    init_screening_tables(&mut g);
    try_init_screening_tables(&mut g).unwrap();
    let sc0 = &g.screen_params[0];
    tbl.check_r3(
        "SCREEN",
        "basic_mkscr",
        "sc1_params",
        0,
        [sc0.zs13, sc0.zhat, sc0.zhat2],
        errs,
    );
    tbl.check_r3(
        "SCREEN",
        "basic_mkscr",
        "sc1_more",
        0,
        [sc0.lzav, sc0.aznut, sc0.zs13inv],
        errs,
    );

    let raw = ws.rate_raw.clone();
    let raw_dt = ws.rate_raw_dt.clone();
    let raw_dd = ws.rate_raw_drho.clone();
    let y = ws.y.clone();
    let mut scr = vec![0.0; nr];
    let mut scr_dt = vec![0.0; nr];
    let mut scr_dd = vec![0.0; nr];

    for (screening, mname) in modes {
        screen_net(
            &g,
            &y,
            temp,
            den,
            lt,
            lr,
            &raw,
            &raw_dt,
            &raw_dd,
            &mut scr,
            &mut scr_dt,
            &mut scr_dd,
            screening,
            comp.zbar,
            comp.abar,
            comp.z2bar,
        )
        .unwrap();
        for k in 0..nr {
            tbl.check_r3(
                "SCREEN",
                &format!("basic_{mname}"),
                &format!("r_{}", k + 1),
                0,
                [scr[k], scr_dt[k], scr_dd[k]],
                errs,
            );
        }
    }

    // Verify ScreeningMode::NoScreening directly (MESA upstream `rates/private/screen.f90:55`
    // has a deferred bug returning before `sc% logT` is initialized, causing `scor=0`).
    screen_net(
        &g,
        &y,
        temp,
        den,
        lt,
        lr,
        &raw,
        &raw_dt,
        &raw_dd,
        &mut scr,
        &mut scr_dt,
        &mut scr_dd,
        ScreeningMode::NoScreening,
        comp.zbar,
        comp.abar,
        comp.z2bar,
    )
    .unwrap();
    for (k, rxn) in g.reactions.iter().enumerate() {
        if matches!(
            rxn.name.as_str(),
            "r_c12_ag_o16"
                | "r_he3_he3_to_h1_h1_he4"
                | "r_he4_he4_he4_to_c12"
                | "r_o16_ag_ne20"
                | "r_ne20_ag_mg24"
        ) {
            assert_eq!(scr[k].to_bits(), raw[k].to_bits());
            assert_eq!(scr_dt[k].to_bits(), raw_dt[k].to_bits());
            assert_eq!(scr_dd[k].to_bits(), raw_dd[k].to_bits());
        }
    }

    g.log_tcut_lo = 7.9;
    g.log_tcut_lim = 8.3;
    screen_net(
        &g,
        &y,
        temp,
        den,
        8.1,
        lr,
        &raw,
        &raw_dt,
        &raw_dd,
        &mut scr,
        &mut scr_dt,
        &mut scr_dd,
        ScreeningMode::Chugunov,
        comp.zbar,
        comp.abar,
        comp.z2bar,
    )
    .unwrap();
    for k in 0..nr.min(12) {
        tbl.check_r3(
            "SCREEN",
            "tcut_mid",
            &format!("cut_mid_{}", k + 1),
            0,
            [scr[k], scr_dt[k], scr_dd[k]],
            errs,
        );
    }
    screen_net(
        &g,
        &y,
        exp10(7.85),
        den,
        7.85,
        lr,
        &raw,
        &raw_dt,
        &raw_dd,
        &mut scr,
        &mut scr_dt,
        &mut scr_dd,
        ScreeningMode::Chugunov,
        comp.zbar,
        comp.abar,
        comp.z2bar,
    )
    .unwrap();
    tbl.check_r3(
        "SCREEN",
        "tcut_lo",
        "r_1",
        0,
        [scr[0], scr_dt[0], scr_dd[0]],
        errs,
    );

    let combo_cases = [
        ("sagb_combo", "sagb_NeNa_MgAl.net", 8.8, 4.0, false),
        ("co_ext_combo", "co_burn_extras.net", 9.2, 5.5, false),
        ("m28_combo", "mesa_28.net", 9.4, 6.0, false),
        ("m28_tiny", "mesa_28.net", 5.4, 1.0, true),
        ("pp_tiny", "pp_extras.net", 5.4, 1.0, true),
    ];
    for (cid, net_name, lt, lr, tiny) in combo_cases {
        let g = NetGeneralInfo::from_name(net_name).unwrap();
        let ni = g.num_isos;
        let nr = g.num_reactions;
        let x = vec![1.0 / (ni as f64); ni];
        let rf = vec![1.0; nr];
        let comp =
            get_composition_info(nuclides, &g.chem_id, &x, true).unwrap();
        let temp = exp10(lt);
        let den = exp10(lr);
        let res = eval_net(
            &g,
            true,
            true,
            &x,
            temp,
            lt,
            den,
            lr,
            comp.abar,
            comp.zbar,
            comp.z2bar,
            comp.ye,
            0.0,
            0.0,
            0.0,
            &rf,
            1.0,
            ScreeningMode::Extended,
            false,
            false,
            false,
        )
        .unwrap();
        let mut ws_c = NetWorkState::new(&g);
        set_molar_abundances(&g, &mut ws_c, &x).unwrap();
        let mut raw = res.rate_raw;
        let mut raw_dt = vec![0.0; nr];
        let mut raw_dd = vec![0.0; nr];
        g.eval_raw_rates_from_tables(
            comp.ye,
            lt,
            temp,
            den,
            &rf,
            &mut raw,
            &mut raw_dt,
            &mut raw_dd,
        )
        .unwrap();
        if tiny {
            raw.fill(1.0e-120);
            raw_dt.fill(2.0e-125);
            raw_dd.fill(3.0e-125);
        }
        let mut scr = vec![0.0; nr];
        let mut scr_dt = vec![0.0; nr];
        let mut scr_dd = vec![0.0; nr];
        screen_net(
            &g,
            &ws_c.y,
            temp,
            den,
            lt,
            lr,
            &raw,
            &raw_dt,
            &raw_dd,
            &mut scr,
            &mut scr_dt,
            &mut scr_dd,
            ScreeningMode::Chugunov,
            comp.zbar,
            comp.abar,
            comp.z2bar,
        )
        .unwrap();
        for k in 0..nr {
            if k < 15 || (k + 1) % 7 == 0 {
                tbl.check_r3(
                    "SCREEN",
                    cid,
                    &format!("scr_{}", k + 1),
                    0,
                    [scr[k], scr_dt[k], scr_dd[k]],
                    errs,
                );
            }
        }
    }

    let tri_isos = [
        "neut", "h1", "h2", "he3", "he4", "li7", "be7", "b8", "c12", "n14",
        "o16",
    ];
    let tri_rxns = [
        "r_neut_h1_h1_to_h1_h2",
        "r_h1_h2_to_neut_h1_h1",
        "r_he4_he4_he4_to_c12",
        "r_c12_to_he4_he4_he4",
        "r_he3_he3_to_h1_h1_he4",
        "r_h1_h1_he4_to_he3_he3",
    ];
    let mut tri_parsed = spyres_net::ParsedNetDef::from_iso_and_reaction_names(
        &tri_isos, &tri_rxns,
    )
    .unwrap();
    for (a, b) in [
        ("r_neut_h1_h1_to_h1_h2", "r_h1_h2_to_neut_h1_h1"),
        ("r_he3_he3_to_h1_h1_he4", "r_h1_h1_he4_to_he3_he3"),
    ] {
        tri_parsed
            .reverse_writes
            .push((a.to_string(), Some(b.to_string())));
        tri_parsed
            .reverse_writes
            .push((b.to_string(), Some(a.to_string())));
    }
    let g = NetGeneralInfo::from_parsed(tri_parsed).unwrap();
    let ni = g.num_isos;
    let nr = g.num_reactions;
    let x = vec![1.0 / (ni as f64); ni];
    let rf = vec![1.0; nr];
    let comp = get_composition_info(nuclides, &g.chem_id, &x, true).unwrap();
    let temp = exp10(8.4);
    let den = exp10(5.0);
    let mut ws = NetWorkState::new(&g);
    let mut dydt_q = vec![[Quad::ZERO; 3]; ni];
    let _ = eval_net_with_work_and_qs(
        &g,
        &mut ws,
        &mut dydt_q,
        true,
        &x,
        temp,
        8.4,
        den,
        5.0,
        comp.abar,
        comp.zbar,
        comp.z2bar,
        comp.ye,
        0.2,
        0.0,
        0.0,
        &rf,
        1.0,
        &[],
        &[],
        ScreeningMode::Salpeter,
        false,
        false,
    )
    .unwrap();
    let mut scr = vec![0.0; nr];
    let mut scr_dt = vec![0.0; nr];
    let mut scr_dd = vec![0.0; nr];
    screen_net(
        &g,
        &ws.y,
        temp,
        den,
        8.4,
        5.0,
        &ws.rate_raw,
        &ws.rate_raw_dt,
        &ws.rate_raw_drho,
        &mut scr,
        &mut scr_dt,
        &mut scr_dd,
        ScreeningMode::Extended,
        comp.zbar,
        comp.abar,
        comp.z2bar,
    )
    .unwrap();
    for k in 0..nr {
        tbl.check_r3(
            "SCREEN",
            "triples_ext",
            &format!("tri_{}", k + 1),
            0,
            [scr[k], scr_dt[k], scr_dd[k]],
            errs,
        );
    }
}

fn verify_weak(tbl: &mut OracleTable, errs: &mut Vec<String>) {
    let temps = [5.0e6, 1.5e7, 6.8e7, 5.0e8, 4.0e9];
    let rhos = [1.0e2, 1.0e6, 1.0e9];
    let etas = [-5.0, 1.0, 28.0];
    let wfacs = [0.0, 0.5, 1.0, 2.0];
    let cats = RatesCatalog::builtin();
    let nuclides = NuclideCatalog::builtin_ref();
    let sp_weak = Arc::new(SpecialWeakRates {
        tables: EcaptureTables::builtin().clone(),
        which_mui: CoulombMuiOption::Pcr2009,
        which_vs: CoulombVsOption::Itoh2002,
    });

    let id_h1n = cats.weak_by_pair("h1", "neut").unwrap().id;
    let id_ne20 = cats.weak_by_pair("ne20", "f20").unwrap().id;
    let id_mg24 = cats.weak_by_pair("mg24", "na24").unwrap().id;
    let wi_h1n = spyres_net::synthesize_reaction_info("r_h1_wk_neut", 317)
        .unwrap()
        .weak_isos;
    let wi_ne20 = spyres_net::synthesize_reaction_info("r_ne20_wk_f20", 318)
        .unwrap()
        .weak_isos;
    let wi_mg24 = spyres_net::synthesize_reaction_info("r_mg24_wk_na24", 319)
        .unwrap()
        .weak_isos;

    let mut saw_ecap_err = false;
    for isuz in 0..=1 {
        for iecap in 0..=1 {
            let sw = if iecap == 1 {
                Some(sp_weak.as_ref())
            } else {
                None
            };
            let use_suz = isuz == 1;
            for (it, &t) in temps.iter().enumerate() {
                for (id, &rho) in rhos.iter().enumerate() {
                    let eta = etas[id];
                    let wf = wfacs[(it + id) % 4];
                    let r1 = eval_ni56_ec_rate(
                        t, rho, 0.5, eta, 20.0, wf, use_suz, sw,
                    )
                    .unwrap();
                    let c_ni = format!(
                        "ni56_s{isuz}_e{iecap}_t{}_d{}",
                        it + 1,
                        id + 1
                    );
                    tbl.check_r3(
                        "WEAK",
                        &c_ni,
                        "rate_d",
                        0,
                        [r1.rate, r1.d_rate_dln_t, r1.d_rate_dln_rho],
                        errs,
                    );
                    tbl.check_r3(
                        "WEAK",
                        &c_ni,
                        "qq",
                        0,
                        [r1.q, r1.qneu, 0.0],
                        errs,
                    );

                    let r2 = eval_co56_ec_rate(
                        t, rho, 0.5, eta, 20.0, wf, use_suz, sw,
                    )
                    .unwrap();
                    let c_co = format!(
                        "co56_s{isuz}_e{iecap}_t{}_d{}",
                        it + 1,
                        id + 1
                    );
                    tbl.check_r3(
                        "WEAK",
                        &c_co,
                        "rate_d",
                        0,
                        [r2.rate, r2.d_rate_dln_t, r2.d_rate_dln_rho],
                        errs,
                    );
                    tbl.check_r3(
                        "WEAK",
                        &c_co,
                        "qq",
                        0,
                        [r2.q, r2.qneu, 0.0],
                        errs,
                    );

                    for (prefix, id_loc, rname, wi) in [
                        ("w1_h1n", id_h1n, "r_h1_wk_neut", wi_h1n),
                        ("w1_ne20", id_ne20, "r_ne20_wk_f20", wi_ne20),
                        ("w1_mg24", id_mg24, "r_mg24_wk_na24", wi_mg24),
                    ] {
                        let cid = format!(
                            "{prefix}_s{isuz}_e{iecap}_t{}_d{}",
                            it + 1,
                            id + 1
                        );
                        let res = eval1_weak_rate(
                            id_loc, rname, wi, t, 0.5, rho, eta, 20.0, wf,
                            use_suz, None, sw,
                        );
                        if iecap == 1
                            && (prefix == "w1_ne20" || prefix == "w1_mg24")
                        {
                            // Fail-closed guard (#894) for missing CoulInfo; upstream passes uninit cc_info.
                            if res.is_err() {
                                saw_ecap_err = true;
                            }
                            continue;
                        }
                        let w = res.unwrap();
                        tbl.check_r3(
                            "WEAK",
                            &cid,
                            "rate_d",
                            0,
                            [w.rate, w.d_rate_dln_t, w.d_rate_dln_rho],
                            errs,
                        );
                        tbl.check_r3(
                            "WEAK",
                            &cid,
                            "q_dq",
                            0,
                            [w.q, w.qneu, w.dqneu_dln_t],
                            errs,
                        );
                        tbl.check_r1(
                            "WEAK",
                            &cid,
                            "dqndd",
                            0,
                            w.dqneu_dln_rho,
                            errs,
                        );
                    }
                }
            }
        }
    }
    assert!(
        saw_ecap_err,
        "expected #894 unset-Coulomb error on special weak grid"
    );

    let mut g =
        NetGeneralInfo::from_name("cno_extras_o18_to_mg26_plus_fe56.net")
            .unwrap();
    let ni = g.num_isos;
    let x = vec![1.0 / (ni as f64); ni];
    let comp = get_composition_info(nuclides, &g.chem_id, &x, true).unwrap();
    for iw in 1..=2 {
        g.special_weak_rates = if iw == 2 {
            Some(Arc::clone(&sp_weak))
        } else {
            None
        };
        let mut ws = NetWorkState::new(&g);
        get_weaklib_rates(
            &g,
            &mut ws,
            1.2e9,
            math_log10(1.2e9),
            5.0e8,
            math_log10(5.0e8),
            comp.ye,
            comp.abar,
            comp.zbar,
            comp.z2bar,
            24.0,
            -12.0,
            5.0,
            if iw == 1 { 0.6 } else { 1.5 },
            iw == 2,
        )
        .unwrap();
        for k in 0..g.num_wk_reactions.min(20) {
            let cid = format!("wklib_w{iw}_k{}", k + 1);
            tbl.check_r3(
                "WEAK",
                &cid,
                "lam",
                0,
                [
                    ws.wk_lambda[k],
                    ws.wk_dlambda_dln_t[k],
                    ws.wk_dlambda_dln_rho[k],
                ],
                errs,
            );
            tbl.check_r3(
                "WEAK",
                &cid,
                "qq",
                0,
                [ws.wk_q[k], ws.wk_qneu[k], ws.wk_dqneu_dln_t[k]],
                errs,
            );
        }
    }
}

fn verify_derivs(tbl: &mut OracleTable, errs: &mut Vec<String>) {
    let nuclides = NuclideCatalog::builtin_ref();
    let g_basic = NetGeneralInfo::from_name("basic.net").unwrap();
    let ni_b = g_basic.num_isos;
    let mut ws_b = NetWorkState::new(&g_basic);
    let edges_x = [
        0.0,
        f64::from_bits(BITS_NEG_ZERO),
        -1.0,
        1.0e-300,
        0.25,
        1.0,
        1.5,
        f64::from_bits(BITS_POS_INF),
        f64::from_bits(BITS_POS_QNAN),
        f64::from_bits(BITS_NEG_QNAN),
    ];
    let mut x_edge = vec![0.0; ni_b];
    for (k, &ex) in edges_x.iter().enumerate() {
        x_edge.fill(ex);
        if ni_b >= 8 {
            x_edge[0] = ex;
            x_edge[1] = edges_x[(k + 1) % 10];
        }
        set_molar_abundances(&g_basic, &mut ws_b, &x_edge).unwrap();
        tbl.check_r3(
            "DERIVS",
            &format!("molar_edge_{}", k + 1),
            "y123",
            0,
            [ws_b.y[0], ws_b.y[1], ws_b.y[2]],
            errs,
        );
    }

    let lts = [4.8_f64, 5.301_029_995_663_98, 7.6, 8.7, 9.6, 10.15];
    let lrs = [-2.0_f64, 2.0, 6.0, 9.0];
    let nets = [
        "h_burn.net",
        "cno_extras_o18_to_mg26_plus_fe56.net",
        "co_burn_extras.net",
        "sagb_NeNa_MgAl.net",
        "mesa_45.net",
    ];

    for (j, net_name) in nets.iter().enumerate() {
        let mut g = NetGeneralInfo::from_name(net_name).unwrap();
        let ni = g.num_isos;
        let nr = g.num_reactions;
        let mut x: Vec<f64> = (1..=ni)
            .map(|k| (((k * 7 + (j + 1)) % 19) + 1) as f64)
            .collect();
        let sum_x: f64 = x.iter().sum();
        for xi in &mut x {
            *xi /= sum_x;
        }
        let mut rf: Vec<f64> =
            (1..=nr).map(|k| 0.75 + 0.05 * ((k % 7) as f64)).collect();
        if let (Some(i_pp2), Some(i_pp3)) = (
            g.reaction_index_by_name("r34_pp2"),
            g.reaction_index_by_name("r34_pp3"),
        ) {
            rf[i_pp2 - 1] = 1.15;
            rf[i_pp3 - 1] = 1.15;
        }
        let comp =
            get_composition_info(nuclides, &g.chem_id, &x, true).unwrap();
        let (mut rqs, mut rnqs) = build_rqs_tables(&g);
        let r0_id = g.reactions[0].id;
        rqs[r0_id - 1] *= 1.05;
        rnqs[r0_id - 1] += 0.02;

        for (ilt, &lt) in lts.iter().enumerate() {
            let temp = exp10(lt);
            let lr = lrs[(ilt + j) % 4];
            let rho = exp10(lr);
            let ifl = usize::from((ilt + j) % 2 == 0);
            g.use_3a_fl87 = ifl == 1;
            g.use_suzuki_weak_rates = j == 1 && ilt >= 3;
            let cid = format!("net{}_t{}_fl{ifl}", j + 1, ilt + 1);

            let res_q = net_get_with_qs(
                &g,
                false,
                &x,
                temp,
                lt,
                rho,
                lr,
                comp.abar,
                comp.zbar,
                comp.z2bar,
                comp.ye,
                1.5,
                -0.4,
                0.3,
                &rf,
                if ilt < 3 { 0.7 } else { 1.2 },
                &rqs,
                &rnqs,
                ScreeningMode::Chugunov,
            )
            .unwrap();
            let mut ws = NetWorkState::new(&g);
            let mut dydt_q = vec![[Quad::ZERO; 3]; ni];
            eval_net_with_work_and_qs(
                &g,
                &mut ws,
                &mut dydt_q,
                false,
                &x,
                temp,
                lt,
                rho,
                lr,
                comp.abar,
                comp.zbar,
                comp.z2bar,
                comp.ye,
                1.5,
                -0.4,
                0.3,
                &rf,
                if ilt < 3 { 0.7 } else { 1.2 },
                &rqs,
                &rnqs,
                ScreeningMode::Chugunov,
                g.use_3a_fl87,
                g.use_suzuki_weak_rates,
            )
            .unwrap();

            let res = &res_q.eval;
            tbl.check_r3(
                "DERIVS",
                &cid,
                "eps",
                0,
                [
                    res.eps_nuc.unwrap(),
                    res.d_eps_nuc_dt.unwrap(),
                    res.d_eps_nuc_drho.unwrap(),
                ],
                errs,
            );
            tbl.check_r1(
                "DERIVS",
                &cid,
                "neu",
                0,
                res.eps_neu_total.unwrap(),
                errs,
            );
            tbl.check_r3(
                "DERIVS",
                &cid,
                "cats_012",
                0,
                [
                    res.eps_nuc_categories.as_ref().unwrap()[0],
                    res.eps_nuc_categories.as_ref().unwrap()[1],
                    res.eps_nuc_categories.as_ref().unwrap()[2],
                ],
                errs,
            );
            for k in 0..ni.min(8) {
                let fld = format!("iso_{}", k + 1);
                tbl.check_r3(
                    "DERIVS",
                    &cid,
                    &fld,
                    0,
                    [
                        res.dxdt.as_ref().unwrap()[k],
                        res.d_dxdt_dt.as_ref().unwrap()[k],
                        res.d_dxdt_drho.as_ref().unwrap()[k],
                    ],
                    errs,
                );
                tbl.check_r1(
                    "DERIVS",
                    &cid,
                    &format!("{fld}_deps"),
                    0,
                    res.d_eps_nuc_dx.as_ref().unwrap()[k],
                    errs,
                );
            }
            let i2 = ni.min(2) - 1;
            tbl.check_r3(
                "DERIVS",
                &cid,
                "jac_diag",
                0,
                [
                    res.d_dxdt_dx.as_ref().unwrap()[0],
                    res.d_dxdt_dx.as_ref().unwrap()[i2 * ni + i2],
                    res.d_dxdt_dx.as_ref().unwrap()[(ni - 1) * ni + (ni - 1)],
                ],
                errs,
            );
            tbl.check_r3(
                "DERIVS",
                &cid,
                "aqs_1",
                0,
                [
                    res_q.actual_qs[0],
                    res_q.actual_neu_qs[0],
                    if res_q.from_weaklib[0] { 1.0 } else { 0.0 },
                ],
                errs,
            );
            tbl.check_r3(
                "DERIVS",
                &cid,
                "rates_1",
                0,
                [ws.rate_raw[0], ws.rate_screened[0], ws.eps_nuc_rate[0]],
                errs,
            );

            if ilt == 2 || ilt == 4 {
                let ro = eval_net_with_qs(
                    &g,
                    true,
                    true,
                    &x,
                    temp,
                    lt,
                    rho,
                    lr,
                    comp.abar,
                    comp.zbar,
                    comp.z2bar,
                    comp.ye,
                    1.5,
                    -0.4,
                    0.3,
                    &rf,
                    1.0,
                    &rqs,
                    &rnqs,
                    ScreeningMode::Extended,
                    g.use_3a_fl87,
                    g.use_suzuki_weak_rates,
                    false,
                )
                .unwrap();
                tbl.check_r3(
                    "DERIVS",
                    &format!("{cid}_ro"),
                    "r1_last",
                    0,
                    [
                        ro.rate_raw[0],
                        ro.rate_screened[0],
                        ro.rate_screened[nr - 1],
                    ],
                    errs,
                );
                let sym = net_get_symbolic_d_dxdt_dx(
                    &g,
                    &x,
                    temp,
                    lt,
                    rho,
                    lr,
                    comp.abar,
                    comp.zbar,
                    comp.z2bar,
                    comp.ye,
                    1.5,
                    -0.4,
                    0.3,
                    &rf,
                    1.0,
                    ScreeningMode::Extended,
                )
                .unwrap();
                tbl.check_r3(
                    "DERIVS",
                    &format!("{cid}_sym"),
                    "j11_1n_nn",
                    0,
                    [sym[0], sym[ni - 1], sym[(ni - 1) * ni + (ni - 1)]],
                    errs,
                );
            }
        }

        if j == 0 {
            g.use_3a_fl87 = true;
            g.use_suzuki_weak_rates = false;
            let mut ws = NetWorkState::new(&g);
            let mut dydt_q = vec![[Quad::ZERO; 3]; ni];
            eval_net_with_work_and_qs(
                &g,
                &mut ws,
                &mut dydt_q,
                false,
                &x,
                2.0e8,
                math_log10(2.0e8),
                1.0e5,
                5.0,
                comp.abar,
                comp.zbar,
                comp.z2bar,
                comp.ye,
                0.0,
                0.0,
                0.0,
                &rf,
                1.0,
                &rqs,
                &rnqs,
                ScreeningMode::Extended,
                true,
                false,
            )
            .unwrap();

            ws.zero_molar_scratch();
            dydt_q.fill([Quad::ZERO; 3]);
            let mut eps_mev = [Quad::ZERO; 3];
            let mut work = ws.clone();
            update_special_rates(
                &g,
                &mut work,
                &mut dydt_q,
                &mut eps_mev,
                0,
                2.0e8,
                1.0e5,
                comp.abar,
                comp.zbar,
                &rf,
                true,
                false,
                false,
            )
            .unwrap();
            dydt_q.fill([Quad::ZERO; 3]);
            eps_mev = [Quad::ZERO; 3];
            get_derivs(
                &g,
                &mut ws,
                &mut dydt_q,
                &mut eps_mev,
                2.0e8,
                1.0e5,
                comp.abar,
                comp.zbar,
                &rf,
                true,
                false,
                false,
            )
            .unwrap();
            tbl.check_r3(
                "DERIVS",
                "direct_get_derivs",
                "qeps",
                0,
                [
                    eps_mev[0].to_f64(),
                    eps_mev[1].to_f64(),
                    eps_mev[2].to_f64(),
                ],
                errs,
            );
            tbl.check_r3(
                "DERIVS",
                "direct_get_derivs",
                "dy1",
                0,
                [
                    dydt_q[0][0].to_f64(),
                    dydt_q[0][1].to_f64(),
                    dydt_q[0][2].to_f64(),
                ],
                errs,
            );
            if let NetWorkOutputs::Molar {
                eps_neu_total_mev,
                d_eps_nuc_dy,
                d_dydt_dy,
                ..
            } = ws.outputs()
            {
                tbl.check_r3(
                    "DERIVS",
                    "direct_get_derivs",
                    "depsdy",
                    0,
                    [d_eps_nuc_dy[0], d_dydt_dy[0], eps_neu_total_mev],
                    errs,
                );
            } else {
                panic!("expected Molar output view");
            }

            ws.zero_molar_scratch();
            dydt_q.fill([Quad::ZERO; 3]);
            eps_mev = [Quad::ZERO; 3];
            do_in_out(
                &g,
                &mut ws,
                &mut dydt_q,
                &mut eps_mev,
                0,
                0.25,
                2,
                [1, 2, 0],
                [1.0, 1.0, 0.0],
                1,
                [3, 0, 0],
                [1.0, 0.0, 0.0],
                [1, 2, 0],
                [0.5, 0.5, 0.0],
                false,
                false,
            )
            .unwrap();
            tbl.check_r3(
                "DERIVS",
                "do_in_out_dir",
                "qeps",
                0,
                [
                    eps_mev[0].to_f64(),
                    eps_mev[1].to_f64(),
                    eps_mev[2].to_f64(),
                ],
                errs,
            );
            let dd_1_2 = match ws.outputs() {
                NetWorkOutputs::Molar { d_dydt_dy, .. } => d_dydt_dy[1],
                NetWorkOutputs::DirectCgs { .. } => panic!("expected Molar"),
            };
            tbl.check_r3(
                "DERIVS",
                "do_in_out_dir",
                "dy_1_3",
                0,
                [dydt_q[0][0].to_f64(), dydt_q[2][0].to_f64(), dd_1_2],
                errs,
            );

            do_in_out_neu(
                &g,
                &mut ws,
                &mut dydt_q,
                &mut eps_mev,
                0,
                1.0e-100,
                1,
                [1, 0, 0],
                [1.0, 0.0, 0.0],
                1,
                [1, 0, 0],
                [1.0, 0.0, 0.0],
                [1, 0, 0],
                [1.0, 0.0, 0.0],
                1.5,
                0.4,
                0.01,
                0.02,
                false,
                false,
            )
            .unwrap();
            tbl.check_r3(
                "DERIVS",
                "do_in_out_neu_floor",
                "rates",
                0,
                [ws.raw_rate[0], ws.screened_rate[0], ws.eps_nuc_rate[0]],
                errs,
            );
        }
    }
}

fn verify_approx21(tbl: &mut OracleTable, errs: &mut Vec<String>) {
    let nuclides = NuclideCatalog::builtin_ref();
    let nets = [
        "approx21.net",
        "approx21_plus_co56.net",
        "approx21_cr60_plus_co56.net",
    ];
    let lts = [7.8_f64, 8.9, 9.477_121_254_719_663, 9.6, 9.85];
    let lrs = [2.0_f64, 5.5, 6.5, 7.2, 8.4];

    for (inet, net_name) in nets.iter().enumerate() {
        let mut parsed = ParsedNetDef::parse_from_name(net_name).unwrap();
        parsed.mark_approx21().unwrap();
        let mut g = NetGeneralInfo::from_parsed(parsed).unwrap();
        let ni = g.num_isos;
        let nr = g.num_reactions;
        let tot_r = approx21_num_reactions(g.add_co56_to_approx21);
        let idx = Approx21Indices::from_net(&g);
        let idx2 = Approx21Indices::try_from_net(&g).unwrap();
        assert_eq!(idx.ih1, idx2.ih1);

        let mut x: Vec<f64> = (1..=ni)
            .map(|k| {
                (1.0 / (ni as f64)
                    + 0.002 * ((k as isize - (ni / 2) as isize) as f64))
                    .max(1.0e-4)
            })
            .collect();
        let sx: f64 = x.iter().sum();
        for xi in &mut x {
            *xi /= sx;
        }
        let rf = vec![1.0; nr];
        let (rqs, rnqs) = build_rqs_tables(&g);
        let comp =
            get_composition_info(nuclides, &g.chem_id, &x, true).unwrap();

        let (qt_fe56ec, qn_fe56ec) = get_qs_rfe56ec(&g).unwrap();
        tbl.check_r3(
            "APPROX21",
            &format!("a21_qs_{}", inet + 1),
            "rfe56ec_q",
            0,
            [qt_fe56ec, qn_fe56ec, g.fe56ec_n_neut as f64],
            errs,
        );

        let mut y = vec![0.0; ni];
        for (it, &lt) in lts.iter().enumerate() {
            let lr = lrs[it];
            let temp = exp10(lt);
            let rho = exp10(lr);
            let eta = if it < 2 { -2.0 } else { 4.5 };
            g.use_3a_fl87 = (it + inet) % 2 == 0;
            let cid = format!("a21_n{}_t{}", inet + 1, it + 1);
            let res_q = net_get_with_qs(
                &g,
                false,
                &x,
                temp,
                lt,
                rho,
                lr,
                comp.abar,
                comp.zbar,
                comp.z2bar,
                comp.ye,
                eta,
                0.2,
                0.1,
                &rf,
                if it < 3 { 0.5 } else { 1.4 },
                &rqs,
                &rnqs,
                ScreeningMode::Chugunov,
            )
            .unwrap();
            let res = &res_q.eval;
            if inet == 0 && it == 0 {
                let ng = net_get(
                    &g,
                    false,
                    &x,
                    temp,
                    lt,
                    rho,
                    lr,
                    comp.abar,
                    comp.zbar,
                    comp.z2bar,
                    comp.ye,
                    eta,
                    0.2,
                    0.1,
                    &rf,
                    0.5,
                    ScreeningMode::Chugunov,
                )
                .unwrap();
                assert_eq!(
                    ng.eps_nuc.unwrap().to_bits(),
                    res.eps_nuc.unwrap().to_bits()
                );
                assert_eq!(
                    ng.eps_neu_total.unwrap().to_bits(),
                    res.eps_neu_total.unwrap().to_bits()
                );
                assert_eq!(
                    ng.dxdt.as_ref().unwrap()[0].to_bits(),
                    res.dxdt.as_ref().unwrap()[0].to_bits()
                );

                let mut ws_a21 = NetWorkState::new(&g);
                let mut dydt_a21 = vec![[Quad::ZERO; 3]; ni];
                let (e_nuc, e_dt, e_drho, e_neu) = eval_net_with_work(
                    &g,
                    &mut ws_a21,
                    &mut dydt_a21,
                    false,
                    &x,
                    temp,
                    lt,
                    rho,
                    lr,
                    comp.abar,
                    comp.zbar,
                    comp.z2bar,
                    comp.ye,
                    eta,
                    0.2,
                    0.1,
                    &rf,
                    0.5,
                    ScreeningMode::Chugunov,
                    g.use_3a_fl87,
                    g.use_suzuki_weak_rates,
                )
                .unwrap();
                let (e_dt, e_drho) =
                    (e_dt.expect("e_dt"), e_drho.expect("e_drho"));
                assert_eq!(e_nuc.to_bits(), res.eps_nuc.unwrap().to_bits());
                assert_eq!(
                    e_drho.to_bits(),
                    res.d_eps_nuc_drho.unwrap().to_bits()
                );
                assert_eq!(e_dt.to_bits(), res.d_eps_nuc_dt.unwrap().to_bits());
                assert_eq!(
                    e_neu.to_bits(),
                    res.eps_neu_total.unwrap().to_bits()
                );

                let a21_res = eval_net_approx21_procs(
                    &g,
                    &mut ws_a21,
                    false,
                    false,
                    temp,
                    lt,
                    rho,
                    lr,
                    comp.abar,
                    comp.zbar,
                    comp.z2bar,
                    comp.ye,
                    eta,
                    0.5,
                    ScreeningMode::Chugunov.into(),
                    g.use_3a_fl87,
                )
                .unwrap();
                assert_eq!(
                    a21_res.eps_nuc.unwrap().to_bits(),
                    res.eps_nuc.unwrap().to_bits()
                );
                assert_eq!(
                    a21_res.eps_neu_total.unwrap().to_bits(),
                    res.eps_neu_total.unwrap().to_bits()
                );
                assert_eq!(
                    a21_res.dxdt.as_ref().unwrap()[0].to_bits(),
                    res.dxdt.as_ref().unwrap()[0].to_bits()
                );
            }
            tbl.check_r3(
                "APPROX21",
                &cid,
                "eps",
                0,
                [
                    res.eps_nuc.unwrap(),
                    res.d_eps_nuc_dt.unwrap(),
                    res.d_eps_nuc_drho.unwrap(),
                ],
                errs,
            );
            tbl.check_r1(
                "APPROX21",
                &cid,
                "neu",
                0,
                res.eps_neu_total.unwrap(),
                errs,
            );
            tbl.check_r3(
                "APPROX21",
                &cid,
                "cats_pp_cno_3a",
                0,
                [
                    res.eps_nuc_categories.as_ref().unwrap()[0],
                    res.eps_nuc_categories.as_ref().unwrap()[1],
                    res.eps_nuc_categories.as_ref().unwrap()[2],
                ],
                errs,
            );
            for k in 0..ni {
                if k < 6 || k >= ni - 4 {
                    let fld = format!("iso_{}", k + 1);
                    tbl.check_r3(
                        "APPROX21",
                        &cid,
                        &fld,
                        0,
                        [
                            res.dxdt.as_ref().unwrap()[k],
                            res.d_dxdt_dt.as_ref().unwrap()[k],
                            res.d_dxdt_drho.as_ref().unwrap()[k],
                        ],
                        errs,
                    );
                    tbl.check_r1(
                        "APPROX21",
                        &cid,
                        &format!("{fld}_deps"),
                        0,
                        res.d_eps_nuc_dx.as_ref().unwrap()[k],
                        errs,
                    );
                }
            }
            tbl.check_r3(
                "APPROX21",
                &cid,
                "jac_corner",
                0,
                [
                    res.d_dxdt_dx.as_ref().unwrap()[0],
                    res.d_dxdt_dx.as_ref().unwrap()[ni - 1],
                    res.d_dxdt_dx.as_ref().unwrap()[(ni - 1) * ni + (ni - 1)],
                ],
                errs,
            );

            let mut ws = NetWorkState::new(&g);
            set_molar_abundances(&g, &mut ws, &x).unwrap();
            y.copy_from_slice(&ws.y[..ni]);
            let mut rat0 = res.rate_screened[..tot_r].to_vec();
            let mut drdt = vec![0.0; tot_r];
            let mut drdd = vec![0.0; tot_r];
            let mut dydt_q = vec![[Quad::ZERO; 3]; ni];
            eval_net_with_work_and_qs(
                &g,
                &mut ws,
                &mut dydt_q,
                false,
                &x,
                temp,
                lt,
                rho,
                lr,
                comp.abar,
                comp.zbar,
                comp.z2bar,
                comp.ye,
                eta,
                0.2,
                0.1,
                &rf,
                if it < 3 { 0.5 } else { 1.4 },
                &rqs,
                &rnqs,
                ScreeningMode::Chugunov,
                g.use_3a_fl87,
                false,
            )
            .unwrap();
            rat0.copy_from_slice(&ws.rate_screened[..tot_r]);
            drdt.copy_from_slice(&ws.rate_screened_dt[..tot_r]);
            drdd.copy_from_slice(&ws.rate_screened_drho[..tot_r]);
            let mut dr1 = vec![0.0; tot_r];
            let mut dr2 = vec![0.0; tot_r];
            let mut conv_3a = QCONV * rqs[g.reactions[0].id - 1];
            for r in &g.reactions {
                if r.name == "r_he4_he4_he4_to_c12" {
                    conv_3a = QCONV * rqs[r.id - 1];
                }
            }
            approx21_special_reactions(
                &idx,
                temp,
                rho,
                comp.abar,
                comp.zbar,
                &y,
                g.use_3a_fl87,
                conv_3a,
                &mut rat0,
                &mut drdt,
                &mut drdd,
                &mut dr1,
                &mut dr2,
            )
            .unwrap();

            let mut dydt1 = vec![0.0; ni];
            let mut dydt2 = vec![0.0; ni];
            approx21_dydt(
                &idx,
                &y,
                &rat0,
                &rat0,
                false,
                g.fe56ec_fake_factor,
                g.min_t_for_fe56ec_fake_factor,
                g.fe56ec_n_neut,
                temp,
                rho,
                &mut dydt1,
            )
            .unwrap();
            approx21_dydt(
                &idx,
                &y,
                &rat0,
                &drdt,
                true,
                g.fe56ec_fake_factor,
                g.min_t_for_fe56ec_fake_factor,
                g.fe56ec_n_neut,
                temp,
                rho,
                &mut dydt2,
            )
            .unwrap();

            let mut dfdy = vec![0.0; ni * ni];
            approx21_dfdy(
                &idx,
                ni,
                &y,
                &rat0,
                &dr1,
                &dr2,
                g.fe56ec_fake_factor,
                g.min_t_for_fe56ec_fake_factor,
                g.fe56ec_n_neut,
                temp,
                &mut dfdy,
            );

            let mut dfdt = vec![0.0; ni];
            let mut dfdrho = vec![0.0; ni];
            let mut depstot_dy = vec![0.0; ni];
            approx21_dfdt_dfdrho(
                &idx,
                ni,
                &y,
                &rat0,
                &drdt,
                &drdd,
                &g.mion,
                g.fe56ec_fake_factor,
                g.min_t_for_fe56ec_fake_factor,
                g.fe56ec_n_neut,
                temp,
                rho,
                &dfdy,
                &mut dfdt,
                &mut dfdrho,
                &mut depstot_dy,
            )
            .unwrap();

            let fii = approx21_eval_ppii_fraction(&idx, &y, &rat0);
            let mut eps_cats = [0.0; NUM_CATEGORIES];
            let (eps_tot, eps_neu_d) = approx21_eps_info(
                &g,
                &idx,
                &y,
                &dydt1,
                &rat0,
                fii,
                temp,
                false,
                &mut eps_cats,
            );

            let mut deps_dy = vec![0.0; ni];
            approx21_d_epsneu_dy(&idx, &y, &rat0, &mut deps_dy);

            let dc = format!("{cid}_dir");
            tbl.check_r3(
                "APPROX21",
                &dc,
                "fii_epstot_neu",
                0,
                [fii, eps_tot, eps_neu_d],
                errs,
            );
            tbl.check_r3(
                "APPROX21",
                &dc,
                "dydt1_123",
                0,
                [dydt1[0], dydt1[1], dydt1[2]],
                errs,
            );
            tbl.check_r3(
                "APPROX21",
                &dc,
                "dydt2_123",
                0,
                [dydt2[0], dydt2[1], dydt2[2]],
                errs,
            );
            tbl.check_r3(
                "APPROX21",
                &dc,
                "dfdt_rho_tot_1",
                0,
                [dfdt[0], dfdrho[0], depstot_dy[0]],
                errs,
            );
            tbl.check_r3(
                "APPROX21",
                &dc,
                "depsneu_123",
                0,
                [deps_dy[0], deps_dy[1], deps_dy[3]],
                errs,
            );

            let mut wkr_r = vec![0.0_f64; tot_r];
            let mut wkr_dt = vec![0.0_f64; tot_r];
            let mut wkr_dd = vec![0.0_f64; tot_r];
            approx21_weak_rates(
                &idx,
                &mut wkr_r,
                &mut wkr_dt,
                &mut wkr_dd,
                temp,
                rho,
                comp.ye,
                eta,
                if it < 3 { 0.5 } else { 1.4 },
                None,
                |_| None,
            )
            .unwrap();
            tbl.check_r3(
                "APPROX21",
                &format!("{cid}_wkr"),
                "wk_tail3",
                0,
                [wkr_r[tot_r - 3], wkr_r[tot_r - 2], wkr_r[tot_r - 1]],
                errs,
            );
        }

        let mut rat0 = vec![1.0e-40; tot_r];
        let mut drdt = vec![0.0; tot_r];
        let mut drdd = vec![0.0; tot_r];
        approx21_pa_pg_fractions(&idx, &mut rat0, &mut drdt, &mut drdd);
        let fii = approx21_eval_ppii_fraction(&idx, &y, &rat0);
        tbl.check_r3(
            "APPROX21",
            &format!("a21_n{}_edge_pgpa", inet + 1),
            "fii_05",
            0,
            [fii, rat0[nr], drdt[nr]],
            errs,
        );

        y.fill(0.02);
        rat0.fill(100.0);
        drdt.fill(1.0);
        drdd.fill(2.0);
        let mut dr1 = vec![0.0; tot_r];
        let mut dr2 = vec![0.0; tot_r];
        approx21_special_reactions(
            &idx, 3.0e9, 1.0e7, comp.abar, comp.zbar, &y, false, 1.0,
            &mut rat0, &mut drdt, &mut drdd, &mut dr1, &mut dr2,
        )
        .unwrap();
        tbl.check_r3(
            "APPROX21",
            &format!("a21_n{}_edge_bcap", inet + 1),
            "r1_dr1_dt",
            0,
            [rat0[0], dr1[0], drdt[0]],
            errs,
        );

        let ro = eval_net_with_qs(
            &g,
            true,
            true,
            &x,
            exp10(8.9),
            8.9,
            exp10(5.5),
            5.5,
            comp.abar,
            comp.zbar,
            comp.z2bar,
            comp.ye,
            0.0,
            0.0,
            0.0,
            &rf,
            1.0,
            &rqs,
            &rnqs,
            ScreeningMode::Extended,
            g.use_3a_fl87,
            false,
            false,
        )
        .unwrap();
        tbl.check_r3(
            "APPROX21",
            &format!("{net_name}_ro"),
            "r_1_end",
            0,
            [
                ro.rate_raw[0],
                ro.rate_screened[0],
                ro.rate_screened[nr - 1],
            ],
            errs,
        );

        let sym = net_get_symbolic_d_dxdt_dx(
            &g,
            &x,
            exp10(8.9),
            8.9,
            exp10(5.5),
            5.5,
            comp.abar,
            comp.zbar,
            comp.z2bar,
            comp.ye,
            0.0,
            0.0,
            0.0,
            &rf,
            1.0,
            ScreeningMode::Extended,
        )
        .unwrap();
        tbl.check_r3(
            "APPROX21",
            &format!("{net_name}_sym"),
            "j11_end",
            0,
            [sym[0], sym[(ni - 1) * ni], sym[(ni - 1) * ni + (ni - 1)]],
            errs,
        );
    }
}

fn verify_stepper(tbl: &mut OracleTable, errs: &mut Vec<String>) {
    let nvar = 5;
    let mut qcol = vec![[0.0_f64; 14]; nvar];
    let mut xarr = [0.0_f64; 14];
    let mut d = vec![0.0_f64; nvar];
    let mut yest = [0.0_f64; 5];
    let mut yz = [0.0_f64; 5];
    let mut dy = [0.0_f64; 5];
    for iest in 1..=7 {
        let xest = 1.0 / ((iest * iest) as f64);
        for j in 0..nvar {
            yest[j] = math_sin((j + 1) as f64 * 0.3)
                + ((j + 1) as f64) * xest
                + 0.1 * xest * xest;
        }
        if iest == 1 {
            yest[4] = f64::from_bits(BITS_NEG_ZERO);
        }
        net_pzextr(
            iest, xest, &yest, &mut yz, &mut dy, nvar, &mut qcol, &mut xarr,
            &mut d,
        )
        .unwrap();
        let cid = format!("pz_iest_{iest}");
        tbl.check_r3("STEPPER", &cid, "yz_012", 0, [yz[0], yz[1], yz[2]], errs);
        tbl.check_r3("STEPPER", &cid, "yz_34", 0, [yz[3], yz[4], 0.0], errs);
        tbl.check_r3("STEPPER", &cid, "dy_012", 0, [dy[0], dy[1], dy[2]], errs);
        tbl.check_r3("STEPPER", &cid, "dy_34", 0, [dy[3], dy[4], 0.0], errs);
    }

    let y0 = [0.7_f64, 0.3];
    let dydx = [-0.7_f64, -0.6];
    let dfdy = [-1.0_f64, 0.0, 0.0, -2.0];
    let mut yout = [0.0_f64; 2];
    let mut dmat = [0.0_f64; 4];
    let mut ipiv = [0usize; 2];
    let mut del = [0.0_f64; 2];
    let mut ytemp = [0.0_f64; 2];
    let mut derivs = |_x: f64,
                      y: &mut [f64],
                      dy: &mut [f64],
                      _w: &mut ()|
     -> Result<(), spyres_net::types::NetError> {
        for i in 0..y.len() {
            dy[i] = -((i + 1) as f64) * y[i];
        }
        Ok(())
    };
    let mut jakob = |_x: f64,
                     _y: &mut [f64],
                     j: &mut [f64],
                     _w: &mut ()|
     -> Result<(), spyres_net::types::NetError> {
        j.fill(0.0);
        j[0] = -1.0;
        j[3] = -2.0;
        Ok(())
    };
    simpr(
        &y0,
        &dydx,
        2,
        0.0,
        0.1,
        2,
        &mut yout,
        &dfdy,
        &mut dmat,
        &mut ipiv,
        &mut del,
        &mut ytemp,
        &mut (),
        &mut derivs,
    )
    .unwrap();
    tbl.check_r3(
        "STEPPER",
        "simpr_lin2",
        "yout",
        0,
        [yout[0], yout[1], 0.0],
        errs,
    );

    let mut y_st = [0.7_f64, 0.3];
    let dydx_st = [-0.7_f64, -0.6];
    let yscal = [1.0_f64, 1.0];
    let mut x_st = 0.0_f64;
    let mut hdid = 0.0_f64;
    let mut hnext = 0.0_f64;
    let mut st = StifbsState::default();
    let mut dfdy_st = [0.0_f64; 4];
    stifbs(
        &mut y_st,
        &dydx_st,
        2,
        &mut x_st,
        0.05,
        1.0e-8,
        &yscal,
        &mut hdid,
        &mut hnext,
        &mut st,
        &mut dfdy_st,
        &mut dmat,
        &mut (),
        &mut derivs,
        &mut jakob,
    )
    .unwrap();
    tbl.check_r3(
        "STEPPER",
        "stifbs_lin2",
        "y_hdid",
        0,
        [y_st[0], y_st[1], hdid],
        errs,
    );

    let mut y_ni = [0.7_f64, 0.3];
    let mut hook = |_nstp: usize, _t: f64, _y: &[f64]| Ok(());
    let (nok, nbad, nstp) = netint_with_hook(
        0.0,
        1.0e-3,
        1.0e-15,
        1000,
        0.5,
        &mut y_ni,
        1.0e-8,
        2,
        2,
        1.0e-10,
        &mut dfdy_st,
        &mut dmat,
        &mut (),
        &mut derivs,
        &mut jakob,
        &mut hook,
    )
    .unwrap();
    tbl.check_i3(
        "STEPPER",
        "netint_lin2",
        "cnts",
        0,
        nok as i64,
        nbad as i64,
        nstp as i64,
        errs,
    );
    tbl.check_r3(
        "STEPPER",
        "netint_lin2",
        "y",
        0,
        [y_ni[0], y_ni[1], 0.0],
        errs,
    );

    // Coupled 3x3 ODE requiring LU partial pivoting (`simpr_c3` / `netint_c3`).
    let y30 = [0.6_f64, 0.3, 0.1];
    let mut dy3 = [0.0_f64; 3];
    let mut yout3 = [0.0_f64; 3];
    let mut dm3 = [0.0_f64; 9];
    let mut ip3 = [0usize; 3];
    let mut del3 = [0.0_f64; 3];
    let mut yt3 = [0.0_f64; 3];
    let mut c3_derivs = |_x: f64,
                         y: &mut [f64],
                         dy: &mut [f64],
                         _w: &mut ()|
     -> Result<(), spyres_net::types::NetError> {
        dy[0] = -0.1 * y[0] + 2.4 * y[1] - 0.7 * y[2];
        dy[1] = 3.1 * y[0] - 1.5 * y[1] + 0.9 * y[2];
        dy[2] = -0.6 * y[0] + 1.8 * y[1] - 4.2 * y[2];
        Ok(())
    };
    let mut c3_jakob = |_x: f64,
                        _y: &mut [f64],
                        j: &mut [f64],
                        _w: &mut ()|
     -> Result<(), spyres_net::types::NetError> {
        j.copy_from_slice(&[-0.1, 2.4, -0.7, 3.1, -1.5, 0.9, -0.6, 1.8, -4.2]);
        Ok(())
    };
    let mut y3_in = y30;
    c3_derivs(0.0, &mut y3_in, &mut dy3, &mut ()).unwrap();
    let mut j3 = [0.0_f64; 9];
    c3_jakob(0.0, &mut y3_in, &mut j3, &mut ()).unwrap();
    simpr(
        &y30,
        &dy3,
        3,
        0.0,
        0.05,
        4,
        &mut yout3,
        &j3,
        &mut dm3,
        &mut ip3,
        &mut del3,
        &mut yt3,
        &mut (),
        &mut c3_derivs,
    )
    .unwrap();
    tbl.check_r3(
        "STEPPER",
        "simpr_c3",
        "yout",
        0,
        [yout3[0], yout3[1], yout3[2]],
        errs,
    );
    let mut y3_ni = y30;
    let (nok3, nbad3, nstp3) = netint(
        0.0,
        1.0e-2,
        1.0e-15,
        1000,
        0.2,
        &mut y3_ni,
        1.0e-8,
        3,
        3,
        1.0e-10,
        &mut j3,
        &mut dm3,
        &mut (),
        &mut c3_derivs,
        &mut c3_jakob,
    )
    .unwrap();
    tbl.check_i3(
        "STEPPER",
        "netint_c3",
        "cnts",
        0,
        nok3 as i64,
        nbad3 as i64,
        nstp3 as i64,
        errs,
    );
    tbl.check_r3(
        "STEPPER",
        "netint_c3",
        "y",
        0,
        [y3_ni[0], y3_ni[1], y3_ni[2]],
        errs,
    );
}

#[test]
fn net_r2_oracles_bit_exact_and_complete() {
    let mut tbl = OracleTable::load(&oracle_tsv_path());
    assert_eq!(
        tbl.headers.get("mesa_version").map(String::as_str),
        Some("r26.4.1")
    );
    assert_eq!(
        tbl.headers.get("mesa_git_commit").map(String::as_str),
        Some("c8c202662922a22b3efefa824473ad615c623afd")
    );
    assert_eq!(
        tbl.headers.get("math_backend").map(String::as_str),
        Some("CRMATH")
    );

    let mut errs = Vec::new();
    verify_util(&mut tbl, &mut errs);
    verify_init(&mut tbl, &mut errs);
    verify_screen(&mut tbl, &mut errs);
    verify_weak(&mut tbl, &mut errs);
    verify_derivs(&mut tbl, &mut errs);
    verify_approx21(&mut tbl, &mut errs);
    verify_stepper(&mut tbl, &mut errs);

    tbl.assert_all_consumed();
    if !errs.is_empty() {
        let mut by_sec: std::collections::BTreeMap<String, Vec<&String>> =
            std::collections::BTreeMap::new();
        let mut by_case: std::collections::BTreeMap<String, (usize, String)> =
            std::collections::BTreeMap::new();
        for e in &errs {
            let parts: Vec<&str> = e.split('/').collect();
            let sec = parts.first().copied().unwrap_or("?").to_string();
            let cid = parts.get(1).copied().unwrap_or("?");
            let key = format!("{sec}/{cid}");
            by_case
                .entry(key)
                .and_modify(|entry| entry.0 += 1)
                .or_insert_with(|| (1, (*e).clone()));
            by_sec.entry(sec).or_default().push(e);
        }
        let mut msg = format!("bit-exact mismatches ({}):\n", errs.len());
        for (sec, list) in &by_sec {
            let _ = writeln!(msg, "=== {sec}: {} errors ===", list.len());
            for (k, (cnt, sample)) in &by_case {
                if k.starts_with(&format!("{sec}/")) {
                    let _ = writeln!(msg, "  {k} ({cnt}x): {sample}");
                }
            }
        }
        panic!("{msg}");
    }
}
