// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-exact verification of `#1254` (`#886`, `#1160`, `#1162`) fixes against compiled
//! MESA `26.4.1` `libeos.a` hex oracles
//! (`benchmarks/fortran_mesa/eos_parity_1254_oracles/`).
// Names mirror the upstream Fortran driver's variables.
#![allow(clippy::similar_names)]

use std::collections::BTreeSet;

use spyres_autodiff::{AutoDiffReal2VarOrder1, AutoDiffReal2VarOrder3};
use spyres_const::PI;
use spyres_eos::cms::{locate_cms_log_rho, locate_cms_log_t};
use spyres_eos::helm::{H_ETOT, H_PTOT, H_XNE};
use spyres_eos::pc::blin::blin9b;
use spyres_eos::pc::coulomb_ion::{fharm12, fition9, hlfit12};
use spyres_eos::pc::coulomb_screen::{cormix, fscr_liq8, fscr_sol8};
use spyres_eos::pc::elect::{elect11b, sommerf, try_elect11};
use spyres_eos::pc::excor::excor7;
use spyres_eos::pc::excor_table::get_excor7;
use spyres_eos::pc::ferinv::{ferinv7, fermi10, fermi10_clamped_xmax};
use spyres_eos::skye::coulomb_liquid::ocp_liquid_screening_free_energy_correction;
use spyres_eos::skye::coulomb_solid::{
    ocp_solid_screening_free_energy_correction, solid_mixing_rule_correction,
};
use spyres_eos::{
    compute_f_rad, eos_dt_get_component, eos_gamma_de_get, eos_gamma_de_get_pt,
    eos_gamma_dp_get_et, eos_gamma_dt_get, eos_gamma_dt_get_p_energy,
    eos_gamma_prho_get_t_energy, eos_gamma_pt_get, eos_gamma_pt_get_rho_energy,
    eos_get_helm_results, eval_cms_eos_from_weights, extrapolate_free_energy,
    get1_eosdt_for_x, get1_eosdt_results, get_cms_alfa, get_free_eos_alfa,
    get_helm_alfa, get_helm_results, get_ideal_alfa, get_pc_alfa, get_pt_args,
    get_skye_alfa, get_skye_alfa_simple, helmeos2, locate_log_q, locate_log_t,
    nonideal_corrections, pack_for_export, radiation_energy,
    radiation_pressure, test_one_eosdt_component,
    try_eos_gamma_de_get_with_log10, try_get_skye_alfa_simple, CmsConfig,
    CmsTableSet, EosComponent, EosConfig, EosDtTableKind, EosDtTableSet,
    EosError, FreeEosConfig, HelmConfig, HelmTable, PcConfig, SkyeConfig,
    SkyeSolidMixingRule, H_VALID, I_FRAC_CMS, I_FRAC_FREE_EOS, I_FRAC_HELM,
    I_FRAC_IDEAL, I_FRAC_OPAL_SCVH, I_FRAC_PC, I_FRAC_SKYE, I_LN_E,
    I_LN_FREE_E, I_LN_PGAS, I_LN_S, NUM_EOS_BASIC_RESULTS, NUM_HELM_RESULTS,
};
use spyres_math::{log, log10, pow};

const ORACLE_TSV: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../benchmarks/fortran_mesa/eos_parity_1254_oracles/mesa_26_4_1_eos_parity_1254_oracles.tsv"
));

/// Upstream `Get_Skye_alfa_simple` leaves `blend_logRho`/`blend_logT`
/// uninitialized on these `NaN` inputs (`skye.f90:148-166`, `DECISIONS #43`,
/// `#1272`), so SPYRES rejects them with `Err(EosError::InvalidState)`
/// instead of comparing against Fortran stack garbage.
const UNINITIALIZED_SKYE_SIMPLE_CASES: [&str; 2] =
    ["skye_lr_nan", "skye_lt_nan"];

fn parse_hex(s: &str) -> u64 {
    u64::from_str_radix(s.trim_start_matches("0x"), 16)
        .expect("valid 64-bit IEEE-754 hex token")
}

fn assert_bits(label: &str, actual: f64, expected_bits: u64) {
    let actual_bits = actual.to_bits();
    assert_eq!(
        actual_bits,
        expected_bits,
        "{label}: expected {exp:.17e} (0x{expected_bits:016X}), got {actual:.17e} (0x{actual_bits:016X})",
        exp = f64::from_bits(expected_bits),
    );
}

#[derive(Default)]
struct OracleTracker {
    consumed_rec: BTreeSet<(String, String, String)>,
    consumed_prez: BTreeSet<u32>,
}

impl OracleTracker {
    fn new() -> Self {
        Self::default()
    }

    fn rec_row(
        &mut self,
        section: &str,
        case_id: &str,
        field: &str,
    ) -> (i32, [u64; 3]) {
        for line in ORACLE_TSV.lines() {
            if line.starts_with('#') || line.is_empty() {
                continue;
            }
            let cols: Vec<&str> = line.split('\t').collect();
            if cols.len() == 8
                && cols[0] == "REC"
                && cols[1] == section
                && cols[2] == case_id
                && cols[3] == field
            {
                let ierr = cols[4].parse::<i32>().expect("ierr");
                self.consumed_rec.insert((
                    section.to_string(),
                    case_id.to_string(),
                    field.to_string(),
                ));
                return (
                    ierr,
                    [
                        parse_hex(cols[5]),
                        parse_hex(cols[6]),
                        parse_hex(cols[7]),
                    ],
                );
            }
        }
        panic!("missing REC row: {section} {case_id} {field}");
    }

    fn prez_rows(&mut self) -> Vec<(u32, [u64; 18])> {
        let mut out = Vec::new();
        for line in ORACLE_TSV.lines() {
            if line.starts_with('#') || line.is_empty() {
                continue;
            }
            let cols: Vec<&str> = line.split('\t').collect();
            if cols.len() == 20 && cols[0] == "PREZ" {
                let iz = cols[1].parse::<u32>().expect("iz");
                let mut vals = [0_u64; 18];
                for (idx, v) in vals.iter_mut().enumerate() {
                    *v = parse_hex(cols[2 + idx]);
                }
                self.consumed_prez.insert(iz);
                out.push((iz, vals));
            }
        }
        assert_eq!(out.len(), 42, "expected 42 PREZ sample rows");
        out
    }

    fn assert_ad1(
        &mut self,
        section: &str,
        case_id: &str,
        field: &str,
        ad: AutoDiffReal2VarOrder1,
    ) {
        let (ierr, hex) = self.rec_row(section, case_id, field);
        assert_eq!(ierr, 0, "{section}:{case_id}:{field} expected ierr=0");
        assert_bits(&format!("{case_id}.{field}.val"), ad.val, hex[0]);
        assert_bits(&format!("{case_id}.{field}.d1_0"), ad.d1[0], hex[1]);
        assert_bits(&format!("{case_id}.{field}.d1_1"), ad.d1[1], hex[2]);
    }

    fn assert_ad3(
        &mut self,
        section: &str,
        case_id: &str,
        prefix: &str,
        ad: AutoDiffReal2VarOrder3,
    ) {
        let f1 = format!("{prefix}_d1");
        let (_, h1) = self.rec_row(section, case_id, &f1);
        assert_bits(&format!("{case_id}.{f1}.val"), ad.val, h1[0]);
        assert_bits(&format!("{case_id}.{f1}.d1val1"), ad.d1val1, h1[1]);
        assert_bits(&format!("{case_id}.{f1}.d1val2"), ad.d1val2, h1[2]);

        let f2 = format!("{prefix}_d2");
        let (_, h2) = self.rec_row(section, case_id, &f2);
        assert_bits(&format!("{case_id}.{f2}.d2val1"), ad.d2val1, h2[0]);
        assert_bits(
            &format!("{case_id}.{f2}.d1val1_d1val2"),
            ad.d1val1_d1val2,
            h2[1],
        );
        assert_bits(&format!("{case_id}.{f2}.d2val2"), ad.d2val2, h2[2]);

        let f3a = format!("{prefix}_d3a");
        let (_, h3a) = self.rec_row(section, case_id, &f3a);
        assert_bits(&format!("{case_id}.{f3a}.d3val1"), ad.d3val1, h3a[0]);
        assert_bits(
            &format!("{case_id}.{f3a}.d2val1_d1val2"),
            ad.d2val1_d1val2,
            h3a[1],
        );
        assert_bits(
            &format!("{case_id}.{f3a}.d1val1_d2val2"),
            ad.d1val1_d2val2,
            h3a[2],
        );

        let f3b = format!("{prefix}_d3b");
        let (_, h3b) = self.rec_row(section, case_id, &f3b);
        assert_bits(&format!("{case_id}.{f3b}.d3val2"), ad.d3val2, h3b[0]);
    }

    fn assert_all_rows_consumed(&self) {
        let mut all_rec = BTreeSet::new();
        let mut all_prez = BTreeSet::new();
        for line in ORACLE_TSV.lines() {
            if line.starts_with('#') || line.is_empty() {
                continue;
            }
            let cols: Vec<&str> = line.split('\t').collect();
            match cols[0] {
                "REC" => {
                    assert_eq!(cols.len(), 8);
                    all_rec.insert((
                        cols[1].to_string(),
                        cols[2].to_string(),
                        cols[3].to_string(),
                    ));
                }
                "PREZ" => {
                    assert_eq!(cols.len(), 20);
                    all_prez.insert(cols[1].parse::<u32>().expect("iz"));
                }
                other => panic!("unexpected TSV row tag {other}"),
            }
        }
        assert_eq!(all_rec.len(), 222, "expected 222 REC rows");
        assert_eq!(all_prez.len(), 42, "expected 42 PREZ rows");
        assert_eq!(all_rec.len() + all_prez.len(), 264);

        let expected_uninit: BTreeSet<(String, String, String)> =
            UNINITIALIZED_SKYE_SIMPLE_CASES
                .iter()
                .map(|cid| {
                    (
                        "ALFA".to_string(),
                        (*cid).to_string(),
                        "skye_simple".to_string(),
                    )
                })
                .collect();
        for key in &expected_uninit {
            assert!(all_rec.contains(key), "missing expected key {key:?}");
            assert!(
                !self.consumed_rec.contains(key),
                "uninitialized key {key:?} should not be bit-compared",
            );
        }

        let unconsumed_rec: Vec<_> = all_rec
            .difference(&self.consumed_rec)
            .filter(|k| !expected_uninit.contains(*k))
            .collect();
        assert!(
            unconsumed_rec.is_empty(),
            "unconsumed REC rows: {unconsumed_rec:?}",
        );
        let unconsumed_prez: Vec<_> =
            all_prez.difference(&self.consumed_prez).collect();
        assert!(
            unconsumed_prez.is_empty(),
            "unconsumed PREZ rows: {unconsumed_prez:?}",
        );
        assert_eq!(self.consumed_rec.len() + expected_uninit.len(), 222);
        assert_eq!(self.consumed_prez.len(), 42);
    }
}

fn check_886_cormix(tracker: &mut OracleTracker) {
    let rs0 = AutoDiffReal2VarOrder1::var1(0.05);
    let game0 = AutoDiffReal2VarOrder1::var2(12.0);
    let cases = [
        (
            "cormix_co_eip",
            cormix(
                rs0,
                game0,
                7.0,
                50.0,
                f64::midpoint(pow(6.0, 2.5), pow(8.0, 2.5)),
                f64::midpoint(pow(6.0, 5.0 / 3.0), pow(8.0, 5.0 / 3.0)),
                f64::midpoint(6.0 * pow(7.0, 1.5), 8.0 * pow(9.0, 1.5)),
            ),
        ),
        (
            "cormix_hhe_ocp",
            cormix(
                AutoDiffReal2VarOrder1::var1(1.0e-12),
                AutoDiffReal2VarOrder1::var2(0.5),
                1.5,
                2.5,
                f64::midpoint(1.0, pow(2.0, 2.5)),
                f64::midpoint(1.0, pow(2.0, 5.0 / 3.0)),
                0.0,
            ),
        ),
        (
            "cormix_pure_c12",
            cormix(
                rs0,
                AutoDiffReal2VarOrder1::var2(10.0),
                6.0,
                36.0,
                pow(6.0, 2.5),
                pow(6.0, 5.0 / 3.0),
                6.0 * pow(7.0, 1.5),
            ),
        ),
        (
            "cormix_rs_neg0",
            cormix(
                AutoDiffReal2VarOrder1::constant(-0.0),
                AutoDiffReal2VarOrder1::var2(2.0),
                7.0,
                50.0,
                134.8199,
                25.9073,
                163.65,
            ),
        ),
        (
            "cormix_game_tiny",
            cormix(
                rs0,
                AutoDiffReal2VarOrder1::var2(1.0e-12),
                7.0,
                50.0,
                134.8199,
                25.9073,
                163.65,
            ),
        ),
        (
            "cormix_game_large",
            cormix(
                rs0,
                AutoDiffReal2VarOrder1::var2(500.0),
                7.0,
                50.0,
                134.8199,
                25.9073,
                163.65,
            ),
        ),
    ];
    for (cid, out) in cases {
        for (fld, ad) in [
            ("f", out.f),
            ("u", out.u),
            ("p", out.p),
            ("s", out.s),
            ("cv", out.cv),
            ("pdt", out.pdt),
            ("pdr", out.pdr),
        ] {
            tracker.assert_ad1("CORMIX", cid, fld, ad);
        }
    }
}

fn check_1160_blend_alfa(tracker: &mut OracleTracker) {
    let ht = HelmTable::builtin().expect("builtin HELM table");
    let skye_cfg = SkyeConfig::default();
    let free_cfg = FreeEosConfig::default();
    let pc_cfg = PcConfig::default();
    let cms_cfg = CmsConfig::default();

    for (cid, lr, lt, ab, zb) in [
        ("skye_nominal", 2.0, 7.0, 12.0, 6.0),
        ("skye_blend", 3.0, 6.5, 12.0, 6.0),
        ("skye_lr_nan", f64::NAN, 7.0, 12.0, 6.0),
        ("skye_lt_nan", 2.0, f64::NAN, 12.0, 6.0),
        ("skye_lr_far_hi", 100.0, 7.0, 12.0, 6.0),
        ("skye_lr_far_lo", -100.0, 7.0, 12.0, 6.0),
        ("skye_abar_nan", 2.0, 7.0, f64::NAN, 6.0),
        ("skye_zbar_nan", 2.0, 7.0, 12.0, f64::NAN),
        ("skye_abar_tiny", 2.0, 7.0, 1.0e-12, 6.0),
    ] {
        let (a, d_temp, d_rho) = get_skye_alfa(ht, lr, lt, ab, zb);
        let (_, hex) = tracker.rec_row("ALFA", cid, "skye");
        assert_bits(&format!("{cid}.skye.a"), a, hex[0]);
        assert_bits(&format!("{cid}.skye.dat"), d_temp, hex[1]);
        assert_bits(&format!("{cid}.skye.dar"), d_rho, hex[2]);

        if UNINITIALIZED_SKYE_SIMPLE_CASES.contains(&cid) {
            let err = get_skye_alfa_simple(&skye_cfg, lr, lt)
                .expect_err("NaN logRho or logT must be rejected (#43, #1272)");
            assert!(matches!(err, EosError::InvalidState { .. }));
            let err_alias = try_get_skye_alfa_simple(&skye_cfg, lr, lt)
                .expect_err("NaN logRho or logT must be rejected (#43, #1272)");
            assert!(matches!(err_alias, EosError::InvalidState { .. }));
        } else {
            let (a_s, d_temp_s, d_rho_s) =
                get_skye_alfa_simple(&skye_cfg, lr, lt).expect("finite");
            let (_, hex_s) = tracker.rec_row("ALFA", cid, "skye_simple");
            assert_bits(&format!("{cid}.skye_simple.a"), a_s, hex_s[0]);
            assert_bits(&format!("{cid}.skye_simple.dat"), d_temp_s, hex_s[1]);
            assert_bits(&format!("{cid}.skye_simple.dar"), d_rho_s, hex_s[2]);
            assert_eq!(
                try_get_skye_alfa_simple(&skye_cfg, lr, lt).expect("finite"),
                (a_s, d_temp_s, d_rho_s),
            );
        }
    }

    for (cid, lr, lt) in [
        ("helm_nominal", 1.0, 6.0),
        ("helm_lr_nan", f64::NAN, 6.0),
        ("helm_lt_nan", 1.0, f64::NAN),
        ("helm_lr_far_hi", 100.0, 6.0),
        ("helm_lr_far_lo", -100.0, 6.0),
    ] {
        let (a, d_temp, d_rho) = get_helm_alfa(ht, lr, lt, 0.1);
        let (_, hex) = tracker.rec_row("ALFA", cid, "helm");
        assert_bits(&format!("{cid}.helm.a"), a, hex[0]);
        assert_bits(&format!("{cid}.helm.dat"), d_temp, hex[1]);
        assert_bits(&format!("{cid}.helm.dar"), d_rho, hex[2]);
    }

    for (cid, lr, lt) in [
        ("freeeos_lr_nan", f64::NAN, 6.0),
        ("freeeos_lt_nan", 1.0, f64::NAN),
    ] {
        let (a, d_temp, d_rho) = get_free_eos_alfa(&free_cfg, lr, lt, 0.02);
        let (_, hex) = tracker.rec_row("ALFA", cid, "alfa");
        assert_bits(&format!("{cid}.a"), a, hex[0]);
        assert_bits(&format!("{cid}.dat"), d_temp, hex[1]);
        assert_bits(&format!("{cid}.dar"), d_rho, hex[2]);
    }

    let (pc_a, pc_dtemp, pc_drho) =
        get_pc_alfa(&pc_cfg, f64::NAN, 6.0, 12.0, 6.0);
    let (_, hex_pc) = tracker.rec_row("ALFA", "pc_lr_nan", "alfa");
    assert_bits("pc_lr_nan.a", pc_a, hex_pc[0]);
    assert_bits("pc_lr_nan.dat", pc_dtemp, hex_pc[1]);
    assert_bits("pc_lr_nan.dar", pc_drho, hex_pc[2]);

    let (cms_a, cms_dtemp, cms_drho) =
        get_cms_alfa(&cms_cfg, f64::NAN, 6.0, 0.02);
    let (_, hex_cms) = tracker.rec_row("ALFA", "cms_lr_nan", "alfa");
    assert_bits("cms_lr_nan.a", cms_a, hex_cms[0]);
    assert_bits("cms_lr_nan.dat", cms_dtemp, hex_cms[1]);
    assert_bits("cms_lr_nan.dar", cms_drho, hex_cms[2]);
}

fn check_1160_q3_axis(tracker: &mut OracleTracker) {
    let tables = EosDtTableSet::builtin();
    let free_tbl = tables
        .get_table(EosDtTableKind::FreeEos, 1, 1)
        .expect("FreeEOS (1, 1)");

    for (cid, q, fld) in [
        ("locate_logq_nan", f64::NAN, "iq_q0_q1"),
        ("locate_logq_pinf", f64::INFINITY, "iq_q0_q1"),
        ("locate_logq_ninf", f64::NEG_INFINITY, "iq_q0_q1"),
    ] {
        let err = locate_log_q(&free_tbl, q, true).expect_err("ierr=-1");
        assert!(matches!(err, EosError::OffTable { .. }));
        let (iq, q0, _, q1) = locate_log_q(&free_tbl, q, false).expect("clamp");
        let (ierr, hex) = tracker.rec_row("AXIS", cid, fld);
        assert_eq!(ierr, -1);
        let iq_u32 = u32::try_from(iq).expect("iq fits u32");
        assert_bits(&format!("{cid}.iq"), f64::from(iq_u32), hex[0]);
        assert_bits(&format!("{cid}.q0"), q0, hex[1]);
        assert_bits(&format!("{cid}.q1"), q1, hex[2]);
    }
    let err_t = locate_log_t(&free_tbl, f64::NAN, true).expect_err("ierr=-1");
    assert!(matches!(err_t, EosError::OffTable { .. }));
    let (it, t0, _, t1) =
        locate_log_t(&free_tbl, f64::NAN, false).expect("clamp");
    let (ierr_t, hex_t) =
        tracker.rec_row("AXIS", "locate_logt_nan", "it_t0_t1");
    assert_eq!(ierr_t, -1);
    let it_u32 = u32::try_from(it).expect("it fits u32");
    assert_bits("locate_logt_nan.it", f64::from(it_u32), hex_t[0]);
    assert_bits("locate_logt_nan.t0", t0, hex_t[1]);
    assert_bits("locate_logt_nan.t1", t1, hex_t[2]);

    let cms_tables = CmsTableSet::builtin();
    let cms_x1 = cms_tables.get_table(1).expect("CMS X table 1");
    for (cid, lr) in [
        ("cms_logrho_nan", f64::NAN),
        ("cms_logrho_pinf", f64::INFINITY),
    ] {
        let (ir, r0, _, r1) =
            locate_cms_log_rho(&cms_x1, lr).expect("CMS clamp");
        let (ierr_r, hex_r) = tracker.rec_row("AXIS", cid, "ir_r0_r1");
        assert_eq!(ierr_r, 0);
        let ir_u32 = u32::try_from(ir).expect("ir fits u32");
        assert_bits(&format!("{cid}.ir"), f64::from(ir_u32), hex_r[0]);
        assert_bits(&format!("{cid}.r0"), r0, hex_r[1]);
        assert_bits(&format!("{cid}.r1"), r1, hex_r[2]);
    }
    let (it_c, tc0, _, tc1) =
        locate_cms_log_t(&cms_x1, f64::NAN).expect("CMS logT clamp");
    let (ierr_tc, hex_tc) = tracker.rec_row("AXIS", "cms_logt_nan", "it_t0_t1");
    assert_eq!(ierr_tc, 0);
    let it_c_u32 = u32::try_from(it_c).expect("it_c fits u32");
    assert_bits("cms_logt_nan.it", f64::from(it_c_u32), hex_tc[0]);
    assert_bits("cms_logt_nan.t0", tc0, hex_tc[1]);
    assert_bits("cms_logt_nan.t1", tc1, hex_tc[2]);

    let cms_cfg = CmsConfig::default();
    for (lr, lt) in [(f64::NAN, 5.0), (f64::INFINITY, 5.0), (0.0, f64::NAN)] {
        let out = eval_cms_eos_from_weights(
            cms_tables,
            &cms_cfg,
            1.0,
            1.0,
            lr,
            1.0e5,
            lt,
            &[1_usize],
        )
        .expect("CMS locate clamps box 1");
        assert!(out.res[I_LN_PGAS].is_finite());
    }
}

fn check_1160_excor_table_and_4d_x(tracker: &mut OracleTracker) {
    let tables = EosDtTableSet::builtin();
    for (cid, rs, g_e) in [
        ("excor7_tbl_nominal", 0.1, 1.0),
        ("excor7_tbl_rs_nan", f64::NAN, 1.0),
        ("excor7_tbl_game_nan", 0.1, f64::NAN),
        ("excor7_tbl_both_nan", f64::NAN, f64::NAN),
    ] {
        let interp = get_excor7(rs, g_e).expect("must not skip");
        let (flag_ierr, h_f) =
            tracker.rec_row("EXCOR_TBL", cid, "skip_ierr_fxc");
        assert_eq!(flag_ierr, 0);
        assert_bits(&format!("{cid}.fxc"), interp.fval[0], h_f[0]);
        assert_bits(&format!("{cid}.df_r"), interp.df_dln_rs[0], h_f[1]);
        assert_bits(&format!("{cid}.df_g"), interp.df_dln_game[0], h_f[2]);

        let (_, h_u) = tracker.rec_row("EXCOR_TBL", cid, "uxc");
        assert_bits(&format!("{cid}.uxc"), interp.fval[1], h_u[0]);
        assert_bits(&format!("{cid}.du_r"), interp.df_dln_rs[1], h_u[1]);
        assert_bits(&format!("{cid}.du_g"), interp.df_dln_game[1], h_u[2]);
    }
    for (cid, rs) in [
        ("excor7_tbl_rs_pinf", f64::INFINITY),
        ("excor7_tbl_rs_neg0", -0.0),
    ] {
        assert!(get_excor7(rs, 1.0).is_none());
        let (flag_ierr, _) = tracker.rec_row("EXCOR_TBL", cid, "skip_ierr_fxc");
        assert_eq!(flag_ierr, 100);
    }

    let (res_neg0, _, _) = get1_eosdt_results(
        tables,
        EosDtTableKind::FreeEos,
        -0.0,
        0.7,
        -2.0,
        6.0,
        false,
        1.0e-6,
    )
    .expect("Z=-0.0");
    let (_, h_neg0) = tracker.rec_row("AXIS", "get1_eosdt_z_neg0", "ch1");
    assert_bits("get1_eosdt_z_neg0.val", res_neg0.res[0], h_neg0[0]);
    assert_bits("get1_eosdt_z_neg0.dlnd", res_neg0.d_dlnd[0], h_neg0[1]);
    assert_bits("get1_eosdt_z_neg0.dlnt", res_neg0.d_dln_t[0], h_neg0[2]);

    let (res_znan, _, _) = get1_eosdt_results(
        tables,
        EosDtTableKind::FreeEos,
        f64::NAN,
        0.7,
        -2.0,
        6.0,
        false,
        1.0e-6,
    )
    .expect("Z=NaN propagates NaN");
    // Upstream `eosdt_eval.f90:1696-1706` leaves `res_zx` uninitialized when
    // `Z=NaN`; Rust initializes accumulators cleanly and propagates NaN
    // (matching `parity_1161_oracles.rs`).
    assert!(res_znan.res[0].is_nan());
    assert!(res_znan.d_dlnd[0].is_nan());
    assert!(res_znan.d_dln_t[0].is_nan());

    let (res_x05, _) = get1_eosdt_for_x(
        tables,
        EosDtTableKind::FreeEos,
        1,
        0.5,
        -2.0,
        6.0,
        false,
        1.0e-6,
    )
    .expect("X=0.5");
    let (_, h_x05) = tracker.rec_row("AXIS", "get1_for_x_0p5", "ch1");
    assert_bits("get1_for_x_0p5.val", res_x05.res[0], h_x05[0]);
    assert_bits("get1_for_x_0p5.dlnd", res_x05.d_dlnd[0], h_x05[1]);
    assert_bits("get1_for_x_0p5.dlnt", res_x05.d_dln_t[0], h_x05[2]);
}

fn check_1160_q4_helm_edge(tracker: &mut OracleTracker) {
    let ht = HelmTable::builtin().expect("builtin HELM table");
    let cfg_noep = HelmConfig {
        coulomb_temp_cut: 1.0e20,
        coulomb_den_cut: 1.0e20,
        include_radiation: true,
        include_elec_pos: false,
        clip_to_table_boundaries: true,
    };
    let (hres, _) = helmeos2(ht, 1.0e7, 7.0, 1.0e2, 2.0, 4.0, 0.0, &cfg_noep)
        .expect("noep_z0");
    let (_, h_noep) = tracker.rec_row("HELM_EDGE", "noep_z0", "p_e_xne");
    assert_bits("noep_z0.ptot", hres[H_PTOT - 1], h_noep[0]);
    assert_bits("noep_z0.etot", hres[H_ETOT - 1], h_noep[1]);
    assert_bits("noep_z0.xne", hres[H_XNE - 1], h_noep[2]);

    let cfg_full = HelmConfig {
        coulomb_temp_cut: 1.0e20,
        coulomb_den_cut: 1.0e20,
        include_radiation: true,
        include_elec_pos: true,
        clip_to_table_boundaries: true,
    };
    for (cid, lt) in [
        ("logt_nan", f64::NAN),
        ("logt_pinf", f64::INFINITY),
        ("logt_ninf", f64::NEG_INFINITY),
    ] {
        let res = helmeos2(ht, 1.0e7, lt, 1.0e2, 2.0, 1.0, 1.0, &cfg_full);
        let (ierr, _) = tracker.rec_row("HELM_EDGE", cid, "p_e_eta");
        assert_eq!(ierr, 1);
        assert_eq!(res, Err(ierr), "{cid} must return ierr=1");
    }

    let (res_full, _) = get_helm_results(
        ht,
        1.0,
        1.0,
        Some(1.0e2),
        Some(2.0),
        Some(1.0e7),
        Some(7.0),
        &cfg_full,
    )
    .expect("get_helm_results");
    let (_, h_full) =
        tracker.rec_row("HELM_EDGE", "get_helm_res_full", "p_e_valid");
    assert_bits("get_helm_res_full.ptot", res_full[H_PTOT - 1], h_full[0]);
    assert_bits("get_helm_res_full.etot", res_full[H_ETOT - 1], h_full[1]);
    assert_bits("get_helm_res_full.valid", res_full[H_VALID - 1], h_full[2]);

    let res_logs = eos_get_helm_results(
        ht,
        0.7,
        1.0,
        1.0,
        None,
        Some(2.0),
        None,
        Some(7.0),
        &cfg_full,
    )
    .expect("eos_get_helm_results");
    let (_, h_logs) =
        tracker.rec_row("HELM_EDGE", "eos_get_helm_logs_only", "p_e_valid");
    assert_bits(
        "eos_get_helm_logs_only.ptot",
        res_logs[H_PTOT - 1],
        h_logs[0],
    );
    assert_bits(
        "eos_get_helm_logs_only.etot",
        res_logs[H_ETOT - 1],
        h_logs[1],
    );
    assert_bits(
        "eos_get_helm_logs_only.valid",
        res_logs[H_VALID - 1],
        h_logs[2],
    );
}

fn check_skye_prez_and_oom(tracker: &mut OracleTracker) {
    for (iz, exp) in tracker.prez_rows() {
        let z = f64::from(iz);
        let z2 = z * z;
        let z3 = z2 * z;
        let z4 = z3 * z;
        let z5 = z4 * z;
        let z6 = z5 * z;
        let logz = log(z);
        let sqlogz = logz * logz;
        let actual: [f64; 18] = [
            pow(z, 5.0 / 3.0),
            pow(z, 7.0 / 6.0),
            pow(z, 0.475),
            sqlogz,
            logz,
            pow(1.0 + z, 1.5),
            pow(z, 1.5),
            pow(z, 7.0 / 3.0),
            pow(z, -1.0 / 3.0),
            pow(z, -0.5),
            z2,
            pow(z, -0.25),
            pow(logz, 1.5),
            pow(z, -0.267),
            z5,
            z6,
            pow(z, 2.0 / 3.0),
            pow(z, -1.5),
        ];
        for (col, (&val, &bits)) in actual.iter().zip(exp.iter()).enumerate() {
            assert_bits(&format!("prez[{iz}].col{col}"), val, bits);
        }
    }

    let temp = AutoDiffReal2VarOrder3::var1(1.0e7);
    let ge = AutoDiffReal2VarOrder3::var1(1.5);
    let rs = AutoDiffReal2VarOrder3::var2(0.05);
    for bad_z in [0.0, -1.0, 1001.0, f64::NAN, f64::INFINITY] {
        assert!(ocp_liquid_screening_free_energy_correction(
            bad_z, 12.0, ge, rs
        )
        .is_err());
        assert!(ocp_solid_screening_free_energy_correction(
            bad_z, 12.0, ge, rs
        )
        .is_err());
        assert!(extrapolate_free_energy(
            0, temp, rs, bad_z, 12.0, 150.0, 200.0
        )
        .is_err());
    }
}

fn check_skye_neg_rad_and_coulomb(tracker: &mut OracleTracker) {
    let frad_norm = compute_f_rad(
        AutoDiffReal2VarOrder3::var1(1.0e7),
        AutoDiffReal2VarOrder3::var2(1.0e2),
    );
    tracker.assert_ad3("SKYE_NEG", "frad_normal", "f", frad_norm);
    tracker.assert_ad3(
        "SKYE_NEG",
        "frad_t0",
        "f",
        compute_f_rad(
            AutoDiffReal2VarOrder3::constant(0.0),
            AutoDiffReal2VarOrder3::constant(1.0),
        ),
    );
    tracker.assert_ad3(
        "SKYE_NEG",
        "frad_tneg0",
        "f",
        compute_f_rad(
            AutoDiffReal2VarOrder3::constant(-0.0),
            AutoDiffReal2VarOrder3::constant(1.0),
        ),
    );

    let fliq_c12 = ocp_liquid_screening_free_energy_correction(
        6.0,
        12.0,
        AutoDiffReal2VarOrder3::var1(1.5),
        AutoDiffReal2VarOrder3::var2(0.05),
    )
    .expect("c12 liquid screening");
    tracker.assert_ad3("SKYE_NEG", "ocp_liq_c12", "f", fliq_c12);

    let fliq_tiny = ocp_liquid_screening_free_energy_correction(
        6.0,
        12.0,
        AutoDiffReal2VarOrder3::var1(1.0e-12),
        AutoDiffReal2VarOrder3::var2(0.05),
    )
    .expect("tiny ge liquid screening");
    tracker.assert_ad3("SKYE_NEG", "ocp_liq_ge_tiny", "f", fliq_tiny);

    let fsol_high = ocp_solid_screening_free_energy_correction(
        6.0,
        12.0,
        AutoDiffReal2VarOrder3::var1(200.0),
        AutoDiffReal2VarOrder3::var2(1.0e-4),
    )
    .expect("solid screening");
    tracker.assert_ad3("SKYE_NEG", "ocp_sol_high_tpt", "f", fsol_high);
}

fn check_skye_pack_xne_and_nonideal(tracker: &mut OracleTracker) {
    let temp = AutoDiffReal2VarOrder3::var1(1.0e7);
    let dens = AutoDiffReal2VarOrder3::var2(1.0e6);
    let mk3 = |v: f64, d1: f64, d2: f64| AutoDiffReal2VarOrder3 {
        val: v,
        d1val1: d1,
        d1val2: d2,
        ..AutoDiffReal2VarOrder3::constant(0.0)
    };
    let z3 = AutoDiffReal2VarOrder3::constant(0.0);
    for (cid, xne_v) in [("pack_xne_0", 0.0), ("pack_xne_nan", f64::NAN)] {
        assert_eq!(tracker.rec_row("SKYE_NEG", cid, "lnfree_e").0, -1);
        let err = pack_for_export(
            mk3(-1.0e14, 1.0e5, -1.0e12),
            mk3(-1.0e13, 1.0e4, 1.0e11),
            mk3(-1.0e12, -1.0e5, 1.0e10),
            mk3(-5.0e13, 2.0e5, -5.0e11),
            AutoDiffReal2VarOrder3::var1(1.0e7),
            AutoDiffReal2VarOrder3::var2(1.0e2),
            AutoDiffReal2VarOrder3::constant(xne_v),
            AutoDiffReal2VarOrder3::constant(1.0),
            12.0,
            6.0,
            z3,
            z3,
            z3,
            1,
        )
        .expect_err("non-positive Pgas matches MESA ierr=-1");
        assert!(matches!(err, EosError::InvalidState { .. }));
    }
    for (cid, xne_v) in [
        ("pack_xne_ok_0", 0.0_f64),
        ("pack_xne_ok_neg0", -0.0_f64),
        ("pack_xne_ok_nan", f64::NAN),
        ("pack_xne_ok_ninf", f64::NEG_INFINITY),
    ] {
        let packed = pack_for_export(
            mk3(-1.0e14, -1.0e8, 1.0e12),
            z3,
            z3,
            z3,
            AutoDiffReal2VarOrder3::var1(1.0e7),
            AutoDiffReal2VarOrder3::var2(1.0e2),
            AutoDiffReal2VarOrder3::constant(xne_v),
            AutoDiffReal2VarOrder3::constant(1.0),
            12.0,
            6.0,
            z3,
            z3,
            z3,
            1,
        )
        .expect("positive S/E/Pgas hits max_real_self(1e-99, xnefer)");
        let (_, hex) = tracker.rec_row("SKYE_NEG", cid, "lnfree_e");
        assert_bits(&format!("{cid}.val"), packed.res[I_LN_FREE_E], hex[0]);
        assert_bits(&format!("{cid}.dlnd"), packed.d_dlnd[I_LN_FREE_E], hex[1]);
        assert_bits(
            &format!("{cid}.dlnt"),
            packed.d_dln_t[I_LN_FREE_E],
            hex[2],
        );
    }

    let xne_ni = AutoDiffReal2VarOrder3 {
        val: 3.0e29,
        d1val2: 0.5 * 6.022e23,
        ..AutoDiffReal2VarOrder3::constant(0.0)
    };
    let ni = nonideal_corrections(
        &[0.6, 0.4],
        &[6.0, 8.0],
        &[12.0, 16.0],
        150.0,
        200.0,
        SkyeSolidMixingRule::Pc,
        dens,
        temp,
        xne_ni,
        14.0,
    )
    .expect("finite c/o nonideal mix");
    tracker.assert_ad3("SKYE_NEG", "nonideal_mix", "df", ni.df);
    let smix = solid_mixing_rule_correction(
        SkyeSolidMixingRule::Pc,
        &[1.0e-45, 1.0e-45],
        &[6.0, 8.0],
        AutoDiffReal2VarOrder3::var1(200.0),
    );
    tracker.assert_ad3("SKYE_NEG", "solid_mix_eps", "f", smix);
    let _ = PI;
}

fn check_pc_fermi10_and_negations(tracker: &mut OracleTracker) {
    for (cid, x, xmax) in [
        ("fermi10_nom", AutoDiffReal2VarOrder1::var1(1.0), 5.0),
        ("fermi10_xmax1", AutoDiffReal2VarOrder1::var1(1.0), 1.0),
        (
            "fermi10_xmax_nan",
            AutoDiffReal2VarOrder1::var1(1.0),
            f64::NAN,
        ),
        (
            "fermi10_x_pinf",
            AutoDiffReal2VarOrder1::var1(f64::INFINITY),
            20.0,
        ),
        (
            "fermi10_x_ninf",
            AutoDiffReal2VarOrder1::var1(f64::NEG_INFINITY),
            20.0,
        ),
    ] {
        let (fp, fm) = fermi10(x, xmax);
        tracker.assert_ad1("FERMI10", cid, "fp", fp);
        tracker.assert_ad1("FERMI10", cid, "fm", fm);
        let (_, hex_xm) = tracker.rec_row("FERMI10", cid, "xmax_out");
        assert_bits(
            &format!("{cid}.xmax_out"),
            fermi10_clamped_xmax(xmax),
            hex_xm[0],
        );
    }
    let (fp_w, fm_w) = fermi10(AutoDiffReal2VarOrder1::var1(2.0), 1.0);
    assert!(fp_w.val > 0.0 && fm_w.val < 1.0);
    // Verify NaN propagation cleanly without emitting a TSV oracle row whose
    // `fp.d1` sign depends on `crates/spyres-autodiff/src/order1_ops.rs:202`
    // (`-q0 * dx` vs MESA `xorpd` post-multiply sign flip in `div_real_self`).
    let nan_pair = fermi10(AutoDiffReal2VarOrder1::var1(f64::NAN), 20.0);
    assert!(nan_pair.0.val.is_nan());
    assert!(nan_pair.1.val.is_nan());

    let fi1 = fition9(AutoDiffReal2VarOrder1::var1(1.0));
    tracker.assert_ad1("PC_NEG", "fition9_gami1", "cv", fi1.cv);
    let fi2 = fition9(AutoDiffReal2VarOrder1::constant(0.0037_f64.sqrt()));
    tracker.assert_ad1("PC_NEG", "fition9_g2root", "cv", fi2.cv);

    let rs = AutoDiffReal2VarOrder1::var1(0.05);
    let g_e = AutoDiffReal2VarOrder1::var2(2.0);
    let fl = fscr_liq8(rs, g_e, 6.0).expect("fscr_liq8");
    tracker.assert_ad1("PC_NEG", "fscr_liq_nom", "f", fl.f);
    tracker.assert_ad1("PC_NEG", "fscr_liq_nom", "cv", fl.cv);
    tracker.assert_ad1("PC_NEG", "fscr_liq_nom", "pdt", fl.pdt);

    let g_i = AutoDiffReal2VarOrder1::var2(200.0);
    let tpt = AutoDiffReal2VarOrder1::var1(1.5);
    let fs = fscr_sol8(rs, g_i, 6.0, tpt).expect("fscr_sol8");
    tracker.assert_ad1("PC_NEG", "fscr_sol_nom", "f", fs.f);
    tracker.assert_ad1("PC_NEG", "fscr_sol_nom", "s", fs.s);
    tracker.assert_ad1("PC_NEG", "fscr_sol_nom", "cv", fs.cv);

    let ex = excor7(rs, AutoDiffReal2VarOrder1::var2(1.0e-3));
    tracker.assert_ad1("PC_NEG", "excor7_analytic_hi", "f", ex.f);
    tracker.assert_ad1("PC_NEG", "excor7_analytic_hi", "cv", ex.cv);
}

fn check_pc_1162_guards_and_inout(tracker: &mut OracleTracker) {
    let el = elect11b(
        AutoDiffReal2VarOrder1::var1(1.0e-4),
        AutoDiffReal2VarOrder1::var2(30.0),
    )
    .expect("elect11b");
    tracker.assert_ad1("PC1162", "elect11b_deg", "dens", el.dens);
    tracker.assert_ad1("PC1162", "elect11b_deg", "fe", el.fe_id);
    tracker.assert_ad1("PC1162", "elect11b_deg", "se", el.se_id);
    assert!(elect11b(
        AutoDiffReal2VarOrder1::var1(1.0e-4),
        AutoDiffReal2VarOrder1::var2(0.4),
    )
    .is_err());
    assert!(sommerf(
        AutoDiffReal2VarOrder1::var1(-1.0),
        AutoDiffReal2VarOrder1::var2(1.0),
    )
    .is_err());
    assert!(try_elect11(
        AutoDiffReal2VarOrder1::var1(-1.0),
        AutoDiffReal2VarOrder1::var2(1.0),
    )
    .is_err());

    let mut chi_bl = AutoDiffReal2VarOrder1::var2(1.0e-4);
    let bl = blin9b(AutoDiffReal2VarOrder1::var1(1.0e-5), &mut chi_bl);
    tracker.assert_ad1("PC1162", "blin9b_clamp", "chi_out", chi_bl);
    tracker.assert_ad1("PC1162", "blin9b_clamp", "w0", bl.w0.w);
    tracker.assert_ad1("PC1162", "blin9b_clamp", "w0tt", bl.w0.wdtt);

    for n in 0..=3 {
        let mut f_in = AutoDiffReal2VarOrder1::var1(-1.0);
        let (x, _, _) = ferinv7(&mut f_in, n).expect("valid n");
        tracker.assert_ad1(
            "PC1162",
            &format!("ferinv7_clamp_n{n}"),
            "f_out",
            f_in,
        );
        tracker.assert_ad1("PC1162", &format!("ferinv7_clamp_n{n}"), "x", x);
    }
    assert!(ferinv7(&mut AutoDiffReal2VarOrder1::var1(1.0), 4).is_err());

    for lat in [1_i32, 2] {
        let mut eta = AutoDiffReal2VarOrder1::var1(1.0e-100);
        let (fv, _, _, _, u1) = hlfit12(&mut eta, lat).expect("valid lattice");
        tracker.assert_ad1(
            "PC1162",
            &format!("hlfit12_tiny_lat{lat}"),
            "eta_out",
            eta,
        );
        tracker.assert_ad1(
            "PC1162",
            &format!("hlfit12_tiny_lat{lat}"),
            "f",
            fv,
        );
        tracker.assert_ad1(
            "PC1162",
            &format!("hlfit12_tiny_lat{lat}"),
            "u1",
            u1,
        );
    }
    assert!(hlfit12(&mut AutoDiffReal2VarOrder1::var1(1.0), 3).is_err());

    let mut tpt_fh = AutoDiffReal2VarOrder1::var1(1.0e-100);
    let fh = fharm12(AutoDiffReal2VarOrder1::var2(200.0), &mut tpt_fh);
    tracker.assert_ad1("PC1162", "fharm12_tiny_tpt", "f", fh.f);
    tracker.assert_ad1("PC1162", "fharm12_tiny_tpt", "u", fh.u);
    tracker.assert_ad1("PC1162", "fharm12_tiny_tpt", "tpt_out", tpt_fh);
}

fn check_q1_q4_eoslib_rad_and_gamma(tracker: &mut OracleTracker) {
    let ab = 1.3_f64;
    let zb = 1.1_f64;
    let rho = 1.0e-3_f64;
    let p = 1.0e12_f64;
    let t = 5.0e6_f64;
    let gam = 5.0_f64 / 3.0_f64;

    for (cid, arg) in [
        ("rad_1e7", 1.0e7),
        ("rad_neg0", -0.0),
        ("rad_nan", f64::NAN),
        ("rad_pinf", f64::INFINITY),
    ] {
        let (_, hex) = tracker.rec_row("EOSLIB", cid, "p_e");
        assert_bits(&format!("{cid}.p"), radiation_pressure(arg), hex[0]);
        assert_bits(&format!("{cid}.e"), radiation_energy(arg), hex[1]);
    }

    let energy_temp = eos_gamma_dp_get_et(ab, rho, p, gam);
    let (_, row_a) = tracker.rec_row("EOSLIB", "gamma_dp_et", "e_t");
    assert_bits("gamma_dp_et.e", energy_temp.0, row_a[0]);
    assert_bits("gamma_dp_et.t", energy_temp.1, row_a[1]);

    let pres_temp = eos_gamma_de_get_pt(ab, rho, energy_temp.0, gam);
    let (_, row_b) = tracker.rec_row("EOSLIB", "gamma_de_pt", "p_t");
    assert_bits("gamma_de_pt.p", pres_temp.0, row_b[0]);
    assert_bits("gamma_de_pt.t", pres_temp.1, row_b[1]);

    let pres_energy = eos_gamma_dt_get_p_energy(ab, rho, t, gam);
    let (_, row_c) = tracker.rec_row("EOSLIB", "gamma_dt_pe", "p_e");
    assert_bits("gamma_dt_pe.p", pres_energy.0, row_c[0]);
    assert_bits("gamma_dt_pe.e", pres_energy.1, row_c[1]);

    let temp_energy = eos_gamma_prho_get_t_energy(ab, pres_energy.0, rho, gam);
    let (_, row_d) = tracker.rec_row("EOSLIB", "gamma_prho_te", "t_e");
    assert_bits("gamma_prho_te.t", temp_energy.0, row_d[0]);
    assert_bits("gamma_prho_te.e", temp_energy.1, row_d[1]);

    let dens_energy =
        eos_gamma_pt_get_rho_energy(ab, pres_energy.0, temp_energy.0, gam);
    let (_, row_e) = tracker.rec_row("EOSLIB", "gamma_pt_re", "rho_e");
    assert_bits("gamma_pt_re.rho", dens_energy.0, row_e[0]);
    assert_bits("gamma_pt_re.e", dens_energy.1, row_e[1]);

    let g_norm = try_eos_gamma_de_get_with_log10(
        ab, zb, 1.0e15, 15.0, 1.0e-3, -3.0, gam,
    )
    .expect("gamma_de_get norm");
    assert_eq!(g_norm, eos_gamma_de_get(ab, zb, 1.0e-3, 1.0e15, gam));
    let (_, h_gn1) = tracker.rec_row("GAMMA_DE", "norm", "t_lt_ch26");
    assert_bits("gamma_de_norm.t", g_norm.t, h_gn1[0]);
    assert_bits("gamma_de_norm.lt", g_norm.log10_t, h_gn1[1]);
    assert_bits("gamma_de_norm.ch26", g_norm.res[25], h_gn1[2]);
    let (_, h_gn2) = tracker.rec_row("GAMMA_DE", "norm", "ch2_lne");
    assert_bits("gamma_de_norm.lne", g_norm.res[I_LN_E], h_gn2[0]);
    assert_bits("gamma_de_norm.lnpgas", g_norm.res[I_LN_PGAS], h_gn2[1]);
    assert_bits("gamma_de_norm.lns", g_norm.res[I_LN_S], h_gn2[2]);

    let g_cust = try_eos_gamma_de_get_with_log10(
        ab, zb, 1.0e15, 15.5, 1.0e-3, -3.0, gam,
    )
    .expect("custom log10E passthrough");
    let (_, h_gc) = tracker.rec_row("GAMMA_DE", "custom_loge", "ch2_lne");
    assert_bits("gamma_de_custom.lne", g_cust.res[I_LN_E], h_gc[0]);
    assert_bits("gamma_de_custom.lnpgas", g_cust.res[I_LN_PGAS], h_gc[1]);
    assert_bits("gamma_de_custom.lns", g_cust.res[I_LN_S], h_gc[2]);

    assert_eq!(tracker.rec_row("GAMMA_DE", "neg_rho", "ch1_ch26").0, -1);
    assert!(matches!(
        try_eos_gamma_de_get_with_log10(ab, zb, 1.0e15, 15.0, -1.0, 0.0, gam),
        Err(EosError::InvalidState { .. })
    ));

    let log_t_5e6 = log10(5.0e6);
    let pt_g = eos_gamma_pt_get(ab, 1.0e12, 12.0, 5.0e6, log_t_5e6, gam)
        .expect("eos_gamma_pt_get");
    let (_, h_gpt) = tracker.rec_row("EOSLIB", "gamma_pt_get", "rho_lrho_ch1");
    assert_bits("gamma_pt_get.rho", pt_g.rho, h_gpt[0]);
    assert_bits("gamma_pt_get.lrho", pt_g.log10_rho, h_gpt[1]);
    assert_bits("gamma_pt_get.ch1", pt_g.de.res[0], h_gpt[2]);

    let dt_g = eos_gamma_dt_get(ab, 1.0e-3, -3.0, 5.0e6, log_t_5e6, gam)
        .expect("eos_gamma_dt_get");
    let (_, h_gdt1) = tracker.rec_row("EOSLIB", "gamma_dt_get", "pgas_prad_e");
    let (_, h_gdt2) = tracker.rec_row("EOSLIB", "gamma_dt_get", "s");
    assert_bits("gamma_dt_get.pgas", dt_g.pgas, h_gdt1[0]);
    assert_bits("gamma_dt_get.prad", dt_g.prad, h_gdt1[1]);
    assert_bits("gamma_dt_get.e", dt_g.energy, h_gdt1[2]);
    assert_bits("gamma_dt_get.s", dt_g.entropy, h_gdt2[0]);
}

fn check_q4_components(tracker: &mut OracleTracker) {
    let ht = HelmTable::builtin().expect("builtin HELM table");
    let cat = spyres_chem::NuclideCatalog::builtin_ref();
    let chem_id = [
        cat.get_by_name("h1").expect("h1").chem_id,
        cat.get_by_name("he4").expect("he4").chem_id,
        cat.get_by_name("c12").expect("c12").chem_id,
        cat.get_by_name("n14").expect("n14").chem_id,
        cat.get_by_name("o16").expect("o16").chem_id,
        cat.get_by_name("ne20").expect("ne20").chem_id,
        cat.get_by_name("mg24").expect("mg24").chem_id,
    ];
    let xa = [0.70, 0.28, 0.01, 0.002, 0.005, 0.002, 0.001];
    let cfg = EosConfig {
        use_cms: true,
        ..EosConfig::default()
    };
    let comps = [
        (EosComponent::Helm, "helm", 1.0e4, 1.0e8, I_FRAC_HELM),
        (
            EosComponent::OpalScvh,
            "opal",
            1.0e-2,
            1.0e5,
            I_FRAC_OPAL_SCVH,
        ),
        (
            EosComponent::FreeEos,
            "freeeos",
            1.0e-2,
            1.0e6,
            I_FRAC_FREE_EOS,
        ),
        (EosComponent::Pc, "pc", 1.0e6, 1.0e7, I_FRAC_PC),
        (EosComponent::Skye, "skye", 1.0e6, 1.0e8, I_FRAC_SKYE),
        (EosComponent::Cms, "cms", 10.0, 3.33e7, I_FRAC_CMS),
        (EosComponent::Ideal, "ideal", 1.0e-8, 1.0e4, I_FRAC_IDEAL),
    ];
    for (comp, name, r_v, t_v, frac_idx) in comps {
        let out = eos_dt_get_component(
            ht,
            comp,
            &chem_id,
            &xa,
            Some(r_v),
            Some(log10(r_v)),
            Some(t_v),
            Some(log10(t_v)),
            &cfg,
        )
        .unwrap_or_else(|e| panic!("component {name} failed: {e}"));
        let (_, h1) = tracker.rec_row("COMP", name, "ch1_pgas");
        assert_bits(&format!("{name}.pgas"), out.res[I_LN_PGAS], h1[0]);
        assert_bits(&format!("{name}.pgas_dr"), out.d_dlnd[I_LN_PGAS], h1[1]);
        assert_bits(&format!("{name}.pgas_dt"), out.d_dln_t[I_LN_PGAS], h1[2]);

        let (_, h2) = tracker.rec_row("COMP", name, "ch2_e");
        assert_bits(&format!("{name}.e"), out.res[I_LN_E], h2[0]);
        assert_bits(&format!("{name}.e_dr"), out.d_dlnd[I_LN_E], h2[1]);
        assert_bits(&format!("{name}.e_dt"), out.d_dln_t[I_LN_E], h2[2]);

        let (_, hf) = tracker.rec_row("COMP", name, "frac");
        assert_bits(&format!("{name}.frac"), out.res[frac_idx], hf[0]);
        assert_bits(&format!("{name}.dxa0"), out.d_dxa[0][0], hf[1]);
        assert_bits(&format!("{name}.dxa1"), out.d_dxa[0][1], hf[2]);
    }

    let out_direct = test_one_eosdt_component(
        ht,
        EosComponent::Ideal,
        0.0,
        1.0,
        1.007_825_032_23,
        1.0,
        &[1.0],
        &[1_usize],
        &[1.0],
        &[1.007_825_032_23],
        &[1.0],
        None,
        Some(-8.0),
        None,
        Some(4.0),
        &cfg,
    )
    .expect("test_one_eosdt_component");
    assert_eq!(out_direct.res[I_FRAC_IDEAL], 1.0);
    let _ = (NUM_EOS_BASIC_RESULTS, NUM_HELM_RESULTS);
}

fn check_q4_pt_args_and_ideal_alfa(tracker: &mut OracleTracker) {
    let (p1, lp1, t1, _) =
        get_pt_args(Some(1.0e12), None, None, Some(6.0)).expect("pgas_logt");
    let (_, h_pa1) = tracker.rec_row("PT_ARGS", "pgas_logt", "p_lp_t");
    assert_bits("pt_args1.p", p1, h_pa1[0]);
    assert_bits("pt_args1.lp", lp1, h_pa1[1]);
    assert_bits("pt_args1.t", t1, h_pa1[2]);

    let (p2, _, t2, lt2) =
        get_pt_args(None, Some(12.0), Some(1.0e6), None).expect("logp_t");
    let (_, h_pa2) = tracker.rec_row("PT_ARGS", "logp_t", "p_t_lt");
    assert_bits("pt_args2.p", p2, h_pa2[0]);
    assert_bits("pt_args2.t", t2, h_pa2[1]);
    assert_bits("pt_args2.lt", lt2, h_pa2[2]);

    assert_eq!(tracker.rec_row("PT_ARGS", "missing_p", "ierr").0, -3);
    assert!(get_pt_args(None, None, Some(1.0e6), Some(6.0)).is_err());
    for cid in ["sentinel_999", "sentinel_neg1"] {
        assert_eq!(tracker.rec_row("IDEAL_ALFA", cid, "alfa").0, -3);
    }
    assert!(get_ideal_alfa(0.0, 5.0, 0.02, 1.3, 1.1).is_err());
}

#[test]
fn test_886_cormix_ad_to_ad_pow_matches_mesa_0ulp() {
    check_886_cormix(&mut OracleTracker::new());
}

#[test]
fn test_1160_blend_alfa_max_min_and_skye_simple_guard_match_mesa_0ulp() {
    check_1160_blend_alfa(&mut OracleTracker::new());
}

#[test]
fn test_1160_q3_axis_cvttsd2si_locate_and_cms_match_mesa_0ulp() {
    check_1160_q3_axis(&mut OracleTracker::new());
}

#[test]
fn test_1160_excor_table_and_4d_x_clamps_match_mesa_0ulp() {
    check_1160_excor_table_and_4d_x(&mut OracleTracker::new());
}

#[test]
fn test_1160_q4_helm_edge_and_get_helm_results_match_mesa_0ulp() {
    check_1160_q4_helm_edge(&mut OracleTracker::new());
}

#[test]
fn test_skye_prez_42_samples_and_oom_guards_match_mesa_0ulp() {
    check_skye_prez_and_oom(&mut OracleTracker::new());
}

#[test]
fn test_skye_neg_rad_and_coulomb_match_mesa_0ulp() {
    check_skye_neg_rad_and_coulomb(&mut OracleTracker::new());
}

#[test]
fn test_skye_pack_xne_and_nonideal_match_mesa_0ulp() {
    check_skye_pack_xne_and_nonideal(&mut OracleTracker::new());
}

#[test]
fn test_pc_1160_1162_and_negations_match_mesa_0ulp() {
    let mut tracker = OracleTracker::new();
    check_pc_fermi10_and_negations(&mut tracker);
    check_pc_1162_guards_and_inout(&mut tracker);
}

#[test]
fn test_q1_q4_eoslib_rad_and_gamma_helpers_match_mesa_0ulp() {
    check_q1_q4_eoslib_rad_and_gamma(&mut OracleTracker::new());
}

#[test]
fn test_q4_components_match_mesa_0ulp() {
    check_q4_components(&mut OracleTracker::new());
}

#[test]
fn test_q4_pt_args_and_ideal_alfa_match_mesa_0ulp() {
    check_q4_pt_args_and_ideal_alfa(&mut OracleTracker::new());
}

#[test]
fn test_all_264_oracle_rows_consumed() {
    let mut tracker = OracleTracker::new();
    check_886_cormix(&mut tracker);
    check_1160_blend_alfa(&mut tracker);
    check_1160_q3_axis(&mut tracker);
    check_1160_excor_table_and_4d_x(&mut tracker);
    check_1160_q4_helm_edge(&mut tracker);
    check_skye_prez_and_oom(&mut tracker);
    check_skye_neg_rad_and_coulomb(&mut tracker);
    check_skye_pack_xne_and_nonideal(&mut tracker);
    check_pc_fermi10_and_negations(&mut tracker);
    check_pc_1162_guards_and_inout(&mut tracker);
    check_q1_q4_eoslib_rad_and_gamma(&mut tracker);
    check_q4_components(&mut tracker);
    check_q4_pt_args_and_ideal_alfa(&mut tracker);
    tracker.assert_all_rows_consumed();
}
