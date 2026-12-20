// SPDX-License-Identifier: GPL-3.0-or-later
//! The rate-table cache and the run-scoped rates state against MESA 26.4.1
//! (#1656): `benchmarks/fortran_mesa/rates_cache_oracles` defines one net
//! twice in one process, starting from an empty cache (cold) and from the
//! cache the cold run left (warm), and records:
//! - `order\t<A|B>\t<1..=num_reactions>\t<reaction_name>`: reaction order per
//!   definition (`g% reaction_id`),
//! - `a21\t<A|B>\t<1..=94>\t<reaction_name>`: shared `net_approx21` module
//!   `rate_id(1..=approx21_num_mesa_reactions_co56)` positions after each
//!   definition, and
//! - `lazy\t<init|A|B>\t<reaction_name>\t<reverse_name|0>\t<reaction_is_reverse>\t<lo>\t<hi>`:
//!   non-zero lazily filled `rates_def` caches.
//!
//! Those TSV oracles contain `(order, a21, lazy)` rows only and do not emit
//! `eval_net` bit columns. Bit-identical MESA `eval_net` `eps_nuc` parity on
//! `star/twin_studies` model 1 zone 630 (`0x40f6_cadf_7ddf_47f4` with EOS
//! `eta`/`d_eta`) is asserted in
//! `crates/spyres-star/tests/micro/approx21_516_parity.rs` (`spyres-net` has no
//! `spyres-eos` dependency); here we test `eval_net` cold overwrite
//! divergence and warm determinism on those thermodynamic/composition bits
//! with fixed `eta = 0.0`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use spyres_chem::{get_composition_info, NuclideCatalog};
use spyres_const::LN10;
use spyres_math::{exp, with_numerics_mode, NumericsMode};
use spyres_net::approx21::Approx21Indices;
use spyres_net::derivs::eval_net;
use spyres_net::rate_cache::rattab_grid;
use spyres_net::{NetGeneralInfo, RateTableCache, RatesRun};
use spyres_rates::rate_table_cache::{
    decode_reaction_cache, encode_reaction_cache, reaction_filename,
    read_reaction_from_cache,
};
use spyres_rates::ScreeningMode;

const NET: &str = "approx21_cr60_plus_co56.net";

fn oracle_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../benchmarks/fortran_mesa/rates_cache_oracles")
}

/// One oracle file (`order`, `a21`, `lazy` records per stage).
struct Oracle {
    order: BTreeMap<String, Vec<String>>,
    a21: BTreeMap<String, Vec<(usize, String)>>,
    lazy: BTreeMap<String, Vec<String>>,
}

fn read_oracle(name: &str) -> Oracle {
    let text = std::fs::read_to_string(oracle_dir().join(name))
        .unwrap_or_else(|e| panic!("read {name}: {e}"));
    let mut order: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut a21: BTreeMap<String, Vec<(usize, String)>> = BTreeMap::new();
    let mut lazy: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for line in text.lines().filter(|l| !l.starts_with('#')) {
        let f: Vec<&str> = line.split('\t').collect();
        match f[0] {
            "order" => order
                .entry(f[1].to_string())
                .or_default()
                .push(f[3].to_string()),
            "a21" => {
                let slot: usize = f[2]
                    .parse()
                    .unwrap_or_else(|e| panic!("bad a21 slot {:?}: {e}", f[2]));
                a21.entry(f[1].to_string())
                    .or_default()
                    .push((slot, f[3].to_string()));
            }
            "lazy" => lazy
                .entry(f[1].to_string())
                .or_default()
                .push(f[2..].join("\t")),
            other => panic!("unexpected oracle record kind {other:?}"),
        }
    }
    for rows in lazy.values_mut() {
        rows.sort();
    }
    for rows in a21.values_mut() {
        rows.sort_by_key(|(slot, _)| *slot);
    }
    Oracle { order, a21, lazy }
}

fn lazy_rows(run: &RatesRun) -> Vec<String> {
    let mut rows: Vec<String> = run
        .lazy_rows()
        .expect("lazy rows")
        .into_iter()
        .map(|(n, rev, is_rev, lo, hi)| {
            format!(
                "{n}\t{}\t{is_rev}\t{lo}\t{hi}",
                rev.unwrap_or_else(|| "0".to_string())
            )
        })
        .collect();
    rows.sort();
    rows
}

fn order(g: &NetGeneralInfo) -> Vec<String> {
    g.reactions.iter().map(|r| r.name.clone()).collect()
}

fn define(run: &RatesRun) -> NetGeneralInfo {
    NetGeneralInfo::from_name_or_dir_in_run(NET, None, &[], run)
        .expect("define net")
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let p = std::env::temp_dir()
            .join(format!("spyres_rates_cache_{tag}_{}", std::process::id()));
        if p.exists() {
            std::fs::remove_dir_all(&p).expect("clear temp cache dir");
        }
        std::fs::create_dir_all(&p).expect("temp cache dir");
        Self(p)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn a21_debug(g: &NetGeneralInfo) -> String {
    format!("{:?}", Approx21Indices::try_from_net(g).expect("approx21"))
}

fn shared_a21_indices(g: &NetGeneralInfo) -> Approx21Indices {
    g.approx21_positions
        .read()
        .expect("lock")
        .expect("approx21 positions set")
}

fn shared_a21(g: &NetGeneralInfo) -> String {
    format!("{:?}", shared_a21_indices(g))
}

/// Maps every active `Approx21Indices` reaction slot back to its 1-based slot
/// and canonical reaction name so every `a21` oracle row is verified directly.
fn approx21_oracle_slots(idx: &Approx21Indices) -> Vec<(usize, String)> {
    assert!(idx.plus_co56, "expected approx21_cr60_plus_co56");
    let mut slots = vec![
        (idx.ir3a + 1, String::from("r_he4_he4_he4_to_c12")),
        (idx.irg3a + 1, String::from("r_c12_to_he4_he4_he4")),
        (idx.ircag + 1, String::from("r_c12_ag_o16")),
        (idx.ir1212 + 1, String::from("r1212")),
        (idx.ir1216 + 1, String::from("r1216")),
        (idx.ir1616 + 1, String::from("r1616")),
        (idx.iroga + 1, String::from("r_o16_ga_c12")),
        (idx.iroag + 1, String::from("r_o16_ag_ne20")),
        (idx.irnega + 1, String::from("r_ne20_ga_o16")),
        (idx.irneag + 1, String::from("r_ne20_ag_mg24")),
        (idx.irmgga + 1, String::from("r_mg24_ga_ne20")),
        (idx.irmgag + 1, String::from("r_mg24_ag_si28")),
        (idx.irsiga + 1, String::from("r_si28_ga_mg24")),
        (idx.irmgap + 1, String::from("r_mg24_ap_al27")),
        (idx.iralpa + 1, String::from("r_al27_pa_mg24")),
        (idx.iralpg + 1, String::from("r_al27_pg_si28")),
        (idx.irsigp + 1, String::from("r_si28_gp_al27")),
        (idx.irsiag + 1, String::from("r_si28_ag_s32")),
        (idx.irsga + 1, String::from("r_s32_ga_si28")),
        (idx.irsiap + 1, String::from("r_si28_ap_p31")),
        (idx.irppa + 1, String::from("r_p31_pa_si28")),
        (idx.irppg + 1, String::from("r_p31_pg_s32")),
        (idx.irsgp + 1, String::from("r_s32_gp_p31")),
        (idx.irsag + 1, String::from("r_s32_ag_ar36")),
        (idx.irarga + 1, String::from("r_ar36_ga_s32")),
        (idx.irsap + 1, String::from("r_s32_ap_cl35")),
        (idx.irclpa + 1, String::from("r_cl35_pa_s32")),
        (idx.irclpg + 1, String::from("r_cl35_pg_ar36")),
        (idx.irargp + 1, String::from("r_ar36_gp_cl35")),
        (idx.irarag + 1, String::from("r_ar36_ag_ca40")),
        (idx.ircaga + 1, String::from("r_ca40_ga_ar36")),
        (idx.irarap + 1, String::from("r_ar36_ap_k39")),
        (idx.irkpa + 1, String::from("r_k39_pa_ar36")),
        (idx.irkpg + 1, String::from("r_k39_pg_ca40")),
        (idx.ircagp + 1, String::from("r_ca40_gp_k39")),
        (idx.ircaag + 1, String::from("r_ca40_ag_ti44")),
        (idx.irtiga + 1, String::from("r_ti44_ga_ca40")),
        (idx.ircaap + 1, String::from("r_ca40_ap_sc43")),
        (idx.irscpa + 1, String::from("r_sc43_pa_ca40")),
        (idx.irscpg + 1, String::from("r_sc43_pg_ti44")),
        (idx.irtigp + 1, String::from("r_ti44_gp_sc43")),
        (idx.irtiag + 1, String::from("r_ti44_ag_cr48")),
        (idx.ircrga + 1, String::from("r_cr48_ga_ti44")),
        (idx.irtiap + 1, String::from("r_ti44_ap_v47")),
        (idx.irvpa + 1, String::from("r_v47_pa_ti44")),
        (idx.irvpg + 1, String::from("r_v47_pg_cr48")),
        (idx.ircrgp + 1, String::from("r_cr48_gp_v47")),
        (idx.ircrag + 1, String::from("r_cr48_ag_fe52")),
        (idx.irfega + 1, String::from("r_fe52_ga_cr48")),
        (idx.ircrap + 1, String::from("r_cr48_ap_mn51")),
        (idx.irmnpa + 1, String::from("r_mn51_pa_cr48")),
        (idx.irmnpg + 1, String::from("r_mn51_pg_fe52")),
        (idx.irfegp + 1, String::from("r_fe52_gp_mn51")),
        (idx.irfeag + 1, String::from("r_fe52_ag_ni56")),
        (idx.irniga + 1, String::from("r_ni56_ga_fe52")),
        (idx.irfeap + 1, String::from("r_fe52_ap_co55")),
        (idx.ircopa + 1, String::from("r_co55_pa_fe52")),
        (idx.ircopg + 1, String::from("r_co55_pg_ni56")),
        (idx.irnigp + 1, String::from("r_ni56_gp_co55")),
        (idx.ir52ng + 1, String::from("r_fe52_ng_fe53")),
        (idx.ir53gn + 1, String::from("r_fe53_gn_fe52")),
        (idx.ir53ng + 1, String::from("r_fe53_ng_fe54")),
        (idx.ir54gn + 1, String::from("r_fe54_gn_fe53")),
        (idx.irfepg + 1, String::from("r_fe54_pg_co55")),
        (idx.ircogp + 1, String::from("r_co55_gp_fe54")),
        (idx.irheng + 1, String::from("r_he3_ng_he4")),
        (idx.irhegn + 1, String::from("r_he4_gn_he3")),
        (idx.irhng + 1, String::from("r_h1_ng_h2")),
        (idx.irdgn + 1, String::from("r_h2_gn_h1")),
        (idx.irdpg + 1, String::from("r_h2_pg_he3")),
        (idx.irhegp + 1, String::from("r_he3_gp_h2")),
        (idx.irpen + 1, String::from("rprot_to_neut")),
        (idx.irnep + 1, String::from("rneut_to_prot")),
        (idx.irn56ec + 1, String::from("rni56ec_to_co56")),
        (idx.irco56ec + 1, String::from("rco56ec_to_fe56")),
        (idx.irpp + 1, String::from("rpp_to_he3")),
        (idx.ir33 + 1, String::from("r_he3_he3_to_h1_h1_he4")),
        (idx.irhe3ag + 1, String::from("r_he3_ag_be7")),
        (idx.ir_be7_wk_li7 + 1, String::from("r_be7_wk_li7")),
        (idx.ir_be7_pg_b8 + 1, String::from("r_be7_pg_b8")),
        (idx.ircpg + 1, String::from("r_c12_pg_n13")),
        (idx.irnpg + 1, String::from("r_n14_pg_o15")),
        (idx.iropg + 1, String::from("r_o16_pg_f17")),
        (idx.irn15pg + 1, String::from("r_n15_pg_o16")),
        (idx.irn15pa + 1, String::from("r_n15_pa_c12")),
        (idx.irnag + 1, String::from("r_n14_ag_f18")),
        (idx.ir54ng + 1, String::from("r_fe54_ng_fe55")),
        (idx.ir55gn + 1, String::from("r_fe55_gn_fe54")),
        (idx.ir55ng + 1, String::from("r_fe55_ng_fe56")),
        (idx.ir56gn + 1, String::from("r_fe56_gn_fe55")),
        (idx.irfe54ap + 1, String::from("r_fe54_ap_co57")),
        (idx.irco57pa + 1, String::from("r_co57_pa_fe54")),
        (idx.irfe56pg + 1, String::from("r_fe56_pg_co57")),
        (idx.irco57gp + 1, String::from("r_co57_gp_fe56")),
    ];
    slots.sort_by_key(|(slot, _)| *slot);
    slots
}

#[test]
fn test_cold_then_warm_cache_reproduces_mesa_orders_lazy_fills_and_approx21_globals(
) {
    let cold = read_oracle("mesa_26_4_1_rates_cache_cold.tsv");
    let warm = read_oracle("mesa_26_4_1_rates_cache_warm.tsv");
    let dir = TempDir::new("oracle");

    // Cold: the empty cache creates every table of the first definition,
    // whose lazy fills reorder the second.
    let run = RatesRun::new(RateTableCache::Dir(dir.0.clone()));
    assert!(lazy_rows(&run).is_empty(), "lazy caches start empty");
    assert!(cold.lazy.get("init").is_none_or(Vec::is_empty));
    let a = define(&run);
    let after_a = run.cache_summary().expect("summary");
    assert_eq!(after_a.read_from_cache, 0);
    assert_eq!(after_a.created.len(), a.num_reactions);
    let cacheable = after_a.created_cacheable();
    assert_eq!(order(&a), cold.order["A"], "cold order A");
    assert_eq!(
        approx21_oracle_slots(&shared_a21_indices(&a)),
        cold.a21["A"],
        "cold a21 A"
    );
    assert_eq!(lazy_rows(&run), cold.lazy["A"], "cold lazy after A");
    let b = define(&run);
    assert_eq!(order(&b), cold.order["B"], "cold order B");
    assert_eq!(
        approx21_oracle_slots(&shared_a21_indices(&b)),
        cold.a21["B"],
        "cold a21 B"
    );
    assert_eq!(lazy_rows(&run), cold.lazy["B"], "cold lazy after B");
    assert_ne!(order(&a), order(&b));
    // The last net defined sets the positions both nets evaluate with.
    assert_eq!(shared_a21(&a), a21_debug(&b));
    assert_ne!(a21_debug(&a), a21_debug(&b));
    // B reads what A wrote; tables with `which = 0` are never read.
    let s = run.cache_summary().expect("summary");
    assert_eq!(s.read_from_cache, cacheable);
    assert_eq!(s.created_cacheable(), cacheable);

    // Warm: a new run reads what the cold run wrote and creates nothing.
    let run = RatesRun::new(RateTableCache::Dir(dir.0.clone()));
    assert!(warm.lazy.get("init").is_none_or(Vec::is_empty));
    assert!(lazy_rows(&run).is_empty(), "warm lazy init starts empty");
    let a = define(&run);
    assert_eq!(order(&a), warm.order["A"], "warm order A");
    assert_eq!(
        approx21_oracle_slots(&shared_a21_indices(&a)),
        warm.a21["A"],
        "warm a21 A"
    );
    assert_eq!(lazy_rows(&run), warm.lazy["A"], "warm lazy after A");
    let b = define(&run);
    assert_eq!(order(&b), warm.order["B"], "warm order B");
    assert_eq!(
        approx21_oracle_slots(&shared_a21_indices(&b)),
        warm.a21["B"],
        "warm a21 B"
    );
    assert_eq!(lazy_rows(&run), warm.lazy["B"], "warm lazy after B");
    assert_eq!(shared_a21(&a), a21_debug(&a));
    let s = run.cache_summary().expect("summary");
    assert_eq!(s.created_cacheable(), 0, "warm run creates no table");
    assert_eq!(s.read_from_cache, 2 * cacheable);
}

#[test]
fn test_written_cache_file_is_byte_identical_to_mesa_and_reads_back() {
    let dir = TempDir::new("bytes");
    let run = RatesRun::new(RateTableCache::Dir(dir.0.clone()));
    let _ = define(&run);
    let name = "r_c12_pg_n13";
    // `rates_support.f90:318-346`: `<name>_<which>.bin`, or the suffix in
    // place of `which = 0`.
    let path = reaction_filename(&dir.0, name, "", 1).expect("file name");
    assert_eq!(path, dir.0.join(format!("{name}_1.bin")));
    assert_eq!(
        reaction_filename(&dir.0, name, "sfx", 0).expect("file name"),
        dir.0.join(format!("{name}_sfx.bin"))
    );
    let ours = std::fs::read(&path).expect("SPYRES cache file");
    let mesa = std::fs::read(
        oracle_dir().join("mesa_26_4_1_rate_cache_r_c12_pg_n13_1.bin"),
    )
    .expect("MESA cache file");
    assert_eq!(ours.len(), mesa.len());
    assert!(ours == mesa, "cache file differs from MESA 26.4.1's");
    let grid = rattab_grid();
    let from_mesa = decode_reaction_cache(mesa.clone(), name, 1, &grid)
        .expect("decode MESA file");
    let read = read_reaction_from_cache(&dir.0, name, "", 1, &grid)
        .expect("read back");
    assert_eq!(from_mesa.len(), grid.nrattab);
    assert!(from_mesa
        .iter()
        .zip(&read)
        .all(|(a, b)| a.to_bits() == b.to_bits()));
    // Re-encoding MESA's values gives MESA's bytes
    // (`rates_support.f90:500-507`).
    let encoded =
        encode_reaction_cache(name, 1, &grid, &from_mesa).expect("encode");
    assert!(encoded == mesa, "encoded cache record differs from MESA's");
    // Another reaction's name or `which` is not a match
    // (`rates/private/rates_support.f90:408-420`).
    let bytes = std::fs::read(dir.0.join(format!("{name}_1.bin"))).unwrap();
    assert!(
        decode_reaction_cache(bytes.clone(), "r_n13_gp_c12", 1, &grid)
            .is_none()
    );
    assert!(decode_reaction_cache(bytes, name, 0, &grid).is_none());
}

fn twin_studies_m1_z630_eval_bits(g: &NetGeneralInfo) -> (u64, Vec<u64>) {
    const XA_BITS: [u64; 22] = [
        0x2b61_7621_07cf_6ded, // neut
        0x3fe5_c301_b033_399f, // h1
        0x2b61_7621_07cf_6ded, // prot
        0x3e79_79b8_153e_1814, // he3
        0x3fd3_3293_96f3_e6bb, // he4
        0x3f09_6753_8e43_99d9, // c12
        0x3f80_a810_f145_62b7, // n14
        0x3f77_41a4_41be_57c3, // o16
        0x3f60_f98a_73d7_5b3b, // ne20
        0x3f70_98ce_aa60_1a08, // mg24
        0x2b61_7621_07cf_6ded, // si28
        0x2b61_7621_07cf_6ded, // s32
        0x2b61_7621_07cf_6ded, // ar36
        0x2b61_7621_07cf_6ded, // ca40
        0x2b61_7621_07cf_6ded, // ti44
        0x2b61_7621_07cf_6ded, // cr48
        0x2b61_7621_07cf_6ded, // cr60
        0x2b61_7621_07cf_6ded, // fe52
        0x2b61_7621_07cf_6ded, // fe54
        0x2bf1_2d19_6db7_432c, // fe56
        0x2b61_640d_3e29_bfe1, // co56
        0x2b61_640d_3e29_bfe1, // ni56
    ];
    let xa: Vec<f64> = XA_BITS.iter().map(|&b| f64::from_bits(b)).collect();
    let lnd = f64::from_bits(0x3ffd_3692_851d_903b);
    let ln_t = f64::from_bits(0x4031_5b38_4c1e_b18e);
    let rho = exp(lnd);
    let temp = exp(ln_t);
    let log_rho = lnd / LN10;
    let log_t = ln_t / LN10;
    let comp = get_composition_info(
        NuclideCatalog::builtin_ref(),
        &g.chem_id,
        &xa,
        false,
    )
    .expect("composition info");
    let rf = vec![1.0_f64; g.num_reactions];
    with_numerics_mode(NumericsMode::Strict, || {
        let res = eval_net(
            g,
            false,
            false,
            &xa,
            temp,
            log_t,
            rho,
            log_rho,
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
        .expect("eval_net");
        let val_bits: Vec<u64> = res
            .dxdt
            .as_deref()
            .unwrap()
            .iter()
            .map(|d| d.to_bits())
            .collect();
        (res.eps_nuc.unwrap().to_bits(), val_bits)
    })
}

/// On a cold `RatesRun`, Star 2's redefinition of `approx21_cr60_plus_co56.net`
/// reorders its reactions and overwrites the run-shared `approx21` globals
/// (`net/private/net_approx21.f90:74-140`, `net/private/net_initialize.f90:
/// 1413-1647`), changing subsequent evaluations of Star 1's already-defined
/// network (`star/twin_studies` model-2 retry divergence). On a warm cache (even
/// with extra tables from unrelated nets), both stars keep Order A and match
/// bit-for-bit; removing one `which = 1` table triggers re-creation and lazy
/// fills.
#[test]
fn test_eval_net_cold_star1_diverges_after_star2_approx21_overwrite_and_warm_cache_sensitivity(
) {
    let dir = TempDir::new("eval_div");

    // 1. Cold run: Star 1 evaluates before vs after Star 2 redefines the net.
    let cold_run = RatesRun::new(RateTableCache::Dir(dir.0.clone()));
    let star1_cold = define(&cold_run);
    let (eps_before, dydt_before) = twin_studies_m1_z630_eval_bits(&star1_cold);
    let star2_cold = define(&cold_run);
    assert_eq!(shared_a21(&star1_cold), a21_debug(&star2_cold));
    let (eps_after, dydt_after) = twin_studies_m1_z630_eval_bits(&star1_cold);
    assert_ne!(
        eps_after, eps_before,
        "Star 2's overwritten approx21 indices must alter Star 1's cold eps_nuc"
    );
    assert_ne!(dydt_after, dydt_before);

    // 2. Warm run with 94 tables (+ extra unrelated `basic.net` tables):
    //    Star 1 and Star 2 both get Order A and evaluate identically.
    let extra_run = RatesRun::new(RateTableCache::Dir(dir.0.clone()));
    let _basic = NetGeneralInfo::from_name_or_dir_in_run(
        "basic.net",
        None,
        &[],
        &extra_run,
    )
    .expect("basic.net warm extra");
    let warm_run = RatesRun::new(RateTableCache::Dir(dir.0.clone()));
    let star1_warm = define(&warm_run);
    let (eps_w1, dydt_w1) = twin_studies_m1_z630_eval_bits(&star1_warm);
    let star2_warm = define(&warm_run);
    let (eps_w2, dydt_w2) = twin_studies_m1_z630_eval_bits(&star1_warm);
    assert_eq!(order(&star1_warm), order(&star2_warm));
    assert_eq!(eps_w1, eps_w2);
    assert_eq!(dydt_w1, dydt_w2);
    assert_eq!(eps_w1, eps_before);
    assert_eq!(dydt_w1, dydt_before);
    let s_warm = warm_run.cache_summary().expect("warm summary");
    assert_eq!(s_warm.created_cacheable(), 0);

    // 3. Partial warm cache: removing one `which = 1` table causes creation +
    //    lazy fills (`rates/private/rates_support.f90:369-450`).
    let victim =
        reaction_filename(&dir.0, "r_c12_pg_n13", "", 1).expect("victim path");
    assert!(victim.is_file());
    std::fs::remove_file(&victim).expect("remove one cacheable table");
    let partial_run = RatesRun::new(RateTableCache::Dir(dir.0.clone()));
    let _star1_partial = define(&partial_run);
    let s_part = partial_run.cache_summary().expect("partial summary");
    assert_eq!(s_part.created_cacheable(), 1);
    assert_ne!(
        lazy_rows(&partial_run),
        Vec::<String>::new(),
        "deleting a cacheable table must trigger lazy reverse fills"
    );
}

/// `set_cache_suffix_once` locks in the first non-None suffix
/// (`star/private/star_private_def.f90:442`) and writes `<name>_<suffix>.bin`
/// only for `which = 0` tables (`rates/private/rates_support.f90:318-346`).
#[test]
fn test_set_cache_suffix_once_keeps_first_and_applies_to_which_zero() {
    let dir = TempDir::new("suffix");
    let net_path = dir.0.join("al26_suffix.net");
    std::fs::write(
        &net_path,
        "add_isos_and_reactions(\n  neut\n  h1\n  he4\n  mg25\n  al26-1\n  al26-2\n)\n",
    )
    .expect("write al26_suffix.net");
    let run = RatesRun::new(RateTableCache::Dir(dir.0.clone()));
    run.set_cache_suffix_once("first").expect("set first");
    run.set_cache_suffix_once("second").expect("ignore second");
    let net = NetGeneralInfo::from_name_or_dir_in_run(
        "al26_suffix.net",
        Some(&dir.0),
        &[],
        &run,
    )
    .expect("load al26_suffix.net");
    assert!(net.num_reactions > 0);
    let summary = run.cache_summary().expect("summary");
    let which_zero: Vec<_> =
        summary.created.iter().filter(|c| c.which == 0).collect();
    assert!(
        !which_zero.is_empty(),
        "al26_suffix.net must create at least one which=0 rate table"
    );
    for entry in which_zero {
        let expected = dir.0.join(format!("{}_first.bin", entry.name));
        let rejected = dir.0.join(format!("{}_second.bin", entry.name));
        assert!(expected.is_file(), "missing {}", expected.display());
        assert!(!rejected.exists(), "unexpected {}", rejected.display());
    }
}
