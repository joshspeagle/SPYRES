// SPDX-License-Identifier: GPL-3.0-or-later
//! The rate-table cache and the run-scoped rates state against MESA 26.4.1
//! (#1656): `benchmarks/fortran_mesa/rates_cache_oracles` defines one net
//! twice in one process, starting from an empty cache (cold) and from the
//! cache the cold run left (warm), and records each definition's reaction
//! order and the lazily filled caches after it.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use spyres_net::approx21::Approx21Indices;
use spyres_net::rate_cache::rattab_grid;
use spyres_net::{NetGeneralInfo, RateTableCache, RatesRun};
use spyres_rates::rate_table_cache::{
    decode_reaction_cache, encode_reaction_cache, reaction_filename,
    read_reaction_from_cache,
};

const NET: &str = "approx21_cr60_plus_co56.net";

fn oracle_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../benchmarks/fortran_mesa/rates_cache_oracles")
}

/// One oracle file: reaction order per tag, lazy rows per stage.
struct Oracle {
    order: BTreeMap<String, Vec<String>>,
    lazy: BTreeMap<String, Vec<String>>,
}

fn read_oracle(name: &str) -> Oracle {
    let text = std::fs::read_to_string(oracle_dir().join(name))
        .unwrap_or_else(|e| panic!("read {name}: {e}"));
    let mut order: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut lazy: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for line in text.lines().filter(|l| !l.starts_with('#')) {
        let f: Vec<&str> = line.split('\t').collect();
        match f[0] {
            "order" => order
                .entry(f[1].to_string())
                .or_default()
                .push(f[3].to_string()),
            "lazy" => lazy
                .entry(f[1].to_string())
                .or_default()
                .push(f[2..].join("\t")),
            _ => {}
        }
    }
    for rows in lazy.values_mut() {
        rows.sort();
    }
    Oracle { order, lazy }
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

fn shared_a21(g: &NetGeneralInfo) -> String {
    format!(
        "{:?}",
        g.approx21_positions
            .read()
            .expect("lock")
            .expect("approx21 positions set")
    )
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
    let a = define(&run);
    let after_a = run.cache_summary().expect("summary");
    assert_eq!(after_a.read_from_cache, 0);
    assert_eq!(after_a.created.len(), a.num_reactions);
    let cacheable = after_a.created_cacheable();
    assert_eq!(order(&a), cold.order["A"], "cold order A");
    assert_eq!(lazy_rows(&run), cold.lazy["A"], "cold lazy after A");
    let b = define(&run);
    assert_eq!(order(&b), cold.order["B"], "cold order B");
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
    let a = define(&run);
    assert_eq!(order(&a), warm.order["A"], "warm order A");
    assert_eq!(lazy_rows(&run), warm.lazy["A"], "warm lazy after A");
    let b = define(&run);
    assert_eq!(order(&b), warm.order["B"], "warm order B");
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
