// SPDX-License-Identifier: GPL-3.0-or-later
//! `rates_init` on [`RatesState`] (`rates/public/rates_lib.f90:34-96` and the
//! readers it calls) run on the `rates_data` fixture, compared bit for bit
//! with the module state a real MESA 26.4.1 `rates_init` builds from the same
//! files (`benchmarks/fortran_mesa/rates_oracles/gen_rates_state_oracle.f90`),
//! and the rates caches compared byte for byte with the ones that MESA run
//! wrote (`tests/data/rates_state/mesa_cache/`).

#![allow(clippy::too_many_lines)]

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use spyres_chem::NuclideCatalog;
use spyres_rates::rates_state::{MesaDirs, RatesState, WeakRateTableEntry};

fn manifest() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn oracle_text() -> String {
    let path = manifest().join(
        "../../benchmarks/fortran_mesa/rates_oracles/\
         mesa_26_4_1_rates_state_oracle.tsv",
    );
    std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("missing {}: {e}", path.display()))
}

fn hex(s: &str) -> u64 {
    u64::from_str_radix(s.trim_start_matches("0x"), 16).unwrap()
}

fn hexes(s: &str) -> Vec<u64> {
    s.split(',').map(hex).collect()
}

fn ints(s: &str) -> Vec<i32> {
    s.split(',').map(|t| t.parse().unwrap()).collect()
}

/// A fresh directory under the target dir for this test.
fn scratch(name: &str) -> PathBuf {
    let base = std::env::var_os("CARGO_TARGET_TMPDIR")
        .map_or_else(std::env::temp_dir, PathBuf::from)
        .join(format!("rates_state_{name}_{}", std::process::id()));
    if base.exists() {
        std::fs::remove_dir_all(&base).unwrap();
    }
    std::fs::create_dir_all(&base).unwrap();
    base
}

fn dirs(work: &Path) -> MesaDirs {
    MesaDirs {
        mesa_data_dir: manifest()
            .join("tests/data/rates_state")
            .to_string_lossy()
            .into_owned(),
        mesa_caches_dir: String::new(),
        mesa_temp_caches_dir: String::new(),
        use_mesa_temp_cache: false,
        work_dir: work.to_path_buf(),
    }
}

/// `rates_init` (`rates/public/rates_lib.f90:34-96`) step by step, as the
/// oracle run calls it: no Suzuki tables, no special weak rates.
fn init_steps(work: &Path, cache: &Path) -> RatesState {
    let nuc = NuclideCatalog::builtin_ref();
    let mut st = RatesState::new(dirs(work));
    st.rates_table_dir = "rate_tables".to_string();
    st.set_rates_cache_dir(&cache.to_string_lossy()).unwrap();
    st.use_suzuki_tables = false;
    st.weaklib_init();
    st.load_weak_data(nuc).expect("load_weak_data");
    st.reaclib_init("../../reaclib_excerpt");
    st.do_read_reaclib().expect("do_read_reaclib");
    st.init_rates_info("../../reactions.list", nuc)
        .expect("init_rates_info");
    st
}

/// The same through the `rates_init` entry point.
fn init(work: &Path, cache: &Path) -> RatesState {
    let nuc = NuclideCatalog::builtin_ref();
    let mut st = RatesState::new(dirs(work));
    st.rates_init(
        "../../reactions.list",
        "../../reaclib_excerpt",
        "rate_tables",
        false,
        false,
        "",
        "",
        &cache.to_string_lossy(),
        nuc,
    )
    .expect("rates_init on the fixture");
    st
}

fn check_against_oracle(st: &RatesState) {
    let text = oracle_text();
    let mut counts: HashMap<String, String> = HashMap::new();
    let mut kinds = HashMap::<&str, usize>::new();
    let reaclib = st.reaclib_rates.as_ref().expect("reaclib_rates");
    for line in text.lines().filter(|l| !l.starts_with('#')) {
        let cols: Vec<&str> = line.split('\t').collect();
        *kinds.entry(cols[0]).or_default() += 1;
        match cols[0] {
            "count" | "real" => {
                counts.insert(cols[1].to_string(), cols[2].to_string());
            }
            "reaction" => {
                let i: usize = cols[1].parse().unwrap();
                let k = i - 1;
                let name = st.reaction_name_at(i).unwrap();
                assert_eq!(name, cols[2], "name {i}");
                assert_eq!(
                    st.get_rates_reaction_id(&name).to_string(),
                    cols[3],
                    "dict {i}"
                );
                assert_eq!(st.reaction_info[k], cols[4], "info {i}");
                assert_eq!(
                    st.reaction_categories[k].to_string(),
                    cols[5],
                    "cat {i}"
                );
                assert_eq!(
                    st.reaction_inputs[k].to_vec(),
                    ints(cols[6]),
                    "in {i}"
                );
                assert_eq!(
                    st.reaction_outputs[k].to_vec(),
                    ints(cols[7]),
                    "out {i}"
                );
                assert_eq!(
                    st.reaction_screening_info[k].to_vec(),
                    ints(cols[8]),
                    "scr {i}"
                );
                assert_eq!(
                    st.weak_reaction_info[k].to_vec(),
                    ints(cols[9]),
                    "weak {i}"
                );
                assert_eq!(
                    st.reaction_ye_rho_exponents[k].to_vec(),
                    ints(cols[10]),
                    "ye {i}"
                );
                assert_eq!(
                    st.std_reaction_qs[k].to_bits(),
                    hex(cols[11]),
                    "Q {i}"
                );
                assert_eq!(
                    st.std_reaction_neu_qs[k].to_bits(),
                    hex(cols[12]),
                    "Qneu {i}"
                );
                assert_eq!(
                    st.weak_low_t_rate[k].to_bits(),
                    hex(cols[13]),
                    "lowT {i}"
                );
            }
            "weak_info" => {
                let i: usize = cols[1].parse().unwrap();
                assert_eq!(
                    st.weak_info_list_halflife[i - 1].to_bits(),
                    hex(cols[2])
                );
                assert_eq!(
                    st.weak_info_list_qneu[i - 1].to_bits(),
                    hex(cols[3])
                );
            }
            "weak" => {
                let i: usize = cols[1].parse().unwrap();
                let k = i - 1;
                assert_eq!(st.weak_lhs_nuclide_name[k], cols[2], "lhs {i}");
                assert_eq!(st.weak_rhs_nuclide_name[k], cols[3], "rhs {i}");
                assert_eq!(st.weak_lhs_nuclide_id[k].to_string(), cols[4]);
                assert_eq!(st.weak_rhs_nuclide_id[k].to_string(), cols[5]);
                assert_eq!(
                    st.weak_reaclib_id[k].to_string(),
                    cols[6],
                    "reaclib id {i}"
                );
                assert_eq!(
                    st.do_get_weak_rate_id(cols[2], cols[3]).to_string(),
                    cols[7]
                );
                assert_eq!(
                    st.do_get_weak_info_list_id(cols[2], cols[3]).to_string(),
                    cols[8]
                );
            }
            "weak_axes" | "weak_data" => {
                let i: usize = cols[1].parse().unwrap();
                let Some(WeakRateTableEntry::Weaklib(t)) =
                    st.weak_reactions_tables[i - 1].as_ref()
                else {
                    panic!("table {i}");
                };
                if cols[0] == "weak_axes" {
                    let b: Vec<u64> =
                        t.t9s.iter().map(|v| v.to_bits()).collect();
                    assert_eq!(b, hexes(cols[2]));
                    let b: Vec<u64> =
                        t.ly_e_rhos.iter().map(|v| v.to_bits()).collect();
                    assert_eq!(b, hexes(cols[3]));
                } else {
                    let ii: usize = cols[2].parse().unwrap();
                    let j: usize = cols[3].parse().unwrap();
                    let kk: usize = cols[4].parse().unwrap();
                    let want = hexes(cols[5]);
                    for m in 0..4 {
                        let v = t.data[t.index(m, kk - 1, j - 1, ii - 1)];
                        assert_eq!(
                            v.to_bits(),
                            want[m],
                            "data {m} {kk} {j} {ii} table {i}"
                        );
                    }
                }
            }
            "rate" => {
                let i: usize = cols[1].parse().unwrap();
                let k = i - 1;
                let r = &reaclib.data;
                assert_eq!(r.chapter[k].to_string(), cols[2]);
                assert_eq!(r.reaction_handle[k], cols[3], "handle {i}");
                assert_eq!(r.reverse_handle[k], cols[4], "reverse {i}");
                assert_eq!(format!("[{}]", r.reaction_flag[k]), cols[5]);
                assert_eq!(r.category[k].to_string(), cols[6], "category {i}");
                assert_eq!(
                    r.pspecies[k].to_vec(),
                    ints(cols[7]),
                    "pspecies {i}"
                );
                assert_eq!(r.q[k].to_bits(), hex(cols[8]), "Q {i}");
                assert_eq!(r.qneu[k].to_bits(), hex(cols[9]), "Qneu {i}");
                let b: Vec<u64> =
                    r.coefficients[k].iter().map(|v| v.to_bits()).collect();
                assert_eq!(b, hexes(cols[10]), "coefficients {i}");
                assert_eq!(
                    st.reaclib_index(&r.reaction_handle[k]).to_string(),
                    cols[11],
                    "reaclib_index {i}"
                );
                assert_eq!(
                    st.reaclib_reverse(&r.reverse_handle[k]).to_string(),
                    cols[12],
                    "reaclib_reverse {i}"
                );
            }
            "rev" => {
                let i: usize = cols[1].parse().unwrap();
                let k = i - 1;
                assert_eq!(
                    reaclib.rev.weak_mask[k].to_bits(),
                    hex(cols[2]),
                    "weak_mask {i}"
                );
                let b: Vec<u64> = reaclib.rev.inverse_coefficients[k]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect();
                assert_eq!(b, hexes(cols[3]), "inverse_coefficients {i}");
                assert_eq!(
                    reaclib.rev.inverse_exp[k].to_string(),
                    cols[4],
                    "inverse_exp {i}"
                );
                let b: Vec<u64> = reaclib.rev.inverse_part[k]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect();
                assert_eq!(b, hexes(cols[5]), "inverse_part {i}");
            }
            other => panic!("unknown oracle row kind {other}"),
        }
    }
    assert_eq!(
        counts["rates_reaction_id_max"],
        st.rates_reaction_id_max.to_string()
    );
    assert_eq!(
        counts["num_weak_reactions"],
        st.num_weak_reactions.to_string()
    );
    assert_eq!(
        counts["num_weak_info_list_reactions"],
        st.num_weak_info_list_reactions.to_string()
    );
    assert_eq!(counts["nreaclib"], st.reaclib.chapter.len().to_string());
    assert_eq!(counts["nreactions"], reaclib.data.len().to_string());
    assert_eq!(
        counts["num_from_weaklib"],
        reaclib.data.num_from_weaklib.to_string()
    );
    assert_eq!(counts["nrattab"], st.rattab.nrattab.to_string());
    assert_eq!(hex(&counts["reaclib_min_T9"]), st.reaclib_min_t9.to_bits());
    assert_eq!(hex(&counts["rattab_tstp"]), st.rattab.tstp.to_bits());
    assert_eq!(
        kinds["reaction"], st.rates_reaction_id_max,
        "every reaction row read"
    );
    assert_eq!(kinds["rate"], reaclib.data.len(), "every rate row read");
    assert_eq!(kinds["rev"], reaclib.data.len(), "every rev row read");
    assert_eq!(kinds["weak"], st.num_weak_reactions, "every weak row read");
}

#[test]
fn rates_init_on_fixture_matches_mesa_state_and_writes_mesa_caches() {
    let work = scratch("work");
    let cache = scratch("cache");
    let st = init_steps(&work, &cache);
    check_against_oracle(&st);
    // `lookup_rate_name` (`rates_initialize.f90:1292-1302`): a predefined
    // name, one appended from reactions.list, and a missing one.
    assert_eq!(st.lookup_rate_name("r1212").unwrap(), 1);
    assert_eq!(
        st.lookup_rate_name("r34").unwrap(),
        i64::try_from(st.get_rates_reaction_id("r34")).unwrap()
    );
    assert_eq!(st.lookup_rate_name("r_not_a_rate").unwrap(), -1);
    for f in ["jina_reaclib.bin", "weakreactions.bin"] {
        let ours = std::fs::read(cache.join(f)).unwrap();
        let mesa = std::fs::read(
            manifest().join("tests/data/rates_state/mesa_cache").join(f),
        )
        .unwrap();
        assert!(ours == mesa, "{f}: cache bytes differ from MESA's");
    }
    // Second run reads both caches (`reaclib_input.f90:91-104`,
    // `load_weak.f90:174-185`) and must build the same state.
    let st2 = init(&work, &cache);
    check_against_oracle(&st2);
}

#[test]
fn rate_from_file_add_reaction_for_handle_and_extract_reaclib_rates() {
    let work = scratch("work_extra");
    let cache = scratch("cache_extra");
    let nuc = NuclideCatalog::builtin_ref();
    let mut st = init_steps(&work, &cache);
    let handle = "r_c12_c12_to_ne20_he4";
    assert_eq!(st.lookup_rate_name(handle).unwrap(), -1);
    let prev_max = st.rates_reaction_id_max;

    // `read_rate_from_file` -> `rate_from_file` ->
    // `do_add_reaction_for_handle` -> `setup_io` (repeated c12 inputs,
    // distinct ne20 and he4 outputs).
    st.rate_from_file(handle, "custom_c12_c12.dat", nuc)
        .expect("rate_from_file registers handle");
    assert_eq!(st.rates_reaction_id_max, prev_max + 1);
    let ir = usize::try_from(st.lookup_rate_name(handle).unwrap()).unwrap();
    let c12 = i32::try_from(nuc.get_nuclide_index("c12").unwrap()).unwrap();
    let ne20 = i32::try_from(nuc.get_nuclide_index("ne20").unwrap()).unwrap();
    let he4 = i32::try_from(nuc.get_nuclide_index("he4").unwrap()).unwrap();
    assert_eq!(st.reaction_inputs[ir - 1], [2, c12, 0, 0, 0, 0]);
    assert_eq!(st.reaction_outputs[ir - 1], [1, ne20, 1, he4, 0, 0, 0, 0]);
    let ri = &st.raw_rates_records[ir - 1];
    assert!(ri.use_rate_table);
    assert!(ri.need_to_read);
    assert_eq!(ri.rate_fname, "custom_c12_c12.dat");

    // Calling `do_add_reaction_for_handle` on an existing handle is a no-op.
    st.do_add_reaction_for_handle(handle, nuc)
        .expect("idempotent do_add_reaction_for_handle");
    assert_eq!(st.rates_reaction_id_max, prev_max + 1);

    // `extract_reaclib_rates` matches the state built by `rates_init`.
    let names: Vec<&str> =
        nuc.entries().iter().map(|e| e.name.as_str()).collect();
    let set = spyres_chem::generate_nuclide_set(&names);
    let extracted = st
        .extract_reaclib_rates(&set, nuc, true)
        .expect("extract_reaclib_rates");
    let baseline = st.reaclib_rates.as_ref().expect("reaclib_rates");
    assert_eq!(extracted.data.len(), baseline.data.len());
    assert_eq!(
        extracted.data.reaction_handle,
        baseline.data.reaction_handle
    );
    for (a, b) in extracted.data.q.iter().zip(&baseline.data.q) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    for (ca, cb) in extracted
        .data
        .coefficients
        .iter()
        .zip(&baseline.data.coefficients)
    {
        for (a, b) in ca.iter().zip(cb) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
}
