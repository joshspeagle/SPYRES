// SPDX-License-Identifier: GPL-3.0-or-later
//! `read_reaction_parameters` (`rates/private/rates_initialize.f90:665-1131`)
//! run on MESA 26.4.1's own `reactions.list`, compared bit for bit with the
//! arrays a real `rates_init` leaves in `rates_def`
//! (`benchmarks/fortran_mesa/rates_oracles/gen_reaction_parameters_oracle.f90`).

use std::path::PathBuf;

use spyres_chem::NuclideCatalog;
use spyres_rates::loader::RatesCatalog;
use spyres_rates::rates_state::{MesaDirs, RatesState};

fn oracle_text() -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(
        "../../benchmarks/fortran_mesa/rates_oracles/\
         mesa_26_4_1_reaction_parameters_oracle.tsv",
    );
    std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("missing {}: {e}", path.display()))
}

/// `init1_rates_info`, `weaklib_init` + `load_weak_info_list`,
/// `start_rates_def_init` and `read_reaction_parameters` of `rates_init`
/// (`rates_lib.f90:34-96`, `rates_initialize.f90:1242-1269`) on the fixture
/// `rates_data` (`weak_info.list` and `skip_warnings.list` are MESA's own)
/// and MESA's `reactions.list`.
fn read(list: &str) -> Result<RatesState, String> {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let work = std::env::temp_dir();
    let dirs = MesaDirs {
        mesa_data_dir: manifest
            .join("tests/data/rates_state")
            .to_string_lossy()
            .into_owned(),
        mesa_caches_dir: String::new(),
        mesa_temp_caches_dir: String::new(),
        use_mesa_temp_cache: false,
        work_dir: work,
    };
    let nuc = NuclideCatalog::builtin_ref();
    let mut st = RatesState::new(dirs);
    st.rates_dir = manifest
        .join("tests/data/rates_state/rates_data")
        .to_string_lossy()
        .into_owned();
    st.weaklib_init();
    st.load_weak_info_list().map_err(|e| e.to_string())?;
    st.init1_rates_info().map_err(|e| e.to_string())?;
    st.start_rates_def_init().map_err(|e| e.to_string())?;
    st.read_reaction_parameters(list, nuc)
        .map_err(|e| e.to_string())?;
    Ok(st)
}

fn ints<const N: usize>(s: &str) -> [i32; N] {
    let v: Vec<i32> = s.split(',').map(|t| t.parse().unwrap()).collect();
    v.try_into().expect("column count")
}

fn hex(s: &str) -> u64 {
    u64::from_str_radix(s.trim_start_matches("0x"), 16).unwrap()
}

#[test]
fn parsed_reactions_list_matches_mesa_rates_def_arrays() {
    let st = read("../../reactions.list").expect("reactions.list parses");
    let text = oracle_text();
    let mut rows = 0usize;
    for line in text.lines().filter(|l| !l.starts_with('#')).skip(1) {
        let c: Vec<&str> = line.split('\t').collect();
        assert_eq!(c.len(), 13, "columns of {line}");
        let ir: usize = c[0].parse().unwrap();
        let x = ir - 1;
        assert_eq!(st.reaction_name_at(ir).unwrap(), c[1], "name {ir}");
        assert_eq!(
            st.reaction_categories[x],
            c[2].parse::<i32>().unwrap(),
            "category {ir}"
        );
        assert_eq!(
            st.reaction_ye_rho_exponents[x],
            [c[3].parse::<i32>().unwrap(), c[4].parse::<i32>().unwrap()],
            "exponents {ir}"
        );
        assert_eq!(st.reaction_inputs[x], ints::<6>(c[5]), "inputs {ir}");
        assert_eq!(st.reaction_outputs[x], ints::<8>(c[6]), "outputs {ir}");
        assert_eq!(
            st.reaction_screening_info[x],
            ints::<3>(c[7]),
            "screening {ir}"
        );
        assert_eq!(st.weak_reaction_info[x], ints::<2>(c[8]), "weak info {ir}");
        assert_eq!(
            st.std_reaction_qs[x].to_bits(),
            hex(c[9]),
            "Q {ir} {}",
            c[1]
        );
        assert_eq!(st.std_reaction_neu_qs[x].to_bits(), hex(c[10]), "Qneu {ir}");
        assert_eq!(
            st.weak_low_t_rate[x].to_bits(),
            hex(c[11]),
            "weak_lowT {ir}"
        );
        assert_eq!(
            st.reaction_info[x],
            c[12].trim_end_matches(' '),
            "info {ir}"
        );
        rows += 1;
    }
    assert_eq!(rows, 317, "every oracle row is consumed");
    assert_eq!(st.rates_reaction_id_max, rows, "no extra parsed reaction");
}

#[test]
fn bundled_catalog_lacks_the_last_reaction_of_reactions_list() {
    // The file defines `r1`..`r9` and `r34`, none predefined, so upstream
    // appends them as ids 308..=317 (`rates_initialize.f90:728-745`). The
    // bundled catalog stops at id 316; recorded here so the difference is
    // visible.
    let cat = RatesCatalog::builtin();
    assert_eq!(cat.reactions.len(), 316);
    assert!(cat.reaction_id_by_name("r34").is_none());
}

#[test]
fn truncated_file_is_rejected_by_check_std_reaction_qs() {
    // A one-reaction list next to the fixture leaves most `std_reaction_Qs`
    // at -1d99 (`rates_initialize.f90:1073-1085`).
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reactions.list");
    let text = std::fs::read_to_string(&dir).unwrap();
    let data_line = text
        .lines()
        .find(|l| !l.starts_with('!') && !l.trim().is_empty())
        .expect("a data line");
    let tmp = std::env::temp_dir()
        .join(format!("one_reaction_{}.list", std::process::id()));
    std::fs::write(&tmp, format!("{data_line}\n")).unwrap();
    let err = read(&tmp.to_string_lossy()).expect_err("most reactions are absent");
    assert!(err.contains("check_std_reaction_Qs"), "{err}");
}
