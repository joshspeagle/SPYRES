// SPDX-License-Identifier: GPL-3.0-or-later
//! `read_reaction_parameters` (`rates/private/rates_initialize.f90:665-1131`)
//! run on MESA 26.4.1's own `reactions.list`, compared bit for bit with the
//! arrays a real `rates_init` leaves in `rates_def`
//! (`benchmarks/fortran_mesa/rates_oracles/gen_reaction_parameters_oracle.f90`).

use std::path::PathBuf;

use spyres_chem::NuclideCatalog;
use spyres_rates::loader::RatesCatalog;
use spyres_rates::reaction_parameters::{
    read_reaction_parameters, ReactionParametersError, WeakInfoEntry,
};

const REACTIONS_LIST: &str = include_str!("data/reactions.list");

fn oracle_text() -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(
        "../../benchmarks/fortran_mesa/rates_oracles/\
         mesa_26_4_1_reaction_parameters_oracle.tsv",
    );
    std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("missing {}: {e}", path.display()))
}

/// `reaction_Name(1:num_predefined_reactions)`: the bundled catalog's first
/// 307 entries (`ir_al26_2_to_al26_1`, `rates_def.f90:627`).
fn predefined(cat: &RatesCatalog) -> Vec<String> {
    let last = cat
        .reaction_id_by_name("r_al26-2_to_al26-1")
        .expect("r_al26-2_to_al26-1 is predefined");
    cat.reactions[..last]
        .iter()
        .map(|r| r.name.clone())
        .collect()
}

fn weak_lookup(
    cat: &'static RatesCatalog,
    nuc: &'static NuclideCatalog,
) -> impl Fn(&str, &str) -> Option<WeakInfoEntry> {
    move |a, b| {
        let ia = u16::try_from(nuc.get_nuclide_index(a)?).ok()?;
        let ib = u16::try_from(nuc.get_nuclide_index(b)?).ok()?;
        cat.weak_info_by_ids(ia, ib)
            .map(|(halflife, qneu)| WeakInfoEntry { halflife, qneu })
    }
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
    let cat = RatesCatalog::builtin();
    let nuc = NuclideCatalog::builtin_ref();
    let p = read_reaction_parameters(
        REACTIONS_LIST,
        &predefined(cat),
        nuc,
        weak_lookup(cat, nuc),
    )
    .expect("reactions.list parses");

    let text = oracle_text();
    let mut rows = 0usize;
    for line in text.lines().filter(|l| !l.starts_with('#')).skip(1) {
        let c: Vec<&str> = line.split('\t').collect();
        assert_eq!(c.len(), 13, "columns of {line}");
        let ir: usize = c[0].parse().unwrap();
        let x = ir - 1;
        assert_eq!(p.reaction_name[x], c[1], "name {ir}");
        assert_eq!(
            p.reaction_categories[x],
            c[2].parse::<i32>().unwrap(),
            "category {ir}"
        );
        assert_eq!(
            p.reaction_ye_rho_exponents[x],
            [c[3].parse::<i32>().unwrap(), c[4].parse::<i32>().unwrap()],
            "exponents {ir}"
        );
        assert_eq!(p.reaction_inputs[x], ints::<6>(c[5]), "inputs {ir}");
        assert_eq!(p.reaction_outputs[x], ints::<8>(c[6]), "outputs {ir}");
        assert_eq!(
            p.reaction_screening_info[x],
            ints::<3>(c[7]),
            "screening {ir}"
        );
        assert_eq!(p.weak_reaction_info[x], ints::<2>(c[8]), "weak info {ir}");
        assert_eq!(
            p.std_reaction_qs[x].to_bits(),
            hex(c[9]),
            "Q {ir} {}",
            c[1]
        );
        assert_eq!(p.std_reaction_neu_qs[x].to_bits(), hex(c[10]), "Qneu {ir}");
        assert_eq!(
            p.weak_low_t_rate[x].to_bits(),
            hex(c[11]),
            "weak_lowT {ir}"
        );
        assert_eq!(
            p.reaction_info[x],
            c[12].trim_end_matches(' '),
            "info {ir}"
        );
        rows += 1;
    }
    assert_eq!(rows, 317, "every oracle row is consumed");
    assert_eq!(p.len(), rows, "no extra parsed reaction");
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
    let cat = RatesCatalog::builtin();
    let nuc = NuclideCatalog::builtin_ref();
    let mut first = String::new();
    let data_line = REACTIONS_LIST
        .lines()
        .find(|l| !l.starts_with('!') && !l.trim().is_empty())
        .expect("a data line");
    first.push_str(data_line);
    first.push('\n');
    let err = read_reaction_parameters(
        &first,
        &predefined(cat),
        nuc,
        weak_lookup(cat, nuc),
    )
    .expect_err("most reactions are absent");
    assert!(matches!(
        err,
        ReactionParametersError::MissingEntries {
            check: "check_std_reaction_Qs",
            ..
        }
    ));
}
