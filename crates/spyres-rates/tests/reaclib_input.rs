// SPDX-License-Identifier: GPL-3.0-or-later
//! `do_read_reaclib` and `extract_rates_from_reaclib`
//! (`rates/private/reaclib_input.f90:76-220`, `:223-636`) on a 578-record
//! REACLIB excerpt, compared bit for bit with what a real `rates_init` leaves
//! in `reaclib` and `reaclib_rates`
//! (`benchmarks/fortran_mesa/rates_oracles/gen_reaclib_extract_oracle.f90`).

#![allow(clippy::many_single_char_names, clippy::too_many_lines)]

use std::path::PathBuf;

use spyres_chem::{generate_nuclide_set, NuclideCatalog};
use spyres_rates::loader::RatesCatalog;
use spyres_rates::reaclib_input::{
    do_extract_rates, do_read_reaclib, extract_rates_from_reaclib, neutrino_q,
};
use spyres_rates::reaction_parameters::WeakInfoEntry;

const EXCERPT: &str = include_str!("data/reaclib_excerpt");

fn oracle_text() -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(
        "../../benchmarks/fortran_mesa/rates_oracles/\
         mesa_26_4_1_reaclib_extract_oracle.tsv",
    );
    std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("missing {}: {e}", path.display()))
}

fn hex(s: &str) -> u64 {
    u64::from_str_radix(s.trim_start_matches("0x"), 16).unwrap()
}

fn hexes<const N: usize>(s: &str) -> [u64; N] {
    let v: Vec<u64> = s.split(',').map(hex).collect();
    v.try_into().expect("column count")
}

fn bracket_list(s: &str) -> Vec<String> {
    s.split(',')
        .map(|t| t.trim_start_matches('[').trim_end_matches(']').to_string())
        .collect()
}

fn bits<const N: usize>(a: &[f64; N]) -> [u64; N] {
    a.map(f64::to_bits)
}

#[test]
fn parsed_excerpt_matches_mesa_reaclib_arrays() {
    let d = do_read_reaclib(EXCERPT).expect("excerpt parses");
    let text = oracle_text();
    let mut rows = 0usize;
    for line in text.lines().filter(|l| l.starts_with("parsed\t")) {
        let c: Vec<&str> = line.split('\t').collect();
        assert_eq!(c.len(), 9, "columns of {line}");
        let i: usize = c[1].parse().unwrap();
        let k = i - 1;
        assert_eq!(d.chapter[k], c[2].parse::<i32>().unwrap(), "chapter {i}");
        assert_eq!(d.species[k].to_vec(), bracket_list(c[3]), "species {i}");
        assert_eq!(d.label[k], c[4], "label {i}");
        assert_eq!(format!("[{}]", d.reaction_flag[k]), c[5], "flag {i}");
        assert_eq!(format!("[{}]", d.reverse_flag[k]), c[6], "rflag {i}");
        assert_eq!(d.qvalue[k].to_bits(), hex(c[7]), "Q {i}");
        assert_eq!(bits(&d.coefficients[k]), hexes::<7>(c[8]), "coef {i}");
        rows += 1;
    }
    assert_eq!(rows, d.chapter.len());
    assert_eq!(rows, 578);
}

#[test]
fn extracted_rates_match_mesa_reaclib_rates() {
    let cat = RatesCatalog::builtin();
    let nuc = NuclideCatalog::builtin_ref();
    let d = do_read_reaclib(EXCERPT).expect("excerpt parses");
    let names: Vec<&str> =
        nuc.entries().iter().map(|e| e.name.as_str()).collect();
    let set = generate_nuclide_set(&names);
    let x = do_extract_rates(
        &d,
        nuc,
        &set,
        true,
        |a, b| cat.weak_by_pair(a, b).map_or(0, |t| t.id),
        |a, b| {
            let ia = u16::try_from(nuc.get_nuclide_index(a)?).ok()?;
            let ib = u16::try_from(nuc.get_nuclide_index(b)?).ok()?;
            cat.weak_info_by_ids(ia, ib)
                .map(|(halflife, qneu)| WeakInfoEntry { halflife, qneu })
        },
    )
    .expect("extraction succeeds");
    let r = &x.data;
    let direct = extract_rates_from_reaclib(
        &d,
        nuc,
        &set,
        true,
        |a, b| cat.weak_by_pair(a, b).map_or(0, |t| t.id),
        |_, _| None,
    )
    .expect("direct extraction succeeds");
    // weak_info only sets Qneu of reaclib weak rates not otherwise special
    assert_eq!(direct.reaction_handle, r.reaction_handle);
    assert_eq!(direct.pspecies, r.pspecies);

    let text = oracle_text();
    let mut header = std::collections::HashMap::new();
    for l in text.lines().filter(|l| l.starts_with("# ")) {
        if let Some((k, v)) = l[2..].split_once(": ") {
            header.insert(k.to_string(), v.to_string());
        }
    }
    assert_eq!(r.len().to_string(), header["nreactions"]);
    assert_eq!(r.num_from_weaklib.to_string(), header["num_from_weaklib"]);

    let (mut nrate, mut nweak, mut nw, mut nnet) =
        (0usize, 0usize, 0usize, 0usize);
    for line in text.lines() {
        let c: Vec<&str> = line.split('\t').collect();
        match c[0] {
            "rate" => {
                assert_eq!(c.len(), 11, "columns of {line}");
                let i: usize = c[1].parse().unwrap();
                let k = i - 1;
                assert_eq!(r.chapter[k].to_string(), c[2], "chapter {i}");
                assert_eq!(r.reaction_handle[k], c[3], "handle {i}");
                assert_eq!(r.reverse_handle[k], c[4], "reverse {i}");
                assert_eq!(
                    format!("[{}]", r.reaction_flag[k]),
                    c[5],
                    "flag {i}"
                );
                assert_eq!(r.category[k].to_string(), c[6], "category {i}");
                let ps: Vec<String> =
                    r.pspecies[k].iter().map(ToString::to_string).collect();
                assert_eq!(ps.join(","), c[7], "pspecies {i}");
                assert_eq!(r.q[k].to_bits(), hex(c[8]), "Q {i}");
                assert_eq!(r.qneu[k].to_bits(), hex(c[9]), "Qneu {i}");
                assert_eq!(
                    bits(&r.coefficients[k]),
                    hexes::<7>(c[10]),
                    "c {i}"
                );
                nrate += 1;
            }
            "network" => {
                assert_eq!(c.len(), 5, "columns of {line}");
                assert_eq!(x.network.nchapters_included.to_string(), c[1]);
                let list = |a: &[i32]| {
                    a.iter()
                        .map(ToString::to_string)
                        .collect::<Vec<_>>()
                        .join(",")
                };
                assert_eq!(list(&x.network.chapters_present), c[2]);
                assert_eq!(list(&x.network.bookmarks[0]), c[3]);
                assert_eq!(list(&x.network.bookmarks[1]), c[4]);
                nnet += 1;
            }
            "weight" => {
                assert_eq!(c.len(), 4, "columns of {line}");
                let k = c[1].parse::<usize>().unwrap() - 1;
                assert_eq!(x.weight[k].to_bits(), hex(c[2]), "weight {k}");
                assert_eq!(x.weight_reverse[k].to_bits(), hex(c[3]), "rev {k}");
                nw += 1;
            }
            "weaklib" => {
                assert_eq!(c.len(), 4, "columns of {line}");
                let i: usize = c[1].parse().unwrap();
                assert_eq!(r.weaklib_ids[i - 1].to_string(), c[2], "id {i}");
                let also = if r.also_in_reaclib[i - 1] { "T" } else { "F" };
                assert_eq!(also, c[3], "also_in_reaclib {i}");
                nweak += 1;
            }
            _ => {}
        }
    }
    assert_eq!(nrate, r.len());
    assert_eq!(nweak, r.num_from_weaklib);
    assert_eq!(nw, r.len());
    assert_eq!(nnet, 1);
}

#[test]
fn neutrino_q_matches_mesa_rows() {
    let text = oracle_text();
    let mut rows = 0usize;
    for line in text.lines().filter(|l| l.starts_with("neutrino_q\t")) {
        let c: Vec<&str> = line.split('\t').collect();
        assert_eq!(c.len(), 5, "columns of {line}");
        let b1 = f64::from_bits(hex(c[2]));
        let b2 = f64::from_bits(hex(c[3]));
        assert_eq!(neutrino_q(b1, b2).to_bits(), hex(c[4]), "row {}", c[1]);
        rows += 1;
    }
    assert_eq!(rows, 7);
}
