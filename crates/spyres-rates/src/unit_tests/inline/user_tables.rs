// SPDX-License-Identifier: GPL-3.0-or-later
//! Inline unit tests for `crate::user_tables`.

use super::*;

#[test]
fn test_parse_weak_rate_name_accepts_wk_and_wk_minus_only() {
    assert_eq!(
        parse_weak_rate_name("r_n14_wk_c14"),
        Some((String::from("n14"), String::from("c14")))
    );
    assert_eq!(
        parse_weak_rate_name("r_c14_wk-minus_n14"),
        Some((String::from("c14"), String::from("n14")))
    );
    assert_eq!(parse_weak_rate_name("r_c14_ag_o18"), None);
    assert_eq!(parse_weak_rate_name("c14_wk_n14"), None);
}

/// `table` put back into the HDF5 stored orientation: each grid is the
/// C-order `(num_lYeRho, num_T9)` dataset, element `iRho * num_T9 + iT`
/// (the inverse of the transpose in [`read_user_weak_table`]).
fn stored_datasets(table: &WeakTable) -> Vec<(&str, Vec<usize>, Vec<f64>)> {
    let (nt, nr) = (table.t9s.len(), table.lyerhos.len());
    let stored = |grid: &[f64]| {
        let mut out = vec![0.0_f64; nt * nr];
        for it in 0..nt {
            for ir in 0..nr {
                out[ir * nt + it] = grid[it * nr + ir];
            }
        }
        out
    };
    vec![
        ("T9s", vec![nt], table.t9s.clone()),
        ("lYeRhos", vec![nr], table.lyerhos.clone()),
        ("lcapture", vec![nr, nt], stored(&table.lcapture)),
        ("ldecay", vec![nr, nt], stored(&table.ldecay)),
        ("lneutrino", vec![nr, nt], stored(&table.lneutrino)),
    ]
}

/// Asserts that `table`, in stored orientation, matches every dataset of
/// the h5py digest `fixture` (shape, SHA-256 and spot values).
fn assert_table_matches_digest(table: &WeakTable, fixture: &str) {
    use crate::h5::tests::{assert_matches_digest, read_digest_fixture};
    let digests = read_digest_fixture(fixture);
    let ours = stored_datasets(table);
    assert_eq!(digests.len(), ours.len(), "{fixture}: dataset count");
    for d in &digests {
        let (_, dims, values) =
            ours.iter().find(|o| o.0 == d.name).expect(&d.name);
        assert_matches_digest(fixture, d, dims, values);
    }
}

/// The stored `(lYeRhos, T9s)` C-order datasets are read into the Fortran
/// array `(num_T9, num_lYeRho)`, so table entry `(iT, iRho)` is stored
/// element `iRho * num_T9 + iT`: transposed back, the loaded tables match
/// the h5py digests of the case files bit for bit.
#[test]
fn test_user_weak_tables_transpose_stored_lyerho_major_data() {
    use crate::h5::tests::case_table_path;
    let Some(list) = case_table_path("weak_rate_list.txt") else {
        return;
    };
    let dir = list.parent().expect("dir").to_path_buf();
    let tables =
        load_user_weak_tables(&list, &dir).expect("load user weak tables");
    assert_eq!(tables.len(), 2);
    let cat = RatesCatalog::builtin();
    for (t, fixture, lhs, rhs) in [
        (&tables[0], "GMP_r_n14_wk_c14.digest.txt", "n14", "c14"),
        (
            &tables[1],
            "GMP_r_c14_wk-minus_n14.digest.txt",
            "c14",
            "n14",
        ),
    ] {
        assert_eq!((t.lhs_name.as_str(), t.rhs_name.as_str()), (lhs, rhs));
        assert_eq!(t.id, cat.weak_by_pair(lhs, rhs).expect("builtin").id);
        assert_table_matches_digest(t, fixture);
    }
}

/// The built-in `be7 -> li7` table (from `S13_r_be7_wk_li7.h5`, the one
/// entry of the default `weak_rate_list.txt`), put into the file's stored
/// orientation, matches the h5py digest of that file bit for bit. No
/// SPYRES data bundle ships `data/rates_data/rate_tables`, so the digest
/// (with the upstream file's sha256) stands in for the file.
#[test]
fn test_builtin_be7_table_matches_s13_h5py_digest() {
    let cat = RatesCatalog::builtin();
    let base = cat.weak_by_pair("be7", "li7").expect("builtin be7");
    assert_table_matches_digest(base, "S13_r_be7_wk_li7.digest.txt");
}

/// `rate_list.txt` reads every pair in the token stream, while
/// `weak_rate_list.txt` drops the rest of the record after each file name
/// (`load_weak.f90:566-570`); a name and its file may sit on separate
/// records in both.
#[test]
fn test_weak_list_drops_rest_of_record_after_each_pair() {
    let dir = std::env::temp_dir()
        .join(format!("spyres_rate_list_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("tmp dir");
    let p = dir.join("list.txt");
    std::fs::write(&p, "! comment\nr_a 'a.h5' r_b 'b.h5'\nr_c\n  'c.h5'\n")
        .expect("write list");
    let names = |v: Vec<(String, String)>| {
        v.into_iter()
            .map(|(n, f)| format!("{n}:{f}"))
            .collect::<Vec<_>>()
    };
    assert_eq!(
        names(read_rate_list(&p).expect("raw list")),
        ["r_a:a.h5", "r_b:b.h5", "r_c:c.h5"]
    );
    assert_eq!(
        names(read_list_pairs(&p, true).expect("weak list")),
        ["r_a:a.h5", "r_c:c.h5"]
    );
    let _ = std::fs::remove_file(&p);
    let _ = std::fs::remove_dir(&dir);
}

#[test]
fn test_read_rate_list_reads_custom_rates_pairs() {
    use crate::h5::tests::case_table_path;
    let Some(list) = case_table_path("rate_list.txt") else {
        return;
    };
    let pairs = read_rate_list(&list).expect("rate list");
    assert_eq!(
        pairs,
        vec![(
            String::from("r_c14_ag_o18"),
            String::from("c14rate_Hashimoto_reduced.txt")
        )]
    );
}
