// SPDX-License-Identifier: GPL-3.0-or-later
//! The colors file loaders against MESA `26.4.1`, bit for bit:
//! `load_sed`, `load_vega_sed`, `load_filter` and `load_lookup_table`
//! (`colors/private/colors_utils.f90`) on the fixtures of
//! `benchmarks/fortran_mesa/colors_loader_oracles`, which exercise
//! list-directed input (record spanning, nulls, slash, repeat counts,
//! exponent forms, the unset-real value) and the lookup-table rules.

use std::path::PathBuf;

use spyres_colors::loader::{
    load_filter_file, load_lookup_table_entries, load_sed_file, load_vega_file,
};

const TSV: &str = include_str!(
    "../../../../benchmarks/fortran_mesa/colors_loader_oracles/mesa_26_4_1_colors_loader_oracles.tsv"
);

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../benchmarks/fortran_mesa/colors_loader_oracles/fixtures")
        .join(name)
}

fn hex(s: &str) -> u64 {
    u64::from_str_radix(s.trim_start_matches("0x"), 16).expect("hex")
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn colors_loaders_match_mesa_26_4_1_bit_for_bit() {
    let mut rows = 0;
    for line in TSV.lines().filter(|l| !l.starts_with('#')) {
        let cols: Vec<&str> = line.split('\t').collect();
        let (routine, name) = (cols[0], cols[1]);
        let n_rows = cols[2].parse::<usize>().unwrap();
        let path = fixture(name);
        if routine == "load_lookup_table" {
            let got = load_lookup_table_entries(&path).expect(name);
            assert_eq!(got.len(), n_rows, "{name}");
            for (row, want) in got.iter().zip(cols[3].split(';')) {
                let fld: Vec<&str> = want.split('|').collect();
                let want_name = &fld[0][1..fld[0].len() - 1];
                assert_eq!(row.file_name, want_name, "{name}");
                assert_eq!(
                    bits(&[row.logg, row.meta, row.teff]),
                    vec![hex(fld[1]), hex(fld[2]), hex(fld[3])],
                    "{name} row {want_name}"
                );
            }
        } else {
            let (xs, ys) = match routine {
                "load_sed" => load_sed_file(&path).expect(name),
                "load_filter" => load_filter_file(&path).expect(name),
                "load_vega_sed" => {
                    let v = load_vega_file(&path).expect(name);
                    (v.wavelengths, v.fluxes)
                }
                other => panic!("unknown routine {other}"),
            };
            let (want_x, want_y): (Vec<u64>, Vec<u64>) = cols[3]
                .split(';')
                .map(|p| {
                    let (a, b) = p.split_once(',').expect("pair");
                    (hex(a), hex(b))
                })
                .unzip();
            assert_eq!(xs.len(), n_rows, "{routine} {name}");
            assert_eq!(bits(&xs), want_x, "{routine} {name} x");
            assert_eq!(bits(&ys), want_y, "{routine} {name} y");
        }
        rows += 1;
    }
    assert_eq!(rows, 7);
}

#[test]
fn colors_loaders_error_where_upstream_leaves_arrays_unset() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("colors_loaders");
    std::fs::create_dir_all(&dir).unwrap();
    let write = |name: &str, body: &str| {
        let p = dir.join(name);
        std::fs::write(&p, body).unwrap();
        p
    };
    // A blank record is counted as a row but supplies no pair (#1288).
    let p = write("sed_blank.txt", "1 2\n\n3 4\n");
    assert!(load_sed_file(&p).is_err());
    // A value split over two records leaves one counted row unread.
    let p = write("vega_split.csv", "h\n1\n2\n3 4\n");
    assert!(load_vega_file(&p).is_err());
    // Leading `#` records are counted but skipped before the header.
    let p = write("filter_comment.dat", "# c\nW,T\n1 0\n2 1\n");
    assert!(load_filter_file(&p).is_err());
    // A row shorter than a found column reads out of bounds upstream.
    let p = write("lookup_short.csv", "file_name,teff\nsed_a.txt\n");
    assert!(load_lookup_table_entries(&p).is_err());
    // A slash reads no value, so the entry stays unset upstream.
    let p = write("lookup_slash.csv", "file_name,teff\nsed_a.txt,/\n");
    assert!(load_lookup_table_entries(&p).is_err());
}
