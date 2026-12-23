// SPDX-License-Identifier: GPL-3.0-or-later
//! Byte-exact MESA 26.4.1 oracles for the formatted file writers of
//! `utils/public/utils_lib.f90` (`append_line`, `append_data`,
//! `append_data_filter_badnums`, #1157).
//!
//! Replays the calls of
//! `benchmarks/fortran_mesa/utils_append_oracles/gen_utils_append_oracles.f90`
//! in the same order on the same file names (inside a fresh temporary
//! directory) and compares `ierr != 0` and every byte of the file after each
//! call with `mesa_26_4_1_utils_append_oracles.tsv`.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use spyres_utils::utils_extra::{
    append_data, append_data_filter_badnums, append_line,
};

const ORACLES: &str = include_str!(
    "../../../../benchmarks/fortran_mesa/utils_append_oracles/mesa_26_4_1_utils_append_oracles.tsv"
);

fn expected() -> BTreeMap<String, (bool, Option<String>)> {
    let mut out = BTreeMap::new();
    for line in ORACLES.lines().filter(|l| !l.starts_with('#')) {
        let cols: Vec<&str> = line.split('\t').collect();
        assert_eq!(cols.len(), 3, "row {line:?}");
        let bytes = match cols[2] {
            "absent" => None,
            "-" => Some(String::new()),
            hex => Some(hex.to_owned()),
        };
        out.insert(cols[0].to_owned(), (cols[1] == "1", bytes));
    }
    out
}

fn file_hex(path: &Path) -> Option<String> {
    use std::fmt::Write as _;
    fs::read(path).ok().map(|bytes| {
        bytes.iter().fold(String::new(), |mut s, b| {
            let _ = write!(s, "{b:02X}");
            s
        })
    })
}

#[test]
fn append_writers_match_mesa_bytes_after_every_call() {
    let rows = expected();
    let dir = std::env::temp_dir()
        .join(format!("spyres_utils_append_{}", std::process::id()));
    fs::create_dir_all(&dir).expect("create sandbox");
    let path = |name: &str| dir.join(name).to_string_lossy().into_owned();

    let qnan = f64::NAN;
    let v4 = [1.0, -2.5, 0.0, -0.0];
    let v5 = [1.0e-300, -1.0e300, 3.0, -1.0e-9, 7.25];
    let v7 = [
        -1.0e-9,
        123.456_789,
        qnan,
        f64::INFINITY,
        f64::NEG_INFINITY,
        -0.0,
        1.0e20,
    ];
    let es = "(1pes26.16e3)";
    let mut checked = 0_usize;
    let mut check = |case: &str, file: &str, result: Result<(), String>| {
        let (ierr, bytes) = rows.get(case).expect("oracle row");
        assert_eq!(result.is_err(), *ierr, "{case}: ierr ({result:?})");
        assert_eq!(&file_hex(Path::new(file)), bytes, "{case}: file bytes");
        checked += 1;
    };

    let f = path("line_es.txt");
    check("line_es_init", &f, append_line(&v4, &f, es, true));
    check(
        "line_es_append",
        &f,
        append_line(&v5, &f, "(3(1pe24.16,1x))", false),
    );
    let f = path("data_f.txt");
    check("data_f_init", &f, append_data(&v7, &f, "(f12.6)", true));
    check(
        "data_g_append",
        &f,
        append_data(&v7, &f, "(1pg24.16e3)", false),
    );
    let f = path("filter_d.txt");
    check(
        "filter_d_init",
        &f,
        append_data_filter_badnums(&v7, &f, "(1pd26.16)", true),
    );
    check(
        "filter_f_append",
        &f,
        append_data_filter_badnums(&v7, &f, "(f12.3)", false),
    );
    check("data_n0_init_existing", &f, append_data(&[], &f, es, true));
    check("line_n0_init_existing", &f, append_line(&[], &f, es, true));
    let f = path("data_n0_new.txt");
    check("data_n0_init_new", &f, append_data(&[], &f, es, true));
    let f = path("no_such_dir/x.txt");
    check("data_bad_path", &f, append_data(&v4, &f, es, true));

    assert_eq!(checked, rows.len(), "every oracle row replayed");
    fs::remove_dir_all(&dir).expect("remove sandbox");
}
