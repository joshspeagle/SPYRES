// SPDX-License-Identifier: GPL-3.0-or-later
//! gfortran list-directed `real(dp)` output and the unit model used by the
//! `DGBSVX_wrapper.f90` dumps.

use spyres_mtx::fortran_io::{
    fortran_open, fortran_write_record, list_directed_int, list_directed_real,
};

const EXPECTED: &str = include_str!(
    "../../../../benchmarks/fortran_mesa/list_directed_real/expected.txt"
);

/// Every `# ieee64 0x...` record of the GNU Fortran 15.2.0 oracle (`#1022`)
/// is reproduced byte for byte.
#[test]
fn list_directed_real_matches_gfortran_oracle_records() {
    let mut lines = EXPECTED.lines();
    let mut checked = 0;
    while let Some(line) = lines.next() {
        if let Some(hex) = line.strip_prefix("# ieee64 0x") {
            let bits = u64::from_str_radix(hex.trim(), 16).expect("hex");
            let want = lines.next().expect("value line");
            assert_eq!(
                list_directed_real(f64::from_bits(bits)),
                want,
                "bits {hex}"
            );
            checked += 1;
        }
    }
    assert_eq!(checked, 20, "expected.txt holds 20 value records");
    assert_eq!(list_directed_int(2138), "        2138");
}

/// A unit stays connected: reopening the same file appends, connecting it
/// to another file starts that file afresh.
#[test]
fn fortran_units_append_until_reconnected() {
    let dir = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("fortran_io_units");
    std::fs::create_dir_all(&dir).expect("mkdir");
    let a = dir.join("a.data");
    let b = dir.join("b.data");
    let (a, b) = (a.to_str().unwrap(), b.to_str().unwrap());
    fortran_open(77, a).unwrap();
    fortran_write_record(77, " 1").unwrap();
    fortran_open(77, a).unwrap();
    fortran_write_record(77, " 2").unwrap();
    assert_eq!(std::fs::read_to_string(a).unwrap(), " 1\n 2\n");
    fortran_open(77, b).unwrap();
    fortran_write_record(77, " 3").unwrap();
    fortran_open(77, a).unwrap();
    fortran_write_record(77, " 4").unwrap();
    assert_eq!(std::fs::read_to_string(a).unwrap(), " 4\n");
    assert_eq!(std::fs::read_to_string(b).unwrap(), " 3\n");
}
