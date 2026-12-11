// SPDX-License-Identifier: GPL-3.0-or-later
//! `common/cofile/` and the Fortran unit connections of
//! `adipls/adipack.c/gensr/ofiles.c.f`.

use spyres_adipls::adipls_ofiles::{
    AdiplsIo, Cofile, FortranUnits, UnfItem, UnitForm, UnitStatus, UnitWrite,
};
use spyres_adipls::parser::AdiFileUnit;

fn units(pairs: &[(i32, &str)]) -> Vec<AdiFileUnit> {
    pairs
        .iter()
        .map(|&(unit, path)| AdiFileUnit {
            unit,
            path: path.to_owned(),
        })
        .collect()
}

/// `stfile` takes the first match, `opnfil` any match, `nscfil` the `iopen`
/// of the first match, and `newfil` clears the newly-opened flag
/// (`ofiles.c.f:88-264`).
#[test]
fn cofile_lookups_follow_ofiles() {
    let mut c = Cofile::default();
    c.ofiles(&units(&[(9, "a"), (11, "b"), (9, "c")])).unwrap();
    assert_eq!(c.nfiles, 3);
    assert_eq!(c.stfile(9), Some(1));
    assert_eq!(c.stfile(4), None);
    assert!(c.opnfil(11));
    assert!(!c.nscfil(11));
    c.iopen[1] = 2;
    assert!(c.nscfil(11));
    assert!(c.newfil(11));
    assert_eq!(c.iopen[1], 1);
    assert!(!c.newfil(11));
    assert!(!c.nscfil(0));
    c.addfil(4, "d").unwrap();
    assert_eq!(c.stfile(4), Some(4));
    c.addfil(11, "e").unwrap();
    assert_eq!(c.file[1], "e");
    assert_eq!(c.iopen[1], 0);
}

/// Past 99 entries upstream writes outside `common/cofile/` (#169).
#[test]
fn cofile_overflow_is_an_explicit_error() {
    let mut c = Cofile::default();
    let many: Vec<(i32, &str)> = (1..=99).map(|i| (i, "f")).collect();
    c.ofiles(&units(&many)).unwrap();
    let err = c.ofiles(&units(&[(100, "g")])).unwrap_err();
    assert!(err.to_string().contains("#169"), "{err}");
}

/// An unformatted record is the payload between two 4-byte little-endian
/// lengths; a second `OPEN` of the file writes it again from the start.
#[test]
fn unformatted_records_and_rewrite_from_start() {
    let dir = crate::io_dir();
    let mut u = FortranUnits::new(dir.clone());
    u.open(11, "agsm", UnitStatus::Unknown, UnitForm::Unformatted)
        .unwrap();
    let w = UnitWrite::unformatted(11, &[UnfItem::F64(1.5), UnfItem::I32(7)]);
    u.write(&w).unwrap();
    u.write(&w).unwrap();
    u.close(11).unwrap();
    let bytes = std::fs::read(dir.join("agsm")).unwrap();
    let mut rec = Vec::new();
    rec.extend_from_slice(&12_i32.to_le_bytes());
    rec.extend_from_slice(&1.5_f64.to_le_bytes());
    rec.extend_from_slice(&7_i32.to_le_bytes());
    rec.extend_from_slice(&12_i32.to_le_bytes());
    assert_eq!(bytes, [rec.clone(), rec.clone()].concat());
    u.open(11, "agsm", UnitStatus::Unknown, UnitForm::Unformatted)
        .unwrap();
    u.write(&w).unwrap();
    u.close(11).unwrap();
    assert_eq!(std::fs::read(dir.join("agsm")).unwrap(), rec);
}

/// A write to a closed unit opens `fort.<unit>`; `status='old'` needs the
/// file and `status='new'` its absence.
#[test]
fn implicit_fort_file_and_open_status() {
    let dir = crate::io_dir();
    let mut u = FortranUnits::new(dir.clone());
    u.write(&UnitWrite {
        unit: 9,
        form: UnitForm::Formatted,
        payload: b" x".to_vec(),
    })
    .unwrap();
    u.close(9).unwrap();
    assert_eq!(std::fs::read(dir.join("fort.9")).unwrap(), b" x\n");
    assert!(u
        .open(3, "missing", UnitStatus::Old, UnitForm::Formatted)
        .is_err());
    assert!(u
        .open(3, "fort.9", UnitStatus::New, UnitForm::Formatted)
        .is_err());
    u.open(3, "fort.9", UnitStatus::Old, UnitForm::Formatted)
        .unwrap();
    // Reopening the same file in another form is a runtime error.
    assert!(u
        .open(3, "fort.9", UnitStatus::Old, UnitForm::Unformatted)
        .is_err());
}

/// `openf` opens the first `/dev/null` entry with status `old` and later
/// ones as scratch files (`iopen = -1`, so `nscfil` is false); `openfc`
/// opens only for a new unit number (`ofiles.c.f:266-433`).
#[test]
fn openf_dev_null_scratch_and_openfc_reuse() {
    let dir = crate::io_dir();
    std::fs::create_dir_all(dir.join("scratch")).unwrap();
    let mut io = AdiplsIo::new(dir.clone());
    io.cofile
        .ofiles(&units(&[(4, "/dev/null"), (12, "/dev/null"), (11, "gsm")]))
        .unwrap();
    io.openf(4, "u", "u").unwrap();
    assert_eq!(io.nnul, 1);
    assert_eq!(io.cofile.iopen[0], 2);
    assert!(io.cofile.nscfil(4));
    io.openf(12, "u", "u").unwrap();
    assert_eq!(io.nnul, 2);
    assert_eq!(io.cofile.iopen[1], -1);
    assert!(!io.cofile.nscfil(12));
    assert!(io.cofile.filess[1].starts_with("scratch/ttt."));
    let mut idp = -1;
    io.openfc(11, &mut idp, "ut", "u").unwrap();
    assert_eq!(idp, 11);
    assert!(io.units.is_connected(11));
    io.units.close(11).unwrap();
    io.openfc(11, &mut idp, "ut", "u").unwrap();
    // Same unit and file: not reopened, so a later write goes to fort.11.
    assert!(!io.units.is_connected(11));
    assert!(io.openf(77, "u", "u").is_err());
    let dump = io.dmpfil(6);
    assert_eq!(dump[0].payload, b" Assignment of unit numbers to files:");
    assert_eq!(dump[2].payload, b"  4:  /dev/null");
}

const REST: &str = "\
mod.osc.cst.int.out
,,,,,,,
,,1,,,,,,,,,,,,,,,,,,,,
   0,3,0,1,,,,,,,
    1,  220,   ,    1,10,,,,,,,,
,2,100,1000,,,,,,,,,,,,
,,,,,,,,,,,,,,,,
6.67430e-8
,,0,,
1,,,,,,,,,,,,,,,
5,0,0.99,,,,,,,,,,,,,,
,,,,,-1,,,,,,,,,,,,,,
9,10,,20,1,,,,,,,,
1,,,,,,,,,,,,,,,
0,,,,6,,,,,,
,,,,,-5000,100,,,,,,,,,,,,,,,,,,,,,,,,
";

/// `read(istdin,*,end=30) idsin, filein` (`ofiles.c.f:61`) is
/// list-directed: a value may sit on the next record, the rest of the
/// completing record is ignored, a null keeps the previous value, and `'0'`
/// is `/dev/null`.
#[test]
fn ofiles_read_is_list_directed() {
    let text = format!(
        "2  'amdl.mesa' 'ignored' 7\n9\n'ttt.adipls.prt'\n11 '0'\n,,\n-1 ''\n{REST}"
    );
    let input = spyres_adipls::parse_adipls_pruned_in(&text).unwrap();
    let got: Vec<(i32, &str)> = input
        .files
        .iter()
        .map(|f| (f.unit, f.path.as_str()))
        .collect();
    assert_eq!(
        got,
        vec![
            (2, "amdl.mesa"),
            (9, "ttt.adipls.prt"),
            (11, "/dev/null"),
            (11, "/dev/null")
        ]
    );
    let err =
        spyres_adipls::parse_adipls_pruned_in(&format!(",,\n-1 ''\n{REST}"))
            .unwrap_err();
    assert!(err.to_string().contains("#169"), "{err}");
}
