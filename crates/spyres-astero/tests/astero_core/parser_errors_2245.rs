// SPDX-License-Identifier: GPL-3.0-or-later
//! `&astero_search_controls` inputs that MESA `26.4.1`'s namelist read
//! rejects fail with an explicit error naming the control (`#147`, `#2245`).
//!
//! The declared shapes come from `astero/defaults/astero_search.defaults`:
//! `nl(0:3)`, `iscan_factor(0:3)`, `freq_target(0:3,:)`, `l0_n_obs(:)` and the
//! include slots `read_extra_astero_search_inlist(1..5)`. A value of the wrong
//! Fortran type, or a subscript outside the declared bounds, makes the
//! `read(unit, nml=...)` statement fail, which MESA reports through `ierr`
//! (`astero/public/astero_def.f90:842-905`). An include flag set without a
//! file name, a missing include file, or nesting at `level >= 10` is an error
//! upstream as well (`astero_def.f90:862-866`).

#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};

use spyres_astero::inlist::parser::{
    parse_astero_search_controls, parse_astero_search_controls_from_file,
};
use spyres_star::{InlistLoadOptions, StarError};

struct Tmp(PathBuf);

impl Tmp {
    fn new(tag: &str) -> Self {
        static SEQ: std::sync::atomic::AtomicU64 =
            std::sync::atomic::AtomicU64::new(0);
        let id = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let root = std::env::temp_dir()
            .join(format!("spyres_ast_2245_{tag}_{}_{id}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("create temp dir");
        Self(root)
    }
}

impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn write_case(dir: &Path, body: &str) {
    fs::create_dir_all(dir).expect("mkdir");
    fs::write(
        dir.join("inlist_astero_search_controls"),
        format!("&astero_search_controls\n{body}\n/\n"),
    )
    .expect("write inlist");
}

#[test]
fn astero_search_rejects_wrong_types_and_out_of_bounds_subscripts() {
    let tmp = Tmp::new("shape");
    // (assignment, text the error must contain). Each row was checked
    // against a namelist read compiled with the MESA SDK 26.6.1 gfortran,
    // which returns a non-zero iostat for every one.
    //
    // Not listed, a known difference (#2247): an unquoted token for a string,
    // `search_type = 3`. gfortran reads the string '3' with iostat 0; SPYRES
    // rejects it at parse time.
    let cases = [
        ("normalize_chi2_spectro = 1.5", "normalize_chi2_spectro"),
        ("chi2_seismo_fraction = .true.", "chi2_seismo_fraction"),
        ("chi2_seismo_fraction = 'x'", "chi2_seismo_fraction"),
        ("max_num_samples_for_avg = 2.5", "max_num_samples_for_avg"),
        (
            "max_num_samples_for_avg = .true.",
            "max_num_samples_for_avg",
        ),
        ("read_extra_astero_search_inlist(0) = .false.", "1..=5"),
        ("read_extra_astero_search_inlist(6) = .false.", "1..=5"),
        ("read_extra_astero_search_inlist(1,2) = .false.", "1D index"),
        ("read_extra_astero_search_inlist(1) = 1", "boolean"),
        ("extra_astero_search_inlist_name(1) = .true.", "string"),
        ("iscan_factor(4) = 15", "iscan_factor"),
        ("freq_target(4,1) = 1.0", "freq_target"),
        ("freq_target(0,0) = 1.0", "freq_target"),
        ("l0_n_obs(0) = 1", "l0_n_obs"),
        ("chi2_seismo_fraction(2) = 0.5", "chi2_seismo_fraction"),
        ("chi2_seismo_fraction(1) = 0.5", "chi2_seismo_fraction"),
        ("search_type(1) = 'simplex'", "unexpected subscript"),
        ("trace_limits(2) = .true.", "trace_limits"),
        (
            "normalize_chi2_spectro(1,2) = .true.",
            "normalize_chi2_spectro",
        ),
    ];
    for (idx, (assign, needle)) in cases.iter().enumerate() {
        let dir = tmp.0.join(format!("c{idx}"));
        write_case(&dir, assign);
        let err = parse_astero_search_controls(&dir)
            .expect_err(&format!("`{assign}` must be rejected"));
        assert!(
            matches!(err, StarError::InvalidInput(_)),
            "`{assign}`: {err:?}"
        );
        assert!(
            err.to_string().contains(needle),
            "`{assign}`: error `{err}` does not name `{needle}`"
        );
    }
}

#[test]
fn astero_search_include_errors_are_reported() {
    let tmp = Tmp::new("inc");

    let no_name = tmp.0.join("no_name");
    write_case(&no_name, "read_extra_astero_search_inlist(2) = .true.");
    let err = parse_astero_search_controls(&no_name).expect_err("no name");
    assert!(
        err.to_string().contains("without a valid filename"),
        "{err}"
    );

    let missing = tmp.0.join("missing");
    write_case(
        &missing,
        "read_extra_astero_search_inlist(1) = .true.\n\
         extra_astero_search_inlist_name(1) = 'absent_inlist'",
    );
    assert!(parse_astero_search_controls(&missing).is_err());

    let broken = tmp.0.join("broken");
    write_case(
        &broken,
        "read_extra_astero_search_inlist(1) = .true.\n\
         extra_astero_search_inlist_name(1) = 'inlist_broken'",
    );
    fs::write(
        broken.join("inlist_broken"),
        "&astero_search_controls\n x = \n",
    )
    .expect("write");
    let err = parse_astero_search_controls(&broken).expect_err("broken");
    assert!(matches!(err, StarError::IoError(_)), "{err:?}");
    assert!(err.to_string().contains("inlist_broken"), "{err}");

    // A file that includes itself reaches the nesting limit.
    let selfref = tmp.0.join("selfref");
    write_case(
        &selfref,
        "read_extra_astero_search_inlist(1) = .true.\n\
         extra_astero_search_inlist_name(1) = 'inlist_astero_search_controls'",
    );
    let err = parse_astero_search_controls(&selfref).expect_err("recursion");
    assert!(err.to_string().contains("too many levels"), "{err}");
}

#[test]
fn astero_search_from_file_reports_missing_and_unreadable_files() {
    let tmp = Tmp::new("from_file");
    let opts = InlistLoadOptions::default();

    let err = parse_astero_search_controls_from_file(&tmp.0, "nope", opts)
        .expect_err("missing file");
    assert!(matches!(err, StarError::IoError(_)), "{err:?}");
    assert!(err.to_string().contains("Failed to open"), "{err}");

    fs::write(tmp.0.join("bad"), "&astero_search_controls\n x = \n")
        .expect("write");
    let err = parse_astero_search_controls_from_file(&tmp.0, "bad", opts)
        .expect_err("unparseable file");
    assert!(
        err.to_string().contains("Failed while trying to read"),
        "{err}"
    );

    // The default file name and an absolute path read the same controls.
    write_case(&tmp.0, "chi2_seismo_fraction = 0.25d0");
    let by_name = parse_astero_search_controls_from_file(
        &tmp.0,
        " inlist_astero_search_controls ",
        opts,
    )
    .expect("default name");
    let abs = tmp.0.join("inlist_astero_search_controls");
    let by_path = parse_astero_search_controls_from_file(
        Path::new("/"),
        abs.to_str().expect("utf-8 path"),
        opts,
    )
    .expect("absolute path");
    assert_eq!(
        by_name.weights.chi2_seismo_fraction.to_bits(),
        0.25_f64.to_bits()
    );
    assert_eq!(
        by_path.weights.chi2_seismo_fraction.to_bits(),
        0.25_f64.to_bits()
    );
}
