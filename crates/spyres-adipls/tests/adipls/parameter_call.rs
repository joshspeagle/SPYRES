// SPDX-License-Identifier: GPL-3.0-or-later
//! The printed output of `setups_adi` and of the parameter-reading call
//! `adipls(1, ...)` (`#171`): the banners, the list of files, the `ofiles`
//! listing (`adipls/adipack.c/gensr/ofiles.c.f:56-86`), the defaults echoed
//! before each read (`adipls.c.d.f:1050-1205`) and `End parameter input`.
//! Astero makes the call with `istdou = istdpr = 6`, so the unit 6 records
//! are compared byte for byte with the standard output of the MESA
//! `26.4.1` astero runs committed in
//! `benchmarks/fortran_mesa/adipls_setup_stdout/parameter_call.txt`
//! (recipe `benchmarks/fortran_mesa/recipes/adipls_setup_stdout.toml`).
//! The parameter input sets `istdpr = 9`, so `End parameter input` and the
//! `res_adipar` line go to unit 9. The parameter call of `srdist`
//! (`adipls/adipack.c/adiajobs/sr/srdist.c.d.f:71-366`) is compared the same
//! way with `srdist_parameter_call.txt` of `astero_adipls`.

use std::path::Path;

use spyres_adipls::{parse_adipls_pruned_in, AdiplsSolver};

use crate::modes_parity::ADIPLS_PRUNED_IN;

fn records_text(solver: &AdiplsSolver, unit: i32) -> String {
    let mut out = String::new();
    for w in solver.pending_parameter_call_records() {
        if w.unit == unit {
            out.push_str(std::str::from_utf8(&w.payload).expect("utf8"));
            out.push('\n');
        }
    }
    out
}

#[test]
fn test_parameter_call_standard_output_matches_mesa_astero_bytes() {
    let want = std::fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join(
            "../../benchmarks/fortran_mesa/adipls_setup_stdout/parameter_call.txt",
        ),
    )
    .expect("reference parameter_call.txt");
    let input = parse_adipls_pruned_in(ADIPLS_PRUNED_IN).expect("parse");
    let solver = AdiplsSolver::new(input);
    let got = records_text(&solver, 6);
    if got != want {
        let line = got
            .lines()
            .zip(want.lines())
            .position(|(a, b)| a != b)
            .map_or_else(
                || "line counts differ".to_string(),
                |i| {
                    format!(
                        "line {}:\n  got  {:?}\n  want {:?}",
                        i + 1,
                        got.lines().nth(i).unwrap_or_default(),
                        want.lines().nth(i).unwrap_or_default()
                    )
                },
            );
        panic!("parameter call stdout differs from MESA: {line}");
    }
}

#[test]
fn test_parameter_call_with_istdpr_9_writes_end_and_res_adipar_to_unit_9() {
    let input = parse_adipls_pruned_in(ADIPLS_PRUNED_IN).expect("parse");
    assert_eq!(input.out.istdpr, 9);
    let solver = AdiplsSolver::new(input);
    assert_eq!(
        records_text(&solver, 9),
        "\n\n End parameter input\n Enter res_adipar with i_param =           1\n"
    );
    assert_eq!(solver.cstdio(), (6, 9));
}

#[test]
fn test_parameter_call_records_stay_pending_and_a_clone_does_not_repeat_them() {
    let input = parse_adipls_pruned_in(ADIPLS_PRUNED_IN).expect("parse");
    let solver = AdiplsSolver::new(input).with_io_dir(crate::io_dir());
    assert_ne!(solver.pending_parameter_call_records().len(), 0);
    let clone = solver.clone();
    assert_eq!(clone.pending_parameter_call_records().len(), 0);
}

/// `astero/test_suite/astero_adipls/redistrb.c.pruned.in` at MESA `26.4.1`.
const ASTERO_ADIPLS_REDISTRB: &str = "2001,,,
24,,,,,,,,,,,,,,,,,
,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,
30,,,,,,,,,
,,,,,,,,,,,
";

#[test]
fn test_srdist_parameter_call_standard_output_matches_mesa_astero_adipls_bytes()
{
    let want = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join(
        "../../benchmarks/fortran_mesa/adipls_setup_stdout/srdist_parameter_call.txt",
    ))
    .expect("reference srdist_parameter_call.txt");
    let cfg = spyres_adipls::parse_redistrb_pruned_in(ASTERO_ADIPLS_REDISTRB)
        .expect("parse");
    let mut got = String::new();
    for w in spyres_adipls::srdist_parameter_call_records(&cfg, 6, 6, 0)
        .expect("records")
    {
        assert_eq!(w.unit, 6);
        got.push_str(std::str::from_utf8(&w.payload).expect("utf8"));
        got.push('\n');
    }
    assert_eq!(got, want);
}

#[test]
fn test_srdist_parameter_call_records_with_istdpr_9_is_an_explicit_error() {
    let cfg = spyres_adipls::parse_redistrb_pruned_in(ASTERO_ADIPLS_REDISTRB)
        .expect("parse");
    assert!(
        spyres_adipls::srdist_parameter_call_records(&cfg, 6, 9, 0).is_err()
    );
}

/// The parameter call with `i_inout = 1` reaches `ofiles`
/// (`srdist.c.d.f:202-210`), which MESA 26.4.1's standalone
/// `redistrb.c.d.x` cannot run (#1693): an explicit error.
#[test]
fn test_srdist_parameter_call_with_i_inout_1_is_an_explicit_error() {
    let cfg = spyres_adipls::parse_redistrb_pruned_in(ASTERO_ADIPLS_REDISTRB)
        .expect("parse");
    let err = spyres_adipls::srdist_parameter_call_records(&cfg, 6, 6, 1)
        .expect_err("i_inout = 1");
    assert!(err.to_string().contains("#1693"), "{err}");
}

/// The parameter call with `istdpr = 29` (`srdist.c.d.f:81-87`): `Change
/// istdpr` goes to the unconnected unit 29 (`fort.29`), the unit is then
/// reconnected to `ttt.redistrb.out`, and standard output gets `Opening
/// standard print`. Compared byte for byte with MESA 26.4.1's
/// `lib/libadipls.a` (`srdist_oracle_driver` with `SRDIST_PARAM_ISTDPR=29`,
/// references in `benchmarks/fortran_mesa/srdist_redist/param_istdpr29/`).
#[test]
fn test_srdist_parameter_call_with_istdpr_29_matches_mesa_libadipls_files() {
    use spyres_adipls::adipls_ofiles::{FortranUnits, UnitForm, UnitStatus};
    let refs = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../benchmarks/fortran_mesa/srdist_redist/param_istdpr29");
    let cfg = spyres_adipls::parse_redistrb_pruned_in(ASTERO_ADIPLS_REDISTRB)
        .expect("parse");
    let dir = crate::io_dir();
    let mut units = FortranUnits::new(dir.clone());
    // Standard output, captured in a file.
    units
        .open(6, "stdout.txt", UnitStatus::Unknown, UnitForm::Formatted)
        .expect("open");
    spyres_adipls::srdist_parameter_call_with_units(&cfg, &mut units, 6, 29, 0)
        .expect("parameter call");
    units.close(6).expect("close");
    units.close(29).expect("close");
    for name in ["stdout.txt", "fort.29", "ttt.redistrb.out"] {
        let got = std::fs::read_to_string(dir.join(name)).expect("output");
        let want = std::fs::read_to_string(refs.join(name)).expect("reference");
        assert_eq!(got, want, "{name}");
    }
}
