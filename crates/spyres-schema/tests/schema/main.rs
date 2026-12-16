// SPDX-License-Identifier: GPL-3.0-or-later
//! Integration and property-based tests for `spyres-schema`.
//!
//! Verifies:
//! 1. Parsing of MESA `<pkg>/defaults/*.defaults` files into [`ControlDefault`]
//!    entries across logical, integer, float, and string types, underlined
//!    section headers, docstrings, and array overrides.
//! 2. Active column extraction and deduplication from `*_columns.list` files.
//! 3. Fortran `&namelist` (`inlist`) parsing and schema validation, including
//!    rejection of unknown controls, scalar indexing, and type mismatches.
//! 4. Property-based round-trip invariants via `proptest`.

use std::collections::HashSet;
use std::fmt::Write as _;

use proptest::prelude::*;
use spyres_schema::{
    is_headless_plotting_section, is_include_key,
    is_known_upstream_only_section, parse_columns_text, parse_control_value,
    parse_defaults_text, parse_namelist_text,
    parse_namelist_text_with_lower_bounds, upstream_section_keys,
    validate_namelist_block, ControlType, ControlValidationReport,
    ControlValue, SchemaError,
};

/// Representative MESA `eos.defaults` fixture with logical, float, integer,
/// and array controls under underlined section headings.
const SAMPLE_EOS_DEFAULTS: &str = "\
! eos module controls
! ===================

! PC EOS controls
! ---------------
   ! Select whether to use the PC eos.
   ! ::
      use_PC = .false.
      mass_fraction_limit_for_PC = 1d-4
      logRho1_PC_limit = 2.999d0 ! keep < logRho2

! FreeEOS controls
! ----------------
      Zbase = -1
      suffix_for_FreeEOS_Z(:) = ''
      suffix_for_FreeEOS_Z(13) = '_CO'
";

/// Representative `history_columns.list` fixture with active, commented,
/// and duplicate column declarations.
const SAMPLE_COLUMNS: &str = "\
!# general info
   model_number ! step count
   num_zones
   !## age
   star_age ! simulated years
   !star_age_sec
   model_number ! duplicate
";

/// Representative MESA `&eos` namelist fixture.
const SAMPLE_INLIST: &str = "\
&eos
   use_PC = .true.
   mass_fraction_limit_for_PC = 2.5d-4, logRho1_PC_limit = 3
   Zbase = 0.02d0
   suffix_for_FreeEOS_Z(13) = '_O_NE'
/
";

/// Verify `.defaults` and `*_columns.list` extraction and deduplication,
/// checking section titles, broadcast array declarations, and element
/// overrides.
#[test]
fn test_parse_defaults_and_columns() {
    let schema = parse_defaults_text(SAMPLE_EOS_DEFAULTS).unwrap();
    assert_eq!(schema.len(), 5);
    assert_eq!(schema[0].name, "use_PC");
    assert_eq!(schema[0].control_type, ControlType::Logical);
    assert_eq!(schema[0].section, "PC EOS controls");
    assert!(!schema[0].is_array);

    assert_eq!(schema[4].name, "suffix_for_FreeEOS_Z");
    assert!(schema[4].is_array);
    assert_eq!(
        schema[4].element_overrides,
        vec![("13".to_owned(), ControlValue::String("_CO".to_owned()))]
    );

    let cols = parse_columns_text(SAMPLE_COLUMNS);
    assert_eq!(cols.len(), 3);
    assert_eq!(cols[0].name, "model_number");
    assert_eq!(cols[0].section, "general info");
    assert_eq!(cols[2].name, "star_age");
    assert_eq!(cols[2].section, "age");
}

/// Verify Fortran `&namelist` parsing and schema validation rules, including
/// numeric widening (`Zbase = 0.02d0`), strict mode, and error rejection on
/// unknown controls, scalar indexing, and type mismatches.
#[test]
fn test_parse_and_validate_namelist() {
    let schema = parse_defaults_text(SAMPLE_EOS_DEFAULTS).unwrap();
    let blocks = parse_namelist_text(SAMPLE_INLIST).unwrap();
    assert_eq!(blocks.len(), 1);
    assert_eq!(blocks[0].name, "eos");
    assert!(validate_namelist_block(&blocks[0], &schema, false).is_ok());
    assert!(validate_namelist_block(&blocks[0], &schema, true).is_err());

    let bad_unknown =
        parse_namelist_text("&eos\n  no_such_ctrl = 1\n/\n").unwrap();
    assert!(validate_namelist_block(&bad_unknown[0], &schema, false).is_err());

    let bad_sub =
        parse_namelist_text("&eos\n  use_PC(1) = .true.\n/\n").unwrap();
    assert!(validate_namelist_block(&bad_sub[0], &schema, false).is_err());

    let bad_type = parse_namelist_text("&eos\n  use_PC = 1.0d0\n/\n").unwrap();
    assert!(validate_namelist_block(&bad_type[0], &schema, false).is_err());

    assert!(parse_control_value("99999999999999999999", 1).is_err());
    assert!(
        parse_namelist_text("&eos\n  use_PC = .true. / trailing\n").is_err()
    );
    assert!(parse_namelist_text("&eos\n  use_PC() = .true.\n/\n").is_err());
    assert!(parse_namelist_text("&1bad\n  use_PC = .true.\n/\n").is_err());

    let arr_blocks =
        parse_namelist_text("&eos\n  use_PC = .true\n  arr = 8, 8, 8\n/\n")
            .unwrap();
    assert_eq!(arr_blocks[0].assignments.len(), 4);
    assert_eq!(arr_blocks[0].assignments[1].subscript.as_deref(), Some("1"));
    assert_eq!(arr_blocks[0].assignments[3].subscript.as_deref(), Some("3"));
}

proptest! {
    /// Property test: integer and boolean control literals round-trip cleanly
    /// across `[-10_000_000, 10_000_000]` and `.true.`/`.false.`.
    #[test]
    fn prop_control_value_integer_and_logical_roundtrip(
        int_val in -10_000_000_i64..10_000_000_i64,
        bool_val in any::<bool>(),
    ) {
        let parsed_int = parse_control_value(&int_val.to_string(), 1).unwrap();
        prop_assert_eq!(parsed_int, ControlValue::Integer(int_val));

        let bool_str = if bool_val { ".true." } else { ".false." };
        let parsed_bool = parse_control_value(bool_str, 1).unwrap();
        prop_assert_eq!(parsed_bool, ControlValue::Logical(bool_val));
    }
}

#[test]
fn test_headless_plotting_validation_rejects_typos_and_records_keys() {
    let mut rep = ControlValidationReport::default();
    rep.validate_headless_plotting_section(
        "pgstar",
        &["pgstar_interval", "hr_logt_min"],
    );
    rep.validate_headless_plotting_section("pgbinary", &["pgbinary_interval"]);
    rep.validate_headless_plotting_section(
        "astero_pgstar_controls",
        &["echelle_delta_nu"],
    );
    assert!(rep.into_result(false).is_ok());
    assert_eq!(rep.pgstar_plotting_keys.len(), 4);

    let mut bad_rep = ControlValidationReport::default();
    bad_rep.validate_headless_plotting_section("pgstar", &["grid7_file_cnt"]);
    let err = bad_rep
        .into_result(false)
        .expect_err("misspelled &pgstar key must fail loudly");
    assert!(matches!(err, SchemaError::ValidationError { .. }));
    assert!(err.to_string().contains("grid7_file_cnt"));

    let mut bad_pgbin = ControlValidationReport::default();
    bad_pgbin.validate_headless_plotting_section(
        "pgbinary",
        &["not_a_real_pgbinary_key"],
    );
    assert!(bad_pgbin.into_result(true).is_err());

    let mut inactive_pg = ControlValidationReport::default();
    inactive_pg.validate_headless_plotting_section_with_active(
        "pgstar",
        &["pgstar_interval", "grid7_file_cnt"],
        false,
    );
    assert!(inactive_pg.into_result(false).is_ok());
    assert_eq!(inactive_pg.pgstar_plotting_keys.len(), 1);
}

#[test]
fn test_validation_report_enforces_strict_controls_and_opt_out() {
    let sup: HashSet<&str> = ["initial_mass"].into_iter().collect();
    let unused: HashSet<&str> = ["x_logical_ctrl"].into_iter().collect();
    let gui: HashSet<&str> = ["pgstar_flag"].into_iter().collect();

    let mut rep_unimpl = ControlValidationReport::default();
    rep_unimpl.validate_implemented_section(
        "controls",
        &["initial_mass", "terminal_interval"],
        &sup,
        &unused,
        &gui,
    );
    let err_default = rep_unimpl
        .into_result(false)
        .expect_err("unimplemented control must fail by default");
    assert!(err_default.to_string().contains("terminal_interval"));
    assert!(rep_unimpl.into_result(true).is_ok());

    let mut rep_unused = ControlValidationReport::default();
    rep_unused.validate_implemented_section(
        "controls",
        &["x_logical_ctrl"],
        &sup,
        &unused,
        &gui,
    );
    assert!(rep_unused.into_result(false).is_err());
    assert!(rep_unused.into_result(true).is_ok());

    let mut rep_unknown = ControlValidationReport::default();
    rep_unknown.validate_implemented_section(
        "controls",
        &["not_in_mesa_26_4_1"],
        &sup,
        &unused,
        &gui,
    );
    assert!(rep_unknown.into_result(false).is_err());
    assert!(rep_unknown.into_result(true).is_err());

    let mut rep_sec = ControlValidationReport::default();
    rep_sec.unknown_sections.push(String::from("bogus_section"));
    assert!(rep_sec.into_result(true).is_err());
}

#[test]
fn test_include_keys_headless_sections_and_kap_user_keys_recognized() {
    assert!(is_include_key("controls", "read_extra_controls_inlist1"));
    assert!(is_include_key(
        "astero_search_controls",
        "extra_astero_search_inlist_name"
    ));
    assert!(is_headless_plotting_section("pgstar"));
    assert!(is_headless_plotting_section("pgbinary"));
    assert!(is_headless_plotting_section("astero_pgstar_controls"));
    assert!(!is_known_upstream_only_section("colors"));
    assert!(is_known_upstream_only_section("stella"));
    assert!(upstream_section_keys("kap")
        .expect("kap upstream keys")
        .contains("user_kap_xs"));
}

/// Output of `benchmarks/fortran_mesa/namelist_sections_probe/probe_namelist_sections.f90`,
/// generated with MESA SDK `x86_64-linux-26.6.1` (`GNU Fortran (GCC) 15.2.0`)
/// under `-std=f2008`.
const GFORTRAN_PROBE_EXPECTED: &str = include_str!(
    "../../../../benchmarks/fortran_mesa/namelist_sections_probe/expected_output.txt"
);

fn probe_expected_line(case_name: &str) -> &str {
    GFORTRAN_PROBE_EXPECTED
        .lines()
        .find(|line| {
            line.strip_prefix("CASE ")
                .and_then(|rest| rest.split_whitespace().next())
                == Some(case_name)
        })
        .unwrap_or_else(|| panic!("missing oracle row {case_name:?}"))
}

#[derive(Default)]
struct ProbeState {
    arr_a: [i64; 5],
    arr_b: [i64; 5],
    arr_c: [i64; 6],
    arr_d: [i64; 6],
    arr_z: [i64; 4],
    arr_x: [i64; 5],
    arr_l: [bool; 4],
    str_s: String,
}

impl ProbeState {
    fn new() -> Self {
        Self {
            arr_a: [-99; 5],
            arr_b: [-99; 5],
            arr_c: [-99; 6],
            arr_d: [-99; 6],
            arr_z: [-99; 4],
            arr_x: [-99; 5],
            arr_l: [false; 4],
            str_s: String::from("unset"),
        }
    }

    fn apply(&mut self, block: &spyres_schema::NamelistBlock) {
        let as_i64 = |val: &ControlValue| match val {
            ControlValue::Integer(ival) => *ival,
            other => panic!("unexpected value {other:?}"),
        };
        let as_real_i64 = |val: &ControlValue| match val {
            ControlValue::Integer(ival) => *ival,
            ControlValue::Float(fval) => {
                format!("{fval:.0}").parse::<i64>().unwrap()
            }
            other => panic!("unexpected real value {other:?}"),
        };
        for assign in &block.assignments {
            let sub = assign.subscript.as_deref();
            let idx1 = || sub.map_or(1_usize, |text| text.parse().unwrap()) - 1;
            match assign.name.to_ascii_lowercase().as_str() {
                "a" => self.arr_a[idx1()] = as_i64(&assign.value),
                "b" => self.arr_b[idx1()] = as_i64(&assign.value),
                "c" => {
                    let (r_s, c_s) = sub.unwrap().split_once(',').unwrap();
                    let row: usize = r_s.parse().unwrap();
                    let col: usize = c_s.parse().unwrap();
                    self.arr_c[(col - 1) * 2 + (row - 1)] =
                        as_i64(&assign.value);
                }
                "d" => self.arr_d[idx1()] = as_i64(&assign.value),
                "z" => {
                    let idx0: usize = sub.map_or(0, |text| text.parse().unwrap());
                    self.arr_z[idx0] = as_i64(&assign.value);
                }
                "x" => self.arr_x[idx1()] = as_real_i64(&assign.value),
                "l" => {
                    let ControlValue::Logical(flag) = assign.value else {
                        panic!("expected logical");
                    };
                    self.arr_l[idx1()] = flag;
                }
                "s" => {
                    let ControlValue::String(ref text) = assign.value else {
                        panic!("expected string");
                    };
                    self.str_s.clone_from(text);
                }
                other => panic!("unexpected probe var {other}"),
            }
        }
    }

    fn summary(&self) -> String {
        let mut out = String::new();
        let fmt_ints = |vals: &[i64]| -> String {
            vals.iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(",")
        };
        for (label, slice) in [
            ("a", &self.arr_a[..]),
            ("b", &self.arr_b[..]),
            ("c", &self.arr_c[..]),
            ("d", &self.arr_d[..]),
            ("z0", &self.arr_z[..]),
            ("x", &self.arr_x[..]),
        ] {
            if slice.iter().any(|&v| v != -99) {
                let _ = write!(out, " {label}={}", fmt_ints(slice));
            }
        }
        if self.arr_l.iter().any(|&v| v) {
            let ls: String = self
                .arr_l
                .iter()
                .map(|&v| if v { "T" } else { "F" })
                .collect::<Vec<_>>()
                .join(",");
            let _ = write!(out, " l={ls}");
        }
        if self.str_s != "unset" {
            let _ = write!(out, " s='{}'", self.str_s);
        }
        out
    }
}

fn eval_probe_namelist(nml: &str) -> Result<String, SchemaError> {
    let blocks = parse_namelist_text_with_lower_bounds(nml, &|_, name, _| {
        isize::from(!name.eq_ignore_ascii_case("z"))
    })?;
    let mut state = ProbeState::new();
    for block in &blocks {
        state.apply(block);
    }
    Ok(state.summary())
}

#[test]
fn test_namelist_parser_matches_gfortran_f2008_probe_oracle() {
    let cases: &[(&str, &str)] = &[
        ("whole_slice", "&p a(:) = 5 /"),
        ("unsubscripted_scalar", "&p a = 99 /"),
        ("real_slice_single", "&p x(2:3) = 5 /"),
        ("range_partial", "&p b(2:4) = 1, 2 /"),
        ("row2_open_col_single", "&p c(2,:) = 7 /"),
        ("row2_open_col_pair", "&p c(2,:) = 7, 8 /"),
        ("col_major_2d_slice", "&p c(1:2,1:2) = 11, 12, 13 /"),
        ("point_multi", "&p a(3) = 1, 2 /"),
        ("range_open_upper", "&p a(3:) = 1, 2 /"),
        ("repeat_and_null", "&p d = 3*4, , 8 /"),
        ("empty_rhs", "&p a = /"),
        ("leading_null", "&p a = , 2 /"),
        ("repeated_null", "&p a = 2*, 9 /"),
        ("strided_pos", "&p a(2:5:2) = 10, 20 /"),
        ("strided_neg", "&p a(5:2:-1) = 10, 20 /"),
        ("slice_overflow_err", "&p a(2:3) = 1, 2, 3 /"),
        ("zero_based_slice", "&p z(:) = 9 /"),
        ("end_terminator_zero_based", "&p z = 9, 8 &end"),
        ("bare_amp_err", "&p a = 1 2 3 &"),
        ("space_sep_slash", "&p a = 1 2 3 /"),
        ("inverted_slice_err", "&p a(4:2) = 1 /"),
        ("inverted_slice_empty_err", "&p a(4:2) = /"),
        ("implicit_start_pair", "&p a(:3) = 7, 8 /"),
        ("quoted_amp_literal", "&p s = 'foo &' /"),
        ("logical_slice_single", "&p l(:) = .true. /"),
        ("logical_repeat_slice", "&p l(2:4) = 2*.true. /"),
        (
            "multiline_comments",
            "&p ! open group\n  a = 10\n      20 ! second\n  s = 'a!b'\n&END",
        ),
    ];

    for &(case_name, input) in cases {
        let expected_row = probe_expected_line(case_name);
        let mut parts = expected_row.splitn(4, ' ');
        let _case_tag = parts.next().unwrap();
        let _name = parts.next().unwrap();
        let ios: i32 = parts.next().unwrap().parse().unwrap();
        let tail = parts.next().unwrap_or("");
        let expected_tail = if tail.is_empty() {
            String::new()
        } else {
            format!(" {tail}")
        };
        let got = eval_probe_namelist(input);
        if ios == 0 {
            let got_tail =
                got.unwrap_or_else(|e| panic!("{case_name} unexpectedly failed: {e}"));
            assert_eq!(got_tail, expected_tail, "mismatch on case {case_name}");
        } else {
            assert!(
                got.is_err(),
                "expected ParseError matching ios={ios} on case {case_name}, got {got:?}"
            );
        }
    }
}

#[test]
fn test_namelist_zero_stride_returns_parse_error() {
    assert!(parse_namelist_text("&controls\n  x_ctrl(1:3:0) = 1.0d0\n/\n").is_err());
}

#[test]
fn test_namelist_null_assignment_on_unknown_control_fails_validation() {
    let schema = parse_defaults_text(SAMPLE_EOS_DEFAULTS).unwrap();
    let blocks = parse_namelist_text("&eos\n  bogus_ctrl = /\n").unwrap();
    assert!(validate_namelist_block(&blocks[0], &schema, false).is_err());
}

#[test]
fn test_namelist_default_astero_lower_bound_resolves_nl_zero_based() {
    let blocks =
        parse_namelist_text("&astero_search_controls\n  nl(:) = 2\n/\n")
            .unwrap();
    assert_eq!(blocks[0].assignments.len(), 1);
    assert_eq!(blocks[0].assignments[0].subscript.as_deref(), Some("0"));
}

#[test]
fn test_namelist_default_astero_lower_bound_resolves_2d_zero_first_one_second() {
    let blocks = parse_namelist_text(
        "&astero_search_controls\n  freq_target(0,:) = 100.0d0, 200.0d0\n/\n",
    )
    .unwrap();
    assert_eq!(blocks[0].assignments.len(), 2);
    assert_eq!(blocks[0].assignments[0].subscript.as_deref(), Some("0,1"));
    assert_eq!(blocks[0].assignments[1].subscript.as_deref(), Some("0,2"));
}

#[test]
fn test_namelist_2d_open_both_dims_single_value_sets_leading_element() {
    let blocks =
        parse_namelist_text("&pgstar\n  Text_Summary1_name(:,:) = ''\n/\n")
            .unwrap();
    assert_eq!(blocks[0].assignments.len(), 1);
    assert_eq!(blocks[0].assignments[0].subscript.as_deref(), Some("1,1"));
    assert_eq!(
        blocks[0].assignments[0].value,
        ControlValue::String(String::new())
    );
}

#[test]
fn test_namelist_2d_open_first_dim_multiple_values_returns_parse_error() {
    assert!(parse_namelist_text(
        "&pgstar\n  Text_Summary1_name(:,:) = 'a', 'b'\n/\n"
    )
    .is_err());
}
