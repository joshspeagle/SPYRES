// SPDX-License-Identifier: GPL-3.0-or-later
//! Integration tests for read-only generic `b%` field lookup (`#1832`).

#![forbid(unsafe_code)]

use crate::common;
use spyres_binary::{
    binary_field_catalog, binary_get_field, BinarySystem, FieldLookupError,
    StarFieldValue,
};

fn build_synthetic_binary() -> BinarySystem {
    let mut sys = common::build_rlof_binary_with(2.0, 1.4, 5.0);
    sys.binary_age_yr = 2.5e7;
    sys.ce.ce_ebind1 = -1.5e48;
    sys.counters.num_implicit_trials = 7;
    sys.last_jdot.jdot_gr = -1.25e34;
    sys.last_edot.edot_total = -3.5e-14;
    sys
}

#[test]
fn binary_field_catalog_matches_expected_row_count() {
    assert_eq!(binary_field_catalog().len(), 169);
}

#[test]
fn binary_get_field_reads_scalars_arrays_and_substructs() {
    let sys = build_synthetic_binary();

    match (
        binary_get_field(&sys, "separation").expect("separation"),
        sys.separation,
    ) {
        (StarFieldValue::F64(got), exp) => {
            assert_eq!(got.to_bits(), exp.to_bits());
        }
        other => panic!("unexpected separation value: {other:?}"),
    }
    match (
        sys.get_field("BINARY:Star_Age").expect("star_age"),
        sys.donor.star_age,
    ) {
        (StarFieldValue::F64(got), exp) => {
            assert_eq!(got.to_bits(), exp.to_bits());
        }
        other => panic!("unexpected star_age value: {other:?}"),
    }
    assert_eq!(
        sys.get_field("a_i"),
        Ok(StarFieldValue::Usize(3_usize.saturating_sub(sys.donor_i)))
    );
    assert_eq!(
        sys.get_field("d_i"),
        Ok(StarFieldValue::Usize(sys.donor_i))
    );
    assert_eq!(sys.get_field("num_tries"), Ok(StarFieldValue::Usize(7)));
    assert_eq!(
        sys.get_field("have_star_1"),
        Ok(StarFieldValue::Bool(sys.point_mass_i != 1))
    );
    assert_eq!(
        sys.get_field("have_star_2"),
        Ok(StarFieldValue::Bool(sys.point_mass_i != 2))
    );
    match sys.get_field("rl").expect("rl") {
        StarFieldValue::F64Vec(got) => {
            assert_eq!(got.len(), 2);
            assert_eq!(got[0].to_bits(), sys.rl[0].to_bits());
            assert_eq!(got[1].to_bits(), sys.rl[1].to_bits());
        }
        other => panic!("unexpected rl value: {other:?}"),
    }
    match sys.get_field("jdot_gr").expect("jdot_gr") {
        StarFieldValue::F64(got) => {
            assert_eq!(got.to_bits(), sys.last_jdot.jdot_gr.to_bits());
        }
        other => panic!("unexpected jdot_gr value: {other:?}"),
    }
    match sys.get_field("edot").expect("edot") {
        StarFieldValue::F64(got) => {
            assert_eq!(got.to_bits(), sys.last_edot.edot_total.to_bits());
        }
        other => panic!("unexpected edot value: {other:?}"),
    }
    match sys.get_field("CE_Ebind1").expect("CE_Ebind1") {
        StarFieldValue::F64(got) => {
            assert_eq!(got.to_bits(), sys.ce.ce_ebind1.to_bits());
        }
        other => panic!("unexpected CE_Ebind1 value: {other:?}"),
    }
}

#[test]
fn binary_get_field_reports_unavailable_and_unmapped_explicitly() {
    let sys = build_synthetic_binary();

    for nested in ["s1", "s2", "s_donor", "s_accretor"] {
        let err = sys.get_field(nested).expect_err("nested star must error");
        assert!(matches!(
            err,
            FieldLookupError::Unavailable {
                suite: "binary",
                status: "ported",
                ..
            }
        ));
    }

    let pg = sys.get_field("pg").expect_err("pg must error");
    assert!(matches!(
        pg,
        FieldLookupError::Unavailable {
            suite: "binary",
            status: "headless_plotting",
            ..
        }
    ));

    let unmapped = sys
        .get_field("definitely_not_a_binary_field")
        .expect_err("unknown field must error");
    assert!(matches!(
        unmapped,
        FieldLookupError::Unmapped {
            suite: "binary",
            ..
        }
    ));
}
