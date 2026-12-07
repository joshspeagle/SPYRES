// SPDX-License-Identifier: GPL-3.0-or-later
//! Case-sensitive `FromStr` parsing unit tests matching upstream Fortran `==`
//! and trailing ASCII `' '` trimming (`turb/private/{mlt,semiconvection,thermohaline}.f90`).

use std::str::FromStr;

use crate::{MltOption, SemiconvectionOption, ThermohalineOption, TurbError};

#[test]
fn mlt_option_from_str_matches_exact_case_and_trailing_spaces_only() {
    for (raw, expected) in [
        ("Cox", MltOption::Cox),
        ("Cox   ", MltOption::Cox),
        ("TDC", MltOption::Tdc),
        ("TDC ", MltOption::Tdc),
        ("Henyey", MltOption::Henyey),
        ("Henyey  ", MltOption::Henyey),
        ("ML1", MltOption::Ml1),
        ("ML2", MltOption::Ml2),
        ("Mihalas", MltOption::Mihalas),
    ] {
        assert_eq!(MltOption::from_str(raw), Ok(expected), "input={raw:?}");
    }
    for bad in [
        "cox",
        "tdc",
        "henyey",
        "ml1",
        "ml2",
        "mihalas",
        " Cox",
        "Cox\t",
        "TDC\n",
        "  UnknownMlt ",
    ] {
        assert_eq!(
            MltOption::from_str(bad),
            Err(TurbError::UnknownMltOption(
                bad.trim_end_matches(' ').to_string()
            )),
            "expected Err for {bad:?}"
        );
    }
}

#[test]
fn semiconvection_option_from_str_matches_exact_case_and_trailing_spaces_only()
{
    for (raw, expected) in [
        (
            "Langer_85 mixing; gradT = gradr",
            SemiconvectionOption::Langer85GradTIsGradr,
        ),
        (
            "Langer_85 mixing; gradT = gradr   ",
            SemiconvectionOption::Langer85GradTIsGradr,
        ),
        ("Langer_85", SemiconvectionOption::Langer85),
        ("Langer_85  ", SemiconvectionOption::Langer85),
    ] {
        assert_eq!(
            SemiconvectionOption::from_str(raw),
            Ok(expected),
            "input={raw:?}"
        );
    }
    for bad in [
        "langer_85 mixing; gradt = gradr",
        "langer_85",
        " LANGER_85",
        "Langer_85\t",
        "Langer_85\n",
        " UnknownSc ",
    ] {
        assert_eq!(
            SemiconvectionOption::from_str(bad),
            Err(TurbError::UnknownSemiconvectionOption(
                bad.trim_end_matches(' ').to_string()
            )),
            "expected Err for {bad:?}"
        );
    }
}

#[test]
fn thermohaline_option_from_str_matches_exact_case_and_trailing_spaces_only() {
    for (raw, expected) in [
        ("Kippenhahn", ThermohalineOption::Kippenhahn),
        ("Kippenhahn   ", ThermohalineOption::Kippenhahn),
        (
            "Traxler_Garaud_Stellmach_11",
            ThermohalineOption::TraxlerGaraudStellmach11,
        ),
        (
            "Traxler_Garaud_Stellmach_11 ",
            ThermohalineOption::TraxlerGaraudStellmach11,
        ),
        (
            "Brown_Garaud_Stellmach_13",
            ThermohalineOption::BrownGaraudStellmach13,
        ),
        (
            "Brown_Garaud_Stellmach_13  ",
            ThermohalineOption::BrownGaraudStellmach13,
        ),
    ] {
        assert_eq!(
            ThermohalineOption::from_str(raw),
            Ok(expected),
            "input={raw:?}"
        );
    }
    for bad in [
        "kippenhahn",
        "traxler_garaud_stellmach_11",
        "brown_garaud_stellmach_13",
        " Kippenhahn",
        "Kippenhahn\t",
        "Kippenhahn\n",
        "\tBadThermohaline ",
    ] {
        assert_eq!(
            ThermohalineOption::from_str(bad),
            Err(TurbError::UnknownThermohalineOption(
                bad.trim_end_matches(' ').to_string()
            )),
            "expected Err for {bad:?}"
        );
    }
}
