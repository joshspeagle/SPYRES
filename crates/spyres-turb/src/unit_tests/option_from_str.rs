// SPDX-License-Identifier: GPL-3.0-or-later
//! Case-insensitive `FromStr` parsing unit tests for `turb` options (`#1350`).

use std::str::FromStr;

use crate::{MltOption, SemiconvectionOption, ThermohalineOption, TurbError};

#[test]
fn mlt_option_from_str_matches_case_insensitively_and_trims() {
    for (raw, expected) in [
        ("Cox", MltOption::Cox),
        ("cox", MltOption::Cox),
        ("COX", MltOption::Cox),
        ("  cOx\t", MltOption::Cox),
        ("TDC", MltOption::Tdc),
        ("tdc", MltOption::Tdc),
        ("  tDc\n", MltOption::Tdc),
        ("Henyey", MltOption::Henyey),
        ("henyey", MltOption::Henyey),
        ("HENYEY", MltOption::Henyey),
        ("ML1", MltOption::Ml1),
        ("ml1", MltOption::Ml1),
        ("mL1", MltOption::Ml1),
        ("ML2", MltOption::Ml2),
        ("ml2", MltOption::Ml2),
        ("mL2", MltOption::Ml2),
        ("Mihalas", MltOption::Mihalas),
        ("mihalas", MltOption::Mihalas),
        ("mIhAlAs", MltOption::Mihalas),
    ] {
        assert_eq!(MltOption::from_str(raw), Ok(expected), "input={raw:?}");
    }
    assert_eq!(
        MltOption::from_str("  UnknownMlt "),
        Err(TurbError::UnknownMltOption("UnknownMlt".to_string()))
    );
}

#[test]
fn semiconvection_option_from_str_matches_case_insensitively_and_trims() {
    for (raw, expected) in [
        (
            "Langer_85 mixing; gradT = gradr",
            SemiconvectionOption::Langer85GradTIsGradr,
        ),
        (
            "langer_85 mixing; gradt = gradr",
            SemiconvectionOption::Langer85GradTIsGradr,
        ),
        (
            "  LANGER_85 MIXING; GRADT = GRADR\t",
            SemiconvectionOption::Langer85GradTIsGradr,
        ),
        (
            "langer_85 Mixing; GradT = GradR",
            SemiconvectionOption::Langer85GradTIsGradr,
        ),
        ("Langer_85", SemiconvectionOption::Langer85),
        ("langer_85", SemiconvectionOption::Langer85),
        ("LANGER_85", SemiconvectionOption::Langer85),
        ("  LaNgEr_85 ", SemiconvectionOption::Langer85),
    ] {
        assert_eq!(
            SemiconvectionOption::from_str(raw),
            Ok(expected),
            "input={raw:?}"
        );
    }
    assert_eq!(
        SemiconvectionOption::from_str(" UnknownSc "),
        Err(TurbError::UnknownSemiconvectionOption(
            "UnknownSc".to_string()
        ))
    );
}

#[test]
fn thermohaline_option_from_str_matches_case_insensitively_and_trims() {
    for (raw, expected) in [
        ("Kippenhahn", ThermohalineOption::Kippenhahn),
        ("kippenhahn", ThermohalineOption::Kippenhahn),
        ("KIPPENHAHN", ThermohalineOption::Kippenhahn),
        (" kIpPeNhAhN ", ThermohalineOption::Kippenhahn),
        (
            "Traxler_Garaud_Stellmach_11",
            ThermohalineOption::TraxlerGaraudStellmach11,
        ),
        (
            "traxler_garaud_stellmach_11",
            ThermohalineOption::TraxlerGaraudStellmach11,
        ),
        (
            "  TRAXLER_GARAUD_STELLMACH_11\n",
            ThermohalineOption::TraxlerGaraudStellmach11,
        ),
        (
            "Brown_Garaud_Stellmach_13",
            ThermohalineOption::BrownGaraudStellmach13,
        ),
        (
            "brown_garaud_stellmach_13",
            ThermohalineOption::BrownGaraudStellmach13,
        ),
        (
            "Brown_garaud_Stellmach_13",
            ThermohalineOption::BrownGaraudStellmach13,
        ),
    ] {
        assert_eq!(
            ThermohalineOption::from_str(raw),
            Ok(expected),
            "input={raw:?}"
        );
    }
    assert_eq!(
        ThermohalineOption::from_str("\tBadThermohaline "),
        Err(TurbError::UnknownThermohalineOption(
            "BadThermohaline".to_string()
        ))
    );
}
