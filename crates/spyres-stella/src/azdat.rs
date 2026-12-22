// SPDX-License-Identifier: GPL-3.0-or-later
//! Atomic charge, mass, and solar-sample data from `stella/src/azdat.f:1-21`
//! (`#172`).

use crate::constants::NATOM;

/// Atomic numbers `Zn(1..15)` (`stella/src/azdat.f:16`).
pub const ZN: [i32; NATOM] =
    [1, 2, 6, 7, 8, 10, 11, 12, 13, 14, 16, 18, 20, 26, 28];

/// Atomic numbers with Co appended `ZnCo(1..16)` (`stella/src/azdat.f:17`).
pub const ZN_CO: [i32; NATOM + 1] =
    [1, 2, 6, 7, 8, 10, 11, 12, 13, 14, 16, 18, 20, 26, 28, 27];

/// Atomic weights `AZ(1..15)` (`stella/src/azdat.f:18`).
///
/// Matches upstream literally (note `Ar` and `Ca` are both `40.0`, and `Ni`
/// is `58.0`).
pub const AZ: [f64; NATOM] = [
    1.0, 4.0, 12.0, 14.0, 16.0, 20.0, 23.0, 24.0, 27.0, 28.0, 32.0, 40.0, 40.0,
    56.0, 58.0,
];

/// Reference abundance array `sampleZ(1..15)` (`stella/src/azdat.f:19-20`).
///
/// Elements `0..14` use single-precision `E` literals in upstream Fortran and
/// are widened from `f32` to `f64` to match `gfortran`; element `14` (`Ni`)
/// uses `7.3400d-05` (`f64`).
pub const SAMPLE_Z: [f64; NATOM] = [
    (7.0600e-01_f32) as f64,
    (2.7500e-01_f32) as f64,
    (3.0700e-03_f32) as f64,
    (1.1100e-03_f32) as f64,
    (9.6100e-03_f32) as f64,
    (1.7500e-03_f32) as f64,
    (3.3400e-05_f32) as f64,
    (6.6000e-04_f32) as f64,
    (5.8100e-05_f32) as f64,
    (7.1100e-04_f32) as f64,
    (4.1800e-04_f32) as f64,
    (9.2800e-05_f32) as f64,
    (6.2000e-05_f32) as f64,
    (1.3700e-03_f32) as f64,
    7.3400e-05_f64,
];

/// Element labels printed in `mesa.rho` header (`evesn2.f:315`).
pub const CHAMES_EVE: [&str; NATOM] = [
    "H ", "He", "C ", "N ", "O ", "Ne", "Na", "Mg", "Al", "Si", "S ", "Ar",
    "Ca", "Fe", "Ni",
];

/// Safe-Rust state holding the `COMMON /AZZn/` and `COMMON /SAMPLE/` blocks
/// initialized by `BLOCK DATA azdat` (`stella/src/azdat.f:1-21`).
///
/// `COMMON /AZZn/` (`AZ`, `Zn`, `ZnCo`) is read-only across STELLA, while
/// `COMMON /SAMPLE/` (`sampleZ`) is written by `evesn2.f:474,476,490` in the
/// `Woomix` / foreign-model branches.
#[derive(Debug, Clone, PartialEq)]
pub struct AzdatCommon {
    /// Atomic weights `AZ(1..15)`.
    pub az: [f64; NATOM],
    /// Atomic numbers `Zn(1..15)`.
    pub zn: [i32; NATOM],
    /// Atomic numbers with Co appended `ZnCo(1..16)`.
    pub zn_co: [i32; NATOM + 1],
    /// Reference abundance array `sampleZ(1..15)`.
    pub sample_z: [f64; NATOM],
}

impl Default for AzdatCommon {
    fn default() -> Self {
        Self {
            az: AZ,
            zn: ZN,
            zn_co: ZN_CO,
            sample_z: SAMPLE_Z,
        }
    }
}
