// SPDX-License-Identifier: GPL-3.0-or-later
//! Physical constants of the toy star, in CGS units.
//!
//! The values are CODATA 2018 exact or recommended values and the IAU 2015
//! nominal solar values. The toy star is not compared with any measured
//! star, so these only need to be fixed and documented.

/// Gravitational constant (cm^3 g^-1 s^-2).
pub const G: f64 = 6.674_30e-8;
/// Speed of light (cm s^-1).
pub const C_LIGHT: f64 = 2.997_924_58e10;
/// Boltzmann constant (erg K^-1).
pub const K_B: f64 = 1.380_649e-16;
/// Atomic mass unit (g).
pub const M_U: f64 = 1.660_539_066_60e-24;
/// Avogadro constant (mol^-1).
pub const N_A: f64 = 6.022_140_76e23;
/// Stefan-Boltzmann constant (erg cm^-2 s^-1 K^-4).
pub const SIGMA_SB: f64 = 5.670_374_419e-5;
/// Radiation constant `a = 4 sigma / c` (erg cm^-3 K^-4).
pub const A_RAD: f64 = 4.0 * SIGMA_SB / C_LIGHT;
/// One mega-electronvolt (`MeV`) in erg.
pub const MEV: f64 = 1.602_176_634e-6;
/// Energy per mole of reactions releasing 1 `MeV` each (erg mol^-1).
pub const MEV_PER_MOL: f64 = MEV * N_A;
/// Solar mass `GM_sun / G` with the IAU 2015 nominal `GM_sun` (g).
pub const M_SUN: f64 = 1.327_124_4e26 / G;
/// IAU 2015 nominal solar radius (cm).
pub const R_SUN: f64 = 6.957e10;
/// IAU 2015 nominal solar luminosity (erg s^-1).
pub const L_SUN: f64 = 3.828e33;
/// Julian year (s).
pub const YEAR: f64 = 3.155_76e7;
/// `pi`.
pub const PI: f64 = spyres_next_num::consts::PI;
/// `4 pi`.
pub const FOUR_PI: f64 = 4.0 * PI;
