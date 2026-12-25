// SPDX-License-Identifier: GPL-3.0-or-later
//! Physical constants of the star, in CGS units: the frozen engine's values
//! (MESA `const_def`), so that differences from the frozen run are physics
//! or numerics, not constants.

use spyres_next_micro::consts as fz;

/// Gravitational constant (cm^3 g^-1 s^-2).
pub const G: f64 = fz::STANDARD_CGRAV;
/// Speed of light (cm s^-1).
pub const C_LIGHT: f64 = fz::CLIGHT;
/// Stefan-Boltzmann constant (erg cm^-2 s^-1 K^-4).
pub const SIGMA_SB: f64 = fz::BOLTZ_SIGMA;
/// Radiation constant `a = 4 sigma / c` (erg cm^-3 K^-4).
pub const A_RAD: f64 = fz::CRAD;
/// Solar mass (g).
pub const M_SUN: f64 = fz::MSUN;
/// Solar radius (cm).
pub const R_SUN: f64 = fz::RSUN;
/// Solar luminosity (erg s^-1).
pub const L_SUN: f64 = fz::LSUN;
/// Julian year (s).
pub const YEAR: f64 = fz::SECYER;
/// pi.
pub const PI: f64 = fz::PI;
/// 4 pi.
pub const FOUR_PI: f64 = fz::FOUR_PI;
/// ln 10.
pub const LN10: f64 = fz::LN10;

/// Atomic mass unit (g).
pub const AMU: f64 = fz::AMU;

/// Avogadro constant (mol^-1).
pub const AVO: f64 = fz::AVO;

/// Boltzmann constant (erg K^-1).
pub const BOLTZM: f64 = fz::BOLTZM;

/// Reduced Planck constant (erg s).
pub const HBAR: f64 = fz::HBAR;

/// Electron mass (g).
pub const M_ELECTRON: f64 = fz::ME;

/// Elementary charge (esu).
pub const Q_ELECTRON: f64 = fz::QE;
