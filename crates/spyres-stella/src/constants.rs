// SPDX-License-Identifier: GPL-3.0-or-later
//! Shared STELLA dimensions, physical constants, and unit conversions
//! (`stella/obj/nfreq_and_mzone.inc`, `stella/src/opazr.f:12-16`,
//! `stella/eve/evesn2.f:442-464`; `#172`).

use spyres_math::crlibm::{log10_rn, pow_rn};

/// Number of frequency bins (`stella/obj/nfreq_and_mzone.inc:1`).
pub const NFREQ: usize = 40;
/// Number of mass zones from center to surface (`stella/obj/nfreq_and_mzone.inc:2`).
pub const MZON: usize = 400;
/// Number of tracked atomic species (`Natom = 15`).
pub const NATOM: usize = 15;
/// Maximum ionization stages per element in `URSOS` (`Nstage = 28`).
pub const NSTAGE: usize = 28;
/// Ionization stages tracked in `URSOSZ` (`Nstagez = 2`).
pub const NSTAGEZ: usize = 2;
/// Number of hydrodynamic variables per zone (`NVARS = 3`).
pub const NVARS: usize = 3;
/// State vector dimension (`NYDIM = (NVARS + 2 * NFREQ) * MZON`).
pub const NYDIM: usize = (NVARS + 2 * NFREQ) * MZON;
/// Maximum backward-differentiation order (`MAXDER = 4`).
pub const MAXDER: usize = 4;
/// Maximum observer frequency count (`Mfreq = 130`).
pub const MFREQ: usize = 130;
/// Maximum output epoch count (`KOMAX = 80`).
pub const KOMAX: usize = 80;

// Exact STELLA physical and unit constants (`evesn2.f:12-16`, `opazr.f:12-16`).
/// Pi (`3.1415926535897932d+00`).
pub const PI: f64 = std::f64::consts::PI;
/// Reduced Planck constant (erg s).
pub const H_PLANC: f64 = 1.054_571_628_0e-27;
/// Speed of light (cm s^-1).
pub const CS: f64 = 2.997_924_580_0e+10;
/// Boltzmann constant (erg K^-1).
pub const BOLTZK: f64 = 1.380_650_400_0e-16;
/// Avogadro constant (mol^-1).
pub const AVOGAR: f64 = 6.022_141_790_0e+23;
/// Atomic mass unit (g).
pub const AMBRUN: f64 = 1.660_538_783_2e-24;
/// Electron mass (g).
pub const AM_ELEC: f64 = 9.109_382_150_0e-28;
/// Elementary charge (statC).
pub const ECHARG: f64 = 4.803_204_270_0e-10;
/// Gravitational constant (cm^3 g^-1 s^-2).
pub const CG: f64 = 6.674_280_000_0e-08;
/// Solar mass (g).
pub const CMS: f64 = 1.988_400_000_0e+33;
/// Solar radius (cm).
pub const R_SOL: f64 = 6.955_100_000_0e+10;
/// Log10 radius unit (`ULGR = 14.0`, cm).
pub const ULGR: f64 = 1.400_000_000_0e+01;
/// Pressure unit in `URSOS`/`URSOSZ` (`UPURS = 1.0e7`).
pub const UPURS: f64 = 1.000_000_000_0e+07;
/// Log10 pressure shift (`ULGPU = 7.0`).
pub const ULGPU: f64 = 7.000_000_000_0e+00;
/// Log10 energy shift (`ULGEU = 13.0`).
pub const ULGEU: f64 = 1.300_000_000_0e+01;
/// Parsec (cm).
pub const UPC: f64 = 3.085_677_600_0e+18;
/// Temperature unit (`UTP = 1.0e5` K).
pub const UTP: f64 = 1.000_000_000_0e+05;
/// Density unit (`URHO = 1.0e-6` g cm^-3).
pub const URHO: f64 = 1.000_000_000_0e-06;
/// Radiation constant (erg cm^-3 K^-4).
pub const CARAD: f64 = 7.565_768_019_1e-15;
/// Stefan-Boltzmann constant (erg cm^-2 s^-1 K^-4).
pub const CSIGM: f64 = 5.670_400_477_8e-05;
/// Erg per eV.
pub const ERGEV: f64 = 1.602_176_486_4e-12;
/// Kelvin per eV.
pub const GRAD_EV: f64 = 1.160_450_528_5e+04;
/// Dimensionless radiation constant in STELLA units (`RADC`).
pub const RADC: f64 = 7.565_768_019_1e-02;
/// Thomson scattering coefficient (`CTOMP`).
pub const CTOMP: f64 = 4.006_204_857_5e-01;
/// Free-free opacity coefficient (`CCAPS`).
pub const CCAPS: f64 = 2.690_121_372_6e+01;
/// Heavy-element free-free coefficient (`CCAPZ`).
pub const CCAPZ: f64 = 9.896_403_472_5e+00;

/// Derived STELLA dimensionless unit factors computed at `evesn2.f:442-464`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StellaUnits {
    /// `ULGTP = log10(UTP)`.
    pub ulg_tp: f64,
    /// `ULGPL = log10(URHO)`.
    pub ulg_pl: f64,
    /// `ULGTM = -(log10(4 * pi * CG) + ULGPL) / 2`.
    pub ulg_tm: f64,
    /// `ULGP = ULGPL + 2 * (ULGR - ULGTM)`.
    pub ulg_p: f64,
    /// `ULGV = ULGR - ULGTM`.
    pub ulg_v: f64,
    /// `UV = 10^ULGV`.
    pub uv: f64,
    /// `ULGE = 2 * (ULGR - ULGTM)`.
    pub ulg_e: f64,
    /// `UEPRI = 4 * pi * 10^(ULGPL + 3*ULGR + ULGE - 50)`.
    pub uepri: f64,
    /// `UTIME = 10^ULGTM` (s).
    pub utime: f64,
    /// `UR = 10^ULGR` (cm).
    pub ur: f64,
    /// `UP = 10^(ULGP - ULGPU)`.
    pub up: f64,
    /// `UPI = 1 / UP`.
    pub upi: f64,
    /// `UE = 10^(ULGE - ULGEU)`.
    pub ue: f64,
    /// `UEI = 1 / UE`.
    pub uei: f64,
    /// `CK1`.
    pub ck1: f64,
    /// `CK2`.
    pub ck2: f64,
    /// `CFR`.
    pub cfr: f64,
    /// `CRAOLD = 1.0`.
    pub cra_old: f64,
    /// `UM = 4 * pi * 10^(ULGPL + 3*ULGR) / CMS` (Msun).
    pub um: f64,
    /// `URM = UR / R_SOL`.
    pub urm: f64,
    /// `ULGCAP`.
    pub ulg_cap: f64,
    /// `ULGEPS`.
    pub ulg_eps: f64,
}

impl StellaUnits {
    /// Compute unit factors matching `stella/eve/evesn2.f:442-464`.
    #[must_use]
    pub fn from_log_scales(ulg_cap: f64, ulg_eps: f64) -> Self {
        let ulg_tp = log10_rn(UTP);
        let ulg_pl = log10_rn(URHO);
        let ulg_tm = -(log10_rn(4.0 * PI * CG) + ulg_pl) / 2.0;
        let ulg_p = ulg_pl + 2.0 * (ULGR - ulg_tm);
        let ulg_v = ULGR - ulg_tm;
        let uv = pow_rn(10.0, ulg_v);
        let ulg_e = 2.0 * (ULGR - ulg_tm);
        let uepri = 4.0 * PI * pow_rn(10.0, ulg_pl + 3.0 * ULGR + ulg_e - 50.0);
        let utime = pow_rn(10.0, ulg_tm);
        let ur = pow_rn(10.0, ULGR);
        let up = pow_rn(10.0, ulg_p - ULGPU);
        let upi = 1.0 / up;
        let ue = pow_rn(10.0, ulg_e - ULGEU);
        let uei = 1.0 / ue;
        let ck1 = (8.0 / 3.0)
            * CSIGM
            * pow_rn(
                10.0,
                3.0 * ulg_tm + 4.0 * (ulg_tp - ULGR) - 2.0 * ulg_pl - ulg_cap,
            );
        let ck2 = pow_rn(10.0, ulg_eps + 3.0 * ulg_tm - 2.0 * ULGR);
        let cfr = 2.0 / (1.5 * pow_rn(10.0, ulg_pl + ULGR + ulg_cap));
        let um = 4.0 * PI * pow_rn(10.0, ulg_pl + 3.0 * ULGR) / CMS;
        let urm = ur / R_SOL;
        Self {
            ulg_tp,
            ulg_pl,
            ulg_tm,
            ulg_p,
            ulg_v,
            uv,
            ulg_e,
            uepri,
            utime,
            ur,
            up,
            upi,
            ue,
            uei,
            ck1,
            ck2,
            cfr,
            cra_old: 1.0,
            um,
            urm,
            ulg_cap,
            ulg_eps,
        }
    }
}
