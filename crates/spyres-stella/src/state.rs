// SPDX-License-Identifier: GPL-3.0-or-later
//! Safe-Rust equivalents of the STELLA EOS/opacity `COMMON` blocks shared by
//! `sahaandd.f`, `sahaz.f`, `opazr.f`, and `evesn2.f` (`#172`).

use crate::constants::{NATOM, NSTAGE, NSTAGEZ};

/// Mutable state mirroring the Fortran `COMMON` blocks accessed by `URSOS`,
/// `URSOSZ`, and `OPACIT`.
#[derive(Debug, Clone)]
pub struct EosState {
    // COMMON /RadP/
    /// Include radiation pressure and energy (`RadP`).
    pub rad_p: bool,
    // COMMON /ARG/
    /// Temperature in STELLA units (`TP = T / UTP`).
    pub tp: f64,
    /// Density in STELLA units (`PL = rho / URHO`).
    pub pl: f64,
    /// Initial/updated electron fraction guess (`CHEM`).
    pub chem: f64,
    /// Derivative flag (`LST != 0` computes partial derivatives).
    pub lst: i32,
    /// Entropy flag (`KENTR`).
    pub kentr: i32,
    /// EOS selector (`JURS`).
    pub jurs: i32,
    // COMMON /RESULT/
    /// Pressure (`P`).
    pub p: f64,
    /// Gas internal energy (`Egas`).
    pub egas: f64,
    /// Gas entropy (`Sgas`).
    pub sgas: f64,
    /// Nuclear energy term (`ENG`).
    pub eng: f64,
    /// Total opacity (`CAPPA`).
    pub cappa: f64,
    /// `dP/dTp` (`PT`).
    pub pt: f64,
    /// `dE/dTp` (`ET`).
    pub et: f64,
    /// `dS/dTp` (`ST`).
    pub st: f64,
    /// `dENG/dTp` (`ENGT`).
    pub engt: f64,
    /// `dCAPPA/dTp` (`CAPT`).
    pub capt: f64,
    /// Region code (`NZR`).
    pub nzr: i32,
    // COMMON /ABUND/
    /// Total molar abundance `sum_i Yat(i)` (`XYZA`).
    pub xyza: f64,
    /// Molar abundances `Yat(1..15)`.
    pub yat: [f64; NATOM],
    // COMMON /AZ/
    /// Mean atomic weight (`AS`).
    pub as_: f64,
    /// Mean charge (`ZS`).
    pub zs: f64,
    /// Screening factor (`SCN`).
    pub scn: f64,
    // COMMON /STR/
    /// `dP/dPl` (`PPL`).
    pub ppl: f64,
    /// `dE/dPl` (`EPL`).
    pub epl: f64,
    /// `dS/dPl` (`SPL`).
    pub spl: f64,
    /// `dENG/dPl` (`ENGPL`).
    pub engpl: f64,
    /// `dCAPPA/dPl` (`CAPPL`).
    pub cappl: f64,
    /// Heat capacity (`CP`).
    pub cp: f64,
    /// Adiabatic index (`GAM`).
    pub gam: f64,
    /// Adiabatic gradient (`DA`).
    pub da: f64,
    /// `DPE`.
    pub dpe: f64,
    /// `DSE`.
    pub dse: f64,
    /// `DSP`.
    pub dsp: f64,
    /// Gas pressure fraction (`BETgas`).
    pub bet_gas: f64,
    // COMMON /XELECT/
    /// Free electron molar fraction (`XE`).
    pub xe: f64,
    /// `dXE/dTp` (`XET`).
    pub xet: f64,
    /// `dXE/dPl` (`XEPL`).
    pub xepl: f64,
    /// Electron pressure (`PE`).
    pub pe: f64,
    /// Comptonization weight (`Ycomp`).
    pub ycomp: f64,
    // COMMON /URScap/
    /// `Tp * sqrt(Tp)` (`Tpsqrt`).
    pub tp_sqrt: f64,
    /// Degeneracy parameter (`Psicap`).
    pub psicap: f64,
    /// Scattering correction factor (`Scap`).
    pub scap: f64,
    /// `dScap/dTp` (`ScapT`).
    pub scap_t: f64,
    /// `dScap/dPl` (`ScapPl`).
    pub scap_pl: f64,
    /// Mean heavy-element charge (`ZMean`).
    pub z_mean: f64,
    /// Weighted heavy-element abundance (`YZMean`).
    pub yz_mean: f64,
    /// `dZMean/dTp` (`ZMT`).
    pub zmt: f64,
    /// `dZMean/dPl` (`ZMPl`).
    pub zmpl: f64,
    /// `dYZMean/dTp` (`YZMT`).
    pub yzmt: f64,
    /// `dYZMean/dPl` (`YZMPl`).
    pub yzmpl: f64,
    // COMMON /capab/
    /// Absorption opacity (`Capab`).
    pub capab: f64,
    // COMMON /NIT/ (URSOS layout)
    /// Low-density electron fraction (`Xelow`).
    pub xe_low: f64,
    /// Full ionization fractions `Xion(0..=28, 1..=15)` (`sahaandd.f:36`).
    pub xion: [[f64; NSTAGE + 1]; NATOM],
    /// Two-stage ionization fractions `Xion(1..=2, 1..=15)` (`sahaz.f:35`).
    pub xion_z: [[f64; NSTAGEZ]; NATOM],
    /// Newton iteration count (`Nit`).
    pub nit: i32,
    /// Low-ionization flag (`LOW`).
    pub low: bool,
    /// Full-ionization flag (`HIGH`).
    pub high: bool,
    /// `-fno-automatic` static local from `sahaz.f:71,95,97` (starts at `0.0`
    /// once at startup and persists across calls rather than resetting).
    pub sahaz_pot_zm: f64,
}

impl Default for EosState {
    fn default() -> Self {
        Self {
            rad_p: false,
            tp: 0.0,
            pl: 0.0,
            chem: 0.0,
            lst: 0,
            kentr: 0,
            jurs: 0,
            p: 0.0,
            egas: 0.0,
            sgas: 0.0,
            eng: 0.0,
            cappa: 0.0,
            pt: 0.0,
            et: 0.0,
            st: 0.0,
            engt: 0.0,
            capt: 0.0,
            nzr: 0,
            xyza: 0.0,
            yat: [0.0; NATOM],
            as_: 0.0,
            zs: 0.0,
            scn: 0.0,
            ppl: 0.0,
            epl: 0.0,
            spl: 0.0,
            engpl: 0.0,
            cappl: 0.0,
            cp: 0.0,
            gam: 0.0,
            da: 0.0,
            dpe: 0.0,
            dse: 0.0,
            dsp: 0.0,
            bet_gas: 0.0,
            xe: 0.0,
            xet: 0.0,
            xepl: 0.0,
            pe: 0.0,
            ycomp: 0.0,
            tp_sqrt: 0.0,
            psicap: 0.0,
            scap: 0.0,
            scap_t: 0.0,
            scap_pl: 0.0,
            z_mean: 0.0,
            yz_mean: 0.0,
            zmt: 0.0,
            zmpl: 0.0,
            yzmt: 0.0,
            yzmpl: 0.0,
            capab: 0.0,
            xe_low: 0.0,
            xion: [[0.0; NSTAGE + 1]; NATOM],
            xion_z: [[0.0; NSTAGEZ]; NATOM],
            nit: 0,
            low: false,
            high: false,
            sahaz_pot_zm: 0.0,
        }
    }
}
