// SPDX-License-Identifier: GPL-3.0-or-later
//! Safe Rust ports of MESA 26.4.1 ADIPLS model setup, boundary conditions,
//! ODE right-hand sides, and eigenfunction scaling (`#171`, Package A2a):
//!
//! - [`setups_adi`] (`adipls/adipack.c/adipls/setups_adi.c.d.f`)
//! - [`res_adimod`] (`adipls/adipack.c/adipls/res_adimod.c.d.f`, honoring `#479`)
//! - [`setbcs`] (`adipls/adipack.c/adipls/setbcs.n.d.f`)
//! - [`adirhs`] (`adipls/adipack.c/adipls/adirhs.c.d.f`, honoring `#479`)
//! - [`geninh`] (`adipls/adipack.c/adipls/geninh.d.f`)
//! - [`danorm`] (`adipls/adipack.c/adipls/danorm.d.f`)
//! - [`xlmult`] (`adipls/adipack.c/adipls/xlmult.d.f`) and [`sclasl`]
//!   (`adipls/adipack.c/adipls/sclasl.c.d.f`)

mod adirhs;
mod res_adimod;
mod setbcs;

pub use adirhs::{adirhs, danorm, geninh, sclasl, xlmult};
pub use res_adimod::{res_adimod, ResAdimodOutput};
pub use setbcs::setbcs;

use spyres_math::f_sqrt_mesa;

use crate::parser::{
    AdiplsInput, ADIPLS_DEFAULT_EPSPRC, ADIPLS_DEFAULT_EPSUFL,
};

/// Maximum number of mesh points configured by [`setups_adi`] (`nnmax` in
/// `adipls.c.d.incl:4`).
pub const ADIPLS_NNMAX: usize = 20_000;

/// Maximum number of internally stored modes configured by [`setups_adi`]
/// (`nobs_stmax` in `setups_adi.c.d.f:25`).
pub const ADIPLS_NOBS_STMAX: usize = 20_000;

/// Solar mass constant hardcoded in `res_adimod.c.d.f:25` ($\mathrm{g}$).
pub const ADIPLS_AMSUN: f64 = 1.989e33_f64;

/// Default single-precision threshold used for radial degree checks (`el <= 1.e-6`).
#[inline]
#[must_use]
pub const fn sp_radial_eps() -> f64 {
    1.0e-6_f32 as f64
}

/// Workspace configuration initialized by [`setups_adi`]
/// (`adipls/adipack.c/adipls/setups_adi.c.d.f:1-77`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdiplsSetupState {
    /// Maximum mesh point capacity (`nnmax = 20000`).
    pub nnmax: usize,
    /// Maximum internal `obs_st` mode count (`nobs_stmx = 20000`).
    pub nobs_stmx: usize,
    /// NRKM workspace flag (`nnww = 0`).
    pub nnww: usize,
    /// Legacy standard print unit override (`istdpr_in = 6`).
    pub istdpr_in: i32,
}

/// Initialize ADIPLS workspace dimensions matching `setups_adi`
/// (`adipls/adipack.c/adipls/setups_adi.c.d.f:1-77`).
#[must_use]
pub const fn setups_adi() -> AdiplsSetupState {
    AdiplsSetupState {
        nnmax: ADIPLS_NNMAX,
        nobs_stmx: ADIPLS_NOBS_STMAX,
        nnww: 0,
        istdpr_in: 6,
    }
}

/// Numerical precision thresholds matching `common/cprcns/`
/// (`adipls/adipack.c/adipls/adipls.c.d.f:66, 137-140`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Cprcns {
    /// Machine accuracy threshold (`epsprc = 1e-13`).
    pub epsprc: f64,
    /// Smallest positive scale (`epsufl = 1e-37`).
    pub epsufl: f64,
    /// Largest representable scale (`epsofl = 1 / epsufl`).
    pub epsofl: f64,
    /// Square root of `epsufl` (`eprufl = sqrt(epsufl)`).
    pub eprufl: f64,
}

impl Default for Cprcns {
    fn default() -> Self {
        let epsprc = ADIPLS_DEFAULT_EPSPRC;
        let epsufl = ADIPLS_DEFAULT_EPSUFL;
        Self {
            epsprc,
            epsufl,
            epsofl: 1.0_f64 / epsufl,
            eprufl: f_sqrt_mesa(epsufl),
        }
    }
}

/// Equation parameters matching `common/rhsdat/` (`adipls/adipack.c/adipls/adipls.c.d.f:45-46`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RhsDat {
    /// Spherical harmonic degree $l$ (`el`).
    pub el: f64,
    /// $l(l + 1)$ in spherical geometry or $l^2$ in plane-parallel (`ell`).
    pub ell: f64,
    /// Poisson fudge factor $\lambda$ (`alb`).
    pub alb: f64,
    /// $l(l + 1) / \sigma^2$ (`els`).
    pub els: f64,
    /// Exponent shift near the center (`el1 = el - 1` inside `nev1`, else `0`).
    pub el1: f64,
    /// Current dimensionless squared frequency $\sigma^2$ (`sig`).
    pub sig: f64,
    /// Residual exponent `anres` near a polytropic surface ($0 < n < 1$).
    pub anres: f64,
    /// Period conversion factor in minutes (`perfac`).
    pub perfac: f64,
    /// AMDL header array `data(1:8)`.
    pub data: [f64; 8],
}

impl Default for RhsDat {
    fn default() -> Self {
        Self {
            el: 1.0_f64,
            ell: 2.0_f64,
            alb: 1.0_f64,
            els: 0.0_f64,
            el1: 0.0_f64,
            sig: 0.0_f64,
            anres: 0.0_f64,
            perfac: 0.0_f64,
            data: [0.0_f64; 8],
        }
    }
}

/// Rotational parameters matching `common/rotdat/` and `common/comgrp/`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct RotDat {
    /// Azimuthal order $m$ (`em`).
    pub em: f64,
    /// First-order rotational flag (`irotsl`).
    pub irotsl: i32,
    /// Profile rotation flag (`isprtp`).
    pub isprtp: i32,
    /// Rotation frequency profile `omgrtp`.
    pub omgrtp: Vec<f64>,
}

/// Boundary-condition controls matching `common/bcsdat/`
/// (`adipls/adipack.c/adipls/adipls.c.d.f:48`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BcsDat {
    /// Surface boundary interpolation factor (`fctsbc`).
    pub fctsbc: f64,
    /// Bottom boundary interpolation factor (`fcttbc`).
    pub fcttbc: f64,
    /// Surface mechanical boundary condition (`istsbc`).
    pub istsbc: i32,
    /// Bottom boundary condition for truncated models (`ibotbc`).
    pub ibotbc: i32,
}

impl Default for BcsDat {
    fn default() -> Self {
        Self {
            fctsbc: 0.0_f64,
            fcttbc: 0.0_f64,
            istsbc: 1,
            ibotbc: 0,
        }
    }
}

/// Integration controls matching `common/cincnt/` and `common/cincnt_new/`
/// (`adipls/adipack.c/adipls/adipls.c.d.f:50-53`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Cincnt {
    /// Inner minimum radius for evanescent transition (`xmnevn`).
    pub xmnevn: f64,
    /// Fitting point radius (`xfit`).
    pub xfit: f64,
    /// NRKM normalization radius (`fcnorm`).
    pub fcnorm: f64,
    /// Eigenfrequency convergence tolerance (`eps`).
    pub eps: f64,
    /// Eigenfunction matching tolerance (`epssol`).
    pub epssol: f64,
    /// Maximum relative frequency step per iteration (`dsigmx`).
    pub dsigmx: f64,
    /// Secant initial relative step (`fsig`).
    pub fsig: f64,
    /// Original `fsig` before scan/Richardson adjustments (`fsig0`).
    pub fsig0: f64,
    /// Richardson extrapolation frequency offset (`dsigre`).
    pub dsigre: f64,
    /// Cowling approximation flag (`icow`).
    pub icow: i32,
    /// Turbulent pressure flag (`iturpr`).
    pub iturpr: i32,
    /// Plane-parallel geometry flag (`iplneq`).
    pub iplneq: i32,
    /// Richardson extrapolation flag (`iriche`).
    pub iriche: i32,
    /// NRKM input workspace size (`nnwwin`).
    pub nnwwin: i32,
    /// Determinant modification flag (`moddet`).
    pub moddet: i32,
    /// Maximum secant iterations (`itmax`).
    pub itmax: i32,
    /// Evanescent transition reset mode (`irsevn`).
    pub irsevn: i32,
    /// Fitting-point retry control (`nftmax`).
    pub nftmax: i32,
    /// Mode order classification scheme (`irsord`).
    pub irsord: i32,
    /// Kinetic energy normalization flag (`iekinr`).
    pub iekinr: i32,
    /// Trial-order check flag (`itsord`).
    pub itsord: i32,
    /// Ignored matching equation (`imissl`).
    pub imissl: i32,
    /// Fixed matching coefficient (`imjssl`).
    pub imjssl: i32,
    /// Matching coefficient selection mode (`imstsl`).
    pub imstsl: i32,
    /// Initial mode / acoustic cutoff stop control (`inomd1`).
    pub inomd1: i32,
}

impl Cincnt {
    /// Build from parsed `adipls.c.pruned.in` settings.
    #[must_use]
    pub const fn from_input(input: &AdiplsInput) -> Self {
        let ic = input.int_ctrl;
        let out = input.out;
        let dgn = input.dgn;
        Self {
            xmnevn: ic.xmnevn,
            xfit: ic.xfit,
            fcnorm: ic.fcnorm,
            eps: ic.eps,
            epssol: ic.epssol,
            dsigmx: ic.dsigmx,
            fsig: ic.fsig,
            fsig0: ic.fsig,
            dsigre: ic.dsigre,
            icow: ic.icow,
            iturpr: ic.iturpr,
            iplneq: ic.iplneq,
            iriche: ic.iriche,
            nnwwin: 0,
            moddet: dgn.moddet,
            itmax: ic.itmax,
            irsevn: ic.irsevn,
            nftmax: ic.nftmax,
            irsord: out.irsord,
            iekinr: out.iekinr,
            itsord: ic.itsord,
            imissl: dgn.imissl,
            imjssl: dgn.imjssl,
            imstsl: dgn.imstsl,
            inomd1: input.osc.inomd1,
        }
    }
}

/// Singular-surface expansion coefficients matching `common/csexpc/`
/// (`adipls/adipack.c/adipls/setbcs.n.d.f:82-84`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Csexpc {
    /// Linear term `y11`.
    pub y11: f64,
    /// Linear term `y13`.
    pub y13: f64,
    /// Linear term `y21`.
    pub y21: f64,
    /// Linear term `y23`.
    pub y23: f64,
    /// Linear term `y31`.
    pub y31: f64,
    /// Linear term `y33`.
    pub y33: f64,
    /// Linear term `y41`.
    pub y41: f64,
    /// Linear term `y43`.
    pub y43: f64,
    /// Fractional power term `yt11`.
    pub yt11: f64,
    /// Fractional power term `yt13`.
    pub yt13: f64,
    /// Fractional power term `yt21`.
    pub yt21: f64,
    /// Fractional power term `yt23`.
    pub yt23: f64,
    /// Fractional power term `yt31`.
    pub yt31: f64,
    /// Fractional power term `yt33`.
    pub yt33: f64,
    /// Fractional power term `yt41`.
    pub yt41: f64,
    /// Fractional power term `yt43`.
    pub yt43: f64,
    /// Second-order surface coefficient `yt241`.
    pub yt241: f64,
    /// Second-order surface coefficient `yt243`.
    pub yt243: f64,
    /// Nonlinear surface coefficient `ytt41`.
    pub ytt41: f64,
    /// Nonlinear surface coefficient `ytt43`.
    pub ytt43: f64,
}

/// Locals of `setbcs` that upstream keeps between calls (`save`,
/// `setbcs.n.d.f:95`; `.bss`, so zero before the first call). The surface and
/// centre branches leave some of them unset, so a call reads what an earlier
/// call wrote (`setbcs.n.d.f:163-220`, `:456-502`, `:631-657`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SetbcsSaved {
    /// Boundary coefficients `c11`, `c13`, `c21`, `c23`, `c31`, `c33`,
    /// `c41`, `c43`.
    pub c11: f64,
    /// See `c11`.
    pub c13: f64,
    /// See `c11`.
    pub c21: f64,
    /// See `c11`.
    pub c23: f64,
    /// See `c11`.
    pub c31: f64,
    /// See `c11`.
    pub c33: f64,
    /// See `c11`.
    pub c41: f64,
    /// See `c11`.
    pub c43: f64,
    /// Surface velocity exponent `us`.
    pub us: f64,
}

/// NRKM boundary coefficients matching `common/cnrkbc/`
/// (`adipls/adipack.c/adipls/setbcs.n.d.f:80-81`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Cnrkbc {
    /// Boundary condition matrix `cbc(4, 4)`.
    pub cbc: [[f64; 4]; 4],
    /// Central expansion recovery matrix `cavc(4, 4)`.
    pub cavc: [[f64; 4]; 4],
    /// Surface expansion recovery matrix `cavs(4, 4)`.
    pub cavs: [[f64; 4]; 4],
    /// Singular center flag (`isngbt`).
    pub isngbt: i32,
    /// Singular surface flag (`isngsf`).
    pub isngsf: i32,
    /// Bottom boundary flag (`ibotb1`).
    pub ibotb1: i32,
}

/// Cached exponentiation state for [`xlmult`] (`adipls/adipack.c/adipls/xlmult.d.f:29`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct XlmultCache {
    xp: f64,
    elp: f64,
    axl: f64,
    icxp: i32,
}

impl Default for XlmultCache {
    fn default() -> Self {
        Self {
            xp: 0.0_f64,
            elp: 0.0_f64,
            axl: 0.0_f64,
            icxp: -1,
        }
    }
}
