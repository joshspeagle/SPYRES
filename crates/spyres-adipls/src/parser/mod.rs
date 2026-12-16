// SPDX-License-Identifier: GPL-3.0-or-later
//! Exact Fortran list-directed parsers for `adipls.c.pruned.in` and
//! `redistrb.c.pruned.in` (`adipls/adipack.c/adipls/adipls.c.d.f:499-1208`,
//! `adipls/adipack.c/gensr/ofiles.c.f:1-87`, and
//! `adipls/adipack.c/adiajobs/sr/srdist.c.d.f:93-348`).

mod adipls_in;
mod lexer;
mod redistrb;

pub use adipls_in::{
    parse_adipls_pruned_file, parse_adipls_pruned_in,
    parse_adipls_pruned_in_first, parse_adipls_pruned_stream,
    PrunedInputCursor,
};
pub(crate) use adipls_in::ParamRecord;
pub use lexer::prune_adipls_c_in;
pub use redistrb::{
    parse_redistrb_pruned_file, parse_redistrb_pruned_in, RedistrbInput,
};

/// Default `epsprc` precision parameter (`adipls.c.d.f:137`).
pub const ADIPLS_DEFAULT_EPSPRC: f64 = 1.0e-13_f64;

/// Default `epsufl` underflow threshold (`adipls.c.d.f:138`).
pub const ADIPLS_DEFAULT_EPSUFL: f64 = 1.0e-37_f64;

/// Single `(unit, file)` pair read by ADIPLS `ofiles` (`ofiles.c.f:61-73`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdiFileUnit {
    /// Fortran I/O unit number.
    pub unit: i32,
    /// File path (with `"0"` normalized to `"/dev/null"`, `ofiles.c.f:66-68`).
    pub path: String,
}

/// Decoded `cntrd` section flags (`adipls.c.d.f:1083-1097`).
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CntrdSections {
    /// Read output dataset unit numbers (`dsn`).
    pub dsn: bool,
    /// Read equilibrium model controls (`mod`).
    pub model: bool,
    /// Read oscillation frequency/degree scan controls (`osc`).
    pub osc: bool,
    /// Read rotational solution controls (`rot`).
    pub rot: bool,
    /// Read fundamental physical constants (`cst`).
    pub cst: bool,
    /// Read integration and boundary-condition controls (`int`).
    pub int: bool,
    /// Read output, variational frequency, and kernel controls (`out`).
    pub out: bool,
    /// Read diagnostic controls (`dgn`).
    pub dgn: bool,
}

impl Default for CntrdSections {
    fn default() -> Self {
        Self::from_cntrd("mod.osc.int.out.dgn")
    }
}

impl CntrdSections {
    /// Decode a `cntrd` control string using exact case-sensitive substring
    /// matching as in `adipls.c.d.f:1083-1090`.
    #[must_use]
    pub fn from_cntrd(cntrd: &str) -> Self {
        Self {
            dsn: cntrd.contains("dsn"),
            model: cntrd.contains("mod"),
            osc: cntrd.contains("osc"),
            rot: cntrd.contains("rot"),
            cst: cntrd.contains("cst"),
            int: cntrd.contains("int"),
            out: cntrd.contains("out"),
            dgn: cntrd.contains("dgn"),
        }
    }

    /// Return whether at least one input section beyond `dsn`/`rot` is active
    /// (`adipls.c.d.f:1094`).
    #[must_use]
    pub const fn has_executable_section(self) -> bool {
        self.model || self.osc || self.cst || self.int || self.out || self.dgn
    }
}

/// `dsn:` section unit numbers (`adipls.c.d.f:520-532, 1099-1105`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdiplsDsnControls {
    /// Grand summary output unit (`idsgsm`, default `11`).
    pub idsgsm: i32,
    /// Short summary output unit (`idsssm`, default `15`).
    pub idsssm: i32,
    /// Eigenfunction output unit (`idsefn`, default `4`).
    pub idsefn: i32,
    /// Rotational kernel output unit (`idsrkr`, default `12`).
    pub idsrkr: i32,
    /// Gamma1 kernel output unit (`idsgkr`, default `13`).
    pub idsgkr: i32,
    /// Status log output unit (`idslog`, default `20`).
    pub idslog: i32,
}

impl Default for AdiplsDsnControls {
    fn default() -> Self {
        Self {
            idsgsm: 11,
            idsssm: 15,
            idsefn: 4,
            idsrkr: 12,
            idsgkr: 13,
            idslog: 20,
        }
    }
}

/// `mod:` section equilibrium-model controls (`adipls.c.d.f:548-570, 1107-1116`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdiplsModControls {
    /// Model selection flag (`ifind`, default `-1`).
    pub ifind: i32,
    /// Model index (`xmod`, default `0.0`).
    pub xmod: f64,
    /// Model input unit (`imlds`, default `2`).
    pub imlds: i32,
    /// Subsampling stride (`in` in Fortran, default `1`).
    pub in_step: i32,
    /// Diagnostic print stride (`nprmod`, default `0`).
    pub nprmod: i32,
    /// Fractional radius truncation (`xtrnct`, default `0.0`).
    pub xtrnct: f64,
    /// Surface point truncation count (`ntrnsf`, default `0`).
    pub ntrnsf: i32,
    /// Callback flag for `modmod` (`imdmod`, default `0`).
    pub imdmod: i32,
}

impl Default for AdiplsModControls {
    fn default() -> Self {
        Self {
            ifind: -1,
            xmod: 0.0_f64,
            imlds: 2,
            in_step: 1,
            nprmod: 0,
            xtrnct: 0.0_f64,
            ntrnsf: 0,
            imdmod: 0,
        }
    }
}

/// `osc:` section mode-selection and frequency-scan controls
/// (`adipls.c.d.f:579-678, 1118-1134`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdiplsOscControls {
    /// Degree $l$ (`el`, default `1.0`).
    pub el: f64,
    /// Number of degree steps (`nsel`, default `0`).
    pub nsel: i32,
    /// Starting degree when `nsel >= 1` (`els1`, default `10.0`).
    pub els1: f64,
    /// Degree step (`dels`, default `1.0`).
    pub dels: f64,
    /// Lower scan bound increment (`dfsig1`, default `0.0`).
    pub dfsig1: f64,
    /// Upper scan bound increment (`dfsig2`, default `0.0`).
    pub dfsig2: f64,
    /// Step mode for `dfsig1` (`nsig1`, default `1`).
    pub nsig1: i32,
    /// Step mode for `dfsig2` (`nsig2`, default `1`).
    pub nsig2: i32,
    /// Trial frequency mode (`itrsig`, default `0`).
    pub itrsig: i32,
    /// Lower scan bound or trial squared frequency (`sig1`, default `10.0`).
    pub sig1: f64,
    /// Frequency limit unit/step control (`istsig`, default `1`).
    pub istsig: i32,
    /// Initial mode index / scan stop control (`inomd1`, default `1`).
    pub inomd1: i32,
    /// Trial dataset unit (`itrds`, default `10`).
    pub itrds: i32,
    /// Trial frequency step (`dfsig`, default `0.0`).
    pub dfsig: f64,
    /// Frequency spacing type (`nsig`, default `1`).
    pub nsig: i32,
    /// Number of frequency scan points (`iscan`, default `1`).
    pub iscan: i32,
    /// Upper scan bound (`sig2`, default `0.0`).
    pub sig2: f64,
    /// Lower trial degree window (`eltrw1`, default `0.0`).
    pub eltrw1: f64,
    /// Upper trial degree window (`eltrw2`, default `-1.0`).
    pub eltrw2: f64,
    /// Lower trial $\sigma^2$ window (`sgtrw1`, default `0.0`).
    pub sgtrw1: f64,
    /// Upper trial $\sigma^2$ window (`sgtrw2`, default `-1.0`).
    pub sgtrw2: f64,
}

impl Default for AdiplsOscControls {
    fn default() -> Self {
        Self {
            el: 1.0_f64,
            nsel: 0,
            els1: 10.0_f64,
            dels: 1.0_f64,
            dfsig1: 0.0_f64,
            dfsig2: 0.0_f64,
            nsig1: 1,
            nsig2: 1,
            itrsig: 0,
            sig1: 10.0_f64,
            istsig: 1,
            inomd1: 1,
            itrds: 10,
            dfsig: 0.0_f64,
            nsig: 1,
            iscan: 1,
            sig2: 0.0_f64,
            eltrw1: 0.0_f64,
            eltrw2: -1.0_f64,
            sgtrw1: 0.0_f64,
            sgtrw2: -1.0_f64,
        }
    }
}

/// `rot:` section rotational solution controls (`adipls.c.d.f:685-693, 1136-1142`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdiplsRotControls {
    /// First-order rotational flag (`irotsl`, default `0`).
    pub irotsl: i32,
    /// Azimuthal order $m$ (`em`, default `0.0`).
    pub em: f64,
    /// Azimuthal step count (`nsem`, default `0`).
    pub nsem: i32,
    /// Starting $m$ (`ems1`, default `0.0`).
    pub ems1: f64,
    /// Step in $m$ (`dems`, default `0.0`).
    pub dems: f64,
}

impl Default for AdiplsRotControls {
    fn default() -> Self {
        Self {
            irotsl: 0,
            em: 0.0_f64,
            nsem: 0,
            ems1: 0.0_f64,
            dems: 0.0_f64,
        }
    }
}

/// `cst:` section fundamental constant controls (`adipls.c.d.f:700, 1144-1149`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdiplsCstControls {
    /// Gravitational constant $G$ in CGS ($\mathrm{cm^3\,g^{-1}\,s^{-2}}$;
    /// ADIPLS internal default `6.6732e-8`, overridden to `6.67430e-8` by MESA
    /// 26.4.1 `adipls.c.pruned.in`).
    pub cgrav: f64,
}

impl Default for AdiplsCstControls {
    fn default() -> Self {
        Self {
            cgrav: 6.6732e-8_f64,
        }
    }
}

/// `int:` section equation and integration controls (`adipls.c.d.f:708-852, 1152-1171`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdiplsIntControls {
    /// Plane-parallel equations flag (`iplneq`, default `0`).
    pub iplneq: i32,
    /// Turbulent pressure treatment (`iturpr`, default `0`).
    pub iturpr: i32,
    /// Cowling approximation mode (`icow`, default `0`).
    pub icow: i32,
    /// Poisson fudge factor $\lambda$ (`alb`, default `1.0`).
    pub alb: f64,
    /// Surface mechanical boundary condition (`istsbc`, default `1`).
    pub istsbc: i32,
    /// Surface BC interpolation factor (`fctsbc`, default `0.0`).
    pub fctsbc: f64,
    /// Bottom boundary condition (`ibotbc`, default `0`).
    pub ibotbc: i32,
    /// Bottom BC interpolation factor (`fcttbc`, default `0.0`).
    pub fcttbc: f64,
    /// Integration method (`mdintg`, default `1`).
    pub mdintg: i32,
    /// Richardson extrapolation flag (`iriche`, default `0`).
    pub iriche: i32,
    /// Fractional fitting point radius (`xfit`, default `0.5`).
    pub xfit: f64,
    /// Normalization radius fraction for NRKM (`fcnorm`, default `0.5`).
    pub fcnorm: f64,
    /// Eigenfrequency convergence tolerance (`eps`, default `2.0 * 1e-13`).
    pub eps: f64,
    /// Eigenfunction matching tolerance (`epssol`, default `1e-5`).
    pub epssol: f64,
    /// Maximum frequency iterations (`itmax`, default `8`).
    pub itmax: i32,
    /// Richardson trial decrement (`dsigre`, default `0.0`).
    pub dsigre: f64,
    /// Secant relative step (`fsig`, default `0.001`).
    pub fsig: f64,
    /// Maximum relative frequency step per iteration (`dsigmx`, default `0.1`).
    pub dsigmx: f64,
    /// Evanescent transition reset mode (`irsevn`, default `2`).
    pub irsevn: i32,
    /// Inner minimum radius for evanescent transition (`xmnevn`, default `0.0`).
    pub xmnevn: f64,
    /// Fitting-point retry limit (`nftmax`, default `3`).
    pub nftmax: i32,
    /// Trial-order check flag (`itsord`, default `0`).
    pub itsord: i32,
}

impl Default for AdiplsIntControls {
    fn default() -> Self {
        Self {
            iplneq: 0,
            iturpr: 0,
            icow: 0,
            alb: 1.0_f64,
            istsbc: 1,
            fctsbc: 0.0_f64,
            ibotbc: 0,
            fcttbc: 0.0_f64,
            mdintg: 1,
            iriche: 0,
            xfit: 0.5_f64,
            fcnorm: 0.5_f64,
            eps: 2.0_f64 * ADIPLS_DEFAULT_EPSPRC,
            epssol: 1.0e-5_f64,
            itmax: 8,
            dsigre: 0.0_f64,
            fsig: 0.001_f64,
            dsigmx: 0.1_f64,
            irsevn: 2,
            xmnevn: 0.0_f64,
            nftmax: 3,
            itsord: 0,
        }
    }
}

/// `out:` section output, variational, kernel, and windowing controls
/// (`adipls.c.d.f:861-960, 1173-1192`; `blstio.f:19-20`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdiplsOutControls {
    /// Printed output unit (`istdpr`, default `6` from `blstio`).
    pub istdpr: i32,
    /// Mesh points printed (`nout`, default `50`).
    pub nout: i32,
    /// Near-center print count (`nprcen`, default `0`).
    pub nprcen: i32,
    /// Order classification scheme (`irsord`, default `0`; `20` selects Takata).
    pub irsord: i32,
    /// Kinetic energy normalization (`iekinr`, default `0`).
    pub iekinr: i32,
    /// Variational frequency flag (`iper`, default `0`).
    pub iper: i32,
    /// Variational integral formulation (`ivarf`, default `1`).
    pub ivarf: i32,
    /// Variational differentiation degree parameter (`kvarf`, default `2`).
    pub kvarf: i32,
    /// Variational integrand print count (`npvarf`, default `0`).
    pub npvarf: i32,
    /// Eigenfunction output control (`nfmode`, default `0`).
    pub nfmode: i32,
    /// Rotational kernel control (`irotkr`, default `0`).
    pub irotkr: i32,
    /// Rotational kernel print count (`nprtkr`, default `0`).
    pub nprtkr: i32,
    /// Gamma1 kernel control (`igm1kr`, default `0`).
    pub igm1kr: i32,
    /// Gamma1 kernel print count (`npgmkr`, default `50`).
    pub npgmkr: i32,
    /// Special output selector (`ispcpr`, default `0`; `6` selects `cs(21)`).
    pub ispcpr: i32,
    /// Case filter (`icaswn`, default `-1`).
    pub icaswn: i32,
    /// Lower $\sigma^2$ output window (`sigwn1`, default `0.0`).
    pub sigwn1: f64,
    /// Upper $\sigma^2$ output window (`sigwn2`, default `-1.0`).
    pub sigwn2: f64,
    /// Lower frequency output window ($\mu\mathrm{Hz}$, `frqwn1`, default `0.0`).
    pub frqwn1: f64,
    /// Upper frequency output window ($\mu\mathrm{Hz}$, `frqwn2`, default `-1.0`).
    pub frqwn2: f64,
    /// Lower radial order output window (`iorwn1`, default `0`).
    pub iorwn1: i32,
    /// Upper radial order output window (`iorwn2`, default `-1`).
    pub iorwn2: i32,
    /// Lower $\nu / (l + 1/2)$ output window (`frlwn1`, default `0.0`).
    pub frlwn1: f64,
    /// Upper $\nu / (l + 1/2)$ output window (`frlwn2`, default `-1.0`).
    pub frlwn2: f64,
}

impl Default for AdiplsOutControls {
    fn default() -> Self {
        Self {
            istdpr: 6,
            nout: 50,
            nprcen: 0,
            irsord: 0,
            iekinr: 0,
            iper: 0,
            ivarf: 1,
            kvarf: 2,
            npvarf: 0,
            nfmode: 0,
            irotkr: 0,
            nprtkr: 0,
            igm1kr: 0,
            npgmkr: 50,
            ispcpr: 0,
            icaswn: -1,
            sigwn1: 0.0_f64,
            sigwn2: -1.0_f64,
            frqwn1: 0.0_f64,
            frqwn2: -1.0_f64,
            iorwn1: 0,
            iorwn2: -1,
            frlwn1: 0.0_f64,
            frlwn2: -1.0_f64,
        }
    }
}

/// `dgn:` section diagnostic controls (`adipls.c.d.f:968-990, 1194-1204`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdiplsDgnControls {
    /// NRKM test flag (`itssol`, default `0`).
    pub itssol: i32,
    /// NRKM test detail flag (`idgtss`, default `0`).
    pub idgtss: i32,
    /// Determinant modification flag (`moddet`, default `0`).
    pub moddet: i32,
    /// Determinant print flag (`iprdet`, default `0`).
    pub iprdet: i32,
    /// Separate solution print count (`npout`, default `0`).
    pub npout: i32,
    /// Matching coefficient selection mode (`imstsl`, default `1`).
    pub imstsl: i32,
    /// Ignored matching equation (`imissl`, default `2`).
    pub imissl: i32,
    /// Fixed matching coefficient (`imjssl`, default `2`).
    pub imjssl: i32,
    /// NRKM integration diagnostic level (`idgnrk`, default `0`).
    pub idgnrk: i32,
}

impl Default for AdiplsDgnControls {
    fn default() -> Self {
        Self {
            itssol: 0,
            idgtss: 0,
            moddet: 0,
            iprdet: 0,
            npout: 0,
            imstsl: 1,
            imissl: 2,
            imjssl: 2,
            idgnrk: 0,
        }
    }
}

/// Complete parsed configuration from `adipls.c.pruned.in`.
#[derive(Debug, Clone, PartialEq)]
pub struct AdiplsInput {
    /// Unit-to-path mappings parsed before `-1 ''`.
    pub files: Vec<AdiFileUnit>,
    /// Raw trimmed `cntrd` control string.
    pub cntrd_raw: String,
    /// Decoded section selection flags.
    pub cntrd: CntrdSections,
    /// `dsn:` controls.
    pub dsn: AdiplsDsnControls,
    /// `mod:` controls.
    pub mod_ctrl: AdiplsModControls,
    /// `osc:` controls.
    pub osc: AdiplsOscControls,
    /// `rot:` controls.
    pub rot: AdiplsRotControls,
    /// `cst:` controls.
    pub cst: AdiplsCstControls,
    /// `int:` controls (`int` section).
    pub int_ctrl: AdiplsIntControls,
    /// `out:` controls.
    pub out: AdiplsOutControls,
    /// `dgn:` controls.
    pub dgn: AdiplsDgnControls,
}
