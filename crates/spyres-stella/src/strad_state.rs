#![allow(clippy::struct_excessive_bools)]
// SPDX-License-Identifier: GPL-3.0-or-later
//! Consolidated safe-Rust state mirroring the STELLA `strad`/`src` `COMMON`
//! blocks and `-fno-automatic` persistent locals for S1c-2 and S1c-3 (`#172`).
//!
//! Large arrays and Fortran `EQUIVALENCE`d `REAL*4` opacity buffers live on the
//! heap (`Vec`), with checked column-major index helpers replacing `EQUIVALENCE`
//! without `unsafe`. Sparse Jacobian buffers (`ajac`, `irn`, `icn`, `asave`,
//! `irs`, `ics`) default to empty `Vec`s and grow on demand via
//! [`StradState::set_jac_entry`] (or preallocate to full `NZ`/`LICN`/`LIRN`
//! via [`StradState::alloc_sparse_buffers`]) so unit tests stay fast and
//! stack-safe.

use crate::azdat::AzdatCommon;
use crate::constants::{
    KOMAX, MAXDER, MFREQ, MZON, NATOM, NFREQ, NVARS, NYDIM, RADC,
};
use crate::state::EosState;

/// Number of impact-parameter ray divisions (`NP = 15 + 15 - 1`).
pub const NP: usize = 29;
/// Spatial table dimension `Mzon / (Mzon / 50) + 1` in `/OpBand/` and `/Opsave/`.
pub const MSTA_DIM: usize = MZON / (MZON / 50) + 1;
/// Maximum Jacobian non-zeros (`NZ = 3_000_000`).
pub const NZ: usize = 3_000_000;
/// `LICN = 4 * NZ` (`COMMON /STJAC/`).
pub const LICN: usize = 4 * NZ;
/// `LIRN = 2 * NZ` (`COMMON /STJAC/`).
pub const LIRN: usize = 2 * NZ;
/// Light-curve buffer capacity (`Lcurdm = 1000`).
pub const LCURDM: usize = 1000;
/// Workspace function count (`NFUNC = 6`).
pub const NFUNC: usize = 6;
/// Gamma frequency groups (`Nfrgam = 1`).
pub const NFRGAM: usize = 1;
/// `U` filter table length (`obsubvri.f:119`).
pub const NPTSU: usize = 25;
/// `B` filter table length (`obsubvri.f:120`).
pub const NPTSB: usize = 21;
/// `V` filter table length (`obsubvri.f:121`).
pub const NPTSV: usize = 24;
/// `R` filter table length (`obsubvri.f:122`).
pub const NPTSR: usize = 24;
/// `I` filter table length (`obsubvri.f:123`).
pub const NPTSI: usize = 23;
/// Maximum filter table length (`obsubvri.f:124`).
pub const NPTSMAX: usize = 25;
/// Finite-difference step (`DELTA = 1.d-05`).
pub const DELTA: f64 = 1.0e-05;
/// Sentinel used in `hcdfjrad.f:102` for omitted Jacobian entries.
pub const ZERJ: f64 = 3.141_592_653_58e-75;
/// Mixing-length constant (`ALFCON = 1.D0`).
pub const ALFCON: f64 = 1.0;
/// Half frequency count (`NFRMIN = NFREQ / 2`).
pub const NFRMIN: usize = NFREQ / 2;
/// `RADC / 3.D0` (`hcdfnrad.f:102`).
pub const RADC3: f64 = RADC / 3.0;
/// Number of `REAL*4` entries per frequency-temperature-density-zone slice.
pub const OP_SLICE_LEN: usize = NFREQ * 14 * 14 * MSTA_DIM;

/// Persistent `-fno-automatic` local state for `stella/src/volenpumnoint.f:92-102`.
#[derive(Debug, Clone, Default)]
pub struct VolenState {
    /// First-call flag (`Data Ivol/0/`).
    pub ivol: i32,
    /// Cached `XNianm` value computed on first call (`volenpumnoint.f:100`).
    pub xnianm: f64,
}

/// Persistent `-fno-automatic` local state for `stella/strad/gdepos6.f:145`.
#[derive(Debug, Clone, Default)]
pub struct GdeposState {
    /// Scattering flag (`Data ScatG/.False./`).
    pub scat_g: bool,
}

/// Persistent `-fno-automatic` local state for `stella/strad/hcdfjrad.f:366,369,416,556,567`.
#[derive(Debug, Clone, Default)]
pub struct DifjacState {
    /// `DFLDTP` written when `Km == Ncnd` (`:416`) and read when
    /// `Km == Ncnd + 1` (`:556`).
    pub dfldtp: f64,
    /// `DFLDRR` written when `Km == Ncnd` (`:366,369`) and read when
    /// `Km == Ncnd + 1` (`:567`).
    pub dfldrr: f64,
}

/// Persistent `-fno-automatic` local state for `stella/strad/hcdfnrad.f:599,637-638`.
#[derive(Debug, Clone, Default)]
pub struct HcdfnradState {
    /// `FLX` carried across consecutive `Km` loop iterations (`:599,637-638`).
    pub flx: f64,
    /// `FLX0` local written alongside `FLX` (`:598,637`).
    pub flx0: f64,
}

/// Consolidated state covering all S1c-2 and S1c-3 `COMMON` blocks plus
/// explicit `-fno-automatic` locals.
///
/// Embedded [`EosState`] covers `/RadP/`, `/ARG/`, `/RESULT/`, `/ABUND/`,
/// `/AZ/`, `/STR/`, `/XELECT/`, `/URScap/`, `/capab/`, and `/NIT/`.
/// Embedded [`AzdatCommon`] covers `/AZZn/` and `/SAMPLE/`.
#[derive(Debug, Clone)]
pub struct StradState {
    // Embedded S1a/S1b state
    /// EOS and ionization `COMMON` blocks (`/RadP/`, `/ARG/`, `/RESULT/`,
    /// `/ABUND/`, `/AZ/`, `/STR/`, `/XELECT/`, `/URScap/`, `/capab/`, `/NIT/`).
    pub eos: EosState,
    /// Atomic weight, charge, and sample abundance blocks (`/AZZn/`, `/SAMPLE/`).
    pub azdat: AzdatCommon,

    // Per-module `-fno-automatic` state structs
    /// Static locals for `volenpumnoint.f`.
    pub volen_state: VolenState,
    /// Static locals for `gdepos6.f`.
    pub gdepos_state: GdeposState,
    /// Static locals for `hcdfjrad.f`.
    pub difjac_state: DifjacState,
    /// Static locals for `hcdfnrad.f`.
    pub hcdfnrad_state: HcdfnradState,
    /// Persisted `-fno-automatic` `XPH` from `PRIBAL` (`lbalsw.f:603,608-621`; `#2183`, `#1759`).
    pub pribal_xph: f64,

    // Optional diagnostic capture (unit 4 and unit 40 writes; no disk I/O)
    /// When `true`, formatted diagnostic messages are pushed to `diag_unit4`
    /// and `diag_unit40`.
    pub capture_diag: bool,
    /// Captured unit `4` diagnostic lines.
    pub diag_unit4: Vec<String>,
    /// Captured unit `40` diagnostic lines.
    pub diag_unit40: Vec<String>,

    // COMMON /NiAdap/
    /// Time in days (`tday`).
    pub tday: f64,
    /// `eve2` epoch (`t_eve`).
    pub t_eve: f64,
    /// Per-zone Ni mass fraction profile `XNifor(1..Mzon)`.
    pub xnifor: Vec<f64>,
    /// `AMeveNi`.
    pub am_eve_ni: f64,
    /// Adaptation/table mode (`KNadap`).
    pub knadap: i32,

    // COMMON /Kmzon/
    /// Current zone index (`km`, 1-based).
    pub km: i32,
    /// Opacity zone index (`kmhap`, 1-based).
    pub kmhap: i32,
    /// Active Jacobian entry count (`Jac`).
    pub jac: i32,
    /// First-call flag in `TranEq` (`FRST`).
    pub frst: bool,

    // COMMON /STCOM1/
    /// Current dimensionless time (`t`).
    pub t: f64,
    /// Current step size (`H`).
    pub h: f64,
    /// Minimum step size (`HMIN`).
    pub hmin: f64,
    /// Maximum step size (`HMAX`).
    pub hmax: f64,
    /// Error tolerance (`EPS`).
    pub eps: f64,
    /// System dimension (`N`).
    pub n_eq: i32,
    /// Integrator method (`METH`).
    pub meth: i32,
    /// Integrator status (`KFLAG`).
    pub kflag: i32,
    /// Order/start flag (`JSTART`).
    pub jstart: i32,

    // COMMON /YMAX/ and /YSTIF/
    /// `YMAX(1..NYDIM)`.
    pub ymax: Vec<f64>,
    /// `Y(1..NYDIM, 1..MAXDER+1)` stored flat in column-major order.
    pub y: Vec<f64>,

    // COMMON /HNUSED/ and /HNT/
    /// `HUSED`.
    pub hused: f64,
    /// `NQUSED`.
    pub nqused: i32,
    /// `NFUN`.
    pub nfun: i32,
    /// `NJAC`.
    pub njac: i32,
    /// `NITER`.
    pub niter: i32,
    /// `NFAIL`.
    pub nfail: i32,
    /// `HNT(1..7)`.
    pub hnt: [f64; 7],

    // COMMON /STJAC/
    /// `THRMAT`.
    pub thrmat: f64,
    /// `HL`.
    pub hl: f64,
    /// Sparse Jacobian values `AJAC(1..LICN)` (grown on demand).
    pub ajac: Vec<f64>,
    /// `IRN(1..LIRN)` (allocated by `alloc_sparse_buffers` or on demand).
    pub irn: Vec<i32>,
    /// `ICN(1..LICN)` (allocated by `alloc_sparse_buffers` or on demand).
    pub icn: Vec<i32>,
    /// `WJAC(1..NYDIM)`.
    pub wjac: Vec<f64>,
    /// `FSAVE(1..2*NYDIM)`.
    pub fsave: Vec<f64>,
    /// `IKEEP(1..5*NYDIM)`.
    pub ikeep: Vec<i32>,
    /// `IW(1..8*NYDIM)`.
    pub iw: Vec<i32>,
    /// `IDISP(1..11)`.
    pub idisp: [i32; 11],
    /// `NZMOD`.
    pub nzmod: i32,
    /// `NEEDBR`.
    pub needbr: bool,

    // COMMON /JSAVE/
    /// `ASAVE(1..NZ)` (grown on demand).
    pub asave: Vec<f64>,
    /// `IRS(1..NZ)` (grown on demand).
    pub irs: Vec<i32>,
    /// `ICS(1..NZ)` (grown on demand).
    pub ics: Vec<i32>,

    // COMMON /CUTOFF/
    /// `FLOOR(1..NVARS+1)`.
    pub floor: [f64; NVARS + 1],
    /// `Wacc(1..NVARS+1)`.
    pub wacc: [f64; NVARS + 1],
    /// `FitTau`.
    pub fit_tau: f64,
    /// `TauTol`.
    pub tau_tol: f64,
    /// `Rvis`.
    pub rvis: f64,
    /// `CONV`.
    pub conv: bool,
    /// `CHNCND`.
    pub chncnd: bool,
    /// `SCAT`.
    pub scat: bool,
    /// `SEP`.
    pub sep: bool,

    // COMMON /THICK/
    /// `LTHICK(1..Nfreq, 1..Mzon)` flat column-major.
    pub lthick: Vec<bool>,

    // COMMON /CONVEC/
    /// `UC(1..Mzon)`.
    pub uc: Vec<f64>,
    /// `YAINV(1..Mzon)`.
    pub yainv: Vec<f64>,

    // COMMON /RAD/
    /// `EDDJ(1..Mzon, 1..Nfreq)` flat column-major.
    pub eddj: Vec<f64>,
    /// `EDDH(1..Mzon)`.
    pub eddh: Vec<f64>,
    /// `HEDD(1..Nfreq)`.
    pub hedd: [f64; NFREQ],
    /// `HEDRAD`.
    pub hedrad: f64,
    /// `CLIGHT`.
    pub clight: f64,
    /// `CKRAD`.
    pub ckrad: f64,
    /// `UFREQ`.
    pub ufreq: f64,
    /// `CFLUX`.
    pub cflux: f64,
    /// `CCL`.
    pub ccl: f64,
    /// `CLUM`.
    pub clum: f64,
    /// `CLUMF`.
    pub clumf: f64,
    /// `CIMP`.
    pub cimp: f64,
    /// `NTHICK(1..NFREQ)`.
    pub nthick: [i32; NFREQ],
    /// `NTHNEW(1..NFREQ)`.
    pub nthnew: [i32; NFREQ],
    /// `bolM` (present in `nthnew.f`, `obsubvri.f`, `traneq.f`, `gdepos6.f`, `eddi.f`).
    pub bol_m: f64,
    /// `NCND`.
    pub ncnd: i32,
    /// `KRAD`.
    pub krad: i32,
    /// `NFRUS`.
    pub nfrus: i32,

    // COMMON /RADOLD/, /newedd/, /oldedd/, /cnlast/, /Dhap/
    /// `HEDOLD`.
    pub hedold: f64,
    /// `HINEDD`.
    pub hinedd: f64,
    /// `EDTM`.
    pub edtm: bool,
    /// `EddN(1..Mzon, 1..Nfreq)` flat column-major.
    pub eddn: Vec<f64>,
    /// `HEdN(1..Nfreq)`.
    pub hedn: [f64; NFREQ],
    /// `tfeau`.
    pub tfeau: f64,
    /// `EddO(1..Mzon, 1..Nfreq)` flat column-major.
    pub eddo: Vec<f64>,
    /// `HEdo(1..Nfreq)`.
    pub hedo: [f64; NFREQ],
    /// `trlx`.
    pub trlx: f64,
    /// `Cnlast`.
    pub cnlast: f64,
    /// `DHaphR(1..Mzon, 1..Nfreq)` flat column-major.
    pub dhaphr: Vec<f64>,

    // COMMON /FRAD/ and /FSFD/ (eddi.f)
    /// `FRADJ(1..Mzon, 1..Nfreq)` flat column-major.
    pub fradj: Vec<f64>,
    /// `FRADH(1..Mzon, 1..Nfreq)` flat column-major.
    pub fradh: Vec<f64>,
    /// `FS(0..NP+1, 1..Mzon)` flat column-major.
    pub fs: Vec<f64>,
    /// `FD(0..NP, 1..Mzon)` flat column-major.
    pub fd: Vec<f64>,

    // COMMON /BAND/
    /// `FREQ(1..NFREQ+1)`.
    pub freq: [f64; NFREQ + 1],
    /// `FREQMN(1..NFREQ)`.
    pub freqmn: [f64; NFREQ],
    /// `WEIGHT(1..130)`.
    pub weight: [f64; MFREQ],
    /// `HAPPAL(1..NFREQ)`.
    pub happal: [f64; NFREQ],
    /// `HAPABSRON(1..NFREQ)`.
    pub hapabsron: [f64; NFREQ],
    /// `HAPABS(1..NFREQ)`.
    pub hapabs: [f64; NFREQ],
    /// `DLOGNU(1..NFREQ)`.
    pub dlognu: [f64; NFREQ],

    // COMMON /observer/, /famu/, /rays/
    /// `wH(1..Mfreq)`.
    pub wh: [f64; MFREQ],
    /// `cH(1..Mfreq)`.
    pub ch: [f64; MFREQ],
    /// `zerfr`.
    pub zerfr: f64,
    /// `Hcom(1..Mfreq)`.
    pub hcom: [f64; MFREQ],
    /// `Hobs(1..Mfreq)`.
    pub hobs: [f64; MFREQ],
    /// `freqob(1..Mfreq)`.
    pub freqob: [f64; MFREQ],
    /// `dLfrMax`.
    pub dlfr_max: i32,
    /// `fstatic(0..NP+1, 1..Nfreq)` flat column-major.
    pub fstatic: Vec<f64>,
    /// `fobs_corr(0..NP+1, 1..Mfreq)` flat column-major.
    pub fobs_corr: Vec<f64>,
    /// `fcom(0..NP+1, 1..Mfreq)` flat column-major.
    pub fcom: Vec<f64>,
    /// `amustatic(0..NP+1)`.
    pub amustatic: [f64; NP + 2],
    /// `Pray(0..NP+1)`.
    pub pray: [f64; NP + 2],
    /// `fout(0..NP+1, 1..Mfreq)` flat column-major.
    pub fout: Vec<f64>,
    /// `abermu(0..NP+1)`.
    pub abermu: [f64; NP + 2],
    /// `NmuNzon`.
    pub nmu_nzon: i32,

    // COMMON /LIM/, /AMM/, /Centr/, /InEn/, /RADPUM/, /RADGAM/, /RADGlg/
    /// `Uplim`.
    pub uplim: f64,
    /// `Haplim`.
    pub haplim: f64,
    /// `DMIN`.
    pub dmin: f64,
    /// `DM(1..Mzon)`.
    pub dm: Vec<f64>,
    /// `DMOUT`.
    pub dmout: f64,
    /// `AMINI`.
    pub amini: f64,
    /// `AM(1..Mzon)`.
    pub am: Vec<f64>,
    /// `AMOUT`.
    pub amout: f64,
    /// `RCE`.
    pub rce: f64,
    /// `Nzon`.
    pub nzon: i32,
    /// `AMHT`.
    pub amht: f64,
    /// `EBurst`.
    pub eburst: f64,
    /// `tBurst`.
    pub tburst: f64,
    /// `tbeght`.
    pub tbeght: f64,
    /// `AMNI`.
    pub amni: f64,
    /// `XMNi`.
    pub xmni: f64,
    /// `XNi`.
    pub xni: f64,
    /// `KmNick`.
    pub kmnick: i32,
    /// `FJgam(1..Mzon, 1..2)` flat column-major.
    pub fjgam: Vec<f64>,
    /// `toldg`.
    pub toldg: f64,
    /// `tnewg`.
    pub tnewg: f64,
    /// `FJglog(1..Mzon, 1..2)` flat column-major.
    pub fjglog: Vec<f64>,

    // COMMON /CHEM/, /REGIME/, /AQ/, /AZNUC/, /QNRGYE/, /CKN1/, /EVAL/
    /// `CHEM0(1..Mzon)`.
    pub chem0: Vec<f64>,
    /// `RTphi(0..Mzon+1)`.
    pub rtphi: Vec<f64>,
    /// `EpsUq`.
    pub eps_uq: f64,
    /// `NREG(1..Mzon)`.
    pub nreg: Vec<i32>,
    /// `AQ`.
    pub aq: f64,
    /// `BQ`.
    pub bq: f64,
    /// `DRT`.
    pub drt: f64,
    /// `NRT`.
    pub nrt: f64,
    /// `ACARB`.
    pub acarb: f64,
    /// `ZCARB`.
    pub zcarb: f64,
    /// `ASI`.
    pub asi: f64,
    /// `ZSI`.
    pub zsi: f64,
    /// `ANI`.
    pub ani: f64,
    /// `ZNI`.
    pub zni: f64,
    /// `QCSI`.
    pub qcsi: f64,
    /// `QSINI`.
    pub qsini: f64,
    /// `QNUC`.
    pub qnuc: f64,
    /// `RGASA`.
    pub rgasa: f64,
    /// `YELECT`.
    pub yelect: f64,
    /// `CK1`.
    pub ck1: f64,
    /// `CK2`.
    pub ck2: f64,
    /// `CFR`.
    pub cfr: f64,
    /// `CRAP`.
    pub crap: f64,
    /// `CRAOLD`.
    pub craold: f64,
    /// `EVALJA`.
    pub evalja: bool,
    /// `BADSTE`.
    pub badste: bool,
    /// `OLDJAC`.
    pub oldjac: bool,

    // COMMON /BURNCC/, /ABarr/, /UNSTL/, /TAIL/, /UNINV/, /UNBSTL/
    /// `CC`.
    pub cc: f64,
    /// `CCTP`.
    pub cctp: f64,
    /// `CCPL`.
    pub ccpl: f64,
    /// `YDOT`.
    pub ydot: f64,
    /// `YABUN(1..Natom, 1..Mzon)` flat column-major.
    pub yabun: Vec<f64>,
    /// `UL`.
    pub ul: f64,
    /// `UPRESS`.
    pub upress: f64,
    /// `UE`.
    pub ue: f64,
    /// `UEPS`.
    pub ueps: f64,
    /// `UCAP`.
    pub ucap: f64,
    /// `UTIME`.
    pub utime: f64,
    /// `UV`.
    pub uv: f64,
    /// `UFLUX`.
    pub uflux: f64,
    /// `UP`.
    pub up: f64,
    /// `KTAIL`.
    pub ktail: i32,
    /// `UPI`.
    pub upi: f64,
    /// `UEI`.
    pub uei: f64,
    /// `UR`.
    pub ur: f64,
    /// `UM`.
    pub um: f64,
    /// `UEPRI`.
    pub uepri: f64,
    /// `ULGP`.
    pub ulgp: f64,
    /// `ULGE`.
    pub ulge: f64,
    /// `ULGV`.
    pub ulgv: f64,
    /// `ULGTM`.
    pub ulgtm: f64,
    /// `ULGEST`.
    pub ulgest: f64,
    /// `ULGFL`.
    pub ulgfl: f64,
    /// `ULGCAP`.
    pub ulgcap: f64,
    /// `ULGEPS`.
    pub ulgeps: f64,

    // COMMON /CONUR/, /BAL/, /NSTEP/, /CREAD/, /debug/
    /// `EIT`.
    pub eit: f64,
    /// `DST`.
    pub dst: f64,
    /// `BBRCNR(1..5)`.
    pub bbrcnr: [f64; 5],
    /// `EL(1..MAXDER+1)`.
    pub el: [f64; MAXDER + 1],
    /// `YENTOT(1..MAXDER+1)`.
    pub yentot: [f64; MAXDER + 1],
    /// `ETOT0`.
    pub etot0: f64,
    /// `ELVOL`.
    pub elvol: f64,
    /// `ELSURF`.
    pub elsurf: f64,
    /// `ELTOT`.
    pub eltot: f64,
    /// `TPSURF`.
    pub tpsurf: f64,
    /// `HOLDBL`.
    pub holdbl: f64,
    /// `ELOST`.
    pub elost: f64,
    /// `EKO`.
    pub eko: f64,
    /// `RADBEG`.
    pub radbeg: f64,
    /// `NSTEP`.
    pub nstep: i32,
    /// `NDebug`.
    pub ndebug: i32,
    /// `MAXER`.
    pub maxer: i32,
    /// `IOUT`.
    pub iout: i32,
    /// `NOUT`.
    pub nout: i32,
    /// `TAUOLD`.
    pub tauold: f64,
    /// `NSTMAX`.
    pub nstmax: i32,
    /// `MBATCH`.
    pub mbatch: i32,
    /// `MAXORD`.
    pub maxord: i32,
    /// `LfrDebug`.
    pub lfr_debug: i32,
    /// `Nperturb`.
    pub nperturb: i32,
    /// `Kbad`.
    pub kbad: i32,

    // COMMON /TAU/, /tauubvri/, /PHOT/, /STEPD/, /RUTP/, /TOO/
    /// `TAU(1..Mzon+1)`.
    pub tau: Vec<f64>,
    /// `FLUX(1..Mzon)`.
    pub flux: Vec<f64>,
    /// `tauU(1..Mzon)`.
    pub tau_u: Vec<f64>,
    /// `tauB(1..Mzon)`.
    pub tau_b: Vec<f64>,
    /// `tauV(1..Mzon)`.
    pub tau_v: Vec<f64>,
    /// `tauR(1..Mzon)`.
    pub tau_r: Vec<f64>,
    /// `tauI(1..Mzon)`.
    pub tau_i: Vec<f64>,
    /// `XJPH`.
    pub xjph: f64,
    /// `DMPH`.
    pub dmph: f64,
    /// `RPH`.
    pub rph: f64,
    /// `TPH`.
    pub tph: f64,
    /// `PLPH`.
    pub plph: f64,
    /// `VPH`.
    pub vph: f64,
    /// `CHEMPH`.
    pub chemph: f64,
    /// `GRVPH`.
    pub grvph: f64,
    /// `HP`.
    pub hp: f64,
    /// `JPH`.
    pub jph: i32,
    /// `WRKX(1..Mzon)`.
    pub wrkx: Vec<f64>,
    /// `WORKX(1..Mzon+2)`.
    pub workx: Vec<f64>,
    /// `TPHOT`.
    pub tphot: f64,
    /// `TEFF`.
    pub teff: f64,
    /// `WORK(1..Mzon+2, 1..NFREQ)` flat `REAL*4`.
    pub work: Vec<f32>,
    /// `WRK(1..Mzon, 1..4)` flat `REAL*4`.
    pub wrk: Vec<f32>,
    /// `NPHOT`.
    pub nphot: i32,
    /// `NZM`.
    pub nzm: i32,
    /// `Ry(1..Mzon)`.
    pub ry: Vec<f64>,
    /// `Uy(1..Mzon)`.
    pub uy: Vec<f64>,
    /// `Ty(1..Mzon)`.
    pub ty: Vec<f64>,
    /// `Press(1..Mzon)`.
    pub press: Vec<f64>,
    /// `Rho(1..Mzon)`.
    pub rho: Vec<f64>,
    /// `TOO`.
    pub too: f64,
    /// `KO`.
    pub ko: i32,
    /// `KNTO`.
    pub knto: i32,
    /// `TO(1..KOMAX)`.
    pub to: [f64; KOMAX],
    /// `STO(1..KOMAX)`.
    pub sto: [f64; KOMAX],
    /// `NTO(1..KOMAX)`.
    pub nto: [i32; KOMAX],

    // COMMON /Curve/, /BEGR/, /Files/, /ABGrap/, /COLOR/, /DETAIL/, /XYZ/
    /// `tcurv(1..8, 1..Lcurdm)` flat `REAL*4`.
    pub tcurv: Vec<f32>,
    /// `Depos(1..Lcurdm)`.
    pub depos: Vec<f64>,
    /// `Flsave(1..MFREQ+1, 1..Lcurdm)` flat column-major.
    pub flsave: Vec<f64>,
    /// `NFRUSED(1..Lcurdm)`.
    pub nfrused: Vec<i32>,
    /// `Lsaved`.
    pub lsaved: i32,
    /// `BEGRUN`.
    pub begrun: bool,
    /// `Model`.
    pub model_file: String,
    /// `Sumprf`.
    pub sumprf_file: String,
    /// `Sumcur`.
    pub sumcur_file: String,
    /// `Depfile`.
    pub depfile: String,
    /// `Flxfile`.
    pub flxfile: String,
    /// `NSTA`.
    pub nsta: i32,
    /// `NSTB`.
    pub nstb: i32,
    /// `TcurA`.
    pub tcur_a: f64,
    /// `TcurB`.
    pub tcur_b: f64,
    /// `Givdtl`.
    pub givdtl: bool,
    /// `MBOL`.
    pub mbol: f64,
    /// `MU`.
    pub mu: f64,
    /// `MB`.
    pub mb: f64,
    /// `MV`.
    pub mv: f64,
    /// `MR`.
    pub mr: f64,
    /// `MI`.
    pub mi: f64,
    /// `UMB`.
    pub umb: f64,
    /// `BMV`.
    pub bmv: f64,
    /// `MBOL1`.
    pub mbol1: f64,
    /// `LubvU`.
    pub lubv_u: i32,
    /// `LubvB`.
    pub lubv_b: i32,
    /// `LubvV`.
    pub lubv_v: i32,
    /// `LubvR`.
    pub lubv_r: i32,
    /// `LubvI`.
    pub lubv_i: i32,
    /// `Lyman`.
    pub lyman: i32,
    /// `QRTarr(1..Mzon)`.
    pub qrt_arr: Vec<f64>,
    /// `UUarr(1..Mzon)`.
    pub uu_arr: Vec<f64>,
    /// `ArrLum(1..Mzon)`.
    pub arr_lum: Vec<f64>,
    /// `Acc(1..Mzon)`.
    pub acc: Vec<f64>,
    /// `XA`.
    pub xa: f64,
    /// `YA`.
    pub ya: f64,
    /// `URM`.
    pub urm: f64,

    // COMMON /ENUCOM/, /Volanm/, /ubvwrk/
    /// `ENPLS`.
    pub enpls: f64,
    /// `ENPAIR`.
    pub enpair: f64,
    /// `ENPHO`.
    pub enpho: f64,
    /// `ENURCA`.
    pub enurca: f64,
    /// `ENDEP`.
    pub endep: f64,
    /// `Ryzer`.
    pub ryzer: f64,
    /// `Kmcor`.
    pub kmcor: i32,
    /// `indfreq(1..NPTSMAX, 1..5)` flat column-major.
    pub indfreq: [[i32; 5]; NPTSMAX],
    /// `freqfind`.
    pub freqfind: bool,

    // COMMON /Opsave/, /OpBand/, /tintrp/, /dumfreq/
    /// `hpsavsc(Nfreq, 14, 14, MSTA_DIM, 6)` flat `REAL*4`.
    pub hpsavsc: Vec<f32>,
    /// `TpTab(1..14)`.
    pub tp_tab: [f64; 14],
    /// `RhoTab(1..14)`.
    pub rho_tab: [f64; 14],
    /// `STab(1..6)`.
    pub s_tab: [f64; 6],
    /// `Wavel(1..Nfreq)`.
    pub wavel: [f64; NFREQ],
    /// `YATab(1..Natom)`.
    pub yatab: [f64; NATOM],
    /// `hptabab(Nfreq, 14, 14, MSTA_DIM, 2)` flat `REAL*4` (replaces
    /// `EQUIVALENCE` with `hpbanab1`/`hpbanab2`).
    pub hptabab: Vec<f32>,
    /// `hptababron(Nfreq, 14, 14, MSTA_DIM, 2)` flat `REAL*4` (replaces
    /// `EQUIVALENCE` with `hpbanabron1`/`hpbanabron2`).
    pub hptababron: Vec<f32>,
    /// `hptabsc(Nfreq, 14, 14, MSTA_DIM, 2)` flat `REAL*4` (replaces
    /// `EQUIVALENCE` with `hpbansc1`/`hpbansc2`).
    pub hptabsc: Vec<f32>,
    /// `Msta`.
    pub msta: i32,
    /// `Nrho`.
    pub nrho: i32,
    /// `Ntp`.
    pub ntp: i32,
    /// `im`.
    pub im: i32,
    /// `stmlog(1..6)`.
    pub stmlog: [f64; 6],
    /// `tdlog`.
    pub tdlog: f64,
    /// `thaplog1`.
    pub thaplog1: f64,
    /// `thaplog2`.
    pub thaplog2: f64,
    /// `istold`.
    pub istold: i32,
    /// `Opafile`.
    pub opafile: String,
    /// `dumFreq(1..Nfreq+1)`.
    pub dum_freq: [f64; NFREQ + 1],
    /// `dumFreqmn(1..Nfreq)`.
    pub dum_freqmn: [f64; NFREQ],
    /// `dumwavel(1..Nfreq)`.
    pub dum_wavel: [f64; NFREQ],

    // COMMON /Hydro/, /Termo/, /Tratst/, /Convo/, /Fluxo/, /Transo/, /Burno/
    /// `dm0`.
    pub dm0: f64,
    /// `dm1`.
    pub dm1: f64,
    /// `dm2`.
    pub dm2: f64,
    /// `Rodm`.
    pub rodm: f64,
    /// `RSodm`.
    pub rsodm: f64,
    /// `R0`.
    pub r0: f64,
    /// `R1`.
    pub r1: f64,
    /// `R2`.
    pub r2: f64,
    /// `RSm1`.
    pub rsm1: f64,
    /// `RS0`.
    pub rs0: f64,
    /// `RS1`.
    pub rs1: f64,
    /// `RS2`.
    pub rs2: f64,
    /// `RC0`.
    pub rc0: f64,
    /// `RC1`.
    pub rc1: f64,
    /// `RC2`.
    pub rc2: f64,
    /// `Rcinv0`.
    pub rcinv0: f64,
    /// `RCinv1`.
    pub rcinv1: f64,
    /// `RCinv2`.
    pub rcinv2: f64,
    /// `U0`.
    pub u0: f64,
    /// `U1`.
    pub u1: f64,
    /// `U2`.
    pub u2: f64,
    /// `Q1`.
    pub q1: f64,
    /// `Q2`.
    pub q2: f64,
    /// `QU1`.
    pub qu1: f64,
    /// `QU2`.
    pub qu2: f64,
    /// `UDIVR`.
    pub udivr: f64,
    /// `UU1`.
    pub uu1: f64,
    /// `UU2`.
    pub uu2: f64,
    /// `UQ1`.
    pub uq1: f64,
    /// `UQ2`.
    pub uq2: f64,
    /// `AQ1`.
    pub aq1: f64,
    /// `AQ2`.
    pub aq2: f64,
    /// `QUHALF`.
    pub quhalf: f64,
    /// `PL0`.
    pub pl0: f64,
    /// `PL1`.
    pub pl1: f64,
    /// `PL2`.
    pub pl2: f64,
    /// `ET1`.
    pub et1: f64,
    /// `ET2`.
    pub et2: f64,
    /// `Tp0`.
    pub tp0: f64,
    /// `Tp1`.
    pub tp1: f64,
    /// `Tp2`.
    pub tp2: f64,
    /// `PQ1`.
    pub pq1: f64,
    /// `PQ2`.
    pub pq2: f64,
    /// `PQpl1`.
    pub pqpl1: f64,
    /// `PQpl2`.
    pub pqpl2: f64,
    /// `PT1`.
    pub pt1: f64,
    /// `PT2`.
    pub pt2: f64,
    /// `TPTQ1`.
    pub tptq1: f64,
    /// `TPTQ2`.
    pub tptq2: f64,
    /// `TpT1`.
    pub tpt1: f64,
    /// `TpT2`.
    pub tpt2: f64,
    /// `Tp0up4`.
    pub tp0up4: f64,
    /// `Tp1up4`.
    pub tp1up4: f64,
    /// `Tp2up4`.
    pub tp2up4: f64,
    /// `PTPL1`.
    pub ptpl1: f64,
    /// `PTPL2`.
    pub ptpl2: f64,
    /// `PTT1`.
    pub ptt1: f64,
    /// `PTT2`.
    pub ptt2: f64,
    /// `ETPL1`.
    pub etpl1: f64,
    /// `ETPL2`.
    pub etpl2: f64,
    /// `ETT1`.
    pub ett1: f64,
    /// `ETT2`.
    pub ett2: f64,
    /// `DMETIN`.
    pub dmetin: f64,
    /// `CDMETI`.
    pub cdmeti: f64,
    /// `CK2ET1`.
    pub ck2et1: f64,
    /// `HEATRA`.
    pub heatra: f64,
    /// `FLUM`.
    pub flum: f64,
    /// `FIMP`.
    pub fimp: f64,
    /// `DTPOLD`.
    pub dtpold: f64,
    /// `ENG0`.
    pub eng0: f64,
    /// `ENG1`.
    pub eng1: f64,
    /// `ENG2`.
    pub eng2: f64,
    /// `ENGPL1`.
    pub engpl1: f64,
    /// `ENGPL2`.
    pub engpl2: f64,
    /// `ENGT1`.
    pub engt1: f64,
    /// `ENGT2`.
    pub engt2: f64,
    /// `TOTJ`.
    pub totj: f64,
    /// `TOTW`.
    pub totw: f64,
    /// `TOTWPR`.
    pub totwpr: f64,
    /// `PP0..PP2`.
    pub pp0: f64,
    /// `PP1`.
    pub pp1: f64,
    /// `PP2`.
    pub pp2: f64,
    /// `CP0`.
    pub cp0: f64,
    /// `CP1`.
    pub cp1: f64,
    /// `CP2`.
    pub cp2: f64,
    /// `GRA0`.
    pub gra0: f64,
    /// `GRA1`.
    pub gra1: f64,
    /// `GRA2`.
    pub gra2: f64,
    /// `VCSQ0`.
    pub vcsq0: f64,
    /// `VCSQ1`.
    pub vcsq1: f64,
    /// `FC0`.
    pub fc0: f64,
    /// `FC1`.
    pub fc1: f64,
    /// `ELMIX0`.
    pub elmix0: f64,
    /// `ELMIX1`.
    pub elmix1: f64,
    /// `CFC0`.
    pub cfc0: f64,
    /// `CFC1`.
    pub cfc1: f64,
    /// `CPPL0`.
    pub cppl0: f64,
    /// `CPPL1`.
    pub cppl1: f64,
    /// `CPPL2`.
    pub cppl2: f64,
    /// `CPT0`.
    pub cpt0: f64,
    /// `CPT1`.
    pub cpt1: f64,
    /// `CPT2`.
    pub cpt2: f64,
    /// `GRAPL0`.
    pub grapl0: f64,
    /// `GRAPL1`.
    pub grapl1: f64,
    /// `GRAPL2`.
    pub grapl2: f64,
    /// `GRAT0`.
    pub grat0: f64,
    /// `GRAT1`.
    pub grat1: f64,
    /// `GRAT2`.
    pub grat2: f64,
    /// `PRPL0`.
    pub prpl0: f64,
    /// `PRPL1`.
    pub prpl1: f64,
    /// `PRPL2`.
    pub prpl2: f64,
    /// `PRT0`.
    pub prt0: f64,
    /// `PRT1`.
    pub prt1: f64,
    /// `PRT2`.
    pub prt2: f64,
    /// `tau1(1..Nfreq)`.
    pub tau1: [f64; NFREQ],
    /// `tau2(1..Nfreq)`.
    pub tau2: [f64; NFREQ],
    /// `FL0`.
    pub fl0: f64,
    /// `FL1`.
    pub fl1: f64,
    /// `Flcor1`.
    pub flcor1: f64,
    /// `Flcor2`.
    pub flcor2: f64,
    /// `Fllf0`.
    pub fllf0: f64,
    /// `Flrt0`.
    pub flrt0: f64,
    /// `Fllf1`.
    pub fllf1: f64,
    /// `Flrt1`.
    pub flrt1: f64,
    /// `FLcore`.
    pub flcore: f64,
    /// `CAPcor`.
    pub capcor: f64,
    /// `CAP0`.
    pub cap0: f64,
    /// `CAP1`.
    pub cap1: f64,
    /// `CAP2`.
    pub cap2: f64,
    /// `CAP1D`.
    pub cap1d: f64,
    /// `CAP1T`.
    pub cap1t: f64,
    /// `CAPT0`.
    pub capt0: f64,
    /// `CAPT1`.
    pub capt1: f64,
    /// `CAPT2`.
    pub capt2: f64,
    /// `CAPPL0`.
    pub cappl0: f64,
    /// `CAPPL1`.
    pub cappl1: f64,
    /// `CAPPL2`.
    pub cappl2: f64,
    /// `CM0INV`.
    pub cm0inv: f64,
    /// `CM1INV`.
    pub cm1inv: f64,
    /// `DJNU(1..NFREQ)`.
    pub djnu: [f64; NFREQ],
    /// `B24(1..NFREQ)`.
    pub b24: [f64; NFREQ],
    /// `DFH(1..NFREQ)`.
    pub dfh: [f64; NFREQ],
    /// `DFJ(1..NFREQ)`.
    pub dfj: [f64; NFREQ],
    /// `DUR(1..NFREQ)`.
    pub dur: [f64; NFREQ],
    /// `DFJDPL(1..NFREQ)`.
    pub dfjdpl: [f64; NFREQ],
    /// `DFHDPL(1..NFREQ)`.
    pub dfhdpl: [f64; NFREQ],
    /// `HAPL(1..NFREQ)`.
    pub hapl: [f64; NFREQ],
    /// `HAPL1(1..NFREQ)`.
    pub hapl1: [f64; NFREQ],
    /// `HAPL2(1..NFREQ)`.
    pub hapl2: [f64; NFREQ],
    /// `HAPL1T(1..NFREQ)`.
    pub hapl1t: [f64; NFREQ],
    /// `HAPL2T(1..NFREQ)`.
    pub hapl2t: [f64; NFREQ],
    /// `HAPL1D(1..NFREQ)`.
    pub hapl1d: [f64; NFREQ],
    /// `HAPL2D(1..NFREQ)`.
    pub hapl2d: [f64; NFREQ],
    /// `HAPH(1..NFREQ)`.
    pub haph: [f64; NFREQ],
    /// `HAPH1(1..NFREQ)`.
    pub haph1: [f64; NFREQ],
    /// `HAAB(1..NFREQ)`.
    pub haab: [f64; NFREQ],
    /// `HAAB1(1..NFREQ)`.
    pub haab1: [f64; NFREQ],
    /// `HAAB2(1..NFREQ)`.
    pub haab2: [f64; NFREQ],
    /// `HAAB1T(1..NFREQ)`.
    pub haab1t: [f64; NFREQ],
    /// `HAAB2T(1..NFREQ)`.
    pub haab2t: [f64; NFREQ],
    /// `HAAB1D(1..NFREQ)`.
    pub haab1d: [f64; NFREQ],
    /// `HAAB2D(1..NFREQ)`.
    pub haab2d: [f64; NFREQ],
    /// `FHcore(1..NFREQ)`.
    pub fhcore: [f64; NFREQ],
    /// `BLCKD(1..NFREQ)`.
    pub blckd: [f64; NFREQ],
    /// `YDOT1`.
    pub ydot1: f64,
    /// `YDOT2`.
    pub ydot2: f64,
    /// `CCPL1`.
    pub ccpl1: f64,
    /// `CCPL2`.
    pub ccpl2: f64,
    /// `CCTP1`.
    pub cctp1: f64,
    /// `CCTP2`.
    pub cctp2: f64,
    /// `AS1`.
    pub as1: f64,
    /// `AS2`.
    pub as2: f64,
    /// `YCARB1`.
    pub ycarb1: f64,
    /// `YCARB2`.
    pub ycarb2: f64,

    // S1c-3 COMMON blocks: /CONV/, /corrttt/, /frq/, /out/, /phofit/, /STSAVE/
    /// `ELMX(1..Mzon)` (`/CONV/`).
    pub elmx: Vec<f64>,
    /// `FLCON(1..Mzon)` (`/CONV/`).
    pub flcon: Vec<f64>,
    /// `ttt(1..Nfreq)` (`/corrttt/`).
    pub ttt: [f64; NFREQ],
    /// `alumnu(1..Mfreq)` (`/frq/`).
    pub alumnu: [f64; MFREQ],
    /// `Blc(1..Mfreq)` (`/frq/`).
    pub blc: [f64; MFREQ],
    /// `Ab(1..Mfreq)` (`/frq/`).
    pub ab: [f64; MFREQ],
    /// `nu(1..Mfreq)` (`/frq/`).
    pub nu: [f64; MFREQ],
    /// `numn(1..Mfreq)` (`/frq/`).
    pub numn: [f64; MFREQ],
    /// `R14` (`/frq/`).
    pub r14: f64,
    /// `frbba` (`/frq/`).
    pub frbba: f64,
    /// `tretard` (`/out/`).
    pub tretard: f64,
    /// `tout` (`/out/`).
    pub tout: f64,
    /// `Yout(1..NYDIM)` (`/out/`).
    pub yout: Vec<f64>,
    /// `Tphfit` (`/phofit/`).
    pub tphfit: f64,
    /// `Rphfit` (`/phofit/`).
    pub rphfit: f64,
    /// `RMAX` (`/STSAVE/`).
    pub rmax: f64,
    /// `TREND` (`/STSAVE/`).
    pub trend: f64,
    /// `OLDL0` (`/STSAVE/`).
    pub oldl0: f64,
    /// `RC` (`/STSAVE/`).
    pub rc: f64,
    /// `HOLD` (`/STSAVE/`).
    pub hold: f64,
    /// `EDN` (`/STSAVE/`).
    pub edn: f64,
    /// `E` (`/STSAVE/`).
    pub e_err: f64,
    /// `EUP` (`/STSAVE/`).
    pub eup: f64,
    /// `BND` (`/STSAVE/`).
    pub bnd: f64,
    /// `EPSOLD` (`/STSAVE/`).
    pub epsold: f64,
    /// `TOLD` (`/STSAVE/`).
    pub told: f64,
    /// `MEO` (`/STSAVE/`).
    pub meo: i32,
    /// `NOLD` (`/STSAVE/`).
    pub nold: i32,
    /// `NQ` (`/STSAVE/`).
    pub nq: i32,
    /// `LNQ` (`/STSAVE/`).
    pub lnq: i32,
    /// `IDOUB` (`/STSAVE/`).
    pub idoub: i32,
}

impl Default for StradState {
    #[allow(clippy::too_many_lines)]
    fn default() -> Self {
        Self {
            eos: EosState::default(),
            azdat: AzdatCommon::default(),
            volen_state: VolenState::default(),
            gdepos_state: GdeposState::default(),
            difjac_state: DifjacState::default(),
            hcdfnrad_state: HcdfnradState::default(),
            pribal_xph: 0.0,
            capture_diag: false,
            diag_unit4: Vec::new(),
            diag_unit40: Vec::new(),
            tday: 0.0,
            t_eve: 0.0,
            xnifor: vec![0.0; MZON],
            am_eve_ni: 0.0,
            knadap: 0,
            km: 0,
            kmhap: 0,
            jac: 0,
            frst: false,
            t: 0.0,
            h: 0.0,
            hmin: 0.0,
            hmax: 0.0,
            eps: 0.0,
            n_eq: 0,
            meth: 0,
            kflag: 0,
            jstart: 0,
            ymax: vec![0.0; NYDIM],
            y: vec![0.0; NYDIM * (MAXDER + 1)],
            hused: 0.0,
            nqused: 0,
            nfun: 0,
            njac: 0,
            niter: 0,
            nfail: 0,
            hnt: [0.0; 7],
            thrmat: 0.0,
            hl: 0.0,
            ajac: Vec::new(),
            irn: Vec::new(),
            icn: Vec::new(),
            wjac: vec![0.0; NYDIM],
            fsave: vec![0.0; NYDIM * 2],
            ikeep: vec![0; 5 * NYDIM],
            iw: vec![0; 8 * NYDIM],
            idisp: [0; 11],
            nzmod: 0,
            needbr: false,
            asave: Vec::new(),
            irs: Vec::new(),
            ics: Vec::new(),
            floor: [0.0; NVARS + 1],
            wacc: [0.0; NVARS + 1],
            fit_tau: 0.0,
            tau_tol: 0.0,
            rvis: 0.0,
            conv: false,
            chncnd: false,
            scat: false,
            sep: false,
            lthick: vec![false; NFREQ * MZON],
            uc: vec![0.0; MZON],
            yainv: vec![0.0; MZON],
            eddj: vec![0.0; MZON * NFREQ],
            eddh: vec![0.0; MZON],
            hedd: [0.0; NFREQ],
            hedrad: 0.0,
            clight: 0.0,
            ckrad: 0.0,
            ufreq: 0.0,
            cflux: 0.0,
            ccl: 0.0,
            clum: 0.0,
            clumf: 0.0,
            cimp: 0.0,
            nthick: [0; NFREQ],
            nthnew: [0; NFREQ],
            bol_m: 0.0,
            ncnd: 0,
            krad: 0,
            nfrus: 0,
            hedold: 0.0,
            hinedd: 0.0,
            edtm: false,
            eddn: vec![0.0; MZON * NFREQ],
            hedn: [0.0; NFREQ],
            tfeau: 0.0,
            eddo: vec![0.0; MZON * NFREQ],
            hedo: [0.0; NFREQ],
            trlx: 0.0,
            cnlast: 0.0,
            dhaphr: vec![0.0; MZON * NFREQ],
            fradj: vec![0.0; MZON * NFREQ],
            fradh: vec![0.0; MZON * NFREQ],
            fs: vec![0.0; (NP + 2) * MZON],
            fd: vec![0.0; (NP + 1) * MZON],
            freq: [0.0; NFREQ + 1],
            freqmn: [0.0; NFREQ],
            weight: [0.0; MFREQ],
            happal: [0.0; NFREQ],
            hapabsron: [0.0; NFREQ],
            hapabs: [0.0; NFREQ],
            dlognu: [0.0; NFREQ],
            wh: [0.0; MFREQ],
            ch: [0.0; MFREQ],
            zerfr: 0.0,
            hcom: [0.0; MFREQ],
            hobs: [0.0; MFREQ],
            freqob: [0.0; MFREQ],
            dlfr_max: 0,
            fstatic: vec![0.0; (NP + 2) * NFREQ],
            fobs_corr: vec![0.0; (NP + 2) * MFREQ],
            fcom: vec![0.0; (NP + 2) * MFREQ],
            amustatic: [0.0; NP + 2],
            pray: [0.0; NP + 2],
            fout: vec![0.0; (NP + 2) * MFREQ],
            abermu: [0.0; NP + 2],
            nmu_nzon: 0,
            uplim: 0.0,
            haplim: 0.0,
            dmin: 0.0,
            dm: vec![0.0; MZON],
            dmout: 0.0,
            amini: 0.0,
            am: vec![0.0; MZON],
            amout: 0.0,
            rce: 0.0,
            nzon: 0,
            amht: 0.0,
            eburst: 0.0,
            tburst: 0.0,
            tbeght: 0.0,
            amni: 0.0,
            xmni: 0.0,
            xni: 0.0,
            kmnick: 0,
            fjgam: vec![0.0; MZON * 2],
            toldg: 0.0,
            tnewg: 0.0,
            fjglog: vec![0.0; MZON * 2],
            chem0: vec![0.0; MZON],
            rtphi: vec![0.0; MZON + 2],
            eps_uq: 0.0,
            nreg: vec![0; MZON],
            aq: 0.0,
            bq: 0.0,
            drt: 0.0,
            nrt: 0.0,
            acarb: 0.0,
            zcarb: 0.0,
            asi: 0.0,
            zsi: 0.0,
            ani: 0.0,
            zni: 0.0,
            qcsi: 0.0,
            qsini: 0.0,
            qnuc: 0.0,
            rgasa: 0.0,
            yelect: 0.0,
            ck1: 0.0,
            ck2: 0.0,
            cfr: 0.0,
            crap: 0.0,
            craold: 0.0,
            evalja: false,
            badste: false,
            oldjac: false,
            cc: 0.0,
            cctp: 0.0,
            ccpl: 0.0,
            ydot: 0.0,
            yabun: vec![0.0; NATOM * MZON],
            ul: 0.0,
            upress: 0.0,
            ue: 0.0,
            ueps: 0.0,
            ucap: 0.0,
            utime: 0.0,
            uv: 0.0,
            uflux: 0.0,
            up: 0.0,
            ktail: 0,
            upi: 0.0,
            uei: 0.0,
            ur: 0.0,
            um: 0.0,
            uepri: 0.0,
            ulgp: 0.0,
            ulge: 0.0,
            ulgv: 0.0,
            ulgtm: 0.0,
            ulgest: 0.0,
            ulgfl: 0.0,
            ulgcap: 0.0,
            ulgeps: 0.0,
            eit: 0.0,
            dst: 0.0,
            bbrcnr: [0.0; 5],
            el: [0.0; MAXDER + 1],
            yentot: [0.0; MAXDER + 1],
            etot0: 0.0,
            elvol: 0.0,
            elsurf: 0.0,
            eltot: 0.0,
            tpsurf: 0.0,
            holdbl: 0.0,
            elost: 0.0,
            eko: 0.0,
            radbeg: 0.0,
            nstep: 0,
            ndebug: 0,
            maxer: 0,
            iout: 0,
            nout: 0,
            tauold: 0.0,
            nstmax: 0,
            mbatch: 0,
            maxord: 0,
            lfr_debug: 0,
            nperturb: 0,
            kbad: 0,
            tau: vec![0.0; MZON + 1],
            flux: vec![0.0; MZON],
            tau_u: vec![0.0; MZON],
            tau_b: vec![0.0; MZON],
            tau_v: vec![0.0; MZON],
            tau_r: vec![0.0; MZON],
            tau_i: vec![0.0; MZON],
            xjph: 0.0,
            dmph: 0.0,
            rph: 0.0,
            tph: 0.0,
            plph: 0.0,
            vph: 0.0,
            chemph: 0.0,
            grvph: 0.0,
            hp: 0.0,
            jph: 0,
            wrkx: vec![0.0; MZON],
            workx: vec![0.0; MZON + 2],
            tphot: 0.0,
            teff: 0.0,
            work: vec![0.0; (MZON + 2) * NFREQ],
            wrk: vec![0.0; MZON * 4],
            nphot: 0,
            nzm: 0,
            ry: vec![0.0; MZON],
            uy: vec![0.0; MZON],
            ty: vec![0.0; MZON],
            press: vec![0.0; MZON],
            rho: vec![0.0; MZON],
            too: 0.0,
            ko: 0,
            knto: 0,
            to: [0.0; KOMAX],
            sto: [0.0; KOMAX],
            nto: [0; KOMAX],
            tcurv: vec![0.0; 8 * LCURDM],
            depos: vec![0.0; LCURDM],
            flsave: vec![0.0; (MFREQ + 1) * LCURDM],
            nfrused: vec![0; LCURDM],
            lsaved: 0,
            begrun: false,
            model_file: String::new(),
            sumprf_file: String::new(),
            sumcur_file: String::new(),
            depfile: String::new(),
            flxfile: String::new(),
            nsta: 0,
            nstb: 0,
            tcur_a: 0.0,
            tcur_b: 0.0,
            givdtl: false,
            mbol: 0.0,
            mu: 0.0,
            mb: 0.0,
            mv: 0.0,
            mr: 0.0,
            mi: 0.0,
            umb: 0.0,
            bmv: 0.0,
            mbol1: 0.0,
            lubv_u: 0,
            lubv_b: 0,
            lubv_v: 0,
            lubv_r: 0,
            lubv_i: 0,
            lyman: 0,
            qrt_arr: vec![0.0; MZON],
            uu_arr: vec![0.0; MZON],
            arr_lum: vec![0.0; MZON],
            acc: vec![0.0; MZON],
            xa: 0.0,
            ya: 0.0,
            urm: 0.0,
            enpls: 0.0,
            enpair: 0.0,
            enpho: 0.0,
            enurca: 0.0,
            endep: 0.0,
            ryzer: 0.0,
            kmcor: 0,
            indfreq: [[0; 5]; NPTSMAX],
            freqfind: false,
            hpsavsc: vec![0.0; OP_SLICE_LEN * 6],
            tp_tab: [0.0; 14],
            rho_tab: [0.0; 14],
            s_tab: [0.0; 6],
            wavel: [0.0; NFREQ],
            yatab: [0.0; NATOM],
            hptabab: vec![0.0; OP_SLICE_LEN * 2],
            hptababron: vec![0.0; OP_SLICE_LEN * 2],
            hptabsc: vec![0.0; OP_SLICE_LEN * 2],
            msta: 0,
            nrho: 0,
            ntp: 0,
            im: 0,
            stmlog: [0.0; 6],
            tdlog: 0.0,
            thaplog1: 0.0,
            thaplog2: 0.0,
            istold: 0,
            opafile: String::new(),
            dum_freq: [0.0; NFREQ + 1],
            dum_freqmn: [0.0; NFREQ],
            dum_wavel: [0.0; NFREQ],
            dm0: 0.0,
            dm1: 0.0,
            dm2: 0.0,
            rodm: 0.0,
            rsodm: 0.0,
            r0: 0.0,
            r1: 0.0,
            r2: 0.0,
            rsm1: 0.0,
            rs0: 0.0,
            rs1: 0.0,
            rs2: 0.0,
            rc0: 0.0,
            rc1: 0.0,
            rc2: 0.0,
            rcinv0: 0.0,
            rcinv1: 0.0,
            rcinv2: 0.0,
            u0: 0.0,
            u1: 0.0,
            u2: 0.0,
            q1: 0.0,
            q2: 0.0,
            qu1: 0.0,
            qu2: 0.0,
            udivr: 0.0,
            uu1: 0.0,
            uu2: 0.0,
            uq1: 0.0,
            uq2: 0.0,
            aq1: 0.0,
            aq2: 0.0,
            quhalf: 0.0,
            pl0: 0.0,
            pl1: 0.0,
            pl2: 0.0,
            et1: 0.0,
            et2: 0.0,
            tp0: 0.0,
            tp1: 0.0,
            tp2: 0.0,
            pq1: 0.0,
            pq2: 0.0,
            pqpl1: 0.0,
            pqpl2: 0.0,
            pt1: 0.0,
            pt2: 0.0,
            tptq1: 0.0,
            tptq2: 0.0,
            tpt1: 0.0,
            tpt2: 0.0,
            tp0up4: 0.0,
            tp1up4: 0.0,
            tp2up4: 0.0,
            ptpl1: 0.0,
            ptpl2: 0.0,
            ptt1: 0.0,
            ptt2: 0.0,
            etpl1: 0.0,
            etpl2: 0.0,
            ett1: 0.0,
            ett2: 0.0,
            dmetin: 0.0,
            cdmeti: 0.0,
            ck2et1: 0.0,
            heatra: 0.0,
            flum: 0.0,
            fimp: 0.0,
            dtpold: 0.0,
            eng0: 0.0,
            eng1: 0.0,
            eng2: 0.0,
            engpl1: 0.0,
            engpl2: 0.0,
            engt1: 0.0,
            engt2: 0.0,
            totj: 0.0,
            totw: 0.0,
            totwpr: 0.0,
            pp0: 0.0,
            pp1: 0.0,
            pp2: 0.0,
            cp0: 0.0,
            cp1: 0.0,
            cp2: 0.0,
            gra0: 0.0,
            gra1: 0.0,
            gra2: 0.0,
            vcsq0: 0.0,
            vcsq1: 0.0,
            fc0: 0.0,
            fc1: 0.0,
            elmix0: 0.0,
            elmix1: 0.0,
            cfc0: 0.0,
            cfc1: 0.0,
            cppl0: 0.0,
            cppl1: 0.0,
            cppl2: 0.0,
            cpt0: 0.0,
            cpt1: 0.0,
            cpt2: 0.0,
            grapl0: 0.0,
            grapl1: 0.0,
            grapl2: 0.0,
            grat0: 0.0,
            grat1: 0.0,
            grat2: 0.0,
            prpl0: 0.0,
            prpl1: 0.0,
            prpl2: 0.0,
            prt0: 0.0,
            prt1: 0.0,
            prt2: 0.0,
            tau1: [0.0; NFREQ],
            tau2: [0.0; NFREQ],
            fl0: 0.0,
            fl1: 0.0,
            flcor1: 0.0,
            flcor2: 0.0,
            fllf0: 0.0,
            flrt0: 0.0,
            fllf1: 0.0,
            flrt1: 0.0,
            flcore: 0.0,
            capcor: 0.0,
            cap0: 0.0,
            cap1: 0.0,
            cap2: 0.0,
            cap1d: 0.0,
            cap1t: 0.0,
            capt0: 0.0,
            capt1: 0.0,
            capt2: 0.0,
            cappl0: 0.0,
            cappl1: 0.0,
            cappl2: 0.0,
            cm0inv: 0.0,
            cm1inv: 0.0,
            djnu: [0.0; NFREQ],
            b24: [0.0; NFREQ],
            dfh: [0.0; NFREQ],
            dfj: [0.0; NFREQ],
            dur: [0.0; NFREQ],
            dfjdpl: [0.0; NFREQ],
            dfhdpl: [0.0; NFREQ],
            hapl: [0.0; NFREQ],
            hapl1: [0.0; NFREQ],
            hapl2: [0.0; NFREQ],
            hapl1t: [0.0; NFREQ],
            hapl2t: [0.0; NFREQ],
            hapl1d: [0.0; NFREQ],
            hapl2d: [0.0; NFREQ],
            haph: [0.0; NFREQ],
            haph1: [0.0; NFREQ],
            haab: [0.0; NFREQ],
            haab1: [0.0; NFREQ],
            haab2: [0.0; NFREQ],
            haab1t: [0.0; NFREQ],
            haab2t: [0.0; NFREQ],
            haab1d: [0.0; NFREQ],
            haab2d: [0.0; NFREQ],
            fhcore: [0.0; NFREQ],
            blckd: [0.0; NFREQ],
            ydot1: 0.0,
            ydot2: 0.0,
            ccpl1: 0.0,
            ccpl2: 0.0,
            cctp1: 0.0,
            cctp2: 0.0,
            as1: 0.0,
            as2: 0.0,
            ycarb1: 0.0,
            ycarb2: 0.0,
            elmx: vec![0.0; MZON],
            flcon: vec![0.0; MZON],
            ttt: [0.0; NFREQ],
            alumnu: [0.0; MFREQ],
            blc: [0.0; MFREQ],
            ab: [0.0; MFREQ],
            nu: [0.0; MFREQ],
            numn: [0.0; MFREQ],
            r14: 0.0,
            frbba: 0.0,
            tretard: 0.0,
            tout: 0.0,
            yout: vec![0.0; NYDIM],
            tphfit: 0.0,
            rphfit: 0.0,
            rmax: 0.0,
            trend: 0.0,
            oldl0: 0.0,
            rc: 0.0,
            hold: 0.0,
            edn: 0.0,
            e_err: 0.0,
            eup: 0.0,
            bnd: 0.0,
            epsold: 0.0,
            told: 0.0,
            meo: 0,
            nold: 0,
            nq: 0,
            lnq: 0,
            idoub: 0,
        }
    }
}

impl StradState {
    /// Preallocate sparse Jacobian buffers to full upstream sizes (`NZ`,
    /// `LICN`, `LIRN`).
    pub fn alloc_sparse_buffers(&mut self) {
        if self.ajac.len() < LICN {
            self.ajac.resize(LICN, 0.0);
        }
        if self.irn.len() < LIRN {
            self.irn.resize(LIRN, 0);
        }
        if self.icn.len() < LICN {
            self.icn.resize(LICN, 0);
        }
        if self.asave.len() < NZ {
            self.asave.resize(NZ, 0.0);
        }
        if self.irs.len() < NZ {
            self.irs.resize(NZ, 0);
        }
        if self.ics.len() < NZ {
            self.ics.resize(NZ, 0);
        }
    }

    /// Record a 1-based Jacobian triplet `(row, col, val)` in `IRS`/`AJAC`/`ICS`,
    /// growing the backing `Vec`s if needed (safe replacement for fixed `NZ`
    /// arrays during small tests).
    ///
    /// # Panics
    /// Panics if `jac_1based == 0`.
    pub fn set_jac_entry(
        &mut self,
        jac_1based: usize,
        row: i32,
        col: i32,
        val: f64,
    ) {
        let idx = jac_1based
            .checked_sub(1)
            .expect("1-based Jacobian index must be >= 1");
        if self.ajac.len() <= idx {
            let new_len =
                (idx + 1).max(self.ajac.len().saturating_mul(2)).max(64);
            self.ajac.resize(new_len, 0.0);
        }
        if self.irs.len() <= idx {
            let new_len =
                (idx + 1).max(self.irs.len().saturating_mul(2)).max(64);
            self.irs.resize(new_len, 0);
            self.ics.resize(new_len, 0);
        }
        self.irs[idx] = row;
        self.ajac[idx] = val;
        self.ics[idx] = col;
    }

    /// Column-major 0-based index into `(NFREQ, 14, 14, MSTA_DIM, slice_count)`.
    ///
    /// # Panics
    /// Panics if any 1-based index falls outside its declared bound.
    #[inline]
    #[must_use]
    pub fn op_index(
        l: usize,
        j: usize,
        i: usize,
        im: usize,
        iis: usize,
    ) -> usize {
        assert!((1..=NFREQ).contains(&l), "l out of bounds: {l}");
        assert!((1..=14).contains(&j), "j out of bounds: {j}");
        assert!((1..=14).contains(&i), "i out of bounds: {i}");
        assert!((1..=MSTA_DIM).contains(&im), "im out of bounds: {im}");
        assert!(iis >= 1, "iis must be >= 1: {iis}");
        (l - 1)
            + NFREQ
                * ((j - 1)
                    + 14 * ((i - 1) + 14 * ((im - 1) + MSTA_DIM * (iis - 1))))
    }

    /// View `hpbanab1` (slice `iis = 1` of `hptabab`, replacing `EQUIVALENCE`).
    #[must_use]
    pub fn hpbanab1(&self) -> &[f32] {
        &self.hptabab[..OP_SLICE_LEN]
    }

    /// Mutable view of `hpbanab1` (slice `iis = 1` of `hptabab`).
    pub fn hpbanab1_mut(&mut self) -> &mut [f32] {
        &mut self.hptabab[..OP_SLICE_LEN]
    }

    /// View `hpbanab2` (slice `iis = 2` of `hptabab`, replacing `EQUIVALENCE`).
    #[must_use]
    pub fn hpbanab2(&self) -> &[f32] {
        &self.hptabab[OP_SLICE_LEN..]
    }

    /// Mutable view of `hpbanab2` (slice `iis = 2` of `hptabab`).
    pub fn hpbanab2_mut(&mut self) -> &mut [f32] {
        &mut self.hptabab[OP_SLICE_LEN..]
    }

    /// View `hpbanabron1` (slice `iis = 1` of `hptababron`).
    #[must_use]
    pub fn hpbanabron1(&self) -> &[f32] {
        &self.hptababron[..OP_SLICE_LEN]
    }

    /// Mutable view of `hpbanabron1` (slice `iis = 1` of `hptababron`).
    pub fn hpbanabron1_mut(&mut self) -> &mut [f32] {
        &mut self.hptababron[..OP_SLICE_LEN]
    }

    /// View `hpbanabron2` (slice `iis = 2` of `hptababron`).
    #[must_use]
    pub fn hpbanabron2(&self) -> &[f32] {
        &self.hptababron[OP_SLICE_LEN..]
    }

    /// Mutable view of `hpbanabron2` (slice `iis = 2` of `hptababron`).
    pub fn hpbanabron2_mut(&mut self) -> &mut [f32] {
        &mut self.hptababron[OP_SLICE_LEN..]
    }

    /// View `hpbansc1` (slice `iis = 1` of `hptabsc`).
    #[must_use]
    pub fn hpbansc1(&self) -> &[f32] {
        &self.hptabsc[..OP_SLICE_LEN]
    }

    /// Mutable view of `hpbansc1` (slice `iis = 1` of `hptabsc`).
    pub fn hpbansc1_mut(&mut self) -> &mut [f32] {
        &mut self.hptabsc[..OP_SLICE_LEN]
    }

    /// View `hpbansc2` (slice `iis = 2` of `hptabsc`).
    #[must_use]
    pub fn hpbansc2(&self) -> &[f32] {
        &self.hptabsc[OP_SLICE_LEN..]
    }

    /// Mutable view of `hpbansc2` (slice `iis = 2` of `hptabsc`).
    pub fn hpbansc2_mut(&mut self) -> &mut [f32] {
        &mut self.hptabsc[OP_SLICE_LEN..]
    }

    /// 0-based index into `Y(1..NYDIM, 1..MAXDER+1)`.
    #[inline]
    #[must_use]
    pub fn y_idx(row_1based: usize, col_1based: usize) -> usize {
        (row_1based - 1) + NYDIM * (col_1based - 1)
    }

    /// 0-based index into `LTHICK(1..Nfreq, 1..Mzon)`.
    #[inline]
    #[must_use]
    pub fn lthick_idx(l_1based: usize, k_1based: usize) -> usize {
        (l_1based - 1) + NFREQ * (k_1based - 1)
    }

    /// 0-based index into `(1..Mzon, 1..Nfreq)` arrays (`EDDJ`, `EddN`,
    /// `EddO`, `DHaphR`, `FRADJ`, `FRADH`).
    #[inline]
    #[must_use]
    pub fn km_freq_idx(k_1based: usize, l_1based: usize) -> usize {
        (k_1based - 1) + MZON * (l_1based - 1)
    }

    /// 0-based index into `YABUN(1..Natom, 1..Mzon)`.
    #[inline]
    #[must_use]
    pub fn yabun_idx(i_1based: usize, k_1based: usize) -> usize {
        (i_1based - 1) + NATOM * (k_1based - 1)
    }

    /// 0-based index into `FJgam(1..Mzon, 1..2)` / `FJglog(1..Mzon, 1..2)`.
    #[inline]
    #[must_use]
    pub fn fjgam_idx(k_1based: usize, col_1based: usize) -> usize {
        (k_1based - 1) + MZON * (col_1based - 1)
    }

    /// 0-based index into `(0..NP+1, 1..Mfreq)` arrays (`fobs_corr`, `fcom`,
    /// `fout`) or `(0..NP+1, 1..Nfreq)` (`fstatic`).
    #[inline]
    #[must_use]
    pub fn ray_freq_idx(ip_0based: usize, l_1based: usize) -> usize {
        ip_0based + (NP + 2) * (l_1based - 1)
    }

    /// 0-based index into `Flsave(1..MFREQ+1, 1..Lcurdm)`.
    #[inline]
    #[must_use]
    pub fn flsave_idx(l_1based: usize, saved_1based: usize) -> usize {
        (l_1based - 1) + (MFREQ + 1) * (saved_1based - 1)
    }

    /// Push a formatted diagnostic line to `diag_unit4` when `capture_diag` is set.
    #[inline]
    pub fn log_unit4(&mut self, msg: String) {
        if self.capture_diag {
            self.diag_unit4.push(msg);
        }
    }

    /// Push a formatted diagnostic line to `diag_unit40` when `capture_diag` is set.
    #[inline]
    pub fn log_unit40(&mut self, msg: String) {
        if self.capture_diag {
            self.diag_unit40.push(msg);
        }
    }
}

/// Shared Planck occupation statement function `BLACK(Lbl, Tpbl)` used by
/// `oparon.f:98`, `nthnew.f:122`, `traneq.f:102`, `eddi.f:144`,
/// `hcdfjrad.f:109`, and `hcdfnrad.f:105`.
#[inline]
#[must_use]
pub(crate) fn black_fn(
    state: &StradState,
    lbl_1based: usize,
    tpbl: f64,
) -> f64 {
    fblack_fn(state.freqmn[lbl_1based - 1], tpbl)
}

/// Shared frequency Planck occupation statement function `fblack(fr, Tpbl)`
/// (`eddi.f:146`). Uses `spyres_math::glibc::exp` to match MESA 26.4.1
/// `gfortran` `libm.so.6` at 0 ULP.
#[inline]
#[must_use]
pub(crate) fn fblack_fn(fr: f64, tpbl: f64) -> f64 {
    let e = spyres_math::glibc::exp(-(fr / tpbl));
    e / (1.0 - e)
}

/// Shared Planck temperature-derivative statement function `BLACKD(Lbl, Tpbl)`
/// used by `oparon.f:99`, `nthnew.f:123`, `traneq.f:103`, `eddi.f:145`,
/// `hcdfjrad.f:110`, and `hcdfnrad.f:106`.
#[inline]
#[must_use]
pub(crate) fn blackd_fn(
    state: &StradState,
    lbl_1based: usize,
    tpbl: f64,
) -> f64 {
    let x = state.freqmn[lbl_1based - 1] / tpbl;
    let e = spyres_math::glibc::exp(-x);
    let denom = 1.0 - e;
    x * e / (denom * denom)
}
