// SPDX-License-Identifier: GPL-3.0-or-later
//! ADIPLS oracle tap events, observers, diagnostic log records, and mutable
//! solver context structs (`"infrastructure, no upstream counterpart"`).

use crate::adipls_ofiles::{Cofile, UnitWrite};
use crate::adipls_rotation::Delta2State;
use crate::model::AmdlAa;
use crate::output::Csummm;
use crate::postproc::HandlerSaved;
use crate::rhs::{
    BcsDat, Cincnt, Cnrkbc, Cprcns, Csexpc, RhsDat, RotDat, SetbcsSaved,
    XlmultCache,
};
use crate::AdiplsError;

/// Intermediate oracle event matching `apply_adipls_taps.py` (`#171`).
#[derive(Debug, Clone, PartialEq)]
pub enum AdiplsTapEvent {
    /// Start of a per-model `adipls` call (`adipls.c.d.f`, label `10000`).
    Enter,
    /// Exit of `sigint` (`sigint.n.d.f:92`).
    Det {
        /// Squared dimensionless frequency $\sigma^2$.
        sig: f64,
        /// Matching determinant.
        det: f64,
        /// Scaled determinant residual `|det| / detnrm`.
        ddsol: f64,
        /// Radial order `iord`.
        iord: i32,
        /// Integration return code `icry`.
        icry: i32,
        /// 1-based fitting point index `nfit`.
        nfit: usize,
    },
    /// Normal exit of `mchsol` (`mchsol.n.d.f:146-148`).
    Match {
        /// Matching determinant / residual returned by `mchcff` or shooting.
        det: f64,
        /// Matched solution vector `y(1:ii, nfit)` at the fitting point.
        y_nfit: Vec<f64>,
    },
    /// Exit of `sigitc` (`adipls/adipack.c/adipls/sigitc.c.d.f:108`).
    Itc {
        /// Converged (or final) $\sigma^2$.
        sig: f64,
        /// Last relative step `|dsig / sig|`.
        ddsig: f64,
        /// Last normalized continuity residual `ddsol`.
        ddsol: f64,
        /// Fractional fitting radius `x(nfit)`.
        xfit1: f64,
        /// 1-based fitting point index `nfit`.
        nfit: usize,
        /// Mode radial order `iord`.
        iord: i32,
        /// Status code `icry`.
        icry: i32,
        /// Solution convergence flag `isolcv` (`1` converged, `-1` failed).
        isolcv: i32,
        /// Frequency convergence flag `isigcv` (`1` converged, `< 0` failed).
        isigcv: i32,
        /// Log status indicator `istatus`.
        istatus: i32,
    },
    /// Exit of `kiner` (`adipls/adipack.c/adipls/kiner.n.d.f:84`).
    Kiner {
        /// Spherical harmonic degree `el`.
        el: f64,
        /// Normalization squared displacement `ynorm`.
        ynorm: f64,
        /// Dimensionless kinetic energy integral `ekin`.
        ekin: f64,
    },
    /// Exit of `varfrq` (`adipls/adipack.c/adipls/varfrq.n.d.f:401`).
    Varfrq {
        /// Eigenvalue $\sigma^2$ passed into `varfrq`.
        sig: f64,
        /// Variational squared dimensionless frequency `sigv`.
        sigv: f64,
    },
}

impl AdiplsTapEvent {
    /// Return the upstream tag name (`ENTER`, `DET`, `MATCH`, `ITC`, `KINER`,
    /// `VARFRQ`).
    #[must_use]
    pub const fn tag(&self) -> &'static str {
        match self {
            Self::Enter => "ENTER",
            Self::Det { .. } => "DET",
            Self::Match { .. } => "MATCH",
            Self::Itc { .. } => "ITC",
            Self::Kiner { .. } => "KINER",
            Self::Varfrq { .. } => "VARFRQ",
        }
    }

    /// Convert payload to the exact `f64` sequence written by `a0trec`.
    #[must_use]
    pub fn to_values(&self) -> Vec<f64> {
        match self {
            Self::Enter => Vec::new(),
            Self::Det {
                sig,
                det,
                ddsol,
                iord,
                icry,
                nfit,
            } => vec![
                *sig,
                *det,
                *ddsol,
                f64::from(*iord),
                f64::from(*icry),
                f64::from(i32::try_from(*nfit).unwrap_or(i32::MAX)),
            ],
            Self::Match { det, y_nfit } => {
                let mut out = Vec::with_capacity(1 + y_nfit.len());
                out.push(*det);
                out.extend_from_slice(y_nfit);
                out
            }
            Self::Itc {
                sig,
                ddsig,
                ddsol,
                xfit1,
                nfit,
                iord,
                icry,
                isolcv,
                isigcv,
                istatus,
            } => vec![
                *sig,
                *ddsig,
                *ddsol,
                *xfit1,
                f64::from(i32::try_from(*nfit).unwrap_or(i32::MAX)),
                f64::from(*iord),
                f64::from(*icry),
                f64::from(*isolcv),
                f64::from(*isigcv),
                f64::from(*istatus),
            ],
            Self::Kiner { el, ynorm, ekin } => vec![*el, *ynorm, *ekin],
            Self::Varfrq { sig, sigv } => vec![*sig, *sigv],
        }
    }
}

/// Sink notified at intermediate ADIPLS tap points (`ENTER`, `DET`, `MATCH`,
/// `ITC`).
pub trait AdiplsTapObserver {
    /// Record one intermediate tap event.
    fn on_tap(&mut self, event: AdiplsTapEvent);
}

/// Zero-overhead no-op observer for production runs.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoopTapObserver;

impl AdiplsTapObserver for NoopTapObserver {
    #[inline]
    fn on_tap(&mut self, _event: AdiplsTapEvent) {}
}

/// In-memory tap collector for parity and regression testing.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TapRecorder {
    /// Captured events in exact execution order.
    pub events: Vec<AdiplsTapEvent>,
}

impl TapRecorder {
    /// Create an empty tap recorder.
    #[must_use]
    pub const fn new() -> Self {
        Self { events: Vec::new() }
    }
}

impl AdiplsTapObserver for TapRecorder {
    #[inline]
    fn on_tap(&mut self, event: AdiplsTapEvent) {
        self.events.push(event);
    }
}

/// Diagnostic log entry emitted by [`setlog`](crate::solve::setlog)
/// (`adipls/adipack.c/adipls/adipls.c.d.f:2095-2205`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdiStatusLogEntry {
    /// Convergence/diagnostic status code (`1..=9`).
    pub istatus: i32,
    /// Spherical harmonic degree `el`.
    pub el: f64,
    /// Radial order `iord`.
    pub iord: i32,
    /// Period in minutes (`per`).
    pub per_min: f64,
    /// Cyclic frequency in $\mu\mathrm{Hz}$ (`anu`).
    pub nu_uhz: f64,
    /// Dimensionless squared frequency `sig`.
    pub sig: f64,
    /// Relative change in `sig` (`ddsig`).
    pub ddsig: f64,
    /// Normalized eigenfunction discontinuity (`ddsol`).
    pub ddsol: f64,
    /// Active fitting radius `xfit1`.
    pub xfit1: f64,
    /// Original fitting radius `xfitst`.
    pub xfitst: f64,
    /// Orders of the two Richardson solutions (`iord1`; `istatus` 4, 5).
    pub iord1: i32,
    /// `iord2` (`istatus` 4, 5).
    pub iord2: i32,
    /// Relative eigenfunction difference `dsolrc` (`istatus` 4, 5).
    pub dsolrc: f64,
    /// Gravitational-potential correction `dsig1` (`istatus` 9).
    pub dsig1: f64,
    /// Gravitational-potential correction `dsig2` (`istatus` 9).
    pub dsig2: f64,
    /// Trial-mode order `iordtr` (`istatus` 7).
    pub iordtr: i32,
}

/// Persistent state for [`signw_pg`](crate::solve::signw_pg) (`nsig == 4`
/// mixed p/g-mode scan in `adipls/adipack.c/adipls/sigscn.c.d.f:443-480`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SignwPgState {
    pub(crate) beta: f64,
    pub(crate) gamma: f64,
    pub(crate) bsigc: f64,
}

/// Mode post-processing arguments passed across the Package A2a -> A2b
/// `sigout` boundary (`adipls/adipack.c/adipls/sigout.c.d.f:1-2`).
pub struct SigoutArgs<'a> {
    /// Dimensionless squared frequency $\sigma^2$.
    pub sig: f64,
    /// Fractional radius grid `x(1:nn)`.
    pub x: &'a [f64],
    /// Solution buffer `y(1:iy, 1:nn+1)`.
    pub y: &'a mut [f64],
    /// First dimension of `y` (`8`).
    pub iy: usize,
    /// Active ODE system order `ii` (`2` or `4`, `common/sysord/`).
    pub ii: usize,
    /// 1-based inner solution start index `nw1`.
    pub nw1: usize,
    /// 1-based inner boundary index `nibc`.
    pub nibc: usize,
    /// Number of mesh points `nn`.
    pub nn: usize,
    /// Number of solution points `nnw = nn - nw1 + 1`.
    pub nnw: usize,
    /// Integration method `mdintg`.
    pub mdintg: i32,
    /// 1-based evanescent transition index `nev1`.
    pub nev1: i64,
    /// 1-based fitting point index `nfit`.
    pub nfit: usize,
    /// Active surface boundary condition flag `istsb1`.
    pub istsb1: i32,
    /// Radial order `iord`.
    pub iord: i32,
    /// Eigenfunction convergence flag `isolcv`.
    pub isolcv: i32,
    /// Eigenfrequency convergence flag `isigcv`.
    pub isigcv: i32,
    /// Model structure matrix `aa`.
    pub aa: &'a AmdlAa,
    /// Equation parameters `rhs`.
    pub rhs: &'a RhsDat,
    /// Rotational state `rot`.
    pub rot: &'a RotDat,
    /// Mesh bookkeeping of the last `nrkint` call (`common/cnrkrh/`).
    pub nrkint: &'a crate::adipls_nrkint::NrkintState,
    /// Singular-surface coefficients `csexpc`.
    pub csexpc: &'a crate::rhs::Csexpc,
    /// Boundary-condition parameters `bcs`.
    pub bcs: &'a BcsDat,
    /// Integration controls `cincnt`.
    pub cincnt: &'a Cincnt,
    /// Precision parameters `cprcns`.
    pub cprcns: &'a Cprcns,
    /// Grand summary buffer `csummm`.
    pub csummm: &'a mut Csummm,
    /// Tap observer for `KINER` / `VARFRQ` instrumentation.
    pub observer: &'a mut dyn AdiplsTapObserver,
}

/// Arguments passed to [`SigoutHandler::modmod`] / [`crate::AdiplsSolver::with_modmod`]
/// when `imdmod != 0` (`adipls/adipack.c/adipls/adipls.c.d.f:1615-1618`).
pub struct ModmodArgs<'a> {
    /// Dimensionless radius mesh `x(1:nn)`.
    pub x: &'a mut Vec<f64>,
    /// Equilibrium structure matrix `aa(1:ivarmd, 1:nn)`.
    pub aa: &'a mut AmdlAa,
    /// Global model array `data(1:8)`.
    pub data: &'a mut [f64; 8],
    /// Number of mesh points `nn` (used to reset `nn0 = nn` afterwards).
    pub nn: &'a mut usize,
    /// Number of equilibrium variables `ivarmd`.
    pub ivarmd: usize,
    /// First dimension `iaa` of `aa` in ADIPLS.
    pub iaa: usize,
    /// Control selector `imdmod`.
    pub imdmod: i32,
}

/// Callback boundary invoked whenever [`sigscn`](crate::solve::sigscn) or
/// `adipls` finishes a mode and upstream calls `sigout` (Package A2b).
pub trait SigoutHandler {
    /// Modify the equilibrium model when `imdmod != 0` (`modmod`,
    /// `adipls/adipack.c/adipls/adipls.c.d.f:1615-1618`).
    ///
    /// # Errors
    /// Propagates any caller-reported model modification error.
    fn modmod(
        &mut self,
        _args: &mut ModmodArgs<'_>,
    ) -> Result<(), AdiplsError> {
        Ok(())
    }

    /// Borrow accumulated `common/cobs_param/` observations if kept by this
    /// handler (for `dump_obs` when `irotkr = 11` or `21`).
    fn obs_state(&self) -> Option<&crate::postproc::ObsStState> {
        None
    }

    /// Clear accumulated observations when a new model is loaded (`nobs_st = 0`,
    /// `adipls.c.d.f:1602`).
    fn reset_obs_state(&mut self) {}

    /// Process one solved (or scanned) mode.
    ///
    /// # Errors
    /// Propagates any post-processing error.
    fn on_sigout(
        &mut self,
        args: &mut SigoutArgs<'_>,
    ) -> Result<(), AdiplsError>;

    /// Receive the static `f3int` of `delta2`, which upstream keeps for the
    /// whole process (`delta2.d.f:21`, `#1320`). The solver calls this before
    /// each `adipls` call with the array the previous call left behind. A
    /// handler that never reaches `rotker` returns the state, and the solver
    /// keeps it. A handler that keeps the state returns `None` and must
    /// return it from [`take_delta2`](Self::take_delta2). There is no default
    /// body, so a wrapper cannot drop the state without saying so.
    ///
    /// Contract: while a call runs, the solver holds no copy of the state, so
    /// a panic in the call loses it (the solver continues from zeros), and
    /// calls on one solver must be serialised (no clone of the solver and no
    /// concurrent call during a run). Upstream has one process-wide `f3int`.
    fn install_delta2(&mut self, state: Delta2State) -> Option<Delta2State>;

    /// Hand back the `f3int` state after the call, for the next call. A
    /// handler that ignored [`install_delta2`](Self::install_delta2) returns
    /// `None`, and the solver keeps the state that call handed back.
    fn take_delta2(&mut self) -> Option<Delta2State>;

    /// Receive the `save`d state of the post-processing routines
    /// ([`HandlerSaved`]), which upstream keeps for the whole process. Same
    /// contract as [`install_delta2`](Self::install_delta2): a handler that
    /// does not keep the state returns it, and a handler that keeps it
    /// returns `None` and must return it from [`take_saved`](Self::take_saved).
    fn install_saved(&mut self, saved: HandlerSaved) -> Option<HandlerSaved>;

    /// Hand back the state after the call, for the next call. A handler that
    /// ignored [`install_saved`](Self::install_saved) returns `None`.
    fn take_saved(&mut self) -> Option<HandlerSaved>;

    /// Receive `common/cofile/` as the call's opens leave it
    /// (`adipls.c.d.f:1506-1522`), which `sigout` and `rotker` test with
    /// `nscfil` and `opnfil`. A handler that writes no unit records may
    /// ignore it.
    fn install_cofile(&mut self, cofile: &Cofile);

    /// Hand back the records written to Fortran units since the last call
    /// of this method, in statement order; the solver writes them before
    /// label 90 closes the units. A wrapper must forward this to the
    /// handler it wraps.
    fn take_unit_writes(&mut self) -> Vec<UnitWrite>;
}

/// Default no-op `sigout` handler used by Package A2a scan/solve tests.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoopSigoutHandler;

impl SigoutHandler for NoopSigoutHandler {
    #[inline]
    fn on_sigout(
        &mut self,
        _args: &mut SigoutArgs<'_>,
    ) -> Result<(), AdiplsError> {
        Ok(())
    }

    fn install_delta2(&mut self, state: Delta2State) -> Option<Delta2State> {
        Some(state)
    }

    fn take_delta2(&mut self) -> Option<Delta2State> {
        None
    }

    fn install_saved(&mut self, saved: HandlerSaved) -> Option<HandlerSaved> {
        Some(saved)
    }

    fn install_cofile(&mut self, _cofile: &Cofile) {}

    fn take_unit_writes(&mut self) -> Vec<UnitWrite> {
        Vec::new()
    }

    fn take_saved(&mut self) -> Option<HandlerSaved> {
        None
    }
}

/// Mutable per-call ADIPLS solver context bundled for passing across solve
/// routines without global common blocks.
pub struct SolverContext<'a> {
    /// Equation parameters (`common/rhsdat/`).
    pub rhs: &'a mut RhsDat,
    /// Rotational parameters (`common/rotdat/`).
    pub rot: &'a mut RotDat,
    /// Boundary condition parameters (`common/bcsdat/`).
    pub bcs: &'a mut BcsDat,
    /// Integration controls (`common/cincnt/`).
    pub cincnt: &'a mut Cincnt,
    /// Singular-surface expansion terms (`common/csexpc/`).
    pub csexpc: &'a mut Csexpc,
    /// NRKM boundary coefficients (`common/cnrkbc/`).
    pub cnrkbc: &'a mut Cnrkbc,
    /// Precision thresholds (`common/cprcns/`).
    pub cprcns: &'a Cprcns,
    /// Diagnostic boundary flag (`common/cdgsbr/`).
    pub kdgbcs: &'a mut i32,
    /// `save`d locals of `setbcs` (`setbcs.n.d.f:95`).
    pub setbcs_saved: &'a mut SetbcsSaved,
    /// Gravitational constant `cgrav` (`common/ccgrav/`).
    pub cgrav: f64,
    /// Saved state of `nrkint` (`common/cnrkrh/`, `save`).
    pub nrkint_state: &'a mut crate::adipls_nrkint::NrkintState,
    /// Saved locals of `sigsol`.
    pub sigsol_state: &'a mut crate::solve::SigsolState,
    /// Saved local of `order` (`irsor1`).
    pub order_state: &'a mut crate::solve::OrderState,
    /// Cached `xlmult` state.
    pub xlmult_cache: &'a mut XlmultCache,
    /// `signw_pg` state (`nsig == 4`).
    pub signw_pg_state: &'a mut SignwPgState,
    /// Grand summary buffer (`common/csumma/`).
    pub csummm: &'a mut Csummm,
    /// Target trial radial order `iordtr` (`common/cmdtst/`).
    pub iordtr: i32,
    /// Separate-solution print count `npout` (`common/coutpt/`), read by
    /// `mchsol` (`mchsol.n.d.f:49, 99`).
    pub npout: i32,
    /// Status log entries collected via [`setlog`](crate::solve::setlog).
    pub status_log: &'a mut Vec<AdiStatusLogEntry>,
}
