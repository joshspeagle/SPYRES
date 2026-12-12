// SPDX-License-Identifier: GPL-3.0-or-later
//! Safe Rust ports of MESA 26.4.1 ADIPLS top-level call driver (`adipls`,
//! `adipls/adipack.c/adipls/adipls.c.d.f:1-2094`) and parameter sync
//! (`res_adipar`, `adipls/adipack.c/adipls/res_adipar.c.d.f:1-91`)
//! (`#171`, Packages A2a and A2b).

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Mutex, PoisonError};

use spyres_const::PI;
use spyres_math::{f_sqrt_mesa, powi_f90};

use crate::adipls_misc::trnmod;
use crate::adipls_nrkint::NrkintState;
use crate::adipls_ofiles::{AdiplsIo, UnitForm, UnitStatus};
use crate::adipls_rdfrqr::FrqStream;
use crate::adipls_rotation::Delta2State;
use crate::adipls_signew::{signew_full, SignewCommon, SignewState};
use crate::controls::AdiplsControlState;
use crate::error::AdiplsError;
use crate::model::{AmdlAa, IVARMD};
use crate::output::{AdiModeStore, Csummm, ObsSt};
use crate::parser::AdiplsInput;
use crate::postproc::{DefaultSigoutHandler, HandlerSaved, SetssmOutput};
use crate::print::{self, fi, fr, fs};
use crate::rhs::{
    res_adimod, setups_adi, sp_radial_eps, AdiplsSetupState, BcsDat, Cincnt,
    Cnrkbc, Cprcns, Csexpc, RhsDat, RotDat, SetbcsSaved, XlmultCache,
};
use crate::solve::{signew, sigscn, sigsol, OrderState, SigsolState};
use crate::tap::{
    AdiStatusLogEntry, AdiplsTapEvent, AdiplsTapObserver, NoopTapObserver,
    SignwPgState, SigoutArgs, SigoutHandler, SolverContext,
};

#[path = "driver_echo.rs"]
mod echo;

/// Result returned by a single per-model [`AdiplsSolver::run_call`] invocation.
#[derive(Debug, Clone, PartialEq)]
pub struct AdiplsCallResult {
    /// Status code `ierr_param` (`0` on normal completion).
    pub ierr_param: i32,
    /// Number of mesh points `nn` in the solved model.
    pub nn: usize,
    /// 1-based inner solution index `nw1`.
    pub nw1: usize,
    /// 1-based inner boundary condition index `nibc`.
    pub nibc: usize,
    /// 1-based fitting point index `nfit` used.
    pub nfit: usize,
    /// Final status log entries emitted via [`setlog`](crate::solve::setlog).
    pub status_log: Vec<AdiStatusLogEntry>,
    /// Final grand summary buffer `csummm(1:50)`.
    pub csummm: Csummm,
    /// Observation mode flag `icobs_st` (`common/cobs_param/`).
    pub icobs_st: i32,
    /// Accumulated `obs_st(1:10, 1:nobs_st)` records populated by `setobs_st`.
    pub obs_st: Vec<ObsSt>,
    /// Short-summary records emitted by `setssm`.
    pub ssm_records: Vec<SetssmOutput>,
    /// Complete mode records collected via [`spcout_adi`](crate::output::spcout_adi).
    pub modes: AdiModeStore,
}

/// Trial-frequency datasets and the `save`d state of `signew` and `rdfrqr`
/// (`signew.n.d.f:68`, `rdfrqr.d.f`), which survive between `adipls` calls.
#[derive(Debug, Clone, Default)]
struct TrialData {
    /// Summary files by Fortran unit (`ids` of `signew`).
    streams: BTreeMap<i64, FrqStream>,
    /// Values `signew` keeps between calls.
    signew: SignewState,
    /// Order of the trial mode last selected (`iordtr` of `common/cmdtst/`,
    /// `signew.n.d.f:235,260`), which outlives an `adipls` call.
    iordtr: i64,
    /// Static `f3int` of `delta2` (`delta2.d.f:21`, `#1320`), carried from
    /// one `adipls` call to the next.
    delta2: Delta2State,
    /// `save`d state of the solver routines (see [`CallSaved`]).
    call: CallSaved,
    /// `save`d state of the post-processing routines, held for a handler that
    /// does not keep it.
    handler: HandlerSaved,
}

/// The `save`d (or common-block) state of the solver routines that outlives
/// an `adipls` call, each with its upstream declaration. A value one call
/// leaves is what the next call starts from.
#[derive(Debug, Clone, Default)]
struct CallSaved {
    /// `irsor1` of `order` (`order.d.f:64`).
    order: OrderState,
    /// Locals of `sigsol` (`sigsol.c.d.f:65`).
    sigsol: SigsolState,
    /// Locals and commons of `nrkint` (`nrkint.c.d.f:66-68`).
    nrkint: NrkintState,
    /// `beta`, `gamma`, `bsigc` of `signw_pg` (`sigscn.c.d.f:459`).
    signw_pg: SignwPgState,
    /// `xp`, `elp`, `axl`, `icxp` of `xlmult` (`xlmult.d.f:25-29`).
    xlmult: XlmultCache,
    /// `common/csexpc/`, set by `setbcs` only on some branches
    /// (`setbcs.n.d.f:82-84`).
    csexpc: Csexpc,
    /// `common/cnrkbc/` (`setbcs.n.d.f:80-81`).
    cnrkbc: Cnrkbc,
    /// Saved locals of `setbcs` (`setbcs.n.d.f:95`).
    setbcs: SetbcsSaved,
    /// `common/yyyyyy/ y(iy, .)` (`adipls.c.d.f:61`), zero at load.
    yyyyyy: Vec<f64>,
    /// Control values `adipls` changes during a call (see [`CtlSaved`]);
    /// `None` until the first call, which starts from the parsed input.
    ctl: Option<CtlSaved>,
}

/// Control values of `adipls` that the call itself changes. `adipls` has a
/// blanket `save` (`adipls.c.d.f:104`) and a call after the first skips the
/// parameter read (`:489`, `init_paramset`), so what one call leaves is what
/// the next starts from, apart from the values `res_adipar` restores from the
/// common blocks (`:1268-1273`, `res_adipar.c.d.f:66-89`):
/// - `itsord` reset to 0 when `|itrsig| < 2` (`:1305-1308`), `eps` raised to
///   `1.1*epsprc` (`:1315-1316`), `iriche` cleared for `mdintg` 2, 4, 5
///   (`:1322-1325`), `icow = 2` for a truncated or plane-parallel model
///   (`:1731-1736` region), and `iturpr` set by `res_adimod`
///   (`common/cincnt/`);
/// - the 2/4 toggle of `mdintg` (`:1741-1760` region);
/// - `nfmode = mod(nfmode, 10)` (`:1342-1343`), so `nfmod1` is 0 on every
///   call after the first;
/// - `ibotbc = 1` set by `setbcs` for radial modes of a truncated model
///   (`setbcs.n.d.f:155-157`, `common/bcsdat/`);
/// - the azimuthal order `em` (`common/rotdat/`).
#[derive(Debug, Clone)]
struct CtlSaved {
    cincnt: Cincnt,
    bcs: BcsDat,
    rot: RotDat,
    mdintg: i32,
    nfmode: i32,
}

impl CtlSaved {
    /// The values after the parameter read of the first call.
    fn from_input(input: &AdiplsInput) -> Self {
        Self {
            cincnt: Cincnt::from_input(input),
            bcs: BcsDat {
                fctsbc: input.int_ctrl.fctsbc,
                fcttbc: input.int_ctrl.fcttbc,
                istsbc: input.int_ctrl.istsbc,
                ibotbc: input.int_ctrl.ibotbc,
            },
            rot: RotDat {
                em: input.rot.em,
                irotsl: input.rot.irotsl,
                isprtp: 0,
                omgrtp: Vec::new(),
            },
            mdintg: input.int_ctrl.mdintg,
            nfmode: input.out.nfmode,
        }
    }
}

/// Fitting point reset after truncation (`adipls.c.d.f:1684-1690`):
/// `frfit=nfit/float(nn)` in single precision, then
/// `nfit=nw1-1+frfit*(nn+1-nw1)` evaluated in double and truncated once
/// toward zero. `nfit` is `-1` when no mesh point lies below `xfit`.
#[must_use]
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
pub fn reset_nfit_after_truncation(
    nfit: isize,
    nn: usize,
    nw1: usize,
) -> isize {
    let frfit = f64::from((nfit as f32) / (nn as f32));
    (f64::from(i32::try_from(nw1 - 1).unwrap_or(0))
        + frfit * f64::from(i32::try_from(nn + 1 - nw1).unwrap_or(0)))
        as isize
}

/// Pure-Rust reentrant ADIPLS solver driver initialized from parsed
/// `adipls.c.pruned.in` configuration.
#[derive(Debug)]
pub struct AdiplsSolver {
    input: AdiplsInput,
    setup: AdiplsSetupState,
    trial: Mutex<TrialData>,
    files: Mutex<AdiplsFiles>,
}

/// The file state of `adipls`: `common/cofile/` and the unit connections
/// ([`AdiplsIo`]), and the `save`d previous unit numbers `openfc` compares
/// with (`adipls.c.d.f:109-112`, all `-1` at load). Calls on one solver must
/// be serialised, as upstream has one process-wide file state.
#[derive(Debug)]
struct AdiplsFiles {
    io: AdiplsIo,
    /// An error of `ofiles` at the parameter call, returned by every call.
    ofiles_err: Option<String>,
    /// The records the parameter call printed, written to their units when
    /// the first call starts. They are held until then because the I/O
    /// directory is chosen after construction ([`AdiplsSolver::with_io_dir`]).
    setup_records: Vec<crate::adipls_ofiles::UnitWrite>,
    istdpp: i32,
    idsgsp: i32,
    idsssp: i32,
    idsefp: i32,
    idsrkp: i32,
    idsgkp: i32,
    /// `istdou` of `common/cstdio/` (`blstio`: 6).
    istdou: i32,
    /// `istdpr` of `common/cstdio/` (`blstio`: 6).
    istdpr: i32,
    /// `init` of `setlog` (`data init/1/`, `adipls.c.d.f:2133`).
    setlog_init: bool,
    /// `imldsp`, the model unit `readml` last opened (`data imldsp/-1/`,
    /// `adipls.c.d.f:109-112`).
    imldsp: i32,
}

impl AdiplsFiles {
    fn new(input: &AdiplsInput, dir: PathBuf) -> Self {
        Self::with_paramset(input, dir, 1)
    }

    /// The file state after `setups_adi` and the parameter-reading part of
    /// `adipls(i_paramset, ...)`: `1` for astero's setup call, `0` for the
    /// standalone program, which goes on to label 10000 in the same call.
    fn with_paramset(
        input: &AdiplsInput,
        dir: PathBuf,
        i_paramset: i32,
    ) -> Self {
        let mut io = AdiplsIo::new(dir);
        // `setups_adi`, then the parameter call, which runs `ofiles`
        // (`adipls.c.d.f:1065`) and leaves `istdpr` as the parameter input
        // set it (`:1177`). Astero makes this call with `istdou = istdpr =
        // 6` (`astero/private/adipls_support.f90:441-448`).
        let ((res, istdpr), setup_records) =
            print::with_print(ISTDPR_DEF, ISTDPR_DEF, || {
                let r = echo::parameter_call(input, &mut io.cofile, i_paramset);
                (r, print::istdpr())
            });
        let ofiles_err = res.err().map(|e| e.to_string());
        Self {
            io,
            ofiles_err,
            setup_records,
            istdpp: -1,
            idsgsp: -1,
            idsssp: -1,
            idsefp: -1,
            idsrkp: -1,
            idsgkp: -1,
            setlog_init: true,
            istdou: ISTDPR_DEF,
            istdpr,
            imldsp: -1,
        }
    }

    /// [`Self::new`] without the printed records of the parameter call.
    fn new_quiet(input: &AdiplsInput, dir: PathBuf) -> Self {
        let mut f = Self::new(input, dir);
        f.setup_records.clear();
        f
    }
}

/// Where the model of a call comes from: the `i_inout` argument of
/// `adipls` (`adipls.c.d.f:14-18, 1535-1575`).
enum ModelSource<'a> {
    /// `i_inout = 0`, the library call: the model arguments, set up by
    /// `res_adimod`.
    Args {
        x: &'a [f64],
        aa: &'a AmdlAa,
        data: [f64; 8],
    },
    /// `i_inout = 1` with `i_paramset = 0`, the standalone program
    /// `adipls.c.d.x`: `readml` on unit `imlds`. `next` is the line of
    /// standard input after the parameter set, `None` at end of file.
    File { next: Option<&'a str> },
}

impl ModelSource<'_> {
    /// Whether this is the standalone program (`i_paramset = 0`).
    const fn is_program(&self) -> bool {
        matches!(self, Self::File { .. })
    }

    /// `go to 6` of the standalone program and the end of file at label
    /// 85 (`adipls.c.d.f:1072-1098, 2013-2017`), returning `ierr_param`; a
    /// library call goes to label 90 with `ierr_param = 0` as before.
    fn label_6_again(&self, cntrd_raw: &str) -> Result<i32, AdiplsError> {
        match self {
            Self::Args { .. } => Ok(0),
            Self::File { next } => echo::label_6_again(cntrd_raw, *next),
        }
    }
}

/// `istdpr_def` of `common/cstdio_def/` (`adipls/adipack.c/gensr/blstio.f:21-22`).
const ISTDPR_DEF: i32 = 6;

impl Clone for AdiplsSolver {
    fn clone(&self) -> Self {
        Self {
            input: self.input.clone(),
            setup: self.setup,
            trial: Mutex::new(
                self.trial
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .clone(),
            ),
            // A clone starts from the parameter call's file state: unit
            // connections cannot be shared. It does not print the
            // parameter call again.
            files: Mutex::new(AdiplsFiles::new_quiet(
                &self.input,
                self.files
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .io
                    .units
                    .dir()
                    .to_path_buf(),
            )),
        }
    }
}

impl AdiplsSolver {
    /// [`signew`] for `itrsig = 1` and the scan steps, then record the
    /// `sign` it saved: upstream has one `save`d `sign` for all callers
    /// (`signew.n.d.f:68,97`), and a later trial-dataset call at
    /// `inomde == ninit` returns it (`:243-265`). The value is recorded
    /// before an error is returned, since upstream stores it before the
    /// window test. Calls on one solver must be serialised.
    fn signew_saving(
        &self,
        nsig: i32,
        sigp: f64,
        dfsig: f64,
        sgtrw1: f64,
        sgtrw2: f64,
        icry: &mut i32,
    ) -> Result<f64, AdiplsError> {
        let mut saved = None;
        let out = signew(nsig, sigp, dfsig, sgtrw1, sgtrw2, icry, &mut saved);
        self.note_sign(saved);
        out
    }

    /// `nfmode` as the next call sees it: the parsed value before the first
    /// call, then `mod(nfmode, 10)` (`adipls.c.d.f:1342-1343`).
    #[must_use]
    pub fn current_nfmode(&self) -> i32 {
        self.trial
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .call
            .ctl
            .as_ref()
            .map_or(self.input.out.nfmode, |c| c.nfmode)
    }

    /// Store the `sign` a [`signew`] call saved (if it saved one).
    fn note_sign(&self, saved: Option<f64>) {
        if let Some(v) = saved {
            self.trial
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .signew
                .sign = v;
        }
    }

    /// Construct a new [`AdiplsSolver`] from a parsed [`AdiplsInput`],
    /// matching `setups_adi` and the initial parameter-reading call to
    /// `adipls(1, ...)` (`adipls.c.d.f:493-1233`).
    #[must_use]
    ///
    /// Files are resolved against the process working directory, as
    /// upstream's are; see [`Self::with_io_dir`].
    pub fn new(input: AdiplsInput) -> Self {
        let files = Mutex::new(AdiplsFiles::new(&input, PathBuf::new()));
        Self {
            input,
            setup: setups_adi(),
            trial: Mutex::new(TrialData::default()),
            files,
        }
    }

    /// Resolve the files of `common/cofile/` and the implicit `fort.<unit>`
    /// files against `dir`, the working directory of the run (for astero,
    /// the case directory).
    #[must_use]
    pub fn with_io_dir(self, dir: PathBuf) -> Self {
        *self.files.lock().unwrap_or_else(PoisonError::into_inner) =
            AdiplsFiles::new(&self.input, dir);
        self
    }

    /// Resolve later opens against `dir` (an output directory chosen after the
    /// solver was built); units already connected keep their files.
    pub fn set_io_dir(&self, dir: PathBuf) {
        self.files
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .io
            .units
            .set_dir(dir);
    }

    /// `istdpr` handling at label 10000 (`adipls.c.d.f:1255-1262`) with
    /// `out_stat` `'ut'` for a library call (`i_paramset = 1`) and `'u'`
    /// for the standalone program (`i_paramset = 0`, `:1247-1253`).
    fn open_istdpr(&self, out_stat: &str) -> Result<(), AdiplsError> {
        let mut f = self.files.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(e) = &f.ofiles_err {
            return Err(AdiplsError::Solver {
                routine: "ofiles",
                message: e.clone(),
            });
        }
        let istdpr = self.input.out.istdpr;
        print::set_istdpr(istdpr);
        if istdpr != ISTDPR_DEF {
            print::wfmt(istdpr, "(//' Change istdpr to',i3)", &[fi(istdpr)])?;
            let nstdpr = f.io.cofile.stfile(istdpr);
            let mut idp = f.istdpp;
            f.io.openfc(istdpr, &mut idp, out_stat, "f")?;
            f.istdpp = idp;
            let Some(nstdpr) = nstdpr else {
                // `openfc` stops first for an unlisted unit.
                return Err(AdiplsError::Solver {
                    routine: "adipls",
                    message: format!("istdpr = {istdpr} not in common/cofile/"),
                });
            };
            print::wfmt(
                print::istdou(),
                "(/' Opening standard print on unit',i3,' file ',a40)",
                &[
                    fi(istdpr),
                    fs(&crate::adipls_ofiles::pad280(
                        &f.io.cofile.filess[nstdpr - 1],
                    )),
                ],
            )?;
        }
        Ok(())
    }

    /// Connect unit `unit` to `file` and make it `istdou` and `istdpr` of
    /// `common/cstdio/` for the next calls, as astero does before every
    /// call (`astero/private/adipls_support.f90:365-382`): `close(unit)`,
    /// then `open(unit=unit, file=file)` (status `unknown`, formatted).
    ///
    /// # Errors
    /// Returns the I/O errors of the open.
    pub fn connect_stdout(
        &self,
        unit: i32,
        file: &str,
    ) -> Result<(), AdiplsError> {
        let mut f = self.files.lock().unwrap_or_else(PoisonError::into_inner);
        f.io.units.close(unit)?;
        f.io.units.open(
            unit,
            file,
            UnitStatus::Unknown,
            UnitForm::Formatted,
        )?;
        f.istdou = unit;
        f.istdpr = unit;
        Ok(())
    }

    /// The records printed by `setups_adi` and the parameter call
    /// (`adipls.c.d.f:471-478, 1050-1233`) that have not yet been written,
    /// in statement order: all of them until the first call, which writes
    /// them, and none afterwards. Unit 6 records go to standard output.
    #[must_use]
    pub fn pending_parameter_call_records(
        &self,
    ) -> Vec<crate::adipls_ofiles::UnitWrite> {
        self.files
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .setup_records
            .clone()
    }

    /// Write the records of the parameter call once, before the first call.
    fn write_parameter_call_records(&self) -> Result<(), AdiplsError> {
        let mut f = self.files.lock().unwrap_or_else(PoisonError::into_inner);
        let recs = std::mem::take(&mut f.setup_records);
        f.io.write_all(&recs)
    }

    /// A later call of `srdist` (`adiajobs/sr/srdist.c.d.f`) on the units
    /// and `common/cstdio/` of this instance, as astero makes it between
    /// `connect_stdout` and the `adipls` call
    /// (`astero/private/adipls_support.f90:304-325, 365-382`). The records
    /// of the parameter call are written first, as upstream printed them at
    /// set-up. With `istdpr = 29`, `srdist` reconnects unit 29 to
    /// `ttt.redistrb.out` and closes it on return, so the next call's
    /// output goes to `fort.29`, as with gfortran.
    ///
    /// # Errors
    /// The errors of [`crate::srdist_with_units`].
    pub fn run_srdist(
        &self,
        st: &mut crate::SrdistState,
        a: &mut crate::SrdistArrays<'_>,
    ) -> Result<i32, AdiplsError> {
        self.write_parameter_call_records()?;
        let mut f = self.files.lock().unwrap_or_else(PoisonError::into_inner);
        let (ou, pr) = (f.istdou, f.istdpr);
        crate::srdist_with_units(st, a, &mut f.io.units, ou, pr)
    }

    /// `istdou` and `istdpr` of `common/cstdio/` for the next call.
    #[must_use]
    pub fn cstdio(&self) -> (i32, i32) {
        let f = self.files.lock().unwrap_or_else(PoisonError::into_inner);
        (f.istdou, f.istdpr)
    }

    /// The records `setlog` writes to unit `idslog` for the entries of this
    /// call (`adipls.c.d.f:2095-2205`). Unit `idslog` is written by nothing
    /// else during a call, so writing them when the call ends gives the
    /// file upstream writes.
    fn write_setlog(
        &self,
        entries: &[AdiStatusLogEntry],
        eps: f64,
        epssol: f64,
    ) -> Result<(), AdiplsError> {
        if entries.is_empty() {
            return Ok(());
        }
        let dsn = &self.input.dsn;
        let lg = dsn.idslog;
        let mut f = self.files.lock().unwrap_or_else(PoisonError::into_inner);
        if f.setlog_init {
            f.setlog_init = false;
            let imlds = self.input.mod_ctrl.imlds;
            let (Some(nm), Some(ng)) =
                (f.io.cofile.stfile(imlds), f.io.cofile.stfile(dsn.idsgsm))
            else {
                return Err(AdiplsError::Solver {
                    routine: "setlog",
                    message: "stfile returned nfst = -1 and setlog reads \
                              file(-1) (adipls.c.d.f:2137-2139, #169)"
                        .to_string(),
                });
            };
            let (fm, fg) = (
                crate::adipls_ofiles::pad280(&f.io.cofile.file[nm - 1]),
                crate::adipls_ofiles::pad280(&f.io.cofile.file[ng - 1]),
            );
            drop(f);
            print::wfmt(
                lg,
                "(' Model file:   ', a60/' Grand summary:', a60)",
                &[fs(&fm), fs(&fg)],
            )?;
        } else {
            drop(f);
        }
        for e in entries {
            echo::setlog_entry(lg, e, eps, epssol)?;
        }
        Ok(())
    }

    /// The opens of `adipls.c.d.f:1506-1522`: the status log and the
    /// unformatted output units with `out_stat`.
    fn open_outputs(
        &self,
        nfmode: i32,
        irotkr: i32,
        igm1kr: i32,
        out_stat: &str,
    ) -> Result<crate::adipls_ofiles::Cofile, AdiplsError> {
        let dsn = &self.input.dsn;
        let mut f = self.files.lock().unwrap_or_else(PoisonError::into_inner);
        if f.io.cofile.stfile(dsn.idslog).is_none() {
            print::wfmt(
                print::istdou(),
                "(//' Log in standard name: adipls-status.log')",
                &[],
            )?;
            f.io.units.open(
                dsn.idslog,
                "adipls-status.log",
                UnitStatus::Unknown,
                UnitForm::Formatted,
            )?;
        } else {
            f.io.openf(dsn.idslog, "u", "f")?;
        }
        print::wlist(dsn.idslog, &[fs("  ")])?;
        let mut p = f.idsgsp;
        f.io.openfc(dsn.idsgsm, &mut p, out_stat, "u")?;
        f.idsgsp = p;
        let mut p = f.idsssp;
        f.io.openfc(dsn.idsssm, &mut p, out_stat, "u")?;
        f.idsssp = p;
        if nfmode >= 1 {
            let mut p = f.idsefp;
            f.io.openfc(dsn.idsefn, &mut p, out_stat, "u")?;
            f.idsefp = p;
        }
        if irotkr >= 1 && dsn.idsrkr > 0 {
            let mut p = f.idsrkp;
            f.io.openfc(dsn.idsrkr, &mut p, out_stat, "u")?;
            f.idsrkp = p;
        }
        if igm1kr == 1 {
            let mut p = f.idsgkp;
            f.io.openfc(dsn.idsgkr, &mut p, out_stat, "u")?;
            f.idsgkp = p;
        }
        Ok(f.io.cofile.clone())
    }

    /// Write the records the call produced, in order.
    fn write_unit_records(
        &self,
        sigout: &mut impl SigoutHandler,
    ) -> Result<(), AdiplsError> {
        let writes = sigout.take_unit_writes();
        self.files
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .io
            .write_all(&writes)
    }

    /// The model input of the standalone program (`i_inout = 1`, first run,
    /// `adipls.c.d.f:1550-1575`): `readml` on unit `imlds`, opening the
    /// file as `readml` does (`readml.n.d.f:72-80`), then format 910 for a
    /// non-integral `xmod`. Returns the model and `xmod1`, which is
    /// `csummm(1)` (`adipls.c.d.f:40, 101, 1552-1554`) and which `readml`
    /// sets to the model number read when below one; `None` for
    /// `icryml = -1`, where upstream goes to label 6.
    ///
    /// # Errors
    /// [`AdiplsError::UnsupportedControl`] for `irotkr = 11` or `21`
    /// (`set_rotation` and the `obsrot_file` read, `:1567-1572`, are not
    /// ported to this path), and the errors of the file operations and of
    /// [`crate::adipls_readml::readml`].
    #[allow(clippy::too_many_lines)]
    fn readml_model(
        &self,
        ctl: &mut CtlSaved,
        irotkr: i32,
    ) -> Result<Option<(crate::rhs::ResAdimodOutput, f64)>, AdiplsError> {
        use crate::adipls_readml::{
            readml, AmdlStream, ReadmlArgs, ReadmlState,
        };
        let m = &self.input.mod_ctrl;
        let ids = m.imlds;
        let bytes = {
            let mut f =
                self.files.lock().unwrap_or_else(PoisonError::into_inner);
            if ids != f.imldsp {
                // `if(idsp.gt.0) close(idsp); call openf(ids,'o','u')`, the
                // header read, `close(ids); call openf(ids,'o','u')`.
                if f.imldsp > 0 {
                    let p = f.imldsp;
                    f.io.units.close(p)?;
                }
                f.io.openf(ids, "o", "u")?;
                f.io.units.close(ids)?;
                f.io.openf(ids, "o", "u")?;
                f.imldsp = ids;
            }
            let path =
                f.io.units
                    .connected_path(ids)
                    .map(std::path::Path::to_path_buf)
                    .ok_or_else(|| AdiplsError::Io {
                        path: None,
                        message: format!("model unit {ids} is not connected"),
                    })?;
            std::fs::read(&path).map_err(|e| AdiplsError::Io {
                path: Some(path.display().to_string()),
                message: e.to_string(),
            })?
        };
        let mut stream = AmdlStream::from_unformatted(&bytes)?;
        let nn_cap = stream.records.iter().map(|r| r.nn).max().unwrap_or(0);
        let mut st = ReadmlState {
            idsp: -1,
            ..ReadmlState::default()
        };
        let mut xmod1 = m.xmod;
        let mut data = [0.0_f64; 8];
        let mut x = vec![0.0_f64; nn_cap];
        let mut aa = vec![0.0_f64; crate::model::IAA_ARG * nn_cap];
        let mut nn = 0_usize;
        let out = readml(
            ReadmlArgs {
                ifind: m.ifind,
                ids: i64::from(ids),
                in_: i64::from(m.in_step),
                ia: crate::model::IAA_ARG,
                iriche: ctl.cincnt.iriche,
                nprmod: m.nprmod,
            },
            &mut xmod1,
            &mut st,
            &mut stream,
            &mut ctl.cincnt.iturpr,
            &mut data,
            &mut x,
            &mut aa,
            &mut nn,
        )?;
        if out.icry == -1 {
            return Ok(None);
        }
        if out.icry == 2 {
            print::ou_pr(
                // Format 910, `5(1h*)` written as the five characters.
                "(/1x,'*****',' xmod =',f10.5,' is non-integral.',' integer part used.')",
                &[fr(m.xmod)],
            )?;
        }
        if irotkr == 11 || irotkr == 21 {
            return Err(AdiplsError::UnsupportedControl {
                control: "irotkr",
                message: format!(
                    "irotkr = {irotkr} with a model read from file calls \
                     set_rotation and reads obsrot_file from standard input \
                     (adipls.c.d.f:1567-1572), which the port does not do"
                ),
            });
        }
        if out.nwmod == 0 {
            // `nwmod = 0` on the first run leaves no model (`:1577`).
            return Err(AdiplsError::Solver {
                routine: "adipls",
                message: "readml set no model on the first run (adipls.c.d.f:1554-1577)"
                    .to_string(),
            });
        }
        let mut amdl = AmdlAa::new_unset(nn);
        let row = |i: usize| -> Vec<f64> {
            (1..=nn)
                .map(|n| aa[(n - 1) * crate::model::IAA_ARG + i - 1])
                .collect()
        };
        for i in (1..=st.ivar).chain(std::iter::once(10)) {
            amdl.set_row(i, row(i))?;
        }
        x.truncate(nn);
        Ok(Some((
            crate::rhs::ResAdimodOutput {
                nn,
                iturpr: ctl.cincnt.iturpr,
                data,
                x,
                aa: amdl,
            },
            xmod1,
        )))
    }

    /// Label 90 (`adipls.c.d.f:2020-2042`): close the output units and
    /// `istdpr`. `istdou` is not a unit of this instance (astero connects it
    /// to its own `adipls.stdout`, `astero/private/adipls_support.f90:376-382`),
    /// so `istdou /= istdpr` holds for every `istdpr` of the input.
    fn label_90(
        &self,
        sigout: &mut impl SigoutHandler,
    ) -> Result<(), AdiplsError> {
        self.write_unit_records(sigout)?;
        let dsn = &self.input.dsn;
        let mut f = self.files.lock().unwrap_or_else(PoisonError::into_inner);
        f.io.units.close(dsn.idsgsm)?;
        f.io.units.close(dsn.idsssm)?;
        if f.idsefp > 0 {
            f.io.units.close(dsn.idsefn)?;
        }
        if f.idsrkp > 0 {
            f.io.units.close(dsn.idsrkr)?;
        }
        if f.idsgkp > 0 {
            f.io.units.close(dsn.idsgkr)?;
        }
        let (ou, pr) = (print::istdou(), print::istdpr());
        if pr > 0 && ou != pr {
            print::wfmt(
                pr,
                "(//' Exiting adipls'/' --------------------------------------------------'/)",
                &[],
            )?;
        }
        print::wfmt(
            ou,
            "(//' Exiting adipls'/' --------------------------------------------------')",
            &[],
        )?;
        if pr != ISTDPR_DEF {
            f.io.units.close(pr)?;
        }
        f.io.units.sync()
    }

    /// Provide the trial-frequency summary file that upstream reads from
    /// Fortran unit `ids` when `|itrsig| >= 2` (`itrds`, `signew.n.d.f`).
    #[must_use]
    pub fn with_trial_stream(self, ids: i64, stream: FrqStream) -> Self {
        self.trial
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .streams
            .insert(ids, stream);
        self
    }

    /// Return the workspace setup constants initialized by `setups_adi`.
    #[must_use]
    pub const fn setup(&self) -> AdiplsSetupState {
        self.setup
    }

    /// Borrow the base parsed `adipls.c.pruned.in` configuration.
    #[must_use]
    pub const fn input(&self) -> &AdiplsInput {
        &self.input
    }

    /// Run one per-model `adipls` scan/solve and post-processing call,
    /// returning complete `ModeRecord`, `ObsSt`, `Ssummm`, and `Csummm`
    /// outputs.
    ///
    /// # Errors
    /// Propagates any [`AdiplsError`] from model validation, `#479` unset row
    /// reads, unsupported controls, post-processing, or solver failures.
    pub fn run_call(
        &self,
        controls: &AdiplsControlState,
        x_arg: &[f64],
        aa_arg: &AmdlAa,
        data_arg: [f64; 8],
    ) -> Result<AdiplsCallResult, AdiplsError> {
        let mut obs = NoopTapObserver;
        self.run_call_with_observer(controls, x_arg, aa_arg, data_arg, &mut obs)
    }

    /// Run one per-model `adipls` scan/solve and post-processing call with a
    /// tap observer (`ENTER`, `DET`, `MATCH`, `ITC`, `KINER`, `VARFRQ`).
    ///
    /// # Errors
    /// Propagates any [`AdiplsError`] from model validation, `#479` unset row
    /// reads, unsupported controls, post-processing, or solver failures.
    pub fn run_call_with_observer(
        &self,
        controls: &AdiplsControlState,
        x_arg: &[f64],
        aa_arg: &AmdlAa,
        data_arg: [f64; 8],
        observer: &mut impl AdiplsTapObserver,
    ) -> Result<AdiplsCallResult, AdiplsError> {
        let mut sigout = self.sigout_handler(controls);
        let mut res = self.run_call_with_hooks(
            controls,
            x_arg,
            aa_arg,
            data_arg,
            observer,
            &mut sigout,
        )?;
        res.icobs_st = sigout.state.obs_state.icobs_st;
        res.obs_st = sigout.state.obs_state.records;
        res.ssm_records = sigout.state.ssm_records;
        res.modes = sigout.state.mode_store;
        Ok(res)
    }

    /// The `sigout` handler of a call, with `nfmscn` of
    /// `adipls.c.d.f:1340-1352` as the call will set it.
    fn sigout_handler(
        &self,
        controls: &AdiplsControlState,
    ) -> DefaultSigoutHandler {
        let mut itrsig = controls.cadi_param.itrsig;
        let iscan = controls.cadi_param.iscan;
        if iscan > 1 && itrsig > 1 {
            itrsig = 1;
        }
        let nfmode_now = self.current_nfmode();
        let nfmod1 = nfmode_now / 10;
        let nfmode_lo = nfmode_now % 10;
        let nfmscn = i32::from(
            (iscan > 1 && itrsig != 1 && nfmode_lo > 0)
                || (self.input.int_ctrl.itmax == 0 && nfmod1 == 1),
        );
        DefaultSigoutHandler::new(
            &self.input,
            // `common/coutpt/ irotkr` restored by `res_adipar(2, ...)` to the
            // parameter-file value on every call (`adipls.c.d.f:1266-1273`,
            // `res_adipar.c.d.f:88`), replacing what astero set (#750).
            controls.cadi_param.irotkr,
            controls.coutpt.nprtkr,
            controls.coutpt.igm1kr,
            controls.coutpt.npgmkr,
            nfmscn,
            self.setup.nobs_stmx,
        )
    }

    /// Run one per-model `adipls` scan/solve call with custom
    /// [`AdiplsTapObserver`] and [`SigoutHandler`] hooks.
    ///
    /// Mirrors `adipls(1, ierr_param, 0, x_arg, aa_arg, data_arg, nn_arg,
    /// ivarmd, iaa_arg)` starting at label `10000` (`adipls.c.d.f:1240-2042`).
    ///
    /// # Errors
    /// Propagates any [`AdiplsError`] from model setup, `#479` unset row reads,
    /// unsupported controls (`#147`), or solver execution.
    pub fn run_call_with_hooks(
        &self,
        controls: &AdiplsControlState,
        x_arg: &[f64],
        aa_arg: &AmdlAa,
        data_arg: [f64; 8],
        observer: &mut impl AdiplsTapObserver,
        sigout: &mut impl SigoutHandler,
    ) -> Result<AdiplsCallResult, AdiplsError> {
        let src = ModelSource::Args {
            x: x_arg,
            aa: aa_arg,
            data: data_arg,
        };
        self.run_with_source(controls, &src, observer, sigout)
    }

    /// The call of [`Self::run_call_with_hooks`] with the model from `src`.
    fn run_with_source(
        &self,
        controls: &AdiplsControlState,
        src: &ModelSource<'_>,
        observer: &mut impl AdiplsTapObserver,
        sigout: &mut impl SigoutHandler,
    ) -> Result<AdiplsCallResult, AdiplsError> {
        self.write_parameter_call_records()?;
        let (ou, pr) = self.cstdio();
        let ((out, pr_after), rest) = print::with_print(ou, pr, || {
            let out = self.run_call_hooked(controls, src, observer, sigout);
            (out, print::istdpr())
        });
        // The records printed after the last unit operation, and `istdpr`
        // as the call leaves it in `common/cstdio/`.
        let mut f = self.files.lock().unwrap_or_else(PoisonError::into_inner);
        f.istdpr = pr_after;
        let written = f.io.write_all(&rest);
        drop(f);
        let res = out?;
        written?;
        Ok(res)
    }

    fn run_call_hooked(
        &self,
        controls: &AdiplsControlState,
        src: &ModelSource<'_>,
        observer: &mut impl AdiplsTapObserver,
        sigout: &mut impl SigoutHandler,
    ) -> Result<AdiplsCallResult, AdiplsError> {
        // `delta2`'s `f3int` is static, so each call starts from what the
        // previous call on this solver left (`delta2.d.f:21`, `#1320`). The
        // mutex is not held during the call because `note_sign` locks it.
        let f3 = std::mem::take(
            &mut self
                .trial
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .delta2,
        );
        if let Some(unused) = sigout.install_delta2(f3) {
            self.trial
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .delta2 = unused;
        }
        // The same holds for the solver routines' `save`d state and for the
        // post-processing state (`HandlerSaved`).
        let mut call_saved = std::mem::take(
            &mut self
                .trial
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .call,
        );
        let handler_saved = std::mem::take(
            &mut self
                .trial
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .handler,
        );
        if let Some(unused) = sigout.install_saved(handler_saved) {
            self.trial
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .handler = unused;
        }
        let out = self.run_call_inner(
            controls,
            src,
            observer,
            sigout,
            &mut call_saved,
        );
        if out.is_err() {
            // Upstream stops here; the records already written stay on disk.
            let _ = self.write_unit_records(sigout);
        }
        self.trial
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .call = call_saved;
        if let Some(saved) = sigout.take_saved() {
            self.trial
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .handler = saved;
        }
        if let Some(f3) = sigout.take_delta2() {
            self.trial
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .delta2 = f3;
        }
        out
    }

    /// One `adipls` call. The control values the call changes outlive it
    /// ([`CtlSaved`]), also when it ends in an error.
    #[allow(clippy::too_many_arguments)]
    fn run_call_inner(
        &self,
        controls: &AdiplsControlState,
        src: &ModelSource<'_>,
        observer: &mut impl AdiplsTapObserver,
        sigout: &mut impl SigoutHandler,
        saved: &mut CallSaved,
    ) -> Result<AdiplsCallResult, AdiplsError> {
        let mut ctl = saved
            .ctl
            .take()
            .unwrap_or_else(|| CtlSaved::from_input(&self.input));
        let out = self
            .run_call_body(controls, src, observer, sigout, saved, &mut ctl);
        saved.ctl = Some(ctl);
        out
    }

    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        clippy::similar_names,
        clippy::float_cmp,
        clippy::cast_precision_loss
    )]
    fn run_call_body(
        &self,
        controls: &AdiplsControlState,
        src: &ModelSource<'_>,
        observer: &mut impl AdiplsTapObserver,
        sigout: &mut impl SigoutHandler,
        saved: &mut CallSaved,
        ctl: &mut CtlSaved,
    ) -> Result<AdiplsCallResult, AdiplsError> {
        observer.on_tap(AdiplsTapEvent::Enter);
        // The standalone program's `i_paramset = 0` reaches label 10000 in
        // the call that read the parameters (`adipls.c.d.f:1215, 1240`):
        // no new entry banner, `out_stat = 'u'` (`:1247-1250`) and no
        // `res_adipar(2, ...)` (`:1266`).
        let program = src.is_program();
        let out_stat = if program { "u" } else { "ut" };
        if !program {
            echo::entering(1)?;
        }
        self.open_istdpr(out_stat)?;
        if !program {
            echo::res_adipar(2)?;
        }

        let cprcns = Cprcns::default();
        let mut rhs = RhsDat {
            alb: self.input.int_ctrl.alb,
            ..RhsDat::default()
        };

        let cgrav = self.input.cst.cgrav;
        let nsem = self.input.rot.nsem;
        let ems1 = self.input.rot.ems1;
        let dems = self.input.rot.dems;

        // `res_adipar(2, ...)` (`adipls.c.d.f:1268-1273`, `res_adipar.c.d.f:66-89`);
        // its `irotkr` restore reaches `sigout` through the handler built
        // in `run_call_with_observer` (#750).
        let mut el = controls.cadr_param.el;
        let els1 = controls.cadr_param.els1;
        let dels = controls.cadr_param.dels;
        let dfsig1 = controls.cadr_param.dfsig1;
        let dfsig2 = controls.cadr_param.dfsig2;
        let sig1 = controls.cadr_param.sig1;
        let sig2 = controls.cadr_param.sig2;
        let dfsig = controls.cadr_param.dfsig;
        let eltrw1 = controls.cadr_param.eltrw1;
        let eltrw2 = controls.cadr_param.eltrw2;
        let mut iordtr = self
            .trial
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iordtr;
        let sgtrw1 = controls.cadr_param.sgtrw1;
        let sgtrw2 = controls.cadr_param.sgtrw2;

        let mut nsel = controls.cadi_param.nsel;
        let nsig1 = controls.cadi_param.nsig1;
        let nsig2 = controls.cadi_param.nsig2;
        let mut itrsig = controls.cadi_param.itrsig;
        let mut nsig = controls.cadi_param.nsig;
        let istsig = controls.cadi_param.istsig;
        ctl.cincnt.inomd1 = controls.cadi_param.inomd1;
        let mut iscan = controls.cadi_param.iscan;

        // Parameter consistency adjustments (`adipls.c.d.f:1278-1328`).
        if iscan > 1 {
            if itrsig > 1 {
                echo::warn_pr_ou(
                    "(/' **** Warning. For iscan =',i5,' itrsig was reset from',i5,' to 1')",
                    &[fi(iscan), fi(itrsig)],
                )?;
                itrsig = 1;
            }
            if istsig > 1 {
                echo::warn_pr_ou(
                    "(/' For iscan =',i5,' setting frequency limits for scan with istsig =',i5)",
                    &[fi(iscan), fi(istsig)],
                )?;
            }
        }
        if istsig > 1 && itrsig % 2 == 0 && nsel > 1 && iscan <= 0 {
            echo::warn_pr_ou(
                "(/' **** Warning. For istsig =',i5,' itrsig = ',i2,' nsel reset from ',i5,' to 0')",
                &[fi(istsig), fi(itrsig), fi(nsel)],
            )?;
            nsel = 0;
        }
        if istsig > 1 && itrsig == 0 && iscan <= 0 {
            echo::warn_pr_ou(
                "(/' **** Error. istsig =',i5,' not allowed with itrsig = 0'/'      Case skipped.')",
                &[fi(istsig)],
            )?;
            // `adipls.c.d.f:1297-1305`: after format 112, `i_paramset > 0`
            // (every library call) goes to label 90, which closes the output
            // units and returns with `ierr_param` unchanged and no mode
            // computed (`:2022-2042`). The standalone program's
            // `i_paramset = 0` goes to label 6 for the next parameter set.
            let ierr_param = src.label_6_again(&self.input.cntrd_raw)?;
            self.label_90(sigout)?;
            return Ok(AdiplsCallResult {
                ierr_param,
                nn: 0,
                nw1: 0,
                nibc: 0,
                nfit: 0,
                status_log: Vec::new(),
                csummm: Csummm::zeroed(),
                icobs_st: 0,
                obs_st: Vec::new(),
                ssm_records: Vec::new(),
                modes: AdiModeStore::new(),
            });
        }
        if ctl.cincnt.itsord == 1 && itrsig.abs() < 2 {
            echo::warn_pr_ou(
                "(/' **** Warning. For itrsig = ',i2,' itsord = 1 not allowed'/'      itsord reset to 0')",
                &[fi(itrsig)],
            )?;
            ctl.cincnt.itsord = 0;
        }
        if ctl.cincnt.eps <= cprcns.epsprc {
            ctl.cincnt.eps = 1.1_f64 * cprcns.epsprc;
            // `adipls.c.d.f:1316-1318`: the tests are as upstream wrote
            // them (`istdpr > 0` guards the `istdou` write).
            let f120 = "(//' **** Warning. eps has been reset to',1pe13.5)";
            if print::istdpr() > 0 {
                print::wfmt(print::istdou(), f120, &[fr(ctl.cincnt.eps)])?;
            }
            if print::istdou() != print::istdpr() {
                print::wfmt(print::istdpr(), f120, &[fr(ctl.cincnt.eps)])?;
            }
        }
        if (ctl.mdintg == 2 || ctl.mdintg == 4 || ctl.mdintg == 5)
            && ctl.cincnt.iriche == 1
        {
            ctl.cincnt.iriche = 0;
            echo::ou_then_pr(
                "(//' ***** error. Richardson extrapolation not allowed',' for mdintg = 2 or 4'/'              iriche reset to 0')",
                &[],
            )?;
        }
        echo::res_adipar(1)?;

        let nfmod1 = ctl.nfmode / 10;
        ctl.nfmode %= 10;
        let nfmscn = i32::from(
            (iscan > 1 && itrsig != 1 && ctl.nfmode > 0)
                || (ctl.cincnt.itmax == 0 && nfmod1 == 1),
        );
        if nfmscn == 1 {
            echo::ou_then_pr("(/' Output eigenfunctions during scan'/)", &[])?;
        }
        echo::write_exec(&echo::Echo {
            input: &self.input,
            controls,
            ctl,
            el,
            nsel,
            itrsig,
            iscan,
            nsig,
        })?;

        let itrsga = itrsig.abs();
        ctl.cincnt.fsig0 = ctl.cincnt.fsig;

        // Status log and output units (`adipls.c.d.f:1506-1522`), with the
        // `irotkr` `res_adipar(2, ...)` restored (#750).
        let cofile = self.open_outputs(
            ctl.nfmode,
            controls.cadi_param.irotkr,
            controls.coutpt.igm1kr,
            out_stat,
        )?;
        sigout.install_cofile(&cofile);
        // `nwmod=0` (`adipls.c.d.f:1531-1533`).
        if print::istdpr() > 0 {
            print::wlist(print::istdpr(), &[fs("set nwmod no. 1 to"), fi(0)])?;
        }

        // `xmod1`, `csummm(1)`: zero (`call zero(csummm,50)`, `:493`) unless
        // `readml` sets it.
        let mut xmod1 = 0.0_f64;
        let mod_out = match src {
            // `i_inout == 0`: reset input model via `res_adimod` (`adipls.c.d.f:1538-1546`).
            ModelSource::Args {
                x: x_arg,
                aa: aa_arg,
                data: data_arg,
            } => res_adimod(
                x_arg,
                aa_arg,
                *data_arg,
                x_arg.len(),
                IVARMD,
                self.input.mod_ctrl.in_step,
                ctl.cincnt.iriche,
                &mut ctl.cincnt.iturpr,
                ctl.rot.isprtp,
                &mut ctl.rot.omgrtp,
            )?,
            // `i_inout > 0` on the first run: `readml` (`:1550-1575`).
            ModelSource::File { .. } => {
                let Some((m, xm)) =
                    self.readml_model(ctl, controls.cadi_param.irotkr)?
                else {
                    // `icryml = -1`: `go to 6` (`:1559-1560`).
                    let ierr_param =
                        src.label_6_again(&self.input.cntrd_raw)?;
                    self.label_90(sigout)?;
                    return Ok(AdiplsCallResult {
                        ierr_param,
                        nn: 0,
                        nw1: 0,
                        nibc: 0,
                        nfit: 0,
                        status_log: Vec::new(),
                        csummm: Csummm::zeroed(),
                        icobs_st: 0,
                        obs_st: Vec::new(),
                        ssm_records: Vec::new(),
                        modes: AdiModeStore::new(),
                    });
                };
                xmod1 = xm;
                m
            }
        };
        ctl.cincnt.iturpr = mod_out.iturpr;
        let x = mod_out.x;
        let aa = mod_out.aa;
        rhs.data = mod_out.data;
        let nn0 = mod_out.nn;

        rhs.perfac = (PI / 30.0_f64)
            * f_sqrt_mesa(powi_f90(rhs.data[1], 3) / (rhs.data[0] * cgrav));

        // Model truncation (`adipls.c.d.f:1622-1651`).
        let nn0_i32 = i32::try_from(nn0).map_err(|_| {
            AdiplsError::ConversionOverflow {
                field: "nn0",
                value: f64::from(u32::try_from(nn0).unwrap_or(u32::MAX)),
            }
        })?;
        let (nw1, nibc, fulmod, xtrnc1, nn, ntrnct) =
            if self.input.mod_ctrl.xtrnct > 0.0_f64
                || self.input.mod_ctrl.ntrnsf >= 1
            {
                let t = trnmod(
                    &x,
                    nn0_i32,
                    self.input.mod_ctrl.xtrnct,
                    self.input.mod_ctrl.ntrnsf,
                    rhs.data[6],
                    ctl.cincnt.iriche,
                    nn0_i32,
                );
                let idx = |field: &'static str, v: i32| {
                    usize::try_from(v).map_err(|_| {
                        AdiplsError::ConversionOverflow {
                            field,
                            value: f64::from(v),
                        }
                    })
                };
                (
                    idx("nw1", t.nw1)?,
                    idx("nibc", t.nibc)?,
                    t.fulmod,
                    t.xtrnc1,
                    idx("nn", t.nn)?,
                    t.ntrnct,
                )
            } else if x[0] == 0.0_f64 {
                (1_usize, 2_usize, true, 0.0_f64, nn0, 0)
            } else {
                (1_usize, 1_usize, false, x[0], nn0, 0)
            };
        if nn == 0 {
            // `aa(2, nn)` and `aa(5, nn)` are read at nn = 0
            // (`adipls.c.d.f:1658-1659`), before any degree is chosen
            // (#1483).
            return Err(AdiplsError::InvalidModel {
                message: format!(
                    "adipls with nn={nn} reads outside the model \
                     (adipls.c.d.f:1658-1659, #1483)"
                ),
            });
        }
        let nnw = nn - nw1 + 1;

        let mut csummm = Csummm::zeroed();
        csummm.set_f64(1, xmod1)?;
        csummm.set_f64(10, aa.get(2, nn - 1)?)?;
        csummm.set_f64(11, aa.get(5, nn - 1)?)?;
        csummm.set_f64(12, xtrnc1)?;
        let mut ics = csummm.icsumm();
        ics[0] = self.input.mod_ctrl.in_step;
        ics[1] = i32::try_from(nnw).unwrap_or(i32::MAX);
        csummm.set_icsumm(ics);

        // Fitting point (`adipls.c.d.f:1669-1696`).
        let mut nfit_isize = if ctl.cincnt.xfit == -1.0_f64 {
            isize::try_from(nn).unwrap_or(1)
        } else {
            let mut nf = -1_isize;
            for (idx, &xn) in x.iter().take(nn).enumerate() {
                if xn < ctl.cincnt.xfit {
                    nf = isize::try_from(idx + 1).unwrap_or(-1);
                }
            }
            nf
        };

        if nfit_isize <= isize::try_from(nibc).unwrap_or(1) && ctl.mdintg != 3 {
            nfit_isize = reset_nfit_after_truncation(nfit_isize, nn, nw1);
            echo::ou_then_pr(
                "(//'  model truncated at n =',i5,'  nfit reset to',i5)",
                &[
                    fi(ntrnct),
                    fi(i32::try_from(nfit_isize).unwrap_or(i32::MIN)),
                ],
            )?;
        }
        if nfit_isize < 1 || usize::try_from(nfit_isize).is_err() {
            // `xfit1=x(nfit)` (adipls.c.d.f:1696) reads `x(nfit)` with
            // `nfit < 1`; undefined upstream (deferred issue #1464).
            return Err(AdiplsError::InvalidModel {
                message: format!(
                    "adipls could not place fitting point nfit={nfit_isize} for xfit={} (x(nfit) is outside the model; deferred issue #1464)",
                    ctl.cincnt.xfit
                ),
            });
        }
        let mut nfit = usize::try_from(nfit_isize).unwrap_or(1);

        let (mut sigs1, mut sigs2) = if iscan > 1 {
            if istsig <= 1 {
                (sig1, sig2)
            } else {
                let sigfct = 4.0e-6_f64 * (PI * PI) * powi_f90(rhs.data[1], 3)
                    / (rhs.data[0] * cgrav);
                (sigfct * (sig1 * sig1), sigfct * (sig2 * sig2))
            }
        } else {
            (0.0_f64, 0.0_f64)
        };

        let iy = 8_usize;
        let CallSaved {
            order: order_state,
            sigsol: sigsol_state,
            nrkint: nrkint_state,
            signw_pg: signw_pg_state,
            xlmult: xlmult_cache,
            csexpc,
            cnrkbc,
            setbcs: setbcs_saved,
            yyyyyy,
            ctl: _,
        } = saved;
        // `y` is `common/yyyyyy/` (`adipls.c.d.f:61`): zero at load, and every
        // value a mode leaves stays for later modes and calls (for example
        // `y(8,.)` of a radial mode, which `sigout` does not set,
        // `sigout.c.d.f:145-150`).
        let ylen = iy * (nn + 2);
        if yyyyyy.len() < ylen {
            yyyyyy.resize(ylen, 0.0_f64);
        }
        let y: &mut [f64] = &mut yyyyyy[..ylen];
        let mut kdgbcs = 0_i32;
        let mut status_log = Vec::new();
        #[allow(clippy::cast_possible_wrap)]
        let mut nev1 = nibc as i64;
        let mut icry = 0_i32;

        let mut nel = nsel;
        if nsel >= 1 {
            el = els1;
            nel = 1;
        }

        // Outer degree loop (`20` in `adipls.c.d.f:1723-2008`).
        loop {
            let radial = el <= sp_radial_eps();
            let idg930 = radial && ctl.cincnt.xfit == -1.0_f64;
            if radial && ctl.cincnt.xfit == -1.0_f64 {
                #[allow(
                    clippy::cast_possible_truncation,
                    clippy::cast_precision_loss,
                    clippy::cast_sign_loss
                )]
                {
                    nfit = (0.5_f32 * (nn as f32)) as usize;
                }
            }
            if (nfit.cast_signed() - nibc.cast_signed()).rem_euclid(2) != 0
                && ctl.cincnt.iriche == 1
            {
                if nfit >= nn {
                    // `nfit=nfit+1` (adipls.c.d.f:1742) then `xfit1=x(nfit)`
                    // (:1745) reads `x(nn+1)`: inside `common /xarra/
                    // x(nnmax)` (setups_adi.c.d.f:26) but past this model,
                    // so zero or an earlier model's mesh (the recycled
                    // memory class, #796). No case depends on it, so it is
                    // an explicit error (deferred issue #1464).
                    return Err(AdiplsError::InvalidModel {
                        message: format!(
                            "adipls fitting point nfit={nfit} exceeds mesh nn={nn} after Richardson parity shift (x(nfit) is past the model, upstream reads unset or recycled memory; deferred issue #1464)"
                        ),
                    });
                }
                nfit += 1;
            }
            if nfit == 0 {
                // `nfit = 0.5*nn` truncates to 0 for nn = 1 (`:1736`), the
                // parity shift at `:1741` needs `iriche = 1`, and `:1745`
                // then reads `xfit1 = x(0)`, before `common /xarra/ x(1)`:
                // undefined upstream (#1483).
                return Err(AdiplsError::InvalidModel {
                    message: String::from(
                        "adipls fitting point nfit=0 reads x(0) (adipls.c.d.f:1736,1745, #1483)",
                    ),
                });
            }
            let xfit1 = x[nfit - 1];
            csummm.set_f64(14, xfit1)?;

            let nonrad = !radial || nsel > 1;
            let mut idg924 = false;
            if (ctl.cincnt.iplneq == 1 || (nonrad && !fulmod))
                && ctl.cincnt.icow != 2
                && ctl.cincnt.icow != 3
            {
                ctl.cincnt.icow = 2;
                idg924 = true;
            }
            let (mut idg926, mut idg928) = (false, false);
            if ctl.mdintg == 2 && !radial && ctl.cincnt.icow != 2 {
                ctl.mdintg = 4;
                idg926 = true;
            } else if ctl.mdintg == 4 && (radial || ctl.cincnt.icow == 2) {
                ctl.mdintg = 2;
                idg928 = true;
            }
            let idg = [idg924, idg926, idg928, idg930];

            if radial && ctl.cincnt.iplneq == 1 {
                echo::ou_then_pr(
                    "(//' ***** error. programme cannot solve radial',' equations in plane-parallel case')",
                    &[],
                )?;
            }
            if !(radial && ctl.cincnt.iplneq == 1) {
                if nibc > nn {
                    // `setbcs` reads `aa(., nibc)` and `x(nibc)`
                    // (`setbcs.n.d.f:175-177,191,203,231-232`), and `x(2)`
                    // for a one-point model with `x(1) = 0` (`:246`): past
                    // the mesh when `nibc > nn` (a truncation point past the
                    // surface from `trnmod`, or `nn = 1`, `nibc = 2`). Only
                    // reached when a mode is attempted; the radial
                    // `iplneq = 1` case skips this block and reads nothing
                    // (#1483). The one-point singular-surface model is
                    // rejected in `setbcs`.
                    return Err(AdiplsError::InvalidModel {
                        message: format!(
                            "adipls with nn={nn}, nibc={nibc} reads outside the model \
                             (setbcs.n.d.f:175-177,246, #1483)"
                        ),
                    });
                }
                let mut nem = 0_i32;
                if ctl.rot.irotsl == 1 && nsem != 0 {
                    ctl.rot.em = if nsem == -1 { -el } else { ems1 };
                    nem = 1;
                }

                // Azimuthal order loop (`25` in `adipls.c.d.f:1797-1985`).
                loop {
                    if ctl.rot.irotsl == 1 && ctl.rot.em > el {
                        echo::ou_then_pr(
                            "(//' ***** Error in s/r adipls. em =',1pe13.5,' gt el =',e13.5)",
                            &[fr(ctl.rot.em), fr(el)],
                        )?;
                        break;
                    }

                    let mut sig = if iscan > 1 { sigs1 } else { sig1 };
                    let mut jstsig =
                        if istsig > 1 && iscan <= 1 { 1 } else { istsig };

                    // Frequency step loop (`30` in `adipls.c.d.f:1831-1962`).
                    loop {
                        if iscan <= 1
                            && istsig >= 1
                            && (itrsig >= 2 || (itrsig == 1 && jstsig >= 2))
                        {
                            let sigp = sig;
                            if itrsga >= 2 {
                                // `adipls.c.d.f:1835-1842`: `iselct = 1`,
                                // `inomde = inomd1 + jstsig - 1`, `ids = itrds`.
                                let mut guard = self
                                    .trial
                                    .lock()
                                    .unwrap_or_else(PoisonError::into_inner);
                                let trial = &mut *guard;
                                let ids = i64::from(self.input.osc.itrds);
                                let Some(stream) = trial.streams.get_mut(&ids)
                                else {
                                    return Err(AdiplsError::UnsupportedControl {
                                        control: "itrsig",
                                        message: format!(
                                            "itrsig={itrsig} reads trial frequencies from unit {ids}, which was not provided (AdiplsSolver::with_trial_stream)"
                                        ),
                                    });
                                };
                                let cm = SignewCommon {
                                    epsprc: cprcns.epsprc,
                                    epsofl: cprcns.epsofl,
                                    cgrav,
                                    data1: rhs.data[0],
                                    data2: rhs.data[1],
                                    eltrw: (eltrw1, eltrw2),
                                    sgtrw: (sgtrw1, sgtrw2),
                                };
                                let out = signew_full(
                                    itrsig,
                                    nsig,
                                    1,
                                    i64::from(ctl.cincnt.inomd1 + jstsig - 1),
                                    sigp,
                                    dfsig,
                                    ids,
                                    &mut el,
                                    &cm,
                                    &mut trial.signew,
                                    stream,
                                    &mut iordtr,
                                )?;
                                trial.iordtr = iordtr;
                                icry = out.icry;
                                if icry == -2 {
                                    return Err(AdiplsError::Solver {
                                        routine: "adipls",
                                        message: String::from(
                                            "signew exceeded mode limit (icry=-2)",
                                        ),
                                    });
                                }
                                if icry == -3 {
                                    // The `if` chain at `adipls.c.d.f:1838-1842`
                                    // has no arm for `icry = -3` (end of the
                                    // trial dataset), so upstream continues with
                                    // the unset function value (#1488).
                                    return Err(AdiplsError::Solver {
                                        routine: "adipls",
                                        message: String::from(
                                            "signew reached the end of the trial dataset (icry=-3); upstream continues with an unset sigma**2 (adipls.c.d.f:1838-1842, #1488)",
                                        ),
                                    });
                                }
                                if let Some(v) = out.sig {
                                    sig = v;
                                } else {
                                    // icry = -1: `go to 75`.
                                    if jstsig < istsig && itrsga >= 1 {
                                        jstsig += 1;
                                        continue;
                                    }
                                    break;
                                }
                            } else {
                                sig = self.signew_saving(
                                    nsig, sigp, dfsig, sgtrw1, sgtrw2,
                                    &mut icry,
                                )?;
                                if icry == -2 {
                                    return Err(AdiplsError::Solver {
                                        routine: "adipls",
                                        message: String::from(
                                            "signew exceeded mode limit (icry=-2)",
                                        ),
                                    });
                                }
                            }
                        }

                        echo::new_mode(
                            jstsig,
                            el,
                            sig,
                            ctl.rot.irotsl,
                            ctl.rot.em,
                        )?;
                        for idx in 18..=38 {
                            csummm.set_f64(idx, 0.0_f64)?;
                        }
                        echo::mode_flags(
                            idg,
                            ctl.cincnt.iplneq,
                            &echo::ModeFlags {
                                alb: rhs.alb,
                                fctsbc: ctl.bcs.fctsbc,
                                istsbc: ctl.bcs.istsbc,
                                fulmod,
                                xtrnc1,
                                truncated_surface: self.input.mod_ctrl.ntrnsf
                                    == i32::try_from(nn).unwrap_or(i32::MAX),
                                datmd1: [
                                    csummm.get_f64(10)?,
                                    csummm.get_f64(11)?,
                                ],
                            },
                        )?;

                        rhs.el = el;
                        rhs.ell = if ctl.cincnt.iplneq == 1 {
                            el * el
                        } else {
                            el * (el + 1.0_f64)
                        };
                        let mut istsb1 = ctl.bcs.istsbc;

                        if ctl.cincnt.iriche == 1 {
                            sig -= ctl.cincnt.dsigre;
                        }

                        let mut ctx = SolverContext {
                            rhs: &mut rhs,
                            rot: &mut ctl.rot,
                            bcs: &mut ctl.bcs,
                            cincnt: &mut ctl.cincnt,
                            csexpc,
                            cnrkbc,
                            cprcns: &cprcns,
                            kdgbcs: &mut kdgbcs,
                            setbcs_saved,
                            cgrav,
                            order_state,
                            sigsol_state,
                            nrkint_state,
                            xlmult_cache,
                            signw_pg_state,
                            csummm: &mut csummm,
                            iordtr: i32::try_from(iordtr).map_err(|_| {
                                AdiplsError::ConversionOverflow {
                                    field: "iordtr",
                                    value: iordtr as f64,
                                }
                            })?,
                            npout: self.input.dgn.npout,
                            status_log: &mut status_log,
                        };

                        if iscan <= 1 {
                            let mut iord = 0_i32;
                            let mut isolcv = 0_i32;
                            let mut isigcv = 0_i32;
                            let mut sigtst = 0.0_f64;
                            sigsol(
                                &mut sig,
                                &x,
                                &mut *y,
                                iy,
                                nw1,
                                nibc,
                                nn,
                                nnw,
                                ctl.mdintg,
                                &mut nev1,
                                &mut nfit,
                                &mut istsb1,
                                iscan,
                                &mut iord,
                                &mut icry,
                                &mut isolcv,
                                &mut isigcv,
                                &mut sigtst,
                                &aa,
                                &mut ctx,
                                observer,
                            )?;
                            if icry < 0 {
                                return Err(AdiplsError::Solver {
                                    routine: "adipls",
                                    message: format!(
                                        "sigsol failed with icry={icry}"
                                    ),
                                });
                            }
                            let ii_out = if radial || ctx.cincnt.icow >= 2 {
                                2
                            } else {
                                4
                            };
                            let mut args = SigoutArgs {
                                sig,
                                x: &x,
                                y: &mut *y,
                                iy,
                                ii: ii_out,
                                nw1,
                                nibc,
                                nn,
                                nnw,
                                mdintg: ctl.mdintg,
                                nev1,
                                nfit,
                                istsb1,
                                iord,
                                isolcv,
                                isigcv,
                                aa: &aa,
                                rhs: ctx.rhs,
                                rot: ctx.rot,
                                nrkint: &*ctx.nrkint_state,
                                csexpc: &*ctx.csexpc,
                                bcs: ctx.bcs,
                                cincnt: ctx.cincnt,
                                cprcns: ctx.cprcns,
                                csummm: ctx.csummm,
                                observer,
                            };
                            sigout.on_sigout(&mut args)?;
                        } else {
                            let mut scan_sign = None;
                            let scan = sigscn(
                                sigs1,
                                sigs2,
                                &mut iscan,
                                &mut nsig,
                                itrsig,
                                &x,
                                &mut *y,
                                iy,
                                nw1,
                                nibc,
                                nn,
                                nnw,
                                ctl.mdintg,
                                &mut nev1,
                                &mut nfit,
                                &mut istsb1,
                                &mut icry,
                                nfmscn,
                                sgtrw1,
                                sgtrw2,
                                &aa,
                                &mut ctx,
                                observer,
                                sigout,
                                &mut scan_sign,
                            );
                            // The scan's last `signew` saved its `sign`
                            // (`sigscn.c.d.f:177`), also on error.
                            self.note_sign(scan_sign);
                            scan?;
                            if icry < 0 {
                                return Err(AdiplsError::Solver {
                                    routine: "adipls",
                                    message: format!(
                                        "sigscn failed with icry={icry}"
                                    ),
                                });
                            }
                        }

                        if jstsig < istsig && itrsga >= 1 {
                            jstsig += 1;
                            continue;
                        }
                        break;
                    }

                    if ctl.rot.irotsl == 1
                        && nsem != 0
                        && (nsem == -1 || nem < nsem)
                        && ctl.rot.em <= el - dems + 1.0e-10_f64
                    {
                        nem += 1;
                        ctl.rot.em += dems;
                        if iscan > 1 {
                            if dfsig1 != 0.0_f64 {
                                sigs1 = self.signew_saving(
                                    nsig1, sigs1, dfsig1, sgtrw1, sgtrw2,
                                    &mut icry,
                                )?;
                            }
                            if dfsig2 != 0.0_f64 {
                                sigs2 = self.signew_saving(
                                    nsig2, sigs2, dfsig2, sgtrw1, sgtrw2,
                                    &mut icry,
                                )?;
                            }
                        }
                        continue;
                    }
                    break;
                }
            }

            if nel < nsel {
                nel += 1;
                el += dels;
                if iscan > 1 {
                    if dfsig1 != 0.0_f64 {
                        sigs1 = self.signew_saving(
                            nsig1, sigs1, dfsig1, sgtrw1, sgtrw2, &mut icry,
                        )?;
                    }
                    if dfsig2 != 0.0_f64 {
                        sigs2 = self.signew_saving(
                            nsig2, sigs2, dfsig2, sgtrw1, sgtrw2, &mut icry,
                        )?;
                    }
                }
                continue;
            }
            break;
        }

        self.write_setlog(&status_log, ctl.cincnt.eps, ctl.cincnt.epssol)?;
        // `if(i_paramset.le.0) go to 6`, then label 85 at end of file
        // (`:2013-2017`).
        let ierr_param = src.label_6_again(&self.input.cntrd_raw)?;
        self.label_90(sigout)?;
        Ok(AdiplsCallResult {
            ierr_param,
            nn,
            nw1,
            nibc,
            nfit,
            status_log,
            csummm,
            icobs_st: 0,
            obs_st: Vec::new(),
            ssm_records: Vec::new(),
            modes: AdiModeStore::new(),
        })
    }
}

/// The standalone ADIPLS program `adipls.c.d.x`: `program runadi`
/// (`adipls/adipack.c/adipls/main.c.d.f`), which runs `setups_adi`, then
/// `adipls(0, ierr_param, 1, ...)`, which reads its parameters from
/// standard input, the model from unit `imlds` with `readml` and runs to
/// the end of standard input, and finally writes `return from s/r adipls
/// with ierr_param =`. `input` is standard input (the pruned form that
/// `get-input` makes of `adipls.c.in`) and `dir` the working directory.
/// Unit 6 goes to standard output, or to `stdout_file` in `dir` when given.
/// The program is built without `-fno-sign-zero`
/// (`adipls/make/makefile_adipls:77-80`), so `-0.0` prints with its sign.
///
/// One parameter set is run per call: a second set in `input` is an
/// [`AdiplsError::UnsupportedControl`]. Returns `ierr_param`.
///
/// # Errors
/// [`AdiplsError::Parse`] for malformed input,
/// [`AdiplsError::UnsupportedControl`] for a second parameter set and for
/// trial frequencies read from a file (`|itrsig| >= 2`, `:1500-1504`), and
/// the errors of the call.
pub fn run_adipls_program(
    input: &str,
    dir: PathBuf,
    stdout_file: Option<&str>,
) -> Result<i32, AdiplsError> {
    let _sign_zero = print::SignZeroGuard::standalone();
    let (parsed, next) = crate::parser::parse_adipls_pruned_in_first(input)?;
    if parsed.osc.itrsig.abs() >= 2 {
        return Err(AdiplsError::UnsupportedControl {
            control: "itrsig",
            message: format!(
                "itrsig = {} reads trial frequencies from unit itrds \
                 (adipls.c.d.f:1500-1504); the standalone port takes none",
                parsed.osc.itrsig
            ),
        });
    }
    let controls = AdiplsControlState::from_input(&parsed);
    let mut files = AdiplsFiles::with_paramset(&parsed, dir, 0);
    if let Some(name) = stdout_file {
        files.io.units.open(
            6,
            name,
            UnitStatus::Unknown,
            UnitForm::Formatted,
        )?;
    }
    let solver = AdiplsSolver {
        input: parsed,
        setup: setups_adi(),
        trial: Mutex::new(TrialData::default()),
        files: Mutex::new(files),
    };
    let src = ModelSource::File { next };
    let mut obs = NoopTapObserver;
    let mut sigout = solver.sigout_handler(&controls);
    let res = solver.run_with_source(&controls, &src, &mut obs, &mut sigout)?;
    // `write(istdou,'(//'' return from s/r adipls with ierr_param ='',
    // i3)') ierr_param`, then `stop` (`main.c.d.f:37-41`).
    let (ou, pr) = solver.cstdio();
    let (written, rest) = print::with_print(ou, pr, || {
        print::wfmt(
            print::istdou(),
            "(//' return from s/r adipls with ierr_param =',i3)",
            &[fi(res.ierr_param)],
        )
    });
    written?;
    let mut f = solver.files.lock().unwrap_or_else(PoisonError::into_inner);
    f.io.write_all(&rest)?;
    f.io.units.sync()?;
    Ok(res.ierr_param)
}

#[cfg(test)]
mod tests {
    use super::*;

    const PRUNED_IN: &str = "\
2  'amdl.mesa'
4  '0'
9  'ttt.adipls.prt'
11 'agsm.mesa'
15 '0'
-1 ''
mod.osc.cst.int.out
,,,,,,,
,,1,,,,,,,,,,,,,,,,,,,,
   0,3,0,1,,,,,,,
    1,  220,   ,    1,10,,,,,,,,
,2,100,1000,,,,,,,,,,,,
,,,,,,,,,,,,,,,,
6.67430e-8
,,0,,
1,,,,,,,,,,,,,,,
5,0,0.99,,,,,,,,,,,,,,
,,,,,-1,,,,,,,,,,,,,,
9,10,,20,1,,,,,,,,
1,,,,,,,,,,,,,,,
0,,,,6,,,,,,
,,,,,-5000,100,,,,,,,,,,,,,,,,,,,,,,,,
";

    /// `signew` stores its `save`d `sign` before the window test
    /// (`signew.n.d.f:97`, `:128`), so the solver records it even when the
    /// step then fails.
    #[test]
    fn sign_is_stored_when_the_signew_step_errors() {
        let input = crate::parse_adipls_pruned_in(PRUNED_IN).unwrap();
        let solver = AdiplsSolver::new(input);
        let stored = || {
            solver
                .trial
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .signew
                .sign
        };
        let before = stored();
        let mut icry = 0;
        // nsig = 1: sign = sigp + dfsig = 1.5, outside the window [10, 20].
        let out = solver.signew_saving(1, 1.0, 0.5, 10.0, 20.0, &mut icry);
        assert!(out.is_err());
        assert_eq!(icry, -1);
        assert_eq!(stored().to_bits(), 1.5_f64.to_bits());
        assert_ne!(before.to_bits(), 1.5_f64.to_bits());
        // An out-of-range nsig returns before assigning `sign`
        // (`signew.n.d.f:116-123`): the stored value stays.
        let out = solver.signew_saving(9, 7.0, 0.5, 10.0, 20.0, &mut icry);
        assert!(out.is_err());
        assert_eq!(stored().to_bits(), 1.5_f64.to_bits());
    }
}
