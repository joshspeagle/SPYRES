// SPDX-License-Identifier: GPL-3.0-or-later
//! Safe Rust ports of MESA 26.4.1 ADIPLS top-level call driver (`adipls`,
//! `adipls/adipack.c/adipls/adipls.c.d.f:1-2094`) and parameter sync
//! (`res_adipar`, `adipls/adipack.c/adipls/res_adipar.c.d.f:1-91`)
//! (`#171`, Packages A2a and A2b).

mod call_body;
#[path = "../driver_echo.rs"]
mod echo;
mod io;
mod run;

pub use run::run_adipls_program;

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, PoisonError};

use crate::adipls_nrkint::NrkintState;
use crate::adipls_ofiles::AdiplsIo;
use crate::adipls_rdfrqr::FrqStream;
use crate::adipls_rotation::Delta2State;
use crate::adipls_signew::SignewState;
use crate::error::AdiplsError;
use crate::model::AmdlAa;
use crate::output::{AdiModeStore, Csummm, ObsSt};
use crate::parser::AdiplsInput;
use crate::postproc::{HandlerSaved, SetssmOutput};
use crate::print;
use crate::rhs::{
    AdiplsSetupState, BcsDat, Cincnt, Cnrkbc, Csexpc, RotDat, SetbcsSaved,
    XlmultCache,
};
use crate::solve::{OrderState, SigsolState};
use crate::tap::{AdiStatusLogEntry, SignwPgState};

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
pub(super) struct TrialData {
    /// Summary files by Fortran unit (`ids` of `signew`).
    pub(super) streams: BTreeMap<i64, FrqStream>,
    /// Values `signew` keeps between calls.
    pub(super) signew: SignewState,
    /// Order of the trial mode last selected (`iordtr` of `common/cmdtst/`,
    /// `signew.n.d.f:235,260`), which outlives an `adipls` call.
    pub(super) iordtr: i64,
    /// Static `f3int` of `delta2` (`delta2.d.f:21`, `#1320`), carried from
    /// one `adipls` call to the next.
    pub(super) delta2: Delta2State,
    /// `save`d state of the solver routines (see [`CallSaved`]).
    pub(super) call: CallSaved,
    /// `save`d state of the post-processing routines, held for a handler that
    /// does not keep it.
    pub(super) handler: HandlerSaved,
}

/// The `save`d (or common-block) state of the solver routines that outlives
/// an `adipls` call, each with its upstream declaration. A value one call
/// leaves is what the next call starts from.
#[derive(Debug, Clone)]
pub(super) struct CallSaved {
    /// `irsor1` of `order` (`order.d.f:64`).
    pub(super) order: OrderState,
    /// Locals of `sigsol` (`sigsol.c.d.f:65`).
    pub(super) sigsol: SigsolState,
    /// Locals and commons of `nrkint` (`nrkint.c.d.f:66-68`).
    pub(super) nrkint: NrkintState,
    /// `beta`, `gamma`, `bsigc` of `signw_pg` (`sigscn.c.d.f:459`).
    pub(super) signw_pg: SignwPgState,
    /// `xp`, `elp`, `axl`, `icxp` of `xlmult` (`xlmult.d.f:25-29`).
    pub(super) xlmult: XlmultCache,
    /// `common/csexpc/`, set by `setbcs` only on some branches
    /// (`setbcs.n.d.f:82-84`).
    pub(super) csexpc: Csexpc,
    /// `common/cnrkbc/` (`setbcs.n.d.f:80-81`).
    pub(super) cnrkbc: Cnrkbc,
    /// Saved locals of `setbcs` (`setbcs.n.d.f:95`).
    pub(super) setbcs: SetbcsSaved,
    /// `common/yyyyyy/ y(iy, .)` (`adipls.c.d.f:61`), zero at load.
    pub(super) yyyyyy: Vec<f64>,
    /// Control values `adipls` changes during a call (see [`CtlSaved`]);
    /// `None` until the first call, which starts from the parsed input.
    pub(super) ctl: Option<CtlSaved>,
    /// Standalone first-run flag (`frsrun`, `adipls.c.d.f:1040, 1550, 1581`).
    pub(super) frsrun: bool,
    /// Last model retained for `i_inout > 0 && !frsrun && ifind < 0`.
    pub(super) cached_model: Option<CachedModel>,
    /// Previous surface truncation flag (`ntrncp`, `adipls.c.d.f:1031, 1629`).
    pub(super) ntrncp: i32,
    /// Previous post-truncation mesh size (`nnp`, `adipls.c.d.f:1032, 1629`).
    pub(super) nnp: usize,
    /// Saved `xtrnc1` (`adipls.c.d.f:1072, 1643, 1647`).
    pub(super) xtrnc1: f64,
    /// Degree `el` after the last finished run (`adipls.c.d.f:1717, 1992, 2013`).
    pub(super) last_el: Option<f64>,
}

impl Default for CallSaved {
    fn default() -> Self {
        Self {
            order: OrderState::default(),
            sigsol: SigsolState::default(),
            nrkint: NrkintState::default(),
            signw_pg: SignwPgState::default(),
            xlmult: XlmultCache::default(),
            csexpc: Csexpc::default(),
            cnrkbc: Cnrkbc::default(),
            setbcs: SetbcsSaved::default(),
            yyyyyy: Vec::new(),
            ctl: None,
            frsrun: true,
            cached_model: None,
            ntrncp: -1,
            nnp: 0,
            xtrnc1: 0.0_f64,
            last_el: None,
        }
    }
}

/// Retained model state across standalone parameter sets (`adipls.c.d.f:1550-1655`).
#[derive(Debug, Clone)]
pub(super) struct CachedModel {
    pub(super) x: Vec<f64>,
    pub(super) aa: AmdlAa,
    pub(super) data: [f64; 8],
    pub(super) nn0: usize,
    pub(super) nn: usize,
    pub(super) iturpr: i32,
    pub(super) nw1: usize,
    pub(super) nibc: usize,
    pub(super) fulmod: bool,
    pub(super) xtrnc1: f64,
    pub(super) ntrnct: i32,
    pub(super) perfac: f64,
    pub(super) xmod1: f64,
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
pub(super) struct CtlSaved {
    pub(super) cincnt: Cincnt,
    pub(super) bcs: BcsDat,
    pub(super) rot: RotDat,
    pub(super) mdintg: i32,
    pub(super) nfmode: i32,
}

impl CtlSaved {
    /// The values after the parameter read of the first call.
    pub(super) fn from_input(input: &AdiplsInput) -> Self {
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

    /// Update only the sections modified by a new standalone parameter set
    /// (`adipls.c.d.f:1099-1206`), keeping previous values of other fields.
    pub(super) fn apply_sections(
        &mut self,
        s: crate::parser::CntrdSections,
        input: &AdiplsInput,
    ) {
        if s.int {
            self.cincnt.iplneq = input.int_ctrl.iplneq;
            self.cincnt.iturpr = input.int_ctrl.iturpr;
            self.cincnt.icow = input.int_ctrl.icow;
            self.cincnt.iriche = input.int_ctrl.iriche;
            self.cincnt.xfit = input.int_ctrl.xfit;
            self.cincnt.fcnorm = input.int_ctrl.fcnorm;
            self.cincnt.eps = input.int_ctrl.eps;
            self.cincnt.epssol = input.int_ctrl.epssol;
            self.cincnt.itmax = input.int_ctrl.itmax;
            self.cincnt.dsigre = input.int_ctrl.dsigre;
            self.cincnt.fsig = input.int_ctrl.fsig;
            self.cincnt.dsigmx = input.int_ctrl.dsigmx;
            self.cincnt.irsevn = input.int_ctrl.irsevn;
            self.cincnt.xmnevn = input.int_ctrl.xmnevn;
            self.cincnt.nftmax = input.int_ctrl.nftmax;
            self.cincnt.itsord = input.int_ctrl.itsord;
            self.bcs.fctsbc = input.int_ctrl.fctsbc;
            self.bcs.fcttbc = input.int_ctrl.fcttbc;
            self.bcs.istsbc = input.int_ctrl.istsbc;
            self.bcs.ibotbc = input.int_ctrl.ibotbc;
            self.mdintg = input.int_ctrl.mdintg;
        }
        if s.rot {
            self.rot.em = input.rot.em;
            self.rot.irotsl = input.rot.irotsl;
        }
        if s.out {
            self.nfmode = input.out.nfmode;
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

pub(super) type ModmodCallback = Box<
    dyn FnMut(&mut crate::tap::ModmodArgs<'_>) -> Result<(), AdiplsError>
        + Send
        + Sync,
>;

/// Pure-Rust reentrant ADIPLS solver driver initialized from parsed
/// `adipls.c.pruned.in` configuration.
pub struct AdiplsSolver {
    pub(super) input: AdiplsInput,
    pub(super) setup: AdiplsSetupState,
    pub(super) trial: Mutex<TrialData>,
    pub(super) files: Mutex<AdiplsFiles>,
    pub(super) modmod_hook: Arc<Mutex<Option<ModmodCallback>>>,
}

impl std::fmt::Debug for AdiplsSolver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AdiplsSolver")
            .field("input", &self.input)
            .field("setup", &self.setup)
            .field("trial", &self.trial)
            .field("files", &self.files)
            .field(
                "modmod_hook",
                &self
                    .modmod_hook
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .is_some(),
            )
            .finish()
    }
}

/// The file state of `adipls`: `common/cofile/` and the unit connections
/// ([`AdiplsIo`]), and the `save`d previous unit numbers `openfc` compares
/// with (`adipls.c.d.f:109-112`, all `-1` at load). Calls on one solver must
/// be serialised, as upstream has one process-wide file state.
#[derive(Debug)]
pub(super) struct AdiplsFiles {
    pub(super) io: AdiplsIo,
    /// An error of `ofiles` at the parameter call, returned by every call.
    pub(super) ofiles_err: Option<String>,
    /// The records the parameter call printed, written to their units when
    /// the first call starts. They are held until then because the I/O
    /// directory is chosen after construction ([`AdiplsSolver::with_io_dir`]).
    pub(super) setup_records: Vec<crate::adipls_ofiles::UnitWrite>,
    pub(super) istdpp: i32,
    pub(super) idsgsp: i32,
    pub(super) idsssp: i32,
    pub(super) idsefp: i32,
    pub(super) idsrkp: i32,
    pub(super) idsgkp: i32,
    /// `istdou` of `common/cstdio/` (`blstio`: 6).
    pub(super) istdou: i32,
    /// `istdpr` of `common/cstdio/` (`blstio`: 6).
    pub(super) istdpr: i32,
    /// `init` of `setlog` (`data init/1/`, `adipls.c.d.f:2133`).
    pub(super) setlog_init: bool,
    /// `imldsp`, the model unit `readml` last opened (`data imldsp/-1/`,
    /// `adipls.c.d.f:109-112`).
    pub(super) imldsp: i32,
    /// `itrdsp`, the trial dataset unit last opened (`data itrdsp/-1/`,
    /// `adipls.c.d.f:109`).
    pub(super) itrdsp: i32,
    /// `set_rotation` initial read state (`init_rot`, `set_rotation.c.d.f:35`).
    pub(super) init_rot: bool,
    pub(super) rot_xr: Vec<f64>,
    pub(super) rot_omegar: Vec<f64>,
    /// `obsrot_file` initialization state (`adipls.c.d.f:123, 1570-1571`).
    pub(super) init_obsrot: bool,
    pub(super) obsrot_file: String,
}

impl AdiplsFiles {
    pub(super) fn new(input: &AdiplsInput, dir: PathBuf) -> Self {
        Self::with_paramset(input, dir, 1)
    }

    /// The file state after `setups_adi` and the parameter-reading part of
    /// `adipls(i_paramset, ...)`: `1` for astero's setup call, `0` for the
    /// standalone program, which goes on to label 10000 in the same call.
    pub(super) fn with_paramset(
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
            itrdsp: -1,
            init_rot: false,
            rot_xr: Vec::new(),
            rot_omegar: Vec::new(),
            init_obsrot: false,
            obsrot_file: String::new(),
        }
    }

    /// [`Self::new`] without the printed records of the parameter call.
    pub(super) fn new_quiet(input: &AdiplsInput, dir: PathBuf) -> Self {
        let mut f = Self::new(input, dir);
        f.setup_records.clear();
        f
    }
}

/// Where the model of a call comes from: the `i_inout` argument of
/// `adipls` (`adipls.c.d.f:14-18, 1535-1575`).
pub(super) enum ModelSource<'a> {
    /// `i_inout = 0`, the library call: the model arguments, set up by
    /// `res_adimod`.
    Args {
        x: &'a [f64],
        aa: &'a AmdlAa,
        data: [f64; 8],
    },
    /// `i_inout = 1`, the standalone program `adipls.c.d.x`: `readml` on unit
    /// `imlds` with standard-input cursor for rotation files and looping.
    File {
        cursor: &'a Mutex<crate::parser::PrunedInputCursor<'a>>,
    },
}

impl ModelSource<'_> {
    /// Whether this is the standalone program (`i_paramset = 0`).
    pub(super) const fn is_program(&self) -> bool {
        matches!(self, Self::File { .. })
    }
}

/// `istdpr_def` of `common/cstdio_def/` (`adipls/adipack.c/gensr/blstio.f:21-22`).
pub(super) const ISTDPR_DEF: i32 = 6;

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
            modmod_hook: Arc::clone(&self.modmod_hook),
        }
    }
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
