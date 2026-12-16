// SPDX-License-Identifier: GPL-3.0-or-later
//! ADIPLS solver entry points (`AdiplsSolver::new`, `run_call*`, `readml_model`,
//! `run_adipls_program`, `setup`).

use std::path::PathBuf;
use std::sync::{Mutex, PoisonError};

use crate::adipls_ofiles::{UnitForm, UnitStatus};
use crate::controls::AdiplsControlState;
use crate::error::AdiplsError;
use crate::model::AmdlAa;
use crate::parser::AdiplsInput;
use crate::postproc::DefaultSigoutHandler;
use crate::print::{self, fi, fr};
use crate::rhs::{setups_adi, AdiplsSetupState};
use crate::tap::{AdiplsTapObserver, NoopTapObserver, SigoutHandler};

use super::{
    AdiplsCallResult, AdiplsFiles, AdiplsSolver, CallSaved, CtlSaved,
    ModelSource, TrialData,
};

impl AdiplsSolver {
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
            modmod_hook: std::sync::Arc::new(Mutex::new(None)),
        }
    }

    /// Install a `modmod` callback invoked whenever `imdmod != 0` during
    /// model preparation (`adipls.c.d.f:1615-1618`).
    #[must_use]
    pub fn with_modmod<F>(self, hook: F) -> Self
    where
        F: FnMut(&mut crate::tap::ModmodArgs<'_>) -> Result<(), AdiplsError>
            + Send
            + Sync
            + 'static,
    {
        *self
            .modmod_hook
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(Box::new(hook));
        self
    }

    /// Return the workspace setup constants initialized by `setups_adi`.
    #[must_use]
    pub const fn setup(&self) -> AdiplsSetupState {
        self.setup
    }

    /// The model input of the standalone program (`i_inout = 1`,
    /// `adipls.c.d.f:1550-1575`): `readml` on unit `imlds`, opening the file as
    /// `readml` does (`readml.n.d.f:72-80`), format 910 for a non-integral
    /// `xmod`, and `set_rotation` + `obsrot_file` read when `irotkr = 11` or
    /// `21` (`:1568-1572`). Returns the model and `xmod1`, or `None` for
    /// `icryml = -1`.
    #[allow(clippy::too_many_lines)]
    pub(super) fn readml_model(
        &self,
        ctl: &mut CtlSaved,
        irotkr: i32,
        stdin_cursor: &Mutex<crate::parser::PrunedInputCursor<'_>>,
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
            self.set_rotation_and_obsrot(
                &x[..nn],
                nn,
                &mut ctl.rot.omgrtp,
                stdin_cursor,
            )?;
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
    pub(super) fn sigout_handler(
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
    pub(super) fn run_with_source(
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
}

/// The standalone ADIPLS program `adipls.c.d.x`: `program runadi`
/// (`adipls/adipack.c/adipls/main.c.d.f`), which runs `setups_adi`, then
/// `adipls(0, ierr_param, 1, ...)`, which reads its parameters from
/// standard input, the model from unit `imlds` with `readml` and runs across
/// all parameter sets to EOF (`ierr_param = 0`) or an empty `cntrd`
/// (`ierr_param = -1`), and finally writes `return from s/r adipls with
/// ierr_param =`.
///
/// # Errors
/// [`AdiplsError::Parse`] for malformed input, [`AdiplsError::Solver`] /
/// [`AdiplsError::InvalidModel`] for `#169` undefined upstream paths, and the
/// errors of the call.
#[allow(clippy::too_many_lines)]
pub fn run_adipls_program(
    input: &str,
    dir: PathBuf,
    stdout_file: Option<&str>,
) -> Result<i32, AdiplsError> {
    let _sign_zero = print::SignZeroGuard::standalone();
    let (parsed, cursor) = crate::parser::parse_adipls_pruned_stream(input)?;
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
    let mut solver = AdiplsSolver {
        input: parsed,
        setup: setups_adi(),
        trial: Mutex::new(TrialData::default()),
        files: Mutex::new(files),
        modmod_hook: std::sync::Arc::new(Mutex::new(None)),
    };
    let cursor = Mutex::new(cursor);
    let mut obs = NoopTapObserver;
    let mut sigout = solver.sigout_handler(&controls);
    let ierr_param = {
        let mut active_controls = controls;
        loop {
            let src = ModelSource::File { cursor: &cursor };
            let _res = solver.run_with_source(
                &active_controls,
                &src,
                &mut obs,
                &mut sigout,
            )?;
            // Standalone `el` and consistency resets (`adipls.c.d.f:1278-1295,
            // 1717, 1992, 2013`) persist to subsequent parameter sets at label 6.
            if let Some(el) = solver
                .trial
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .call
                .last_el
            {
                solver.input.osc.el = el;
            }
            if solver.input.osc.iscan > 1 && solver.input.osc.itrsig > 1 {
                solver.input.osc.itrsig = 1;
            }
            if solver.input.osc.istsig > 1
                && solver.input.osc.itrsig % 2 == 0
                && solver.input.osc.nsel > 1
                && solver.input.osc.iscan <= 0
            {
                solver.input.osc.nsel = 0;
            }
            // `go to 6` (`adipls.c.d.f:2013, 1072-1208`): prompt, read next
            // `cntrd`, and apply selected sections before looping back to
            // label 10000 or breaking to label 85/90.
            let (ou, pr) = solver.cstdio();
            let ((outcome, pr_after), recs) = print::with_print(ou, pr, || {
                let mut cur =
                    cursor.lock().unwrap_or_else(PoisonError::into_inner);
                let out =
                    super::echo::label_6_next_set(&mut cur, &mut solver.input);
                (out, print::istdpr())
            });
            {
                let mut f =
                    solver.files.lock().unwrap_or_else(PoisonError::into_inner);
                f.istdpr = pr_after;
                let written = f.io.write_all(&recs);
                drop(f);
                written?;
            }
            match outcome? {
                super::echo::Label6Outcome::Eof => break 0_i32,
                super::echo::Label6Outcome::EmptyCntrd => break -1_i32,
                super::echo::Label6Outcome::Next => {
                    let s = solver.input.cntrd;
                    let updated_inp = solver.input.clone();
                    {
                        let mut tr = solver
                            .trial
                            .lock()
                            .unwrap_or_else(PoisonError::into_inner);
                        if let Some(ctl) = tr.call.ctl.as_mut() {
                            ctl.apply_sections(s, &updated_inp);
                        }
                    }
                    active_controls =
                        AdiplsControlState::from_input(&updated_inp);
                    let mut itrsig = active_controls.cadi_param.itrsig;
                    let iscan = active_controls.cadi_param.iscan;
                    if iscan > 1 && itrsig > 1 {
                        itrsig = 1;
                    }
                    let nfmode_now = solver.current_nfmode();
                    let nfmod1 = nfmode_now / 10;
                    let nfmode_lo = nfmode_now % 10;
                    let nfmscn = i32::from(
                        (iscan > 1 && itrsig != 1 && nfmode_lo > 0)
                            || (updated_inp.int_ctrl.itmax == 0 && nfmod1 == 1),
                    );
                    sigout.reconfigure(
                        &updated_inp,
                        active_controls.cadi_param.irotkr,
                        active_controls.coutpt.nprtkr,
                        active_controls.coutpt.igm1kr,
                        active_controls.coutpt.npgmkr,
                        nfmscn,
                    );
                }
            }
        }
    };
    let (ou, pr) = solver.cstdio();
    let (label90_res, rest) =
        print::with_print(ou, pr, || -> Result<(), AdiplsError> {
            solver.label_90(&mut sigout)?;
            // `write(istdou,'(//'' return from s/r adipls with ierr_param ='',
            // i3)') ierr_param`, then `stop` (`main.c.d.f:37-41`).
            print::wfmt(
                print::istdou(),
                "(//' return from s/r adipls with ierr_param =',i3)",
                &[fi(ierr_param)],
            )
        });
    label90_res?;
    let mut f = solver.files.lock().unwrap_or_else(PoisonError::into_inner);
    f.io.write_all(&rest)?;
    f.io.units.sync()?;
    Ok(ierr_param)
}
