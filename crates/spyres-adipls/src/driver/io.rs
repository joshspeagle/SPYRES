// SPDX-License-Identifier: GPL-3.0-or-later
//! ADIPLS solver state construction, `ofiles` unit setup, and AMDL input
//! loading (`adipls.c.d.f`, `readml`).

use std::path::PathBuf;
use std::sync::PoisonError;

use crate::adipls_ofiles::{UnitForm, UnitStatus};
use crate::adipls_rdfrqr::FrqStream;
use crate::error::AdiplsError;
use crate::parser::AdiplsInput;
use crate::print::{self, fi, fs};
use crate::solve::signew;
use crate::tap::{AdiStatusLogEntry, SigoutHandler};

use super::{echo, AdiplsFiles, AdiplsSolver, ISTDPR_DEF};

impl AdiplsSolver {
    /// [`signew`] for `itrsig = 1` and the scan steps, then record the
    /// `sign` it saved: upstream has one `save`d `sign` for all callers
    /// (`signew.n.d.f:68,97`), and a later trial-dataset call at
    /// `inomde == ninit` returns it (`:243-265`). The value is recorded
    /// before an error is returned, since upstream stores it before the
    /// window test. Calls on one solver must be serialised.
    pub(super) fn signew_saving(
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
    pub(super) fn note_sign(&self, saved: Option<f64>) {
        if let Some(v) = saved {
            self.trial
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .signew
                .sign = v;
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
    pub(super) fn open_istdpr(
        &self,
        out_stat: &str,
    ) -> Result<(), AdiplsError> {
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
    pub(super) fn write_parameter_call_records(
        &self,
    ) -> Result<(), AdiplsError> {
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
    pub(super) fn write_setlog(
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
    pub(super) fn open_outputs(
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
    pub(super) fn write_unit_records(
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

    /// Label 90 (`adipls.c.d.f:2020-2042`): close the output units and
    /// `istdpr`. `istdou` is not a unit of this instance (astero connects it
    /// to its own `adipls.stdout`, `astero/private/adipls_support.f90:376-382`),
    /// so `istdou /= istdpr` holds for every `istdpr` of the input.
    pub(super) fn label_90(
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

    /// Borrow the base parsed `adipls.c.pruned.in` configuration.
    #[must_use]
    pub const fn input(&self) -> &AdiplsInput {
        &self.input
    }
}
