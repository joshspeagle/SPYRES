// SPDX-License-Identifier: GPL-3.0-or-later
//! ADIPLS solver state construction, `ofiles` unit setup, and AMDL input
//! loading (`adipls.c.d.f`, `readml`).

use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};

use crate::adipls_ofiles::{pad280, UnitForm, UnitStatus};
use crate::adipls_rdfrqr::{FrqRecord, FrqStream};
use crate::error::AdiplsError;
use crate::gensr_ode::{intgpt, strcompr};
use crate::parser::{AdiplsInput, PrunedInputCursor};
use crate::print::{self, fi, fr, fs};
use crate::solve::signew;
use crate::tap::{AdiStatusLogEntry, ModmodArgs, SigoutHandler};

use super::{echo, AdiplsFiles, AdiplsSolver, ModelSource, ISTDPR_DEF};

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

    /// Invoke caller `modmod` hook if registered on this solver or `sigout`
    /// (`adipls.c.d.f:1615-1618`).
    pub(super) fn run_modmod(
        &self,
        sigout: &mut impl SigoutHandler,
        args: &mut ModmodArgs<'_>,
    ) -> Result<(), AdiplsError> {
        let mut guard = self
            .modmod_hook
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(hook) = guard.as_mut() {
            hook(args)
        } else {
            drop(guard);
            sigout.modmod(args)
        }
    }

    /// Open and preload trial-frequency dataset `itrds` when `|itrsig| >= 2`
    /// (`adipls.c.d.f:28, 115, 1501-1504`).
    pub(super) fn prepare_trial_stream(
        &self,
        src: &ModelSource<'_>,
        itrsig: i32,
    ) -> Result<(), AdiplsError> {
        let itrsga = itrsig.abs();
        let itr = itrsga / 2;
        if itr > 3 {
            return Err(AdiplsError::Solver {
                routine: "adipls",
                message: format!(
                    "|itrsig| = {itrsga} yields itr = {itr} > 3, reading \
                     ctrdsf({itr}) past ctrdsf(3) (adipls.c.d.f:28, 1502-1503, #169)"
                ),
            });
        }
        let ids_i32 = self.input.osc.itrds;
        let ids = i64::from(ids_i32);
        if !src.is_program() {
            if self
                .trial
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .streams
                .contains_key(&ids)
            {
                return Ok(());
            }
            let in_cofile = self
                .files
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .io
                .cofile
                .stfile(ids_i32)
                .is_some();
            if !in_cofile {
                return Err(AdiplsError::UnsupportedControl {
                    control: "itrsig",
                    message: format!(
                        "itrsig={itrsig} reads trial frequencies from unit {ids}, \
                         which was not provided (AdiplsSolver::with_trial_stream)"
                    ),
                });
            }
        }
        let form = if itr == 3 { "f" } else { "u" };
        let (path, prev_ids) = {
            let mut f =
                self.files.lock().unwrap_or_else(PoisonError::into_inner);
            let prev = f.itrdsp;
            let mut cur = prev;
            f.io.openfc(ids_i32, &mut cur, "o", form)?;
            f.itrdsp = cur;
            let p = f
                .io
                .units
                .connected_path(ids_i32)
                .map(Path::to_path_buf)
                .ok_or_else(|| AdiplsError::Io {
                path: None,
                message: format!("trial unit {ids_i32} is not connected"),
            })?;
            (p, prev)
        };
        let need_load = prev_ids != ids_i32
            || !self
                .trial
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .streams
                .contains_key(&ids);
        if !need_load {
            return Ok(());
        }
        let records = if itr == 3 {
            let text = std::fs::read_to_string(&path).map_err(|e| {
                AdiplsError::Io {
                    path: Some(path.display().to_string()),
                    message: e.to_string(),
                }
            })?;
            text.lines()
                .map(|l| FrqRecord::Text(l.to_owned()))
                .collect()
        } else {
            let bytes = std::fs::read(&path).map_err(|e| AdiplsError::Io {
                path: Some(path.display().to_string()),
                message: e.to_string(),
            })?;
            parse_unformatted_frq_records(&bytes, itrsig < 0, &path)?
        };
        self.trial
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .streams
            .insert(ids, FrqStream { records, pos: 0 });
        Ok(())
    }

    /// `set_rotation` + `obsrot_file` input when `irotkr = 11` or `21`
    /// (`adipls.c.d.f:1568-1572`, `set_rotation.c.d.f:1-72`).
    pub(super) fn set_rotation_and_obsrot(
        &self,
        x: &[f64],
        nn0: usize,
        omgrtp: &mut Vec<f64>,
        cursor: &Mutex<PrunedInputCursor<'_>>,
    ) -> Result<(), AdiplsError> {
        let enter_msg = "(/' Entering set_rotation')";
        print::wfmt(print::istdou(), enter_msg, &[])?;
        let pr = print::istdpr();
        if pr > 0 && pr != print::istdou() {
            print::wfmt(pr, enter_msg, &[])?;
        }
        let (xr, omegar) = {
            let mut f =
                self.files.lock().unwrap_or_else(PoisonError::into_inner);
            if !f.init_rot {
                let Some((_, raw_omega)) = cursor
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .next_line_raw()
                else {
                    return Err(AdiplsError::Parse {
                        kind: "set_rotation",
                        line: 0,
                        message: "unexpected EOF reading omega_file name from \
                                  standard input (set_rotation.c.d.f:41, #169)"
                            .to_string(),
                    });
                };
                if pr > 0 {
                    print::wfmt(
                        pr,
                        "(/' Read rotation from ',a)",
                        &[fs(&pad280(raw_omega))],
                    )?;
                }
                let trimmed = raw_omega.trim();
                let dir = f.io.units.dir().to_path_buf();
                let omega_path = if Path::new(trimmed).is_absolute() {
                    PathBuf::from(trimmed)
                } else {
                    dir.join(trimmed)
                };
                let text =
                    std::fs::read_to_string(&omega_path).map_err(|e| {
                        AdiplsError::Io {
                            path: Some(omega_path.display().to_string()),
                            message: e.to_string(),
                        }
                    })?;
                let (pts_x, pts_o) =
                    parse_omega_table(&text, self.setup.nnmax, &omega_path)?;
                let nnr_i = i32::try_from(pts_x.len()).unwrap_or(i32::MAX);
                if pr > 0 {
                    print::wfmt(
                        pr,
                        "(/' Rotation rate read at ',i5,' points in s/r set_rotation'/)",
                        &[fi(nnr_i)],
                    )?;
                }
                f.rot_xr = pts_x;
                f.rot_omegar = pts_o;
                f.init_rot = true;
            }
            (f.rot_xr.clone(), f.rot_omegar.clone())
        };
        omgrtp.resize(nn0, 0.0_f64);
        crate::adipls_misc::set_rotation(
            x,
            nn0,
            &xr,
            &omegar,
            xr.len(),
            omgrtp,
        );
        let exit_msg = "(/' Exiting set_rotation')";
        print::wfmt(print::istdou(), exit_msg, &[])?;
        if pr > 0 && pr != print::istdou() {
            print::wfmt(pr, exit_msg, &[])?;
        }
        let mut f = self.files.lock().unwrap_or_else(PoisonError::into_inner);
        if !f.init_obsrot {
            let Some((_, raw_obs)) = cursor
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .next_line_raw()
            else {
                return Err(AdiplsError::Parse {
                    kind: "adipls",
                    line: 0,
                    message: "unexpected EOF reading obsrot_file name from \
                              standard input (adipls.c.d.f:1570, #169)"
                        .to_string(),
                });
            };
            raw_obs.clone_into(&mut f.obsrot_file);
            f.init_obsrot = true;
        }
        Ok(())
    }

    /// Label 90 (`adipls.c.d.f:2020-2042`): close the output units, run
    /// `dump_obs` when `init_obsrot = 1`, and close `istdpr`.
    pub(super) fn label_90(
        &self,
        sigout: &mut impl SigoutHandler,
    ) -> Result<(), AdiplsError> {
        self.write_unit_records(sigout)?;
        let (init_obsrot, obsrot_file, dir) = {
            let dsn = &self.input.dsn;
            let mut f =
                self.files.lock().unwrap_or_else(PoisonError::into_inner);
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
            (
                f.init_obsrot,
                f.obsrot_file.clone(),
                f.io.units.dir().to_path_buf(),
            )
        };
        if init_obsrot {
            Self::dump_obs_output(&obsrot_file, &dir, sigout.obs_state())?;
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
        let mut f = self.files.lock().unwrap_or_else(PoisonError::into_inner);
        if pr != ISTDPR_DEF {
            f.io.units.close(pr)?;
        }
        f.io.units.sync()
    }

    /// `dump_obs(strcompr(obsrot_file))` (`adipls.c.d.f:2031`,
    /// `dump_obs.c.d.f:1-93`).
    fn dump_obs_output(
        obsrot_file: &str,
        dir: &Path,
        obs_state: Option<&crate::postproc::ObsStState>,
    ) -> Result<(), AdiplsError> {
        let empty = obs_state.is_none_or(|s| s.records.is_empty());
        if empty {
            let fmt105 = "(//' ***** Error in s/r dump_obs. No data stored'/)";
            let (ou, pr) = (print::istdou(), print::istdpr());
            print::wfmt(ou, fmt105, &[])?;
            if pr > 0 && pr != ou {
                print::wfmt(pr, fmt105, &[])?;
            }
            return Ok(());
        }
        let obs = obs_state.expect("checked non-empty");
        let compressed = strcompr(obsrot_file)?;
        let out_path = if Path::new(&compressed).is_absolute() {
            PathBuf::from(&compressed)
        } else {
            dir.join(&compressed)
        };
        let (res, writes) = print::with_print(
            6,
            6,
            || -> Result<(), AdiplsError> {
                let u = 99_i32;
                print::wfmt(
                    u,
                    "('#  Dump contents of common/cobs_param/'/'#')",
                    &[],
                )?;
                let icobs_st0 = obs.icobs_st % 10;
                let icobs_st1 = obs.icobs_st / 10;
                let label = if icobs_st0 == 1 {
                    "Variational frequency"
                } else if icobs_st0 == 4 {
                    "Raw eigenfrequency"
                } else if icobs_st0 == 5 {
                    "Richardson extrapolation frequency"
                } else {
                    "Eigenfrequency (possibly corrected)"
                };
                print::wfmt(u, "('#  Frequency from: ',a/'#')", &[fs(label)])?;
                let imax = if icobs_st1 == 0 {
                    print::wfmt(
                        u,
                        "('# degree, order, frequency (microHz), inertia'/'#')",
                        &[],
                    )?;
                    4_usize
                } else if icobs_st1 > 1 {
                    print::wfmt(
                    u,
                    "('# degree, order, frequency (microHz), inertia, ',' beta, splitting1 (microHz), splitting2 (microHz), ',' splitting3 (microHz) '/'#')",
                    &[],
                )?;
                    8_usize
                } else {
                    print::wfmt(
                    u,
                    "('# degree, order, frequency (microHz), inertia, ',' beta, splitting (microHz)'/'#')",
                    &[],
                )?;
                    6_usize
                };
                for rec in &obs.records {
                    let arr = rec.as_array();
                    let ll = intgpt(arr[0] + 0.5_f64);
                    let nord = intgpt(arr[1] + 0.5_f64);
                    let mut vals = vec![fi(ll), fi(nord)];
                    for &v in &arr[2..imax] {
                        vals.push(fr(v));
                    }
                    print::wfmt(
                        u,
                        "(2i5,f10.3,1pe13.5,0pf10.6,1pe13.5,1pe13.5,1pe13.5)",
                        &vals,
                    )?;
                }
                Ok(())
            },
        );
        res?;
        let mut text = Vec::new();
        for w in writes {
            text.extend_from_slice(&w.payload);
            text.push(b'\n');
        }
        std::fs::write(&out_path, text).map_err(|e| AdiplsError::Io {
            path: Some(out_path.display().to_string()),
            message: e.to_string(),
        })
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

fn parse_unformatted_frq_records(
    bytes: &[u8],
    single_precision: bool,
    path: &Path,
) -> Result<Vec<FrqRecord>, AdiplsError> {
    let mut records = Vec::new();
    let mut off = 0_usize;
    while off < bytes.len() {
        let Some(head) = bytes.get(off..off + 4) else {
            return Err(AdiplsError::Io {
                path: Some(path.display().to_string()),
                message: "truncated unformatted record header".to_string(),
            });
        };
        let len =
            u32::from_le_bytes(head.try_into().expect("4 bytes")) as usize;
        off += 4;
        let Some(payload) = bytes.get(off..off + len) else {
            return Err(AdiplsError::Io {
                path: Some(path.display().to_string()),
                message: "truncated unformatted record payload".to_string(),
            });
        };
        off += len;
        let Some(tail) = bytes.get(off..off + 4) else {
            return Err(AdiplsError::Io {
                path: Some(path.display().to_string()),
                message: "truncated unformatted record trailer".to_string(),
            });
        };
        let tail_len =
            u32::from_le_bytes(tail.try_into().expect("4 bytes")) as usize;
        if tail_len != len {
            return Err(AdiplsError::Io {
                path: Some(path.display().to_string()),
                message: format!(
                    "mismatched unformatted record length {len} vs {tail_len}"
                ),
            });
        }
        off += 4;
        if single_precision {
            records.push(FrqRecord::Doubles(Vec::new()));
        } else {
            if !len.is_multiple_of(8) {
                return Err(AdiplsError::Io {
                    path: Some(path.display().to_string()),
                    message: format!(
                        "unformatted trial summary record byte length {len} \
                         not divisible by 8"
                    ),
                });
            }
            let vals = payload
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| f64::from_le_bytes(*c))
                .collect();
            records.push(FrqRecord::Doubles(vals));
        }
    }
    Ok(records)
}

fn parse_omega_table(
    text: &str,
    nnmax: usize,
    path: &Path,
) -> Result<(Vec<f64>, Vec<f64>), AdiplsError> {
    let mut xr = Vec::new();
    let mut omegar = Vec::new();
    let mut lines = text.lines().enumerate().peekable();
    // `skpcom(99)` (`adipls/adipack.c/gensr/skpcom.f:15-16`): skips initial
    // `#` comment lines.
    while let Some(&(_, line)) = lines.peek() {
        if line.starts_with('#') {
            lines.next();
        } else {
            break;
        }
    }
    let mut tokens: Vec<(usize, f64)> = Vec::new();
    for (idx, line) in lines {
        for raw in line.split(|c: char| c == ',' || c.is_whitespace()) {
            if raw.is_empty() {
                continue;
            }
            let norm = raw.replace(['d', 'D'], "e");
            let val = norm.parse::<f64>().map_err(|_| AdiplsError::Parse {
                kind: "omega_file",
                line: idx + 1,
                message: format!(
                    "invalid numeric token '{raw}' in '{}'",
                    path.display()
                ),
            })?;
            tokens.push((idx + 1, val));
        }
    }
    if !tokens.len().is_multiple_of(2) {
        let last_ln = tokens.last().map_or(0, |&(l, _)| l);
        return Err(AdiplsError::Parse {
            kind: "omega_file",
            line: last_ln,
            message: format!(
                "odd number of numeric values in rotation file '{}'",
                path.display()
            ),
        });
    }
    for pair in tokens.as_chunks::<2>().0 {
        if xr.len() >= nnmax {
            return Err(AdiplsError::InvalidModel {
                message: format!(
                    "set_rotation: omega_file exceeds nnmax={nnmax} \
                     (set_rotation.c.d.f:26, 50, #169)"
                ),
            });
        }
        xr.push(pair[0].1);
        omegar.push(pair[1].1);
    }
    if xr.is_empty() {
        return Err(AdiplsError::InvalidModel {
            message: format!(
                "set_rotation: omega_file '{}' contains zero points",
                path.display()
            ),
        });
    }
    Ok((xr, omegar))
}
