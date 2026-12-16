// SPDX-License-Identifier: GPL-3.0-or-later
//! ADIPLS label-10000 scan/solve core (`AdiplsSolver::run_call_body`).

use std::sync::PoisonError;

use spyres_const::PI;
use spyres_math::{f_sqrt_mesa, powi_f90};

use crate::adipls_misc::trnmod;
use crate::adipls_signew::{signew_full, SignewCommon};
use crate::controls::AdiplsControlState;
use crate::error::AdiplsError;
use crate::model::{IAA_ARG, IVARMD};
use crate::output::{AdiModeStore, Csummm};
use crate::print::{self, fi, fr, fs};
use crate::rhs::{res_adimod, sp_radial_eps, Cprcns, RhsDat};
use crate::solve::{sigscn, sigsol};
use crate::tap::{
    AdiplsTapEvent, AdiplsTapObserver, ModmodArgs, SigoutArgs, SigoutHandler,
    SolverContext,
};

use super::{
    echo, reset_nfit_after_truncation, AdiplsCallResult, AdiplsSolver,
    CachedModel, CallSaved, CtlSaved, ModelSource,
};

impl AdiplsSolver {
    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        clippy::similar_names,
        clippy::float_cmp,
        clippy::cast_precision_loss
    )]
    pub(super) fn run_call_body(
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

        saved.last_el = None;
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
            if !src.is_program() {
                self.label_90(sigout)?;
            }
            return Ok(AdiplsCallResult {
                ierr_param: 0,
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

        // Open trial frequency unit `itrds` when `|itrsig| >= 2`
        // (`adipls.c.d.f:1501-1504`).
        if itrsga >= 2 {
            self.prepare_trial_stream(src, itrsig)?;
        }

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
        let mut nwmod = 0_i32;
        let (mut x, mut aa, mut nn0, mut nn);
        match src {
            // `i_inout == 0`: reset input model via `res_adimod` (`adipls.c.d.f:1538-1546`).
            ModelSource::Args {
                x: x_arg,
                aa: aa_arg,
                data: data_arg,
            } => {
                let m = res_adimod(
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
                )?;
                nwmod = 1;
                ctl.cincnt.iturpr = m.iturpr;
                x = m.x;
                aa = m.aa;
                rhs.data = m.data;
                nn0 = m.nn;
                nn = nn0;
            }
            // `i_inout > 0` (`adipls.c.d.f:1550-1573`): read model on first run
            // or when `ifind >= 0`; otherwise keep cached model.
            ModelSource::File { cursor } => {
                if saved.frsrun || self.input.mod_ctrl.ifind >= 0 {
                    let Some((m, xm)) = self.readml_model(
                        ctl,
                        controls.cadi_param.irotkr,
                        cursor,
                    )?
                    else {
                        // `icryml = -1`: `go to 6` (`:1559-1560`).
                        if !src.is_program() {
                            self.label_90(sigout)?;
                        }
                        return Ok(AdiplsCallResult {
                            ierr_param: 0,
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
                    nwmod = 1;
                    ctl.cincnt.iturpr = m.iturpr;
                    x = m.x;
                    aa = m.aa;
                    rhs.data = m.data;
                    nn0 = m.nn;
                    nn = nn0;
                } else if let Some(cached) = saved.cached_model.clone() {
                    xmod1 = cached.xmod1;
                    ctl.cincnt.iturpr = cached.iturpr;
                    x = cached.x;
                    aa = cached.aa;
                    rhs.data = cached.data;
                    nn0 = cached.nn0;
                    nn = cached.nn;
                    rhs.perfac = cached.perfac;
                } else {
                    return Err(AdiplsError::Solver {
                        routine: "adipls",
                        message: "readml set no model before ifind < 0 reuse \
                                  (adipls.c.d.f:1550-1577)"
                            .to_string(),
                    });
                }
            }
        }
        if nwmod != 0 {
            saved.frsrun = false;
            nwmod = 1;
            rhs.perfac = (PI / 30.0_f64)
                * f_sqrt_mesa(powi_f90(rhs.data[1], 3) / (rhs.data[0] * cgrav));
            sigout.reset_obs_state();
        }

        // Model modification and truncation (`adipls.c.d.f:1613-1655`).
        let (nw1, nibc, fulmod, xtrnc1, ntrnct) = if nwmod == 1
            || self.input.mod_ctrl.ifind == -2
        {
            if self.input.mod_ctrl.imdmod != 0 {
                let mut args = ModmodArgs {
                    x: &mut x,
                    aa: &mut aa,
                    data: &mut rhs.data,
                    nn: &mut nn,
                    ivarmd: IVARMD,
                    iaa: IAA_ARG,
                    imdmod: self.input.mod_ctrl.imdmod,
                };
                self.run_modmod(sigout, &mut args)?;
                if nn > x.len() || nn > aa.nn() {
                    return Err(AdiplsError::InvalidModel {
                        message: format!(
                            "modmod set nn={nn} exceeding allocated model \
                             storage (x len={}, aa nn={})",
                            x.len(),
                            aa.nn()
                        ),
                    });
                }
                nn0 = nn;
            }
            let nn0_i32 = i32::try_from(nn0).map_err(|_| {
                AdiplsError::ConversionOverflow {
                    field: "nn0",
                    value: f64::from(u32::try_from(nn0).unwrap_or(u32::MAX)),
                }
            })?;
            let nn_i32 = i32::try_from(nn).map_err(|_| {
                AdiplsError::ConversionOverflow {
                    field: "nn",
                    value: f64::from(u32::try_from(nn).unwrap_or(u32::MAX)),
                }
            })?;
            let (nw1, nibc, fulmod, xtrnc1, nn_after, ntrnct) = if self
                .input
                .mod_ctrl
                .xtrnct
                > 0.0_f64
                || self.input.mod_ctrl.ntrnsf >= 1
            {
                if nn0 == 0 || nn == 0 {
                    return Err(AdiplsError::InvalidModel {
                        message: String::from(
                            "adipls with nn=0 cannot truncate empty model \
                                 (adipls.c.d.f:1622-1659, #1483)",
                        ),
                    });
                }
                let t = trnmod(
                    &x,
                    nn0_i32,
                    self.input.mod_ctrl.xtrnct,
                    self.input.mod_ctrl.ntrnsf,
                    rhs.data[6],
                    ctl.cincnt.iriche,
                    nn_i32,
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
            } else if nn0 > 0 && x[0] == 0.0_f64 {
                (1_usize, 2_usize, true, 0.0_f64, nn0, 0)
            } else {
                let Some(&x0) = x.first() else {
                    return Err(AdiplsError::InvalidModel {
                            message: "adipls with nn0=0 reads x(1) outside the model (adipls.c.d.f:1645, #1483)"
                                .to_string(),
                        });
                };
                (1_usize, 1_usize, false, x0, nn0, 0)
            };
            nn = nn_after;
            saved.nnp = nn;
            saved.ntrncp = ntrnct;
            saved.xtrnc1 = xtrnc1;
            (nw1, nibc, fulmod, xtrnc1, ntrnct)
        } else if let Some(cached) = saved.cached_model.as_ref() {
            (
                cached.nw1,
                cached.nibc,
                cached.fulmod,
                cached.xtrnc1,
                cached.ntrnct,
            )
        } else {
            return Err(AdiplsError::Solver {
                routine: "adipls",
                message: "missing cached model truncation state".to_string(),
            });
        };
        if matches!(src, ModelSource::File { .. }) {
            saved.cached_model = Some(CachedModel {
                x: x.clone(),
                aa: aa.clone(),
                data: rhs.data,
                nn0,
                nn,
                iturpr: ctl.cincnt.iturpr,
                nw1,
                nibc,
                fulmod,
                xtrnc1,
                ntrnct,
                perfac: rhs.perfac,
                xmod1,
            });
        }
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
            ..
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

        saved.last_el = Some(el);
        self.write_setlog(&status_log, ctl.cincnt.eps, ctl.cincnt.epssol)?;
        // `if(i_paramset.le.0) go to 6`, then label 85 at end of file
        // (`:2013-2017`). Standalone looping handles `go to 6` and calls
        // `label_90` once after exiting the parameter-set loop.
        if !src.is_program() {
            self.label_90(sigout)?;
        }
        Ok(AdiplsCallResult {
            ierr_param: 0,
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
