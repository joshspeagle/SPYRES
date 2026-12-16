// SPDX-License-Identifier: GPL-3.0-or-later
//! The printed output of the `adipls` driver for a call with parameter
//! passing (`adipls/adipack.c/adipls/adipls.c.d.f:470-478, 1240-1487`,
//! `#171`).

use spyres_utils::fortran_format::FortranValue;

use super::CtlSaved;
use crate::controls::AdiplsControlState;
use crate::error::AdiplsError;
use crate::parser::{
    AdiplsCstControls, AdiplsDgnControls, AdiplsDsnControls, AdiplsInput,
    AdiplsIntControls, AdiplsModControls, AdiplsOscControls, AdiplsOutControls,
    AdiplsRotControls,
};
use crate::print::{fi, fr, fs, fu, istdou, istdpr, wfmt, wlist};
use crate::tap::AdiStatusLogEntry;

/// `data tail /'    @'/` (`adipls.c.d.f:24, 114`).
const TAIL: &str = "    @";

/// The format of `adipls.c.d.f:471-478`.
pub(super) const F_ENTER: &str = "(//' --------------------------------------------------'/' Entering adipls with parameter passing'/' i_paramset =',i2/)";

/// `125 format(///10x,60(1h*))` (`adipls.c.d.f:2059`).
pub(super) const F125: &str = "(///10x,60(1h*))";

/// `write(istdou, F_ENTER) i_paramset`, and to `istdpr` when it differs
/// (`adipls.c.d.f:471-478`).
pub(super) fn entering(i_paramset: i32) -> Result<(), AdiplsError> {
    let (ou, pr) = (istdou(), istdpr());
    wfmt(ou, F_ENTER, &[fi(i_paramset)])?;
    if pr != ou && pr > 0 {
        wfmt(pr, F_ENTER, &[fi(i_paramset)])?;
    }
    Ok(())
}

/// `if(istdpr.gt.0) write(istdpr,*) 'Enter res_adipar with i_param =',
/// i_param` (`res_adipar.c.d.f:34-35`).
pub(super) fn res_adipar(i_param: i32) -> Result<(), AdiplsError> {
    let pr = istdpr();
    if pr > 0 {
        wlist(pr, &[fs("Enter res_adipar with i_param ="), fi(i_param)])?;
    }
    Ok(())
}

/// A warning written to `istdpr` (when positive) and to `istdou` when the
/// two differ (`adipls.c.d.f:1280-1309`).
pub(super) fn warn_pr_ou(
    fmt: &'static str,
    items: &[FortranValue<'_>],
) -> Result<(), AdiplsError> {
    let (ou, pr) = (istdou(), istdpr());
    if pr > 0 {
        wfmt(pr, fmt, items)?;
    }
    if pr != ou {
        wfmt(ou, fmt, items)?;
    }
    Ok(())
}

/// A message written to `istdou`, and to `istdpr` when that is positive and
/// differs (`adipls.c.d.f:1326-1327` and the like).
pub(super) fn ou_then_pr(
    fmt: &'static str,
    items: &[FortranValue<'_>],
) -> Result<(), AdiplsError> {
    let (ou, pr) = (istdou(), istdpr());
    wfmt(ou, fmt, items)?;
    if ou != pr && pr > 0 {
        wfmt(pr, fmt, items)?;
    }
    Ok(())
}

/// The banner of `setups_adi`, which the caller runs just before, and the
/// printed output of the parameter-reading call `adipls(1, ...)` with
/// `init_paramset = 0` (`adipls.c.d.f:471-478, 1050-1233`): the entry
/// banner, the list of files, `ofiles` (which fills `cofile`), and, before
/// each `read` of a section that `cntrd` selects, its prompt and the
/// current values of its variables. Those are the defaults of
/// `adipls.c.d.f:515-990` (the `Default` of each section), except `cntrd`
/// itself, which is printed before it is read, and `istdpr`, which has no
/// default there and is printed as `common/cstdio/` holds it. Reading the
/// output section sets `istdpr` (`:1177`). With `i_paramset = 1` the call
/// ends with `End parameter input` and `res_adipar(1, ...)`
/// (`:1215-1227`); the standalone program's `i_paramset = 0` goes on to
/// label 10000 instead.
///
/// # Errors
/// The errors of `ofiles` (#169) and of the print engine.
#[allow(clippy::too_many_lines)]
fn echo_record(
    ou: i32,
    rec: crate::parser::ParamRecord,
    before: &AdiplsInput,
    curr_istdpr: i32,
) -> Result<(), AdiplsError> {
    use crate::parser::ParamRecord;
    match rec {
        ParamRecord::Dsn => {
            let d = &before.dsn;
            wlist(
                ou,
                &[fs("idsgsm, idsssm, idsefn, idsrkr, idsgkr, idslog?")],
            )?;
            wlist(
                ou,
                &[
                    fi(d.idsgsm),
                    fi(d.idsssm),
                    fi(d.idsefn),
                    fi(d.idsrkr),
                    fi(d.idsgkr),
                    fi(d.idslog),
                ],
            )?;
        }
        ParamRecord::Mod1 => {
            let m = &before.mod_ctrl;
            wlist(ou, &[fs(" ifind,xmod,imlds,in,nprmod?")])?;
            wlist(
                ou,
                &[
                    fi(m.ifind),
                    fr(m.xmod),
                    fi(m.imlds),
                    fi(m.in_step),
                    fi(m.nprmod),
                ],
            )?;
        }
        ParamRecord::Mod2 => {
            let m = &before.mod_ctrl;
            wlist(ou, &[fs(" xtrnct,ntrnsf,imdmod?")])?;
            wlist(ou, &[fr(m.xtrnct), fi(m.ntrnsf), fi(m.imdmod)])?;
        }
        ParamRecord::Osc1 => {
            let o = &before.osc;
            wlist(
                ou,
                &[fs(" el,nsel,els1,dels,dfsig1,dfsig2,nsig1,nsig2?")],
            )?;
            wlist(
                ou,
                &[
                    fr(o.el),
                    fi(o.nsel),
                    fr(o.els1),
                    fr(o.dels),
                    fr(o.dfsig1),
                    fr(o.dfsig2),
                    fi(o.nsig1),
                    fi(o.nsig2),
                ],
            )?;
        }
        ParamRecord::Osc2 => {
            let o = &before.osc;
            wlist(ou, &[fs(" itrsig,sig1,istsig,inomd1,itrds?")])?;
            wlist(
                ou,
                &[
                    fi(o.itrsig),
                    fr(o.sig1),
                    fi(o.istsig),
                    fi(o.inomd1),
                    fi(o.itrds),
                ],
            )?;
        }
        ParamRecord::Osc3 => {
            let o = &before.osc;
            wlist(ou, &[fs(" dfsig,nsig,iscan,sig2?")])?;
            wlist(ou, &[fr(o.dfsig), fi(o.nsig), fi(o.iscan), fr(o.sig2)])?;
        }
        ParamRecord::Osc4 => {
            let o = &before.osc;
            wlist(ou, &[fs(" eltrw1, eltrw2, sgtrw1, sgtrw2?")])?;
            wlist(
                ou,
                &[fr(o.eltrw1), fr(o.eltrw2), fr(o.sgtrw1), fr(o.sgtrw2)],
            )?;
        }
        ParamRecord::Rot => {
            let r = &before.rot;
            wlist(ou, &[fs(" irotsl, em, nsem, ems1, dems?")])?;
            wlist(
                ou,
                &[fi(r.irotsl), fr(r.em), fi(r.nsem), fr(r.ems1), fr(r.dems)],
            )?;
        }
        ParamRecord::Cst => {
            wlist(ou, &[fs(" cgrav?")])?;
            wlist(ou, &[fr(before.cst.cgrav)])?;
        }
        ParamRecord::Int1 => {
            let i = &before.int_ctrl;
            wlist(ou, &[fs(" iplneq,iturpr,icow,alb?")])?;
            wlist(ou, &[fi(i.iplneq), fi(i.iturpr), fi(i.icow), fr(i.alb)])?;
        }
        ParamRecord::Int2 => {
            let i = &before.int_ctrl;
            wlist(ou, &[fs(" istsbc,fctsbc,ibotbc,fcttbc?")])?;
            wlist(
                ou,
                &[fi(i.istsbc), fr(i.fctsbc), fi(i.ibotbc), fr(i.fcttbc)],
            )?;
        }
        ParamRecord::Int3 => {
            let i = &before.int_ctrl;
            wlist(
                ou,
                &[fs(" mdintg,iriche,xfit,fcnorm,eps,epssol,itmax,dsigre?")],
            )?;
            wlist(
                ou,
                &[
                    fi(i.mdintg),
                    fi(i.iriche),
                    fr(i.xfit),
                    fr(i.fcnorm),
                    fr(i.eps),
                    fr(i.epssol),
                    fi(i.itmax),
                    fr(i.dsigre),
                ],
            )?;
        }
        ParamRecord::Int4 => {
            let i = &before.int_ctrl;
            wlist(ou, &[fs(" fsig,dsigmx,irsevn,xmnevn,nftmax,itsord?")])?;
            wlist(
                ou,
                &[
                    fr(i.fsig),
                    fr(i.dsigmx),
                    fi(i.irsevn),
                    fr(i.xmnevn),
                    fi(i.nftmax),
                    fi(i.itsord),
                ],
            )?;
        }
        ParamRecord::Out1 => {
            let o = &before.out;
            wlist(ou, &[fs(" istdpr,nout,nprcen,irsord,iekinr?")])?;
            wlist(
                ou,
                &[
                    fi(curr_istdpr),
                    fi(o.nout),
                    fi(o.nprcen),
                    fi(o.irsord),
                    fi(o.iekinr),
                ],
            )?;
        }
        ParamRecord::Out2 => {
            let o = &before.out;
            wlist(ou, &[fs(" iper,ivarf,kvarf,npvarf,nfmode?")])?;
            wlist(
                ou,
                &[
                    fi(o.iper),
                    fi(o.ivarf),
                    fi(o.kvarf),
                    fi(o.npvarf),
                    fi(o.nfmode),
                ],
            )?;
        }
        ParamRecord::Out3 => {
            let o = &before.out;
            wlist(ou, &[fs(" irotkr,nprtkr,igm1kr,npgmkr,ispcpr?")])?;
            wlist(
                ou,
                &[
                    fi(o.irotkr),
                    fi(o.nprtkr),
                    fi(o.igm1kr),
                    fi(o.npgmkr),
                    fi(o.ispcpr),
                ],
            )?;
        }
        ParamRecord::Out4 => {
            let o = &before.out;
            wlist(
                ou,
                &[
                    fs("icaswn, sigwn1, sigwn2, frqwn1, frqwn2, "),
                    fs("iorwn1, iorwn2, frlwn1, frlwn2?"),
                ],
            )?;
            wlist(
                ou,
                &[
                    fi(o.icaswn),
                    fr(o.sigwn1),
                    fr(o.sigwn2),
                    fr(o.frqwn1),
                    fr(o.frqwn2),
                    fi(o.iorwn1),
                    fi(o.iorwn2),
                    fr(o.frlwn1),
                    fr(o.frlwn2),
                ],
            )?;
        }
        ParamRecord::Dgn1 => {
            let g = &before.dgn;
            wlist(ou, &[fs(" itssol,idgtss,moddet,iprdet,npout?")])?;
            wlist(
                ou,
                &[
                    fi(g.itssol),
                    fi(g.idgtss),
                    fi(g.moddet),
                    fi(g.iprdet),
                    fi(g.npout),
                ],
            )?;
        }
        ParamRecord::Dgn2 => {
            let g = &before.dgn;
            wlist(ou, &[fs(" imstsl,imissl,imjssl,idgnrk?")])?;
            wlist(
                ou,
                &[fi(g.imstsl), fi(g.imissl), fi(g.imjssl), fi(g.idgnrk)],
            )?;
        }
    }
    Ok(())
}

fn echo_sections(
    ou: i32,
    s: crate::parser::CntrdSections,
    before: &AdiplsInput,
    curr_istdpr: i32,
    new_istdpr: i32,
) -> Result<(), AdiplsError> {
    for rec in crate::parser::ParamRecord::for_sections(s) {
        echo_record(ou, rec, before, curr_istdpr)?;
        if rec == crate::parser::ParamRecord::Out1 {
            crate::print::set_istdpr(new_istdpr);
        }
    }
    Ok(())
}

/// Outcome of reaching label 6 (`adipls.c.d.f:1072-1208`) for another
/// parameter set in the standalone program.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Label6Outcome {
    /// End of standard input (`end=85` -> `ierr_param = 0`).
    Eof,
    /// `cntrd` selected zero executable sections (format `103` -> `ierr_param = -1`).
    EmptyCntrd,
    /// Updated parameter sections read and echoed; proceed to label `10000`.
    Next,
}

#[allow(clippy::too_many_lines)]
pub(super) fn parameter_call(
    input: &AdiplsInput,
    cofile: &mut crate::adipls_ofiles::Cofile,
    i_paramset: i32,
) -> Result<(), AdiplsError> {
    // `setups_adi`, which the caller runs first (`setups_adi.c.d.f:56,
    // 73-76`).
    wfmt(
        istdou(),
        "(//61('*')//' In this version, the maximum number of mesh points is',i7/' Maximum number of modes for internal storage is',i7//61('*'))",
        &[
            fu(crate::rhs::ADIPLS_NNMAX),
            fu(crate::rhs::ADIPLS_NOBS_STMAX),
        ],
    )?;
    entering(i_paramset)?;
    let ou = istdou();
    for line in [" Files needed:", " Model input on unit imlds (default 2)"] {
        wlist(ou, &[fs(line)])?;
    }
    wlist(
        ou,
        &[
            fs(" Trial frequency input on unit itrds (default 10)."),
            fs(" Optional."),
        ],
    )?;
    for line in [
        " Grand summary on unit idsgsm (default 11).",
        " Short summary on unit idsssm (default 15).",
        " Eigenfunction on unit idsefn (default 4) (optional).",
        " Rotational kernel on unit idsrkr (default 12) (optional).",
        " Gamma1 kernel on unit idsgkr (default 13) (optional).",
        " Printed output on unit istdpr, if not default",
    ] {
        wlist(ou, &[fs(line)])?;
    }
    cofile.ofiles(&input.files)?;
    // Label 6 (`:1072-1078`): `cntrd` holds its default when it is printed.
    wfmt(
        ou,
        "(//' ----------------------------------------------'//)",
        &[],
    )?;
    wlist(ou, &[fs(" cntrd?")])?;
    wlist(ou, &[fs(&format!("{:<50}", "mod.osc.int.out.dgn"))])?;
    let defaults = AdiplsInput {
        files: Vec::new(),
        cntrd_raw: String::from("mod.osc.int.out.dgn"),
        cntrd: input.cntrd,
        dsn: AdiplsDsnControls::default(),
        mod_ctrl: AdiplsModControls::default(),
        osc: AdiplsOscControls::default(),
        rot: AdiplsRotControls::default(),
        cst: AdiplsCstControls::default(),
        int_ctrl: AdiplsIntControls::default(),
        out: AdiplsOutControls::default(),
        dgn: AdiplsDgnControls::default(),
    };
    echo_sections(ou, input.cntrd, &defaults, istdpr(), input.out.istdpr)?;
    // `if(i_paramset.eq.1.and.init_paramset.eq.0)` (`:1215`).
    if i_paramset != 1 {
        return Ok(());
    }
    let pr = istdpr();
    wfmt(ou, "(//' End parameter input')", &[])?;
    if pr > 0 && pr != ou {
        wfmt(pr, "(//' End parameter input')", &[])?;
    }
    res_adipar(1)
}

/// Label 6 reached again in the standalone program (`i_paramset = 0`,
/// `adipls.c.d.f:1072-1208`): writes separator, `cntrd?`, and previous
/// `cntrd`, reads the next `cntrd`, applies any selected sections onto `input`,
/// echoes prompts for the previous values, and indicates EOF (`0`), empty
/// `cntrd` (`-1`), or continuation (`Next`).
pub(super) fn label_6_next_set(
    stdin: &mut crate::parser::PrunedInputCursor<'_>,
    input: &mut AdiplsInput,
) -> Result<Label6Outcome, AdiplsError> {
    const KIND: &str = "adipls.c.pruned.in";
    let ou = istdou();
    wfmt(
        ou,
        "(//' ----------------------------------------------'//)",
        &[],
    )?;
    wlist(ou, &[fs(" cntrd?")])?;
    wlist(ou, &[fs(&format!("{:<50}", input.cntrd_raw))])?;
    let Some((cntrd_50, cntrd, has_exec)) = stdin.begin_next_paramset_cntrd()
    else {
        return Ok(Label6Outcome::Eof);
    };
    if !has_exec {
        wfmt(
            ou,
            "(//' ***** Warning. Empty cntrd: ',a35/'       Execution terminated.')",
            &[fs(&format!("{cntrd_50:<50}"))],
        )?;
        return Ok(Label6Outcome::EmptyCntrd);
    }
    cntrd_50.trim_end().clone_into(&mut input.cntrd_raw);
    input.cntrd = cntrd;
    let before = input.clone();
    let curr_istdpr = istdpr();
    for rec in crate::parser::ParamRecord::for_sections(cntrd) {
        echo_record(ou, rec, &before, curr_istdpr)?;
        let Some((ln, raw)) = stdin.next_line_raw() else {
            return Ok(Label6Outcome::Eof);
        };
        rec.apply_line(ln, raw, KIND, input)?;
        if rec == crate::parser::ParamRecord::Out1 {
            crate::print::set_istdpr(input.out.istdpr);
        }
    }
    Ok(Label6Outcome::Next)
}

/// The per-call values of the parameters that the echo prints, as they
/// stand after the consistency adjustments and `res_adipar(1, ...)`
/// (`adipls.c.d.f:1266-1340`).
pub(super) struct Echo<'a> {
    pub input: &'a AdiplsInput,
    pub controls: &'a AdiplsControlState,
    pub ctl: &'a CtlSaved,
    pub el: f64,
    pub nsel: i32,
    pub itrsig: i32,
    pub iscan: i32,
    pub nsig: i32,
}

/// `write exec` (`adipls.c.d.f:1357-1487`).
#[allow(clippy::too_many_lines, clippy::many_single_char_names)]
pub(super) fn write_exec(e: &Echo<'_>) -> Result<(), AdiplsError> {
    let inp = e.input;
    let c = e.controls;
    let cr = &c.cadr_param;
    let ci = &c.cadi_param;
    let cc = &e.ctl.cincnt;
    let bcs = &e.ctl.bcs;
    let rot = &e.ctl.rot;
    let m = &inp.mod_ctrl;
    let o = &inp.out;
    let g = &inp.dgn;
    let cntrd = format!("{:<50}", inp.cntrd_raw);
    let ou = istdou();
    let pr = istdpr();
    wfmt(
        ou,
        "(//' ----------------------------------------------'//)",
        &[],
    )?;
    wlist(ou, &[fs(" cntrd")])?;
    wlist(ou, &[fs(&cntrd), fs(TAIL)])?;
    let s = &inp.cntrd;
    let l_mod = [
        fi(m.ifind),
        fr(m.xmod),
        fi(m.imlds),
        fi(m.in_step),
        fi(m.nprmod),
        fs(TAIL),
    ];
    let l_trn = [fr(m.xtrnct), fi(m.ntrnsf), fi(m.imdmod), fs(TAIL)];
    let l_osc = [
        fr(e.el),
        fi(e.nsel),
        fr(cr.els1),
        fr(cr.dels),
        fr(cr.dfsig1),
        fr(cr.dfsig2),
        fi(ci.nsig1),
        fi(ci.nsig2),
        fs(TAIL),
    ];
    let l_trial = [
        fi(e.itrsig),
        fr(cr.sig1),
        fi(ci.istsig),
        fi(ci.inomd1),
        fi(inp.osc.itrds),
        fs(TAIL),
    ];
    let l_scan = [fr(cr.dfsig), fi(e.nsig), fi(e.iscan), fr(cr.sig2), fs(TAIL)];
    let l_win = [
        fr(cr.eltrw1),
        fr(cr.eltrw2),
        fr(cr.sgtrw1),
        fr(cr.sgtrw2),
        fs(TAIL),
    ];
    let l_cst = [fr(inp.cst.cgrav), fs(TAIL)];
    let l_int1 = [
        fi(cc.iplneq),
        fi(cc.iturpr),
        fi(cc.icow),
        fr(inp.int_ctrl.alb),
        fs(TAIL),
    ];
    let l_int2 = [
        fi(bcs.istsbc),
        fr(bcs.fctsbc),
        fi(bcs.ibotbc),
        fr(bcs.fcttbc),
        fs(TAIL),
    ];
    let l_int3 = [
        fi(e.ctl.mdintg),
        fi(cc.iriche),
        fr(cc.xfit),
        fr(cc.fcnorm),
        fr(cc.eps),
        fr(cc.epssol),
        fi(cc.itmax),
        fr(cc.dsigre),
        fs(TAIL),
    ];
    let l_int4 = [
        fr(cc.fsig),
        fr(cc.dsigmx),
        fi(cc.irsevn),
        fr(cc.xmnevn),
        fi(cc.nftmax),
        fi(cc.itsord),
        fs(TAIL),
    ];
    let l_out2 = [
        fi(o.iper),
        fi(o.ivarf),
        fi(o.kvarf),
        fi(o.npvarf),
        fi(e.ctl.nfmode),
        fs(TAIL),
    ];
    let l_out3 = [
        fi(ci.irotkr),
        fi(c.coutpt.nprtkr),
        fi(c.coutpt.igm1kr),
        fi(c.coutpt.npgmkr),
        fi(o.ispcpr),
        fs(TAIL),
    ];
    let l_win2 = [
        fi(o.icaswn),
        fr(o.sigwn1),
        fr(o.sigwn2),
        fr(o.frqwn1),
        fr(o.frqwn2),
        fi(o.iorwn1),
        fi(o.iorwn2),
        fr(o.frlwn1),
        fr(o.frlwn2),
        fs(TAIL),
    ];
    let l_dgn1 = [
        fi(g.itssol),
        fi(g.idgtss),
        fi(cc.moddet),
        fi(g.iprdet),
        fi(g.npout),
        fs(TAIL),
    ];
    let l_dgn2 = [
        fi(cc.imstsl),
        fi(cc.imissl),
        fi(cc.imjssl),
        fi(g.idgnrk),
        fs(TAIL),
    ];
    if s.model {
        wlist(ou, &[fs(" ifind,xmod,imlds,in,nprmod")])?;
        wlist(ou, &l_mod)?;
        wlist(ou, &[fs(" xtrnct,ntrnsf,imdmod")])?;
        wlist(ou, &l_trn)?;
    }
    if s.osc {
        wlist(ou, &[fs(" el,nsel,els1,dels,dfsig1,dfsig2,nsig1,nsig2")])?;
        wlist(ou, &l_osc)?;
        wlist(ou, &[fs(" itrsig,sig1,istsig,inomd1,itrds")])?;
        wlist(ou, &l_trial)?;
        wlist(ou, &[fs(" dfsig,nsig,iscan,sig2")])?;
        wlist(ou, &l_scan)?;
        wlist(ou, &[fs(" eltrw1, eltrw2, sgtrw1, sgtrw2")])?;
        wlist(ou, &l_win)?;
    }
    if s.rot {
        wlist(ou, &[fs(" irotsl, em, nsem, ems1, dems")])?;
        wlist(
            ou,
            &[
                fi(rot.irotsl),
                fr(rot.em),
                fi(inp.rot.nsem),
                fr(inp.rot.ems1),
                fr(inp.rot.dems),
                fs(TAIL),
            ],
        )?;
    }
    if s.cst {
        wlist(ou, &[fs(" cgrav")])?;
        wlist(ou, &l_cst)?;
    }
    if s.int {
        wlist(ou, &[fs(" iplneq,iturpr,icow,alb")])?;
        wlist(ou, &l_int1)?;
        wlist(ou, &[fs(" istsbc,fctsbc,ibotbc,fcttbc")])?;
        wlist(ou, &l_int2)?;
        wlist(
            ou,
            &[fs(" mdintg,iriche,xfit,fcnorm,eps,epssol,itmax,dsigre")],
        )?;
        wlist(ou, &l_int3)?;
        wlist(ou, &[fs(" fsig,dsigmx,irsevn,xmnevn,nftmax,itsord")])?;
        wlist(ou, &l_int4)?;
    }
    if s.out {
        wlist(ou, &[fs(" istdpr,nout,nprcen,irsord,iekinr")])?;
        wlist(
            ou,
            &[
                fi(pr),
                fi(o.nout),
                fi(o.nprcen),
                fi(cc.irsord),
                fi(cc.iekinr),
                fs(TAIL),
            ],
        )?;
        wlist(ou, &[fs(" iper,ivarf,kvarf,npvarf,nfmode")])?;
        wlist(ou, &l_out2)?;
        wlist(ou, &[fs(" irotkr,nprtkr,igm1kr,npgmkr,ispcpr")])?;
        wlist(ou, &l_out3)?;
        wlist(
            ou,
            &[
                fs("icaswn, sigwn1, sigwn2, frqwn1, frqwn2, "),
                fs("iorwn1, iorwn2, frlwn1, frlwn2"),
            ],
        )?;
        wlist(ou, &l_win2)?;
    }
    if s.dgn {
        wlist(ou, &[fs(" itssol,idgtss,moddet,iprdet,npout")])?;
        wlist(ou, &l_dgn1)?;
        wlist(ou, &[fs(" imstsl,imissl,imjssl,idgnrk")])?;
        wlist(ou, &l_dgn2)?;
    }
    if pr != ou && pr > 0 {
        wlist(pr, &[fs("cntrd")])?;
        wlist(pr, &[fs(&cntrd), fs(TAIL)])?;
        wlist(pr, &[fs("ifind,xmod,imlds,in,nprmod")])?;
        wlist(pr, &l_mod)?;
        wlist(pr, &[fs("xtrnct,ntrnsf,imdmod")])?;
        wlist(pr, &l_trn)?;
        wlist(pr, &[fs("el,nsel,els1,dels,dfsig1,dfsig2,nsig1,nsig2")])?;
        wlist(pr, &l_osc)?;
        wlist(pr, &[fs("itrsig,sig1,istsig,inomd1,itrds")])?;
        wlist(pr, &l_trial)?;
        wlist(pr, &[fs("dfsig,nsig,iscan,sig2")])?;
        wlist(pr, &l_scan)?;
        wlist(pr, &[fs("eltrw1, eltrw2, sgtrw1, sgtrw2")])?;
        wlist(pr, &l_win)?;
        wlist(pr, &[fs(" cgrav")])?;
        wlist(pr, &l_cst)?;
        wlist(pr, &[fs("iplneq,iturpr,icow,alb")])?;
        wlist(pr, &l_int1)?;
        wlist(pr, &[fs("istsbc,fctsbc,ibotbc,fcttbc")])?;
        wlist(pr, &l_int2)?;
        wlist(
            pr,
            &[fs("mdintg,iriche,xfit,fcnorm,eps,epssol,itmax,dsigre")],
        )?;
        wlist(pr, &l_int3)?;
        wlist(pr, &[fs("fsig,dsigmx,irsevn,xmnevn,nftmax,itsord")])?;
        wlist(pr, &l_int4)?;
        wlist(pr, &[fs("nout,nprcen,irsord,iekinr")])?;
        wlist(
            pr,
            &[
                fi(o.nout),
                fi(o.nprcen),
                fi(cc.irsord),
                fi(cc.iekinr),
                fs(TAIL),
            ],
        )?;
        wlist(pr, &[fs("iper,ivarf,kvarf,npvarf,nfmode")])?;
        wlist(pr, &l_out2)?;
        wlist(pr, &[fs("irotkr,nprtkr,igm1kr,npgmkr,ispcpr")])?;
        wlist(pr, &l_out3)?;
        wlist(
            pr,
            &[
                fs("icaswn, sigwn1, sigwn2, frqwn1, frqwn2, "),
                fs("iorwn1, iorwn2, frlwn1, frlwn2"),
            ],
        )?;
        wlist(pr, &l_win2)?;
        wlist(pr, &[fs("itssol,idgtss,moddet,iprdet,npout")])?;
        wlist(pr, &l_dgn1)?;
        wlist(pr, &[fs("imstsl,imissl,imjssl,idgnrk")])?;
        wlist(pr, &l_dgn2)?;
        wfmt(pr, F125, &[])?;
    }
    Ok(())
}

/// `Ready to start for new mode. Write el` (`adipls.c.d.f:1846-1860`).
pub(super) fn new_mode(
    jstsig: i32,
    el: f64,
    sig: f64,
    irotsl: i32,
    em: f64,
) -> Result<(), AdiplsError> {
    let (ou, pr) = (istdou(), istdpr());
    if irotsl == 1 {
        wfmt(
            ou,
            "(/i5,'. Start iteration for l =',f10.3,' m =',f10.3,' trial sigma**2 =',1pe12.4)",
            &[fi(jstsig), fr(el), fr(em), fr(sig)],
        )?;
    } else {
        wfmt(
            ou,
            "(/i5,'. Start iteration for l =',f10.3,' trial sigma**2 =',1pe12.4)",
            &[fi(jstsig), fr(el), fr(sig)],
        )?;
    }
    if pr > 0 && pr != ou {
        wfmt(pr, F125, &[])?;
        if irotsl == 1 {
            wfmt(
                pr,
                "(//'     l   =',f12.7,'  m =',f12.7)",
                &[fr(el), fr(em)],
            )?;
        } else {
            wfmt(pr, "(//'     l   =',f12.7)", &[fr(el)])?;
        }
    }
    Ok(())
}

/// The values the diagnostics of `adipls.c.d.f:1862-1912` print.
pub(super) struct ModeFlags {
    pub alb: f64,
    pub fctsbc: f64,
    pub istsbc: i32,
    pub fulmod: bool,
    pub xtrnc1: f64,
    /// `ntrnsf .eq. nn`.
    pub truncated_surface: bool,
    /// `datmd1(1:2)` of `common/csumma/`.
    pub datmd1: [f64; 2],
}

/// The diagnostics of `adipls.c.d.f:1862-1912`: flags `idg924`, `idg926`,
/// `idg928`, `idg930` in that order.
#[allow(clippy::float_cmp)]
pub(super) fn mode_flags(
    idg: [bool; 4],
    iplneq: i32,
    m: &ModeFlags,
) -> Result<(), AdiplsError> {
    const FMTS: [&str; 4] = [
        "(/' ***** warning. cowling approximation is forced.',' icow has been reset to 2')",
        "(/' ***** warning. mdintg = 2 for full nonradial case'/' mdintg has been reset to 4')",
        "(/' ***** warning. mdintg = 4 for radial case or Cowling appr.'/' mdintg has been reset to 2')",
        "(/' ***** warning. xfit = -1 not allowed for radial',' oscillations. xfit reset to x(0.5*nn)')",
    ];
    let (ou, pr) = (istdou(), istdpr());
    for (flag, f) in idg.iter().zip(FMTS) {
        if *flag {
            wfmt(ou, f, &[])?;
        }
    }
    if pr > 0 && pr != ou {
        for (flag, f) in idg.iter().zip(FMTS) {
            if *flag {
                wfmt(pr, f, &[])?;
            }
        }
    }
    if iplneq == 1 {
        ou_then_pr("(//' plane-parallel equations')", &[])?;
    }
    if pr > 0 {
        if m.alb != 1.0 {
            wfmt(pr, "(//'  lambda=',f10.7)", &[fr(m.alb)])?;
        }
        if m.fctsbc != 0.0 {
            wfmt(
                pr,
                "(///' at outer boundary beta+/beta- =',f10.5)",
                &[fr(m.fctsbc)],
            )?;
        }
        if m.istsbc == 1 {
            wfmt(
                pr,
                "(/' surface mechanical boundary condition assumes',' isothermal atmosphere')",
                &[],
            )?;
        }
        wfmt(pr, "(/)", &[])?;
    }
    if !m.fulmod {
        ou_then_pr("(//' model truncated at x =',f10.7)", &[fr(m.xtrnc1)])?;
    }
    if m.truncated_surface {
        let f140 = "(//' at surface model stops at v/gamma1 =',1pe13.5,' and u =',e13.5)";
        let items = [fr(m.datmd1[0]), fr(m.datmd1[1])];
        if pr != ou && pr > 0 {
            wfmt(pr, f140, &items)?;
        }
        wfmt(ou, f140, &items)?;
    }
    Ok(())
}

/// The records of one `setlog` call after the header
/// (`adipls.c.d.f:2141-2170`, formats 105-190).
pub(super) fn setlog_entry(
    lg: i32,
    e: &AdiStatusLogEntry,
    eps: f64,
    epssol: f64,
) -> Result<(), AdiplsError> {
    wfmt(
        lg,
        "(/' ----------------------------------------------------'/' Mode l =',f6.1,' order =',i5,' nu =',1pe12.3,' microHz, sigma**2 =',e13.5)",
        &[fr(e.el), fi(e.iord), fr(e.nu_uhz), fr(e.sig)],
    )?;
    let (f, items): (&'static str, Vec<_>) = match e.istatus {
        1 => (
            "(' Error. Frequency iteration unconverged.'/' Last correction =',1pe13.5,' exceeds limit =',e13.5)",
            vec![fr(e.ddsig), fr(eps)],
        ),
        2 => (
            "(' Error. Eigenfunction iteration unconverged.'/' Last normalized misfit =',1pe13.5,' exceeds limit =',e13.5)",
            vec![fr(e.ddsol), fr(epssol)],
        ),
        3 => (
            "(' Warning: xfit changed to ',f10.5,' from standard value ',f10.5/'          to ensure convergence')",
            vec![fr(e.xfit1), fr(e.xfitst)],
        ),
        4 => (
            "(' Error in Richardson extrapolation. Orders =',2i5,' differ'/' Relative eigenfunction difference =',1pe13.5,' is excessive')",
            vec![fi(e.iord1), fi(e.iord2), fr(e.dsolrc)],
        ),
        5 => (
            "(' Warning in Richardson extrapolation. Orders =',2i5,' differ'/' Relative eigenfunction difference =',1pe13.5,' is acceptable')",
            vec![fi(e.iord1), fi(e.iord2), fr(e.dsolrc)],
        ),
        6 => (
            "(' Warning: xfit changed to ',f10.5,' from standard value ',f10.5/'          to obtain correct order in Richardson ','extrapolation')",
            vec![fr(e.xfit1), fr(e.xfitst)],
        ),
        7 => (
            "(' Error: computed order',i5,' disagrees with trial order',i5)",
            vec![fi(e.iord), fi(e.iordtr)],
        ),
        8 => (
            "(' Warning: xfit changed to ',f10.5,' from standard value ',f10.5/'          to obtain agreement in order')",
            vec![fr(e.xfit1), fr(e.xfitst)],
        ),
        9 => (
            "(' Error: With Richardson extrapolation,'/' gravitational potential corrections =',1p2e11.3,' differ excessively')",
            vec![fr(e.dsig1), fr(e.dsig2)],
        ),
        _ => return Ok(()),
    };
    wfmt(lg, f, &items)
}
