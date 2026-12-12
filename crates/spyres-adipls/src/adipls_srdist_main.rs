// SPDX-License-Identifier: GPL-3.0-or-later
//! Safe Rust port of the MESA 26.4.1 ADIPLS mesh redistribution driver
//! `srdist` (`adipls/adipack.c/adiajobs/sr/srdist.c.d.f:1-1407`, `#171`) as
//! `astero` calls it (`astero/private/adipls_support.f90:304-325`): the model
//! is passed in memory (`i_inout = 0`) and the parameters were read by the
//! first call (`i_paramset = 1`, parsed by
//! [`crate::parser::parse_redistrb_pruned_in`]).
//!
//! `srdist` declares `save` (`srdist.c.d.f:55`), and ADIPLS is compiled
//! without `-finit-*` options (`adipls/make/makefile_adipls:77-89`), so every
//! local starts as zero in `.bss` and keeps its value between calls.
//! [`SrdistState`] holds those values. Arrays keep the Fortran column-major
//! layout and are indexed from one as upstream does. The printed output of
//! the parameter-reading first call is [`srdist_parameter_call_records`].
//! [`srdist_with_units`] runs a later call with the units of
//! `common/cstdio/` and reproduces its printed output and files: the
//! `istdou`/`istdpr` diagnostics, `ttt.redistrb.out` (opened on `istdpr`
//! when it is not `6`, and closed on return, `:81-86, 1372-1381`),
//! `ttt.adimesh` (unit 99, `idiag = 1`, `:68, 631-641, 815-817, 866`) and
//! `ttt.xsi1`, `ttt.xsi2` (unit 98, `:979-989`). [`srdist`] runs the same
//! call without units, where the output goes to the print context of the
//! caller, if any. No MESA `26.4.1` test case makes these later calls:
//! `astero_adipls`, the one case that reads `redistrb.c.pruned.in`, passes
//! `do_restribute_mesh = .false.` from its `run_star_extras.f90`. The
//! numbers and the printed output are checked against MESA's own
//! `libadipls.a` on the stored `astero_adipls` models
//! (`tests/adipls/srdist_oracle.rs`).

#![allow(
    clippy::similar_names,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cognitive_complexity
)]

use crate::adipls_ofiles::{FortranUnits, UnitForm, UnitStatus, UnitWrite};
use crate::adipls_srdist::{
    cont_ccore, cont_rcore, rescale_mesh, resdsc, resexp, rseta4, stcvzb,
    test_mono, testcg,
};
use crate::error::AdiplsError;
use crate::gensr::{lir1, vinta, LirState};
use crate::gensr_ode::{lirt, rnmean, LirtState};
use crate::parser::RedistrbInput;
use crate::print::{fi, fr, fs, fu, wfmt, wlist};
use spyres_math::{libm_log, libm_pow};

/// `nnmax` of `srdist`'s local arrays (`adipls/adipack.c/adiajobs/adipr.incl:5`).
pub const SRDIST_NNMAX: usize = 20001;
/// `nnmax` of `common/comgrp/ omgrtp` as `setups_adi` declares it
/// (`adipls/adipack.c/adipls/setups_adi.c.d.f:35`, `adipls.c.d.incl:4`).
pub const COMGRP_NNMAX: usize = 20000;
/// Leading dimension `iww` of the work array `ww` (`srdist.c.d.f:42`).
const IWW: usize = 15;
/// Columns of `nsdisc(2,100)`, `xsdisc(2,100)` (`srdist.c.d.f:44`).
const KDISC_MAX: usize = 100;
/// Columns of `ninter(2,10)`, `nnew(2,10)` (`srdist.c.d.f:45`).
const KINTER_MAX: usize = 10;
/// Length of `danslp(iax)`, `iax = 10` (`srdist.c.d.f:42-45`).
const IAX: usize = 10;
/// Formats of the final monotonicity test (`srdist.c.d.f:1306-1323`).
const F_MONO: &str =
    "(//' **** Error in redistrb.',' New mesh non-monotonic at'/)";
const F_MONO_N: &str = "(' n =',i7,'  x = ',1pe13.5)";
/// Single-precision `0.1` promoted to double (`srdist.c.d.f:543`).
const SP_0P1: f64 = 0.1_f32 as f64;
/// Single-precision `1.e-5` promoted to double (`srdist.c.d.f:719`).
const SP_1E_M5: f64 = 1.0e-5_f32 as f64;
/// Single-precision `1.e-15` promoted to double (`srdist.c.d.f:771`).
const SP_1E_M15: f64 = 1.0e-15_f32 as f64;
/// Single-precision `1.e-4` promoted to double (`srdist.c.d.f:823-824`).
const SP_1E_M4: f64 = 1.0e-4_f32 as f64;

/// The `save`d values of `srdist` that a call can read before setting them
/// (`srdist.c.d.f:55`), together with the parameters read by the first call.
#[derive(Debug, Clone)]
pub struct SrdistState {
    /// Parameters of the first call (`srdist.c.d.f:217-348`). Later calls
    /// change `cg` (`testcg`, `:545`), `cn` (congruent mesh, `:478`) and
    /// `nsmth` (`rnmean` makes it odd, `:849`), and those changes persist.
    pub cfg: RedistrbInput,
    /// `nn_res`, the `nn` of the parameter input (`:235`).
    nn_res: i32,
    kinter: usize,
    ninter: [i64; 2 * KINTER_MAX],
    nnew: [i64; 2 * KINTER_MAX],
    kdisc: usize,
    nsdisc: [usize; 2 * KDISC_MAX],
    xsi: Vec<f64>,
    ww: Vec<f64>,
    pha1: f64,
    aar4: f64,
    /// `pdg`, printed for a point at `x = 0` (`:815`), where no statement of
    /// the call sets it.
    pdg: f64,
    alogpp: f64,
    lir: LirState,
    lirt: LirtState,
}

impl SrdistState {
    /// State after the parameter-reading first call (`i_paramset = 1`,
    /// `init_paramset = 0`, `srdist.c.d.f:353-367`), with every other `save`d
    /// local at its `.bss` value of zero.
    #[must_use]
    pub fn new(cfg: RedistrbInput) -> Self {
        Self {
            nn_res: cfg.nn,
            cfg,
            kinter: 0,
            ninter: [0; 2 * KINTER_MAX],
            nnew: [0; 2 * KINTER_MAX],
            kdisc: 0,
            nsdisc: [0; 2 * KDISC_MAX],
            xsi: vec![0.0_f64; SRDIST_NNMAX],
            ww: vec![0.0_f64; IWW * SRDIST_NNMAX],
            pha1: 0.0_f64,
            aar4: 0.0_f64,
            pdg: 0.0_f64,
            alogpp: 0.0_f64,
            lir: LirState::default(),
            lirt: LirtState::default(),
        }
    }
}

/// Arrays and dimensions of one `srdist` call (`srdist.c.d.f:1-2`).
///
/// `x(nh)`, `aa(iaa, nh)` are the input model and `xn`, `an(ian, .)` the
/// output, all flat and column-major with the lengths the caller allocated
/// (`astero` allocates exactly `nn` and `nn_redist` points). Rows of `aa`
/// that hold no defined value must be filled by the caller with values it
/// marks as unset afterwards; `srdist` only combines a row with itself.
#[derive(Debug)]
pub struct SrdistArrays<'a> {
    /// Old mesh `x(nh)`.
    pub x: &'a mut [f64],
    /// Old model `aa(iaa, nh)`.
    pub aa: &'a mut [f64],
    /// Global data `data(8)`.
    pub data: &'a mut [f64; 8],
    /// New mesh `xn`.
    pub xn: &'a mut [f64],
    /// New model `an(ian, .)`.
    pub an: &'a mut [f64],
    /// Number of old points `nh` (changed by `stcvzb`/`cont_rcore`).
    pub nh: &'a mut usize,
    /// Number of new points `nn` (reset from the input, `:378`).
    pub nn: &'a mut usize,
    /// Number of model variables `ivar`.
    pub ivar: usize,
    /// Leading dimension of `aa`.
    pub iaa: usize,
    /// Leading dimension of `an`.
    pub ian: usize,
    /// `common/comgrp/ isprtp`.
    pub isprtp: i32,
    /// `common/comgrp/ omgrtp(nnmax)`.
    pub omgrtp: &'a mut [f64],
    /// `common/cstdio/ istdpr`. [`srdist_with_units`] sets it to its
    /// `istdpr`.
    pub istdpr: i32,
    /// `i_inout`: `0` passes the model in memory (astero's calls); `1`
    /// is the file mode of `redistrb.c.d.x`, an explicit error
    /// ([`I_INOUT_FILES_ISSUE`]).
    pub i_inout: i32,
}

/// `istdpr_def` of `common/cstdio_def/` (`adipls/adipack.c/gensr/blstio.f:21-22`).
const ISTDPR_DEF: i32 = 6;

/// The records printed by the parameter-reading call `srdist(1, ...)` with
/// `i_inout = 0` and `init_paramset = 0` (`srdist.c.d.f:71-75, 213-232,
/// 335-366`), with the units `istdou` and `istdpr` of `common/cstdio/`:
/// the entry banner, before each `read` its prompt and the current values
/// of its variables, which are the defaults of `:98-195` (the
/// [`RedistrbInput`] default; the prompt of the third read follows the
/// `icase` just read), the discontinuity criterion message (`:335-341`),
/// `End parameter input` and the exit banner. `cfg` is the result of the
/// reads ([`crate::parser::parse_redistrb_pruned_in`]).
///
/// # Errors
/// [`AdiplsError::UnsupportedControl`] when `istdpr` is positive and not
/// `6`: upstream then reconnects unit `istdpr` to `ttt.redistrb.out`
/// (`:81-87`), which needs the unit table of
/// [`srdist_parameter_call_with_units`].
pub fn srdist_parameter_call_records(
    cfg: &RedistrbInput,
    istdou: i32,
    istdpr: i32,
    i_inout: i32,
) -> Result<Vec<UnitWrite>, AdiplsError> {
    if istdpr != ISTDPR_DEF && istdpr > 0 {
        return Err(AdiplsError::UnsupportedControl {
            control: "istdpr",
            message: format!(
                "istdpr = {istdpr}: the srdist parameter call with istdpr \
                 /= istdpr_def reconnects that unit to ttt.redistrb.out \
                 (srdist.c.d.f:81-87); use srdist_parameter_call_with_units"
            ),
        });
    }
    let (res, records) = crate::print::with_print(istdou, istdpr, || {
        parameter_call(cfg, &mut None, istdou, istdpr, i_inout)
    });
    res.map(|()| records)
}

/// The parameter call of [`srdist_parameter_call_records`] on the
/// connections of `units`, for any `istdpr`. With `istdpr` positive and not
/// `6`, `Change istdpr` goes to unit `istdpr` as it is connected before the
/// call, the unit is then reconnected to `ttt.redistrb.out`, and it stays
/// connected there: the parameter call returns before label 95, where later
/// calls close it (`srdist.c.d.f:81-87, 355-366`). Astero never makes this
/// call with `istdpr /= 6`: blstio's `istdpr = 6` still holds at its
/// parameter call (`astero/private/adipls_support.f90:358-361, 466-533`).
///
/// # Errors
/// The errors of the unit operations.
pub fn srdist_parameter_call_with_units(
    cfg: &RedistrbInput,
    units: &mut FortranUnits,
    istdou: i32,
    istdpr: i32,
    i_inout: i32,
) -> Result<(), AdiplsError> {
    let (res, rest) = crate::print::with_print(istdou, istdpr, || {
        parameter_call(cfg, &mut Some(&mut *units), istdou, istdpr, i_inout)
    });
    for w in &rest {
        units.write(w)?;
    }
    res
}

fn parameter_call(
    cfg: &RedistrbInput,
    units: &mut Option<&mut FortranUnits>,
    istdou: i32,
    istdpr: i32,
    i_inout: i32,
) -> Result<(), AdiplsError> {
    use crate::print::{fi, fr, fs, wfmt, wlist};
    let d = RedistrbInput::default();
    {
        const F_ENTER: &str = "(//' --------------------------------------------------'/' Entering srdist'/)";
        wfmt(istdou, F_ENTER, &[])?;
        if istdpr > 0 && istdpr != istdou {
            wfmt(istdpr, F_ENTER, &[])?;
        }
        // :81-87
        if istdpr != ISTDPR_DEF && istdpr > 0 {
            wfmt(istdpr, "(//' Change istdpr to',i3)", &[fi(istdpr)])?;
            wfmt(
                istdou,
                "(/' Opening standard print on unit',i3,' file ',a40)",
                &[fi(istdpr), fs("ttt.redistrb.out")],
            )?;
            open_unit(units, istdpr, "ttt.redistrb.out")?;
        }
        // :202-210: the two lines, then `call ofiles`.
        if i_inout == 1 {
            if istdpr > 0 {
                wlist(
                    istdpr,
                    &[fs(
                        "Files needed: input  model on unit idsin (default 2)",
                    )],
                )?;
                wlist(
                    istdpr,
                    &[fs(
                        "              output model on unit idsout (default 3)",
                    )],
                )?;
            }
            return Err(i_inout_files_error("199-210"));
        }
        wlist(istdou, &[fs("nn,icnmsh?")])?;
        wlist(istdou, &[fi(d.nn), fi(d.icnmsh)])?;
        wlist(
            istdou,
            &[fs("icase,icvzbn,nsmth,xdisc,dlxdsc,dlgrmx,cacvzb?")],
        )?;
        wlist(
            istdou,
            &[
                fi(d.icase),
                fi(d.icvzbn),
                fi(d.nsmth),
                fr(d.xdisc),
                fr(d.dlxdsc),
                fr(d.dlgrmx),
                fr(d.cacvzb),
            ],
        )?;
        let prompt = if cfg.icase < 100 {
            "cg,cx,ca,cdgr,cddgr,cdg,alphsf,adda4,accrmn?"
        } else {
            "cg,cx,ca,sig1,sig2,lmax,alphsf,adda4,accrmn?"
        };
        wlist(istdou, &[fs(prompt)])?;
        wlist(
            istdou,
            &[
                fr(d.cg),
                fr(d.cx),
                fr(d.ca),
                fr(d.cdgr),
                fr(d.cddgr),
                fr(d.cdg),
                fr(d.alphsf),
                fr(d.adda4),
                fr(d.accrmn),
            ],
        )?;
        wlist(istdou, &[fs("nout,cn,irsu,unew,iresa4   ?")])?;
        wlist(
            istdou,
            &[fi(d.nout), fr(d.cn), fi(d.irsu), fr(d.unew), fi(d.iresa4)],
        )?;
        wlist(istdou, &[fs("nmodel,kmodel,itsaml,ioldex,idsin,idsout?")])?;
        wlist(
            istdou,
            &[
                fi(d.nmodel),
                fi(d.kmodel),
                fi(d.itsaml),
                fi(d.ioldex),
                fi(d.idsin),
                fi(d.idsout),
            ],
        )?;
        // `:335-341`, before `ndisca` is raised to 20 (`:345`).
        if istdpr > 0 && cfg.ndisc < 0 {
            wfmt(
                istdpr,
                "(/' Using new discontinuity criterion, ndisc =',i4)",
                &[fi(cfg.ndisc.wrapping_neg())],
            )?;
        } else if istdpr > 0 && cfg.ndisc > 0 {
            wfmt(
                istdpr,
                "(/' **** Warning: using old discontinuity criterion,',' ndisc =',i4)",
                &[fi(cfg.ndisc)],
            )?;
        }
        wfmt(istdou, "(//' End parameter input')", &[])?;
        if istdpr > 0 {
            wfmt(istdpr, "(//' End parameter input')", &[])?;
        }
        if istdpr > 0 && istdou != istdpr {
            wfmt(
                istdpr,
                "(//' Exiting srdist'/' --------------------------------------------------'/)",
                &[],
            )?;
        }
        wfmt(
            istdou,
            "(//' Exiting srdist'/' --------------------------------------------------')",
            &[],
        )
    }
}

/// Deferred issue for `i_inout = 1`, the file-based mode of the standalone
/// `redistrb.c.d.x` that MESA 26.4.1 links without `blstio` (`#1693`).
pub const I_INOUT_FILES_ISSUE: &str = "#1693";

/// `i_inout = 1` (`srdist.c.d.f:199-210, 405-460, 1343-1352`): model input
/// and output through `ofiles` and `openfc`. Its only caller, the
/// standalone `redistrb.c.d.x`, is linked in MESA 26.4.1 without the
/// `blstio` block data, so `common/cstdio` is never set and the program
/// stops at the first `ofiles` read from unit 0; there is no defined
/// behaviour to reproduce (#1693, #169).
fn i_inout_files_error(lines: &str) -> AdiplsError {
    AdiplsError::UnsupportedControl {
        control: "i_inout",
        message: format!(
            "srdist with i_inout = 1 (srdist.c.d.f:{lines}) reads and writes \
             the model through ofiles/openfc; MESA 26.4.1's redistrb.c.d.x \
             never reaches it with common/cstdio set ({I_INOUT_FILES_ISSUE})"
        ),
    }
}

fn oob(what: &str, lines: &str) -> AdiplsError {
    AdiplsError::Solver {
        routine: "srdist",
        message: format!(
            "{what} (srdist.c.d.f:{lines}); upstream reads or writes outside \
             its arrays, which is undefined (#169)"
        ),
    }
}

/// gfortran `int()` of a `real(dp)` (`cvttsd2si`): truncation toward zero,
/// `-2147483648` when out of range or NaN.
fn fortran_int(v: f64) -> i32 {
    if v.is_nan() || v >= 2_147_483_648.0_f64 || v < -2_147_483_648.0_f64 {
        i32::MIN
    } else {
        v as i32
    }
}

/// Redistribute the mesh of a model, matching a later call of `srdist`
/// (`i_paramset = 1` after the parameter call, `i_inout = 0`,
/// `srdist.c.d.f:63-90, 370-1407`) without units: the printed records go
/// to the print context of the caller, if one is open, and the `open` and
/// `close` statements are skipped.
///
/// Returns `ierr_param`: `0`, or `-1` when the new mesh stays
/// non-monotonic after the linear retry (`:1134-1139`).
///
/// # Errors
///
/// [`AdiplsError::Solver`] where upstream reads or writes outside its
/// arrays or reads memory it never set: `nh` or `nn` beyond the allocated or
/// declared lengths, more than 100 discontinuities or 10 intervals,
/// `xn(ni1)` with the never-set `ni1 = 0` (`:830`, #169), new-model points
/// that no interpolation reached, and printed points beyond the model; and
/// the errors of the helper routines.
pub fn srdist(
    st: &mut SrdistState,
    a: &mut SrdistArrays<'_>,
) -> Result<i32, AdiplsError> {
    srdist_impl(st, a, &mut None)
}

/// [`srdist`] with the units of `common/cstdio/` (`istdou`, `istdpr`) and
/// the connections of `units`: the records go to the files their units are
/// connected to at each statement, an unconnected unit opens `fort.<unit>`
/// as gfortran does, and `srdist`'s `open` and `close` statements act on
/// `units`. `astero` makes these calls with `istdou = istdpr` on
/// `adipls.stdout` (`astero/private/adipls_support.f90:365-382`), so
/// `srdist` reconnects that unit to `ttt.redistrb.out` and closes it on
/// return (`:81-86, 1379`).
///
/// # Errors
///
/// The errors of [`srdist`] and of the unit operations.
pub fn srdist_with_units(
    st: &mut SrdistState,
    a: &mut SrdistArrays<'_>,
    units: &mut FortranUnits,
    istdou: i32,
    istdpr: i32,
) -> Result<i32, AdiplsError> {
    a.istdpr = istdpr;
    let (res, rest) = crate::print::with_print(istdou, istdpr, || {
        srdist_impl(st, a, &mut Some(&mut *units))
    });
    for w in &rest {
        units.write(w)?;
    }
    res
}

/// `open(unit, file=name, status='unknown')` when there are units.
fn open_unit(
    units: &mut Option<&mut FortranUnits>,
    unit: i32,
    name: &str,
) -> Result<(), AdiplsError> {
    if let Some(u) = units.as_deref_mut() {
        u.open(unit, name, UnitStatus::Unknown, UnitForm::Formatted)?;
    }
    Ok(())
}

/// `close(unit)` when there are units.
fn close_unit(
    units: &mut Option<&mut FortranUnits>,
    unit: i32,
) -> Result<(), AdiplsError> {
    if let Some(u) = units.as_deref_mut() {
        u.close(unit)?;
    }
    Ok(())
}

/// The entry of `srdist` (`:63-86`), the call proper, and the common
/// return point, label 95 (`:1372-1381`).
fn srdist_impl(
    st: &mut SrdistState,
    a: &mut SrdistArrays<'_>,
    units: &mut Option<&mut FortranUnits>,
) -> Result<i32, AdiplsError> {
    const F_ENTER: &str = "(//' --------------------------------------------------'/' Entering srdist'/)";
    let ou = crate::print::istdou();
    let pr = a.istdpr;
    wfmt(ou, F_ENTER, &[])?;
    if pr > 0 && pr != ou {
        wfmt(pr, F_ENTER, &[])?;
    }
    // :80-87, with `i_paramset = 1`.
    if pr != ISTDPR_DEF && pr > 0 {
        wfmt(pr, "(//' Change istdpr to',i3)", &[fi(pr)])?;
        wfmt(
            ou,
            "(/' Opening standard print on unit',i3,' file ',a40)",
            &[fi(pr), fs("ttt.redistrb.out")],
        )?;
        open_unit(units, pr, "ttt.redistrb.out")?;
    }
    let ierr_param = srdist_body(st, a, units, ou, pr)?;
    // Label 95.
    if pr > 0 && ou != pr {
        wfmt(
            pr,
            "(//' Exiting srdist'/' --------------------------------------------------'/)",
            &[],
        )?;
    }
    wfmt(
        ou,
        "(//' Exiting srdist'/' --------------------------------------------------')",
        &[],
    )?;
    if pr != ISTDPR_DEF && pr > 0 {
        close_unit(units, pr)?;
    }
    Ok(ierr_param)
}

/// `srdist` from label 6 (`:370-1340`) with `i_inout = 0`; returns
/// `ierr_param`.
fn srdist_body(
    st: &mut SrdistState,
    a: &mut SrdistArrays<'_>,
    units: &mut Option<&mut FortranUnits>,
    ou: i32,
    pr: i32,
) -> Result<i32, AdiplsError> {
    let iaa = a.iaa;
    let ian = a.ian;
    let ivar = a.ivar;
    let isprtp = a.isprtp;
    macro_rules! x {
        ($n:expr) => {
            a.x[($n) - 1]
        };
    }
    macro_rules! aa {
        ($i:expr, $n:expr) => {
            a.aa[(($n) - 1) * iaa + ($i) - 1]
        };
    }
    macro_rules! an {
        ($i:expr, $n:expr) => {
            a.an[(($n) - 1) * ian + ($i) - 1]
        };
    }
    macro_rules! xn {
        ($n:expr) => {
            a.xn[($n) - 1]
        };
    }
    macro_rules! xsi {
        ($n:expr) => {
            st.xsi[($n) - 1]
        };
    }

    let cap_x = a.x.len();
    let cap_xn = a.xn.len();
    if a.aa.len() < iaa * cap_x || a.an.len() < ian * cap_xn {
        return Err(oob("aa or an shorter than its declared shape", "1-2"));
    }

    // srdist.c.d.f:373-378
    let icase = st.cfg.icase;
    let icase0 = if icase >= 100 { icase % 10 } else { 0 };
    let nn_i = st.nn_res;
    // :380-403
    if pr > 0 {
        let c = &st.cfg;
        wlist(pr, &[fs("nn,icnmsh")])?;
        wlist(pr, &[fi(nn_i), fi(c.icnmsh)])?;
        wlist(pr, &[fs("icase,icvzbn,nsmth,ndisc,dlxdsc,dlgrmx,cacvzb")])?;
        wlist(
            pr,
            &[
                fi(c.icase),
                fi(c.icvzbn),
                fi(c.nsmth),
                fi(c.ndisc),
                fr(c.dlxdsc),
                fr(c.dlgrmx),
                fr(c.cacvzb),
            ],
        )?;
        let prompt = if c.icase < 100 {
            "cg,cx,ca,cdgr,cddgr,cdg,alphsf,adda4,accrmn"
        } else {
            "cg,cx,ca,sig1,sig2,lmax,alphsf,adda4,accrmn"
        };
        wlist(pr, &[fs(prompt)])?;
        wlist(
            pr,
            &[
                fr(c.cg),
                fr(c.cx),
                fr(c.ca),
                fr(c.cdgr),
                fr(c.cddgr),
                fr(c.cdg),
                fr(c.alphsf),
                fr(c.adda4),
                fr(c.accrmn),
            ],
        )?;
        wlist(pr, &[fs("nout,cn,irsu,unew,iresa4   ")])?;
        wlist(
            pr,
            &[fi(c.nout), fr(c.cn), fi(c.irsu), fr(c.unew), fi(c.iresa4)],
        )?;
        wlist(pr, &[fs("nmodel,kmodel,itsaml,ioldex,idsin,idsout")])?;
        wlist(
            pr,
            &[
                fi(c.nmodel),
                fi(c.kmodel),
                fi(c.itsaml),
                fi(c.ioldex),
                fi(c.idsin),
                fi(c.idsout),
            ],
        )?;
    }
    // Label 7 (:405).
    if a.i_inout == 1 {
        return Err(i_inout_files_error("405-460"));
    }
    let mut nn = usize::try_from(nn_i)
        .map_err(|_| oob("nn = nn_res is not positive", "378"))?;
    let mut nh = *a.nh;
    if nh < 3 || nh > cap_x || nh > SRDIST_NNMAX {
        return Err(oob(
            &format!("nh = {nh} outside the model arrays"),
            "409-563",
        ));
    }

    // :411-418, the MESA syndrome of a non-zero innermost x.
    if x!(1) != 0.0_f64 && (aa!(2, 1) == 0.0_f64 || aa!(4, 1) == 0.0_f64) {
        // `write(istdpr, ...)` and `write(isterr, ...)`, where `isterr` is an
        // undeclared, `save`d local of `.bss` value zero (standard error).
        const F: &str = "(//' ***** Reset x(1) from',1pe13.5,' to 0')";
        wfmt(pr, F, &[fr(x!(1))])?;
        wfmt(0, F, &[fr(x!(1))])?;
        x!(1) = 0.0_f64;
    }
    let ix = ivar + 1;
    let ixrot = if isprtp != 0 { ix + 1 } else { ix };
    if ixrot > iaa || ixrot > ian {
        return Err(oob("ixrot beyond the leading dimension", "419-424"));
    }
    // :426
    if st.cfg.iresa4 >= 1 {
        rseta4(a.x, a.aa, nh, &mut a.data[..], iaa, st.cfg.iresa4)?;
    }
    // :428-434
    if st.cfg.iresa4 == -1 {
        let dat6 = (aa!(4, 2) + aa!(2, 2)) / (x!(2) * x!(2));
        if pr > 0 {
            wfmt(
                pr,
                "(//' ***** Warning. data(6) reset from',1pe13.5,' to',e13.5)",
                &[fr(a.data[5]), fr(dat6)],
            )?;
        }
        a.data[5] = dat6;
    }
    // :436-449
    let mut icvzb1 = 0_i32;
    let mut ncbh = 0_usize;
    let (mut xcb1, mut xcb2) = (0.0_f64, 0.0_f64);
    if st.cfg.icvzbn >= 1 {
        stcvzb(a.x, a.aa, &mut nh, iaa, &mut ncbh)?;
        if ncbh > 0 {
            icvzb1 = st.cfg.icvzbn;
            if ncbh < 5 || ncbh + 4 > nh {
                return Err(oob("x(ncbh -/+ 4) outside the mesh", "443-444"));
            }
            xcb1 = x!(ncbh - 4);
            xcb2 = x!(ncbh + 4);
            nn = nn
                .checked_sub(1)
                .ok_or_else(|| oob("nn - 1 below zero", "448"))?;
        }
    }
    if nh > cap_xn || nh > SRDIST_NNMAX {
        return Err(oob(
            &format!("xn(n), an(1,n) written for n up to nh = {nh}"),
            "839, 911",
        ));
    }
    if isprtp != 0 && nh > a.omgrtp.len() {
        return Err(oob("omgrtp(n) beyond common/comgrp/", "479, 913, 952"));
    }

    // srdist.c.d.f:518-529, congruent mesh.
    if st.cfg.icnmsh == 1 {
        // `go to 30` skips the setting of `kinter`, `ninter` and `nnew`
        // (:889-972), so label 30 runs on whatever those saved integers
        // hold. Unless an earlier call of a non-congruent parameter set
        // left them, they were never assigned, which is undefined (#169).
        if st.kinter == 0 {
            return Err(AdiplsError::Solver {
                routine: "srdist",
                message: "congruent mesh (icnmsh = 1) with kinter, ninter and \
                          nnew never set (srdist.c.d.f:528, 889-972); \
                          upstream interpolates on unassigned integers, \
                          which is undefined (#169)"
                    .to_string(),
            });
        }
        st.cfg.cn = x!(2) / (x!(3) - x!(2)) + 1.0_f64;
        xsi!(1) = 0.0_f64;
        // `(nn-1)/float(nh-1)` is a default-real division (`:474`).
        let dxsi = f64::from(((nn as i64 - 1) as f32) / ((nh - 1) as f32));
        xsi!(2) = st.cfg.cn + 1.0_f64 + dxsi;
        for n in 1..=nh {
            if n > 2 {
                xsi!(n) = xsi!(n - 1) + dxsi;
            }
            aa!(ix, n) = x!(n);
            if isprtp != 0 {
                aa!(ixrot, n) = a.omgrtp[n - 1];
            }
        }
    } else {
        redistribute_integrand(st, a, units, &mut nh, nn, ix, ixrot, pr, ou)?;
    }

    // Label 30 (srdist.c.d.f:970-1181): interpolate to the new mesh.
    let mut an_set = vec![false; cap_xn];
    for i in 1..=5 {
        an!(i, 1) = aa!(i, 1);
    }
    an_set[0] = true;
    xn!(1) = x!(1);
    let (n0, mut xs) = if x!(1) == 0.0_f64 {
        aa!(2, 1) = a.data[4];
        aa!(4, 1) = a.data[5] - a.data[4];
        (2_usize, st.cfg.cn + 1.0_f64)
    } else {
        (1_usize, 0.0_f64)
    };
    for n in n0..=nh {
        let x2 = x!(n) * x!(n);
        aa!(2, n) /= x2;
        aa!(4, n) /= x2;
    }
    // :996-1011
    let singsf = a.data[6] >= 0.0_f64;
    let nh1 = nh - 1;
    if singsf {
        for n in 1..=nh1 {
            let x1 = 1.0_f64 - x!(n);
            aa!(2, n) *= x1;
            aa!(4, n) *= x1;
            if a.data[6] > 0.0_f64 {
                aa!(5, n) /= libm_pow(x1, a.data[6]);
            }
        }
        aa!(2, nh) = aa!(2, nh1);
        for j in 4..=ivar {
            aa!(j, nh) = aa!(j, nh1);
        }
    }
    // :1013-1016
    let (mut nncbh, mut xscbh) = (0_usize, 0.0_f64);
    if icvzb1 == 2 {
        nncbh = nh + 1 - ncbh;
        xscbh = xsi!(ncbh);
    }
    // :1018-1022
    let xn1_org = xn!(1);
    let inter = lir1(
        x!(3),
        &a.x[..nh],
        &mut a.xn[..],
        &st.xsi,
        1,
        1,
        nh,
        1,
        &mut st.lir,
    );
    if inter < 0 {
        return Err(oob(
            "lir1 left xn(1) unset (nt < 2 or equal ends)",
            "1019",
        ));
    }
    let xsilin = xn!(1);
    xn!(1) = xn1_org;
    if pr > 0 {
        wfmt(
            pr,
            "(/' At xsi =',1pe13.5,' we get meshpoint no 3 in original model'/)",
            &[fr(xsilin)],
        )?;
    }

    // :1025-1160
    for kint in 1..=st.kinter {
        let nw1 = if kint == 1 {
            n0
        } else {
            let v = idx(st.nnew[2 * (kint - 1)], "1030")?;
            xs = (v - 1) as f64;
            v
        };
        let nw2 = idx(st.nnew[2 * (kint - 1) + 1], "1033")?;
        let mut ni = 1_i32;
        let mut n1 = idx(st.ninter[2 * (kint - 1)], "1035")?;
        let n2 = idx(st.ninter[2 * (kint - 1) + 1], "1036")?;
        let nhk = (n2 + 1)
            .checked_sub(n1)
            .ok_or_else(|| oob("ninter(2,k) < ninter(1,k) - 1", "1037"))?;
        let mut nst = n1;
        let mut nni = nhk;
        if nw2 > cap_xn || nw2 > a.omgrtp.len() {
            return Err(oob("new point beyond xn, an or omgrtp", "1050-1090"));
        }
        // :1044-1053
        if pr > 0 {
            wlist(
                pr,
                &[
                    fs("n1, n2, nhk, nst, nni, nw1, nw2, xs"),
                    fu(n1),
                    fu(n2),
                    fu(nhk),
                    fu(nst),
                    fu(nni),
                    fu(nw1),
                    fu(nw2),
                    fr(xs),
                ],
            )?;
            wlist(pr, &[fs("xsi(nst) ="), fr(xsi!(nst))])?;
            wlist(pr, &[fs("n, x, xsi, a4")])?;
            if nst + 10 > cap_x {
                return Err(oob("x(n) printed beyond the model", "1051-1052"));
            }
            let mut items = Vec::with_capacity(4 * 11);
            for n in nst..=nst + 10 {
                items.push(fu(n));
                items.push(fr(x!(n)));
                items.push(fr(xsi!(n)));
                items.push(fr(aa!(4, n) * x!(n) * x!(n)));
            }
            wfmt(pr, "(i5,0p2f13.5,1pe13.5)", &items)?;
        }
        for n in nw1..=nw2 {
            xs += 1.0_f64;
            if icvzb1 == 2 {
                if xs <= xscbh {
                    nst = 1;
                    nni = ncbh;
                } else {
                    if nst == 1 {
                        ni = 1;
                    }
                    nst = ncbh;
                    nni = nncbh;
                }
            }
            let inter = interp(
                st, a, n, xs, nst, nni, ni, icase, icase0, xsilin, ixrot,
            )?;
            ni = 2;
            xn!(n) = an!(ix, n);
            an_set[n - 1] = true;
            // :1088-1089, without a sign test on `istdpr`.
            if inter == 10 {
                wlist(pr, &[fs("Linear interpolation at x ="), fr(xn!(n))])?;
            }
            a.omgrtp[n - 1] = if isprtp != 0 { an!(ixrot, n) } else { 0.0_f64 };
            if n - nw1 <= 5 && pr > 0 {
                let a4 = an!(4, n) * xn!(n) * xn!(n);
                wlist(pr, &[fu(n), fr(xs), fr(xn!(n)), fr(a4)])?;
            }
            // :1103-1121, non-monotonic: retry with linear interpolation.
            if n > nw1 && xn!(n) <= xn!(n - 1) {
                if pr > 0 {
                    wfmt(
                        pr,
                        "(//' ***** error in redistrb at n =',i6/'       xn(n) = ',f12.7,'  .le. xn(n-1) =',f12.7)",
                        &[fu(n), fr(xn!(n)), fr(xn!(n - 1))],
                    )?;
                }
                ni = 1;
                lir1_col(st, a, xs - 1.0_f64, nst, nni, n - 1, ixrot, ni)?;
                lir1_col(st, a, xs, nst, nni, n, ixrot, ni)?;
                xn!(n - 1) = an!(ix, n - 1);
                xn!(n) = an!(ix, n);
                if pr > 0 {
                    wfmt(
                        pr,
                        "(/' Try resetting with linear interpolation. n, x:'/(i5,f10.5))",
                        &[fu(n - 1), fr(xn!(n - 1)), fu(n), fr(xn!(n))],
                    )?;
                }
                if xn!(n) <= xn!(n - 1) {
                    // :1116-1119: both writes go to `istdou`.
                    const F142: &str = "(/' ***** Error. Problems with non-monotonicity in sredist')";
                    wfmt(ou, F142, &[])?;
                    if pr > 0 && pr != ou {
                        wfmt(ou, F142, &[])?;
                    }
                    return Ok(-1);
                }
            }
            // :1124-1159, icvzbn = 1: linear A4 near the envelope base.
            if icvzb1 == 1 && xn!(n) >= xcb1 && xn!(n) <= xcb2 {
                loop {
                    if n1 + 1 > SRDIST_NNMAX {
                        return Err(oob("xsi(n1+1) beyond nnmax", "1150-1152"));
                    }
                    if xsi!(n1) <= xs && xs < xsi!(n1 + 1) {
                        break;
                    }
                    n1 += 1;
                }
                if n1 + 1 > nh {
                    return Err(oob("aa(4, n1+1) beyond the model", "1157"));
                }
                let fct2 = (xs - xsi!(n1)) / (xsi!(n1 + 1) - xsi!(n1));
                let fct1 = 1.0_f64 - fct2;
                let an41 = fct1 * aa!(4, n1) + fct2 * aa!(4, n1 + 1);
                an!(4, n) = an41;
            }
        }
    }

    if pr > 0 {
        wfmt(pr, "(//' End normal pass'/)", &[])?;
    }
    // srdist.c.d.f:1164-1255, discontinuity regions.
    let ndisca = st.cfg.ndisca;
    let kdisc = st.kdisc;
    if ndisca > 0 && kdisc > 0 {
        discontinuities(st, a, ivar, ixrot, &mut an_set, pr)?;
    }

    // Every new point read below must have been set (`an` is allocated
    // uninitialised by the caller).
    if nn > cap_xn {
        return Err(oob(
            &format!("nn = {nn} beyond the new arrays"),
            "1257-1260",
        ));
    }
    if let Some(k) = an_set[..nn].iter().position(|s| !s) {
        return Err(oob(
            &format!("new point {} was never interpolated", k + 1),
            "1257-1260",
        ));
    }
    // :1257-1264
    for n in n0..=nn {
        let x2 = xn!(n) * xn!(n);
        an!(2, n) *= x2;
        an!(4, n) *= x2;
    }
    for n in n0..=nh {
        let x2 = x!(n) * x!(n);
        aa!(2, n) *= x2;
        aa!(4, n) *= x2;
    }
    // :1272-1293
    if singsf {
        let nn1 = nn - 1;
        for n in 1..=nn1 {
            let xn1 = 1.0_f64 - xn!(n);
            an!(2, n) /= xn1;
            an!(4, n) /= xn1;
            if a.data[6] > 0.0_f64 {
                an!(5, n) *= libm_pow(xn1, a.data[6]);
            }
        }
        an!(2, nn) = 0.0_f64;
        an!(4, nn) = 0.0_f64;
        if a.data[6] != 0.0_f64 {
            an!(5, nn) = 0.0_f64;
        }
        for n in 1..=nh1 {
            let x1 = 1.0_f64 - x!(n);
            aa!(2, n) /= x1;
            aa!(4, n) /= x1;
            aa!(5, n) *= libm_pow(x1, a.data[6]);
        }
        aa!(2, nh) = 0.0_f64;
        aa!(4, nh) = 0.0_f64;
        aa!(5, nh) = 0.0_f64;
    }
    // :1295
    if x!(1) == 0.0_f64 {
        let data = *a.data;
        resexp(a.x, a.aa, iaa, a.xn, a.an, nn, ian, &data, st.cfg.ioldex)?;
    }
    // :1297
    if icvzb1 >= 1 {
        let mut ncb = 0_usize;
        stcvzb(a.xn, a.an, &mut nn, ian, &mut ncb)?;
    }
    // :1299-1302
    let nout = st.cfg.nout;
    if nout > 0 && pr > 0 {
        let ndn = (nn / nout as usize).max(1);
        let mut items: Vec<_> = a.data.iter().map(|&v| fr(v)).collect();
        for n in (1..=nn).step_by(ndn) {
            items.push(fu(n));
            items.push(fr(xn!(n)));
            for i in 1..=5 {
                items.push(fr(an!(i, n)));
            }
        }
        wfmt(
            pr,
            "(///' model on new mesh.'//' data:',1p8e13.5//' n,x,aa(1-5):'//(i5,0pf10.7,1p5e13.5))",
            &items,
        )?;
    }
    // :1306-1323, the final monotonicity test; with i_inout = 0 the model
    // is not written (:1325-1338). `istder` is 0 (`blstio.f:19-20`).
    let mut first = true;
    for n in 2..=nn {
        if xn!(n) <= xn!(n - 1) {
            if first {
                first = false;
                wfmt(0, F_MONO, &[])?;
                wfmt(ou, F_MONO, &[])?;
                if pr > 0 && pr != ou {
                    wfmt(pr, F_MONO, &[])?;
                }
            }
            let items = [fu(n), fr(xn!(n))];
            wfmt(0, F_MONO_N, &items)?;
            wfmt(ou, F_MONO_N, &items)?;
            if pr > 0 && pr != ou {
                wfmt(pr, F_MONO_N, &items)?;
            }
        }
    }
    *a.nh = nh;
    *a.nn = nn;
    Ok(0)
}

fn idx(v: i64, line: &str) -> Result<usize, AdiplsError> {
    usize::try_from(v)
        .ok()
        .filter(|&u| u >= 1)
        .ok_or_else(|| oob(&format!("saved interval index {v} below 1"), line))
}

/// The `lir1`/`lirt` choice of the main interpolation loop
/// (`srdist.c.d.f:1080-1086`) for new point `n`; returns `inter`.
fn interp(
    st: &mut SrdistState,
    a: &mut SrdistArrays<'_>,
    n: usize,
    xs: f64,
    nst: usize,
    nni: usize,
    ni: i32,
    icase: i32,
    icase0: i32,
    xsilin: f64,
    ixrot: usize,
) -> Result<i32, AdiplsError> {
    if nst + nni - 1 > a.x.len().min(SRDIST_NNMAX) {
        return Err(oob("interpolation table beyond the model", "1080-1086"));
    }
    let iaa = a.iaa;
    let ian = a.ian;
    let zi = &st.xsi[nst - 1..];
    let yi = &a.aa[(nst - 1) * iaa..];
    let y = &mut a.an[(n - 1) * ian..];
    let inter =
        if (icase >= 100 && icase0 == 0) || (icase >= 200 && xs <= xsilin) {
            lir1(xs, zi, y, yi, ixrot, iaa, nni, ni, &mut st.lir)
        } else {
            lirt(xs, zi, y, yi, ixrot, iaa, nni, ni, &mut st.lirt)
        };
    if inter < 0 {
        return Err(oob(
            "lir1/lirt left an(., n) unset (nt < 2 or equal ends)",
            "1080-1086",
        ));
    }
    Ok(inter)
}

/// `call lir1(z, xsi(nst), an(1,n), aa(1,nst), ixrot, iaa, nni, ni, inter)`
/// (`srdist.c.d.f:1108-1111`).
fn lir1_col(
    st: &mut SrdistState,
    a: &mut SrdistArrays<'_>,
    z: f64,
    nst: usize,
    nni: usize,
    n: usize,
    ixrot: usize,
    ni: i32,
) -> Result<(), AdiplsError> {
    let iaa = a.iaa;
    let ian = a.ian;
    let inter = lir1(
        z,
        &st.xsi[nst - 1..],
        &mut a.an[(n - 1) * ian..],
        &a.aa[(nst - 1) * iaa..],
        ixrot,
        iaa,
        nni,
        ni,
        &mut st.lir,
    );
    if inter < 0 {
        return Err(oob("lir1 left an(., n) unset", "1108-1111"));
    }
    Ok(())
}

/// The integrand, discontinuity search, integration and scaling of `xsi`
/// (`srdist.c.d.f:484-968`) for a mesh that is not congruent.
fn redistribute_integrand(
    st: &mut SrdistState,
    a: &mut SrdistArrays<'_>,
    units: &mut Option<&mut FortranUnits>,
    nh_io: &mut usize,
    nn: usize,
    ix: usize,
    ixrot: usize,
    pr: i32,
    ou: i32,
) -> Result<(), AdiplsError> {
    let iaa = a.iaa;
    let ian = a.ian;
    let isprtp = a.isprtp;
    let mut nh = *nh_io;
    macro_rules! x {
        ($n:expr) => {
            a.x[($n) - 1]
        };
    }
    macro_rules! aa {
        ($i:expr, $n:expr) => {
            a.aa[(($n) - 1) * iaa + ($i) - 1]
        };
    }
    macro_rules! an {
        ($i:expr, $n:expr) => {
            a.an[(($n) - 1) * ian + ($i) - 1]
        };
    }
    macro_rules! xn {
        ($n:expr) => {
            a.xn[($n) - 1]
        };
    }
    macro_rules! xsi {
        ($n:expr) => {
            st.xsi[($n) - 1]
        };
    }
    macro_rules! ww {
        ($i:expr, $n:expr) => {
            st.ww[(($n) - 1) * IWW + ($i) - 1]
        };
    }
    let icase = st.cfg.icase;
    let data = *a.data;

    // :486
    if st.cfg.irsu > 0 {
        aa!(5, 2) = st.cfg.unew;
    }
    // :490-500
    if x!(1) == 0.0_f64 && aa!(1, 1) <= aa!(1, 2) {
        let xs2 = x!(2) * x!(2);
        let xs3 = x!(3) * x!(3);
        let a1c = (xs3 * aa!(1, 2) - xs2 * aa!(1, 3)) / (xs3 - xs2);
        if pr > 0 {
            wfmt(
                pr,
                "(//' ***** Warning. Central A1 changed from',1pe13.5,' to ',e13.5)",
                &[fr(aa!(1, 1)), fr(a1c)],
            )?;
        }
        aa!(1, 1) = a1c;
    }
    // :502-505
    if st.cfg.itstcg > 0 {
        testcg(a.x, a.aa, iaa, nh, SP_0P1, &mut st.cfg.cg)?;
    }
    // :507-511
    let cg = st.cfg.cg;
    let mut fnr = 1.0_f64 / (1.0_f64 + cg);
    let mut cgr = fnr * cg;
    let mut car = fnr * st.cfg.ca;
    let mut kdisc = 0_usize;
    let mut ndsp = -1_i64;
    // :513-524
    let cadda4 = if st.cfg.adda4 > 0.0_f64 && icase < 100 {
        let mut nrcz = 0_usize;
        for n in 2..=nh {
            if aa!(4, n) > 0.0_f64 && nrcz == 0 {
                nrcz = n;
            }
        }
        if nrcz + 2 > nh {
            return Err(oob("aa(4, nrcz+2) beyond the model", "519"));
        }
        let xr = x!(nrcz + 2);
        let cadda4 = st.cfg.adda4 * aa!(4, nrcz + 2) / (xr * xr);
        if pr > 0 {
            wfmt(
                pr,
                "(//' Addition term to A(4,.)/x**2 set to',1pe13.5)",
                &[fr(cadda4)],
            )?;
        }
        cadda4
    } else {
        0.0_f64
    };
    // :527-626
    // `sig1`, `sig2`, `lmax`, `hcore` and `nxcore` are `save`d locals that
    // only the `icase >= 100` branch sets; `ttt.adimesh` prints them
    // (:632-637), as `.bss` zeros for `icase < 100`.
    let (mut sig1, mut sig2, mut lmax) = (0.0_f64, 0.0_f64, 0_i32);
    let (mut hcore, mut nxcore) = (0.0_f64, 0_i64);
    let cx1;
    if icase >= 100 {
        sig1 = if st.cfg.cdgr > 0.0_f64 {
            st.cfg.cdgr
        } else {
            5.0_f64.sqrt()
        };
        sig2 = if st.cfg.cddgr > 0.0_f64 {
            st.cfg.cddgr
        } else {
            0.5_f64 * (aa!(1, nh) * aa!(2, nh)).sqrt() * aa!(3, nh)
        };
        lmax = if st.cfg.cdg > 0.0_f64 {
            fortran_int(st.cfg.cdg)
        } else {
            2
        };
        let s12 = sig1 * sig2;
        cgr = cg * cg * f64::from(lmax) * f64::from(lmax.wrapping_add(1))
            / (s12 * s12);
        if icase >= 200 {
            car = 1.0_f64;
            cx1 = 0.0_f64;
        } else {
            car = st.cfg.ca / (sig1 * sig2);
            cx1 = st.cfg.cx;
        }
        fnr = 1.0_f64;
        (hcore, nxcore) = cont_ccore(st.cfg.adda4, cgr, a.x, a.aa, nh, iaa)?;
        if pr > 0 {
            wfmt(
                pr,
                "(// ' Use new mesh formulation, icase =', i4/' sig1, sig2 =',2f8.2,' lmax =',i4/' cgr =', 1pe13.5,' car =', e13.5/' hcore =',e13.5,'  nxcore =',i6)",
                &[
                    fi(icase),
                    fr(sig1),
                    fr(sig2),
                    fi(lmax),
                    fr(cgr),
                    fr(car),
                    fr(hcore),
                    fi(nxcore as i32),
                ],
            )?;
        }
        if aa!(4, 2) > 0.0_f64 {
            cont_rcore(
                a.x,
                a.aa,
                &mut nh,
                iaa,
                ix,
                sig1,
                &mut st.xsi,
                &st.ninter,
                kdisc,
                1,
            )?;
            if nh > a.xn.len() || nh > SRDIST_NNMAX {
                return Err(oob("nh beyond xn after cont_rcore", "839"));
            }
        }
    } else {
        cx1 = st.cfg.cx;
    }
    // :630-641, `idiag = 1` (`:68`).
    open_unit(units, 99, "ttt.adimesh")?;
    wfmt(
        99,
        "('# Use new mesh formulation, icase =', i4/'# sig1, sig2 =',2f8.2,' lmax =',i4/'# cgr =', 1pe13.5,' car =', e13.5/'# hcore =',e13.5,'  nxcore =',i6)",
        &[
            fi(icase),
            fr(sig1),
            fr(sig2),
            fi(lmax),
            fr(cgr),
            fr(car),
            fr(hcore),
            fi(nxcore as i32),
        ],
    )?;
    if icase < 200 {
        wfmt(
            99,
            "('#'/'# n, x, php, pha, phg, phdgr, phddgr, pdg, cx, dxsi'/'#')",
            &[],
        )?;
    }
    // :643-648
    let nout = st.cfg.nout;
    let nd = if nout > 0 {
        if pr > 0 && icase < 200 {
            wfmt(pr, "(///' n,x,php,pha,phg,pdgr,pddgr,pdg,cx,dxsi:'/)", &[])?;
        }
        (nh / nout as usize).max(1)
    } else {
        0
    };

    // :648-841, the integrand.
    let alphsf = st.cfg.alphsf;
    let ndisc = st.cfg.ndisc;
    let dlgrmx = st.cfg.dlgrmx;
    let cacvzb = st.cfg.cacvzb;
    let (cdgr, cddgr, cdg, cx, accrmn) = (
        st.cfg.cdgr,
        st.cfg.cddgr,
        st.cfg.cdg,
        st.cfg.cx,
        st.cfg.accrmn,
    );
    for n in 1..=nh {
        let qx = aa!(1, n);
        let (php, phg, pha, pdgr, pddgr, cxx);
        let mut dxsi;
        if x!(n) == 0.0_f64 {
            php = fnr * data[4] / qx;
            pha = 0.0_f64;
            phg = if icase >= 100 && aa!(4, 2) < 0.0_f64 {
                0.0_f64
            } else if icase >= 200 {
                cgr * (aa!(4, 2).abs() / (x!(2) * x!(2)) + cadda4) * aa!(1, 2)
            } else {
                cgr * (data[5] - data[4] + cadda4) * qx
            };
            pdgr = 0.0_f64;
            pddgr = 0.0_f64;
            dxsi = (php + phg.abs() + cx1).sqrt();
            cxx = cx1;
        } else {
            let x2 = x!(n) * x!(n);
            let aar2;
            if aa!(2, n) == 0.0_f64 {
                aar2 = 1.0_f64 / alphsf;
                st.aar4 = 1.0_f64 / alphsf;
            } else {
                let t = aa!(2, n);
                aar2 = t / (alphsf * t + 1.0_f64);
                st.aar4 = aa!(4, n).abs();
                if accrmn > 0.0_f64 && icase < 200 {
                    // `maxsd aar4,accrmn` (srdist_+0x7f50): NaN or tie -> aar4.
                    st.aar4 = if accrmn > st.aar4 { accrmn } else { st.aar4 };
                }
                st.aar4 /= alphsf * st.aar4 + 1.0_f64;
                // `minsd 10*aar2,aar4` (srdist_+0x7fac): NaN or tie -> 10*aar2.
                let lim = 10.0_f64 * aar2;
                st.aar4 = if st.aar4 < lim { st.aar4 } else { lim };
            }
            php = fnr * aar2 / (qx * x2);
            phg = cgr * (st.aar4 / x2 + cadda4) * qx;
            if icase >= 100 {
                let t = aar2 * aa!(3, n);
                st.pha1 = car * 0.25_f64 * (t * t);
                pha = if icase < 200 { st.pha1 } else { 0.0_f64 };
                pdgr = 0.0_f64;
                pddgr = 0.0_f64;
                st.pdg = 0.0_f64;
                cxx = if (n as i64) <= nxcore {
                    cx1 + hcore * hcore
                } else {
                    cx1
                };
            } else {
                pha = car * aar2 * aar2 / qx;
                pdgr = if aa!(4, n) < 0.0_f64 && cdgr > 0.0_f64 {
                    cdgr * aa!(4, n) * aa!(4, n)
                } else {
                    0.0_f64
                };
                pddgr = if n == 1 || cddgr <= 0.0_f64 {
                    0.0_f64
                } else {
                    let n1 = n - 1;
                    let t =
                        SP_1E_M5 * (aa!(4, n) - aa!(4, n1)) / (x!(n) - x!(n1));
                    cddgr * t * t
                };
                st.pdg = if n == 1 || cdg == 0.0_f64 {
                    0.0_f64
                } else {
                    let partsum = php + pha + phg.abs() + cx;
                    let n1 = n - 1;
                    let daa4 = (aa!(4, n) - aa!(4, n1)) / (x!(n) - x!(n1));
                    let mut p = (1.0_f64 - x!(n)) * (1.0_f64 - x!(n)) * daa4;
                    if cdg > 0.0_f64 {
                        // `minsd pdg**2,partsum` (srdist_+0x851a): NaN or
                        // tie -> pdg**2.
                        let p2 = p * p;
                        p = if partsum < p2 { partsum } else { p2 };
                    } else {
                        p *= p;
                    }
                    cdg.abs() * p
                };
                cxx = cx;
            }
            dxsi = (php + pha + phg.abs() + pdgr + pddgr + st.pdg + cxx).sqrt();
            // :743-801, discontinuity search.
            if ndisc > 0 && n > 1 {
                let alogp = 2.0_f64 * libm_log(x!(n) * aa!(1, n))
                    + libm_log(aa!(5, n) / (aa!(2, n) * aa!(3, n)));
                if n > 2 {
                    let dlgrhp = libm_log(aa!(5, n) / aa!(5, n - 1))
                        / (alogp - st.alogpp);
                    if dlgrhp > dlgrmx {
                        if kdisc == 0 || ndsp == -1 || (n as i64) > ndsp + 10 {
                            kdisc += 1;
                            if kdisc > KDISC_MAX {
                                return Err(oob(
                                    "more than 100 discontinuities",
                                    "754-756",
                                ));
                            }
                            st.nsdisc[2 * (kdisc - 1)] = n - 1;
                        }
                        ndsp = n as i64;
                        st.nsdisc[2 * (kdisc - 1) + 1] = n;
                        dxsi = xn!(n - 1);
                    }
                }
                st.alogpp = alogp;
            } else if ndisc < 0 && n > 1 && (n as i64) < (nh as i64) - 5 {
                let dlgrhp = (aa!(4, n) + aa!(2, n))
                    / (aa!(2, n) * aa!(3, n) + SP_1E_M15);
                if dlgrhp > dlgrmx {
                    if kdisc == 0 || ndsp == -1 || (n as i64) > ndsp + 10 {
                        kdisc += 1;
                        if kdisc > KDISC_MAX {
                            return Err(oob(
                                "more than 100 discontinuities",
                                "775-778",
                            ));
                        }
                        st.nsdisc[2 * (kdisc - 1)] = n - 1;
                        st.nsdisc[2 * (kdisc - 1) + 1] = n + 1;
                    }
                    ndsp = n as i64;
                    if n + 1 > st.nsdisc[2 * (kdisc - 1) + 1] {
                        st.nsdisc[2 * (kdisc - 1) + 1] = n + 1;
                    }
                    dxsi = xn!(n - 1);
                }
            }
        }
        // :803-812, convection-zone boundary.
        if cacvzb > 0.0_f64 && n > 2 {
            let (a4, a4m) = (aa!(4, n), aa!(4, n - 1));
            if (a4 > SP_1E_M4 && a4m < SP_1E_M4)
                || (a4 < SP_1E_M4 && a4m > SP_1E_M4)
            {
                // `xn(n-1)=xn(ni1)+cacvzb` with `ni1` never assigned, so
                // `xn(0)` (srdist.c.d.f:830).
                return Err(oob(
                    "xn(ni1) with ni1 never set reads xn(0)",
                    "830",
                ));
            }
        }
        // :813-818
        if icase < 200 {
            let row = [
                fu(n),
                fr(x!(n)),
                fr(php),
                fr(pha),
                fr(phg),
                fr(pdgr),
                fr(pddgr),
                fr(st.pdg),
                fr(cxx),
                fr(dxsi),
            ];
            if nout > 0 && pr > 0 && (n - 1) % nd == 0 {
                wfmt(pr, "(i5,f10.7,1p8e13.5)", &row)?;
            }
            wfmt(99, "(i5,f10.7,1p8e13.5)", &row)?;
        }
        // :833-838
        if icase >= 200 {
            ww!(1, n) = php;
            ww!(2, n) = st.pha1;
            ww!(3, n) = phg;
            ww!(4, n) = if alphsf > 0.0_f64 { st.aar4 } else { aa!(4, n) };
            ww!(5, n) = dxsi;
        }
        xn!(n) = dxsi;
    }
    st.kdisc = kdisc;
    // :841-843
    if icase >= 200 {
        rescale_mesh(
            a.x,
            &mut st.ww,
            nh,
            cg,
            st.cfg.ca,
            cx,
            accrmn,
            IWW,
            a.xn,
            kdisc,
            &st.nsdisc,
            st.cfg.nout,
            pr,
        )?;
    }
    close_unit(units, 99)?;
    // :846-851
    if st.cfg.nsmth > 1 {
        rnmean(a.xn, &mut st.xsi, nh, 1, 1, &mut st.cfg.nsmth);
        a.xn[..nh].copy_from_slice(&st.xsi[..nh]);
    }
    let ndisca = st.cfg.ndisca;
    if ndisca > 0 && kdisc > 0 {
        // :853-855; `xsdisc(i,k)` is `x(nsdisc(i,k))`, set with it.
        if pr > 0 {
            let mut items = Vec::with_capacity(5 * kdisc);
            for k in 1..=kdisc {
                let (n1, n2) = (st.nsdisc[2 * (k - 1)], st.nsdisc[2 * k - 1]);
                if n2 > a.x.len() {
                    return Err(oob("x(nsdisc(2,k)) beyond the model", "776"));
                }
                items.extend([fu(k), fu(n1), fu(n2), fr(x!(n1)), fr(x!(n2))]);
            }
            wfmt(
                pr,
                "(//' Discontinuities in rho. k, n1, n2, x1, x2:'/(3i7,1p2e13.5))",
                &items,
            )?;
        }
        resdsc(a.x, a.aa, nh, &st.nsdisc, kdisc, iaa, ndisc)?;
    }
    // :862-878
    if ndisca <= 0 || kdisc == 0 {
        st.kinter = 1;
        st.ninter[0] = 1;
        st.ninter[1] = nh as i64;
    } else {
        st.kinter = kdisc + 1;
        if st.kinter > KINTER_MAX {
            return Err(oob("more than 10 integration intervals", "868-874"));
        }
        st.ninter[0] = 1;
        st.ninter[2 * (st.kinter - 1) + 1] = nh as i64;
        for k in 1..=kdisc {
            st.ninter[2 * (k - 1) + 1] = st.nsdisc[2 * (k - 1)] as i64;
            st.ninter[2 * k] = st.nsdisc[2 * (k - 1) + 1] as i64;
        }
        if pr > 0 {
            let mut items = Vec::with_capacity(3 * st.kinter);
            for k in 1..=st.kinter {
                items.push(fu(k));
                items.push(fi(st.ninter[2 * (k - 1)] as i32));
                items.push(fi(st.ninter[2 * (k - 1) + 1] as i32));
            }
            wfmt(pr, "(/'ninter(1 - 2,k):'/(i2,2i5))", &items)?;
        }
    }
    let cn = st.cfg.cn;
    // :880-958, integrate and renormalise.
    if ndisca <= 0 || kdisc == 0 {
        vinta(a.x, a.xn, &mut st.xsi, nh, 1, 1);
        test_mono(a.x, a.xn, &mut st.xsi, nh)?;
        xsi!(1) = 0.0_f64;
        let fnr = (nn as f64 + cn - 1.0_f64) / xsi!(nh);
        for n in 1..=nh {
            an!(1, n) = xsi!(n);
            xsi!(n) = 1.0_f64 + fnr * xsi!(n);
            aa!(ix, n) = x!(n);
            if isprtp != 0 {
                aa!(ixrot, n) = a.omgrtp[n - 1];
            }
        }
        st.nnew[0] = 1;
        st.nnew[1] = nn as i64;
    } else {
        let mut xsisum = 0.0_f64;
        for k in 1..=st.kinter {
            let n1 = idx(st.ninter[2 * (k - 1)], "897")?;
            let n2 = idx(st.ninter[2 * (k - 1) + 1], "898")?;
            let nhk = (n2 + 1)
                .checked_sub(n1)
                .ok_or_else(|| oob("ninter(2,k) < ninter(1,k) - 1", "899"))?;
            vinta(
                &a.x[n1 - 1..],
                &a.xn[n1 - 1..],
                &mut st.xsi[n1 - 1..],
                nhk,
                1,
                1,
            );
            test_mono(
                &a.x[n1 - 1..],
                &a.xn[n1 - 1..],
                &mut st.xsi[n1 - 1..],
                nhk,
            )?;
            xsisum += xsi!(n2);
        }
        let nnrtot = nn as i64 - (kdisc as i64) * i64::from(ndisca);
        // `float(nnrtot)` is default real (:905).
        let fnrtot = f64::from(nnrtot as f32) / xsisum;
        let mut nnrsum = 0_i64;
        let mut ninit = 1_i64;
        for k in 1..=st.kinter {
            let n1 = idx(st.ninter[2 * (k - 1)], "910")?;
            let n2 = idx(st.ninter[2 * (k - 1) + 1], "911")?;
            let nnk = if k < st.kinter {
                let mut v = i64::from(fortran_int(xsi!(n2) * fnrtot));
                if v <= 1 {
                    const F: &str = "(/' ***** Warning: in srdist nnk =',i3,' for n1, n2 =',2i5/'       nnk reset to 2')";
                    let items = [fi(v as i32), fu(n1), fu(n2)];
                    wfmt(ou, F, &items)?;
                    if pr > 0 && pr != ou {
                        wfmt(pr, F, &items)?;
                    }
                    v = 2;
                }
                nnrsum += v;
                v
            } else {
                nnrtot - nnrsum
            };
            if pr > 0 {
                wlist(
                    pr,
                    &[
                        fs("k, n1, n2, xsi(n2), nnk, nnrsum"),
                        fu(k),
                        fu(n1),
                        fu(n2),
                        fr(xsi!(n2)),
                        fi(nnk as i32),
                        fi(nnrsum as i32),
                    ],
                )?;
            }
            let fnr = if k == 1 {
                (nnk as f64 + cn - 1.0_f64) / xsi!(n2)
            } else {
                (nnk - 1) as f64 / xsi!(n2)
            };
            for n in n1..=n2 {
                an!(1, n) = xsi!(n);
                xsi!(n) = ninit as f64 + fnr * xsi!(n);
                aa!(ix, n) = x!(n);
                if isprtp != 0 {
                    aa!(ixrot, n) = a.omgrtp[n - 1];
                }
            }
            st.nnew[2 * (k - 1)] = ninit;
            st.nnew[2 * (k - 1) + 1] = ninit + nnk - 1;
            ninit = ninit + i64::from(ndisca) + nnk;
        }
        if pr > 0 {
            let mut items = Vec::with_capacity(3 * st.kinter);
            for k in 1..=st.kinter {
                items.push(fu(k));
                items.push(fi(st.nnew[2 * (k - 1)] as i32));
                items.push(fi(st.nnew[2 * (k - 1) + 1] as i32));
            }
            wfmt(pr, "(/'nnew(1 - 2,k):'/(i2,2i7))", &items)?;
        }
    }
    // :978
    if nd == 1 && pr > 0 {
        let items: Vec<_> = st.xsi[..nh].iter().map(|&v| fr(v)).collect();
        wfmt(pr, "(/' xsi:'/(10f8.2))", &items)?;
    }
    // :979-981
    write_xsi_file(st, a, units, "ttt.xsi1", nh)?;
    // :964-965
    if icase >= 100 && aa!(4, 2) > 0.0_f64 {
        cont_rcore(
            a.x,
            a.aa,
            &mut nh,
            iaa,
            ix,
            sig1,
            &mut st.xsi,
            &st.ninter,
            kdisc,
            2,
        )?;
    }
    // :987-989
    write_xsi_file(st, a, units, "ttt.xsi2", nh)?;
    *nh_io = nh;
    Ok(())
}

/// `open(98, file=name)`, `write(98,'(i6,1p3e13.5)') (n, x(n), xsi(n),
/// aa(4,n), n=1,nh)`, `close(98)` (`srdist.c.d.f:979-989`).
fn write_xsi_file(
    st: &SrdistState,
    a: &SrdistArrays<'_>,
    units: &mut Option<&mut FortranUnits>,
    name: &str,
    nh: usize,
) -> Result<(), AdiplsError> {
    open_unit(units, 98, name)?;
    let mut items = Vec::with_capacity(4 * nh);
    for n in 1..=nh {
        items.push(fu(n));
        items.push(fr(a.x[n - 1]));
        items.push(fr(st.xsi[n - 1]));
        items.push(fr(a.aa[(n - 1) * a.iaa + 3]));
    }
    wfmt(98, "(i6,1p3e13.5)", &items)?;
    close_unit(units, 98)
}

/// The discontinuity regions of the new mesh (`srdist.c.d.f:1164-1255`).
fn discontinuities(
    st: &mut SrdistState,
    a: &mut SrdistArrays<'_>,
    ivar: usize,
    ixrot: usize,
    an_set: &mut [bool],
    pr: i32,
) -> Result<(), AdiplsError> {
    const F_EXTRAP: &str = "(/' Extrapolate from x range',1p2e17.9)";
    let iaa = a.iaa;
    let ian = a.ian;
    macro_rules! x {
        ($n:expr) => {
            a.x[($n) - 1]
        };
    }
    macro_rules! an {
        ($i:expr, $n:expr) => {
            a.an[(($n) - 1) * ian + ($i) - 1]
        };
    }
    macro_rules! xn {
        ($n:expr) => {
            a.xn[($n) - 1]
        };
    }
    if ivar > IAX {
        return Err(oob("danslp(i) beyond iax = 10", "1243"));
    }
    let dlxdsc = st.cfg.dlxdsc;
    for k in 1..=st.kdisc {
        let n1 = idx(st.nnew[2 * (k - 1) + 1], "1167")?;
        let n2 = idx(st.nnew[2 * k], "1168")?;
        if n2 > a.xn.len() || n1 + 6 > n2 {
            return Err(oob(
                "discontinuity region outside the new mesh",
                "1167-1183",
            ));
        }
        let x1 = xn!(n1);
        let x2 = xn!(n2);
        let mut dlxds1 = 0.5_f64 * (x2 - x1) / x2;
        // :1172-1176: only `dlxdsc > dlxds1` keeps `dlxds1` (and prints).
        let keep = dlxdsc > dlxds1;
        if keep {
            if pr > 0 {
                wfmt(
                    pr,
                    "(/' ***** Warning: dlxdsc reduced from',1pe13.5,' to',e13.5)",
                    &[fr(dlxdsc), fr(dlxds1)],
                )?;
            }
        } else {
            dlxds1 = dlxdsc;
        }
        let dxdsc = x2 * dlxds1;
        for n in 1..=5_usize {
            // `n*1.e-3` is a default-real product (:1180-1181).
            let f = f64::from(n as f32 * 1.0e-3_f32);
            xn!(n1 + n) = x1 + f * dxdsc;
            xn!(n2 - n) = x2 - f * dxdsc;
        }
        let dxst =
            (xn!(n2 - 5) - xn!(n1 + 5)) / f64::from((n2 - n1 - 10) as f32);
        for n in n1 + 6..=n2 - 6 {
            xn!(n) = xn!(n1 + 5) + dxst * (n - n1 - 5) as f64;
        }
        // :1187-1226, extrapolate from either side.
        let ns1 = idx(st.ninter[2 * (k - 1)], "1187")?;
        let nn1 = idx(st.ninter[2 * (k - 1) + 1], "1188")?
            .checked_sub(ns1)
            .ok_or_else(|| oob("ninter(2,k) < ninter(1,k)", "1188"))?;
        let ns2 = idx(st.ninter[2 * k], "1189")? + 1;
        let nn2 = idx(st.ninter[2 * k + 1], "1190")?
            .checked_sub(ns2)
            .ok_or_else(|| oob("ninter(2,k+1) < ninter(1,k+1) + 1", "1190"))?;
        if ns1 + nn1 > a.x.len() || ns2 + 1 > a.x.len() || ns1 + nn1 < 2 {
            return Err(oob(
                "extrapolation range outside the model",
                "1195-1219",
            ));
        }
        if pr > 0 {
            wfmt(pr, F_EXTRAP, &[fr(x!(ns1)), fr(x!(ns1 + nn1 - 1))])?;
        }
        let lo = idx(st.nnew[2 * (k - 1)], "1194")?;
        for n in lo..=n1 + 3 {
            if n > n1 || xn!(n) > x!(ns1 + nn1 - 1) {
                let inter = lir1(
                    xn!(n),
                    &a.x[ns1 - 1..],
                    &mut a.an[(n - 1) * ian..],
                    &a.aa[(ns1 - 1) * iaa..],
                    ixrot,
                    iaa,
                    nn1,
                    1,
                    &mut st.lir,
                );
                if inter < 0 {
                    return Err(oob("lir1 left an(., n) unset", "1197-1198"));
                }
                an_set[n - 1] = true;
                if pr > 0 {
                    wlist(
                        pr,
                        &[
                            fs("Resetting at n, x , A4 ="),
                            fu(n),
                            fr(xn!(n)),
                            fr(an!(4, n)),
                        ],
                    )?;
                }
            }
        }
        if pr > 0 {
            if ns2 + nn2 > a.x.len() + 1 {
                return Err(oob("x(ns2+nn2-1) beyond the model", "1204"));
            }
            let aa4 = |n: usize| a.aa[(n - 1) * iaa + 3];
            wfmt(pr, F_EXTRAP, &[fr(x!(ns2)), fr(x!(ns2 + nn2 - 1))])?;
            wfmt(
                pr,
                "(' x, A4 at first two points:'/(1pe17.9,e13.5))",
                &[fr(x!(ns2)), fr(aa4(ns2)), fr(x!(ns2 + 1)), fr(aa4(ns2 + 1))],
            )?;
        }
        let hi = idx(st.nnew[2 * k + 1], "1211")?;
        if hi > a.xn.len() {
            return Err(oob("nnew(2,k+1) beyond the new mesh", "1211"));
        }
        for n in n2 - 3..=hi {
            if n < n2 - 1 || xn!(n) < x!(ns2 + 1) {
                let inter = lir1(
                    xn!(n),
                    &a.x[ns2 - 1..],
                    &mut a.an[(n - 1) * ian..],
                    &a.aa[(ns2 - 1) * iaa..],
                    ixrot,
                    iaa,
                    nn2,
                    1,
                    &mut st.lir,
                );
                if inter < 0 {
                    return Err(oob("lir1 left an(., n) unset", "1213-1214"));
                }
                an_set[n - 1] = true;
                if pr > 0 {
                    let xn2 = xn!(n) * xn!(n);
                    wlist(
                        pr,
                        &[
                            fs("Resetting at n, x, A4/x^2, A4 ="),
                            fu(n),
                            fr(xn!(n)),
                            fr(an!(4, n)),
                            fr(an!(4, n) * xn2),
                        ],
                    )?;
                }
            }
        }
        // :1232-1250, linear across the discontinuity.
        let nd1 = n1 + 3;
        let nd2 = n2 - 3;
        if !an_set[nd1 - 1] || !an_set[nd2 - 1] {
            return Err(oob("an(., nd1) or an(., nd2) never set", "1239-1243"));
        }
        let dlrdlx =
            libm_log(an!(1, nd2) * an!(5, nd2) / (an!(1, nd1) * an!(5, nd1)))
                / libm_log(xn!(nd2) / xn!(nd1));
        if pr > 0 {
            wlist(pr, &[fs("dlrdlx ="), fr(dlrdlx)])?;
        }
        let mut danslp = [0.0_f64; IAX];
        for i in 1..=ivar {
            danslp[i - 1] = (an!(i, nd2) - an!(i, nd1)) / (xn!(nd2) - xn!(nd1));
        }
        for n in nd1 + 1..nd2 {
            for i in 1..=ivar {
                an!(i, n) = an!(i, nd1) + danslp[i - 1] * (xn!(n) - xn!(nd1));
            }
            an!(4, n) = -an!(2, n) - dlrdlx / (xn!(n) * xn!(n));
            an_set[n - 1] = true;
        }
    }
    Ok(())
}
