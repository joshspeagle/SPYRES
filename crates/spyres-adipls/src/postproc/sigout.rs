// SPDX-License-Identifier: GPL-3.0-or-later
//! Solution post-processing and output writer (`sigout.c.d.f`).

use std::borrow::Cow;

use spyres_math::f_sqrt_mesa;

use crate::adipls_kernels::{gm1ker, Gm1kerOutput};
use crate::adipls_misc::nrtssl;
use crate::adipls_nrkint::{rhsnrm, RhsnrmMesh};
use crate::adipls_ofiles::{Cofile, UnfItem, UnitWrite};
use crate::adipls_rotation::{rotker, Delta2State};
use crate::error::AdiplsError;
use crate::gensr::{aramax, notwin, notwni, LirState};
use crate::model::AmdlAa;
use crate::output::AdiModeStore;
use crate::parser::{
    AdiFileUnit, AdiplsDsnControls, AdiplsInput, AdiplsOutControls,
};
use crate::print::{self, fi, fr};
use crate::rhs::sp_radial_eps;
use crate::solve::order_print;
use crate::tap::{SigoutArgs, SigoutHandler};

use super::kiner::kiner_with_state;
use super::summary::{
    setobs_st, setssm, CrotSplit, ObsStState, RotkerRecord, SetssmOutput,
    SetssmState,
};
use super::varfrq::{varfrq_with_observer, Varcon, VarfrqCache};

/// The `save`d state of the post-processing routines that outlives an
/// `adipls` call: the `varfrq` mesh cache (`varfrq.n.d.f:56-59`), `csmodp` of
/// `setssm` (`setssm.n.d.f:23-24`) and the scan cursor `n` of `lir`
/// (`lir.d.f:41`) that `kiner` uses. A handler built for each call gets the
/// state of the previous call through
/// [`SigoutHandler::install_saved`] and
/// gives it back through
/// [`take_saved`](crate::SigoutHandler::take_saved).
#[derive(Debug, Clone, Default)]
pub struct HandlerSaved {
    /// `varfrq` cache.
    pub varfrq_cache: VarfrqCache,
    /// `setssm` model-change tracker.
    pub ssm_state: SetssmState,
    /// `lir` scan cursor used by `kiner`. `kiner` calls `lir` with
    /// `l = 1`, which resets the cursor to its start (`lir.d.f`), so the
    /// saved value is never read on that path and has no observable effect;
    /// it is carried for completeness.
    pub lir_state: LirState,
    /// `common/varcon/` as `varfrq` leaves it (`ivarf` set to 1 for
    /// nonradial modes, `varfrq.n.d.f:72`); `None` until a call has run,
    /// which starts from the parsed input. Only `ivarf` is installed into
    /// the next call: `kvarfc` is set from `kvarf` again for every model
    /// input (`adipls.c.d.f:1598`).
    pub varcon: Option<Varcon>,
}

/// Mode post-processing state carried across modes within one
/// [`AdiplsSolver`](crate::driver::AdiplsSolver) call (`sigout` + `varfrq` +
/// `setssm` + `setobs_st` + `spcout_adi`).
#[derive(Debug, Clone)]
pub struct SigoutState {
    /// Output controls (`common/coutpt/` + `common/cmdtst/`).
    pub out: AdiplsOutControls,
    /// Dataset unit numbers (`common/cdadsg/`).
    pub dsn: AdiplsDsnControls,
    /// File units configured in `adipls.c.pruned.in` (`common/cofile/`).
    pub files: Vec<AdiFileUnit>,
    /// Maximum stored modes (`nobs_stmx = 20000`).
    pub nobs_stmx: usize,
    /// Scan eigenfunction output flag (`nfmscn`).
    pub nfmscn: i32,
    /// NRKM verification flag (`itssol`).
    pub itssol: i32,
    /// Variational frequency controls (`common/varcon/`).
    pub varcon: Varcon,
    /// Cached mesh/coefficient state for [`varfrq`](super::varfrq::varfrq).
    pub varfrq_cache: VarfrqCache,
    /// Rotational splitting buffer (`common/crot_split/`).
    pub crot_split: CrotSplit,
    /// Static `f3int` of `delta2` (`#1320`), installed by the solver before
    /// each call and taken back after it.
    pub delta2_state: Delta2State,
    /// Records written to `idsrkr` by `rotker`.
    pub rotker_records: Vec<RotkerRecord>,
    /// Records written to `idsgkr` by `gm1ker`.
    pub gm1ker_records: Vec<Gm1kerOutput>,
    /// Mode observation buffer (`common/cobs_param/`).
    pub obs_state: ObsStState,
    /// Short-summary model-change state (`setssm`).
    pub ssm_state: SetssmState,
    /// Scan cursor of the `lir` call in `kiner` (`lir.d.f:41`).
    pub lir_state: LirState,
    /// Short-summary records emitted via [`setssm`].
    pub ssm_records: Vec<SetssmOutput>,
    /// Final mode records populated via [`spcout_adi`](crate::output::spcout_adi).
    pub mode_store: AdiModeStore,
    /// `common/cofile/` after the call's opens (`adipls.c.d.f:1503-1522`),
    /// installed by the solver; `None` for a state built without one, where
    /// [`Self::nscfil`] replays the open sequence instead.
    pub cofile: Option<Cofile>,
    /// `nfmesh` of `common/coutpt/`: 1 for every library call, which always
    /// sets `nwmod = 1` (`adipls.c.d.f:1546`, `:1577-1584`); cleared after the
    /// mesh record of `nfmode = 2, 3` (`sigout.c.d.f:334-340`).
    pub nfmesh: i32,
    /// Records `sigout`, `rotker` and `gm1ker` write to Fortran units, in
    /// statement order, for the solver to write to disk.
    pub unit_writes: Vec<UnitWrite>,
}

impl SigoutState {
    /// Construct initial post-processing state from parsed [`AdiplsInput`] and
    /// effective per-call kernel flags (`coutpt`).
    #[must_use]
    pub fn new(
        input: &AdiplsInput,
        irotkr: i32,
        nprtkr: i32,
        igm1kr: i32,
        npgmkr: i32,
        nfmscn: i32,
        nobs_stmx: usize,
    ) -> Self {
        let mut out = input.out;
        out.nfmode %= 10;
        out.irotkr = irotkr;
        out.nprtkr = nprtkr;
        out.igm1kr = igm1kr;
        out.npgmkr = npgmkr;

        Self {
            out,
            dsn: input.dsn,
            files: input.files.clone(),
            nobs_stmx,
            nfmscn,
            itssol: input.dgn.itssol,
            varcon: Varcon {
                ivarf: out.ivarf,
                npvarf: out.npvarf,
                kvarfc: out.kvarf,
            },
            varfrq_cache: VarfrqCache::default(),
            crot_split: CrotSplit::default(),
            delta2_state: Delta2State::default(),
            rotker_records: Vec::new(),
            gm1ker_records: Vec::new(),
            obs_state: ObsStState::default(),
            ssm_state: SetssmState::default(),
            lir_state: LirState::default(),
            ssm_records: Vec::new(),
            mode_store: AdiModeStore::new(),
            cofile: None,
            nfmesh: 1,
            unit_writes: Vec::new(),
        }
    }

    /// Replicate ADIPLS `nscfil(unit)` (`adipls/adipack.c/adipls/adipls.c.d.f:
    /// 1256-1262, 1508-1522` and `adipls/adipack.c/gensr/ofiles.c.f:103-110,
    /// 205-232, 317-374`): returns `true` iff `unit > 0`, mapped in `files`,
    /// opened by ADIPLS (as opposed to an unactivated optional unit such as
    /// `4 '0'` when `nfmode == 0`), and not mapped to a 2nd+ `/dev/null`
    /// scratch slot.
    #[must_use]
    pub fn nscfil(&self, unit: i32) -> bool {
        if let Some(cofile) = &self.cofile {
            return cofile.nscfil(unit);
        }
        if unit <= 0 {
            return false;
        }
        let Some(target_idx) = self.files.iter().position(|e| e.unit == unit)
        else {
            return false;
        };

        let nfmode_lo = self.out.nfmode % 10;
        let open_units = [
            (self.out.istdpr > 0 && self.out.istdpr != 6)
                .then_some(self.out.istdpr),
            (self.dsn.idslog > 0).then_some(self.dsn.idslog),
            (self.dsn.idsgsm > 0).then_some(self.dsn.idsgsm),
            (self.dsn.idsssm > 0).then_some(self.dsn.idsssm),
            (nfmode_lo >= 1 && self.dsn.idsefn > 0).then_some(self.dsn.idsefn),
            (self.out.irotkr >= 1 && self.dsn.idsrkr > 0)
                .then_some(self.dsn.idsrkr),
            (self.out.igm1kr == 1 && self.dsn.idsgkr > 0)
                .then_some(self.dsn.idsgkr),
        ];

        let mut null_count = 0_usize;
        let mut target_open = false;
        for open_unit in open_units.into_iter().flatten() {
            let Some(idx) = self.files.iter().position(|e| e.unit == open_unit)
            else {
                continue;
            };
            let is_dev_null = self.files[idx].path == "/dev/null";
            if is_dev_null {
                null_count = (null_count + 1).min(9);
            }
            let open_state = !is_dev_null || null_count == 1;
            if idx == target_idx {
                target_open = open_state;
            }
        }
        target_open
    }

    /// `opnfil` (`adipls/adipack.c/gensr/ofiles.c.f:165-203`): unit `unit` is listed in
    /// `common/cofile/`.
    #[must_use]
    pub fn opnfil(&self, unit: i32) -> bool {
        self.cofile.as_ref().map_or_else(
            || self.files.iter().any(|e| e.unit == unit),
            |c| c.opnfil(unit),
        )
    }
}

/// Default Package A2b [`SigoutHandler`] wrapping [`sigout`] and
/// [`SigoutState`].
#[derive(Debug, Clone)]
pub struct DefaultSigoutHandler {
    /// Accumulated post-processing outputs and state.
    pub state: SigoutState,
}

impl DefaultSigoutHandler {
    /// Create a handler from parsed [`AdiplsInput`] and effective per-call
    /// `coutpt` kernel controls.
    #[must_use]
    pub fn new(
        input: &AdiplsInput,
        irotkr: i32,
        nprtkr: i32,
        igm1kr: i32,
        npgmkr: i32,
        nfmscn: i32,
        nobs_stmx: usize,
    ) -> Self {
        Self {
            state: SigoutState::new(
                input, irotkr, nprtkr, igm1kr, npgmkr, nfmscn, nobs_stmx,
            ),
        }
    }
    /// Clear `obs_state` on new model load (`adipls.c.d.f:1602`).
    pub fn reset_obs_state(&mut self) {
        self.state.obs_state.clear();
    }

    /// Update per-call output/dataset controls for another parameter set while
    /// preserving accumulated `obs_state`, `delta2_state`, and handler caches
    /// (`adipls.c.d.f:1072-1208`).
    pub fn reconfigure(
        &mut self,
        input: &AdiplsInput,
        irotkr: i32,
        nprtkr: i32,
        igm1kr: i32,
        npgmkr: i32,
        nfmscn: i32,
    ) {
        let mut out = input.out;
        out.nfmode %= 10;
        out.irotkr = irotkr;
        out.nprtkr = nprtkr;
        out.igm1kr = igm1kr;
        out.npgmkr = npgmkr;
        self.state.out = out;
        self.state.dsn = input.dsn;
        self.state.files.clone_from(&input.files);
        self.state.nfmscn = nfmscn;
        self.state.itssol = input.dgn.itssol;
        self.state.varcon.kvarfc = out.kvarf;
        self.state.varcon.npvarf = out.npvarf;
    }
}

impl SigoutHandler for DefaultSigoutHandler {
    fn obs_state(&self) -> Option<&ObsStState> {
        Some(&self.state.obs_state)
    }

    fn reset_obs_state(&mut self) {
        self.state.obs_state.clear();
    }

    fn on_sigout(
        &mut self,
        args: &mut SigoutArgs<'_>,
    ) -> Result<(), AdiplsError> {
        sigout(args, &mut self.state)
    }

    fn install_delta2(&mut self, state: Delta2State) -> Option<Delta2State> {
        self.state.delta2_state = state;
        None
    }

    fn take_delta2(&mut self) -> Option<Delta2State> {
        Some(std::mem::take(&mut self.state.delta2_state))
    }

    fn install_saved(&mut self, saved: HandlerSaved) -> Option<HandlerSaved> {
        self.state.varfrq_cache = saved.varfrq_cache;
        self.state.ssm_state = saved.ssm_state;
        self.state.lir_state = saved.lir_state;
        // Only `ivarf` persists: `kvarfc = kvarf` is reset for every model
        // input (`adipls.c.d.f:1598`, also `:1526-1529`).
        if let Some(varcon) = saved.varcon {
            self.state.varcon.ivarf = varcon.ivarf;
        }
        None
    }

    fn install_cofile(&mut self, cofile: &Cofile) {
        self.state.cofile = Some(cofile.clone());
    }

    fn take_unit_writes(&mut self) -> Vec<UnitWrite> {
        std::mem::take(&mut self.state.unit_writes)
    }

    fn take_saved(&mut self) -> Option<HandlerSaved> {
        Some(HandlerSaved {
            varfrq_cache: std::mem::take(&mut self.state.varfrq_cache),
            ssm_state: self.state.ssm_state,
            lir_state: self.state.lir_state,
            varcon: Some(self.state.varcon),
        })
    }
}

/// The record `write(ids) cs,nn,(x(n),k(n),n=1,nn)` of `rotker`
/// (`rotker.c.d.f:116`) and `gm1ker` (`gm1ker.n.d.f:111`).
fn kernel_record(
    unit: i32,
    cs: &[f64; 50],
    x: &[f64],
    kernel: &[f64],
    nn: usize,
) -> Result<UnitWrite, AdiplsError> {
    let nn_i =
        i32::try_from(nn).map_err(|_| AdiplsError::ConversionOverflow {
            field: "nn",
            value: f64::from(u32::MAX),
        })?;
    if x.len() < nn || kernel.len() < nn {
        return Err(AdiplsError::InvalidModel {
            message: format!(
                "kernel record of {nn} points from shorter arrays"
            ),
        });
    }
    let mut xk = Vec::with_capacity(2 * nn);
    for n in 0..nn {
        xk.push(x[n]);
        xk.push(kernel[n]);
    }
    Ok(UnitWrite::unformatted(
        unit,
        &[UnfItem::F64s(cs), UnfItem::I32(nn_i), UnfItem::F64s(&xk)],
    ))
}

/// The solution table of `sigout` (`sigout.c.d.f:170-195`) on `istdpr`.
#[allow(clippy::similar_names)]
fn print_solution(
    args: &SigoutArgs<'_>,
    radial: bool,
    pr: i32,
    nout: i32,
    nprcen: i32,
) -> Result<(), AdiplsError> {
    // `ndout=max0(1,nnw/nout)`.
    let nnw = i32::try_from(args.nnw).unwrap_or(i32::MAX);
    let ndout = (nnw / nout).max(1);
    let nw1 = i32::try_from(args.nw1).unwrap_or(i32::MAX);
    let nn = i32::try_from(args.nn).unwrap_or(i32::MAX);
    if radial {
        print::wfmt(
            pr,
            "(///' complete solution. n,x,y(1-2),energy normalized',' vertical displacement:'/)",
            &[],
        )?;
    } else {
        print::wfmt(
            pr,
            "(///' complete solution. n,x,y(1-4),energy normalized',' vertical and horizontal displacements:'/)",
            &[],
        )?;
    }
    for n in nw1..=nn {
        if (n - nw1) % ndout != 0 && n != nn && n > nprcen {
            continue;
        }
        let k = usize::try_from(n - 1).unwrap_or(0);
        let col = &args.y[k * args.iy..k * args.iy + 8];
        if radial {
            print::wfmt(
                pr,
                "(i5,f11.7,1p2e13.5,5x,e13.5)",
                &[fi(n), fr(args.x[k]), fr(col[0]), fr(col[1]), fr(col[6])],
            )?;
        } else {
            print::wfmt(
                pr,
                "(i5,f11.7,1p4e13.5,5x,2e13.5)",
                &[
                    fi(n),
                    fr(args.x[k]),
                    fr(col[0]),
                    fr(col[1]),
                    fr(col[2]),
                    fr(col[3]),
                    fr(col[6]),
                    fr(col[7]),
                ],
            )?;
        }
    }
    Ok(())
}

/// The eigenfunction records of `sigout` on unit `idsefn`
/// (`sigout.c.d.f:325-353`), for `n = nw1..nn`:
/// - `nfmode = 1`: `csummm, nnw, (x(n), y(1:4,n), y(7:8,n))`;
/// - otherwise first, while `nfmesh /= 0`, the mesh `nnw, x(n)` (and
///   `nfmesh = 0`), then `csummm, y(1:2,n)` for `nfmode = 2` or
///   `csummm, y(7:8,n)` otherwise.
///
/// For a radial mode `sigout` sets only `y(7,.)` (`iwn = 1`, `:145-150`), so
/// `y(8,.)` is what `common/yyyyyy/` held from earlier modes (zero at load).
fn efn_records(
    args: &SigoutArgs<'_>,
    state: &mut SigoutState,
) -> Result<(), AdiplsError> {
    let unit = state.dsn.idsefn;
    let (nw1, nn, iy) = (args.nw1, args.nn, args.iy);
    let nfmode = state.out.nfmode;
    if iy < 8 || args.y.len() < nn * iy || args.x.len() < nn || nw1 == 0 {
        return Err(AdiplsError::InvalidModel {
            message: format!(
                "eigenfunction record needs y(8,{nn}) with iy = {iy} \
                 (sigout.c.d.f:331-344)"
            ),
        });
    }
    let nnw_i = i32::try_from(nn + 1 - nw1).map_err(|_| {
        AdiplsError::ConversionOverflow {
            field: "nnw",
            value: f64::from(u32::MAX),
        }
    })?;
    let y = |i: usize, n: usize| args.y[(n - 1) * iy + i - 1];
    let cs = args.csummm.words();
    if nfmode == 1 {
        let mut vals = Vec::with_capacity((nn + 1 - nw1) * 7);
        for n in nw1..=nn {
            vals.push(args.x[n - 1]);
            for i in [1, 2, 3, 4, 7, 8] {
                vals.push(y(i, n));
            }
        }
        state.unit_writes.push(UnitWrite::unformatted(
            unit,
            &[UnfItem::Bits(cs), UnfItem::I32(nnw_i), UnfItem::F64s(&vals)],
        ));
    } else {
        if state.nfmesh != 0 {
            let pr = print::istdpr();
            if pr > 0 {
                print::wlist(pr, &[print::fs("nfmesh ="), fi(state.nfmesh)])?;
                print::wlist(
                    pr,
                    &[
                        print::fs("write mode mesh, nw1, nn ="),
                        print::fu(nw1),
                        print::fu(nn),
                    ],
                )?;
            }
            state.unit_writes.push(UnitWrite::unformatted(
                unit,
                &[UnfItem::I32(nnw_i), UnfItem::F64s(&args.x[nw1 - 1..nn])],
            ));
            state.nfmesh = 0;
        }
        let (i1, i2) = if nfmode == 2 { (1, 2) } else { (7, 8) };
        let mut vals = Vec::with_capacity((nn + 1 - nw1) * 2);
        for n in nw1..=nn {
            vals.push(y(i1, n));
            vals.push(y(i2, n));
        }
        state.unit_writes.push(UnitWrite::unformatted(
            unit,
            &[UnfItem::Bits(cs), UnfItem::F64s(&vals)],
        ));
        let pr = print::istdpr();
        if nfmode != 2 && pr > 0 {
            print::wlist(
                pr,
                &[
                    print::fs("write amde, nw1, nn ="),
                    print::fu(nw1),
                    print::fu(nn),
                ],
            )?;
        }
    }
    // `call flush(idsefn)`, then `idsn = 4` and format 195 (`:349-351`).
    let pr = print::istdpr();
    if pr > 0 {
        print::wfmt(
            pr,
            "(//'  mode written on disc, dsn =',i4,' for case ',i2)",
            &[fi(4), fi(nfmode)],
        )?;
    }
    Ok(())
}

/// Post-process one solved (or scanned) adiabatic oscillation mode:
/// normalize eigenfunction, compute energy-normalized peak, compute kinetic
/// energy via [`kiner_with_observer`](super::kiner::kiner_with_observer), compute variational frequency via
/// [`varfrq_with_observer`] when `iper == 1`, apply mode window filters,
/// update `csummm`, emit short summary via [`setssm`], store observation via
/// [`setobs_st`], and record [`ModeRecord`](crate::output::ModeRecord) via
/// [`spcout_adi`](crate::output::spcout_adi), matching `sigout`
/// (`adipls/adipack.c/adipls/sigout.c.d.f:1-418`).
///
/// # Errors
/// Returns:
/// - [`AdiplsError::InvalidModel`] for the undefined `y(8,.)` of a radial
///   mode in the eigenfunction record (#169).
/// - [`AdiplsError`] from [`kiner_with_observer`](super::kiner::kiner_with_observer), [`varfrq_with_observer`],
///   [`setssm`], [`setobs_st`], or `spcout_adi`.
#[allow(clippy::too_many_lines, clippy::float_cmp, clippy::similar_names)]
pub fn sigout(
    args: &mut SigoutArgs<'_>,
    state: &mut SigoutState,
) -> Result<(), AdiplsError> {
    let radial = args.rhs.el <= sp_radial_eps();
    let (ou, pr) = (print::istdou(), print::istdpr());
    if pr > 0 {
        print::wfmt(pr, "(//' squared frequency =',f17.10)", &[fr(args.sig)])?;
    }
    // sigout.c.d.f:77; `maxsd` with destination `abs(sig)` (offset 0x125 of
    // `sigout_`): ties and NaN return `epsufl`.
    let sa = args.sig.abs();
    let per = args.rhs.perfac
        / f_sqrt_mesa(if sa > args.cprcns.epsufl {
            sa
        } else {
            args.cprcns.epsufl
        });
    args.csummm.set_f64(25, per)?;
    if pr > 0 {
        print::wfmt(pr, "(/' period =',1pe13.5,'  minutes')", &[fr(per)])?;
    }

    let nn_col = (args.nn - 1) * args.iy;
    let mut fcy = args.y[nn_col];
    if !radial
        && args.cincnt.icow == 0
        && fcy.abs() < f64::from(1.0e-5_f32) * args.y[nn_col + 2].abs()
    {
        fcy = args.y[nn_col + 2];
    }
    let fcy1 = fcy;
    fcy = 1.0_f64;
    if fcy1 != 0.0_f64 {
        fcy = f64::from(1.0_f32) / fcy1;
    }
    if (fcy - 1.0_f64).abs() >= f64::from(1.0e-8_f32) {
        for n in args.nw1..=args.nn {
            let base = (n - 1) * args.iy;
            for i in 0..args.ii {
                args.y[base + i] *= fcy;
            }
        }
    }

    if state.itssol == 1 {
        // `sigout.c.d.f:99-113`: test the solution with the `nrkint` right-hand
        // side. `el1` and `anres` of `common/rhsdat/` are set to zero here and
        // rewritten before their next use (`sigint`, `shtint`, `rhsnrm`), so
        // the callback works on a copy. The tables `nrtssl` prints are not
        // reproduced.
        if pr > 0 {
            print::wfmt(pr, "(//' test solution with s/r rhsnrk:'/)", &[])?;
        }
        let mut rhs_t = *args.rhs;
        rhs_t.el1 = 0.0_f64;
        rhs_t.anres = 0.0_f64;
        let mesh = RhsnrmMesh {
            nibcc: args.nrkint.nibcc,
            nev1c: args.nrkint.nev1c,
            nfitc: args.nrkint.nfitc,
            nev11: args.nrkint.nev11,
            nev12: args.nrkint.nev12,
            nfit11: args.nrkint.nfit11,
            nfit12: args.nrkint.nfit12,
            iasnc: args.nrkint.iasnc,
        };
        let ii = args.ii;
        let mut rhs_err: Option<AdiplsError> = None;
        let _ = nrtssl(
            &args.x[args.nibc - 1..],
            &args.y[(args.nibc - 1) * args.iy..],
            &[],
            &[],
            &[],
            |xv, yv, _zk, _ap, _aq, f, fd, _h, _hd, ia, n, _mode| {
                if rhs_err.is_none() {
                    if let Err(e) = rhsnrm(
                        &mesh,
                        xv,
                        yv,
                        f,
                        fd,
                        ia,
                        n,
                        ii,
                        &mut rhs_t,
                        args.aa,
                        args.rot,
                        args.cincnt,
                        args.csexpc,
                    ) {
                        rhs_err = Some(e);
                    }
                }
            },
            ii,
            0,
            args.nn - args.nibc,
            args.iy,
        );
        if let Some(e) = rhs_err {
            return Err(e);
        }
    }

    if args.cincnt.iplneq == 1 {
        let a5 = args.aa.row(5)?;
        for n in args.nw1..=args.nn {
            let n0 = n - 1;
            args.y[n0 * args.iy + 5] = f_sqrt_mesa(a5[n0]);
        }
    } else {
        let a1 = args.aa.row(1)?;
        let a5 = args.aa.row(5)?;
        let a10 = args.aa.row(10)?;
        for n in args.nw1..=args.nn {
            let n0 = n - 1;
            let xn = args.x[n0];
            let efac = ((((xn * xn) * xn) * a1[n0]) * a5[n0]) * a10[n0];
            if efac < 0.0_f64 {
                // `125 format` (`sigout.c.d.f:127-133, 384-385`).
                let f125 = "(' ***** negative energy factor. n, x, aa(1-5,10) =',i5,f10.5,1p6e11.3)";
                let mut items =
                    vec![fi(i32::try_from(n).unwrap_or(i32::MAX)), fr(xn)];
                for i in 1..=5 {
                    items.push(fr(args.aa.get(i, n0)?));
                }
                items.push(fr(a10[n0]));
                print::wfmt(ou, f125, &items)?;
                if pr != ou && pr > 0 {
                    print::wfmt(pr, f125, &items)?;
                }
            }
            args.y[n0 * args.iy + 5] = if efac < 0.0_f64 {
                0.0_f64
            } else {
                f_sqrt_mesa(efac)
            };
        }
    }

    let iwn = if radial { 1_usize } else { 2_usize };
    let mut fct = 1.0_f64;
    for i in 1..=iwn {
        let kwn0 = 5 + i;
        if i == 2 {
            fct = 1.0_f64 / f_sqrt_mesa(args.rhs.ell);
        }
        for n in args.nw1..=args.nn {
            let base = (n - 1) * args.iy;
            args.y[base + kwn0] =
                (fct * args.y[base + (i - 1)]) * args.y[base + 5];
        }
    }

    let nw1_off = (args.nw1 - 1) * args.iy;
    let (xrmx, mut drmx, _d2drmx) = aramax(
        &args.x[args.nw1 - 1..],
        &args.y[nw1_off + 6..],
        args.iy,
        args.nnw,
    );
    if pr > 0 {
        print::wfmt(
            pr,
            "(//' maximum of energy normalized vertical displacement is',1pe13.5,' and occurs at x =',0pf12.7//' renormalized to have maximum value 1')",
            &[fr(drmx), fr(xrmx)],
        )?;
    }
    args.csummm.set_f64(34, drmx)?;
    args.csummm.set_f64(35, xrmx)?;
    if drmx == 0.0_f64 {
        drmx = 1.0_f64;
    }
    let fct_norm = 1.0_f64 / drmx;
    for k0 in 6..(6 + iwn) {
        for n in args.nw1..=args.nn {
            let base = (n - 1) * args.iy;
            args.y[base + k0] *= fct_norm;
        }
    }
    let nout = state.out.nout;
    if nout > 0 && pr > 0 {
        print_solution(args, radial, pr, nout, state.out.nprcen)?;
    }
    // `call order(..., iord, nnw, 1, mdintg, -1)` prints the order
    // (`sigout.c.d.f:199-201`).
    order_print(args.rhs.el, args.iord, -1, args.rot.irotsl, args.rot.em)?;
    if ou != pr {
        print::wfmt(ou, "(' mode order =',i4)", &[fi(args.iord)])?;
    }

    let (xmx, dmx, _d2dmx) = aramax(
        &args.x[args.nw1 - 1..],
        &args.y[nw1_off..],
        args.iy,
        args.nnw,
    );
    if pr > 0 {
        print::wfmt(
            pr,
            "(/' max/surface displacement =',1pe13.5,' and is found at x =',0pf10.7)",
            &[fr(dmx), fr(xmx)],
        )?;
    }
    args.csummm.set_f64(22, dmx)?;
    args.csummm.set_f64(23, xmx)?;

    let aa_nw1: Cow<'_, AmdlAa> = if args.nw1 == 1 {
        Cow::Borrowed(args.aa)
    } else {
        Cow::Owned(args.aa.slice_from(args.nw1 - 1)?)
    };
    let x_nw1 = &args.x[args.nw1 - 1..args.nw1 - 1 + args.nnw];
    let y_nw1 = &args.y[nw1_off..];

    let kiner_out = kiner_with_state(
        x_nw1,
        y_nw1,
        aa_nw1.as_ref(),
        args.rhs.el,
        args.iy,
        args.nnw,
        args.cincnt.iplneq,
        args.cincnt.iekinr,
        args.cprcns.eprufl,
        &mut state.lir_state,
        args.observer,
    )?;
    if pr > 0 {
        print::wfmt(
            pr,
            "(/' normalized dimensionless kinetic energy =',1pe13.5)",
            &[fr(kiner_out.ekin)],
        )?;
    }
    args.csummm.set_f64(24, kiner_out.ekin)?;

    if state.out.iper == 1 {
        let sigv = varfrq_with_observer(
            x_nw1,
            y_nw1,
            &args.rhs.data,
            aa_nw1.as_ref(),
            args.sig,
            args.iy,
            args.nnw,
            args.istsb1,
            args.rhs,
            args.cprcns,
            &mut state.varcon,
            &mut state.varfrq_cache,
            args.observer,
        )?;
        // `maxsd` with destination `abs(sigv)` (offset 0x175c of `sigout_`).
        let sva = sigv.abs();
        let perv = args.rhs.perfac
            / f_sqrt_mesa(if sva > args.cprcns.epsufl {
                sva
            } else {
                args.cprcns.epsufl
            });
        let frqv = 16.666_666_666_667_f64 / perv;
        if pr > 0 {
            print::wfmt(
                pr,
                "(/' period from eigenvalue    =',f12.6,' minutes'//' period from var. integral =',f12.6,' minutes'//' freqv. from var. integral =',f12.6,' mhz')",
                &[fr(per), fr(perv), fr(frqv)],
            )?;
        }
        if ou != pr {
            print::wfmt(
                ou,
                "(' Variational frequency =',1pe13.5,' mHz')",
                &[fr(frqv)],
            )?;
        }
        args.csummm.set_f64(26, perv)?;
        args.csummm.set_f64(27, frqv)?;
    }

    if args.isigcv <= 0 {
        return Ok(());
    }

    let mut icase = 10 * state.out.iper
        + 100 * args.rot.irotsl
        + 10_000 * args.istsb1
        + 100_000 * args.cincnt.iplneq
        + 1_000_000 * args.cincnt.iturpr;
    if args.cincnt.icow == 2 {
        icase += 1;
    } else if args.cincnt.icow == 3 {
        icase += 2;
    }
    if args.rhs.alb != 1.0_f64 || args.bcs.fctsbc != 0.0_f64 {
        icase += 1000;
    }
    let mut ics = args.csummm.icsumm();
    ics[4] = icase;
    args.csummm.set_icsumm(ics);

    if args.rot.irotsl == 1 {
        args.csummm.set_f64(38, args.rot.em)?;
    } else {
        args.csummm.set_f64(38, 0.0_f64)?;
    }

    let frmuhz = 16_666.666_667_f64 / per;
    let flmuhz = frmuhz / (args.rhs.el + 0.5_f64);
    let o = &state.out;
    let window = if o.icaswn >= 0 && icase != o.icaswn {
        Some((
            "(/' ***** Warning: icase =',i10,' .ne. target case =',i10/'       No output to file.')",
            vec![fi(icase), fi(o.icaswn)],
        ))
    } else if notwin(o.sigwn1, o.sigwn2, args.sig) {
        Some((
            "(/' ***** Warning: sigma**2 =',1pe13.5,' not in window',2e13.5/'       No output to file.')",
            vec![fr(args.sig), fr(o.sigwn1), fr(o.sigwn2)],
        ))
    } else if notwin(o.frqwn1, o.frqwn2, frmuhz) {
        Some((
            "(/' ***** Warning: nu (microHz) =',1pe13.5,' not in window',2e13.5/'       No output to file.')",
            vec![fr(frmuhz), fr(o.frqwn1), fr(o.frqwn2)],
        ))
    } else if notwni(o.iorwn1, o.iorwn2, args.iord) {
        Some((
            "(/' ***** Warning: order =',i5,' not in window',2i5/'       No output to file.')",
            vec![fi(args.iord), fi(o.iorwn1), fi(o.iorwn2)],
        ))
    } else if notwin(o.frlwn1, o.frlwn2, flmuhz) {
        Some((
            "(/' ***** Warning: nu/L (microHz) =',1pe13.5,' not in window',2e13.5/'       No output to file.')",
            vec![fr(flmuhz), fr(o.frlwn1), fr(o.frlwn2)],
        ))
    } else {
        None
    };
    if let Some((f, items)) = window {
        print::wfmt(ou, f, &items)?;
        if ou != pr && pr > 0 {
            print::wfmt(pr, f, &items)?;
        }
        return Ok(());
    }

    for (idx, &dval) in args.rhs.data.iter().enumerate() {
        args.csummm.set_f64(2 + idx, dval)?;
    }
    args.csummm.set_f64(15, args.bcs.fctsbc)?;
    args.csummm.set_f64(16, args.bcs.fcttbc)?;
    args.csummm.set_f64(17, args.rhs.alb)?;
    args.csummm.set_f64(18, args.rhs.el)?;
    args.csummm.set_f64(20, args.sig)?;
    args.csummm.set_f64(19, f64::from(args.iord))?;

    if args.rot.irotsl == 1 {
        let nn0 = args.nn - 1;
        let om2 = 1.5_f64
            * (args.aa.get(10, nn0)? - 1.0_f64)
            * args.aa.get(1, nn0)?;
        args.csummm.set_f64(13, om2)?;
    }

    for i in 0..4 {
        args.csummm.set_f64(30 + i, args.y[nn_col + i])?;
    }

    let mut ics = args.csummm.icsumm();
    ics[2] = if args.cincnt.iriche == 1 {
        args.mdintg + 10
    } else {
        args.mdintg
    };
    ics[3] = state.varcon.ivarf;
    ics[5] = 3;
    ics[6] = args.cincnt.iekinr;
    args.csummm.set_icsumm(ics);

    if state.out.irotkr > 0 || state.out.igm1kr == 1 {
        // Kernels see the model from `nw1` on, `aa(1:5, .)` only; the
        // rotation rates are not shifted (`common/comgrp/`, zero where never
        // set) and `csumma` is the grand summary (`sigout.c.d.f:315-322`).
        let ia = 5_usize;
        let nnw = args.nnw;
        let mut aa_flat = vec![0.0_f64; ia * args.nn];
        for i in 1..=ia {
            let row = args.aa.row(i)?;
            for n in 0..args.nn {
                aa_flat[n * ia + i - 1] = row[n];
            }
        }
        let aa_w = &aa_flat[(args.nw1 - 1) * ia..];
        let x_w = &args.x[args.nw1 - 1..];
        let y_w = &args.y[(args.nw1 - 1) * args.iy..];
        let mut cs = [0.0_f64; 50];
        for (i, c) in cs.iter_mut().enumerate() {
            *c = args.csummm.get_f64(i + 1)?;
        }
        if state.out.irotkr > 0 {
            let mut omgrtp = args.rot.omgrtp.clone();
            if omgrtp.len() < nnw {
                omgrtp.resize(nnw, 0.0_f64);
            }
            let out = rotker(
                &cs,
                x_w,
                y_w,
                aa_w,
                &omgrtp,
                args.rhs.el,
                args.sig,
                args.iy,
                ia,
                nnw,
                state.out.irotkr,
                state.crot_split.beta,
                &mut state.delta2_state,
            )?;
            state.crot_split.beta = out.beta;
            state.crot_split.split[..3].copy_from_slice(&out.split);
            for (i, c) in out.cs.iter().enumerate() {
                args.csummm.set_f64(i + 1, *c)?;
                cs[i] = *c;
            }
            // `if(opnfil(idsrkr).and.nscfil(idsrkr)) write(idsrkr)
            // cs,nn,(x(n),w(1,n),n=1,nn)` (`rotker.c.d.f:114-116`).
            let idsrkr = state.dsn.idsrkr;
            if out.record_written
                && state.opnfil(idsrkr)
                && state.nscfil(idsrkr)
            {
                state.unit_writes.push(kernel_record(
                    idsrkr,
                    &out.cs,
                    x_w,
                    &out.kernel,
                    nnw,
                )?);
            }
            if out.record_written {
                state.rotker_records.push(RotkerRecord {
                    cs: out.cs,
                    nn: nnw,
                    x: x_w[..nnw].to_vec(),
                    kernel: out.kernel.clone(),
                });
            }
            let pr = crate::print::istdpr();
            if pr > 0 {
                if out.record_written {
                    crate::print::wfmt(
                        pr,
                        "(///' results on rotational splitting'//' beta =',f12.7)",
                        &[crate::print::fr(out.beta)],
                    )?;
                    if state.out.nprtkr > 1 {
                        let nd = usize::try_from(state.out.nprtkr - 1)
                            .ok()
                            .filter(|&d| d > 0)
                            .map_or(1, |d| 1.max(nnw.saturating_sub(1) / d));
                        let mut items = Vec::new();
                        for n in (0..nnw).step_by(nd) {
                            items.push(crate::print::fi(
                                i32::try_from(n + 1).unwrap_or(i32::MAX),
                            ));
                            items.push(crate::print::fr(x_w[n]));
                            items.push(crate::print::fr(out.kernel[n]));
                        }
                        crate::print::wfmt(
                            pr,
                            "(/' n, x, kernel:'//(i5,0pf10.6,1pe13.5))",
                            &items,
                        )?;
                    }
                    if state.out.irotkr > 10 {
                        crate::print::wlist(
                            pr,
                            &[crate::print::fs("split:")],
                        )?;
                        crate::print::wlist(
                            pr,
                            &[crate::print::fr(out.split[0])],
                        )?;
                        let mut items = Vec::with_capacity(nnw * 5);
                        for n in 0..nnw {
                            items.push(crate::print::fi(
                                i32::try_from(n + 1).unwrap_or(i32::MAX),
                            ));
                            items.push(crate::print::fr(x_w[n]));
                            items.push(crate::print::fr(out.kernel[n]));
                            items.push(crate::print::fr(omgrtp[n]));
                            items.push(crate::print::fr(out.integral[n]));
                        }
                        crate::print::wfmt(
                            pr,
                            "(//' n, x, ker, omega, integral:'/(i5,0pf10.5,1p3e13.5))",
                            &items,
                        )?;
                    }
                }
                if state.out.irotkr > 20 {
                    crate::print::wlist(pr, &[crate::print::fs("split2:")])?;
                    crate::print::wlist(
                        pr,
                        &[
                            crate::print::fr(out.split[1]),
                            crate::print::fr(out.split[2]),
                        ],
                    )?;
                }
            }
        }
        if state.out.igm1kr == 1 {
            let rec = gm1ker(
                x_w,
                y_w,
                aa_w,
                args.sig,
                args.iy,
                ia,
                nnw,
                args.rhs.el,
                args.rhs.ell,
                args.rhs.els,
                args.cprcns.epsufl,
                args.cprcns.eprufl,
                &cs,
                &mut state.varcon,
            )?;
            // `write(idsgkr) cs,nn,(x(n),wrk(1,n),n=1,nn)`, unconditional
            // (`gm1ker.n.d.f:111`).
            state.unit_writes.push(kernel_record(
                state.dsn.idsgkr,
                &rec.cs,
                &rec.x,
                &rec.kernel,
                rec.nn,
            )?);
            state.gm1ker_records.push(rec);
        }
    }
    // Mode on disc (`sigout.c.d.f:325-353`). The reference build calls
    // `nscfil(idsefn)` even when the left operand of `.and.` is false: its
    // `stfile` message (`idsefn  not found` for the astero parameter files,
    // which name no unit 4) is in `adipls.stdout` after every mode
    // (`benchmarks/fortran_mesa/adipls_text_outputs`).
    let efn_open = state.nscfil(state.dsn.idsefn);
    if ((state.out.nfmode >= 1 && args.isolcv != -1) || state.nfmscn == 1)
        && efn_open
    {
        efn_records(args, state)?;
    }

    // Grand summary (`sigout.c.d.f:355-359`).
    if state.dsn.idsgsm > 0 && state.nscfil(state.dsn.idsgsm) {
        state.unit_writes.push(UnitWrite::unformatted(
            state.dsn.idsgsm,
            &[UnfItem::Bits(args.csummm.words())],
        ));
    }

    // Short summary (`sigout.c.d.f:363-367`).
    if state.dsn.idsssm > 0 && state.nscfil(state.dsn.idsssm) {
        let ssm = setssm(args.csummm, &mut state.ssm_state)?;
        if let Some(model) = ssm.model_record {
            state.unit_writes.push(UnitWrite::unformatted(
                state.dsn.idsssm,
                &[UnfItem::Bits(&model.record_words())],
            ));
        }
        state.unit_writes.push(UnitWrite::unformatted(
            state.dsn.idsssm,
            &[UnfItem::Bits(&ssm.ssummm.record_words())],
        ));
        state.ssm_records.push(ssm);
    }

    let obs = setobs_st(
        args.csummm,
        args.cincnt.iriche,
        state.out.iper,
        state.out.ispcpr,
        state.out.irotkr,
        state.nobs_stmx,
        args.rhs.perfac,
        &state.crot_split,
        &mut state.obs_state,
    )?;

    if state.out.ispcpr != 0 {
        state.mode_store.push_from_spcout(&obs, args.csummm)?;
    }

    Ok(())
}
