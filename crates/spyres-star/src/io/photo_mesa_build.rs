// SPDX-License-Identifier: GPL-3.0-or-later
//! Fills a [`MesaStarPhoto`] from a [`StarModel`] as `output_star_photo`
//! reads `star_info` (`star/private/photo_out.f90:31-176`).
//!
//! Most photo words map to a SPYRES field one to one. The words of MESA
//! bookkeeping SPYRES does not keep yet (the
//! timestep-hold sentinels and the `star_info` random-number state outside
//! RSP) are written with the value MESA's `set_starting_star_data` gives
//! them (`star/private/init.f90: 488-512, 720-760`), so a photo differs from
//! MESA's in exactly those words until they are tracked (`#1024`). The
//! setvars and solver counters come from
//! [`crate::state::run_counters::RunCounters`], and the step attempt, retry,
//! redo and finished totals from `aux.step_hist`, where
//! `crate::evolve::evolve::count_step_part1` and `count_step_part2` count
//! them (`star/private/evolve.f90:72-83, 480-492`).
//!
//! The RSP block (`rsp_photo_out`, `star/private/rsp_def.f90:365-394`)
//! comes from [`crate::rsp::def::RspState`]. Upstream writes each of its
//! arrays through `NZN + 1`, one cell past the star (`s% T(1:n)` with
//! `n = NZN + 1`), where the `star_info` arrays and the `RSP` module arrays
//! hold whatever earlier work left; SPYRES writes `0.0` in that cell
//! ([`UNSET_RSP_GHOST_WORDS_ISSUE`]).

use crate::controls::StarError;
use crate::io::history::spec_codes::{
    AVERAGE_XA_OFFSET, BURNING_OFFSET, BURN_RELR_OFFSET, CATEGORY_OFFSET,
    CENTER_XA_OFFSET, CZ_MAX_OFFSET, CZ_TOP_MAX_OFFSET, C_LOG_EPS_BURN_OFFSET,
    LOG_AVERAGE_XA_OFFSET, LOG_CENTER_XA_OFFSET, LOG_SURFACE_XA_OFFSET,
    LOG_TOTAL_MASS_OFFSET, MAX_EPS_NUC_OFFSET, MIXING_OFFSET, MIX_RELR_OFFSET,
    SURFACE_XA_OFFSET, TOTAL_MASS_OFFSET,
};
use crate::io::history::specs::{HistoryColumnSpec, HistoryIsoQuery};
use crate::io::photo_mesa::{
    MesaStarPhoto, NUM_TLIM, RAND_U_LEN, STAR_NUM_XTRA_VALS,
};
use crate::io::star_history_def::{do_get_history_id, HistoryColumnRegistry};
use crate::state::model::StarModel;
use spyres_const::MSUN;

/// Deferred-register issue for the photo words MESA writes from memory it
/// never set when rotation is off (`j_rot`, `D_ST_start`, `nu_ST_start`,
/// `star/private/photo_out.f90:76-80`); SPYRES writes `0.0` there.
pub const UNSET_ROTATION_WORDS_ISSUE: &str = "#1673";

/// Issue for the cell past `NZN` that `rsp_photo_out` writes from memory
/// the run did not set (`star/private/rsp_def.f90:370, 378-383, 392-393`);
/// SPYRES writes `0.0` there.
pub const UNSET_RSP_GHOST_WORDS_ISSUE: &str = "#1706";

/// `v(0..nz)` followed by the `0.0` SPYRES writes for the cell past `NZN`
/// ([`UNSET_RSP_GHOST_WORDS_ISSUE`]).
fn with_ghost(v: &[f64], nz: usize) -> Vec<f64> {
    let mut out = cells(v, nz);
    out.push(0.0);
    out
}

/// The `rsp_photo_out` block (`star/private/rsp_def.f90:365-394`).
fn rsp_block(
    model: &StarModel,
) -> Result<crate::io::photo_mesa::MesaRspPhotoBlock, StarError> {
    let nz = model.nz;
    let r = &model.aux.rsp;
    let chem = r.chem.as_ref().ok_or_else(|| {
        StarError::InvalidInput(String::from(
            "MESA-layout photo: the RSP module composition \
             (init_for_rsp_eos_and_kap) is not set",
        ))
    })?;
    let w: Vec<f64> = r.et_rsp.iter().take(nz).map(|et| et.sqrt()).collect();
    let face: [&[f64]; 24] = [
        &r.fr_rsp,
        &r.lc_rsp,
        &r.lt_rsp,
        &r.y_face_rsp,
        &r.ptrb_rsp,
        &r.chi_rsp,
        &r.coupl_rsp,
        &r.pvsc_rsp,
        &model.t,
        &model.r,
        &r.vol_rsp,
        &w,
        &model.pgas,
        &model.prad,
        &model.csound,
        &model.cp,
        &r.egas_rsp,
        &r.erad_rsp,
        &model.opacity,
        &r.qq_rsp,
        &model.v,
        &model.m,
        &model.dm,
        &model.dm_bar,
    ];
    let work: [&[f64]; 9] = [
        &r.ppp0, &r.ppq0, &r.ppt0, &r.ppc0, &r.vv0, &r.work, &r.workq,
        &r.workt, &r.workc,
    ];
    Ok(crate::io::photo_mesa::MesaRspPhotoBlock {
        nzn: to_i32(nz, "NZN")?,
        xa: chem.xa.clone(),
        comp: [
            chem.x,
            chem.z,
            chem.y,
            chem.abar,
            chem.zbar,
            chem.z53bar,
            chem.xc,
            chem.xn,
            chem.xo,
            chem.xne,
        ],
        // `IBOTOM = NZN/s% RSP_nz_div_IBOTOM` (`rsp_def.f90:245`), which
        // `SPYRES` derives where it is used.
        ibotom: to_i32(
            crate::rsp::def::RspDerivedConsts::from_config(
                &model.controls.rsp,
                nz,
            )
            .ibotom,
            "IBOTOM",
        )?,
        rsp_num_periods: to_i32(r.num_periods, "rsp_num_periods")?,
        period_stats: [
            r.rsp_dt,
            r.period,
            r.delta_r,
            r.delta_mag,
            r.grpdv,
            r.grekm,
            r.grekm_avg_abs,
        ],
        min_scales: [r.rsp_tau_factor, r.min_dr_div_cs, r.min_rad_diff_time],
        min_scale_zones: [r.i_min_dr_div_cs, r.i_min_rad_diff_time],
        psurf_from_atm: r.psurf_from_atm,
        face_arrays: face.iter().map(|a| with_ghost(a, nz)).collect(),
        energies: [
            r.etot,
            r.egrv,
            r.ethe,
            r.ekin,
            r.ede_start,
            r.econ,
            r.te,
            r.elsta,
            r.teff_rsp,
            r.e0,
            r.tt1,
            r.te_start,
            r.t0,
            r.un,
            r.ull,
            r.vmax,
            r.rmax,
            r.lmax,
            r.lmin,
            r.ekmax,
            r.ekmin,
            r.ekmaxl,
            r.ekdel,
            r.rsta,
            r.rmin,
            r.periodl,
            r.period_lin,
            r.pdvwork,
            r.fase0,
        ],
        period_ints: [
            r.inside,
            to_i32(r.iwork, "IWORK")?,
            to_i32(r.id_step, "ID")?,
            r.nstart,
            r.first,
        ],
        lina_periods: r.lina_periods,
        lina_growth_rates: r.lina_growth_rates,
        prev_period_counts: r.prev_period_counts,
        writing_map: r.writing_map,
        work_arrays: work.iter().map(|a| with_ghost(a, nz)).collect(),
    })
}

/// The history part of the photo (`photo_out.f90:141-157`), as the LOGS
/// writer last left it.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PhotoHistoryInfo {
    /// `s% history_column_spec`: one code per `history_columns.list` column
    /// ([`history_spec_code`]).
    pub spec: Vec<i32>,
    /// `s% history_names`, every column of the history header including the
    /// extra and colors columns.
    pub names: Vec<String>,
    /// `s% history_value_is_integer`, parallel to `names`.
    pub is_integer: Vec<bool>,
    /// `s% model_number_of_history_values`.
    pub model_number_of_history_values: i32,
    /// `s% need_to_set_history_names_etc`.
    pub need_to_set_history_names_etc: bool,
}

/// Photo words that come from the run's output bookkeeping rather than the
/// model: the filename fields, `most_recent_photo_name` and the history
/// part.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct MesaPhotoContext {
    /// `model_controls_filename, model_data_filename,
    /// most_recent_profile_filename, most_recent_controls_filename,
    /// most_recent_model_data_filename` (`photo_out.f90:96-99`).
    pub filenames: [String; 5],
    /// `s% most_recent_photo_name`, set to the file being written
    /// (`star/private/evolve_support.f90:296`).
    pub most_recent_photo_name: String,
    /// The history part, `None` before the history columns are read.
    pub history: Option<PhotoHistoryInfo>,
    /// Bodies of the records `other_photo_write` writes
    /// (`star/private/photo_out.f90:166-168`), from the run's extras.
    pub other_photo_records: Vec<Vec<u8>>,
    /// `s% extra_iwork` and `s% extra_work` (`photo_out.f90:127-134`), from
    /// the run's extras.
    /// `s% extra_iwork` and `s% extra_work` (`photo_out.f90:127-134`), from
    /// the run's extras or loaded restart photo.
    pub extra_info: (Vec<i32>, Vec<f64>),
    /// `s% ixtra` (`photo_out.f90:137`).
    pub ixtra: Vec<i32>,
    /// `s% xtra` (`photo_out.f90:138`).
    pub xtra: Vec<f64>,
    /// `s% lxtra` (`photo_out.f90:139`).
    pub lxtra: Vec<bool>,
}

impl MesaPhotoContext {
    /// Returns `true` when the photo holds non-empty `extra_iwork`/
    /// `extra_work` or any non-default `ixtra`/`xtra`/`lxtra` word.
    #[must_use]
    pub fn has_non_default_xtra(&self) -> bool {
        !self.extra_info.0.is_empty()
            || !self.extra_info.1.is_empty()
            || self.ixtra.iter().any(|&v| v != 0)
            || self.xtra.iter().any(|&v| v != 0.0)
            || self.lxtra.iter().any(|&v| v)
    }
}

fn pad_star_xtra<T: Copy>(src: &[T], default: T) -> Vec<T> {
    let mut out = vec![default; STAR_NUM_XTRA_VALS];
    let n = src.len().min(STAR_NUM_XTRA_VALS);
    out[..n].copy_from_slice(&src[..n]);
    out
}

/// The `&controls` string `key` as the run's inlists left it, or `default`
/// for a control no inlist set (the `ctrls_io` module variable,
/// `star/private/ctrls_io.f90:600-711`).
#[must_use]
pub fn namelist_string(model: &StarModel, key: &str, default: &str) -> String {
    match model
        .controls_namelist
        .as_ref()
        .and_then(|n| n.section.scalars.get(key))
    {
        Some(spyres_schema::ControlValue::String(v)) => v.clone(),
        _ => default.to_owned(),
    }
}

/// As [`namelist_string`] for a logical control.
#[must_use]
pub fn namelist_bool(model: &StarModel, key: &str, default: bool) -> bool {
    match model
        .controls_namelist
        .as_ref()
        .and_then(|n| n.section.scalars.get(key))
    {
        Some(spyres_schema::ControlValue::Logical(v)) => *v,
        _ => default,
    }
}

/// `get_model_profile_filename` (`star/private/profile.f90:1163-1184`):
/// `<log_directory>/<prefix><n><suffix>` with `n` written without padding.
#[must_use]
pub fn mesa_log_filename(
    log_directory: &str,
    prefix: &str,
    n: usize,
    suffix: &str,
) -> String {
    format!(
        "{}/{}{n}{}",
        log_directory.trim(),
        prefix.trim(),
        suffix.trim()
    )
}

/// The `history_column_spec` code `add_history_columns` stores for `spec`
/// (`star/private/history_specs.f90:30-66, 470-520`; decoded by
/// `do_col_pass2`, `star/private/history.f90:927-1070`). Colors columns are
/// counted with the colors module, not in the spec, and return `None`.
#[must_use]
pub fn history_spec_code(
    spec: &HistoryColumnSpec,
    registry: &HistoryColumnRegistry,
) -> Option<i32> {
    let code = match spec {
        HistoryColumnSpec::Scalar(name) => do_get_history_id(registry, name),
        HistoryColumnSpec::CategoryLuminosity(i) => CATEGORY_OFFSET + i,
        HistoryColumnSpec::CenterLogEpsBurn(i) => C_LOG_EPS_BURN_OFFSET + i,
        HistoryColumnSpec::Nuclide(q, cid, _) => {
            let base = match q {
                HistoryIsoQuery::Center => CENTER_XA_OFFSET,
                HistoryIsoQuery::Surface => SURFACE_XA_OFFSET,
                HistoryIsoQuery::Average => AVERAGE_XA_OFFSET,
                HistoryIsoQuery::TotalMass => TOTAL_MASS_OFFSET,
                HistoryIsoQuery::LogCenter => LOG_CENTER_XA_OFFSET,
                HistoryIsoQuery::LogSurface => LOG_SURFACE_XA_OFFSET,
                HistoryIsoQuery::LogAverage => LOG_AVERAGE_XA_OFFSET,
                HistoryIsoQuery::LogTotalMass => LOG_TOTAL_MASS_OFFSET,
                HistoryIsoQuery::MaxEpsNucLog => MAX_EPS_NUC_OFFSET,
                HistoryIsoQuery::CzTopLog => CZ_TOP_MAX_OFFSET,
                HistoryIsoQuery::CzLog => CZ_MAX_OFFSET,
            };
            base + cid
        }
        // Region `ii` occupies codes `offset + 2*ii - 1` (type) and
        // `offset + 2*ii` (top) (`history.f90:935-998`).
        HistoryColumnSpec::MixType(ii) => MIXING_OFFSET + 2 * ii - 1,
        HistoryColumnSpec::MixQtop(ii) => MIXING_OFFSET + 2 * ii,
        HistoryColumnSpec::MixRelrType(ii) => MIX_RELR_OFFSET + 2 * ii - 1,
        HistoryColumnSpec::MixRelrTop(ii) => MIX_RELR_OFFSET + 2 * ii,
        HistoryColumnSpec::BurnType(ii) => BURNING_OFFSET + 2 * ii - 1,
        HistoryColumnSpec::BurnQtop(ii) => BURNING_OFFSET + 2 * ii,
        HistoryColumnSpec::BurnRelrType(ii) => BURN_RELR_OFFSET + 2 * ii - 1,
        HistoryColumnSpec::BurnRelrTop(ii) => BURN_RELR_OFFSET + 2 * ii,
        // `rate_offset + i` for 1-based net reaction `i`
        // (`history.f90:1011-1014, 1272-1302`).
        HistoryColumnSpec::Rate(kind, i, _) => {
            crate::io::history::spec_codes::rate_offset(*kind) + i
        }
        HistoryColumnSpec::ColorBolMag(_)
        | HistoryColumnSpec::ColorBolFlux(_)
        | HistoryColumnSpec::ColorInterpRad(_)
        | HistoryColumnSpec::ColorBand(_, _) => return None,
    };
    i32::try_from(code).ok()
}

/// Hydro variable numbering of `set_var_info`
/// (`star/private/alloc.f90:2301-2437`): returns the 26 indices of
/// [`crate::io::photo_mesa::VAR_INDEX_NAMES`] (1-based, `0` when absent)
/// and `nvar_hydro`.
#[must_use]
pub fn mesa_var_indices(
    v_flag: bool,
    u_flag: bool,
    rti_flag: bool,
    rsp_flag: bool,
    rsp2_flag: bool,
    w_div_wc_flag: bool,
    j_rot_flag: bool,
) -> ([i32; 26], i32) {
    let mut i = 0_i32;
    let mut next = |on: bool| {
        if on {
            i += 1;
            i
        } else {
            0
        }
    };
    let i_lnd = next(true);
    let i_lnt = next(true);
    let i_lnr = next(true);
    let i_lum = next(!rsp_flag);
    let i_v = next(v_flag);
    let i_u = next(u_flag);
    let i_alpha_rti = next(rti_flag);
    let i_et_rsp = next(rsp_flag);
    let i_erad_rsp = next(rsp_flag);
    let i_fr_rsp = next(rsp_flag);
    let i_w = next(rsp2_flag);
    let i_hp = next(rsp2_flag);
    let i_w_div_wc = next(w_div_wc_flag);
    let i_j_rot = next(j_rot_flag);
    let nvar_hydro = i;
    let (i_dlnd_dt, i_dlne_dt, i_equl, i_dlnr_dt, i_dv_dt, i_du_dt) =
        if i_v != 0 || i_u != 0 {
            (i_lnd, i_lnt, i_lum, i_lnr, i_v, i_u)
        } else {
            (i_lnr, i_lum, i_lnd, 0, i_lnt, 0)
        };
    (
        [
            i_lnd,
            i_lnt,
            i_lnr,
            i_lum,
            i_et_rsp,
            i_erad_rsp,
            i_fr_rsp,
            i_v,
            i_u,
            i_alpha_rti,
            i_w,
            i_hp,
            i_w_div_wc,
            i_j_rot,
            i_dv_dt,
            i_equl,
            i_dlnd_dt,
            i_dlne_dt,
            i_et_rsp,   // i_dEt_RSP_dt
            i_erad_rsp, // i_derad_RSP_dt
            i_fr_rsp,   // i_dFr_RSP_dt
            i_du_dt,
            i_dlnr_dt,
            i_alpha_rti, // i_dalpha_RTI_dt
            i_w,         // i_detrb_dt
            i_hp,        // i_equ_Hp
        ],
        nvar_hydro,
    )
}

fn i64_to_i32(v: i64, what: &str) -> Result<i32, StarError> {
    i32::try_from(v).map_err(|_| {
        StarError::InvalidInput(format!(
            "photo field {what} = {v} does not fit a Fortran integer"
        ))
    })
}

fn to_i32(v: usize, what: &str) -> Result<i32, StarError> {
    i32::try_from(v).map_err(|_| {
        StarError::InvalidInput(format!(
            "photo field {what} = {v} does not fit a Fortran integer"
        ))
    })
}

/// `src[0..nz]`, or `nz` zeros when `src` is shorter (an array SPYRES does
/// not allocate for this model).
fn cells(src: &[f64], nz: usize) -> Vec<f64> {
    if src.len() >= nz {
        src[..nz].to_vec()
    } else {
        vec![0.0; nz]
    }
}

/// `init_random` (`star/private/star_utils.f90:3474-3504`) as packed by
/// [`crate::rsp::grid::MesaRanmar::pack`]: `u(1:97)`, `c, cd, cm`, `i97`,
/// `j97`.
fn rand_words(model: &StarModel) -> (i32, i32, Vec<f64>, [f64; 3]) {
    let p = model.aux.rsp.rng.pack();
    let u = p[1..=RAND_U_LEN].to_vec();
    (p[101] as i32, p[102] as i32, u, [p[98], p[99], p[100]])
}

impl MesaStarPhoto {
    /// Collects the photo words of `model` and `ctx`
    /// (`star/private/photo_out.f90:31-176`).
    ///
    /// Where rotation is off MESA writes `j_rot`, `D_ST_start` and
    /// `nu_ST_start` from memory it never set; SPYRES writes `0.0` there
    /// ([`UNSET_ROTATION_WORDS_ISSUE`], `#1673`). With rotation on, the
    /// arrays SPYRES holds are written whatever `have_ST_start_info` says, as
    /// upstream does.
    ///
    /// # Errors
    /// [`StarError::InvalidInput`] for a counter that does not fit an
    /// `i32`, a network that does not load, or an `RSP_flag` star whose
    /// `RSP` module composition is not set.
    pub fn from_model(
        model: &StarModel,
        ctx: &MesaPhotoContext,
    ) -> Result<Self, StarError> {
        let c = &model.controls;
        let nz = model.nz;
        let species = model.species;
        let (var_indices, nvar_hydro) = mesa_var_indices(
            c.v_flag,
            c.u_flag,
            c.rti_flag,
            c.rsp_flag,
            c.rsp2_flag,
            c.w_div_wc_flag,
            c.j_rot_flag,
        );
        let xh = mesa_xh(model, &var_indices, nvar_hydro)?;
        let net = crate::micro::micro::resolve_model_net(model)?;
        let sh = &model.aux.step_hist;
        let aux = &model.aux;
        let rot = c.rotation_flag;
        let st = &aux.st_start;
        // With rotation off MESA writes j_rot, D_ST_start and nu_ST_start
        // from memory it never set; SPYRES writes 0.0 there and the
        // comparator masks those words (#1673).
        let st_ok =
            rot && st.d_st_start.len() >= nz && st.nu_st_start.len() >= nz;
        let (rand_i97, rand_j97, rand_u, rand_c_cd_cm) = rand_words(model);
        let model_number = to_i32(model.model_number, "model_number")?;
        let total_iters = to_i32(
            model.total_num_solver_iterations,
            "total_num_solver_iterations",
        )?;
        // `number_of_history_columns = -1`,
        // `model_number_of_history_values = -1` and
        // `need_to_set_history_names_etc = .true.` before the first history
        // evaluation (`star/private/init.f90:581-583`).
        let hist = ctx.history.clone().unwrap_or_default();
        let have_hist = ctx.history.is_some();
        let rc = &model.run_counters;
        let counters = [
            i64_to_i32(rc.num_skipped_setvars, "num_skipped_setvars")?,
            to_i32(model.num_retries, "num_retries")?,
            i64_to_i32(rc.num_setvars, "num_setvars")?,
            total_iters,
            i64_to_i32(
                rc.total_num_solver_relax_iterations,
                "total_num_solver_relax_iterations",
            )?,
            to_i32(model.total_num_solver_calls, "total_num_solver_calls")?,
            i64_to_i32(
                rc.total_num_solver_relax_calls_made,
                "total_num_solver_relax_calls_made",
            )?,
            i64_to_i32(
                rc.total_num_solver_calls_converged,
                "total_num_solver_calls_converged",
            )?,
            i64_to_i32(
                rc.total_num_solver_relax_calls_converged,
                "total_num_solver_relax_calls_converged",
            )?,
            i64_to_i32(sh.total_step_attempts, "total_step_attempts")?,
            i64_to_i32(
                sh.total_relax_step_attempts,
                "total_relax_step_attempts",
            )?,
            i64_to_i32(sh.total_step_retries, "total_step_retries")?,
            i64_to_i32(
                sh.total_relax_step_retries,
                "total_relax_step_retries",
            )?,
            i64_to_i32(sh.total_step_redos, "total_step_redos")?,
            i64_to_i32(sh.total_relax_step_redos, "total_relax_step_redos")?,
            i64_to_i32(sh.total_steps_finished, "total_steps_finished")?,
            i64_to_i32(
                sh.total_relax_steps_finished,
                "total_relax_steps_finished",
            )?,
            to_i32(aux.num_hydro_merges, "num_hydro_merges")?,
            to_i32(aux.num_hydro_splits, "num_hydro_splits")?,
            to_i32(aux.num_solver_setvars, "num_solver_setvars")?,
            to_i32(aux.mesh_call_number, "mesh_call_number")?,
            to_i32(model.solver_call_number, "solver_call_number")?,
            to_i32(aux.diffusion_call_number, "diffusion_call_number")?,
        ];
        let why_counts = |v: &[usize]| -> Result<Vec<i32>, StarError> {
            (0..NUM_TLIM)
                .map(|i| to_i32(v.get(i).copied().unwrap_or(0), "dt_why_count"))
                .collect()
        };
        Ok(Self {
            initial_z: c.initial_z,
            total_num_solver_iterations: total_iters,
            nz: to_i32(nz, "nz")?,
            nvar_hydro,
            nvar_chem: to_i32(species, "nvar_chem")?,
            nvar_total: nvar_hydro + to_i32(species, "species")?,
            flags: [
                c.v_flag,
                c.u_flag,
                rot,
                c.rsp2_flag,
                c.rsp_flag,
                c.rti_flag,
                c.w_div_wc_flag,
                c.j_rot_flag,
                c.d_omega_flag,
                c.am_nu_rot_flag,
                aux.have_mlt_vc,
            ],
            species: to_i32(species, "species")?,
            num_reactions: to_i32(net.num_reactions, "num_reactions")?,
            model_number,
            mass_and_time: [
                model.mstar / MSUN,
                model.mstar,
                model.xmstar,
                model.m_center,
                model.v_center,
                model.r_center,
                model.l_center,
                model.time_sec,
                model.dt,
            ],
            // Only `read_star_photo` sets it (`star/private/init.f90:688`).
            have_previous_conv_vel: false,
            was_in_implicit_wind_limit: sh.was_in_implicit_wind_limit,
            using_revised_net_name: sh.using_revised_net_name,
            revised_net_name: sh.revised_net_name.clone(),
            using_revised_max_yr_dt: sh.using_revised_max_yr_dt,
            revised_max_yr_dt: sh.revised_max_yr_dt,
            astero_using_revised_max_yr_dt: sh.astero_using_revised_max_yr_dt,
            astero_revised_max_yr_dt: sh.astero_revised_max_yr_dt,
            cumulative_energy_error: aux.cumulative_energy_error,
            cumulative_extra_heating: sh.cumulative_extra_heating,
            have_initial_energy_integrals: sh.have_initial_energy_integrals,
            total_energy_initial: sh.total_energy_initial,
            force_factors: [
                sh.force_tau_factor,
                sh.force_tsurf_factor,
                sh.force_opacity_factor,
            ],
            crystal_core_boundary_mass: aux.crystal_core_boundary_mass,
            net_name: model.job.net_name.clone(),
            dq: cells(&model.dq, nz),
            xa: model.xa[..nz * species].to_vec(),
            xh,
            omega: cells(&model.omega, nz),
            j_rot: if rot {
                cells(&model.j_rot, nz)
            } else {
                vec![0.0; nz]
            },
            mlt_vc: cells(&model.mlt_vc, nz),
            conv_vel: cells(&model.conv_vel, nz),
            d_st_start: if st_ok {
                cells(&st.d_st_start, nz)
            } else {
                vec![0.0; nz]
            },
            nu_st_start: if st_ok {
                cells(&st.nu_st_start, nz)
            } else {
                vec![0.0; nz]
            },
            have_st_start_info: st.have_st_start_info,
            rsp_num_periods: to_i32(aux.rsp.num_periods, "rsp_num_periods")?,
            rsp_dt: aux.rsp.rsp_dt,
            rsp_period: aux.rsp.period,
            rsp_have_set_velocities: aux.rsp.have_set_velocities,
            dt_limit_ratio: model.dt_limit_ratio,
            tau_base: model.tau_base,
            var_indices,
            filenames: ctx.filenames.clone(),
            recent_log_header: i64_to_i32(
                sh.recent_log_header,
                "recent_log_header",
            )?,
            phase_of_evolution: sh.phase_of_evolution,
            dt_next: model.dt_next,
            dt_next_unclipped: sh.dt_next_unclipped,
            counters,
            step_reals: [
                aux.mixing.gradt_excess_alpha,
                aux.mixing.gradt_excess_alpha_old,
                model.teff,
                model.mstar_dot,
                sh.power_nuc_burn,
                sh.power_h_burn,
                sh.power_he_burn,
                sh.power_z_burn,
                sh.power_photo,
            ],
            why_tlim: to_i32(model.why_tlim, "why_Tlim")?,
            dt_why_count: why_counts(&sh.dt_why_count)?,
            dt_why_retry_count: why_counts(&sh.dt_why_retry_count)?,
            // `timestep_hold` and `model_number_for_last_retry` hold MESA's
            // default-integer values, sentinels included (`photo_out.f90:122`).
            retry_ints: [
                i64_to_i32(sh.timestep_hold, "timestep_hold")?,
                i64_to_i32(
                    sh.model_number_for_last_retry,
                    "model_number_for_last_retry",
                )?,
                0, // model_number_for_last_retry_old: not tracked
                i32::try_from(model.init_model_number).map_err(|_| {
                    StarError::InvalidInput(String::from(
                        "init_model_number does not fit a Fortran integer",
                    ))
                })?,
            ],
            most_recent_photo_name: ctx.most_recent_photo_name.clone(),
            rand_i97,
            rand_j97,
            rand_u,
            rand_c_cd_cm,
            extra_iwork: ctx.extra_info.0.clone(),
            extra_work: ctx.extra_info.1.clone(),
            ixtra: if ctx.ixtra.is_empty() {
                model.aux.step_hist.ixtra.to_vec()
            } else {
                pad_star_xtra(&ctx.ixtra, 0)
            },
            xtra: if ctx.xtra.is_empty() {
                model.aux.step_hist.xtra.to_vec()
            } else {
                pad_star_xtra(&ctx.xtra, 0.0)
            },
            lxtra: if ctx.lxtra.is_empty() {
                model.aux.step_hist.lxtra.to_vec()
            } else {
                pad_star_xtra(&ctx.lxtra, false)
            },
            history_column_spec: have_hist.then(|| hist.spec.clone()),
            number_of_history_columns: if have_hist {
                to_i32(hist.names.len(), "number_of_history_columns")?
            } else {
                -1
            },
            // The later of the last history row and the last other
            // gathering of history data (terminal trace values or `pgstar`,
            // `star/private/history.f90:493`).
            model_number_of_history_values: if have_hist {
                hist.model_number_of_history_values.max(i64_to_i32(
                    sh.history_data_model_number,
                    "model_number_of_history_values",
                )?)
            } else {
                -1
            },
            need_to_set_history_names_etc: if have_hist {
                hist.need_to_set_history_names_etc
            } else {
                true
            },
            history_value_is_integer: hist.is_integer,
            history_names: hist.names,
            rsp: if c.rsp_flag {
                Some(rsp_block(model)?)
            } else {
                None
            },
            other_photo_records: ctx.other_photo_records.clone(),
        })
    }
}

/// The bytes `output_to_file` writes for `model` under `photo_name`
/// (`star/private/evolve_support.f90:275-303`): the MESA layout, with
/// `most_recent_photo_name = photo_name` (`:296`).
///
/// # Errors
/// As [`MesaStarPhoto::from_model`] and [`MesaStarPhoto::encode`].
pub fn mesa_star_photo_bytes(
    model: &StarModel,
    ctx: &MesaPhotoContext,
    photo_name: &str,
) -> Result<Vec<u8>, StarError> {
    let mut ctx = ctx.clone();
    photo_name.clone_into(&mut ctx.most_recent_photo_name);
    MesaStarPhoto::from_model(model, &ctx)?.encode()
}

/// `xh(1:nvar_hydro, 1:nz)` in `set_var_info` order (`alloc.f90:2301-2437`)
/// from the SPYRES per-variable vectors.
fn mesa_xh(
    model: &StarModel,
    idx: &[i32; 26],
    nvar_hydro: i32,
) -> Result<Vec<f64>, StarError> {
    let nz = model.nz;
    let nv = usize::try_from(nvar_hydro).unwrap_or(0);
    // `xh(i_w_div_wc,:)` keeps the solver's last iterate
    // (`star/private/struct_burn_mix.f90:150-152` before the solve, then the
    // corrections); `w_div_w_crit_roche` is clipped from it in
    // `set_vars_for_solver` (`solver_support.f90:1276-1283`) and recomputed
    // after the step (`hydro_rotation.f90:238, 371, 390`), so the photo reads
    // the packed slot, not `aux.w_div_wc`.
    let w_div_wc_xh: Vec<f64> = match model.layout.i_w_div_wc {
        Some(iwc) if model.xh.len() == nz * model.layout.nvar_hydro => (0..nz)
            .map(|k| model.xh[k * model.layout.nvar_hydro + iwc])
            .collect(),
        _ => model.aux.w_div_wc.clone(),
    };
    let w: Vec<f64> = if model.controls.rsp2_flag {
        (0..nz)
            .map(|k| crate::io::profile_getval_extra::get_w(model, k))
            .collect()
    } else {
        Vec::new()
    };
    // (index into VAR_INDEX_NAMES, source vector).
    let cols: [(usize, &[f64]); 14] = [
        (0, &model.lnd),
        (1, &model.ln_t),
        (2, &model.ln_r),
        (3, &model.lum),
        (4, &model.aux.rsp.et_rsp),
        (5, &model.aux.rsp.erad_rsp),
        (6, &model.aux.rsp.fr_rsp),
        (7, &model.v),
        (8, &model.u),
        (9, &model.aux.alpha_rti),
        (10, &w),
        (11, &model.aux.rsp.hp_face),
        (12, &w_div_wc_xh),
        (13, &model.j_rot),
    ];
    let mut xh = vec![0.0; nv * nz];
    for (slot, src) in cols {
        let Ok(i) = usize::try_from(idx[slot]) else {
            continue;
        };
        if i == 0 {
            continue;
        }
        if src.len() < nz {
            return Err(StarError::InvalidInput(format!(
                "MESA-layout photo: hydro variable {} has {} cells, nz = {nz}",
                crate::io::photo_mesa::VAR_INDEX_NAMES[slot],
                src.len()
            )));
        }
        for k in 0..nz {
            xh[k * nv + i - 1] = src[k];
        }
    }
    Ok(xh)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn var_indices_match_mesa_photo_without_velocity() {
        // irradiated_planet photo x084 (MESA 26.4.1): i_lnd..i_lum = 1..4,
        // i_dv_dt = 2, i_equL = 1, i_dlnd_dt = 3, i_dlnE_dt = 4.
        let (idx, nvar) =
            mesa_var_indices(false, false, false, false, false, false, false);
        assert_eq!(nvar, 4);
        assert_eq!(&idx[..4], &[1, 2, 3, 4]);
        assert_eq!(&idx[14..18], &[2, 1, 3, 4]);
        assert_eq!(idx[22], 0);
    }

    #[test]
    fn var_indices_with_velocity_and_rsp2() {
        let (idx, nvar) =
            mesa_var_indices(true, false, false, false, true, false, false);
        assert_eq!(nvar, 7);
        assert_eq!(idx[7], 5); // i_v
        assert_eq!((idx[10], idx[11]), (6, 7)); // i_w, i_Hp
        assert_eq!((idx[24], idx[25]), (6, 7)); // i_detrb_dt, i_equ_Hp
        assert_eq!(idx[22], 3); // i_dlnR_dt = i_lnR
    }

    #[test]
    fn log_filename_has_no_padding() {
        assert_eq!(
            mesa_log_filename("LOGS ", "profile", 1, ".data"),
            "LOGS/profile1.data"
        );
    }
}
