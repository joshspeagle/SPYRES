// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA 26.4.1 star photo file layout: every record `output_star_photo`
//! writes (`star/private/photo_out.f90:31-176`) and `read_star_photo` reads
//! back (`star/private/photo_in.f90`), with the RSP block of `rsp_photo_out`
//! (`star/private/rsp_def.f90:365-394`).
//!
//! [`MesaStarPhoto`] holds the photo's contents field by field, in the order
//! and with the types upstream writes them. [`MesaStarPhoto::encode`] and
//! [`MesaStarPhoto::decode`] convert between that struct and the bytes of the
//! Fortran unformatted sequential file. Array fields keep Fortran column-major
//! order: `xa` is `xa(1:species, 1:nz)` with the species index fastest, and
//! `xh` is `xh(1:nvar_hydro, 1:nz)`.

use spyres_utils::fortran_unformatted::{RecordReader, RecordWriter};

use crate::controls::StarError;

/// `star_def_version` (`star_data/public/star_data_def.inc:4`).
pub const STAR_DEF_VERSION: i32 = 17;
/// `strlen` (`const/public/const_def.f90:37`), the length of `net_name`,
/// `revised_net_name` and the filename fields.
pub const STRLEN: usize = 256;
/// `numTlim` (`star_data/public/star_data_def.inc:105`).
pub const NUM_TLIM: usize = 58;
/// `rand_u_len` (`star_data/public/star_data_def.inc:14`).
pub const RAND_U_LEN: usize = 97;
/// `star_num_xtra_vals` (`star_data/private/star_job_controls_params.inc:2`).
pub const STAR_NUM_XTRA_VALS: usize = 30;
/// `maxlen_history_column_name` (`star_data/public/star_data_def.inc:360`).
pub const MAXLEN_HISTORY_COLUMN_NAME: usize = 80;
/// `max_num_rsp_LINA_modes`, the length written for `rsp_LINA_periods(1:3)`.
pub const RSP_LINA_MODES: usize = 3;

/// The 26 `i_*` variable and equation indices of the fourth part's second
/// record (`photo_out.f90:89-94`), in upstream order.
pub const VAR_INDEX_NAMES: [&str; 26] = [
    "i_lnd",
    "i_lnT",
    "i_lnR",
    "i_lum",
    "i_Et_RSP",
    "i_erad_RSP",
    "i_Fr_RSP",
    "i_v",
    "i_u",
    "i_alpha_RTI",
    "i_w",
    "i_Hp",
    "i_w_div_wc",
    "i_j_rot",
    "i_dv_dt",
    "i_equL",
    "i_dlnd_dt",
    "i_dlnE_dt",
    "i_dEt_RSP_dt",
    "i_derad_RSP_dt",
    "i_dFr_RSP_dt",
    "i_du_dt",
    "i_dlnR_dt",
    "i_dalpha_RTI_dt",
    "i_detrb_dt",
    "i_equ_Hp",
];

/// The 23 integer solver and step counters that open the seventh part's
/// record (`photo_out.f90:107-118`), in upstream order.
pub const COUNTER_NAMES: [&str; 23] = [
    "num_skipped_setvars",
    "num_retries",
    "num_setvars",
    "total_num_solver_iterations",
    "total_num_solver_relax_iterations",
    "total_num_solver_calls_made",
    "total_num_solver_relax_calls_made",
    "total_num_solver_calls_converged",
    "total_num_solver_relax_calls_converged",
    "total_step_attempts",
    "total_relax_step_attempts",
    "total_step_retries",
    "total_relax_step_retries",
    "total_step_redos",
    "total_relax_step_redos",
    "total_steps_finished",
    "total_relax_steps_finished",
    "num_hydro_merges",
    "num_hydro_splits",
    "num_solver_setvars",
    "mesh_call_number",
    "solver_call_number",
    "diffusion_call_number",
];

/// The 9 real values after the counters (`photo_out.f90:119-120`).
pub const STEP_REAL_NAMES: [&str; 9] = [
    "gradT_excess_alpha",
    "gradT_excess_alpha_old",
    "Teff",
    "mstar_dot",
    "power_nuc_burn",
    "power_h_burn",
    "power_he_burn",
    "power_z_burn",
    "power_photo",
];

/// The RSP composition scalars of `rsp_photo_out` before the integer
/// `IBOTOM` (`rsp_def.f90:373`), all `real(dp)`, in upstream order.
pub const RSP_SCALAR_NAMES_A: [&str; 10] = [
    "X", "Z", "Y", "abar", "zbar", "z53bar", "XC", "XN", "XO", "Xne",
];

/// The RSP energy and period scalars (`rsp_def.f90:384-388`), all
/// `real(dp)`, from `ETOT` to `FASE0`.
pub const RSP_ENERGY_NAMES: [&str; 29] = [
    "ETOT",
    "EGRV",
    "ETHE",
    "EKIN",
    "EDE_start",
    "ECON",
    "TE",
    "ELSTA",
    "TEFF",
    "E0",
    "TT1",
    "TE_start",
    "T0",
    "UN",
    "ULL",
    "VMAX",
    "RMAX",
    "LMAX",
    "LMIN",
    "EKMAX",
    "EKMIN",
    "EKMAXL",
    "EKDEL",
    "RSTA",
    "RMIN",
    "PERIODL",
    "PERIODLIN",
    "PDVWORK",
    "FASE0",
];

/// The 24 face arrays `s% Fr(1:n)` to `s% dm_bar(1:n)` of `rsp_photo_out`
/// (`rsp_def.f90:378-383`), in upstream order.
pub const RSP_FACE_ARRAY_NAMES: [&str; 24] = [
    "Fr", "Lc", "Lt", "Y_face", "Ptrb", "Chi", "COUPL", "Pvsc", "T", "r",
    "Vol", "RSP_w", "Pgas", "Prad", "csound", "Cp", "egas", "erad", "opacity",
    "QQ", "v", "M", "dm", "dm_bar",
];

/// The 9 RSP work arrays `PPP0(1:n)` to `WORKC(1:n)` (`rsp_def.f90:392-393`).
pub const RSP_WORK_ARRAY_NAMES: [&str; 9] = [
    "PPP0", "PPQ0", "PPT0", "PPC0", "VV0", "WORK", "WORKQ", "WORKT", "WORKC",
];

/// The RSP block `rsp_photo_out` writes when `RSP_flag` is set
/// (`star/private/rsp_def.f90:365-394`). Arrays have `NZN + 1` entries.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct MesaRspPhotoBlock {
    /// `NZN`, the RSP zone count.
    pub nzn: i32,
    /// `xa(1:species)`, the RSP module's uniform composition.
    pub xa: Vec<f64>,
    /// `X, Z, Y, abar, zbar, z53bar, XC, XN, XO, Xne` ([`RSP_SCALAR_NAMES_A`]).
    pub comp: [f64; 10],
    /// `IBOTOM`.
    pub ibotom: i32,
    /// `s% RSP_num_periods`.
    pub rsp_num_periods: i32,
    /// `s% RSP_dt, s% RSP_period, s% rsp_DeltaR, s% rsp_DeltaMag,
    /// s% rsp_GRPDV, s% rsp_GREKM, s% rsp_GREKM_avg_abs`.
    pub period_stats: [f64; 7],
    /// `rsp_tau_factor, rsp_min_dr_div_cs, rsp_min_rad_diff_time`.
    pub min_scales: [f64; 3],
    /// `i_min_dr_div_cs, i_min_rad_diff_time`.
    pub min_scale_zones: [i32; 2],
    /// `Psurf_from_atm`.
    pub psurf_from_atm: f64,
    /// The 24 face arrays of [`RSP_FACE_ARRAY_NAMES`], each `NZN + 1` long.
    pub face_arrays: Vec<Vec<f64>>,
    /// The 29 scalars of [`RSP_ENERGY_NAMES`].
    pub energies: [f64; 29],
    /// `INSIDE, IWORK, ID, NSTART, FIRST`.
    pub period_ints: [i32; 5],
    /// `s% rsp_LINA_periods(1:3)`.
    pub lina_periods: [f64; RSP_LINA_MODES],
    /// `s% rsp_LINA_growth_rates(1:3)`.
    pub lina_growth_rates: [f64; RSP_LINA_MODES],
    /// `run_num_retries_prev_period, prev_cycle_run_num_steps,
    /// run_num_iters_prev_period`.
    pub prev_period_counts: [i32; 3],
    /// `writing_map`.
    pub writing_map: bool,
    /// The 9 work arrays of [`RSP_WORK_ARRAY_NAMES`], each `NZN + 1` long.
    pub work_arrays: Vec<Vec<f64>>,
}

/// One MESA 26.4.1 star photo, field by field (`photo_out.f90:31-176`).
///
/// Records written by the `other_photo_write` hook are kept verbatim in
/// [`MesaStarPhoto::other_photo_records`]; upstream's default hook writes
/// none.
#[derive(Debug, Clone, PartialEq, Default)]
#[allow(clippy::struct_excessive_bools)]
pub struct MesaStarPhoto {
    // part 1 (photo_out.f90:52-72)
    /// `s% initial_z`.
    pub initial_z: f64,
    /// `s% total_num_solver_iterations` as written in the first part.
    pub total_num_solver_iterations: i32,
    /// `s% nz`.
    pub nz: i32,
    /// `s% nvar_hydro`.
    pub nvar_hydro: i32,
    /// `s% nvar_chem`.
    pub nvar_chem: i32,
    /// `s% nvar_total`.
    pub nvar_total: i32,
    /// `v_flag, u_flag, rotation_flag, RSP2_flag, RSP_flag, RTI_flag,
    /// w_div_wc_flag, j_rot_flag, D_omega_flag, am_nu_rot_flag, have_mlt_vc`.
    pub flags: [bool; 11],
    /// `s% species`.
    pub species: i32,
    /// `s% num_reactions`.
    pub num_reactions: i32,
    /// `s% model_number`.
    pub model_number: i32,
    /// `star_mass, mstar, xmstar, M_center, v_center, R_center, L_center,
    /// time, dt`.
    pub mass_and_time: [f64; 9],
    /// `s% have_previous_conv_vel`.
    pub have_previous_conv_vel: bool,
    /// `s% was_in_implicit_wind_limit`.
    pub was_in_implicit_wind_limit: bool,
    /// `s% using_revised_net_name`.
    pub using_revised_net_name: bool,
    /// `s% revised_net_name`.
    pub revised_net_name: String,
    /// `s% using_revised_max_yr_dt`.
    pub using_revised_max_yr_dt: bool,
    /// `s% revised_max_yr_dt`.
    pub revised_max_yr_dt: f64,
    /// `s% astero_using_revised_max_yr_dt`.
    pub astero_using_revised_max_yr_dt: bool,
    /// `s% astero_revised_max_yr_dt`.
    pub astero_revised_max_yr_dt: f64,
    /// `s% cumulative_energy_error`.
    pub cumulative_energy_error: f64,
    /// `s% cumulative_extra_heating`.
    pub cumulative_extra_heating: f64,
    /// `s% have_initial_energy_integrals`.
    pub have_initial_energy_integrals: bool,
    /// `s% total_energy_initial`.
    pub total_energy_initial: f64,
    /// `force_tau_factor, force_Tsurf_factor, force_opacity_factor`.
    pub force_factors: [f64; 3],
    /// `s% crystal_core_boundary_mass`.
    pub crystal_core_boundary_mass: f64,
    /// `s% net_name`.
    pub net_name: String,
    // part 2 (photo_out.f90:76-80)
    /// `s% dq(1:nz)`.
    pub dq: Vec<f64>,
    /// `s% xa(:, 1:nz)`, species fastest.
    pub xa: Vec<f64>,
    /// `s% xh(:, 1:nz)`, variable fastest.
    pub xh: Vec<f64>,
    /// `s% omega(1:nz)`.
    pub omega: Vec<f64>,
    /// `s% j_rot(1:nz)`.
    pub j_rot: Vec<f64>,
    /// `s% mlt_vc(1:nz)`.
    pub mlt_vc: Vec<f64>,
    /// `s% conv_vel(1:nz)`.
    pub conv_vel: Vec<f64>,
    /// `s% D_ST_start(1:nz)`.
    pub d_st_start: Vec<f64>,
    /// `s% nu_ST_start(1:nz)`.
    pub nu_st_start: Vec<f64>,
    /// `s% have_ST_start_info`.
    pub have_st_start_info: bool,
    // part 3 (photo_out.f90:83-99)
    /// `s% rsp_num_periods`.
    pub rsp_num_periods: i32,
    /// `s% rsp_dt`.
    pub rsp_dt: f64,
    /// `s% rsp_period`.
    pub rsp_period: f64,
    /// `s% RSP_have_set_velocities`.
    pub rsp_have_set_velocities: bool,
    /// `s% dt_limit_ratio`.
    pub dt_limit_ratio: f64,
    /// `s% tau_base`.
    pub tau_base: f64,
    /// The 26 indices of [`VAR_INDEX_NAMES`].
    pub var_indices: [i32; 26],
    /// `model_controls_filename, model_data_filename,
    /// most_recent_profile_filename, most_recent_controls_filename,
    /// most_recent_model_data_filename`.
    pub filenames: [String; 5],
    // part 4 (photo_out.f90:102-104)
    /// `s% recent_log_header`.
    pub recent_log_header: i32,
    /// `s% phase_of_evolution`.
    pub phase_of_evolution: i32,
    /// `s% dt_next`.
    pub dt_next: f64,
    /// `s% dt_next_unclipped`.
    pub dt_next_unclipped: f64,
    // part 5 (photo_out.f90:107-126)
    /// The 23 counters of [`COUNTER_NAMES`].
    pub counters: [i32; 23],
    /// The 9 values of [`STEP_REAL_NAMES`].
    pub step_reals: [f64; 9],
    /// `s% why_Tlim`.
    pub why_tlim: i32,
    /// `s% dt_why_count(1:numTlim)`.
    pub dt_why_count: Vec<i32>,
    /// `s% dt_why_retry_count(1:numTlim)`.
    pub dt_why_retry_count: Vec<i32>,
    /// `timestep_hold, model_number_for_last_retry,
    /// model_number_for_last_retry_old, init_model_number`.
    pub retry_ints: [i32; 4],
    /// `s% most_recent_photo_name`.
    pub most_recent_photo_name: String,
    /// `s% rand_i97`.
    pub rand_i97: i32,
    /// `s% rand_j97`.
    pub rand_j97: i32,
    /// `s% rand_u(1:rand_u_len)`.
    pub rand_u: Vec<f64>,
    /// `rand_c, rand_cd, rand_cm`.
    pub rand_c_cd_cm: [f64; 3],
    // part 6 (photo_out.f90:129-159)
    /// `s% extra_iwork(1:len_extra_iwork)`.
    pub extra_iwork: Vec<i32>,
    /// `s% extra_work(1:len_extra_work)`.
    pub extra_work: Vec<f64>,
    /// `s% ixtra`.
    pub ixtra: Vec<i32>,
    /// `s% xtra`.
    pub xtra: Vec<f64>,
    /// `s% lxtra`.
    pub lxtra: Vec<bool>,
    /// `s% history_column_spec`, or `None` when it is not associated.
    pub history_column_spec: Option<Vec<i32>>,
    /// `s% number_of_history_columns`.
    pub number_of_history_columns: i32,
    /// `s% model_number_of_history_values`.
    pub model_number_of_history_values: i32,
    /// `s% need_to_set_history_names_etc`.
    pub need_to_set_history_names_etc: bool,
    /// `s% history_value_is_integer(1:number_of_history_columns)`.
    pub history_value_is_integer: Vec<bool>,
    /// `s% history_names(1:number_of_history_columns)`.
    pub history_names: Vec<String>,
    /// The RSP block, present when `RSP_flag` is set.
    pub rsp: Option<MesaRspPhotoBlock>,
    // part 7 (photo_out.f90:163-165)
    /// Raw bodies of the records the `other_photo_write` hook wrote.
    pub other_photo_records: Vec<Vec<u8>>,
}

/// Index of `RSP_flag` in [`MesaStarPhoto::flags`].
pub const FLAG_RSP: usize = 4;
/// The closing part number, the file's last record (`photo_out.f90:167`).
const PART_COUNT: i32 = 8;

impl MesaStarPhoto {
    /// Writes the photo bytes exactly as `output_star_photo` does.
    ///
    /// # Errors
    /// Returns [`StarError::InvalidInput`] if an array length disagrees with
    /// `nz`, `species`, `nvar_hydro` or the fixed upstream sizes, or if the
    /// presence of [`MesaStarPhoto::rsp`] disagrees with `RSP_flag`.
    pub fn encode(&self) -> Result<Vec<u8>, StarError> {
        self.check_lengths()?;
        let mut w = RecordWriter::new();
        let mut part = 0;
        let mut part_number = |w: &mut RecordWriter| {
            part += 1;
            w.int(part).end_record();
        };
        w.int(STAR_DEF_VERSION).end_record();
        part_number(&mut w);
        w.real(self.initial_z)
            .int(self.total_num_solver_iterations)
            .ints(&[self.nz, self.nvar_hydro, self.nvar_chem, self.nvar_total])
            .logicals(&self.flags)
            .ints(&[self.species, self.num_reactions, self.model_number])
            .reals(&self.mass_and_time)
            .logical(self.have_previous_conv_vel)
            .logical(self.was_in_implicit_wind_limit)
            .logical(self.using_revised_net_name)
            .chars(&self.revised_net_name, STRLEN)
            .logical(self.using_revised_max_yr_dt)
            .real(self.revised_max_yr_dt)
            .logical(self.astero_using_revised_max_yr_dt)
            .real(self.astero_revised_max_yr_dt)
            .real(self.cumulative_energy_error)
            .real(self.cumulative_extra_heating)
            .logical(self.have_initial_energy_integrals)
            .real(self.total_energy_initial)
            .reals(&self.force_factors)
            .real(self.crystal_core_boundary_mass)
            .end_record();
        w.chars(&self.net_name, STRLEN).end_record();
        part_number(&mut w);
        w.reals(&self.dq)
            .reals(&self.xa)
            .reals(&self.xh)
            .reals(&self.omega)
            .reals(&self.j_rot)
            .reals(&self.mlt_vc)
            .reals(&self.conv_vel)
            .reals(&self.d_st_start)
            .reals(&self.nu_st_start)
            .logical(self.have_st_start_info)
            .end_record();
        part_number(&mut w);
        w.int(self.rsp_num_periods)
            .real(self.rsp_dt)
            .real(self.rsp_period)
            .logical(self.rsp_have_set_velocities)
            .real(self.dt_limit_ratio)
            .real(self.tau_base)
            .end_record();
        w.ints(&self.var_indices).end_record();
        for f in &self.filenames {
            w.chars(f, STRLEN);
        }
        w.end_record();
        part_number(&mut w);
        w.int(self.recent_log_header)
            .int(self.phase_of_evolution)
            .real(self.dt_next)
            .real(self.dt_next_unclipped)
            .end_record();
        part_number(&mut w);
        w.ints(&self.counters)
            .reals(&self.step_reals)
            .int(self.why_tlim)
            .ints(&self.dt_why_count)
            .ints(&self.dt_why_retry_count)
            .ints(&self.retry_ints)
            .chars(&self.most_recent_photo_name, STRLEN)
            .int(self.rand_i97)
            .int(self.rand_j97)
            .reals(&self.rand_u)
            .reals(&self.rand_c_cd_cm)
            .end_record();
        part_number(&mut w);
        w.int(len_i32(self.extra_iwork.len())?)
            .int(len_i32(self.extra_work.len())?)
            .end_record();
        if !self.extra_iwork.is_empty() {
            w.ints(&self.extra_iwork).end_record();
        }
        if !self.extra_work.is_empty() {
            w.reals(&self.extra_work).end_record();
        }
        w.ints(&self.ixtra).end_record();
        w.reals(&self.xtra).end_record();
        w.logicals(&self.lxtra).end_record();
        match &self.history_column_spec {
            Some(spec) => {
                w.int(len_i32(spec.len())?).end_record();
                w.ints(spec).end_record();
            }
            None => {
                w.int(0).end_record();
            }
        }
        w.int(self.number_of_history_columns)
            .int(self.model_number_of_history_values)
            .logical(self.need_to_set_history_names_etc)
            .end_record();
        if self.number_of_history_columns > 0 {
            w.logicals(&self.history_value_is_integer).end_record();
            for name in &self.history_names {
                w.chars(name, MAXLEN_HISTORY_COLUMN_NAME).end_record();
            }
        }
        if let Some(rsp) = &self.rsp {
            encode_rsp(&mut w, rsp);
        }
        part_number(&mut w);
        for rec in &self.other_photo_records {
            w.raw(rec).end_record();
        }
        part_number(&mut w);
        Ok(w.finish())
    }

    /// Reads photo bytes in the order `read_star_photo` does
    /// (`photo_in.f90`), checking `star_def_version` and every part number.
    ///
    /// Records between the sixth and seventh part numbers that are not part
    /// of upstream's layout are kept as [`MesaStarPhoto::other_photo_records`].
    ///
    /// # Errors
    /// Returns [`StarError::IoError`] on a version or part-number mismatch,
    /// a malformed record, a record read short or long, or trailing bytes.
    pub fn decode(bytes: &[u8]) -> Result<Self, StarError> {
        decode_inner(bytes)
            .map_err(|e| StarError::IoError(format!("MESA star photo: {e}")))
    }

    fn check_lengths(&self) -> Result<(), StarError> {
        let nz = usize::try_from(self.nz).unwrap_or(usize::MAX);
        let sp = usize::try_from(self.species).unwrap_or(usize::MAX);
        let nvh = usize::try_from(self.nvar_hydro).unwrap_or(usize::MAX);
        // `-1` before the first history evaluation (`init.f90:581`) writes
        // no flags or names, like `0` (`photo_out.f90:152`).
        let nh = usize::try_from(self.number_of_history_columns).unwrap_or(0);
        let checks: [(&str, usize, usize); 15] = [
            ("dq", self.dq.len(), nz),
            ("xa", self.xa.len(), sp.saturating_mul(nz)),
            ("xh", self.xh.len(), nvh.saturating_mul(nz)),
            ("omega", self.omega.len(), nz),
            ("j_rot", self.j_rot.len(), nz),
            ("mlt_vc", self.mlt_vc.len(), nz),
            ("conv_vel", self.conv_vel.len(), nz),
            ("D_ST_start", self.d_st_start.len(), nz),
            ("nu_ST_start", self.nu_st_start.len(), nz),
            ("dt_why_count", self.dt_why_count.len(), NUM_TLIM),
            (
                "dt_why_retry_count",
                self.dt_why_retry_count.len(),
                NUM_TLIM,
            ),
            ("rand_u", self.rand_u.len(), RAND_U_LEN),
            ("ixtra", self.ixtra.len(), STAR_NUM_XTRA_VALS),
            ("xtra", self.xtra.len(), STAR_NUM_XTRA_VALS),
            ("lxtra", self.lxtra.len(), STAR_NUM_XTRA_VALS),
        ];
        for (name, got, want) in checks {
            if got != want {
                return Err(StarError::InvalidInput(format!(
                    "MESA star photo: {name} has {got} entries, expected {want}"
                )));
            }
        }
        if nh > 0
            && (self.history_value_is_integer.len() != nh
                || self.history_names.len() != nh)
        {
            return Err(StarError::InvalidInput(format!(
                "MESA star photo: {nh} history columns but {} integer flags \
                 and {} names",
                self.history_value_is_integer.len(),
                self.history_names.len()
            )));
        }
        if self.flags[FLAG_RSP] != self.rsp.is_some() {
            return Err(StarError::InvalidInput(
                "MESA star photo: RSP block present iff RSP_flag".to_string(),
            ));
        }
        if let Some(rsp) = &self.rsp {
            let n = usize::try_from(rsp.nzn).unwrap_or(usize::MAX - 1) + 1;
            if rsp.xa.len() != sp
                || rsp.face_arrays.len() != RSP_FACE_ARRAY_NAMES.len()
                || rsp.work_arrays.len() != RSP_WORK_ARRAY_NAMES.len()
                || rsp
                    .face_arrays
                    .iter()
                    .chain(&rsp.work_arrays)
                    .any(|a| a.len() != n)
            {
                return Err(StarError::InvalidInput(format!(
                    "MESA star photo: RSP arrays must have {n} entries and \
                     xa {sp}"
                )));
            }
        }
        Ok(())
    }
}

fn len_i32(n: usize) -> Result<i32, StarError> {
    i32::try_from(n).map_err(|_| {
        StarError::InvalidInput(format!("MESA star photo: length {n} > 2^31"))
    })
}

fn encode_rsp(w: &mut RecordWriter, rsp: &MesaRspPhotoBlock) {
    w.int(rsp.nzn).end_record();
    w.reals(&rsp.xa)
        .reals(&rsp.comp)
        .int(rsp.ibotom)
        .int(rsp.rsp_num_periods)
        .reals(&rsp.period_stats)
        .reals(&rsp.min_scales)
        .ints(&rsp.min_scale_zones)
        .real(rsp.psurf_from_atm);
    for a in &rsp.face_arrays {
        w.reals(a);
    }
    w.reals(&rsp.energies)
        .ints(&rsp.period_ints)
        .reals(&rsp.lina_periods)
        .reals(&rsp.lina_growth_rates)
        .ints(&rsp.prev_period_counts)
        .logical(rsp.writing_map);
    for a in &rsp.work_arrays {
        w.reals(a);
    }
    w.end_record();
}

fn to_usize(v: i32, what: &str) -> Result<usize, String> {
    usize::try_from(v).map_err(|_| format!("negative {what} {v}"))
}

fn arr<const N: usize, T: Copy + Default>(v: &[T]) -> [T; N] {
    let mut out = [T::default(); N];
    out.copy_from_slice(v);
    out
}

#[allow(clippy::too_many_lines)]
fn decode_inner(bytes: &[u8]) -> Result<MesaStarPhoto, String> {
    let mut r = RecordReader::new(bytes);
    let mut part = 0;
    let mut read_part = |r: &mut RecordReader<'_>| -> Result<(), String> {
        part += 1;
        let got = r.next_record()?.int()?;
        r.end_record()?;
        if got == part {
            Ok(())
        } else {
            Err(format!("part number {got}, expected {part}"))
        }
    };
    let version = r.next_record()?.int()?;
    r.end_record()?;
    if version != STAR_DEF_VERSION {
        return Err(format!(
            "star_def_version {version}, expected {STAR_DEF_VERSION}"
        ));
    }
    let mut p = MesaStarPhoto::default();
    read_part(&mut r)?;
    r.next_record()?;
    p.initial_z = r.real()?;
    p.total_num_solver_iterations = r.int()?;
    p.nz = r.int()?;
    p.nvar_hydro = r.int()?;
    p.nvar_chem = r.int()?;
    p.nvar_total = r.int()?;
    p.flags = arr(&r.logicals(11)?);
    p.species = r.int()?;
    p.num_reactions = r.int()?;
    p.model_number = r.int()?;
    p.mass_and_time = arr(&r.reals(9)?);
    p.have_previous_conv_vel = r.logical()?;
    p.was_in_implicit_wind_limit = r.logical()?;
    p.using_revised_net_name = r.logical()?;
    p.revised_net_name = r.chars(STRLEN)?;
    p.using_revised_max_yr_dt = r.logical()?;
    p.revised_max_yr_dt = r.real()?;
    p.astero_using_revised_max_yr_dt = r.logical()?;
    p.astero_revised_max_yr_dt = r.real()?;
    p.cumulative_energy_error = r.real()?;
    p.cumulative_extra_heating = r.real()?;
    p.have_initial_energy_integrals = r.logical()?;
    p.total_energy_initial = r.real()?;
    p.force_factors = arr(&r.reals(3)?);
    p.crystal_core_boundary_mass = r.real()?;
    r.end_record()?;
    p.net_name = r.next_record()?.chars(STRLEN)?;
    r.end_record()?;
    let nz = to_usize(p.nz, "nz")?;
    let sp = to_usize(p.species, "species")?;
    let nvh = to_usize(p.nvar_hydro, "nvar_hydro")?;
    read_part(&mut r)?;
    r.next_record()?;
    p.dq = r.reals(nz)?;
    p.xa = r.reals(sp * nz)?;
    p.xh = r.reals(nvh * nz)?;
    p.omega = r.reals(nz)?;
    p.j_rot = r.reals(nz)?;
    p.mlt_vc = r.reals(nz)?;
    p.conv_vel = r.reals(nz)?;
    p.d_st_start = r.reals(nz)?;
    p.nu_st_start = r.reals(nz)?;
    p.have_st_start_info = r.logical()?;
    r.end_record()?;
    read_part(&mut r)?;
    r.next_record()?;
    p.rsp_num_periods = r.int()?;
    p.rsp_dt = r.real()?;
    p.rsp_period = r.real()?;
    p.rsp_have_set_velocities = r.logical()?;
    p.dt_limit_ratio = r.real()?;
    p.tau_base = r.real()?;
    r.end_record()?;
    p.var_indices = arr(&r.next_record()?.ints(26)?);
    r.end_record()?;
    r.next_record()?;
    for f in &mut p.filenames {
        *f = r.chars(STRLEN)?;
    }
    r.end_record()?;
    read_part(&mut r)?;
    r.next_record()?;
    p.recent_log_header = r.int()?;
    p.phase_of_evolution = r.int()?;
    p.dt_next = r.real()?;
    p.dt_next_unclipped = r.real()?;
    r.end_record()?;
    read_part(&mut r)?;
    r.next_record()?;
    p.counters = arr(&r.ints(23)?);
    p.step_reals = arr(&r.reals(9)?);
    p.why_tlim = r.int()?;
    p.dt_why_count = r.ints(NUM_TLIM)?;
    p.dt_why_retry_count = r.ints(NUM_TLIM)?;
    p.retry_ints = arr(&r.ints(4)?);
    p.most_recent_photo_name = r.chars(STRLEN)?;
    p.rand_i97 = r.int()?;
    p.rand_j97 = r.int()?;
    p.rand_u = r.reals(RAND_U_LEN)?;
    p.rand_c_cd_cm = arr(&r.reals(3)?);
    r.end_record()?;
    read_part(&mut r)?;
    r.next_record()?;
    let len_iwork = to_usize(r.int()?, "len_extra_iwork")?;
    let len_work = to_usize(r.int()?, "len_extra_work")?;
    r.end_record()?;
    if len_iwork > 0 {
        p.extra_iwork = r.next_record()?.ints(len_iwork)?;
        r.end_record()?;
    }
    if len_work > 0 {
        p.extra_work = r.next_record()?.reals(len_work)?;
        r.end_record()?;
    }
    p.ixtra = r.next_record()?.ints(STAR_NUM_XTRA_VALS)?;
    r.end_record()?;
    p.xtra = r.next_record()?.reals(STAR_NUM_XTRA_VALS)?;
    r.end_record()?;
    p.lxtra = r.next_record()?.logicals(STAR_NUM_XTRA_VALS)?;
    r.end_record()?;
    let len_spec = to_usize(r.next_record()?.int()?, "len_history_col_spec")?;
    r.end_record()?;
    if len_spec > 0 {
        p.history_column_spec = Some(r.next_record()?.ints(len_spec)?);
        r.end_record()?;
    }
    r.next_record()?;
    p.number_of_history_columns = r.int()?;
    p.model_number_of_history_values = r.int()?;
    p.need_to_set_history_names_etc = r.logical()?;
    r.end_record()?;
    // `-1` before the first history evaluation (`init.f90:581`) reads no
    // flags or names (`photo_in.f90:253`).
    let nh = usize::try_from(p.number_of_history_columns).unwrap_or(0);
    if nh > 0 {
        p.history_value_is_integer = r.next_record()?.logicals(nh)?;
        r.end_record()?;
        for _ in 0..nh {
            p.history_names
                .push(r.next_record()?.chars(MAXLEN_HISTORY_COLUMN_NAME)?);
            r.end_record()?;
        }
    }
    if p.flags[FLAG_RSP] {
        p.rsp = Some(decode_rsp(&mut r, sp)?);
    }
    read_part(&mut r)?;
    // The other_photo_write hook's records run up to the closing part
    // number, which is the file's last record.
    let mut tail = Vec::new();
    while !r.at_end() {
        r.next_record()?;
        tail.push(r.raw_record().to_vec());
    }
    let last = tail.pop().ok_or("missing closing part number")?;
    if last != PART_COUNT.to_le_bytes() {
        return Err(format!("closing part number record {last:?}"));
    }
    p.other_photo_records = tail;
    Ok(p)
}

fn decode_rsp(
    r: &mut RecordReader<'_>,
    species: usize,
) -> Result<MesaRspPhotoBlock, String> {
    let mut b = MesaRspPhotoBlock {
        nzn: r.next_record()?.int()?,
        ..Default::default()
    };
    r.end_record()?;
    let n = to_usize(b.nzn, "NZN")? + 1;
    r.next_record()?;
    b.xa = r.reals(species)?;
    b.comp = arr(&r.reals(10)?);
    b.ibotom = r.int()?;
    b.rsp_num_periods = r.int()?;
    b.period_stats = arr(&r.reals(7)?);
    b.min_scales = arr(&r.reals(3)?);
    b.min_scale_zones = arr(&r.ints(2)?);
    b.psurf_from_atm = r.real()?;
    for _ in RSP_FACE_ARRAY_NAMES {
        b.face_arrays.push(r.reals(n)?);
    }
    b.energies = arr(&r.reals(29)?);
    b.period_ints = arr(&r.ints(5)?);
    b.lina_periods = arr(&r.reals(RSP_LINA_MODES)?);
    b.lina_growth_rates = arr(&r.reals(RSP_LINA_MODES)?);
    b.prev_period_counts = arr(&r.ints(3)?);
    b.writing_map = r.logical()?;
    for _ in RSP_WORK_ARRAY_NAMES {
        b.work_arrays.push(r.reals(n)?);
    }
    r.end_record()?;
    Ok(b)
}
