// SPDX-License-Identifier: GPL-3.0-or-later
//! `read_star_photo` (`star/private/photo_in.f90:31-319`) for the MESA
//! 26.4.1 photo layout that `output_star_photo` writes
//! (`star/private/photo_out.f90:31-176`, [`crate::io::photo_mesa`]).
//!
//! Upstream reads the photo into the `star_info` of a star whose inlists
//! are already read (`star/job/run_star_support.f90:429-459`), so every
//! value the photo does not hold keeps its inlist or `alloc_star_data`
//! value. [`read_star_photo`] does the same: it starts from a new
//! [`StarModel`] with the run's `controls` and `job` and sets the photo's
//! words on it in upstream's order. The words that belong to the run's
//! output bookkeeping rather than the star (the filename words,
//! `most_recent_photo_name` and the history part) come back as a
//! [`MesaPhotoContext`] for the caller's LOGS writer.

use std::path::Path;

use spyres_utils::fortran_unformatted::RecordReader;

use crate::controls::{StarControls, StarError, StarJobControls, VarLayout};
use crate::io::photo_mesa::{MesaStarPhoto, FLAG_RSP, STAR_DEF_VERSION};
use crate::io::photo_mesa_build::{
    mesa_var_indices, MesaPhotoContext, PhotoHistoryInfo,
};
use crate::state::model::StarModel;

/// `write(*,1) label, x` with `1 format(a40, 1pd26.16)`
/// (`include 'formats'`).
fn write_formats_1(label: &str, x: f64) {
    for r in
        crate::evolve::timestep_checks::mesa_format_records(label, &[], &[x])
    {
        println!("{r}");
    }
}

/// `failed(str)` (`photo_in.f90:306-315`): `write(*, *) 'read_star_photo
/// failed for ' // trim(str)` and the error.
fn failed(stage: &str, detail: &str) -> StarError {
    println!(" read_star_photo failed for {stage}");
    StarError::IoError(format!("read_star_photo failed for {stage}: {detail}"))
}

fn to_usize(v: i32, what: &str) -> Result<usize, StarError> {
    usize::try_from(v).map_err(|_| failed(what, &format!("negative {v}")))
}

/// Reads the MESA photo `fname` (resolved as `path`) into a star with the
/// run's `controls` and `job` (`read_star_photo`,
/// `star/private/photo_in.f90:31-319`), using default photo-read hooks.
///
/// See [`read_star_photo_with_extras`] for details on `other_photo_read` and
/// extra-state handling.
///
/// # Errors
/// As [`read_star_photo_with_extras`].
pub fn read_star_photo(
    controls: StarControls,
    job: StarJobControls,
    fname: &str,
    path: &Path,
    search_dir: Option<&Path>,
) -> Result<(StarModel, MesaPhotoContext), StarError> {
    let mut extras = crate::inlist::runner::DefaultStarExtras;
    read_star_photo_with_extras(
        controls,
        job,
        fname,
        path,
        search_dir,
        &mut extras,
    )
}

/// Reads the MESA photo `fname` (resolved as `path`) into a star with the
/// run's `controls`, `job`, and [`crate::inlist::runner::StarExtras`] hooks
/// (`read_star_photo`, `star/private/photo_in.f90:31-319`).
///
/// The network named in the photo is looked up in `search_dir` before the
/// built-in networks, as a `.mod` load does. Returns the star and the photo
/// words of the run's output bookkeeping.
///
/// An `RSP` star's block is read by `rsp_photo_in` (`photo_in.f90:277-280`),
/// followed immediately by `extras.other_photo_read` (`photo_in.f90:282-290`)
/// before `need_to_setvars = true` (`photo_in.f90:291`). Words with no
/// `SPYRES` counterpart are checked rather than dropped: a `Tsurf_factor`
/// override (`photo_in.f90:102-106`; `SPYRES` holds `Tsurf_factor` at its
/// default) is an explicit error, while `extra_iwork`, `extra_work`, `ixtra`,
/// `xtra`, `lxtra`, and `other_photo_write` records (`photo_in.f90:198-240,
/// 284-288`) require `extras.supports_photo_xtra()` and `other_photo_read`.
///
/// # Errors
/// [`StarError::IoError`] when the file cannot be read, is from another
/// `star_def_version` or is malformed; [`StarError::InvalidInput`] for the
/// unsupported words above, a network whose species count differs from the
/// photo's, variable indices that differ from `set_var_info`'s for the
/// photo's flags, or photo `xtra`/`other_photo_read` rejection by `extras`.
#[allow(clippy::too_many_lines)]
pub fn read_star_photo_with_extras(
    controls: StarControls,
    job: StarJobControls,
    fname: &str,
    path: &Path,
    search_dir: Option<&Path>,
    extras: &mut dyn crate::inlist::runner::StarExtras,
) -> Result<(StarModel, MesaPhotoContext), StarError> {
    // `write(*, *) 'read ', trim(fname)` (`photo_in.f90:49`).
    println!(" read {}", fname.trim_end());
    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(e) => {
            if controls.output.report_ierr {
                println!(" Failed to open {}", fname.trim_end());
            }
            return Err(StarError::IoError(format!(
                "failed to open {}: {e}",
                path.display()
            )));
        }
    };
    // `photo_in.f90:57-64`.
    let mut reader = RecordReader::new(&bytes);
    let version = reader
        .next_record()
        .and_then(RecordReader::int)
        .map_err(|e| failed("version", &e))?;
    if version != STAR_DEF_VERSION {
        println!();
        println!(
            " FAILURE: the restart data is from a previous version of the code and is no longer usable."
        );
        println!();
        return Err(StarError::IoError(format!(
            "photo star_def_version {version}, expected {STAR_DEF_VERSION}"
        )));
    }
    let p = MesaStarPhoto::decode(&bytes)
        .map_err(|e| failed("photo", &e.to_string()))?;
    let [v_flag, u_flag, rotation_flag, rsp2_flag, rsp_flag, rti_flag, w_div_wc_flag, j_rot_flag, d_omega_flag, am_nu_rot_flag, have_mlt_vc] =
        p.flags;
    debug_assert_eq!(p.flags[FLAG_RSP], p.rsp.is_some());

    let nz = to_usize(p.nz, "initial_y")?;
    let species = to_usize(p.species, "initial_y")?;
    let net_name = p.net_name.trim_end().to_owned();
    let net =
        crate::micro::micro::get_or_load_net(net_name.trim(), search_dir)?;
    if net.chem_id.len() != species {
        return Err(StarError::InvalidInput(format!(
            "read_star_photo: net '{net_name}' has {} species, the photo {species}",
            net.chem_id.len()
        )));
    }
    let mut m = StarModel::new(nz, net.chem_id.clone(), job, controls);

    // First part (`photo_in.f90:66-90`).
    m.with_internal_controls_diff(
        "photo_in:restore_flags:l66",
        "star/private/photo_in.f90:66-90",
        |c| {
            c.initial_z = p.initial_z;
            c.v_flag = v_flag;
            c.u_flag = u_flag;
            c.rotation_flag = rotation_flag;
            c.rsp2_flag = rsp2_flag;
            c.rsp_flag = rsp_flag;
            c.rti_flag = rti_flag;
            c.w_div_wc_flag = w_div_wc_flag;
            c.j_rot_flag = j_rot_flag;
            c.d_omega_flag = d_omega_flag;
            c.am_nu_rot_flag = am_nu_rot_flag;
        },
    );
    m.aux.have_mlt_vc = have_mlt_vc;
    m.model_number = to_usize(p.model_number, "initial_y")?;
    // `star_mass` (`mass_and_time[0]`) is `mstar/msun`, which `SPYRES`
    // derives where it is read.
    let [_, mstar, xmstar, m_center, v_center, r_center, l_center, time, dt] =
        p.mass_and_time;
    m.mstar = mstar;
    m.xmstar = xmstar;
    m.m_center = m_center;
    m.v_center = v_center;
    m.r_center = r_center;
    m.l_center = l_center;
    m.time_sec = time;
    m.dt = dt;
    // `have_previous_conv_vel` is set and saved by upstream but read
    // nowhere in `star` (`star/private/init.f90:688`,
    // `star/private/remove_shells.f90:1286`); `SPYRES` does not store it.
    {
        let sh = &mut m.aux.step_hist;
        sh.was_in_implicit_wind_limit = p.was_in_implicit_wind_limit;
        sh.using_revised_net_name = p.using_revised_net_name;
        p.revised_net_name
            .trim_end()
            .clone_into(&mut sh.revised_net_name);
        sh.using_revised_max_yr_dt = p.using_revised_max_yr_dt;
        sh.revised_max_yr_dt = p.revised_max_yr_dt;
        sh.astero_using_revised_max_yr_dt = p.astero_using_revised_max_yr_dt;
        sh.astero_revised_max_yr_dt = p.astero_revised_max_yr_dt;
        sh.cumulative_extra_heating = p.cumulative_extra_heating;
        sh.have_initial_energy_integrals = p.have_initial_energy_integrals;
        sh.total_energy_initial = p.total_energy_initial;
        [
            sh.force_tau_factor,
            sh.force_tsurf_factor,
            sh.force_opacity_factor,
        ] = p.force_factors;
    }
    m.aux.cumulative_energy_error = p.cumulative_energy_error;
    m.aux.crystal_core_boundary_mass = p.crystal_core_boundary_mass;

    // `photo_in.f90:92-125`.
    let [force_tau, force_tsurf, force_opacity] = p.force_factors;
    if force_tau > 0.0
        && m.controls.tau_factor != force_tau
        && m.controls.tau_factor != m.job.set_to_this_tau_factor
    {
        m.with_internal_controls_diff(
            "photo_in:force_tau_factor:l92",
            "star/private/photo_in.f90:92-125",
            |c| c.tau_factor = force_tau,
        );
        write_formats_1("set tau_factor to photo value", m.controls.tau_factor);
    }
    // `star/private/photo_in.f90:101-106`.
    if force_tsurf > 0.0
        && m.controls.misc.tsurf_factor != force_tsurf
        && m.controls.misc.tsurf_factor != m.job.set_to_this_tsurf_factor
    {
        m.with_internal_controls_diff(
            "photo_in:force_tsurf_factor:l101",
            "star/private/photo_in.f90:101-106",
            |c| c.misc.tsurf_factor = force_tsurf,
        );
        write_formats_1(
            "set Tsurf_factor to photo value",
            m.controls.misc.tsurf_factor,
        );
    }
    if force_opacity > 0.0
        && m.controls.opacity_factor != force_opacity
        && m.controls.opacity_factor != m.job.relax_to_this_opacity_factor
    {
        m.with_internal_controls_diff(
            "photo_in:force_opacity_factor:l107",
            "star/private/photo_in.f90:107-110",
            |c| c.opacity_factor = force_opacity,
        );
        write_formats_1(
            "set opacity_factor to photo value",
            m.controls.opacity_factor,
        );
    }
    if p.using_revised_max_yr_dt {
        m.with_internal_controls_diff(
            "photo_in:revised_max_yr_dt",
            "star/private/photo_in.f90:111",
            |c| c.max_years_for_timestep = p.revised_max_yr_dt,
        );
    }
    if p.astero_using_revised_max_yr_dt {
        m.with_internal_controls_diff(
            "photo_in:astero_revised_max_yr_dt",
            "star/private/photo_in.f90:113",
            |c| c.max_years_for_timestep = p.astero_revised_max_yr_dt,
        );
    }
    // `if (s% using_revised_net_name) s% net_name = s% revised_net_name`
    // (`photo_in.f90:115-116`) is overwritten by the `net_name` record
    // read next (`:128`).
    m.with_internal_job_diff(
        "photo_in:net_name:l128",
        "star/private/photo_in.f90:128",
        |j| j.net_name = net_name,
    );

    // `set_var_info` (`photo_in.f90:131`, `star/private/alloc.f90:
    // 2301-2437`). The indices the photo stores (`photo_in.f90:155-160`)
    // replace them upstream; they agree when the photo was written by the
    // same `set_var_info`, which is the only layout `SPYRES` represents.
    m.layout = VarLayout::from_controls(species, &m.controls);
    let (want_indices, nvar_hydro) = mesa_var_indices(
        v_flag,
        u_flag,
        rti_flag,
        rsp_flag,
        rsp2_flag,
        w_div_wc_flag,
        j_rot_flag,
    );
    if want_indices != p.var_indices || nvar_hydro != p.nvar_hydro {
        return Err(StarError::InvalidInput(format!(
            "read_star_photo: photo variable indices {:?} (nvar_hydro {}) \
             differ from set_var_info's {want_indices:?} ({nvar_hydro})",
            p.var_indices, p.nvar_hydro
        )));
    }
    // Second part (`photo_in.f90:142-148`).
    m.dq.clone_from(&p.dq);
    m.xa.clone_from(&p.xa);
    unpack_photo_xh(&mut m, &p.xh, &p.var_indices, nvar_hydro)?;
    m.omega.clone_from(&p.omega);
    m.j_rot.clone_from(&p.j_rot);
    m.mlt_vc.clone_from(&p.mlt_vc);
    m.conv_vel.clone_from(&p.conv_vel);
    m.aux.st_start.d_st_start.clone_from(&p.d_st_start);
    m.aux.st_start.nu_st_start.clone_from(&p.nu_st_start);
    m.aux.st_start.have_st_start_info = p.have_st_start_info;

    // Third part (`photo_in.f90:150-166`).
    m.aux.rsp.num_periods = to_usize(p.rsp_num_periods, "cz_top_mass_old")?;
    m.aux.rsp.rsp_dt = p.rsp_dt;
    m.aux.rsp.period = p.rsp_period;
    m.aux.rsp.have_set_velocities = p.rsp_have_set_velocities;
    m.dt_limit_ratio = p.dt_limit_ratio;
    m.tau_base = p.tau_base;

    // Fourth part (`photo_in.f90:168-174`).
    m.aux.step_hist.recent_log_header = i64::from(p.recent_log_header);
    m.aux.step_hist.phase_of_evolution = p.phase_of_evolution;
    m.dt_next = p.dt_next;
    m.aux.step_hist.dt_next_unclipped = p.dt_next_unclipped;
    if m.dt_next <= 0.0 {
        m.dt_next = m.aux.step_hist.dt_next_unclipped;
    }

    // Fifth part (`photo_in.f90:176-196`): every counter in
    // `photo_in.f90:179-188` order. `model_number_for_last_retry_old` is not
    // stored, and the writer gives it its starting value (#1024).
    let c = p.counters;
    let cnt = |i: usize| to_usize(c[i], "most_recent_photo_name");
    {
        let rc = &mut m.run_counters;
        rc.num_skipped_setvars = i64::from(c[0]);
        rc.num_setvars = i64::from(c[2]);
        rc.total_num_solver_relax_iterations = i64::from(c[4]);
        rc.total_num_solver_relax_calls_made = i64::from(c[6]);
        rc.total_num_solver_calls_converged = i64::from(c[7]);
        rc.total_num_solver_relax_calls_converged = i64::from(c[8]);
        let sh = &mut m.aux.step_hist;
        sh.total_step_attempts = i64::from(c[9]);
        sh.total_relax_step_attempts = i64::from(c[10]);
        sh.total_step_retries = i64::from(c[11]);
        sh.total_relax_step_retries = i64::from(c[12]);
        sh.total_step_redos = i64::from(c[13]);
        sh.total_relax_step_redos = i64::from(c[14]);
        sh.total_steps_finished = i64::from(c[15]);
        sh.total_relax_steps_finished = i64::from(c[16]);
    }
    m.num_retries = cnt(1)?;
    m.total_num_solver_iterations = cnt(3)?;
    m.total_num_solver_calls = cnt(5)?;
    m.aux.num_hydro_merges = cnt(17)?;
    m.aux.num_hydro_splits = cnt(18)?;
    m.aux.num_solver_setvars = cnt(19)?;
    m.aux.mesh_call_number = cnt(20)?;
    m.solver_call_number = cnt(21)?;
    m.aux.diffusion_call_number = cnt(22)?;
    let [gradt_excess_alpha, gradt_excess_alpha_old, teff, mstar_dot, power_nuc_burn, power_h_burn, power_he_burn, power_z_burn, power_photo] =
        p.step_reals;
    m.aux.mixing.gradt_excess_alpha = gradt_excess_alpha;
    m.aux.mixing.gradt_excess_alpha_old = gradt_excess_alpha_old;
    m.teff = teff;
    m.mstar_dot = mstar_dot;
    {
        let sh = &mut m.aux.step_hist;
        sh.power_nuc_burn = power_nuc_burn;
        sh.power_h_burn = power_h_burn;
        sh.power_he_burn = power_he_burn;
        sh.power_z_burn = power_z_burn;
        sh.power_photo = power_photo;
        sh.dt_why_count = p
            .dt_why_count
            .iter()
            .map(|&v| to_usize(v, "most_recent_photo_name"))
            .collect::<Result<_, _>>()?;
        sh.dt_why_retry_count = p
            .dt_why_retry_count
            .iter()
            .map(|&v| to_usize(v, "most_recent_photo_name"))
            .collect::<Result<_, _>>()?;
        sh.timestep_hold = i64::from(p.retry_ints[0]);
        sh.model_number_for_last_retry = i64::from(p.retry_ints[1]);
    }
    m.why_tlim = to_usize(p.why_tlim, "most_recent_photo_name")?;
    m.init_model_number = p.retry_ints[3] as isize;
    // `rand_i97, rand_j97, rand_u(1:rand_u_len), rand_c, rand_cd, rand_cm`
    // into the slots of `MesaRanmar::pack` (`u(0)` is unused).
    let mut packed = m.aux.rsp.rng.pack();
    packed[1..=p.rand_u.len()].copy_from_slice(&p.rand_u);
    packed[98..101].copy_from_slice(&p.rand_c_cd_cm);
    packed[101] = f64::from(p.rand_i97);
    packed[102] = f64::from(p.rand_j97);
    m.aux.rsp.rng.unpack(&packed);

    // Sixth part (`photo_in.f90:198-277`).
    m.with_internal_controls_diff(
        "photo_in:need_to_set_history_names_etc:l198",
        "star/private/photo_in.f90:198-277",
        |c| {
            c.output.need_to_set_history_names_etc =
                p.need_to_set_history_names_etc;
        },
    );
    let history = (p.number_of_history_columns >= 0
        || p.history_column_spec.is_some())
    .then(|| PhotoHistoryInfo {
        spec: p.history_column_spec.clone().unwrap_or_default(),
        names: p
            .history_names
            .iter()
            .map(|s| s.trim_end().to_owned())
            .collect(),
        is_integer: p.history_value_is_integer.clone(),
        model_number_of_history_values: p.model_number_of_history_values,
        need_to_set_history_names_etc: p.need_to_set_history_names_etc,
    });

    // `if (s% rsp_flag) call rsp_photo_in(s, iounit, ierr)`
    // (`photo_in.f90:277-280`).
    if let Some(block) = &p.rsp {
        rsp_photo_in(&mut m, block)?;
    }

    let ctx = MesaPhotoContext {
        filenames: p.filenames.clone().map(|s| s.trim_end().to_owned()),
        most_recent_photo_name: p.most_recent_photo_name.trim_end().to_owned(),
        history,
        other_photo_records: p.other_photo_records.clone(),
        extra_info: (p.extra_iwork.clone(), p.extra_work.clone()),
        ixtra: p.ixtra.clone(),
        xtra: p.xtra.clone(),
        lxtra: p.lxtra.clone(),
    };

    // `call s% other_photo_read(s% id, iounit, ierr)`
    // (`star/private/photo_in.f90:282-290`) runs inside `read_star_photo`,
    // right after `rsp_photo_in` and before `s% need_to_setvars = .true.`.
    if ctx.has_non_default_xtra() && !extras.supports_photo_xtra() {
        return Err(StarError::InvalidInput(String::from(
            "read_star_photo: photo holds extra_iwork, extra_work, \
             ixtra, xtra or lxtra words (star/private/photo_in.f90:198-240) \
             and extras does not opt into supports_photo_xtra",
        )));
    }
    copy_photo_xtra(&mut m.aux.step_hist.ixtra, &p.ixtra);
    copy_photo_xtra(&mut m.aux.step_hist.xtra, &p.xtra);
    copy_photo_xtra(&mut m.aux.step_hist.lxtra, &p.lxtra);
    extras.other_photo_read(&mut m, &ctx.other_photo_records)?;

    // `s% need_to_setvars = .true.` (`photo_in.f90:291`).
    m.aux.need_to_setvars = true;
    Ok((m, ctx))
}

fn copy_photo_xtra<T: Copy>(dst: &mut [T], src: &[T]) {
    let n = src.len().min(dst.len());
    dst[..n].copy_from_slice(&src[..n]);
}

/// `rsp_photo_in` (`star/private/rsp_def.f90:395-437`): the `RSP` module
/// words of the photo onto `m`'s [`crate::rsp::def::RspState`]. The cell
/// past `NZN` that upstream reads into each array (`n = NZN + 1`) is
/// dropped, as `SPYRES` keeps `NZN` cells (#1024). `photo_T` to `photo_dm_bar` are
/// kept for `finish_rsp_photo_in` (`rsp_def.f90:452-482`), which the
/// restart's `RSP_setup_part2` runs after `set_vars`.
///
/// # Errors
/// [`StarError::InvalidInput`] if `NZN` differs from the photo's `nz`
/// (`s% nz = NZN`, `:406`), a negative count, or a composition the
/// network's isotopes cannot describe.
fn rsp_photo_in(
    m: &mut StarModel,
    b: &crate::io::photo_mesa::MesaRspPhotoBlock,
) -> Result<(), StarError> {
    let nz = m.nz;
    if usize::try_from(b.nzn).ok() != Some(nz) {
        return Err(StarError::InvalidInput(format!(
            "rsp_photo_in: NZN = {} but the photo has nz = {nz}",
            b.nzn
        )));
    }
    // `IBOTOM` is read back (`:410`); `SPYRES` derives it from
    // `RSP_nz_div_IBOTOM` as `init_allocate` does (`rsp_def.f90:245`), so
    // a photo that holds another value cannot be represented.
    let ibotom =
        crate::rsp::def::RspDerivedConsts::from_config(&m.controls.rsp, nz)
            .ibotom;
    if usize::try_from(b.ibotom).ok() != Some(ibotom) {
        return Err(StarError::InvalidInput(format!(
            "rsp_photo_in: the photo's IBOTOM = {} differs from \
             NZN/RSP_nz_div_IBOTOM = {ibotom}",
            b.ibotom
        )));
    }
    let cut = |v: &[f64]| v[..nz].to_vec();
    let fa = &b.face_arrays;
    // `xa(1:s% species), X, Z, Y, abar, zbar, z53bar, XC, XN, XO, Xne`.
    let mut chem =
        crate::rsp::eos_kap::RspChemCache::from_xa(&m.chem_id, b.xa.clone())?;
    [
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
    ] = b.comp;
    let r = &mut m.aux.rsp;
    r.chem = Some(chem);
    r.num_periods = to_usize(b.rsp_num_periods, "after rsp_photo_in")?;
    [
        r.rsp_dt,
        r.period,
        r.delta_r,
        r.delta_mag,
        r.grpdv,
        r.grekm,
        r.grekm_avg_abs,
    ] = b.period_stats;
    [r.rsp_tau_factor, r.min_dr_div_cs, r.min_rad_diff_time] = b.min_scales;
    [r.i_min_dr_div_cs, r.i_min_rad_diff_time] = b.min_scale_zones;
    r.psurf_from_atm = b.psurf_from_atm;
    r.fr_rsp = cut(&fa[0]);
    r.lc_rsp = cut(&fa[1]);
    r.lt_rsp = cut(&fa[2]);
    r.y_face_rsp = cut(&fa[3]);
    r.ptrb_rsp = cut(&fa[4]);
    r.chi_rsp = cut(&fa[5]);
    r.coupl_rsp = cut(&fa[6]);
    r.pvsc_rsp = cut(&fa[7]);
    r.photo = Some(crate::rsp::def::RspPhotoIn {
        t: cut(&fa[8]),
        r: cut(&fa[9]),
        vol: cut(&fa[10]),
        w: cut(&fa[11]),
        pgas: cut(&fa[12]),
        prad: cut(&fa[13]),
        csound: cut(&fa[14]),
        cp: cut(&fa[15]),
        egas: cut(&fa[16]),
        erad: cut(&fa[17]),
        opacity: cut(&fa[18]),
        qq: cut(&fa[19]),
        v: cut(&fa[20]),
        m: cut(&fa[21]),
        dm: cut(&fa[22]),
        dm_bar: cut(&fa[23]),
    });
    [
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
    ] = b.energies;
    let [inside, iwork, id, nstart, first] = b.period_ints;
    r.inside = inside;
    r.iwork = to_usize(iwork, "after rsp_photo_in")?;
    r.id_step = to_usize(id, "after rsp_photo_in")?;
    r.nstart = nstart;
    r.first = first;
    r.lina_periods = b.lina_periods;
    r.lina_growth_rates = b.lina_growth_rates;
    r.prev_period_counts = b.prev_period_counts;
    r.writing_map = b.writing_map;
    let wa = &b.work_arrays;
    r.ppp0 = cut(&wa[0]);
    r.ppq0 = cut(&wa[1]);
    r.ppt0 = cut(&wa[2]);
    r.ppc0 = cut(&wa[3]);
    r.vv0 = cut(&wa[4]);
    r.work = cut(&wa[5]);
    r.workq = cut(&wa[6]);
    r.workt = cut(&wa[7]);
    r.workc = cut(&wa[8]);
    // `rsp_def.f90:433-436`.
    if r.writing_map {
        println!(" sorry, cannot use photo to resume writing map data file");
        r.writing_map = false;
    }
    Ok(())
}

/// Sets the star's hydro variables from the photo's `xh(1:nvar_hydro,
/// 1:nz)` by the photo's `set_var_info` indices (`photo_in.f90:142,
/// 155-160`), then packs them into `SPYRES`'s own `xh` layout and unpacks
/// it as `unpack_xh` does (`star/private/hydro_vars.f90:271-367`). The
/// `RSP` variables `RSP_Et`, `erad` and `Fr` go to the `RSP` state, as
/// `SPYRES` keeps them outside `xh`.
fn unpack_photo_xh(
    m: &mut StarModel,
    xh: &[f64],
    idx: &[i32; 26],
    nvar_hydro: i32,
) -> Result<(), StarError> {
    let nz = m.nz;
    let nv = usize::try_from(nvar_hydro).unwrap_or(0);
    let col = |slot: usize| -> Option<Vec<f64>> {
        let i = usize::try_from(idx[slot]).ok().filter(|&i| i > 0)?;
        Some((0..nz).map(|k| xh[k * nv + i - 1]).collect())
    };
    if let Some(v) = col(0) {
        m.lnd = v;
    }
    if let Some(v) = col(1) {
        m.ln_t = v;
    }
    if let Some(v) = col(2) {
        m.ln_r = v;
    }
    if let Some(v) = col(3) {
        m.lum = v;
    }
    if let Some(v) = col(4) {
        m.aux.rsp.et_rsp = v;
    }
    if let Some(v) = col(5) {
        m.aux.rsp.erad_rsp = v;
    }
    if let Some(v) = col(6) {
        m.aux.rsp.fr_rsp = v;
    }
    if let Some(v) = col(7) {
        m.v = v;
    }
    if let Some(v) = col(8) {
        m.u = v;
    }
    if let Some(v) = col(9) {
        m.aux.alpha_rti_xh = v;
    }
    if let Some(w) = col(10) {
        m.aux.rsp.et_rsp = w.iter().map(|w| w * w).collect();
    }
    if let Some(v) = col(11) {
        m.aux.rsp.hp_face = v;
    }
    if let Some(v) = col(12) {
        m.aux.w_div_wc = v;
    }
    if m.aux.alpha_rti.len() < nz && idx[9] > 0 {
        m.aux.alpha_rti.resize(nz, 0.0);
    }
    m.pack_xh();
    m.try_unpack_xh()
}
