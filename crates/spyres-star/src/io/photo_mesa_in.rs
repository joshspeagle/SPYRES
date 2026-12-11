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
use crate::io::model_io::{
    RELAX_TO_THIS_OPACITY_FACTOR, SET_TO_THIS_TSURF_FACTOR,
};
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
/// `star/private/photo_in.f90:31-319`).
///
/// The network named in the photo is looked up in `search_dir` before the
/// built-in networks, as a `.mod` load does. Returns the star and the photo
/// words of the run's output bookkeeping.
///
/// Words with no `SPYRES` counterpart are checked rather than dropped: a
/// photo with an `RSP` block (`rsp_photo_in`, `star/private/rsp_def.f90:
/// 395-437`, not ported to this layout, `#1024`), a `Tsurf_factor` override
/// (`photo_in.f90:102-106`; `SPYRES` holds `Tsurf_factor` at its default),
/// non-default `extra_iwork`, `extra_work`, `ixtra`, `xtra` or `lxtra`
/// words (`photo_in.f90:206-240`, which `run_star_extras` would read), or
/// records of an `other_photo_write` hook (the default `other_photo_read`
/// reads none, so upstream fails at the closing part number,
/// `photo_in.f90:284-288`) is an explicit error.
///
/// # Errors
/// [`StarError::IoError`] when the file cannot be read, is from another
/// `star_def_version` or is malformed; [`StarError::InvalidInput`] for the
/// unsupported words above, a network whose species count differs from the
/// photo's, or variable indices that differ from `set_var_info`'s for the
/// photo's flags.
#[allow(clippy::too_many_lines)]
pub fn read_star_photo(
    controls: StarControls,
    job: StarJobControls,
    fname: &str,
    path: &Path,
    search_dir: Option<&Path>,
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
    if rsp_flag || p.rsp.is_some() {
        // `if (s% rsp_flag) call rsp_photo_in(s, iounit, ierr)`
        // (`photo_in.f90:279-282`).
        debug_assert!(p.flags[FLAG_RSP] || p.rsp.is_some());
        return Err(StarError::InvalidInput(String::from(
            "read_star_photo: the RSP block of a MESA photo (rsp_photo_in, \
             star/private/rsp_def.f90:395-437) is not ported yet (#1024)",
        )));
    }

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
    m.controls.initial_z = p.initial_z;
    m.controls.v_flag = v_flag;
    m.controls.u_flag = u_flag;
    m.controls.rotation_flag = rotation_flag;
    m.controls.rsp2_flag = rsp2_flag;
    m.controls.rsp_flag = rsp_flag;
    m.controls.rti_flag = rti_flag;
    m.controls.w_div_wc_flag = w_div_wc_flag;
    m.controls.j_rot_flag = j_rot_flag;
    m.controls.d_omega_flag = d_omega_flag;
    m.controls.am_nu_rot_flag = am_nu_rot_flag;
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
        m.controls.tau_factor = force_tau;
        write_formats_1("set tau_factor to photo value", m.controls.tau_factor);
    }
    // `s% Tsurf_factor` is the `&controls` default `1`
    // (`star/defaults/controls.defaults:4702`); an inlist that sets it is
    // rejected (`#147`).
    let tsurf_factor = 1.0_f64;
    if force_tsurf > 0.0
        && tsurf_factor != force_tsurf
        && tsurf_factor != SET_TO_THIS_TSURF_FACTOR
    {
        return Err(StarError::InvalidInput(format!(
            "read_star_photo: the photo sets Tsurf_factor to {force_tsurf:e} \
             (star/private/photo_in.f90:102-106); SPYRES holds Tsurf_factor \
             at 1 (#147)"
        )));
    }
    if force_opacity > 0.0
        && m.controls.opacity_factor != force_opacity
        && m.controls.opacity_factor != RELAX_TO_THIS_OPACITY_FACTOR
    {
        m.controls.opacity_factor = force_opacity;
        write_formats_1(
            "set opacity_factor to photo value",
            m.controls.opacity_factor,
        );
    }
    if p.using_revised_max_yr_dt {
        m.controls.max_years_for_timestep = p.revised_max_yr_dt;
    }
    if p.astero_using_revised_max_yr_dt {
        m.controls.max_years_for_timestep = p.astero_revised_max_yr_dt;
    }
    // `if (s% using_revised_net_name) s% net_name = s% revised_net_name`
    // (`photo_in.f90:115-116`) is overwritten by the `net_name` record
    // read next (`:128`).
    m.job.net_name = net_name;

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
    debug_assert_eq!(
        usize::try_from(nvar_hydro).ok(),
        Some(m.layout.nvar_hydro)
    );

    // Second part (`photo_in.f90:142-148`).
    m.dq.clone_from(&p.dq);
    m.xa.clone_from(&p.xa);
    m.xh.clone_from(&p.xh);
    m.try_unpack_xh()?;
    if let Some(iwc) = m.layout.i_w_div_wc {
        let nv = m.layout.nvar_hydro;
        m.aux.w_div_wc = (0..nz).map(|k| p.xh[k * nv + iwc]).collect();
    }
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

    // Fifth part (`photo_in.f90:176-196`). `SPYRES` keeps the counters it
    // tracks; the others (`num_skipped_setvars`, `num_setvars`, the relax
    // counters, `total_num_solver_calls_converged`, the attempt, retry, redo
    // and finished-step totals, and `model_number_for_last_retry_old`) are
    // not stored, and the writer gives them their starting values (#1024).
    let c = p.counters;
    let cnt = |i: usize| to_usize(c[i], "most_recent_photo_name");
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
    if !p.extra_iwork.is_empty()
        || !p.extra_work.is_empty()
        || p.ixtra.iter().any(|&v| v != 0)
        || p.xtra.iter().any(|&v| v != 0.0)
        || p.lxtra.iter().any(|&v| v)
    {
        return Err(StarError::InvalidInput(String::from(
            "read_star_photo: the photo holds extra_iwork, extra_work, \
             ixtra, xtra or lxtra words (star/private/photo_in.f90:198-240), \
             which SPYRES stars do not carry (#1024)",
        )));
    }
    m.controls.output.need_to_set_history_names_etc =
        p.need_to_set_history_names_etc;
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

    // `call s% other_photo_read(s% id, iounit, ierr)` then the closing part
    // number (`photo_in.f90:284-291`): the default hook reads nothing.
    if !p.other_photo_records.is_empty() {
        return Err(failed(
            "final read_part_number",
            "the photo holds other_photo_write records and SPYRES has no \
             other_photo_read hook to read them",
        ));
    }

    // `s% need_to_setvars = .true.` (`photo_in.f90:293`).
    m.aux.need_to_setvars = true;
    let ctx = MesaPhotoContext {
        filenames: p.filenames.clone().map(|s| s.trim_end().to_owned()),
        most_recent_photo_name: p.most_recent_photo_name.trim_end().to_owned(),
        history,
    };
    Ok((m, ctx))
}
