// SPDX-License-Identifier: GPL-3.0-or-later
//! Binary `.photo` full-state checkpoint serializer, deserializer, and
//! 64-bit FNV-1a checksum (`photo_in.f90`, `photo_out.f90`, and `./ck`).

use spyres_utils::bin_codec;

use crate::controls::{StarControls, StarError, StarJobControls};
use crate::state::model::StarModel;

const PHOTO_MAGIC: &[u8; 8] = b"FMPHOTO2";

/// Binary `.photo` format version written by the generated `serde` encoder.
pub const PHOTO_FORMAT_VERSION: u32 = 31;

/// Writes a binary `.photo` checkpoint and marks `model.aux.need_to_setvars = true`
/// matching `output_star_photo` (`star/private/photo_out.f90:31-177`).
///
/// # Errors
/// Returns [`StarError::IoError`] if `serde` binary encoding fails.
pub fn output_star_photo(model: &mut StarModel) -> Result<Vec<u8>, StarError> {
    let bytes = try_write_photo_bytes(model)?;
    model.aux.need_to_setvars = true;
    Ok(bytes)
}
/// (`./ck` in upstream MESA `test_suite_helpers`).
#[must_use]
pub fn compute_photo_checksum(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3_u64);
    }
    hash
}

fn decode_photo_frame(
    bytes: &[u8],
) -> Result<(spyres_math::NumericsMode, &[u8]), StarError> {
    let (mode_tag, payload) = bin_codec::decode_framed_header(
        bytes,
        PHOTO_MAGIC,
        PHOTO_FORMAT_VERSION,
        "photo",
    )
    .map_err(StarError::IoError)?;
    let mode = spyres_math::NumericsMode::from_wire_tag(mode_tag).ok_or_else(
        || {
            StarError::IoError(format!(
                "invalid photo numerics_mode tag {mode_tag}"
            ))
        },
    )?;
    Ok((mode, payload))
}

/// Serializes the full [`StarModel`] state (including `controls`, `job`, and
/// cumulative counters) into deterministic binary `.photo` checkpoint bytes.
///
/// # Errors
/// Returns [`StarError::IoError`] if `serde` encoding fails.
pub fn try_write_photo_bytes(model: &StarModel) -> Result<Vec<u8>, StarError> {
    let payload = bin_codec::to_bytes(model).map_err(|e| {
        StarError::IoError(format!("photo serialization failed: {e}"))
    })?;
    Ok(bin_codec::encode_framed_bytes(
        PHOTO_MAGIC,
        PHOTO_FORMAT_VERSION,
        spyres_math::numerics_mode().to_wire_tag(),
        &payload,
    ))
}

/// Serializes the full [`StarModel`] state into deterministic binary `.photo`
/// checkpoint bytes.
///
/// # Panics
/// Panics only if internal `serde` binary encoding reports a serialization error.
#[must_use]
pub fn write_photo_bytes(model: &StarModel) -> Vec<u8> {
    try_write_photo_bytes(model).expect("StarModel photo encoding succeeds")
}

/// Extracts the [`spyres_math::NumericsMode`] recorded in the header of
/// serialized `.photo` checkpoint `bytes`.
///
/// # Errors
/// Returns [`StarError::IoError`] if `bytes` has an invalid or truncated header.
pub fn photo_numerics_mode(
    bytes: &[u8],
) -> Result<spyres_math::NumericsMode, StarError> {
    decode_photo_frame(bytes).map(|(mode, _)| mode)
}

/// Restores a complete [`StarModel`] (including serialized `controls` and
/// `job`) from binary `.photo` checkpoint bytes without mutating stored `dq` bits.
///
/// Runtime-scoped `#[serde(skip)]` fields (`rates_run`, `net_definition`,
/// `aux.rate_factors`, and `aux.net_search_dir`) are omitted from portable
/// `FMPHOTO2` bytes and reset to thread/default values on decode. Callers
/// restarting a case-local `.net` file outside a `NetSearchDirGuard` must
/// either enter one or call [`crate::micro::micro::set_net`] with the case
/// directory (as `load_restart_photo` does).
///
/// # Errors
/// Returns [`StarError::IoError`] if header validation fails, `numerics_mode`
/// does not match the active backend mode, or binary decoding detects truncated
/// or trailing bytes.
pub fn load_photo_bytes(bytes: &[u8]) -> Result<StarModel, StarError> {
    let (saved_mode, payload) = decode_photo_frame(bytes)?;
    let active_mode = spyres_math::numerics_mode();
    if saved_mode != active_mode {
        return Err(StarError::IoError(format!(
            "photo numerics_mode mismatch: checkpoint saved in \"{saved_mode}\" \
             mode cannot be loaded while active mode is \"{active_mode}\""
        )));
    }
    let model: StarModel = bin_codec::from_bytes(payload)
        .map_err(|e| StarError::IoError(format!("photo decode failed: {e}")))?;
    Ok(model)
}

/// Restores a [`StarModel`] from binary `.photo` restart bytes and applies the
/// caller-supplied `controls` and `job` settings while preserving checkpoint
/// state owned by `photo_in` (`star/private/photo_in.f90:71-125, 174, 291`:
/// `initial_z`, structural/rotation flags including `w_div_wc_flag`,
/// `d_omega_flag`, and `am_nu_rot_flag`, forced `tau_factor`/`opacity_factor`
/// overrides, `net_name` / `revised_net_name`, revised
/// `max_years_for_timestep`, `dt_next <= 0` fallback to `dt_next_unclipped`,
/// and `need_to_setvars = true`).
///
/// No `other_*` hooks are installed, as with upstream's null defaults; use
/// [`read_photo_bytes_with_extras`] to restart with a case's hooks.
///
/// # Errors
/// Returns [`StarError::IoError`] if header validation, `numerics_mode`, or
/// binary decoding fails.
pub fn read_photo_bytes(
    bytes: &[u8],
    controls: StarControls,
    job: StarJobControls,
) -> Result<StarModel, StarError> {
    read_photo_bytes_with_extras(
        bytes,
        controls,
        job,
        &crate::inlist::runner::DefaultStarExtras,
    )
}

/// [`read_photo_bytes`] with the case's `other_*` hooks installed before the
/// restart's `finish_load_model`. Upstream registers them in
/// `extras_controls` (`star/job/run_star_support.f90:430`) before
/// `do_load1_star` reads the photo (`:459`), so the `set_vars` of the
/// restart (`star/private/init.f90:899-911`) already calls them. The handles
/// and `aux.net_search_dir` are not part of the photo (`#[serde(skip)]`),
/// so deserializing resets `aux.net_search_dir` to `None`.
///
/// # Errors
/// As [`read_photo_bytes`], plus any error of the `RSP` restart setup.
pub fn read_photo_bytes_with_extras<
    E: crate::inlist::runner::StarExtras + ?Sized,
>(
    bytes: &[u8],
    controls: StarControls,
    job: StarJobControls,
    extras: &E,
) -> Result<StarModel, StarError> {
    let mut model = load_photo_bytes(bytes)?;
    let photo_initial_z = model.controls.initial_z;
    let photo_v_flag = model.controls.v_flag;
    let photo_u_flag = model.controls.u_flag;
    let photo_rotation_flag = model.controls.rotation_flag;
    let photo_rsp2_flag = model.controls.rsp2_flag;
    let photo_rsp_flag = model.controls.rsp_flag;
    let photo_rti_flag = model.controls.rti_flag;
    let photo_w_div_wc_flag = model.controls.w_div_wc_flag;
    let photo_d_omega_flag = model.controls.d_omega_flag;
    let photo_am_nu_rot_flag = model.controls.am_nu_rot_flag;
    let photo_need_to_set_history_names_etc =
        model.controls.output.need_to_set_history_names_etc;
    let photo_net_name = model.job.net_name.clone();

    model.controls = controls;
    model.job = job;

    // Restore photo-authoritative state (`star/private/photo_in.f90:71-125, 248-250`).
    // Note: `j_rot_flag`, `set_to_this_Tsurf_factor`, and
    // `relax_to_this_opacity_factor` are not wired on `StarControls`/`StarJobControls`
    // (#169), while `force_tsurf_factor` and `force_opacity_factor` are preserved.
    model.controls.initial_z = photo_initial_z;
    model.controls.v_flag = photo_v_flag;
    model.controls.u_flag = photo_u_flag;
    model.controls.rotation_flag = photo_rotation_flag;
    model.controls.rsp2_flag = photo_rsp2_flag;
    model.controls.rsp_flag = photo_rsp_flag;
    model.controls.rti_flag = photo_rti_flag;
    model.controls.w_div_wc_flag = photo_w_div_wc_flag;
    model.controls.d_omega_flag = photo_d_omega_flag;
    model.controls.am_nu_rot_flag = photo_am_nu_rot_flag;
    model.controls.output.need_to_set_history_names_etc =
        photo_need_to_set_history_names_etc;
    if model.aux.step_hist.force_tau_factor > 0.0
        && model.controls.tau_factor != model.aux.step_hist.force_tau_factor
        && model.controls.tau_factor != model.job.set_to_this_tau_factor
    {
        model.controls.tau_factor = model.aux.step_hist.force_tau_factor;
    }
    // `star/private/photo_in.f90:101-105`.
    let force_tsurf = model.aux.step_hist.force_tsurf_factor;
    if force_tsurf > 0.0
        && model.controls.misc.tsurf_factor != force_tsurf
        && model.controls.misc.tsurf_factor
            != model.job.set_to_this_tsurf_factor
    {
        model.controls.misc.tsurf_factor = force_tsurf;
    }
    // `star/private/photo_in.f90:107-110`.
    if model.aux.step_hist.force_opacity_factor > 0.0
        && model.controls.opacity_factor
            != model.aux.step_hist.force_opacity_factor
        && model.controls.opacity_factor
            != model.job.relax_to_this_opacity_factor
    {
        model.controls.opacity_factor =
            model.aux.step_hist.force_opacity_factor;
    }
    model.job.net_name = if model.aux.step_hist.using_revised_net_name
        && !model.aux.step_hist.revised_net_name.is_empty()
    {
        model.aux.step_hist.revised_net_name.clone()
    } else {
        photo_net_name
    };
    if model.aux.step_hist.using_revised_max_yr_dt {
        model.controls.max_years_for_timestep =
            model.aux.step_hist.revised_max_yr_dt;
    }
    if model.aux.step_hist.astero_using_revised_max_yr_dt {
        model.controls.max_years_for_timestep =
            model.aux.step_hist.astero_revised_max_yr_dt;
    }
    // `star/private/photo_in.f90:174, 291`.
    if model.dt_next <= 0.0 {
        model.dt_next = model.aux.step_hist.dt_next_unclipped;
    }
    // `rsp_photo_in` stops map writing (`star/private/rsp_def.f90:433-436`)
    // and the restart branch of `rsp_setup_part1` restores `tau_factor`
    // (`star/private/rsp.f90:247-250, 296`); the RSP module composition
    // comes back with the photo (`RspState::chem`).
    crate::inlist::runner::install_star_aux_hooks(extras, &mut model);
    if model.controls.rsp_flag {
        crate::rsp::driver::rsp_setup_model(&mut model, false, true)?;
    }
    model.aux.need_to_setvars = true;
    Ok(model)
}

/// Alias of [`read_photo_bytes`] matching upstream `read_star_photo`
/// (`star/private/photo_in.f90:31-294`).
///
/// # Errors
/// Returns [`StarError::IoError`] if header validation, `numerics_mode`, or
/// binary decoding fails.
pub fn read_star_photo(
    bytes: &[u8],
    controls: StarControls,
    job: StarJobControls,
) -> Result<StarModel, StarError> {
    read_photo_bytes(bytes, controls, job)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn photo_in_out_preserves_rotation_flags_forced_factors_and_revised_net() {
        let mut model = StarModel::new(
            2,
            vec![1, 2],
            StarJobControls {
                enable_adaptive_network: true,
                net_name: String::from("00001_55.net"),
                ..StarJobControls::default()
            },
            StarControls {
                rotation_flag: true,
                w_div_wc_flag: true,
                d_omega_flag: true,
                am_nu_rot_flag: true,
                tau_factor: 0.5,
                opacity_factor: 1.5,
                ..StarControls::default()
            },
        );
        model.dt_next = 0.0;
        model.aux.step_hist.dt_next_unclipped = 2.5e8;
        model.aux.step_hist.force_tau_factor = 0.25;
        model.aux.step_hist.force_opacity_factor = 1.75;
        model.aux.step_hist.using_revised_net_name = true;
        model.aux.step_hist.revised_net_name = String::from("00002_60.net");
        model.aux.step_hist.astero_using_revised_max_yr_dt = true;
        model.aux.step_hist.astero_revised_max_yr_dt = 12.5;
        model.aux.need_to_setvars = false;

        let bytes = output_star_photo(&mut model).expect("output_star_photo");
        assert!(model.aux.need_to_setvars);

        let restart_ctrl = StarControls {
            w_div_wc_flag: false,
            d_omega_flag: false,
            am_nu_rot_flag: false,
            tau_factor: 1.0,
            opacity_factor: 1.0,
            ..StarControls::default()
        };
        let restart_job = StarJobControls {
            enable_adaptive_network: true,
            set_to_this_tau_factor: -1.0,
            ..StarJobControls::default()
        };
        let restarted =
            read_star_photo(&bytes, restart_ctrl, restart_job.clone())
                .expect("read_star_photo");
        assert!(restarted.controls.w_div_wc_flag);
        assert!(restarted.controls.d_omega_flag);
        assert!(restarted.controls.am_nu_rot_flag);
        assert_eq!(restarted.controls.tau_factor.to_bits(), 0.25_f64.to_bits());
        assert_eq!(
            restarted.controls.opacity_factor.to_bits(),
            1.75_f64.to_bits()
        );
        assert_eq!(restarted.job.net_name, "00002_60.net");
        assert_eq!(
            restarted.controls.max_years_for_timestep.to_bits(),
            12.5_f64.to_bits()
        );
        assert_eq!(restarted.dt_next.to_bits(), 2.5e8_f64.to_bits());
        assert!(restarted.aux.need_to_setvars);

        // When inlist `tau_factor == set_to_this_tau_factor`, `force_tau_factor`
        // does not override it (`photo_in.f90:96`).
        let override_ctrl = StarControls {
            tau_factor: 0.1,
            ..StarControls::default()
        };
        let mut override_job = restart_job;
        override_job.set_to_this_tau_factor = 0.1;
        let kept = read_star_photo(&bytes, override_ctrl, override_job)
            .expect("set_to_this_tau_factor honored");
        assert_eq!(kept.controls.tau_factor.to_bits(), 0.1_f64.to_bits());
    }
}
