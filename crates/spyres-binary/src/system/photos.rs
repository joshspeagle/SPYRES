// SPDX-License-Identifier: GPL-3.0-or-later
//! Unwired verbatim port of `binary/private/binary_photos.f90`
//! (`do_saves_for_binary`, `binary_photo_write`, `binary_load_photo`,
//! `binary_photo_read`).

use std::fs;
use std::path::{Path, PathBuf};

use spyres_star::inlist::runner::photo_restart_filename;
use spyres_star::io::photo_mesa_build::{
    mesa_star_photo_bytes, MesaPhotoContext,
};
use spyres_star::{StarError, STAR_DEF_VERSION};
use spyres_utils::bin_codec;

use crate::physics::ce::BinaryCeState;
use crate::system::photo_mesa::MesaBinaryPhoto;
use crate::system::system::BinarySystem;

const BINARY_PHOTO_MAGIC: &[u8; 8] = b"FMBINPH1";

/// Serializable snapshot payload matching the binary photo stream of
/// `binary/private/binary_photos.f90:72-321`.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct BinaryPhotoPayload {
    system: BinarySystem,
    ce_state: Option<BinaryCeState>,
    extra_bytes: Vec<u8>,
}

/// Output paths written by [`do_saves_for_binary`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BinarySavedPhotoPaths {
    /// Binary checkpoint path (`b_<str_photo>`).
    pub binary_photo: PathBuf,
    /// Optional star 1 checkpoint path (`1_<str_photo>`).
    pub star1_photo: Option<PathBuf>,
    /// Optional star 2 checkpoint path (`2_<str_photo>`).
    pub star2_photo: Option<PathBuf>,
}

/// Serializes binary state (including `CE_*` profile interpolants when
/// `ce.is_some_and(|c| c.ce_init)` per `:152`) and optional
/// `other_binary_photo_write` payload into framed bytes
/// (`binary/private/binary_photos.f90:72-161`).
///
/// Upstream writes `CE_m..CE_Omega_out` whenever `b% CE_init` is true (`:152`)
/// while `binary_photo_read` reads them only when `b% CE_flag .and. b% CE_init`
/// (`:296`). Here `ce_state` is serialized inside the framed record so reading
/// checks `ce_flag && ce_init` cleanly without stream desynchronization.
///
/// # Errors
/// Returns [`StarError::IoError`] if binary serialization fails or if
/// `other_write` returns an error.
pub fn binary_photo_write<F>(
    sys: &BinarySystem,
    ce: Option<&BinaryCeState>,
    mut other_write: F,
) -> Result<Vec<u8>, StarError>
where
    F: FnMut(&mut Vec<u8>) -> Result<(), StarError>,
{
    let mut extra_bytes = Vec::new();
    other_write(&mut extra_bytes)?;
    let ce_state = ce.filter(|c| c.ce_init).cloned();
    let payload = BinaryPhotoPayload {
        system: sys.clone(),
        ce_state,
        extra_bytes,
    };
    let encoded = bin_codec::to_bytes(&payload).map_err(|e| {
        StarError::IoError(format!("binary_photo_write encode failed: {e}"))
    })?;
    Ok(bin_codec::encode_framed_bytes(
        BINARY_PHOTO_MAGIC,
        STAR_DEF_VERSION as u32,
        spyres_math::numerics_mode().to_wire_tag(),
        &encoded,
    ))
}

/// Decodes binary photo bytes into `sys` and optional `ce`, verifying the
/// `STAR_DEF_VERSION` frame header and running `other_read`
/// (`binary/private/binary_photos.f90:198-321`).
///
/// # Errors
/// Returns [`StarError::IoError`] on header/version mismatch, malformed bytes,
/// or hook read failure.
pub fn binary_photo_read<F>(
    bytes: &[u8],
    sys: &mut BinarySystem,
    ce: Option<&mut BinaryCeState>,
    mut other_read: F,
) -> Result<(), StarError>
where
    F: FnMut(&[u8]) -> Result<(), StarError>,
{
    let (saved_tag, payload_bytes) = bin_codec::decode_framed_header(
        bytes,
        BINARY_PHOTO_MAGIC,
        STAR_DEF_VERSION as u32,
        "binary_photo",
    )
    .map_err(StarError::IoError)?;
    let saved_mode = spyres_math::NumericsMode::from_wire_tag(saved_tag)
        .ok_or_else(|| {
            StarError::IoError(format!(
                "invalid binary_photo numerics_mode tag {saved_tag}"
            ))
        })?;
    let active_mode = spyres_math::numerics_mode();
    if saved_mode != active_mode {
        return Err(StarError::IoError(format!(
            "binary_photo numerics_mode mismatch: saved in \"{saved_mode}\" \
             mode, active mode is \"{active_mode}\""
        )));
    }
    let payload: BinaryPhotoPayload = bin_codec::from_bytes(payload_bytes)
        .map_err(|e| {
            StarError::IoError(format!("read_binary_photo failed: {e}"))
        })?;
    *sys = payload.system;
    if sys.ce_flag {
        if let (Some(dst), Some(src)) = (ce, payload.ce_state) {
            if src.ce_init {
                *dst = src;
            }
        }
    }
    other_read(&payload.extra_bytes)
}

/// Writes `b_<str_photo>` (the MESA layout `b_photo`, built by
/// [`BinarySystem::mesa_binary_photo`]) and active star component
/// checkpoints (`1_<str_photo>`, `2_<str_photo>`)
/// (`binary/private/binary_photos.f90:34-70`).
///
/// # Errors
/// Propagates filesystem I/O or serialization errors from [`binary_photo_write`]
/// and [`mesa_star_photo_bytes`].
pub fn do_saves_for_binary(
    sys: &BinarySystem,
    case_dir: &Path,
    binary_photo_directory: &Path,
    photo_digits: usize,
    b_photo: &MesaBinaryPhoto,
    star_ctx: [&MesaPhotoContext; 2],
) -> Result<BinarySavedPhotoPaths, StarError> {
    let str_photo = photo_restart_filename(sys.model_number, photo_digits)?;
    let bin_dir = if binary_photo_directory.is_absolute() {
        binary_photo_directory.to_path_buf()
    } else {
        case_dir.join(binary_photo_directory)
    };
    fs::create_dir_all(&bin_dir).map_err(|e| {
        StarError::IoError(format!(
            "failed creating binary photo dir {}: {e}",
            bin_dir.display()
        ))
    })?;
    let bin_path = bin_dir.join(format!("b_{str_photo}"));
    // `binary_photo_write(b% binary_id, iounit)` (`binary_photos.f90:49`).
    let bytes = b_photo.encode()?;
    fs::write(&bin_path, bytes).map_err(|e| {
        StarError::IoError(format!(
            "failed in do_saves_for_binary {}: {e}",
            bin_path.display()
        ))
    })?;

    let mut star1_photo = None;
    // `if (b% have_star_1)` (`binary_photos.f90:53`): a star converted
    // into a point mass by `set_point_mass_i` keeps its `b% s1` and is
    // still saved (`binary/private/binary_utils.f90:47-82`).
    if let Some(s1) = sys.star_slot_ref(1) {
        let dir = case_dir.join(s1.controls.output.photo_directory.trim());
        fs::create_dir_all(&dir).map_err(|e| {
            StarError::IoError(format!(
                "failed creating star1 photo dir {}: {e}",
                dir.display()
            ))
        })?;
        let p = dir.join(format!("1_{str_photo}"));
        // `trim(s% photo_directory) // '/1_' // str_photo`
        // (`binary/private/binary_photos.f90:54`); the LOGS words come from
        // the run's star 1 LOGS writer.
        let name = format!(
            "{}/1_{str_photo}",
            s1.controls.output.photo_directory.trim()
        );
        let bytes =
            mesa_star_photo_bytes(s1, star_ctx[0], &name)?;
        fs::write(&p, bytes).map_err(|e| {
            StarError::IoError(format!("failed writing star1 photo: {e}"))
        })?;
        star1_photo = Some(p);
    }

    let mut star2_photo = None;
    // `if (b% have_star_2)` (`binary_photos.f90:58`): a star converted
    // into a point mass by `set_point_mass_i` keeps its `b% s2` and is
    // still saved (`binary/private/binary_utils.f90:47-82`).
    if let Some(s2) = sys.star_slot_ref(2) {
        let dir = case_dir.join(s2.controls.output.photo_directory.trim());
        fs::create_dir_all(&dir).map_err(|e| {
            StarError::IoError(format!(
                "failed creating star2 photo dir {}: {e}",
                dir.display()
            ))
        })?;
        let p = dir.join(format!("2_{str_photo}"));
        // `trim(s% photo_directory) // '/2_' // str_photo`
        // (`binary/private/binary_photos.f90:59`); the LOGS words come from
        // the run's star 2 LOGS writer.
        let name = format!(
            "{}/2_{str_photo}",
            s2.controls.output.photo_directory.trim()
        );
        let bytes =
            mesa_star_photo_bytes(s2, star_ctx[1], &name)?;
        fs::write(&p, bytes).map_err(|e| {
            StarError::IoError(format!("failed writing star2 photo: {e}"))
        })?;
        star2_photo = Some(p);
    }

    Ok(BinarySavedPhotoPaths {
        binary_photo: bin_path,
        star1_photo,
        star2_photo,
    })
}

/// Loads a binary photo checkpoint file from `photo_path`, validating its
/// `STAR_DEF_VERSION` header before delegating to [`binary_photo_read`]
/// (`binary/private/binary_photos.f90:163-196`).
///
/// # Errors
/// Returns [`StarError::IoError`] if the file cannot be opened, if its version
/// mismatches `STAR_DEF_VERSION`, or if [`binary_photo_read`] fails.
pub fn binary_load_photo(
    photo_path: &Path,
    sys: &mut BinarySystem,
    ce: Option<&mut BinaryCeState>,
) -> Result<(), StarError> {
    let bytes = fs::read(photo_path).map_err(|e| {
        StarError::IoError(format!(
            "failed to open {}: {e}",
            photo_path.display()
        ))
    })?;
    if bytes.len() < BINARY_PHOTO_MAGIC.len() + 4 {
        return Err(StarError::IoError(String::from(
            "failed to read version number",
        )));
    }
    let version = u32::from_le_bytes(
        bytes[BINARY_PHOTO_MAGIC.len()..BINARY_PHOTO_MAGIC.len() + 4]
            .try_into()
            .map_err(|_| {
                StarError::IoError(String::from(
                    "failed to read version number",
                ))
            })?,
    );
    if version != STAR_DEF_VERSION as u32 {
        return Err(StarError::IoError(String::from(
            "FAILURE: the restart data is from a previous version of the code \
             and is no longer usable.",
        )));
    }
    binary_photo_read(&bytes, sys, ce, |_| Ok(()))
}

#[cfg(test)]
mod tests {
    use spyres_star::io::report::set_phot_info;
    use spyres_star::{load_zams_model, StarControls, StarJobControls};

    use super::{
        binary_photo_read, binary_photo_write,
        do_saves_for_binary,
    };
    use crate::system::photo_mesa_build::{BinaryPhotoHistory, BinaryXtra};
    use crate::system::system::BinarySystem;

    /// The photo of `sys` with its `_old` values equal to the current ones.
    fn photo_of(sys: &BinarySystem) -> super::MesaBinaryPhoto {
        let v = sys.binary_step_values(BinaryXtra::default()).unwrap();
        sys.mesa_binary_photo(&v, &v, &BinaryPhotoHistory::default())
            .unwrap()
    }

    #[test]
    fn smoke_binary_photos_roundtrip() {
        let mut donor = load_zams_model(
            StarControls {
                zbase: 0.02,
                ..StarControls::default()
            },
            StarJobControls::default(),
        )
        .unwrap();
        set_phot_info(&mut donor);
        let mut sys =
            BinarySystem::new_point_mass(donor, 1.0, 5.0, 0.0, false, 0.0);
        sys.model_number = 7;
        sys.separation = 2.0e12;
        let bytes = binary_photo_write(&sys, None, |_| Ok(())).unwrap();
        let mut loaded = sys.clone();
        loaded.separation = 0.0;
        binary_photo_read(&bytes, &mut loaded, None, |_| Ok(())).unwrap();
        assert_eq!(loaded.separation, 2.0e12);

        let tmp = std::env::temp_dir().join("spyres_binary_photo_smoke");
        let _ = std::fs::remove_dir_all(&tmp);
        let paths = do_saves_for_binary(
            &sys,
            &tmp,
            std::path::Path::new("photos"),
            5,
            &photo_of(&sys),
            [&super::MesaPhotoContext::default(), &super::MesaPhotoContext::default()],
        )
        .unwrap();
        assert!(paths.binary_photo.is_file());
        assert!(paths.star1_photo.is_some());
        assert!(paths.star2_photo.is_none());

        let on_disk = super::MesaBinaryPhoto::decode(
            &std::fs::read(&paths.binary_photo).unwrap(),
        )
        .unwrap();
        assert_eq!(on_disk.model_number, [7, 7]);
        assert_eq!(on_disk.orbit[4].to_bits(), 2.0e12_f64.to_bits());
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn star_converted_to_point_mass_is_still_saved_like_mesa_have_star_1() {
        // `binary_photos.f90:53-62`: `have_star_1` stays true after
        // `set_point_mass_i(1)`, so `1_<n>` is written from the frozen
        // `b% s1`.
        let make = || {
            let mut s = load_zams_model(
                StarControls {
                    zbase: 0.02,
                    ..StarControls::default()
                },
                StarJobControls::default(),
            )
            .unwrap();
            set_phot_info(&mut s);
            s
        };
        let mut sys = BinarySystem::new_two_stars(make(), make(), 5.0, 0.0);
        sys.set_point_mass_i(1).unwrap();
        sys.model_number = 900;
        let tmp = std::env::temp_dir().join("spyres_binary_photo_pm1");
        let _ = std::fs::remove_dir_all(&tmp);
        let paths = do_saves_for_binary(
            &sys,
            &tmp,
            std::path::Path::new("photos"),
            3,
            &photo_of(&sys),
            [&super::MesaPhotoContext::default(), &super::MesaPhotoContext::default()],
        )
        .unwrap();
        let p1 = paths.star1_photo.expect("1_x900 written");
        assert!(p1.ends_with("1_x900") && p1.is_file());
        assert!(paths.star2_photo.is_some());
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
