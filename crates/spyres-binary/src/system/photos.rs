// SPDX-License-Identifier: GPL-3.0-or-later
//! Binary photo serialization and MESA `b_<photo>` restart loading
//! (`binary/private/binary_photos.f90`).

use std::fs;
use std::path::{Path, PathBuf};

use spyres_star::inlist::runner::photo_restart_filename;
use spyres_star::io::photo_mesa_build::{
    mesa_star_photo_bytes, MesaPhotoContext,
};
use spyres_star::{StarError, STAR_DEF_VERSION};
use spyres_utils::bin_codec;

use crate::physics::ce::BinaryCeState;
use crate::system::photo_mesa::{MesaBinaryPhoto, BINARY_NUM_XTRA_VALS};
use crate::system::photo_mesa_build::{BinaryPhotoHistory, BinaryXtra};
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
        let bytes = mesa_star_photo_bytes(s1, star_ctx[0], &name)?;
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
        let bytes = mesa_star_photo_bytes(s2, star_ctx[1], &name)?;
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
/// `STAR_DEF_VERSION` header before delegating to [`binary_load_photo_with_other`]
/// (`binary/private/binary_photos.f90:163-196`).
///
/// Fails loudly if the photo carries non-empty `other_binary_photo_write`
/// bytes; otherwise invokes [`crate::other::binary_photos::default_other_binary_photo_read`].
///
/// # Errors
/// Returns [`StarError::IoError`] if the file cannot be opened or its version
/// mismatches `STAR_DEF_VERSION`, or [`StarError::InvalidInput`] if extra hook
/// bytes are present without a reader.
pub fn binary_load_photo(
    photo_path: &Path,
    sys: &mut BinarySystem,
    ce: Option<&mut BinaryCeState>,
) -> Result<(), StarError> {
    binary_load_photo_with_other(photo_path, sys, ce, |extra| {
        if !extra.is_empty() {
            return Err(StarError::InvalidInput(String::from(
                "binary photo holds other_binary_photo_write records and \
                 SPYRES has no other_binary_photo_read handler \
                 (binary/private/binary_photos.f90:305)",
            )));
        }
        let mut cursor = extra;
        crate::other::binary_photos::default_other_binary_photo_read(
            1,
            &mut cursor,
        )
    })
}

/// Loads a binary photo checkpoint file from `photo_path`, validating its
/// `STAR_DEF_VERSION` header before delegating to [`binary_photo_read`] with
/// `other_read` (`binary/private/binary_photos.f90:163-196, 305`).
///
/// # Errors
/// Returns [`StarError::IoError`] if the file cannot be opened or its version
/// mismatches `STAR_DEF_VERSION`, or propagates errors from [`binary_photo_read`]
/// and `other_read`.
pub fn binary_load_photo_with_other<F>(
    photo_path: &Path,
    sys: &mut BinarySystem,
    ce: Option<&mut BinaryCeState>,
    other_read: F,
) -> Result<(), StarError>
where
    F: FnMut(&[u8]) -> Result<(), StarError>,
{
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
    binary_photo_read(&bytes, sys, ce, other_read)
}

/// Decoded MESA 26.4.1 `b_<photo>` binary photo plus split `cur`/`old` xtra and
/// history metadata (`binary/private/binary_photos.f90:198-321`).
#[derive(Debug, Clone)]
pub struct LoadedMesaBinaryPhoto {
    /// Decoded raw [`MesaBinaryPhoto`] records.
    pub photo: MesaBinaryPhoto,
    /// Current-step `ixtra`, `xtra`, `lxtra` restored to `BinaryExtras`.
    pub cur_xtra: BinaryXtra,
    /// Previous-step `ixtra_old`, `xtra_old`, `lxtra_old` kept for retries.
    pub old_xtra: BinaryXtra,
    /// Saved binary history column specification and naming state.
    pub photo_history: BinaryPhotoHistory,
}

/// Reads and decodes a MESA 26.4.1 `b_<photo>` checkpoint file (`photo_path`),
/// preserving any trailing `other_binary_photo_write` records for
/// [`BinarySystem::from_mesa_binary_photo_with_extras`].
///
/// # Errors
/// Returns [`StarError::IoError`] if the file cannot be read, or
/// [`StarError::InvalidInput`] on version mismatch or malformed records.
pub fn load_mesa_binary_photo(
    photo_path: &Path,
) -> Result<LoadedMesaBinaryPhoto, StarError> {
    let bytes = fs::read(photo_path).map_err(|e| {
        StarError::IoError(format!(
            "failed to open binary photo {}: {e}",
            photo_path.display()
        ))
    })?;
    let photo = MesaBinaryPhoto::decode(&bytes)?;
    let cur_xtra = BinaryXtra {
        ixtra: photo.ixtra[..BINARY_NUM_XTRA_VALS].to_vec(),
        xtra: photo.xtra[..BINARY_NUM_XTRA_VALS].to_vec(),
        lxtra: photo.lxtra[..BINARY_NUM_XTRA_VALS].to_vec(),
    };
    let old_xtra = BinaryXtra {
        ixtra: photo.ixtra[BINARY_NUM_XTRA_VALS..].to_vec(),
        xtra: photo.xtra[BINARY_NUM_XTRA_VALS..].to_vec(),
        lxtra: photo.lxtra[BINARY_NUM_XTRA_VALS..].to_vec(),
    };
    let photo_history = BinaryPhotoHistory {
        column_spec: photo.history_column_spec.clone(),
        number_of_columns: photo.number_of_history_columns,
        model_number_of_values: photo.model_number_of_history_values,
        need_to_set_names_etc: photo.need_to_set_history_names_etc,
        value_is_integer: photo.history_value_is_integer.clone(),
        names: photo
            .history_names
            .iter()
            .map(|s| s.trim_end().to_owned())
            .collect(),
    };
    Ok(LoadedMesaBinaryPhoto {
        photo,
        cur_xtra,
        old_xtra,
        photo_history,
    })
}

#[cfg(test)]
mod tests {
    use spyres_star::io::report::set_phot_info;
    use spyres_star::{load_zams_model, StarControls, StarJobControls};

    use super::{binary_photo_read, binary_photo_write, do_saves_for_binary};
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
            [
                &super::MesaPhotoContext::default(),
                &super::MesaPhotoContext::default(),
            ],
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
            [
                &super::MesaPhotoContext::default(),
                &super::MesaPhotoContext::default(),
            ],
        )
        .unwrap();
        let p1 = paths.star1_photo.expect("1_x900 written");
        assert!(p1.ends_with("1_x900") && p1.is_file());
        assert!(paths.star2_photo.is_some());
        let _ = std::fs::remove_file(&p1);
        if let Some(ref p2) = paths.star2_photo {
            let _ = std::fs::remove_file(p2);
        }
        let _ = std::fs::remove_file(&paths.binary_photo);
        let _ = std::fs::remove_dir(tmp.join("photos"));
        let _ = std::fs::remove_dir(&tmp);
    }

    #[test]
    fn mesa_binary_photo_load_restores_xtra_donor_swap_and_rejects_other_records(
    ) {
        struct CustomPhotoExtras {
            payload: Vec<Vec<u8>>,
            read_back: Vec<Vec<u8>>,
        }
        impl crate::BinaryExtras for CustomPhotoExtras {
            fn other_binary_photo_write(
                &self,
                _bin: &BinarySystem,
            ) -> Result<Vec<Vec<u8>>, spyres_star::StarError> {
                Ok(self.payload.clone())
            }

            fn other_binary_photo_read(
                &mut self,
                _bin: &mut BinarySystem,
                records: &[Vec<u8>],
            ) -> Result<(), spyres_star::StarError> {
                self.read_back = records.to_vec();
                Ok(())
            }
        }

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
        sys.swap_donor_and_accretor().unwrap();
        sys.model_number = 42;
        sys.binary_age_yr = 1.5e6;
        sys.separation = 3.0e12;
        sys.rl = [1.1e11, 2.2e11];
        sys.rl_relative_gap = [-0.25, -0.5];

        let mut cur_xtra = BinaryXtra::default();
        cur_xtra.ixtra[1] = 9;
        cur_xtra.xtra[2] = 4.25;
        cur_xtra.lxtra[3] = true;
        let mut old_xtra = BinaryXtra::default();
        old_xtra.ixtra[0] = 3;

        let cur = sys.binary_step_values(cur_xtra.clone()).unwrap();
        let old = sys.binary_step_values(old_xtra.clone()).unwrap();
        let photo = sys
            .mesa_binary_photo(&cur, &old, &BinaryPhotoHistory::default())
            .unwrap();

        let dir = std::env::temp_dir()
            .join(format!("spyres_binary_photo_load_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let b_path = dir.join("b_x042");
        std::fs::write(&b_path, photo.encode().unwrap()).unwrap();

        let loaded = super::load_mesa_binary_photo(&b_path).unwrap();
        assert_eq!(loaded.cur_xtra, cur_xtra);
        assert_eq!(loaded.old_xtra, old_xtra);
        let (rebuilt, finish_old) = BinarySystem::from_mesa_binary_photo(
            &loaded,
            (Some(Box::new(make())), Some(Box::new(make()))),
            sys.controls.get().clone(),
        )
        .unwrap();
        assert_eq!(rebuilt.donor_i, 2);
        assert_eq!(rebuilt.model_number, 42);
        assert_eq!(rebuilt.separation.to_bits(), 3.0e12_f64.to_bits());
        assert_eq!(rebuilt.rl[0].to_bits(), 1.1e11_f64.to_bits());
        assert_eq!(rebuilt.rl[1].to_bits(), 2.2e11_f64.to_bits());
        assert_eq!(rebuilt.xtra_old, old_xtra);
        assert_eq!(finish_old.xtra, old_xtra);

        let mut custom_photo = photo;
        custom_photo.other_photo_records = vec![b"custom-rec-1".to_vec()];
        let custom_path = dir.join("b_custom");
        std::fs::write(&custom_path, custom_photo.encode().unwrap()).unwrap();
        let custom_loaded =
            super::load_mesa_binary_photo(&custom_path).unwrap();
        assert_eq!(
            custom_loaded.photo.other_photo_records,
            vec![b"custom-rec-1".to_vec()]
        );
        let default_err = BinarySystem::from_mesa_binary_photo(
            &custom_loaded,
            (Some(Box::new(make())), Some(Box::new(make()))),
            sys.controls.get().clone(),
        );
        assert!(matches!(
            default_err,
            Err(spyres_star::StarError::InvalidInput(_))
        ));

        let mut custom_extras = CustomPhotoExtras {
            payload: vec![b"hook-alpha".to_vec(), b"hook-beta".to_vec()],
            read_back: Vec::new(),
        };
        let written_photo = sys
            .mesa_binary_photo_with_extras(
                &cur,
                &old,
                &BinaryPhotoHistory::default(),
                &custom_extras,
            )
            .unwrap();
        assert_eq!(written_photo.other_photo_records, custom_extras.payload);
        let hooked_path = dir.join("b_hooked");
        std::fs::write(&hooked_path, written_photo.encode().unwrap()).unwrap();
        let hooked_loaded =
            super::load_mesa_binary_photo(&hooked_path).unwrap();
        let (_rebuilt_hooked, _) =
            BinarySystem::from_mesa_binary_photo_with_extras(
                &hooked_loaded,
                (Some(Box::new(make())), Some(Box::new(make()))),
                sys.controls.get().clone(),
                &mut custom_extras,
            )
            .unwrap();
        assert_eq!(custom_extras.read_back, custom_extras.payload);

        let plain_framed_path = dir.join("plain_framed.photo");
        let plain_framed_bytes =
            binary_photo_write(&sys, None, |_buf| Ok(())).unwrap();
        std::fs::write(&plain_framed_path, plain_framed_bytes).unwrap();
        let mut plain_dst = sys.clone();
        super::binary_load_photo(&plain_framed_path, &mut plain_dst, None)
            .expect("binary_load_photo on framed plain photo");
        assert_eq!(plain_dst.donor_i, sys.donor_i);
        assert_eq!(plain_dst.model_number, sys.model_number);
        assert_eq!(plain_dst.separation.to_bits(), sys.separation.to_bits());

        let framed_path = dir.join("framed.photo");
        let framed_bytes = binary_photo_write(&sys, None, |buf| {
            buf.extend_from_slice(b"framed-hook");
            Ok(())
        })
        .unwrap();
        std::fs::write(&framed_path, framed_bytes).unwrap();
        let mut framed_dst = sys.clone();
        let default_load_err =
            super::binary_load_photo(&framed_path, &mut framed_dst, None);
        assert!(matches!(
            default_load_err,
            Err(spyres_star::StarError::InvalidInput(_))
        ));
        let mut seen_framed = Vec::new();
        super::binary_load_photo_with_other(
            &framed_path,
            &mut framed_dst,
            None,
            |extra| {
                seen_framed = extra.to_vec();
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(seen_framed, b"framed-hook");

        std::fs::remove_file(&b_path).unwrap();
        std::fs::remove_file(&custom_path).unwrap();
        std::fs::remove_file(&hooked_path).unwrap();
        std::fs::remove_file(&plain_framed_path).unwrap();
        std::fs::remove_file(&framed_path).unwrap();
        std::fs::remove_dir(&dir).unwrap();
    }

    #[test]
    fn binary_xtra_is_non_default_and_xtra_old_updates_at_finish_step() {
        struct XtraLifecycleExtras {
            cur: BinaryXtra,
            step_calls: usize,
        }
        impl crate::BinaryExtras for XtraLifecycleExtras {
            fn binary_xtra(&self) -> BinaryXtra {
                self.cur.clone()
            }

            fn set_binary_xtra(&mut self, xtra: &BinaryXtra) {
                self.cur = xtra.clone();
            }

            fn check_model(
                &mut self,
                _bin: &mut BinarySystem,
            ) -> crate::BinaryExtrasAction {
                self.step_calls += 1;
                if self.step_calls == 2 {
                    self.cur.xtra[0] = 999.0;
                    return crate::BinaryExtrasAction::Retry;
                }
                crate::BinaryExtrasAction::KeepGoing
            }
        }

        let mut x = BinaryXtra::default();
        assert!(!x.is_non_default());
        x.ixtra[0] = 1;
        assert!(x.is_non_default());
        x.ixtra[0] = 0;
        x.xtra[1] = -2.0;
        assert!(x.is_non_default());
        x.xtra[1] = 0.0;
        x.lxtra[2] = true;
        assert!(x.is_non_default());

        let mut donor = load_zams_model(
            StarControls {
                initial_mass: 1.0,
                zbase: 0.02,
                ..StarControls::default()
            },
            StarJobControls::default(),
        )
        .expect("1.0 Msun ZAMS");
        set_phot_info(&mut donor);
        let bctrl = crate::BinaryInlistControls {
            m1_msun: 1.0,
            m2_msun: 0.8,
            initial_period_in_days: 5.0,
            mdot_scheme: String::from("roche_lobe"),
            terminate_if_initial_overflow: false,
            ..crate::BinaryInlistControls::default()
        };
        let mut sys = BinarySystem::from_controls_point_mass(donor, bctrl)
            .expect("detached point-mass binary");

        let mut init_xtra = BinaryXtra::default();
        init_xtra.xtra[0] = 1.0;
        sys.xtra_old = init_xtra.clone();
        let mut extras = XtraLifecycleExtras {
            cur: init_xtra,
            step_calls: 0,
        };
        let _ = sys
            .try_step_with_extras(1.0e5, &mut extras)
            .expect("step 1");
        assert_eq!(sys.xtra_old.xtra[0].to_bits(), 1.0_f64.to_bits());

        // Simulate post-finish_step mutation (e.g. during history output);
        // step 2 retry must roll back to 1.0 rather than latching 5.0 at step start.
        extras.cur.xtra[0] = 5.0;
        let _ = sys
            .try_step_with_extras(1.0e5, &mut extras)
            .expect("step 2");
        assert_eq!(extras.step_calls, 3);
        assert_eq!(extras.cur.xtra[0].to_bits(), 1.0_f64.to_bits());
        assert_eq!(sys.xtra_old.xtra[0].to_bits(), 1.0_f64.to_bits());

        sys.donor.dt_next = 5.0e6;
        sys.max_timestep_sec = 2.5e5;
        assert_eq!(
            crate::step::session::cap_binary_dt_next_with_max_timestep(&sys)
                .to_bits(),
            2.5e5_f64.to_bits()
        );
        sys.max_timestep_sec = 1.0e99;
        assert_eq!(
            crate::step::session::cap_binary_dt_next_with_max_timestep(&sys)
                .to_bits(),
            5.0e6_f64.to_bits()
        );
        // `binary/private/binary_timestep.f90:58-59` compares `max_timestep <= dt_min`
        // directly without a `> 0` guard.
        sys.max_timestep_sec = -1.0;
        assert_eq!(
            crate::step::session::cap_binary_dt_next_with_max_timestep(&sys)
                .to_bits(),
            (-1.0_f64).to_bits()
        );
        sys.max_timestep_sec = 0.0;
        assert_eq!(
            crate::step::session::cap_binary_dt_next_with_max_timestep(&sys)
                .to_bits(),
            0.0_f64.to_bits()
        );
    }
}
