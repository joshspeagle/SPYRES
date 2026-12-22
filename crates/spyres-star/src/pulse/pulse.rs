// SPDX-License-Identifier: GPL-3.0-or-later
//! Pulsation-data export dispatch (`export_pulse_data`, `get_pulse_data`,
//! `write_pulse_data`, `star/private/pulse.f90:42-183`).

use std::path::Path;

use crate::pulse::cafein::{get_cafein_data, write_cafein_data};
use crate::pulse::fgong::{get_fgong_data, PulseDataInput};
use crate::pulse::gr1d::get_gr1d_data_strict;
use crate::pulse::gsm::encode_gsm_hdf5;
use crate::pulse::gyre_data::{star_get_pulse_data_gyre, GyreDataError};
use crate::pulse::osc::get_osc_data;
use crate::pulse::saio::{get_saio_data_strict, write_saio_data};
pub use crate::pulse::utils::{
    build_pulse_points, build_pulse_points_with_options, eval_center_d2,
    eval_center_parabolic, eval_center_rho, eval_face, eval_face_a_ast,
    set_segment_indices, PulseExportOptions, PulsePoint, PULSE_ISO_NAMES,
};
use crate::pulse::write::{
    write_fgong_data, write_gyre_data, write_osc_data, PulseWriteError,
};
use crate::state::model::StarModel;

/// In-memory pulsation data returned by [`get_pulse_data`]
/// (`star/private/pulse.f90:89-147`).
#[derive(Debug, Clone, PartialEq)]
pub enum PulseDataset {
    /// `CAFEIN` 13-element global and 35-column point arrays.
    Cafein {
        /// Dimensionless global parameters.
        global: [f64; 13],
        /// Dimensionless point rows (center-to-surface).
        point: Vec<[f64; 35]>,
    },
    /// `FGONG` 15-element global and 40-column point arrays.
    Fgong {
        /// Global constants.
        global: Vec<f64>,
        /// Point rows (surface-to-center).
        point: Vec<Vec<f64>>,
    },
    /// `OSC` 15-element global and 36-column point arrays.
    Osc {
        /// Global constants.
        global: Vec<f64>,
        /// Point rows (surface-to-center).
        point: Vec<Vec<f64>>,
    },
    /// `GYRE` or `GSM` 3-element global and 18/19-column point arrays.
    Gyre {
        /// `[M, R, L]` global parameters.
        global: Vec<f64>,
        /// Point rows (center-to-surface).
        point: Vec<Vec<f64>>,
    },
    /// `SAIO` 4-element global and 20-column point arrays.
    Saio {
        /// `[M, log10(L/Lsun), log10(R/Rsun), age]` global parameters.
        global: Vec<f64>,
        /// Point rows (center-to-surface).
        point: Vec<[f64; 20]>,
    },
    /// `GR1D` empty global and 7-column point arrays.
    Gr1d {
        /// Empty global vector per MESA `star/private/pulse_gr1d.f90:62`.
        global: Vec<f64>,
        /// Point rows (center-to-surface).
        point: Vec<[f64; 7]>,
    },
}

/// Serialized output emitted by [`write_pulse_data`]
/// (`star/private/pulse.f90:150-183`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PulseSerialized {
    /// ASCII formatted formats (`cafein`, `fgong`, `osc`, `gyre`, `saio`, empty `gr1d`).
    Text(String),
    /// Binary HDF5 file bytes (`gsm`).
    Binary(Vec<u8>),
}

/// `s% other_get_pulse_data(id, data_format, add_center_point,
/// keep_surface_point, add_atmosphere, global_data, point_data, ierr)`
/// (`star/private/pulse.f90:113-117`).
pub type OtherGetPulseData = dyn Fn(
    &StarModel,
    &str,
    bool,
    bool,
    bool,
) -> Result<PulseDataset, PulseWriteError>;

/// `s% other_edit_pulse_data(id, data_format, global_data, point_data,
/// ierr)` (`star/private/pulse.f90:141-143`).
pub type OtherEditPulseData =
    dyn Fn(&StarModel, &str, &mut PulseDataset) -> Result<(), PulseWriteError>;

/// `s% other_export_pulse_data(id, data_format, filename, add_center_point,
/// keep_surface_point, add_atmosphere, ierr)` (`star/private/pulse.f90:67-71`).
pub type OtherExportPulseData = dyn Fn(
    &StarModel,
    &str,
    &Path,
    bool,
    bool,
    bool,
) -> Result<(), PulseWriteError>;

/// The three pulsation-data hooks of `star_info` and their controls
/// (`use_other_export_pulse_data`, `use_other_get_pulse_data`,
/// `use_other_edit_pulse_data`, `star/defaults/controls.defaults`, all
/// `.false.`). A hook runs when its control is set and the procedure
/// pointer is associated (`ASSOCIATED(s% other_*)`), i.e. `Some`.
/// [`PulseDataHooks::default`] is upstream's default: no hook runs.
#[derive(Clone, Copy, Default)]
pub struct PulseDataHooks<'a> {
    /// `s% use_other_export_pulse_data`.
    pub use_other_export_pulse_data: bool,
    /// `s% other_export_pulse_data`.
    pub other_export_pulse_data: Option<&'a OtherExportPulseData>,
    /// `s% use_other_get_pulse_data`.
    pub use_other_get_pulse_data: bool,
    /// `s% other_get_pulse_data`.
    pub other_get_pulse_data: Option<&'a OtherGetPulseData>,
    /// `s% use_other_edit_pulse_data`.
    pub use_other_edit_pulse_data: bool,
    /// `s% other_edit_pulse_data`.
    pub other_edit_pulse_data: Option<&'a OtherEditPulseData>,
}

impl PulseDataHooks<'_> {
    /// The star's `use_other_*_pulse_data` controls with no hook procedure
    /// associated, upstream's default (`star/private/init.f90` assigns none),
    /// so every flag leaves the standard path in place
    /// (`star/private/pulse.f90:67, 113, 141`).
    #[must_use]
    pub fn flags_of(c: &crate::controls::StarControls) -> Self {
        Self {
            use_other_export_pulse_data: c.misc.use_other_export_pulse_data,
            use_other_get_pulse_data: c.misc.use_other_get_pulse_data,
            use_other_edit_pulse_data: c.misc.use_other_edit_pulse_data,
            ..Self::default()
        }
    }
}

impl std::fmt::Debug for PulseDataHooks<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PulseDataHooks")
            .field(
                "use_other_export_pulse_data",
                &self.use_other_export_pulse_data,
            )
            .field(
                "other_export_pulse_data",
                &self.other_export_pulse_data.is_some(),
            )
            .field("use_other_get_pulse_data", &self.use_other_get_pulse_data)
            .field("other_get_pulse_data", &self.other_get_pulse_data.is_some())
            .field("use_other_edit_pulse_data", &self.use_other_edit_pulse_data)
            .field(
                "other_edit_pulse_data",
                &self.other_edit_pulse_data.is_some(),
            )
            .finish()
    }
}

/// Fetches pulsation arrays (`get_pulse_data`, `star/private/pulse.f90:89-147`)
/// across all seven MESA formats (`cafein`, `fgong`, `osc`, `gyre`, `gsm`,
/// `saio`, `gr1d`, case-insensitive) with no user hooks installed
/// ([`get_pulse_data_with_hooks`] with [`PulseDataHooks::flags_of`]).
///
/// # Errors
/// As [`get_pulse_data_with_hooks`].
pub fn get_pulse_data(
    model: &StarModel,
    data_format: &str,
    add_center_point: bool,
    keep_surface_point: bool,
    add_atmosphere: bool,
) -> Result<PulseDataset, PulseWriteError> {
    if model.controls.misc.use_other_get_pulse_data {
        if let Some(hook) = &model.aux.other_get_pulse_data {
            return hook.0.call(
                model,
                data_format,
                add_center_point,
                keep_surface_point,
                add_atmosphere,
            );
        }
    }
    let got = get_pulse_data_select(
        model,
        data_format,
        add_center_point,
        keep_surface_point,
        add_atmosphere,
    );
    if model.controls.misc.use_other_edit_pulse_data {
        if let Some(hook) = &model.aux.other_edit_pulse_data {
            let mut data = got.map_err(|e| {
                PulseWriteError::Upstream(format!(
                    "get_pulse_data: other_edit_pulse_data would receive the \
                     unset arrays of a failed producer ({e}) \
                     (star/private/pulse.f90:141-143; #169)"
                ))
            })?;
            hook.0.call(model, data_format, &mut data)?;
            return Ok(data);
        }
    }
    got
}

/// `get_pulse_data` (`star/private/pulse.f90:89-147`): hands off to
/// `other_get_pulse_data` when `use_other_get_pulse_data` and the hook is
/// associated (`:113-117`); otherwise dispatches on the lower-cased format
/// (`'gsm'` -> `get_gyre_data`, `:119-136`) and then, when
/// `use_other_edit_pulse_data` and the hook is associated, calls
/// `other_edit_pulse_data` on the result (`:141-143`).
///
/// Upstream calls the edit hook even when the producer set `ierr /= 0`,
/// passing it arrays left unallocated or partly filled and overwriting
/// `ierr` with the hook's. That read is undefined, so a producer failure
/// with the edit hook active is an explicit error here (`#169`).
///
/// # Errors
/// Returns [`PulseWriteError`] on an unrecognized `data_format` (`:137-139`),
/// any error from the producer or a hook, and the undefined case above.
pub fn get_pulse_data_with_hooks(
    model: &StarModel,
    data_format: &str,
    add_center_point: bool,
    keep_surface_point: bool,
    add_atmosphere: bool,
    hooks: &PulseDataHooks<'_>,
) -> Result<PulseDataset, PulseWriteError> {
    if hooks.use_other_get_pulse_data {
        if let Some(hook) = hooks.other_get_pulse_data {
            return hook(
                model,
                data_format,
                add_center_point,
                keep_surface_point,
                add_atmosphere,
            );
        }
    }
    let got = get_pulse_data_select(
        model,
        data_format,
        add_center_point,
        keep_surface_point,
        add_atmosphere,
    );
    if hooks.use_other_edit_pulse_data {
        if let Some(hook) = hooks.other_edit_pulse_data {
            let mut data = got.map_err(|e| {
                PulseWriteError::Upstream(format!(
                    "get_pulse_data: other_edit_pulse_data would receive the \
                     unset arrays of a failed producer ({e}) \
                     (star/private/pulse.f90:141-143; #169)"
                ))
            })?;
            hook(model, data_format, &mut data)?;
            return Ok(data);
        }
    }
    got
}

/// The `select case (StrLowCase(data_format))` of `get_pulse_data`
/// (`star/private/pulse.f90:119-139`).
fn get_pulse_data_select(
    model: &StarModel,
    data_format: &str,
    add_center_point: bool,
    keep_surface_point: bool,
    add_atmosphere: bool,
) -> Result<PulseDataset, PulseWriteError> {
    let get_err = |e: GyreDataError| match e {
        GyreDataError::Unported { what, at } => {
            PulseWriteError::Unsupported(format!("{what} ({at})"))
        }
        GyreDataError::Upstream(m) => PulseWriteError::Upstream(m.to_owned()),
    };
    match data_format
        .trim_end_matches(' ')
        .to_ascii_lowercase()
        .as_str()
    {
        "cafein" => {
            let (global, point) = get_cafein_data(
                model,
                add_center_point,
                keep_surface_point,
                add_atmosphere,
            )
            .map_err(|e| PulseWriteError::Upstream(e.to_string()))?;
            Ok(PulseDataset::Cafein { global, point })
        }
        "fgong" => {
            let input = PulseDataInput::from_model(model).map_err(get_err)?;
            let (global, point) = get_fgong_data(
                &input,
                add_center_point,
                keep_surface_point,
                add_atmosphere,
            )
            .map_err(get_err)?;
            Ok(PulseDataset::Fgong { global, point })
        }
        "osc" => {
            let input = PulseDataInput::from_model(model).map_err(get_err)?;
            let (global, point) = get_osc_data(
                &input,
                add_center_point,
                keep_surface_point,
                add_atmosphere,
            )
            .map_err(get_err)?;
            Ok(PulseDataset::Osc { global, point })
        }
        "gyre" | "gsm" => {
            let (global, point) = star_get_pulse_data_gyre(
                model,
                add_center_point,
                keep_surface_point,
                add_atmosphere,
            )
            .map_err(get_err)?;
            Ok(PulseDataset::Gyre { global, point })
        }
        "saio" => {
            let (global, point) = get_saio_data_strict(
                model,
                keep_surface_point,
                add_atmosphere,
            )?;
            Ok(PulseDataset::Saio { global, point })
        }
        "gr1d" => {
            let (global, point) = get_gr1d_data_strict(model)?;
            Ok(PulseDataset::Gr1d { global, point })
        }
        _ => Err(PulseWriteError::Upstream(format!(
            "unknown format in get_pulse_data: {}",
            data_format.trim()
        ))),
    }
}

/// Serializes pulsation arrays (`write_pulse_data`,
/// `star/private/pulse.f90:150-183`).
///
/// Preserves MESA `26.4.1`'s upstream dispatch bug on `'gr1d'`
/// (`star/private/pulse.f90:174-175`), which calls `write_saio_data` and therefore fails on
/// out-of-bounds `point_data(8:20, :)` whenever `point_data` is non-empty
/// (`#169`, deferred `#723`).
///
/// # Errors
/// Returns [`PulseWriteError`] on an unrecognized `data_format`, dataset/format
/// mismatch, `'gr1d'` OOB `#169` read, or writer validation error.
pub fn write_pulse_data(
    model: &StarModel,
    data_format: &str,
    data: &PulseDataset,
) -> Result<PulseSerialized, PulseWriteError> {
    let c = &model.controls;
    let fmt = data_format.trim_end_matches(' ').to_ascii_lowercase();
    match (fmt.as_str(), data) {
        ("cafein", PulseDataset::Cafein { global, point }) => {
            Ok(PulseSerialized::Text(write_cafein_data(global, point)))
        }
        ("fgong", PulseDataset::Fgong { global, point }) => {
            write_fgong_data(global, point, &fgong_header_of(c), c.fgong_ivers)
                .map(PulseSerialized::Text)
        }
        ("osc", PulseDataset::Osc { global, point }) => write_osc_data(
            global,
            point,
            MESA_VERSION_NUMBER,
            &c.format_for_osc_data,
        )
        .map(PulseSerialized::Text),
        ("gyre", PulseDataset::Gyre { global, point }) => {
            write_gyre_data(global, point, c.gyre_data_schema)
                .map(PulseSerialized::Text)
        }
        ("gsm", PulseDataset::Gyre { global, point }) => {
            encode_gsm_hdf5(global, point, c.gyre_data_schema)
                .map(PulseSerialized::Binary)
        }
        ("saio", PulseDataset::Saio { global, point }) => {
            Ok(PulseSerialized::Text(write_saio_data(global, point)))
        }
        ("gr1d", PulseDataset::Gr1d { global, point }) => {
            if !point.is_empty() {
                return Err(PulseWriteError::Upstream(String::from(
                    "write_pulse_data('gr1d'): dispatches to write_saio_data which reads \
                     out-of-bounds point_data(8:20, :) \
                     (star/private/pulse.f90:174-175, star/private/pulse_saio.f90:335; #169)",
                )));
            }
            Ok(PulseSerialized::Text(write_saio_data(global, &[])))
        }
        _ if !matches!(
            fmt.as_str(),
            "cafein" | "fgong" | "osc" | "gyre" | "gsm" | "saio" | "gr1d"
        ) =>
        {
            Err(PulseWriteError::Upstream(format!(
                "unknown format in write_pulse_data: {}",
                data_format.trim()
            )))
        }
        _ => Err(PulseWriteError::Upstream(format!(
            "write_pulse_data: dataset variant does not match format '{fmt}'"
        ))),
    }
}

/// Writes pulsation data for `data_format` to `filename`
/// (`export_pulse_data`, `star/private/pulse.f90:42-86`) with no user hooks
/// installed ([`export_pulse_data_with_hooks`] with
/// [`PulseDataHooks::flags_of`]).
///
/// # Errors
/// As [`export_pulse_data_with_hooks`].
pub fn export_pulse_data(
    model: &StarModel,
    data_format: &str,
    filename: &Path,
    add_center_point: bool,
    keep_surface_point: bool,
    add_atmosphere: bool,
) -> Result<(), PulseWriteError> {
    if model.controls.misc.use_other_export_pulse_data {
        if let Some(hook) = &model.aux.other_export_pulse_data {
            return hook.0.call(
                model,
                data_format,
                filename,
                add_center_point,
                keep_surface_point,
                add_atmosphere,
            );
        }
    }
    let data = get_pulse_data(
        model,
        data_format,
        add_center_point,
        keep_surface_point,
        add_atmosphere,
    )?;
    let bytes = match write_pulse_data(model, data_format, &data)? {
        PulseSerialized::Text(s) => s.into_bytes(),
        PulseSerialized::Binary(b) => b,
    };
    std::fs::write(filename, bytes).map_err(|e| {
        PulseWriteError::Upstream(format!(
            "export_pulse_data: failed writing '{}': {e}",
            filename.display()
        ))
    })
}

/// `export_pulse_data` (`star/private/pulse.f90:42-86`): hands off to
/// `other_export_pulse_data` when `use_other_export_pulse_data` and the hook
/// is associated (`:67-71`); otherwise `get_pulse_data` (`:75-77`) and
/// `write_pulse_data` (`:81-82`).
///
/// # Errors
/// Propagates errors from the hook, [`get_pulse_data_with_hooks`],
/// [`write_pulse_data`], or file creation.
pub fn export_pulse_data_with_hooks(
    model: &StarModel,
    data_format: &str,
    filename: &Path,
    add_center_point: bool,
    keep_surface_point: bool,
    add_atmosphere: bool,
    hooks: &PulseDataHooks<'_>,
) -> Result<(), PulseWriteError> {
    if hooks.use_other_export_pulse_data {
        if let Some(hook) = hooks.other_export_pulse_data {
            return hook(
                model,
                data_format,
                filename,
                add_center_point,
                keep_surface_point,
                add_atmosphere,
            );
        }
    }
    let data = get_pulse_data_with_hooks(
        model,
        data_format,
        add_center_point,
        keep_surface_point,
        add_atmosphere,
        hooks,
    )?;
    let bytes = match write_pulse_data(model, data_format, &data)? {
        PulseSerialized::Text(s) => s.into_bytes(),
        PulseSerialized::Binary(b) => b,
    };
    std::fs::write(filename, bytes).map_err(|e| {
        PulseWriteError::Upstream(format!(
            "export_pulse_data: failed writing '{}': {e}",
            filename.display()
        ))
    })
}

/// `star_export_pulse_data(id, data_format, filename, add_center_point,
/// keep_surface_point, add_atmosphere, ierr)` for the text formats `GYRE`,
/// `FGONG` and `OSC` (`export_pulse_data`, `star/private/pulse.f90:43-86`):
/// `get_pulse_data` then `write_pulse_data`, returning the file text.
///
/// # Errors
///
/// [`PulseWriteError`] for an unknown/non-text format, a producer error,
/// or a writer error.
pub fn export_pulse_data_text(
    model: &StarModel,
    data_format: &str,
    add_center_point: bool,
    keep_surface_point: bool,
    add_atmosphere: bool,
) -> Result<String, PulseWriteError> {
    match data_format.trim().to_ascii_uppercase().as_str() {
        "GYRE" | "FGONG" | "OSC" => {}
        other => {
            return Err(PulseWriteError::Unsupported(format!(
                "data_format '{other}' (text formats GYRE, FGONG, OSC)"
            )));
        }
    }
    let data = get_pulse_data(
        model,
        data_format,
        add_center_point,
        keep_surface_point,
        add_atmosphere,
    )?;
    match write_pulse_data(model, data_format, &data)? {
        PulseSerialized::Text(s) => Ok(s),
        PulseSerialized::Binary(_) => Err(PulseWriteError::Unsupported(
            String::from("binary pulse format not valid for text output"),
        )),
    }
}

/// `version_number` of MESA 26.4.1 (`$MESA_DIR/data/version_number`).
pub const MESA_VERSION_NUMBER: &str = "r26.4.1";

/// The four `fgong_header` lines the star holds
/// (`star/private/pulse_fgong.f90:691-693`).
fn fgong_header_of(c: &crate::controls::StarControls) -> [String; 4] {
    std::array::from_fn(|i| {
        c.misc.fgong_header.get(i).cloned().unwrap_or_default()
    })
}

/// `fgong_header` defaults (`star/defaults/controls.defaults:655-658`).
#[must_use]
pub fn default_fgong_header() -> [String; 4] {
    [
        String::from("FGONG file"),
        String::from("Created by MESAstar"),
        String::new(),
        String::new(),
    ]
}

/// [`export_pulse_data_text`] with `data_format = 'GYRE'`.
///
/// # Errors
///
/// As [`export_pulse_data_text`].
pub fn export_gyre(
    model: &StarModel,
    add_center_point: bool,
    keep_surface_point: bool,
    add_atmosphere: bool,
) -> Result<String, PulseWriteError> {
    export_pulse_data_text(
        model,
        "GYRE",
        add_center_point,
        keep_surface_point,
        add_atmosphere,
    )
}

/// [`export_pulse_data_text`] with `data_format = 'FGONG'`.
///
/// # Errors
///
/// As [`export_pulse_data_text`].
pub fn export_fgong(
    model: &StarModel,
    add_center_point: bool,
    keep_surface_point: bool,
    add_atmosphere: bool,
) -> Result<String, PulseWriteError> {
    export_pulse_data_text(
        model,
        "FGONG",
        add_center_point,
        keep_surface_point,
        add_atmosphere,
    )
}

/// [`export_pulse_data_text`] with `data_format = 'OSC'`.
///
/// # Errors
///
/// As [`export_pulse_data_text`].
pub fn export_osc(
    model: &StarModel,
    add_center_point: bool,
    keep_surface_point: bool,
    add_atmosphere: bool,
) -> Result<String, PulseWriteError> {
    export_pulse_data_text(
        model,
        "OSC",
        add_center_point,
        keep_surface_point,
        add_atmosphere,
    )
}
