// SPDX-License-Identifier: GPL-3.0-or-later
//! OP monochromatic opacity (`op_mono`) `&controls` matching MESA `26.4.1`
//! `star/defaults/controls.defaults:7666-7817`, with the environment-variable
//! defaults of `star/job/run_star_support.f90:407-417`.
//!
//! The opacity and radiative-acceleration physics these controls select is
//! partially ported (`#286`; remaining unported paths in `#2000`); see
//! [`crate::micro::op_mono`] for the points where upstream uses them.

use std::ffi::OsString;
use std::path::Path;

use crate::controls::StarError;
use crate::inlist::parser::SectionControls;

/// Environment variable read when `op_mono_data_path` is blank
/// (`star/job/run_star_support.f90:407-409`).
pub const ENV_OP_MONO_DATA_PATH: &str = "MESA_OP_MONO_DATA_PATH";
/// Environment variable read when `op_mono_data_cache_filename` is blank
/// (`star/job/run_star_support.f90:411-413`).
pub const ENV_OP_MONO_DATA_CACHE_FILENAME: &str =
    "MESA_OP_MONO_DATA_CACHE_FILENAME";
/// Environment variable read when `emesh_data_for_op_mono_path` is blank
/// (`star/job/run_star_support.f90:415-417`).
pub const ENV_OP_MONO_MASTER_GRID: &str = "MESA_OP_MONO_MASTER_GRID";

/// Method for the OP monochromatic Rosseland mean and radiative
/// accelerations (`op_mono_method`, `controls.defaults:7727-7735`).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize,
)]
pub enum OpMonoMethod {
    /// `'hu'`: brute-force OP4STARS evaluation (Seaton 2005, as modified by
    /// Haili Hu); upstream default.
    Hu,
    /// `'mombarg'`: Mombarg master-grid interpolation with a tolerance on
    /// the mixture.
    Mombarg,
}

impl OpMonoMethod {
    /// Every value upstream accepts, in the order of its dispatch
    /// (`star/private/kap_support.f90:319, 413`).
    pub const ACCEPTED: [&'static str; 2] = ["hu", "mombarg"];

    /// Parses an `op_mono_method` string at dispatch.
    ///
    /// Upstream copies the string unchecked when the inlist is read
    /// (`star/private/ctrls_io.f90:1791`) and stops with
    /// `'Invalid argument for op_mono_method.'` only where it dispatches on
    /// it (`star/private/kap_support.f90:442-444`,
    /// `star/private/diffusion_procs.f90:1160-1162`). SPYRES mirrors that
    /// dispatch-time validation (`#1199`, superseding `#286`).
    /// The comparison is case sensitive and ignores trailing blanks, as
    /// Fortran `==` does.
    ///
    /// # Errors
    /// [`StarError::InvalidInput`] when `name` is not `'hu'` or `'mombarg'`.
    pub fn from_control(name: &str) -> Result<Self, StarError> {
        match name.trim_end_matches(' ') {
            "hu" => Ok(Self::Hu),
            "mombarg" => Ok(Self::Mombarg),
            other => Err(StarError::InvalidInput(format!(
                "&controls::op_mono_method = '{other}' is not one of 'hu', \
                 'mombarg' (upstream stops with 'Invalid argument for \
                 op_mono_method.' where it dispatches on it: \
                 star/private/kap_support.f90:442-444, \
                 star/private/diffusion_procs.f90:1160-1162)"
            ))),
        }
    }

    /// The control string for this method.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Hu => "hu",
            Self::Mombarg => "mombarg",
        }
    }
}

/// OP monochromatic opacity controls (`&controls`,
/// `controls.defaults:7666-7817`).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct OpMonoControls {
    /// Directory of the OP4STARS `mono` data (`op_mono_data_path`; blank
    /// means `$MESA_OP_MONO_DATA_PATH`).
    pub op_mono_data_path: String,
    /// OP mono cache file (`op_mono_data_cache_filename`; blank means
    /// `$MESA_OP_MONO_DATA_CACHE_FILENAME`).
    pub op_mono_data_cache_filename: String,
    /// `'hu'` or `'mombarg'` (`op_mono_method`, `'hu'` default; stored raw
    /// modulo trailing spaces as in `ctrls_io.f90:1791` and checked at
    /// dispatch per `#1199`).
    pub op_mono_method: String,
    /// Path of `OP_mono_master_grid_MESA_emesh.txt` for `'mombarg'`
    /// (`emesh_data_for_op_mono_path`; blank means
    /// `$MESA_OP_MONO_MASTER_GRID`).
    pub emesh_data_for_op_mono_path: String,
    /// $\log_{10} T$ at and above which OP mono is fully off
    /// (`high_logT_op_mono_full_off`, `-99` default).
    pub high_logt_op_mono_full_off: f64,
    /// $\log_{10} T$ at and below which OP mono is fully on, down to
    /// `low_logT_op_mono_full_on` (`high_logT_op_mono_full_on`, `-99`
    /// default).
    pub high_logt_op_mono_full_on: f64,
    /// $\log_{10} T$ at and below which OP mono is fully off
    /// (`low_logT_op_mono_full_off`, `-99` default).
    pub low_logt_op_mono_full_off: f64,
    /// $\log_{10} T$ at and above which OP mono is fully on
    /// (`low_logT_op_mono_full_on`, `-99` default).
    pub low_logt_op_mono_full_on: f64,
    /// Skip an isotope whose mass fraction is below this
    /// (`op_mono_min_X_to_include`, `1d-20` default).
    pub op_mono_min_x_to_include: f64,
    /// Call `op_mono_alt_get_kap` instead of `op_mono_get_kap`
    /// (`use_op_mono_alt_get_kap`, `.false.` default).
    pub use_op_mono_alt_get_kap: bool,
}

impl Default for OpMonoControls {
    fn default() -> Self {
        // `star/defaults/controls.defaults:7714, 7725, 7735, 7751, 7790-7796,
        // 7806, 7817`.
        Self {
            op_mono_data_path: String::new(),
            op_mono_data_cache_filename: String::new(),
            op_mono_method: String::from("hu"),
            emesh_data_for_op_mono_path: String::new(),
            high_logt_op_mono_full_off: -99.0,
            high_logt_op_mono_full_on: -99.0,
            low_logt_op_mono_full_off: -99.0,
            low_logt_op_mono_full_on: -99.0,
            op_mono_min_x_to_include: 1.0e-20,
            use_op_mono_alt_get_kap: false,
        }
    }
}

impl OpMonoControls {
    /// Parses `op_mono_method` (`'hu'` or `'mombarg'`, ignoring trailing
    /// blanks as Fortran `==` does) at an OP mono dispatch point (`#1199`).
    ///
    /// # Errors
    /// [`StarError::InvalidInput`] when `op_mono_method` is neither `'hu'`
    /// nor `'mombarg'`.
    pub fn method(&self) -> Result<OpMonoMethod, StarError> {
        OpMonoMethod::from_control(&self.op_mono_method)
    }

    /// Whether `op_mono_method` equals `'hu'` (ignoring trailing blanks).
    #[must_use]
    pub fn is_hu(&self) -> bool {
        self.op_mono_method.trim_end_matches(' ') == "hu"
    }

    /// Whether `op_mono_method` equals `'mombarg'` (ignoring trailing blanks).
    #[must_use]
    pub fn is_mombarg(&self) -> bool {
        self.op_mono_method.trim_end_matches(' ') == "mombarg"
    }

    /// Fills blank data paths from the environment, as
    /// `do_before_evolve_loop` does after reading the inlists and before
    /// `extras_controls` (`star/job/run_star_support.f90:407-417`).
    ///
    /// A blank control (Fortran `len_trim == 0`) takes the value of its
    /// environment variable, or stays blank when the variable is unset
    /// (`get_environment_variable` then returns blanks). A relative path is
    /// joined to `case_dir`, the directory upstream runs the case from.
    pub fn resolve_environment_defaults(&mut self, case_dir: &Path) {
        self.resolve_environment_defaults_with(case_dir, |name| {
            std::env::var_os(name)
        });
    }

    /// [`Self::resolve_environment_defaults`] with an explicit environment
    /// lookup.
    pub fn resolve_environment_defaults_with(
        &mut self,
        case_dir: &Path,
        lookup: impl Fn(&str) -> Option<OsString>,
    ) {
        for (dst, var) in [
            (&mut self.op_mono_data_path, ENV_OP_MONO_DATA_PATH),
            (
                &mut self.op_mono_data_cache_filename,
                ENV_OP_MONO_DATA_CACHE_FILENAME,
            ),
            (
                &mut self.emesh_data_for_op_mono_path,
                ENV_OP_MONO_MASTER_GRID,
            ),
        ] {
            if dst.trim_end_matches(' ').is_empty() {
                *dst = lookup(var).map_or_else(String::new, |v| {
                    v.to_string_lossy().into_owned()
                });
            }
            let trimmed = dst.trim_end_matches(' ');
            if !trimmed.is_empty() && Path::new(trimmed).is_relative() {
                *dst = case_dir.join(trimmed).to_string_lossy().into_owned();
            }
        }
    }
}

/// Populates [`OpMonoControls`] from a parsed `&controls` namelist section
/// (`star/private/ctrls_io.f90:1788-1791, 1824-1829`).
///
/// # Errors
/// [`StarError::InvalidInput`] on a type mismatch. An unknown
/// `op_mono_method` string is stored unchecked and rejected only where OP
/// mono dispatches (`#1199`).
pub(crate) fn populate_op_mono_controls(
    ctrl: &SectionControls,
    o: &mut OpMonoControls,
) -> Result<(), StarError> {
    for (dst, key) in [
        (&mut o.op_mono_data_path, "op_mono_data_path"),
        (
            &mut o.op_mono_data_cache_filename,
            "op_mono_data_cache_filename",
        ),
        (
            &mut o.emesh_data_for_op_mono_path,
            "emesh_data_for_op_mono_path",
        ),
    ] {
        ctrl.try_str_into("controls", dst, key)?;
    }
    if let Some(name) = ctrl.try_get_str("controls", "op_mono_method")? {
        o.op_mono_method = name.trim_end_matches(' ').to_string();
    }
    for (dst, key) in [
        (
            &mut o.high_logt_op_mono_full_off,
            "high_logt_op_mono_full_off",
        ),
        (
            &mut o.high_logt_op_mono_full_on,
            "high_logt_op_mono_full_on",
        ),
        (
            &mut o.low_logt_op_mono_full_off,
            "low_logt_op_mono_full_off",
        ),
        (&mut o.low_logt_op_mono_full_on, "low_logt_op_mono_full_on"),
        (&mut o.op_mono_min_x_to_include, "op_mono_min_x_to_include"),
    ] {
        ctrl.try_f64_into("controls", dst, key)?;
    }
    ctrl.try_bool_into(
        "controls",
        &mut o.use_op_mono_alt_get_kap,
        "use_op_mono_alt_get_kap",
    )?;
    Ok(())
}
