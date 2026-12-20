// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA 26.4.1 binary photo file layout (`b_<photo>`): every record
//! `binary_photo_write` writes (`binary/private/binary_photos.f90:72-161`).
//!
//! [`MesaBinaryPhoto`] holds the file's contents in upstream order and
//! types; [`MesaBinaryPhoto::encode`] and [`MesaBinaryPhoto::decode`]
//! convert to and from the Fortran unformatted sequential bytes. Values that
//! upstream writes as a pair `x, x_old` are stored as `[x, x_old]`; values
//! written per star as `x(1), x_old(1), x(2), x_old(2)` are stored in that
//! order.

use spyres_star::StarError;
use spyres_utils::fortran_unformatted::{RecordReader, RecordWriter};

/// `star_def_version`, the binary photo's first record
/// (`star_data/public/star_data_def.inc:4`).
pub const STAR_DEF_VERSION: i32 = 17;
/// `binary_num_xtra_vals` (`binary/public/binary_def.f90:35`).
pub const BINARY_NUM_XTRA_VALS: usize = 30;
/// `maxlen_binary_history_column_name`, the length of each history name
/// record.
pub const MAXLEN_BINARY_HISTORY_COLUMN_NAME: usize = 80;

/// The 38 `real(dp)` values from `mtransfer_rate` to
/// `min_binary_separation` (`binary_photos.f90:90-110`), in upstream order.
pub const ORBIT_REAL_NAMES: [&str; 38] = [
    "mtransfer_rate",
    "mtransfer_rate_old",
    "angular_momentum_j",
    "angular_momentum_j_old",
    "separation",
    "separation_old",
    "eccentricity",
    "eccentricity_old",
    "rl_relative_gap(1)",
    "rl_relative_gap_old(1)",
    "rl_relative_gap(2)",
    "rl_relative_gap_old(2)",
    "r(1)",
    "r_old(1)",
    "r(2)",
    "r_old(2)",
    "rl(1)",
    "rl_old(1)",
    "rl(2)",
    "rl_old(2)",
    "m(1)",
    "m_old(1)",
    "m(2)",
    "m_old(2)",
    "dt",
    "dt_old",
    "env(1)",
    "env_old(1)",
    "env(2)",
    "env_old(2)",
    "eq_initial_bh_mass",
    "period",
    "period_old",
    "max_timestep",
    "max_timestep_old",
    "change_factor",
    "change_factor_old",
    "min_binary_separation",
];

/// The 8 `real(dp)` common-envelope onset values (`binary_photos.f90:121-123`).
pub const CE_INITIAL_NAMES: [&str; 8] = [
    "CE_initial_radius",
    "CE_initial_separation",
    "CE_initial_Mdonor",
    "CE_initial_Maccretor",
    "CE_initial_age",
    "CE_initial_model_number",
    "CE_b_initial_age",
    "CE_b_initial_model_number",
];

/// The 10 `real(dp)` common-envelope pairs (`binary_photos.f90:126-130`).
pub const CE_PAIR_NAMES: [&str; 10] = [
    "CE_lambda1",
    "CE_lambda1_old",
    "CE_lambda2",
    "CE_lambda2_old",
    "CE_Ebind1",
    "CE_Ebind1_old",
    "CE_Ebind2",
    "CE_Ebind2_old",
    "CE_years_detached",
    "CE_years_detached_old",
];

/// One MESA 26.4.1 binary photo (`binary_photos.f90:72-161`).
#[derive(Debug, Clone, PartialEq, Default)]
#[allow(clippy::struct_excessive_bools)]
pub struct MesaBinaryPhoto {
    /// `binary_age, binary_age_old`.
    pub binary_age: [f64; 2],
    /// `model_number, model_number_old`.
    pub model_number: [i32; 2],
    /// The 38 values of [`ORBIT_REAL_NAMES`].
    pub orbit: Vec<f64>,
    /// `using_jdot_mb(1), using_jdot_mb_old(1), using_jdot_mb(2),
    /// using_jdot_mb_old(2)`.
    pub using_jdot_mb: [bool; 4],
    /// `d_i, d_i_old, a_i, a_i_old, point_mass_i, point_mass_i_old`.
    pub star_indices: [i32; 6],
    /// `ignore_rlof_flag, ignore_rlof_flag_old`.
    pub ignore_rlof_flag: [bool; 2],
    /// `model_twins_flag, model_twins_flag_old`.
    pub model_twins_flag: [bool; 2],
    /// `dt_why_reason, dt_why_reason_old`.
    pub dt_why_reason: [i32; 2],
    /// `have_star_1, have_star_2`.
    pub have_star: [bool; 2],
    /// `CE_flag, CE_flag_old`.
    pub ce_flag: [bool; 2],
    /// `CE_init, CE_init_old`.
    pub ce_init: [bool; 2],
    /// `CE_nz`.
    pub ce_nz: i32,
    /// The 8 values of [`CE_INITIAL_NAMES`].
    pub ce_initial: [f64; 8],
    /// `CE_num1, CE_num1_old, CE_num2, CE_num2_old`.
    pub ce_num: [i32; 4],
    /// The 10 values of [`CE_PAIR_NAMES`].
    pub ce_pairs: [f64; 10],
    /// `generations`.
    pub generations: i32,
    /// `ixtra(:), ixtra_old(:)`.
    pub ixtra: Vec<i32>,
    /// `xtra(:), xtra_old(:)`.
    pub xtra: Vec<f64>,
    /// `lxtra(:), lxtra_old(:)`.
    pub lxtra: Vec<bool>,
    /// `binary_history_column_spec`, or `None` when it is not associated.
    pub history_column_spec: Option<Vec<i32>>,
    /// `number_of_binary_history_columns`.
    pub number_of_history_columns: i32,
    /// `model_number_of_binary_history_values`.
    pub model_number_of_history_values: i32,
    /// `need_to_set_binary_history_names_etc`.
    pub need_to_set_history_names_etc: bool,
    /// `binary_history_value_is_integer(1:n)`.
    pub history_value_is_integer: Vec<bool>,
    /// `binary_history_names(1:n)`.
    pub history_names: Vec<String>,
    /// `CE_m(:), CE_entropy(:), CE_U_in(:), CE_U_out(:), CE_Omega_in(:),
    /// CE_Omega_out(:)`, written when `CE_init` is set (`:152-155`).
    pub ce_profiles: Option<[Vec<f64>; 6]>,
    /// Raw bodies of the records the `other_binary_photo_write` hook wrote.
    pub other_photo_records: Vec<Vec<u8>>,
}

impl MesaBinaryPhoto {
    /// Writes the photo bytes exactly as `binary_photo_write` does.
    ///
    /// # Errors
    /// Returns [`StarError::InvalidInput`] if an array length disagrees with
    /// the upstream sizes, if the history arrays disagree with
    /// `number_of_history_columns`, or if the presence of the CE profiles
    /// disagrees with `CE_init`.
    pub fn encode(&self) -> Result<Vec<u8>, StarError> {
        self.check_lengths()?;
        let mut w = RecordWriter::new();
        w.int(STAR_DEF_VERSION).end_record();
        w.reals(&self.binary_age)
            .ints(&self.model_number)
            .reals(&self.orbit)
            .logicals(&self.using_jdot_mb)
            .ints(&self.star_indices)
            .logicals(&self.ignore_rlof_flag)
            .logicals(&self.model_twins_flag)
            .ints(&self.dt_why_reason)
            .logicals(&self.have_star)
            .logicals(&self.ce_flag)
            .logicals(&self.ce_init)
            .int(self.ce_nz)
            .reals(&self.ce_initial)
            .ints(&self.ce_num)
            .reals(&self.ce_pairs)
            .int(self.generations)
            .ints(&self.ixtra)
            .reals(&self.xtra)
            .logicals(&self.lxtra)
            .end_record();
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
                w.chars(name, MAXLEN_BINARY_HISTORY_COLUMN_NAME)
                    .end_record();
            }
        }
        if let Some(profiles) = &self.ce_profiles {
            for a in profiles {
                w.reals(a);
            }
            w.end_record();
        }
        for rec in &self.other_photo_records {
            w.raw(rec).end_record();
        }
        Ok(w.finish())
    }

    /// Reads binary photo bytes in `binary_photo_write` order.
    ///
    /// The CE profile record is read when `CE_init` is set, the condition
    /// under which upstream writes it; records after it are kept as
    /// [`MesaBinaryPhoto::other_photo_records`].
    ///
    /// # Errors
    /// Returns [`StarError::IoError`] on a version mismatch, a malformed
    /// record, a record read short or long, or a CE profile record whose
    /// length is not a multiple of 6 values.
    pub fn decode(bytes: &[u8]) -> Result<Self, StarError> {
        decode_inner(bytes)
            .map_err(|e| StarError::IoError(format!("MESA binary photo: {e}")))
    }

    fn check_lengths(&self) -> Result<(), StarError> {
        let n2 = 2 * BINARY_NUM_XTRA_VALS;
        let nh = usize::try_from(self.number_of_history_columns).unwrap_or(0);
        if self.orbit.len() != ORBIT_REAL_NAMES.len() {
            return Err(StarError::InvalidInput(format!(
                "MESA binary photo: orbit holds {} values, expected {}",
                self.orbit.len(),
                ORBIT_REAL_NAMES.len()
            )));
        }
        if self.ixtra.len() != n2
            || self.xtra.len() != n2
            || self.lxtra.len() != n2
        {
            return Err(StarError::InvalidInput(format!(
                "MESA binary photo: ixtra/xtra/lxtra must hold {n2} values"
            )));
        }
        if nh > 0
            && (self.history_value_is_integer.len() != nh
                || self.history_names.len() != nh)
        {
            return Err(StarError::InvalidInput(format!(
                "MESA binary photo: {nh} history columns but {} integer \
                 flags and {} names",
                self.history_value_is_integer.len(),
                self.history_names.len()
            )));
        }
        if self.ce_init[0] != self.ce_profiles.is_some() {
            return Err(StarError::InvalidInput(
                "MESA binary photo: CE profiles present iff CE_init"
                    .to_string(),
            ));
        }
        if let Some(p) = &self.ce_profiles {
            if p.iter().any(|a| a.len() != p[0].len()) {
                return Err(StarError::InvalidInput(
                    "MESA binary photo: CE profiles differ in length"
                        .to_string(),
                ));
            }
        }
        Ok(())
    }
}

fn len_i32(n: usize) -> Result<i32, StarError> {
    i32::try_from(n).map_err(|_| {
        StarError::InvalidInput(format!("MESA binary photo: length {n} > 2^31"))
    })
}

fn arr<const N: usize, T: Copy + Default>(v: &[T]) -> [T; N] {
    let mut out = [T::default(); N];
    out.copy_from_slice(v);
    out
}

fn decode_inner(bytes: &[u8]) -> Result<MesaBinaryPhoto, String> {
    let mut r = RecordReader::new(bytes);
    let version = r.next_record()?.int()?;
    r.end_record()?;
    if version != STAR_DEF_VERSION {
        return Err(format!(
            "star_def_version {version}, expected {STAR_DEF_VERSION}"
        ));
    }
    let n2 = 2 * BINARY_NUM_XTRA_VALS;
    let mut p = MesaBinaryPhoto::default();
    r.next_record()?;
    p.binary_age = arr(&r.reals(2)?);
    p.model_number = arr(&r.ints(2)?);
    p.orbit = r.reals(ORBIT_REAL_NAMES.len())?;
    p.using_jdot_mb = arr(&r.logicals(4)?);
    p.star_indices = arr(&r.ints(6)?);
    p.ignore_rlof_flag = arr(&r.logicals(2)?);
    p.model_twins_flag = arr(&r.logicals(2)?);
    p.dt_why_reason = arr(&r.ints(2)?);
    p.have_star = arr(&r.logicals(2)?);
    p.ce_flag = arr(&r.logicals(2)?);
    p.ce_init = arr(&r.logicals(2)?);
    p.ce_nz = r.int()?;
    p.ce_initial = arr(&r.reals(8)?);
    p.ce_num = arr(&r.ints(4)?);
    p.ce_pairs = arr(&r.reals(10)?);
    p.generations = r.int()?;
    p.ixtra = r.ints(n2)?;
    p.xtra = r.reals(n2)?;
    p.lxtra = r.logicals(n2)?;
    r.end_record()?;
    let len_spec = r.next_record()?.int()?;
    r.end_record()?;
    let len_spec = usize::try_from(len_spec)
        .map_err(|_| format!("negative len_history_col_spec {len_spec}"))?;
    if len_spec > 0 {
        p.history_column_spec = Some(r.next_record()?.ints(len_spec)?);
        r.end_record()?;
    }
    r.next_record()?;
    p.number_of_history_columns = r.int()?;
    p.model_number_of_history_values = r.int()?;
    p.need_to_set_history_names_etc = r.logical()?;
    r.end_record()?;
    let nh = usize::try_from(p.number_of_history_columns).map_err(|_| {
        format!(
            "negative history column count {}",
            p.number_of_history_columns
        )
    })?;
    if nh > 0 {
        p.history_value_is_integer = r.next_record()?.logicals(nh)?;
        r.end_record()?;
        for _ in 0..nh {
            p.history_names.push(
                r.next_record()?.chars(MAXLEN_BINARY_HISTORY_COLUMN_NAME)?,
            );
            r.end_record()?;
        }
    }
    if p.ce_init[0] {
        r.next_record()?;
        let len = r.record_len();
        if !len.is_multiple_of(48) {
            return Err(format!("CE profile record of {len} bytes"));
        }
        let n = len / 48;
        let mut profiles: [Vec<f64>; 6] = Default::default();
        for a in &mut profiles {
            *a = r.reals(n)?;
        }
        r.end_record()?;
        p.ce_profiles = Some(profiles);
    }
    while !r.at_end() {
        r.next_record()?;
        p.other_photo_records.push(r.raw_record().to_vec());
    }
    Ok(p)
}

#[cfg(test)]
mod tests {
    use super::*;

    const JDOT_GR_CHECK_B_X050: &[u8] = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/mesa_26_4_1_photos/jdot_gr_check_b_x050"
    ));

    /// `photos/b_x050` that MESA 26.4.1 wrote for `binary/jdot_gr_check`
    /// (mesa-overlay run 48614359910): decoded, re-encoded, and compared
    /// byte for byte.
    #[test]
    fn mesa_binary_photo_decodes_and_reencodes_byte_for_byte() {
        let p = MesaBinaryPhoto::decode(JDOT_GR_CHECK_B_X050).unwrap();
        assert_eq!(p.model_number[0], 50);
        assert_eq!(p.generations, 0);
        assert_eq!(p.number_of_history_columns, 32);
        assert_eq!(p.history_names[0], "model_number");
        assert!(p.ce_profiles.is_none());
        assert_eq!(p.other_photo_records.len(), 0);
        assert_eq!(p.encode().unwrap(), JDOT_GR_CHECK_B_X050);
    }
}
