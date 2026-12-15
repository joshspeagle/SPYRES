// SPDX-License-Identifier: GPL-3.0-or-later
//! Builds the MESA 26.4.1 binary photo (`b_<photo>`) from the run state
//! (`binary/private/binary_photos.f90:72-161`).
//!
//! Upstream writes most binary values as a pair `x, x_old`. The `_old`
//! values are the ones `binary_finish_step` copied
//! (`binary/private/binary_evolve.f90:520-567`), which runs on every step
//! whose result is `keep_going` (`run_binary_support.f90:657`) and once at
//! startup (`:1005`). [`BinaryStepValues`] holds one side of each pair: the
//! run keeps the values of its last finish step and pairs them with the
//! current ones when a photo is written. A photo written after a
//! terminating step therefore carries `_old` values from the step before.

use spyres_star::StarError;

use crate::system::photo_mesa::{MesaBinaryPhoto, BINARY_NUM_XTRA_VALS};
use crate::system::system::BinarySystem;

/// `b% ixtra`, `b% xtra` and `b% lxtra`, each of
/// [`BINARY_NUM_XTRA_VALS`] values (`binary/public/binary_data.inc`).
/// Upstream zeroes them at startup (`binary_evolve.f90:175-177`), and only
/// a run's `run_binary_extras.f90` sets them.
#[derive(Debug, Clone, PartialEq)]
pub struct BinaryXtra {
    /// `ixtra(1:30)`.
    pub ixtra: Vec<i32>,
    /// `xtra(1:30)`.
    pub xtra: Vec<f64>,
    /// `lxtra(1:30)`.
    pub lxtra: Vec<bool>,
}

impl Default for BinaryXtra {
    fn default() -> Self {
        Self {
            ixtra: vec![0; BINARY_NUM_XTRA_VALS],
            xtra: vec![0.0; BINARY_NUM_XTRA_VALS],
            lxtra: vec![false; BINARY_NUM_XTRA_VALS],
        }
    }
}

impl BinaryXtra {
    /// Returns `true` when any `ixtra`, `xtra`, or `lxtra` word differs from
    /// zero/`false`.
    #[must_use]
    pub fn is_non_default(&self) -> bool {
        self.ixtra.iter().any(|&v| v != 0)
            || self.xtra.iter().any(|&v| v != 0.0)
            || self.lxtra.iter().any(|&v| v)
    }
}

/// One side of every `x, x_old` pair `binary_photo_write` writes, in the
/// order `binary_finish_step` copies them (`binary_evolve.f90:522-567`).
/// Per-star values are indexed by star number minus one.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct BinaryStepValues {
    /// `model_number`.
    pub model_number: i32,
    /// `binary_age` (yr).
    pub binary_age: f64,
    /// `mtransfer_rate` (g/s).
    pub mtransfer_rate: f64,
    /// `angular_momentum_j` (g cm^2/s).
    pub angular_momentum_j: f64,
    /// `separation` (cm).
    pub separation: f64,
    /// `eccentricity`.
    pub eccentricity: f64,
    /// `env(1:2)`.
    pub env: [f64; 2],
    /// `period` (s).
    pub period: f64,
    /// `rl_relative_gap(1:2)`.
    pub rl_relative_gap: [f64; 2],
    /// `r(1:2)` (cm).
    pub r: [f64; 2],
    /// `rl(1:2)` (cm).
    pub rl: [f64; 2],
    /// `m(1:2)` (g).
    pub m: [f64; 2],
    /// `using_jdot_mb(1:2)`.
    pub using_jdot_mb: [bool; 2],
    /// `max_timestep` (s).
    pub max_timestep: f64,
    /// `change_factor`.
    pub change_factor: f64,
    /// `d_i`, `a_i`, `point_mass_i`.
    pub star_indices: [i32; 3],
    /// `ignore_rlof_flag`.
    pub ignore_rlof_flag: bool,
    /// `model_twins_flag`.
    pub model_twins_flag: bool,
    /// `CE_flag`.
    pub ce_flag: bool,
    /// `CE_init`.
    pub ce_init: bool,
    /// `CE_num1`, `CE_num2`.
    pub ce_num: [i32; 2],
    /// `CE_lambda1`, `CE_lambda2`.
    pub ce_lambda: [f64; 2],
    /// `CE_Ebind1`, `CE_Ebind2` (erg).
    pub ce_ebind: [f64; 2],
    /// `CE_years_detached` (yr).
    pub ce_years_detached: f64,
    /// `dt_why_reason`.
    pub dt_why_reason: i32,
    /// `ixtra`, `xtra`, `lxtra`.
    pub xtra: BinaryXtra,
}

/// The binary history words of the photo (`binary_photos.f90:136-149`),
/// which the run's binary LOGS writer sets when it evaluates the history
/// values (`binary/private/binary_history.f90:136-342`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct BinaryPhotoHistory {
    /// `binary_history_column_spec`, or `None` when it is not associated.
    pub column_spec: Option<Vec<i32>>,
    /// `number_of_binary_history_columns`.
    pub number_of_columns: i32,
    /// `model_number_of_binary_history_values`.
    pub model_number_of_values: i32,
    /// `need_to_set_binary_history_names_etc`.
    pub need_to_set_names_etc: bool,
    /// `binary_history_value_is_integer(1:n)`.
    pub value_is_integer: Vec<bool>,
    /// `binary_history_names(1:n)`.
    pub names: Vec<String>,
}

fn to_i32(v: usize, what: &str) -> Result<i32, StarError> {
    i32::try_from(v).map_err(|_| {
        StarError::InvalidInput(format!(
            "MESA binary photo: {what} {v} does not fit a default integer"
        ))
    })
}

impl BinarySystem {
    /// The current side of each `x, x_old` pair: the values
    /// `binary_finish_step` would copy now (`binary_evolve.f90:522-567`).
    ///
    /// # Errors
    /// Returns [`StarError::InvalidInput`] if a count does not fit a
    /// default integer.
    pub fn binary_step_values(
        &self,
        xtra: BinaryXtra,
    ) -> Result<BinaryStepValues, StarError> {
        let a_i = if self.donor_i == 1 { 2 } else { 1 };
        Ok(BinaryStepValues {
            model_number: to_i32(self.model_number, "model_number")?,
            binary_age: self.binary_age_yr,
            mtransfer_rate: self.mtransfer_rate,
            angular_momentum_j: self.angular_momentum_j,
            separation: self.separation,
            eccentricity: self.eccentricity,
            env: self.env_by_star,
            period: self.period,
            rl_relative_gap: self.rl_relative_gap_by_star(),
            r: self.star_b_r_cm,
            rl: self.rl_by_star(),
            m: self.star_b_m_g,
            using_jdot_mb: self.using_jdot_mb,
            max_timestep: self.max_timestep_sec,
            change_factor: self.change_factor,
            star_indices: [
                to_i32(self.donor_i, "d_i")?,
                a_i,
                to_i32(self.point_mass_i, "point_mass_i")?,
            ],
            ignore_rlof_flag: self.ignore_rlof_flag,
            model_twins_flag: self.model_twins_flag,
            ce_flag: self.ce_flag,
            ce_init: self.ce.ce_init,
            ce_num: [
                to_i32(self.ce.ce_num1, "CE_num1")?,
                to_i32(self.ce.ce_num2, "CE_num2")?,
            ],
            ce_lambda: [self.ce.ce_lambda1, self.ce.ce_lambda2],
            ce_ebind: [self.ce.ce_ebind1, self.ce.ce_ebind2],
            ce_years_detached: self.ce.ce_years_detached,
            dt_why_reason: self.dt_why_reason,
            xtra,
        })
    }

    /// The binary photo `binary_photo_write` writes for this run
    /// (`binary_photos.f90:72-161`), pairing `cur` with `old`, the values of
    /// the last `binary_finish_step`. Writes no `other_binary_photo_write`
    /// records; use [`BinarySystem::mesa_binary_photo_with_extras`] or
    /// [`BinarySystem::mesa_binary_photo_with_other`] to include hook records.
    ///
    /// `b% dt` is never assigned upstream (only `binary_evolve.f90:600`
    /// restores it from `dt_old`, which `:529` copies from it), so it keeps
    /// the zero of the freshly allocated `binary_info`; the photo writes
    /// that zero for both words.
    ///
    /// # Errors
    /// Returns [`StarError::InvalidInput`] if a count does not fit a
    /// default integer.
    pub fn mesa_binary_photo(
        &self,
        cur: &BinaryStepValues,
        old: &BinaryStepValues,
        hist: &BinaryPhotoHistory,
    ) -> Result<MesaBinaryPhoto, StarError> {
        self.mesa_binary_photo_with_other(cur, old, hist, Vec::new())
    }

    /// Builds a [`MesaBinaryPhoto`] including records produced by
    /// [`crate::step::extras::BinaryExtras::other_binary_photo_write`]
    /// (`binary/private/binary_photos.f90:157`).
    ///
    /// # Errors
    /// Returns [`StarError`] if the hook fails or a count does not fit a
    /// default integer.
    pub fn mesa_binary_photo_with_extras(
        &self,
        cur: &BinaryStepValues,
        old: &BinaryStepValues,
        hist: &BinaryPhotoHistory,
        extras: &dyn crate::step::extras::BinaryExtras,
    ) -> Result<MesaBinaryPhoto, StarError> {
        let other_records = extras.other_binary_photo_write(self)?;
        self.mesa_binary_photo_with_other(cur, old, hist, other_records)
    }

    /// Builds a [`MesaBinaryPhoto`] with explicit trailing
    /// `other_binary_photo_write` records (`binary/private/binary_photos.f90:157`).
    ///
    /// # Errors
    /// Returns [`StarError::InvalidInput`] if a count does not fit a
    /// default integer.
    pub fn mesa_binary_photo_with_other(
        &self,
        cur: &BinaryStepValues,
        old: &BinaryStepValues,
        hist: &BinaryPhotoHistory,
        other_photo_records: Vec<Vec<u8>>,
    ) -> Result<MesaBinaryPhoto, StarError> {
        let pair = |a: [f64; 2], b: [f64; 2], i: usize| [a[i], b[i]];
        let mut orbit = Vec::with_capacity(38);
        orbit.extend([cur.mtransfer_rate, old.mtransfer_rate]);
        orbit.extend([cur.angular_momentum_j, old.angular_momentum_j]);
        orbit.extend([cur.separation, old.separation]);
        orbit.extend([cur.eccentricity, old.eccentricity]);
        for i in 0..2 {
            orbit.extend(pair(cur.rl_relative_gap, old.rl_relative_gap, i));
        }
        for i in 0..2 {
            orbit.extend(pair(cur.r, old.r, i));
        }
        for i in 0..2 {
            orbit.extend(pair(cur.rl, old.rl, i));
        }
        for i in 0..2 {
            orbit.extend(pair(cur.m, old.m, i));
        }
        orbit.extend([0.0, 0.0]);
        for i in 0..2 {
            orbit.extend(pair(cur.env, old.env, i));
        }
        orbit.push(self.eq_initial_bh_mass);
        orbit.extend([cur.period, old.period]);
        orbit.extend([cur.max_timestep, old.max_timestep]);
        orbit.extend([cur.change_factor, old.change_factor]);
        orbit.push(self.min_binary_separation);

        let ce = &self.ce;
        let ce_profiles = if cur.ce_init {
            let flat = |v: &[[f64; 4]]| v.iter().flatten().copied().collect();
            Some([
                ce.ce_m.clone(),
                flat(&ce.ce_entropy),
                flat(&ce.ce_u_in),
                flat(&ce.ce_u_out),
                flat(&ce.ce_omega_in),
                flat(&ce.ce_omega_out),
            ])
        } else {
            None
        };
        let cat = |a: &[i32], b: &[i32]| [a, b].concat();
        Ok(MesaBinaryPhoto {
            binary_age: [cur.binary_age, old.binary_age],
            model_number: [cur.model_number, old.model_number],
            orbit,
            using_jdot_mb: [
                cur.using_jdot_mb[0],
                old.using_jdot_mb[0],
                cur.using_jdot_mb[1],
                old.using_jdot_mb[1],
            ],
            star_indices: [
                cur.star_indices[0],
                old.star_indices[0],
                cur.star_indices[1],
                old.star_indices[1],
                cur.star_indices[2],
                old.star_indices[2],
            ],
            ignore_rlof_flag: [cur.ignore_rlof_flag, old.ignore_rlof_flag],
            model_twins_flag: [cur.model_twins_flag, old.model_twins_flag],
            dt_why_reason: [cur.dt_why_reason, old.dt_why_reason],
            // `b% have_star_1/2` are set once from the job controls
            // (`binary/private/run_binary_support.f90:152-160`) and keep
            // their values after `set_point_mass_i` turns a star into a
            // point mass.
            have_star: [true, self.have_star_2()],
            ce_flag: [cur.ce_flag, old.ce_flag],
            ce_init: [cur.ce_init, old.ce_init],
            ce_nz: to_i32(ce.ce_nz, "CE_nz")?,
            ce_initial: [
                ce.ce_initial_radius,
                ce.ce_initial_separation,
                ce.ce_initial_mdonor,
                ce.ce_initial_maccretor,
                ce.ce_initial_age,
                f64::from(to_i32(
                    ce.ce_initial_model_number,
                    "CE_initial_model_number",
                )?),
                ce.ce_b_initial_age,
                f64::from(to_i32(
                    ce.ce_b_initial_model_number,
                    "CE_b_initial_model_number",
                )?),
            ],
            ce_num: [
                cur.ce_num[0],
                old.ce_num[0],
                cur.ce_num[1],
                old.ce_num[1],
            ],
            ce_pairs: [
                cur.ce_lambda[0],
                old.ce_lambda[0],
                cur.ce_lambda[1],
                old.ce_lambda[1],
                cur.ce_ebind[0],
                old.ce_ebind[0],
                cur.ce_ebind[1],
                old.ce_ebind[1],
                cur.ce_years_detached,
                old.ce_years_detached,
            ],
            generations: i32::from(self.generations),
            ixtra: cat(&cur.xtra.ixtra, &old.xtra.ixtra),
            xtra: [cur.xtra.xtra.as_slice(), old.xtra.xtra.as_slice()].concat(),
            lxtra: [cur.xtra.lxtra.as_slice(), old.xtra.lxtra.as_slice()]
                .concat(),
            history_column_spec: hist.column_spec.clone(),
            number_of_history_columns: hist.number_of_columns,
            model_number_of_history_values: hist.model_number_of_values,
            need_to_set_history_names_etc: hist.need_to_set_names_etc,
            history_value_is_integer: hist.value_is_integer.clone(),
            history_names: hist.names.clone(),
            ce_profiles,
            other_photo_records,
        })
    }
}
