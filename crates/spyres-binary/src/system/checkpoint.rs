// SPDX-License-Identifier: GPL-3.0-or-later
//! In-memory step snapshots and versioned binary checkpoints for
//! [`BinarySystem`] (infrastructure, no upstream counterpart).

use spyres_star::{StarError, StarModel};

use crate::step::timestep::binary_dt_why_str;
use crate::system::snapshot::{BinaryStepScalars, BinaryStepSnapshot};
use crate::system::system::{BinaryCompanion, BinarySystem};

impl BinarySystem {
    fn snapshot_parts(&self) -> (Option<&StarModel>, BinaryStepScalars) {
        let (comp_star, point_mass_state) = match &self.companion {
            BinaryCompanion::PointMass {
                mass_g,
                m_bh_zero_eq_g,
                is_black_hole,
            } => (None, Some((*mass_g, *m_bh_zero_eq_g, *is_black_hole))),
            BinaryCompanion::Star(s2) => (Some(&**s2), None),
        };
        let scalars = BinaryStepScalars {
            point_mass_state,
            point_mass_i: self.point_mass_i,
            donor_i: self.donor_i,
            ignore_rlof_flag: self.ignore_rlof_flag,
            model_twins_flag: self.model_twins_flag,
            fixed_xfer_fraction: self.fixed_xfer_fraction,
            eq_initial_bh_mass: self.eq_initial_bh_mass,
            donor_irradiation_flux: self.donor.controls.irradiation_flux,
            donor_column_depth_for_irradiation: self
                .donor
                .controls
                .column_depth_for_irradiation,
            t_sync: self.t_sync,
            star_b_m_g: self.star_b_m_g,
            star_b_r_cm: self.star_b_r_cm,
            star_b_omega_avg_surf: self.star_b_omega_avg_surf,
            separation: self.separation,
            period: self.period,
            eccentricity: self.eccentricity,
            angular_momentum_j: self.angular_momentum_j,
            rl: self.rl,
            rl_relative_gap: self.rl_relative_gap,
            mtransfer_rate: self.mtransfer_rate,
            step_mtransfer_rate: self.step_mtransfer_rate,
            jdot: self.jdot,
            binary_age_yr: self.binary_age_yr,
            model_number: self.model_number,
            doing_first_model_of_run: self.doing_first_model_of_run,
            max_timestep_sec: self.max_timestep_sec,
            dt_why_reason: self.dt_why_reason,
            ce_flag: self.ce_flag,
            ce_init: self.ce.ce_init,
            change_factor: self.change_factor,
            using_jdot_mb: self.using_jdot_mb,
            cumulative_j_ext: self.cumulative_j_ext,
            last_mdot: self.last_mdot,
            last_jdot: self.last_jdot,
            last_edot: self.last_edot,
        };
        (comp_star, scalars)
    }

    #[doc(hidden)]
    pub fn capture_snapshot(&self) -> BinaryStepSnapshot {
        let (comp_star, scalars) = self.snapshot_parts();
        BinaryStepSnapshot::capture(&self.donor, comp_star, scalars)
    }

    pub(crate) fn capture_snapshot_into(&self, snap: &mut BinaryStepSnapshot) {
        let (comp_star, scalars) = self.snapshot_parts();
        snap.capture_into(&self.donor, comp_star, scalars);
    }

    pub(crate) fn restore_snapshot(
        &mut self,
        snap: &BinaryStepSnapshot,
    ) -> Result<(), StarError> {
        self.restore_snapshot_inner(snap, true)
    }

    pub(crate) fn restore_snapshot_skip_companion(
        &mut self,
        snap: &BinaryStepSnapshot,
    ) -> Result<(), StarError> {
        self.restore_snapshot_inner(snap, false)
    }

    fn restore_snapshot_inner(
        &mut self,
        snap: &BinaryStepSnapshot,
        restore_companion: bool,
    ) -> Result<(), StarError> {
        if snap.point_mass_i == 0
            && matches!(self.companion, BinaryCompanion::PointMass { .. })
            && snap.companion_state.is_some()
        {
            let Some(restored_box) = self.collapsed_star.take() else {
                return Err(StarError::InvalidInput(String::from(
                    "cannot restore two-star snapshot after point-mass conversion without retained collapsed_star",
                )));
            };
            self.companion = BinaryCompanion::Star(restored_box);
        }
        if self.donor_i != snap.donor_i {
            if let BinaryCompanion::Star(ref mut s2) = self.companion {
                std::mem::swap(&mut self.donor, s2);
            }
        }
        self.point_mass_i = snap.point_mass_i;
        self.donor_i = snap.donor_i;
        self.ignore_rlof_flag = snap.ignore_rlof_flag;
        self.model_twins_flag = snap.model_twins_flag;
        self.fixed_xfer_fraction = snap.fixed_xfer_fraction;
        self.eq_initial_bh_mass = snap.eq_initial_bh_mass;
        let donor_irrad_flux = snap.donor_irradiation_flux;
        let donor_irrad_col_depth = snap.donor_column_depth_for_irradiation;
        self.donor.with_internal_controls_diff(
            "binary_checkpoint:restore_snapshot:irradiation",
            "spyres:binary_checkpoint_restore_snapshot",
            |c| {
                c.irradiation_flux = donor_irrad_flux;
                c.column_depth_for_irradiation = donor_irrad_col_depth;
            },
        );
        self.t_sync = snap.t_sync;
        self.star_b_m_g = snap.star_b_m_g;
        self.star_b_r_cm = snap.star_b_r_cm;
        self.star_b_omega_avg_surf = snap.star_b_omega_avg_surf;
        // `binary_set_current_to_old` (`binary/private/binary_evolve.f90:601-602`):
        // `env` goes back to `env_old`, so a redo's `binary_pick_next_timestep`
        // value does not reach the photo of a step that then terminates.
        self.env_by_star = self.env_old_by_star;
        self.separation = snap.separation;
        self.period = snap.period;
        self.eccentricity = snap.eccentricity;
        self.angular_momentum_j = snap.angular_momentum_j;
        self.rl = snap.rl;
        self.rl_relative_gap = snap.rl_relative_gap;
        self.mtransfer_rate = snap.mtransfer_rate;
        self.step_mtransfer_rate = snap.step_mtransfer_rate;
        self.jdot = snap.jdot;
        self.binary_age_yr = snap.binary_age_yr;
        self.model_number = snap.model_number;
        self.doing_first_model_of_run = snap.doing_first_model_of_run;
        self.max_timestep_sec = snap.max_timestep_sec;
        self.dt_why_reason = snap.dt_why_reason;
        self.dt_why_str_binary = if snap.dt_why_reason == 0 {
            String::new()
        } else {
            String::from(binary_dt_why_str(snap.dt_why_reason))
        };
        self.ce_flag = snap.ce_flag;
        self.ce.ce_init = snap.ce_init;
        self.change_factor = snap.change_factor;
        self.using_jdot_mb = snap.using_jdot_mb;
        self.cumulative_j_ext = snap.cumulative_j_ext;
        self.last_mdot = snap.last_mdot;
        self.last_jdot = snap.last_jdot;
        self.last_edot = snap.last_edot;
        let comp_mut = match &mut self.companion {
            BinaryCompanion::PointMass {
                mass_g,
                m_bh_zero_eq_g,
                is_black_hole,
            } => {
                if let Some((m, meq, bh)) = snap.point_mass_state {
                    *mass_g = m;
                    *m_bh_zero_eq_g = meq;
                    *is_black_hole = bh;
                }
                None
            }
            BinaryCompanion::Star(s2) => restore_companion.then_some(&mut **s2),
        };
        snap.restore_stars(&mut self.donor, comp_mut)?;
        self.refresh_tidal_deformation_hooks(false)?;
        Ok(())
    }

    /// Serializes the full coupled [`BinarySystem`] (both stars, controls,
    /// orbit, and retry-proof counters) into deterministic binary checkpoint bytes.
    ///
    /// # Errors
    /// Returns [`StarError::IoError`] if `serde` binary encoding fails.
    pub fn to_checkpoint_bytes(&self) -> Result<Vec<u8>, StarError> {
        let payload = spyres_utils::bin_codec::to_bytes(self).map_err(|e| {
            StarError::IoError(format!(
                "binary checkpoint serialization failed: {e}"
            ))
        })?;
        Ok(spyres_utils::bin_codec::encode_framed_bytes(
            BINARY_CHECKPOINT_MAGIC,
            BINARY_CHECKPOINT_VERSION,
            spyres_math::numerics_mode().to_wire_tag(),
            &payload,
        ))
    }

    /// Restores a coupled [`BinarySystem`] from serialized binary checkpoint
    /// bytes and reattaches `use_tidal_deformation` hooks without re-normalizing
    /// stored `dq` arrays.
    ///
    /// # Errors
    /// Returns [`StarError::IoError`] if header validation fails,
    /// `numerics_mode` mismatches, or decoding fails.
    pub fn from_checkpoint_bytes(bytes: &[u8]) -> Result<Self, StarError> {
        let (saved_mode, payload) = decode_binary_checkpoint_frame(bytes)?;
        let active_mode = spyres_math::numerics_mode();
        if saved_mode != active_mode {
            return Err(StarError::IoError(format!(
                "binary checkpoint numerics_mode mismatch: checkpoint saved in \
                 \"{saved_mode}\" mode cannot be loaded while active mode is \
                 \"{active_mode}\""
            )));
        }
        let mut sys: Self = spyres_utils::bin_codec::from_bytes(payload)
            .map_err(|e| {
                StarError::IoError(format!(
                    "binary checkpoint decode failed: {e}"
                ))
            })?;
        sys.refresh_tidal_deformation_hooks(false)?;
        Ok(sys)
    }

    /// Writes a binary checkpoint file to `path` on disk.
    ///
    /// # Errors
    /// Returns [`StarError::IoError`] if encoding or writing fails.
    pub fn save_checkpoint(
        &self,
        path: &std::path::Path,
    ) -> Result<(), StarError> {
        let bytes = self.to_checkpoint_bytes()?;
        std::fs::write(path, bytes).map_err(|e| {
            StarError::IoError(format!(
                "failed to write binary checkpoint '{}': {e}",
                path.display()
            ))
        })
    }

    /// Reads and restores a [`BinarySystem`] from a checkpoint file on disk.
    ///
    /// # Errors
    /// Returns [`StarError::IoError`] if reading or decoding fails.
    pub fn load_checkpoint(path: &std::path::Path) -> Result<Self, StarError> {
        let bytes = std::fs::read(path).map_err(|e| {
            StarError::IoError(format!(
                "failed to read binary checkpoint '{}': {e}",
                path.display()
            ))
        })?;
        Self::from_checkpoint_bytes(&bytes)
    }
}

const BINARY_CHECKPOINT_MAGIC: &[u8; 8] = b"FMBINCP1";
// Version 3 adds `init_rl_relative_gap_old`, the `rl_relative_gap_old` that
// upstream's binary photo carries (`binary/private/binary_photos.f90:94-95`);
// Version 4 adds `doing_first_model_of_run` (`b% doing_first_model_of_run`).
// Version 5 adds `model_twins_flag` and `fixed_xfer_fraction`.
// The positional codec cannot read payloads from earlier versions.
const BINARY_CHECKPOINT_VERSION: u32 = 5;

fn decode_binary_checkpoint_frame(
    bytes: &[u8],
) -> Result<(spyres_math::NumericsMode, &[u8]), StarError> {
    let (mode_tag, payload) = spyres_utils::bin_codec::decode_framed_header(
        bytes,
        BINARY_CHECKPOINT_MAGIC,
        BINARY_CHECKPOINT_VERSION,
        "binary checkpoint",
    )
    .map_err(StarError::IoError)?;
    let mode = spyres_math::NumericsMode::from_wire_tag(mode_tag).ok_or_else(
        || {
            StarError::IoError(format!(
                "invalid binary checkpoint numerics_mode tag {mode_tag}"
            ))
        },
    )?;
    Ok((mode, payload))
}
