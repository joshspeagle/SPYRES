// SPDX-License-Identifier: GPL-3.0-or-later
//! One verified snapshot directory: its manifest, its parsed step dumps,
//! and loaders for each captured solver call.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};

use spyres_next_engine::state::{Layout, State, ZoneField};
use spyres_next_num::BlockTridiagonal;

use crate::error::CaptureError;
use crate::manifest::{Manifest, SnapshotEntry};
use crate::mapping::{self, AuxOutputs, VarMap};
use crate::stepdump::{Names, SolverCall, StepDump};

/// A snapshot directory whose files matched their manifest hashes.
#[derive(Debug, Clone)]
pub struct Capture {
    /// Snapshot directory.
    pub dir: PathBuf,
    /// Its manifest.
    pub manifest: Manifest,
    /// Parsed step dumps by manifest path.
    pub dumps: BTreeMap<String, StepDump>,
}

/// One captured solver call with its manifest entry and solver layout.
#[derive(Debug, Clone, Copy)]
pub struct Snapshot<'a> {
    /// Manifest entry.
    pub entry: &'a SnapshotEntry,
    /// The call's records.
    pub call: &'a SolverCall,
    /// The star's solver layout.
    pub names: &'a Names,
}

impl Capture {
    /// Opens `dir`: reads the manifest, verifies every listed file, then
    /// parses the step dumps.
    ///
    /// # Errors
    ///
    /// Returns any manifest, hash, I/O or parse error; a snapshot whose call
    /// is not in its step dump is [`CaptureError::Missing`].
    pub fn open(dir: &Path) -> Result<Self, CaptureError> {
        let manifest = Manifest::read(dir)?;
        if manifest.zone_order != "surface-first" {
            return Err(CaptureError::Manifest(format!(
                "zone order {:?} is not surface-first",
                manifest.zone_order
            )));
        }
        manifest.verify(dir)?;
        let mut dumps = BTreeMap::new();
        for f in manifest.files.iter().filter(|f| f.role == "stepdump") {
            let path = dir.join(&f.path);
            let file = File::open(&path).map_err(|e| CaptureError::Io {
                path: path.display().to_string(),
                message: e.to_string(),
            })?;
            dumps
                .insert(f.path.clone(), StepDump::parse(BufReader::new(file))?);
        }
        let cap = Self {
            dir: dir.to_path_buf(),
            manifest,
            dumps,
        };
        for s in &cap.manifest.snapshots {
            cap.snapshot(s.star, s.model, s.call)?;
        }
        Ok(cap)
    }

    /// The captured call `(star, model, call)`.
    ///
    /// # Errors
    ///
    /// Returns [`CaptureError::Missing`] when the manifest or the step dump
    /// lacks it.
    pub fn snapshot(
        &self,
        star: usize,
        model: u64,
        call: usize,
    ) -> Result<Snapshot<'_>, CaptureError> {
        let missing = || {
            CaptureError::Missing(format!(
                "star {star} model {model} call {call}"
            ))
        };
        let entry = self
            .manifest
            .snapshot(star, model, call)
            .ok_or_else(missing)?;
        let dump = self.dumps.get(&entry.file).ok_or_else(missing)?;
        let call_rec = dump.call(star, model, call).ok_or_else(missing)?;
        let names = dump.names.get(&star).ok_or_else(missing)?;
        Ok(Snapshot {
            entry,
            call: call_rec,
            names,
        })
    }
}

impl Snapshot<'_> {
    /// The frozen slot map of this star.
    ///
    /// # Errors
    ///
    /// As for [`VarMap::from_names`].
    pub fn var_map(&self) -> Result<VarMap, CaptureError> {
        VarMap::from_names(self.names)
    }

    fn zones(&self) -> Result<&crate::stepdump::ZoneRecords, CaptureError> {
        self.call.zones.as_ref().ok_or_else(|| {
            CaptureError::Missing(format!(
                "per-zone records of model {} call {}",
                self.call.model, self.call.call
            ))
        })
    }

    /// The start-of-solve state, with the manifest's start age.
    ///
    /// # Errors
    ///
    /// Returns [`CaptureError::Missing`] when the call has no per-zone
    /// records or the manifest no start age, otherwise as for
    /// [`mapping::state_from_zones`].
    pub fn state(&self) -> Result<State, CaptureError> {
        let age = self.entry.age_start_s.ok_or_else(|| {
            CaptureError::Missing(format!(
                "start age of model {}",
                self.call.model
            ))
        })?;
        self.state_with_age(age)
    }

    /// The start-of-solve state with a caller-supplied age (s).
    ///
    /// # Errors
    ///
    /// As for [`Snapshot::state`], without the age requirement.
    pub fn state_with_age(&self, age: f64) -> Result<State, CaptureError> {
        mapping::state_from_zones(
            self.names,
            self.zones()?,
            self.call.dt,
            age,
            self.call.model.saturating_sub(1),
        )
    }

    /// The start-of-solve state with `mlt_vc` from `AUX` column 6 attached
    /// in [`State::fields`], using the manifest's start age.
    ///
    /// # Errors
    ///
    /// As for [`Snapshot::state`] and [`mapping::attach_mlt_vc`].
    pub fn state_with_mlt_vc(&self) -> Result<State, CaptureError> {
        let mut state = self.state()?;
        mapping::attach_mlt_vc(&mut state, self.zones()?)?;
        Ok(state)
    }

    /// The start-of-solve state with `mlt_vc` from `AUX` column 6 attached
    /// in [`State::fields`], using a caller-supplied age (s).
    ///
    /// # Errors
    ///
    /// As for [`Snapshot::state_with_age`] and [`mapping::attach_mlt_vc`].
    pub fn state_with_mlt_vc_and_age(
        &self,
        age: f64,
    ) -> Result<State, CaptureError> {
        let mut state = self.state_with_age(age)?;
        mapping::attach_mlt_vc(&mut state, self.zones()?)?;
        Ok(state)
    }

    /// The start-of-solve state, failing loudly when the frozen step dump
    /// did not emit `j_rot`.
    ///
    /// # Errors
    ///
    /// As for [`Snapshot::state`] and [`mapping::require_j_rot`].
    pub fn state_with_rotation(&self) -> Result<State, CaptureError> {
        let state = self.state()?;
        mapping::require_j_rot(&state)?;
        Ok(state)
    }

    /// The start-of-solve state with a caller-supplied age (s), failing
    /// loudly when the frozen step dump did not emit `j_rot`.
    ///
    /// # Errors
    ///
    /// As for [`Snapshot::state_with_age`] and [`mapping::require_j_rot`].
    pub fn state_with_rotation_and_age(
        &self,
        age: f64,
    ) -> Result<State, CaptureError> {
        let state = self.state_with_age(age)?;
        mapping::require_j_rot(&state)?;
        Ok(state)
    }

    /// The lagged convective velocity field `mlt_vc` (cm s^-1) from `AUX`
    /// column 6.
    ///
    /// # Errors
    ///
    /// Returns [`CaptureError::Missing`] without per-zone records, or
    /// [`CaptureError::Shape`] when `AUX` is malformed.
    pub fn mlt_vc_field(&self) -> Result<ZoneField, CaptureError> {
        mapping::mlt_vc_field(self.zones()?)
    }

    /// Microphysics outputs at the call.
    ///
    /// # Errors
    ///
    /// Returns [`CaptureError::Missing`] without per-zone records.
    pub fn aux(&self) -> Result<AuxOutputs, CaptureError> {
        Ok(AuxOutputs::from_zones(self.zones()?))
    }

    /// The layout of the frozen system, padded by `block_size`.
    ///
    /// # Errors
    ///
    /// As for [`VarMap::layout`].
    pub fn layout(
        &self,
        block_size: impl Fn(usize) -> usize,
    ) -> Result<Layout, CaptureError> {
        self.var_map()?.layout(block_size)
    }

    /// The residuals at the call (before the first linear solve) in
    /// `layout`'s order.
    ///
    /// # Errors
    ///
    /// As for [`mapping::residual`], or [`CaptureError::Missing`].
    pub fn residual(&self, layout: &Layout) -> Result<Vec<f64>, CaptureError> {
        mapping::residual(&self.var_map()?, layout, self.zones()?)
    }

    /// The Jacobian of iteration `iter` in `layout`'s order.
    ///
    /// # Errors
    ///
    /// Returns [`CaptureError::Missing`] when that iteration has no complete
    /// Jacobian, otherwise as for [`mapping::block_tridiagonal`].
    pub fn jacobian(
        &self,
        layout: &Layout,
        iter: usize,
    ) -> Result<BlockTridiagonal, CaptureError> {
        let jac = self
            .call
            .iteration(iter)
            .and_then(|it| it.jacobian.as_ref())
            .ok_or_else(|| {
                CaptureError::Missing(format!(
                    "Jacobian of model {} call {} iteration {iter}",
                    self.call.model, self.call.call
                ))
            })?;
        mapping::block_tridiagonal(
            &self.var_map()?,
            layout,
            jac,
            self.zones()?.nz,
        )
    }
}
