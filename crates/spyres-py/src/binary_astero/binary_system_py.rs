// SPDX-License-Identifier: GPL-3.0-or-later
//! `PyO3` wrapper class (`RustBinarySystem`) for [`spyres_binary::BinarySystem`].

use pyo3::prelude::*;
use pyo3::types::PyBytes;
use spyres_binary::{BinaryCompanion, BinarySystem};

use crate::star::star_helpers_py::to_py_err;
use crate::star::star_py::PyStarModel;

/// Python-exposed wrapper around [`spyres_binary::BinarySystem`].
#[pyclass(name = "RustBinarySystem")]
#[derive(Clone)]
pub struct PyBinarySystem {
    /// Inner canonical Rust binary system state.
    pub inner: BinarySystem,
}

#[pymethods]
impl PyBinarySystem {
    /// Creates a coupled binary system with a donor `RustStarModel` and a
    /// point-mass companion.
    #[staticmethod]
    #[pyo3(signature = (
        donor,
        companion_mass_msun,
        initial_period_days,
        eccentricity = 0.0,
        is_black_hole = false,
        initial_bh_spin = 0.0
    ))]
    pub fn new_point_mass(
        donor: &PyStarModel,
        companion_mass_msun: f64,
        initial_period_days: f64,
        eccentricity: f64,
        is_black_hole: bool,
        initial_bh_spin: f64,
    ) -> Self {
        Self {
            inner: BinarySystem::new_point_mass(
                donor.inner.clone(),
                companion_mass_msun,
                initial_period_days,
                eccentricity,
                is_black_hole,
                initial_bh_spin,
            ),
        }
    }

    /// Creates a coupled binary system with two evolved `RustStarModel` stars.
    #[staticmethod]
    #[pyo3(signature = (donor, accretor, initial_period_days, eccentricity = 0.0))]
    pub fn new_two_stars(
        donor: &PyStarModel,
        accretor: &PyStarModel,
        initial_period_days: f64,
        eccentricity: f64,
    ) -> Self {
        Self {
            inner: BinarySystem::new_two_stars(
                donor.inner.clone(),
                accretor.inner.clone(),
                initial_period_days,
                eccentricity,
            ),
        }
    }

    /// Advances the coupled binary system by `dt` (s).
    pub fn step(&mut self, dt: f64) -> (f64, i32) {
        self.inner.step(dt)
    }

    /// Serializes the full `BinarySystem` checkpoint into deterministic binary bytes.
    pub fn to_photo_bytes<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = self.inner.to_checkpoint_bytes().map_err(to_py_err)?;
        Ok(PyBytes::new(py, &bytes))
    }

    /// Restores a [`PyBinarySystem`] from serialized checkpoint bytes.
    #[staticmethod]
    pub fn from_photo_bytes(bytes: &[u8]) -> PyResult<Self> {
        Ok(Self {
            inner: BinarySystem::from_checkpoint_bytes(bytes)
                .map_err(to_py_err)?,
        })
    }

    /// Returns the donor `RustStarModel`.
    #[getter]
    pub fn donor(&self) -> PyStarModel {
        PyStarModel {
            inner: self.inner.donor.clone(),
        }
    }

    /// Returns the secondary `RustStarModel` if the companion is an evolved star.
    #[getter]
    pub fn accretor(&self) -> Option<PyStarModel> {
        match &self.inner.companion {
            BinaryCompanion::PointMass { .. } => None,
            BinaryCompanion::Star(s2) => Some(PyStarModel {
                inner: (**s2).clone(),
            }),
        }
    }

    /// Current donor mass $M_1$ (g).
    #[getter]
    pub fn donor_mass_g(&self) -> f64 {
        self.inner.donor.mstar
    }
    /// Current accretor mass $M_2$ (g).
    #[getter]
    pub fn accretor_mass_g(&self) -> f64 {
        self.inner.accretor_mass_g()
    }
    /// Orbital separation $a$ (cm).
    #[getter]
    pub fn separation(&self) -> f64 {
        self.inner.separation
    }
    /// Orbital period $P$ (s).
    #[getter]
    pub fn period(&self) -> f64 {
        self.inner.period
    }
    /// Orbital eccentricity $e$.
    #[getter]
    pub fn eccentricity(&self) -> f64 {
        self.inner.eccentricity
    }
    /// Orbital angular momentum $J_{\mathrm{orb}}$ ($\mathrm{g\,cm^2\,s^{-1}}$).
    #[getter]
    pub fn angular_momentum_j(&self) -> f64 {
        self.inner.angular_momentum_j
    }
    /// Roche-lobe radii `(rl_donor, rl_accretor)` (cm).
    #[getter]
    pub fn rl(&self) -> (f64, f64) {
        (self.inner.rl[0], self.inner.rl[1])
    }
    /// Periastron relative Roche-lobe gaps `(gap_donor, gap_accretor)`.
    #[getter]
    pub fn rl_relative_gap(&self) -> (f64, f64) {
        (self.inner.rl_relative_gap[0], self.inner.rl_relative_gap[1])
    }
    /// Current mass transfer rate $\dot{M}_{\mathrm{tr}}$ ($\mathrm{g\,s^{-1}}$).
    #[getter]
    pub fn mtransfer_rate(&self) -> f64 {
        self.inner.mtransfer_rate
    }
    /// Current $\dot{J}_{\mathrm{orb}}$ ($\mathrm{g\,cm^2\,s^{-2}}$).
    #[getter]
    pub fn jdot(&self) -> f64 {
        self.inner.jdot
    }
    /// Binary age (yr).
    #[getter]
    pub fn binary_age_yr(&self) -> f64 {
        self.inner.binary_age_yr
    }
    /// Completed step count.
    #[getter]
    pub fn model_number(&self) -> usize {
        self.inner.model_number
    }
    /// Next maximum binary timestep (s).
    #[getter]
    pub fn max_timestep_sec(&self) -> f64 {
        self.inner.max_timestep_sec
    }
    /// Cumulative outer binary retries preserved across rollbacks.
    #[getter]
    pub fn num_retries(&self) -> usize {
        self.inner.counters.num_retries
    }
    /// Cumulative implicit mass-transfer trials preserved across rollbacks.
    #[getter]
    pub fn num_implicit_trials(&self) -> usize {
        self.inner.counters.num_implicit_trials
    }
    /// Cumulative solver `CutDt` restarts preserved across rollbacks.
    #[getter]
    pub fn num_dt_cuts(&self) -> usize {
        self.inner.counters.num_dt_cuts
    }
    /// Cumulative hard-limit retries preserved across rollbacks.
    #[getter]
    pub fn num_hard_limit_retries(&self) -> usize {
        self.inner.counters.num_hard_limit_retries
    }
    /// Apply an audited `CFG-RTW-002` explicit override to a binary control.
    #[pyo3(signature = (namelist, key, value, *, actor, reason, subscript=None))]
    pub fn override_control(
        &mut self,
        namelist: &str,
        key: &str,
        value: &Bound<'_, PyAny>,
        actor: &str,
        reason: &str,
        subscript: Option<&str>,
    ) -> PyResult<()> {
        let pv = crate::star::provenance_py::extract_provenance_value(value)?;
        self.inner
            .override_control(namelist, key, subscript, &pv, actor, reason)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))
    }
    /// Return a read-only list of recorded provenance write events across the
    /// binary controls, donor, and optional accretor.
    pub fn provenance_write_log<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Vec<Bound<'py, pyo3::types::PyDict>>> {
        let logs = spyres_binary::step::session::collect_binary_provenance_logs(
            &self.inner,
        );
        let borrowed: Vec<(&str, &spyres_schema::provenance::ControlWriteLog)> =
            logs.iter()
                .map(|(label, log)| (label.as_str(), log))
                .collect();
        crate::star::provenance_py::logs_to_py_list(py, &borrowed)
    }
    /// Export a deterministic `spyres-run-record/1` JSON string.
    #[pyo3(signature = (stage_id="stage_1"))]
    pub fn run_record_json(&self, stage_id: &str) -> String {
        let logs = spyres_binary::step::session::collect_binary_provenance_logs(
            &self.inner,
        );
        let borrowed: Vec<(&str, &spyres_schema::provenance::ControlWriteLog)> =
            logs.iter()
                .map(|(label, log)| (label.as_str(), log))
                .collect();
        crate::star::provenance_py::build_run_record_json(
            "binary", stage_id, &borrowed,
        )
    }
}

/// Registers `RustBinarySystem` on `spyres._rust`.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyBinarySystem>()?;
    Ok(())
}
