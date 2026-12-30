// SPDX-License-Identifier: GPL-3.0-or-later
//! State and layout: structure of arrays, species-major composition,
//! versioned derived data, and the per-zone unknown layout of the Newton
//! system.
//!
//! Conventions (all CGS):
//! - zone `k = 0` is the surface, `k = n_zones - 1` the centre, so captured
//!   frozen-engine states and Jacobians map index for index;
//! - cell quantities (`dm`, `ln_rho`, `ln_t`, composition) are cell
//!   averages; face quantities (`ln_r`, `lum`, `vel`) sit at the outer face
//!   of cell `k`;
//! - logarithms are natural logarithms of the CGS value.
//!
//! Owner in Phase 1: the common core v0 (lane L1); `I0.9` loads captured
//! states into [`State`].

use crate::error::ConfigError;
use crate::micro::{EosOut, KapOut, NeuOut};

/// Mass fractions stored species-major: `data[s * n_zones + k]`.
///
/// Each species is contiguous over zones, so mixing and diffusion (one
/// tridiagonal solve per species) read contiguous memory; burns gather
/// tiles of zones into their own scratch.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SpeciesMajor {
    n_species: usize,
    n_zones: usize,
    data: Vec<f64>,
}

impl SpeciesMajor {
    /// All mass fractions zero.
    #[must_use]
    pub fn zeros(n_species: usize, n_zones: usize) -> Self {
        Self {
            n_species,
            n_zones,
            data: vec![0.0; n_species * n_zones],
        }
    }

    /// Number of species.
    #[must_use]
    pub const fn n_species(&self) -> usize {
        self.n_species
    }

    /// Number of zones.
    #[must_use]
    pub const fn n_zones(&self) -> usize {
        self.n_zones
    }

    /// Mass fraction of species `s` in zone `k` (dimensionless).
    #[must_use]
    pub fn get(&self, s: usize, k: usize) -> f64 {
        self.data[s * self.n_zones + k]
    }

    /// Sets the mass fraction of species `s` in zone `k`.
    pub fn set(&mut self, s: usize, k: usize, value: f64) {
        self.data[s * self.n_zones + k] = value;
    }

    /// Mass fractions of species `s` over all zones (length `n_zones`).
    #[must_use]
    pub fn species(&self, s: usize) -> &[f64] {
        &self.data[s * self.n_zones..(s + 1) * self.n_zones]
    }

    /// Mutable mass fractions of species `s` over all zones.
    pub fn species_mut(&mut self, s: usize) -> &mut [f64] {
        &mut self.data[s * self.n_zones..(s + 1) * self.n_zones]
    }
}

/// The primary state of one star: what is solved for or conserved. No
/// derived quantity lives here.
///
/// Every per-zone vector has length `n_zones`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct State {
    /// Cell masses (g); canonical, so total and exterior masses are
    /// reconstructed with compensated sums rather than differenced.
    pub dm: Vec<f64>,
    /// Natural log of density, ln(g cm^-3), per cell.
    pub ln_rho: Vec<f64>,
    /// Natural log of temperature, ln(K), per cell.
    pub ln_t: Vec<f64>,
    /// Natural log of radius, ln(cm), at the outer face of each cell.
    pub ln_r: Vec<f64>,
    /// Luminosity (erg s^-1) at the outer face of each cell.
    pub lum: Vec<f64>,
    /// Radial velocity (cm s^-1) at the outer face, when hydrodynamics is on.
    pub vel: Option<Vec<f64>>,
    /// Cell-centred radial velocity `u` (cm s^-1) of each cell, when MESA's
    /// `u_flag` hydrodynamics is on (`star/private/hydro_riemann.f90`): a
    /// solved unknown, carried by snapshots, retries and restarts. `None`
    /// otherwise, and never together with [`State::vel`].
    pub u: Option<Vec<f64>>,
    /// Specific angular momentum `j` (cm^2 s^-1) per cell, when rotation is
    /// on: the primary rotation field, conserved by transport and remap;
    /// the angular velocity is derived from it ([`State::omega`]).
    pub j_rot: Option<Vec<f64>>,
    /// Mass fractions, species-major.
    pub x: SpeciesMajor,
    /// Age (s).
    pub age: f64,
    /// Time step to attempt next (s).
    pub dt: f64,
    /// Accepted steps since the start of the run.
    pub model_number: u64,
    /// What lies inside the innermost cell: zero at a true centre, the
    /// core's mass, radius and luminosity when the model has an inert core
    /// cut out.
    pub inner: InnerBoundary,
    /// Per-zone fields owned by components (a lagged convective speed, a
    /// history variable of an extras set), each with the policy by which
    /// the remap carries it. Empty when no component declares one.
    pub fields: Vec<ZoneField>,
}

/// The inner boundary of the model (CGS): mass, radius and luminosity at
/// the inner face of the innermost cell.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct InnerBoundary {
    /// Mass inside the inner face (g).
    pub m: f64,
    /// Radius of the inner face (cm).
    pub r: f64,
    /// Luminosity through the inner face (erg s^-1).
    pub l: f64,
}

/// How the remap carries a per-zone field to a new mesh.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RemapPolicy {
    /// A quantity per unit mass whose integral over mass is conserved
    /// (mass-weighted cell averages: species, specific energy, `j`).
    Conserved,
    /// A cell value that is interpolated, not conserved (a temperature, a
    /// mixing coefficient).
    Intensive,
    /// A value from the previous step used as a lagged term; carried as an
    /// intensive value and recomputed at the next step.
    Lagged,
    /// A non-negative point value at each cell's outer face (entry `k` at
    /// the outer face of cell `k`), from the previous step: a lagged
    /// convective speed. The engine's own remaps copy the face value at or
    /// above each new face (a mass change takes the old face at or above
    /// the new face top, with the radius and luminosity); a component's
    /// remesher may instead interpolate it in mass between the faces (the
    /// star's does, `conv_speed::remap_faces`). The star's time-dependent
    /// convection takes `'Cox'` at the faces a mass change moved, so the
    /// copied value is not read there.
    FacePoint,
}

/// A per-zone field owned by a component.
#[derive(Debug, Clone, PartialEq)]
pub struct ZoneField {
    /// Field name, unique in the state (the `v0.2.0` fields table name for
    /// a MESA counterpart).
    pub name: &'static str,
    /// The component that declares and updates it.
    pub owner: &'static str,
    /// How the remap carries it.
    pub policy: RemapPolicy,
    /// One value per cell (length `n_zones`), in the units the owner
    /// documents.
    pub values: Vec<f64>,
}

impl State {
    /// Number of zones.
    #[must_use]
    pub fn n_zones(&self) -> usize {
        self.dm.len()
    }

    /// Angular velocity (rad s^-1) of cell `k`, derived from
    /// [`State::j_rot`] with the thin-shell specific moment of inertia
    /// `(2/3) r^2` at the cell's outer face; `None` without rotation. The
    /// rotation prototype chooses the cell-averaged moment of inertia.
    #[must_use]
    pub fn omega(&self, k: usize, r: f64) -> Option<f64> {
        self.j_rot.as_ref().map(|j| j[k] / (2.0 / 3.0 * r * r))
    }

    /// The field named `name`, if a component declared it.
    #[must_use]
    pub fn field(&self, name: &str) -> Option<&ZoneField> {
        self.fields.iter().find(|f| f.name == name)
    }

    /// Checks lengths and basic physical validity.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::InvalidState`] when a per-zone vector has the
    /// wrong length, a cell mass is not positive and finite, or the time
    /// step is not positive and finite.
    pub fn validate(&self) -> Result<(), ConfigError> {
        let nz = self.n_zones();
        let bad = |what: &str| Err(ConfigError::InvalidState(what.to_owned()));
        if nz == 0 {
            return bad("no zones");
        }
        for (name, v) in [
            ("ln_rho", &self.ln_rho),
            ("ln_t", &self.ln_t),
            ("ln_r", &self.ln_r),
            ("lum", &self.lum),
        ] {
            if v.len() != nz {
                return bad(&format!(
                    "{name} has length {} for {nz} zones",
                    v.len()
                ));
            }
        }
        for (name, v) in
            [("vel", &self.vel), ("u", &self.u), ("j_rot", &self.j_rot)]
        {
            if v.as_ref().is_some_and(|v| v.len() != nz) {
                return bad(&format!("{name} length differs from {nz} zones"));
            }
        }
        if self.u.is_some() && self.vel.is_some() {
            return bad("u and vel are both set (evolve.f90:328-331)");
        }
        for (i, f) in self.fields.iter().enumerate() {
            if f.values.len() != nz {
                return bad(&format!(
                    "field {} has length {}",
                    f.name,
                    f.values.len()
                ));
            }
            if self.fields[..i].iter().any(|g| g.name == f.name) {
                return bad(&format!("field {} declared twice", f.name));
            }
        }
        let b = self.inner;
        if !([b.m, b.r, b.l].iter().all(|v| v.is_finite())
            && b.m >= 0.0
            && b.r >= 0.0)
        {
            return bad(
                "inner boundary mass or radius is negative or not finite",
            );
        }
        if self.x.n_zones() != nz {
            return bad("composition zone count differs");
        }
        if let Some(k) =
            self.dm.iter().position(|m| !(m.is_finite() && *m > 0.0))
        {
            return bad(&format!("cell mass at zone {k} is not positive"));
        }
        if !(self.dt.is_finite() && self.dt > 0.0) {
            return bad("time step is not positive");
        }
        Ok(())
    }
}

/// Per-zone version stamps of derived data.
///
/// A refresh gives every zone a non-zero stamp. Stamp `0` marks a zone
/// whose derived data no longer matches the state it is handed with: never
/// computed, or invalidated because the state changed outside a refresh
/// (a reset after a rejected or failed try, a split operator, the end of a
/// structure solve). The engine refreshes stale data before any component
/// reads it, so no component sees microphysics of another state. A
/// version-keyed cache (common core) uses the same stamps for lossless
/// reuse; lossy reuse within a tolerance is a separate, budgeted layer.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ZoneVersions(pub Vec<u32>);

impl ZoneVersions {
    /// Marks zone `k` freshly computed: a new non-zero stamp.
    pub fn bump(&mut self, k: usize) {
        let v = self.0[k].wrapping_add(1);
        self.0[k] = if v == 0 { 1 } else { v };
    }

    /// Marks every zone stale.
    pub fn invalidate(&mut self) {
        self.0.fill(0);
    }

    /// Whether every one of `n_zones` zones holds a fresh stamp.
    #[must_use]
    pub fn is_current(&self, n_zones: usize) -> bool {
        self.0.len() == n_zones && self.0.iter().all(|v| *v != 0)
    }
}

/// Derived per-zone data from the shared microphysics providers, with the
/// zone versions they were computed at.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Derived {
    /// Equation of state.
    pub eos: EosOut,
    /// Opacity.
    pub kap: KapOut,
    /// Neutrino losses.
    pub neu: NeuOut,
    /// Version of each zone's inputs when these were computed.
    pub versions: ZoneVersions,
    /// Per zone, a bound on the relative error of data a cache
    /// extrapolated instead of evaluating (dimensionless); `0` or an empty
    /// list means evaluated. Charged to the cache share
    /// ([`Derived::cache_term`]); a refresh of a zone sets it to `0`.
    pub extrapolated: Vec<f64>,
    /// Per zone, the `[ln rho, ln T]` a kept zone's data were evaluated at
    /// (the last Newton iterate, `#2225`); `NaN` for a zone evaluated at
    /// the state it is handed with, and empty when no zone was kept. With
    /// the state's composition these inputs reproduce the data exactly,
    /// which is how a restore rebuilds them ([`crate::engine::KeptZone`]).
    pub kept_inputs: Vec<[f64; 2]>,
    /// Per zone, zone-major (`n_zones * n_species`), the mass fractions a
    /// kept zone's data were evaluated at when a split stage changed its
    /// composition under them (`#2225`); `NaN` in a zone's first entry
    /// when its data match the state's composition, and empty when no
    /// zone has one.
    pub kept_x: Vec<f64>,
    /// Per zone, the part of [`Derived::extrapolated`] charged for that
    /// composition change, `S * sum_i |X_i - X_i^kept|` (dimensionless).
    pub comp_bound: Vec<f64>,
}

impl Derived {
    /// The largest extrapolation bound as a cache error term, or `None`
    /// when every zone was evaluated.
    #[must_use]
    pub fn cache_term(&self) -> Option<crate::budget::EstimatorTerm> {
        let worst = self.extrapolated.iter().fold(0.0, |a, &b| {
            if b.is_nan() || b > a {
                b
            } else {
                a
            }
        });
        (worst > 0.0 || worst.is_nan()).then_some(
            crate::budget::EstimatorTerm {
                source: crate::budget::ErrorSource::Cache,
                value: worst,
            },
        )
    }

    /// Marks every zone stale (see [`ZoneVersions`]).
    pub fn invalidate(&mut self) {
        self.versions.invalidate();
    }

    /// Whether the data are fresh for a state of `n_zones` zones.
    #[must_use]
    pub fn is_current(&self, n_zones: usize) -> bool {
        self.versions.is_current(n_zones)
    }
}

/// Two copies of a value: the accepted one, read-only during a step, and a
/// trial copy that tries write into.
///
/// Accepting a try swaps the two; retrying resets the trial from the
/// accepted copy in place, reusing its allocation.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct DoubleBuffer<T: Clone> {
    current: T,
    trial: T,
}

impl<T: Clone> DoubleBuffer<T> {
    /// Both copies equal to `value`.
    pub fn new(value: T) -> Self {
        Self {
            trial: value.clone(),
            current: value,
        }
    }

    /// The accepted value.
    pub const fn current(&self) -> &T {
        &self.current
    }

    /// Mutable access to the accepted value (e.g. for component-owned
    /// post-step zone fields).
    pub fn current_mut(&mut self) -> &mut T {
        &mut self.current
    }

    /// Both copies at once: the accepted one and the trial.
    pub fn split(&mut self) -> (&T, &mut T) {
        (&self.current, &mut self.trial)
    }

    /// The trial value.
    pub const fn trial(&self) -> &T {
        &self.trial
    }

    /// Resets the trial to the accepted value (start of a try).
    pub fn reset_trial(&mut self) {
        self.trial.clone_from(&self.current);
    }

    /// Accepts the trial: it becomes the current value.
    pub fn accept(&mut self) {
        std::mem::swap(&mut self.current, &mut self.trial);
    }
}

/// A structure unknown.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum StructVar {
    /// [`State::ln_rho`].
    LnRho,
    /// [`State::ln_t`].
    LnT,
    /// [`State::ln_r`].
    LnR,
    /// [`State::lum`].
    Lum,
    /// [`State::vel`].
    Vel,
    /// [`State::u`].
    CellVel,
}

/// A class of per-zone unknown in the global Newton block.
///
/// Each component declares the classes it contributes; the layout is built
/// from the recipe. A structure-only layout, structure plus mesh, and
/// structure plus composition are the same code path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum VarClass {
    /// A structure unknown.
    Structure(StructVar),
    /// The `i`-th unknown of an in-Newton mesh (owned by the mesh
    /// component, not stored in [`State`]).
    Mesh(u8),
    /// Specific angular momentum [`State::j_rot`], when angular-momentum
    /// transport is coupled.
    AngularMomentum,
    /// Mass fraction of species `s`, when composition is coupled.
    Composition(u16),
}

/// Collects the classes the recipe's components contribute.
#[derive(Debug, Clone, Default)]
pub struct LayoutBuilder {
    classes: Vec<VarClass>,
    scales: Vec<(VarClass, f64)>,
}

impl LayoutBuilder {
    /// Adds a class; adding the same class twice is a configuration error.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::InvalidSetting`] for a duplicate class.
    pub fn push(&mut self, class: VarClass) -> Result<(), ConfigError> {
        if self.classes.contains(&class) {
            return Err(ConfigError::InvalidSetting {
                name: "layout",
                value: format!("{class:?} declared twice"),
            });
        }
        self.classes.push(class);
        Ok(())
    }

    /// Sets the residual row scale of a declared class ([`Layout`]).
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::InvalidSetting`] when the class is not
    /// declared or already scaled, or the scale is not positive and finite.
    pub fn scale(
        &mut self,
        class: VarClass,
        s: f64,
    ) -> Result<(), ConfigError> {
        let bad = |value: String| ConfigError::InvalidSetting {
            name: "layout row scale",
            value,
        };
        if !self.classes.contains(&class)
            || self.scales.iter().any(|c| c.0 == class)
        {
            return Err(bad(format!("{class:?} not declared or scaled twice")));
        }
        if !(s.is_finite() && s > 0.0) {
            return Err(bad(format!("{class:?} scale {s}")));
        }
        self.scales.push((class, s));
        Ok(())
    }

    /// Builds the layout in canonical order (structure, mesh, angular
    /// momentum, composition), padded to `block_size(n_vars)`, which the linear
    /// solver supplies.
    #[must_use]
    pub fn build(mut self, block_size: impl Fn(usize) -> usize) -> Layout {
        self.classes.sort_unstable();
        let n_vars = self.classes.len();
        let block = block_size(n_vars).max(n_vars);
        let row_scales = if self.scales.is_empty() {
            Vec::new()
        } else {
            self.classes
                .iter()
                .map(|c| {
                    self.scales.iter().find(|s| s.0 == *c).map_or(1.0, |s| s.1)
                })
                .collect()
        };
        Layout {
            classes: self.classes,
            block,
            row_scales,
        }
    }
}

/// The per-zone unknown layout of the Newton system.
///
/// The unknown vector is zone-major: entry `k * block_size() + i` is
/// unknown `i` of zone `k`. Rows `n_vars()..block_size()` are padding with
/// identity Jacobian rows and zero residual.
///
/// The layout also owns the row scaling of the system: residual row `i` of
/// every zone, and the same row of its Jacobian blocks, is multiplied by
/// [`Layout::row_scale`] after assembly, so contributors write rows in
/// their natural units and one place decides the scaling.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Layout {
    classes: Vec<VarClass>,
    block: usize,
    /// One scale per real unknown row; empty means unscaled.
    row_scales: Vec<f64>,
}

impl Layout {
    /// This layout with residual row `i` of every zone scaled by
    /// `scales[i]` (one per real unknown, positive and finite).
    ///
    /// # Errors
    ///
    /// Returns a message when `scales` has the wrong length or a scale is
    /// not positive and finite.
    pub fn with_row_scales(mut self, scales: Vec<f64>) -> Result<Self, String> {
        if scales.len() != self.n_vars() {
            return Err(format!(
                "{} row scales for {} unknowns",
                scales.len(),
                self.n_vars()
            ));
        }
        if scales.iter().any(|s| !(s.is_finite() && *s > 0.0)) {
            return Err("a row scale is not positive and finite".to_owned());
        }
        self.row_scales = scales;
        Ok(self)
    }

    /// Whether any row is scaled.
    #[must_use]
    pub fn is_scaled(&self) -> bool {
        !self.row_scales.is_empty()
    }

    /// Scale of row `i` of a zone block (`1` for padding and when
    /// unscaled).
    #[must_use]
    pub fn row_scale(&self, i: usize) -> f64 {
        self.row_scales.get(i).copied().unwrap_or(1.0)
    }

    /// The unknown classes, in order.
    #[must_use]
    pub fn classes(&self) -> &[VarClass] {
        &self.classes
    }

    /// Unknowns per zone, without padding.
    #[must_use]
    pub fn n_vars(&self) -> usize {
        self.classes.len()
    }

    /// Unknowns per zone, with padding (the linear-algebra block size).
    #[must_use]
    pub const fn block_size(&self) -> usize {
        self.block
    }

    /// Position of `class` within a zone's block, if present.
    #[must_use]
    pub fn offset(&self, class: VarClass) -> Option<usize> {
        self.classes.iter().position(|c| *c == class)
    }

    /// Copies the state-backed unknowns of `state` into `x` (length
    /// `n_zones * block_size()`). Mesh unknowns and padding are set to zero;
    /// the mesh component initialises its own.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::InvalidState`] when `x` has the wrong length or
    /// the layout names an optional field the state does not have.
    pub fn gather(
        &self,
        state: &State,
        x: &mut [f64],
    ) -> Result<(), ConfigError> {
        let nz = state.n_zones();
        self.check(nz, x.len())?;
        x.fill(0.0);
        for (i, class) in self.classes.iter().enumerate() {
            for k in 0..nz {
                if let Some(v) = Self::read(state, *class, k)? {
                    x[k * self.block + i] = v;
                }
            }
        }
        Ok(())
    }

    /// Writes the state-backed unknowns of `x` back into `state`.
    ///
    /// # Errors
    ///
    /// As for [`Layout::gather`].
    pub fn scatter(
        &self,
        x: &[f64],
        state: &mut State,
    ) -> Result<(), ConfigError> {
        let nz = state.n_zones();
        self.check(nz, x.len())?;
        for (i, class) in self.classes.iter().enumerate() {
            for k in 0..nz {
                let v = x[k * self.block + i];
                let missing =
                    || ConfigError::InvalidState(format!("{class:?} absent"));
                match *class {
                    VarClass::Structure(StructVar::LnRho) => {
                        state.ln_rho[k] = v;
                    }
                    VarClass::Structure(StructVar::LnT) => state.ln_t[k] = v,
                    VarClass::Structure(StructVar::LnR) => state.ln_r[k] = v,
                    VarClass::Structure(StructVar::Lum) => state.lum[k] = v,
                    VarClass::Structure(StructVar::Vel) => {
                        state.vel.as_mut().ok_or_else(missing)?[k] = v;
                    }
                    VarClass::Structure(StructVar::CellVel) => {
                        state.u.as_mut().ok_or_else(missing)?[k] = v;
                    }
                    VarClass::AngularMomentum => {
                        state.j_rot.as_mut().ok_or_else(missing)?[k] = v;
                    }
                    VarClass::Composition(s) => {
                        state.x.set(usize::from(s), k, v);
                    }
                    VarClass::Mesh(_) => {}
                }
            }
        }
        Ok(())
    }

    fn check(&self, nz: usize, len: usize) -> Result<(), ConfigError> {
        if len == nz * self.block {
            Ok(())
        } else {
            Err(ConfigError::InvalidState(format!(
                "unknown vector length {len}, layout needs {}",
                nz * self.block
            )))
        }
    }

    fn read(
        s: &State,
        class: VarClass,
        k: usize,
    ) -> Result<Option<f64>, ConfigError> {
        let missing = || ConfigError::InvalidState(format!("{class:?} absent"));
        Ok(Some(match class {
            VarClass::Structure(StructVar::LnRho) => s.ln_rho[k],
            VarClass::Structure(StructVar::LnT) => s.ln_t[k],
            VarClass::Structure(StructVar::LnR) => s.ln_r[k],
            VarClass::Structure(StructVar::Lum) => s.lum[k],
            VarClass::Structure(StructVar::Vel) => {
                s.vel.as_ref().ok_or_else(missing)?[k]
            }
            VarClass::Structure(StructVar::CellVel) => {
                s.u.as_ref().ok_or_else(missing)?[k]
            }
            VarClass::AngularMomentum => {
                s.j_rot.as_ref().ok_or_else(missing)?[k]
            }
            VarClass::Composition(sp) => s.x.get(usize::from(sp), k),
            VarClass::Mesh(_) => return Ok(None),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::{
        DoubleBuffer, LayoutBuilder, SpeciesMajor, State, StructVar, VarClass,
    };

    fn two_zone_state() -> State {
        let mut x = SpeciesMajor::zeros(2, 2);
        x.species_mut(0).copy_from_slice(&[0.7, 0.6]);
        State {
            dm: vec![1e30, 2e30],
            ln_rho: vec![0.0, 1.0],
            ln_t: vec![15.0, 16.0],
            ln_r: vec![25.0, 24.0],
            lum: vec![3.8e33, 1e33],
            x,
            dt: 3.15e7,
            ..State::default()
        }
    }

    #[test]
    fn layout_orders_classes_canonically_and_round_trips_the_state() {
        let mut b = LayoutBuilder::default();
        b.push(VarClass::Composition(0)).unwrap();
        b.push(VarClass::Structure(StructVar::LnT)).unwrap();
        b.push(VarClass::Structure(StructVar::LnRho)).unwrap();
        assert!(b.push(VarClass::Composition(0)).is_err());
        let layout = b.build(|n| n.next_multiple_of(4));
        assert_eq!(
            layout.offset(VarClass::Structure(StructVar::LnRho)),
            Some(0)
        );
        assert_eq!(layout.offset(VarClass::Composition(0)), Some(2));
        assert_eq!(layout.block_size(), 4);

        let s = two_zone_state();
        s.validate().unwrap();
        let mut x = vec![0.0; 8];
        layout.gather(&s, &mut x).unwrap();
        assert_eq!(x, [0.0, 15.0, 0.7, 0.0, 1.0, 16.0, 0.6, 0.0]);
        let mut t = s.clone();
        t.ln_t = vec![0.0; 2];
        layout.scatter(&x, &mut t).unwrap();
        assert_eq!(t, s);
    }

    #[test]
    fn zone_versions_are_stale_until_refreshed_and_after_invalidation() {
        let mut v = super::ZoneVersions(vec![0, u32::MAX]);
        assert!(!v.is_current(2));
        v.bump(0);
        v.bump(1);
        assert_eq!(v.0, [1, 1], "a stamp never wraps to the stale value");
        assert!(v.is_current(2) && !v.is_current(3));
        v.invalidate();
        assert!(!v.is_current(2));
    }

    #[test]
    fn component_fields_and_the_inner_boundary_are_validated_and_omega_derives_from_j(
    ) {
        let mut s = two_zone_state();
        s.fields.push(super::ZoneField {
            name: "conv_vel_lagged",
            owner: "toy-structure",
            policy: super::RemapPolicy::Lagged,
            values: vec![0.0, 1e3],
        });
        s.validate().unwrap();
        assert_eq!(s.field("conv_vel_lagged").unwrap().values[1], 1e3);
        let mut twice = s.clone();
        twice.fields.push(twice.fields[0].clone());
        assert!(twice.validate().is_err());
        let mut short = s.clone();
        short.fields[0].values.pop();
        assert!(short.validate().is_err());
        let mut core = s.clone();
        core.inner.m = -1.0;
        assert!(core.validate().is_err());
        assert_eq!(s.omega(0, 1.0), None);
        s.j_rot = Some(vec![2.0, 4.0]);
        // j = (2/3) r^2 omega: r = 1, j = 2 gives omega = 3.
        assert_eq!(s.omega(0, 1.0), Some(3.0));
    }

    #[test]
    fn a_cache_term_charges_the_largest_extrapolation_bound_and_a_nan() {
        let mut d = super::Derived::default();
        assert_eq!(d.cache_term(), None);
        d.extrapolated = vec![0.0, 3e-5, 1e-5];
        assert_eq!(d.cache_term().unwrap().value, 3e-5);
        d.extrapolated[2] = f64::NAN;
        assert!(d.cache_term().unwrap().value.is_nan());
    }

    #[test]
    fn layout_row_scales_follow_the_classes_and_reject_bad_scales() {
        let mut b = LayoutBuilder::default();
        b.push(VarClass::Composition(0)).unwrap();
        b.push(VarClass::Structure(StructVar::LnT)).unwrap();
        b.scale(VarClass::Composition(0), 4.0).unwrap();
        assert!(b.scale(VarClass::Composition(0), 2.0).is_err());
        assert!(b.scale(VarClass::Structure(StructVar::LnT), 0.0).is_err());
        assert!(b.scale(VarClass::Structure(StructVar::LnR), 2.0).is_err());
        let l = b.build(|n| n + 1);
        // Canonical order puts structure first: scales (1, 4), padding 1.
        assert!(l.is_scaled());
        assert_eq!(
            (l.row_scale(0), l.row_scale(1), l.row_scale(2)),
            (1.0, 4.0, 1.0)
        );
    }

    #[test]
    fn double_buffer_retry_resets_and_accept_swaps() {
        let mut b = DoubleBuffer::new(1);
        *b.split().1 = 2;
        b.reset_trial();
        assert_eq!(*b.trial(), 1);
        *b.split().1 = 3;
        b.accept();
        assert_eq!(*b.current(), 3);
    }
}
