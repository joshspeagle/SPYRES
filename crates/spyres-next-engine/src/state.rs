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
    /// Angular velocity (rad s^-1) per zone, when rotation is on.
    pub omega: Option<Vec<f64>>,
    /// Mass fractions, species-major.
    pub x: SpeciesMajor,
    /// Age (s).
    pub age: f64,
    /// Time step to attempt next (s).
    pub dt: f64,
    /// Accepted steps since the start of the run.
    pub model_number: u64,
}

impl State {
    /// Number of zones.
    #[must_use]
    pub fn n_zones(&self) -> usize {
        self.dm.len()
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
        for (name, v) in [("vel", &self.vel), ("omega", &self.omega)] {
            if v.as_ref().is_some_and(|v| v.len() != nz) {
                return bad(&format!("{name} length differs from {nz} zones"));
            }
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
/// A zone's stamp is bumped whenever its inputs change; a derived quantity
/// stored with an older stamp is stale and is recomputed (lossless reuse).
/// Lossy reuse within a tolerance is a separate, budgeted cache layer.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ZoneVersions(pub Vec<u32>);

impl ZoneVersions {
    /// Marks zone `k` changed.
    pub fn bump(&mut self, k: usize) {
        self.0[k] = self.0[k].wrapping_add(1);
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
    /// Angular velocity, when angular-momentum transport is coupled.
    Omega,
    /// Mass fraction of species `s`, when composition is coupled.
    Composition(u16),
}

/// Collects the classes the recipe's components contribute.
#[derive(Debug, Clone, Default)]
pub struct LayoutBuilder {
    classes: Vec<VarClass>,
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

    /// Builds the layout in canonical order (structure, mesh, omega,
    /// composition), padded to `block_size(n_vars)`, which the linear
    /// solver supplies.
    #[must_use]
    pub fn build(mut self, block_size: impl Fn(usize) -> usize) -> Layout {
        self.classes.sort_unstable();
        let n_vars = self.classes.len();
        let block = block_size(n_vars).max(n_vars);
        Layout {
            classes: self.classes,
            block,
        }
    }
}

/// The per-zone unknown layout of the Newton system.
///
/// The unknown vector is zone-major: entry `k * block_size() + i` is
/// unknown `i` of zone `k`. Rows `n_vars()..block_size()` are padding with
/// identity Jacobian rows and zero residual.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Layout {
    classes: Vec<VarClass>,
    block: usize,
}

impl Layout {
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
                    VarClass::Omega => {
                        state.omega.as_mut().ok_or_else(missing)?[k] = v;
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
            VarClass::Omega => s.omega.as_ref().ok_or_else(missing)?[k],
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
