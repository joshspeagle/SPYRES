// SPDX-License-Identifier: GPL-3.0-or-later
//! The mesh component (prototype `P-MESH`).
//!
//! Three arms share this interface: remesh on demand (plan and remap only
//! when a mesh-function defect exceeds its threshold), a mesh that moves
//! between steps, and mesh equations inside the Newton solve (declared
//! through [`RowContributor`]).

use spyres_next_num::{CostCounters, MathPolicy};

use crate::assembly::RowContributor;
use crate::budget::{ErrorBudget, ErrorSource, EstimatorTerm};
use crate::error::EngineError;
use crate::recipe::Component;
use crate::state::{Layout, RemapPolicy, State};

/// A new mesh: target cell masses, surface first.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct MeshPlan {
    /// Cell masses of the new mesh (g); they sum to the old total mass.
    pub dm: Vec<f64>,
}

/// A mesh strategy (prototype `P-MESH`: `RemeshOnDemand`,
/// `MovingBetweenSteps`, `InNewton`).
///
/// Contract: `remap` conserves total mass, the mass of every species,
/// total internal energy and total angular momentum to round-off, and is
/// monotone (no new extrema in conserved cell averages). It writes every
/// field of the state. A cell remap cannot also conserve total energy: moving
/// mass changes the gravitational energy at second order in the cell size.
/// `remap` therefore returns the change of total energy, relative to a
/// scale the component documents, as its error estimate
/// ([`crate::budget::ErrorSource::Remap`]); the engine charges it to the
/// remap share in every try of that step, so a component that remaps
/// declares `Remap` among its error sources. `estimate` reports the
/// spatial truncation error of the last step
/// ([`crate::budget::ErrorSource::Mesh`]). The remap term is fixed for the
/// step, so shortening the step cannot reduce it: the mesh plans within its
/// share (`P-MESH`).
pub trait Mesh<P: MathPolicy>: Component + RowContributor<P> {
    /// Decides before a step whether to remesh, and to what.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] when no valid mesh can be planned.
    fn plan(
        &mut self,
        state: &State,
        budget: &ErrorBudget,
    ) -> Result<Option<MeshPlan>, EngineError>;

    /// Remaps `from` onto `plan`, writing the result into `to`, and returns
    /// the remap error estimate (the relative change of total energy,
    /// source [`crate::budget::ErrorSource::Remap`]).
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] when the remap fails (for example an EOS
    /// inversion for temperature).
    fn remap(
        &mut self,
        plan: &MeshPlan,
        from: &State,
        to: &mut State,
        work: &mut CostCounters,
    ) -> Result<EstimatorTerm, EngineError>;

    /// Spatial truncation estimate of the last step.
    fn estimate(&self) -> EstimatorTerm;

    /// Whether the most recent [`Mesh::remap`] call chose to defer the remesh
    /// and left `to` unused (the engine must then keep `current` and skip
    /// carrying past states and refreshing caches). Default: `false`.
    fn last_remap_deferred(&self) -> bool {
        false
    }

    /// Whether [`Mesh::remap`] carries the cell velocity [`State::u`]
    /// (`u_flag`); the engine refuses a remesh of a state with `u` by any
    /// mesh that does not (`#2225`). The default is `false`.
    fn carries_cell_velocity(&self) -> bool {
        false
    }

    /// Changes the star's mass by `dm` (g; negative for a loss) at a fixed
    /// zone count, for a [`crate::split::SplitOp::MassChange`] stage;
    /// `rate` says what gained material carries. Returns the operator's
    /// error estimate (source [`crate::budget::ErrorSource::Remap`]).
    ///
    /// The default is [`redistribute_mass`], which works for any gain and
    /// any loss smaller than the star's mass.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] when the change cannot be made (see
    /// [`redistribute_mass`]).
    fn change_mass(
        &mut self,
        state: &mut State,
        dm: f64,
        rate: &MassRate,
        _work: &mut CostCounters,
    ) -> Result<EstimatorTerm, EngineError> {
        redistribute_mass(state, dm, rate)
    }

    /// The mass-change rate the mesh's own wind or accretion model sets for
    /// `state`, used by a [`crate::split::SplitOp::MassChange`] stage when
    /// no external rate is set ([`crate::Engine::set_mass_rate`]). The
    /// default is none.
    fn mass_rate(&self, _state: &State) -> Option<MassRate> {
        None
    }

    /// Where each cell's material came from in the last
    /// [`Mesh::change_mass`] ([`MassMap`]), taken once by the engine into
    /// [`crate::products::StepProducts::mass_map`]. The default is none.
    fn take_mass_map(&mut self) -> Option<MassMap> {
        None
    }

    /// Carries an unknown vector of the old mesh (`from`, in the layout's
    /// order) onto `plan`, for the predictor's history
    /// ([`crate::time::Integrator::predict`]). `Ok(None)`, the default,
    /// drops the history; an error means the vector, the plan and the
    /// mesh's last remap do not belong together, and stops the run.
    ///
    /// # Errors
    /// An inconsistency between `from`, `layout`, `plan` and the last
    /// [`Mesh::remap`].
    fn remap_vector(
        &self,
        _plan: &MeshPlan,
        _layout: &Layout,
        _from: &[f64],
    ) -> Result<Option<Vec<f64>>, EngineError> {
        Ok(None)
    }

    /// After [`Mesh::remap`]: carries old-mesh mass fractions `x` through
    /// the same reconstruction as the state's composition, for an
    /// operator's own stored composition (`#2226`); `None`, the default,
    /// when the mesh cannot.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] when the reconstruction fails.
    fn remap_composition(
        &self,
        _plan: &MeshPlan,
        _x: &crate::state::SpeciesMajor,
    ) -> Result<Option<crate::state::SpeciesMajor>, EngineError> {
        Ok(None)
    }

    /// After [`Mesh::remap`]: for each cell of the new mesh, the old cell
    /// whose `ln rho`, `ln T` and composition it holds bit for bit, if
    /// any. The engine moves that cell's microphysics to its new index
    /// instead of evaluating them again, after checking the bits
    /// ([`crate::RemeshRefresh`]). `None`, the default, refreshes every
    /// cell.
    fn moved_cells(&self) -> Option<Vec<Option<usize>>> {
        None
    }
}

/// A mass-change rate with what the gained material carries.
#[derive(Debug, Clone, PartialEq)]
pub struct MassRate {
    /// Rate of change of the star's mass (g s^-1): positive for accretion,
    /// negative for a wind.
    pub mdot: f64,
    /// Mass fractions of accreted material, in composition order; they sum
    /// to one. Unused for a loss.
    pub accreted_x: Vec<f64>,
    /// Specific angular momentum of accreted material (cm^2 s^-1), used when
    /// the state carries rotation. Unused for a loss.
    pub accreted_j: f64,
}

impl MassRate {
    /// Checks the rate against a state of `n_species` species.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::Component`] when the rate or the accreted
    /// specific angular momentum is not finite, or the accreted composition
    /// has the wrong length, a negative or non-finite fraction, or does not
    /// sum to one within `1e-10`.
    pub fn validate(&self, n_species: usize) -> Result<(), EngineError> {
        let bad = |message: String| EngineError::Component {
            component: "mass-change",
            message,
        };
        if !self.mdot.is_finite() || !self.accreted_j.is_finite() {
            return Err(bad("rate or accreted j is not finite".to_owned()));
        }
        if self.accreted_x.len() != n_species {
            return Err(bad(format!(
                "{} accreted fractions for {n_species} species",
                self.accreted_x.len()
            )));
        }
        if self.accreted_x.iter().any(|x| !x.is_finite() || *x < 0.0) {
            return Err(bad("an accreted fraction is negative".to_owned()));
        }
        let sum: f64 = self.accreted_x.iter().sum();
        if (sum - 1.0).abs() > 1e-10 {
            return Err(bad(format!("accreted fractions sum to {sum}")));
        }
        Ok(())
    }
}

/// Fewest outer cells the mass change redistributes.
pub const MASS_CHANGE_MIN_CELLS: usize = 4;

/// The outer region grows inward until its mass changes by a factor
/// within `[1 / MASS_CHANGE_MAX_FACTOR, MASS_CHANGE_MAX_FACTOR]`.
pub const MASS_CHANGE_MAX_FACTOR: f64 = 1.5;

/// One piece of the old material column of the outer region: its mass (g)
/// and the old cell it comes from (`None` for accreted material).
#[derive(Debug, Clone, Copy)]
struct Segment {
    mass: f64,
    cell: Option<usize>,
}

/// Changes the mass of `state` by `dm` (g; negative removes) at a fixed zone
/// count, conserving mass, species masses, angular momentum and the
/// component fields of policy [`RemapPolicy::Conserved`] to round-off.
///
/// **Region.** The change is spread over the outer cells `0..k_b`, with
/// `k_b` the smallest count of at least [`MASS_CHANGE_MIN_CELLS`] cells
/// whose total mass `m` changes by a factor `(m + dm) / m` within
/// `[2/3, 3/2]` ([`MASS_CHANGE_MAX_FACTOR`]), or the whole star when no
/// such count exists. Every cell of the region has its mass multiplied by
/// that factor, so the outer resolution keeps its relative spacing; cells
/// below keep their mass and every value exactly. This follows the idea of
/// MESA `26.4.1`, which keeps the cell masses of the interior and moves the
/// inner edge of the rescaled region inward until its rescaling factor lies
/// between `0.67` and `1.5` (`star/private/adjust_mass.f90:740-772`, in
/// `revise_q_and_dq`), and remaps composition by mass coordinate with
/// accreted material added at the surface (`set_xa`, lines 835-874). It
/// does not reproduce MESA's separate outer region of fixed mass fractions,
/// its temperature limits on the region or its back-off at a composition
/// change.
///
/// **Remap.** The old material of the region, as a column in mass from
/// the region's base, loses its top `-dm` for a loss or gains a layer of
/// accreted material of mass `dm` on top (composition and specific angular
/// momentum from `rate`; other values from the outer cell). The new cells
/// partition the new column, and each takes the mass-weighted average of
/// the material it overlaps for species, `j_rot` and conserved fields.
/// Intensive and lagged fields, `ln_rho` and `ln_t` take the value of the
/// material at the cell's mass midpoint; face values (`ln_r`, `lum`,
/// `vel`, face-point fields) take the value of the old face at or above the
/// new face in mass.
/// The structure is a starting point for the structure solve, which
/// restores hydrostatic and thermal balance.
///
/// **Energy and time derivatives.** The stage runs before the structure
/// solve gathers `history[0]`, so the solve's time derivatives start from
/// the redistributed state and see no mass-change source: moved material
/// carries its start-of-step temperature and density, lost material takes
/// its specific internal energy out of the star, and accreted material
/// arrives with the outer cell's temperature and density. The physics
/// component computes the start-of-step energy of each cell from the
/// trial state at `history[0]`, which equals the accepted state below the
/// region. The returned estimate is the mass-weighted root-mean-square, over
/// the star, of the difference between the mass-averaged `ln_t` of the
/// material each new cell overlaps and the midpoint value it takes: the
/// smearing of the thermal profile, which a component with the EOS may
/// replace with an energy estimate.
///
/// # Errors
///
/// Returns [`EngineError::Component`] when `dm` is not finite, the state has
/// no cells, or the loss is not smaller than the star's mass, and the
/// errors of [`MassRate::validate`] for a gain.
pub fn redistribute_mass(
    state: &mut State,
    dm: f64,
    rate: &MassRate,
) -> Result<EstimatorTerm, EngineError> {
    redistribute_mass_within(state, dm, rate, MASS_CHANGE_MAX_FACTOR)
}

/// Where the material of each new cell came from after a mass change: for
/// each new cell of the rescaled region `0..region`, the old cells (`None`
/// for accreted material) and the mass (g) taken from each. Cells from
/// `region` inward hold exactly their old material.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MassMap {
    /// Number of outer cells the change rescaled.
    pub region: usize,
    /// `starts[k]..starts[k + 1]` indexes the pieces of new cell `k`.
    pub starts: Vec<usize>,
    /// `(old cell or None, mass in g)`.
    pub pieces: Vec<(Option<usize>, f64)>,
    /// Rate of change of the star's mass the step applied (g s^-1):
    /// positive for accretion, negative for a wind. Set by the engine from
    /// the step's [`MassRate`]; zero in a map built outside a step.
    pub mdot: f64,
}

impl MassMap {
    /// The mass-weighted average over each new cell's material of a
    /// specific (per gram) quantity `old` of the old cells, with `accreted`
    /// for accreted material: the conservative remap of `old`. Cells below
    /// the region keep their value. `old.len()` is the zone count.
    #[must_use]
    pub fn remap_specific(&self, old: &[f64], accreted: f64) -> Vec<f64> {
        let mut out = old.to_vec();
        for (k, v) in out.iter_mut().enumerate().take(self.region) {
            let (mut m, mut q) = (0.0, 0.0);
            for &(cell, mass) in
                &self.pieces[self.starts[k]..self.starts[k + 1]]
            {
                m += mass;
                q += mass * cell.map_or(accreted, |j| old[j]);
            }
            *v = q / m;
        }
        out
    }
}

/// The starting guess a mass change leaves for the structure solve.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StructureGuess {
    /// `ln rho`, `ln T` and intensive fields of the material at each new
    /// cell's mass midpoint, faces from the old face at or above
    /// ([`redistribute_mass`]).
    Midpoint,
    /// Every cell keeps its own `ln rho`, `ln T`, `r`, `L`, velocity and
    /// intensive fields: the old profile in relative mass position within
    /// the uniformly rescaled region. Only a starting guess: the material
    /// each cell holds (composition, conserved fields, and through
    /// [`MassMap`] its start-of-step energy and volume) still comes from
    /// the conservative remap.
    Homologous,
}

/// [`redistribute_mass_within`] that also returns where each new cell's
/// material came from ([`MassMap`]), with the structure starting guess
/// `guess`.
///
/// Proposed in `#2222` for a wind far larger than the outer cells but
/// tiny against the star: the midpoint guess hands the outer cells the
/// `rho`, `T` of material from an exterior mass of about the loss, and a
/// real star's structure solve then fails; the homologous guess with a
/// factor near one does not. A physics component that needs the start of
/// step energy of each cell's material takes [`MassMap`] from
/// [`crate::products::StepProducts::mass_map`].
///
/// # Errors
///
/// As [`redistribute_mass_within`].
pub fn redistribute_mass_mapped(
    state: &mut State,
    dm: f64,
    rate: &MassRate,
    max_factor: f64,
    guess: StructureGuess,
) -> Result<(EstimatorTerm, MassMap), EngineError> {
    remap_mass(state, dm, rate, max_factor, guess)
}

/// [`redistribute_mass`] with the region chosen as the fewest outer cells
/// whose rescaling factor lies within `[1 / max_factor, max_factor]`
/// (`max_factor > 1`), or the whole star when none does.
///
/// Proposed in `#2222`: with the default `max_factor = 1.5`, a wind that
/// removes `1e-8` of a star whose outer cells hold `1e-12` each compresses
/// the outer few cells by a third every step, and the structure solve of a
/// real star then fails to converge. A factor near one (say `1.001`)
/// spreads the change over a region `~1/(max_factor - 1)` times the loss,
/// and every cell's mass changes by at most `max_factor - 1`. The cost is
/// that the remap mixes the region's composition over a sliver of each
/// cell per step; a caller whose region crosses a composition gradient may
/// prefer a larger factor.
///
/// # Errors
///
/// As [`redistribute_mass`], and when `max_factor` is not above one.
pub fn redistribute_mass_within(
    state: &mut State,
    dm: f64,
    rate: &MassRate,
    max_factor: f64,
) -> Result<EstimatorTerm, EngineError> {
    remap_mass(state, dm, rate, max_factor, StructureGuess::Midpoint)
        .map(|(t, _)| t)
}

#[allow(clippy::too_many_lines)]
fn remap_mass(
    state: &mut State,
    dm: f64,
    rate: &MassRate,
    max_factor: f64,
    guess: StructureGuess,
) -> Result<(EstimatorTerm, MassMap), EngineError> {
    let bad = |message: &str| EngineError::Component {
        component: "mass-change",
        message: message.to_owned(),
    };
    let nz = state.n_zones();
    if nz == 0 {
        return Err(bad("the state has no cells"));
    }
    if max_factor.is_nan() || max_factor <= 1.0 {
        return Err(bad("the largest rescaling factor must exceed one"));
    }
    if !dm.is_finite() {
        return Err(bad("the mass change is not finite"));
    }
    if dm != 0.0 && state.u.is_some() {
        // `#2225`: no remap of the cell velocity `u` yet; refused by name,
        // never dropped.
        return Err(bad(
            "a mass change with the cell velocity u (u_flag) is not supported",
        ));
    }
    if dm == 0.0 {
        return Ok((
            EstimatorTerm::zero(ErrorSource::Remap),
            MassMap::default(),
        ));
    }
    let total: f64 = state.dm.iter().sum();
    if dm <= -total {
        return Err(bad("the loss is not smaller than the star's mass"));
    }
    let ns = state.x.n_species();
    if dm > 0.0 {
        rate.validate(ns)?;
    }
    // The region: the outer `kb` cells.
    let (mut kb, mut m_reg) = (0, 0.0);
    while kb < nz {
        m_reg += state.dm[kb];
        kb += 1;
        let factor = (m_reg + dm) / m_reg;
        if kb >= MASS_CHANGE_MIN_CELLS
            && factor * max_factor >= 1.0
            && factor <= max_factor
        {
            break;
        }
    }
    let m_new = m_reg + dm;
    let factor = m_new / m_reg;
    let mut new_dm: Vec<f64> =
        state.dm[..kb].iter().map(|d| d * factor).collect();
    let outer: f64 = new_dm[..kb - 1].iter().sum();
    new_dm[kb - 1] = m_new - outer;
    // The old column from the base up, then the new cells from the base up.
    let mut column: Vec<Segment> = (0..kb)
        .rev()
        .map(|k| Segment {
            mass: state.dm[k],
            cell: Some(k),
        })
        .collect();
    if dm < 0.0 {
        let mut cut = -dm;
        while let Some(top) = column.last_mut() {
            if top.mass > cut {
                top.mass -= cut;
                break;
            }
            cut -= top.mass;
            column.pop();
        }
    } else {
        column.push(Segment {
            mass: dm,
            cell: None,
        });
    }
    let old = state.clone();
    let x_of = |seg: Segment, s: usize| match seg.cell {
        Some(k) => old.x.get(s, k),
        None => rate.accreted_x[s],
    };
    let j_of =
        |seg: Segment, j: &[f64]| seg.cell.map_or(rate.accreted_j, |k| j[k]);
    let cell_of = |seg: Segment| seg.cell.unwrap_or(0);
    // Old face tops in mass from the region's base, for the face lookup.
    let mut old_top = vec![0.0; kb];
    let mut c = 0.0;
    for k in (0..kb).rev() {
        c += old.dm[k];
        old_top[k] = c;
    }
    let mut acc_x = vec![0.0; ns];
    let mut acc_f = vec![0.0; old.fields.len()];
    let (mut idx, mut left) = (0, column[0].mass);
    let (mut base, mut smear) = (0.0, 0.0);
    // Pieces per new cell, collected from the base up.
    let mut cell_pieces: Vec<Vec<(Option<usize>, f64)>> = vec![Vec::new(); kb];
    for k in (0..kb).rev() {
        let need_total = new_dm[k];
        let mid = base + 0.5 * need_total;
        let mut need = need_total;
        let mut pos = base;
        let (mut acc_j, mut acc_lnt) = (0.0, 0.0);
        acc_x.fill(0.0);
        acc_f.fill(0.0);
        let mut mid_seg = column[idx];
        // Whether every piece of the cell has the composition of the first
        // bit for bit: then the cell keeps it exactly instead of the
        // rounded mean, so a remap within uniform material leaves the
        // microphysics inputs unchanged (`#2225`).
        let first_seg = column[idx];
        let mut uniform = true;
        while need > 0.0 {
            let last = idx + 1 == column.len();
            let ov = if last { need } else { need.min(left) };
            let seg = column[idx];
            if pos <= mid && mid <= pos + ov {
                mid_seg = seg;
            }
            cell_pieces[k].push((seg.cell, ov));
            uniform = uniform
                && (0..ns).all(|s| {
                    x_of(seg, s).to_bits() == x_of(first_seg, s).to_bits()
                });
            for (s, a) in acc_x.iter_mut().enumerate() {
                *a += x_of(seg, s) * ov;
            }
            if let Some(j) = old.j_rot.as_deref() {
                acc_j += j_of(seg, j) * ov;
            }
            for (a, f) in acc_f.iter_mut().zip(&old.fields) {
                *a += f.values[cell_of(seg)] * ov;
            }
            acc_lnt += old.ln_t[cell_of(seg)] * ov;
            pos += ov;
            need -= ov;
            left -= ov;
            if left <= 0.0 && !last {
                idx += 1;
                left = column[idx].mass;
            }
        }
        let src = match guess {
            StructureGuess::Midpoint => cell_of(mid_seg),
            StructureGuess::Homologous => k,
        };
        state.dm[k] = need_total;
        for (s, a) in acc_x.iter().enumerate() {
            let v = if uniform {
                x_of(first_seg, s)
            } else {
                a / need_total
            };
            state.x.set(s, k, v);
        }
        if let Some(j) = state.j_rot.as_mut() {
            j[k] = acc_j / need_total;
        }
        for ((f, a), of) in state.fields.iter_mut().zip(&acc_f).zip(&old.fields)
        {
            f.values[k] = match f.policy {
                RemapPolicy::Conserved => a / need_total,
                RemapPolicy::Intensive | RemapPolicy::Lagged => of.values[src],
                // Set with the face values below.
                RemapPolicy::FacePoint => f.values[k],
            };
        }
        state.ln_rho[k] = old.ln_rho[src];
        state.ln_t[k] = old.ln_t[src];
        let d = acc_lnt / need_total - old.ln_t[src];
        smear += need_total * d * d;
        // The face value at or above the new face top.
        let top = base + need_total;
        let f = match guess {
            StructureGuess::Midpoint => {
                (0..kb).rev().find(|&q| old_top[q] >= top).unwrap_or(0)
            }
            StructureGuess::Homologous => k,
        };
        state.ln_r[k] = old.ln_r[f];
        state.lum[k] = old.lum[f];
        if let (Some(v), Some(ov)) = (state.vel.as_mut(), old.vel.as_ref()) {
            v[k] = ov[f];
        }
        for (fl, of) in state.fields.iter_mut().zip(&old.fields) {
            if fl.policy == RemapPolicy::FacePoint {
                fl.values[k] = of.values[f];
            }
        }
        base = top;
    }
    let mut map = MassMap {
        region: kb,
        starts: Vec::with_capacity(kb + 1),
        pieces: Vec::new(),
        mdot: 0.0,
    };
    for p in cell_pieces {
        map.starts.push(map.pieces.len());
        map.pieces.extend(p);
    }
    map.starts.push(map.pieces.len());
    Ok((
        EstimatorTerm {
            source: ErrorSource::Remap,
            value: (smear / (total + dm)).sqrt(),
        },
        map,
    ))
}
