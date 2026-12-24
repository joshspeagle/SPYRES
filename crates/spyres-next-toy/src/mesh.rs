// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA-style mesh adjustment: split and merge cells before every step,
//! then a conservative remap.
//!
//! **Plan.** Each cell gets a size
//! `s_k = max(|dlnP|/dP, |dlnT|/dT, |d(r/R)|/dR,
//! min(max(|dX_h1|, |dX_he4|)/dX, dm_k / (M dq_x)), dm_k / (M dM)) / coeff`,
//! where each difference across the cell is the
//! mean of the absolute differences to its two neighbours (one-sided at the
//! ends) and `coeff` is the resolution coefficient (halving it about
//! doubles the zone count). A cell with `s_k > 1` is split into two halves
//! of equal mass; two adjacent cells, neither split, whose sizes sum below
//! `merge_below` are merged. Splitting at 1 and merging below 1/2 leaves a
//! hysteresis band, so a cell is never split and merged back on
//! consecutive steps. The plan is made before every step; when it changes
//! nothing no remap is done.
//!
//! **Remap.** A plan is a sequence of splits and merges of the current
//! cells, and the remap walks old and new cells together, recognising each
//! new cell as a copy, one half of a split, or a merge by exact comparison
//! of cell masses (a split into `h = dm / 2` and `dm - h` and a merge into
//! `dm_a + dm_b` are exact in binary floating point). Working cell by cell
//! keeps full precision at both ends of the star, where cells hold
//! `1e-13` of its mass. A split reconstructs specific volume `1/rho` and
//! specific internal energy `e` linearly in mass with minmod-limited slopes
//! (no new extrema), and copies the mass fractions; a merge takes
//! mass-weighted averages of `1/rho`, `e` and the mass fractions. Total
//! mass, the mass of every species, total volume and total internal energy
//! are conserved to rounding; total energy is not, because the
//! gravitational energy of the redistributed mass changes at second order
//! in the cell size. The remap returns that change as its error estimate
//! (source `Remap`): `|E_new - E_old| / (E_int + |E_grav|)_old`, with
//! `E = E_int + E_grav`, `E_int = sum_k dm_k e_k` and
//! `E_grav = -G sum_k dm_k (m_k / r_k + m_{k+1} / r_{k+1}) / 2` (the
//! trapezoid rule in mass at the faces, the same on both meshes, with
//! `m / r = 0` at the centre). `T` follows from `rho`, `e` and the composition by
//! inverting the EOS ([`crate::eos::ln_t_from_e`]); `r` at every face
//! follows from the cumulative volume from the centre; `L` at a new face
//! inside a split cell is the mean of the cell's two face values, and is
//! copied at every other face.

use spyres_next_engine::assembly::RowContributor;
use spyres_next_engine::budget::{ErrorBudget, ErrorSource, EstimatorTerm};
use spyres_next_engine::error::EngineError;
use spyres_next_engine::mesh::{Mesh, MeshPlan};
use spyres_next_engine::state::{
    Layout, SpeciesMajor, State, StructVar, VarClass,
};
use spyres_next_engine::Component;
use spyres_next_num::{CostCounters, MathPolicy};

use crate::consts::{FOUR_PI, G};
use crate::eos::ln_t_from_e;
use crate::mlt::Convection;
use crate::physics::face_masses;
use crate::profile::FaceProfile;
use crate::species::{inv_mu, H1, HE4, N_SPECIES};

/// Resolution settings of the split/merge mesh.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeshControls {
    /// Resolution coefficient; all limits scale with it.
    pub coeff: f64,
    /// Largest `ln P` difference across a cell at `coeff = 1`.
    pub d_lnp: f64,
    /// Largest `ln T` difference across a cell at `coeff = 1`.
    pub d_lnt: f64,
    /// Largest `r / R` difference across a cell at `coeff = 1` (linear in
    /// radius, so the centre is not refined without bound as a logarithm
    /// would require).
    pub d_r: f64,
    /// Largest hydrogen or helium-4 mass-fraction difference at `coeff = 1`.
    pub d_x: f64,
    /// Largest cell mass as a fraction of the total at `coeff = 1`.
    pub d_m: f64,
    /// Cell mass, as a fraction of the total at `coeff = 1`, below which the
    /// composition terms stop asking for splits. Mass fractions are copied
    /// into both halves of a split cell, so splitting never narrows a jump
    /// in composition between two cells; without this floor a jump left by
    /// a receding convective core would be split without end.
    pub dq_x_min: f64,
    /// Merge two cells when their sizes sum below this (dimensionless).
    pub merge_below: f64,
}

impl Default for MeshControls {
    fn default() -> Self {
        Self {
            coeff: 1.0,
            d_lnp: 0.1,
            d_lnt: 0.05,
            d_r: 0.02,
            d_x: 0.01,
            d_m: 0.01,
            dq_x_min: 1e-3,
            merge_below: 0.5,
        }
    }
}

/// The split/merge mesh component.
#[derive(Debug, Clone)]
pub struct SplitMerge {
    /// Resolution settings.
    pub controls: MeshControls,
    /// Mixing-length parameter, for the profiles the plan reads.
    pub conv: Convection,
    /// When true the mesh never changes (time-convergence diagnostics of
    /// prototype `P-TIME`, `#2226`).
    pub frozen: bool,
    /// Cell masses of the mesh the last plan was made on (g), for
    /// [`Mesh::remap_vector`].
    planned_from: Vec<f64>,
}

impl SplitMerge {
    /// A split/merge mesh with the given controls.
    #[must_use]
    pub const fn new(controls: MeshControls, conv: Convection) -> Self {
        Self {
            controls,
            conv,
            frozen: false,
            planned_from: Vec::new(),
        }
    }

    /// The size `s_k` of every cell (see the module documentation).
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] when the profiles cannot be computed.
    pub fn sizes<P: MathPolicy>(
        &self,
        state: &State,
    ) -> Result<Vec<f64>, EngineError> {
        let c = &self.controls;
        let prof = FaceProfile::<P>::of(state, self.conv)?;
        let nz = state.n_zones();
        let mass: f64 = prof.m_face[0];
        let across = |f: &dyn Fn(usize) -> f64, k: usize| -> f64 {
            let up = (k > 0).then(|| (f(k) - f(k - 1)).abs());
            let dn = (k + 1 < nz).then(|| (f(k + 1) - f(k)).abs());
            match (up, dn) {
                (Some(a), Some(b)) => 0.5 * (a + b),
                (Some(a), None) | (None, Some(a)) => a,
                (None, None) => 0.0,
            }
        };
        let lnp = |k: usize| prof.ln_p[k];
        let lnt = |k: usize| state.ln_t[k];
        let r_surf = P::exp(state.ln_r[0]);
        let rr = |k: usize| P::exp(state.ln_r[k]) / r_surf;
        let xh = |k: usize| state.x.get(H1, k);
        let xhe = |k: usize| state.x.get(HE4, k);
        Ok((0..nz)
            .map(|k| {
                let s = (across(&lnp, k) / c.d_lnp)
                    .max(across(&lnt, k) / c.d_lnt)
                    .max(across(&rr, k) / c.d_r)
                    .max(
                        (across(&xh, k).max(across(&xhe, k)) / c.d_x)
                            .min(state.dm[k] / (mass * c.dq_x_min)),
                    )
                    .max(state.dm[k] / (mass * c.d_m));
                s / c.coeff
            })
            .collect())
    }
}

impl Component for SplitMerge {
    fn name(&self) -> &'static str {
        "toy-split-merge"
    }

    fn error_sources(&self) -> &'static [ErrorSource] {
        &[ErrorSource::Remap]
    }
}

impl<P: MathPolicy> RowContributor<P> for SplitMerge {
    type Scratch = ();
}

/// Minmod slope limiter.
fn minmod(a: f64, b: f64) -> f64 {
    if a * b <= 0.0 {
        0.0
    } else if a.abs() < b.abs() {
        a
    } else {
        b
    }
}

/// Minmod-limited slopes `df/dm` of cell averages `f` on cells `dm`,
/// with the mass coordinate increasing inward; zero in the end cells.
fn slopes(f: &[f64], dm: &[f64]) -> Vec<f64> {
    let n = f.len();
    (0..n)
        .map(|k| {
            if k == 0 || k + 1 == n {
                0.0
            } else {
                minmod(
                    (f[k] - f[k - 1]) / (0.5 * (dm[k - 1] + dm[k])),
                    (f[k + 1] - f[k]) / (0.5 * (dm[k] + dm[k + 1])),
                )
            }
        })
        .collect()
}

impl<P: MathPolicy> Mesh<P> for SplitMerge {
    fn plan(
        &mut self,
        state: &State,
        _budget: &ErrorBudget,
    ) -> Result<Option<MeshPlan>, EngineError> {
        if self.frozen {
            return Ok(None);
        }
        self.planned_from.clone_from(&state.dm);
        let s = self.sizes::<P>(state)?;
        let nz = state.n_zones();
        let mut dm = Vec::with_capacity(nz + nz / 8);
        let mut changed = false;
        let mut k = 0;
        while k < nz {
            if s[k] > 1.0 {
                let h = 0.5 * state.dm[k];
                dm.extend([h, state.dm[k] - h]);
                changed = true;
                k += 1;
            } else if k + 1 < nz
                && s[k + 1] <= 1.0
                && s[k] + s[k + 1] < self.controls.merge_below
            {
                dm.push(state.dm[k] + state.dm[k + 1]);
                changed = true;
                k += 2;
            } else {
                dm.push(state.dm[k]);
                k += 1;
            }
        }
        Ok(changed.then_some(MeshPlan { dm }))
    }

    fn remap(
        &mut self,
        plan: &MeshPlan,
        from: &State,
        to: &mut State,
        // The remap's EOS work is not counted yet (it is a few evaluations
        // per cell on steps that change the mesh).
        _work: &mut CostCounters,
    ) -> Result<EstimatorTerm, EngineError> {
        remap::<P>(plan, from, to, self.conv)
    }

    fn estimate(&self) -> EstimatorTerm {
        EstimatorTerm::zero(ErrorSource::Mesh)
    }

    /// Carries a predictor vector across a split or merge (`#2226`): a
    /// copied cell keeps its values; both halves of a split cell keep the
    /// cell values, the outer half the old outer face, and the new face
    /// between them takes the mean of `r^3` and of `L` of the old faces;
    /// a merged cell takes the mass-weighted mean of the cell values and
    /// the outer face of the pair. Only differences of two vectors carried
    /// the same way are used by the predictor, so the result need not
    /// match the conservative state remap.
    fn remap_vector(
        &self,
        plan: &MeshPlan,
        layout: &Layout,
        from: &[f64],
    ) -> Option<Vec<f64>> {
        let old = &self.planned_from;
        let origins = match_plan(old, &plan.dm)?;
        let nb = layout.block_size();
        let off = |v| layout.offset(VarClass::Structure(v));
        let (rho, t, r, l) = (
            off(StructVar::LnRho)?,
            off(StructVar::LnT)?,
            off(StructVar::LnR)?,
            off(StructVar::Lum)?,
        );
        if from.len() != old.len() * nb {
            return None;
        }
        let mut out = vec![0.0; plan.dm.len() * nb];
        let get = |k: usize, i: usize| from[k * nb + i];
        for (j, o) in origins.iter().enumerate() {
            let dst = &mut out[j * nb..(j + 1) * nb];
            match *o {
                Origin::Copy(k) | Origin::Half(k, false) => {
                    dst.copy_from_slice(&from[k * nb..(k + 1) * nb]);
                }
                Origin::Half(k, true) => {
                    dst.copy_from_slice(&from[k * nb..(k + 1) * nb]);
                    let (r_in, l_in) = if k + 1 < old.len() {
                        (P::exp(3.0 * get(k + 1, r)), get(k + 1, l))
                    } else {
                        (0.0, 0.0)
                    };
                    let r3 = 0.5 * (P::exp(3.0 * get(k, r)) + r_in);
                    dst[r] = P::ln(r3) / 3.0;
                    dst[l] = 0.5 * (get(k, l) + l_in);
                }
                Origin::Merge(k) => {
                    dst.copy_from_slice(&from[k * nb..(k + 1) * nb]);
                    let (a, b) = (old[k], old[k + 1]);
                    for i in [rho, t] {
                        dst[i] = (a * get(k, i) + b * get(k + 1, i)) / (a + b);
                    }
                }
            }
        }
        Some(out)
    }
}

/// How a new cell arises from the old cells.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Origin {
    /// A copy of old cell `k`.
    Copy(usize),
    /// The outer (`false`) or inner (`true`) half of old cell `k`.
    Half(usize, bool),
    /// The merge of old cells `k` and `k + 1`.
    Merge(usize),
}

/// Matches the cells of `plan` to the cells of `old` (see the module
/// documentation), or returns `None` when the plan is not a sequence of
/// copies, halvings and pairwise merges.
#[allow(clippy::float_cmp)] // the masses are exact by construction (see the module documentation)
fn match_plan(old: &[f64], new: &[f64]) -> Option<Vec<Origin>> {
    let mut out = Vec::with_capacity(new.len());
    let (mut i, mut k) = (0, 0);
    while i < new.len() {
        let o = *old.get(k)?;
        let h = 0.5 * o;
        if new[i] == o {
            out.push(Origin::Copy(k));
            i += 1;
            k += 1;
        } else if new[i] == h && new.get(i + 1) == Some(&(o - h)) {
            out.extend([Origin::Half(k, false), Origin::Half(k, true)]);
            i += 2;
            k += 1;
        } else if old.get(k + 1).is_some_and(|b| new[i] == o + b) {
            out.push(Origin::Merge(k));
            i += 1;
            k += 2;
        } else {
            return None;
        }
    }
    (k == old.len()).then_some(out)
}

/// Total energy `E_int + E_grav` and the scale `E_int + |E_grav|` (erg)
/// of cells `dm` with specific internal energies `e` and face radii
/// `exp(ln_r)` (see the module documentation).
fn energies<P: MathPolicy>(dm: &[f64], e: &[f64], ln_r: &[f64]) -> (f64, f64) {
    let m = face_masses(dm);
    let n = dm.len();
    let m_over_r = |k: usize| if k < n { m[k] / P::exp(ln_r[k]) } else { 0.0 };
    let (mut e_int, mut e_grav) = (0.0, 0.0);
    for k in 0..n {
        e_int += dm[k] * e[k];
        e_grav -= G * dm[k] * 0.5 * (m_over_r(k) + m_over_r(k + 1));
    }
    (e_int + e_grav, e_int + e_grav.abs())
}

/// Conservative remap of `from` onto the cell masses of `plan` (see the
/// module documentation); returns the relative change of total energy as
/// the remap error estimate.
///
/// # Errors
///
/// Returns [`EngineError::Component`] when the plan is not a sequence of
/// splits and merges of the current cells, and [`EngineError::Micro`] when
/// an EOS inversion fails.
pub fn remap<P: MathPolicy>(
    plan: &MeshPlan,
    from: &State,
    to: &mut State,
    conv: Convection,
) -> Result<EstimatorTerm, EngineError> {
    if from.j_rot.is_some() || !from.fields.is_empty() {
        return Err(EngineError::Component {
            component: "toy-split-merge",
            message: "the toy remap carries no rotation or component fields"
                .to_owned(),
        });
    }
    let origins = match_plan(&from.dm, &plan.dm).ok_or_else(|| {
        EngineError::Component {
            component: "toy-split-merge",
            message: "the plan is not a sequence of splits and merges"
                .to_owned(),
        }
    })?;
    let prof = FaceProfile::<P>::of(from, conv)?;
    let n_old = from.n_zones();
    let n_new = plan.dm.len();
    let v_old: Vec<f64> = from.ln_rho.iter().map(|l| P::exp(-l)).collect();
    let sv = slopes(&v_old, &from.dm);
    let se = slopes(&prof.e, &from.dm);
    let l_old = |k: usize| if k < n_old { from.lum[k] } else { 0.0 };

    let mut x = SpeciesMajor::zeros(N_SPECIES, n_new);
    let mut ln_rho = vec![0.0; n_new];
    let mut ln_t = vec![0.0; n_new];
    let mut v_new = vec![0.0; n_new];
    let mut e_new = vec![0.0; n_new];
    let mut lum = vec![0.0; n_new];
    for (i, origin) in origins.iter().enumerate() {
        let mut xi = [0.0; N_SPECIES];
        let (v, e) = match *origin {
            Origin::Copy(k) => {
                lum[i] = l_old(k);
                for (s, xs) in xi.iter_mut().enumerate() {
                    *xs = from.x.get(s, k);
                }
                (v_old[k], prof.e[k])
            }
            Origin::Half(k, inner) => {
                let q = if inner { 0.25 } else { -0.25 } * from.dm[k];
                lum[i] = if inner {
                    0.5 * (l_old(k) + l_old(k + 1))
                } else {
                    l_old(k)
                };
                for (s, xs) in xi.iter_mut().enumerate() {
                    *xs = from.x.get(s, k);
                }
                (v_old[k] + sv[k] * q, prof.e[k] + se[k] * q)
            }
            Origin::Merge(k) => {
                let (a, b) = (from.dm[k], from.dm[k + 1]);
                let w = 1.0 / (a + b);
                lum[i] = l_old(k);
                for (s, xs) in xi.iter_mut().enumerate() {
                    *xs = (a * from.x.get(s, k) + b * from.x.get(s, k + 1)) * w;
                }
                (
                    (a * v_old[k] + b * v_old[k + 1]) * w,
                    (a * prof.e[k] + b * prof.e[k + 1]) * w,
                )
            }
        };
        for (s, xs) in xi.iter().enumerate() {
            x.set(s, i, *xs);
        }
        v_new[i] = v;
        e_new[i] = e;
        ln_rho[i] = -P::ln(v);
        ln_t[i] = ln_t_from_e::<P>(ln_rho[i], e, inv_mu(&xi), i)?;
    }
    // Radii from the cumulative volume, centre outward.
    let mut ln_r = vec![0.0; n_new];
    let mut r3 = 0.0;
    for i in (0..n_new).rev() {
        r3 += 3.0 * plan.dm[i] * v_new[i] / FOUR_PI;
        ln_r[i] = P::ln(r3) / 3.0;
    }
    let (e_old, scale) = energies::<P>(&from.dm, &prof.e, &from.ln_r);
    let (e_tot, _) = energies::<P>(&plan.dm, &e_new, &ln_r);
    *to = State {
        dm: plan.dm.clone(),
        ln_rho,
        ln_t,
        ln_r,
        lum,
        vel: None,
        j_rot: None,
        x,
        age: from.age,
        dt: from.dt,
        model_number: from.model_number,
        inner: from.inner,
        fields: Vec::new(),
    };
    Ok(EstimatorTerm {
        source: ErrorSource::Remap,
        value: (e_tot - e_old).abs() / scale,
    })
}
