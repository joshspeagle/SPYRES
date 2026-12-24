// SPDX-License-Identifier: GPL-3.0-or-later
//! Mapping of frozen step-dump records onto the new engine's types.
//!
//! The mapping is explicit and by name, never by position:
//!
//! - **Zones.** The frozen dump numbers zones from 1 at the surface; the new
//!   engine numbers them from 0 at the surface (`state.rs`). Frozen zone
//!   `z` is new zone `k = z - 1`, with no reversal.
//! - **Variables.** Each frozen solver slot is identified by its `NAMES`
//!   entry and mapped to a [`VarClass`] ([`FrozenVar`]): `lnd` to
//!   [`StructVar::LnRho`], `lnT` to [`StructVar::LnT`], `lnR` to
//!   [`StructVar::LnR`], `L` to [`StructVar::Lum`], `v` to
//!   [`StructVar::Vel`], and the slots after `nvar_hydro` to
//!   [`VarClass::Composition`] in network order. Any other frozen variable
//!   (`u`, `w`, `Hp`, `alpha_RTI`, `w_div_wc`) has no field in [`State`]
//!   and is an error, never dropped; `j_rot` is an error until capture maps
//!   it to [`State::j_rot`].
//! - **Units.** Frozen and new variables share units (natural logarithms of
//!   CGS values, luminosity in erg s^-1, velocity in cm s^-1, cell mass in
//!   g, mass fractions), so values are copied bit for bit.
//! - **Rows.** Frozen equation slot `i` is the equation MESA pairs with
//!   variable slot `i` (`star/private/alloc.f90:2372-2386`; for example
//!   `dv_dt` with `lnd` in a hydrostatic model). The new layout's rows for a
//!   class are the equations for it (`assembly.rs`), so one permutation,
//!   from new position to frozen slot, maps both rows and columns.
//! - **Blocks.** Frozen blocks are row-major (`(k * nvar + i) * nvar + j`);
//!   [`BlockTridiagonal`] blocks are column-major
//!   (`(k * n + j) * n + i`). Frozen `lblk` (`d equ(k) / d x(k-1)`) is the
//!   new `lower`, `ublk` (`d equ(k) / d x(k+1)`) the new `upper`. Padding
//!   rows get identity diagonal entries and zero residual.
//! - **Scaling.** Frozen Jacobian entries are partial derivatives times
//!   `x_scale(j, k_var)`, and residuals are the frozen scaled residuals; the
//!   loaded system is that scaled system, unchanged. [`frozen_x_scale`]
//!   rebuilds `x_scale` from the start state for callers that need it.

use spyres_next_engine::state::{
    InnerBoundary, Layout, LayoutBuilder, SpeciesMajor, State, StructVar,
    VarClass,
};
use spyres_next_num::BlockTridiagonal;

use crate::error::CaptureError;
use crate::stepdump::{FrozenJacobian, Names, ZoneRecords, AUX_COLUMNS};

/// One frozen solver slot and the new-engine class it maps to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrozenVar {
    /// Frozen variable name (`NAMES`).
    pub name: String,
    /// Frozen equation name paired with this slot (`EQNAMES`), when known.
    pub equation: Option<String>,
    /// The class in the new layout.
    pub class: VarClass,
}

/// Map of the frozen solver slots of one star.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VarMap {
    /// One entry per frozen slot, in frozen order (length `nvar`).
    pub slots: Vec<FrozenVar>,
    /// Structure slots (`nvar_hydro`).
    pub nvar_hydro: usize,
    /// Species in the network (`STATE` columns after the structure).
    pub species: usize,
}

/// The class of a frozen structure variable name.
///
/// # Errors
///
/// Returns [`CaptureError::UnsupportedVariable`] for a name with no field in
/// [`State`].
pub fn structure_class(name: &str) -> Result<StructVar, CaptureError> {
    Ok(match name {
        "lnd" => StructVar::LnRho,
        "lnT" => StructVar::LnT,
        "lnR" => StructVar::LnR,
        "L" => StructVar::Lum,
        "v" => StructVar::Vel,
        other => return Err(CaptureError::UnsupportedVariable(other.into())),
    })
}

impl VarMap {
    /// Builds the map from a star's `NAMES` and `EQNAMES` records.
    ///
    /// # Errors
    ///
    /// Returns [`CaptureError::UnsupportedVariable`] for a structure
    /// variable [`State`] cannot hold, and [`CaptureError::Shape`] when a
    /// structure variable repeats or the equation list has the wrong length.
    pub fn from_names(names: &Names) -> Result<Self, CaptureError> {
        if !names.equations.is_empty() && names.equations.len() != names.nvar()
        {
            return Err(CaptureError::Shape(format!(
                "{} equations for {} variables",
                names.equations.len(),
                names.nvar()
            )));
        }
        let mut slots = Vec::with_capacity(names.nvar());
        for (i, name) in names.variables.iter().enumerate() {
            let class = if i < names.nvar_hydro {
                VarClass::Structure(structure_class(name)?)
            } else {
                let s = u16::try_from(i - names.nvar_hydro).map_err(|_| {
                    CaptureError::Shape(String::from("too many species"))
                })?;
                VarClass::Composition(s)
            };
            if slots.iter().any(|v: &FrozenVar| v.class == class) {
                return Err(CaptureError::Shape(format!(
                    "frozen variable {name:?} repeats a class"
                )));
            }
            slots.push(FrozenVar {
                name: name.clone(),
                equation: names.equations.get(i).cloned(),
                class,
            });
        }
        Ok(Self {
            slots,
            nvar_hydro: names.nvar_hydro,
            species: names.species,
        })
    }

    /// Unknowns per zone of the frozen system.
    #[must_use]
    pub fn nvar(&self) -> usize {
        self.slots.len()
    }

    /// Frozen slot of `class`, if the frozen system has it.
    #[must_use]
    pub fn frozen_slot(&self, class: VarClass) -> Option<usize> {
        self.slots.iter().position(|v| v.class == class)
    }

    /// A layout with exactly the frozen system's unknowns, in the new
    /// engine's canonical order, padded to `block_size(n_vars)`.
    ///
    /// # Errors
    ///
    /// Returns [`CaptureError::Config`] if the builder rejects a class.
    pub fn layout(
        &self,
        block_size: impl Fn(usize) -> usize,
    ) -> Result<Layout, CaptureError> {
        let mut b = LayoutBuilder::default();
        for v in &self.slots {
            b.push(v.class)?;
        }
        Ok(b.build(block_size))
    }

    /// For each position of `layout`, the frozen slot it reads.
    ///
    /// # Errors
    ///
    /// Returns [`CaptureError::Shape`] when the layout and the frozen system
    /// do not hold the same unknowns (a class missing on either side).
    pub fn permutation(
        &self,
        layout: &Layout,
    ) -> Result<Vec<usize>, CaptureError> {
        if layout.n_vars() != self.nvar() {
            return Err(CaptureError::Shape(format!(
                "layout has {} unknowns, frozen system {}",
                layout.n_vars(),
                self.nvar()
            )));
        }
        layout
            .classes()
            .iter()
            .map(|c| {
                self.frozen_slot(*c).ok_or_else(|| {
                    CaptureError::Shape(format!(
                        "{c:?} not in the frozen system"
                    ))
                })
            })
            .collect()
    }
}

/// Builds the start-of-solve [`State`] of a solver call from its `STATE`
/// and `DM` records.
///
/// `dt` is the call's time step (s), `age` the age at the start of the step
/// (s) and `model_number` the accepted steps of the start state (the dumped
/// model number minus one). Rotation is not mapped yet, so
/// [`State::j_rot`] is `None`.
///
/// # Errors
///
/// Returns [`CaptureError::UnsupportedVariable`] for a structure variable
/// [`State`] cannot hold, [`CaptureError::Missing`] when a required
/// structure variable is absent, and [`CaptureError::Config`] when the
/// result fails [`State::validate`].
pub fn state_from_zones(
    names: &Names,
    zones: &ZoneRecords,
    dt: f64,
    age: f64,
    model_number: u64,
) -> Result<State, CaptureError> {
    let nz = zones.nz;
    let nvh = names.nvar_hydro;
    let width = nvh + names.species;
    let mut cols: [Option<usize>; 5] = [None; 5];
    for (i, name) in names.variables.iter().take(nvh).enumerate() {
        let slot = match structure_class(name)? {
            StructVar::LnRho => 0,
            StructVar::LnT => 1,
            StructVar::LnR => 2,
            StructVar::Lum => 3,
            StructVar::Vel => 4,
        };
        cols[slot] = Some(i);
    }
    let column = |c: usize| -> Vec<f64> {
        (0..nz).map(|k| zones.state[k * width + c]).collect()
    };
    let required = |slot: usize, name: &str| {
        cols[slot]
            .map(column)
            .ok_or_else(|| CaptureError::Missing(format!("variable {name}")))
    };
    let mut x = SpeciesMajor::zeros(names.species, nz);
    for s in 0..names.species {
        for k in 0..nz {
            x.set(s, k, zones.state[k * width + nvh + s]);
        }
    }
    let state = State {
        dm: zones.dm.clone(),
        ln_rho: required(0, "lnd")?,
        ln_t: required(1, "lnT")?,
        ln_r: required(2, "lnR")?,
        lum: required(3, "L")?,
        vel: cols[4].map(column),
        j_rot: None,
        x,
        age,
        dt,
        model_number,
        inner: InnerBoundary::default(),
        fields: Vec::new(),
    };
    state.validate()?;
    Ok(state)
}

/// Loads frozen Jacobian blocks into a [`BlockTridiagonal`] in `layout`'s
/// order, over zones `0..nz`.
///
/// # Errors
///
/// Returns [`CaptureError::Shape`] when the layout does not match the
/// frozen unknowns, and [`CaptureError::Missing`] when some zone lacks its
/// blocks.
pub fn block_tridiagonal(
    map: &VarMap,
    layout: &Layout,
    jac: &FrozenJacobian,
    nz: usize,
) -> Result<BlockTridiagonal, CaptureError> {
    let perm = map.permutation(layout)?;
    if jac.nvar != map.nvar() {
        return Err(CaptureError::Shape(format!(
            "Jacobian blocks of size {}, frozen system {}",
            jac.nvar,
            map.nvar()
        )));
    }
    if jac.nz != nz || !jac.is_complete(nz) {
        return Err(CaptureError::Missing(format!(
            "complete Jacobian blocks for {nz} zones ({} of {} present)",
            jac.complete_zones.len(),
            jac.nz
        )));
    }
    let n = layout.block_size();
    let mut out = BlockTridiagonal::zeros(nz, n);
    for k in 0..nz {
        for (r, &fr) in perm.iter().enumerate() {
            for (c, &fc) in perm.iter().enumerate() {
                let src = jac.index(k, fr, fc);
                let dst = out.index(k, r, c);
                out.diag[dst] = jac.diag[src];
                if k > 0 {
                    out.lower[dst] = jac.lower[src];
                }
                if k + 1 < nz {
                    out.upper[dst] = jac.upper[src];
                }
            }
        }
        for p in perm.len()..n {
            let dst = out.index(k, p, p);
            out.diag[dst] = 1.0;
        }
    }
    Ok(out)
}

/// Loads the frozen residuals of a call (`EQU`) into a zone-major vector of
/// length `nz * layout.block_size()`, rows in `layout`'s order and zero on
/// padding.
///
/// # Errors
///
/// Returns [`CaptureError::Shape`] when the layout does not match the
/// frozen unknowns.
pub fn residual(
    map: &VarMap,
    layout: &Layout,
    zones: &ZoneRecords,
) -> Result<Vec<f64>, CaptureError> {
    let perm = map.permutation(layout)?;
    let (nz, nvar, n) = (zones.nz, map.nvar(), layout.block_size());
    let mut f = vec![0.0; nz * n];
    for k in 0..nz {
        for (r, &fr) in perm.iter().enumerate() {
            f[k * n + r] = zones.equ[k * nvar + fr];
        }
    }
    Ok(f)
}

/// Rebuilds the frozen `x_scale(j, k)` (`set_xscale_info`,
/// `star/private/solver_support.f90:42-86`) from a call's `STATE` record:
/// `max(|x|, 1)` for structure slots and `max(xa, xa_scale)` for species
/// slots, zone-major in frozen slot order (`k * nvar + j`).
///
/// The frozen engine evaluates it at the start-of-step values `xh_start`
/// and `xa_start`. The `STATE` record of a call is that start state for the
/// structure; for species it differs where an operator-split burn changed
/// `xa` before the solve, and there the rebuilt value is not the frozen one.
/// `xa_scale` is the inlist control (MESA default `1d-5`).
#[must_use]
pub fn frozen_x_scale(
    map: &VarMap,
    zones: &ZoneRecords,
    xa_scale: f64,
) -> Vec<f64> {
    let nvar = map.nvar();
    let width = map.nvar_hydro + map.species;
    let mut xs = vec![1.0; zones.nz * nvar];
    for k in 0..zones.nz {
        for (j, v) in map.slots.iter().enumerate() {
            let x = zones.state[k * width + j];
            xs[k * nvar + j] = match v.class {
                VarClass::Composition(_) => x.max(xa_scale),
                _ => x.abs().max(1.0),
            };
        }
    }
    xs
}

/// Per-zone microphysics outputs at the solver call (`AUX`), zone `k = 0`
/// at the surface; each vector has length `nz`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct AuxOutputs {
    /// Gas plus radiation pressure `Peos` (dyn cm^-2).
    pub p_eos: Vec<f64>,
    /// Rosseland mean opacity (cm^2 g^-1).
    pub opacity: Vec<f64>,
    /// Actual temperature gradient `d ln T / d ln P`.
    pub grad_t: Vec<f64>,
    /// Radiative gradient.
    pub grad_r: Vec<f64>,
    /// Adiabatic gradient.
    pub grad_a: Vec<f64>,
    /// Nuclear energy generation rate (erg g^-1 s^-1).
    pub eps_nuc: Vec<f64>,
    /// Convective velocity (cm s^-1).
    pub mlt_vc: Vec<f64>,
    /// `d ln P / d ln rho` at constant T.
    pub chi_rho: Vec<f64>,
    /// `d ln P / d ln T` at constant rho.
    pub chi_t: Vec<f64>,
    /// Specific heat at constant pressure (erg g^-1 K^-1).
    pub cp: Vec<f64>,
}

impl AuxOutputs {
    /// Splits a call's `AUX` record into named columns.
    #[must_use]
    pub fn from_zones(zones: &ZoneRecords) -> Self {
        let w = AUX_COLUMNS.len();
        let col = |c: usize| -> Vec<f64> {
            (0..zones.nz).map(|k| zones.aux[k * w + c]).collect()
        };
        Self {
            p_eos: col(0),
            opacity: col(1),
            grad_t: col(2),
            grad_r: col(3),
            grad_a: col(4),
            eps_nuc: col(5),
            mlt_vc: col(6),
            chi_rho: col(7),
            chi_t: col(8),
            cp: col(9),
        }
    }
}

/// Microphysics and burn inputs of selected zones, gathered from a state.
///
/// Densities and temperatures stay as natural logarithms; callers
/// exponentiate through their [`spyres_next_num::MathPolicy`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ZoneInputs {
    /// Selected zones (0-based, surface first), ascending.
    pub zones: Vec<usize>,
    /// ln(rho / (g cm^-3)) per selected zone.
    pub ln_rho: Vec<f64>,
    /// ln(T / K) per selected zone.
    pub ln_t: Vec<f64>,
    /// Mass fractions of the selected zones, species-major over them.
    pub x: SpeciesMajor,
    /// Time step (s) the inputs belong to.
    pub dt: f64,
}

/// Gathers the inputs of the zones `zones` (ascending, 0-based) of `state`.
///
/// # Errors
///
/// Returns [`CaptureError::Shape`] for a zone index outside the state.
pub fn zone_inputs(
    state: &State,
    zones: Vec<usize>,
) -> Result<ZoneInputs, CaptureError> {
    let nz = state.n_zones();
    if let Some(&bad) = zones.iter().find(|&&k| k >= nz) {
        return Err(CaptureError::Shape(format!(
            "zone {bad} outside {nz} zones"
        )));
    }
    let ns = state.x.n_species();
    let mut x = SpeciesMajor::zeros(ns, zones.len());
    for s in 0..ns {
        for (i, &k) in zones.iter().enumerate() {
            x.set(s, i, state.x.get(s, k));
        }
    }
    Ok(ZoneInputs {
        ln_rho: zones.iter().map(|&k| state.ln_rho[k]).collect(),
        ln_t: zones.iter().map(|&k| state.ln_t[k]).collect(),
        x,
        dt: state.dt,
        zones,
    })
}

/// Hot zones of `state`: those with `ln_t >= ln_t_min` (ln K), ascending.
#[must_use]
pub fn hot_zones(state: &State, ln_t_min: f64) -> Vec<usize> {
    (0..state.n_zones())
        .filter(|&k| state.ln_t[k] >= ln_t_min)
        .collect()
}
