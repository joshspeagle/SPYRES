// SPDX-License-Identifier: GPL-3.0-or-later
//! Structure equations of the star: a Lagrangian, hydrostatic,
//! backward-Euler discretisation on a staggered mesh.
//!
//! Zone `k = 0` is the surface and `k = n - 1` the centre. Cell `k` holds
//! `dm_k`, `ln rho_k`, `ln T_k` and the composition; its outer face holds
//! `ln r_k` and `L_k`; the inner face of the centre cell has `r = L = 0`.
//! `m_k = sum_{j >= k} dm_j` is the mass inside face `k`. Four rows per
//! zone, at the block positions of the unknowns they pair with:
//!
//! - **radius** (`ln r`): `ln r_k - ln(r_{k+1}^3 + 3 dm_k / (4 pi rho_k)) / 3`
//!   (mass conservation for the cell's volume);
//! - **luminosity** (`L`): `(L_k - L_{k+1} - dm_k (eps_nuc - eps_nu +
//!   eps_extra + eps_grav)) / L_scale`, the energy equation in its total
//!   internal-energy form (Kippenhahn, Weigert & Weiss 2012, eq. 4.26), with
//!   the backward-Euler `eps_grav = -(e_k - e_k^n) / dt - P_k (1/rho_k -
//!   1/rho_k^n) / dt`, where `e_k^n = e(rho_k^n, T_k^n, X_k)` is the
//!   start-of-step energy re-evaluated with the composition after the split
//!   burn and mixing, so a split composition jump does not enter `eps_grav`
//!   ([`EnergyForm::LocalWork`], the default); or MESA `26.4.1`'s `dedt`
//!   form ([`EnergyForm::TotalEnergy`]), `eps_grav = -(e_k - e_k^n) / dt -
//!   dpe_k / dt - (W_k - W_{k+1}) / dm_k`, with the change of the cell's
//!   specific potential energy and the work flux `W` through its faces;
//! - **hydrostatic** (`ln rho`), for `k >= 1`, `dP/dm = -G m / (4 pi r^4)`
//!   across the face: `(P_{k-1} - P_k + dP_hse) / P_face` with
//!   `dP_hse = G m_k dm_bar / (4 pi r_k^4)` and `dm_bar = (dm_{k-1} + dm_k)
//!   / 2`; for `k = 0`, `ln P_0` minus the grey boundary pressure at the
//!   centre of cell 0 ([`crate::atm::grey`]);
//! - **temperature gradient** (`ln T`), for `k >= 1`, `dln T/dm = grad_T
//!   dln P/dm` with the hydrostatic `dln P/dm`: `(T_{k-1} - T_k) / T_face +
//!   grad_T dP_hse / P_face`, with `grad_T` from the Henyey mixing-length
//!   theory ([`crate::mlt::mlt`]) at the face; for `k = 0`, `ln T_0` minus
//!   the grey boundary temperature.
//!
//! The pressure-difference form of the hydrostatic row, the expected
//! (hydrostatic) `dln P/dm` and the temperature difference over the face
//! temperature in the temperature row are the forms MESA uses by default
//! (`star/private/hydro_momentum.f90`, `hydro_temperature.f90:233-283`); a
//! first version with `ln P` differences differed from MESA's by
//! `O(dlnP^2 (dm_{k-1} - dm_k)/(dm_{k-1} + dm_k))` per face, a few `1e-4`,
//! which accumulates over hundreds of cells, and a version with `ln T`
//! differences by `(alfa - 1/2) x^2` per face (`x` the relative step of
//! `T`, `alfa = dm_{k-1} / (dm_{k-1} + dm_k)`), up to `9e-5`.
//!
//! Face values interpolate linearly in mass between the two cell centres
//! (`f_face = (f_{k-1} dm_k + f_k dm_{k-1}) / (dm_{k-1} + dm_k)`, also for
//! `T` and `rho`, as MESA's face weights do). All rows are dimensionless (`L_scale` is the largest
//! `|L|` at the start of the step). Composition is held fixed during the
//! solve (it is advanced by the split burn and mixing operators).
//!
//! Microphysics comes from the engine's shared providers ([`Derived`]: EOS,
//! opacity and neutrinos with partials in `ln rho` and `ln T`; oracles over
//! the frozen leaf crates) and from this component's network provider (the
//! compiled network of `#2228`). The Jacobian is assembled exactly by the
//! chain rule through those partials (composition partials are not needed:
//! composition is not a Newton unknown), using a 12-partial dual number
//! over the three zones of the stencil.

use spyres_next_micro::timers::{self, Slot};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use spyres_next_engine::assembly::{AssemblyCtx, RowContributor};
use spyres_next_engine::error::{
    ConfigError, EngineError, MicroError, SolveError,
};
use spyres_next_engine::extras::{Extras, NoExtras};
use spyres_next_engine::kernel::ZoneSample;
use spyres_next_engine::mesh::MassMap;
use spyres_next_engine::micro::{
    BatchKey, EosOut, Field, NetOut, Provider, ThermoBatch,
};
use spyres_next_engine::physics::{declare_hydrostatic, OwnedFields, Physics};
use spyres_next_engine::products::StepProducts;
use spyres_next_engine::state::{
    Derived, Layout, LayoutBuilder, RemapPolicy, SpeciesMajor, State,
    StructVar, VarClass,
};
use spyres_next_engine::Component;
use spyres_next_micro::OracleEos;
use spyres_next_micro::OracleKap;
use spyres_next_micro::OracleNeu;
use spyres_next_net::provider::{EpsOnly, NetHints};
use spyres_next_num::{
    BlockTridiagonal, CostCounters, Exact, MathPolicy, Plain, Real,
};

use crate::atm::grey;
use crate::consts::{FOUR_PI, G, L_SUN};
use crate::conv_speed::{kernel, TdcStart};
use crate::dual::Dual;
use crate::mlt::{
    mlt_criterion, mlt_criterion_with, no_mixing, Convection, FaceIn, FaceOut,
    MixClass, MltOption,
};
use crate::species::{Species, StarNetwork};
use crate::surface::{Surface, SurfaceError};
use crate::tdc::{TdcError, TdcStep};
use crate::velocity;

mod u_path;
pub use u_path::Riemann;

/// [`Riemann::MESA_DEFAULTS`], read only where [`StarStructure::riemann`]
/// is unset (never in a row).
const RIEMANN_DEFAULT: Riemann = Riemann::MESA_DEFAULTS;

/// Why a zone's rows could not be formed: a TDC failure at a face, or a
/// surface state the atmosphere cannot serve. Both are recoverable
/// ([`failure`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowError {
    /// The TDC kernel failed ([`crate::conv_speed::failure`]).
    Tdc(TdcError),
    /// The atmosphere failed ([`crate::surface::SurfaceError`]).
    Surface(SurfaceError),
    /// The HLLC face problem had no wave speed (`u_flag`,
    /// [`crate::riemann::BadFace`]).
    Riemann,
    /// The local `w_div_wc_flag` solve produced a non-finite or invalid
    /// result (`solver_support.f90:1276-1292`).
    WDivWc,
}

impl From<TdcError> for RowError {
    fn from(e: TdcError) -> Self {
        Self::Tdc(e)
    }
}

impl From<SurfaceError> for RowError {
    fn from(e: SurfaceError) -> Self {
        Self::Surface(e)
    }
}

/// A row failure at zone `zone` as a recoverable solve failure, so the
/// step is retried shorter: a TDC failure as
/// [`crate::conv_speed::failure`], an atmosphere failure as MESA's `ierr`
/// from `get_surf_PT`, which fails the solver iteration
/// (`star/private/hydro_eqns.f90`, `PT_eqns_surf`).
fn failure(e: impl Into<RowError>, zone: usize) -> SolveError {
    match e.into() {
        RowError::Tdc(t) => crate::conv_speed::failure(t, zone),
        RowError::Surface(a) => SolveError::Micro(MicroError::OutOfDomain {
            provider: match a {
                SurfaceError::NonPositive => {
                    "atmosphere (L, R or M not positive)"
                }
                SurfaceError::NonFinite => "atmosphere (non-finite value)",
                SurfaceError::Microphysics => {
                    "atmosphere (EOS or opacity failed at a point of it)"
                }
                SurfaceError::NotConverged => {
                    "atmosphere (opacity iteration or integration did not finish)"
                }
                SurfaceError::Unavailable => {
                    "atmosphere (no solve for this opacity choice)"
                }
                SurfaceError::Table(t) => t.describe(),
            },
            zone,
        }),
        // MESA's `ierr` from `do1_uface_and_Pface` fails the iteration
        // (`hydro_riemann.f90:404-414`).
        RowError::Riemann => SolveError::Micro(MicroError::OutOfDomain {
            provider: "HLLC face (no wave speed)",
            zone,
        }),
        RowError::WDivWc => SolveError::Micro(MicroError::OutOfDomain {
            provider: "w_div_wc (non-finite Roche solve)",
            zone,
        }),
    }
}

/// The energy form a step solves (`#2225`): the total-energy form
/// ([`EnergyForm::TotalEnergy`]) while the step adds mass, when `on`, in
/// place of the asked [`EnergyForm::LocalWork`] or [`EnergyForm::EpsGrav`];
/// otherwise `asked`. A step adds mass when it carries a mass map
/// (`mass_change`) and its total mass `m_end` exceeds `m_start` (g).
///
/// Departure from MESA (`#2398`): with gas added, the local forms take each cell's start state from
/// the same cell index, which sat up to `Mdot dt` deeper, and lose a fixed
/// fraction of the compression heating of the outer `1` to `4.3 Mdot dt`
/// (the `eps_mdot` region): the surface luminosity converges as about
/// `dt^0.4`. The total-energy form returns that heat in the cells below and
/// converges as about `dt^1.3`, to the same limit (a departure from MESA's
/// `eps_grav` option, judged by its own converged answer).
#[must_use]
///
/// A step counts as adding gas when its mass map records a positive applied
/// rate ([`MassMap::mdot`]), not when the end mass exceeds the start mass:
/// at `Mdot dt` below the rounding of the total mass the two masses can be
/// equal, and the step must not change its equation for that.
pub fn accretion_form(
    asked: EnergyForm,
    on: bool,
    map: Option<&MassMap>,
) -> EnergyForm {
    if on
        && map.is_some_and(|m| m.mdot > 0.0)
        && asked != EnergyForm::TotalEnergy
    {
        EnergyForm::TotalEnergy
    } else {
        asked
    }
}

/// Total mass of `state` (g): its cells and the inner boundary's mass.
#[must_use]
pub fn total_mass(state: &State) -> f64 {
    state.dm.iter().sum::<f64>() + state.inner.m
}

/// Form of the work and gravitational terms of the energy equation
/// (`#2225`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum EnergyForm {
    /// `eps_grav = -(e - e^n)/dt - P_k (1/rho_k - 1/rho_k^n)/dt`, the
    /// pressure work of each cell at the end of the step. Backward Euler
    /// in the work: over a step in which `ln P` changes by `d`, the
    /// compression heating is too large by about `d/2` of the work
    /// (measured 7% on a contracting pre-main-sequence step).
    #[default]
    LocalWork,
    /// MESA `26.4.1`'s `dedt` form (`star/private/hydro_energy.f90:102-112`,
    /// `energy_eqn_option = 'dedt'`, no velocity): `de/dt + dpe/dt +
    /// (W_k - W_{k+1})/dm_k`, with the cell's specific potential energy
    /// `pe_k = -G (m_k / r_k + m_{k+1} / r_{k+1}) / 2`
    /// (`star_utils.f90:2232`, `cell_specific_PE_qp`) and the work flux
    /// through face `k`, `W_k = P_face,k 4 pi r_k^2 (r_k - r_k^n) / dt`
    /// (`hydro_energy.f90:614`, `eval1_work`, and `:790`), `P_face` the
    /// mass-weighted mean of the two cells' end-of-step pressures (the
    /// outer cell's own at the surface). The work telescopes, so the
    /// change of internal plus gravitational energy over the star equals
    /// `dt (sum dm eps - L_surf - W_0)` exactly. `dpe` is written as a
    /// difference, `G m (r - r^n) / (r r^n)` per face, so it needs no
    /// extended precision.
    TotalEnergy,
    /// MESA `26.4.1`'s `eps_grav` form as a relax solves it
    /// (`no_dedt_form_during_relax`, `hydro_energy.f90:400-403`;
    /// `do_std_eps_grav`, `eps_grav.f90:122-200`, with `theta = 1` since
    /// MESA does not time-centre during a relax):
    /// `eps_grav = -T c_P ((1 - grad_ad chi_T) dlnT/dt - grad_ad chi_rho
    /// dln rho/dt)`, with `T`, `c_P`, `grad_ad`, `chi_T`, `chi_rho` at the
    /// end of the step and `d ln x/dt = (ln x - ln x_start)/dt`. No
    /// potential-energy, work or kinetic term (`hydro_energy.f90:102-104`).
    /// Not provided, so left out: the latent-heat term (the EOS here gives
    /// no `latent_ddlnT`, `latent_ddlnRho`), the composition term
    /// (`include_composition_in_eps_grav`, `eps_grav.f90:262-399`) and the
    /// `-T ds/dt` branch for cells on the PC EOS (`:87-103`). Refused with
    /// face velocities and after a mass change of the cells' start
    /// (`#2225`; lab, used only by relaxes behind
    /// [`crate::StarConfig::relax_eps_grav_form`]).
    EpsGrav,
}

/// The work through a face in [`EnergyForm::TotalEnergy`] (lab, `#2398`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub enum TotalWork {
    /// The end pressure over `4 pi r^2 dr` (MESA's backward Euler).
    #[default]
    EndPressure,
    /// The end pressure over the volume swept,
    /// `4 pi (r^2 + r r_start + r_start^2) dr / 3` (a departure; control
    /// for [`TotalWork::TimeCentred`]).
    SweptVolume,
    /// `theta P + (1 - theta) P_start` over the volume swept (a
    /// departure): at `theta = 0.5` second order in the step for the work
    /// of a steady compression; above it, first order with
    /// `(theta - 0.5) / 0.5` of the end pressure's error, and damped.
    TimeCentred {
        /// The end pressure's weight, in `[0.5, 1]`.
        theta: f64,
    },
}

impl TotalWork {
    /// The start pressure's weight `1 - theta` under
    /// [`TotalWork::TimeCentred`]; `None` otherwise.
    #[must_use]
    pub fn start_share(self) -> Option<f64> {
        match self {
            Self::TimeCentred { theta } => Some(1.0 - theta),
            _ => None,
        }
    }
}

/// Time discretisation of the energy equation's `e`, `pe` and work terms
/// (`#2225`, a departure from MESA `26.4.1`, which uses backward Euler).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum TimeScheme {
    /// Backward Euler: `D[y] = (y - y^n) / dt` (MESA).
    #[default]
    BackwardEuler,
    /// Variable-step BDF2 in [`EnergyForm::TotalEnergy`] with the held
    /// start energy: `D[y] = (a (y - y^n) - b (y^n - y^{n-1})) / dt`,
    /// `a = (1 + 2w) / (1 + w)`, `b = w^2 / (1 + w)`, `w = dt / dt_prev`,
    /// for `e`, `pe` and the face displacement in the work flux; the
    /// sources and `L` stay at the end of the step. The previous step's
    /// changes are held per cell (`e^n - e^{n-1}`, carried through a
    /// remesh as a conserved quantity) and per face (`r^{n-1}` at the same
    /// mass coordinate). Backward Euler on the first step, when `w`
    /// exceeds [`BDF2_MAX_RATIO`], and when the history cannot be placed
    /// on the mesh; a retry after a rejected try is decided like any other
    /// try (by its own `w`). Backward Euler also for a whole step whose
    /// carried change turns against the change before it: when cells where
    /// `e^n - e^{n-1}` and `e^{n-1} - e^{n-2}` differ in sign hold more than
    /// the share `bdf_flip_share` of `sum dm |e^n - e^{n-1}|`
    /// ([`bdf2_flip_share`]); the history is then a transient (a remesh's
    /// relaxation), not a trend. Second order in the step.
    Bdf2,
}

/// Largest step ratio `dt / dt_prev` at which [`TimeScheme::Bdf2`] is
/// used (variable-step BDF2 is zero-stable below `1 + sqrt 2`).
pub const BDF2_MAX_RATIO: f64 = 1.5;

/// The scheme of one try of [`TimeScheme::Bdf2`]: the weights `(a, b)`
/// of [`bdf2_weights`], or why backward Euler. `history` is the previous
/// step `dt_prev` (s) when the step's history is placed on this mesh, or
/// why it is not (`first step`, `no history on this mesh`); `dt` is the
/// try's step (s). The choice depends on nothing else: a retry after a
/// rejected try (or after several) is decided by its own step ratio
/// `dt / dt_prev` like any try (`#2225`).
///
/// # Errors
///
/// The reason for backward Euler: the history's reason, or `step ratio`
/// when `dt / dt_prev` exceeds [`BDF2_MAX_RATIO`] or is not a number.
pub fn bdf2_choice(
    history: Result<f64, &'static str>,
    dt: f64,
) -> Result<(f64, f64), &'static str> {
    let dt_prev = history?;
    if !two_step_ratio_allowed(dt, dt_prev) {
        return Err("step ratio");
    }
    Ok(bdf2_weights(dt / dt_prev))
}

/// Whether a step `dt` after one of `dt_prev` (both s) may use two-step
/// weights: at most [`BDF2_MAX_RATIO`] times as long, false for NaN. The one
/// limit of both halves of the two-step rule, fuel and heat. Compared as a
/// product, so that a step grown by exactly that factor passes whatever the
/// rounding of the quotient.
#[must_use]
pub fn two_step_ratio_allowed(dt: f64, dt_prev: f64) -> bool {
    dt <= BDF2_MAX_RATIO * dt_prev
}

/// The BDF2 weights `(a, b)` of step ratio `w = dt / dt_prev`.
#[must_use]
pub fn bdf2_weights(w: f64) -> (f64, f64) {
    ((1.0 + 2.0 * w) / (1.0 + w), w * w / (1.0 + w))
}

/// Default of `bdf_flip_share` ([`TimeScheme::Bdf2`]'s whole-step order
/// choice, `#2225`). Measured on a contracting planet: steady steps turn
/// at most 0.7 % of the change (99th percentile), the relaxation after a
/// large remesh 38 % and 57 %; the default sits between.
pub const BDF2_FLIP_SHARE: f64 = 0.2;

/// The share of the carried change that turns against the change before
/// it: `sum dm |de|` over the cells where `de * de_prev < 0`, over `sum dm
/// |de|` over all cells. `de` is `e^n - e^{n-1}` and `de_prev` `e^{n-1} -
/// e^{n-2}` per cell (erg g^-1) on one mesh, `m_face` that mesh's face
/// masses from the surface ([`face_masses`], g; cell `k` holds `m_face[k] -
/// m_face[k + 1]`). `0` when nothing changed.
///
/// A step ratio only scales `de_prev`, so it does not enter.
#[must_use]
pub fn bdf2_flip_share(de: &[f64], de_prev: &[f64], m_face: &[f64]) -> f64 {
    let n = de.len().min(de_prev.len()).min(m_face.len());
    let (mut flip, mut all) = (0.0_f64, 0.0_f64);
    for k in 0..n {
        let dm = m_face[k] - m_face.get(k + 1).copied().unwrap_or(0.0);
        let w = dm * de[k].abs();
        all += w;
        if de[k] * de_prev[k] < 0.0 {
            flip += w;
        }
    }
    if all > 0.0 {
        flip / all
    } else {
        0.0
    }
}

/// Unknowns per zone of the structure-only layout.
pub const NV: usize = 4;
/// Partials of the stencil dual: three zones of [`NV`] unknowns.
const NS: usize = 3 * NV;

type D12<P> = Dual<P, NS>;

/// Block positions of the four structure unknowns (and of their rows).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Offsets {
    /// `ln rho` (hydrostatic row).
    pub rho: usize,
    /// `ln T` (temperature-gradient row).
    pub t: usize,
    /// `ln r` (radius row).
    pub r: usize,
    /// `L` (luminosity row).
    pub l: usize,
}

impl Offsets {
    /// Reads the offsets from a layout, which must hold exactly the four
    /// hydrostatic unknowns.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Shape`] for any other layout.
    pub fn of(
        layout: &spyres_next_engine::state::Layout,
    ) -> Result<Self, SolveError> {
        let get = |v| layout.offset(VarClass::Structure(v));
        match (
            layout.block_size(),
            get(StructVar::LnRho),
            get(StructVar::LnT),
            get(StructVar::LnR),
            get(StructVar::Lum),
        ) {
            (NV, Some(rho), Some(t), Some(r), Some(l)) => {
                Ok(Self { rho, t, r, l })
            }
            (b, ..) => Err(SolveError::Shape {
                expected: NV,
                got: b,
            }),
        }
    }
}

/// Cell quantities entering the rows, as scalars of type `R`.
#[derive(Debug, Clone, Copy)]
pub struct Cell<R> {
    /// ln rho.
    pub ln_rho: R,
    /// ln T.
    pub ln_t: R,
    /// ln P (total).
    pub ln_p: R,
    /// Specific internal energy (erg g^-1).
    pub e: R,
    /// Adiabatic gradient.
    pub grad_ad: R,
    /// Specific heat at constant pressure.
    pub cp: R,
    /// `chi_rho = (d ln P / d ln rho)_T`.
    pub chi_rho: R,
    /// `chi_T = (d ln P / d ln T)_rho`.
    pub chi_t: R,
    /// Opacity.
    pub kap: R,
    /// `eps_nuc - eps_neu` (erg g^-1 s^-1).
    pub eps: R,
    /// ln r at the outer face.
    pub ln_r: R,
    /// L at the outer face.
    pub lum: R,
}

/// Per-iteration microphysics of every cell, values and partials.
pub struct CellData<'a> {
    /// State the microphysics belongs to.
    pub trial: &'a State,
    /// EOS, opacity and neutrinos of `trial`.
    pub derived: &'a Derived,
    /// Network output of `trial` (only `eps_nuc` is read), if any.
    pub net: Option<&'a NetOut>,
    /// Start-of-step thermal neutrino loss (erg g^-1 s^-1) per cell when
    /// time-centred (`hydro_energy.f90:241-245`); `None` uses the end value.
    pub eps_neu_start: Option<&'a [f64]>,
}

impl CellData<'_> {
    fn eps(&self, k: usize) -> (f64, f64, f64) {
        let nu = &self.derived.neu.eps_neu;
        let (e, dr, dt) = self.net.map_or((0.0, 0.0, 0.0), |n| {
            let f = &n.eps_nuc;
            (f.val[k], f.d_ln_rho[k], f.d_ln_t[k])
        });
        match self.eps_neu_start {
            Some(s) => (
                e - 0.5 * (s[k] + nu.val[k]),
                dr - 0.5 * nu.d_ln_rho[k],
                dt - 0.5 * nu.d_ln_t[k],
            ),
            None => (e - nu.val[k], dr - nu.d_ln_rho[k], dt - nu.d_ln_t[k]),
        }
    }

    /// Cell `k` as plain values.
    #[must_use]
    pub fn plain<P: MathPolicy>(&self, k: usize) -> Cell<Plain<P>> {
        let v = |f: &Field| Plain::new(f.val[k]);
        let d = self.derived;
        Cell {
            ln_rho: Plain::new(self.trial.ln_rho[k]),
            ln_t: Plain::new(self.trial.ln_t[k]),
            ln_p: v(&d.eos.ln_p),
            e: v(&d.eos.e),
            grad_ad: v(&d.eos.grad_ad),
            cp: v(&d.eos.cp),
            chi_rho: v(&d.eos.chi_rho),
            chi_t: v(&d.eos.chi_t),
            kap: v(&d.kap.kap),
            eps: Plain::new(self.eps(k).0),
            ln_r: Plain::new(self.trial.ln_r[k]),
            lum: Plain::new(self.trial.lum[k]),
        }
    }

    /// Cell `k` at stencil position `s` (0 outer neighbour, 1 own zone,
    /// 2 inner neighbour), with partials in the stencil slots.
    fn dual<P: MathPolicy>(
        &self,
        k: usize,
        s: usize,
        o: Offsets,
    ) -> Cell<D12<P>> {
        let (sr, st) = (s * NV + o.rho, s * NV + o.t);
        let lift = |f: &Field| {
            D12::<P>::with_partials(
                f.val[k],
                &[sr, st],
                &[f.d_ln_rho[k], f.d_ln_t[k]],
            )
        };
        let d = self.derived;
        let (e, er, et) = self.eps(k);
        Cell {
            ln_rho: D12::var(self.trial.ln_rho[k], sr),
            ln_t: D12::var(self.trial.ln_t[k], st),
            ln_p: lift(&d.eos.ln_p),
            e: lift(&d.eos.e),
            grad_ad: lift(&d.eos.grad_ad),
            cp: lift(&d.eos.cp),
            chi_rho: lift(&d.eos.chi_rho),
            chi_t: lift(&d.eos.chi_t),
            kap: lift(&d.kap.kap),
            eps: D12::with_partials(e, &[sr, st], &[er, et]),
            ln_r: D12::var(self.trial.ln_r[k], s * NV + o.r),
            lum: D12::var(self.trial.lum[k], s * NV + o.l),
        }
    }

    /// Cell `k`'s row inputs, owned.
    fn packed(&self, k: usize) -> CellIn {
        let d = self.derived;
        let f = |f: &Field| [f.val[k], f.d_ln_rho[k], f.d_ln_t[k]];
        let (e, er, et) = self.eps(k);
        CellIn {
            ln_rho: self.trial.ln_rho[k],
            ln_t: self.trial.ln_t[k],
            ln_r: self.trial.ln_r[k],
            lum: self.trial.lum[k],
            f: [
                f(&d.eos.ln_p),
                f(&d.eos.e),
                f(&d.eos.grad_ad),
                f(&d.eos.cp),
                f(&d.eos.chi_rho),
                f(&d.eos.chi_t),
                f(&d.kap.kap),
                [e, er, et],
            ],
        }
    }
}

/// One cell's row inputs, owned so pool tasks can hold them (`#2225`):
/// the unknowns, and value, `d/d ln rho` and `d/d ln T` of ln P, e,
/// `grad_ad`, cp, `chi_rho`, `chi_T`, kap and `eps_nuc - eps_neu`, in that
/// order.
#[derive(Debug, Clone, Copy)]
struct CellIn {
    ln_rho: f64,
    ln_t: f64,
    ln_r: f64,
    lum: f64,
    f: [[f64; 3]; 8],
}

impl CellIn {
    /// As plain values.
    fn plain<P: MathPolicy>(&self) -> Cell<Plain<P>> {
        let v = |i: usize| Plain::new(self.f[i][0]);
        Cell {
            ln_rho: Plain::new(self.ln_rho),
            ln_t: Plain::new(self.ln_t),
            ln_p: v(0),
            e: v(1),
            grad_ad: v(2),
            cp: v(3),
            chi_rho: v(4),
            chi_t: v(5),
            kap: v(6),
            eps: v(7),
            ln_r: Plain::new(self.ln_r),
            lum: Plain::new(self.lum),
        }
    }

    /// At stencil position `s`, with partials in the stencil slots.
    fn dual<P: MathPolicy>(&self, s: usize, o: Offsets) -> Cell<D12<P>> {
        let (sr, st) = (s * NV + o.rho, s * NV + o.t);
        let lift = |i: usize| {
            let [v, dr, dt] = self.f[i];
            D12::<P>::with_partials(v, &[sr, st], &[dr, dt])
        };
        Cell {
            ln_rho: D12::var(self.ln_rho, sr),
            ln_t: D12::var(self.ln_t, st),
            ln_p: lift(0),
            e: lift(1),
            grad_ad: lift(2),
            cp: lift(3),
            chi_rho: lift(4),
            chi_t: lift(5),
            kap: lift(6),
            eps: lift(7),
            ln_r: D12::var(self.ln_r, s * NV + o.r),
            lum: D12::var(self.lum, s * NV + o.l),
        }
    }
}

/// Zones per pool task of the row assembly (`#2225`).
const ROW_CHUNK: usize = 64;

/// `row(z, out, own, inn)` of every zone in `zones` (of `nz`), on the
/// pool in tasks of [`ROW_CHUNK`] zones, returned per task in zone order;
/// every zone is computed on its own, so the result is the same for any
/// thread count (`#2225`).
fn rows_on_pool<T, F>(
    zones: std::ops::Range<usize>,
    nz: usize,
    consts: Vec<ZoneConst>,
    cells: Vec<CellIn>,
    row: F,
) -> Vec<Vec<T>>
where
    T: Send + 'static,
    F: Fn(&ZoneConst, Option<&CellIn>, &CellIn, Option<&CellIn>) -> T
        + Send
        + Sync
        + 'static,
{
    let lo = zones.start;
    let c0 = lo.saturating_sub(1);
    let n = zones.len();
    spyres_next_micro::pool::map_chunks(
        spyres_next_micro::pool::global(),
        n.div_ceil(ROW_CHUNK),
        move |c| {
            (c * ROW_CHUNK..((c + 1) * ROW_CHUNK).min(n))
                .map(|i| {
                    let k = lo + i;
                    let cell = |k: usize| &cells[k - c0];
                    row(
                        &consts[i],
                        (k > 0).then(|| cell(k - 1)),
                        cell(k),
                        (k + 1 < nz).then(|| cell(k + 1)),
                    )
                })
                .collect::<Vec<T>>()
        },
    )
}

/// Convection at face `k >= 1` between cells `out` (`k - 1`) and `own`
/// (`k`), with cell masses `dm_out`, `dm`, mass `m_face` inside the face
/// and the held composition term `glc` of the Ledoux criterion (read only
/// under [`crate::mlt::Criterion::Ledoux`]). Returns the face pressure and
/// the convection output.
#[inline]
pub fn face_convection<R: Real>(
    out: &Cell<R>,
    own: &Cell<R>,
    dm_out: f64,
    dm: f64,
    m_face: f64,
    conv: Convection,
    glc: f64,
) -> (R, FaceOut<R>) {
    let (p, f, _) = face_mixing(out, own, dm_out, dm, m_face, conv, glc, 1.0);
    (p, f)
}

/// [`face_convection`] with the face's mixing class and the factor
/// `gradr_factor` on its radiative gradient ([`FaceIn::gradr_factor`]; `1`
/// without rotation).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn face_mixing<R: Real>(
    out: &Cell<R>,
    own: &Cell<R>,
    dm_out: f64,
    dm: f64,
    m_face: f64,
    conv: Convection,
    glc: f64,
    gradr_factor: f64,
) -> (R, FaceOut<R>, MixClass) {
    let face =
        face_in(out, own, out.ln_t.exp(), own.ln_t.exp(), dm_out, dm, m_face)
            .with_gradr_factor(gradr_factor);
    let (f, class) = mlt_criterion(&face, &conv, glc);
    (face.p, f, class)
}

/// [`face_mixing`] with the face's time-dependent convection context
/// ([`crate::mlt::mlt_criterion_with`]), the factor `gradr_factor` on
/// its radiative gradient and the face's gravitational constant `cgrav`
/// ([`crate::cgrav`]).
///
/// # Errors
///
/// The TDC kernel's failure.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn face_mixing_with<R: Real>(
    out: &Cell<R>,
    own: &Cell<R>,
    dm_out: f64,
    dm: f64,
    m_face: f64,
    conv: Convection,
    glc: f64,
    tdc: Option<&TdcStep>,
    gradr_factor: f64,
    cgrav: f64,
) -> Result<(R, FaceOut<R>, MixClass), TdcError> {
    face_mixing_thermo(
        out,
        own,
        dm_out,
        dm,
        m_face,
        conv,
        glc,
        tdc,
        gradr_factor,
        None,
        cgrav,
    )
}

/// [`face_mixing_with`] with the face's composition for thermohaline
/// mixing other than `'Kippenhahn'` ([`crate::mlt::FaceIn::thermo`]).
///
/// # Errors
///
/// The TDC kernel's failure.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn face_mixing_thermo<R: Real>(
    out: &Cell<R>,
    own: &Cell<R>,
    dm_out: f64,
    dm: f64,
    m_face: f64,
    conv: Convection,
    glc: f64,
    tdc: Option<&TdcStep>,
    gradr_factor: f64,
    thermo: Option<crate::mlt::ThermoFace>,
    cgrav: f64,
) -> Result<(R, FaceOut<R>, MixClass), TdcError> {
    let face =
        face_in(out, own, out.ln_t.exp(), own.ln_t.exp(), dm_out, dm, m_face)
            .with_gradr_factor(gradr_factor)
            .with_thermo(thermo)
            .with_cgrav(cgrav);
    let (f, class) =
        mlt_criterion_with(&face, &conv, glc, tdc.map(|s| (s, kernel::<R>())))?;
    Ok((face.p, f, class))
}

/// The mixing-length inputs at face `k >= 1` between cells `out` and `own`
/// (temperatures `t_out`, `t_own` in K, masses `dm_out`, `dm` in g, mass
/// `m_face` inside the face), each interpolated linearly in mass between
/// the two cell centres.
#[inline]
fn face_in<R: Real>(
    out: &Cell<R>,
    own: &Cell<R>,
    t_out: R,
    t_own: R,
    dm_out: f64,
    dm: f64,
    m_face: f64,
) -> FaceIn<R> {
    let c = R::cst;
    let (wo, wi) = (dm / (dm_out + dm), dm_out / (dm_out + dm));
    let mix = |a: R, b: R| c(wo) * a + c(wi) * b;
    FaceIn {
        t: mix(t_out, t_own),
        rho: mix(out.ln_rho.exp(), own.ln_rho.exp()),
        p: mix(out.ln_p.exp(), own.ln_p.exp()),
        kap: mix(out.kap, own.kap),
        cp: mix(out.cp, own.cp),
        grad_ad: mix(out.grad_ad, own.grad_ad),
        chi_rho: mix(out.chi_rho, own.chi_rho),
        chi_t: mix(out.chi_t, own.chi_t),
        m: m_face,
        r: own.ln_r.exp(),
        lum: own.lum,
        gradr_factor: R::cst(1.0),
        starspot: None,
        thermo: None,
        cgrav: G,
    }
}

/// The mixing-length inputs at the face between cells `out` and `own` of
/// masses `dm_out` and `dm` (g), with mass `m_face` (g) inside the face, by
/// the rows' face formula; for oracles that feed both sides the same cell
/// values (`#2225`).
#[must_use]
pub fn face_inputs_of<R: Real>(
    out: &Cell<R>,
    own: &Cell<R>,
    dm_out: f64,
    dm: f64,
    m_face: f64,
) -> FaceIn<R> {
    face_in(out, own, out.ln_t.exp(), own.ln_t.exp(), dm_out, dm, m_face)
}

/// The mixing-length inputs at face `k >= 1` of `data`'s state as the
/// rows form them, between cells `k - 1` and `k`, with mass `m_face` (g)
/// inside the face; for oracles against MESA's `get_*_face`
/// (`star/private/star_utils.f90:3785-3938`, `#2225`).
#[must_use]
pub fn face_inputs<P: MathPolicy>(
    data: &CellData<'_>,
    k: usize,
    m_face: f64,
) -> FaceIn<Plain<P>> {
    let (out, own) = (data.plain::<P>(k - 1), data.plain::<P>(k));
    let dm = &data.trial.dm;
    face_in(
        &out,
        &own,
        out.ln_t.exp(),
        own.ln_t.exp(),
        dm[k - 1],
        dm[k],
        m_face,
    )
}

/// Constants of one zone's rows.
#[derive(Clone, Copy)]
struct ZoneConst {
    dm: f64,
    dm_out: f64,
    /// Mass inside the zone's outer face, `M_center` included (g; MESA's
    /// `m(k)`).
    m_face: f64,
    /// The star's mass, `M_center` included (g).
    mass: f64,
    /// At the innermost zone, the inner boundary's `R_center^3` (cm^3) and
    /// `L_center` (erg s^-1), constants of the step as in MESA
    /// (`hydro_eqns.f90:567-570`, `auto_diff_support.f90:897-910`); 0 at
    /// a true centre and unread elsewhere (`#2225` G18).
    r3_center: f64,
    l_center: f64,
    /// Leading double-double `ln(R_center)` (`hi`) when `r3_center > 0.0`,
    /// for cancellation-free `volume_row` at the innermost cell; `0.0`
    /// otherwise (its `lo` sits in `ln_r_lo_in`).
    ln_r_center_hi: f64,
    /// Trailing double-double part of `ln r` (start `lo0` + Newton `ctx.low`)
    /// at the zone's outer and inner faces (`ln_r_center_lo` at an inner
    /// boundary with `r3_center > 0.0`).
    ln_r_lo_own: f64,
    ln_r_lo_in: f64,
    /// Moving inner-boundary work `4 pi R_center^2 Peos_start(nz) v_center`
    /// (`erg s^-1`, `hydro_energy.f90:643`), `0.0` at a fixed centre or
    /// outside the innermost zone.
    inner_work: f64,
    e_start: f64,
    rho_start: f64,
    /// Start-of-step pressure (dyn cm^-2) when time-centred
    /// [`EnergyForm::LocalWork`] is enabled (`use_time_centered_eps_grav`).
    p_start: Option<f64>,
    /// The constants of [`EnergyForm::TotalEnergy`] (`None`: local work).
    total: Option<TotalConst>,
    /// [`EnergyForm::EpsGrav`]: the cell's start `(ln rho, ln T)`.
    eps_grav_start: Option<(f64, f64)>,
    /// Face velocities ([`crate::velocity`]; `None`: none).
    vel: Option<VelZone>,
    dt: f64,
    l_scale: f64,
    /// Per-cell mass-change heating rate (`erg g^-1 s^-1`; `0.0` when off).
    eps_mdot: f64,
    /// Net anti-symmetric enthalpy rate carried by convective/turbulent
    /// composition mixing (`erg s^-1`, `H_k - H_{k+1}`; `0.0` when off).
    mix_heat: f64,
    conv: Convection,
    /// Held composition term of the Ledoux criterion at the zone's outer
    /// face (0 without one).
    glc: f64,
    /// Heat from element diffusion added to the zone's sources
    /// (erg g^-1 s^-1; [`StarStructure::diffusion_heat`]), 0 without.
    eps_diffusion: f64,
    /// Gravitational constant at the zone's outer face (cm^3 g^-1 s^-2):
    /// [`G`], or the case's `cgrav(k)` held for the try ([`crate::cgrav`]).
    cgrav: f64,
    /// Irradiation heat of the zone at the iterate's surface radius
    /// (erg g^-1 s^-1; [`crate::irradiation`]), 0 without.
    irradiation_heat: f64,
    /// Entropy-relax heating rate (`erg g^-1 s^-1`;
    /// [`crate::relax_profiles::EntropyRelaxHeat`]), 0 without.
    entropy_heat: f64,
    /// Extra heat from user `Extras::extra_heat`, evaluated once per step
    /// before the solve with plain start values (zero partials;
    /// `evolve.f90:1649`).
    extra_heat_held: f64,
    /// Extra heating from `relax_entropy` (erg g^-1 s^-1;
    /// [`crate::relax_ops::RelaxEntropyHeat`]), 0 without.
    relax_extra_heat: f64,
    /// The outer cell's opacity at the start of the step (cm^2 g^-1), the
    /// irradiated atmosphere's `'fixed'` opacity (read at zone 0).
    kap_start_surface: f64,
    surface_half_cell: bool,
    momentum_outer_bc: bool,
    /// The outer boundary (read at zone 0).
    surface: Surface,
    /// At zone 0: the parts of the atmosphere at the trial's surface
    /// state that are computed outside the rows.
    atm: ZoneAtm,
    /// Time-dependent convection at the zone's outer face (`None`: the
    /// local theory, [`crate::mlt::mlt_criterion_with`]).
    tdc: Option<TdcStep>,
    /// The zone's outer face is latched radiative
    /// ([`crate::sticky::GradrSticky`]).
    sticky: bool,
    /// The class of the try's no-mixing mask at the zone's outer face
    /// (`None`: not masked; [`crate::mixing::mask_class`]).
    masked: Option<MixClass>,
    /// The held `fp_rot` at the zone's outer face on gravity in the
    /// momentum and temperature rows (`None`: no rotation correction).
    fp: Option<f64>,
    /// Analytical `d(fp_rot) / d(ln R)` under `w_div_wc_flag` (`0.0` off).
    fp_dlnr: f64,
    /// The held factor on the radiative gradient at the zone's outer face
    /// ([`FaceIn::gradr_factor`]; `1` without rotation), times the `T_tau`
    /// factor of the iterate under `use_T_tau_gradr_factor`
    /// ([`StarStructure::t_tau_gradr_factor`]).
    gradr_factor: f64,
    /// Analytical `d(gradr_factor) / d(ln R)` under `w_div_wc_flag` (`0.0`
    /// off), already scaled by any `T_tau` `ph.gradr[k]` multiplier.
    gradr_dlnr: f64,
    /// Reference `ln R` of the current Newton iterate for `w_div_wc_flag`
    /// linearization (`0.0` when `fp_dlnr == 0 && gradr_dlnr == 0`).
    ln_r_ref: f64,
    /// Set when the local `w_div_wc_flag` solve fails (recoverable retry).
    w_div_wc_bad: bool,
    /// Optional starspot settings (`do_starspots`, `fspot`, `xspot`) for the
    /// surface luminosity tweak (`star/private/starspots.f90:68-102`).
    starspots: Option<crate::mlt::Starspots>,
    /// Precomputed per-step starspot `gradr` tweak (`None` during relax, on
    /// the first model of a run, or when starspots are off).
    starspot_face: Option<crate::mlt::StarspotFace>,
    /// At zone 0: the photosphere's radius over the surface radius of the
    /// iterate under a `T_tau` boundary with `tau_factor < 1`
    /// ([`crate::photosphere`]); 1 otherwise.
    phot: f64,
    /// The try's reduction of the superadiabatic excess
    /// ([`crate::gradt_excess`]; `None`: off).
    excess: Option<crate::gradt_excess::Held>,
    /// Optional per-face `adjust_mlt_gradT_fraction` in `[0, 1]`
    /// (`f * grad_ad + (1 - f) * grad_rad`; `None`: unadjusted).
    gradt_fraction: Option<f64>,
    /// MESA's `mlt_Pturb_factor` (`controls.defaults:2296`, `0.0` when off).
    mlt_pturb_factor: f64,
    /// Held `mlt_vc_old` at this face (`cm s^-1`), `0.0` when off/unavailable.
    mlt_vc_old: f64,
    /// Held `mlt_vc_old` at the inner face (`cm s^-1`), `0.0` when off/unavailable.
    mlt_vc_old_in: f64,
    /// MESA's `include_mlt_Pturb_in_thermodynamic_gradients`
    /// (`controls_dev.defaults:212`).
    include_mlt_pturb_in_thermo: bool,
    /// Held face `gamma1` (`star_utils.f90:3955`) when
    /// `include_mlt_pturb_in_thermo` is enabled (`1.0` otherwise).
    gamma1_face: f64,
}

/// MESA's `do1_mlt_2` at the zone's outer face from its inputs `face`:
/// `no_mixing` with `gradT = gradr` where the face is latched radiative
/// (`set_no_mixing('gradr_sticky')`, `turb_info.f90:220-223`), else the
/// mixing-length theory with the time-dependent context `tdc`, then the
/// try's reduction of the superadiabatic excess at the cell below the
/// face with `ln T = ln_t_cell` (`adjust_gradT_excess`,
/// `turb_info.f90:242, 358-386`; [`crate::gradt_excess`]).
#[inline]
fn face_mlt<R: Real>(
    face: &FaceIn<R>,
    z: &ZoneConst,
    tdc: Option<&TdcStep>,
    ln_t_cell: R,
) -> Result<(FaceOut<R>, MixClass), TdcError> {
    if let Some(c) = z.masked {
        return Ok((no_mixing(face).0, c));
    }
    if z.sticky {
        return Ok(no_mixing(face));
    }
    let (mut f, class) = mlt_criterion_with(
        face,
        &z.conv,
        z.glc,
        tdc.map(|s| (s, kernel::<R>())),
    )?;
    if let Some(h) = &z.excess {
        let excess = excess_of(&f, face, &z.conv);
        f.grad_t = h.reduce(f.grad_t, face.grad_ad, excess, ln_t_cell);
    }
    if let Some(frac) = z.gradt_fraction {
        if (0.0..=1.0).contains(&frac) {
            f.grad_t =
                R::cst(frac) * face.grad_ad + R::cst(1.0 - frac) * f.grad_rad;
        }
    }
    Ok((f, class))
}

/// The excess `grad_T - grad_ad` that the reduction cuts
/// ([`crate::gradt_excess::Held::reduce`]): the kernel's own `Y` where
/// `grad_L = grad_ad` (Schwarzschild, #2387), else the difference.
fn excess_of<R: Real>(
    f: &FaceOut<R>,
    face: &FaceIn<R>,
    conv: &Convection,
) -> R {
    match conv.criterion {
        crate::mlt::Criterion::Schwarzschild => f.y,
        crate::mlt::Criterion::Ledoux(_) => f.grad_t - face.grad_ad,
    }
}

/// Constants of one zone's [`EnergyForm::TotalEnergy`] terms: its mass and
/// its neighbours' (`dm_out` 0 at the surface, `dm_in` 0 at the centre),
/// the masses inside its faces `k` and `k + 1` (g), the start radii of
/// those faces at the same mass coordinates (cm; 0 at the centre) and the
/// step (s).
#[derive(Clone, Copy, Debug)]
struct TotalConst {
    dm: f64,
    dm_out: f64,
    dm_in: f64,
    m_face: f64,
    m_in: f64,
    /// Gravitational constants (cm^3 g^-1 s^-2) at the outer and inner
    /// face, [`G`] without a case's `cgrav` ([`crate::cgrav`]); MESA's
    /// `cell_specific_PE` reads `cgrav(k)` and `cgrav(k+1)`
    /// (`star_utils.f90:2247-2268`).
    g_face: f64,
    g_in: f64,
    r_start: f64,
    r_start_in: f64,
    dt: f64,
    /// [`TimeScheme::Bdf2`] constants (`None`: backward Euler).
    bdf: Option<BdfZone>,
    /// The start pressure's weight and the start-of-step pressures
    /// (dyn cm^-2) at the outer and inner face for
    /// [`TotalWork::TimeCentred`]; `None`: the end pressure.
    p_face_start: Option<(f64, f64, f64)>,
    /// Inside a Newton solve, the change of `ln r` over the step at the
    /// outer and inner faces (0 at the centre), from the iterate and its
    /// low parts ([`AssemblyCtx::low`]) so that `r - r_start` in `face_work`
    /// and `dpe` is resolved below the rounding of `ln r` (`#2450`); `None`
    /// outside a solve, where `r - r_start` is formed directly.
    dln: Option<(f64, f64)>,
    /// Whether the work is over the volume swept (any [`TotalWork`] but
    /// [`TotalWork::EndPressure`]).
    swept: bool,
}

/// One zone's velocity constants ([`crate::velocity`]): the start radius
/// (cm) and start velocity (cm s^-1) of its outer face and of its inner
/// face (both 0 at the centre).
#[derive(Clone, Copy, Debug)]
struct VelZone {
    r0: f64,
    v0: f64,
    r0_in: f64,
    v0_in: f64,
    /// Inside a Newton solve, the change of `ln r` over the step at the
    /// outer and inner faces (0 at the centre), from the iterate and its
    /// low parts ([`AssemblyCtx::low`]) so that it is resolved below the
    /// rounding of `ln r` (`#2225`); `None` outside a solve, where `v` is
    /// formed from the radii ([`velocity::eliminated`]).
    dln: Option<(f64, f64)>,
    /// Relative mass coordinate `q` of the outer and inner faces.
    q: f64,
    q_in: f64,
    /// Face-velocity drag settings (`drag_coefficient`, `min_q_for_drag`,
    /// `use_drag_energy`).
    drag: velocity::DragConfig,
    /// Whether `v` is forced to zero at the outer and inner faces of this
    /// zone (`velocity_logT_lower_bound`,
    /// `max_dt_yrs_for_velocity_logT_lower_bound`,
    /// `hydro_momentum.f90:561-575`).
    force_zero: bool,
    force_zero_in: bool,
    /// MESA's `local_v_flag` (`ln_t_start / LN10 >= velocity_logT_lower_bound`,
    /// `hydro_momentum.f90:407-420`); when `false`, acceleration uses `2v/dt`.
    local_v: bool,
}

/// A face's velocity (cm s^-1) from its `ln r` (the iterate's carrier),
/// start radius `r0` (cm) and, inside a solve, the change of `ln r` over
/// the step `dln` ([`VelZone::dln`]), over `dt` (s).
fn face_velocity<R: Real>(ln_r: R, r0: f64, dln: Option<f64>, dt: f64) -> R {
    match dln {
        // The carrier's partials with the exact change as its value.
        Some(d) => {
            velocity::from_change(ln_r - R::cst(ln_r.val()) + R::cst(d), r0, dt)
        }
        None => velocity::eliminated(ln_r.exp(), r0, dt),
    }
}

/// One zone's [`TimeScheme::Bdf2`] constants: the weights, the held change
/// of the cell's specific energy over the previous step (erg g^-1) and the
/// previous-step radii of its faces at the same mass coordinates (cm; the
/// inner one 0 at the centre).
#[derive(Clone, Copy, Debug)]
struct BdfZone {
    a: f64,
    b: f64,
    de: f64,
    r_prev: f64,
    r_prev_in: f64,
}

/// The outer cell's pressure and temperature rows under MESA's `T_tau`
/// boundary ([`crate::surface::boundary_rows`]), with MESA's `gradT(1)`:
/// the mixing-length theory at the surface face on the current iterate,
/// with the outer cell's own values there (`get_grada_face` and the other
/// face values at k = 1, `star/private/star_utils.f90:3947-3948`);
/// radiative with `mlt_make_surface_no_mixing`. `rho` and `p` are the
/// cell's.
fn t_tau_rows<R: Real>(
    z: &ZoneConst,
    own: &Cell<R>,
    rho: R,
    p: R,
) -> Result<(R, R), RowError> {
    let Some(s) = z.surface.t_tau() else {
        return Err(SurfaceError::Unavailable.into());
    };
    let r = own.ln_r.exp();
    let face = surface_face_in(z, own, rho, p, r);
    // MESA's `k = 1` takes TDC unless `mlt_make_surface_no_mixing` makes
    // it radiative before the convection is called (`turb_info.f90:137-140`).
    let tdc = z.tdc.as_ref().filter(|_| !s.surface_no_mixing);
    let (fc, _) = face_mlt(&face, z, tdc, own.ln_t)?;
    let grad_t = if s.surface_no_mixing {
        fc.grad_rad
    } else {
        fc.grad_t
    };
    let atm = match &z.atm.point {
        Some(Ok(a)) => Some(a),
        Some(Err(e)) => return Err((*e).into()),
        None => None,
    };
    let lum_atm = match z.starspots {
        Some(sp) => {
            own.lum / R::cst(crate::mlt::starspot_alp(sp.fspot, sp.xspot))
        }
        None => own.lum,
    };
    if let Surface::Irradiated(irr) = &z.surface {
        // Departure from MESA (#2382): the opacity at the iterate, with
        // its partials, where MESA takes `opacity_start(1)` after the
        // first iteration (`atm_support.f90:768-772`).
        let kap = if irr.kap_at_iterate {
            own.kap
        } else {
            R::cst(z.kap_start_surface)
        };
        let surf = crate::surface_irradiated::irradiated_surface_kap(
            irr, kap, lum_atm, r, z.mass,
        )?;
        return Ok(crate::surface::surface_residuals(
            own.ln_p,
            own.ln_t,
            grad_t,
            surf,
            r,
            (z.mass, G),
            z.dm,
        )?);
    }
    if let Surface::Table(tb) = &z.surface {
        let eval = match &z.atm.table {
            Some(Ok(e)) => e,
            Some(Err(e)) => return Err((*e).into()),
            None => return Err(SurfaceError::Unavailable.into()),
        };
        return Ok(crate::surface_table::table_rows(
            tb,
            eval,
            atm,
            (own.ln_p, own.ln_t, own.kap, grad_t),
            lum_atm,
            (own.ln_r, r),
            z.mass,
            z.dm,
        )?);
    }
    if z.momentum_outer_bc {
        let accel = z.vel.map(|vz| {
            let dm_bar = 0.5 * z.dm;
            let v = if vz.force_zero {
                R::cst(0.0)
            } else {
                face_velocity(own.ln_r, vz.r0, vz.dln.map(|d| d.0), z.dt)
            };
            let a_drag = velocity::drag_decel(v, vz.q, z.dt, vz.drag);
            velocity::acceleration_with_drag_local(
                v,
                vz.v0,
                vz.local_v,
                a_drag,
                z.dt,
                (r, dm_bar),
            )
        });
        return Ok(crate::surface::boundary_rows_momentum_cgrav(
            s,
            (own.ln_p, own.ln_t, own.kap, grad_t),
            lum_atm,
            (own.ln_r, r),
            (z.mass, z.dm, z.cgrav),
            atm,
            z.phot,
            accel,
        )?);
    }
    // MESA's atmosphere and half-cell offset read `cgrav(1)`
    // (`hydro_vars.f90:963, 994`, `hydro_eqns.f90:860`).
    Ok(crate::surface::boundary_rows_cgrav(
        s,
        (own.ln_p, own.ln_t, own.kap, grad_t),
        lum_atm,
        (own.ln_r, r),
        (z.mass, z.dm, z.cgrav),
        atm,
        z.phot,
    )?)
}

/// Returns `(P_surf, T_surf_residual)` directly for MESA's
/// `use_momentum_outer_BC` under `u_flag` (`hydro_eqns.f90:782,1076`,
/// `hydro_riemann.f90:52-58`), avoiding inverting the scaled `P_bc` residual.
fn t_tau_surf_p_and_t_res<R: Real>(
    z: &ZoneConst,
    own: &Cell<R>,
    rho: R,
    p: R,
) -> Result<(R, R), RowError> {
    let Some(s) = z.surface.t_tau() else {
        return Err(SurfaceError::Unavailable.into());
    };
    let r = own.ln_r.exp();
    let face = surface_face_in(z, own, rho, p, r);
    let tdc = z.tdc.as_ref().filter(|_| !s.surface_no_mixing);
    let (fc, _) = face_mlt(&face, z, tdc, own.ln_t)?;
    let grad_t = if s.surface_no_mixing {
        fc.grad_rad
    } else {
        fc.grad_t
    };
    let atm = match &z.atm.point {
        Some(Ok(a)) => Some(a),
        Some(Err(e)) => return Err((*e).into()),
        None => None,
    };
    let lum_atm = match z.starspots {
        Some(sp) => {
            own.lum / R::cst(crate::mlt::starspot_alp(sp.fspot, sp.xspot))
        }
        None => own.lum,
    };
    let (surf, cgrav) = if let Surface::Irradiated(irr) = &z.surface {
        let kap = if irr.kap_at_iterate {
            own.kap
        } else {
            R::cst(z.kap_start_surface)
        };
        (
            crate::surface_irradiated::irradiated_surface_kap(
                irr, kap, lum_atm, r, z.mass,
            )?,
            G,
        )
    } else {
        #[allow(clippy::float_cmp)]
        let surf = if z.phot != 1.0
            && s.opacity == crate::surface::TTauOpacity::Fixed
        {
            let pt = crate::surface::t_tau_fixed_cgrav(
                s,
                s.tau_surf(),
                lum_atm,
                r,
                (z.mass, z.cgrav),
                own.kap,
                z.phot,
            )?;
            (pt.ln_t, pt.ln_p)
        } else {
            crate::surface::t_tau_surface(
                s,
                s.tau_surf(),
                own.kap,
                lum_atm,
                (own.ln_r, r),
                (z.mass, z.cgrav),
                atm,
            )?
        };
        (surf, z.cgrav)
    };
    let (_, t_res) = crate::surface::surface_residuals(
        own.ln_p,
        own.ln_t,
        grad_t,
        surf,
        r,
        (z.mass, cgrav),
        z.dm,
    )?;
    Ok((surf.1.exp(), t_res))
}

/// The mixing-length inputs at the surface face (MESA's `k = 1`): the
/// outer cell's own values, with its density `rho`, pressure `p` and
/// radius `r` (`get_grada_face` and the other face values at `k = 1`,
/// `star/private/star_utils.f90:3947-3948`).
#[inline]
fn surface_face_in<R: Real>(
    z: &ZoneConst,
    own: &Cell<R>,
    rho: R,
    p: R,
    r: R,
) -> FaceIn<R> {
    FaceIn {
        t: own.ln_t.exp(),
        rho,
        p,
        kap: own.kap,
        cp: own.cp,
        grad_ad: own.grad_ad,
        chi_rho: own.chi_rho,
        chi_t: own.chi_t,
        m: z.m_face,
        r,
        lum: own.lum,
        gradr_factor: R::cst(z.gradr_factor),
        starspot: z.starspot_face,
        thermo: None,
        cgrav: z.cgrav,
    }
}

/// The four residual rows of one zone, in the order
/// (hydrostatic, temperature gradient, radius, luminosity).
// Inlined at every call site: with the pool path a second call site for
// the same instantiation stopped the compiler inlining it and cost 5 to 8%
// on one thread (`#2225`).
/// `ln(1 + x)` without cancellation near `0`: uses a 6-term Horner Taylor
/// polynomial for `|x| < 1e-4` (error `<= 1.4e-29` in value and `<= 1e-24` in
/// AD derivative; pure `+ - *`, bit-identical across architectures) and
/// `(1 + x).ln()` otherwise.
#[inline]
fn log1p_ad<R: Real>(x: R) -> R {
    let c = R::cst;
    if x.val().abs() < 1.0e-4 {
        x * (c(1.0)
            - x * (c(0.5)
                - x * (c(1.0 / 3.0)
                    - x * (c(0.25) - x * (c(0.2) - x / c(6.0))))))
    } else {
        (c(1.0) + x).ln()
    }
}

/// Mass-conservation (`ln r`) residual using `log1p_ad` and `(hi, lo)` face
/// radii when `inn_ln_r` is present or `z.r3_center > 0.0`, so tiny shells on
/// a large inner core retain full precision (`#2450` Fix 3). Falls back to
/// `own_ln_r - ln(3 dm / (4 pi rho)) / 3` at a true centre (`r = 0`).
#[inline]
fn volume_row<R: Real>(
    z: &ZoneConst,
    own_ln_r: R,
    inn_ln_r: Option<R>,
    rho: R,
) -> R {
    let c = R::cst;
    let dv = c(3.0 * z.dm / FOUR_PI) / rho;
    match inn_ln_r {
        Some(i) => {
            let r3_in = (c(3.0) * i).exp();
            (own_ln_r - i) + c(z.ln_r_lo_own - z.ln_r_lo_in)
                - c(1.0 / 3.0) * log1p_ad(dv / r3_in)
        }
        None if z.r3_center > 0.0 => {
            (own_ln_r - c(z.ln_r_center_hi)) + c(z.ln_r_lo_own - z.ln_r_lo_in)
                - c(1.0 / 3.0) * log1p_ad(dv / c(z.r3_center))
        }
        None => own_ln_r - c(1.0 / 3.0) * dv.ln(),
    }
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn zone_rows<R: Real, E: Extras>(
    z: &ZoneConst,
    out: Option<Cell<R>>,
    own: Cell<R>,
    inn: Option<Cell<R>>,
    _extras: &E,
) -> Result<[R; 4], RowError> {
    let c = R::cst;
    let rho = own.ln_rho.exp();
    let p = own.ln_p.exp();
    // Radius.
    let radius = volume_row(z, own.ln_r, inn.map(|i| i.ln_r), rho);
    // Luminosity.
    let l_in = inn.map_or(c(z.l_center), |i| i.lum);
    let eps_grav = cell_eps_grav(z, out, own, inn, rho, p);
    // The cell's kinetic energy (MESA's `dke_dt`, `hydro_energy.f90:111`),
    // in the total-energy form only: MESA's `eps_grav` form leaves it out
    // (`:102-104, 433-450`), and so do the local forms here.
    let eps_grav = match (&z.vel, &z.total) {
        (None, _) | (Some(_), None) => eps_grav,
        (Some(vz), Some(_)) => {
            let v = if vz.force_zero {
                c(0.0)
            } else {
                face_velocity(own.ln_r, vz.r0, vz.dln.map(|d| d.0), z.dt)
            };
            let v_in = inn.map_or(c(0.0), |i| {
                if vz.force_zero_in {
                    c(0.0)
                } else {
                    face_velocity(i.ln_r, vz.r0_in, vz.dln.map(|d| d.1), z.dt)
                }
            });
            eps_grav
                - velocity::kinetic_rate((v, vz.v0), (v_in, vz.v0_in), z.dt)
        }
    };
    // MESA calls `other_energy` once before the solve and holds `extra_heat`
    // with no partials (`star/private/evolve.f90:1649`).
    let extra = c(z.extra_heat_held);
    // MESA's `eps_diffusion` enters `others`, with no partials
    // (`star/private/hydro_energy.f90:249-257`).
    let extra = if z.eps_diffusion == 0.0 {
        extra
    } else {
        extra + c(z.eps_diffusion)
    };
    // MESA adds `irradiation_heat` to the sources' value only
    // (`star/private/hydro_energy.f90:306`).
    let extra = if z.irradiation_heat == 0.0 {
        extra
    } else {
        extra + c(z.irradiation_heat)
    };
    // MESA's `entropy_relax_other_energy` (`relax.f90:942-943`) injects
    // `extra_heat(k)` with no partials.
    let extra = if z.entropy_heat == 0.0 {
        extra
    } else {
        extra + c(z.entropy_heat)
    };
    // MESA's `relax_entropy` sets `extra_heat` as a plain real (zero
    // partials; `star/private/relax.f90:941-945`).
    let extra = if z.relax_extra_heat == 0.0 {
        extra
    } else {
        extra + c(z.relax_extra_heat)
    };
    // MESA adds `FdotV_drag_energy` to `sources_ad`
    // (`star/private/hydro_energy.f90:281-304`).
    let extra = match &z.vel {
        Some(vz) if vz.drag.active() && vz.drag.use_energy => {
            let v = if vz.force_zero {
                c(0.0)
            } else {
                face_velocity(own.ln_r, vz.r0, vz.dln.map(|d| d.0), z.dt)
            };
            let v_in = inn.map_or(c(0.0), |i| {
                if vz.force_zero_in {
                    c(0.0)
                } else {
                    face_velocity(i.ln_r, vz.r0_in, vz.dln.map(|d| d.1), z.dt)
                }
            });
            extra
                + velocity::drag_energy(
                    (v, vz.q),
                    (v_in, vz.q_in),
                    inn.is_some(),
                    z.dt,
                    vz.drag,
                )
        }
        _ => extra,
    };
    let lumin = (own.lum
        - l_in
        - c(z.mix_heat)
        - c(z.dm) * (own.eps + extra + eps_grav + c(z.eps_mdot)))
        / c(z.l_scale);
    let (hydro, tgrad) = match (out, z.surface) {
        (None, Surface::Grey) => {
            // Grey boundary condition at the centre of cell 0.
            let r2 = (c(2.0) * own.ln_r).exp();
            let half = if z.surface_half_cell { z.dm } else { 0.0 };
            let tau = c(2.0 / 3.0) + own.kap * c(half / (2.0 * FOUR_PI)) / r2;
            let bc = grey(z.mass, own.ln_r, own.lum, own.kap, tau);
            (own.ln_p - bc.ln_p, own.ln_t - bc.ln_t)
        }
        (
            None,
            Surface::TTau(_) | Surface::Table(_) | Surface::Irradiated(_),
        ) => t_tau_rows(z, &own, rho, p)?,
        (None, Surface::ConstantPt { ln_p, ln_t }) => {
            (own.ln_p - c(ln_p), own.ln_t - c(ln_t))
        }
        (Some(o), _) => {
            if z.w_div_wc_bad {
                return Err(RowError::WDivWc);
            }
            let (t_out, t_own) = (o.ln_t.exp(), own.ln_t.exp());
            let dlnr = own.ln_r - c(z.ln_r_ref);
            let gradr_val = if z.gradr_dlnr == 0.0 {
                c(z.gradr_factor)
            } else {
                c(z.gradr_factor) + c(z.gradr_dlnr) * dlnr
            };
            let mut face =
                face_in(&o, &own, t_out, t_own, z.dm_out, z.dm, z.m_face)
                    .with_gradr_factor_val(gradr_val)
                    .with_starspot(z.starspot_face)
                    .with_cgrav(z.cgrav);
            let p_face_eos = face.p;
            let (d_pturb, pturb_thermo) =
                if z.mlt_pturb_factor > 0.0 && z.mlt_vc_old > 0.0 {
                    let rho_out = o.ln_rho.exp();
                    let d_p = crate::mlt::mlt_d_pturb_face(
                        z.mlt_pturb_factor,
                        z.mlt_vc_old,
                        rho_out,
                        rho,
                    );
                    let p_th = if z.include_mlt_pturb_in_thermo {
                        let alfa = z.dm_out / (z.dm_out + z.dm);
                        let rho_face = c(alfa) * rho + c(1.0 - alfa) * rho_out;
                        let pt = crate::mlt::mlt_pturb_face(
                            z.mlt_pturb_factor,
                            z.mlt_vc_old,
                            rho_face,
                        );
                        // `star_utils.f90:3953-3958` and `turb_support.f90:246-248`.
                        face.grad_ad = crate::mlt::mlt_pturb_grada_face(
                            face.grad_ad,
                            p_face_eos,
                            c(z.gamma1_face),
                            pt,
                        );
                        face.p = p_face_eos + pt;
                        Some(pt)
                    } else {
                        None
                    };
                    (Some(d_p), p_th)
                } else {
                    (None, None)
                };
            let (fc, _) = face_mlt(&face, z, z.tdc.as_ref(), own.ln_t)?;
            let r = own.ln_r.exp();
            let r2 = r * r;
            let dm_bar = 0.5 * (z.dm_out + z.dm);
            // Expected pressure drop across the face in hydrostatic
            // equilibrium, G m dm_bar / (4 pi r^4) (dyn cm^-2).
            let dp_hse = c(z.cgrav * z.m_face * dm_bar / FOUR_PI) / (r2 * r2);
            // With rotation, gravity times `fp_rot`
            // (`hydro_momentum.f90:351-352`); the temperature row reads
            // the same term (`hydro_temperature.f90:409`). Under
            // `w_div_wc_flag`, `fp_rot` carries its exact `d/d(ln R)` slope.
            let dp_hse = match z.fp {
                None => dp_hse,
                Some(fp) if z.fp_dlnr == 0.0 => dp_hse * c(fp),
                Some(fp) => dp_hse * (c(fp) + c(z.fp_dlnr) * dlnr),
            };
            let accel = z.vel.map(|vz| {
                let v = if vz.force_zero {
                    c(0.0)
                } else {
                    face_velocity(own.ln_r, vz.r0, vz.dln.map(|d| d.0), z.dt)
                };
                let a_drag = velocity::drag_decel(v, vz.q, z.dt, vz.drag);
                velocity::acceleration_with_drag_local(
                    v,
                    vz.v0,
                    vz.local_v,
                    a_drag,
                    z.dt,
                    (r, dm_bar),
                )
            });
            // `hydro_momentum.f90:142,232-245`: add `d_mlt_Pturb` to momentum row.
            let dp_hse_mom = match d_pturb {
                Some(d) => dp_hse + d,
                None => dp_hse,
            };
            let hydro = momentum_row_with(
                o.ln_p.exp(),
                p,
                p_face_eos,
                dp_hse_mom,
                accel,
            );
            // `hydro_temperature.f90:413-420`: include `mlt_Pturb` in `Ppoint`.
            let p_point = match pturb_thermo {
                Some(pt) => p_face_eos + pt,
                None => p_face_eos,
            };
            let tgrad = t_gradient_row(
                t_out,
                t_own,
                face.t,
                fc.grad_t,
                dp_hse / p_point,
            );
            (hydro, tgrad)
        }
    };
    Ok([hydro, tgrad, radius, lumin])
}

/// The momentum row at face `k >= 1` (dimensionless): `(P_{k-1} - P_k +
/// dP_hse + accel) / P_face`, from the two cells' pressures `p_out` and
/// `p`, the face pressure `p_face` (dyn cm^-2), the hydrostatic drop
/// `dP_hse = G m dm_bar / (4 pi r^4)`, the face's radius `r` (cm) and mass
/// `dm_bar` (g), and with velocities `vel = (r0, v0, dt)` (the face's
/// start radius and velocity, and the step) the acceleration term
/// [`crate::velocity::acceleration_term`]; without, no acceleration.
#[inline]
pub fn momentum_row<R: Real>(
    p_out: R,
    p: R,
    p_face: R,
    dp_hse: R,
    (r, dm_bar): (R, f64),
    vel: Option<(f64, f64, f64)>,
) -> R {
    momentum_row_with(
        p_out,
        p,
        p_face,
        dp_hse,
        vel.map(|(r0, v0, dt)| {
            velocity::acceleration_term(r, r0, v0, dt, dm_bar)
        }),
    )
}

/// [`momentum_row`] with the acceleration term `accel` (dyn cm^-2) given:
/// `(P_{k-1} - P_k + dP_hse + accel) / P_face`, or without it.
#[inline]
fn momentum_row_with<R: Real>(
    p_out: R,
    p: R,
    p_face: R,
    dp_hse: R,
    accel: Option<R>,
) -> R {
    match accel {
        None => (p_out - p + dp_hse) / p_face,
        Some(accel) => (p_out - p + dp_hse + accel) / p_face,
    }
}

/// The temperature-gradient row at face `k >= 1` from the temperatures
/// `t_out` of cell `k - 1`, `t_own` of cell `k` and `t_face` of the face
/// (K), the face's `grad_T` and the hydrostatic pressure drop over the face
/// pressure, `dlnp_hse = dP_hse / P_face`: MESA's `(T_{k-1} - T_k) /
/// T_point` in place of the `ln T` difference, with `T_point` the face
/// temperature (`hydro_temperature.f90:270-283`, the sign reversed). The
/// `ln T` difference differs from it by `(alfa - 1/2) x^2 + O(x^3)`, with
/// `x` the relative step of `T` and `alfa = dm_{k-1} / (dm_{k-1} + dm_k)`.
#[inline]
fn t_gradient_row<R: Real>(
    t_out: R,
    t_own: R,
    t_face: R,
    grad_t: R,
    dlnp_hse: R,
) -> R {
    (t_out - t_own) / t_face + grad_t * dlnp_hse
}

/// [`EnergyForm::TotalEnergy`]: `dpe_k/dt + (W_k - W_{k+1})/dm_k`
/// (erg g^-1 s^-1) of zone `z` from the end-of-step `ln P` of the outer
/// neighbour (none at the surface), the zone and the inner neighbour, and
/// the zone's and inner neighbour's outer-face `ln r` (none at the centre,
/// where `r = 0`: no work and no potential term).
/// [`EnergyForm::LocalWork`] specific gravitational/work heating rate
/// (erg g^-1 s^-1): `-(e - e_start)/dt - P_work (1/rho - 1/rho_start)/dt`,
/// where `P_work = 0.5 (P + P_start)` when `p_start` is `Some`
/// (`use_time_centered_eps_grav`) and `P` otherwise.
///
/// Departure from MESA (`#2336`): MESA `26.4.1` (`star/private/eps_grav.f90`,
/// `do_std_eps_grav`) evaluates
/// `-T cp ((1 - grada chi_T) dlnT/dt - grada chi_rho dlnrho/dt)` plus
/// explicit latent-heat and composition terms (or `-T ds/dt` for strongly
/// coupled PC cells). `spyres-next` evaluates the thermodynamic definition
/// `-De/Dt - P D(1/rho)/Dt` directly (with optional time-centred
/// `P_work = 0.5 (P + P_start)`).
#[inline]
pub fn local_work_eps_grav<R: Real>(
    e: R,
    e_start: f64,
    rho: R,
    rho_start: f64,
    p: R,
    p_start: Option<f64>,
    dt: f64,
) -> R {
    let c = R::cst;
    let p_work = match p_start {
        Some(p0) => c(0.5) * (p + c(p0)),
        None => p,
    };
    (c(e_start) - e) / c(dt)
        - p_work * (c(1.0) / rho - c(1.0 / rho_start)) / c(dt)
}

/// The zone's `eps_grav` (erg g^-1 s^-1) in the run's energy form
/// ([`EnergyForm`]), before the kinetic term.
#[inline]
fn cell_eps_grav<R: Real>(
    z: &ZoneConst,
    out: Option<Cell<R>>,
    own: Cell<R>,
    inn: Option<Cell<R>>,
    rho: R,
    p: R,
) -> R {
    let c = R::cst;
    if let Some(t) = &z.total {
        let de_dt = match &t.bdf {
            None => (c(z.e_start) - own.e) / c(z.dt),
            Some(b) => {
                (c(b.b * b.de) - c(b.a) * (own.e - c(z.e_start))) / c(z.dt)
            }
        };
        let (pturb_out, pturb_in) = if z.mlt_pturb_factor > 0.0 {
            let p_o = out.and_then(|o| {
                (z.mlt_vc_old > 0.0).then(|| {
                    let alfa = t.dm_out / (t.dm_out + t.dm);
                    let rf = c(alfa) * rho + c(1.0 - alfa) * o.ln_rho.exp();
                    crate::mlt::mlt_pturb_face(
                        z.mlt_pturb_factor,
                        z.mlt_vc_old,
                        rf,
                    )
                })
            });
            let p_i = inn.and_then(|i| {
                (z.mlt_vc_old_in > 0.0).then(|| {
                    let alfa = t.dm / (t.dm + t.dm_in);
                    let rf = c(alfa) * i.ln_rho.exp() + c(1.0 - alfa) * rho;
                    crate::mlt::mlt_pturb_face(
                        z.mlt_pturb_factor,
                        z.mlt_vc_old_in,
                        rf,
                    )
                })
            });
            (p_o, p_i)
        } else {
            (None, None)
        };
        de_dt
            - total_energy_terms(
                t,
                out.map(|o| o.ln_p),
                own.ln_p,
                own.ln_r,
                inn.map(|i| (i.ln_p, i.ln_r)),
                (pturb_out, pturb_in),
            )
    } else if let Some((ln_rho0, ln_t0)) = z.eps_grav_start {
        std_eps_grav(own, ln_rho0, ln_t0, z.dt)
    } else {
        local_work_eps_grav(
            own.e,
            z.e_start,
            rho,
            z.rho_start,
            p,
            z.p_start,
            z.dt,
        )
    }
}

/// [`EnergyForm::EpsGrav`]: MESA's `do_std_eps_grav` with `theta = 1`
/// (`eps_grav.f90:150-168`), without the latent-heat and composition
/// terms (erg g^-1 s^-1), in MESA's order of operations.
#[inline]
fn std_eps_grav<R: Real>(own: Cell<R>, ln_rho0: f64, ln_t0: f64, dt: f64) -> R {
    let c = R::cst;
    let d_ln_rho_dt = (own.ln_rho - c(ln_rho0)) / c(dt);
    let d_ln_t_dt = (own.ln_t - c(ln_t0)) / c(dt);
    let t = own.ln_t.exp();
    -(t * own.cp)
        * ((c(1.0) - own.grad_ad * own.chi_t) * d_ln_t_dt
            - own.grad_ad * own.chi_rho * d_ln_rho_dt)
}

fn total_energy_terms<R: Real>(
    z: &TotalConst,
    ln_p_out: Option<R>,
    ln_p: R,
    ln_r: R,
    inn: Option<(R, R)>,
    (pturb_out, pturb_in): (Option<R>, Option<R>),
) -> R {
    if let Some(b) = &z.bdf {
        return total_energy_terms_bdf(
            z,
            b,
            ln_p_out,
            ln_p,
            ln_r,
            inn,
            (pturb_out, pturb_in),
        );
    }
    let c = R::cst;
    let p = ln_p.exp();
    let r = ln_r.exp();
    // Face k (outer face of the zone).
    let dr = face_dr(ln_r, r, z.r_start, z.dln.map(|d| d.0));
    let p_face = match ln_p_out {
        None => p,
        Some(lp) => {
            let alfa = z.dm_out / (z.dm_out + z.dm);
            c(alfa) * p + c(1.0 - alfa) * lp.exp()
        }
    };
    // `hydro_energy.f90:757-762,862-866`: add `mlt_Pturb` to face pressure.
    let p_face = match pturb_out {
        Some(pt) => p_face + pt,
        None => p_face,
    };
    let w_out = face_work(
        p_face,
        r,
        z.r_start,
        dr,
        (z.swept, z.p_face_start.map(|p| (p.0, p.1))),
    ) / c(z.dt);
    let mut dpe = c(0.5 * z.g_face * z.m_face) * dr / (r * c(z.r_start));
    let mut w_in = c(0.0);
    if let Some((lp_in, lr_in)) = inn {
        let r_in = lr_in.exp();
        let dr_in = face_dr(lr_in, r_in, z.r_start_in, z.dln.map(|d| d.1));
        let alfa = z.dm / (z.dm + z.dm_in);
        let p_face_in = c(alfa) * lp_in.exp() + c(1.0 - alfa) * p;
        let p_face_in = match pturb_in {
            Some(pt) => p_face_in + pt,
            None => p_face_in,
        };
        w_in = face_work(
            p_face_in,
            r_in,
            z.r_start_in,
            dr_in,
            (z.swept, z.p_face_start.map(|p| (p.0, p.2))),
        ) / c(z.dt);
        dpe = dpe + c(0.5 * z.g_in * z.m_in) * dr_in / (r_in * c(z.r_start_in));
    }
    dpe / c(z.dt) + (w_out - w_in) / c(z.dm)
}

/// Face displacement `r - r_start` (cm) from its `ln r` carrier, its radius
/// `r = exp(ln r)`, its start radius `r_start` (cm) and, inside a Newton
/// solve, the change `dln = (ln r - ln r0) + lo` from the iterate's low
/// parts ([`TotalConst::dln`]). When `dln` is present, evaluates
/// `r_start * expm1(dln)` with the carrier's exact `ln r` partials so tiny
/// steps do not cancel `r` against `r_start` (eliminating the `4 pi R^3 P *
/// ulp(ln r)` energy quantum in `TotalEnergy`!).
#[inline]
fn face_dr<R: Real>(ln_r: R, r: R, r_start: f64, dln: Option<f64>) -> R {
    let c = R::cst;
    match dln {
        Some(d) => {
            let d_ad = ln_r - c(ln_r.val()) + c(d);
            c(r_start) * crate::velocity::expm1(d_ad)
        }
        None => r - c(r_start),
    }
}

/// The work (erg) done through a face of end pressure `p` (dyn cm^-2)
/// moving from `r_start` to `r` (cm) by `dr = r - r_start`:
/// `p 4 pi r^2 dr` (backward Euler, MESA); with `swept`, over the volume
/// swept, `4 pi (r^2 + r r_start + r_start^2) dr / 3`, at `p` or, with the
/// start pressure's weight `s` and the start pressure in `p_start`, at
/// `(1 - s) p + s p_start` ([`TotalWork`]).
#[inline]
fn face_work<R: Real>(
    p: R,
    r: R,
    r_start: f64,
    dr: R,
    (swept, p_start): (bool, Option<(f64, f64)>),
) -> R {
    let c = R::cst;
    if !swept {
        return p * c(FOUR_PI) * r * r * dr;
    }
    let vol =
        c(FOUR_PI / 3.0) * (r * r + r * c(r_start) + c(r_start * r_start)) * dr;
    match p_start {
        None => p * vol,
        Some((share, ps)) => (c(1.0 - share) * p + c(share * ps)) * vol,
    }
}

/// [`total_energy_terms`] under [`TimeScheme::Bdf2`]: the face
/// displacement `a (r - r^n) - b (r^n - r^{n-1})` in the work flux and
/// `a (pe - pe^n) - b (pe^n - pe^{n-1})` for the potential energy, each
/// potential difference written as `G m dr / (2 r r')` per face.
fn total_energy_terms_bdf<R: Real>(
    z: &TotalConst,
    b: &BdfZone,
    ln_p_out: Option<R>,
    ln_p: R,
    ln_r: R,
    inn: Option<(R, R)>,
    (pturb_out, pturb_in): (Option<R>, Option<R>),
) -> R {
    let c = R::cst;
    let p = ln_p.exp();
    let r = ln_r.exp();
    let face = |(m, g): (f64, f64),
                lr: R,
                r: R,
                rs: f64,
                rp: f64,
                dln: Option<f64>|
     -> (R, R) {
        // (displacement a dr - b dr_prev (cm), a dpe - b dpe_prev (erg g^-1)).
        let dr = face_dr(lr, r, rs, dln);
        let dr_prev = rs - rp;
        let disp = c(b.a) * dr - c(b.b * dr_prev);
        let dpe = c(b.a * 0.5 * g * m) * dr / (r * c(rs))
            - c(b.b * 0.5 * g * m * dr_prev / (rs * rp));
        (disp, dpe)
    };
    let (disp, mut dpe) = face(
        (z.m_face, z.g_face),
        ln_r,
        r,
        z.r_start,
        b.r_prev,
        z.dln.map(|d| d.0),
    );
    let p_face = match ln_p_out {
        None => p,
        Some(lp) => {
            let alfa = z.dm_out / (z.dm_out + z.dm);
            c(alfa) * p + c(1.0 - alfa) * lp.exp()
        }
    };
    let p_face = match pturb_out {
        Some(pt) => p_face + pt,
        None => p_face,
    };
    let w_out = p_face * c(FOUR_PI) * r * r * disp / c(z.dt);
    let mut w_in = c(0.0);
    if let Some((lp_in, lr_in)) = inn {
        let r_in = lr_in.exp();
        let (disp_in, dpe_in) = face(
            (z.m_in, z.g_in),
            lr_in,
            r_in,
            z.r_start_in,
            b.r_prev_in,
            z.dln.map(|d| d.1),
        );
        let alfa = z.dm / (z.dm + z.dm_in);
        let p_face_in = c(alfa) * lp_in.exp() + c(1.0 - alfa) * p;
        let p_face_in = match pturb_in {
            Some(pt) => p_face_in + pt,
            None => p_face_in,
        };
        w_in = p_face_in * c(FOUR_PI) * r_in * r_in * disp_in / c(z.dt);
        dpe = dpe + dpe_in;
    }
    dpe / c(z.dt) + (w_out - w_in) / c(z.dm)
}

/// The surface work rate `W_0 = P_0 4 pi r_0^2 (r_0 - r_0^n) / dt`
/// (erg s^-1) of [`EnergyForm::TotalEnergy`]: the outer cell's pressure
/// `p0` (dyn cm^-2), radius `r0` and start radius `r0_start` (cm).
#[must_use]
pub fn surface_work(p0: f64, r0: f64, r0_start: f64, dt: f64) -> f64 {
    p0 * FOUR_PI * r0 * r0 * (r0 - r0_start) / dt
}

/// [`surface_work`] under the face work `work`, with the surface cell's
/// start pressure `p0_start` (dyn cm^-2; read only for
/// [`TotalWork::TimeCentred`]).
#[must_use]
pub fn surface_work_with(
    work: TotalWork,
    (p0, p0_start): (f64, f64),
    r0: f64,
    r0_start: f64,
    dt: f64,
) -> f64 {
    if work == TotalWork::EndPressure {
        return surface_work(p0, r0, r0_start, dt);
    }
    let r0 = Plain::new(r0);
    face_work::<Plain<Exact>>(
        Plain::new(p0),
        r0,
        r0_start,
        r0 - Plain::new(r0_start),
        (true, work.start_share().map(|s| (s, p0_start))),
    )
    .val()
        / dt
}

/// [`surface_work`] under [`TimeScheme::Bdf2`] with weights `a`, `b` and
/// the surface's previous-step radius `r0_prev` (cm).
#[must_use]
pub fn surface_work_bdf2(
    p0: f64,
    r0: f64,
    r0_start: f64,
    dt: f64,
    (a, b, r0_prev): (f64, f64, f64),
) -> f64 {
    p0 * FOUR_PI * r0 * r0 * (a * (r0 - r0_start) - b * (r0_start - r0_prev))
        / dt
}

/// The [`TimeScheme::Bdf2`] constants of one try (or of an accepted step,
/// for energy checks outside the solve): the weights `a`, `b`, the held
/// change of each cell's specific energy over the previous step, `e^n -
/// e^{n-1}` (erg g^-1), and the previous-step radius of each face at its
/// mass coordinate (cm), all on the try's mesh.
#[derive(Debug, Clone, PartialEq)]
pub struct Bdf2Terms {
    /// Weight of `y - y^n`.
    pub a: f64,
    /// Weight of `y^n - y^{n-1}`.
    pub b: f64,
    /// `e^n - e^{n-1}` per cell (erg g^-1).
    pub de: Vec<f64>,
    /// `r^{n-1}` per face (cm).
    pub r_prev: Vec<f64>,
}

impl Bdf2Terms {
    /// The held energy change of the previous step over the try's cells,
    /// `sum_k dm_k (de_k + pe_k^n - pe_k^{n-1})` (erg), with the start radii
    /// `r_start` (cm) of the same faces, above an inner boundary of mass
    /// `m_center` (g): the `b` term of the star's total energy.
    #[must_use]
    pub fn held_change(
        &self,
        dm: &[f64],
        r_start: &[f64],
        m_center: f64,
    ) -> f64 {
        let m: Vec<f64> =
            face_masses(dm).iter().map(|m| m + m_center).collect();
        let nz = dm.len();
        let mut e = 0.0;
        for k in 0..nz {
            e += dm[k] * self.de[k];
            // pe^n - pe^{n-1} of the faces, weighted as in `grav_energy`.
            let dm_bar = 0.5 * (if k > 0 { dm[k - 1] } else { 0.0 } + dm[k]);
            let (rs, rp) = (r_start[k], self.r_prev[k]);
            e += dm_bar * G * m[k] * (rs - rp) / (rs * rp);
        }
        e
    }
}

/// Per-zone `dpe/dt + (W_k - W_{k+1})/dm_k` of [`EnergyForm::TotalEnergy`]
/// (erg g^-1 s^-1) for an end state with `dm`, `ln_r`, `ln_p` and face
/// start radii `r_start` (cm, the same mass coordinates), over `dt` (s):
/// the terms the structure rows use, for energy checks outside the solve;
/// with `bdf`, those of [`TimeScheme::Bdf2`]; above an inner boundary of
/// mass `m_center` (g); under the face work `work`, with the cells' start
/// pressures `p_start` (dyn cm^-2; read only for
/// [`TotalWork::TimeCentred`]).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn total_energy_rates(
    dm: &[f64],
    ln_r: &[f64],
    ln_p: &[f64],
    (r_start, work, p_start): (&[f64], TotalWork, &[f64]),
    dt: f64,
    bdf: Option<&Bdf2Terms>,
    m_center: f64,
) -> Vec<f64> {
    total_energy_rates_cgrav(
        dm,
        ln_r,
        ln_p,
        (r_start, work, p_start),
        dt,
        bdf,
        (m_center, &[]),
    )
}

/// [`total_energy_rates`] with the per-face gravitational constant
/// `cgrav` (empty: [`G`]; [`crate::cgrav`]), as the rows read it.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn total_energy_rates_cgrav(
    dm: &[f64],
    ln_r: &[f64],
    ln_p: &[f64],
    (r_start, work, p_start): (&[f64], TotalWork, &[f64]),
    dt: f64,
    bdf: Option<&Bdf2Terms>,
    (m_center, cgrav): (f64, &[f64]),
) -> Vec<f64> {
    let nz = dm.len();
    let m = face_masses(dm);
    (0..nz)
        .map(|k| {
            let z = total_zone(
                k,
                dm,
                (&m, m_center, cgrav),
                (r_start, work, p_start),
                dt,
                bdf,
            );
            total_energy_terms::<Plain<Exact>>(
                &z,
                (k > 0).then(|| Plain::new(ln_p[k - 1])),
                Plain::new(ln_p[k]),
                Plain::new(ln_r[k]),
                (k + 1 < nz).then(|| {
                    (Plain::new(ln_p[k + 1]), Plain::new(ln_r[k + 1]))
                }),
                (None, None),
            )
            .val()
        })
        .collect()
}

/// The [`TotalConst`] of zone `k` of a mesh with masses `dm`, face masses
/// `m` ([`face_masses`]) above the inner boundary's mass `m_center` (g)
/// and face start radii `r_start`, over `dt`. A fixed inner boundary
/// (`v_center = 0`) does no work and changes no potential energy, so the
/// innermost zone has no inner-face term (`#2225` G18).
fn total_zone(
    k: usize,
    dm: &[f64],
    (m, m_center, cgrav): (&[f64], f64, &[f64]),
    (r_start, work, p_start): (&[f64], TotalWork, &[f64]),
    dt: f64,
    bdf: Option<&Bdf2Terms>,
) -> TotalConst {
    let nz = dm.len();
    TotalConst {
        swept: work != TotalWork::EndPressure,
        p_face_start: work.start_share().map(|share| {
            let p = p_start;
            let out = if k > 0 {
                let alfa = dm[k - 1] / (dm[k - 1] + dm[k]);
                alfa * p[k] + (1.0 - alfa) * p[k - 1]
            } else {
                p[k]
            };
            let inn = if k + 1 < nz {
                let alfa = dm[k] / (dm[k] + dm[k + 1]);
                alfa * p[k + 1] + (1.0 - alfa) * p[k]
            } else {
                0.0
            };
            (share, out, inn)
        }),
        bdf: bdf.map(|t| BdfZone {
            a: t.a,
            b: t.b,
            de: t.de[k],
            r_prev: t.r_prev[k],
            r_prev_in: if k + 1 < nz { t.r_prev[k + 1] } else { 0.0 },
        }),
        dm: dm[k],
        dm_out: if k > 0 { dm[k - 1] } else { 0.0 },
        dm_in: if k + 1 < nz { dm[k + 1] } else { 0.0 },
        m_face: m[k] + m_center,
        m_in: if k + 1 < nz {
            m[k + 1] + m_center
        } else {
            m_center
        },
        g_face: crate::cgrav::at(cgrav, k),
        g_in: if k + 1 < nz {
            crate::cgrav::at(cgrav, k + 1)
        } else {
            G
        },
        r_start: r_start[k],
        r_start_in: if k + 1 < nz { r_start[k + 1] } else { 0.0 },
        dt,
        dln: None,
    }
}

/// A per-mass quantity `q` of cells with face masses `m_old` (g, surface
/// first, mass inside each cell's outer face) averaged over the cells of
/// face masses `m_new`: the integral of the piecewise-constant `q` over
/// each new cell's mass range, divided by its mass, with the mass measured
/// from the centre. Conserves `sum dm q` where the meshes span the same
/// mass; a split cell's parts take its value and a merged cell the
/// mass-weighted mean. Material above the old surface takes the surface
/// cell's value.
#[must_use]
pub fn remap_conserved(m_old: &[f64], q: &[f64], m_new: &[f64]) -> Vec<f64> {
    let n = m_old.len();
    // Cumulative integral from the centre at each old face, centre first.
    let inner =
        |m: &[f64], k: usize| if k + 1 < m.len() { m[k + 1] } else { 0.0 };
    let mut c = vec![0.0; n + 1]; // c[j]: integral up to face j counted from the centre
    let mut faces = vec![0.0; n + 1];
    for j in 0..n {
        let k = n - 1 - j;
        faces[j + 1] = m_old[k];
        c[j + 1] = c[j] + q[k] * (m_old[k] - inner(m_old, k));
    }
    let cum = |x: f64| -> f64 {
        if x >= faces[n] {
            return c[n] + q[0] * (x - faces[n]);
        }
        if x <= 0.0 {
            return 0.0;
        }
        let j = faces.partition_point(|&f| f <= x).max(1);
        let f = (x - faces[j - 1]) / (faces[j] - faces[j - 1]);
        c[j - 1] + f * (c[j] - c[j - 1])
    };
    (0..m_new.len())
        .map(|k| {
            let (hi, lo) = (m_new[k], inner(m_new, k));
            (cum(hi) - cum(lo)) / (hi - lo)
        })
        .collect()
}

/// Start radii (cm) at the faces of a state with face masses `m` from a
/// start state with face masses `m_start` and face `ln r` `ln_r_start`:
/// the start state's own radii when the masses are the same, else `r^3`
/// interpolated linearly in mass (the start surface's radius above the
/// start mass).
#[must_use]
pub fn start_radii(m: &[f64], m_start: &[f64], ln_r_start: &[f64]) -> Vec<f64> {
    let r0: Vec<f64> = ln_r_start.iter().map(|v| Exact::exp(*v)).collect();
    if m.len() == m_start.len()
        && m.iter()
            .zip(m_start)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    {
        return r0;
    }
    let n0 = m_start.len();
    m.iter()
        .map(|&mk| {
            if mk >= m_start[0] {
                return r0[0];
            }
            // Faces run outward-in: m_start decreases with the index; the
            // centre (m = 0, r = 0) closes the table.
            let j = m_start.partition_point(|&x| x > mk);
            let (m_hi, r_hi) = (m_start[j - 1], r0[j - 1]);
            let (m_lo, r_lo) = if j < n0 {
                (m_start[j], r0[j])
            } else {
                (0.0, 0.0)
            };
            if mk.to_bits() == m_hi.to_bits() {
                return r_hi;
            }
            let f = (mk - m_lo) / (m_hi - m_lo);
            let r3 = r_lo * r_lo * r_lo
                + f * (r_hi * r_hi * r_hi - r_lo * r_lo * r_lo);
            Exact::pow(r3, 1.0 / 3.0)
        })
        .collect()
}

/// [`start_radii`] with each new face inside an old cell placed by the
/// volume fractions of a state on the new faces (`ln_r_shape`, one per
/// entry of `m`): such a face gets `r^3 = r_lo^3 + f (r_hi^3 - r_lo^3)`,
/// `f` its share of that state's volume between the new faces at the old
/// cell's outer and inner masses, in place of its share of the mass. Faces
/// on old faces (to `1e-13` of the mass) are as in [`start_radii`], and so
/// is every face when `ln_r_shape` does not hold one radius per face.
#[must_use]
pub fn start_radii_shaped(
    m: &[f64],
    m_start: &[f64],
    ln_r_start: &[f64],
    ln_r_shape: &[f64],
) -> Vec<f64> {
    let mut out = start_radii(m, m_start, ln_r_start);
    if ln_r_shape.len() != m.len() {
        return out;
    }
    let r0: Vec<f64> = ln_r_start.iter().map(|v| Exact::exp(*v)).collect();
    let cube = |v: f64| v * v * v;
    let shape = |k: usize| cube(Exact::exp(ln_r_shape[k]));
    let n0 = m_start.len();
    for k in 0..m.len() {
        let mk = m[k];
        if mk >= m_start[0] {
            continue;
        }
        // Faces run outward-in: the old cell `j - 1` holds `mk`.
        let j = m_start.partition_point(|&x| x > mk);
        let (m_hi, m_lo) =
            (m_start[j - 1], if j < n0 { m_start[j] } else { 0.0 });
        let tol = 1e-13 * m_hi;
        if (mk - m_hi).abs() <= tol || (j < n0 && (mk - m_lo).abs() <= tol) {
            continue;
        }
        // The new faces on the old cell's faces (the centre for the
        // innermost cell).
        let mut k_hi = k;
        while k_hi > 0 && m[k_hi] < m_hi - tol {
            k_hi -= 1;
        }
        let s_lo = if j < n0 {
            let mut k_lo = k;
            while k_lo + 1 < m.len() && m[k_lo] > m_lo + tol {
                k_lo += 1;
            }
            shape(k_lo)
        } else {
            0.0
        };
        let (r_hi, r_lo) = (r0[j - 1], if j < n0 { r0[j] } else { 0.0 });
        let f = (shape(k) - s_lo) / (shape(k_hi) - s_lo);
        out[k] =
            Exact::pow(cube(r_lo) + f * (cube(r_hi) - cube(r_lo)), 1.0 / 3.0);
    }
    out
}

/// Mass inside each face above the inner boundary (g), summed from the
/// innermost cell with compensation: MESA's `q(k) xmstar`. The mass inside
/// the face is this plus `M_center` ([`State::inner`], `#2225` G18);
/// differences of masses come from `dm`, never from these sums.
#[must_use]
pub fn face_masses(dm: &[f64]) -> Vec<f64> {
    let mut m = vec![0.0; dm.len()];
    let (mut s, mut comp) = (0.0_f64, 0.0_f64);
    for k in (0..dm.len()).rev() {
        let y = dm[k] - comp;
        let t = s + y;
        comp = (t - s) - y;
        s = t;
        m[k] = s;
    }
    m
}

/// Mean mass and charge numbers of zone `k` of `x`, whose species are
/// `sp`.
#[must_use]
pub fn abar_zbar(
    sp: &Species,
    x: &spyres_next_engine::state::SpeciesMajor,
    k: usize,
) -> (f64, f64) {
    sp.abar_zbar(x, k)
}

/// A thermodynamic batch of the whole star from a state of species `sp`.
#[must_use]
pub fn thermo_batch(sp: &Species, state: &State) -> ThermoBatch {
    let mut b = ThermoBatch::default();
    fill_thermo_batch(sp, state, &mut b);
    b
}

/// Fills `b` with the thermodynamic batch of the whole star (species
/// `sp`), reusing its allocations.
pub fn fill_thermo_batch(sp: &Species, state: &State, b: &mut ThermoBatch) {
    let nz = state.n_zones();
    b.first_zone = 0;
    b.ln_rho.clone_from(&state.ln_rho);
    b.ln_t.clone_from(&state.ln_t);
    b.x.clone_from(&state.x);
    b.eta.clear();
    b.abar.resize(nz, 0.0);
    b.zbar.resize(nz, 0.0);
    for k in 0..nz {
        (b.abar[k], b.zbar[k]) = abar_zbar(sp, &state.x, k);
    }
}

/// Working storage of [`StarStructure`], owned by the engine: the network
/// batch, output and buffers of the current iterate.
#[derive(Debug, Default)]
pub struct StructureScratch {
    batch: ThermoBatch,
    net: NetOut,
    /// One warm-start entry per zone chunk.
    hints: Vec<NetHints>,
    /// Per-cell face-flux mixing heating rates `E_{k+1} - E_k` (`erg s^-1`)
    /// evaluated at the current Newton iterate (`#2461`).
    mix_heat: Vec<f64>,
    /// Exact face enthalpy-flux slopes (`dE/dlnT_f`, `dE/dlnP_f`) at the
    /// current Newton iterate (`#2461`).
    face_slopes: Vec<crate::mix_heat::FaceMixSlope>,
}

impl StructureScratch {
    /// Inputs and output of the last network evaluation (the last Newton
    /// iterate of the last try), for drivers that carry them to the
    /// accepted state ([`crate::rowmicro`]).
    #[must_use]
    pub const fn network(&self) -> (&ThermoBatch, &NetOut) {
        (&self.batch, &self.net)
    }
}

impl Clone for StructureScratch {
    fn clone(&self) -> Self {
        Self {
            batch: self.batch.clone(),
            net: self.net.clone(),
            hints: Vec::new(),
            mix_heat: self.mix_heat.clone(),
            face_slopes: self.face_slopes.clone(),
        }
    }
}

/// The parts of the atmosphere at one surface state that are computed
/// outside the rows: the table boundary (under a table) and the `T_tau`
/// atmosphere of an opacity choice that needs the microphysics.
#[derive(Debug, Clone, Copy, Default)]
struct ZoneAtm {
    point: Option<Result<crate::surface::AtmPoint, SurfaceError>>,
    table: Option<Result<crate::surface_table::TableEval, SurfaceError>>,
}

/// The last atmosphere a structure evaluated, keyed by the bits of its
/// inputs.
type AtmMemo = Arc<std::sync::Mutex<Option<(Vec<u64>, ZoneAtm)>>>;

/// The last [`crate::photosphere::PhotProfile`] a structure evaluated,
/// keyed by the bits of its inputs.
type PhotMemo =
    Arc<std::sync::Mutex<Option<(Vec<u64>, crate::photosphere::PhotProfile)>>>;

/// The structure equations.
// Independent switches of the equations, not a state machine.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone)]
pub struct StarStructure {
    /// Convection settings.
    pub conv: Convection,
    /// Apply the grey boundary at the centre of the outer cell, at
    /// `tau = 2/3 + kap dm_0 / (8 pi R^2)` (default); `false` applies it at
    /// `tau = 2/3` to the outer cell's values (lab comparison).
    pub surface_half_cell: bool,
    /// MESA's `use_momentum_outer_BC` (`hydro_eqns.f90:782-794`,
    /// `hydro_momentum.f90:38-55`): uses `P_surf` directly without the
    /// half-cell offset and replaces `set_Psurf_BC` with
    /// `do_surf_momentum_eqn` (`T_bc` keeps its half-cell offset).
    pub momentum_outer_bc: bool,
    /// The outer boundary: [`Surface::Grey`] (default) or MESA's `T_tau`
    /// atmosphere ([`crate::surface`]).
    pub surface: Surface,
    /// `include_L_in_correction_limits` (default `true`): when `false`, zeroes
    /// luminosity weights in Newton's correction norm and max.
    pub include_l_in_correction_limits: bool,
    /// The atmosphere's microphysics, for the `T_tau` opacity choices
    /// that need it ([`crate::surface_solve`]).
    pub atm_micro: Option<crate::surface_solve::AtmMicro>,
    /// Optional starspot settings (`do_starspots`, `fspot`, `xspot`).
    pub starspots: Option<crate::mlt::Starspots>,
    /// MESA's `mlt_Pturb_factor` (`controls.defaults:2296`, `0.0` default).
    pub mlt_pturb_factor: f64,
    /// MESA's `include_mlt_Pturb_in_thermodynamic_gradients`
    /// (`controls_dev.defaults:212`, `false` default).
    pub include_mlt_pturb_in_thermodynamic_gradients: bool,
    /// True while evolving a relaxation (`s% doing_relax`).
    pub doing_relax: bool,
    /// True until the first step of the run is accepted
    /// (`s% doing_first_model_of_run`).
    pub first_model_of_run: bool,
    /// Per-step precomputed `PB_i` for `starspot_tweak_gradr`. MESA recomputes
    /// `PB_i` on every Newton iterate; here it is fixed at the start of the
    /// step for solver smoothness.
    starspot_pb_i: Option<f64>,
    /// The model-atmosphere tables, for a table boundary
    /// ([`crate::surface_table`]).
    pub atm_tables: Option<Arc<dyn crate::surface_table::AtmTableSource>>,
    /// The last atmosphere evaluated, with its inputs.
    atm_memo: AtmMemo,
    /// MESA's `use_T_tau_gradr_factor` under a `T_tau` boundary: the
    /// radiative gradient of each face times `1 + q'(tau)` at the face's
    /// optical depth on the iterate (`hydro_vars.f90:586-597`,
    /// [`crate::photosphere`]).
    pub t_tau_gradr_factor: bool,
    /// The last photosphere profile evaluated, with its inputs.
    phot_memo: PhotMemo,
    /// The outer cell's opacity at the start of the step (cm^2 g^-1).
    kap_start_surface: f64,
    network: Arc<StarNetwork>,
    eos: OracleEos,
    ln_rho_start: Vec<f64>,
    ln_t_start: Vec<f64>,
    lum_start: Vec<f64>,
    rho_start: Vec<f64>,
    /// User `other_energy` (`Extras::extra_heat`) evaluated once per step on
    /// the start state with plain values (`evolve.f90:1649`).
    extra_heat_held: Arc<std::sync::Mutex<Option<Vec<f64>>>>,
    l_scale: f64,
    /// Per try: start-of-step specific energy (erg g^-1) and the mass
    /// inside each face (g).
    e_start: Vec<f64>,
    m_face: Vec<f64>,
    /// Take the start-of-step energy from the held microphysics of the
    /// step's start state (its own composition, as MESA's `dedt` form,
    /// `energy_start`, `star/private/struct_burn_mix.f90:302` and
    /// `star/private/hydro_energy.f90:435`; default), instead of
    /// evaluating the EOS at the start density and temperature with the
    /// try's composition (`false`, kept for comparisons, `#2225`).
    pub held_start_energy: bool,
    /// Multiple of MESA's `eps_diffusion` (the try's
    /// [`StepProducts::eps_diffusion`]) added to the sources: `heating -
    /// held`, where `heating` is `do_diffusion_heating` and `held` is 1
    /// when the start energy is taken before diffusion
    /// ([`Self::held_start_energy`]). MESA resets `energy_start` after
    /// diffusion (`star/private/struct_burn_mix.f90:302`, noted at
    /// `element_diffusion.f90:78-80`), so its `e - e_start` holds none of
    /// diffusion's change and `eps_diffusion` adds it back when heating is
    /// on (`hydro_energy.f90:252-256`); the held start energy keeps the
    /// change in `e - e_start` already, so with heating on it needs
    /// nothing (0, the default) and with heating off it takes it out (-1).
    pub diffusion_heat: f64,
    /// The try's source from [`Self::diffusion_heat`] per cell, plus the
    /// white-dwarf sedimentation heating
    /// ([`StepProducts::eps_wd_sedimentation`]) when on, plus phase
    /// separation's source ([`StepProducts::eps_phase_separation`]) when
    /// on (erg g^-1 s^-1; empty: none).
    eps_diffusion: Vec<f64>,
    /// MESA's irradiation ([`crate::irradiation`]); off by default.
    pub irradiation: crate::irradiation::Irradiation,
    /// Extra heating from `relax_entropy`
    /// ([`crate::relax_ops::RelaxEntropyHeat`]); `None` outside
    /// `relax_entropy`.
    pub relax_extra_heat: Option<crate::relax_ops::RelaxEntropyHeat>,
    /// MESA's targeted energy injection (`check_for_extra_heat`,
    /// `evolve.f90:1692-1740`; off by default).
    pub extra_heat_cfg: crate::extra_heat::ExtraHeatInjection,
    /// Fallback end time (`s`) for [`Self::extra_heat_cfg`] from
    /// `max_age_in_seconds`, `max_age_in_days`, or `max_age`.
    pub extra_heat_end_time: Option<f64>,
    /// Initial model total energy (`erg`) captured on the first step when
    /// [`Self::extra_heat_cfg`] is active.
    total_energy_initial: Option<f64>,
    /// Shared per-cell injected heating (`erg g^-1 s^-1`) for the active
    /// step, read by `Micro::energy_balance`.
    pub last_injected_extra_heat: Option<Arc<std::sync::Mutex<Vec<f64>>>>,
    /// Shared per-cell `eps_diffusion` total (`erg g^-1 s^-1`: diffusion
    /// settling heat, WD sedimentation, phase separation, and injected
    /// extra heat) for the active step, read by `Micro::energy_balance`.
    pub last_eps_diffusion: Option<Arc<std::sync::Mutex<Vec<f64>>>>,
    /// Values a relax changes between models
    /// ([`crate::irradiation::LiveControls`]): when set, they replace
    /// [`Self::irradiation`] and the `T_tau` boundary's `tau_factor` at
    /// each try's start.
    pub live: Option<crate::irradiation::LiveControls>,
    /// Heating kernel injected by `do_relax_entropy` (`relax.f90:942-943`).
    pub entropy_relax_heat:
        Option<Arc<crate::relax_profiles::EntropyRelaxHeat>>,
    /// The try's mass above each cell's outer face (g) while the
    /// irradiation is on (empty: off).
    m_above: Vec<f64>,
    /// Specific energy of the step's start state, from its held
    /// microphysics (erg g^-1); kept with the held start energy and
    /// whenever `eps_mdot` is on.
    e_held: Vec<f64>,
    /// Start-of-step pressure from the held microphysics (dyn cm^-2) and
    /// per-try pressure used by time-centred [`EnergyForm::LocalWork`].
    p_held: Vec<f64>,
    p_start: Vec<f64>,
    /// Use time-centred pressure `0.5 * (P + P_start)` in
    /// [`EnergyForm::LocalWork`] (`use_time_centered_eps_grav`; default
    /// `false`).
    pub time_centered_local_work: bool,
    /// The work through a face in [`EnergyForm::TotalEnergy`]
    /// ([`TotalWork`]; lab departure, `#2398`, default
    /// [`TotalWork::EndPressure`]).
    pub total_work: TotalWork,
    /// Lab: record the step's energy budget in [`crate::diag`] at
    /// acceptance (kept in the private `budget` memory).
    pub record_budget: bool,
    budget: BudgetMemory,
    /// Lab fault injection: factor on the network's nuclear heating and its
    /// partials in these equations only (`1`, none, by default).
    pub eps_nuc_factor: f64,
    /// Scale on thermal neutrino loss (`non_nuc_neu_factor`).
    pub non_nuc_neu_factor: f64,
    /// Time-centre thermal neutrino losses as `0.5 * (start + end)` in the
    /// luminosity row and ledger (`hydro_energy.f90:241-245`,
    /// `evolve.f90:1241-1242`).
    pub neu_mean: bool,
    /// Start-of-step thermal neutrino loss (erg g^-1 s^-1) per cell,
    /// evaluated at `(ln_rho_start, ln_t_start)` with the post-split-burn
    /// composition (`struct_burn_mix.f90:312`).
    eps_neu_start: Vec<f64>,
    /// Shared copy of `eps_neu_start` read by the energy ledger in `run.rs`.
    pub neu_start_shared: Option<Arc<std::sync::Mutex<Vec<f64>>>>,
    /// `L_nuc / L_surf` of the last network evaluation (bits of an `f64`),
    /// for the MESA limits' near-ZAMS gate (`#2226`): written after every
    /// evaluation, so after a try it holds the try's last iterate.
    pub lnuc_div_l: Option<Arc<AtomicU64>>,
    /// Central `ln P` (dyn cm^-2) of the last network evaluation (bits of
    /// an `f64`), for `delta_lgP_cntr_limit` / `delta_lgP_cntr_hard_limit`.
    pub ln_p_cntr: Option<Arc<AtomicU64>>,
    /// Where each network evaluation writes the burning powers of the
    /// iterate ([`crate::mesa_limits::BurnPowers`]), for
    /// [`crate::mesa_limits::MesaLimits`] (`None`: the limits are off).
    pub burn_powers: Option<crate::mesa_limits::PowerSlot>,
    /// Where each network evaluation writes `eps_nuc` and the pressure
    /// scale height per cell ([`crate::mesa_limits::EpsNucSnapshot`]),
    /// for `check_dlog_eps_nuc_change` (`None`: the limit is off).
    pub eps_nuc_state: Option<crate::mesa_limits::EpsNucSlot>,
    /// With the response corrector: the last composition pass's record
    /// ([`crate::response::structure_eps`]) replaces the network's
    /// `eps_nuc` and its partials (`#2226`).
    pub burn_record: Option<crate::response::SharedBurn>,
    /// The composer's time-scheme word ([`crate::compose::SharedScheme`]),
    /// carried here for the run (`#2225`).
    pub burn_scheme: Option<crate::compose::SharedScheme>,
    /// MESA's operator-split burn ([`crate::opsplit`]): in the cells the
    /// try burned alone, `eps_nuc` is the constant `burn_avg_epsnuc` with
    /// no partials (`hydro_energy.f90:228-232`) and the start energy is the
    /// burned composition's (`struct_burn_mix.f90:302`).
    pub op_split: Option<crate::opsplit::SharedOpSplit>,
    /// MESA's `make_gradr_sticky_in_solver_iters` ([`crate::sticky`]):
    /// faces latched radiative for the rest of the solve.
    pub sticky: crate::sticky::GradrSticky,
    /// Shared receipt book for per-step verification of the solved energy
    /// form (`#2432` item 1).
    pub receipts: Option<crate::receipts::ReceiptHandle>,
    /// The try's no-mixing mask per face
    /// ([`StepProducts::no_mixing_faces`]; empty: none): a masked face
    /// takes `no_mixing` with `gradT = gradr` (`turb_info.f90:143-159`).
    no_mixing_faces: Vec<i8>,
    /// The radiative-root hold of faces whose TDC root cycles in a solve
    /// ([`crate::tdc_hold`]; set from [`crate::StarConfig::tdc_hold`]).
    pub tdc_hold: crate::tdc_hold::TdcHold,
    /// The Ledoux composition term per face, published by the mixing at
    /// the start of each try (`#2225`, P3a); `None` under Schwarzschild.
    pub face_terms: Option<crate::ledoux::FaceTerms>,
    /// The case's `other_cgrav` ([`crate::cgrav`]): formed on the step's
    /// start state when the structure prepares the step, and again on a
    /// try's state after its mass change ([`Self::prepare_eps_mdot`]);
    /// `None`: [`G`] at every face.
    pub cgrav_rule: Option<crate::cgrav::Cgrav>,
    /// The per-face gravitational constant held for the try (empty without
    /// a rule).
    cgrav: Vec<f64>,
    /// The case's `other_alpha_mlt` rule, which the structure forms on the
    /// step's start state for the mixing ([`crate::alpha_mlt`], `#2225`).
    /// The rows never read it: as in MESA their mixing-length theory takes
    /// [`Convection::alpha`] at every face.
    pub alpha_slot: Option<crate::alpha_mlt::AlphaSlot>,
    /// Optional per-face `adjust_mlt_gradT_fraction` slot shared with mixing.
    pub gradt_fraction_slot: Option<crate::hooks::OtherGradTFractionSlot>,
    /// MESA's `okay_to_reduce_gradT_excess` with its controls
    /// ([`crate::gradt_excess`]); `None`: off, MESA's default.
    pub gradt_excess: Option<crate::gradt_excess::GradTExcessControls>,
    /// The boost fraction carried between steps under
    /// [`StarStructure::gradt_excess`].
    excess_state: crate::gradt_excess::ExcessState,
    /// The reduction the current try holds (`None`: off, or no boost).
    excess_held: Option<crate::gradt_excess::Held>,
    /// Counts of faces changing a gate of the reduction between the
    /// evaluations of a solve, for the run record ([`crate::diag`]).
    excess_gates: crate::gradt_excess::GateTrack,
    /// Record the gates ([`StarStructure::excess_gates`]): set when the
    /// environment has `STAR_MLTPP_GATES`, read at each try. Off by
    /// default, since it evaluates every face a second time.
    excess_gate_record: bool,
    /// Rotation in the structure ([`crate::rotation::StructureRotation`],
    /// `#2225`); `None`: off, and a state that carries `j_rot` is refused.
    pub rotation: Option<crate::rotation::StructureRotation>,
    /// Optional binary Roche tidal deformation slot
    /// ([`crate::rotation::TidalSlot`]); `None` for single stars.
    pub tidal: Option<crate::rotation::TidalSlot>,
    /// `fp_rot` per face of the current try, formed when the structure
    /// solve is prepared and held through its iterations
    /// ([`crate::rotation::HeldRotation`]); empty without rotation or with
    /// `use_gravity_rotation_correction` off.
    rot_fp: Vec<f64>,
    /// `ft_rot / fp_rot` per face of the current try, held likewise, on
    /// the radiative gradient ([`FaceIn::gradr_factor`]); empty without
    /// rotation or with `mlt_use_rotation_correction` off.
    rot_gradr: Vec<f64>,
    /// Whether `rot_fp` and `rot_gradr` were already formed on pass 1 of the
    /// current try; cleared on `prepare`, `on_accept`, `on_reject`, and
    /// `restore` so passes 2..N of the same try hold pass 1's factors fixed
    /// (matching MESA `evolve.f90:590-655`, `solver_support.f90:832`).
    rot_held_try: bool,
    /// With remeshing, the remesh plan's slot for the last iterate
    /// ([`crate::remesh::StarMesh::iterate`]): `ln P` and `eps_nuc` per cell,
    /// written after every network evaluation, so after a step it holds the
    /// accepted try's last iterate (`#2225`).
    pub plan_iterate:
        Option<Arc<std::sync::Mutex<Option<crate::remesh::IterateRaw>>>>,
    /// Whether [`StarStructure::plan_iterate`] also takes the iterate's
    /// burning categories (the plan uses MESA's burning factors).
    pub plan_iterate_cats: bool,
    /// The composition term held for this try's solve (empty: zero).
    glc: Vec<f64>,
    /// Form of the energy equation's work and gravitational terms: the
    /// asked form, and during a solve the try's ([`accretion_form`]).
    pub energy_form: EnergyForm,
    /// The asked form, kept at the first solve while [`Self::energy_form`]
    /// holds the try's.
    asked_form: Option<EnergyForm>,
    /// Take the total-energy form while a step adds mass
    /// ([`accretion_form`]).
    pub accrete_total: bool,
    /// [`EnergyForm::EpsGrav`]: the omissions of MESA's terms already
    /// printed for this engine, `[Coulomb branch, composition term]`, so
    /// each is said once.
    eps_grav_noted: [bool; 2],
    /// Face `ln r` and face masses of the step's start state, and (per try)
    /// the start radius at each trial face's mass coordinate (cm).
    ln_r_start: Vec<f64>,
    m_face_start: Vec<f64>,
    r_start: Vec<f64>,
    /// With velocities, `ln` of each [`Self::r_start`] (per try): the
    /// origin of the change of `ln r` from which the face velocity is
    /// formed ([`velocity::from_change`]).
    ln_r0: Vec<f64>,
    /// Trailing double-double parts of `ln_r` produced by
    /// `wind_mesh::update_radius_dd` (length `nz` when active, empty
    /// otherwise), paired with `ctx.low` in [`volume_row`].
    ln_r_lo0: Vec<f64>,
    /// Face velocities of the step's start state (cm s^-1; empty when the
    /// state has none, [`crate::velocity`]), and the start sound speed of
    /// each cell (cm s^-1) for the eliminated velocity's Newton weight.
    v_start: Vec<f64>,
    cs_start: Vec<f64>,
    /// Under [`MltOption::Tdc`], the step's start speeds and residual
    /// scales from the start state ([`TdcStart`]; `None`: no speeds, or
    /// another option).
    tdc_start: Option<TdcStart>,
    /// MESA's `(max_conv_vel_div_csound, max_conv_vel_div_csound_maxq)`
    /// (`turb_support.f90:271-278`); default `(1e99, -1.0)`.
    pub conv_vel_cap: (f64, f64),
    /// Peak count of faces whose start `mlt_vc` exceeded `conv_vel_cap`.
    pub max_vel_cap_faces: usize,
    /// Peak count of convective faces shut off by `riemann::cut_convection`.
    pub max_conv_cut_faces: usize,
    /// MESA's `steps_before_use_TDC` under [`MltOption::Tdc`]: a step whose
    /// start state's model number is below it runs `'Cox'` at every face
    /// ([`TdcStart::cox`], shared with the mixing) and still writes its solved speeds, as MESA's
    /// `'Cox'` sets `mlt_vc` (`star/private/turb_info.f90:266, 309`), so
    /// the first TDC step starts from the last `'Cox'` step's speeds
    /// carried through the remesh (`evolve.f90:390-396`,
    /// `evolve_support.f90:58`, `turb_support.f90:314-315`); `0` never
    /// switches.
    pub steps_before_use_tdc: u64,
    /// The step's start, published to the mixing
    /// ([`crate::conv_speed::SharedStart`]) when set.
    pub tdc_shared: Option<crate::conv_speed::SharedStart>,
    /// Time discretisation of the energy equation.
    pub time_scheme: TimeScheme,
    /// Lab fault injection: factor `1 + bdf_history_fault` on the held
    /// energy changes carried through a remesh (`0`, none).
    pub bdf_history_fault: f64,
    /// [`TimeScheme::Bdf2`]'s whole-step order choice: backward Euler when
    /// [`bdf2_flip_share`] exceeds this ([`BDF2_FLIP_SHARE`] by default;
    /// `1` or more never chooses it).
    pub bdf_flip_share: f64,
    /// With [`TimeScheme::Bdf2`], the previous start radii carried through
    /// a remesh are placed at the new faces inside a split cell by the
    /// start state's own volume fractions ([`start_radii_shaped`]), as the
    /// remesher places those faces with `split_slopes` (`#2225`); off, by
    /// mass (constant density, the remesher's placement without slopes).
    pub history_split_volume: bool,
    /// With [`TimeScheme::Bdf2`] and remeshing, the remesher's record of
    /// the state it remapped ([`crate::remesh::StarMesh::old_energy`]).
    pub old_energy:
        Option<Arc<std::sync::Mutex<Option<crate::remesh::OldEnergy>>>>,
    /// With [`TimeScheme::Bdf2`], the accepted try's scheme, written at
    /// acceptance for the driver's energy check.
    pub bdf_record: Option<Arc<std::sync::Mutex<Option<Bdf2Record>>>>,
    /// What the last accepted step leaves for the next ([`Bdf2Carry`]).
    bdf_carry: Option<Bdf2Carry>,
    /// This step's history on the start mesh: `e^n - e^{n-1}` per cell,
    /// `r^{n-1}` per face, the face masses and the previous step (s).
    bdf_step: Option<Bdf2Step>,
    /// This try's constants (`None`: backward Euler) and why not BDF2.
    bdf_try: Option<Bdf2Terms>,
    /// The try's heat that belongs to the step as an amount, per cell, as
    /// `amount / dt` (erg g^-1 s^-1): the composition energy moved by
    /// diffusion and phase separation's source. Under
    /// [`TimeScheme::Bdf2`] it takes the weights of the energy change it
    /// accompanies (`a` now, `-b` of the step before), not that of a rate.
    step_heat: Vec<f64>,
    /// This try's carried change on its mesh, whatever the scheme chosen
    /// (kept for the next step's order choice).
    bdf_de_try: Option<Vec<f64>>,
    bdf_reason: &'static str,
    bdf_step_reason: &'static str,
    /// A remesh came before this step.
    bdf_events: Bdf2Events,
    /// The try's step (s).
    dt_try: f64,
    /// Scale factor on `eps_mdot` (`0.0`: disabled).
    pub eps_mdot_factor: f64,
    /// Scale on the `eps_mdot` radiative leakage fraction (`1.0` default).
    pub eps_mdot_leak_frac_factor: f64,
    /// Shared slot receiving [`crate::wind_mesh::AdjustMassStepRecord`] from
    /// `WindMesh::change_mass` (allocated only when `eps_mdot_factor != 0.0`).
    pub adjust_record: Option<
        Arc<std::sync::Mutex<Option<crate::wind_mesh::AdjustMassStepRecord>>>,
    >,
    /// Shared slot publishing [`EpsMdotStepData`] to `run.rs` for the energy
    /// check, ledger, and timing stats.
    pub eps_mdot_out: Option<Arc<std::sync::Mutex<Option<EpsMdotStepData>>>>,
    /// Opacity provider used for post-adjust MLT `gradt` when `eps_mdot` runs.
    pub kap_eps_mdot: Option<OracleKap>,
    /// Per-cell `eps_mdot` held fixed across Newton iterations of the try
    /// (`erg g^-1 s^-1`; empty means zero).
    eps_mdot: Vec<f64>,
    /// Try-scoped cache of `eps_mdot` and post-adjust start arrays, reused
    /// across corrector passes of the same try (cleared on `prepare`,
    /// `on_accept`, `on_reject`).
    try_eps_mdot: Option<TryEpsMdot>,
    /// Start-of-step face velocity (`v_flag`, `cm s^-1`), saved in `prepare`.
    vel_start: Option<Vec<f64>>,
    /// Face-velocity drag settings (`drag_coefficient`, `min_q_for_drag`,
    /// `use_drag_energy`).
    pub drag: velocity::DragConfig,
    /// MESA's cell velocity hydrodynamics (`u_flag`, [`Riemann`]; `None`:
    /// off). Set, the structure declares the unknown `u`
    /// ([`State::u`]) and takes the rows of [`crate::riemann`].
    pub riemann: Option<Riemann>,
    /// With [`Self::riemann`], the start state's cell velocities (cm s^-1)
    /// and, per face, whether its held mixing type is convective.
    u_start: Vec<f64>,
    u_conv: Vec<bool>,
    /// Shared per-face mixing classes published by
    /// [`crate::mixing::ConvectiveMixing::form`] after all mixing-table and
    /// singleton edits, read by [`Self::prepare_u`].
    pub u_mix_classes: Option<Arc<std::sync::Mutex<Vec<MixClass>>>>,
    /// Shared step-start `(u_start, cs_start)` published by [`Self::prepare`]
    /// to [`crate::mixing::ConvectiveMixing::u_start_shared`].
    pub u_start_shared: Option<crate::mixing::SharedUStart>,
    /// With velocities, where each try's sound speeds go for MESA's
    /// `dt_div_min_dr_div_cs_limit` ([`crate::mesa_limits::Sound`]).
    pub sound: Option<crate::mesa_limits::SoundSlot>,
    /// Optional `other_kap` override invoked only at `k == 0 && u_flag`.
    pub other_kap: Option<crate::hooks::OtherKapSlot>,
    /// Index of `h1` in `state.x` when [`Self::other_kap`] is set.
    pub h1_idx: Option<usize>,
    /// With [`Self::riemann`], the start state's microphysics, for the
    /// start model's convection ([`Self::u_conv`]).
    u_derived_start: Option<Derived>,
    /// Moving inner boundary velocity `v_center` (`cm s^-1`,
    /// `evolve.f90:571-579`, `hydro_energy.f90:643`).
    pub v_center: f64,
    /// Start-of-step inner boundary radius `R_center_old` (`cm`) and
    /// innermost cell start pressure `Peos_start(nz)` (`dyn cm^-2`).
    r_center_start: f64,
    p_center_start: f64,
    /// Optional Rayleigh-Taylor instability controls (`RTI_flag`).
    pub rti: Option<crate::rti::RtiControls>,
    /// Shared per-face `eta_RTI` (`cm^2 s^-1`) published for composition mixing.
    pub rti_eta_slot: Option<Arc<std::sync::Mutex<Vec<f64>>>>,
    /// Shared per-zone evolved `alpha_RTI` written back to the accepted state.
    pub rti_alpha_slot: Option<Arc<std::sync::Mutex<Vec<f64>>>>,
    /// `mix_factor` (`1.0` when mixing composition) passed to
    /// `set_rti_mixing_info`.
    pub rti_mix_factor: f64,
    /// `sig_term_limit` passed to `set_rti_mixing_info`.
    pub rti_sig_term_limit: f64,
    /// Optional `h1` species index for `RTI_C_X0_frac` boost.
    pub rti_h1_idx: Option<usize>,
    /// Per-step held RTI mixing flows `sig_RTI` (`g s^-1`), `eta_RTI`, and
    /// `alpha_RTI` (`empty` when off).
    rti_sig: Vec<f64>,
    rti_eta: Vec<f64>,
    rti_alpha: Vec<f64>,
    /// Temperature/timestep bounds where face velocity is forced to zero
    /// (`velocity_logT_lower_bound`,
    /// `max_dt_yrs_for_velocity_logT_lower_bound`).
    pub velocity_bounds: velocity::VelocityBounds,
    /// Lab (`STAR_MIX_CARRIES_HEAT=1`, D2, off by default): block-conserving
    /// cell-enthalpy redistribution across connected mixed blocks.
    pub mix_carries_heat: bool,
    /// Shared realized mixing blocks from `ConvectiveMixing` / `Composer`.
    pub mix_flux: Option<crate::mix_heat::SharedMixBlocks>,
    /// Try-scoped cache of D2 `FaceMixFlows` built once from mixing-only `dX`
    /// (reused across unchanged corrector passes).
    try_mix_heat: Option<TryMixHeat>,
    /// Last iterate's evaluated `(mix_heat, stats)` saved by `prepare_iterate`
    /// so `on_accept` records the accepted iterate's final values.
    last_face_eval: Arc<
        std::sync::Mutex<Option<(Vec<f64>, crate::mix_heat::MixHeatStats)>>,
    >,
    /// Accepted step's final D2 mixing enthalpy rates `E_{k+1} - E_k`
    /// (`erg s^-1`). Never read inside Newton rows (those use
    /// `StructureScratch::mix_heat`).
    mix_heat: Vec<f64>,
}

/// Try-scoped cache of D2 [`crate::mix_heat::FaceMixFlows`] so Pass 2+ of a
/// corrector pass reuses the exact Pass-1 face flows without rebuilding.
#[derive(Debug, Clone)]
struct TryMixHeat {
    model: u64,
    dt_bits: u64,
    l_scale: f64,
    blocks: crate::mix_heat::MixBlocks,
    flows: crate::mix_heat::FaceMixFlows,
}

#[derive(Debug, Clone)]
struct TryEpsMdot {
    eps_mdot: Vec<f64>,
    e_start: Vec<f64>,
    r_start: Vec<f64>,
    ln_r0: Vec<f64>,
    ln_r_lo0: Vec<f64>,
    rho_start: Vec<f64>,
    p_start: Vec<f64>,
}

/// Per-try output of `eval_eps_mdot` shared with `run.rs` so the energy
/// balance and ledger use the exact same post-adjust start state and heating
/// term as the structure equations (zero double-counting).
#[derive(Debug, Clone, PartialEq)]
pub struct EpsMdotStepData {
    /// Per-cell `eps_mdot` (`erg g^-1 s^-1`, length `nz`).
    pub eps_mdot: Vec<f64>,
    /// Surface acoustic work rate (`erg s^-1`).
    pub mdot_acoustic_surface: f64,
    /// Surface adiabatic energy rate (`erg s^-1`).
    pub mdot_adiabatic_surface: f64,
    /// Specific internal energy of the post-adjust start state, at the
    /// composition the adjustment left (`erg g^-1`).
    pub e_post_adjust: Vec<f64>,
    /// Density of the post-adjust start state (`g cm^-3`).
    pub rho_post_adjust: Vec<f64>,
    /// `ln rho` and `ln T` of the post-adjust start state, at which the
    /// books evaluate the start energy with the try's composition.
    pub ln_rho_post_adjust: Vec<f64>,
    /// See [`Self::ln_rho_post_adjust`].
    pub ln_t_post_adjust: Vec<f64>,
    /// Total pressure of the post-adjust start state (`dyn cm^-2`).
    pub p_post_adjust: Vec<f64>,
    /// Face radii of the post-adjust start state (`cm`).
    pub r_post_adjust: Vec<f64>,
    /// Wall time spent inside `eval_eps_mdot` (`ms`).
    pub eval_ms: f64,
}

/// What an accepted step leaves for the next under [`TimeScheme::Bdf2`],
/// on its end mesh: the start energies the rows used (erg g^-1), the start
/// radii of the faces (cm), the face masses (g) and the step (s).
#[derive(Debug, Clone, PartialEq)]
struct Bdf2Carry {
    /// Radius of each face at the end of that step (cm).
    r_end: Vec<f64>,
    e_start: Vec<f64>,
    r_start: Vec<f64>,
    m_face: Vec<f64>,
    dt: f64,
    /// The step's own carried change `e^n - e^{n-1}` on the end mesh, for
    /// the next step's order choice (`None` on a first step).
    de_prev: Option<Vec<f64>>,
}

/// One step's [`TimeScheme::Bdf2`] history on its start mesh.
#[derive(Debug, Clone, PartialEq)]
struct Bdf2Step {
    /// `e^n - e^{n-1}` per cell (erg g^-1).
    de: Vec<f64>,
    /// `r^{n-1}` per face (cm).
    r_prev: Vec<f64>,
    /// Face masses (g).
    m_face: Vec<f64>,
    /// The previous step (s).
    dt_prev: f64,
    /// The change before it, `e^{n-1} - e^{n-2}` per cell (erg g^-1),
    /// carried like `de` (`None` when the previous step had no history).
    de_prev: Option<Vec<f64>>,
}

/// What happened since the last step's start that the BDF2 history must
/// follow: a remesh (the history is carried through it).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
struct Bdf2Events {
    remeshed: bool,
}

/// The scheme of an accepted step: its BDF2 constants (`None`: backward
/// Euler) and, for backward Euler, why (`first step`, `step ratio`,
/// `no history on this mesh`, `off`).
#[derive(Debug, Clone, PartialEq)]
pub struct Bdf2Record {
    /// The step's constants on its mesh.
    pub terms: Option<Bdf2Terms>,
    /// Why backward Euler (empty under BDF2).
    pub reason: &'static str,
}

/// Start-of-step quantities for the energy budget (lab).
#[derive(Debug, Clone, Default)]
struct BudgetMemory {
    /// Gravitational energy of the start state (erg), mass (g), radius (cm).
    e_grav: f64,
    mass: f64,
    radius: f64,
    /// Step (s) and start density per cell before any mass-change map.
    dt: f64,
    rho_index: Vec<f64>,
}

/// Specific potential energy of each cell (erg g^-1), MESA's cell form
/// (`star_utils.f90:2232`, `cell_specific_PE`) as the structure rows use
/// it: `-G (m_k / r_k + m_{k+1} / r_{k+1}) / 2` with face masses `m` and
/// radii `r` of the cell's faces, `m` including the inner boundary's mass
/// and the innermost cell's inner term `-G M_center / R_center` (zero at a
/// true centre).
#[must_use]
pub fn cell_specific_pe(
    dm: &[f64],
    ln_r: &[f64],
    (m_center, r_center): (f64, f64),
) -> Vec<f64> {
    cell_specific_pe_cgrav(dm, ln_r, (m_center, r_center), &[])
}

/// [`cell_specific_pe`] with MESA's per-face `cgrav` (`star_utils.f90:
/// 2247-2268`: `cgrav(k)` at the outer face, `cgrav(k+1)` at the inner,
/// `cgrav(nz)` with the inner boundary; [`crate::cgrav`]) read by index;
/// empty: [`G`], in [`cell_specific_pe`]'s products bit for bit.
#[must_use]
pub fn cell_specific_pe_cgrav(
    dm: &[f64],
    ln_r: &[f64],
    (m_center, r_center): (f64, f64),
    cgrav: &[f64],
) -> Vec<f64> {
    let m = face_masses(dm);
    if !cgrav.is_empty() {
        let n = dm.len();
        let g = |k: usize| cgrav[k.min(cgrav.len() - 1)];
        return (0..n)
            .map(|k| {
                let inner = if k + 1 < n {
                    g(k + 1) * (m[k + 1] + m_center) / Exact::exp(ln_r[k + 1])
                } else if r_center > 0.0 {
                    g(k) * m_center / r_center
                } else {
                    0.0
                };
                -0.5 * (g(k) * (m[k] + m_center) / Exact::exp(ln_r[k]) + inner)
            })
            .collect();
    }
    let n = dm.len();
    (0..n)
        .map(|k| {
            // MESA's `cell_specific_PE` at the innermost cell reads
            // `-G M_center / R_center`, 0 at a true centre
            // (`star_utils.f90:2247-2262`, `#2225` G18).
            let inner = if k + 1 < n {
                (m[k + 1] + m_center) / Exact::exp(ln_r[k + 1])
            } else if r_center > 0.0 {
                m_center / r_center
            } else {
                0.0
            };
            -0.5 * G * ((m[k] + m_center) / Exact::exp(ln_r[k]) + inner)
        })
        .collect()
}

/// Discrete gravitational energy `-sum_k G m_k dm_bar_k / r_k` over faces
/// (erg), with `dm_bar_k = (dm_{k-1} + dm_k) / 2` (`dm_0 / 2` at the
/// surface): the weights of the hydrostatic rows, for which
/// `dE_grav = sum P d(1/rho) dm` holds discretely to first order; `m_k`
/// includes the inner boundary's mass `m_center` (g, `#2225` G18).
#[must_use]
pub fn grav_energy(dm: &[f64], ln_r: &[f64], m_center: f64) -> f64 {
    grav_energy_cgrav(dm, ln_r, m_center, &[])
}

/// [`grav_energy`] with the per-face `cgrav` read by index (the last
/// value past its end; empty: [`G`]; [`crate::cgrav`]).
#[must_use]
pub fn grav_energy_cgrav(
    dm: &[f64],
    ln_r: &[f64],
    m_center: f64,
    cgrav: &[f64],
) -> f64 {
    let m = face_masses(dm);
    let mut e = 0.0;
    for k in 0..dm.len() {
        let dm_bar = 0.5 * (if k > 0 { dm[k - 1] } else { 0.0 } + dm[k]);
        let g = if cgrav.is_empty() {
            G
        } else {
            cgrav[k.min(cgrav.len() - 1)]
        };
        e -= g * (m[k] + m_center) * dm_bar / Exact::exp(ln_r[k]);
    }
    e
}

/// Maps a [`crate::mix_heat::MixHeatError`] to [`EngineError`]:
/// only `RoundingLimit` becomes a recoverable retry; every other error stays
/// fatal (`EngineError::Component`).
fn mix_heat_err_to_engine(
    err: crate::mix_heat::MixHeatError,
    species_names: &[String],
    compose_converged: bool,
) -> EngineError {
    match err {
        crate::mix_heat::MixHeatError::RoundingLimit { .. }
        | crate::mix_heat::MixHeatError::RoundingRetry { .. } => {
            crate::mix_heat::record_mix_heat_rounding_retry();
            let detail = format!(
                "mix_heat_rounding_limit: {} (compose_converged={compose_converged})",
                err.format_with_species(species_names),
            );
            EngineError::Solve(SolveError::NotConverged {
                iterations: 0,
                detail: Some(detail),
            })
        }
        crate::mix_heat::MixHeatError::Fatal(e) => EngineError::Component {
            component: "star-structure",
            message: format!("mix_carries_heat: {e}"),
        },
    }
}

impl StarStructure {
    /// Builds and caches active interior face mass flows `J[k][i]` (`g s^-1`)
    /// from mixing-only `dX` when `STAR_MIX_CARRIES_HEAT=1` and
    /// `held_start_energy` is active. Actual enthalpy fluxes and slopes are
    /// evaluated at each Newton iterate in `prepare_iterate` (`#2461`).
    fn apply_mix_heat(
        &mut self,
        trial: &State,
        dt: f64,
        _has_mass_map: bool,
    ) -> Result<(), EngineError> {
        if !self.mix_carries_heat || !self.held_start_energy {
            self.mix_heat.clear();
            self.try_mix_heat = None;
            if let Ok(mut g) = self.last_face_eval.lock() {
                *g = None;
            }
            return Ok(());
        }
        let nz = trial.n_zones();
        let Some(slot) = &self.mix_flux else {
            self.mix_heat.clear();
            self.try_mix_heat = None;
            if let Ok(mut g) = self.last_face_eval.lock() {
                *g = None;
            }
            return Ok(());
        };
        let blocks_opt = slot
            .lock()
            .map_err(|_| EngineError::Component {
                component: "star-structure",
                message: "poisoned mix_flux mutex".to_owned(),
            })?
            .clone();
        let Some(blocks) = blocks_opt else {
            self.mix_heat.clear();
            self.try_mix_heat = None;
            if let Ok(mut g) = self.last_face_eval.lock() {
                *g = None;
            }
            return Ok(());
        };
        if blocks.blocks.is_empty() || blocks.nz != nz {
            self.mix_heat.clear();
            self.try_mix_heat = None;
            if let Ok(mut g) = self.last_face_eval.lock() {
                *g = None;
            }
            return Ok(());
        }
        let dt_bits = dt.to_bits();
        if let Some(cached) = &self.try_mix_heat {
            if cached.dt_bits == dt_bits && cached.blocks == blocks {
                crate::mix_heat::record_mix_heat_cache_hit();
                return Ok(());
            }
        }
        let flows =
            crate::mix_heat::build_face_mix_flows(&trial.dm, dt, &blocks)
                .map_err(|e| {
                    let names: Vec<String> = self
                        .network
                        .species()
                        .iter()
                        .map(|s| s.name.clone())
                        .collect();
                    mix_heat_err_to_engine(e, &names, true)
                })?;
        self.try_mix_heat = Some(TryMixHeat {
            model: trial.model_number.saturating_add(1),
            dt_bits,
            l_scale: self.l_scale,
            blocks,
            flows,
        });
        if let Ok(mut g) = self.last_face_eval.lock() {
            *g = None;
        }
        Ok(())
    }

    fn publish_eps_diffusion(&self) {
        if let Some(slot) = &self.last_eps_diffusion {
            if let Ok(mut g) = slot.lock() {
                g.clone_from(&self.eps_diffusion);
            }
        }
    }

    /// Evaluates `check_for_extra_heat` after `e_start`, `ln_r_start`, and
    /// `u_start` / `v_start` are populated on the trial's mesh.
    fn apply_extra_heat(
        &mut self,
        trial: &State,
        dt: f64,
        has_mass_map: bool,
    ) -> Result<(), EngineError> {
        self.apply_mix_heat(trial, dt, has_mass_map)?;
        if !self.extra_heat_cfg.is_active() {
            self.publish_eps_diffusion();
            return Ok(());
        }
        let nz = trial.n_zones();
        if self.e_start.len() != nz || self.ln_r_start.len() != nz {
            return Err(EngineError::Component {
                component: "star-structure",
                message: format!(
                    "extra_heat: start arrays ({}/{}) do not match nz={nz}",
                    self.e_start.len(),
                    self.ln_r_start.len()
                ),
            });
        }
        let e_old = crate::extra_heat::compute_total_energy(
            &trial.dm,
            &self.e_start,
            &self.ln_r_start,
            trial.inner.m,
            &self.cgrav,
            (!self.v_start.is_empty()).then_some(self.v_start.as_slice()),
            (!self.u_start.is_empty()).then_some(self.u_start.as_slice()),
        );
        let e_init = *self.total_energy_initial.get_or_insert(e_old);
        let mut inj = vec![0.0_f64; nz];
        let _p_inj = crate::extra_heat::eval_inject_extra_heat(
            &self.extra_heat_cfg,
            &trial.dm,
            trial.inner.m,
            trial.age,
            dt,
            self.extra_heat_end_time,
            e_init,
            e_old,
            &mut inj,
        )
        .map_err(|message| EngineError::Component {
            component: "star-structure",
            message,
        })?;
        if let Some(slot) = &self.last_injected_extra_heat {
            if let Ok(mut g) = slot.lock() {
                g.clone_from(&inj);
            }
        }
        if inj.iter().any(|&v| v != 0.0) {
            if self.eps_diffusion.is_empty() {
                self.eps_diffusion = inj;
            } else {
                for (e, v) in self.eps_diffusion.iter_mut().zip(&inj) {
                    *e += v;
                }
            }
        }
        self.publish_eps_diffusion();
        Ok(())
    }
    /// Structure equations with convection settings `conv`, the network
    /// `network` and the EOS `eos` (for the start-of-step energy).
    #[must_use]
    pub fn new(
        conv: Convection,
        network: Arc<StarNetwork>,
        eos: OracleEos,
    ) -> Self {
        Self {
            conv,
            surface_half_cell: true,
            momentum_outer_bc: false,
            surface: Surface::Grey,
            include_l_in_correction_limits: true,
            atm_micro: None,
            atm_tables: None,
            starspots: None,
            doing_relax: false,
            first_model_of_run: false,
            starspot_pb_i: None,
            atm_memo: AtmMemo::default(),
            t_tau_gradr_factor: false,
            phot_memo: PhotMemo::default(),
            kap_start_surface: f64::NAN,
            network,
            eos,
            ln_rho_start: Vec::new(),
            ln_t_start: Vec::new(),
            lum_start: Vec::new(),
            rho_start: Vec::new(),
            extra_heat_held: Arc::new(std::sync::Mutex::new(None)),
            l_scale: 1.0,
            e_start: Vec::new(),
            m_face: Vec::new(),
            record_budget: false,
            budget: BudgetMemory::default(),
            held_start_energy: true,
            diffusion_heat: 0.0,
            eps_diffusion: Vec::new(),
            irradiation: crate::irradiation::Irradiation::default(),
            relax_extra_heat: None,
            extra_heat_cfg: crate::extra_heat::ExtraHeatInjection::default(),
            extra_heat_end_time: None,
            total_energy_initial: None,
            last_injected_extra_heat: None,
            last_eps_diffusion: None,
            live: None,
            entropy_relax_heat: None,
            m_above: Vec::new(),
            e_held: Vec::new(),
            p_held: Vec::new(),
            p_start: Vec::new(),
            time_centered_local_work: false,
            total_work: TotalWork::EndPressure,
            eps_nuc_factor: 1.0,
            non_nuc_neu_factor: 1.0,
            neu_mean: true,
            eps_neu_start: Vec::new(),
            neu_start_shared: None,
            lnuc_div_l: None,
            ln_p_cntr: None,
            burn_powers: None,
            eps_nuc_state: None,
            burn_record: None,
            burn_scheme: None,
            op_split: None,
            sticky: crate::sticky::GradrSticky::default(),
            receipts: None,
            no_mixing_faces: Vec::new(),
            tdc_hold: crate::tdc_hold::TdcHold::default(),
            face_terms: None,
            cgrav_rule: None,
            cgrav: Vec::new(),
            alpha_slot: None,
            gradt_fraction_slot: None,
            gradt_excess: None,
            excess_state: crate::gradt_excess::ExcessState::new(),
            excess_held: None,
            excess_gates: crate::gradt_excess::GateTrack::default(),
            excess_gate_record: false,
            rotation: None,
            tidal: None,
            rot_fp: Vec::new(),
            rot_gradr: Vec::new(),
            rot_held_try: false,
            plan_iterate: None,
            plan_iterate_cats: false,
            glc: Vec::new(),
            energy_form: EnergyForm::LocalWork,
            asked_form: None,
            accrete_total: false,
            eps_grav_noted: [false; 2],
            ln_r_start: Vec::new(),
            m_face_start: Vec::new(),
            r_start: Vec::new(),
            ln_r0: Vec::new(),
            ln_r_lo0: Vec::new(),
            v_start: Vec::new(),
            cs_start: Vec::new(),
            tdc_start: None,
            conv_vel_cap: (1e99, -1.0),
            max_vel_cap_faces: 0,
            max_conv_cut_faces: 0,
            steps_before_use_tdc: 0,
            tdc_shared: None,
            mlt_pturb_factor: 0.0,
            include_mlt_pturb_in_thermodynamic_gradients: false,
            time_scheme: TimeScheme::BackwardEuler,
            bdf_history_fault: 0.0,
            bdf_flip_share: BDF2_FLIP_SHARE,
            history_split_volume: false,
            old_energy: None,
            bdf_record: None,
            bdf_carry: None,
            bdf_step: None,
            bdf_try: None,
            step_heat: Vec::new(),
            bdf_de_try: None,
            bdf_reason: "off",
            bdf_step_reason: "off",
            bdf_events: Bdf2Events::default(),
            dt_try: 0.0,
            eps_mdot_factor: 0.0,
            eps_mdot_leak_frac_factor: 1.0,
            adjust_record: None,
            eps_mdot_out: None,
            kap_eps_mdot: None,
            eps_mdot: Vec::new(),
            try_eps_mdot: None,
            vel_start: None,
            drag: velocity::DragConfig::default(),
            riemann: None,
            u_start: Vec::new(),
            u_conv: Vec::new(),
            u_mix_classes: None,
            u_start_shared: None,
            sound: None,
            other_kap: None,
            h1_idx: None,
            u_derived_start: None,
            v_center: 0.0,
            r_center_start: 0.0,
            p_center_start: 0.0,
            rti: None,
            rti_eta_slot: None,
            rti_alpha_slot: None,
            rti_mix_factor: 1.0,
            rti_sig_term_limit: 1.0e13,
            rti_h1_idx: None,
            rti_sig: Vec::new(),
            rti_eta: Vec::new(),
            rti_alpha: Vec::new(),
            velocity_bounds: velocity::VelocityBounds::default(),
            mix_carries_heat: false,
            mix_flux: None,
            try_mix_heat: None,
            last_face_eval: Arc::new(std::sync::Mutex::new(None)),
            mix_heat: Vec::new(),
        }
    }

    fn network_at<P: MathPolicy>(
        &self,
        trial: &State,
        ln_p: &[f64],
        scratch: &mut StructureScratch,
        work: &mut CostCounters,
    ) -> Result<(), SolveError> {
        fill_thermo_batch(&self.network.species, trial, &mut scratch.batch);
        // The weak rates read the EOS degeneracy at the iterate (#2205),
        // which the iterate's EOS evaluation left in the side table.
        if self.network.network().reads_eta() {
            self.eos.fill_eta(&mut scratch.batch)?;
        }
        timers::count(timers::Count::NetStructure, trial.n_zones() as u64);
        // Only the energy outputs: the structure reads `eps_nuc` with its
        // partials, the row and plan carry-overs also the categories.
        spyres_next_micro::chunked::eval_chunked::<P, EpsOnly>(
            self.network.eps_network(),
            BatchKey::new(trial.model_number, 0),
            &scratch.batch,
            &mut scratch.net,
            &mut scratch.hints,
            work,
            spyres_next_micro::chunked::DEFAULT_CHUNK,
        )?;
        // A poisoned record (a panic elsewhere) leaves the network's.
        if let Some(rec) = self.burn_record.as_ref().and_then(|c| c.lock().ok())
        {
            let f = &mut scratch.net.eps_nuc;
            crate::response::structure_eps(
                &rec,
                &trial.ln_rho,
                &trial.ln_t,
                &mut f.val,
                &mut f.d_ln_rho,
                &mut f.d_ln_t,
            );
        }
        if let Some(os) = &self.op_split {
            if let Some((cells, avg)) = os.eps_of(trial.n_zones()) {
                let f = &mut scratch.net.eps_nuc;
                for (k, _) in cells.iter().enumerate().filter(|(_, c)| **c) {
                    f.val[k] = avg[k];
                    f.d_ln_rho[k] = 0.0;
                    f.d_ln_t[k] = 0.0;
                }
            }
        }
        #[allow(clippy::float_cmp)] // exactly 1 means no fault planted
        if self.eps_nuc_factor != 1.0 {
            let f = &mut scratch.net.eps_nuc;
            for v in
                f.val.iter_mut().chain(&mut f.d_ln_rho).chain(&mut f.d_ln_t)
            {
                *v *= self.eps_nuc_factor;
            }
        }
        if let Some(slot) = &self.lnuc_div_l {
            // `L_nuc = sum dm eps_nuc` over cells, as the history row's.
            let lnuc: f64 = trial
                .dm
                .iter()
                .zip(&scratch.net.eps_nuc.val)
                .map(|(dm, e)| dm * e)
                .sum();
            slot.store((lnuc / trial.lum[0]).to_bits(), Ordering::Relaxed);
        }
        if let Some(slot) = &self.ln_p_cntr {
            if let Some(&lp) = ln_p.last() {
                slot.store(lp.to_bits(), Ordering::Relaxed);
            }
        }
        if let Some(slot) = &self.burn_powers {
            // `set_power_info` (`report.f90:76-101`).
            let p = crate::mesa_limits::BurnPowers::of(
                &trial.dm,
                &scratch.net.eps_nuc.val,
                &scratch.net.eps_cats,
            );
            if let Ok(mut s) = slot.lock() {
                *s = p.unwrap_or(crate::mesa_limits::BurnPowers::UNSET);
            }
        }
        if let Some(slot) = &self.eps_nuc_state {
            let nz = trial.n_zones();
            if ln_p.len() >= nz {
                // MESA's pressure scale height at face `k` (`mlt.rs`
                // `gradr_hp`, linear mass interpolation for `k >= 1`).
                let mut scale_height = Vec::with_capacity(nz);
                let mut m_face: f64 =
                    trial.dm.iter().take(nz).sum::<f64>() + trial.inner.m;
                for k in 0..nz {
                    let (p_face, rho_face) = if k == 0 {
                        (Exact::exp(ln_p[0]), Exact::exp(trial.ln_rho[0]))
                    } else {
                        m_face -= trial.dm[k - 1];
                        let denom = trial.dm[k - 1] + trial.dm[k];
                        let wo = trial.dm[k] / denom;
                        let wi = trial.dm[k - 1] / denom;
                        let p = wo * Exact::exp(ln_p[k - 1])
                            + wi * Exact::exp(ln_p[k]);
                        let rho = wo * Exact::exp(trial.ln_rho[k - 1])
                            + wi * Exact::exp(trial.ln_rho[k]);
                        (p, rho)
                    };
                    let r_face = Exact::exp(trial.ln_r[k]);
                    // MESA's `cgrav(k)` (`star_utils.f90:1722-1743`).
                    let cg = crate::cgrav::at(&self.cgrav, k);
                    let g_face = cg * m_face / (r_face * r_face);
                    let h1 = p_face / (rho_face * g_face);
                    let h2 = (p_face / cg).sqrt() / rho_face;
                    scale_height.push(if h2 < h1 { h2 } else { h1 });
                }
                if let Ok(mut g) = slot.lock() {
                    *g = Some(crate::mesa_limits::EpsNucSnapshot {
                        eps_nuc: scratch.net.eps_nuc.val.clone(),
                        scale_height,
                    });
                }
            }
        }
        Ok(())
    }

    /// [`Self::zone_const`] with the photosphere and the `T_tau` gradient
    /// factor of `trial` on its opacities `derived` ([`Self::phot_profile`]):
    /// at zone 0 the photosphere's radius ratio and the atmosphere formed
    /// at it, and at each face `1 + q'(tau)` on the gradient factor.
    fn zone_const_phot<P: MathPolicy>(
        &self,
        dt: f64,
        trial: &State,
        derived: &Derived,
        k: usize,
    ) -> ZoneConst {
        let mut z = self.zone_const(dt, trial, k);
        if let Some(h) = &self.entropy_relax_heat {
            if let (Some(&m_tot), Some(&m_k), Some(&s_k), Some(&e_k)) = (
                self.m_face.first(),
                self.m_face.get(k),
                derived.eos.s.val.get(k),
                derived.eos.e.val.get(k),
            ) {
                if m_tot > 0.0 {
                    let xq_k = (m_tot - m_k + 0.5 * trial.dm[k]) / m_tot;
                    z.entropy_heat = h.extra_heat(xq_k, s_k, e_k);
                }
            }
        }
        if let Some(rot) = self.rotation {
            if rot.controls.w_div_wc_flag {
                if let Some(j_rot) = trial.j_rot.as_deref() {
                    let r_k = P::exp(trial.ln_r[k]);
                    match crate::rotation::solve_w_and_slopes::<P>(
                        r_k,
                        z.m_face,
                        j_rot[k],
                        z.cgrav,
                        &rot.controls,
                    ) {
                        Ok(ev) => {
                            if rot.gravity_correction {
                                z.fp = Some(ev.fp);
                                z.fp_dlnr = ev.dfp_dlnr;
                            }
                            if rot.mlt_correction {
                                z.gradr_factor = ev.gradr;
                                z.gradr_dlnr = ev.dgradr_dlnr;
                            }
                            z.ln_r_ref = trial.ln_r[k];
                        }
                        Err(msg) => {
                            crate::diag::set("w_div_wc", msg);
                            z.w_div_wc_bad = true;
                        }
                    }
                }
            }
        }
        if let Some(ph) = self.phot_profile::<P>(trial, &derived.kap.kap.val) {
            // With starspots MESA's atmosphere takes `Teff` from the
            // spotted `L(1) / alp` at `r(1)`, not at the photosphere
            // (`starspot_tweak_PT`, `starspots.f90:68-89`, read by
            // `get_surf_PT`, `hydro_vars.f90:443-446, 822`).
            // This rests on MESA's lines alone: no run covers a starspots
            // case with the photosphere inside the model.
            if k == 0 {
                if self.starspots.is_none() {
                    z.phot = ph.ratio;
                }
                if self.phot_inside() {
                    z.atm = self.atmosphere(trial, z.phot);
                }
            }
            if let Some(g) = ph.gradr.get(k) {
                // MESA's `ft_rot / fp_rot * gradr_factor(k)`
                // (`turb_info.f90:126`).
                z.gradr_factor *= g;
                z.gradr_dlnr *= g;
            }
        }
        if let Some(eh) = &self.relax_extra_heat {
            z.relax_extra_heat = eh.eval_cell(
                self.m_face[0],
                self.m_face[k],
                trial.dm[k],
                derived.eos.s.val[k],
                derived.eos.e.val[k],
            );
        }
        z
    }

    /// Populates `self.ln_r0` for sub-rounding `dln` tracking in
    /// `face_velocity`, `face_work`, and `dpe`. When the mass coordinates
    /// match `m_face_start` bit-for-bit (and `eps_mdot` did not rewrite
    /// `r_start`), keeps `ln_r_start` directly so `dln = 0` at the start
    /// state with zero `exp -> ln` round-trip error.
    fn refresh_ln_r0(&mut self, same_mass: bool) {
        self.ln_r0.clear();
        if self.energy_form == EnergyForm::TotalEnergy
            || !self.v_start.is_empty()
            || self.riemann.is_some()
        {
            if same_mass && self.ln_r_start.len() == self.r_start.len() {
                self.ln_r0.clone_from(&self.ln_r_start);
            } else {
                let n0 = self.m_face_start.len();
                let have_m = n0 > 0
                    && self.ln_r_start.len() == n0
                    && self.m_face.len() == self.r_start.len();
                self.ln_r0.extend((0..self.r_start.len()).map(|k| {
                    if have_m {
                        let mk = self.m_face[k];
                        let j = self.m_face_start.partition_point(|&x| x > mk);
                        if j > 0
                            && self.m_face_start[j - 1].to_bits()
                                == mk.to_bits()
                        {
                            return self.ln_r_start[j - 1];
                        }
                        if j < n0
                            && self.m_face_start[j].to_bits() == mk.to_bits()
                        {
                            return self.ln_r_start[j];
                        }
                    }
                    Exact::ln(self.r_start[k])
                }));
            }
        }
    }

    /// Whether the photosphere lies inside the model: a `T_tau` boundary
    /// (not a table's) with `tau_factor < 1`.
    fn phot_inside(&self) -> bool {
        matches!(self.surface, Surface::TTau(s) if s.tau_factor < 1.0)
    }

    /// [`Self::zone_const`] inside a Newton solve: with velocities, the
    /// change of `ln r` over the step at the zone's faces from the iterate
    /// and its low parts ([`VelZone::dln`]).
    fn zone_const_at<P: MathPolicy, E: Extras>(
        &self,
        ctx: &AssemblyCtx<'_, E>,
        mix_heat: &[f64],
        k: usize,
    ) -> ZoneConst {
        let mut z =
            self.zone_const_phot::<P>(ctx.dt, ctx.trial, ctx.derived, k);
        z.mix_heat = mix_heat.get(k).copied().unwrap_or(0.0);
        if z.mlt_pturb_factor > 0.0 && z.include_mlt_pturb_in_thermo && k > 0 {
            let alfa = z.dm_out / (z.dm_out + z.dm);
            let g0 = ctx.derived.eos.gamma1.val[k];
            let gm = ctx.derived.eos.gamma1.val[k - 1];
            z.gamma1_face = alfa * g0 + (1.0 - alfa) * gm;
        }
        let nz = ctx.trial.n_zones();
        let nb = ctx.layout.block_size();
        let ln_r_off = ctx.layout.offset(VarClass::Structure(StructVar::LnR));
        let lo_at = |j: usize| {
            ln_r_off
                .map(|o| j * nb + o)
                .and_then(|i| ctx.low.get(i))
                .copied()
                .unwrap_or(0.0)
        };
        let lo0_at = |j: usize| {
            if self.ln_r_lo0.len() == nz {
                self.ln_r_lo0[j]
            } else {
                0.0
            }
        };
        let inner = k + 1 < nz;
        z.ln_r_lo_own = lo0_at(k) + lo_at(k);
        if inner {
            z.ln_r_lo_in = lo0_at(k + 1) + lo_at(k + 1);
        }
        if (z.vel.is_some() || z.total.is_some()) && self.ln_r0.len() == nz {
            let change =
                |j: usize| (ctx.trial.ln_r[j] - self.ln_r0[j]) + lo_at(j);
            let pair = (change(k), if inner { change(k + 1) } else { 0.0 });
            if let Some(vz) = z.vel.as_mut() {
                vz.dln = Some(pair);
            }
            if let Some(t) = z.total.as_mut() {
                t.dln = Some(pair);
            }
        }
        z
    }

    /// Takes the run's [`Self::live`] values, when it has them, for the
    /// try: the irradiation and the `T_tau` boundary's `tau_factor`.
    fn take_live(&mut self) {
        let Some(live) = &self.live else {
            return;
        };
        let v = live.get();
        self.irradiation = v.irradiation;
        match &mut self.surface {
            Surface::TTau(t) => {
                t.tau_factor = v.tau_factor;
                if let Some(r) = v.t_tau_relation {
                    t.relation = r;
                }
                if let Some(o) = v.t_tau_opacity {
                    t.opacity = o;
                }
            }
            // MESA stops a table run with `tau_factor /= 1`
            // (`atm_support.f90:487-490`), and the grey boundary has none:
            // a relax of `tau_factor` refuses both at its start.
            // The irradiated atmosphere sets its own (`atm_support.f90:839`).
            Surface::Table(_)
            | Surface::Grey
            | Surface::Irradiated(_)
            | Surface::ConstantPt { .. } => {}
        }
    }

    /// The irradiation heat of cell `k` (erg g^-1 s^-1) at the surface
    /// radius of `trial`, as MESA forms it on every update of the
    /// variables (`hydro_vars.f90:258-266`); 0 when off.
    fn irradiation_heat(&self, trial: &State, k: usize) -> f64 {
        if self.m_above.len() != trial.n_zones() {
            return 0.0;
        }
        let heated = self
            .irradiation
            .heated_mass(spyres_next_num::Exact::exp(trial.ln_r[0]));
        self.irradiation.heat(heated, self.m_above[k], trial.dm[k])
    }

    /// Whether the rows take start pressures: time-centred
    /// [`EnergyForm::LocalWork`], or [`TotalWork::TimeCentred`] in
    /// [`EnergyForm::TotalEnergy`].
    fn need_p_start(&self) -> bool {
        match self.energy_form {
            EnergyForm::LocalWork => self.time_centered_local_work,
            EnergyForm::TotalEnergy => self.total_work.start_share().is_some(),
            EnergyForm::EpsGrav => false,
        }
    }

    fn zone_const(&self, ctx_dt: f64, trial: &State, k: usize) -> ZoneConst {
        ZoneConst {
            dm: trial.dm[k],
            dm_out: if k > 0 { trial.dm[k - 1] } else { 0.0 },
            m_face: self.m_face[k] + trial.inner.m,
            mass: self.m_face[0] + trial.inner.m,
            r3_center: trial.inner.r * trial.inner.r * trial.inner.r,
            l_center: trial.inner.l,
            ln_r_center_hi: if trial.inner.r > 0.0 && k + 1 == trial.n_zones() {
                crate::wind_mesh::ln_dd(spyres_next_num::dd::Dd::from_f64(
                    trial.inner.r,
                ))
                .hi
            } else {
                0.0
            },
            ln_r_lo_own: if self.ln_r_lo0.len() == trial.n_zones() {
                self.ln_r_lo0[k]
            } else {
                0.0
            },
            ln_r_lo_in: if k + 1 < trial.n_zones() {
                if self.ln_r_lo0.len() == trial.n_zones() {
                    self.ln_r_lo0[k + 1]
                } else {
                    0.0
                }
            } else if trial.inner.r > 0.0 {
                crate::wind_mesh::ln_dd(spyres_next_num::dd::Dd::from_f64(
                    trial.inner.r,
                ))
                .lo
            } else {
                0.0
            },
            inner_work: if k + 1 == trial.n_zones() && self.v_center != 0.0 {
                FOUR_PI
                    * trial.inner.r
                    * trial.inner.r
                    * self.p_center_start
                    * self.v_center
            } else {
                0.0
            },
            e_start: self.e_start[k],
            rho_start: self.rho_start[k],
            p_start: (self.energy_form == EnergyForm::LocalWork
                && self.time_centered_local_work)
                .then(|| self.p_start[k]),
            eps_grav_start: (self.energy_form == EnergyForm::EpsGrav)
                .then(|| (self.ln_rho_start[k], self.ln_t_start[k])),
            total: (self.energy_form == EnergyForm::TotalEnergy).then(|| {
                total_zone(
                    k,
                    &trial.dm,
                    (&self.m_face, trial.inner.m, &self.cgrav),
                    (&self.r_start, self.total_work, &self.p_start),
                    ctx_dt,
                    self.bdf_try.as_ref(),
                )
            }),
            vel: (!self.v_start.is_empty()).then(|| {
                let inner = k + 1 < trial.n_zones();
                let xmstar = self.m_face[0];
                let q = if self.drag.active() && xmstar > 0.0 {
                    self.m_face[k] / xmstar
                } else {
                    0.0
                };
                let q_in = if self.drag.active() && inner && xmstar > 0.0 {
                    self.m_face[k + 1] / xmstar
                } else {
                    0.0
                };
                VelZone {
                    r0: self.r_start[k],
                    v0: self.v_start[k],
                    r0_in: if inner {
                        self.r_start[k + 1]
                    } else {
                        trial.inner.r
                    },
                    v0_in: if inner { self.v_start[k + 1] } else { 0.0 },
                    dln: None,
                    q,
                    q_in,
                    drag: self.drag,
                    force_zero: self
                        .velocity_bounds
                        .forces_zero_v(self.ln_t_start[k], ctx_dt),
                    force_zero_in: inner
                        && self
                            .velocity_bounds
                            .forces_zero_v(self.ln_t_start[k + 1], ctx_dt),
                    local_v: self.velocity_bounds.local_v(self.ln_t_start[k]),
                }
            }),
            dt: ctx_dt,
            l_scale: self.l_scale,
            eps_mdot: if self.eps_mdot.is_empty() {
                0.0
            } else {
                self.eps_mdot[k]
            },
            mix_heat: 0.0,
            conv: self.conv,
            glc: if self.glc.is_empty() {
                0.0
            } else {
                self.glc[k]
            },
            eps_diffusion: self.eps_diffusion.get(k).copied().unwrap_or(0.0),
            cgrav: crate::cgrav::at(&self.cgrav, k),
            irradiation_heat: self.irradiation_heat(trial, k),
            entropy_heat: 0.0,
            extra_heat_held: self.extra_heat_held_at(k),
            relax_extra_heat: 0.0,
            kap_start_surface: self.kap_start_surface,
            surface_half_cell: self.surface_half_cell,
            momentum_outer_bc: self.momentum_outer_bc,
            surface: self.surface,
            // Below `tau_factor` 1 the atmosphere is formed at the
            // photosphere ([`Self::zone_const_phot`]).
            atm: if k == 0 && !self.phot_inside() {
                self.atmosphere(trial, 1.0)
            } else {
                ZoneAtm::default()
            },
            tdc: self.tdc_start.as_ref().and_then(|t| t.step(k, ctx_dt)),
            sticky: self.sticky.is_latched(k),
            masked: crate::mixing::mask_class(
                self.no_mixing_faces.get(k).copied().unwrap_or(0),
            ),
            fp: self.rot_fp.get(k).copied(),
            fp_dlnr: 0.0,
            gradr_factor: self.rot_gradr.get(k).copied().unwrap_or(1.0),
            gradr_dlnr: 0.0,
            ln_r_ref: 0.0,
            w_div_wc_bad: false,
            starspots: self.starspots,
            starspot_face: self.starspots.zip(self.starspot_pb_i).map(
                |(sp, pb_i)| crate::mlt::StarspotFace {
                    fspot: sp.fspot,
                    pb_i,
                },
            ),
            phot: 1.0,
            excess: self.excess_held,
            gradt_fraction: self
                .gradt_fraction_slot
                .as_ref()
                .and_then(|s| s.get(k)),
            mlt_pturb_factor: self.mlt_pturb_factor,
            mlt_vc_old: if self.mlt_pturb_factor > 0.0 {
                self.tdc_start
                    .as_ref()
                    .and_then(|t| t.step(k, ctx_dt))
                    .map_or(0.0, |s| s.vc_start)
            } else {
                0.0
            },
            mlt_vc_old_in: if self.mlt_pturb_factor > 0.0
                && k + 1 < trial.n_zones()
            {
                self.tdc_start
                    .as_ref()
                    .and_then(|t| t.step(k + 1, ctx_dt))
                    .map_or(0.0, |s| s.vc_start)
            } else {
                0.0
            },
            include_mlt_pturb_in_thermo: self
                .include_mlt_pturb_in_thermodynamic_gradients,
            gamma1_face: 1.0,
        }
    }

    /// The photosphere profile of `trial` with opacities `kap` under a
    /// `T_tau` boundary that needs one (`tau_factor < 1` or
    /// [`Self::t_tau_gradr_factor`]); `None` otherwise. Memoised on the
    /// bits of its inputs, so the rows of one iterate share one profile. A
    /// non-finite optical depth gives NaN values, which fail the rows.
    fn phot_profile<P: MathPolicy>(
        &self,
        trial: &State,
        kap: &[f64],
    ) -> Option<crate::photosphere::PhotProfile> {
        let Surface::TTau(s) = self.surface else {
            return None;
        };
        if s.tau_factor >= 1.0 && !self.t_tau_gradr_factor {
            return None;
        }
        let key: Vec<u64> = [
            s.tau_factor,
            s.tau_base,
            f64::from(s.relation as u8),
            f64::from(u8::from(self.t_tau_gradr_factor)),
            trial.inner.r,
            trial.inner.m,
        ]
        .iter()
        .chain(&trial.ln_r)
        .chain(&trial.dm)
        .chain(kap)
        .map(|v| v.to_bits())
        .collect();
        let mut memo = self
            .phot_memo
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some((k, p)) = memo.as_ref() {
            if *k == key {
                return Some(p.clone());
            }
        }
        let p = crate::photosphere::phot_profile::<P>(
            trial,
            kap,
            s.relation,
            (s.tau_factor, s.tau_base),
            self.t_tau_gradr_factor,
        )
        .unwrap_or_else(|_| crate::photosphere::PhotProfile {
            ratio: f64::NAN,
            gradr: vec![f64::NAN; trial.n_zones()],
        });
        *memo = Some((key, p.clone()));
        Some(p)
    }

    /// The try's held `fp_rot` and `ft_rot / fp_rot` per face, on `trial`
    /// and the face masses already set
    /// ([`crate::rotation::HeldRotation::form`]); each empty without
    /// rotation or without its correction.
    fn held_rotation<P: MathPolicy>(
        &self,
        trial: &State,
    ) -> Result<(Vec<f64>, Vec<f64>), EngineError> {
        let err = |message: String| EngineError::Component {
            component: "star-structure",
            message,
        };
        match (&self.rotation, trial.j_rot.as_deref()) {
            (None, None) => Ok((Vec::new(), Vec::new())),
            (None, Some(_)) => Err(err(
                "the state carries j_rot but the structure has no rotation"
                    .into(),
            )),
            (Some(_), None) => {
                Err(err("rotation is on but the state carries no j_rot".into()))
            }
            (Some(rot), Some(j)) => {
                let td = self
                    .tidal
                    .as_ref()
                    .and_then(crate::rotation::TidalSlot::get);
                let held = crate::rotation::HeldRotation::form_with_tidal::<P>(
                    rot,
                    &trial.ln_r,
                    &crate::rotation::enclosed_masses(trial),
                    j,
                    G,
                    td.as_deref(),
                )
                .map_err(err)?;
                let gradr = if rot.mlt_correction {
                    held.gradr_factor().map_err(err)?
                } else {
                    Vec::new()
                };
                let fp = if rot.gravity_correction {
                    held.fp
                } else {
                    Vec::new()
                };
                Ok((fp, gradr))
            }
        }
    }

    /// The table boundary `t` at a surface state with outer-cell mass
    /// fractions `xa`, everything but its `T_tau` part
    /// ([`crate::surface_table::table_eval`]); without tables, a setup
    /// error.
    fn table_part(
        &self,
        t: &crate::surface_table::TableAtm,
        xa: &[f64],
        lum: f64,
        ln_r: f64,
        m: f64,
    ) -> Result<crate::surface_table::TableEval, SurfaceError> {
        let Some(src) = &self.atm_tables else {
            return Err(SurfaceError::Unavailable);
        };
        let z = crate::surface_table::metallicity(xa, self.network.species.z());
        crate::surface_table::table_eval(src.as_ref(), t, z, lum, ln_r, m)
    }

    /// MESA's `s% tau_base` of the last atmosphere evaluated (`None`
    /// before one, or when it failed): under a table boundary the table's
    /// base, or the `T_tau` relation's wholly off the table
    /// ([`crate::surface_table::TableEval::tau_base`]); otherwise the
    /// `T_tau` relation's. Read it here, and nowhere else.
    #[must_use]
    pub fn tau_base(&self) -> Option<f64> {
        match self.surface {
            Surface::Table(_) => {
                let memo = self
                    .atm_memo
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                match memo.as_ref() {
                    Some((
                        _,
                        ZoneAtm {
                            table: Some(Ok(e)), ..
                        },
                    )) => Some(e.tau_base),
                    _ => None,
                }
            }
            _ => self.surface.t_tau().map(|t| t.tau_base),
        }
    }

    /// The parts of the atmosphere at `trial`'s surface state computed
    /// outside the rows (none under the grey boundary or a `'fixed'`
    /// `T_tau` atmosphere), once per surface state: the last answer is
    /// kept with its inputs.
    fn atmosphere(&self, trial: &State, phot: f64) -> ZoneAtm {
        use crate::surface::TTauOpacity;
        use crate::surface_solve::{iterated, varying, OuterCell};
        let Some(s) = self.surface.t_tau().copied() else {
            return ZoneAtm::default();
        };
        let table = match self.surface {
            Surface::Table(t) => Some(t),
            _ => None,
        };
        let micro_part = s.opacity != TTauOpacity::Fixed;
        if table.is_none() && !micro_part {
            return ZoneAtm::default();
        }
        let ns = trial.x.n_species();
        let xa: Vec<f64> = (0..ns).map(|i| trial.x.get(i, 0)).collect();
        let (lum, ln_r, m) =
            (trial.lum[0], trial.ln_r[0], self.m_face[0] + trial.inner.m);
        let lum_atm = match self.starspots {
            Some(sp) => lum / crate::mlt::starspot_alp(sp.fspot, sp.xspot),
            None => lum,
        };
        let cgrav = crate::cgrav::at(&self.cgrav, 0);
        let key: Vec<u64> = [
            lum,
            ln_r,
            m,
            trial.ln_rho[0],
            trial.ln_t[0],
            self.kap_start_surface,
            phot,
            s.tau_factor,
            s.tau_base,
            f64::from(s.relation as u8),
            cgrav,
        ]
        .into_iter()
        .chain(opacity_key(s.opacity))
        .collect::<Vec<f64>>()
        .iter()
        .chain(&xa)
        .map(|v| v.to_bits())
        .collect();
        let mut memo = self
            .atm_memo
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some((k, a)) = memo.as_ref() {
            if *k == key {
                return *a;
            }
        }
        let mut out = ZoneAtm::default();
        // The optical depth of the T_tau part, when one is needed.
        let tau = match table {
            None => Some(s.tau_surf()),
            Some(t) => {
                let e = self.table_part(&t, &xa, lum_atm, ln_r, m);
                out.table = Some(e);
                match e {
                    Ok(e) if e.alfa[0] != 0.0 => Some(e.tau_base),
                    _ => None,
                }
            }
        };
        if let (true, Some(tau)) = (micro_part, tau) {
            let cell = OuterCell {
                xa: &xa,
                ln_rho: trial.ln_rho[0],
                ln_t: trial.ln_t[0],
                kap_start: self.kap_start_surface,
            };
            out.point = Some(match (&self.atm_micro, s.opacity) {
                (None, _) | (_, TTauOpacity::Fixed) => {
                    Err(SurfaceError::Unavailable)
                }
                (Some(micro), TTauOpacity::Iterated { errtol, max_iters }) => {
                    iterated(
                        micro,
                        &s,
                        tau,
                        (errtol, max_iters),
                        lum_atm,
                        (ln_r, phot),
                        (m, cgrav),
                        &cell,
                    )
                }
                (Some(micro), TTauOpacity::Varying { errtol, max_steps }) => {
                    varying(
                        micro,
                        &s,
                        tau,
                        (errtol, max_steps),
                        lum_atm,
                        (ln_r, phot),
                        m,
                        &cell,
                    )
                }
            });
        }
        *memo = Some((key, out));
        out
    }

    /// The owned row inputs of `ctx.zones` for [`rows_on_pool`], or `None`
    /// when the rows stay on the calling thread: a pool of one thread, a
    /// range of at most one task, or extras that heat (`#2225`).
    fn pool_inputs<P: MathPolicy, E: Extras>(
        &self,
        ctx: &AssemblyCtx<'_, E>,
        cells: &CellData<'_>,
        mix_heat: &[f64],
    ) -> Option<(Vec<ZoneConst>, Vec<CellIn>)> {
        let zones = ctx.zones.clone();
        if spyres_next_micro::pool::global().threads() < 2
            || zones.len() <= ROW_CHUNK
            || ctx.extras.has_extra_heat()
        {
            return None;
        }
        let nz = ctx.trial.n_zones();
        let consts = zones
            .clone()
            .map(|k| self.zone_const_at::<P, E>(ctx, mix_heat, k))
            .collect();
        let packed = (zones.start.saturating_sub(1)..(zones.end + 1).min(nz))
            .map(|k| cells.packed(k))
            .collect();
        Some((consts, packed))
    }

    /// After a mass change, the start-of-step specific energy and density
    /// of each rescaled cell from the material it holds ([`MassMap`]):
    /// energy is the mass-weighted mean of `e` at each piece's start `rho`,
    /// `T` (accreted material at the outer cell's) with the cell's try
    /// composition, and specific volume the mass-weighted mean of `1/rho`.
    fn remapped_start(
        &mut self,
        map: &MassMap,
        trial: &State,
        work: &mut CostCounters,
    ) -> Result<(), EngineError> {
        let np = map.starts.get(map.region).copied().unwrap_or(0);
        if np == 0 {
            return Ok(());
        }
        let ns = trial.x.n_species();
        let mut b = ThermoBatch {
            first_zone: 0,
            ln_rho: vec![0.0; np],
            ln_t: vec![0.0; np],
            abar: vec![0.0; np],
            zbar: vec![0.0; np],
            x: SpeciesMajor::zeros(ns, np),
            eta: Vec::new(),
        };
        for k in 0..map.region {
            let (abar, zbar) = abar_zbar(&self.network.species, &trial.x, k);
            for p in map.starts[k]..map.starts[k + 1] {
                let j = map.pieces[p].0.unwrap_or(0);
                b.ln_rho[p] = self.ln_rho_start[j];
                b.ln_t[p] = self.ln_t_start[j];
                (b.abar[p], b.zbar[p]) = (abar, zbar);
                for s in 0..ns {
                    b.x.set(s, p, trial.x.get(s, k));
                }
            }
        }
        let mut out = EosOut::default();
        // Counted with the start-of-step batch (`#2225`).
        timers::count(timers::Count::EosStart, np as u64);
        Provider::<Exact>::eval_batch(
            &self.eos,
            BatchKey::new(trial.model_number, 2),
            &b,
            &mut out,
            &mut (),
            work,
        )
        .map_err(|e| EngineError::Component {
            component: "star-structure",
            message: format!("remapped start-of-step EOS: {e}"),
        })?;
        for k in 0..map.region {
            let (mut m, mut e, mut v, mut p_sum) = (0.0, 0.0, 0.0, 0.0);
            for p in map.starts[k]..map.starts[k + 1] {
                let mass = map.pieces[p].1;
                m += mass;
                e += mass * out.e.val[p];
                v += mass / Exact::exp(b.ln_rho[p]);
                p_sum += mass * Exact::exp(out.ln_p.val[p]);
            }
            self.e_start[k] = e / m;
            self.rho_start[k] = m / v;
            if self.need_p_start() {
                self.p_start[k] = p_sum / m;
            }
        }
        Ok(())
    }

    /// [`EnergyForm::EpsGrav`] leaves out two of MESA's terms; say so
    /// once each, at the first try that meets them:
    /// - the `-T ds/dt` (lnS) form MESA blends in for PC EOS cells with
    ///   `gam_start > Gamma_lnS_eps_grav_full_off` (`eps_grav.f90:87-101`,
    ///   `120`, `controls.defaults:8110`), with the latent heat
    ///   (`:164-166`), which the EOS here does not give. The note is on
    ///   `gam_start` alone, since the EOS blend fraction is not exposed;
    /// - the composition term of `include_composition_in_eps_grav`
    ///   (`:186-190`, `.true.` by default), wherever the try's composition
    ///   differs from the step's start by more than round-off (mixing
    ///   in a relax).
    fn note_eps_grav_omissions(&mut self, start: &State, trial: &State) {
        const GAMMA_FULL_OFF: f64 = 120.0;
        let sp = &self.network.species;
        if !self.eps_grav_noted[0] {
            let hot = (0..start.n_zones()).find_map(|k| {
                let g = sp.plasma_gamma(
                    &start.x,
                    k,
                    Exact::exp(start.ln_rho[k]),
                    Exact::exp(start.ln_t[k]),
                );
                (g > GAMMA_FULL_OFF).then_some((k, g))
            });
            if let Some((k, g)) = hot {
                self.eps_grav_noted[0] = true;
                eprintln!(
                    "eps_grav: cell {k} has gam_start {g:.4e} > \
                     Gamma_lnS_eps_grav_full_off {GAMMA_FULL_OFF}; MESA \
                     blends in the lnS form there with a PC EOS \
                     (eps_grav.f90:87-101), which is left out, with the \
                     latent heat (:164-166) (model {})",
                    trial.model_number
                );
            }
        }
        if !self.eps_grav_noted[1] && start.dm == trial.dm {
            // Round-off of mixing a uniform composition is not a change:
            // the note is for a mass fraction moved by more than
            // `NOTE_DX` (a reporting threshold only).
            const NOTE_DX: f64 = 1e-10;
            let (mut big, mut at) = (0.0_f64, (0, 0));
            for k in 0..trial.n_zones() {
                for s in 0..sp.n() {
                    let d = (trial.x.get(s, k) - start.x.get(s, k)).abs();
                    if d > big {
                        (big, at) = (d, (k, s));
                    }
                }
            }
            if big > NOTE_DX {
                self.eps_grav_noted[1] = true;
                eprintln!(
                    "eps_grav: species {} of cell {} moves by {big:.3e} in \
                     the step; MESA's composition term \
                     (include_composition_in_eps_grav, eps_grav.f90:186-190) \
                     is left out (model {})",
                    at.1, at.0, trial.model_number
                );
            }
        }
    }

    /// The held form of [`Self::remapped_start`]: the start-of-step
    /// energy of each rescaled cell is the mass-weighted mean of the held
    /// start energies of the cells its material came from (accreted
    /// material at the outer cell's), and its start density the mass
    /// harmonic mean of theirs. No EOS evaluation (`#2225`).
    fn remapped_held_start(&mut self, map: &MassMap) {
        let need_p = self.need_p_start();
        for k in 0..map.region {
            let (mut m, mut e, mut v, mut p_sum) = (0.0, 0.0, 0.0, 0.0);
            for &(cell, mass) in &map.pieces[map.starts[k]..map.starts[k + 1]] {
                let j = cell.unwrap_or(0);
                m += mass;
                e += mass * self.e_held[j];
                v += mass / Exact::exp(self.ln_rho_start[j]);
                if need_p {
                    p_sum += mass * self.p_held[j];
                }
            }
            self.e_start[k] = e / m;
            self.rho_start[k] = m / v;
            if need_p {
                self.p_start[k] = p_sum / m;
            }
        }
    }

    /// [`TimeScheme::Bdf2`]: the previous step's changes placed on this
    /// step's start mesh (face masses `m_face_start`): `e^n - e^{n-1}` per
    /// cell from the accepted state's energy (the held one without a
    /// remesh, the remesher's record of the remapped state after one) less
    /// the start energy that step's rows used, carried through a remesh as
    /// a conserved quantity; `r^{n-1}` per face at the same mass
    /// coordinate; the face masses; the previous step. `Err` names why
    /// there is none (backward Euler).
    fn bdf_history(&self) -> Result<Bdf2Step, &'static str> {
        let c = self.bdf_carry.as_ref().ok_or("first step")?;
        let m_now = &self.m_face_start;
        if !self.bdf_events.remeshed {
            if *m_now != c.m_face || self.e_held.len() != c.e_start.len() {
                return Err("no history on this mesh");
            }
            let de = self
                .e_held
                .iter()
                .zip(&c.e_start)
                .map(|(a, b)| a - b)
                .collect();
            return Ok(Bdf2Step {
                de,
                r_prev: c.r_start.clone(),
                m_face: m_now.clone(),
                dt_prev: c.dt,
                de_prev: c.de_prev.clone(),
            });
        }
        let slot = self.old_energy.as_ref().ok_or("no history on this mesh")?;
        let g = slot.lock().map_err(|_| "no history on this mesh")?;
        let old = g.as_ref().ok_or("no history on this mesh")?;
        if face_masses(&old.dm) != c.m_face || old.e.len() != c.e_start.len() {
            return Err("no history on this mesh");
        }
        // Kept cells hold the accepted state's material bit for bit, so
        // their energy is this state's; the remesher evaluated the others.
        let mut e_old = old.e.clone();
        for (i, k) in old.moved.iter().enumerate() {
            if let (Some(k), Some(e)) = (k, self.e_held.get(i)) {
                if let Some(v) = e_old.get_mut(*k) {
                    *v = *e;
                }
            }
        }
        if e_old.iter().any(|v| !v.is_finite()) {
            return Err("no history on this mesh");
        }
        let de_old: Vec<f64> =
            e_old.iter().zip(&c.e_start).map(|(a, b)| a - b).collect();
        let mut de = remap_conserved(&c.m_face, &de_old, m_now);
        #[allow(clippy::float_cmp)] // exactly 0 means no fault planted
        if self.bdf_history_fault != 0.0 {
            for v in &mut de {
                *v *= 1.0 + self.bdf_history_fault;
            }
        }
        // The faces hand over their change of volume, linear in mass inside
        // an old cell, not their old radius: the remapped radii and old
        // radii interpolated by another rule differ by more than a step's
        // motion, and that gap would count as work.
        let rp = self
            .ln_r_start
            .iter()
            .zip(m_now)
            .map(|(lr, &m)| {
                let r = Exact::exp(*lr);
                // `r^3 - r_prev^3 = dr (r^2 + r r_prev + r_prev^2)`.
                let dv = |j: usize| {
                    let (x, y) = (c.r_end[j], c.r_start[j]);
                    (x - y) * (x * x + x * y + y * y)
                };
                let n = c.m_face.len();
                let d = if m >= c.m_face[0] {
                    dv(0)
                } else {
                    let j = c.m_face.partition_point(|&x| x > m);
                    let (lo, d_lo) = if j < n {
                        (c.m_face[j], dv(j))
                    } else {
                        (0.0, 0.0)
                    };
                    let f = (m - lo) / (c.m_face[j - 1] - lo);
                    d_lo + f * (dv(j - 1) - d_lo)
                };
                // `r_prev = r - x`, `x` from the change, without the
                // difference of two cubes.
                let mut x = d / (3.0 * r * r);
                for _ in 0..4 {
                    x = d / (3.0 * r * r - 3.0 * r * x + x * x);
                }
                r - x
            })
            .collect();
        let de_prev = c
            .de_prev
            .as_ref()
            .map(|d| remap_conserved(&c.m_face, d, m_now));
        Ok(Bdf2Step {
            de,
            r_prev: rp,
            m_face: m_now.clone(),
            dt_prev: c.dt,
            de_prev,
        })
    }

    /// The try's [`TimeScheme::Bdf2`] constants from this step's history,
    /// on the try's mesh (a mass change carries `de` with the material, as
    /// the start energy, and `r^{n-1}` to the try's face masses), or
    /// backward Euler with the reason.
    ///
    /// # Errors
    /// On a step that adds gas: BDF2 is refused with accretion until its
    /// departure from backward Euler there is understood (`#2225`).
    fn set_bdf_try(
        &mut self,
        products: &StepProducts,
        dt: f64,
    ) -> Result<(), EngineError> {
        self.bdf_try = None;
        self.bdf_de_try = None;
        if self.time_scheme != TimeScheme::Bdf2 {
            self.bdf_reason = "off";
            return Ok(());
        }
        // The accreted cells have no history, and the steps of an
        // accreting white dwarf leave backward Euler's converged track.
        if products.mass_map.as_ref().is_some_and(|m| m.mdot > 0.0) {
            return Err(EngineError::Component {
                component: "star-structure",
                message: "the BDF2 time scheme is refused on a step that \
                          adds gas (accretion, #2225); use backward Euler"
                    .into(),
            });
        }
        let Some(Bdf2Step {
            de,
            r_prev: rp,
            m_face: m_step,
            dt_prev,
            de_prev,
        }) = &self.bdf_step
        else {
            self.bdf_reason = self.bdf_step_reason;
            return Ok(());
        };
        // A mass change carries the cell changes with the material.
        let carry = |d: &[f64]| {
            let mut out = d.to_vec();
            if let Some(map) = &products.mass_map {
                for k in 0..map.region {
                    let (mut m, mut e) = (0.0, 0.0);
                    for &(cell, mass) in
                        &map.pieces[map.starts[k]..map.starts[k + 1]]
                    {
                        m += mass;
                        e += mass * d[cell.unwrap_or(0)];
                    }
                    out[k] = e / m;
                }
            }
            out
        };
        let de = carry(de);
        let de_prev = de_prev.as_deref().map(carry);
        self.bdf_de_try = Some(de.clone());
        let (a, b) = match bdf2_choice(Ok(*dt_prev), dt) {
            Ok(ab) => ab,
            Err(why) => {
                self.bdf_reason = why;
                return Ok(());
            }
        };
        if let Some(dp) = &de_prev {
            if bdf2_flip_share(&de, dp, &self.m_face) > self.bdf_flip_share {
                self.bdf_reason = "sign flip";
                return Ok(());
            }
        }
        let r_prev = if self.m_face == *m_step {
            rp.clone()
        } else {
            let ln_rp: Vec<f64> = rp.iter().map(|r| Exact::ln(*r)).collect();
            start_radii(&self.m_face, m_step, &ln_rp)
        };
        // An amount of the step takes the weight of the energy change; its
        // `-b` part is in the held change (`on_accept`).
        for (e, q) in self.eps_diffusion.iter_mut().zip(&self.step_heat) {
            *e += (a - 1.0) * q;
        }
        self.bdf_try = Some(Bdf2Terms { a, b, de, r_prev });
        self.bdf_reason = "";
        Ok(())
    }

    /// Returns the active start-of-step thermal neutrino slice when
    /// [`Self::neu_mean`] is on; fails loudly if its length does not match `nz`.
    fn neu_start_slice(&self, nz: usize) -> Result<Option<&[f64]>, SolveError> {
        // BDF2 steps use the end-of-step thermal neutrino loss; backward
        // Euler steps and BDF2 first-order fallbacks (`bdf_try == None`)
        // time-centre as `0.5 * (start + end)`.
        if !self.neu_mean || self.bdf_try.is_some() {
            return Ok(None);
        }
        if self.eps_neu_start.len() != nz {
            return Err(SolveError::Shape {
                expected: nz,
                got: self.eps_neu_start.len(),
            });
        }
        Ok(Some(&self.eps_neu_start))
    }

    /// Evaluates start-of-step thermal neutrino losses at
    /// `(self.ln_rho_start, self.ln_t_start)` with `trial`'s post-split-burn
    /// composition (`struct_burn_mix.f90:312`, `hydro_energy.f90:241-245`).
    fn eval_eps_neu_start(
        &mut self,
        trial: &State,
        work: &mut CostCounters,
    ) -> Result<(), EngineError> {
        if !self.neu_mean {
            self.eps_neu_start.clear();
            if let Some(slot) = &self.neu_start_shared {
                slot.lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .clear();
            }
            return Ok(());
        }
        let nz = trial.n_zones();
        if self.non_nuc_neu_factor <= 0.0 || nz == 0 {
            self.eps_neu_start.clear();
            self.eps_neu_start.resize(nz, 0.0);
        } else {
            let mut abar = Vec::with_capacity(nz);
            let mut zbar = Vec::with_capacity(nz);
            for k in 0..nz {
                let (a, z) = abar_zbar(&self.network.species, &trial.x, k);
                abar.push(a);
                zbar.push(z);
            }
            let b = ThermoBatch {
                first_zone: 0,
                ln_rho: self.ln_rho_start.clone(),
                ln_t: self.ln_t_start.clone(),
                abar,
                zbar,
                x: trial.x.clone(),
                eta: Vec::new(),
            };
            let mut out = spyres_next_engine::micro::NeuOut::default();
            Provider::<Exact>::eval_batch(
                &OracleNeu {
                    factor: self.non_nuc_neu_factor,
                },
                BatchKey::new(trial.model_number, 3),
                &b,
                &mut out,
                &mut (),
                work,
            )
            .map_err(|e| EngineError::Component {
                component: "star-structure",
                message: format!("start-of-step thermal neutrinos: {e}"),
            })?;
            self.eps_neu_start = out.eps_neu.val;
        }
        if let Some(slot) = &self.neu_start_shared {
            slot.lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone_from(&self.eps_neu_start);
        }
        Ok(())
    }

    /// Reads the start-of-step thermal neutrino loss cached by
    /// [`Self::prepare_structure`].
    #[must_use]
    pub fn eps_neu_start(&self) -> &[f64] {
        &self.eps_neu_start
    }

    /// Evaluates `extras.extra_heat` once per step at the plain start state
    /// (zero partials; MESA `evolve.f90:1649`) and caches it until the next
    /// `prepare_structure`.
    fn hold_extra_heat<E: Extras>(
        &self,
        trial: &State,
        extras: &E,
    ) -> Result<(), SolveError> {
        if !extras.has_extra_heat() {
            return Ok(());
        }
        let mut guard = self
            .extra_heat_held
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.is_some() {
            return Ok(());
        }
        let nz = trial.n_zones();
        if self.ln_rho_start.len() != nz
            || self.ln_t_start.len() != nz
            || self.ln_r_start.len() != nz
            || self.lum_start.len() != nz
        {
            return Err(SolveError::Shape {
                expected: nz,
                got: self
                    .ln_rho_start
                    .len()
                    .min(self.ln_t_start.len())
                    .min(self.ln_r_start.len())
                    .min(self.lum_start.len()),
            });
        }
        let vals = (0..nz)
            .map(|k| {
                let sample = ZoneSample {
                    k,
                    dm: trial.dm[k],
                    ln_rho: Plain::<Exact>::new(self.ln_rho_start[k]),
                    ln_t: Plain::<Exact>::new(self.ln_t_start[k]),
                    ln_r: Plain::<Exact>::new(self.ln_r_start[k]),
                    lum: Plain::<Exact>::new(self.lum_start[k]),
                };
                extras.extra_heat(&sample).map_or(0.0, Real::val)
            })
            .collect();
        *guard = Some(vals);
        Ok(())
    }

    fn extra_heat_held_at(&self, k: usize) -> f64 {
        self.extra_heat_held
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_deref()
            .and_then(|v| v.get(k).copied())
            .unwrap_or(0.0)
    }

    fn check_prepared(&self, nz: usize) -> Result<(), SolveError> {
        let r_start = if self.energy_form == EnergyForm::TotalEnergy {
            &self.r_start
        } else {
            &self.m_face
        };
        for v in [&self.rho_start, &self.e_start, &self.m_face, r_start] {
            if v.len() != nz {
                return Err(SolveError::Shape {
                    expected: nz,
                    got: v.len(),
                });
            }
        }
        if self.need_p_start() && self.p_start.len() != nz {
            return Err(SolveError::Shape {
                expected: nz,
                got: self.p_start.len(),
            });
        }
        if self.cgrav_rule.is_some() && self.cgrav.len() != nz {
            return Err(SolveError::Shape {
                expected: nz,
                got: self.cgrav.len(),
            });
        }
        Ok(())
    }

    /// Residual rows of every zone of `trial` (natural units, the order of
    /// [`Offsets`] in `NV`-blocks), given its microphysics and network
    /// output, at step `dt` from the start state set by [`Physics::prepare`]
    /// and [`RowContributor::prepare_structure`]. Used for replay checks.
    ///
    /// # Errors
    /// On shape mismatch.
    pub fn rows_plain<P: MathPolicy, E: Extras>(
        &self,
        trial: &State,
        derived: &Derived,
        net: &NetOut,
        dt: f64,
        extras: &E,
    ) -> Result<Vec<[f64; 4]>, SolveError> {
        let nz = trial.n_zones();
        self.check_prepared(nz)?;
        let cells = CellData {
            trial,
            derived,
            net: Some(net),
            eps_neu_start: self.neu_start_slice(nz)?,
        };
        (0..nz)
            .map(|k| {
                let z = self.zone_const_phot::<P>(dt, trial, derived, k);
                zone_rows(
                    &z,
                    (k > 0).then(|| cells.plain::<P>(k - 1)),
                    cells.plain::<P>(k),
                    (k + 1 < nz).then(|| cells.plain::<P>(k + 1)),
                    extras,
                )
                .map(|r| r.map(Real::val))
                .map_err(|e| failure(e, k))
            })
            .collect()
    }

    /// The `L` scale of the luminosity rows (erg s^-1).
    #[must_use]
    pub fn l_scale(&self) -> f64 {
        self.l_scale
    }

    /// The convection of faces `1..nz` of `trial` with its microphysics
    /// `derived` as the structure's rows evaluate it in the try prepared
    /// last (start speeds, step, held composition term): face pressure,
    /// the face outputs (`grad_t`, `v_c`, `d_mix`, ...) and class, per face
    /// from face 1. The mixing evaluates a face from the same inputs with
    /// the same start ([`crate::conv_speed::SharedStart`]).
    ///
    /// # Errors
    /// A TDC failure at a face ([`crate::conv_speed::failure`]), or a
    /// structure not prepared for `trial`.
    pub fn row_faces<P: MathPolicy>(
        &self,
        trial: &State,
        derived: &Derived,
    ) -> Result<Vec<crate::mixing::FaceMix<P>>, SolveError> {
        let nz = trial.n_zones();
        self.check_prepared(nz)?;
        let cells = CellData {
            trial,
            derived,
            net: None,
            eps_neu_start: None,
        };
        (1..nz)
            .map(|k| {
                let z =
                    self.zone_const_phot::<P>(self.dt_try, trial, derived, k);
                let (out, own) = (cells.plain::<P>(k - 1), cells.plain::<P>(k));
                let face = face_in(
                    &out,
                    &own,
                    out.ln_t.exp(),
                    own.ln_t.exp(),
                    z.dm_out,
                    z.dm,
                    z.m_face,
                )
                .with_gradr_factor(z.gradr_factor)
                .with_starspot(z.starspot_face)
                .with_cgrav(z.cgrav);
                face_mlt(&face, &z, z.tdc.as_ref(), own.ln_t)
                    .map(|(f, c)| (face.p.val(), f, c))
                    .map_err(|e| failure(e, k))
            })
            .collect()
    }

    /// Under [`MltOption::Tdc`], the convective speed (cm s^-1) at every
    /// face of the solved `trial` ([`Self::row_faces`]): MESA's `mlt_vc`
    /// at the end of the step (`star/private/turb_support.f90:312-445`).
    /// Face 0 under a `T_tau` or table boundary takes the speed of the
    /// surface face as its rows evaluate it (the outer cell's values, MESA's
    /// `k = 1`), 0 under `mlt_make_surface_no_mixing`
    /// (`turb_info.f90:137-140`); under the grey boundary, which has no
    /// surface face, face 1's value as a placeholder. `None` under another
    /// option.
    ///
    /// # Errors
    /// As [`Self::row_faces`].
    pub fn tdc_end_speeds<P: MathPolicy>(
        &self,
        trial: &State,
        derived: &Derived,
    ) -> Result<Option<Vec<f64>>, SolveError> {
        if !matches!(self.conv.option, MltOption::Tdc(_)) {
            return Ok(None);
        }
        let faces = self.row_faces::<P>(trial, derived)?;
        let mut v: Vec<f64> = std::iter::once(0.0)
            .chain(faces.iter().map(|f| f.1.v_c.val()))
            .collect();
        match self.surface.t_tau() {
            Some(s) if s.surface_no_mixing => v[0] = 0.0,
            Some(_) => v[0] = self.surface_face_speed::<P>(trial, derived)?,
            None if v.len() > 1 => v[0] = v[1],
            None => {}
        }
        Ok(Some(v))
    }

    /// The convective speed (cm s^-1) of the surface face of `trial` as the
    /// outer cell's `T_tau` or table rows evaluate it ([`t_tau_rows`]).
    fn surface_face_speed<P: MathPolicy>(
        &self,
        trial: &State,
        derived: &Derived,
    ) -> Result<f64, SolveError> {
        let cells = CellData {
            trial,
            derived,
            net: None,
            eps_neu_start: None,
        };
        let own = cells.plain::<P>(0);
        let z = self.zone_const_phot::<P>(self.dt_try, trial, derived, 0);
        let face = surface_face_in(
            &z,
            &own,
            own.ln_rho.exp(),
            own.ln_p.exp(),
            own.ln_r.exp(),
        );
        face_mlt(&face, &z, z.tdc.as_ref(), own.ln_t)
            .map(|(fc, _)| fc.v_c.val())
            .map_err(|e| failure(e, 0))
    }

    /// Latches the faces of `ctx.zones` that this evaluation finds
    /// `no_mixing` ([`crate::sticky::GradrSticky::record`]), from the face
    /// inputs the rows take; nothing unless the evaluation latches
    /// (`turb_info.f90:55-61`). Under the grey boundary zone 0 has no
    /// surface face; under `mlt_make_surface_no_mixing` the surface face is
    /// `no_mixing` before the theory is called (`:137-140`).
    fn latch_faces<P: MathPolicy, E: Extras>(
        &self,
        ctx: &AssemblyCtx<'_, E>,
    ) -> Result<(), SolveError> {
        self.hold_faces::<P, E>(ctx)?;
        self.excess_faces::<P, E>(ctx)?;
        if !self.sticky.latching() {
            return Ok(());
        }
        let trial = ctx.trial;
        let cells = CellData {
            trial,
            derived: ctx.derived,
            net: None,
            eps_neu_start: None,
        };
        for k in ctx.zones.clone() {
            if self.sticky.is_latched(k) {
                continue;
            }
            let z = self.zone_const_at::<P, E>(ctx, &[], k);
            let own = cells.plain::<P>(k);
            let class = if k == 0 {
                match z.surface.t_tau() {
                    None => continue,
                    Some(s) if s.surface_no_mixing => MixClass::None,
                    Some(_) => {
                        let face = surface_face_in(
                            &z,
                            &own,
                            own.ln_rho.exp(),
                            own.ln_p.exp(),
                            own.ln_r.exp(),
                        );
                        face_mlt(&face, &z, z.tdc.as_ref(), own.ln_t)
                            .map_err(|e| failure(e, 0))?
                            .1
                    }
                }
            } else {
                let out = cells.plain::<P>(k - 1);
                let face = face_in(
                    &out,
                    &own,
                    out.ln_t.exp(),
                    own.ln_t.exp(),
                    z.dm_out,
                    z.dm,
                    z.m_face,
                )
                .with_gradr_factor(z.gradr_factor)
                .with_starspot(z.starspot_face)
                .with_cgrav(z.cgrav);
                face_mlt(&face, &z, z.tdc.as_ref(), own.ln_t)
                    .map_err(|e| failure(e, k))?
                    .1
            };
            self.sticky.record(k, class);
        }
        Ok(())
    }

    /// Records the TDC class of each interior face of `ctx.zones` with a
    /// start speed in this evaluation ([`crate::tdc_hold::TdcHold::record`]),
    /// from the face inputs the rows take; nothing with the hold off or
    /// before the solver iteration from which its switches count
    /// ([`crate::tdc_hold::TdcHold::recording`]).
    fn hold_faces<P: MathPolicy, E: Extras>(
        &self,
        ctx: &AssemblyCtx<'_, E>,
    ) -> Result<(), SolveError> {
        if !self.tdc_hold.recording() {
            return Ok(());
        }
        let cells = CellData {
            trial: ctx.trial,
            derived: ctx.derived,
            net: None,
            eps_neu_start: None,
        };
        for k in ctx.zones.clone().filter(|&k| k > 0) {
            let z = self.zone_const_at::<P, E>(ctx, &[], k);
            if z.sticky
                || z.masked.is_some()
                || !z.tdc.is_some_and(|s| s.vc_start > 0.0)
            {
                continue;
            }
            let (out, own) = (cells.plain::<P>(k - 1), cells.plain::<P>(k));
            let face = face_in(
                &out,
                &own,
                out.ln_t.exp(),
                own.ln_t.exp(),
                z.dm_out,
                z.dm,
                z.m_face,
            )
            .with_gradr_factor(z.gradr_factor)
            .with_starspot(z.starspot_face)
            .with_cgrav(z.cgrav);
            let class = face_mlt(&face, &z, z.tdc.as_ref(), own.ln_t)
                .map_err(|e| failure(e, k))?
                .1;
            self.tdc_hold.record(k, class);
        }
        Ok(())
    }

    /// The try's reduction of the superadiabatic excess from its start
    /// model ([`crate::gradt_excess`]; MESA's `set_gradT_excess_alpha` in
    /// `set_start_of_step_info`, `evolve.f90:1790`); nothing when off.
    fn prepare_excess(&mut self, state: &State, derived: &Derived) {
        self.excess_held = None;
        let Some(c) = self.gradt_excess else {
            return;
        };
        let nz = state.n_zones();
        let inner = state.inner.m;
        let m_face: Vec<f64> =
            face_masses(&state.dm).iter().map(|m| m + inner).collect();
        let center = |name: &str| {
            self.network
                .species
                .index(name)
                .map(|i| state.x.get(i, nz - 1))
        };
        // Departure from MESA (#2389): MESA's factor on beta reads the
        // network's first species, `xa(1, nz)` (`turb_info.f90:453`).
        let (x_h1, x_he4) = (center("h1"), center("he4"));
        let m = crate::gradt_excess::StartMeasure::of(
            &state.ln_t,
            &derived.eos.ln_p.val,
            &state.ln_r,
            &state.dm,
            &m_face,
            x_h1.unwrap_or(0.0),
        );
        let alpha = self.excess_state.try_alpha(m, x_h1, x_he4, &c);
        self.excess_gates.start_try(nz, self.excess_state.in_strip);
        self.excess_gate_record = std::env::var("STAR_MLTPP_GATES").is_ok();
        self.excess_held = (alpha > 0.0).then_some(crate::gradt_excess::Held {
            alpha,
            f1: c.f1,
            f2: c.f2,
            max_log_t: c.max_log_t,
        });
    }

    /// The run record of the excess reduction: the last try's fraction and
    /// measures, and the run's gate and strip counts.
    fn excess_record(&self) -> String {
        let (beta, lambda) = self
            .excess_state
            .last
            .map_or((f64::NAN, f64::NAN), |m| (m.beta, m.lambda));
        format!(
            "alpha {:.6} beta {beta:.6} lambda {lambda:.6}; {}",
            self.excess_state.alpha,
            self.excess_gates.summary()
        )
    }

    /// Records the gate of the excess reduction at each face of
    /// `ctx.zones` in this evaluation, for the run record; only with the
    /// diagnostics on and a reduction held.
    fn excess_faces<P: MathPolicy, E: Extras>(
        &self,
        ctx: &AssemblyCtx<'_, E>,
    ) -> Result<(), SolveError> {
        let Some(h) = self.excess_held else {
            return Ok(());
        };
        if !self.excess_gate_record || !crate::diag::enabled() {
            return Ok(());
        }
        let cells = CellData {
            trial: ctx.trial,
            derived: ctx.derived,
            net: None,
            eps_neu_start: None,
        };
        for k in ctx.zones.clone().filter(|&k| k > 0) {
            let mut z = self.zone_const_at::<P, E>(ctx, &[], k);
            if z.sticky || z.masked.is_some() {
                continue;
            }
            z.excess = None;
            let (out, own) = (cells.plain::<P>(k - 1), cells.plain::<P>(k));
            let face = face_in(
                &out,
                &own,
                out.ln_t.exp(),
                own.ln_t.exp(),
                z.dm_out,
                z.dm,
                z.m_face,
            )
            .with_gradr_factor(z.gradr_factor)
            .with_starspot(z.starspot_face)
            .with_cgrav(z.cgrav);
            let (f, _) = face_mlt(&face, &z, z.tdc.as_ref(), own.ln_t)
                .map_err(|e| failure(e, k))?;
            let gate =
                h.gate(excess_of(&f, &face, &z.conv).val(), own.ln_t.val());
            self.excess_gates.record(k, gate);
        }
        Ok(())
    }

    fn clear_eps_mdot(&mut self) {
        self.eps_mdot.clear();
        self.ln_r_lo0.clear();
        self.try_eps_mdot = None;
        if let Some(slot) = &self.eps_mdot_out {
            if let Ok(mut g) = slot.lock() {
                *g = None;
            }
        }
    }
}

impl Component for StarStructure {
    fn name(&self) -> &'static str {
        "star-structure"
    }

    fn on_accept(&mut self, accepted: &State) {
        self.first_model_of_run = false;
        self.rot_held_try = false;
        // Clear the try-scoped cache only; `run.rs` still reads `eps_mdot_out`
        // after `engine.commit()` returns.
        self.try_eps_mdot = None;
        // The step's amounts of heat (erg g^-1), held with its energy change.
        let mut amount: Vec<f64> =
            self.step_heat.iter().map(|q| q * self.dt_try).collect();
        amount.resize(self.e_start.len(), 0.0);
        if let Some(t) = self.try_mix_heat.take() {
            let eval_opt =
                self.last_face_eval.lock().ok().and_then(|mut g| g.take());
            if let Some((mh, stats)) = eval_opt {
                for ((q, h), dm) in amount.iter_mut().zip(&mh).zip(&accepted.dm)
                {
                    *q += h * self.dt_try / dm;
                }
                self.mix_heat = mh;
                crate::mix_heat::record_mix_heat_summary(
                    t.model,
                    f64::from_bits(t.dt_bits),
                    t.l_scale,
                    &stats,
                );
            }
        }
        if self.gradt_excess.is_some() {
            self.excess_state.accept();
            self.excess_gates.end_try(true);
            if crate::diag::enabled() {
                crate::diag::set("mlt++", self.excess_record());
            }
        }
        if self.record_budget {
            if let Some(s) = self.budget_record(accepted) {
                crate::diag::set("energy", s);
            }
        }
        if self.time_scheme == TimeScheme::Bdf2 {
            if let Some(slot) = &self.bdf_record {
                if let Ok(mut g) = slot.lock() {
                    *g = Some(Bdf2Record {
                        terms: self.bdf_try.clone(),
                        reason: self.bdf_reason,
                    });
                }
            }
            self.bdf_carry =
                (self.m_face == face_masses(&accepted.dm)).then(|| Bdf2Carry {
                    e_start: self
                        .e_start
                        .iter()
                        .zip(&amount)
                        .map(|(e, q)| e + q)
                        .collect(),
                    r_end: accepted
                        .ln_r
                        .iter()
                        .map(|v| Exact::exp(*v))
                        .collect(),
                    r_start: self.r_start.clone(),
                    m_face: self.m_face.clone(),
                    dt: self.dt_try,
                    de_prev: self.bdf_de_try.clone(),
                });
        }
    }

    fn on_remesh(&mut self) {
        self.bdf_events.remeshed = true;
    }

    fn on_reject(&mut self) {
        self.clear_eps_mdot();
        self.try_mix_heat = None;
        self.rot_held_try = false;
        if let Ok(mut g) = self.last_face_eval.lock() {
            *g = None;
        }
        if self.gradt_excess.is_some() {
            self.excess_gates.end_try(false);
        }
    }

    fn snapshot(&self) -> Vec<f64> {
        // [n, dt, e_start (n), r_start (n), m_face (n), r_end (n), de_prev (n, when
        // carried)] or empty, then
        // under the excess reduction its four numbers
        // ([`crate::gradt_excess::ExcessState::numbers`]).
        let mut v = Vec::new();
        if let Some(c) = &self.bdf_carry {
            #[allow(clippy::cast_precision_loss)]
            v.extend([c.m_face.len() as f64, c.dt]);
            v.extend(&c.e_start);
            v.extend(&c.r_start);
            v.extend(&c.m_face);
            v.extend(&c.r_end);
            if let Some(d) = &c.de_prev {
                v.extend(d);
            }
        }
        if self.gradt_excess.is_some() {
            v.extend(self.excess_state.numbers());
        }
        v
    }

    fn restore(&mut self, data: &[f64]) -> Result<(), String> {
        self.rot_held_try = false;
        let data = if self.gradt_excess.is_some() {
            let Some(cut) = data.len().checked_sub(4) else {
                return Err(format!(
                    "star-structure snapshot of {} numbers has no excess \
                     reduction state",
                    data.len()
                ));
            };
            self.excess_state.set_numbers(&data[cut..])?;
            &data[..cut]
        } else {
            data
        };
        if data.is_empty() {
            self.bdf_carry = None;
            return Ok(());
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let n = data[0] as usize;
        if data.len() != 2 + 4 * n && data.len() != 2 + 5 * n {
            return Err(format!(
                "star-structure snapshot of {} numbers for {n} zones",
                data.len()
            ));
        }
        let part = |i: usize| data[2 + i * n..2 + (i + 1) * n].to_vec();
        self.bdf_carry = Some(Bdf2Carry {
            e_start: part(0),
            r_start: part(1),
            m_face: part(2),
            r_end: part(3),
            dt: data[1],
            de_prev: (data.len() == 2 + 5 * n).then(|| part(4)),
        });
        self.bdf_events.remeshed = false;
        Ok(())
    }
}

impl StarStructure {
    /// The accepted step's mechanical energy budget (lab), as
    /// `R/(dt L) R_hom/(dt L) dEgrav/(dt L) loss_g` where
    /// `R = (E_grav,end - E_grav,kept) - sum_k dm_k P_k (1/rho_k -
    /// 1/rho_start,k)`: in hydrostatic quasi-static evolution the change of
    /// gravitational energy equals the pressure work, so `R` is the
    /// budget's discretisation residual. `E_grav,kept` is the start
    /// state's gravitational energy less that of the lost material,
    /// `-G M |dm| / R`. `rho_start` is the mapped start density the solve
    /// used; `R_hom` uses each cell's own start density instead (the
    /// homologous values). `L` is the accepted surface luminosity.
    fn budget_record(&self, st: &State) -> Option<String> {
        let nz = st.n_zones();
        let b = &self.budget;
        if self.rho_start.len() != nz || b.rho_index.len() != nz || b.dt <= 0.0
        {
            return None;
        }
        let mut out = EosOut::default();
        Provider::<Exact>::eval_batch(
            &self.eos,
            BatchKey::new(st.model_number, 3),
            &thermo_batch(&self.network.species, st),
            &mut out,
            &mut (),
            &mut CostCounters::default(),
        )
        .ok()?;
        let mass: f64 = st.dm.iter().sum();
        let loss = (b.mass - mass).max(0.0);
        let g0 = crate::cgrav::at(&self.cgrav, 0);
        let kept = b.e_grav + g0 * b.mass * loss / b.radius;
        let d_grav =
            grav_energy_cgrav(&st.dm, &st.ln_r, st.inner.m, &self.cgrav) - kept;
        let (mut w, mut w_hom) = (0.0, 0.0);
        for k in 0..nz {
            let p = Exact::exp(out.ln_p.val[k]);
            let v = 1.0 / Exact::exp(st.ln_rho[k]);
            w += st.dm[k] * p * (v - 1.0 / self.rho_start[k]);
            w_hom += st.dm[k] * p * (v - 1.0 / b.rho_index[k]);
        }
        let scale = b.dt * st.lum[0];
        Some(format!(
            "{:+.3e} {:+.3e} {:+.3e} {:.3e}",
            (d_grav - w) / scale,
            (d_grav - w_hom) / scale,
            d_grav / scale,
            loss
        ))
    }

    /// Evaluates EOS and opacity on the post-adjust structure for
    /// `eps_mdot`, at the try's density and temperature with mass fractions
    /// `x` (the composition the adjustment left, before the try's burn and
    /// mixing, as MESA's `set_vars` after `adjust_mass`).
    fn eval_post_adjust_micro(
        &self,
        trial: &State,
        x: &spyres_next_engine::state::SpeciesMajor,
        kap: &OracleKap,
        work: &mut CostCounters,
    ) -> Result<Derived, EngineError> {
        let bad = |message: String| EngineError::Component {
            component: "star-structure",
            message,
        };
        let mut b = thermo_batch(&self.network.species, trial);
        b.x.clone_from(x);
        for k in 0..trial.n_zones() {
            (b.abar[k], b.zbar[k]) = abar_zbar(&self.network.species, x, k);
        }
        let key = BatchKey::new(trial.model_number, 5);
        let mut d_post = Derived::default();
        Provider::<Exact>::eval_batch(
            &self.eos,
            key,
            &b,
            &mut d_post.eos,
            &mut (),
            work,
        )
        .map_err(|e| bad(format!("eps_mdot post-adjust EOS: {e}")))?;
        spyres_next_micro::chunked::eval_chunked::<Exact, _>(
            &Arc::new(kap.clone()),
            key,
            &b,
            &mut d_post.kap,
            &mut Vec::new(),
            work,
            spyres_next_micro::chunked::DEFAULT_CHUNK,
        )
        .map_err(|e| bad(format!("eps_mdot post-adjust kap: {e}")))?;
        Ok(d_post)
    }

    /// Computes post-adjust MLT `gradt` across every zone for `eps_mdot`.
    fn post_adjust_gradt(
        &self,
        trial: &State,
        d_post: &mut Derived,
        dt: f64,
    ) -> Result<Vec<f64>, EngineError> {
        let bad = |message: String| EngineError::Component {
            component: "star-structure",
            message,
        };
        let nz = trial.n_zones();
        // `face_mixing_with` does not read `eps`; zero-fill `eps_neu` so
        // `CellData::plain` does not index an empty neutrino buffer.
        d_post.neu.eps_neu.val.resize(nz, 0.0);
        d_post.neu.eps_neu.d_ln_rho.resize(nz, 0.0);
        d_post.neu.eps_neu.d_ln_t.resize(nz, 0.0);
        let cells = CellData {
            trial,
            derived: d_post,
            net: None,
            eps_neu_start: None,
        };
        let mut gradt = vec![0.0_f64; nz];
        for (k, g_out) in gradt.iter_mut().enumerate().skip(1) {
            let tdc = self.tdc_start.as_ref().and_then(|t| t.step(k, dt));
            let glc = if self.glc.is_empty() {
                0.0
            } else {
                self.glc[k]
            };
            let conv = self.conv;
            let (_, face, _) = face_mixing_with(
                &cells.plain::<Exact>(k - 1),
                &cells.plain::<Exact>(k),
                trial.dm[k - 1],
                trial.dm[k],
                self.m_face[k] + trial.inner.m,
                conv,
                glc,
                tdc.as_ref(),
                self.rot_gradr.get(k).copied().unwrap_or(1.0),
                crate::cgrav::at(&self.cgrav, k),
            )
            .map_err(|e| {
                bad(format!("eps_mdot post-adjust MLT face {k}: {e:?}"))
            })?;
            let masked = self.no_mixing_faces.get(k).is_some_and(|c| *c != 0);
            let mut g = if masked { face.grad_rad } else { face.grad_t };
            if let (Some(h), false) = (&self.excess_held, masked) {
                let (out, own) =
                    (cells.plain::<Exact>(k - 1), cells.plain::<Exact>(k));
                let fi = face_inputs_of(
                    &out,
                    &own,
                    trial.dm[k - 1],
                    trial.dm[k],
                    self.m_face[k] + trial.inner.m,
                );
                let excess = match conv.criterion {
                    crate::mlt::Criterion::Schwarzschild => face.y,
                    crate::mlt::Criterion::Ledoux(_) => g - fi.grad_ad,
                };
                g = h.reduce(g, fi.grad_ad, excess, own.ln_t);
            }
            *g_out = g.val();
        }
        gradt[0] = if nz > 1 {
            gradt[1]
        } else {
            d_post.eos.grad_ad.val[0]
        };
        Ok(gradt)
    }

    /// [`StartEnergy::TrialComposition`](crate::recipe::StartEnergy::TrialComposition)
    /// after a mass change: the start energy (and, when `need_p`, the
    /// pressure) at the post-adjust density and temperature with the try's
    /// composition, one EOS batch.
    fn post_adjust_start_at_try_x(
        &mut self,
        trial: &State,
        need_p: bool,
        work: &mut CostCounters,
    ) -> Result<(), EngineError> {
        let b = thermo_batch(&self.network.species, trial);
        let mut out = EosOut::default();
        timers::count(timers::Count::EosStart, trial.n_zones() as u64);
        Provider::<Exact>::eval_batch(
            &self.eos,
            BatchKey::new(trial.model_number, 1),
            &b,
            &mut out,
            &mut (),
            work,
        )
        .map_err(|e| EngineError::Component {
            component: "star-structure",
            message: format!("eps_mdot start EOS: {e}"),
        })?;
        self.e_start.clone_from(&out.e.val);
        if need_p {
            self.p_start =
                out.ln_p.val.iter().map(|v| Exact::exp(*v)).collect();
        }
        Ok(())
    }

    /// Evaluates `eps_mdot` once per step try after `WindMesh::change_mass`
    /// and sets `e_start`, `r_start`, and `rho_start` to the post-adjust
    /// state (bypassing `MassMap` remapping to prevent double-counting).
    ///
    /// The mass change is the first stage of a try, so the composition it
    /// left ([`x_after`](crate::wind_mesh::AdjustMassStepRecord::x_after))
    /// is the start composition remapped, and both energy profiles are at
    /// it: before the adjustment the start state's held energy, after it
    /// the energy at the try's density and temperature with that
    /// composition, as MESA's `adjust_mass` and `set_vars`
    /// (`adjust_mass.f90`). The try's burn and mixing have changed the
    /// composition since; that change is not moved gas and does not enter
    /// `eps_mdot` (`#2398`). It enters the energy equation through
    /// `e - e_start` when the start energy is held
    /// ([`StartEnergy::Held`](crate::recipe::StartEnergy::Held), `e_start`
    /// at the adjusted composition) and is left out with
    /// [`StartEnergy::TrialComposition`](crate::recipe::StartEnergy::TrialComposition)
    /// (`e_start` at the try's composition), as MESA's
    /// `include_composition_in_eps_grav`.
    fn prepare_eps_mdot(
        &mut self,
        trial: &State,
        dt: f64,
        rec: &crate::wind_mesh::AdjustMassStepRecord,
        work: &mut CostCounters,
    ) -> Result<(), EngineError> {
        let bad = |message: String| EngineError::Component {
            component: "star-structure",
            message,
        };
        if !(dt > 0.0 && dt.is_finite()) {
            return Err(bad(format!(
                "eps_mdot requires positive finite dt, got {dt}"
            )));
        }
        let nz = trial.n_zones();
        if rec.dm_before.len() != nz
            || self.ln_r_start.len() != nz
            || self.e_held.len() != nz
        {
            return Err(bad(format!(
                "eps_mdot: inconsistent pre-adjust profile lengths for nz={nz}"
            )));
        }
        let kap = self.kap_eps_mdot.as_ref().ok_or_else(|| {
            bad("eps_mdot requires kap_eps_mdot provider".to_owned())
        })?;
        // `total_energy_profile_before` reads the `cgrav` of the step's start.
        let total_energy_profile_before =
            crate::eps_mdot::total_energy_profile_cgrav(
                &rec.dm_before,
                &self.ln_r_start,
                &self.e_held,
                self.vel_start.as_deref(),
                ((trial.inner.m, trial.inner.r), &self.cgrav),
            )
            .map_err(|e| bad(e.to_string()))?;

        let mut d_post =
            self.eval_post_adjust_micro(trial, &rec.x_after, kap, work)?;
        // MESA updates `cgrav` on the post-adjust state after the EOS call
        // and before `post_adjust_gradt` and `calculate_eps_mdot`
        // (`adjust_mass.f90:234`, `evolve.f90:593`,
        // `hydro_vars.f90:129-137, 525`).
        if let Some(rule) = &self.cgrav_rule {
            self.cgrav =
                rule.profile(trial, &d_post.eos.ln_p.val).map_err(bad)?;
        }
        let gradt = self.post_adjust_gradt(trial, &mut d_post, dt)?;

        let peos: Vec<f64> =
            d_post.eos.ln_p.val.iter().map(|v| Exact::exp(*v)).collect();
        let rho: Vec<f64> =
            trial.ln_rho.iter().map(|v| Exact::exp(*v)).collect();
        let t: Vec<f64> = trial.ln_t.iter().map(|v| Exact::exp(*v)).collect();
        let e_post_adjust = d_post.eos.e.val;
        let total_energy_profile_after =
            crate::eps_mdot::total_energy_profile_cgrav(
                &trial.dm,
                &trial.ln_r,
                &e_post_adjust,
                trial.vel.as_deref(),
                ((trial.inner.m, trial.inner.r), &self.cgrav),
            )
            .map_err(|e| bad(e.to_string()))?;

        let regions = crate::eps_mdot::AdjustMassRegions {
            dm_before: rec.dm_before.clone(),
            total_energy_profile_before,
            outer_frac_sub1: rec.frac_sub1[0],
            mid_frac_sub1: rec.frac_sub1[1],
            inner_frac_sub1: rec.frac_sub1[2],
            k_below_const_q: rec.k_below_const_q_1based,
            k_const_mass: rec.k_const_mass_1based,
        };
        let inputs = crate::eps_mdot::EpsMdotInputs {
            dm_after: &trial.dm,
            peos: &peos,
            rho: &rho,
            t: &t,
            cp: &d_post.eos.cp.val,
            grada: &d_post.eos.grad_ad.val,
            gradt: &gradt,
            lum: &trial.lum,
            total_energy_profile_after: &total_energy_profile_after,
            regions: &regions,
            mstar_dot: rec.mdot,
            dt,
            eps_mdot_factor: self.eps_mdot_factor,
            eps_mdot_leak_frac_factor: self.eps_mdot_leak_frac_factor,
        };
        let t0 = std::time::Instant::now();
        let out = crate::eps_mdot::eval_eps_mdot(&inputs)
            .map_err(|e| bad(e.to_string()))?;
        let eval_ms = t0.elapsed().as_secs_f64() * 1.0e3;

        let r_post_adjust: Vec<f64> =
            trial.ln_r.iter().map(|v| Exact::exp(*v)).collect();
        let need_p = self.need_p_start();
        if self.held_start_energy {
            self.e_start.clone_from(&e_post_adjust);
            if need_p {
                self.p_start.clone_from(&peos);
            }
        } else {
            self.post_adjust_start_at_try_x(trial, need_p, work)?;
        }
        self.r_start.clone_from(&r_post_adjust);
        self.ln_r0.clone_from(&trial.ln_r);
        if rec.radius_updated {
            if !rec.ln_r_lo0.is_empty() && rec.ln_r_lo0.len() != nz {
                return Err(bad(format!(
                    "eps_mdot: ln_r_lo0 length {} != n_zones {nz}",
                    rec.ln_r_lo0.len()
                )));
            }
            if rec.ln_r_lo0.len() == nz {
                self.ln_r_lo0.clone_from(&rec.ln_r_lo0);
            } else {
                self.ln_r_lo0.clear();
            }
        } else {
            self.ln_r_lo0.clear();
        }
        self.rho_start.clone_from(&rho);
        self.eps_mdot.clone_from(&out.eps_mdot);
        if let Some(slot) = &self.eps_mdot_out {
            if let Ok(mut g) = slot.lock() {
                *g = Some(EpsMdotStepData {
                    eps_mdot: out.eps_mdot,
                    mdot_acoustic_surface: out.mdot_acoustic_surface,
                    mdot_adiabatic_surface: out.mdot_adiabatic_surface,
                    e_post_adjust,
                    rho_post_adjust: rho,
                    ln_rho_post_adjust: trial.ln_rho.clone(),
                    ln_t_post_adjust: trial.ln_t.clone(),
                    p_post_adjust: peos,
                    r_post_adjust,
                    eval_ms,
                });
            }
        }
        Ok(())
    }
}

/// Fraction `f` of the internal energy inside a face, per step, below
/// which its luminosity correction is not resolved (`#2225`): the scale of
/// face `k`'s luminosity in the Newton norm is at least `f E_in,k / dt`,
/// `E_in,k = sum_{j >= k} e_start,j dm_j` (erg). The energy row of each
/// cell carries `dm (e - e_start) / dt` and the work term of the same
/// size, and the EOS gives `e` and `P / rho` with a noise of up to `64 u`
/// of their value (measured on a 1 Msun ZAMS model: rms about the local
/// linear trend in `T` of 22 to 31 `u` median, 51 `u` largest, `#2225`).
/// The luminosity through face `k` sums the rows inside it, so its noise
/// is at most `2 * 64 u E_in,k / dt`, and in the weighted norm at most
/// `2 * 64 u / f`. Setting that ten times below the Newton stop
/// (`STOP_FRACTION * newton_target = 1e-7` by default) gives
/// `f = 10 * 2 * 64 u / 1e-7`, about `1.4e-6`. MESA judges the same row as
/// an energy error relative to the cell's own energy over the step
/// (`set_energy_eqn_scal`, `star/private/star_utils.f90:3678-3697`).
pub const LUM_NOISE_FRACTION: f64 =
    10.0 * 2.0 * 64.0 * (f64::EPSILON / 2.0) / 1e-7;

impl StarStructure {
    /// Lowers the weight of each face's luminosity in the Newton norm to
    /// `dt / (f E_in,k)` where that is smaller ([`LUM_NOISE_FRACTION`]),
    /// so that EOS noise, which grows as `1 / dt` in the luminosity, does
    /// not hold the norm above the stop on short steps. Steps long enough
    /// that `f E_in,k / dt` stays below the luminosity scale keep their
    /// weights.
    fn lum_noise_weights(&self, layout: &Layout, w: &mut [f64]) {
        let Some(o) = layout.offset(VarClass::Structure(StructVar::Lum)) else {
            return;
        };
        let nz = self.e_start.len();
        if self.dt_try <= 0.0 || nz == 0 || self.m_face.len() != nz {
            return;
        }
        let nb = layout.block_size();
        let mut e_in = 0.0_f64;
        for k in (0..nz).rev() {
            let m_in = if k + 1 < nz { self.m_face[k + 1] } else { 0.0 };
            e_in += self.e_start[k].abs() * (self.m_face[k] - m_in);
            let floor = self.dt_try / (LUM_NOISE_FRACTION * e_in);
            if let Some(wi) = w.get_mut(k * nb + o) {
                if floor < *wi {
                    *wi = floor;
                }
            }
        }
    }
}

impl<P: MathPolicy> RowContributor<P> for StarStructure {
    type Scratch = StructureScratch;

    fn declare(&self, layout: &mut LayoutBuilder) -> Result<(), ConfigError> {
        declare_hydrostatic(layout)?;
        if self.riemann.is_some() {
            layout.push(VarClass::Structure(StructVar::CellVel))?;
        }
        Ok(())
    }

    fn has_jacobian_rest(&self) -> bool {
        let Some(rec) = self.burn_record.as_ref().and_then(|c| c.lock().ok())
        else {
            return false;
        };
        rec.heat
            .as_ref()
            .is_some_and(|h| !h.dt.is_empty() && rec.near.len() == h.dt.len())
    }

    /// The burn heat's response to zones beyond the neighbours, in the
    /// energy rows: the full response ([`crate::response::HeatResponse`])
    /// less the terms the blocks hold ([`crate::response::BurnRecord`]).
    fn jacobian_rest(
        &self,
        layout: &Layout,
        trial: &State,
        v: &[f64],
        out: &mut [f64],
    ) -> bool {
        let Some(rec) = self.burn_record.as_ref().and_then(|c| c.lock().ok())
        else {
            return false;
        };
        let nz = trial.n_zones();
        let at = |s| layout.offset(VarClass::Structure(s));
        let (Some(heat), Some(rho), Some(t), Some(l)) = (
            rec.heat.as_ref().filter(|_| rec.near.len() == nz),
            at(StructVar::LnRho),
            at(StructVar::LnT),
            at(StructVar::Lum),
        ) else {
            return false;
        };
        let nb = layout.block_size();
        let column =
            |c: usize| -> Vec<f64> { (0..nz).map(|k| v[k * nb + c]).collect() };
        let (vr, vt) = (column(rho), column(t));
        let e = heat.apply(&vr, &vt);
        out.fill(0.0);
        for k in 0..nz {
            let (own, near) = (&rec.eps[k], &rec.near[k]);
            let mut held = own[1] * vr[k] + own[2] * vt[k];
            if k > 0 {
                held += near[0] * vr[k - 1] + near[2] * vt[k - 1];
            }
            if k + 1 < nz {
                held += near[1] * vr[k + 1] + near[3] * vt[k + 1];
            }
            out[k * nb + l] = self.heat_to_row(trial.dm[k]) * (e[k] - held);
        }
        true
    }

    /// Lowers each face's luminosity weight to the energy noise floor
    /// ([`StarStructure::lum_noise_weights`]). With velocities, raises each
    /// face's `ln r` weight to the eliminated velocity's
    /// ([`crate::velocity::newton_weight`]) where that is larger, as MESA
    /// counts the correction of `v` in its norm
    /// (`star/private/solver_support.f90:358-361`).
    fn newton_weights(&self, layout: &Layout, x: &[f64], w: &mut [f64]) {
        self.lum_noise_weights(layout, w);
        self.u_weights(layout, x, w);
        if !self.include_l_in_correction_limits {
            if let Some(o) = layout.offset(VarClass::Structure(StructVar::Lum))
            {
                let nb = layout.block_size();
                for k in 0..(w.len() / nb) {
                    w[k * nb + o] = 0.0;
                }
            }
        }
        if self.v_start.is_empty() {
            return;
        }
        let Some(o) = layout.offset(VarClass::Structure(StructVar::LnR)) else {
            return;
        };
        let nb = layout.block_size();
        let nz = self.r_start.len().min(self.cs_start.len());
        for k in 0..nz {
            let i = k * nb + o;
            let (Some(xi), Some(wi)) = (x.get(i), w.get_mut(i)) else {
                break;
            };
            let wv = velocity::newton_weight(
                Exact::exp(*xi),
                self.r_start[k],
                self.v_start[k],
                self.dt_try,
                self.cs_start[k],
            );
            if wv > *wi {
                *wi = wv;
            }
        }
    }

    fn prepare_structure(
        &mut self,
        start: &State,
        trial: &State,
        products: &StepProducts,
        dt: f64,
        work: &mut CostCounters,
    ) -> Result<(), EngineError> {
        // Every way out ends in `prepare_u`, which needs the rest done.
        let nz = trial.n_zones();
        if self.ln_rho_start.len() != nz {
            return Err(EngineError::Component {
                component: "star-structure",
                message: format!(
                    "prepared for {} zones, the trial has {nz}",
                    self.ln_rho_start.len()
                ),
            });
        }
        // MESA holds `gradL_composition_term` through the solve
        // (`skip_grads = .true.`, `star/private/solver_support.f90:831`).
        self.glc = match &self.face_terms {
            None => Vec::new(),
            Some(t) => t
                .held((trial.model_number, trial.age, dt), nz)
                .map_err(|message| EngineError::Component {
                    component: "star-structure",
                    message,
                })?,
        };
        self.m_face = face_masses(&trial.dm);
        let asked = *self.asked_form.get_or_insert(self.energy_form);
        self.energy_form = accretion_form(
            asked,
            self.accrete_total,
            products.mass_map.as_ref(),
        );
        if let Some(rc) = &self.receipts {
            let actual_word = match self.energy_form {
                EnergyForm::TotalEnergy => "dedt",
                EnergyForm::LocalWork | EnergyForm::EpsGrav => "eps_grav",
            };
            rc.verify_step_energy_form(
                actual_word,
                trial.model_number.saturating_add(1),
                "StarStructure::prepare_structure",
                "crates/spyres-next-star/src/physics.rs:4496",
            )
            .map_err(|v| EngineError::Component {
                component: "receipts",
                message: format!(
                    "step receipt check failed at model {}:\n{v}",
                    trial.model_number.saturating_add(1)
                ),
            })?;
        }
        if let Some(share) = self.total_work.start_share() {
            if !(0.0..=0.5).contains(&share) {
                return Err(EngineError::Component {
                    component: "star-structure",
                    message: format!(
                        "time-centred work needs the end pressure's weight in \
                         [0.5, 1], got {}",
                        1.0 - share
                    ),
                });
            }
        }
        if self.total_work != TotalWork::EndPressure
            && self.energy_form != EnergyForm::TotalEnergy
        {
            // The face work exists only in the total-energy form: in a
            // step of another form the option would do nothing.
            return Err(EngineError::Component {
                component: "star-structure",
                message: format!(
                    "the face work {:?} applies only to the total-energy \
                     form; this step takes {:?} (asked {asked:?})",
                    self.total_work, self.energy_form
                ),
            });
        }
        // MESA forms `fp_rot` and `ft_rot` once per try (after `adjust_mass`
        // and `premix_omega` first-half spin mix, `evolve.f90:590-655`) and
        // holds them fixed through the structure solve (`solver_support.f90:832`).
        // Hold pass 1's factors across passes 2..N of the same try rather than
        // renewing them on the solved `trial.ln_r` (reverts `#2466`).
        if !self.rot_held_try {
            (self.rot_fp, self.rot_gradr) = self.held_rotation::<P>(trial)?;
            self.rot_held_try = true;
        }
        self.dt_try = dt;
        self.r_center_start = start.inner.r;
        self.eval_eps_neu_start(trial, work)?;
        *self
            .extra_heat_held
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        self.sticky.start_solve(&self.ln_t_start, nz);
        self.tdc_hold.start_solve(trial.model_number, dt, nz);
        self.eps_diffusion.clear();
        self.step_heat.clear();
        if self.diffusion_heat != 0.0 {
            // MESA's `eps_diffusion` of this try's diffusion call; none
            // when the call was skipped or not formed.
            if !products.eps_diffusion.is_empty() {
                if products.eps_diffusion.len() != nz {
                    return Err(EngineError::Component {
                        component: "star-structure",
                        message: format!(
                            "eps_diffusion has {} cells, the trial {nz}",
                            products.eps_diffusion.len()
                        ),
                    });
                }
                let f = self.diffusion_heat;
                self.eps_diffusion
                    .extend(products.eps_diffusion.iter().map(|e| f * e));
                self.step_heat.clone_from(&self.eps_diffusion);
            }
        }
        if !products.eps_wd_sedimentation.is_empty() {
            // MESA's `eps_WD_sedimentation` enters `others` beside
            // `eps_diffusion` (`star/private/hydro_energy.f90:251-257`).
            let wd = &products.eps_wd_sedimentation;
            if wd.len() != nz {
                return Err(EngineError::Component {
                    component: "star-structure",
                    message: format!(
                        "eps_wd_sedimentation has {} cells, the trial {nz}",
                        wd.len()
                    ),
                });
            }
            if self.eps_diffusion.is_empty() {
                self.eps_diffusion.extend_from_slice(wd);
            } else {
                for (e, w) in self.eps_diffusion.iter_mut().zip(wd) {
                    *e += w;
                }
            }
        }
        self.no_mixing_faces.clear();
        if !products.no_mixing_faces.is_empty() {
            if products.no_mixing_faces.len() != nz {
                return Err(EngineError::Component {
                    component: "star-structure",
                    message: format!(
                        "no_mixing_faces has {} faces, the trial {nz}",
                        products.no_mixing_faces.len()
                    ),
                });
            }
            self.no_mixing_faces
                .extend_from_slice(&products.no_mixing_faces);
        }
        if !products.eps_phase_separation.is_empty() {
            // Phase separation's source enters `others` after the
            // diffusion terms (`star/private/hydro_energy.f90:261-262`).
            let ps = &products.eps_phase_separation;
            if ps.len() != nz {
                return Err(EngineError::Component {
                    component: "star-structure",
                    message: format!(
                        "eps_phase_separation has {} cells, the trial {nz}",
                        ps.len()
                    ),
                });
            }
            if self.step_heat.is_empty() {
                self.step_heat.extend_from_slice(ps);
            } else {
                for (e, p) in self.step_heat.iter_mut().zip(ps) {
                    *e += p;
                }
            }
            if self.eps_diffusion.is_empty() {
                self.eps_diffusion.extend_from_slice(ps);
            } else {
                for (e, p) in self.eps_diffusion.iter_mut().zip(ps) {
                    *e += p;
                }
            }
        }
        self.take_live();
        self.m_above.clear();
        if self.irradiation.is_on() {
            let mut m = 0.0;
            self.m_above.extend(trial.dm.iter().map(|d| {
                let above = m;
                m += d;
                above
            }));
        }
        if let Some(t) = &mut self.tdc_start {
            t.set_moved(&trial.dm);
        }
        if self.time_scheme == TimeScheme::Bdf2
            && self.energy_form != EnergyForm::TotalEnergy
        {
            return Err(EngineError::Component {
                component: "star-structure",
                message: "BDF2 needs the total-energy form".into(),
            });
        }
        if self.total_work != TotalWork::EndPressure
            && self.time_scheme == TimeScheme::Bdf2
        {
            return Err(EngineError::Component {
                component: "star-structure",
                message: "swept-volume and time-centred total-energy work are \
                          not provided with BDF2"
                    .into(),
            });
        }
        if self.total_work != TotalWork::EndPressure && !self.v_start.is_empty()
        {
            // The momentum rows take the end pressure, so the work they
            // imply on the faces' kinetic energy would not be the energy
            // rows' time-centred work.
            return Err(EngineError::Component {
                component: "star-structure",
                message: "swept-volume and time-centred total-energy work are \
                          not provided with face velocities"
                    .into(),
            });
        }
        self.check_velocities(nz)?;
        if self.energy_form == EnergyForm::EpsGrav {
            // MESA evaluates `eps_grav` from `dxh_lnd = lnd - xh_start(i_lnd)`
            // and `dxh_lnT = lnT - xh_start(i_lnT)` without remapping
            // `(ln rho, ln T)` in `do_adjust_mass` (`struct_burn_mix.f90:338`,
            // `adjust_mass.f90:163`, `solver_support.f90:1142,1328`,
            // `eps_grav.f90:152-153`). Refuse only when `eps_mdot_factor != 0`,
            // since `prepare_eps_mdot` targets the `dedt` form.
            #[allow(clippy::float_cmp)]
            if products.mass_map.is_some() && self.eps_mdot_factor != 0.0 {
                return Err(EngineError::Component {
                    component: "star-structure",
                    message: "the eps_grav energy form is not provided with \
                              eps_mdot_factor != 0 and a mass change"
                        .into(),
                });
            }
            self.note_eps_grav_omissions(start, trial);
        }
        // The face start radii at this try's mass coordinates: the
        // total-energy form's work and the velocities' `r0` read them.
        let same_mass = self.m_face.len() == self.m_face_start.len()
            && self
                .m_face
                .iter()
                .zip(&self.m_face_start)
                .all(|(a, b)| a.to_bits() == b.to_bits());
        if self.energy_form == EnergyForm::TotalEnergy
            || !self.v_start.is_empty()
            || self.riemann.is_some()
        {
            self.r_start =
                start_radii(&self.m_face, &self.m_face_start, &self.ln_r_start);
        }
        self.ln_r_lo0.clear();
        self.refresh_ln_r0(same_mass);
        self.rho_start =
            self.ln_rho_start.iter().map(|v| Exact::exp(*v)).collect();
        if self.record_budget {
            self.budget.dt = dt;
            self.budget.rho_index.clone_from(&self.rho_start);
        }
        let adjust_rec = self
            .adjust_record
            .as_ref()
            .and_then(|s| s.lock().ok().and_then(|mut g| g.take()));
        #[allow(clippy::float_cmp)]
        if self.eps_mdot_factor != 0.0 {
            if let Some(rec) = adjust_rec {
                self.clear_eps_mdot();
                if rec.mdot != 0.0 {
                    self.prepare_eps_mdot(trial, dt, &rec, work)?;
                    self.try_eps_mdot = Some(TryEpsMdot {
                        eps_mdot: self.eps_mdot.clone(),
                        e_start: self.e_start.clone(),
                        r_start: self.r_start.clone(),
                        ln_r0: self.ln_r0.clone(),
                        ln_r_lo0: self.ln_r_lo0.clone(),
                        rho_start: self.rho_start.clone(),
                        p_start: self.p_start.clone(),
                    });
                    if self.record_budget {
                        self.budget.dt = dt;
                        self.budget.rho_index.clone_from(&self.rho_start);
                    }
                    self.set_bdf_try(products, dt)?;
                    self.prepare_u::<P>(start)?;
                    return self.apply_extra_heat(
                        trial,
                        dt,
                        products.mass_map.is_some(),
                    );
                }
            } else if products.mass_map.is_some() {
                if let Some(cached) = &self.try_eps_mdot {
                    // Corrector Pass 2+ of this try: reuse Pass-1 `eps_mdot`
                    // and post-adjust start arrays, keeping `eps_mdot_out`.
                    self.eps_mdot.clone_from(&cached.eps_mdot);
                    self.e_start.clone_from(&cached.e_start);
                    self.r_start.clone_from(&cached.r_start);
                    self.ln_r0.clone_from(&cached.ln_r0);
                    self.ln_r_lo0.clone_from(&cached.ln_r_lo0);
                    self.rho_start.clone_from(&cached.rho_start);
                    if self.need_p_start() {
                        self.p_start.clone_from(&cached.p_start);
                    }
                    if self.record_budget {
                        self.budget.dt = dt;
                        self.budget.rho_index.clone_from(&self.rho_start);
                    }
                    self.set_bdf_try(products, dt)?;
                    self.prepare_u::<P>(start)?;
                    return self.apply_extra_heat(
                        trial,
                        dt,
                        products.mass_map.is_some(),
                    );
                }
                self.clear_eps_mdot();
                return Err(EngineError::Component {
                    component: "star-structure",
                    message: "eps_mdot_factor != 0 and the mass changed, but \
                              the mass adjustment left no record for eps_mdot"
                        .into(),
                });
            } else {
                self.clear_eps_mdot();
            }
        } else {
            self.clear_eps_mdot();
        }
        if self.held_start_energy {
            // The start state's own energy (its composition): the energy
            // released by the change of composition over the step enters
            // `e - e_start`, as in MESA's `dedt` form. No EOS evaluation.
            self.e_start.clone_from(&self.e_held);
            if self.need_p_start() {
                self.p_start.clone_from(&self.p_held);
            } else {
                self.p_start.clear();
            }
            if let Some(map) = &products.mass_map {
                self.remapped_held_start(map);
            }
            // Intentional conservation departure from MESA's
            // `struct_burn_mix.f90:100-117, 302` (`#2437`): split-burn cells
            // keep their true held/remapped/post-adjust `e_start` rather than
            // overwriting it with `e(rho0, T0, X_burned)`.
            self.set_bdf_try(products, dt)?;
            self.prepare_u::<P>(start)?;
            return self.apply_extra_heat(
                trial,
                dt,
                products.mass_map.is_some(),
            );
        }
        if self.op_split.is_some() {
            return Err(EngineError::Component {
                component: "star-structure",
                message: "op_split_burn needs the held start energy".into(),
            });
        }
        if self.time_scheme == TimeScheme::Bdf2 {
            return Err(EngineError::Component {
                component: "star-structure",
                message:
                    "BDF2 needs the held start energy and the total-energy form"
                        .into(),
            });
        }
        // Start-of-step energy at the start density and temperature with
        // the try's composition: one EOS batch.
        let mut b = thermo_batch(&self.network.species, trial);
        b.ln_rho.clone_from(&self.ln_rho_start);
        b.ln_t.clone_from(&self.ln_t_start);
        let mut out = EosOut::default();
        timers::count(timers::Count::EosStart, nz as u64);
        Provider::<Exact>::eval_batch(
            &self.eos,
            BatchKey::new(trial.model_number, 1),
            &b,
            &mut out,
            &mut (),
            work,
        )
        .map_err(|e| EngineError::Component {
            component: "star-structure",
            message: format!("start-of-step EOS: {e}"),
        })?;
        self.e_start.clone_from(&out.e.val);
        if self.need_p_start() {
            self.p_start =
                out.ln_p.val.iter().map(|&lp| Exact::exp(lp)).collect();
        } else {
            self.p_start.clear();
        }
        if let Some(map) = &products.mass_map {
            self.remapped_start(map, trial, work)?;
        }
        self.prepare_u::<P>(start)?;
        self.apply_extra_heat(trial, dt, products.mass_map.is_some())
    }

    /// Evaluates the network once per iterate, for the residual and the
    /// Jacobian, over the whole star.
    /// The gradr latch and the TDC hold start over, as at the start of the
    /// solve ([`StarStructure::prepare_structure`]).
    fn restart_solve(&self) {
        self.sticky.restart();
        self.tdc_hold.restart();
    }

    fn prepare_iterate<E: Extras>(
        &self,
        ctx: &AssemblyCtx<'_, E>,
        scratch: &mut StructureScratch,
        work: &mut CostCounters,
    ) -> Result<(), SolveError> {
        let _timer = timers::guard(Slot::Net);
        self.sticky.begin_evaluation();
        self.tdc_hold.begin_evaluation();
        self.hold_extra_heat(ctx.trial, ctx.extras)?;
        self.network_at::<P>(
            ctx.trial,
            &ctx.derived.eos.ln_p.val,
            scratch,
            work,
        )?;
        if self.mix_carries_heat && self.held_start_energy {
            if let Some(t) = &self.try_mix_heat {
                let (mh, slopes, stats) =
                    crate::mix_heat::compute_face_mix_heat(
                        &self.eos,
                        &t.flows,
                        &ctx.derived.eos.ln_p.val,
                        &ctx.trial.ln_t,
                        &ctx.trial.ln_rho,
                    )
                    .map_err(SolveError::Micro)?;
                scratch.mix_heat = mh.clone();
                scratch.face_slopes = slopes;
                if let Some(b) = &self.bdf_try {
                    for v in &mut scratch.mix_heat {
                        *v *= b.a;
                    }
                    for s in &mut scratch.face_slopes {
                        s.de_dln_t *= b.a;
                        s.de_dln_p *= b.a;
                    }
                }
                if let Ok(mut g) = self.last_face_eval.lock() {
                    *g = Some((mh, stats));
                }
            } else {
                scratch.mix_heat.clear();
                scratch.face_slopes.clear();
            }
        } else {
            scratch.mix_heat.clear();
            scratch.face_slopes.clear();
        }
        if let Some(slot) = &self.plan_iterate {
            let (d, t) = (ctx.derived, ctx.trial);
            if let Ok(mut g) = slot.lock() {
                let v = g.get_or_insert_with(Default::default);
                v.ln_p.clone_from(&d.eos.ln_p);
                v.eps_nuc.clone_from(&scratch.net.eps_nuc);
                if self.plan_iterate_cats {
                    v.eps_cats.clone_from(&scratch.net.eps_cats);
                } else {
                    v.eps_cats.clear();
                }
                v.eps_at.clear();
                v.eps_at.extend(
                    t.ln_rho.iter().zip(&t.ln_t).map(|(r, t)| [*r, *t]),
                );
                v.ln_p_at.clone_from(&v.eps_at);
                for (at, kept) in v.ln_p_at.iter_mut().zip(&d.kept_inputs) {
                    if kept[0].is_finite() && kept[1].is_finite() {
                        *at = *kept;
                    }
                }
            }
        }
        Ok(())
    }

    fn residual<E: Extras>(
        &self,
        ctx: &AssemblyCtx<'_, E>,
        _x: &[f64],
        f: &mut [f64],
        scratch: &mut StructureScratch,
        _work: &mut CostCounters,
    ) -> Result<(), SolveError> {
        let _timer = timers::guard(Slot::Residual);
        if self.riemann.is_some() {
            self.check_prepared(ctx.trial.n_zones())?;
            return self.u_assemble::<P, E>(
                ctx,
                &scratch.net,
                &scratch.mix_heat,
                &scratch.face_slopes,
                Some(f),
                None,
            );
        }
        let o = Offsets::of(ctx.layout)?;
        let trial = ctx.trial;
        let nz = trial.n_zones();
        self.check_prepared(nz)?;
        let cells = CellData {
            trial,
            derived: ctx.derived,
            net: Some(&scratch.net),
            eps_neu_start: self.neu_start_slice(nz)?,
        };
        if let Some((consts, packed)) =
            self.pool_inputs::<P, E>(ctx, &cells, &scratch.mix_heat)
        {
            let rows = rows_on_pool(
                ctx.zones.clone(),
                nz,
                consts,
                packed,
                |z, out, own, inn| {
                    zone_rows(
                        z,
                        out.map(CellIn::plain::<P>),
                        own.plain::<P>(),
                        inn.map(CellIn::plain::<P>),
                        &NoExtras,
                    )
                    .map(|r| r.map(Real::val))
                },
            );
            for (k, rows) in ctx.zones.clone().zip(rows.iter().flatten()) {
                let rows = rows.as_ref().map_err(|e| failure(*e, k))?;
                for (pos, r) in [o.rho, o.t, o.r, o.l].into_iter().zip(rows) {
                    f[k * NV + pos] += r;
                }
            }
            return self.latch_faces::<P, E>(ctx);
        }
        for k in ctx.zones.clone() {
            let z = self.zone_const_at::<P, E>(ctx, &scratch.mix_heat, k);
            let rows = zone_rows(
                &z,
                (k > 0).then(|| cells.plain::<P>(k - 1)),
                cells.plain::<P>(k),
                (k + 1 < nz).then(|| cells.plain::<P>(k + 1)),
                ctx.extras,
            )
            .map_err(|e| failure(e, k))?;
            for (pos, r) in [o.rho, o.t, o.r, o.l].into_iter().zip(rows) {
                f[k * NV + pos] += r.val();
            }
        }
        self.latch_faces::<P, E>(ctx)
    }

    fn jacobian<E: Extras>(
        &self,
        ctx: &AssemblyCtx<'_, E>,
        _x: &[f64],
        jac: &mut BlockTridiagonal,
        scratch: &mut StructureScratch,
        _work: &mut CostCounters,
    ) -> Result<(), SolveError> {
        let _timer = timers::guard(Slot::Jacobian);
        if self.riemann.is_some() {
            self.check_prepared(ctx.trial.n_zones())?;
            return self.u_assemble::<P, E>(
                ctx,
                &scratch.net,
                &scratch.mix_heat,
                &scratch.face_slopes,
                None,
                Some(jac),
            );
        }
        let o = Offsets::of(ctx.layout)?;
        let trial = ctx.trial;
        let nz = trial.n_zones();
        self.check_prepared(nz)?;
        let cells = CellData {
            trial,
            derived: ctx.derived,
            net: Some(&scratch.net),
            eps_neu_start: self.neu_start_slice(nz)?,
        };
        if let Some((consts, packed)) =
            self.pool_inputs::<P, E>(ctx, &cells, &scratch.mix_heat)
        {
            let rows = rows_on_pool(
                ctx.zones.clone(),
                nz,
                consts,
                packed,
                move |z, out, own, inn| {
                    zone_rows(
                        z,
                        out.map(|c| c.dual::<P>(0, o)),
                        own.dual::<P>(1, o),
                        inn.map(|c| c.dual::<P>(2, o)),
                        &NoExtras,
                    )
                    .map(|r| r.map(|r| r.d))
                },
            );
            for (k, rows) in ctx.zones.clone().zip(rows.iter().flatten()) {
                let rows = rows.as_ref().map_err(|e| failure(*e, k))?;
                add_jacobian_rows(jac, k, o, rows);
            }
            self.add_burn_neighbours(ctx, jac, (o.rho, o.t, o.l));
            self.add_mix_heat_face_slopes(
                ctx,
                jac,
                &scratch.face_slopes,
                (o.rho, o.t, o.l),
            );
            return self.latch_faces::<P, E>(ctx);
        }
        for k in ctx.zones.clone() {
            let z = self.zone_const_at::<P, E>(ctx, &scratch.mix_heat, k);
            let rows = zone_rows(
                &z,
                (k > 0).then(|| cells.dual::<P>(k - 1, 0, o)),
                cells.dual::<P>(k, 1, o),
                (k + 1 < nz).then(|| cells.dual::<P>(k + 1, 2, o)),
                ctx.extras,
            )
            .map_err(|e| failure(e, k))?;
            for (pos, r) in [o.rho, o.t, o.r, o.l].into_iter().zip(rows) {
                for (s, d) in r.d.iter().enumerate() {
                    if *d == 0.0 {
                        continue;
                    }
                    let (zone, col) = (s / NV, s % NV);
                    let idx = jac.index(k, pos, col);
                    match zone {
                        0 => jac.lower[idx] += d,
                        1 => jac.diag[idx] += d,
                        _ => jac.upper[idx] += d,
                    }
                }
            }
        }
        self.add_burn_neighbours(ctx, jac, (o.rho, o.t, o.l));
        self.add_mix_heat_face_slopes(
            ctx,
            jac,
            &scratch.face_slopes,
            (o.rho, o.t, o.l),
        );
        self.latch_faces::<P, E>(ctx)
    }

    /// One dual pass for both: the residual is the rows' values, which the
    /// dual numbers carry with the operations of [`Plain`] in the same
    /// order (`#2225`).
    fn residual_and_jacobian<E: Extras>(
        &self,
        ctx: &AssemblyCtx<'_, E>,
        _x: &[f64],
        f: &mut [f64],
        jac: &mut BlockTridiagonal,
        scratch: &mut StructureScratch,
        _work: &mut CostCounters,
    ) -> Result<(), SolveError> {
        let _timer = timers::guard(Slot::Jacobian);
        if self.riemann.is_some() {
            self.check_prepared(ctx.trial.n_zones())?;
            return self.u_assemble::<P, E>(
                ctx,
                &scratch.net,
                &scratch.mix_heat,
                &scratch.face_slopes,
                Some(f),
                Some(jac),
            );
        }
        let o = Offsets::of(ctx.layout)?;
        self.check_prepared(ctx.trial.n_zones())?;
        let cells = CellData {
            trial: ctx.trial,
            derived: ctx.derived,
            net: Some(&scratch.net),
            eps_neu_start: self.neu_start_slice(ctx.trial.n_zones())?,
        };
        let rows = self.dual_rows::<P, E>(ctx, &cells, &scratch.mix_heat, o)?;
        for (k, rows) in ctx.zones.clone().zip(&rows) {
            for (pos, (v, _)) in [o.rho, o.t, o.r, o.l].into_iter().zip(rows) {
                f[k * NV + pos] += v;
            }
            add_jacobian_rows(jac, k, o, &rows.map(|(_, d)| d));
        }
        self.add_burn_neighbours(ctx, jac, (o.rho, o.t, o.l));
        self.add_mix_heat_face_slopes(
            ctx,
            jac,
            &scratch.face_slopes,
            (o.rho, o.t, o.l),
        );
        self.latch_faces::<P, E>(ctx)
    }
}

/// One zone's four rows: value and stencil-slot partials of each.
type DualRows = [(f64, [f64; NS]); 4];

impl StarStructure {
    /// The energy row's partial with respect to the burn heat of a cell of
    /// mass `dm` (g).
    fn heat_to_row(&self, dm: f64) -> f64 {
        -dm * self.eps_nuc_factor / self.l_scale
    }

    /// Adds the neighbours' partials of the burn heat
    /// ([`crate::response::BurnRecord::near`]) to the energy rows of
    /// `ctx.zones`; `pos` are the block positions of `ln rho`, `ln T` and
    /// `L` (the energy row's).
    fn add_burn_neighbours<E: Extras>(
        &self,
        ctx: &AssemblyCtx<'_, E>,
        jac: &mut BlockTridiagonal,
        (rho, t, l): (usize, usize, usize),
    ) {
        let Some(rec) = self.burn_record.as_ref().and_then(|c| c.lock().ok())
        else {
            return;
        };
        let nz = ctx.trial.n_zones();
        if rec.near.len() != nz {
            return;
        }
        for k in ctx.zones.clone() {
            let f = self.heat_to_row(ctx.trial.dm[k]);
            let n = &rec.near[k];
            for (col, above, below) in [(rho, n[0], n[1]), (t, n[2], n[3])] {
                let idx = jac.index(k, l, col);
                if k > 0 {
                    jac.lower[idx] += f * above;
                }
                if k + 1 < nz {
                    jac.upper[idx] += f * below;
                }
            }
        }
    }

    /// Adds the exact block-tridiagonal face enthalpy-flux slopes
    /// (`#2461`) to the energy rows of `ctx.zones`; `pos` are the block
    /// positions of `ln rho`, `ln T`, and `L`.
    fn add_mix_heat_face_slopes<E: Extras>(
        &self,
        ctx: &AssemblyCtx<'_, E>,
        jac: &mut BlockTridiagonal,
        slopes: &[crate::mix_heat::FaceMixSlope],
        (rho, t, l): (usize, usize, usize),
    ) {
        if slopes.is_empty()
            || !self.mix_carries_heat
            || !self.held_start_energy
        {
            return;
        }
        let nz = ctx.trial.n_zones();
        let chi_rho = &ctx.derived.eos.ln_p.d_ln_rho;
        let chi_t = &ctx.derived.eos.ln_p.d_ln_t;
        let s_scale = -1.0 / self.l_scale;
        for f in slopes {
            let k = f.k;
            if k == 0 || k >= nz {
                continue;
            }
            let omw = 1.0 - f.w;
            let de_drho_out = f.de_dln_p * f.w * chi_rho[k - 1];
            let de_dt_out = f.de_dln_t * f.w + f.de_dln_p * f.w * chi_t[k - 1];
            let de_drho_in = f.de_dln_p * omw * chi_rho[k];
            let de_dt_in = f.de_dln_t * omw + f.de_dln_p * omw * chi_t[k];
            if ctx.zones.contains(&(k - 1)) {
                let d_rho = jac.index(k - 1, l, rho);
                let d_t = jac.index(k - 1, l, t);
                jac.diag[d_rho] += s_scale * de_drho_out;
                jac.diag[d_t] += s_scale * de_dt_out;
                jac.upper[d_rho] += s_scale * de_drho_in;
                jac.upper[d_t] += s_scale * de_dt_in;
            }
            if ctx.zones.contains(&k) {
                let d_rho = jac.index(k, l, rho);
                let d_t = jac.index(k, l, t);
                jac.lower[d_rho] -= s_scale * de_drho_out;
                jac.lower[d_t] -= s_scale * de_dt_out;
                jac.diag[d_rho] -= s_scale * de_drho_in;
                jac.diag[d_t] -= s_scale * de_dt_in;
            }
        }
    }

    /// With velocities, refuses a start state of another size and BDF2, a
    /// departure with no velocity counterpart. The total-energy form takes
    /// the cells' kinetic energy (`dke_dt`, `hydro_energy.f90:111`); the
    /// local forms drop it, as MESA's `eps_grav` form does (`:102-104`).
    fn check_velocities(&self, nz: usize) -> Result<(), EngineError> {
        if self.v_start.is_empty() {
            return Ok(());
        }
        if self.v_start.len() != nz {
            return Err(EngineError::Component {
                component: "star-structure",
                message: format!(
                    "start velocities for {} faces, the trial has {nz}",
                    self.v_start.len()
                ),
            });
        }
        // The local forms (MESA's `eps_grav` option and the relaxes'
        // `no_dedt_form_during_relax`) take face velocities as MESA does:
        // their energy row keeps `dwork_dm` without the gas pressure
        // (`skip_P`, `hydro_energy.f90:102-104, 163-195`), which is zero
        // with no artificial viscosity, no turbulent or extra pressure and
        // `mlt_Pturb_factor = 0` (`:657-763`; each refused away from its
        // default), and drops `dke_dt` (`:433-450`).
        if self.time_scheme != TimeScheme::BackwardEuler {
            return Err(EngineError::Component {
                component: "star-structure",
                message: "velocities need backward Euler".into(),
            });
        }
        Ok(())
    }

    /// The rows of `ctx.zones` with their partials, in the order of
    /// [`zone_rows`]: value and stencil-slot partials of each row.
    fn dual_rows<P: MathPolicy, E: Extras>(
        &self,
        ctx: &AssemblyCtx<'_, E>,
        cells: &CellData<'_>,
        mix_heat: &[f64],
        o: Offsets,
    ) -> Result<Vec<DualRows>, SolveError> {
        let nz = ctx.trial.n_zones();
        let lo = ctx.zones.start;
        if let Some((consts, packed)) =
            self.pool_inputs::<P, E>(ctx, cells, mix_heat)
        {
            return rows_on_pool(
                ctx.zones.clone(),
                nz,
                consts,
                packed,
                move |z, out, own, inn| {
                    zone_rows(
                        z,
                        out.map(|c| c.dual::<P>(0, o)),
                        own.dual::<P>(1, o),
                        inn.map(|c| c.dual::<P>(2, o)),
                        &NoExtras,
                    )
                    .map(|r| r.map(|r| (r.val(), r.d)))
                },
            )
            .into_iter()
            .flatten()
            .enumerate()
            .map(|(i, r)| r.map_err(|e| failure(e, lo + i)))
            .collect();
        }
        ctx.zones
            .clone()
            .map(|k| {
                let z = self.zone_const_at::<P, E>(ctx, mix_heat, k);
                zone_rows(
                    &z,
                    (k > 0).then(|| cells.dual::<P>(k - 1, 0, o)),
                    cells.dual::<P>(k, 1, o),
                    (k + 1 < nz).then(|| cells.dual::<P>(k + 1, 2, o)),
                    ctx.extras,
                )
                .map(|r| r.map(|r| (r.val(), r.d)))
                .map_err(|e| failure(e, k))
            })
            .collect()
    }
}

/// Adds zone `k`'s row partials `rows` (rows in the order of
/// [`zone_rows`], partials in stencil slots) to `jac`; zero partials are
/// skipped, as on the serial path of [`RowContributor::jacobian`].
fn add_jacobian_rows(
    jac: &mut BlockTridiagonal,
    k: usize,
    o: Offsets,
    rows: &[[f64; NS]; 4],
) {
    for (pos, r) in [o.rho, o.t, o.r, o.l].into_iter().zip(rows) {
        for (s, d) in r.iter().enumerate() {
            if *d == 0.0 {
                continue;
            }
            let (zone, col) = (s / NV, s % NV);
            let idx = jac.index(k, pos, col);
            match zone {
                0 => jac.lower[idx] += d,
                1 => jac.diag[idx] += d,
                _ => jac.upper[idx] += d,
            }
        }
    }
}

impl<P: MathPolicy> Physics<P> for StarStructure {
    fn prepare(
        &mut self,
        state: &State,
        derived: &Derived,
        _work: &mut CostCounters,
    ) -> Result<(), EngineError> {
        let nz = state.n_zones();
        if derived.eos.e.val.len() != nz {
            return Err(EngineError::Component {
                component: "star-structure",
                message: format!(
                    "derived data has {} zones for a {nz}-zone state",
                    derived.eos.e.val.len()
                ),
            });
        }
        self.ln_rho_start.clone_from(&state.ln_rho);
        self.clear_eps_mdot();
        self.ln_t_start.clone_from(&state.ln_t);
        self.lum_start.clone_from(&state.lum);
        self.try_mix_heat = None;
        self.rot_held_try = false;
        if let Ok(mut g) = self.last_face_eval.lock() {
            *g = None;
        }
        self.mix_heat.clear();
        self.kap_start_surface =
            derived.kap.kap.val.first().copied().unwrap_or(f64::NAN);
        self.rho_start = state.ln_rho.iter().map(|v| P::exp(*v)).collect();
        self.ln_r_start.clone_from(&state.ln_r);
        self.r_center_start = state.inner.r;
        self.p_center_start = if self.v_center != 0.0 && nz > 0 {
            P::exp(derived.eos.ln_p.val[nz - 1])
        } else {
            0.0
        };
        self.vel_start.clone_from(&state.vel);
        self.m_face_start = face_masses(&state.dm);
        self.v_start = state.vel.clone().unwrap_or_default();
        if state.u.is_some() != self.riemann.is_some() {
            // A state's cell velocity with the four-unknown rows would be
            // dropped, and the `u` rows need it: refused by name.
            return Err(EngineError::Component {
                component: "star-structure",
                message: if state.u.is_some() {
                    "the state carries the cell velocity u, the structure \
                     runs without u_flag"
                        .into()
                } else {
                    "the structure runs with u_flag, the state has no cell \
                     velocity u"
                        .into()
                },
            });
        }
        self.u_start = if self.riemann.is_some() {
            state.u.clone().unwrap_or_default()
        } else {
            Vec::new()
        };
        self.u_derived_start = self.riemann.map(|_| derived.clone());
        let vel_cap_on = self.conv_vel_cap.0.is_finite()
            && self.conv_vel_cap.0 < 1.0e90
            && self.conv_vel_cap.1 >= 0.0;
        self.cs_start = if self.v_start.is_empty()
            && self.u_start.is_empty()
            && !vel_cap_on
        {
            Vec::new()
        } else {
            let eos = &derived.eos;
            (0..nz)
                .map(|k| {
                    (eos.gamma1.val[k] * P::exp(eos.ln_p.val[k])
                        / self.rho_start[k])
                        .sqrt()
                })
                .collect()
        };
        self.tdc_start = match self.conv.option {
            // MESA chooses at a new step from the start model's number,
            // before it becomes the new model's (`evolve.f90:390-396`,
            // `:2012`); a retry keeps the step's choice.
            MltOption::Tdc(_)
                if state.model_number >= self.steps_before_use_tdc =>
            {
                match TdcStart::of(state) {
                    Some(t) => Some(
                        t.with_vel_cap(
                            &self.cs_start,
                            self.conv_vel_cap.0,
                            self.conv_vel_cap.1,
                        )
                        .map_err(|message| {
                            EngineError::Component {
                                component: "star-structure",
                                message,
                            }
                        })?,
                    ),
                    None => None,
                }
            }
            // Before the switch: 'Cox' at every face, in the mixing too.
            MltOption::Tdc(_) => Some(TdcStart::cox()),
            _ => None,
        };
        if let Some(t) = &self.tdc_start {
            let n_cap = t.capped_start_faces();
            if n_cap > self.max_vel_cap_faces {
                self.max_vel_cap_faces = n_cap;
                eprintln!(
                    "conv_vel_cap_peak: model={} capped_faces={n_cap} cap_div_cs={} maxq={}",
                    state.model_number, self.conv_vel_cap.0, self.conv_vel_cap.1
                );
            }
        }
        if self.tdc_hold.on {
            if let Some(t) = &mut self.tdc_start {
                t.hold = Some(self.tdc_hold.clone());
            }
        }
        // MESA forms `alpha_mlt` on each try's start state
        // (`hydro_vars.f90:571-573`); this is the step's, which a try
        // without a mass change keeps ([`crate::alpha_mlt`]).
        if let Some(slot) = &self.alpha_slot {
            slot.form(state).map_err(|message| EngineError::Component {
                component: "star-structure",
                message,
            })?;
        }
        // MESA sets `cgrav` after the microphysics of each update of the
        // variables outside the solver (`hydro_vars.f90:525`).
        self.cgrav = match &self.cgrav_rule {
            None => Vec::new(),
            Some(rule) => rule.profile(state, &derived.eos.ln_p.val).map_err(
                |message| EngineError::Component {
                    component: "star-structure",
                    message,
                },
            )?,
        };
        self.prepare_excess(state, derived);
        self.starspot_pb_i = None;
        if let Some(sp) = self.starspots {
            if !self.doing_relax && !self.first_model_of_run {
                let ns = state.x.n_species();
                let xa0: Vec<f64> =
                    (0..ns).map(|i| state.x.get(i, 0)).collect();
                let rho0 = spyres_math::exp(state.ln_rho[0]);
                let mu0 = match self.eos.fast() {
                    Some(fast) => fast
                        .eval_zone(state.ln_rho[0], state.ln_t[0], &xa0, 0)
                        .map(|z| z.res[spyres_eos::I_MU])
                        .map_err(|e| EngineError::Component {
                            component: "star-structure",
                            message: format!("starspots EOS mu(0): {e}"),
                        })?,
                    None => {
                        return Err(EngineError::Component {
                            component: "star-structure",
                            message: "starspots needs FastEos for mu(0)"
                                .to_owned(),
                        });
                    }
                };
                if !(mu0.is_finite() && mu0 > 0.0) {
                    return Err(EngineError::Component {
                        component: "star-structure",
                        message: format!(
                            "starspots: invalid EOS mu(0) = {mu0:e}"
                        ),
                    });
                }
                let r0 = spyres_math::exp(state.ln_r[0]);
                self.starspot_pb_i = Some(crate::mlt::starspot_pb_i(
                    rho0,
                    mu0,
                    r0,
                    state.lum[0],
                    sp.xspot,
                ));
            }
        }
        if let Some(h) = &self.tdc_shared {
            h.lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone_from(&self.tdc_start);
        }
        if let Some(h) = &self.u_start_shared {
            let payload = self
                .riemann
                .is_some()
                .then(|| (self.u_start.clone(), self.cs_start.clone()));
            *h.lock().unwrap_or_else(std::sync::PoisonError::into_inner) =
                payload;
        }
        // MESA calls `set_RTI_mixing_info` at the top of `set_mixing_info`,
        // before composition mixing (`mix_info.f90:82-87`). `eta_RTI` does
        // not depend on `dt`, so populate the shared slot here on every
        // `prepare` (including after remesh or retry rollback).
        if let Some(ctl) = self.rti {
            let slot = self.rti_eta_slot.as_ref().ok_or_else(|| {
                EngineError::Component {
                    component: "star-rti",
                    message: "RTI_flag enabled without rti_eta_slot wired"
                        .into(),
                }
            })?;
            let v_arr = state
                .u
                .as_deref()
                .or(state.vel.as_deref())
                .ok_or_else(|| EngineError::Component {
                    component: "star-rti",
                    message:
                        "RTI_flag requires cell (u) or face (vel) velocities"
                            .into(),
                })?;
            if self.cs_start.len() != nz {
                return Err(EngineError::Component {
                    component: "star-rti",
                    message: format!(
                        "RTI_flag requires cs_start length {nz}, got {}",
                        self.cs_start.len()
                    ),
                });
            }
            let alpha0 = crate::rti::load_alpha(state);
            let mix = crate::rti::set_rti_mixing_info(
                state,
                &self.cs_start,
                v_arr,
                &alpha0,
                self.rti_h1_idx,
                0.0,
                (self.rti_mix_factor, self.rti_sig_term_limit),
                &ctl,
            )
            .map_err(|e| EngineError::Component {
                component: "star-rti",
                message: e.to_string(),
            })?;
            *slot
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = mix.eta;
        }
        // `eps_mdot` takes the start state's energy before the adjustment
        // whichever start energy the rows use (`#2398`).
        #[allow(clippy::float_cmp)]
        if self.held_start_energy || self.eps_mdot_factor != 0.0 {
            // Data a cache kept were evaluated at `kept_inputs`, not at the
            // state: carry the energy to the state's `ln rho`, `ln T` to
            // first order with the held derivatives (no evaluation).
            let e = &derived.eos.e;
            self.e_held.clone_from(&e.val);
            for (k, kept) in derived.kept_inputs.iter().enumerate().take(nz) {
                if kept[0].is_finite() && kept[1].is_finite() {
                    self.e_held[k] += e.d_ln_rho[k]
                        * (state.ln_rho[k] - kept[0])
                        + e.d_ln_t[k] * (state.ln_t[k] - kept[1]);
                }
            }
        }
        if self.time_centered_local_work
            || self.total_work.start_share().is_some()
        {
            let ln_p = &derived.eos.ln_p;
            self.p_held.resize(nz, 0.0);
            for k in 0..nz {
                let mut lp = ln_p.val[k];
                if let Some(kept) = derived.kept_inputs.get(k) {
                    if kept[0].is_finite() && kept[1].is_finite() {
                        lp += ln_p.d_ln_rho[k] * (state.ln_rho[k] - kept[0])
                            + ln_p.d_ln_t[k] * (state.ln_t[k] - kept[1]);
                    }
                }
                self.p_held[k] = P::exp(lp);
            }
        } else {
            self.p_held.clear();
        }
        if self.time_scheme == TimeScheme::Bdf2 {
            match self.bdf_history() {
                Ok(h) => {
                    self.bdf_step = Some(h);
                    self.bdf_step_reason = "";
                }
                Err(why) => {
                    self.bdf_step = None;
                    self.bdf_step_reason = why;
                }
            }
        }
        self.bdf_events = Bdf2Events::default();
        let l_max = state.lum.iter().fold(0.0_f64, |a, l| a.max(l.abs()));
        self.l_scale = l_max.max(1e-6 * L_SUN);
        if self.record_budget {
            self.budget.e_grav = grav_energy_cgrav(
                &state.dm,
                &state.ln_r,
                state.inner.m,
                &self.cgrav,
            );
            self.budget.mass = state.dm.iter().sum();
            self.budget.radius = Exact::exp(state.ln_r[0]);
        }
        Ok(())
    }

    /// With velocities, the solved trial's face velocities from MESA's
    /// radius equation, `(r - r0) / dt` with the try's start radii
    /// ([`crate::velocity::eliminated`]); `None` without.
    fn end_velocities(
        &self,
        _start: &State,
        trial: &State,
        ln_r_low: &[f64],
        dt: f64,
    ) -> Result<Option<Vec<f64>>, EngineError> {
        if self.v_start.is_empty() {
            return Ok(None);
        }
        let nz = trial.n_zones();
        if self.r_start.len() != nz {
            return Err(EngineError::Component {
                component: "star-structure",
                message: format!(
                    "start radii for {} faces, the trial has {nz}",
                    self.r_start.len()
                ),
            });
        }
        // The solve's low parts give the change of `ln r` beyond its
        // rounding ([`crate::velocity::from_change`]); without them (no
        // structure solve this try), the radii.
        let exact = ln_r_low.len() == nz && self.ln_r0.len() == nz;
        Ok(Some(
            (0..nz)
                .map(|k| {
                    if self
                        .velocity_bounds
                        .forces_zero_v(self.ln_t_start[k], dt)
                    {
                        return 0.0;
                    }
                    let r0 = self.r_start[k];
                    if exact {
                        let dln = (trial.ln_r[k] - self.ln_r0[k]) + ln_r_low[k];
                        velocity::from_change(Plain::<Exact>::new(dln), r0, dt)
                            .val()
                    } else {
                        let r = Plain::<Exact>::new(Exact::exp(trial.ln_r[k]));
                        velocity::eliminated(r, r0, dt).val()
                    }
                })
                .collect(),
        ))
    }

    /// Under [`MltOption::Tdc`], writes the solved trial's convective
    /// speeds into its [`crate::conv_speed::MLT_VC`] field
    /// ([`StarStructure::tdc_end_speeds`]); nothing under another option.
    fn finish_try(
        &mut self,
        _start: &State,
        trial: &State,
        derived: &Derived,
        _dt: f64,
        fields: &mut OwnedFields<'_>,
    ) -> Result<(), EngineError> {
        if let Some(slot) = &self.sound {
            // MESA's `csound` of the solved model (`micro.f90`), read by
            // the limits after this hook.
            let eos = &derived.eos;
            let cs: Vec<f64> = (0..trial.n_zones())
                .map(|k| {
                    let rho = P::exp(trial.ln_rho[k]);
                    (eos.gamma1.val[k] * P::exp(eos.ln_p.val[k]) / rho).sqrt()
                })
                .collect();
            if let Ok(mut s) = slot.lock() {
                s.cs = cs;
                s.gamma1.clone_from(&eos.gamma1.val);
                s.cs_start.clone_from(&self.cs_start);
            }
        }
        if !matches!(self.conv.option, MltOption::Tdc(_)) {
            return Ok(());
        }
        match self.tdc_end_speeds::<P>(trial, derived)? {
            Some(v) => {
                fields.set(crate::conv_speed::MLT_VC, RemapPolicy::FacePoint, v)
            }
            None => Ok(()),
        }
    }
}

/// The opacity choice of a `T_tau` boundary with its controls, as numbers
/// for a memo key.
fn opacity_key(o: crate::surface::TTauOpacity) -> [f64; 3] {
    use crate::surface::TTauOpacity;
    match o {
        TTauOpacity::Fixed => [0.0; 3],
        TTauOpacity::Iterated { errtol, max_iters } => {
            [1.0, errtol, f64::from(max_iters)]
        }
        TTauOpacity::Varying { errtol, max_steps } => {
            [2.0, errtol, f64::from(max_steps)]
        }
    }
}

#[cfg(test)]
mod energy_form_tests {
    use super::*;

    /// The total-energy form only on a step that gains mass, only in
    /// place of a local form, and only when on.
    #[test]
    fn the_accretion_form_is_total_energy_only_on_a_step_that_gains_mass() {
        use EnergyForm::{EpsGrav, LocalWork, TotalEnergy};
        let f = accretion_form;
        let map = |mdot| MassMap {
            mdot,
            ..MassMap::default()
        };
        let (gain, loss, none) = (map(6.3e16), map(-6.3e16), map(0.0));
        assert_eq!(f(LocalWork, true, Some(&gain)), TotalEnergy);
        assert_eq!(f(EpsGrav, true, Some(&gain)), TotalEnergy);
        assert_eq!(f(TotalEnergy, true, Some(&gain)), TotalEnergy);
        assert_eq!(f(LocalWork, false, Some(&gain)), LocalWork);
        assert_eq!(f(LocalWork, true, None), LocalWork);
        assert_eq!(f(LocalWork, true, Some(&loss)), LocalWork);
        assert_eq!(f(LocalWork, true, Some(&none)), LocalWork);
        // The applied rate decides, so a gain below the rounding of the
        // total mass (here `1e-9 Msun/yr` for `1e-12 s` on `0.96 Msun`)
        // keeps the total-energy form.
        let (m, dm) = (0.96 * 1.988_4e33, 6.3e16 * 1e-12);
        assert_eq!(m + dm, m);
        assert_eq!(f(LocalWork, true, Some(&gain)), TotalEnergy);
    }

    /// [`EnergyForm::EpsGrav`] for an ideal monatomic gas (`c_P = 5/2
    /// k/(mu m_u)`, `grad_ad = 2/5`, `chi_T = chi_rho = 1`) is `-T ds/dt`
    /// with `s = k/(mu m_u) (3/2 ln T - ln rho)` exactly, up to rounding.
    #[test]
    fn the_eps_grav_form_of_an_ideal_gas_is_minus_t_ds_dt() {
        type P = spyres_next_num::Plain<Exact>;
        let k_mu: f64 = 1.380_649e-16 / (0.6 * 1.660_539_066_6e-24);
        let (ln_rho0, ln_t0, dt) = (-2.0, 15.0, 3.0e10);
        for (dlnd, dlnt) in [(1e-3, 4e-4), (-2e-3, 1e-3), (5e-4, -3e-4)] {
            let own = Cell::<P> {
                ln_rho: P::new(ln_rho0 + dlnd),
                ln_t: P::new(ln_t0 + dlnt),
                ln_p: P::new(0.0),
                e: P::new(0.0),
                grad_ad: P::new(0.4),
                cp: P::new(2.5 * k_mu),
                chi_rho: P::new(1.0),
                chi_t: P::new(1.0),
                kap: P::new(0.0),
                eps: P::new(0.0),
                ln_r: P::new(0.0),
                lum: P::new(0.0),
            };
            let got = std_eps_grav(own, ln_rho0, ln_t0, dt).val();
            // The changes as the doubles hold them (the subtractions are
            // exact, Sterbenz).
            let held_t = (ln_t0 + dlnt) - ln_t0;
            let held_rho = (ln_rho0 + dlnd) - ln_rho0;
            let t = Exact::exp(ln_t0 + dlnt);
            let want = -t * k_mu * (1.5 * held_t - held_rho) / dt;
            assert!(
                (got - want).abs() <= 1e-14 * want.abs(),
                "{got:e} vs {want:e}"
            );
        }
    }

    type D5 = Dual<Exact, 5>;

    /// A contracting toy mesh: `n` cells, masses, face `ln r` at the end
    /// and start of a step, end-of-step `ln P`.
    fn toy(n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
        let dm: Vec<f64> = (0..n)
            .map(|k| {
                1e31 * (1.0 + 0.3 * ((k % 3) as f64) - 0.1 * ((k % 5) as f64))
            })
            .collect();
        let m = face_masses(&dm);
        let ln_r0: Vec<f64> = m
            .iter()
            .map(|mk| Exact::ln(7e11 * Exact::pow(mk / m[0], 1.0 / 3.0)))
            .collect();
        let ln_r: Vec<f64> = ln_r0
            .iter()
            .enumerate()
            .map(|(k, v)| v - 0.01 - 1e-4 * ((k % 7) as f64))
            .collect();
        let ln_p: Vec<f64> = (0..n).map(|k| 10.0 + 0.2 * k as f64).collect();
        (dm, ln_r, ln_r0, ln_p)
    }

    #[test]
    fn the_total_energy_terms_telescope_to_the_change_of_potential_energy_plus_the_surface_work(
    ) {
        let n = 40;
        let (dm, ln_r, ln_r0, ln_p) = toy(n);
        let dt = 3e9;
        let r0: Vec<f64> = ln_r0.iter().map(|v| Exact::exp(*v)).collect();
        let rates = total_energy_rates(
            &dm,
            &ln_r,
            &ln_p,
            (&r0, TotalWork::EndPressure, &[]),
            dt,
            None,
            0.0,
        );
        let lhs: f64 = (0..n).map(|k| dm[k] * rates[k]).sum();
        // Potential energy as a state function, MESA's cell form.
        let m = face_masses(&dm);
        let pe = |lr: &[f64]| -> f64 {
            (0..n)
                .map(|k| {
                    let inner = if k + 1 < n {
                        m[k + 1] / Exact::exp(lr[k + 1])
                    } else {
                        0.0
                    };
                    -0.5 * G * dm[k] * (m[k] / Exact::exp(lr[k]) + inner)
                })
                .sum()
        };
        let w0 =
            surface_work(Exact::exp(ln_p[0]), Exact::exp(ln_r[0]), r0[0], dt);
        let rhs = (pe(&ln_r) - pe(&ln_r0)) / dt + w0;
        let scale: f64 = (0..n).map(|k| (dm[k] * rates[k]).abs()).sum::<f64>();
        assert!(
            (lhs - rhs).abs() < 1e-12 * scale,
            "sum {lhs:e} vs dPE/dt + W0 {rhs:e} (scale {scale:e})"
        );
    }

    #[test]
    fn swept_volume_and_time_centred_total_work_telescope_and_each_face_does_its_closed_form(
    ) {
        let n = 40;
        let (dm, ln_r, ln_r0, ln_p) = toy(n);
        let dt = 3e9;
        let r0: Vec<f64> = ln_r0.iter().map(|v| Exact::exp(*v)).collect();
        let p: Vec<f64> = ln_p.iter().map(|v| Exact::exp(*v)).collect();
        let ps: Vec<f64> = p.iter().map(|v| 0.7 * v).collect();
        let m = face_masses(&dm);
        let face_p = |q: &[f64], k: usize| -> f64 {
            if k == 0 {
                q[0]
            } else {
                let alfa = dm[k - 1] / (dm[k - 1] + dm[k]);
                alfa * q[k] + (1.0 - alfa) * q[k - 1]
            }
        };
        let pe_face = |k: usize| -> f64 {
            if k >= n {
                return 0.0;
            }
            let r = Exact::exp(ln_r[k]);
            0.5 * G * m[k] * (r - r0[k]) / (r * r0[k])
        };
        for mode in [
            TotalWork::SweptVolume,
            TotalWork::TimeCentred { theta: 0.5 },
            TotalWork::TimeCentred { theta: 0.6 },
        ] {
            let rates = total_energy_rates(
                &dm,
                &ln_r,
                &ln_p,
                (&r0, mode, &ps),
                dt,
                None,
                0.0,
            );
            // Closed form: the work of face `k` over the step is its end
            // pressure (swept volume) or the mean of its end and start
            // pressures (time-centred) times `4 pi (r^3 - r_start^3) / 3`.
            let work = |k: usize| -> f64 {
                if k >= n {
                    return 0.0;
                }
                let r = Exact::exp(ln_r[k]);
                let pw = match mode {
                    TotalWork::TimeCentred { theta } => {
                        theta * face_p(&p, k) + (1.0 - theta) * face_p(&ps, k)
                    }
                    _ => face_p(&p, k),
                };
                pw * FOUR_PI / 3.0 * (r * r * r - r0[k] * r0[k] * r0[k])
            };
            for k in 0..n {
                let want = (pe_face(k) + pe_face(k + 1)) / dt
                    + (work(k) - work(k + 1)) / (dt * dm[k]);
                let scale =
                    (pe_face(k) / dt).abs() + (work(k) / (dt * dm[k])).abs();
                assert!(
                    (rates[k] - want).abs() <= 1e-10 * scale,
                    "{mode:?} zone {k}: rate {:e} vs closed form {want:e}",
                    rates[k]
                );
            }
            // The faces' work cancels in the sum, leaving the surface's.
            let lhs: f64 = (0..n).map(|k| dm[k] * rates[k]).sum();
            let dpe: f64 =
                (0..n).map(|k| dm[k] * (pe_face(k) + pe_face(k + 1))).sum();
            let w0 = surface_work_with(
                mode,
                (p[0], ps[0]),
                Exact::exp(ln_r[0]),
                r0[0],
                dt,
            );
            let rhs = dpe / dt + w0;
            let scale: f64 =
                (0..n).map(|k| (dm[k] * rates[k]).abs()).sum::<f64>();
            assert!(
                (lhs - rhs).abs() < 1e-12 * scale,
                "{mode:?}: sum {lhs:e} vs dPE/dt + W0 {rhs:e} (scale {scale:e})"
            );
            assert!(
                (w0 - work(0) / dt).abs() <= 1e-12 * w0.abs(),
                "{mode:?}: surface work {w0:e} vs closed form {:e}",
                work(0) / dt
            );
        }
    }

    #[test]
    fn the_total_energy_partials_match_central_differences() {
        let (dm, ln_r, ln_r0, ln_p) = toy(6);
        let m = face_masses(&dm);
        let r0: Vec<f64> = ln_r0.iter().map(|v| Exact::exp(*v)).collect();
        let dt = 3e9;
        // Start pressures for the time-centred work, above the end ones.
        let ps: Vec<f64> = ln_p.iter().map(|v| 1.3 * Exact::exp(*v)).collect();
        // Interior, surface and centre zones; end-pressure and time-centred
        // work.
        for (k, work) in [2usize, 0, 5].into_iter().flat_map(|k| {
            [
                TotalWork::EndPressure,
                TotalWork::SweptVolume,
                TotalWork::TimeCentred { theta: 0.5 },
                TotalWork::TimeCentred { theta: 0.6 },
            ]
            .map(|w| (k, w))
        }) {
            let t =
                total_zone(k, &dm, (&m, 0.0, &[]), (&r0, work, &ps), dt, None);
            let x = [
                if k > 0 { ln_p[k - 1] } else { 0.0 },
                ln_p[k],
                ln_r[k],
                if k + 1 < 6 { ln_p[k + 1] } else { 0.0 },
                if k + 1 < 6 { ln_r[k + 1] } else { 0.0 },
            ];
            let f = |x: [f64; 5]| -> f64 {
                total_energy_terms::<Plain<Exact>>(
                    &t,
                    (k > 0).then(|| Plain::new(x[0])),
                    Plain::new(x[1]),
                    Plain::new(x[2]),
                    (k + 1 < 6).then(|| (Plain::new(x[3]), Plain::new(x[4]))),
                    (None, None),
                )
                .val()
            };
            let d = total_energy_terms::<D5>(
                &t,
                (k > 0).then(|| D5::var(x[0], 0)),
                D5::var(x[1], 1),
                D5::var(x[2], 2),
                (k + 1 < 6).then(|| (D5::var(x[3], 3), D5::var(x[4], 4))),
                (None, None),
            );
            for i in 0..5 {
                let h = 1e-6;
                let (mut a, mut b) = (x, x);
                a[i] += h;
                b[i] -= h;
                let fd = (f(a) - f(b)) / (2.0 * h);
                let s = d.d[i].abs().max(fd.abs()).max(1e-30 * f(x).abs());
                assert!(
                    (d.d[i] - fd).abs() <= 1e-6 * s,
                    "zone {k} variable {i} ({work:?}): dual {:e} fd {fd:e}",
                    d.d[i]
                );
            }
        }
    }

    /// BDF2 constants for the toy: weights of `omega = 0.8`, a held
    /// energy change per cell and previous radii outside the start radii.
    fn toy_bdf(dm: &[f64], r0: &[f64]) -> Bdf2Terms {
        let (a, b) = bdf2_weights(0.8);
        let mut de = vec![1e12; dm.len()];
        let mut f = 1.0;
        for v in &mut de {
            *v *= f;
            f += 0.1;
        }
        let steps = [0.0, 1e-4, 2e-4];
        Bdf2Terms {
            a,
            b,
            de,
            r_prev: r0
                .iter()
                .enumerate()
                .map(|(k, r)| r * (1.0 + 0.008 + steps[k % 3]))
                .collect(),
        }
    }

    #[test]
    fn the_bdf2_total_energy_terms_telescope_to_the_weighted_changes_of_potential_energy_plus_the_surface_work(
    ) {
        let n = 40;
        let (dm, ln_r, ln_r0, ln_p) = toy(n);
        let dt = 3e9;
        let r0: Vec<f64> = ln_r0.iter().map(|v| Exact::exp(*v)).collect();
        let t = toy_bdf(&dm, &r0);
        let rates = total_energy_rates(
            &dm,
            &ln_r,
            &ln_p,
            (&r0, TotalWork::EndPressure, &[]),
            dt,
            Some(&t),
            0.0,
        );
        let lhs: f64 = (0..n).map(|k| dm[k] * rates[k]).sum();
        let m = face_masses(&dm);
        let pe = |r: &[f64]| -> f64 {
            (0..n)
                .map(|k| {
                    let inner =
                        if k + 1 < n { m[k + 1] / r[k + 1] } else { 0.0 };
                    -0.5 * G * dm[k] * (m[k] / r[k] + inner)
                })
                .sum()
        };
        let r: Vec<f64> = ln_r.iter().map(|v| Exact::exp(*v)).collect();
        let w0 = surface_work_bdf2(
            Exact::exp(ln_p[0]),
            r[0],
            r0[0],
            dt,
            (t.a, t.b, t.r_prev[0]),
        );
        let rhs = (t.a * (pe(&r) - pe(&r0)) - t.b * (pe(&r0) - pe(&t.r_prev)))
            / dt
            + w0;
        let scale: f64 = (0..n).map(|k| (dm[k] * rates[k]).abs()).sum::<f64>();
        assert!(
            (lhs - rhs).abs() < 1e-12 * scale,
            "sum {lhs:e} vs weighted dPE/dt + W0 {rhs:e} (scale {scale:e})"
        );
        // The held change is the internal plus potential energy change of
        // the previous step on these cells.
        let held = t.held_change(&dm, &r0, 0.0);
        let want: f64 = (0..n).map(|k| dm[k] * t.de[k]).sum::<f64>() + pe(&r0)
            - pe(&t.r_prev);
        assert!(
            (held - want).abs() < 1e-12 * want.abs(),
            "held {held:e} vs {want:e}"
        );
    }

    #[test]
    fn the_bdf2_total_energy_partials_match_central_differences() {
        let (dm, ln_r, ln_r0, ln_p) = toy(6);
        let m = face_masses(&dm);
        let r0: Vec<f64> = ln_r0.iter().map(|v| Exact::exp(*v)).collect();
        let bdf = toy_bdf(&dm, &r0);
        let dt = 3e9;
        for k in [2usize, 0, 5] {
            let t = total_zone(
                k,
                &dm,
                (&m, 0.0, &[]),
                (&r0, TotalWork::EndPressure, &[]),
                dt,
                Some(&bdf),
            );
            let x = [
                if k > 0 { ln_p[k - 1] } else { 0.0 },
                ln_p[k],
                ln_r[k],
                if k + 1 < 6 { ln_p[k + 1] } else { 0.0 },
                if k + 1 < 6 { ln_r[k + 1] } else { 0.0 },
            ];
            let f = |x: [f64; 5]| -> f64 {
                total_energy_terms::<Plain<Exact>>(
                    &t,
                    (k > 0).then(|| Plain::new(x[0])),
                    Plain::new(x[1]),
                    Plain::new(x[2]),
                    (k + 1 < 6).then(|| (Plain::new(x[3]), Plain::new(x[4]))),
                    (None, None),
                )
                .val()
            };
            let d = total_energy_terms::<D5>(
                &t,
                (k > 0).then(|| D5::var(x[0], 0)),
                D5::var(x[1], 1),
                D5::var(x[2], 2),
                (k + 1 < 6).then(|| (D5::var(x[3], 3), D5::var(x[4], 4))),
                (None, None),
            );
            for i in 0..5 {
                let h = 1e-6;
                let (mut a, mut b) = (x, x);
                a[i] += h;
                b[i] -= h;
                let fd = (f(a) - f(b)) / (2.0 * h);
                let s = d.d[i].abs().max(fd.abs()).max(1e-30 * f(x).abs());
                assert!(
                    (d.d[i] - fd).abs() <= 1e-6 * s,
                    "zone {k} variable {i}: dual {:e} fd {fd:e}",
                    d.d[i]
                );
            }
        }
    }

    #[test]
    fn the_bdf2_difference_is_exact_for_quadratics_on_uneven_steps() {
        // y = c0 + c1 t + c2 t^2 at t_{n-1} = 0, t_n = h0, t_{n+1} = h0 + h:
        // the BDF2 difference is y'(t_{n+1}) to round-off for any ratio.
        let (c0, c1, c2) = (3.0, -1.7, 0.45);
        let y = |t: f64| c0 + c1 * t + c2 * t * t;
        for (h0, h) in [(1.0, 1.0), (1.0, 1.5), (2.0, 0.7), (0.3, 0.33)] {
            let (a, b) = bdf2_weights(h / h0);
            let t1 = h0 + h;
            let d = (a * (y(t1) - y(h0)) - b * (y(h0) - y(0.0))) / h;
            let want = c1 + 2.0 * c2 * t1;
            assert!(
                (d - want).abs() < 1e-13 * want.abs().max(1.0),
                "steps {h0} {h}: {d} vs {want}"
            );
        }
        assert_eq!(bdf2_weights(0.0), (1.0, 0.0), "omega 0 is backward Euler");
    }

    #[test]
    fn the_conservative_remap_keeps_the_integral_splits_copy_and_merges_average(
    ) {
        let dm_old = [2.0, 1.0, 3.0, 0.5, 1.5];
        let q = [1.0, -2.0, 4.0, 7.0, 0.25];
        let m_old = face_masses(&dm_old);
        // Cell 1 split in halves, cells 3 and 4 merged.
        let dm_new = [2.0, 0.5, 0.5, 3.0, 2.0];
        let m_new = face_masses(&dm_new);
        let got = remap_conserved(&m_old, &q, &m_new);
        let total = |dm: &[f64], q: &[f64]| -> f64 {
            dm.iter().zip(q).map(|(a, b)| a * b).sum()
        };
        let (t0, t1) = (total(&dm_old, &q), total(&dm_new, &got));
        assert!((t0 - t1).abs() < 1e-14 * t0.abs(), "{t0} vs {t1}");
        assert_eq!(got[0], q[0]);
        assert_eq!(got[1], q[1]);
        assert_eq!(got[2], q[1]);
        assert_eq!(got[3], q[2]);
        let merged = (0.5 * 7.0 + 1.5 * 0.25) / 2.0;
        assert!((got[4] - merged).abs() < 1e-15, "{} vs {merged}", got[4]);
        // A mesh shifted against the old one (no shared faces) still
        // conserves the integral.
        let dm_shift = [1.3, 2.2, 0.9, 2.6, 1.0];
        let m_shift = face_masses(&dm_shift);
        let g = remap_conserved(&m_old, &q, &m_shift);
        let t2 = total(&dm_shift, &g);
        assert!((t0 - t2).abs() < 1e-14 * t0.abs(), "{t0} vs {t2}");
    }

    #[test]
    fn the_start_radii_are_the_start_states_own_when_the_masses_agree_and_interpolate_in_r_cubed_when_not(
    ) {
        let (dm, _, ln_r0, _) = toy(10);
        let m = face_masses(&dm);
        let r0: Vec<f64> = ln_r0.iter().map(|v| Exact::exp(*v)).collect();
        assert_eq!(start_radii(&m, &m, &ln_r0), r0);
        // A face halfway (in mass) between faces 3 and 4: r^3 midway.
        let mid = 0.5 * (m[3] + m[4]);
        let got = start_radii(&[mid], &m, &ln_r0)[0];
        let cube = |r: f64| r * r * r;
        let want = Exact::pow(0.5 * (cube(r0[3]) + cube(r0[4])), 1.0 / 3.0);
        assert!((got / want - 1.0).abs() < 1e-14, "{got} vs {want}");
    }
}

#[cfg(test)]
mod t_gradient_tests {
    use super::*;

    type D4 = Dual<Exact, 4>;

    /// The row on a layer with an exact constant gradient, `ln T = g ln P`,
    /// in hydrostatic equilibrium across the face (`dP_hse = P_own -
    /// P_out`), with face values weighted as MESA's (`alfa` on the inner
    /// cell): returns (row, the `ln T`-difference form).
    fn layer<R: Real>(x: R, g: f64, alfa: f64) -> (R, R) {
        let c = R::cst;
        let (p_out, p_own) = ((c(0.0) - x).exp(), c(1.0));
        let (t_out, t_own) = ((c(0.0) - c(g) * x).exp(), c(1.0));
        let p_face = c(alfa) * p_own + c(1.0 - alfa) * p_out;
        let t_face = c(alfa) * t_own + c(1.0 - alfa) * t_out;
        let dlnp = (p_own - p_out) / p_face;
        let row = t_gradient_row(t_out, t_own, t_face, c(g), dlnp);
        let ln_form = t_out.ln() - t_own.ln() + c(g) * dlnp;
        (row, ln_form)
    }

    #[test]
    fn the_temperature_gradient_row_is_mesas_temperature_difference_over_the_face_temperature(
    ) {
        // Values of the exact layer: d ln P = 0.1, g = 0.4.
        for (alfa, want) in [
            (0.6, -2.640_311_370_016_787_4e-4),
            (0.5, -2.796_755_355_789_770_6e-5),
        ] {
            let (row, _) = layer::<Plain<Exact>>(Plain::new(0.1), 0.4, alfa);
            let got = row.val();
            assert!(
                (got - want).abs() <= 1e-12 * want.abs(),
                "alfa {alfa}: row {got:e}, closed form {want:e}"
            );
        }
    }

    #[test]
    fn the_temperature_gradient_row_errs_less_than_the_ln_t_difference_on_an_exact_layer_for_even_and_uneven_cells(
    ) {
        for x in [0.02, 0.05, 0.1, 0.3] {
            for g in [0.1, 0.25, 0.4, 0.8] {
                for alfa in [0.3, 0.4, 0.5, 0.6, 0.7] {
                    let (row, ln_form) =
                        layer::<Plain<Exact>>(Plain::new(x), g, alfa);
                    assert!(
                        row.val().abs() < ln_form.val().abs(),
                        "x {x} g {g} alfa {alfa}: row {:e}, ln form {:e}",
                        row.val(),
                        ln_form.val()
                    );
                }
            }
        }
    }

    #[test]
    fn the_temperature_gradient_partials_match_central_differences() {
        // Unknowns: ln T_out, ln T_own, ln P_out, ln P_own; uneven cells.
        let (dm_out, dm) = (3e30, 5e30);
        let alfa = dm_out / (dm_out + dm);
        let (grad_t, dp_hse) = (0.31, 2.1e15);
        let x0 = [15.2, 15.27, 37.9, 38.05];
        let row = |lt_out: D4, lt_own: D4, lp_out: D4, lp_own: D4| -> D4 {
            let c = D4::cst;
            let (t_out, t_own) = (lt_out.exp(), lt_own.exp());
            let t_face = c(alfa) * t_own + c(1.0 - alfa) * t_out;
            let p_face = c(alfa) * lp_own.exp() + c(1.0 - alfa) * lp_out.exp();
            t_gradient_row(t_out, t_own, t_face, c(grad_t), c(dp_hse) / p_face)
        };
        let at = |x: [f64; 4]| -> D4 {
            row(
                D4::var(x[0], 0),
                D4::var(x[1], 1),
                D4::var(x[2], 2),
                D4::var(x[3], 3),
            )
        };
        let r = at(x0);
        for i in 0..4 {
            let h = 1e-6;
            let (mut xp, mut xm) = (x0, x0);
            xp[i] += h;
            xm[i] -= h;
            let fd = (at(xp).v - at(xm).v) / (2.0 * h);
            assert!(
                (r.d[i] - fd).abs() <= 1e-7 * fd.abs().max(1e-3),
                "partial {i}: dual {:e}, difference {fd:e}",
                r.d[i]
            );
        }
    }

    #[test]
    fn time_centered_local_work_derivatives_match_central_fd() {
        // Degenerate WD-like state with an ideal+electron-like EOS surrogate
        // depending on (ln_rho, ln_T, xa) to check exact partials and both
        // include_composition_in_eps_grav modes.
        let (ln_rho0, ln_t0, xa0): (f64, f64, f64) = (13.8, 16.1, 0.5);
        let rho_start = (ln_rho0 - 0.08).exp();
        let p_start = 1.15e22;
        let dt = 3.15576e9;

        let eos = |lnd: D4, lnt: D4, xa: D4| -> (D4, D4) {
            let c = D4::cst;
            // Smooth EOS with strong degeneracy + composition dependence.
            let mu_inv = c(0.5) + c(0.5) * xa;
            let p = c(1.0e13) * (lnd * c(5.0 / 3.0)).exp() * mu_inv
                + c(8.0e7) * lnd.exp() * lnt.exp() * mu_inv;
            let e = c(1.5e13) * (lnd * c(2.0 / 3.0)).exp() * mu_inv
                + c(1.2e8) * lnt.exp() * mu_inv;
            (e, p)
        };
        let eval_at =
            |x: [f64; 3], p0: Option<f64>, include_comp: bool| -> D4 {
                let lnd = D4::var(x[0], 0);
                let lnt = D4::var(x[1], 1);
                let xa = D4::var(x[2], 2);
                let (e, p) = eos(lnd, lnt, xa);
                let e_start = if include_comp {
                    eos(
                        D4::cst(ln_rho0 - 0.08),
                        D4::cst(ln_t0 + 0.05),
                        D4::cst(xa0),
                    )
                    .0
                    .v
                } else {
                    eos(D4::cst(ln_rho0 - 0.08), D4::cst(ln_t0 + 0.05), xa).0.v
                };
                local_work_eps_grav(e, e_start, lnd.exp(), rho_start, p, p0, dt)
            };

        let x0 = [ln_rho0, ln_t0, xa0];
        for include_comp in [true, false] {
            for p0 in [None, Some(p_start)] {
                let r = eval_at(x0, p0, include_comp);
                for i in 0..3 {
                    let h = 1e-6;
                    let (mut xp, mut xm) = (x0, x0);
                    xp[i] += h;
                    xm[i] -= h;
                    let fd = (eval_at(xp, p0, include_comp).v
                        - eval_at(xm, p0, include_comp).v)
                        / (2.0 * h);
                    // When include_comp=false, e_start shifts with xa; the
                    // structure solve holds xa fixed so only i in {0, 1} enter
                    // the Newton Jacobian.
                    if !include_comp && i == 2 {
                        assert!(r.d[2].is_finite() && fd.is_finite());
                        continue;
                    }
                    let rel = (r.d[i] - fd).abs() / fd.abs().max(1.0);
                    assert!(
                        rel <= 1e-8,
                        "include_comp={include_comp} p0={p0:?} i={i}: \
                         dual={:e} fd={fd:e} rel={rel:e}",
                        r.d[i]
                    );
                }
            }
        }
        // Time-centred work equals midpoint between backward-Euler P and P0.
        let (e, p) = eos(D4::cst(ln_rho0), D4::cst(ln_t0), D4::cst(xa0));
        let e_start =
            eos(D4::cst(ln_rho0 - 0.08), D4::cst(ln_t0 + 0.05), D4::cst(xa0))
                .0
                .v;
        let rho = ln_rho0.exp();
        let eps_be = local_work_eps_grav(
            e,
            e_start,
            D4::cst(rho),
            rho_start,
            p,
            None,
            dt,
        )
        .v;
        let eps_tc = local_work_eps_grav(
            e,
            e_start,
            D4::cst(rho),
            rho_start,
            p,
            Some(p_start),
            dt,
        )
        .v;
        let eps_p0 = local_work_eps_grav(
            e,
            e_start,
            D4::cst(rho),
            rho_start,
            D4::cst(p_start),
            None,
            dt,
        )
        .v;
        let mid = 0.5 * (eps_be + eps_p0);
        assert!(
            (eps_tc - mid).abs() <= 1e-14 * mid.abs().max(1.0),
            "tc={eps_tc:e} mid={mid:e}"
        );
    }
}

#[cfg(test)]
mod eps_mdot_corrector_tests {
    use std::sync::Arc;

    use spyres_next_engine::assembly::RowContributor;
    use spyres_next_engine::mesh::{MassRate, Mesh};
    use spyres_next_engine::products::StepProducts;
    use spyres_next_engine::Component;
    use spyres_next_num::{CostCounters, Exact};
    use spyres_next_toy::model::zams_model;
    use spyres_next_toy::recipe::ToyConfig;

    use super::{EnergyForm, Physics, StarStructure};
    use crate::consts::{M_SUN, YEAR};
    use crate::run::Micro;
    use crate::wind_mesh::{WindMassRule, WindMesh};
    use crate::StarConfig;

    fn bits_eq(a: &[f64], b: &[f64], name: &str) {
        assert_eq!(a.len(), b.len(), "{name} len mismatch");
        for (k, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            assert_eq!(x.to_bits(), y.to_bits(), "{name}[{k}] mismatch");
        }
    }

    #[test]
    fn eps_mdot_updates_cgrav_before_after_profile_and_const_g_is_bit_identical(
    ) {
        use crate::cgrav::Cgrav;
        use crate::consts::G;

        let dt = 1.0e-4 * YEAR;
        let mdot = -1.0e-6 * M_SUN / YEAR;
        let toy = ToyConfig::baseline(1.0).with_resolution(2.0, 1.0);
        let mut start = zams_model::<Exact>(&toy).expect("toy model").state;
        start.dt = dt;
        let nz = start.n_zones();

        let run_case = |cgrav: Option<Cgrav>| {
            let mut cfg = StarConfig::new("basic.net", 0.02, 2.0);
            cfg.external_mass_change = true;
            cfg.wind_mass_rule = WindMassRule::MesaThreeRegion;
            cfg.energy_form = EnergyForm::LocalWork;
            cfg.time_centered_local_work = true;
            cfg.eps_mdot_factor = 1.0;
            cfg.cgrav.clone_from(&cgrav);
            let micro = Micro::new(&cfg).expect("microphysics");
            let (derived, _) = micro.evaluate(&start).expect("eval start");
            let comps = cfg.components(
                micro.eos.clone(),
                micro.kap.clone(),
                Arc::clone(&micro.net),
            );
            let mut phys = comps.physics;
            phys.cgrav_rule = cgrav;
            let adj_slot =
                phys.adjust_record.clone().expect("adjust_record slot");
            let mut work = CostCounters::default();
            <StarStructure as Physics<Exact>>::prepare(
                &mut phys, &start, &derived, &mut work,
            )
            .expect("prepare");
            let mut wm = WindMesh::new(false)
                .with_rule(WindMassRule::MesaThreeRegion)
                .with_adjust_record(Some(adj_slot));
            let mut trial = start.clone();
            let rate = MassRate {
                mdot,
                accreted_x: Vec::new(),
                accreted_j: 0.0,
            };
            <WindMesh as Mesh<Exact>>::change_mass(
                &mut wm,
                &mut trial,
                mdot * dt,
                &rate,
                &mut work,
            )
            .expect("change_mass");
            let products = StepProducts {
                mass_map: <WindMesh as Mesh<Exact>>::take_mass_map(&mut wm),
                ..StepProducts::default()
            };
            <StarStructure as RowContributor<Exact>>::prepare_structure(
                &mut phys, &start, &trial, &products, dt, &mut work,
            )
            .expect("prepare_structure");
            phys
        };

        // Constant-G rule must match no-rule bit for bit.
        let p_none = run_case(None);
        let p_const = run_case(Some(Cgrav::new(Arc::new(move |v| {
            Ok(vec![G; v.m.len()])
        }))));
        bits_eq(&p_const.eps_mdot, &p_none.eps_mdot, "eps_mdot const G");
        bits_eq(&p_const.e_start, &p_none.e_start, "e_start const G");
        bits_eq(&p_const.r_start, &p_none.r_start, "r_start const G");
        bits_eq(&p_const.rho_start, &p_none.rho_start, "rho_start const G");
        bits_eq(&p_const.p_start, &p_none.p_start, "p_start const G");

        // The field grows from G to 1.25 G when the mass differs from the one
        // the rule was first called with, the start state in `prepare`. With
        // the update after `total_energy_profile_after`, that profile would
        // read G and eps_mdot would equal p_none.
        let first_m = std::sync::OnceLock::new();
        let p_shift = run_case(Some(Cgrav::new(Arc::new(move |v| {
            let m0: f64 = *first_m.get_or_init(|| v.m[0]);
            let changed = (v.m[0] - m0).abs() > 1.0e-12 * m0;
            let g = if changed { 1.25 * G } else { G };
            Ok(vec![g; v.m.len()])
        }))));
        let max_diff = p_shift
            .eps_mdot
            .iter()
            .zip(&p_none.eps_mdot)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert_eq!(p_shift.cgrav.len(), nz);
        assert!(
            (p_shift.cgrav[0] - 1.25 * G).abs() == 0.0,
            "cgrav must update on post-adjust state"
        );
        assert!(
            max_diff > 1.0e9,
            "total_energy_profile_after must read updated cgrav (max_diff={max_diff:e})"
        );
    }

    #[test]
    fn corrector_pass_reuses_try_eps_mdot_and_clears_on_reject_and_accept() {
        let dt = 1.0e-4 * YEAR;
        let mut cfg = StarConfig::new("basic.net", 0.02, 2.0);
        cfg.external_mass_change = true;
        cfg.wind_mass_rule = WindMassRule::MesaThreeRegion;
        cfg.energy_form = EnergyForm::LocalWork;
        cfg.time_centered_local_work = true;
        cfg.eps_mdot_factor = 1.0;

        let micro = Micro::new(&cfg).expect("microphysics");
        let toy = ToyConfig::baseline(1.0).with_resolution(2.0, 1.0);
        let mut start = zams_model::<Exact>(&toy).expect("toy model").state;
        start.dt = dt;
        let (derived, _) = micro.evaluate(&start).expect("eval start");
        let comps = cfg.components(
            micro.eos.clone(),
            micro.kap.clone(),
            Arc::clone(&micro.net),
        );
        let mut phys = comps.physics;
        let adj_slot = phys.adjust_record.clone().expect("adjust_record slot");
        let eps_slot = phys.eps_mdot_out.clone().expect("eps_mdot_out slot");
        let mut work = CostCounters::default();
        <StarStructure as Physics<Exact>>::prepare(
            &mut phys, &start, &derived, &mut work,
        )
        .expect("prepare");

        let mdot = -1.0e-12 * M_SUN / YEAR;
        let mut wm = WindMesh::new(false)
            .with_rule(WindMassRule::MesaThreeRegion)
            .with_adjust_record(Some(Arc::clone(&adj_slot)));
        let run_adjust = |wm: &mut WindMesh, work: &mut CostCounters| {
            let mut trial = start.clone();
            let rate = MassRate {
                mdot,
                accreted_x: Vec::new(),
                accreted_j: 0.0,
            };
            <WindMesh as Mesh<Exact>>::change_mass(
                wm,
                &mut trial,
                mdot * dt,
                &rate,
                work,
            )
            .expect("change_mass");
            let products = StepProducts {
                mass_map: <WindMesh as Mesh<Exact>>::take_mass_map(wm),
                ..StepProducts::default()
            };
            assert!(products.mass_map.is_some());
            (trial, products)
        };

        // Pass 1 consumes `adjust_record` and populates `try_eps_mdot`.
        let (mut trial, products) = run_adjust(&mut wm, &mut work);
        <StarStructure as RowContributor<Exact>>::prepare_structure(
            &mut phys, &start, &trial, &products, dt, &mut work,
        )
        .expect("pass 1");
        assert!(adj_slot.lock().expect("lock").is_none());
        let pass1_out = eps_slot
            .lock()
            .expect("lock")
            .clone()
            .expect("pass 1 eps_mdot_out");
        let pass1_eps = phys.eps_mdot.clone();
        let pass1_e = phys.e_start.clone();
        let pass1_r = phys.r_start.clone();
        let pass1_rho = phys.rho_start.clone();
        let pass1_p = phys.p_start.clone();

        // Perturb trial as a Pass-1 Newton solve, then run Pass 2.
        for k in 0..trial.n_zones() {
            trial.ln_t[k] += 1.0e-3;
            trial.ln_rho[k] -= 2.0e-3;
            trial.ln_r[k] += 5.0e-4;
            trial.lum[k] *= 1.02;
        }
        <StarStructure as RowContributor<Exact>>::prepare_structure(
            &mut phys, &start, &trial, &products, dt, &mut work,
        )
        .expect("pass 2 must reuse cached try_eps_mdot");
        bits_eq(&phys.eps_mdot, &pass1_eps, "eps_mdot");
        bits_eq(&phys.e_start, &pass1_e, "e_start");
        bits_eq(&phys.r_start, &pass1_r, "r_start");
        bits_eq(&phys.rho_start, &pass1_rho, "rho_start");
        bits_eq(&phys.p_start, &pass1_p, "p_start");
        assert_eq!(
            eps_slot.lock().expect("lock").as_ref(),
            Some(&pass1_out),
            "pass 2 must keep eps_mdot_out intact"
        );

        // After `on_reject`, cache and `eps_mdot_out` are gone.
        phys.on_reject();
        assert!(phys.try_eps_mdot.is_none());
        assert!(phys.eps_mdot.is_empty());
        assert!(eps_slot.lock().expect("lock").is_none());
        let err = <StarStructure as RowContributor<Exact>>::prepare_structure(
            &mut phys, &start, &trial, &products, dt, &mut work,
        )
        .expect_err("must error without record after on_reject");
        assert!(err.to_string().contains("left no record for eps_mdot"));

        // Re-run Pass 1, then verify `on_accept` clears `try_eps_mdot` while
        // preserving `eps_mdot_out` for `run.rs`.
        let (trial2, products2) = run_adjust(&mut wm, &mut work);
        <StarStructure as RowContributor<Exact>>::prepare_structure(
            &mut phys, &start, &trial2, &products2, dt, &mut work,
        )
        .expect("pass 1 again");
        phys.on_accept(&trial2);
        assert!(phys.try_eps_mdot.is_none());
        assert!(eps_slot.lock().expect("lock").is_some());
        let err = <StarStructure as RowContributor<Exact>>::prepare_structure(
            &mut phys, &start, &trial2, &products2, dt, &mut work,
        )
        .expect_err("must error without record after on_accept");
        assert!(err.to_string().contains("left no record for eps_mdot"));
    }

    #[test]
    fn try_mix_heat_survives_clear_eps_mdot_and_records_only_on_accept() {
        let dt = 1.0e-4 * YEAR;
        let mut cfg = StarConfig::new("basic.net", 0.02, 2.0);
        cfg.energy_form = EnergyForm::LocalWork;
        cfg.time_centered_local_work = true;
        cfg.eps_mdot_factor = 0.0;
        cfg.mix_carries_heat = true;

        let micro = Micro::new(&cfg).expect("microphysics");
        let toy = ToyConfig::baseline(1.0).with_resolution(2.0, 1.0);
        let mut start = zams_model::<Exact>(&toy).expect("toy model").state;
        start.dt = dt;
        let nz = start.n_zones();
        let ns = start.x.n_species();
        let (derived, _) = micro.evaluate(&start).expect("eval start");
        let comps = cfg.components(
            micro.eos.clone(),
            micro.kap.clone(),
            Arc::clone(&micro.net),
        );
        let mut phys = comps.physics;
        let mix_slot = phys.mix_flux.clone().expect("mix_flux slot");
        let mut work = CostCounters::default();
        <StarStructure as Physics<Exact>>::prepare(
            &mut phys, &start, &derived, &mut work,
        )
        .expect("prepare");
        assert!(phys.held_start_energy);
        assert!(phys.mix_carries_heat);

        // Two-zone mass-conserving active block anchored to `start`'s
        // composition (note: equal mix of cells 0 and 1 conserves every
        // species exactly when weighted by `dm[0]` and `dm[1]`).
        let mut xb0: Vec<f64> = (0..ns).map(|s| start.x.get(s, 0)).collect();
        let mut xb1: Vec<f64> = (0..ns).map(|s| start.x.get(s, 1)).collect();
        let mut xa0 = xb0.clone();
        let mut xa1 = xb1.clone();
        let dm0 = start.dm[0];
        let dm1 = start.dm[1];
        let dm_tot = dm0 + dm1;
        let max_diff = xb0
            .iter()
            .zip(&xb1)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        if max_diff <= 1.0e-12 {
            xb0[0] = 0.7;
            xb0[1] = 0.3;
            xb1[0] = 0.5;
            xb1[1] = 0.5;
            xa0 = xb0.clone();
            xa1 = xb1.clone();
        }
        for s in 0..ns {
            let x_mix = (dm0 * xb0[s] + dm1 * xb1[s]) / dm_tot;
            xa0[s] = x_mix;
            xa1[s] = x_mix;
        }
        let blocks = crate::mix_heat::MixBlocks {
            nz,
            blocks: vec![crate::mix_heat::MixBlock {
                l: 0,
                r: 1,
                x_before: vec![xb0, xb1],
                x_after: vec![xa0, xa1],
                dx_mix: Vec::new(),
                dx_raw: Vec::new(),
                m_coupled: Vec::new(),
                gross_flow: Vec::new(),
            }],
        };
        *mix_slot.lock().expect("lock") = Some(blocks);

        // Pass 1 populates `try_mix_heat` (cached `FaceMixFlows`).
        let _ = crate::mix_heat::take_mix_heat_summary();
        let products = StepProducts::default();
        let trial = start.clone();
        <StarStructure as RowContributor<Exact>>::prepare_structure(
            &mut phys, &start, &trial, &products, dt, &mut work,
        )
        .expect("pass 1");
        assert!(phys.try_mix_heat.is_some());
        let pass1_flows =
            phys.try_mix_heat.as_ref().expect("cached").flows.clone();
        assert_eq!(pass1_flows.block_stats.active_blocks, 1);

        // Pass 2 calls `clear_eps_mdot()` (since `eps_mdot_factor == 0.0` and
        // `mass_map` is `None`); `try_mix_heat` MUST survive and be reused
        // without recording into the run-level summary.
        <StarStructure as RowContributor<Exact>>::prepare_structure(
            &mut phys, &start, &trial, &products, dt, &mut work,
        )
        .expect("pass 2");
        assert!(phys.try_mix_heat.is_some());
        assert_eq!(
            phys.try_mix_heat.as_ref().expect("cached").flows,
            pass1_flows
        );
        let mid_summary = crate::mix_heat::take_mix_heat_summary();
        assert_eq!(
            mid_summary.active_steps, 0,
            "prepare_structure/clear_eps_mdot must not record summary"
        );
        assert_eq!(
            mid_summary.cache_hits, 1,
            "pass 2 must hit try_mix_heat cache once"
        );

        // `on_reject` must clear `try_mix_heat` WITHOUT recording summary.
        phys.on_reject();
        assert!(phys.try_mix_heat.is_none());
        let rej_summary = crate::mix_heat::take_mix_heat_summary();
        assert_eq!(
            rej_summary.active_steps, 0,
            "on_reject must not record mix_heat summary"
        );

        // Re-populate on a fresh try, run `prepare_iterate` so
        // `last_face_eval` is filled, and verify `on_accept` clears it AND
        // records summary exactly once.
        use spyres_next_engine::assembly::AssemblyCtx;
        use spyres_next_engine::extras::NoExtras;
        use spyres_next_engine::physics::declare_hydrostatic;
        use spyres_next_engine::state::LayoutBuilder;
        <StarStructure as RowContributor<Exact>>::prepare_structure(
            &mut phys, &start, &trial, &products, dt, &mut work,
        )
        .expect("pass 1 after reject");
        assert!(phys.try_mix_heat.is_some());
        let mut lb = LayoutBuilder::default();
        declare_hydrostatic(&mut lb).expect("declare_hydrostatic");
        let layout = lb.build(|n| n);
        let low = vec![0.0; layout.n_vars()];
        let stage =
            spyres_next_engine::time::StageCoefficients::backward_euler();
        let ctx = AssemblyCtx {
            layout: &layout,
            zones: 0..nz,
            start: &start,
            trial: &trial,
            low: &low,
            derived: &derived,
            stage: &stage,
            history: &[],
            products: &products,
            dt,
            extras: &NoExtras,
        };
        let mut scratch = super::StructureScratch::default();
        <StarStructure as RowContributor<Exact>>::prepare_iterate(
            &phys,
            &ctx,
            &mut scratch,
            &mut work,
        )
        .expect("prepare_iterate");
        assert_eq!(scratch.mix_heat.len(), nz);
        assert_eq!(scratch.face_slopes.len(), 1);
        phys.on_accept(&trial);
        assert!(phys.try_mix_heat.is_none());
        let acc_summary = crate::mix_heat::take_mix_heat_summary();
        assert_eq!(
            acc_summary.active_steps, 1,
            "on_accept must record mix_heat summary exactly once"
        );
    }

    #[test]
    fn full_star_structure_face_mix_heat_jacobian_matches_fd() {
        let dt = 1.0e-4 * YEAR;
        let mut cfg = StarConfig::new("basic.net", 0.02, 2.0);
        cfg.energy_form = EnergyForm::LocalWork;
        cfg.time_centered_local_work = true;
        cfg.eps_mdot_factor = 0.0;
        cfg.mix_carries_heat = true;

        let micro = Micro::new(&cfg).expect("microphysics");
        let toy = ToyConfig::baseline(1.0).with_resolution(2.0, 1.0);
        let mut start = zams_model::<Exact>(&toy).expect("toy model").state;
        start.dt = dt;
        let nz = start.n_zones();
        let ns = start.x.n_species();
        let (derived0, _) = micro.evaluate(&start).expect("eval start");
        let comps = cfg.components(
            micro.eos.clone(),
            micro.kap.clone(),
            Arc::clone(&micro.net),
        );
        let mut phys = comps.physics;
        let mix_slot = phys.mix_flux.clone().expect("mix_flux slot");
        let mut work = CostCounters::default();
        <StarStructure as Physics<Exact>>::prepare(
            &mut phys, &start, &derived0, &mut work,
        )
        .expect("prepare");

        // Strong mass-conserving exchange between two deep interior cells
        // (`nz - 6` and `nz - 5`, fully ionized) so face `nz - 5`'s enthalpy
        // flux and slopes are cleanly above round-off and FreeEOS ionization
        // spline offsets.
        let k1 = nz - 6;
        let k2 = k1 + 1;
        let mut xb1: Vec<f64> = (0..ns).map(|s| start.x.get(s, k1)).collect();
        let mut xb2: Vec<f64> = (0..ns).map(|s| start.x.get(s, k2)).collect();
        xb1.fill(0.0);
        xb2.fill(0.0);
        xb1[0] = 0.7;
        xb1[2] = 0.3;
        xb2[0] = 0.2;
        xb2[2] = 0.8;
        let dm1 = start.dm[k1];
        let dm2 = start.dm[k2];
        let tot = dm1 + dm2;
        let mut xa = vec![0.0_f64; ns];
        for s in 0..ns {
            xa[s] = (dm1 * xb1[s] + dm2 * xb2[s]) / tot;
        }
        *mix_slot.lock().expect("lock") = Some(crate::mix_heat::MixBlocks {
            nz,
            blocks: vec![crate::mix_heat::MixBlock {
                l: k1,
                r: k2,
                x_before: vec![xb1, xb2],
                x_after: vec![xa.clone(), xa],
                dx_mix: Vec::new(),
                dx_raw: Vec::new(),
                m_coupled: Vec::new(),
                gross_flow: Vec::new(),
            }],
        });

        let products = StepProducts::default();
        let trial = start.clone();
        <StarStructure as RowContributor<Exact>>::prepare_structure(
            &mut phys, &start, &trial, &products, dt, &mut work,
        )
        .expect("prepare_structure");

        use super::{Offsets, StructureScratch, NV};
        use spyres_next_engine::assembly::AssemblyCtx;
        use spyres_next_engine::extras::NoExtras;
        use spyres_next_engine::physics::declare_hydrostatic;
        use spyres_next_engine::state::LayoutBuilder;
        use spyres_next_num::BlockTridiagonal;
        let mut lb = LayoutBuilder::default();
        declare_hydrostatic(&mut lb).expect("declare_hydrostatic");
        let layout = lb.build(|n| n);
        let o = Offsets::of(&layout).expect("offsets");
        let low = vec![0.0; nz * NV];
        let x0 = vec![0.0; nz * NV];
        let mut scratch = StructureScratch::default();
        let mut f0 = vec![0.0; nz * NV];
        let mut jac_on = BlockTridiagonal::zeros(nz, NV);
        let stage =
            spyres_next_engine::time::StageCoefficients::backward_euler();
        let ctx0 = AssemblyCtx {
            layout: &layout,
            zones: 0..nz,
            start: &start,
            trial: &trial,
            low: &low,
            derived: &derived0,
            stage: &stage,
            history: &[],
            products: &products,
            dt,
            extras: &NoExtras,
        };
        <StarStructure as RowContributor<Exact>>::prepare_iterate(
            &phys,
            &ctx0,
            &mut scratch,
            &mut work,
        )
        .expect("prepare_iterate");
        assert_eq!(scratch.face_slopes.len(), 1);
        <StarStructure as RowContributor<Exact>>::residual_and_jacobian(
            &phys,
            &ctx0,
            &x0,
            &mut f0,
            &mut jac_on,
            &mut scratch,
            &mut work,
        )
        .expect("res_jac on");

        // Isolate the pure face-flux contribution to f and jac via FD.
        let sl = scratch.face_slopes[0];
        let flows = phys.try_mix_heat.as_ref().expect("flows").flows.clone();
        let q = 1.0e-3_f64;
        let mut worst_rel = 0.0_f64;
        for (cell, is_rho) in [(k1, true), (k1, false), (k2, true), (k2, false)]
        {
            let mut tp = trial.clone();
            let mut tm = trial.clone();
            if is_rho {
                tp.ln_rho[cell] += q;
                tm.ln_rho[cell] -= q;
            } else {
                tp.ln_t[cell] += q;
                tm.ln_t[cell] -= q;
            }
            let (dp, _) = micro.evaluate(&tp).expect("eval +");
            let (dm_, _) = micro.evaluate(&tm).expect("eval -");
            let (mhp, _, _) = crate::mix_heat::compute_face_mix_heat(
                &phys.eos,
                &flows,
                &dp.eos.ln_p.val,
                &tp.ln_t,
                &tp.ln_rho,
            )
            .expect("mh +");
            let (mhm, _, _) = crate::mix_heat::compute_face_mix_heat(
                &phys.eos,
                &flows,
                &dm_.eos.ln_p.val,
                &tm.ln_t,
                &tm.ln_rho,
            )
            .expect("mh -");
            let mut phys_off = phys.clone();
            phys_off.mix_carries_heat = false;
            let mut sp = StructureScratch::default();
            let mut sm = StructureScratch::default();
            let mut fp_on = vec![0.0; nz * NV];
            let mut fm_on = vec![0.0; nz * NV];
            let mut fp_off = vec![0.0; nz * NV];
            let mut fm_off = vec![0.0; nz * NV];
            let cp = AssemblyCtx {
                layout: &layout,
                zones: 0..nz,
                start: &start,
                trial: &tp,
                low: &low,
                derived: &dp,
                stage: &stage,
                history: &[],
                products: &products,
                dt,
                extras: &NoExtras,
            };
            let cm = AssemblyCtx {
                layout: &layout,
                zones: 0..nz,
                start: &start,
                trial: &tm,
                low: &low,
                derived: &dm_,
                stage: &stage,
                history: &[],
                products: &products,
                dt,
                extras: &NoExtras,
            };
            <StarStructure as RowContributor<Exact>>::prepare_iterate(
                &phys, &cp, &mut sp, &mut work,
            )
            .unwrap();
            <StarStructure as RowContributor<Exact>>::prepare_iterate(
                &phys, &cm, &mut sm, &mut work,
            )
            .unwrap();
            <StarStructure as RowContributor<Exact>>::residual(
                &phys, &cp, &x0, &mut fp_on, &mut sp, &mut work,
            )
            .unwrap();
            <StarStructure as RowContributor<Exact>>::residual(
                &phys, &cm, &x0, &mut fm_on, &mut sm, &mut work,
            )
            .unwrap();
            <StarStructure as RowContributor<Exact>>::prepare_iterate(
                &phys_off, &cp, &mut sp, &mut work,
            )
            .unwrap();
            <StarStructure as RowContributor<Exact>>::prepare_iterate(
                &phys_off, &cm, &mut sm, &mut work,
            )
            .unwrap();
            <StarStructure as RowContributor<Exact>>::residual(
                &phys_off,
                &cp,
                &x0,
                &mut fp_off,
                &mut sp,
                &mut work,
            )
            .unwrap();
            <StarStructure as RowContributor<Exact>>::residual(
                &phys_off,
                &cm,
                &x0,
                &mut fm_off,
                &mut sm,
                &mut work,
            )
            .unwrap();
            let col = if is_rho { o.rho } else { o.t };
            let mut jac_off = BlockTridiagonal::zeros(nz, NV);
            let mut sc_off = StructureScratch::default();
            <StarStructure as RowContributor<Exact>>::prepare_iterate(
                &phys_off,
                &ctx0,
                &mut sc_off,
                &mut work,
            )
            .unwrap();
            <StarStructure as RowContributor<Exact>>::jacobian(
                &phys_off,
                &ctx0,
                &x0,
                &mut jac_off,
                &mut sc_off,
                &mut work,
            )
            .unwrap();
            for row_k in [k1, k2] {
                let fd_diff = ((fp_on[row_k * NV + o.l]
                    - fp_off[row_k * NV + o.l])
                    - (fm_on[row_k * NV + o.l] - fm_off[row_k * NV + o.l]))
                    / (2.0 * q);
                let fd_mh =
                    -(mhp[row_k] - mhm[row_k]) / (2.0 * q * phys.l_scale);
                let an_diff = if row_k == k1 && cell == k1 {
                    jac_on.diag[jac_on.index(k1, o.l, col)]
                        - jac_off.diag[jac_off.index(k1, o.l, col)]
                } else if row_k == k1 && cell == k2 {
                    jac_on.upper[jac_on.index(k1, o.l, col)]
                        - jac_off.upper[jac_off.index(k1, o.l, col)]
                } else if row_k == k2 && cell == k1 {
                    jac_on.lower[jac_on.index(k2, o.l, col)]
                        - jac_off.lower[jac_off.index(k2, o.l, col)]
                } else {
                    jac_on.diag[jac_on.index(k2, o.l, col)]
                        - jac_off.diag[jac_off.index(k2, o.l, col)]
                };
                let scale = fd_mh.abs().max(an_diff.abs()).max(1.0e-30);
                let rel_fd = (an_diff - fd_diff).abs() / scale;
                // Verify exact StarStructure matrix placement & signs (<= 1e-12)
                // directly against `sl = scratch.face_slopes[0]`.
                let omw = 1.0 - sl.w;
                let s_sc = -1.0 / phys.l_scale;
                let expected = match (row_k == k1, cell == k1, is_rho) {
                    (true, true, true) => {
                        s_sc * sl.de_dln_p
                            * sl.w
                            * derived0.eos.ln_p.d_ln_rho[k1]
                    }
                    (true, true, false) => {
                        s_sc * (sl.de_dln_t * sl.w
                            + sl.de_dln_p * sl.w * derived0.eos.ln_p.d_ln_t[k1])
                    }
                    (true, false, true) => {
                        s_sc * sl.de_dln_p
                            * omw
                            * derived0.eos.ln_p.d_ln_rho[k2]
                    }
                    (true, false, false) => {
                        s_sc * (sl.de_dln_t * omw
                            + sl.de_dln_p * omw * derived0.eos.ln_p.d_ln_t[k2])
                    }
                    (false, true, true) => {
                        -s_sc
                            * sl.de_dln_p
                            * sl.w
                            * derived0.eos.ln_p.d_ln_rho[k1]
                    }
                    (false, true, false) => {
                        -s_sc
                            * (sl.de_dln_t * sl.w
                                + sl.de_dln_p
                                    * sl.w
                                    * derived0.eos.ln_p.d_ln_t[k1])
                    }
                    (false, false, true) => {
                        -s_sc
                            * sl.de_dln_p
                            * omw
                            * derived0.eos.ln_p.d_ln_rho[k2]
                    }
                    (false, false, false) => {
                        -s_sc
                            * (sl.de_dln_t * omw
                                + sl.de_dln_p
                                    * omw
                                    * derived0.eos.ln_p.d_ln_t[k2])
                    }
                };
                let rel_wire =
                    (an_diff - expected).abs() / expected.abs().max(1.0e-30);
                assert!(
                    rel_wire <= 1.0e-12,
                    "matrix wiring mismatch row={row_k} cell={cell} is_rho={is_rho}: an={an_diff:e} exp={expected:e} rel={rel_wire:e}"
                );
                // Verify exact StarStructure matrix wiring (<= 1e-12) AND
                // FD agreement (<= 2e-3 on FreeEOS deep interior, where
                // FreeEOS's independent `cp` spline differs from `(dh/dT)_P`
                // by ~1.47e-3; `is_rho` is 4.75e-4 <= 1e-3; exact analytic
                // slopes are verified <= 1e-3 in `mix_heat::tests`).
                let tol = 2.0e-3;
                assert!(
                    rel_fd <= tol,
                    "row={row_k} cell={cell} is_rho={is_rho}: an={an_diff:e} fd={fd_diff:e} rel={rel_fd:e} > {tol:e}"
                );
                worst_rel = worst_rel.max(rel_fd);
                eprintln!(
                    "JAC_FD row={row_k} cell={cell} is_rho={is_rho}: an={an_diff:.6e} fd={fd_diff:.6e} rel={rel_fd:.3e} wire={rel_wire:.2e}"
                );
            }
        }
        let _ = worst_rel;
    }

    #[test]
    fn smooth_ideal_rad_face_mix_heat_jacobian_matches_fd_below_1e6() {
        // Exact smooth ideal gas + radiation EOS (`P = rho R T / mu + a T^4/3`,
        // `e = 1.5 R T / mu + a T^4 / rho`), verifying `#6186` Item 1.(2):
        // analytic face slopes (`dE/dlnT_f`, `dE/dlnP_f`) AND `StarStructure`
        // matrix wiring agree with central FD to < 1e-6 for both ln_rho and
        // ln_T!
        const R_GAS: f64 = 8.314_462_618e7;
        const A_RAD: f64 = 7.565_733_250_033_928e-15;
        use spyres_next_num::MathPolicy;
        let eval_eos =
            |ln_rho: f64, ln_t: f64, mu: f64| -> (f64, f64, f64, f64, f64) {
                let rho = Exact::exp(ln_rho);
                let t = Exact::exp(ln_t);
                let p_gas = rho * R_GAS * t / mu;
                let p_rad = (A_RAD / 3.0) * t * t * t * t;
                let p = p_gas + p_rad;
                let chi_rho = p_gas / p;
                let chi_t = (p_gas + 4.0 * p_rad) / p;
                let e = 1.5 * R_GAS * t / mu + 3.0 * p_rad / rho;
                let h = e + p / rho;
                // Exact (dh/dT)_P = (de/dT)_rho + (dP/dT)_rho / rho * (1 - ...)
                // At fixed P: dlnrho/dlnT = -chi_t / chi_rho.
                let de_dlnt_r = 1.5 * R_GAS * t / mu + 12.0 * p_rad / rho;
                let de_dlnr_t = -3.0 * p_rad / rho;
                let dlnr_dlnt_p = -chi_t / chi_rho;
                let cp = (de_dlnt_r + de_dlnr_t * dlnr_dlnt_p
                    - (p / rho) * dlnr_dlnt_p)
                    / t;
                (p.ln(), chi_rho, chi_t, h, cp)
            };
        let solve_rho = |ln_p_f: f64,
                         ln_t_f: f64,
                         mu: f64,
                         guess: f64|
         -> (f64, f64, f64, f64, f64) {
            let mut lr = guess;
            for _ in 0..50 {
                let (lp, cr, ct, h, cp) = eval_eos(lr, ln_t_f, mu);
                let f = lp - ln_p_f;
                if f.abs() < 1.0e-15 {
                    return (lr, cr, ct, h, cp);
                }
                lr -= f / cr;
            }
            panic!("ideal+rad rho inversion did not converge");
        };
        // Two-species mixture (mu_0 = 1.0, mu_1 = 2.0): X_p, X_m differ by e=1e-5.
        let m_flow = 1.0e28_f64;
        let e_step = 1.0e-5_f64;
        let w = 0.37_f64;
        let omw = 1.0 - w;
        let xf0 = 0.4_f64;
        let inv_mu = |x0: f64| x0 / 1.0 + (1.0 - x0) / 2.0;
        let mu_p = 1.0 / inv_mu((1.0 - e_step) * xf0 + e_step * 1.0);
        let mu_m = 1.0 / inv_mu((1.0 - e_step) * xf0 + e_step * 0.0);
        let mu_cell = [1.0 / inv_mu(0.6), 1.0 / inv_mu(0.2)];
        let ln_t_cell = [19.5_f64, 19.8];
        let ln_r_cell = [12.0_f64, 12.4];
        let l_scale = 1.0e44_f64;
        let eval_flux = |lt: [f64; 2],
                         lr: [f64; 2]|
         -> (f64, f64, f64, [f64; 2], [f64; 2]) {
            let (lp0, cr0, ct0, _, _) = eval_eos(lr[0], lt[0], mu_cell[0]);
            let (lp1, cr1, ct1, _, _) = eval_eos(lr[1], lt[1], mu_cell[1]);
            let ln_t_f = w * lt[0] + omw * lt[1];
            let ln_p_f = w * lp0 + omw * lp1;
            let lr_seed = w * lr[0] + omw * lr[1];
            let (lrp, crp, ctp, hp, cpp) =
                solve_rho(ln_p_f, ln_t_f, mu_p, lr_seed);
            let (lrm, crm, ctm, hm, cpm) =
                solve_rho(ln_p_f, ln_t_f, mu_m, lr_seed);
            let sc = m_flow / e_step;
            let e_k = sc * (hp - hm);
            let de_dln_t = sc * Exact::exp(ln_t_f) * (cpp - cpm);
            let de_dln_p = sc
                * (Exact::exp(ln_p_f - lrp) * (1.0 - ctp / crp)
                    - Exact::exp(ln_p_f - lrm) * (1.0 - ctm / crm));
            (e_k, de_dln_t, de_dln_p, [cr0, cr1], [ct0, ct1])
        };
        let (_, de_dln_t, de_dln_p, cr, ct) = eval_flux(ln_t_cell, ln_r_cell);
        let q = 1.0e-3_f64;
        let s_sc = -1.0 / l_scale;
        let mut worst = 0.0_f64;
        for (cell, is_rho) in
            [(0usize, true), (0, false), (1, true), (1, false)]
        {
            let mut ltp = ln_t_cell;
            let mut ltm = ln_t_cell;
            let mut lrp = ln_r_cell;
            let mut lrm = ln_r_cell;
            if is_rho {
                lrp[cell] += q;
                lrm[cell] -= q;
            } else {
                ltp[cell] += q;
                ltm[cell] -= q;
            }
            let ep = eval_flux(ltp, lrp).0;
            let em = eval_flux(ltm, lrm).0;
            let fd_e = (ep - em) / (2.0 * q);
            let wt = if cell == 0 { w } else { omw };
            let an_e = if is_rho {
                de_dln_p * wt * cr[cell]
            } else {
                de_dln_t * wt + de_dln_p * wt * ct[cell]
            };
            // Check both scaled residual entries (+s_sc on k-1, -s_sc on k)
            let rel = (an_e - fd_e).abs() / fd_e.abs().max(an_e.abs());
            assert!(
                ((s_sc * an_e) - (s_sc * fd_e)).abs()
                    <= 1.0e-6 * (s_sc * fd_e).abs(),
                "cell={cell} is_rho={is_rho}: an={an_e:e} fd={fd_e:e} rel={rel:e}"
            );
            worst = worst.max(rel);
            eprintln!(
                "SMOOTH_GAS cell={cell} is_rho={is_rho}: an={an_e:.8e} fd={fd_e:.8e} rel={rel:.3e}"
            );
        }
        assert!(
            worst < 1.0e-6,
            "smooth ideal+rad worst rel={worst:e} >= 1e-6"
        );
    }

    #[test]
    fn eps_grav_allows_mass_map_without_eps_mdot_and_uses_unremapped_start() {
        use crate::dual::Dual;
        use crate::physics::{std_eps_grav, Cell};
        use spyres_next_num::MathPolicy as _;
        type D5 = Dual<Exact, 5>;

        let dt = 1.0e-4 * YEAR;
        let mut cfg = StarConfig::new("basic.net", 0.02, 2.0);
        cfg.external_mass_change = true;
        cfg.wind_mass_rule = WindMassRule::MesaThreeRegion;
        cfg.energy_form = EnergyForm::EpsGrav;
        cfg.eps_mdot_factor = 0.0;

        let micro = Micro::new(&cfg).expect("microphysics");
        let toy = ToyConfig::baseline(1.0).with_resolution(2.0, 1.0);
        let mut start = zams_model::<Exact>(&toy).expect("toy model").state;
        start.dt = dt;
        let (derived, _) = micro.evaluate(&start).expect("eval start");
        let comps = cfg.components(
            micro.eos.clone(),
            micro.kap.clone(),
            Arc::clone(&micro.net),
        );
        let mut phys = comps.physics;
        let mut work = CostCounters::default();
        <StarStructure as Physics<Exact>>::prepare(
            &mut phys, &start, &derived, &mut work,
        )
        .expect("prepare");

        let mdot = -1.0e-12 * M_SUN / YEAR;
        let mut wm =
            WindMesh::new(false).with_rule(WindMassRule::MesaThreeRegion);
        let mut trial = start.clone();
        let rate = MassRate {
            mdot,
            accreted_x: Vec::new(),
            accreted_j: 0.0,
        };
        <WindMesh as Mesh<Exact>>::change_mass(
            &mut wm,
            &mut trial,
            mdot * dt,
            &rate,
            &mut work,
        )
        .expect("change_mass");
        let products = StepProducts {
            mass_map: <WindMesh as Mesh<Exact>>::take_mass_map(&mut wm),
            ..StepProducts::default()
        };
        assert!(products.mass_map.is_some());

        // `eps_mdot_factor == 0.0` succeeds and leaves start `(ln rho, ln T)`
        // unremapped (matching MESA `xh_start(i_lnd)`/`xh_start(i_lnT)`).
        <StarStructure as RowContributor<Exact>>::prepare_structure(
            &mut phys, &start, &trial, &products, dt, &mut work,
        )
        .expect("eps_grav with mass_map and eps_mdot_factor == 0");
        bits_eq(&phys.ln_rho_start, &start.ln_rho, "ln_rho_start");
        bits_eq(&phys.ln_t_start, &start.ln_t, "ln_t_start");

        // Verify `std_eps_grav` derivatives match `dxh_lnd`/`dxh_lnT`
        // (`auto_diff_support.f90:248-255,350-357`).
        let k_mu: f64 = 1.380_649e-16 / (0.6 * 1.660_539_066_6e-24);
        let (ln_rho0, ln_t0) = (start.ln_rho[0], start.ln_t[0]);
        let (dlnd, dlnt) = (-1.0e-3, 5.0e-4);
        let own = Cell::<D5> {
            ln_rho: D5::var(ln_rho0 + dlnd, 0),
            ln_t: D5::var(ln_t0 + dlnt, 1),
            ln_p: D5::new(0.0, [0.0; 5]),
            e: D5::new(0.0, [0.0; 5]),
            grad_ad: D5::new(0.4, [0.0; 5]),
            cp: D5::new(2.5 * k_mu, [0.0; 5]),
            chi_rho: D5::new(1.0, [0.0; 5]),
            chi_t: D5::new(1.0, [0.0; 5]),
            kap: D5::new(0.0, [0.0; 5]),
            eps: D5::new(0.0, [0.0; 5]),
            ln_r: D5::new(0.0, [0.0; 5]),
            lum: D5::new(0.0, [0.0; 5]),
        };
        let eg = std_eps_grav(own, ln_rho0, ln_t0, dt);
        let t = Exact::exp(ln_t0 + dlnt);
        let want_val = -t
            * k_mu
            * (1.5 * ((ln_t0 + dlnt) - ln_t0) - ((ln_rho0 + dlnd) - ln_rho0))
            / dt;
        assert!(eg.v.is_finite());
        assert!(
            (eg.v - want_val).abs() <= 1.0e-13 * want_val.abs(),
            "val got {:e} want {:e}",
            eg.v,
            want_val
        );
        let want_d_lnd = t * k_mu / dt;
        assert!(
            (eg.d[0] - want_d_lnd).abs() <= 1.0e-13 * want_d_lnd.abs(),
            "d/dlnd got {:e} want {:e}",
            eg.d[0],
            want_d_lnd
        );
        let held_t = (ln_t0 + dlnt) - ln_t0;
        let held_rho = (ln_rho0 + dlnd) - ln_rho0;
        let want_d_lnt = -t * k_mu * (1.5 + (1.5 * held_t - held_rho)) / dt;
        assert!(
            (eg.d[1] - want_d_lnt).abs() <= 1.0e-13 * want_d_lnt.abs(),
            "d/dlnT got {:e} want {:e}",
            eg.d[1],
            want_d_lnt
        );

        // `eps_mdot_factor != 0.0` still refuses cleanly.
        phys.eps_mdot_factor = 1.0;
        let err = <StarStructure as RowContributor<Exact>>::prepare_structure(
            &mut phys, &start, &trial, &products, dt, &mut work,
        )
        .expect_err("eps_grav with eps_mdot_factor != 0 must refuse");
        assert!(err.to_string().contains("eps_mdot_factor != 0"));
    }

    #[test]
    fn mlt_pturb_momentum_and_energy_zero_when_off() {
        use spyres_next_num::{Plain, Real};
        type P = Plain<Exact>;

        let pt_off = crate::mlt::mlt_pturb_face(0.0, 2.0e5, P::new(1.0e-3));
        let dp_off = crate::mlt::mlt_d_pturb_face(
            0.0,
            2.0e5,
            P::new(1.0e-3),
            P::new(2.0e-3),
        );
        assert_eq!(pt_off.val(), 0.0);
        assert_eq!(dp_off.val(), 0.0);

        let p_out = P::new(1.0e6);
        let p_own = P::new(2.0e6);
        let p_face = P::new(1.5e6);
        let dp_hse = P::new(1.0e6);
        let d_pturb = crate::mlt::mlt_d_pturb_face(
            1.0,
            3.0e4,
            P::new(1.0e-3),
            P::new(2.0e-3),
        );
        let base = super::momentum_row_with(p_out, p_own, p_face, dp_hse, None);
        let with = super::momentum_row_with(
            p_out,
            p_own,
            p_face,
            dp_hse + d_pturb,
            None,
        );
        assert!(
            ((with.val() - base.val()) - d_pturb.val() / p_face.val()).abs()
                <= 1.0e-15
        );
    }

    #[test]
    fn include_l_in_correction_limits_false_zeroes_only_lum_weights() {
        use crate::species::StarNetwork;
        use crate::surface::Surface;
        use spyres_next_engine::physics::declare_hydrostatic;
        use spyres_next_engine::state::{LayoutBuilder, StructVar, VarClass};
        use spyres_next_micro::OracleEos;

        let net = Arc::new(StarNetwork::from_name("basic.net").expect("net"));
        let eos = OracleEos::new(
            spyres_next_micro::species_of_net("basic.net")
                .expect("species")
                .into_iter()
                .map(|s| s.chem_id)
                .collect(),
        );
        let conv = crate::mlt::Convection {
            alpha: 2.0,
            criterion: crate::mlt::Criterion::Schwarzschild,
            schwarzschild_small_d_limit: None,
            henyey_y: crate::mlt::HENYEY_Y,
            henyey_nu: crate::mlt::HENYEY_NU,
            option: crate::mlt::MltOption::Henyey,
            zeta_form: crate::mlt::ZetaForm::Identity,
        };
        let mut phys = StarStructure::new(conv, net, eos);
        phys.surface = Surface::ConstantPt {
            ln_p: 20.0,
            ln_t: 15.0,
        };
        assert_eq!(phys.surface.mesa_option(), "other");
        assert!(phys.surface.t_tau().is_none());
        let mut lb = LayoutBuilder::default();
        declare_hydrostatic(&mut lb).expect("declare_hydrostatic");
        let layout = lb.build(|n| n);
        let nb = layout.block_size();
        let x = vec![1.0; 3 * nb];
        let mut w_on = vec![1.0; 3 * nb];
        phys.include_l_in_correction_limits = true;
        <StarStructure as RowContributor<Exact>>::newton_weights(
            &phys, &layout, &x, &mut w_on,
        );
        let mut w_off = vec![1.0; 3 * nb];
        phys.include_l_in_correction_limits = false;
        <StarStructure as RowContributor<Exact>>::newton_weights(
            &phys, &layout, &x, &mut w_off,
        );
        let o_lum = layout.offset(VarClass::Structure(StructVar::Lum)).unwrap();
        for k in 0..3 {
            assert_eq!(w_off[k * nb + o_lum], 0.0);
            for j in 0..nb {
                if j != o_lum {
                    assert_eq!(w_off[k * nb + j], w_on[k * nb + j]);
                }
            }
        }
    }

    #[test]
    fn energy_row_jacobian_plus_rest_matches_central_differences() {
        use crate::compose::Composer;
        use crate::physics::{face_masses, StructureScratch};
        use crate::response::{self, ResponseCorrector};
        use crate::species::{Species, StarNetwork};
        use crate::surface::Surface;
        use spyres_next_engine::assembly::AssemblyCtx;
        use spyres_next_engine::extras::NoExtras;
        use spyres_next_engine::micro::{Field, KapOut, NeuOut};
        use spyres_next_engine::physics::declare_hydrostatic;
        use spyres_next_engine::products::StepProducts;
        use spyres_next_engine::state::{
            Derived, LayoutBuilder, SpeciesMajor, State, StructVar, VarClass,
        };
        use spyres_next_engine::time::StageCoefficients;
        use spyres_next_micro::OracleEos;
        use spyres_next_num::BlockTridiagonal;
        use std::sync::Mutex;

        let nz = 5;
        let dt = 1.0e12;
        let sp = Species::of_net_name("basic.net").expect("basic.net");
        let net = Arc::new(StarNetwork::from_name("basic.net").expect("net"));
        let mut x = SpeciesMajor::zeros(8, nz);
        for k in 0..nz {
            x.set(sp.h1, k, 0.65);
            x.set(sp.he4, k, 0.33);
            x.set(sp.index("c12").expect("c12"), k, 0.005);
            x.set(sp.index("n14").expect("n14"), k, 0.01);
            x.set(sp.index("o16").expect("o16"), k, 0.005);
        }
        let ln_t0: Vec<f64> =
            (0..nz).map(|k| 2.0e7_f64.ln() + 0.02 * k as f64).collect();
        let ln_rho0 = vec![4.5_f64; nz];
        let dm = vec![1.0e32_f64; nz];
        let m_face = face_masses(&dm);
        let ln_r0: Vec<f64> = m_face
            .iter()
            .map(|m| (7.0e10_f64 * (m / m_face[0]).powf(1.0 / 3.0)).ln())
            .collect();
        let lum0 = vec![1.0e36_f64; nz];

        let mut st_burn = State {
            dm: dm.clone(),
            ln_rho: ln_rho0.clone(),
            ln_t: ln_t0.clone(),
            ln_r: ln_r0.clone(),
            lum: lum0.clone(),
            x: x.clone(),
            ..State::default()
        };
        let mut faces = vec![1.0e18_f64; nz + 1];
        faces[0] = 0.0;
        faces[nz] = 0.0;
        let rec = Arc::new(Mutex::new(response::BurnRecord::default()));
        let mut comp = Composer::new(Arc::clone(&net), 1.0e-11);
        comp.burn_row_compose = true;
        comp.burn_row_coupled = true;
        comp.response = Some(ResponseCorrector {
            compose_stop: 1.0e-11,
            ..ResponseCorrector::default()
        });
        comp.burn_record = Some(Arc::clone(&rec));
        comp.solve_n_for_test::<Exact>(
            &mut st_burn,
            &faces,
            dt,
            &mut CostCounters::default(),
        )
        .expect("compose");

        let eos = OracleEos::new(
            spyres_next_micro::species_of_net("basic.net")
                .expect("species")
                .into_iter()
                .map(|s| s.chem_id)
                .collect(),
        );
        let conv = crate::mlt::Convection {
            alpha: 2.0,
            criterion: crate::mlt::Criterion::Schwarzschild,
            schwarzschild_small_d_limit: None,
            henyey_y: crate::mlt::HENYEY_Y,
            henyey_nu: crate::mlt::HENYEY_NU,
            option: crate::mlt::MltOption::Henyey,
            zeta_form: crate::mlt::ZetaForm::Identity,
        };
        let mut lb = LayoutBuilder::default();
        declare_hydrostatic(&mut lb).expect("declare_hydrostatic");
        let layout = lb.build(|n| n);
        let nb = layout.block_size();
        let o_rho = layout
            .offset(VarClass::Structure(StructVar::LnRho))
            .unwrap();
        let o_t = layout.offset(VarClass::Structure(StructVar::LnT)).unwrap();
        let o_l = layout.offset(VarClass::Structure(StructVar::Lum)).unwrap();

        let k_mu: f64 = 1.380_649e-16 / (0.6 * 1.660_539_066_6e-24);
        let ideal_derived = |ln_rho: &[f64], ln_t: &[f64]| -> Derived {
            let mut d = Derived::default();
            d.eos.ln_p = Field {
                val: (0..nz).map(|k| k_mu.ln() + ln_rho[k] + ln_t[k]).collect(),
                d_ln_rho: vec![1.0; nz],
                d_ln_t: vec![1.0; nz],
            };
            d.eos.e = Field {
                val: (0..nz).map(|k| 1.5 * k_mu * ln_t[k].exp()).collect(),
                d_ln_rho: vec![0.0; nz],
                d_ln_t: (0..nz).map(|k| 1.5 * k_mu * ln_t[k].exp()).collect(),
            };
            d.eos.s = Field {
                val: (0..nz)
                    .map(|k| k_mu * (1.5 * ln_t[k] - ln_rho[k]))
                    .collect(),
                d_ln_rho: vec![-k_mu; nz],
                d_ln_t: vec![1.5 * k_mu; nz],
            };
            d.eos.grad_ad = Field {
                val: vec![0.4; nz],
                d_ln_rho: vec![0.0; nz],
                d_ln_t: vec![0.0; nz],
            };
            d.eos.cp = Field {
                val: vec![2.5 * k_mu; nz],
                d_ln_rho: vec![0.0; nz],
                d_ln_t: vec![0.0; nz],
            };
            d.eos.gamma1 = Field {
                val: vec![5.0 / 3.0; nz],
                d_ln_rho: vec![0.0; nz],
                d_ln_t: vec![0.0; nz],
            };
            d.eos.chi_rho = Field {
                val: vec![1.0; nz],
                d_ln_rho: vec![0.0; nz],
                d_ln_t: vec![0.0; nz],
            };
            d.eos.chi_t = Field {
                val: vec![1.0; nz],
                d_ln_rho: vec![0.0; nz],
                d_ln_t: vec![0.0; nz],
            };
            d.eos.delta = Field {
                val: vec![1.0; nz],
                d_ln_rho: vec![0.0; nz],
                d_ln_t: vec![0.0; nz],
            };
            d.kap = KapOut {
                kap: Field {
                    val: vec![1.0; nz],
                    d_ln_rho: vec![0.0; nz],
                    d_ln_t: vec![0.0; nz],
                },
            };
            d.neu = NeuOut {
                eps_neu: Field {
                    val: vec![0.0; nz],
                    d_ln_rho: vec![0.0; nz],
                    d_ln_t: vec![0.0; nz],
                },
            };
            d
        };

        let base_state = State {
            dm: dm.clone(),
            ln_rho: ln_rho0.clone(),
            ln_t: ln_t0.clone(),
            ln_r: ln_r0.clone(),
            lum: lum0.clone(),
            x,
            ..State::default()
        };
        let stage = StageCoefficients::backward_euler();
        let products = StepProducts::default();

        for eps_fac in [1.0, 0.25] {
            let mut phys =
                StarStructure::new(conv, Arc::clone(&net), eos.clone());
            phys.neu_mean = false;
            assert!(
                !<StarStructure as RowContributor<Exact>>::has_jacobian_rest(
                    &phys
                )
            );
            phys.burn_record = Some(Arc::clone(&rec));
            phys.surface = Surface::ConstantPt {
                ln_p: k_mu.ln() + ln_rho0[0] + ln_t0[0],
                ln_t: ln_t0[0],
            };
            phys.energy_form = EnergyForm::EpsGrav;
            phys.eps_nuc_factor = eps_fac;
            phys.l_scale = 1.0e36;
            phys.dt_try = dt;
            phys.m_face = m_face.clone();
            phys.ln_rho_start = ln_rho0.clone();
            phys.ln_t_start = ln_t0.clone();
            phys.rho_start = ln_rho0.iter().map(|v| v.exp()).collect();
            phys.e_start = ln_t0.iter().map(|v| 1.5 * k_mu * v.exp()).collect();
            phys.r_start = ln_r0.iter().map(|v| v.exp()).collect();
            assert!(
                <StarStructure as RowContributor<Exact>>::has_jacobian_rest(
                    &phys
                )
            );

            let fill_scratch = |trial: &State, sc: &mut StructureScratch| {
                sc.net.eps_nuc = Field {
                    val: vec![0.0; nz],
                    d_ln_rho: vec![0.0; nz],
                    d_ln_t: vec![0.0; nz],
                };
                let locked = rec.lock().expect("lock");
                assert!(response::structure_eps(
                    &locked,
                    &trial.ln_rho,
                    &trial.ln_t,
                    &mut sc.net.eps_nuc.val,
                    &mut sc.net.eps_nuc.d_ln_rho,
                    &mut sc.net.eps_nuc.d_ln_t,
                ));
                if eps_fac != 1.0 {
                    for val in sc
                        .net
                        .eps_nuc
                        .val
                        .iter_mut()
                        .chain(&mut sc.net.eps_nuc.d_ln_rho)
                        .chain(&mut sc.net.eps_nuc.d_ln_t)
                    {
                        *val *= eps_fac;
                    }
                }
            };

            let derived0 = ideal_derived(&base_state.ln_rho, &base_state.ln_t);
            let mut scratch = StructureScratch::default();
            fill_scratch(&base_state, &mut scratch);
            let mut jac = BlockTridiagonal::zeros(nz, nb);
            let ctx = AssemblyCtx {
                layout: &layout,
                start: &base_state,
                trial: &base_state,
                derived: &derived0,
                stage: &stage,
                history: &[],
                low: &[],
                dt,
                extras: &NoExtras,
                products: &products,
                zones: 0..nz,
            };
            let x_dummy = vec![0.0; nz * nb];
            <StarStructure as RowContributor<Exact>>::jacobian(
                &phys,
                &ctx,
                &x_dummy,
                &mut jac,
                &mut scratch,
                &mut CostCounters::default(),
            )
            .expect("jacobian");

            let eval_res = |drho: &[f64], dt_s: &[f64]| -> Vec<f64> {
                let mut st = base_state.clone();
                for k in 0..nz {
                    st.ln_rho[k] += drho[k];
                    st.ln_t[k] += dt_s[k];
                }
                let der = ideal_derived(&st.ln_rho, &st.ln_t);
                let mut sc = StructureScratch::default();
                fill_scratch(&st, &mut sc);
                let mut f = vec![0.0; nz * nb];
                let c = AssemblyCtx {
                    layout: &layout,
                    start: &base_state,
                    trial: &st,
                    derived: &der,
                    stage: &stage,
                    history: &[],
                    low: &[],
                    dt,
                    extras: &NoExtras,
                    products: &products,
                    zones: 0..nz,
                };
                <StarStructure as RowContributor<Exact>>::residual(
                    &phys,
                    &c,
                    &x_dummy,
                    &mut f,
                    &mut sc,
                    &mut CostCounters::default(),
                )
                .expect("residual");
                f
            };

            let h = 1.0e-5;
            let cases: [(&str, Vec<f64>, Vec<f64>); 3] = [
                ("cell4_lnT", vec![0.0; nz], vec![0.0, 0.0, 0.0, 0.0, 1.0]),
                ("all_lnT", vec![0.0; nz], vec![1.0; nz]),
                (
                    "mixed_rho_t",
                    vec![0.3, -0.5, 0.2, -0.4, 0.6],
                    vec![-0.2, 0.7, -0.3, 0.5, -0.4],
                ),
            ];
            for (name, vr, vt) in cases {
                let mut v = vec![0.0; nz * nb];
                for k in 0..nz {
                    v[k * nb + o_rho] = vr[k];
                    v[k * nb + o_t] = vt[k];
                }
                let mut ev = vec![0.0; nz * nb];
                assert!(
                    <StarStructure as RowContributor<Exact>>::jacobian_rest(
                        &phys,
                        &layout,
                        &base_state,
                        &v,
                        &mut ev,
                    )
                );
                let p = eval_res(
                    &vr.iter().map(|a| a * h).collect::<Vec<_>>(),
                    &vt.iter().map(|a| a * h).collect::<Vec<_>>(),
                );
                let m = eval_res(
                    &vr.iter().map(|a| -a * h).collect::<Vec<_>>(),
                    &vt.iter().map(|a| -a * h).collect::<Vec<_>>(),
                );
                for k in 0..nz {
                    let mut tv = 0.0;
                    for col in 0..nb {
                        let idx = jac.index(k, o_l, col);
                        tv += jac.diag[idx] * v[k * nb + col];
                        if k > 0 {
                            tv += jac.lower[idx] * v[(k - 1) * nb + col];
                        }
                        if k + 1 < nz {
                            tv += jac.upper[idx] * v[(k + 1) * nb + col];
                        }
                    }
                    let got = tv + ev[k * nb + o_l];
                    let want = (p[k * nb + o_l] - m[k * nb + o_l]) / (2.0 * h);
                    // Scale by the own energy-row diagonal entry so distant
                    // cells are compared on a physical scale.
                    let own_scale =
                        jac.diag[jac.index(k, o_l, o_t)].abs().max(want.abs());
                    assert!(
                        (got - want).abs() <= 1.0e-4 * own_scale,
                        "eps_fac={eps_fac} {name} cell {k}: tv={tv:e} \
                         ev={:e} got={got:e} want={want:e} scale={own_scale:e}",
                        ev[k * nb + o_l]
                    );
                    if name == "cell4_lnT" && k == 0 {
                        // Cell 0 is beyond cell 4's tridiagonal stencil:
                        // `T v` is zero here, so `E v` carries the entire term.
                        assert_eq!(tv, 0.0);
                        assert!(
                            ev[k * nb + o_l].abs() > 0.0,
                            "distant coupling in jacobian_rest must be nonzero"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn total_energy_face_work_and_dpe_use_dln_without_ulp_quantum_at_tiny_dt() {
        use super::{
            total_energy_terms, total_zone, Bdf2Terms, Dual, TotalWork,
            FOUR_PI, G,
        };
        use spyres_next_num::{MathPolicy, Plain, Real};
        type D5 = Dual<Exact, 5>;
        // Neutron-star carbon-burning / iron-core edge geometry:
        // cell 1120/1121: ln_r = 14.9656, Chandrasekhar P_e ~ 2.4e26 dyn/cm^2,
        // dt = 1e-6 s, l_scale = 3.4e36 erg/s. Without `dln`, a single ULP of
        // `ln_r` (1.776e-15) shifts `r - r_start` by 5.61e-9 cm and produces a
        // dm-independent ~1.69e32 erg/dt (~5e-5 / dt = ~50 in Structure(Lum))
        // cancellation jump. With `dln` + `r_start * expm1(dln)`, both zero
        // and sub-rounding displacements are resolved cleanly on outer AND
        // inner faces (backward Euler and BDF2 alike).
        let ln_r_out = 14.9656114194_f64;
        let ln_r_in = 14.9656114173_f64;
        let r_out = Exact::exp(ln_r_out);
        let r_in = Exact::exp(ln_r_in);
        let dm = [4.9083e20_f64, 3.4471e20_f64];
        let m_face = [2.78377381894943e33_f64, 2.78377381894943e33_f64 - dm[0]];
        let ln_p = 2.4e26_f64.ln();
        let dt = 1.0e-6_f64;
        let l_scale = 3.40212e36_f64;
        let g = [G, G];
        let r_start = [r_out, r_in];
        let p_start = [2.4e26_f64, 2.4e26_f64];

        // At zero displacement, both backward Euler and BDF2 (with zero prev
        // displacement) produce exactly zero work/dpe even at dt = 1e-6 s.
        let mut z = total_zone(
            0,
            &dm,
            (&m_face, 0.0, &g),
            (&r_start, TotalWork::EndPressure, &p_start),
            dt,
            None,
        );
        z.dln = Some((0.0, 0.0));
        let got_zero = total_energy_terms::<Plain<Exact>>(
            &z,
            Some(Plain::new(ln_p)),
            Plain::new(ln_p),
            Plain::new(ln_r_out),
            Some((Plain::new(ln_p), Plain::new(ln_r_in))),
            (None, None),
        )
        .val();
        assert_eq!(got_zero, 0.0);

        // With sub-rounding outer/inner displacements (`1e-18`, 1776x smaller
        // than `ulp(ln_r)`), the naive `r - r_start` formula collapses to 0,
        // while `dln` resolves both `w_out`, `w_in`, and `dpe` accurately.
        let dln_out = 2.0e-18_f64;
        let dln_in = 1.0e-18_f64;
        z.dln = Some((dln_out, dln_in));
        let got_sub = total_energy_terms::<Plain<Exact>>(
            &z,
            Some(Plain::new(ln_p)),
            Plain::new(ln_p),
            Plain::new(ln_r_out),
            Some((Plain::new(ln_p), Plain::new(ln_r_in))),
            (None, None),
        )
        .val();
        let p = Exact::exp(ln_p);
        let exp_w_out = p * FOUR_PI * r_out * r_out * (r_out * dln_out) / dt;
        let exp_w_in = p * FOUR_PI * r_in * r_in * (r_in * dln_in) / dt;
        let exp_dpe = 0.5 * G * m_face[0] * dln_out / r_out
            + 0.5 * G * m_face[1] * dln_in / r_in;
        let want_sub = exp_dpe / dt + (exp_w_out - exp_w_in) / dm[0];
        let rel_lum = (dm[0] * (got_sub - want_sub)).abs() / l_scale;
        assert!(
            rel_lum < 1.0e-10,
            "BE sub-rounding dln mismatch: got={got_sub:e} want={want_sub:e} rel_lum={rel_lum:e}"
        );
        // Naive (dln = None) misses the displacement completely and stays 0;
        // check the `dln` value is strictly non-zero and matches `want_sub`.
        assert!(dm[0] * got_sub.abs() / l_scale > 1.0e-2);

        // Same check for the BDF2 path with zero prior displacement.
        let bdf = Bdf2Terms {
            a: 1.5,
            b: 0.5,
            de: vec![0.0, 0.0],
            r_prev: vec![r_out, r_in],
        };
        let mut z_bdf = total_zone(
            0,
            &dm,
            (&m_face, 0.0, &g),
            (&r_start, TotalWork::EndPressure, &p_start),
            dt,
            Some(&bdf),
        );
        z_bdf.dln = Some((dln_out, dln_in));
        let got_bdf = total_energy_terms::<Plain<Exact>>(
            &z_bdf,
            Some(Plain::new(ln_p)),
            Plain::new(ln_p),
            Plain::new(ln_r_out),
            Some((Plain::new(ln_p), Plain::new(ln_r_in))),
            (None, None),
        )
        .val();
        let want_bdf = 1.5 * want_sub;
        let rel_lum_bdf = (dm[0] * (got_bdf - want_bdf)).abs() / l_scale;
        assert!(
            rel_lum_bdf < 1.0e-10,
            "BDF2 sub-rounding dln mismatch: got={got_bdf:e} want={want_bdf:e} rel_lum={rel_lum_bdf:e}"
        );

        // Check `dln_out` autodiff derivative through `face_dr`: equals `r`.
        let d_out = total_energy_terms::<D5>(
            &z,
            Some(D5::cst(ln_p)),
            D5::cst(ln_p),
            D5::var(ln_r_out, 0),
            Some((D5::cst(ln_p), D5::cst(ln_r_in))),
            (None, None),
        );
        let h = 1.0e-10_f64;
        z.dln = Some((dln_out + h, dln_in));
        let vp = total_energy_terms::<Plain<Exact>>(
            &z,
            Some(Plain::new(ln_p)),
            Plain::new(ln_p),
            Plain::new(ln_r_out),
            Some((Plain::new(ln_p), Plain::new(ln_r_in))),
            (None, None),
        )
        .val();
        z.dln = Some((dln_out - h, dln_in));
        let vm = total_energy_terms::<Plain<Exact>>(
            &z,
            Some(Plain::new(ln_p)),
            Plain::new(ln_p),
            Plain::new(ln_r_out),
            Some((Plain::new(ln_p), Plain::new(ln_r_in))),
            (None, None),
        )
        .val();
        let fd = (vp - vm) / (2.0 * h);
        assert!(
            (d_out.d[0] - fd).abs() <= 1.0e-6 * fd.abs(),
            "AD d/d(ln_r) mismatch: ad={:e} fd={fd:e}",
            d_out.d[0]
        );

        // Also check inner-face `ln_r_in` when `dln = Some((0, 0))` matches
        // `r - r_start` derivative at the exact start state.
        z.dln = Some((0.0, 0.0));
        let d_in = total_energy_terms::<D5>(
            &z,
            Some(D5::cst(ln_p)),
            D5::cst(ln_p),
            D5::cst(ln_r_out),
            Some((D5::cst(ln_p), D5::var(ln_r_in, 1))),
            (None, None),
        );
        assert!(
            d_in.d[1].is_finite() && d_in.d[1] != 0.0,
            "inner face AD derivative must be nonzero and finite: {}",
            d_in.d[1]
        );
    }

    #[test]
    fn update_radius_dd_and_volume_row_eliminate_ulp_quantum_in_thin_shell() {
        use super::*;
        use spyres_next_num::dd::Dd;
        // Pure-Fe bottom shells on a huge rigid-core radius.
        let r_center = 3.158_511_108_891_399_6e6_f64;
        let rho = 6.361_88e8_f64;
        let ln_rho = Exact::ln(rho);
        let dm = vec![
            1.14e18, 8.86e17, 6.89e17, 5.35e17, 4.15e17, 3.23e17, 2.51e17,
            1.95e17, 1.51e17, 1.17e17, 9.12e16, 7.08e16, 5.50e16, 4.27e16,
            3.32e16, 2.58e16, 2.00e16, 1.56e16, 1.21e16, 9.39e15, 7.29e15,
            5.90e15, 4.30e15, 4.30e15,
        ];
        let nz = dm.len();
        let ln_rhos = vec![ln_rho; nz];
        let mut ln_r = vec![0.0_f64; nz];
        let lo0 = crate::wind_mesh::update_radius_dd(
            &dm, &ln_rhos, &mut ln_r, r_center,
        );
        assert_eq!(lo0.len(), nz);

        let ln_rc = crate::wind_mesh::ln_dd(Dd::from_f64(r_center));
        let p = 2.3e26_f64;
        let ln_p = Exact::ln(p);
        let dt = 4.0e-4_f64;
        let l_center = 1.0e35_f64;
        let m_core = 2.783_773_818_949_432_3e33_f64;
        let m_face = face_masses(&dm);

        // Every shell's volume_row residual at the update_radius_dd state
        // must vanish to ~1e-28 (far below ulp(ln_r) ~ 1.8e-15).
        let mut z = ZoneConst {
            dm: 0.0,
            dm_out: 0.0,
            m_face: 0.0,
            mass: m_core + dm.iter().sum::<f64>(),
            r3_center: r_center * r_center * r_center,
            l_center,
            ln_r_center_hi: ln_rc.hi,
            ln_r_lo_own: 0.0,
            ln_r_lo_in: 0.0,
            inner_work: 0.0,
            e_start: 0.0,
            rho_start: rho,
            p_start: None,
            total: None,
            eps_grav_start: None,
            vel: None,
            dt,
            l_scale: l_center,
            eps_mdot: 0.0,
            mix_heat: 0.0,
            conv: crate::mlt::Convection {
                alpha: 2.0,
                criterion: crate::mlt::Criterion::Schwarzschild,
                schwarzschild_small_d_limit: None,
                henyey_y: crate::mlt::HENYEY_Y,
                henyey_nu: crate::mlt::HENYEY_NU,
                option: crate::mlt::MltOption::Henyey,
                zeta_form: crate::mlt::ZetaForm::Identity,
            },
            glc: 0.0,
            eps_diffusion: 0.0,
            cgrav: G,
            irradiation_heat: 0.0,
            entropy_heat: 0.0,
            extra_heat_held: 0.0,
            relax_extra_heat: 0.0,
            kap_start_surface: 1.0,
            surface_half_cell: false,
            momentum_outer_bc: false,
            surface: Surface::ConstantPt {
                ln_p: 0.0,
                ln_t: 0.0,
            },
            atm: ZoneAtm::default(),
            tdc: None,
            sticky: false,
            masked: None,
            fp: None,
            fp_dlnr: 0.0,
            gradr_factor: 1.0,
            gradr_dlnr: 0.0,
            ln_r_ref: 0.0,
            w_div_wc_bad: false,
            starspots: None,
            starspot_face: None,
            phot: 1.0,
            excess: None,
            gradt_fraction: None,
            mlt_pturb_factor: 0.0,
            mlt_vc_old: 0.0,
            mlt_vc_old_in: 0.0,
            include_mlt_pturb_in_thermo: false,
            gamma1_face: 1.0,
        };

        let mut max_vol_res = 0.0_f64;
        let mut l_k = l_center;
        let r_start: Vec<f64> = ln_r.iter().map(|v| Exact::exp(*v)).collect();
        for k in (0..nz).rev() {
            z.dm = dm[k];
            z.ln_r_lo_own = lo0[k];
            z.ln_r_lo_in = if k + 1 < nz { lo0[k + 1] } else { ln_rc.lo };
            let inn_ln_r =
                (k + 1 < nz).then(|| Plain::<Exact>::new(ln_r[k + 1]));
            let res = volume_row(
                &z,
                Plain::<Exact>::new(ln_r[k]),
                inn_ln_r,
                Plain::<Exact>::new(rho),
            )
            .val();
            max_vol_res = max_vol_res.max(res.abs());

            // Exact dln = 0 when ln_r0 == ln_r (no ln(exp()) round-trip).
            let mut tc = total_zone(
                k,
                &dm,
                (&m_face, m_core, &[]),
                (&r_start, TotalWork::EndPressure, &[]),
                dt,
                None,
            );
            tc.dln = Some((0.0, 0.0));
            let eps_grav = -total_energy_terms::<Plain<Exact>>(
                &tc,
                (k > 0).then(|| Plain::<Exact>::new(ln_p)),
                Plain::<Exact>::new(ln_p),
                Plain::<Exact>::new(ln_r[k]),
                (k + 1 < nz).then(|| {
                    (
                        Plain::<Exact>::new(ln_p),
                        Plain::<Exact>::new(ln_r[k + 1]),
                    )
                }),
                (None, None),
            )
            .val();
            l_k += dm[k] * eps_grav;
            assert!(
                (l_k - l_center).abs() < 1.0e-6 * l_center,
                "k={k}: L={l_k:e} drifted from L_center={l_center:e}"
            );
        }
        // Analytical bound: `r3_in = exp(3 * i.ln_r)` uses `hi` only, so
        // `dv / r3_in * 3 * ulp(ln_r) ~ 1.4e-11 * 2e-15 ~ 3e-26` (10^11x below
        // `ulp(ln_r) ~ 1.8e-15`).
        assert!(
            max_vol_res < 1.0e-25,
            "volume_row residual too large with update_radius_dd: {max_vol_res:e}"
        );

        // True centre (r_center = 0.0) fallback must match ln(3 dm / (4 pi rho))/3.
        z.r3_center = 0.0;
        z.dm = 1.0e25;
        let ln_r_zero = Exact::ln(3.0 * z.dm / (FOUR_PI * rho)) / 3.0;
        let res_zero = volume_row(
            &z,
            Plain::<Exact>::new(ln_r_zero),
            None,
            Plain::<Exact>::new(rho),
        )
        .val();
        assert!(
            res_zero.abs() < 1.0e-14,
            "r_center=0 volume_row fallback failed: {res_zero:e}"
        );
    }

    #[test]
    fn mix_heat_err_mapping_retries_only_rounding_limit() {
        use spyres_next_engine::error::EngineError;
        let names = vec!["he4".to_owned(), "si28".to_owned()];
        let rl = crate::mix_heat::MixHeatError::RoundingLimit {
            zone: 12,
            m: 1500.0,
            raw_tol: 1.5e-6,
            gross_flow: 1.0e6,
            u_g: 2.22e-10,
            top_dx_mix: vec![(1, 1500.0), (0, -1500.0)],
        };
        match super::mix_heat_err_to_engine(rl, &names, true) {
            EngineError::Solve(se) => {
                assert!(se.is_recoverable());
                let s = se.to_string();
                assert!(s.contains("mix_heat_rounding_limit:"), "{s}");
                assert!(s.contains("si28[1]=+1.500e3"), "{s}");
                assert!(s.contains("compose_converged=true"), "{s}");
            }
            other => panic!("expected recoverable Solve, got {other:?}"),
        }
        let rr = crate::mix_heat::MixHeatError::RoundingRetry {
            face: 2078,
            block: (2056, 2093),
            net_rel: 2.065e-9,
            net_tol: 1.0e-9,
        };
        match super::mix_heat_err_to_engine(rr, &names, true) {
            EngineError::Solve(se) => {
                assert!(se.is_recoverable());
                let s = se.to_string();
                assert!(s.contains("face net mass flow violation"), "{s}");
                assert!(s.contains("2078"), "{s}");
            }
            other => panic!(
                "expected recoverable Solve for RoundingRetry, got {other:?}"
            ),
        }
        let fatal = crate::mix_heat::MixHeatError::Fatal(
            spyres_next_engine::error::MicroError::Oracle {
                provider: "mix-heat",
                message: "mass imbalance".to_owned(),
            },
        );
        assert!(matches!(
            super::mix_heat_err_to_engine(fatal, &names, true),
            EngineError::Component {
                component: "star-structure",
                ..
            }
        ));
    }

    #[test]
    fn cell_data_eps_and_ledger_time_centre_thermal_neutrinos() {
        use super::{CellData, Offsets, NV};
        use spyres_next_engine::state::{
            Derived, InnerBoundary, SpeciesMajor, State,
        };
        use spyres_next_num::{Exact, Real};
        let state = State {
            dm: vec![1.0],
            ln_rho: vec![0.0],
            ln_t: vec![10.0],
            ln_r: vec![10.0],
            lum: vec![0.0],
            vel: None,
            u: None,
            j_rot: None,
            x: SpeciesMajor::zeros(0, 1),
            age: 0.0,
            dt: 1.0,
            model_number: 0,
            inner: InnerBoundary {
                m: 0.0,
                r: 0.0,
                l: 0.0,
            },
            fields: Vec::new(),
        };
        let mut derived = Derived::default();
        derived.eos.ln_p.val = vec![0.0];
        derived.eos.e.val = vec![0.0];
        derived.eos.grad_ad.val = vec![0.0];
        derived.eos.cp.val = vec![0.0];
        derived.eos.chi_rho.val = vec![0.0];
        derived.eos.chi_t.val = vec![0.0];
        derived.eos.ln_p.d_ln_rho = vec![0.0];
        derived.eos.ln_p.d_ln_t = vec![0.0];
        derived.eos.e.d_ln_rho = vec![0.0];
        derived.eos.e.d_ln_t = vec![0.0];
        derived.eos.grad_ad.d_ln_rho = vec![0.0];
        derived.eos.grad_ad.d_ln_t = vec![0.0];
        derived.eos.cp.d_ln_rho = vec![0.0];
        derived.eos.cp.d_ln_t = vec![0.0];
        derived.eos.chi_rho.d_ln_rho = vec![0.0];
        derived.eos.chi_rho.d_ln_t = vec![0.0];
        derived.eos.chi_t.d_ln_rho = vec![0.0];
        derived.eos.chi_t.d_ln_t = vec![0.0];
        derived.kap.kap.val = vec![1.0];
        derived.kap.kap.d_ln_rho = vec![0.0];
        derived.kap.kap.d_ln_t = vec![0.0];
        derived.neu.eps_neu.val = vec![3.0e10];
        derived.neu.eps_neu.d_ln_rho = vec![4.0e10];
        derived.neu.eps_neu.d_ln_t = vec![6.0e10];
        let start = [1.0e10_f64];
        let cells_mean = CellData {
            trial: &state,
            derived: &derived,
            net: None,
            eps_neu_start: Some(&start),
        };
        let cells_end = CellData {
            trial: &state,
            derived: &derived,
            net: None,
            eps_neu_start: None,
        };
        let o = Offsets {
            rho: 0,
            t: 1,
            r: 2,
            l: 3,
        };
        assert_eq!(cells_mean.eps(0), (-2.0e10, -2.0e10, -3.0e10));
        assert_eq!(cells_mean.plain::<Exact>(0).eps.val(), -2.0e10);
        let d = cells_mean.dual::<Exact>(0, 1, o).eps;
        assert_eq!(d.val(), -2.0e10);
        assert_eq!(d.d[NV + o.rho], -2.0e10);
        assert_eq!(d.d[NV + o.t], -3.0e10);
        let p = cells_mean.packed(0);
        assert_eq!(p.f[7], [-2.0e10, -2.0e10, -3.0e10]);
        assert_eq!(
            -crate::run::mean_eps_neu(
                true,
                start[0],
                derived.neu.eps_neu.val[0]
            ),
            -2.0e10
        );
        // End-value formula differs on both value and slopes.
        assert_eq!(cells_end.eps(0), (-3.0e10, -4.0e10, -6.0e10));
    }

    #[test]
    fn neu_start_slice_uses_end_for_bdf2_and_mean_for_fallback() {
        use crate::species::StarNetwork;
        use spyres_next_micro::OracleEos;

        let net = Arc::new(StarNetwork::from_name("basic.net").expect("net"));
        let eos = OracleEos::new(
            spyres_next_micro::species_of_net("basic.net")
                .expect("species")
                .into_iter()
                .map(|s| s.chem_id)
                .collect(),
        );
        let conv = crate::mlt::Convection {
            alpha: 2.0,
            criterion: crate::mlt::Criterion::Schwarzschild,
            schwarzschild_small_d_limit: None,
            henyey_y: crate::mlt::HENYEY_Y,
            henyey_nu: crate::mlt::HENYEY_NU,
            option: crate::mlt::MltOption::Henyey,
            zeta_form: crate::mlt::ZetaForm::Identity,
        };
        let mut phys = StarStructure::new(conv, net, eos);
        phys.neu_mean = true;
        phys.eps_neu_start = vec![1.0e10, 2.0e10];
        // Backward Euler / BDF2 first-order fallback (`bdf_try == None`): mean.
        assert_eq!(
            phys.neu_start_slice(2).expect("fallback slice"),
            Some(&[1.0e10, 2.0e10][..])
        );
        // Active BDF2 step (`bdf_try == Some`): end value (`None`).
        phys.bdf_try = Some(crate::physics::Bdf2Terms {
            a: 1.0,
            b: 0.0,
            de: vec![0.0, 0.0],
            r_prev: vec![1.0, 1.0],
        });
        assert_eq!(phys.neu_start_slice(2).expect("bdf2 slice"), None);
    }
    #[test]
    fn other_energy_is_called_once_per_cell_per_step_with_zero_partials() {
        use super::{zone_rows, Cell, Offsets, D12, NV};
        use crate::species::StarNetwork;
        use crate::surface::Surface;
        use spyres_next_engine::extras::Extras;
        use spyres_next_engine::kernel::ZoneSample;
        use spyres_next_engine::state::{InnerBoundary, SpeciesMajor, State};
        use spyres_next_micro::OracleEos;
        use spyres_next_num::{Exact, MathPolicy, Real};
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct CountingHeat(AtomicUsize);
        impl Extras for CountingHeat {
            fn has_extra_heat(&self) -> bool {
                true
            }
            fn extra_heat<R: Real>(&self, zone: &ZoneSample<R>) -> Option<R> {
                self.0.fetch_add(1, Ordering::Relaxed);
                Some(zone.ln_t * R::cst(1.0e5))
            }
        }

        let net = Arc::new(StarNetwork::from_name("basic.net").expect("net"));
        let eos = OracleEos::new(
            spyres_next_micro::species_of_net("basic.net")
                .expect("species")
                .into_iter()
                .map(|s| s.chem_id)
                .collect(),
        );
        let conv = crate::mlt::Convection {
            alpha: 2.0,
            criterion: crate::mlt::Criterion::Schwarzschild,
            schwarzschild_small_d_limit: None,
            henyey_y: crate::mlt::HENYEY_Y,
            henyey_nu: crate::mlt::HENYEY_NU,
            option: crate::mlt::MltOption::Henyey,
            zeta_form: crate::mlt::ZetaForm::Identity,
        };
        let mut s = StarStructure::new(conv, net, eos);
        s.surface = Surface::ConstantPt {
            ln_p: 20.0,
            ln_t: 17.0,
        };
        s.ln_rho_start = vec![0.0, 0.1];
        s.ln_t_start = vec![15.0, 16.0];
        s.ln_r_start = vec![20.0, 19.0];
        s.lum_start = vec![1.0e33, 1.0e33];
        s.rho_start = vec![1.0, Exact::exp(0.1)];
        s.e_start = vec![1.0e14, 1.0e14];
        s.m_face = vec![2.0e30, 1.0e30];
        s.dt_try = 1.0;
        s.l_scale = 1.0e33;
        let trial1 = State {
            dm: vec![1.0e30, 1.0e30],
            ln_rho: vec![0.0, 0.1],
            ln_t: vec![17.0, 18.0],
            ln_r: vec![20.0, 19.0],
            lum: vec![1.0e33, 1.0e33],
            vel: None,
            u: None,
            j_rot: None,
            x: SpeciesMajor::zeros(0, 2),
            age: 0.0,
            dt: 1.0,
            model_number: 0,
            inner: InnerBoundary {
                m: 0.0,
                r: 0.0,
                l: 0.0,
            },
            fields: Vec::new(),
        };
        let trial2 = State {
            dm: vec![1.0e30, 1.0e30],
            ln_rho: vec![0.0, 0.1],
            ln_t: vec![19.0, 20.0],
            ln_r: vec![20.0, 19.0],
            lum: vec![1.0e33, 1.0e33],
            vel: None,
            u: None,
            j_rot: None,
            x: SpeciesMajor::zeros(0, 2),
            age: 0.0,
            dt: 1.0,
            model_number: 0,
            inner: InnerBoundary {
                m: 0.0,
                r: 0.0,
                l: 0.0,
            },
            fields: Vec::new(),
        };
        let extras = CountingHeat(AtomicUsize::new(0));
        // Two iterates in the same step: called once per cell total, held at
        // ln_t_start (not trial.ln_t).
        s.hold_extra_heat(&trial1, &extras).expect("hold 1");
        s.hold_extra_heat(&trial2, &extras).expect("hold 2");
        assert_eq!(extras.0.load(Ordering::Relaxed), 2);
        assert_eq!(s.extra_heat_held_at(0), 15.0 * 1.0e5);
        assert_eq!(s.extra_heat_held_at(1), 16.0 * 1.0e5);
        // Zero Jacobian sensitivity to ln_t (added as a plain constant).
        let z_with = s.zone_const(1.0, &trial1, 0);
        let mut z_zero = z_with.clone();
        z_zero.extra_heat_held = 0.0;
        let o = Offsets {
            rho: 0,
            t: 1,
            r: 2,
            l: 3,
        };
        let c0 = D12::<Exact>::cst(0.0);
        let own = Cell {
            ln_rho: D12::var(0.0, NV + o.rho),
            ln_t: D12::var(17.0, NV + o.t),
            ln_p: D12::with_partials(
                20.0,
                &[NV + o.rho, NV + o.t],
                &[1.0, 1.0],
            ),
            e: D12::with_partials(
                1.0e14,
                &[NV + o.rho, NV + o.t],
                &[0.0, 1.0e14],
            ),
            grad_ad: c0,
            cp: D12::cst(1.0e8),
            chi_rho: D12::cst(1.0),
            chi_t: D12::cst(1.0),
            kap: D12::cst(1.0),
            eps: c0,
            ln_r: D12::var(20.0, NV + o.r),
            lum: D12::var(1.0e33, NV + o.l),
        };
        let rw = zone_rows(&z_with, None, own, None, &extras).expect("rows w");
        let rz = zone_rows(&z_zero, None, own, None, &extras).expect("rows z");
        assert_eq!(rw[o.l].d[NV + o.t], rz[o.l].d[NV + o.t]);
    }
}

#[cfg(test)]
mod rti_order_tests {
    use std::sync::Arc;

    use spyres_next_num::{CostCounters, Exact};
    use spyres_next_toy::model::zams_model;
    use spyres_next_toy::recipe::ToyConfig;

    use super::{Physics, StarStructure};
    use crate::rti::{self, RtiControls};
    use crate::run::Micro;
    use crate::StarConfig;

    fn make_rti_cfg(d_mix_floor: f64) -> StarConfig {
        let mut cfg = StarConfig::new("basic.net", 0.02, 2.0);
        cfg.rti_flag = Some(true);
        cfg.rti = RtiControls {
            c: 0.2,
            d_mix_floor,
            min_m_for_d_mix_floor: 0.0,
            ..RtiControls::default()
        };
        cfg
    }

    fn make_shock_state(nz_trim: usize) -> spyres_next_engine::state::State {
        let toy = ToyConfig::baseline(1.0).with_resolution(2.0, 1.0);
        let mut st = zams_model::<Exact>(&toy).expect("toy model").state;
        if nz_trim > 0 {
            let keep = st.n_zones() - nz_trim;
            st.dm.truncate(keep);
            st.ln_rho.truncate(keep);
            st.ln_t.truncate(keep);
            st.ln_r.truncate(keep);
            st.lum.truncate(keep);
            let ns = st.x.n_species();
            let mut x =
                spyres_next_engine::state::SpeciesMajor::zeros(ns, keep);
            for sp in 0..ns {
                for k in 0..keep {
                    x.set(sp, k, st.x.get(sp, k));
                }
            }
            st.x = x;
        }
        let nz = st.n_zones();
        st.vel = Some(vec![2.0e8; nz]);
        rti::store_alpha(&mut st, vec![0.5; nz]);
        st
    }

    #[test]
    fn mixstages_refuses_empty_missing_or_mismatched_rti_eta() {
        let cfg = make_rti_cfg(1.0e12);
        let micro = Micro::new(&cfg).expect("microphysics");
        let st = make_shock_state(0);
        let (derived, _) = micro.evaluate(&st).expect("eval");
        let mut comps = cfg.components(
            micro.eos.clone(),
            micro.kap.clone(),
            Arc::clone(&micro.net),
        );
        let mut work = CostCounters::default();

        // Empty slot before `StarStructure::prepare`.
        let err = comps
            .transport
            .form::<Exact>(&st, &derived, 1.0, &mut work)
            .expect_err("empty rti_eta_slot must error");
        assert!(err.to_string().contains("eta_RTI"), "{err}");

        // Wrong length (simulating remesh change before `prepare`).
        let slot = comps.transport.rti_eta_slot.clone().expect("slot wired");
        *slot.lock().expect("lock") = vec![1.0e10; st.n_zones() - 1];
        let err = comps
            .transport
            .form::<Exact>(&st, &derived, 1.0, &mut work)
            .expect_err("mismatched rti_eta_slot must error");
        assert!(err.to_string().contains("eta_RTI"), "{err}");

        // Missing slot entirely.
        comps.transport.rti_eta_slot = None;
        let err = comps
            .transport
            .form::<Exact>(&st, &derived, 1.0, &mut work)
            .expect_err("unwired rti_eta_slot must error");
        assert!(err.to_string().contains("rti_eta_slot"), "{err}");
    }

    #[test]
    fn star_structure_prepare_populates_rti_eta_and_refreshes_on_rollback() {
        let cfg = make_rti_cfg(1.0e12);
        let micro = Micro::new(&cfg).expect("microphysics");
        let st = make_shock_state(0);
        let nz = st.n_zones();
        let (derived, _) = micro.evaluate(&st).expect("eval");

        let mut cfg_plain = StarConfig::new("basic.net", 0.02, 2.0);
        cfg_plain.rti_flag = None;
        let mut comps_plain = cfg_plain.components(
            micro.eos.clone(),
            micro.kap.clone(),
            Arc::clone(&micro.net),
        );
        let mut work = CostCounters::default();
        let plain = comps_plain
            .transport
            .form::<Exact>(&st, &derived, 1.0, &mut work)
            .expect("plain form");

        let mut comps = cfg.components(
            micro.eos.clone(),
            micro.kap.clone(),
            Arc::clone(&micro.net),
        );
        let slot = comps.transport.rti_eta_slot.clone().expect("slot wired");
        assert!(slot.lock().expect("lock").is_empty());

        // `prepare` alone (no `prepare_structure` / `prepare_u`) fills `eta_RTI`.
        <StarStructure as Physics<Exact>>::prepare(
            &mut comps.physics,
            &st,
            &derived,
            &mut work,
        )
        .expect("prepare");
        let eta_step = slot.lock().expect("lock").clone();
        assert_eq!(eta_step.len(), nz);
        let cs_start = comps.physics.cs_start.clone();
        let want = rti::set_rti_mixing_info(
            &st,
            &cs_start,
            st.vel.as_deref().unwrap(),
            &rti::load_alpha(&st),
            comps.physics.rti_h1_idx,
            0.0,
            (
                comps.physics.rti_mix_factor,
                comps.physics.rti_sig_term_limit,
            ),
            &cfg.rti,
        )
        .expect("want eta");
        for (k, (&got, &exp)) in eta_step.iter().zip(&want.eta).enumerate() {
            assert_eq!(got.to_bits(), exp.to_bits(), "eta[{k}] mismatch");
        }
        let formed = comps
            .transport
            .form::<Exact>(&st, &derived, 1.0, &mut work)
            .expect("rti form");
        assert!(
            formed.d_face[nz / 2] > plain.d_face[nz / 2],
            "RTI mixing must increase D_mix over plain MLT"
        );

        // Simulate remesh changing `nz -> nz - 2`, then retry rollback calling
        // `physics.prepare` again on the restored `nz` state.
        let st_remesh = make_shock_state(2);
        let (derived_r, _) = micro.evaluate(&st_remesh).expect("eval remesh");
        <StarStructure as Physics<Exact>>::prepare(
            &mut comps.physics,
            &st_remesh,
            &derived_r,
            &mut work,
        )
        .expect("prepare remeshed");
        assert_eq!(slot.lock().expect("lock").len(), nz - 2);

        // Rollback restores `st` (`nz`) and `Engine::roll_back` calls `prepare`.
        <StarStructure as Physics<Exact>>::prepare(
            &mut comps.physics,
            &st,
            &derived,
            &mut work,
        )
        .expect("prepare after rollback");
        let eta_after = slot.lock().expect("lock").clone();
        assert_eq!(eta_after.len(), nz);
        for (k, (&got, &exp)) in eta_after.iter().zip(&eta_step).enumerate() {
            assert_eq!(got.to_bits(), exp.to_bits(), "rollback eta[{k}]");
        }
    }
}
