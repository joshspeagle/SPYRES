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
//!   burn and mixing, so a split composition jump does not enter `eps_grav`;
//! - **hydrostatic** (`ln rho`), for `k >= 1`, `dP/dm = -G m / (4 pi r^4)`
//!   across the face: `(P_{k-1} - P_k + dP_hse) / P_face` with
//!   `dP_hse = G m_k dm_bar / (4 pi r_k^4)` and `dm_bar = (dm_{k-1} + dm_k)
//!   / 2`; for `k = 0`, `ln P_0` minus the grey boundary pressure at the
//!   centre of cell 0 ([`crate::atm::grey`]);
//! - **temperature gradient** (`ln T`), for `k >= 1`, `dln T/dm = grad_T
//!   dln P/dm` with the hydrostatic `dln P/dm`: `ln T_{k-1} - ln T_k +
//!   grad_T dP_hse / P_face`, with `grad_T` from the Henyey mixing-length
//!   theory ([`crate::mlt::mlt`]) at the face; for `k = 0`, `ln T_0` minus
//!   the grey boundary temperature.
//!
//! The pressure-difference form of the hydrostatic row and the expected
//! (hydrostatic) `dln P/dm` in the temperature row are the forms MESA uses
//! (`star/private/hydro_momentum.f90`, `hydro_temperature.f90`); a first
//! version with `ln P` differences differed from MESA's by
//! `O(dlnP^2 (dm_{k-1} - dm_k)/(dm_{k-1} + dm_k))` per face, a few `1e-4`,
//! which accumulates over hundreds of cells.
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
use spyres_next_engine::error::{ConfigError, EngineError, SolveError};
use spyres_next_engine::extras::{Extras, NoExtras};
use spyres_next_engine::kernel::ZoneSample;
use spyres_next_engine::mesh::MassMap;
use spyres_next_engine::micro::{
    BatchKey, EosOut, Field, NetOut, Provider, ThermoBatch,
};
use spyres_next_engine::physics::{declare_hydrostatic, Physics};
use spyres_next_engine::products::StepProducts;
use spyres_next_engine::state::{
    Derived, LayoutBuilder, SpeciesMajor, State, StructVar, VarClass,
};
use spyres_next_engine::Component;
use spyres_next_micro::OracleEos;
use spyres_next_net::provider::{CompiledNetwork, NetHints};
use spyres_next_num::{
    BlockTridiagonal, CostCounters, Exact, MathPolicy, Plain, Real,
};

use crate::atm::grey;
use crate::consts::{FOUR_PI, G, L_SUN};
use crate::dual::Dual;
use crate::mlt::{mlt_criterion, Convection, FaceIn, FaceOut, MixClass};
use crate::species::{A, N_SPECIES, Z};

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
    /// `chi_T / chi_rho`.
    pub delta: R,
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
}

impl CellData<'_> {
    fn eps(&self, k: usize) -> (f64, f64, f64) {
        let nu = &self.derived.neu.eps_neu;
        let (e, dr, dt) = self.net.map_or((0.0, 0.0, 0.0), |n| {
            let f = &n.eps_nuc;
            (f.val[k], f.d_ln_rho[k], f.d_ln_t[k])
        });
        (e - nu.val[k], dr - nu.d_ln_rho[k], dt - nu.d_ln_t[k])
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
            delta: v(&d.eos.delta),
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
            delta: lift(&d.eos.delta),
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
                f(&d.eos.delta),
                f(&d.kap.kap),
                [e, er, et],
            ],
        }
    }
}

/// One cell's row inputs, owned so pool tasks can hold them (`#2225`):
/// the unknowns, and value, `d/d ln rho` and `d/d ln T` of ln P, e,
/// `grad_ad`, cp, delta, kap and `eps_nuc - eps_neu`, in that order.
#[derive(Debug, Clone, Copy)]
struct CellIn {
    ln_rho: f64,
    ln_t: f64,
    ln_r: f64,
    lum: f64,
    f: [[f64; 3]; 7],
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
            delta: v(4),
            kap: v(5),
            eps: v(6),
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
            delta: lift(4),
            kap: lift(5),
            eps: lift(6),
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
    let (p, f, _) = face_mixing(out, own, dm_out, dm, m_face, conv, glc);
    (p, f)
}

/// [`face_convection`] with the face's mixing class.
#[inline]
pub fn face_mixing<R: Real>(
    out: &Cell<R>,
    own: &Cell<R>,
    dm_out: f64,
    dm: f64,
    m_face: f64,
    conv: Convection,
    glc: f64,
) -> (R, FaceOut<R>, MixClass) {
    let c = R::cst;
    let (wo, wi) = (dm / (dm_out + dm), dm_out / (dm_out + dm));
    let mix = |a: R, b: R| c(wo) * a + c(wi) * b;
    let p_face = mix(out.ln_p.exp(), own.ln_p.exp());
    let face = FaceIn {
        t: mix(out.ln_t.exp(), own.ln_t.exp()),
        rho: mix(out.ln_rho.exp(), own.ln_rho.exp()),
        p: p_face,
        kap: mix(out.kap, own.kap),
        cp: mix(out.cp, own.cp),
        grad_ad: mix(out.grad_ad, own.grad_ad),
        delta: mix(out.delta, own.delta),
        m: m_face,
        r: own.ln_r.exp(),
        lum: own.lum,
    };
    let (f, class) = mlt_criterion(&face, &conv, glc);
    (p_face, f, class)
}

/// Constants of one zone's rows.
#[derive(Clone, Copy)]
struct ZoneConst {
    k: usize,
    dm: f64,
    dm_out: f64,
    m_face: f64,
    mass: f64,
    e_start: f64,
    rho_start: f64,
    dt: f64,
    l_scale: f64,
    conv: Convection,
    /// Held composition term of the Ledoux criterion at the zone's outer
    /// face (0 without one).
    glc: f64,
    surface_half_cell: bool,
}

/// The four residual rows of one zone, in the order
/// (hydrostatic, temperature gradient, radius, luminosity).
// Inlined at every call site: with the pool path a second call site for
// the same instantiation stopped the compiler inlining it and cost 5 to 8%
// on one thread (`#2225`).
#[allow(clippy::inline_always)]
#[inline(always)]
fn zone_rows<R: Real, E: Extras>(
    z: &ZoneConst,
    out: Option<Cell<R>>,
    own: Cell<R>,
    inn: Option<Cell<R>>,
    extras: &E,
) -> [R; 4] {
    let c = R::cst;
    let rho = own.ln_rho.exp();
    let p = own.ln_p.exp();
    // Radius.
    let r3_in = inn.map_or(c(0.0), |i| (c(3.0) * i.ln_r).exp());
    let radius =
        own.ln_r - c(1.0 / 3.0) * (r3_in + c(3.0 * z.dm / FOUR_PI) / rho).ln();
    // Luminosity.
    let l_in = inn.map_or(c(0.0), |i| i.lum);
    let eps_grav = (c(z.e_start) - own.e) / c(z.dt)
        - p * (c(1.0) / rho - c(1.0 / z.rho_start)) / c(z.dt);
    let sample = ZoneSample {
        k: z.k,
        dm: z.dm,
        ln_rho: own.ln_rho,
        ln_t: own.ln_t,
        ln_r: own.ln_r,
        lum: own.lum,
    };
    let extra = extras.extra_heat(&sample).unwrap_or(c(0.0));
    let lumin = (own.lum - l_in - c(z.dm) * (own.eps + extra + eps_grav))
        / c(z.l_scale);
    let (hydro, tgrad) = match out {
        None => {
            // Grey boundary condition at the centre of cell 0.
            let r2 = (c(2.0) * own.ln_r).exp();
            let half = if z.surface_half_cell { z.dm } else { 0.0 };
            let tau = c(2.0 / 3.0) + own.kap * c(half / (2.0 * FOUR_PI)) / r2;
            let bc = grey(z.mass, own.ln_r, own.lum, own.kap, tau);
            (own.ln_p - bc.ln_p, own.ln_t - bc.ln_t)
        }
        Some(o) => {
            let (p_face, fc) = face_convection(
                &o, &own, z.dm_out, z.dm, z.m_face, z.conv, z.glc,
            );
            let r = own.ln_r.exp();
            let r2 = r * r;
            let dm_bar = 0.5 * (z.dm_out + z.dm);
            // Expected pressure drop across the face in hydrostatic
            // equilibrium, G m dm_bar / (4 pi r^4) (dyn cm^-2).
            let dp_hse = c(G * z.m_face * dm_bar / FOUR_PI) / (r2 * r2);
            let hydro = (o.ln_p.exp() - p + dp_hse) / p_face;
            let tgrad = o.ln_t - own.ln_t + fc.grad_t * dp_hse / p_face;
            (hydro, tgrad)
        }
    };
    [hydro, tgrad, radius, lumin]
}

/// Mass inside each face (g), summed from the centre with compensation.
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

/// Mean mass and charge numbers of zone `k` of `x`.
#[must_use]
pub fn abar_zbar(
    x: &spyres_next_engine::state::SpeciesMajor,
    k: usize,
) -> (f64, f64) {
    let (mut inv_a, mut z_over_a) = (0.0, 0.0);
    for s in 0..N_SPECIES {
        let xs = x.get(s, k);
        inv_a += xs / A[s];
        z_over_a += xs * Z[s] / A[s];
    }
    (1.0 / inv_a, z_over_a / inv_a)
}

/// A thermodynamic batch of the whole star from a state.
#[must_use]
pub fn thermo_batch(state: &State) -> ThermoBatch {
    let mut b = ThermoBatch::default();
    fill_thermo_batch(state, &mut b);
    b
}

/// Fills `b` with the thermodynamic batch of the whole star, reusing its
/// allocations.
pub fn fill_thermo_batch(state: &State, b: &mut ThermoBatch) {
    let nz = state.n_zones();
    b.first_zone = 0;
    b.ln_rho.clone_from(&state.ln_rho);
    b.ln_t.clone_from(&state.ln_t);
    b.x.clone_from(&state.x);
    b.abar.resize(nz, 0.0);
    b.zbar.resize(nz, 0.0);
    for k in 0..nz {
        (b.abar[k], b.zbar[k]) = abar_zbar(&state.x, k);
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
        }
    }
}

/// The structure equations.
#[derive(Debug, Clone)]
pub struct StarStructure {
    /// Convection settings.
    pub conv: Convection,
    /// Apply the grey boundary at the centre of the outer cell, at
    /// `tau = 2/3 + kap dm_0 / (8 pi R^2)` (default); `false` applies it at
    /// `tau = 2/3` to the outer cell's values (lab comparison).
    pub surface_half_cell: bool,
    network: Arc<CompiledNetwork>,
    eos: OracleEos,
    ln_rho_start: Vec<f64>,
    ln_t_start: Vec<f64>,
    rho_start: Vec<f64>,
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
    /// Specific energy of the step's start state, from its held
    /// microphysics (erg g^-1).
    e_held: Vec<f64>,
    /// Lab: record the step's energy budget in [`crate::diag`] at
    /// acceptance (kept in the private `budget` memory).
    pub record_budget: bool,
    budget: BudgetMemory,
    /// Lab fault injection: factor on the network's nuclear heating and its
    /// partials in these equations only (`1`, none, by default).
    pub eps_nuc_factor: f64,
    /// `L_nuc / L_surf` of the last network evaluation (bits of an `f64`),
    /// for the MESA limits' near-ZAMS gate (`#2226`): written after every
    /// evaluation, so after a try it holds the try's last iterate.
    pub lnuc_div_l: Option<Arc<AtomicU64>>,
    /// With the response corrector: the last composition pass's record
    /// ([`crate::response::structure_eps`]) replaces the network's
    /// `eps_nuc` and its partials (`#2226`).
    pub burn_record: Option<crate::response::SharedBurn>,
    /// The Ledoux composition term per face, published by the mixing at
    /// the start of each try (`#2225`, P3a); `None` under Schwarzschild.
    pub face_terms: Option<crate::ledoux::FaceTerms>,
    /// With remeshing, the remesh plan's slot for the last iterate
    /// ([`crate::remesh::StarMesh::iterate`]): `ln P` and `eps_nuc` per cell,
    /// written after every network evaluation, so after a step it holds the
    /// accepted try's last iterate (`#2225`).
    pub plan_iterate:
        Option<Arc<std::sync::Mutex<Option<crate::remesh::IterateRaw>>>>,
    /// The composition term held for this try's solve (empty: zero).
    glc: Vec<f64>,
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

/// Discrete gravitational energy `-sum_k G m_k dm_bar_k / r_k` over faces
/// (erg), with `dm_bar_k = (dm_{k-1} + dm_k) / 2` (`dm_0 / 2` at the
/// surface): the weights of the hydrostatic rows, for which
/// `dE_grav = sum P d(1/rho) dm` holds discretely to first order.
#[must_use]
pub fn grav_energy(dm: &[f64], ln_r: &[f64]) -> f64 {
    let m = face_masses(dm);
    let mut e = 0.0;
    for k in 0..dm.len() {
        let dm_bar = 0.5 * (if k > 0 { dm[k - 1] } else { 0.0 } + dm[k]);
        e -= G * m[k] * dm_bar / Exact::exp(ln_r[k]);
    }
    e
}

impl StarStructure {
    /// Structure equations with convection settings `conv`, the network
    /// `network` and the EOS `eos` (for the start-of-step energy).
    #[must_use]
    pub fn new(
        conv: Convection,
        network: Arc<CompiledNetwork>,
        eos: OracleEos,
    ) -> Self {
        Self {
            conv,
            surface_half_cell: true,
            network,
            eos,
            ln_rho_start: Vec::new(),
            ln_t_start: Vec::new(),
            rho_start: Vec::new(),
            l_scale: 1.0,
            e_start: Vec::new(),
            m_face: Vec::new(),
            record_budget: false,
            budget: BudgetMemory::default(),
            held_start_energy: true,
            e_held: Vec::new(),
            eps_nuc_factor: 1.0,
            lnuc_div_l: None,
            burn_record: None,
            face_terms: None,
            plan_iterate: None,
            glc: Vec::new(),
        }
    }

    fn network_at<P: MathPolicy>(
        &self,
        trial: &State,
        scratch: &mut StructureScratch,
        work: &mut CostCounters,
    ) -> Result<(), SolveError> {
        fill_thermo_batch(trial, &mut scratch.batch);
        timers::count(timers::Count::NetStructure, trial.n_zones() as u64);
        spyres_next_micro::chunked::eval_chunked::<P, CompiledNetwork>(
            &self.network,
            BatchKey::new(trial.model_number, 0),
            &scratch.batch,
            &mut scratch.net,
            &mut scratch.hints,
            work,
            spyres_next_micro::chunked::DEFAULT_CHUNK,
        )?;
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
        Ok(())
    }

    fn zone_const(&self, ctx_dt: f64, trial: &State, k: usize) -> ZoneConst {
        ZoneConst {
            k,
            dm: trial.dm[k],
            dm_out: if k > 0 { trial.dm[k - 1] } else { 0.0 },
            m_face: self.m_face[k],
            mass: self.m_face[0],
            e_start: self.e_start[k],
            rho_start: self.rho_start[k],
            dt: ctx_dt,
            l_scale: self.l_scale,
            conv: self.conv,
            glc: if self.glc.is_empty() {
                0.0
            } else {
                self.glc[k]
            },
            surface_half_cell: self.surface_half_cell,
        }
    }

    /// The owned row inputs of `ctx.zones` for [`rows_on_pool`], or `None`
    /// when the rows stay on the calling thread: a pool of one thread, a
    /// range of at most one task, or extras that heat (`#2225`).
    fn pool_inputs<E: Extras>(
        &self,
        ctx: &AssemblyCtx<'_, E>,
        cells: &CellData<'_>,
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
            .map(|k| self.zone_const(ctx.dt, ctx.trial, k))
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
        };
        for k in 0..map.region {
            let (abar, zbar) = abar_zbar(&trial.x, k);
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
            let (mut m, mut e, mut v) = (0.0, 0.0, 0.0);
            for p in map.starts[k]..map.starts[k + 1] {
                let mass = map.pieces[p].1;
                m += mass;
                e += mass * out.e.val[p];
                v += mass / Exact::exp(b.ln_rho[p]);
            }
            self.e_start[k] = e / m;
            self.rho_start[k] = m / v;
        }
        Ok(())
    }

    /// The held form of [`Self::remapped_start`]: the start-of-step
    /// energy of each rescaled cell is the mass-weighted mean of the held
    /// start energies of the cells its material came from (accreted
    /// material at the outer cell's), and its start density the mass
    /// harmonic mean of theirs. No EOS evaluation (`#2225`).
    fn remapped_held_start(&mut self, map: &MassMap) {
        for k in 0..map.region {
            let (mut m, mut e, mut v) = (0.0, 0.0, 0.0);
            for &(cell, mass) in &map.pieces[map.starts[k]..map.starts[k + 1]] {
                let j = cell.unwrap_or(0);
                m += mass;
                e += mass * self.e_held[j];
                v += mass / Exact::exp(self.ln_rho_start[j]);
            }
            self.e_start[k] = e / m;
            self.rho_start[k] = m / v;
        }
    }

    fn check_prepared(&self, nz: usize) -> Result<(), SolveError> {
        for v in [&self.rho_start, &self.e_start, &self.m_face] {
            if v.len() != nz {
                return Err(SolveError::Shape {
                    expected: nz,
                    got: v.len(),
                });
            }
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
        };
        Ok((0..nz)
            .map(|k| {
                let z = self.zone_const(dt, trial, k);
                zone_rows(
                    &z,
                    (k > 0).then(|| cells.plain::<P>(k - 1)),
                    cells.plain::<P>(k),
                    (k + 1 < nz).then(|| cells.plain::<P>(k + 1)),
                    extras,
                )
                .map(Real::val)
            })
            .collect())
    }

    /// The `L` scale of the luminosity rows (erg s^-1).
    #[must_use]
    pub fn l_scale(&self) -> f64 {
        self.l_scale
    }
}

impl Component for StarStructure {
    fn name(&self) -> &'static str {
        "star-structure"
    }

    fn on_accept(&mut self, accepted: &State) {
        if self.record_budget {
            if let Some(s) = self.budget_record(accepted) {
                crate::diag::set("energy", s);
            }
        }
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
            &thermo_batch(st),
            &mut out,
            &mut (),
            &mut CostCounters::default(),
        )
        .ok()?;
        let mass: f64 = st.dm.iter().sum();
        let loss = (b.mass - mass).max(0.0);
        let kept = b.e_grav + G * b.mass * loss / b.radius;
        let d_grav = grav_energy(&st.dm, &st.ln_r) - kept;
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
}

impl<P: MathPolicy> RowContributor<P> for StarStructure {
    type Scratch = StructureScratch;

    fn declare(&self, layout: &mut LayoutBuilder) -> Result<(), ConfigError> {
        declare_hydrostatic(layout)
    }

    fn prepare_structure(
        &mut self,
        _start: &State,
        trial: &State,
        products: &StepProducts,
        dt: f64,
        work: &mut CostCounters,
    ) -> Result<(), EngineError> {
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
        self.rho_start =
            self.ln_rho_start.iter().map(|v| Exact::exp(*v)).collect();
        if self.record_budget {
            self.budget.dt = dt;
            self.budget.rho_index.clone_from(&self.rho_start);
        }
        if self.held_start_energy {
            // The start state's own energy (its composition): the energy
            // released by the change of composition over the step enters
            // `e - e_start`, as in MESA's `dedt` form. No EOS evaluation.
            self.e_start.clone_from(&self.e_held);
            if let Some(map) = &products.mass_map {
                self.remapped_held_start(map);
            }
            return Ok(());
        }
        // Start-of-step energy at the start density and temperature with
        // the try's composition: one EOS batch.
        let mut b = thermo_batch(trial);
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
        if let Some(map) = &products.mass_map {
            self.remapped_start(map, trial, work)?;
        }
        Ok(())
    }

    /// Evaluates the network once per iterate, for the residual and the
    /// Jacobian, over the whole star.
    fn prepare_iterate<E: Extras>(
        &self,
        ctx: &AssemblyCtx<'_, E>,
        scratch: &mut StructureScratch,
        work: &mut CostCounters,
    ) -> Result<(), SolveError> {
        let _timer = timers::guard(Slot::Net);
        self.network_at::<P>(ctx.trial, scratch, work)?;
        if let Some(slot) = &self.plan_iterate {
            let (d, t) = (ctx.derived, ctx.trial);
            if let Ok(mut g) = slot.lock() {
                let v = g.get_or_insert_with(Default::default);
                v.ln_p.clone_from(&d.eos.ln_p);
                v.eps_nuc.clone_from(&scratch.net.eps_nuc);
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
        let o = Offsets::of(ctx.layout)?;
        let trial = ctx.trial;
        let nz = trial.n_zones();
        self.check_prepared(nz)?;
        let cells = CellData {
            trial,
            derived: ctx.derived,
            net: Some(&scratch.net),
        };
        if let Some((consts, packed)) = self.pool_inputs(ctx, &cells) {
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
                    .map(Real::val)
                },
            );
            for (k, rows) in ctx.zones.clone().zip(rows.iter().flatten()) {
                for (pos, r) in [o.rho, o.t, o.r, o.l].into_iter().zip(rows) {
                    f[k * NV + pos] += r;
                }
            }
            return Ok(());
        }
        for k in ctx.zones.clone() {
            let z = self.zone_const(ctx.dt, trial, k);
            let rows = zone_rows(
                &z,
                (k > 0).then(|| cells.plain::<P>(k - 1)),
                cells.plain::<P>(k),
                (k + 1 < nz).then(|| cells.plain::<P>(k + 1)),
                ctx.extras,
            );
            for (pos, r) in [o.rho, o.t, o.r, o.l].into_iter().zip(rows) {
                f[k * NV + pos] += r.val();
            }
        }
        Ok(())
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
        let o = Offsets::of(ctx.layout)?;
        let trial = ctx.trial;
        let nz = trial.n_zones();
        self.check_prepared(nz)?;
        let cells = CellData {
            trial,
            derived: ctx.derived,
            net: Some(&scratch.net),
        };
        if let Some((consts, packed)) = self.pool_inputs(ctx, &cells) {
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
                    .map(|r| r.d)
                },
            );
            for (k, rows) in ctx.zones.clone().zip(rows.iter().flatten()) {
                add_jacobian_rows(jac, k, o, rows);
            }
            return Ok(());
        }
        for k in ctx.zones.clone() {
            let z = self.zone_const(ctx.dt, trial, k);
            let rows = zone_rows(
                &z,
                (k > 0).then(|| cells.dual::<P>(k - 1, 0, o)),
                cells.dual::<P>(k, 1, o),
                (k + 1 < nz).then(|| cells.dual::<P>(k + 1, 2, o)),
                ctx.extras,
            );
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
        Ok(())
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
        self.ln_t_start.clone_from(&state.ln_t);
        self.rho_start = state.ln_rho.iter().map(|v| P::exp(*v)).collect();
        if self.held_start_energy {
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
        let l_max = state.lum.iter().fold(0.0_f64, |a, l| a.max(l.abs()));
        self.l_scale = l_max.max(1e-6 * L_SUN);
        if self.record_budget {
            self.budget.e_grav = grav_energy(&state.dm, &state.ln_r);
            self.budget.mass = state.dm.iter().sum();
            self.budget.radius = Exact::exp(state.ln_r[0]);
        }
        Ok(())
    }
}
