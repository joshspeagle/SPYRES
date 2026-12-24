// SPDX-License-Identifier: GPL-3.0-or-later
//! Structure equations of the toy star: a Lagrangian, hydrostatic,
//! backward-Euler discretisation on a staggered mesh.
//!
//! Zone `k = 0` is the surface and `k = n - 1` the centre. Cell `k` holds
//! `dm_k`, `ln rho_k`, `ln T_k` and the composition; its outer face holds
//! `ln r_k` and `L_k`; the inner face of the centre cell has `r = L = 0`.
//! `m_k = sum_{j >= k} dm_j` is the mass inside face `k`. Four rows per
//! zone, at the block positions of the unknowns they pair with:
//!
//! - **radius** (`ln r`): `ln r_k - ln(r_{k+1}^3 + 3 dm_k / (4 pi rho_k)) / 3`;
//! - **luminosity** (`L`): `(L_k - L_{k+1} - dm_k (eps_nuc - eps_nu +
//!   eps_extra + eps_grav)) / L_scale`, with the backward-Euler
//!   `eps_grav = -(e_k - e_k^n) / dt + (P_k / rho_k^2)(rho_k - rho_k^n) / dt`,
//!   where `e_k^n = e(rho_k^n, T_k^n, X_k)` is the start-of-step energy
//!   re-evaluated with the composition after the split burn and mixing.
//!   Mixing can change a cell's composition by a finite amount however
//!   short the step (a convective boundary engulfing a cell), and with the
//!   old composition in `e_k^n` that jump would enter `eps_grav` as
//!   `Delta e / dt` and make short steps unsolvable;
//! - **hydrostatic** (`ln rho`), for `k >= 1`:
//!   `ln P_{k-1} - ln P_k + G m_k dm_bar / (4 pi r_k^4 P_face)` with
//!   `dm_bar = (dm_{k-1} + dm_k) / 2`; for `k = 0`, `ln P_0` minus the grey
//!   boundary pressure at the centre of cell 0 ([`crate::atm::grey`]);
//! - **temperature gradient** (`ln T`), for `k >= 1`:
//!   `ln T_{k-1} - ln T_k - grad_T (ln P_{k-1} - ln P_k)` with `grad_T`
//!   from [`crate::mlt::mlt`] at the face; for `k = 0`, `ln T_0` minus the
//!   grey boundary temperature.
//!
//! Face values interpolate linearly in mass between the two cell centres
//! (`f_face = (f_{k-1} dm_k + f_k dm_{k-1}) / (dm_{k-1} + dm_k)`; in `ln`
//! for `T` and `rho`). All rows are dimensionless and of order one per unit
//! change of the unknowns (`L_scale` is the largest `|L|` at the start of
//! the step). Composition is held fixed during the solve (it is advanced by
//! the split burn and mixing operators), so `e_k^n`, `ln mu` and the face
//! masses are computed once per try, in `prepare_structure`.
//!
//! Microphysics comes from the engine's shared providers ([`Derived`]: EOS
//! and opacity with their partials in `ln rho` and `ln T`, neutrinos) and
//! from this component's own network provider. The Jacobian is assembled
//! exactly by the chain rule through those partials, using a 12-partial
//! dual number over the three zones of the stencil; `delta = chi_T /
//! chi_rho` comes from the EOS output with its partials. The network
//! output and its batch live in the engine-owned scratch, so the zone
//! loops allocate nothing per call.

use spyres_next_engine::assembly::{AssemblyCtx, RowContributor};
use spyres_next_engine::error::{ConfigError, EngineError, SolveError};
use spyres_next_engine::extras::Extras;
use spyres_next_engine::kernel::ZoneSample;
use spyres_next_engine::micro::{
    BatchKey, Field, NetOut, Provider, ThermoBatch,
};
use spyres_next_engine::newton::UNIT_ROUNDOFF;
use spyres_next_engine::physics::{declare_hydrostatic, Physics};
use spyres_next_engine::products::StepProducts;
use spyres_next_engine::state::{
    Derived, Layout, LayoutBuilder, State, StructVar, VarClass,
};
use spyres_next_engine::Component;
use spyres_next_num::{
    BlockTridiagonal, CostCounters, MathPolicy, Plain, Real,
};

use crate::atm::grey;
use crate::consts::{FOUR_PI, G, L_SUN};
use crate::dual::Dual;
use crate::eos::eos;
use crate::mlt::{mlt, Convection, FaceIn};
use crate::network::ToyNetwork;
use crate::species::{inv_mu, A, N_SPECIES, Z};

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
struct Cell<R> {
    ln_rho: R,
    ln_t: R,
    ln_p: R,
    e: R,
    grad_ad: R,
    cp: R,
    delta: R,
    kap: R,
    eps: R,
    ln_r: R,
    lum: R,
}

/// Per-iteration microphysics of every cell, values and partials.
struct CellData<'a> {
    trial: &'a State,
    derived: &'a Derived,
    net: &'a NetOut,
}

impl CellData<'_> {
    fn plain<P: MathPolicy>(&self, k: usize) -> Cell<Plain<P>> {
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
            eps: Plain::new(self.net.eps_nuc.val[k] - d.neu.eps_neu.val[k]),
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
        let n = &self.net.eps_nuc;
        let nu = &d.neu.eps_neu;
        Cell {
            ln_rho: D12::var(self.trial.ln_rho[k], sr),
            ln_t: D12::var(self.trial.ln_t[k], st),
            ln_p: lift(&d.eos.ln_p),
            e: lift(&d.eos.e),
            grad_ad: lift(&d.eos.grad_ad),
            cp: lift(&d.eos.cp),
            delta: lift(&d.eos.delta),
            kap: lift(&d.kap.kap),
            eps: D12::with_partials(
                n.val[k] - nu.val[k],
                &[sr, st],
                &[n.d_ln_rho[k] - nu.d_ln_rho[k], n.d_ln_t[k] - nu.d_ln_t[k]],
            ),
            ln_r: D12::var(self.trial.ln_r[k], s * NV + o.r),
            lum: D12::var(self.trial.lum[k], s * NV + o.l),
        }
    }
}

/// Constants of one zone's rows.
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
    /// Factor applied to the luminosity row ([`EnergyScale`]).
    l_weight: f64,
    conv: Convection,
    ln_mu: f64,
    ln_mu_out: f64,
}

/// The four residual rows of one zone, in the order
/// (hydrostatic, temperature gradient, radius, luminosity).
///
/// `dl`, when given, is the zone's luminosity increment `L_k - L_{k+1}`
/// carried as an eliminated unknown ([`LumForm::Increment`]); otherwise the
/// row differences the face luminosities.
fn zone_rows<R: Real, E: Extras>(
    z: &ZoneConst,
    out: Option<Cell<R>>,
    own: Cell<R>,
    inn: Option<Cell<R>>,
    dl: Option<R>,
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
        + p / (rho * rho) * (rho - c(z.rho_start)) / c(z.dt);
    let sample = ZoneSample {
        k: z.k,
        dm: z.dm,
        ln_rho: own.ln_rho,
        ln_t: own.ln_t,
        ln_r: own.ln_r,
        lum: own.lum,
    };
    let extra = extras.extra_heat(&sample).unwrap_or(c(0.0));
    let dl = dl.unwrap_or(own.lum - l_in);
    let lumin = (dl - c(z.dm) * (own.eps + extra + eps_grav))
        / c(z.l_scale / z.l_weight);
    let (hydro, tgrad) = match out {
        None => {
            // Grey boundary condition at the centre of cell 0.
            let r2 = (c(2.0) * own.ln_r).exp();
            let tau = c(2.0 / 3.0) + own.kap * c(z.dm / (2.0 * FOUR_PI)) / r2;
            let bc = grey(z.mass, own.ln_r, own.lum, own.kap, tau);
            (own.ln_p - bc.ln_p, own.ln_t - bc.ln_t)
        }
        Some(o) => {
            let (wo, wi) =
                (z.dm / (z.dm_out + z.dm), z.dm_out / (z.dm_out + z.dm));
            let mix = |a: R, b: R| c(wo) * a + c(wi) * b;
            let p_out = o.ln_p.exp();
            let p_face = mix(p_out, p);
            let r = own.ln_r.exp();
            let r2 = r * r;
            let dm_bar = 0.5 * (z.dm_out + z.dm);
            let hydro = o.ln_p - own.ln_p
                + c(G * z.m_face * dm_bar / FOUR_PI) / (r2 * r2 * p_face);
            let t_face = mix(o.ln_t, own.ln_t).exp();
            let rho_face = mix(o.ln_rho, own.ln_rho).exp();
            let delta_face = mix(o.delta, own.delta);
            let face = FaceIn {
                t: t_face,
                rho: rho_face,
                p: p_face,
                kap: mix(o.kap, own.kap),
                cp: mix(o.cp, own.cp),
                grad_ad: mix(o.grad_ad, own.grad_ad),
                delta: delta_face,
                b_ledoux: z.conv.b_term(
                    z.ln_mu_out,
                    z.ln_mu,
                    o.ln_p,
                    own.ln_p,
                    delta_face,
                ),
                m: z.m_face,
                r,
                lum: own.lum,
            };
            let grad = mlt(&face, z.conv.alpha).grad_t;
            let tgrad = o.ln_t - own.ln_t - grad * (o.ln_p - own.ln_p);
            (hydro, tgrad)
        }
    };
    [hydro, tgrad, radius, lumin]
}

/// Block position of `L` in `layout` (the toy always declares it).
fn lum_offset(layout: &Layout) -> usize {
    layout
        .offset(VarClass::Structure(StructVar::Lum))
        .unwrap_or(NV - 1)
}

/// Link residual `C_k = L_k - L_{k+1} - dL_k` of zone `k`.
fn link(x: &[f64], y: &[f64], nb: usize, l: usize, k: usize) -> f64 {
    let inner = if k + 1 < y.len() {
        x[(k + 1) * nb + l]
    } else {
        0.0
    };
    (x[k * nb + l] - inner) - y[k]
}

/// `ln mu` of cell `k` of `state`.
fn ln_mu<P: MathPolicy>(state: &State, k: usize) -> f64 {
    let mut x = [0.0; N_SPECIES];
    for (s, xs) in x.iter_mut().enumerate() {
        *xs = state.x.get(s, k);
    }
    -P::ln(inv_mu(&x))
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

/// A thermodynamic batch of the whole star from a state, with the
/// engine's mean mass and charge numbers.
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
        let (mut inv_a, mut z_over_a) = (0.0, 0.0);
        for s in 0..N_SPECIES {
            let x = state.x.get(s, k);
            inv_a += x / A[s];
            z_over_a += x * Z[s] / A[s];
        }
        b.abar[k] = 1.0 / inv_a;
        b.zbar[k] = z_over_a / inv_a;
    }
}

/// Working storage of [`ToyStructure`], owned by the engine: the network
/// batch and output of the current iterate.
#[derive(Debug, Clone, Default)]
pub struct StructureScratch {
    batch: ThermoBatch,
    net: NetOut,
}

/// The toy structure equations.
#[derive(Debug, Clone)]
pub struct ToyStructure {
    /// Convection settings.
    pub conv: Convection,
    network: ToyNetwork,
    ln_rho_start: Vec<f64>,
    ln_t_start: Vec<f64>,
    rho_start: Vec<f64>,
    l_scale: f64,
    /// Per try: start-of-step specific energy with the try's composition
    /// (erg g^-1), `ln mu`, and the mass inside each face (g).
    e_start: Vec<f64>,
    ln_mu: Vec<f64>,
    m_face: Vec<f64>,
    /// How the luminosity row reads the luminosity (`#2224`).
    pub lum_form: LumForm,
    /// Scaling of the luminosity row (`#2224`).
    pub energy_scale: EnergyScale,
    /// Per try: the factor of each zone's luminosity row.
    l_weight: Vec<f64>,
}

/// How the luminosity row reads the luminosity (`#2224`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LumForm {
    /// `L_k - L_{k+1}` from the stored face luminosities.
    #[default]
    Face,
    /// The increment `dL_k = L_k - L_{k+1}` carried as an eliminated
    /// Newton unknown, so the row is not limited by the rounding of `L_k`.
    Increment,
}

/// Scaling of the luminosity row (`#2224`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EnergyScale {
    /// Divided by `L_scale`, the largest `|L|` at the start of the step.
    #[default]
    Unit,
    /// MESA's energy-equation scaling (`star_utils.f90:3678-3696` at tag
    /// `26.4.1`, `dedt_eqn_r_scale = 1d8`): the row times
    /// `L_scale scal_k / dm_k` with `scal_k = min(c_k, 1e8 e_k^n dm_k /
    /// E^n) dt / e_k^n`, `c_k = 1e-6` at the surface and 1 elsewhere, and
    /// `E^n = sum_k e_k^n dm_k` (with the try's composition). A residual
    /// test on this scaling sees the luminosity rounding as MESA does.
    Mesa,
}

impl ToyStructure {
    /// Structure equations with convection settings `conv`.
    #[must_use]
    pub fn new(conv: Convection) -> Self {
        Self {
            conv,
            network: ToyNetwork,
            ln_rho_start: Vec::new(),
            ln_t_start: Vec::new(),
            rho_start: Vec::new(),
            l_scale: 1.0,
            e_start: Vec::new(),
            ln_mu: Vec::new(),
            m_face: Vec::new(),
            lum_form: LumForm::Face,
            energy_scale: EnergyScale::Unit,
            l_weight: Vec::new(),
        }
    }

    /// The same equations with luminosity form `lum_form` and row scaling
    /// `energy_scale`.
    #[must_use]
    pub const fn with_lum(
        mut self,
        lum_form: LumForm,
        energy_scale: EnergyScale,
    ) -> Self {
        self.lum_form = lum_form;
        self.energy_scale = energy_scale;
        self
    }

    /// Derivative of zone `k`'s luminosity row with respect to its
    /// increment, in the residual's units times the layout's row scale
    /// (`l` is the block position of `L`); valid after
    /// `prepare_structure`.
    #[must_use]
    pub fn row_per_increment(
        &self,
        layout: &Layout,
        l: usize,
        k: usize,
    ) -> f64 {
        self.l_weight[k] / self.l_scale * layout.row_scale(l)
    }

    fn network_at<P: MathPolicy>(
        &self,
        trial: &State,
        scratch: &mut StructureScratch,
        work: &mut CostCounters,
    ) -> Result<(), SolveError> {
        fill_thermo_batch(trial, &mut scratch.batch);
        Provider::<P>::eval_batch(
            &self.network,
            BatchKey::new(trial.model_number, 0),
            &scratch.batch,
            &mut scratch.net,
            &mut (),
            work,
        )?;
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
            l_weight: self.l_weight[k],
            conv: self.conv,
            ln_mu: self.ln_mu[k],
            ln_mu_out: if k > 0 { self.ln_mu[k - 1] } else { 0.0 },
        }
    }

    fn check_prepared(&self, nz: usize) -> Result<(), SolveError> {
        for v in [
            &self.rho_start,
            &self.e_start,
            &self.ln_mu,
            &self.m_face,
            &self.l_weight,
        ] {
            if v.len() != nz {
                return Err(SolveError::Shape {
                    expected: nz,
                    got: v.len(),
                });
            }
        }
        Ok(())
    }
}

/// Start-of-step specific energy of cell `k` (erg g^-1) at the start-of-step
/// `ln rho` and `ln T` with the composition of `trial`.
fn e_start_of<P: MathPolicy>(
    ln_rho: f64,
    ln_t: f64,
    trial: &State,
    k: usize,
) -> f64 {
    let mut x = [0.0; N_SPECIES];
    for (s, xs) in x.iter_mut().enumerate() {
        *xs = trial.x.get(s, k);
    }
    eos(Plain::<P>::new(ln_rho), Plain::new(ln_t), inv_mu(&x))
        .e
        .val()
}

impl Component for ToyStructure {
    fn name(&self) -> &'static str {
        "toy-structure"
    }
}

impl<P: MathPolicy> RowContributor<P> for ToyStructure {
    type Scratch = StructureScratch;

    fn declare(&self, layout: &mut LayoutBuilder) -> Result<(), ConfigError> {
        declare_hydrostatic(layout)
    }

    fn prepare_structure(
        &mut self,
        _start: &State,
        trial: &State,
        _products: &StepProducts,
        dt: f64,
        _work: &mut CostCounters,
    ) -> Result<(), EngineError> {
        let nz = trial.n_zones();
        if self.ln_rho_start.len() != nz {
            return Err(EngineError::Component {
                component: "toy-structure",
                message: format!(
                    "prepared for {} zones, the trial has {nz}",
                    self.ln_rho_start.len()
                ),
            });
        }
        self.e_start.clear();
        self.e_start.extend((0..nz).map(|k| {
            e_start_of::<P>(self.ln_rho_start[k], self.ln_t_start[k], trial, k)
        }));
        self.ln_mu.clear();
        self.ln_mu.extend((0..nz).map(|k| ln_mu::<P>(trial, k)));
        self.m_face = face_masses(&trial.dm);
        self.l_weight.clear();
        match self.energy_scale {
            EnergyScale::Unit => self.l_weight.resize(nz, 1.0),
            EnergyScale::Mesa => {
                let e_int: f64 = self
                    .e_start
                    .iter()
                    .zip(&trial.dm)
                    .map(|(e, m)| e * m)
                    .sum();
                self.l_weight.extend((0..nz).map(|k| {
                    let (e, dm) = (self.e_start[k], trial.dm[k]);
                    let c = if k == 0 { 1e-6 } else { 1.0 };
                    let scal = (1e8 * e * dm / e_int).min(c) * dt / e;
                    self.l_scale * scal / dm
                }));
            }
        }
        Ok(())
    }

    fn eliminated_per_zone(&self) -> usize {
        usize::from(self.lum_form == LumForm::Increment)
    }

    fn init_eliminated(
        &self,
        layout: &Layout,
        _start: &State,
        x: &[f64],
        y: &mut [f64],
    ) {
        let (nb, l) = (layout.block_size(), lum_offset(layout));
        let nz = y.len();
        for k in 0..nz {
            let inner = if k + 1 < nz { x[(k + 1) * nb + l] } else { 0.0 };
            y[k] = x[k * nb + l] - inner;
        }
    }

    fn condense(
        &self,
        layout: &Layout,
        _start: &State,
        x: &[f64],
        y: &[f64],
        _jac: &BlockTridiagonal,
        rhs: &mut [f64],
    ) {
        let (nb, l) = (layout.block_size(), lum_offset(layout));
        for k in 0..y.len() {
            let a = self.row_per_increment(layout, l, k);
            rhs[k * nb + l] -= a * link(x, y, nb, l, k);
        }
    }

    fn recover(
        &self,
        layout: &Layout,
        _start: &State,
        x: &[f64],
        dx: &[f64],
        step_fraction: f64,
        y: &mut [f64],
    ) {
        let (nb, l) = (layout.block_size(), lum_offset(layout));
        let nz = y.len();
        for k in 0..nz {
            let c = link(x, y, nb, l, k);
            let inner = if k + 1 < nz {
                dx[(k + 1) * nb + l]
            } else {
                0.0
            };
            y[k] += (dx[k * nb + l] - inner) + step_fraction * c;
        }
    }

    /// The representation floor counts `|a_k| u (|L_k| + |L_{k+1}|)` for
    /// the luminosity row's face luminosities; with the increment carried,
    /// the row reads `dL_k` instead, rounded once when stored and once when
    /// the row adds it to the source terms, so that share becomes
    /// `2 |a_k| u |dL_k|`.
    fn adjust_floor(
        &self,
        layout: &Layout,
        _start: &State,
        x: &[f64],
        y: &[f64],
        _jac: &BlockTridiagonal,
        floor: &mut [f64],
    ) {
        let (nb, l) = (layout.block_size(), lum_offset(layout));
        let nz = y.len();
        for k in 0..nz {
            let a = self.row_per_increment(layout, l, k).abs();
            let inner = if k + 1 < nz {
                x[(k + 1) * nb + l].abs()
            } else {
                0.0
            };
            let face = a * UNIT_ROUNDOFF * (x[k * nb + l].abs() + inner);
            let own = 2.0 * a * UNIT_ROUNDOFF * y[k].abs();
            let i = k * nb + l;
            floor[i] = (floor[i] - face).max(0.0) + own;
        }
    }

    /// Evaluates the network once per iterate, for the residual and the
    /// Jacobian. It covers the whole star even when the zone range is a
    /// part of it (the toy evaluates every zone).
    fn prepare_iterate<E: Extras>(
        &self,
        ctx: &AssemblyCtx<'_, E>,
        scratch: &mut StructureScratch,
        work: &mut CostCounters,
    ) -> Result<(), SolveError> {
        self.network_at::<P>(ctx.trial, scratch, work)
    }

    fn residual<E: Extras>(
        &self,
        ctx: &AssemblyCtx<'_, E>,
        _x: &[f64],
        f: &mut [f64],
        scratch: &mut StructureScratch,
        _work: &mut CostCounters,
    ) -> Result<(), SolveError> {
        let o = Offsets::of(ctx.layout)?;
        let trial = ctx.trial;
        let nz = trial.n_zones();
        self.check_prepared(nz)?;
        let cells = CellData {
            trial,
            derived: ctx.derived,
            net: &scratch.net,
        };
        for k in ctx.zones.clone() {
            let z = self.zone_const(ctx.dt, trial, k);
            let dl = (!ctx.eliminated.is_empty())
                .then(|| Plain::<P>::new(ctx.eliminated[k]));
            let rows = zone_rows(
                &z,
                (k > 0).then(|| cells.plain::<P>(k - 1)),
                cells.plain::<P>(k),
                (k + 1 < nz).then(|| cells.plain::<P>(k + 1)),
                dl,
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
        let o = Offsets::of(ctx.layout)?;
        let trial = ctx.trial;
        let nz = trial.n_zones();
        self.check_prepared(nz)?;
        let cells = CellData {
            trial,
            derived: ctx.derived,
            net: &scratch.net,
        };
        for k in ctx.zones.clone() {
            let z = self.zone_const(ctx.dt, trial, k);
            let rows = zone_rows(
                &z,
                (k > 0).then(|| cells.dual::<P>(k - 1, 0, o)),
                cells.dual::<P>(k, 1, o),
                (k + 1 < nz).then(|| cells.dual::<P>(k + 1, 2, o)),
                // The condensed Jacobian: `d(dL_k)/dx` is the derivative of
                // `L_k - L_{k+1}`, so the face form gives it exactly.
                None,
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

impl<P: MathPolicy> Physics<P> for ToyStructure {
    fn prepare(
        &mut self,
        state: &State,
        derived: &Derived,
        _work: &mut CostCounters,
    ) -> Result<(), EngineError> {
        let nz = state.n_zones();
        if derived.eos.e.val.len() != nz {
            return Err(EngineError::Component {
                component: "toy-structure",
                message: format!(
                    "derived data has {} zones for a {nz}-zone state",
                    derived.eos.e.val.len()
                ),
            });
        }
        self.ln_rho_start.clone_from(&state.ln_rho);
        self.ln_t_start.clone_from(&state.ln_t);
        self.rho_start = state.ln_rho.iter().map(|v| P::exp(*v)).collect();
        let l_max = state.lum.iter().fold(0.0_f64, |a, l| a.max(l.abs()));
        self.l_scale = l_max.max(1e-6 * L_SUN);
        Ok(())
    }
}
