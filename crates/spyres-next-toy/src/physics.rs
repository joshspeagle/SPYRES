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
//! the split burn and mixing operators).
//!
//! Microphysics comes from the engine's shared providers ([`Derived`]: EOS
//! and opacity with their partials in `ln rho` and `ln T`, neutrinos) and
//! from this component's own network provider. The Jacobian is assembled
//! exactly by the chain rule through those partials, using a 12-partial
//! dual number over the three zones of the stencil; `delta = chi_T /
//! chi_rho`, which the EOS output does not carry, comes from the identity
//! `delta = rho T c_P grad_ad / P`.

use std::marker::PhantomData;

use spyres_next_engine::assembly::{AssemblyCtx, RowContributor};
use spyres_next_engine::error::{ConfigError, EngineError, SolveError};
use spyres_next_engine::extras::Extras;
use spyres_next_engine::kernel::ZoneSample;
use spyres_next_engine::micro::{Field, NetOut, Provider, ThermoBatch};
use spyres_next_engine::physics::{declare_hydrostatic, Physics};
use spyres_next_engine::state::{
    Derived, LayoutBuilder, State, StructVar, VarClass,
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
    conv: Convection,
    ln_mu: f64,
    ln_mu_out: f64,
}

/// The four residual rows of one zone, in the order
/// (hydrostatic, temperature gradient, radius, luminosity).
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
    let lumin = (own.lum - l_in - c(z.dm) * (own.eps + extra + eps_grav))
        / c(z.l_scale);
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
            let delta = |x: &Cell<R>, px: R| {
                (x.ln_rho + x.ln_t).exp() * x.cp * x.grad_ad / px
            };
            let delta_face = mix(delta(&o, p_out), delta(&own, p));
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
    let nz = state.n_zones();
    let mut abar = vec![0.0; nz];
    let mut zbar = vec![0.0; nz];
    for k in 0..nz {
        let (mut inv_a, mut z_over_a) = (0.0, 0.0);
        for s in 0..N_SPECIES {
            let x = state.x.get(s, k);
            inv_a += x / A[s];
            z_over_a += x * Z[s] / A[s];
        }
        abar[k] = 1.0 / inv_a;
        zbar[k] = z_over_a / inv_a;
    }
    ThermoBatch {
        first_zone: 0,
        ln_rho: state.ln_rho.clone(),
        ln_t: state.ln_t.clone(),
        abar,
        zbar,
        x: state.x.clone(),
    }
}

/// The toy structure equations.
#[derive(Debug, Clone)]
pub struct ToyStructure<P: MathPolicy> {
    /// Convection settings.
    pub conv: Convection,
    network: ToyNetwork,
    ln_rho_start: Vec<f64>,
    ln_t_start: Vec<f64>,
    rho_start: Vec<f64>,
    l_scale: f64,
    _policy: PhantomData<P>,
}

impl<P: MathPolicy> ToyStructure<P> {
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
            _policy: PhantomData,
        }
    }

    fn network_at(
        &self,
        trial: &State,
        work: &mut CostCounters,
    ) -> Result<NetOut, SolveError> {
        let mut out = NetOut::default();
        Provider::<P>::eval_batch(
            &self.network,
            &thermo_batch(trial),
            &mut out,
            &mut (),
            work,
        )?;
        Ok(out)
    }

    fn zone_const(
        &self,
        ctx_dt: f64,
        trial: &State,
        m: &[f64],
        k: usize,
    ) -> ZoneConst {
        ZoneConst {
            k,
            dm: trial.dm[k],
            dm_out: if k > 0 { trial.dm[k - 1] } else { 0.0 },
            m_face: m[k],
            mass: m[0],
            e_start: self.e_start(trial, k),
            rho_start: self.rho_start[k],
            dt: ctx_dt,
            l_scale: self.l_scale,
            conv: self.conv,
            ln_mu: ln_mu::<P>(trial, k),
            ln_mu_out: if k > 0 { ln_mu::<P>(trial, k - 1) } else { 0.0 },
        }
    }

    /// Start-of-step specific energy of cell `k` with the trial's
    /// composition (erg g^-1).
    fn e_start(&self, trial: &State, k: usize) -> f64 {
        let mut x = [0.0; N_SPECIES];
        for (s, xs) in x.iter_mut().enumerate() {
            *xs = trial.x.get(s, k);
        }
        eos(
            Plain::<P>::new(self.ln_rho_start[k]),
            Plain::new(self.ln_t_start[k]),
            inv_mu(&x),
        )
        .e
        .val()
    }

    fn check_prepared(&self, nz: usize) -> Result<(), SolveError> {
        if self.rho_start.len() == nz {
            Ok(())
        } else {
            Err(SolveError::Shape {
                expected: nz,
                got: self.rho_start.len(),
            })
        }
    }
}

impl<P: MathPolicy> Component for ToyStructure<P> {
    fn name(&self) -> &'static str {
        "toy-structure"
    }
}

impl<P: MathPolicy> RowContributor for ToyStructure<P> {
    fn declare(&self, layout: &mut LayoutBuilder) -> Result<(), ConfigError> {
        declare_hydrostatic(layout)
    }

    fn residual<E: Extras>(
        &self,
        ctx: &AssemblyCtx<'_, E>,
        _x: &[f64],
        f: &mut [f64],
        work: &mut CostCounters,
    ) -> Result<(), SolveError> {
        let o = Offsets::of(ctx.layout)?;
        let trial = ctx.trial;
        let nz = trial.n_zones();
        self.check_prepared(nz)?;
        let net = self.network_at(trial, work)?;
        let cells = CellData {
            trial,
            derived: ctx.derived,
            net: &net,
        };
        let m = face_masses(&trial.dm);
        for k in 0..nz {
            let z = self.zone_const(ctx.dt, trial, &m, k);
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
        work: &mut CostCounters,
    ) -> Result<(), SolveError> {
        let o = Offsets::of(ctx.layout)?;
        let trial = ctx.trial;
        let nz = trial.n_zones();
        self.check_prepared(nz)?;
        let net = self.network_at(trial, work)?;
        let cells = CellData {
            trial,
            derived: ctx.derived,
            net: &net,
        };
        let m = face_masses(&trial.dm);
        for k in 0..nz {
            let z = self.zone_const(ctx.dt, trial, &m, k);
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

impl<P: MathPolicy> Physics<P> for ToyStructure<P> {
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
