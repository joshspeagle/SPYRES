// SPDX-License-Identifier: GPL-3.0-or-later
//! Point physics: everything the stellar equations need at one
//! `(ln rho, ln T, X)`, with partials in `ln rho` and `ln T`.
// The test gas is a second source of physics that a normal build leaves out.
#![cfg_attr(not(test), allow(clippy::infallible_destructuring_match))]

use spyres_chem::{
    get_composition_info_from_props, NuclideCatalog, SpeciesProps,
};
use spyres_kap::KapConfig;
use spyres_neu::{neu_get, NeuFlags};
use spyres_next_eos::fast::{opacity_inputs, write_eos_out};
use spyres_next_eos::FastEos;
use spyres_next_kap::fast::{FastKap, Routes, Thermo};
use spyres_next_net::provider::{CompiledNetwork, NetWorkspace, ZoneNet};
use spyres_next_num::{Exact, MathPolicy};

const LN10: f64 = std::f64::consts::LN_10;
/// Below this temperature (K) thermal neutrino losses are zero, as in MESA
/// (`neu/public/neu_def.f90:24`).
const T_MIN_NEU: f64 = 1.0e7;

/// Scalar quantities per point, each with value, `d/d ln rho`, `d/d ln T`:
/// `ln P` (total, cgs), `e` (erg/g), `s` (erg/g/K), `grad_ad`, `cp`
/// (erg/g/K), `chi_rho`, `chi_T`, `Gamma1`, `kappa` (cm^2/g), `eps_nuc`
/// (erg/g/s, reaction neutrinos already removed), `eps_nu` (thermal
/// neutrinos, erg/g/s, positive as a loss).
pub const N_SCALAR: usize = 11;

/// The physics of one star: gas, opacity, network, neutrinos.
#[derive(Debug)]
pub struct Physics {
    source: Source,
    /// Atomic mass of each species.
    masses: Vec<f64>,
    /// Burning and neutrinos are left out below this `ln T`.
    ln_t_burn: f64,
}

#[derive(Debug)]
enum Source {
    Tables(Box<Tables>),
    /// A gas in closed form, for tests that need no tables.
    #[cfg(test)]
    Toy(crate::toy::Gas),
}

#[derive(Debug)]
struct Tables {
    eos: FastEos,
    kap: FastKap,
    net: CompiledNetwork,
    props: SpeciesProps,
}

impl Physics {
    /// Physics of the closed-form test gas.
    #[cfg(test)]
    pub(crate) fn toy(gas: crate::toy::Gas) -> Self {
        Self {
            source: Source::Toy(gas),
            masses: crate::toy::MASS.to_vec(),
            ln_t_burn: LN_T_BURN,
        }
    }

    /// Physics for the network file `net` and base metallicity `zbase`,
    /// every other setting at MESA's default.
    ///
    /// # Errors
    /// When a table or the network cannot be loaded.
    pub fn new(net: &str, zbase: f64) -> Result<Self, String> {
        let net = CompiledNetwork::from_name(net)
            .map_err(|e| format!("network: {e:?}"))?;
        let chem_id = net.general_info().chem_id.clone();
        let props =
            SpeciesProps::from_catalog(NuclideCatalog::builtin_ref(), &chem_id)
                .map_err(|e| format!("species: {e:?}"))?;
        let cfg = KapConfig {
            zbase,
            ..KapConfig::default()
        };
        Ok(Self {
            masses: net.species().iter().map(|s| s.a).collect(),
            source: Source::Tables(Box::new(Tables {
                eos: FastEos::new(chem_id.clone())
                    .map_err(|e| format!("eos: {e:?}"))?,
                kap: FastKap::new(&cfg, &chem_id)
                    .map_err(|e| format!("opacity: {e:?}"))?,
                net,
                props,
            })),
            ln_t_burn: LN_T_BURN,
        })
    }

    /// Leaves out burning and neutrinos below `t` (K); 1e6 at first.
    pub fn set_burning_floor(&mut self, t: f64) {
        self.ln_t_burn = Exact::ln(t);
    }

    /// Number of species.
    #[must_use]
    pub fn n_species(&self) -> usize {
        match &self.source {
            Source::Tables(t) => t.net.n_species(),
            #[cfg(test)]
            Source::Toy(_) => NX,
        }
    }

    /// Species names in network order.
    #[must_use]
    pub fn names(&self) -> Vec<String> {
        match &self.source {
            Source::Tables(t) => {
                t.net.species().iter().map(|s| s.name.clone()).collect()
            }
            #[cfg(test)]
            Source::Toy(_) => NAMES.map(String::from).to_vec(),
        }
    }

    /// Values written per point: the scalars with partials, then `dX/dt`
    /// (1/s) with partials, `3 (N_SCALAR + n_species)` in all.
    #[must_use]
    pub fn n_out(&self) -> usize {
        3 * (N_SCALAR + self.n_species())
    }

    /// Fresh network buffers, where there is a network.
    #[must_use]
    pub fn workspace(&self) -> Option<NetWorkspace> {
        match &self.source {
            Source::Tables(t) => Some(t.net.workspace()),
            #[cfg(test)]
            Source::Toy(_) => None,
        }
    }

    /// Evaluates one point into `out` (length [`Physics::n_out`]).
    ///
    /// # Errors
    /// When a table does not cover the point.
    ///
    /// # Panics
    /// When `out` is too short.
    pub fn eval(
        &self,
        ln_rho: f64,
        ln_t: f64,
        x: &[f64],
        ws: &mut Option<NetWorkspace>,
        zn: &mut ZoneNet,
        out: &mut [f64],
    ) -> Result<(), String> {
        let eta = self.gas_part(ln_rho, ln_t, x, out)?;
        self.burn_part(ln_rho, ln_t, x, eta, ws, zn, out)
    }

    fn eval_part(
        &self,
        ln_rho: f64,
        ln_t: f64,
        x: &[f64],
        burn: bool,
        sc: &mut Scratch,
    ) -> Result<(), String> {
        let eta = self.gas_part(ln_rho, ln_t, x, &mut sc.out)?;
        if burn {
            let (ws, zn, out) = (&mut sc.ws, &mut sc.zn, &mut sc.out);
            self.burn_part(ln_rho, ln_t, x, eta, ws, zn, out)?;
        }
        Ok(())
    }

    fn gas_part(
        &self,
        ln_rho: f64,
        ln_t: f64,
        x: &[f64],
        out: &mut [f64],
    ) -> Result<[f64; 3], String> {
        let tab = match &self.source {
            Source::Tables(t) => t,
            #[cfg(test)]
            Source::Toy(g) => {
                g.gas(ln_rho, ln_t, x, out);
                return Ok([0.0; 3]);
            }
        };
        let z = tab
            .eos
            .eval_zone(ln_rho, ln_t, x, 0)
            .map_err(|e| format!("eos: {e:?}"))?;
        let mut b = one_point();
        write_eos_out(&mut b, 0, ln_t, &z);
        for (i, f) in [
            &b.ln_p, &b.e, &b.s, &b.grad_ad, &b.cp, &b.chi_rho, &b.chi_t,
            &b.gamma1,
        ]
        .into_iter()
        .enumerate()
        {
            out[3 * i] = f.val[0];
            out[3 * i + 1] = f.d_ln_rho[0];
            out[3 * i + 2] = f.d_ln_t[0];
        }
        let (lnfree_e, eta) = opacity_inputs(&z);
        let th = Thermo {
            log_rho: ln_rho / LN10,
            log_t: ln_t / LN10,
            lnfree_e,
            eta,
        };
        let [k, kr, kt] = tab
            .kap
            .eval_kap(x, &th, &mut Routes::default())
            .map_err(|e| format!("opacity: {e:?}"))?;
        out[24..27].copy_from_slice(&[k, k * kr, k * kt]);
        Ok(eta)
    }

    #[allow(clippy::too_many_arguments)]
    fn burn_part(
        &self,
        ln_rho: f64,
        ln_t: f64,
        x: &[f64],
        eta: [f64; 3],
        ws: &mut Option<NetWorkspace>,
        zn: &mut ZoneNet,
        out: &mut [f64],
    ) -> Result<(), String> {
        let tab = match &self.source {
            Source::Tables(t) => t,
            #[cfg(test)]
            Source::Toy(g) => {
                g.burn(ln_rho, ln_t, x, zn, out);
                return Ok(());
            }
        };
        let ws = ws.as_mut().ok_or("no network buffers")?;
        let c = get_composition_info_from_props(&tab.props, x, true);
        tab.net
            .eval_zone::<Exact>(ws, x, ln_rho, ln_t, c.abar, c.zbar, eta, zn)
            .map_err(|e| format!("network: {e:?}"))?;
        out[27..30].copy_from_slice(&[
            zn.eps_nuc,
            zn.d_eps_d_ln_rho,
            zn.d_eps_d_ln_t,
        ]);
        let t = Exact::exp(ln_t);
        let mut nu = [0.0; 3];
        if t >= T_MIN_NEU {
            let rho = Exact::exp(ln_rho);
            let r = neu_get(
                Some(t),
                Some(ln_t / LN10),
                Some(rho),
                Some(ln_rho / LN10),
                c.abar,
                c.zbar,
                7.5,
                NeuFlags::all(),
            )
            .map_err(|e| format!("neutrinos: {e:?}"))?;
            nu = [r.total.val, r.total.d_rho * rho, r.total.d_t * t];
        }
        out[30..33].copy_from_slice(&nu);
        for (i, s) in tab.net.species().iter().enumerate() {
            let o = 3 * (N_SCALAR + i);
            out[o] = zn.dydt[i] * s.a;
            out[o + 1] = zn.d_dydt_d_ln_rho[i] * s.a;
            out[o + 2] = zn.d_dydt_d_ln_t[i] * s.a;
        }
        Ok(())
    }
}

impl Physics {
    /// Density at given total pressure: `ln rho` with `ln P(rho, T, X) =
    /// ln_p` to a few `1e-12` of `ln rho`, by Newton from `guess`.
    ///
    /// # Errors
    /// When a table does not cover the path or 60 rounds do not converge.
    pub fn ln_rho_of_p(
        &self,
        ln_p: f64,
        ln_t: f64,
        x: &[f64],
        guess: f64,
    ) -> Result<f64, String> {
        let tab = match &self.source {
            Source::Tables(t) => t,
            #[cfg(test)]
            Source::Toy(_) => return Ok(crate::toy::ln_rho(ln_p, ln_t, x)),
        };
        let mut b = one_point();
        let mut lr = guess;
        for _ in 0..60 {
            let z = tab
                .eos
                .eval_zone(lr, ln_t, x, 0)
                .map_err(|e| format!("eos: {e:?}"))?;
            write_eos_out(&mut b, 0, ln_t, &z);
            let d = (ln_p - b.ln_p.val[0]) / b.ln_p.d_ln_rho[0];
            lr += d.clamp(-1.0, 1.0);
            if d.abs() < 2.0e-12 * lr.abs().max(1.0) {
                return Ok(lr);
            }
        }
        Err(format!("no density at ln P {ln_p}, ln T {ln_t}"))
    }

    /// Gas and opacity alone at `(ln rho, ln T, X)`: `ln P`, then
    /// `grad_ad, cp, chi_rho, chi_T, ln kappa, e`. One such call per
    /// direction gives composition slopes; the network supplies its own.
    ///
    /// # Errors
    /// When a table does not cover the point.
    pub fn gas_and_opacity(
        &self,
        ln_rho: f64,
        ln_t: f64,
        x: &[f64],
    ) -> Result<[f64; 7], String> {
        let tab = match &self.source {
            Source::Tables(t) => t,
            #[cfg(test)]
            Source::Toy(_) => return Ok(crate::toy::seven(ln_rho, ln_t, x)),
        };
        let z = tab
            .eos
            .eval_zone(ln_rho, ln_t, x, 0)
            .map_err(|e| format!("eos: {e:?}"))?;
        let mut b = one_point();
        write_eos_out(&mut b, 0, ln_t, &z);
        let (lnfree_e, eta) = opacity_inputs(&z);
        let th = Thermo {
            log_rho: ln_rho / LN10,
            log_t: ln_t / LN10,
            lnfree_e,
            eta,
        };
        let k = tab
            .kap
            .eval_kap(x, &th, &mut Routes::default())
            .map_err(|e| format!("opacity: {e:?}"))?;
        Ok([
            b.ln_p.val[0],
            b.grad_ad.val[0],
            b.cp.val[0],
            b.chi_rho.val[0],
            b.chi_t.val[0],
            Exact::ln(k[0]),
            b.e.val[0],
        ])
    }

    /// Ideal gas plus radiation estimate of `ln rho` at `(ln P, ln T)`.
    #[must_use]
    pub fn ln_rho_guess(&self, ln_p: f64, ln_t: f64, x: &[f64]) -> f64 {
        const RGAS: f64 = 8.314_462_618e7;
        const A_THIRD: f64 = 7.565_733e-15 / 3.0;
        let tab = match &self.source {
            Source::Tables(t) => t,
            #[cfg(test)]
            Source::Toy(_) => return crate::toy::ln_rho(ln_p, ln_t, x),
        };
        let c = get_composition_info_from_props(&tab.props, x, true);
        let mu = c.abar / (1.0 + c.zbar);
        let (p, t) = (Exact::exp(ln_p), Exact::exp(ln_t));
        let gas = (p - A_THIRD * (t * t) * (t * t)).max(1.0e-3 * p);
        Exact::ln(gas * mu / (RGAS * t))
    }
}

/// Active species in network order for `basic.net`: hydrogen, helium-3,
/// carbon, nitrogen, oxygen. Helium-4, neon and magnesium follow them.
pub const ACTIVE: [usize; 5] = [0, 1, 3, 4, 5];
/// Species that no other equation reads: helium-4, neon-20, magnesium-24.
pub const PASSIVE: [usize; 3] = [2, 6, 7];
/// Species of `basic.net`.
pub const NX: usize = 8;
const HE4: usize = 2;
/// Their names.
const NAMES: [&str; NX] =
    ["h1", "he3", "he4", "c12", "n14", "o16", "ne20", "mg24"];
/// Burning and neutrinos are left out below `T = 1e6 K`.
const LN_T_BURN: f64 = 6.0 * LN10;

/// Everything one point gives at `(ln P, ln T, X)`. The seven quantities
/// `q` are `ln rho, grad_ad, cp, chi_rho, chi_T, ln kappa, e`.
#[derive(Debug, Clone, Default)]
pub struct Point {
    /// `ln rho` at which the tables were read, moved on after each call.
    pub ln_rho: f64,
    /// Correction applied to `ln rho` in the last call.
    pub shift: f64,
    /// The seven quantities.
    pub q: [f64; 7],
    /// Their partials in `ln P` at fixed `T`.
    pub q_p: [f64; 7],
    /// Their partials in `ln T` at fixed `P`.
    pub q_t: [f64; 7],
    /// Their slopes for hydrogen replacing helium-4, at fixed `P, T`.
    pub q_h: [f64; 7],
    /// Their slopes for a metal replacing helium-4, at fixed `P, T`.
    pub q_z: [f64; 7],
    /// Nuclear heat less all neutrinos (erg/g/s).
    pub eps: f64,
    /// Its partials in `ln P`, `ln T`.
    pub eps_pt: [f64; 2],
    /// Its slopes in the active species.
    pub eps_x: [f64; 5],
    /// `dX/dt` (1/s).
    pub rate: [f64; NX],
    /// Partials of `rate` in `ln P`, `ln T`.
    pub rate_pt: [[f64; 2]; NX],
    /// Slopes of `rate` in the active species.
    pub rate_x: [[f64; 5]; NX],
}

impl Point {
    /// Energy set free per gram of each species added for helium-4 at fixed
    /// density: `de/dX - (P/rho) d ln rho/dX` (erg/g).
    #[must_use]
    pub fn mixing_energy(&self, p_over_rho: f64) -> [f64; NX] {
        let h = self.q_h[6] - p_over_rho * self.q_h[0];
        let z = self.q_z[6] - p_over_rho * self.q_z[0];
        [h, 0.0, 0.0, z, z, z, z, z]
    }
}

impl Point {
    /// Moves the density by its partials along a change of the fields.
    pub fn follow(&mut self, f: f64, d_ln_p: f64, d_ln_t: f64, dx: &[f64; NX]) {
        let metal: f64 = dx[3..].iter().sum();
        self.ln_rho += f
            * (self.q_p[0] * d_ln_p
                + self.q_t[0] * d_ln_t
                + self.q_h[0] * dx[0]
                + self.q_z[0] * metal);
    }
}

/// Reusable buffers for [`Physics::point`].
#[derive(Debug)]
pub struct Scratch {
    ws: Option<NetWorkspace>,
    zn: ZoneNet,
    out: Vec<f64>,
    /// Gas, opacity, burning and neutrino calls so far.
    pub full_calls: usize,
    /// Extra gas and opacity calls for composition slopes.
    pub slope_calls: usize,
}

impl Physics {
    /// Buffers for [`Physics::point`].
    ///
    /// # Errors
    /// When the network is not `basic.net`, whose species order is assumed.
    pub fn scratch(&self) -> Result<Scratch, String> {
        if self.names() != NAMES {
            return Err(format!("species {:?}, need {NAMES:?}", self.names()));
        }
        Ok(Scratch {
            ws: self.workspace(),
            zn: ZoneNet::default(),
            out: vec![0.0; self.n_out()],
            full_calls: 0,
            slope_calls: 0,
        })
    }

    /// One reading of all tables at `pt.ln_rho`, carried to pressure `ln_p`
    /// by the first-order partials; no inner iteration. With `slopes`, two
    /// more gas and opacity readings renew the composition slopes; without,
    /// the ones held in `pt` stay. Abundances below zero are read at zero
    /// and continued linearly.
    ///
    /// # Errors
    /// When a table does not cover the point.
    pub fn point(
        &self,
        ln_p: f64,
        ln_t: f64,
        x_in: &[f64],
        slopes: bool,
        sc: &mut Scratch,
        pt: &mut Point,
    ) -> Result<(), String> {
        self.read_point(ln_p, ln_t, x_in, slopes, true, sc, pt)
    }

    /// As [`Physics::point`] without burning, neutrinos and composition
    /// slopes.
    ///
    /// # Errors
    /// When a table does not cover the point.
    pub fn gas_point(
        &self,
        ln_p: f64,
        ln_t: f64,
        x_in: &[f64],
        sc: &mut Scratch,
        pt: &mut Point,
    ) -> Result<(), String> {
        self.read_point(ln_p, ln_t, x_in, false, false, sc, pt)
    }

    #[allow(clippy::too_many_arguments)]
    fn read_point(
        &self,
        ln_p: f64,
        ln_t: f64,
        x_in: &[f64],
        slopes: bool,
        burn: bool,
        sc: &mut Scratch,
        pt: &mut Point,
    ) -> Result<(), String> {
        let mut x = [0.0; NX];
        let mut below = 0.0;
        for (a, &b) in x.iter_mut().zip(x_in) {
            *a = b.max(1.0e-30);
            below += b - *a;
        }
        x[HE4] += below;
        let lr = pt.ln_rho;
        let hot = burn && ln_t > self.ln_t_burn;
        self.eval_part(lr, ln_t, &x, hot, sc)?;
        sc.full_calls += 1;
        let o = |i: usize| -> [f64; 3] {
            [sc.out[3 * i], sc.out[3 * i + 1], sc.out[3 * i + 2]]
        };
        let [here, lp_r, by_t] = o(0);
        let kap = o(8);
        // value, d/d ln rho, d/d ln T at fixed density
        let raw = [
            [lr, 1.0, 0.0],
            o(3),
            o(4),
            o(5),
            o(6),
            [Exact::ln(kap[0]), kap[1] / kap[0], kap[2] / kap[0]],
            o(1),
        ];
        let shift = (ln_p - here) / lp_r;
        pt.shift = shift;
        pt.ln_rho = lr + shift;
        for (i, [v, r, t]) in raw.into_iter().enumerate() {
            pt.q[i] = v + r * shift;
            pt.q_p[i] = r / lp_r;
            pt.q_t[i] = t - r * by_t / lp_r;
        }
        if slopes {
            for (k, metal) in [(0, false), (5, true)] {
                let d = (1.0e-4 * x[k]).max(1.0e-7);
                let mut y = x;
                y[k] += d;
                y[HE4] -= d;
                let s = self.gas_and_opacity(lr, ln_t, &y)?;
                sc.slope_calls += 1;
                let lr_x = -(s[0] - here) / d / lp_r;
                let into = if metal { &mut pt.q_z } else { &mut pt.q_h };
                into[0] = lr_x;
                for i in 1..7 {
                    into[i] = (s[i] - raw[i][0]) / d + raw[i][1] * lr_x;
                }
            }
        }
        if !hot {
            pt.eps = 0.0;
            pt.eps_pt = [0.0; 2];
            pt.eps_x = [0.0; 5];
            pt.rate = [0.0; NX];
            pt.rate_pt = [[0.0; 2]; NX];
            pt.rate_x = [[0.0; 5]; NX];
            return Ok(());
        }
        let lr_act = [pt.q_h[0], 0.0, pt.q_z[0], pt.q_z[0], pt.q_z[0]];
        let sp = &self.masses;
        let zn = &sc.zn;
        let (e, nu) = (o(9), o(10));
        let (e_r, e_t) = (e[1] - nu[1], e[2] - nu[2]);
        pt.eps = e[0] - nu[0] + e_r * shift;
        pt.eps_pt = [e_r / lp_r, e_t - e_r * by_t / lp_r];
        for (j, &a) in ACTIVE.iter().enumerate() {
            pt.eps_x[j] = zn.d_eps_dy[a] / sp[a] - zn.d_eps_dy[HE4] / sp[HE4]
                + e_r * lr_act[j];
        }
        for i in 0..NX {
            let [v, r, t] = o(N_SCALAR + i);
            pt.rate[i] = v + r * shift;
            pt.rate_pt[i] = [r / lp_r, t - r * by_t / lp_r];
            for (j, &a) in ACTIVE.iter().enumerate() {
                pt.rate_x[i][j] = sp[i]
                    * (zn.jac[a * NX + i] / sp[a]
                        - zn.jac[HE4 * NX + i] / sp[HE4])
                    + r * lr_act[j];
            }
        }
        for (j, &a) in ACTIVE.iter().enumerate() {
            let d = x_in[a] - x[a];
            if d != 0.0 {
                pt.eps += pt.eps_x[j] * d;
                for i in 0..NX {
                    pt.rate[i] += pt.rate_x[i][j] * d;
                }
                let s = [&pt.q_h, &pt.q_z][usize::from(a > 1)];
                if a != 1 {
                    for i in 0..7 {
                        pt.q[i] += s[i] * d;
                    }
                }
            }
        }
        Ok(())
    }
}

/// One-point gas output buffers.
fn one_point() -> spyres_next_engine::micro::EosOut {
    use spyres_next_engine::micro::BatchOutput;
    let mut b = spyres_next_engine::micro::EosOut::default();
    b.resize(1);
    b
}
