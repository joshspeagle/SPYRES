// SPDX-License-Identifier: GPL-3.0-or-later
//! The compiled network as an engine [`Network`] provider.
//!
//! [`CompiledNetwork`] wraps a [`CompiledNet`] (screening plan plus reaction
//! programs, `#2228`) behind [`Provider`] over [`ThermoBatch`] to
//! [`NetOut`]. Under an `exact` policy it evaluates with correctly rounded
//! math; under a `fast` policy it uses the polynomial `exp` and Newton
//! cube roots of [`PolyFast`]. The policy is picked from
//! `P::ARITHMETIC`, so any engine policy can call it.
//!
//! Borrowed from the frozen engine (labelled, `#2228`): the network
//! definition and its rate tables (`spyres-net`, `eval_raw_rates_from_tables`)
//! and, when the network has weak reactions, `get_weaklib_rates`.
//!
//! [`NetOut`] carries `d(dY/dt)/d ln T`, `d(dY/dt)/d ln rho`, `d eps/dY`
//! and the reaction neutrino loss (added in `#2222`); the energy categories
//! are left out.
//!
//! As in the frozen network, the Jacobian is at fixed `abar` and `zbar`:
//! the composition dependence of screening is not in it.
//!
//! [`Network`]: spyres_next_engine::micro::Network

use std::sync::Arc;

use spyres_chem::{
    get_composition_info_from_props, NuclideCatalog, SpeciesProps,
};
use spyres_net::NetGeneralInfo;
use spyres_next_engine::error::MicroError;
use spyres_next_engine::micro::{
    BatchKey, BatchOutput, NetOut, Provider, ProviderKind, ThermoBatch,
};
use spyres_next_num::{Arithmetic, CostCounters, Exact, MathPolicy, WorkEvent};

use crate::math::{NetMath, PolyFast};
use crate::net::{CompileError, CompiledNet, Workspace};

const NAME: &str = "spyres-next-net";

/// One species of the network, in network order.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeciesInfo {
    /// MESA isotope name (`"h1"`, `"he4"`, ...).
    pub name: String,
    /// Mass number `A` (dimensionless).
    pub a: f64,
    /// Charge number `Z` (dimensionless).
    pub z: f64,
}

/// A compiled reaction network, usable as an engine `Network` provider.
#[derive(Debug)]
pub struct CompiledNetwork {
    net: CompiledNet<'static>,
    props: SpeciesProps,
    species: Vec<SpeciesInfo>,
    rate_factors: Vec<f64>,
}

/// Per-caller buffers: reusing them changes speed, never results.
#[derive(Debug, Default)]
pub struct NetHints(Option<Workspace>);

/// Full per-zone output of [`CompiledNetwork::eval_zone`], in the
/// engine's units and variables.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ZoneNet {
    /// Specific nuclear energy generation rate (erg g^-1 s^-1).
    pub eps_nuc: f64,
    /// `d eps_nuc / d ln rho` at fixed `ln T` and composition.
    pub d_eps_d_ln_rho: f64,
    /// `d eps_nuc / d ln T` at fixed `ln rho` and composition.
    pub d_eps_d_ln_t: f64,
    /// `d eps_nuc / d Y_j` (erg s^-1 mol^-1), length `n_species`.
    pub d_eps_dy: Vec<f64>,
    /// `dY_i/dt` (mol g^-1 s^-1).
    pub dydt: Vec<f64>,
    /// `d(dY_i/dt)/d ln rho`.
    pub d_dydt_d_ln_rho: Vec<f64>,
    /// `d(dY_i/dt)/d ln T`.
    pub d_dydt_d_ln_t: Vec<f64>,
    /// `d(dY_i/dt)/dY_j` (s^-1), column-major `n_species x n_species`.
    pub jac: Vec<f64>,
    /// Neutrino energy carried off by reactions (erg g^-1 s^-1).
    pub eps_neu_total: f64,
}

impl CompiledNetwork {
    /// Loads the MESA network file `net_name` (for example `"basic.net"`)
    /// from the installed data and compiles it.
    ///
    /// # Errors
    /// When the file cannot be loaded or the network uses a feature the
    /// prototype does not compile (`approx21` networks, `use_3a_fl87`,
    /// reaclib kinds other than plain reactions).
    pub fn from_name(net_name: &str) -> Result<Self, CompileError> {
        let g = NetGeneralInfo::from_name(net_name)
            .map_err(|e| CompileError(e.to_string()))?;
        Self::new(Arc::new(g))
    }

    /// Compiles a loaded network definition.
    ///
    /// # Errors
    /// As [`CompiledNetwork::from_name`].
    pub fn new(g: Arc<NetGeneralInfo>) -> Result<Self, CompileError> {
        let cat = NuclideCatalog::builtin_ref();
        let props = SpeciesProps::from_catalog(cat, &g.chem_id)
            .map_err(|e| CompileError(e.to_string()))?;
        let species = g
            .chem_id
            .iter()
            .enumerate()
            .map(|(i, &cid)| SpeciesInfo {
                name: cat
                    .get_by_id(cid)
                    .map_or_else(String::new, |n| n.name.clone()),
                a: props.a[i],
                z: props.z[i],
            })
            .collect();
        let rate_factors = vec![1.0; g.num_reactions];
        // Pair constants are compiled once with correctly rounded math for
        // both policies.
        let net = CompiledNet::compile_shared::<Exact>(g)?;
        Ok(Self {
            net,
            props,
            species,
            rate_factors,
        })
    }

    /// The species in network order: the order of `ThermoBatch::x` rows
    /// and of every species index in the output.
    #[must_use]
    pub fn species(&self) -> &[SpeciesInfo] {
        &self.species
    }

    /// Number of species.
    #[must_use]
    pub fn n_species(&self) -> usize {
        self.net.ni
    }

    /// Sets per-reaction rate multipliers (MESA `rate_factors`), in the
    /// network's reaction order. Default: all `1`.
    ///
    /// # Errors
    /// When the length is not the number of reactions.
    pub fn set_rate_factors(
        &mut self,
        f: Vec<f64>,
    ) -> Result<(), CompileError> {
        if f.len() != self.net.nr {
            return Err(CompileError(format!(
                "{} rate factors for {} reactions",
                f.len(),
                self.net.nr
            )));
        }
        self.rate_factors = f;
        Ok(())
    }

    /// Fresh buffers for [`CompiledNetwork::eval_zone`].
    #[must_use]
    pub fn workspace(&self) -> Workspace {
        self.net.workspace()
    }

    fn eval_ws<P: MathPolicy>(
        &self,
        ws: &mut Workspace,
        x: &[f64],
        ln_rho: f64,
        ln_t: f64,
        abar: f64,
        zbar: f64,
    ) -> Result<(), CompileError> {
        match P::ARITHMETIC {
            Arithmetic::Exact => {
                self.eval_with::<Exact>(ws, x, ln_rho, ln_t, abar, zbar)
            }
            Arithmetic::Fast => {
                self.eval_with::<PolyFast>(ws, x, ln_rho, ln_t, abar, zbar)
            }
        }
    }

    fn eval_with<Q: NetMath>(
        &self,
        ws: &mut Workspace,
        x: &[f64],
        ln_rho: f64,
        ln_t: f64,
        abar: f64,
        zbar: f64,
    ) -> Result<(), CompileError> {
        let comp = get_composition_info_from_props(&self.props, x, true);
        let t = Exact::exp(ln_t);
        let rho = Exact::exp(ln_rho);
        let ln10 = core::f64::consts::LN_10;
        self.net.eval::<Q>(
            ws,
            x,
            t,
            ln_t / ln10,
            rho,
            ln_rho / ln10,
            abar,
            zbar,
            comp.z2bar,
            comp.ye,
            &self.rate_factors,
        )
    }

    /// Evaluates one zone with every output, including the `ln T` and
    /// `ln rho` partials of `dY/dt` that [`NetOut`] has no field for.
    ///
    /// `x` are mass fractions in network order; `abar`, `zbar` must
    /// describe the same composition.
    ///
    /// # Errors
    /// When the frozen rate tables or weak rates fail.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_zone<P: MathPolicy>(
        &self,
        ws: &mut Workspace,
        x: &[f64],
        ln_rho: f64,
        ln_t: f64,
        abar: f64,
        zbar: f64,
        out: &mut ZoneNet,
    ) -> Result<(), CompileError> {
        self.eval_ws::<P>(ws, x, ln_rho, ln_t, abar, zbar)?;
        let n = self.net.ni;
        let (t, rho) = (Exact::exp(ln_t), Exact::exp(ln_rho));
        let o = &ws.out;
        out.eps_nuc = o.eps_nuc;
        out.d_eps_d_ln_t = o.d_eps_nuc_dt * t;
        out.d_eps_d_ln_rho = o.d_eps_nuc_drho * rho;
        out.eps_neu_total = o.eps_neu_total;
        out.d_eps_dy.resize(n, 0.0);
        for (j, v) in out.d_eps_dy.iter_mut().enumerate() {
            *v = o.d_eps_nuc_dx[j] * self.props.a[j];
        }
        let (dydt, jac) = self.net.molar(ws);
        out.dydt.resize(n, 0.0);
        out.d_dydt_d_ln_t.resize(n, 0.0);
        out.d_dydt_d_ln_rho.resize(n, 0.0);
        out.jac.resize(n * n, 0.0);
        for i in 0..n {
            out.dydt[i] = dydt[i][0];
            out.d_dydt_d_ln_t[i] = dydt[i][1] * t;
            out.d_dydt_d_ln_rho[i] = dydt[i][2] * rho;
            for j in 0..n {
                out.jac[j * n + i] = jac[i * n + j];
            }
        }
        Ok(())
    }
}

impl<P: MathPolicy> Provider<P> for CompiledNetwork {
    type Input = ThermoBatch;
    type Output = NetOut;
    type Hints = NetHints;

    fn name(&self) -> &'static str {
        NAME
    }

    fn kind(&self) -> ProviderKind {
        ProviderKind::Native
    }

    fn eval_batch(
        &self,
        _key: BatchKey,
        input: &ThermoBatch,
        out: &mut NetOut,
        hints: &mut NetHints,
        work: &mut CostCounters,
    ) -> Result<(), MicroError> {
        input.check(NAME)?;
        let ni = self.net.ni;
        if input.x.n_species() != ni {
            return Err(MicroError::Shape { provider: NAME });
        }
        let n = input.len();
        out.n_species = ni;
        out.resize(n);
        let ws = hints.0.get_or_insert_with(|| self.net.workspace());
        let mut x = vec![0.0; ni];
        for k in 0..n {
            for (s, v) in x.iter_mut().enumerate() {
                *v = input.x.get(s, k);
            }
            let (ln_rho, ln_t) = (input.ln_rho[k], input.ln_t[k]);
            if !(ln_rho.is_finite() && ln_t.is_finite()) {
                return Err(MicroError::OutOfDomain {
                    provider: NAME,
                    zone: input.first_zone + k,
                });
            }
            self.eval_ws::<P>(
                ws,
                &x,
                ln_rho,
                ln_t,
                input.abar[k],
                input.zbar[k],
            )
            .map_err(|e| MicroError::Oracle {
                provider: NAME,
                message: e.0,
            })?;
            let (t, rho) = (Exact::exp(ln_t), Exact::exp(ln_rho));
            let o = &ws.out;
            out.eps_nuc.val[k] = o.eps_nuc;
            out.eps_nuc.d_ln_t[k] = o.d_eps_nuc_dt * t;
            out.eps_nuc.d_ln_rho[k] = o.d_eps_nuc_drho * rho;
            out.eps_neu_nuc[k] = o.eps_neu_total;
            for j in 0..ni {
                out.d_eps_dy[j * n + k] = o.d_eps_nuc_dx[j] * self.props.a[j];
            }
            let (dydt, jac) = self.net.molar(ws);
            let blk = &mut out.jac[k * ni * ni..(k + 1) * ni * ni];
            for i in 0..ni {
                out.dydt[i * n + k] = dydt[i][0];
                out.d_dydt_d_ln_t[i * n + k] = dydt[i][1] * t;
                out.d_dydt_d_ln_rho[i * n + k] = dydt[i][2] * rho;
                for j in 0..ni {
                    blk[j * ni + i] = jac[i * ni + j];
                }
            }
        }
        work.record(WorkEvent::ProviderZones, n as u64);
        Ok(())
    }
}
