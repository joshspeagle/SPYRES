// SPDX-License-Identifier: GPL-3.0-or-later
//! Microphysics providers behind batch traits.
//!
//! One generic [`Provider`] trait carries the contract; each module of
//! microphysics is a named alias of it with fixed input and output types
//! ([`Eos`], [`Opacity`], [`Neutrino`], [`Rates`], [`Network`],
//! [`Atmosphere`], [`DiffusionCoeffs`]). Every module has four kinds of
//! implementation ([`ProviderKind`]):
//!
//! - **oracle**: an adapter over the frozen leaf crate (`spyres-eos`,
//!   `spyres-kap`, ...), faithful by construction; lands in
//!   `spyres-next-micro`, which is the only `spyres-next-*` crate besides
//!   `spyres-next-num` that depends on frozen crates;
//! - **native**: a rewrite in the new layout, written only when a profile
//!   says the module matters;
//! - **cached** ([`Cached`]): lossless reuse by zone version, then lossy
//!   reuse inside a budgeted bound;
//! - **shadow** ([`Shadow`]): runs a primary and samples the oracle,
//!   failing when they differ by more than a bound pinned before the run.
//!
//! Prototype: `P-KERN` (structure-of-arrays EOS, cache hit rates); `P-BURN` (rates and
//! network); `P-DIFF` (diffusion coefficients).

use spyres_next_num::{CostCounters, Exact, MathPolicy};

use crate::dial::Fidelity;
use crate::error::MicroError;
use crate::state::SpeciesMajor;

/// Which of the four kinds an implementation is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ProviderKind {
    /// Adapter over a frozen leaf crate.
    Oracle,
    /// Rewrite in the new layout.
    Native,
    /// A cache in front of another provider.
    Cached,
    /// A primary checked against a sampled oracle.
    Shadow,
}

/// Identifies one batch of one evaluation pass: the model number of the
/// state being evaluated and the index of the zone chunk.
///
/// The key, not the order of calls, is what [`Shadow`] samples on, so the
/// set of sampled batches is the same however chunks are scheduled across
/// threads (RFC Q9). While the engine evaluates the whole star as one
/// batch, `chunk` is `0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct BatchKey {
    /// Model number of the state the batch belongs to.
    pub model_number: u64,
    /// Index of the zone chunk within the pass.
    pub chunk: u32,
}

impl BatchKey {
    /// The key of chunk `chunk` of model `model_number`.
    #[must_use]
    pub const fn new(model_number: u64, chunk: u32) -> Self {
        Self {
            model_number,
            chunk,
        }
    }
}

/// Output types that a batch can be written into and compared.
pub trait BatchOutput: Default + Send {
    /// Resizes every per-zone vector to `n_zones`.
    fn resize(&mut self, n_zones: usize);
    /// Largest relative difference from `other` over every entry
    /// (`|a - b| / max(|a|, |b|)`, zero where both are zero). Shapes must
    /// match; a mismatch returns infinity.
    fn max_rel_diff(&self, other: &Self) -> f64;
    /// Copies this batch's per-zone entries into `dst` at zones
    /// `first..first + n`, where `n` is this batch's length; `dst` keeps its
    /// other zones. Used to refresh part of the star in place.
    ///
    /// # Panics
    ///
    /// Panics when `dst` is shorter than `first + n` zones.
    fn copy_into(&self, dst: &mut Self, first: usize);
}

/// Copies per-zone blocks of `width` entries from `src` into `dst` at
/// block `first`.
fn copy_blocks(src: &[f64], dst: &mut [f64], width: usize, first: usize) {
    dst[first * width..first * width + src.len()].copy_from_slice(src);
}

/// Copies an entity-major array (`e * n + k`) of `n_src` zones per entity
/// into one of `n_dst` zones per entity, at zone `first`.
fn copy_major(src: &[f64], dst: &mut [f64], entities: usize, first: usize) {
    if entities == 0 {
        return;
    }
    let (n_src, n_dst) = (src.len() / entities, dst.len() / entities);
    for e in 0..entities {
        dst[e * n_dst + first..e * n_dst + first + n_src]
            .copy_from_slice(&src[e * n_src..(e + 1) * n_src]);
    }
}

/// A batch microphysics provider.
///
/// Contract:
/// - `eval_batch` resizes `out` to the batch length and fills every entry,
///   or returns an error; it never leaves defaults in place of a value;
/// - a zone outside the provider's domain returns
///   [`MicroError::OutOfDomain`], and a request the implementation does not
///   support (a sensitivity, a partial it does not compute) returns
///   [`MicroError::Unsupported`]; a fallback to another provider is the job
///   of an explicit wrapper that counts it, never of the provider;
/// - `hints` are per-zone warm-start data (last table cell, blend region)
///   owned by the caller; they change speed, never results;
/// - the provider counts the zones it evaluated in
///   [`CostCounters::provider_zones`];
/// - results depend only on the inputs and the policy `P`, never on batch
///   boundaries, thread count or `key`; the key only names the batch (for
///   sampling wrappers such as [`Shadow`]).
///
/// An oracle (an adapter over a frozen leaf crate) implements
/// `Provider<Exact>` only; a `fast` recipe reaches an oracle only through
/// [`Shadow`] (RFC Q3).
pub trait Provider<P: MathPolicy>: Send + Sync {
    /// Batch input.
    type Input;
    /// Batch output.
    type Output: BatchOutput;
    /// Warm-start data owned by the caller.
    type Hints: Default + Send;

    /// Name used in errors and the run record.
    fn name(&self) -> &'static str;

    /// Which kind of implementation this is.
    fn kind(&self) -> ProviderKind;

    /// Highest fidelity this implementation may run at: `Full` for oracle
    /// and faithful native code, lower for a model approximation (a
    /// tabulated EOS, a subspace opacity table).
    fn max_fidelity(&self) -> Fidelity {
        Fidelity::Full
    }

    /// Evaluates the batch `key`.
    ///
    /// # Errors
    ///
    /// Returns [`MicroError`] when a zone is out of domain, the batch is
    /// inconsistent, a request is unsupported, or an oracle call fails.
    fn eval_batch(
        &self,
        key: BatchKey,
        input: &Self::Input,
        out: &mut Self::Output,
        hints: &mut Self::Hints,
        work: &mut CostCounters,
    ) -> Result<(), MicroError>;
}

/// A batch of thermodynamic states: the input of most providers.
///
/// Every vector has the batch length. For face-centred providers
/// ([`DiffusionCoeffs`]) the entries are face values.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ThermoBatch {
    /// Global index of the batch's first zone (for error messages).
    pub first_zone: usize,
    /// ln(rho / g cm^-3).
    pub ln_rho: Vec<f64>,
    /// ln(T / K).
    pub ln_t: Vec<f64>,
    /// Mean atomic mass number (dimensionless).
    pub abar: Vec<f64>,
    /// Mean charge number (dimensionless).
    pub zbar: Vec<f64>,
    /// Mass fractions over the batch zones, species-major.
    pub x: SpeciesMajor,
    /// Electron degeneracy `eta` per zone with its partials,
    /// `[eta, d eta/d ln rho, d eta/d ln T]`, from the equation of state at
    /// the same state, for providers that read it (the `approx21`
    /// network's weak rates, #2205). Empty when the batch does not carry
    /// it; a provider that needs it then fails.
    pub eta: Vec<[f64; 3]>,
}

impl ThermoBatch {
    /// Batch length.
    #[must_use]
    pub fn len(&self) -> usize {
        self.ln_rho.len()
    }

    /// Whether the batch is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.ln_rho.is_empty()
    }

    /// Checks that every vector has the batch length (`eta` may also be
    /// empty).
    ///
    /// # Errors
    ///
    /// Returns [`MicroError::Shape`] naming `provider` otherwise.
    pub fn check(&self, provider: &'static str) -> Result<(), MicroError> {
        let n = self.len();
        if self.ln_t.len() == n
            && self.abar.len() == n
            && self.zbar.len() == n
            && self.x.n_zones() == n
            && (self.eta.is_empty() || self.eta.len() == n)
        {
            Ok(())
        } else {
            Err(MicroError::Shape { provider })
        }
    }
}

fn rel_diff(a: f64, b: f64) -> f64 {
    if a.to_bits() == b.to_bits() {
        return 0.0;
    }
    let scale = a.abs().max(b.abs());
    if scale > 0.0 {
        (a - b).abs() / scale
    } else {
        0.0
    }
}

fn max_rel(a: &[f64], b: &[f64]) -> f64 {
    if a.len() != b.len() {
        return f64::INFINITY;
    }
    a.iter()
        .zip(b)
        .map(|(x, y)| rel_diff(*x, *y))
        .fold(0.0, f64::max)
}

/// A per-zone quantity with its partials in `ln rho` and `ln T`.
///
/// Composition partials are not stored here: they enter by explicit chain
/// rule through `abar`, `zbar` and the mass fractions.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Field {
    /// Value, in the units given where the field is declared.
    pub val: Vec<f64>,
    /// Partial derivative of the value in `ln rho` at fixed `ln T`.
    pub d_ln_rho: Vec<f64>,
    /// Partial derivative of the value in `ln T` at fixed `ln rho`.
    pub d_ln_t: Vec<f64>,
}

impl Field {
    fn resize(&mut self, n: usize) {
        self.val.resize(n, 0.0);
        self.d_ln_rho.resize(n, 0.0);
        self.d_ln_t.resize(n, 0.0);
    }

    fn max_rel_diff(&self, o: &Self) -> f64 {
        max_rel(&self.val, &o.val)
            .max(max_rel(&self.d_ln_rho, &o.d_ln_rho))
            .max(max_rel(&self.d_ln_t, &o.d_ln_t))
    }

    /// Zone `i` of the result is zone `from[i]` of `self`, `0` where
    /// `from[i]` is `None`.
    #[must_use]
    pub fn gather(&self, from: &[Option<usize>]) -> Self {
        let g =
            |v: &[f64]| from.iter().map(|k| k.map_or(0.0, |k| v[k])).collect();
        Self {
            val: g(&self.val),
            d_ln_rho: g(&self.d_ln_rho),
            d_ln_t: g(&self.d_ln_t),
        }
    }

    fn copy_into(&self, dst: &mut Self, first: usize) {
        copy_blocks(&self.val, &mut dst.val, 1, first);
        copy_blocks(&self.d_ln_rho, &mut dst.d_ln_rho, 1, first);
        copy_blocks(&self.d_ln_t, &mut dst.d_ln_t, 1, first);
    }
}

macro_rules! fields_output {
    ($(#[$doc:meta])* $name:ident { $($(#[$fdoc:meta])* $field:ident),+ $(,)? }) => {
        $(#[$doc])*
        #[derive(Debug, Clone, PartialEq, Default)]
        pub struct $name {
            $($(#[$fdoc])* pub $field: Field,)+
        }

        impl $name {
            /// Zone `i` of the result is zone `from[i]` of `self`, with
            /// zeros where `from[i]` is `None` (data to be evaluated).
            #[must_use]
            pub fn gather(&self, from: &[Option<usize>]) -> Self {
                Self {
                    $($field: self.$field.gather(from),)+
                }
            }
        }

        impl BatchOutput for $name {
            fn resize(&mut self, n: usize) {
                $(self.$field.resize(n);)+
            }

            fn max_rel_diff(&self, o: &Self) -> f64 {
                0.0_f64$(.max(self.$field.max_rel_diff(&o.$field)))+
            }

            fn copy_into(&self, dst: &mut Self, first: usize) {
                $(self.$field.copy_into(&mut dst.$field, first);)+
            }
        }
    };
}

fields_output!(
    /// Equation-of-state output. The field set is the minimum the
    /// structure equations need; `P-KERN` extends it.
    EosOut {
        /// ln(P / dyn cm^-2).
        ln_p,
        /// Specific internal energy (erg g^-1).
        e,
        /// Specific entropy (erg g^-1 K^-1).
        s,
        /// Adiabatic temperature gradient (dimensionless).
        grad_ad,
        /// Specific heat at constant pressure (erg g^-1 K^-1).
        cp,
        /// First adiabatic exponent (dimensionless).
        gamma1,
        /// `chi_rho = (d ln P / d ln rho)_T` (dimensionless).
        chi_rho,
        /// `chi_T = (d ln P / d ln T)_rho` (dimensionless).
        chi_t,
        /// `delta = -(d ln rho / d ln T)_P = chi_T / chi_rho`
        /// (dimensionless).
        delta,
    }
);

fields_output!(
    /// Opacity output.
    KapOut {
        /// Rosseland mean opacity (cm^2 g^-1).
        kap,
    }
);

fields_output!(
    /// Neutrino-loss output.
    NeuOut {
        /// Specific neutrino energy-loss rate (erg g^-1 s^-1).
        eps_neu,
    }
);

/// Reaction-rate output, reaction-major: entry `r * n_zones + k`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct RatesOut {
    /// Number of reactions.
    pub n_reactions: usize,
    /// Screened rate factors (`N_A <sigma v>` in cm^3 mol^-1 s^-1 for
    /// two-body reactions; s^-1 for decays).
    pub rate: Vec<f64>,
    /// Partial of `rate` in `ln T`.
    pub d_ln_t: Vec<f64>,
}

impl BatchOutput for RatesOut {
    fn resize(&mut self, n: usize) {
        self.rate.resize(self.n_reactions * n, 0.0);
        self.d_ln_t.resize(self.n_reactions * n, 0.0);
    }

    fn max_rel_diff(&self, o: &Self) -> f64 {
        max_rel(&self.rate, &o.rate).max(max_rel(&self.d_ln_t, &o.d_ln_t))
    }

    fn copy_into(&self, dst: &mut Self, first: usize) {
        copy_major(&self.rate, &mut dst.rate, self.n_reactions, first);
        copy_major(&self.d_ln_t, &mut dst.d_ln_t, self.n_reactions, first);
    }
}

/// Network right-hand side and Jacobian.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct NetOut {
    /// Number of species.
    pub n_species: usize,
    /// Specific nuclear energy generation rate (erg g^-1 s^-1).
    pub eps_nuc: Field,
    /// Molar abundance rates `dY_i/dt` (mol g^-1 s^-1), species-major.
    pub dydt: Vec<f64>,
    /// Jacobian `d(dY_i/dt)/dY_j` (s^-1), one `n_species x n_species`
    /// column-major block per zone, zone-major.
    pub jac: Vec<f64>,
    /// `d(dY_i/dt)/d ln T` at fixed `ln rho` and composition
    /// (mol g^-1 s^-1), species-major. Added for the coupled solver (#2222).
    pub d_dydt_d_ln_t: Vec<f64>,
    /// `d(dY_i/dt)/d ln rho` at fixed `ln T` and composition
    /// (mol g^-1 s^-1), species-major.
    pub d_dydt_d_ln_rho: Vec<f64>,
    /// `d eps_nuc / d Y_j` (erg s^-1 mol^-1), species-major.
    pub d_eps_dy: Vec<f64>,
    /// Neutrino energy carried off by the reactions (erg g^-1 s^-1),
    /// already subtracted from `eps_nuc`.
    pub eps_neu_nuc: Vec<f64>,
    /// Energy generation by reaction category (erg g^-1 s^-1), MESA's
    /// `eps_nuc_categories` (`chem_def.f90:414-446`, `pp` first),
    /// [`NUM_EPS_CATEGORIES`] per zone, zone-major; zeros from a provider
    /// that does not split by category.
    pub eps_cats: Vec<f64>,
}

/// Number of reaction categories in [`NetOut::eps_cats`] per zone
/// (MESA's `num_categories`).
pub const NUM_EPS_CATEGORIES: usize = 24;

impl BatchOutput for NetOut {
    fn resize(&mut self, n: usize) {
        self.eps_nuc.resize(n);
        self.dydt.resize(self.n_species * n, 0.0);
        self.jac.resize(self.n_species * self.n_species * n, 0.0);
        self.d_dydt_d_ln_t.resize(self.n_species * n, 0.0);
        self.d_dydt_d_ln_rho.resize(self.n_species * n, 0.0);
        self.d_eps_dy.resize(self.n_species * n, 0.0);
        self.eps_neu_nuc.resize(n, 0.0);
        self.eps_cats.resize(NUM_EPS_CATEGORIES * n, 0.0);
    }

    fn max_rel_diff(&self, o: &Self) -> f64 {
        self.eps_nuc
            .max_rel_diff(&o.eps_nuc)
            .max(max_rel(&self.dydt, &o.dydt))
            .max(max_rel(&self.jac, &o.jac))
            .max(max_rel(&self.d_dydt_d_ln_t, &o.d_dydt_d_ln_t))
            .max(max_rel(&self.d_dydt_d_ln_rho, &o.d_dydt_d_ln_rho))
            .max(max_rel(&self.d_eps_dy, &o.d_eps_dy))
            .max(max_rel(&self.eps_neu_nuc, &o.eps_neu_nuc))
            .max(max_rel(&self.eps_cats, &o.eps_cats))
    }

    fn copy_into(&self, dst: &mut Self, first: usize) {
        self.eps_nuc.copy_into(&mut dst.eps_nuc, first);
        copy_major(&self.dydt, &mut dst.dydt, self.n_species, first);
        let w = self.n_species * self.n_species;
        copy_blocks(&self.jac, &mut dst.jac, w, first);
        copy_major(
            &self.d_dydt_d_ln_t,
            &mut dst.d_dydt_d_ln_t,
            self.n_species,
            first,
        );
        copy_major(
            &self.d_dydt_d_ln_rho,
            &mut dst.d_dydt_d_ln_rho,
            self.n_species,
            first,
        );
        copy_major(&self.d_eps_dy, &mut dst.d_eps_dy, self.n_species, first);
        copy_blocks(&self.eps_neu_nuc, &mut dst.eps_neu_nuc, 1, first);
        copy_blocks(
            &self.eps_cats,
            &mut dst.eps_cats,
            NUM_EPS_CATEGORIES,
            first,
        );
    }
}

/// Surface inputs of the atmosphere boundary condition.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SurfaceInput {
    /// Total mass (g).
    pub mass: f64,
    /// ln(R / cm) at the photosphere face.
    pub ln_r: f64,
    /// Surface luminosity (erg s^-1).
    pub lum: f64,
    /// Opacity in the outermost cell (cm^2 g^-1).
    pub kap: f64,
    /// Partials of `kap` in the outermost cell's `ln rho` and `ln T`
    /// (cm^2 g^-1), so the boundary values can carry their opacity
    /// dependence.
    pub d_kap: [f64; 2],
}

/// Atmosphere boundary values with their partials in the surface unknowns:
/// `ln R` and `L` at the photosphere face, and the outermost cell's
/// `ln rho` and `ln T`, which enter through the opacity.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct AtmOut {
    /// ln(T / K) at the base of the atmosphere.
    pub ln_t: f64,
    /// ln(P / dyn cm^-2) at the base of the atmosphere.
    pub ln_p: f64,
    /// Partials of `(ln_t, ln_p)` in `ln R`.
    pub d_ln_r: [f64; 2],
    /// Partials of `(ln_t, ln_p)` in `L` (per erg s^-1).
    pub d_lum: [f64; 2],
    /// Partials of `(ln_t, ln_p)` in the outermost cell's `ln rho`,
    /// through [`SurfaceInput::d_kap`].
    pub d_ln_rho: [f64; 2],
    /// Partials of `(ln_t, ln_p)` in the outermost cell's `ln T`, through
    /// [`SurfaceInput::d_kap`].
    pub d_ln_t: [f64; 2],
}

impl AtmOut {
    fn entries(&self) -> [f64; 10] {
        [
            self.ln_t,
            self.ln_p,
            self.d_ln_r[0],
            self.d_ln_r[1],
            self.d_lum[0],
            self.d_lum[1],
            self.d_ln_rho[0],
            self.d_ln_rho[1],
            self.d_ln_t[0],
            self.d_ln_t[1],
        ]
    }
}

impl BatchOutput for AtmOut {
    fn resize(&mut self, _n: usize) {}

    fn max_rel_diff(&self, o: &Self) -> f64 {
        max_rel(&self.entries(), &o.entries())
    }

    fn copy_into(&self, dst: &mut Self, _first: usize) {
        *dst = *self;
    }
}

/// Element-diffusion coefficients per face.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct DiffOut {
    /// Number of diffusion classes.
    pub n_classes: usize,
    /// Burgers resistance coefficients `K_ij` (g cm^-3 s^-1), one
    /// `n_classes x n_classes` column-major block per face, face-major.
    pub k_ij: Vec<f64>,
}

impl BatchOutput for DiffOut {
    fn resize(&mut self, n: usize) {
        self.k_ij.resize(self.n_classes * self.n_classes * n, 0.0);
    }

    fn max_rel_diff(&self, o: &Self) -> f64 {
        max_rel(&self.k_ij, &o.k_ij)
    }

    fn copy_into(&self, dst: &mut Self, first: usize) {
        let w = self.n_classes * self.n_classes;
        copy_blocks(&self.k_ij, &mut dst.k_ij, w, first);
    }
}

macro_rules! provider_alias {
    ($(#[$doc:meta])* $name:ident, $input:ty, $output:ty) => {
        $(#[$doc])*
        pub trait $name<P: MathPolicy>: Provider<P, Input = $input, Output = $output> {}

        impl<P: MathPolicy, T: Provider<P, Input = $input, Output = $output>> $name<P> for T {}
    };
}

provider_alias!(
    /// Equation of state. Oracle: frozen `spyres-eos`.
    Eos,
    ThermoBatch,
    EosOut
);
provider_alias!(
    /// Opacity. Oracle: frozen `spyres-kap`.
    Opacity,
    ThermoBatch,
    KapOut
);
provider_alias!(
    /// Neutrino losses. Oracle: frozen `spyres-neu`.
    Neutrino,
    ThermoBatch,
    NeuOut
);
provider_alias!(
    /// Screened reaction rates. Oracle: frozen `spyres-rates`.
    Rates,
    ThermoBatch,
    RatesOut
);
provider_alias!(
    /// Network right-hand side and Jacobian. Oracle: frozen `spyres-net`.
    Network,
    ThermoBatch,
    NetOut
);
provider_alias!(
    /// Atmosphere boundary condition. Oracle: frozen `spyres-atm`.
    Atmosphere,
    SurfaceInput,
    AtmOut
);
provider_alias!(
    /// Element-diffusion coefficients at faces (prototype `P-DIFF`).
    DiffusionCoeffs,
    ThermoBatch,
    DiffOut
);

/// A cache in front of provider `T`.
///
/// Stub: it currently evaluates every zone through `T`. Version-keyed
/// lossless reuse lands in the common core; lossy reuse inside a bound
/// that registers [`crate::budget::ErrorSource::Cache`] follows `P-KERN`.
#[derive(Debug, Clone, Default)]
pub struct Cached<T> {
    /// The provider behind the cache.
    pub inner: T,
}

impl<P: MathPolicy, T: Provider<P>> Provider<P> for Cached<T> {
    type Input = T::Input;
    type Output = T::Output;
    type Hints = T::Hints;

    fn name(&self) -> &'static str {
        self.inner.name()
    }

    fn kind(&self) -> ProviderKind {
        ProviderKind::Cached
    }

    fn max_fidelity(&self) -> Fidelity {
        self.inner.max_fidelity()
    }

    fn eval_batch(
        &self,
        key: BatchKey,
        input: &Self::Input,
        out: &mut Self::Output,
        hints: &mut Self::Hints,
        work: &mut CostCounters,
    ) -> Result<(), MicroError> {
        self.inner.eval_batch(key, input, out, hints, work)
    }
}

/// A primary provider `A` checked against an `exact` oracle `B`.
///
/// The batch with key `(n, c)` (model number, chunk index) also runs the
/// oracle on the same input when `(n + c)` is a multiple of `every`, and
/// fails with [`MicroError::ShadowDivergence`] when the outputs differ by
/// more than `bound` (pinned in the experiment ledger before the run).
/// Sampling depends on the key only, never on how many calls came before,
/// so it is the same for every thread count and chunk schedule (RFC Q9);
/// the chunk term staggers the chunks of one model, so over `every`
/// consecutive models each chunk index is checked once. The primary's
/// result is what the engine uses.
#[derive(Debug, Clone)]
pub struct Shadow<A, B> {
    /// The provider whose output the engine uses.
    pub primary: A,
    /// The oracle it is checked against.
    pub oracle: B,
    /// Sampling period in models (`1` checks every batch).
    pub every: u64,
    /// Largest allowed relative difference.
    pub bound: f64,
}

impl<A, B> Shadow<A, B> {
    /// A shadow pair sampling with period `every` against `bound`.
    #[must_use]
    pub fn new(primary: A, oracle: B, every: u64, bound: f64) -> Self {
        Self {
            primary,
            oracle,
            every: every.max(1),
            bound,
        }
    }

    /// Whether the batch `key` is checked against the oracle.
    #[must_use]
    pub fn samples(&self, key: BatchKey) -> bool {
        key.model_number
            .wrapping_add(u64::from(key.chunk))
            .is_multiple_of(self.every)
    }
}

impl<P, A, B> Provider<P> for Shadow<A, B>
where
    P: MathPolicy,
    A: Provider<P>,
    B: Provider<Exact, Input = A::Input, Output = A::Output>,
{
    type Input = A::Input;
    type Output = A::Output;
    type Hints = (A::Hints, B::Hints);

    fn name(&self) -> &'static str {
        self.primary.name()
    }

    fn kind(&self) -> ProviderKind {
        ProviderKind::Shadow
    }

    fn max_fidelity(&self) -> Fidelity {
        self.primary.max_fidelity()
    }

    fn eval_batch(
        &self,
        key: BatchKey,
        input: &Self::Input,
        out: &mut Self::Output,
        hints: &mut Self::Hints,
        work: &mut CostCounters,
    ) -> Result<(), MicroError> {
        self.primary
            .eval_batch(key, input, out, &mut hints.0, work)?;
        if self.samples(key) {
            let mut reference = A::Output::default();
            self.oracle.eval_batch(
                key,
                input,
                &mut reference,
                &mut hints.1,
                work,
            )?;
            let d = out.max_rel_diff(&reference);
            if d.is_nan() || d > self.bound {
                return Err(MicroError::ShadowDivergence {
                    provider: self.primary.name(),
                    max_rel_diff: d,
                    bound: self.bound,
                });
            }
        }
        Ok(())
    }
}
