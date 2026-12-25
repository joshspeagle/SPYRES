// SPDX-License-Identifier: GPL-3.0-or-later
//! Convective mixing as a split operator: implicit diffusion of every
//! species with the mixing-length diffusion coefficient.
//!
//! In mass coordinates `dX/dt = d/dm (sigma dX/dm)` with
//! `sigma = (4 pi r^2 rho)^2 D` at each face. Backward Euler on the
//! staggered mesh gives, for cell `k`,
//!
//! `dm_k (X_k - X_k^n) / dt = a_k (X_{k-1} - X_k) - a_{k+1} (X_k - X_{k+1})`,
//! `a_k = sigma_k / dm_bar_k`, `dm_bar_k = (dm_{k-1} + dm_k) / 2`,
//!
//! a tridiagonal M-matrix shared by all species. The scheme conserves the
//! mass of every species (the fluxes telescope), keeps mass fractions in
//! `[0, 1]` and their sum at one by construction, and needs no clipping.
//! `D = max(D_MLT, D_min)`: `D_MLT` from the Henyey mixing-length theory
//! ([`crate::mlt::mlt`]) at each interior face (zero where radiative) and
//! an optional floor `D_min` (cm^2 s^-1). MESA applies `min_D_mix = 1d3`
//! only when `set_min_D_mix` is true, which is not its default
//! (`star/defaults/controls.defaults`), so the default floor is zero: a
//! floor of `1e3` on MESA's fine mesh at the core edge exchanges about 10%
//! of a cell per step. The coefficients are computed from the state the operator
//! receives and its microphysics (`Derived`).

use spyres_next_engine::assembly::RowContributor;
use spyres_next_engine::budget::{ErrorSource, EstimatorTerm};
use spyres_next_engine::error::EngineError;
use spyres_next_engine::products::StepProducts;
use spyres_next_engine::state::{Derived, State};
use spyres_next_engine::transport::{
    CarryFn, Corrector, Transport, TransportMode,
};
use spyres_next_engine::Component;
use spyres_next_num::{CostCounters, MathPolicy, Real, WorkEvent};

use crate::consts::{FOUR_PI, G, M_SUN};
use crate::glitches::{ye, Glitches, MinDMix};
use crate::ledoux::{FaceTerms, Smoothing};
use crate::mixinfo::MixTable;
use crate::mlt::{Convection, Criterion, FaceOut, MixClass};
use crate::overshoot::Overshoot;
use crate::physics::{face_masses, face_mixing, Cell, CellData};
use crate::species::N_SPECIES;
use spyres_next_eos::FastEos;
use spyres_next_num::Plain;
use std::sync::{Arc, Mutex};

/// Default floor of the mixing coefficient (cm^2 s^-1): none, as MESA's
/// default `set_min_D_mix = .false.`.
pub const MIN_D_MIX: f64 = 0.0;

/// Faces per pool task of [`face_profile`].
const FACE_CHUNK: usize = 64;

/// Convection at every face of `state` (entry 0, the surface, is unused),
/// with the face density. Each face is computed on its own, on the pool
/// when it has more than one thread, so the result is the same for any
/// thread count.
#[must_use]
pub fn face_profile<P: MathPolicy>(
    state: &State,
    derived: &Derived,
    conv: Convection,
) -> Vec<(f64, FaceOut<Plain<P>>)> {
    face_profile_with::<P>(state, derived, conv, &[])
        .into_iter()
        .map(|(rho, f, _)| (rho, f))
        .collect()
}

/// One face of [`face_profile_with`]: face density (g cm^-3), convection
/// and mixing class.
pub type FaceMix<P> = (f64, FaceOut<Plain<P>>, MixClass);

/// [`face_profile`] with the Ledoux composition term `glc` held per face
/// (`nz` entries; empty: zero everywhere) and each face's mixing class.
#[must_use]
pub fn face_profile_with<P: MathPolicy>(
    state: &State,
    derived: &Derived,
    conv: Convection,
    glc: &[f64],
) -> Vec<FaceMix<P>> {
    let nz = state.n_zones();
    let cells = CellData {
        trial: state,
        derived,
        net: None,
    };
    let inputs = FaceInputs {
        cells: (0..nz).map(|k| cells.plain::<P>(k)).collect(),
        dm: state.dm.clone(),
        m: face_masses(&state.dm),
        ln_rho: state.ln_rho.clone(),
        conv,
        glc: glc.to_vec(),
    };
    let pool = spyres_next_micro::pool::global();
    if pool.threads() < 2 || nz <= FACE_CHUNK {
        return (0..nz).map(|k| inputs.face(k)).collect();
    }
    let inputs = std::sync::Arc::new(inputs);
    spyres_next_micro::pool::map_chunks(
        pool,
        nz.div_ceil(FACE_CHUNK),
        move |c| {
            (c * FACE_CHUNK..((c + 1) * FACE_CHUNK).min(nz))
                .map(|k| inputs.face(k))
                .collect::<Vec<_>>()
        },
    )
    .into_iter()
    .flatten()
    .collect()
}

/// Owned inputs of [`face_profile`], so pool tasks can hold them.
struct FaceInputs<P: MathPolicy> {
    cells: Vec<Cell<Plain<P>>>,
    dm: Vec<f64>,
    m: Vec<f64>,
    ln_rho: Vec<f64>,
    conv: Convection,
    glc: Vec<f64>,
}

impl<P: MathPolicy> FaceInputs<P> {
    /// Face density, convection and class at face `k` (face 1 stands in
    /// for 0).
    fn face(&self, k: usize) -> FaceMix<P> {
        let nz = self.dm.len();
        let kk = k.max(1).min(nz - 1);
        let glc = self.glc.get(kk).copied().unwrap_or(0.0);
        let (_, f, class) = face_mixing(
            &self.cells[kk - 1],
            &self.cells[kk],
            self.dm[kk - 1],
            self.dm[kk],
            self.m[kk],
            self.conv,
            glc,
        );
        let (wo, wi) = (
            self.dm[kk] / (self.dm[kk - 1] + self.dm[kk]),
            self.dm[kk - 1] / (self.dm[kk - 1] + self.dm[kk]),
        );
        let rho =
            wo * P::exp(self.ln_rho[kk - 1]) + wi * P::exp(self.ln_rho[kk]);
        (rho, f, class)
    }
}

/// The Ledoux composition term of the mixing component (`#2225`, P3a):
/// its settings, the EOS it needs and the table it shares with the
/// structure equations.
#[derive(Debug, Clone)]
pub struct LedouxTerm {
    /// Smoothing of the term (MESA's
    /// `num_cells_for_smooth_gradL_composition_term` and
    /// `threshold_for_smooth_gradL_composition_term`).
    pub smoothing: Smoothing,
    /// Shared with the structure equations, which read it in
    /// `prepare_structure`.
    pub face_terms: FaceTerms,
    /// The equation of state of the star's species (network order).
    pub eos: Arc<FastEos>,
    /// `(model_number, age, dt, nz, glc)` of the try that computed the
    /// held term.
    held: Option<(u64, f64, f64, usize, Vec<f64>)>,
}

impl LedouxTerm {
    /// A composition term with `smoothing`, published in `face_terms`,
    /// with the EOS `eos`.
    #[must_use]
    pub const fn new(
        smoothing: Smoothing,
        face_terms: FaceTerms,
        eos: Arc<FastEos>,
    ) -> Self {
        Self {
            smoothing,
            face_terms,
            eos,
            held: None,
        }
    }

    /// The term for the try starting at `state` with step `dt`: computed
    /// from the state of the try's first pass (a fresh copy of the
    /// step's start state) and held for the try's later passes, which
    /// receive the same model number, age, step and zone count. A retry
    /// with another step computes it afresh; a retry with the same step
    /// starts from the same state, so the held term is the one it would
    /// compute. Nothing of it enters a snapshot: after a restore the first
    /// pass computes it from the restored state, bit for bit as before.
    fn term<P: MathPolicy>(
        &mut self,
        state: &State,
        derived: &Derived,
        dt: f64,
    ) -> Result<Vec<f64>, EngineError> {
        let nz = state.n_zones();
        #[allow(clippy::float_cmp)]
        if let Some((model, age, h, n, g)) = &self.held {
            if *model == state.model_number
                && *age == state.age
                && *h == dt
                && *n == nz
            {
                return Ok(g.clone());
            }
        }
        let glc =
            composition_term::<P>(state, derived, &self.eos, self.smoothing)
                .map_err(|message| EngineError::Component {
                    component: "star-convective-mixing",
                    message,
                })?;
        let stamp = (state.model_number, state.age, dt);
        self.face_terms
            .publish(stamp, glc.clone())
            .map_err(|message| EngineError::Component {
                component: "star-convective-mixing",
                message,
            })?;
        self.held = Some((state.model_number, state.age, dt, nz, glc.clone()));
        Ok(glc)
    }
}

/// Index of `ln P_gas` in the frozen EOS results (`spyres-eos`
/// `types.rs`, MESA's `i_lnPgas`).
const I_LN_PGAS: usize = 0;

/// The smoothed Ledoux composition term of `state` at every face
/// ([`crate::ledoux`]), with the EOS `eos` of the state's species.
///
/// # Errors
///
/// On an EOS failure or a non-finite `B` ([`crate::ledoux::brunt_b`]).
pub fn composition_term<P: MathPolicy>(
    state: &State,
    derived: &Derived,
    eos: &Arc<FastEos>,
    smoothing: Smoothing,
) -> Result<Vec<f64>, String> {
    let nz = state.n_zones();
    let ns = state.x.n_species();
    let t: Vec<f64> = state.ln_t.iter().map(|v| P::exp(*v)).collect();
    let rho: Vec<f64> = state.ln_rho.iter().map(|v| P::exp(*v)).collect();
    let ln_peos = derived.eos.ln_p.val.clone();
    let peos: Vec<f64> = ln_peos.iter().map(|v| P::exp(*v)).collect();
    let r: Vec<f64> = state.ln_r.iter().map(|v| P::exp(*v)).collect();
    let m = face_masses(&state.dm);
    let dm_bar: Vec<f64> = (0..nz)
        .map(|k| {
            if k == 0 {
                0.5 * state.dm[0]
            } else {
                0.5 * (state.dm[k - 1] + state.dm[k])
            }
        })
        .collect();
    let mut xa = vec![0.0; nz * ns];
    for sp in 0..ns {
        for (k, v) in state.x.species(sp).iter().enumerate() {
            xa[k * ns + sp] = *v;
        }
    }
    let inp = crate::ledoux::BruntIn {
        dq: &state.dm,
        t: &t,
        rho: &rho,
        chi_t: &derived.eos.chi_t.val,
        peos: &peos,
        ln_peos: &ln_peos,
        m: &m,
        r: &r,
        dm_bar: &dm_bar,
        cgrav: G,
        xa: &xa,
        ns,
    };
    // First pass: record the EOS points; they are evaluated on the pool
    // and replayed in the same order by the second pass, so the result
    // does not depend on the thread count.
    let mut req: Vec<(f64, f64, Vec<f64>)> = Vec::new();
    crate::ledoux::brunt_b::<P, _>(&inp, |rho, t, x| {
        req.push((P::ln(rho), P::ln(t), x.to_vec()));
        Ok(0.0)
    })?;
    let n = req.len();
    let req = Arc::new(req);
    let job = {
        let req = Arc::clone(&req);
        let eos = Arc::clone(eos);
        move |c: usize| {
            (c * FACE_CHUNK..((c + 1) * FACE_CHUNK).min(n))
                .map(|i| {
                    let (ln_rho, ln_t, x) = &req[i];
                    eos.eval_zone(*ln_rho, *ln_t, x, i)
                        .map(|z| z.res[I_LN_PGAS])
                        .map_err(|e| format!("Ledoux term EOS: {e}"))
                })
                .collect::<Vec<_>>()
        }
    };
    let chunks = n.div_ceil(FACE_CHUNK);
    let pool = spyres_next_micro::pool::global();
    let parts = if pool.threads() < 2 || chunks <= 1 {
        (0..chunks).map(job).collect::<Vec<_>>()
    } else {
        spyres_next_micro::pool::map_chunks(pool, chunks, job)
    };
    let mut ln_pgas = Vec::with_capacity(n);
    for v in parts.into_iter().flatten() {
        ln_pgas.push(v?);
    }
    let mut next = ln_pgas.into_iter();
    let b = crate::ledoux::brunt_b::<P, _>(&inp, |_, _, _| {
        next.next()
            .ok_or_else(|| "Ledoux term: EOS replay ran out".to_owned())
    })?;
    Ok(crate::ledoux::composition_term(&b, smoothing))
}

/// Lab diagnostic (`#2222`): per face `[grad_rad, grad_t, d_mix, a]` of
/// the last call (entry 0, the surface, unused).
/// Two logs are equal when they share the same table.
#[derive(Debug, Clone, Default)]
pub struct FaceLog(pub Arc<Mutex<Vec<[f64; 4]>>>);

impl PartialEq for FaceLog {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

/// The convective-mixing transport component.
#[derive(Debug, Clone)]
pub struct ConvectiveMixing {
    /// Burns together with the mixing when set ([`crate::compose`]).
    pub composer: Option<crate::compose::Composer>,
    /// Burn error measure of the last coupled step.
    last_burn: f64,
    /// Mixing-length parameter (dimensionless).
    pub conv: Convection,
    /// Remove mixing singletons as MESA does by default (lab probe,
    /// `#2222`; `mix_info.f90:999-1076`): a single mixed face between
    /// unmixed ones is unmixed, a single unmixed face between mixed ones
    /// takes the mean of their `cdc = (4 pi r^2 rho)^2 D`.
    pub remove_singletons: bool,
    /// Which faces mixed in the last step (`a > 0`), for the remesher's
    /// merge block and composition floor (lab, `#2222`).
    pub mixed_faces: Option<Arc<Mutex<Vec<bool>>>>,
    /// Later passes of a try (same age and step) use the face coefficients
    /// of the first pass, as MESA keeps the start-of-step `D` through its
    /// coupled solve (`#2222`; on by default with the corrector, `#2225`).
    pub keep_first_pass_d: bool,
    /// MESA's `sig_term_limit` (default `1e13`, `mix_info.f90:1433-1445`):
    /// each face coefficient is capped at
    /// `sig_term_limit * min(dm_k, dm_{k-1}) / dt`, which keeps the mixing
    /// terms `dt a / dm` of the composition solve below `sig_term_limit`.
    pub sig_term_limit: f64,
    /// `(age, dt, a)` of the last first pass.
    first_pass: Option<(f64, f64, Vec<f64>)>,
    /// Lab diagnostic: the face table of the last call.
    pub face_log: Option<FaceLog>,
    /// The Ledoux composition term (`#2225`, P3a); required under
    /// [`Criterion::Ledoux`] and refused otherwise.
    pub ledoux: Option<LedouxTerm>,
    /// Why the Ledoux composition term could not be built, if it could
    /// not; the mixing reports it when it refuses the step.
    pub ledoux_unavailable: Option<String>,
    /// MESA's overshooting at the convective boundaries (`#2225`, P3a;
    /// no sets, MESA's default: none, and the plain path).
    pub overshoot: Overshoot,
    /// Mass and charge numbers `(A, Z)` of each species, in state order,
    /// for the hydrogen and helium fractions of the burning classes and
    /// the central `Ye` of `set_min_D_mix`.
    pub species: Vec<(f64, f64)>,
    /// MESA's `remove_mixing_glitches` (`#2225`, P3a; `None`: off, while
    /// MESA's default is on).
    pub glitches: Option<Glitches>,
    /// MESA's `set_min_D_mix` (`None`: off, MESA's default).
    pub min_d_mix: Option<MinDMix>,
}

/// MESA's `remove_mixing_singletons` on the face coefficients `a` (length
/// `nz + 1`, `a[k] = cdc_k / dm_bar_k`, `a[0] = a[nz] = 0`). MESA's faces
/// `1..=nz` are faces `0..nz` here; the surface face here is always
/// unmixed, so only the interior faces and the centre end are treated, in
/// MESA's order and in place.
fn remove_singletons(a: &mut [f64], dm: &[f64]) {
    let nz = dm.len();
    if nz < 3 {
        return;
    }
    let dm_bar = |k: usize| 0.5 * (dm[k - 1] + dm[k]);
    for k in 1..nz - 1 {
        if a[k] == 0.0 {
            if a[k - 1] != 0.0 && a[k + 1] != 0.0 {
                let cdc =
                    0.5 * (a[k - 1] * dm_bar(k - 1) + a[k + 1] * dm_bar(k + 1));
                a[k] = cdc / dm_bar(k);
            }
        } else if a[k - 1] == 0.0 && a[k + 1] == 0.0 {
            a[k] = 0.0;
        }
    }
    // MESA's face nz (here nz - 1), with only its outer neighbour.
    let k = nz - 1;
    if a[k] == 0.0 {
        if a[k - 1] != 0.0 {
            a[k] = a[k - 1] * dm_bar(k - 1) / dm_bar(k);
        }
    } else if a[k - 1] == 0.0 {
        a[k] = 0.0;
    }
}

/// MESA's default `sig_term_limit` (`controls.defaults`).
pub const SIG_TERM_LIMIT: f64 = 1e13;

/// MESA's limit on the mixing coefficients (`get_convection_sigmas`,
/// `mix_info.f90:1433-1445` at `26.4.1`) on the face coefficients `a`
/// (length `nz + 1`, g/s, faces surface first) of cells of mass `dm` (g)
/// over a step `dt` (s): nothing if every `a < 1`, otherwise each mixed
/// face is capped at `limit * min(dm_k, dm_{k-1}) / dt`. MESA's defaults
/// text gives the reason: with `c = dt a / dm` the composition matrix is
/// ill-conditioned once `2 c >> 1`; above `c ~ 1e16` the solve no longer
/// conserves each cell's nucleons to the sum limit (lab `#2225`).
///
/// MESA's second limit, "limit sigma to avoid negative mass fractions"
/// (`mix_info.f90:1448-1557`), acts only for a central temperature above
/// `Tcenter_max_for_sig_min_factor_full_off` (default `2.8e9` K) and is
/// not transcribed.
pub fn limit_sig(a: &mut [f64], dm: &[f64], dt: f64, limit: f64) {
    if a.iter().all(|&v| v < 1.0) {
        return;
    }
    let nz = dm.len();
    for (k, v) in a.iter_mut().enumerate().take(nz) {
        if *v == 0.0 {
            continue;
        }
        let m = if k > 0 { dm[k].min(dm[k - 1]) } else { dm[k] };
        let lim = limit * m / dt;
        if *v > lim {
            *v = lim;
        }
    }
}

impl ConvectiveMixing {
    /// Mixing with convection settings `conv`.
    #[must_use]
    pub fn new(conv: Convection) -> Self {
        Self {
            composer: None,
            last_burn: 0.0,
            conv,
            remove_singletons: false,
            mixed_faces: None,
            keep_first_pass_d: false,
            sig_term_limit: SIG_TERM_LIMIT,
            first_pass: None,
            face_log: None,
            ledoux: None,
            ledoux_unavailable: None,
            overshoot: Overshoot::default(),
            species: Vec::new(),
            glitches: None,
            min_d_mix: None,
        }
    }

    /// Mixing coupled with burning by `composer` in one implicit solve.
    #[must_use]
    pub fn coupled(
        conv: Convection,
        composer: crate::compose::Composer,
    ) -> Self {
        Self {
            composer: Some(composer),
            last_burn: 0.0,
            conv,
            remove_singletons: false,
            mixed_faces: None,
            keep_first_pass_d: false,
            sig_term_limit: SIG_TERM_LIMIT,
            first_pass: None,
            face_log: None,
            ledoux: None,
            ledoux_unavailable: None,
            overshoot: Overshoot::default(),
            species: Vec::new(),
            glitches: None,
            min_d_mix: None,
        }
    }
}

fn mix_error(message: String) -> EngineError {
    EngineError::Component {
        component: "star-convective-mixing",
        message,
    }
}

impl ConvectiveMixing {
    /// Whether the face coefficients come from MESA's mixing table:
    /// with the glitch removal, overshooting or the `min_D_mix` floor on.
    fn table_on(&self) -> bool {
        self.glitches.is_some()
            || self.overshoot.is_on()
            || self.min_d_mix.is_some()
    }

    /// The mixing table after MESA's stages of `set_mixing_info`
    /// (`star/private/mix_info.f90:157-246`) that are on: the glitch
    /// removal, the convective boundaries and `add_overshooting`, and
    /// `set_min_D_mix`, in MESA's order. Not done: `T_mix_limit`
    /// (default 0), predictive mixing, RTI, rotation.
    fn mixing_table<P: MathPolicy>(
        &self,
        state: &State,
        derived: &Derived,
        prof: &[FaceMix<P>],
        glc: &[f64],
    ) -> Result<MixTable, EngineError> {
        self.overshoot.check().map_err(mix_error)?;
        if self.species.len() != state.x.n_species() {
            return Err(mix_error(format!(
                "the mixing table needs (A, Z) of each of the {} species ({} given)",
                state.x.n_species(),
                self.species.len()
            )));
        }
        if self.glitches.is_some() && self.remove_singletons {
            return Err(mix_error(
                "the glitch removal and the lab's singleton removal on the coefficients are exclusive".into(),
            ));
        }
        let mut t = mix_table::<P>(
            state,
            derived,
            prof,
            glc,
            self.conv.alpha,
            &self.species,
        );
        if let Some(g) = &self.glitches {
            t.remove_glitches(g).map_err(mix_error)?;
        }
        if self.overshoot.is_on() {
            t.set_cz_boundary_info().map_err(mix_error)?;
            let b = t.locate_convection_boundaries(&self.overshoot.burn);
            crate::overshoot::add_overshooting::<P>(
                &mut t,
                &b,
                &self.overshoot,
            )
            .map_err(mix_error)?;
        }
        if let Some(md) = &self.min_d_mix {
            let nz = state.n_zones();
            let x: Vec<f64> = (0..state.x.n_species())
                .map(|sp| state.x.get(sp, nz - 1))
                .collect();
            t.apply_min_d_mix(md, ye(&x, &self.species), M_SUN);
        }
        Ok(t)
    }
}

/// MESA's mixing table of `state` (`#2225`, P3a): the face profile `prof`
/// (from [`face_profile_with`]) with the composition term `glc` (empty:
/// zero), the mixing-length parameter `alpha` and the mass and charge
/// numbers `(A, Z)` of each species `species` (state order; `X` and `Y`
/// sum the species of charge 1 and 2 as MESA's `basic_composition_info`
/// does, `chem/public/chem_lib.f90:204-218`). `cdc = D (4 pi r^2
/// rho_face)^2` with the face density of the profile. The coefficients
/// are formed from `D`, as MESA's are, so a table no stage changes gives
/// the plain path's coefficients bit for bit.
#[must_use]
pub fn mix_table<P: MathPolicy>(
    state: &State,
    derived: &Derived,
    prof: &[FaceMix<P>],
    glc: &[f64],
    alpha: f64,
    species: &[(f64, f64)],
) -> MixTable {
    let nz = state.n_zones();
    let m = face_masses(&state.dm);
    let xmstar = m[0];
    let r: Vec<f64> = state.ln_r.iter().map(|v| P::exp(*v)).collect();
    let rho: Vec<f64> = state.ln_rho.iter().map(|v| P::exp(*v)).collect();
    let ga = &derived.eos.grad_ad.val;
    // The face `grad_ad` of the mixing-length kernel
    // ([`crate::physics::face_mixing`]); face 1 stands in for 0.
    let grada: Vec<f64> = (0..nz)
        .map(|k| {
            let kk = k.max(1).min(nz - 1);
            let (dmo, dmi) = (state.dm[kk - 1], state.dm[kk]);
            dmi / (dmo + dmi) * ga[kk - 1] + dmo / (dmo + dmi) * ga[kk]
        })
        .collect();
    let sum_charge = |z: f64| -> Vec<f64> {
        (0..nz)
            .map(|k| {
                let mut v = 0.0;
                for (sp, (_, zz)) in species.iter().enumerate() {
                    #[allow(clippy::float_cmp)]
                    if *zz == z {
                        v += state.x.get(sp, k);
                    }
                }
                v
            })
            .collect()
    };
    let mut t = MixTable {
        d: prof.iter().map(|p| p.1.d_mix.val()).collect(),
        cdc: vec![0.0; nz],
        conv_vel: prof.iter().map(|p| p.1.v_c.val()).collect(),
        class: prof.iter().map(|p| p.2).collect(),
        cz_bdy_dq: vec![0.0; nz],
        gradr: prof.iter().map(|p| p.1.grad_rad.val()).collect(),
        grad_l: (0..nz)
            .map(|k| grada[k] + glc.get(k).copied().unwrap_or(0.0))
            .collect(),
        grada,
        scale_height: prof.iter().map(|p| p.1.h_p.val()).collect(),
        mixing_length: prof.iter().map(|p| alpha * p.1.h_p.val()).collect(),
        alpha_mlt: vec![alpha; nz],
        grav: (0..nz).map(|k| G * m[k] / (r[k] * r[k])).collect(),
        q: m.iter().map(|v| v / xmstar).collect(),
        dq: state.dm.iter().map(|v| v / xmstar).collect(),
        r,
        rho,
        ln_t: state.ln_t.clone(),
        peos: derived.eos.ln_p.val.iter().map(|v| P::exp(*v)).collect(),
        ln_peos: derived.eos.ln_p.val.clone(),
        ln_d: state.ln_rho.clone(),
        m,
        x: sum_charge(1.0),
        y: sum_charge(2.0),
        cgrav: G,
        m_center: 0.0,
        xmstar,
        r_center: 0.0,
        mixing_length_alpha: alpha,
    };
    for k in 0..nz {
        let f = FOUR_PI * t.r[k] * t.r[k] * prof[k].0;
        t.cdc[k] = f * f * t.d[k];
    }
    t
}

impl Component for ConvectiveMixing {
    fn name(&self) -> &'static str {
        "star-convective-mixing"
    }

    /// The composer's memory ([`crate::compose::Composer::snapshot`]);
    /// empty without a composer.
    fn snapshot(&self) -> Vec<f64> {
        self.composer
            .as_ref()
            .map_or_else(Vec::new, crate::compose::Composer::snapshot)
    }

    /// The composer's per-zone memory ([`crate::compose::Composer::on_remesh`]).
    fn on_remesh(&mut self) {
        if let Some(c) = &self.composer {
            c.on_remesh();
        }
    }

    fn restore(&mut self, data: &[f64]) -> Result<(), String> {
        match &self.composer {
            Some(c) => c.restore(data),
            None if data.is_empty() => Ok(()),
            None => Err("mixing without a composer keeps no snapshot".into()),
        }
    }
}

impl<P: MathPolicy> RowContributor<P> for ConvectiveMixing {
    type Scratch = ();
}

/// Solves the implicit-diffusion system (rows below) for each right-hand
/// side in `rhs`, in place. The matrix is a diagonally dominant M-matrix,
/// so elimination needs no pivoting.
fn thomas(lo: &[f64], up: &[f64], rhs: &mut [&mut [f64]]) {
    // Rows are `-lo_k x_{k-1} + (1 + lo_k + up_k) x_k - up_k x_{k+1}` with
    // `lo, up >= 0`. Gaussian elimination keeps the pivot as
    // `piv_k = up_k + ex_k` with the row excess `ex_k = 1 + lo_k ex_{k-1} /
    // piv_{k-1} > 0`, a sum of positive terms, so no cancellation occurs
    // however large the coefficients (fully mixed regions reach
    // `lo ~ 1e27`).
    let n = up.len();
    let mut c = vec![0.0; n];
    let mut d = vec![0.0; n];
    let mut ex_prev = 0.0;
    let mut piv_prev = 1.0;
    for k in 0..n {
        let ex = 1.0 + lo[k] * (ex_prev / piv_prev);
        let piv = up[k] + ex;
        d[k] = 1.0 / piv;
        c[k] = up[k] * d[k];
        ex_prev = ex;
        piv_prev = piv;
    }
    for b in rhs.iter_mut() {
        for k in 0..n {
            let prev = if k == 0 { 0.0 } else { lo[k] * b[k - 1] };
            b[k] = (b[k] + prev) * d[k];
        }
        for k in (0..n.saturating_sub(1)).rev() {
            b[k] += c[k] * b[k + 1];
        }
    }
}

impl<P: MathPolicy> Transport<P> for ConvectiveMixing {
    fn mode(&self) -> TransportMode {
        TransportMode::Split(Corrector::None)
    }

    /// The composer's start states ([`crate::compose::Composer::carry_starts`]).
    fn carry_through_remesh(
        &mut self,
        new_dm: &[f64],
        carry: &mut CarryFn<'_>,
    ) -> Result<(), EngineError> {
        match &self.composer {
            Some(c) => c.carry_starts(new_dm, carry),
            None => Ok(()),
        }
    }

    /// The composer's response corrector
    /// ([`crate::compose::Composer::take_skipped`]).
    fn skip_structure(&mut self) -> bool {
        self.composer
            .as_ref()
            .is_some_and(crate::compose::Composer::take_skipped)
    }

    /// The composer's response corrector
    /// ([`crate::compose::Composer::after_structure`]).
    fn after_structure(
        &mut self,
        trial: &mut State,
    ) -> Result<bool, EngineError> {
        match &self.composer {
            Some(c) => c.after_structure::<P>(trial),
            None => Ok(false),
        }
    }

    fn split_step(
        &mut self,
        state: &mut State,
        derived: &Derived,
        _products: &StepProducts,
        dt: f64,
        work: &mut CostCounters,
    ) -> Result<(), EngineError> {
        let nz = state.n_zones();
        let glc = match (&self.conv.criterion, &mut self.ledoux) {
            (Criterion::Schwarzschild, None) => Vec::new(),
            (Criterion::Ledoux(_), Some(l)) => l.term::<P>(state, derived, dt)?,
            (Criterion::Ledoux(_), None) => {
                return Err(EngineError::Component {
                    component: "star-convective-mixing",
                    message: format!(
                        "the Ledoux criterion needs its composition term{}",
                        self.ledoux_unavailable
                            .as_ref()
                            .map_or_else(String::new, |e| format!(": {e}"))
                    ),
                })
            }
            (Criterion::Schwarzschild, Some(_)) => {
                return Err(EngineError::Component {
                    component: "star-convective-mixing",
                    message: "a Ledoux composition term under the Schwarzschild criterion".into(),
                })
            }
        };
        let prof = face_profile_with::<P>(state, derived, self.conv, &glc);
        work.record(WorkEvent::ProviderZones, 0);
        let mut a = vec![0.0; nz + 1];
        if self.table_on() {
            // MESA's sigma reads `D_mix` (`get_convection_sigmas`,
            // `star/private/mix_info.f90:1406-1423`), with this crate's face
            // density as on the plain path.
            let t = self.mixing_table::<P>(state, derived, &prof, &glc)?;
            for k in 1..nz {
                let r = P::exp(state.ln_r[k]);
                let s = FOUR_PI * r * r * prof[k].0;
                let dm_bar = 0.5 * (state.dm[k - 1] + state.dm[k]);
                a[k] = s * s * t.d[k] / dm_bar;
            }
        } else {
            for k in 1..nz {
                let r = P::exp(state.ln_r[k]);
                let s = FOUR_PI * r * r * prof[k].0;
                let dm_bar = 0.5 * (state.dm[k - 1] + state.dm[k]);
                let d = prof[k].1.d_mix.val().max(MIN_D_MIX);
                a[k] = s * s * d / dm_bar;
            }
        }
        if self.remove_singletons {
            remove_singletons(&mut a, &state.dm);
        }
        limit_sig(&mut a, &state.dm, dt, self.sig_term_limit);
        if self.keep_first_pass_d {
            #[allow(clippy::float_cmp)]
            match &self.first_pass {
                Some((age, h, a0))
                    if *age == state.age && *h == dt && a0.len() == a.len() =>
                {
                    a.clone_from(a0);
                }
                _ => self.first_pass = Some((state.age, dt, a.clone())),
            }
        }
        if let Some(f) = &self.face_log {
            if let Ok(mut v) = f.0.lock() {
                v.clear();
                v.extend(prof.iter().zip(&a).map(|((_, o, _), ak)| {
                    [o.grad_rad.val(), o.grad_t.val(), o.d_mix.val(), *ak]
                }));
            }
        }
        if let Some(f) = &self.mixed_faces {
            if let Ok(mut v) = f.lock() {
                v.clear();
                v.extend(a.iter().map(|x| *x > 0.0));
            }
        }
        if let Some(c) = &self.composer {
            self.last_burn = c.advance::<P>(state, &a, dt, work)?;
            return Ok(());
        }
        if a.iter().all(|v| *v == 0.0) {
            return Ok(());
        }
        let (mut lo, mut up) = (vec![0.0; nz], vec![0.0; nz]);
        for k in 0..nz {
            let f = dt / state.dm[k];
            lo[k] = a[k] * f;
            up[k] = a[k + 1] * f;
        }
        let mut cols: Vec<Vec<f64>> = (0..N_SPECIES)
            .map(|s| state.x.species(s).to_vec())
            .collect();
        let mut views: Vec<&mut [f64]> =
            cols.iter_mut().map(Vec::as_mut_slice).collect();
        thomas(&lo, &up, &mut views);
        for (s, col) in cols.iter().enumerate() {
            if let Some(k) = col.iter().position(|v| !v.is_finite()) {
                return Err(EngineError::Component {
                    component: "star-convective-mixing",
                    message: format!("non-finite abundance at zone {k}"),
                });
            }
            state.x.species_mut(s).copy_from_slice(col);
        }
        Ok(())
    }

    fn estimate(&self) -> EstimatorTerm {
        if self.composer.is_some() {
            EstimatorTerm {
                source: ErrorSource::Burn,
                value: self.last_burn,
            }
        } else {
            EstimatorTerm::zero(ErrorSource::Lag)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::limit_sig;

    #[test]
    fn sig_is_capped_at_the_limit_times_the_smaller_cell_mass_over_dt() {
        // Faces 0..=3 of three cells; face 0 is the surface (a = 0).
        let dm = [2.0e30, 1.0e30, 4.0e30];
        let dt = 1e13;
        // Limits: face 1 1e13 * 1e30 / 1e13 = 1e30, face 2 also 1e30.
        let mut a = vec![0.0, 5.0e30, 2.0e29, 0.0];
        limit_sig(&mut a, &dm, dt, 1e13);
        assert_eq!(a, vec![0.0, 1.0e30, 2.0e29, 0.0]);
    }

    #[test]
    fn sig_below_one_everywhere_is_left_alone() {
        // MESA returns before the cap when max(sig) < 1, whatever the cap.
        let mut a = vec![0.0, 0.5, 0.9, 0.0];
        limit_sig(&mut a, &[1.0, 1.0, 1.0], 1e30, 1e13);
        assert_eq!(a, vec![0.0, 0.5, 0.9, 0.0]);
    }
}
