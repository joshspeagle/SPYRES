// SPDX-License-Identifier: GPL-3.0-or-later
//! Running the star: the start state from a frozen-engine capture, the
//! evolution loop with its stopping condition, per-step records and the
//! MESA-layout history the comparison scripts read.

use spyres_next_micro::timers;
use std::fmt::Write as _;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use spyres_next_capture::Capture;
use spyres_next_engine::extras::NoExtras;
use spyres_next_engine::mesh::{MassMap, MassRate};
use spyres_next_engine::micro::{
    BatchKey, EosOut, NetOut, Provider, ThermoBatch, NUM_EPS_CATEGORIES,
};
use spyres_next_engine::state::{Derived, SpeciesMajor, State};
use spyres_next_engine::{Engine, StepOutcome};
use spyres_next_micro::{
    species_of_net_in_dir, OracleEos, OracleKap, OracleNeu,
};
use spyres_next_num::{CostCounters, Exact, MathPolicy, Real};

use crate::consts::{
    AMU, BOLTZM, FOUR_PI, L_SUN, M_SUN, R_SUN, SIGMA_SB, YEAR,
};
use crate::error::ToyError as StarError;
use crate::ledoux_term::WindowedTerm;
use crate::mixing::face_profile_with;
use crate::mlt::{Convection, MltOption};
use crate::physics::{abar_zbar, face_mixing_thermo, thermo_batch, CellData};
use crate::recipe::{StarConfig, StarRecipe};
use crate::remesh::{PlanInputs, RemapRecord};
use crate::rowmicro::{row_micro, RowMicro, ShiftStats};
use crate::species::{Species, StarNetwork};

/// The microphysics of the recipe, for outputs and replay checks.
#[derive(Debug, Clone)]
pub struct Micro {
    /// Oracle EOS.
    pub eos: OracleEos,
    /// Oracle opacity.
    pub kap: OracleKap,
    /// Thermal neutrinos ([`StarConfig::non_nuc_neu_factor`]).
    pub neu: OracleNeu,
    /// Whether thermal neutrino losses are time-centred as `0.5 * (start +
    /// end)` (`hydro_energy.f90:241-245`, `evolve.f90:1241-1242`).
    pub neu_mean: bool,
    /// Shared post-split-burn start thermal neutrino losses written by
    /// `StarStructure::prepare_structure` for the ledger.
    pub neu_start_shared: Arc<std::sync::Mutex<Vec<f64>>>,
    /// Compiled network with its species table.
    pub net: Arc<StarNetwork>,
    /// Under the Ledoux criterion: the EOS of the composition term and
    /// its smoothing, for the convection columns of the history rows.
    pub ledoux:
        Option<(Arc<spyres_next_eos::FastEos>, crate::ledoux::Smoothing)>,
    /// The structure equations' energy form, for the energy balance.
    pub energy_form: crate::physics::EnergyForm,
    /// Whether a step that adds mass takes the total-energy form
    /// ([`crate::physics::accretion_form`]).
    pub accrete_total: bool,
    /// Whether time-centred pressure is enabled for [`EnergyForm::LocalWork`].
    pub time_centered_local_work: bool,
    /// The total-energy form's face work
    /// ([`crate::physics::TotalWork`]).
    pub total_work: crate::physics::TotalWork,
    /// Whether the energy balance counts the face velocities' kinetic
    /// energy (off only under [`StarConfig::kinetic_balance_fault`]).
    pub kinetic_in_balance: bool,
    /// The irradiation, for the energy balance
    /// ([`StarConfig::irradiation`]).
    pub irradiation: crate::irradiation::Irradiation,
    /// Optional entropy-relaxation extra heating term for the energy balance
    /// ([`StarConfig::relax_extra_heat`]).
    pub relax_extra_heat: Option<crate::relax_ops::RelaxEntropyHeat>,
    /// Shared per-cell injected heating (`erg g^-1 s^-1`) for the
    /// energy balance when [`StarConfig::extra_heat`] is active.
    pub injected_extra_heat: Option<Arc<std::sync::Mutex<Vec<f64>>>>,
    /// Shared per-cell `eps_diffusion` total (`erg g^-1 s^-1`: diffusion
    /// settling heat, WD sedimentation, phase separation, and injected
    /// extra heat). When `Some`, [`Self::energy_balance_with_eps`] uses
    /// this instead of `injected_extra_heat` so injected heat is counted
    /// once.
    pub eps_diffusion: Option<Arc<std::sync::Mutex<Vec<f64>>>>,
    /// The run's values a relax changes ([`StarConfig::live`]), which
    /// replace [`Self::irradiation`] when set.
    pub live: Option<crate::irradiation::LiveControls>,
    /// The case's `other_cgrav` ([`StarConfig::cgrav`]), whose held
    /// profile the energy balance reads for the potential energy.
    pub cgrav: Option<crate::cgrav::Cgrav>,
}

/// Reads a per-cell optional heating buffer shared from `StarStructure`.
///
/// An absent or empty buffer means zero heating; any non-empty buffer whose
/// length differs from `nz` is an explicit error naming both lengths.
fn read_heat_slot(
    slot: Option<&Arc<std::sync::Mutex<Vec<f64>>>>,
    name: &str,
    nz: usize,
) -> Result<Option<Vec<f64>>, StarError> {
    let Some(s) = slot else {
        return Ok(None);
    };
    let v = s.lock().map_err(|_| {
        StarError::Model(format!("{name}: buffer mutex poisoned"))
    })?;
    if v.is_empty() {
        return Ok(None);
    }
    if v.len() != nz {
        return Err(StarError::Model(format!(
            "{name}: buffer length {} != nz {nz}",
            v.len()
        )));
    }
    Ok(Some(v.clone()))
}

/// Restores `pending_after_start_job` after a step retry when the attempted
/// step carried the post-cut marker.
fn restore_after_start_job(
    pending: &mut bool,
    attempted_after_start_job: bool,
) {
    if attempted_after_start_job {
        *pending = true;
    }
}

/// Evaluates gas pressure `ln(P_gas / dyn cm^-2)` under `cfg`'s EOS settings
/// for a single zone `(ln_rho, ln_t, xa)` (e.g. `build_isothermal_ball`).
///
/// # Errors
/// When the network species cannot be resolved or the EOS evaluation fails.
pub fn eval_ln_pgas(
    cfg: &StarConfig,
    ln_rho: f64,
    ln_t: f64,
    xa: &[f64],
) -> Result<f64, String> {
    let sp =
        species_of_net_in_dir(&cfg.net_name, cfg.special_rates.dir.as_deref())?;
    let chem_id: Vec<usize> = sp.iter().map(|s| s.chem_id).collect();
    let eos = spyres_next_eos::FastEos::with_config(chem_id, cfg.eos_config())
        .map_err(|e| format!("FastEos init: {e}"))?;
    let z = eos
        .eval_zone(ln_rho, ln_t, xa, 0)
        .map_err(|e| format!("eval_ln_pgas: {e}"))?;
    Ok(z.res[spyres_eos::I_LN_PGAS])
}

impl Micro {
    /// The per-face gravitational constant the energy balance reads: the
    /// case's held `cgrav` ([`crate::cgrav::Cgrav::held`]), empty
    /// (standard) without one.
    fn cgrav_held(&self) -> Vec<f64> {
        self.cgrav
            .as_ref()
            .map_or_else(Vec::new, crate::cgrav::Cgrav::held)
    }

    /// The Ledoux composition term of `state` with its microphysics
    /// `derived` ([`crate::mixing::composition_term`]); empty under the
    /// Schwarzschild criterion.
    ///
    /// # Errors
    /// On an EOS failure or a non-finite term.
    pub fn composition_term(
        &self,
        state: &State,
        derived: &Derived,
    ) -> Result<Vec<f64>, StarError> {
        self.ledoux.as_ref().map_or_else(
            || Ok(Vec::new()),
            |(eos, smoothing)| {
                crate::mixing::composition_term::<Exact>(
                    state, derived, eos, *smoothing,
                )
                .map_err(StarError::Model)
            },
        )
    }

    /// The history row of `state` after a step of `dt` (s) from its fresh
    /// evaluation `eval` (`iters` Newton iterations and `retries` retries in
    /// the step), with the composition term formed only where the
    /// row reads it ([`HistoryRow::of_evaluated_windowed`]); also the EOS
    /// calls of that term. `walks` says whether to walk the core and the
    /// envelope; an unwalked `mass_conv_core` or `mass_conv_env` is `NaN`,
    /// for the caller to take from the mixing table.
    ///
    /// # Errors
    /// On an EOS failure or a non-finite term.
    pub fn history_row(
        &self,
        state: &State,
        dt: f64,
        eval: &(Derived, NetOut),
        conv: Convection,
        (iters, retries): (u64, u64),
        walks: (bool, bool),
    ) -> Result<(HistoryRow, u64), StarError> {
        HistoryRow::of_evaluated_windowed_cgrav(
            &self.net.species,
            state,
            dt,
            eval,
            conv,
            self.ledoux.as_ref().map(|(eos, sm)| (eos, *sm)),
            iters,
            retries,
            walks,
            &self.cgrav_held(),
        )
    }

    /// Builds the microphysics for `cfg`, checking that the network's
    /// species are the ones this crate's species constants describe.
    ///
    /// # Errors
    /// On a network that cannot be loaded, lacks a species the star reads
    /// by name ([`Species::new`]), or has a number of species the
    /// composition solve is not compiled for ([`crate::compose::SIZES`]).
    pub fn new(cfg: &StarConfig) -> Result<Self, StarError> {
        Self::new_with_screening(cfg, false)
    }

    /// Builds the microphysics for `cfg`, optionally disabling plasma
    /// screening (`other_screening` returning `screen = 1`).
    ///
    /// # Errors
    /// As [`Self::new`].
    pub fn new_with_screening(
        cfg: &StarConfig,
        no_screening: bool,
    ) -> Result<Self, StarError> {
        let net = StarNetwork::for_config_with_screening(cfg, no_screening)
            .map_err(|e| {
                StarError::Model(format!("network {}: {e}", cfg.net_name))
            })?;
        // A network file in the case's folder is read first, as MESA's
        // `<work dir>/<net file>` (`net/private/net_initialize.f90:286-302`).
        let sp = species_of_net_in_dir(
            &cfg.net_name,
            cfg.special_rates.dir.as_deref(),
        )
        .map_err(StarError::Model)?;
        let names: Vec<&str> = sp.iter().map(|s| s.name.as_str()).collect();
        if names != net.species.names() {
            return Err(StarError::Model(format!(
                "network {}: chemistry species {names:?} differ from the \
                 compiled network's {:?}",
                cfg.net_name,
                net.species.names()
            )));
        }
        let eos_cfg = cfg.eos_config();
        let eos = OracleEos::new(sp.iter().map(|s| s.chem_id).collect())
            .with_eos_config(eos_cfg)
            .with_skye_phase_mode(cfg.skye_phase_mode);
        let kap_cfg = spyres_next_micro::KapConfig {
            zbase: cfg.zbase,
            ..cfg.kap.clone()
        };
        let kap = OracleKap::new(&eos, &kap_cfg, cfg.opacity)?
            .with_op_mono(cfg.op_mono.as_ref())?
            .with_simple_es(cfg.simple_es_kap);
        let ledoux = match cfg.conv.criterion {
            crate::mlt::Criterion::Schwarzschild => None,
            crate::mlt::Criterion::Ledoux(_) => {
                let e = spyres_next_eos::FastEos::with_config(
                    eos.chem_id().to_vec(),
                    *eos.eos_config(),
                )
                .map_err(|e| StarError::Model(e.to_string()))?;
                Some((Arc::new(e), cfg.ledoux_smoothing))
            }
        };
        if let Some(rc) = &cfg.receipts {
            use crate::receipts::ReceiptValue;
            let at = "crates/spyres-next-star/src/run.rs:135";
            rc.take(
                "new_net_name",
                ReceiptValue::Str(cfg.net_name.to_ascii_lowercase()),
                "Micro::new",
                at,
            );
            rc.take("change_net", ReceiptValue::Present, "Micro::new", at);
            rc.take(
                "change_initial_net",
                ReceiptValue::Present,
                "Micro::new",
                at,
            );
            rc.take(
                "use_special_weak_rates",
                ReceiptValue::Bool(cfg.special_weak_rates.is_some()),
                "Micro::new",
                at,
            );
            let eos_at = "crates/spyres-next-star/src/run.rs:164";
            let rule_name = match eos_cfg.skye.skye_solid_mixing_rule {
                spyres_eos::SkyeSolidMixingRule::Pc => "pc",
                // Ogata uses PC for ion charge ratios Z_j / Z_i > 4 (#2465).
                spyres_eos::SkyeSolidMixingRule::Ogata => "ogata",
            };
            rc.take(
                "use_freeeos",
                ReceiptValue::Bool(eos_cfg.use_free_eos),
                "Micro::new",
                eos_at,
            );
            rc.take(
                "use_skye",
                ReceiptValue::Bool(eos_cfg.use_skye),
                "Micro::new",
                eos_at,
            );
            rc.take(
                "use_pc",
                ReceiptValue::Bool(eos_cfg.use_pc),
                "Micro::new",
                eos_at,
            );
            rc.take(
                "use_opal_scvh",
                ReceiptValue::Bool(eos_cfg.use_opal_scvh),
                "Micro::new",
                eos_at,
            );
            rc.take(
                "use_simple_skye_blends",
                ReceiptValue::Bool(eos_cfg.skye.use_simple_skye_blends),
                "Micro::new",
                eos_at,
            );
            rc.take(
                "skye_solid_mixing_rule",
                ReceiptValue::Str(rule_name.to_owned()),
                "Micro::new",
                eos_at,
            );
            let kap_at = "crates/spyres-next-star/src/run.rs:168";
            rc.take(
                "kap_file_prefix",
                ReceiptValue::Str(
                    kap_cfg.kap_option.prefix().to_ascii_lowercase(),
                ),
                "Micro::new",
                kap_at,
            );
            rc.take(
                "kap_lowt_prefix",
                ReceiptValue::Str(
                    kap_cfg.kap_low_t_option.prefix().to_ascii_lowercase(),
                ),
                "Micro::new",
                kap_at,
            );
            rc.take(
                "kap_co_prefix",
                ReceiptValue::Str(
                    kap_cfg.kap_co_option.prefix().to_ascii_lowercase(),
                ),
                "Micro::new",
                kap_at,
            );
            rc.take(
                "use_type2_opacities",
                ReceiptValue::Bool(kap_cfg.use_type2_opacities),
                "Micro::new",
                kap_at,
            );
            rc.take(
                "use_zbase_for_type1",
                ReceiptValue::Bool(kap_cfg.use_zbase_for_type1),
                "Micro::new",
                kap_at,
            );
            rc.take(
                "use_simple_es_for_kap",
                ReceiptValue::Bool(cfg.simple_es_kap),
                "Micro::new",
                kap_at,
            );
            if let Some(om) = &cfg.op_mono {
                rc.take(
                    "use_op_mono_alt_get_kap",
                    ReceiptValue::Bool(om.use_op_mono_alt_get_kap),
                    "Micro::new",
                    kap_at,
                );
                rc.take(
                    "op_mono_method",
                    ReceiptValue::Str(om.op_mono_method.to_ascii_lowercase()),
                    "Micro::new",
                    kap_at,
                );
            }
            rc.take(
                "aesopus_filename",
                ReceiptValue::Str(
                    cfg.kap.aesopus_filename.to_ascii_lowercase(),
                ),
                "Micro::new",
                kap_at,
            );
            rc.take(
                "screening_mode",
                ReceiptValue::Str(net.screening_mode_name().to_owned()),
                "Micro::new",
                kap_at,
            );
        }
        Ok(Self {
            eos,
            kap,
            neu: OracleNeu {
                factor: cfg.non_nuc_neu_factor,
            },
            neu_mean: cfg.neu_mean,
            neu_start_shared: Arc::new(std::sync::Mutex::new(Vec::new())),
            net: Arc::new(net),
            ledoux,
            energy_form: cfg.energy_form,
            accrete_total: cfg.accrete_total_energy,
            time_centered_local_work: cfg.time_centered_local_work,
            total_work: cfg.total_work,
            kinetic_in_balance: !cfg.kinetic_balance_fault,
            irradiation: cfg.irradiation,
            relax_extra_heat: cfg.relax_extra_heat.clone(),
            injected_extra_heat: None,
            eps_diffusion: None,
            live: cfg.live.clone(),
            cgrav: cfg.cgrav.clone(),
        })
    }

    /// Energy balance of the structure equations over an accepted step
    /// from `prev` to `cur` (`#2225`): returns `(error, conservative,
    /// L_surf)` in erg s^-1, where `error = L_0 - sum_k dm_k (eps_nuc -
    /// eps_nu + eps_grav)` is the sum of the luminosity rows
    /// ([`crate::physics`]) at `cur` with fresh microphysics, `eps_grav =
    /// -(e - e^n) / dt - P (1/rho - 1/rho^n) / dt` and `e^n` the energy at
    /// `prev`'s density and temperature with `cur`'s composition; and
    /// `conservative` the same with `e^n` the energy of `prev` itself (its
    /// own composition), the balance of total energy that MESA's `dedt`
    /// form conserves. `error` is zero for an exact solve with exact
    /// microphysics of the recipe's default form; `conservative` is zero
    /// for one of the held-start-energy form. For cells a mass change
    /// rescaled (`map`, the accepted try's), `e^n` and `rho^n` come from the
    /// material each holds, as the structure equations take them.
    ///
    /// # Errors
    /// On a provider failure.
    pub fn energy_balance(
        &self,
        prev: &State,
        cur: &State,
        map: Option<&MassMap>,
        dt: f64,
    ) -> Result<(f64, f64, f64), StarError> {
        // Not measured (NaN) when a remesh changed the zone count: `prev`
        // is then on another mesh (`#2222`). [`evolve`] also detects a
        // remesh that keeps the count, by the remesher's generation.
        if prev.n_zones() != cur.n_zones() {
            return Ok(not_measured(cur));
        }
        let cur_eval = self.evaluate(cur)?;
        let (d_prev, _) = self.evaluate(prev)?;
        self.energy_balance_of(prev, &d_prev, cur, &cur_eval, map, dt)
    }

    /// The accepted try's split burn `r` as MESA's books take it
    /// ([`SplitHeat`]): `None` when it burned no cell. The energy after the
    /// burn is one EOS batch of the burned composition at the burn's
    /// density and temperature ([`crate::opsplit::SplitTry::burned_batch`]).
    ///
    /// # Errors
    /// On an EOS failure.
    pub fn split_heat(
        &self,
        r: &crate::opsplit::SplitTry,
        model: u64,
    ) -> Result<Option<SplitHeat>, StarError> {
        if !r.cells.iter().any(|c| *c) {
            return Ok(None);
        }
        let b = r.burned_batch(&self.net.species);
        let mut out = EosOut::default();
        Provider::<Exact>::eval_batch(
            &self.eos,
            BatchKey::new(model, 9),
            &b,
            &mut out,
            &mut (),
            &mut CostCounters::default(),
        )?;
        Ok(Some(SplitHeat {
            cells: r.cells.clone(),
            avg_eps: r.avg_eps.clone(),
            e_burned: out.e.val,
        }))
    }

    /// MESA's `eps_nuc_categories` under `op_split_burn`
    /// (`struct_burn_mix.f90:1075-1125`, issue `#2496`): starts from
    /// `end_eps_cats` and replaces split-burned cells (`r.cells[k]`) with
    /// the network's category rates at `(T_start, rho_start, x_burned)`.
    /// Returns `Ok(None)` when no cell was split-burned or lengths disagree.
    ///
    /// # Errors
    /// On an EOS or network provider failure.
    pub fn split_burn_tstart_eps_cats(
        &self,
        r: &crate::opsplit::SplitTry,
        end_eps_cats: &[f64],
        model: u64,
    ) -> Result<Option<Vec<f64>>, StarError> {
        let nz = r.cells.len();
        if end_eps_cats.len() != NUM_EPS_CATEGORIES * nz {
            return Ok(None);
        }
        let Some((hot, hot_cats)) =
            eval_split_burn_tstart_hot_cats(&self.eos, &self.net, r, model)?
        else {
            return Ok(None);
        };
        let mut cats = end_eps_cats.to_vec();
        for (i, &k) in hot.iter().enumerate() {
            cats[k * NUM_EPS_CATEGORIES..(k + 1) * NUM_EPS_CATEGORIES]
                .copy_from_slice(
                    &hot_cats
                        [i * NUM_EPS_CATEGORIES..(i + 1) * NUM_EPS_CATEGORIES],
                );
        }
        Ok(Some(cats))
    }

    /// [`Micro::energy_balance`] from fresh evaluations of both states
    /// already made ([`Micro::evaluate`]): `d_prev` of `prev`, `cur_eval` of
    /// `cur`. Only the energy at `prev`'s density and temperature with
    /// `cur`'s composition is evaluated here. The check stays independent
    /// of the engine: it reads no held or cached microphysics.
    ///
    /// # Errors
    /// On a provider failure.
    pub fn energy_balance_of(
        &self,
        prev: &State,
        d_prev: &Derived,
        cur: &State,
        cur_eval: &(Derived, NetOut),
        map: Option<&MassMap>,
        dt: f64,
    ) -> Result<(f64, f64, f64), StarError> {
        self.energy_balance_with(
            prev, d_prev, cur, cur_eval, map, dt, true, None, None, None,
            &mut None,
        )
    }

    /// [`Micro::energy_balance_of`], with `trial` choosing whether the
    /// first balance (the energy at `prev`'s density and temperature with
    /// `cur`'s composition, one EOS batch) is evaluated; without it that
    /// balance is `NaN` and the conservative one needs no evaluation.
    /// With `bdf` (the step's [`crate::physics::TimeScheme::Bdf2`]
    /// constants), the balances are those of BDF2. In the total-energy
    /// form, `ledger` receives the step's change of the total energy of the
    /// material kept over the step `(from the fluxes, from the states)`
    /// (erg): `[dt (sum dm eps - L_0 + W_0) + b H] / a` with the held
    /// change `H` ([`crate::physics::Bdf2Terms::held_change`]; `a = 1`,
    /// `b = 0` under backward Euler), and `E(cur)` less the start state's
    /// energy of the kept material at the start radii. The two agree to
    /// the solve's residual. With `split` (the step's operator-split burn,
    /// [`SplitHeat`]), a cell burned alone heats at its `burn_avg_epsnuc`
    /// (MESA's `total_nuclear_heating`, `evolve.f90:1222-1231`), while
    /// keeping its true held, remapped, or post-adjust start energy — an
    /// intentional conservation departure from MESA's
    /// `non_epsnuc_energy_change_from_split_burn`
    /// (`struct_burn_mix.f90:100-117, 302`, `#2437`).
    ///
    /// With [`StarConfig::neu_mean`] (default `true`), the non-nuclear
    /// neutrino losses are the mean of the post-split-burn start loss and
    /// the end loss, matching MESA's luminosity row
    /// (`hydro_energy.f90:241-245`) and books (`total_non_nuc_neu_cooling`,
    /// `evolve.f90:1241-1242`). With `neu_mean = false`, both take the end
    /// state.
    ///
    /// # Errors
    /// On a provider failure.
    #[allow(clippy::too_many_arguments)]
    pub fn energy_balance_with(
        &self,
        prev: &State,
        d_prev: &Derived,
        cur: &State,
        cur_eval: &(Derived, NetOut),
        map: Option<&MassMap>,
        dt: f64,
        trial: bool,
        bdf: Option<&crate::physics::Bdf2Terms>,
        eps_mdot: Option<&crate::physics::EpsMdotStepData>,
        split: Option<&SplitHeat>,
        ledger: &mut Option<Ledger>,
    ) -> Result<(f64, f64, f64), StarError> {
        self.energy_balance_with_eps(
            prev, d_prev, cur, cur_eval, map, dt, trial, bdf, eps_mdot, split,
            None, ledger,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn energy_balance_with_eps(
        &self,
        prev: &State,
        d_prev: &Derived,
        cur: &State,
        cur_eval: &(Derived, NetOut),
        map: Option<&MassMap>,
        dt: f64,
        trial: bool,
        bdf: Option<&crate::physics::Bdf2Terms>,
        eps_mdot: Option<&crate::physics::EpsMdotStepData>,
        split: Option<&SplitHeat>,
        burn_eps: Option<&[f64]>,
        ledger: &mut Option<Ledger>,
    ) -> Result<(f64, f64, f64), StarError> {
        let (d, net) = cur_eval;
        // The start energy with the try's composition (`e_a`, the books of
        // the trial-composition rows) at the start `ln rho`, `ln T`: not
        // measured (`NaN`) unless `trial`.
        let start_at_try_x = |ln_rho: &[f64], ln_t: &[f64]| {
            if !trial {
                return Ok::<_, StarError>(vec![f64::NAN; cur.n_zones()]);
            }
            let mut b = thermo_batch(&self.net.species, cur);
            b.ln_rho.clear();
            b.ln_rho.extend_from_slice(ln_rho);
            b.ln_t.clear();
            b.ln_t.extend_from_slice(ln_t);
            let mut e0 = EosOut::default();
            Provider::<Exact>::eval_batch(
                &self.eos,
                BatchKey::new(cur.model_number, 8),
                &b,
                &mut e0,
                &mut (),
                &mut CostCounters::default(),
            )?;
            Ok(e0.e.val)
        };
        // With `eps_mdot` the start is the post-adjust state: the held
        // books (`e_c`) at the composition the adjustment left, as
        // `eps_mdot` itself (`#2398`).
        let (mut e_a, mut e_c) = if let Some(em) = eps_mdot {
            (
                start_at_try_x(&em.ln_rho_post_adjust, &em.ln_t_post_adjust)?,
                em.e_post_adjust.clone(),
            )
        } else {
            (
                start_at_try_x(&prev.ln_rho, &prev.ln_t)?,
                d_prev.eos.e.val.clone(),
            )
        };
        let mut rho0: Vec<f64> = if let Some(em) = eps_mdot {
            em.rho_post_adjust.clone()
        } else {
            prev.ln_rho.iter().map(|v| Exact::exp(*v)).collect()
        };
        // The form the step solved ([`crate::physics::accretion_form`]).
        let total_form = crate::physics::accretion_form(
            self.energy_form,
            self.accrete_total,
            map,
        ) == crate::physics::EnergyForm::TotalEnergy;
        let centered_total =
            total_form && self.total_work.start_share().is_some();
        let mut p0: Option<Vec<f64>> =
            if (!total_form && self.time_centered_local_work) || centered_total
            {
                Some(if let Some(em) = eps_mdot {
                    em.p_post_adjust.clone()
                } else {
                    d_prev.eos.ln_p.val.iter().map(|v| Exact::exp(*v)).collect()
                })
            } else {
                None
            };
        if eps_mdot.is_none() {
            if let Some(map) = map {
                self.mapped_start(
                    prev, cur, map, d_prev, trial, &mut e_a, &mut e_c,
                    &mut rho0,
                )?;
                if let Some(ps) = &mut p0 {
                    for k in 0..map.region {
                        let (mut m, mut p_sum) = (0.0, 0.0);
                        for &(cell, mass) in
                            &map.pieces[map.starts[k]..map.starts[k + 1]]
                        {
                            let j = cell.unwrap_or(0);
                            m += mass;
                            p_sum += mass * Exact::exp(d_prev.eos.ln_p.val[j]);
                        }
                        ps[k] = p_sum / m;
                    }
                }
            }
        }
        // Intentional conservation departure from MESA's
        // `struct_burn_mix.f90:100-117, 302` (`#2437`): split-burn cells keep
        // their true held, remapped, or post-adjust start energy in `e_c`
        // rather than overwriting it with `h.e_burned[k]`.
        // MESA's `dedt` form: the potential and work-flux terms per zone,
        // with the start radii at the same mass coordinates (or the
        // post-adjust start radii when `eps_mdot` is active).
        let r0 = if !total_form {
            None
        } else if let Some(em) = eps_mdot {
            Some(em.r_post_adjust.clone())
        } else {
            Some(crate::physics::start_radii(
                &crate::physics::face_masses(&cur.dm),
                &crate::physics::face_masses(&prev.dm),
                &prev.ln_r,
            ))
        };
        let cgrav = self.cgrav_held();
        let mut total = r0.as_ref().map(|r0| {
            crate::physics::total_energy_rates_cgrav(
                &cur.dm,
                &cur.ln_r,
                &d.eos.ln_p.val,
                (
                    r0,
                    if total_form {
                        self.total_work
                    } else {
                        crate::physics::TotalWork::EndPressure
                    },
                    p0.as_deref().unwrap_or(&[]),
                ),
                dt,
                bdf,
                (cur.inner.m, &cgrav),
            )
        });
        // Moving inner-boundary work (`hydro_energy.f90:643`):
        // `4 pi r_center^2 Peos_start(nz) v_center`.
        if total_form && cur.inner.r != prev.inner.r {
            let nz = cur.n_zones();
            let v_c = (cur.inner.r - prev.inner.r) / dt;
            let p_c = d_prev
                .eos
                .ln_p
                .val
                .get(nz.saturating_sub(1))
                .copied()
                .map_or(0.0, Exact::exp);
            let w = FOUR_PI * cur.inner.r * cur.inner.r * p_c * v_c;
            if let Some(t) = &mut total {
                if let Some(last) = t.last_mut() {
                    *last -= w / cur.dm[nz - 1];
                }
            }
        }
        let (a, b) = bdf.map_or((1.0, 0.0), |t| (t.a, t.b));
        // With face velocities (total form only, `#2225`), the change of
        // the cells' kinetic energy over the step, as the energy row takes
        // it ([`crate::velocity::kinetic_rate`]).
        let vels = if self.kinetic_in_balance && total_form {
            kinetic_pair(prev, cur)?
        } else {
            None
        };
        // With cell velocities (`u_flag`), the same from the row's
        // [`crate::riemann::kinetic_rate`].
        let cell_vels = if self.kinetic_in_balance && total_form {
            cell_velocity_pair(prev, cur)?
        } else {
            None
        };
        let (mut sources, mut sources_c, mut lsrc, mut mdot_src) =
            (0.0, 0.0, 0.0, 0.0);
        // The irradiation heat the step's rows took, at `cur`'s surface
        // radius (`irradiation` module docs: not MESA's start radius;
        // `total_irradiation_heating`, `evolve.f90:1243-1244`).
        let irradiation = self
            .live
            .as_ref()
            .map_or(self.irradiation, |l| l.get().irradiation);
        let irr_heat = irradiation
            .is_on()
            .then(|| irradiation.heats(cur.ln_r[0], &cur.dm));
        let eps_diff = read_heat_slot(
            self.eps_diffusion.as_ref(),
            "eps_diffusion",
            cur.n_zones(),
        )?;
        // `eps_diffusion` already includes injected extra heat; read the
        // separate slot only when `eps_diffusion` is not wired.
        let inj_heat = if self.eps_diffusion.is_none() {
            read_heat_slot(
                self.injected_extra_heat.as_ref(),
                "injected_extra_heat",
                cur.n_zones(),
            )?
        } else {
            None
        };
        let relax_xmstar = self
            .relax_extra_heat
            .is_some()
            .then(|| cur.dm.iter().sum::<f64>());
        let mut relax_m_above = 0.0;
        let use_neu_mean = self.neu_mean && bdf.is_none();
        let neu_start_vec = if use_neu_mean {
            let shared = self
                .neu_start_shared
                .lock()
                .map_err(|_| {
                    StarError::Model("poisoned neu_start_shared mutex".into())
                })?
                .clone();
            if shared.len() != cur.n_zones() {
                return Err(StarError::Model(format!(
                    "neu_mean: start neutrino buffer length {} != nz {}",
                    shared.len(),
                    cur.n_zones()
                )));
            }
            Some(shared)
        } else {
            None
        };
        for k in 0..cur.n_zones() {
            let rho = Exact::exp(cur.ln_rho[k]);
            let p = Exact::exp(d.eos.ln_p.val[k]);
            let work = match &total {
                Some(t) => t[k],
                None => {
                    let p_work =
                        p0.as_deref().map_or(p, |ps| 0.5 * (p + ps[k]));
                    p_work * (1.0 / rho - 1.0 / rho0[k]) / dt
                }
            };
            let base = burn_eps.map_or(net.eps_nuc.val[k], |b| b[k]);
            let eps_nuc = split.map_or(base, |h| h.eps(k, base));
            let relax_h = match (&self.relax_extra_heat, relax_xmstar) {
                (Some(eh), Some(xmstar)) => eh.eval_cell(
                    xmstar,
                    xmstar - relax_m_above,
                    cur.dm[k],
                    d.eos.s.val[k],
                    d.eos.e.val[k],
                ),
                _ => 0.0,
            };
            relax_m_above += cur.dm[k];
            let eps_neu_k = mean_eps_neu(
                use_neu_mean,
                neu_start_vec.as_deref().map_or(0.0, |v| v[k]),
                d.neu.eps_neu.val[k],
            );
            let eps = eps_nuc - eps_neu_k
                + irr_heat.as_ref().map_or(0.0, |h| h[k])
                + eps_diff.as_ref().map_or(0.0, |h| h[k])
                + inj_heat.as_ref().map_or(0.0, |h| h[k])
                + relax_h;
            let em_k = eps_mdot.map_or(0.0, |em| em.eps_mdot[k]);
            let (mut eps_grav, mut eps_grav_c) = match bdf {
                None => (
                    (e_a[k] - d.eos.e.val[k]) / dt - work,
                    (e_c[k] - d.eos.e.val[k]) / dt - work,
                ),
                Some(t) => (
                    (b * t.de[k] - a * (d.eos.e.val[k] - e_a[k])) / dt - work,
                    (b * t.de[k] - a * (d.eos.e.val[k] - e_c[k])) / dt - work,
                ),
            };
            if let Some((v0, v)) = vels {
                let ke = cell_kinetic_rate(v0, v, k, dt);
                eps_grav -= ke;
                eps_grav_c -= ke;
            }
            if let Some((u0, u)) = cell_vels {
                let ke = crate::riemann::kinetic_rate(
                    spyres_next_num::Plain::<Exact>::new(u[k]),
                    u0[k],
                    dt,
                )
                .val();
                eps_grav -= ke;
                eps_grav_c -= ke;
            }
            sources += cur.dm[k] * (eps + eps_grav + em_k);
            sources_c += cur.dm[k] * (eps + eps_grav_c + em_k);
            // Under `STAR_TWO_STEP`, `eps_diff` carries the solver's two-step
            // weighted diffusion heat (`a * eps_diffusion`) so `step_ledger`'s
            // balance matches the structure equations identically.
            lsrc += cur.dm[k] * eps;
            mdot_src += cur.dm[k] * em_k;
        }
        if let Some(r0) = &r0 {
            *ledger = Some(step_ledger(
                cur,
                d,
                (&e_c, r0),
                (dt, lsrc + mdot_src),
                bdf,
                (vels.map(|(v0, _)| v0), cell_vels.map(|(u0, _)| u0)),
                &cgrav,
                (
                    self.total_work,
                    p0.as_ref()
                        .filter(|_| centered_total)
                        .map_or(f64::NAN, |ps| ps[0]),
                ),
            ));
        }
        // The luminosity rows sum to `L_0 - L_center - sum dm (...)`: the
        // inner boundary's luminosity enters at the base (`#2225` G18).
        let l_net = cur.lum[0] - cur.inner.l;
        Ok((l_net - sources, l_net - sources_c, cur.lum[0]))
    }

    /// [`Micro::energy_balance_of`] with the start state's evaluation taken
    /// from `kept` (a state and its fresh evaluation) when that state is
    /// exactly `prev`, else evaluated afresh (`#2225`). Not measured (`NaN`)
    /// without `prev` (the step began with a remesh) or when the zone
    /// counts differ: the start state is then on another mesh (`#2222`).
    ///
    /// # Errors
    /// On a provider failure.
    #[allow(clippy::too_many_arguments)]
    pub fn energy_balance_kept(
        &self,
        kept: Option<&(State, (Derived, NetOut))>,
        prev: Option<&State>,
        cur: &State,
        cur_eval: &(Derived, NetOut),
        map: Option<&MassMap>,
        dt: f64,
        trial: bool,
        bdf: Option<&crate::physics::Bdf2Terms>,
        eps_mdot: Option<&crate::physics::EpsMdotStepData>,
        split: Option<&SplitHeat>,
        ledger: &mut Option<Ledger>,
    ) -> Result<(f64, f64, f64), StarError> {
        self.energy_balance_kept_eps(
            kept, prev, cur, cur_eval, map, dt, trial, bdf, eps_mdot, split,
            None, ledger,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn energy_balance_kept_eps(
        &self,
        kept: Option<&(State, (Derived, NetOut))>,
        prev: Option<&State>,
        cur: &State,
        cur_eval: &(Derived, NetOut),
        map: Option<&MassMap>,
        dt: f64,
        trial: bool,
        bdf: Option<&crate::physics::Bdf2Terms>,
        eps_mdot: Option<&crate::physics::EpsMdotStepData>,
        split: Option<&SplitHeat>,
        burn_eps: Option<&[f64]>,
        ledger: &mut Option<Ledger>,
    ) -> Result<(f64, f64, f64), StarError> {
        let Some(prev) = prev.filter(|p| p.n_zones() == cur.n_zones()) else {
            return Ok(not_measured(cur));
        };
        let fresh;
        let d_prev = match kept {
            Some((s, e)) if s == prev => &e.0,
            _ => {
                fresh = self.evaluate(prev)?;
                &fresh.0
            }
        };
        self.energy_balance_with_eps(
            prev, d_prev, cur, cur_eval, map, dt, trial, bdf, eps_mdot, split,
            burn_eps, ledger,
        )
    }

    /// Start-of-step energies and density of the cells a mass change
    /// rescaled, from the material each holds (`map`), as the structure
    /// equations take them: `e_a` the mass-weighted mean of the energy at
    /// each piece's start density and temperature with the cell's `cur`
    /// composition, `e_c` the mass-weighted mean of the pieces' own start
    /// energy (`d_prev`), `rho0` the mass harmonic mean of the pieces'
    /// start density. Accreted material takes the outer cell's values.
    #[allow(clippy::too_many_arguments)]
    fn mapped_start(
        &self,
        prev: &State,
        cur: &State,
        map: &MassMap,
        d_prev: &Derived,
        trial: bool,
        e_a: &mut [f64],
        e_c: &mut [f64],
        rho0: &mut [f64],
    ) -> Result<(), StarError> {
        let np = map.starts.get(map.region).copied().unwrap_or(0);
        if np == 0 {
            return Ok(());
        }
        let ns = cur.x.n_species();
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
            let (abar, zbar) = abar_zbar(&self.net.species, &cur.x, k);
            for p in map.starts[k]..map.starts[k + 1] {
                let j = map.pieces[p].0.unwrap_or(0);
                b.ln_rho[p] = prev.ln_rho[j];
                b.ln_t[p] = prev.ln_t[j];
                (b.abar[p], b.zbar[p]) = (abar, zbar);
                for s in 0..ns {
                    b.x.set(s, p, cur.x.get(s, k));
                }
            }
        }
        let mut out = EosOut::default();
        if trial {
            Provider::<Exact>::eval_batch(
                &self.eos,
                BatchKey::new(cur.model_number, 9),
                &b,
                &mut out,
                &mut (),
                &mut CostCounters::default(),
            )?;
        } else {
            out.e.val = vec![f64::NAN; np];
        }
        for k in 0..map.region {
            let (mut m, mut ea, mut ec, mut v) = (0.0, 0.0, 0.0, 0.0);
            for p in map.starts[k]..map.starts[k + 1] {
                let (cell, mass) = map.pieces[p];
                let j = cell.unwrap_or(0);
                m += mass;
                ea += mass * out.e.val[p];
                ec += mass * d_prev.eos.e.val[j];
                v += mass / Exact::exp(b.ln_rho[p]);
            }
            e_a[k] = ea / m;
            e_c[k] = ec / m;
            rho0[k] = m / v;
        }
        Ok(())
    }

    /// EOS, opacity, neutrinos and network of `state`.
    ///
    /// # Errors
    /// On a provider failure.
    pub fn evaluate(
        &self,
        state: &State,
    ) -> Result<(Derived, NetOut), StarError> {
        // On the star's thread pool, in chunks of zones each evaluated on
        // its own, so the result does not depend on the thread count
        // (`#2225`).
        self.evaluate_batch(
            &thermo_batch(&self.net.species, state),
            state.model_number,
        )
    }

    /// Evaluates only EOS and opacity (gas law + opacity, skipping neutrinos
    /// and nuclear burning) for `state` on the star's thread pool.
    ///
    /// # Errors
    /// On an EOS or opacity provider failure.
    pub fn evaluate_eos_kap(
        &self,
        state: &State,
    ) -> Result<Derived, StarError> {
        use spyres_next_micro::chunked::{eval_chunked, DEFAULT_CHUNK};
        let b = thermo_batch(&self.net.species, state);
        let key = BatchKey::new(state.model_number, 7);
        let mut w = CostCounters::default();
        let mut d = Derived::default();
        Provider::<Exact>::eval_batch(
            &self.eos,
            key,
            &b,
            &mut d.eos,
            &mut (),
            &mut w,
        )?;
        eval_chunked::<Exact, _>(
            &Arc::new(self.kap.clone()),
            key,
            &b,
            &mut d.kap,
            &mut Vec::new(),
            &mut w,
            DEFAULT_CHUNK,
        )?;
        let nz = state.n_zones();
        d.neu.eps_neu.val = vec![0.0; nz];
        d.neu.eps_neu.d_ln_rho = vec![0.0; nz];
        d.neu.eps_neu.d_ln_t = vec![0.0; nz];
        Ok(d)
    }

    /// [`Micro::evaluate`] of the zones in batch `b`, for model `model`.
    /// Each zone is evaluated on its own, so a zone's values do not depend
    /// on which other zones the batch holds.
    ///
    /// # Errors
    /// On a provider failure.
    pub fn evaluate_batch(
        &self,
        b: &ThermoBatch,
        model: u64,
    ) -> Result<(Derived, NetOut), StarError> {
        use spyres_next_micro::chunked::{eval_chunked, DEFAULT_CHUNK};
        let key = BatchKey::new(model, 7);
        let mut w = CostCounters::default();
        let mut d = Derived::default();
        Provider::<Exact>::eval_batch(
            &self.eos,
            key,
            b,
            &mut d.eos,
            &mut (),
            &mut w,
        )?;
        eval_chunked::<Exact, _>(
            &Arc::new(self.kap.clone()),
            key,
            b,
            &mut d.kap,
            &mut Vec::new(),
            &mut w,
            DEFAULT_CHUNK,
        )?;
        eval_chunked::<Exact, _>(
            &Arc::new(self.neu),
            key,
            b,
            &mut d.neu,
            &mut Vec::new(),
            &mut w,
            DEFAULT_CHUNK,
        )?;
        // The weak rates read the degeneracy this EOS batch just left in
        // the side table (#2205).
        let with_eta;
        let b = if self.net.network().reads_eta() && b.eta.is_empty() {
            let mut c = b.clone();
            self.eos.fill_eta(&mut c)?;
            with_eta = c;
            &with_eta
        } else {
            b
        };
        let mut net = NetOut::default();
        eval_chunked::<Exact, _>(
            self.net.network(),
            key,
            b,
            &mut net,
            &mut Vec::new(),
            &mut w,
            DEFAULT_CHUNK,
        )?;
        Ok((d, net))
    }
}

/// The start state of captured model `model` of star 1 (the solver state
/// at its first call: the end of model `model - 1`) from the snapshot
/// `dir`.
///
/// # Errors
/// When the capture cannot be read or lacks the model.
pub fn load_start(dir: &Path, model: u64) -> Result<State, StarError> {
    load_start_star(dir, 1, model)
}

/// The start state of captured model `model` of `star` (1 or 2; the solver
/// state at its first call: the end of model `model - 1`) from the snapshot
/// `dir`.
///
/// # Errors
/// When the capture cannot be read or lacks the star or model.
pub fn load_start_star(
    dir: &Path,
    star: usize,
    model: u64,
) -> Result<State, StarError> {
    load_start_checked(dir, star, model, None)
}

/// [`load_start`], refusing a capture whose species (its manifest's
/// `species_names`, in order) are not `species`: a state in another order
/// would be read with the wrong indices. A capture that records no names
/// is refused too when `species` is given.
///
/// # Errors
/// As [`load_start`], and on a species mismatch.
pub fn load_start_for(
    dir: &Path,
    model: u64,
    species: &Species,
) -> Result<State, StarError> {
    load_start_star_for(dir, 1, model, species)
}

/// [`load_start_star`], refusing a capture whose species (its manifest's
/// `species_names`, in order) are not `species`: a state in another order
/// would be read with the wrong indices. A capture that records no names
/// is refused too when `species` is given.
///
/// # Errors
/// As [`load_start_star`], and on a species mismatch.
pub fn load_start_star_for(
    dir: &Path,
    star: usize,
    model: u64,
    species: &Species,
) -> Result<State, StarError> {
    load_start_checked(dir, star, model, Some(species))
}

fn load_start_checked(
    dir: &Path,
    star: usize,
    model: u64,
    species: Option<&Species>,
) -> Result<State, StarError> {
    let cap =
        Capture::open(dir).map_err(|e| StarError::Model(e.to_string()))?;
    if let Some(sp) = species {
        sp.check_names(
            &cap.manifest.species_names,
            &format!("capture {}", dir.display()),
        )
        .map_err(StarError::Model)?;
    }
    let snap = cap
        .snapshot(star, model, 1)
        .map_err(|e| StarError::Model(e.to_string()))?;
    // The first model of a run has no history row before it; its start
    // age is the run's initial age, which the capture does not record.
    snap.state()
        .or_else(|_| snap.state_with_age(0.0))
        .map_err(|e| StarError::Model(e.to_string()))
}

/// The convective speeds (cm s^-1, one per face, surface first) a capture
/// holds for star 1 at the start of `model`'s first captured solver call
/// ([`load_speeds_star`]), for a run with time-dependent convection
/// ([`crate::conv_speed`]). Not MESA's `mlt_vc_old`: see
/// [`load_speeds_star`].
///
/// # Errors
/// When the capture cannot be read or holds no speeds for `model`.
pub fn load_speeds(dir: &Path, model: u64) -> Result<Vec<f64>, StarError> {
    load_speeds_star(dir, 1, model)
}

/// The convective speeds (cm s^-1, one per face, surface first) a capture
/// holds for `star` (1 or 2) at the start of `model`'s first captured
/// solver call (the smallest call number the capture holds for that star
/// and model), for a run with time-dependent convection
/// ([`crate::conv_speed`]). The capture writes them after the call's first
/// evaluation of the equations, during which MESA sets `mlt_vc` at every
/// face (`star/private/turb_info.f90:266`, `309`): they are the speeds of
/// the captured state over that step (TDC from `mlt_vc_old`, or `'Cox'`),
/// not the step's start speeds `mlt_vc_old`, which only a saved model
/// holds.
///
/// # Errors
/// When the capture cannot be read or holds no speeds for `star` and
/// `model`.
pub fn load_speeds_star(
    dir: &Path,
    star: usize,
    model: u64,
) -> Result<Vec<f64>, StarError> {
    let cap =
        Capture::open(dir).map_err(|e| StarError::Model(e.to_string()))?;
    let call = cap
        .manifest
        .snapshots
        .iter()
        .filter(|s| s.star == star && s.model == model)
        .map(|s| s.call)
        .min()
        .ok_or_else(|| {
            StarError::Model(format!(
                "capture {} holds no call of star {star}, model {model}",
                dir.display()
            ))
        })?;
    let snap = cap
        .snapshot(star, model, call)
        .map_err(|e| StarError::Model(e.to_string()))?;
    Ok(snap
        .mlt_vc_field()
        .map_err(|e| StarError::Model(e.to_string()))?
        .values)
}

/// The operator-split burn of a step as MESA's books take it
/// ([`crate::opsplit`], `#2222`): the cells the accepted try burned alone,
/// their `burn_avg_epsnuc` (erg g^-1 s^-1), and their energy after the
/// burn at the burn's density and temperature (erg g^-1), MESA's `energy`
/// after `do_burn` (`struct_burn_mix.f90:100-117`).
#[derive(Debug, Clone, PartialEq)]
pub struct SplitHeat {
    cells: Vec<bool>,
    avg_eps: Vec<f64>,
    e_burned: Vec<f64>,
}

impl SplitHeat {
    /// The split burn of `cells` (burned alone or not) with their
    /// `burn_avg_epsnuc` (erg g^-1 s^-1) and energy after the burn (erg
    /// g^-1), one entry per cell; see [`Micro::split_heat`].
    #[must_use]
    pub fn new(
        cells: Vec<bool>,
        avg_eps: Vec<f64>,
        e_burned: Vec<f64>,
    ) -> Self {
        Self {
            cells,
            avg_eps,
            e_burned,
        }
    }

    /// The energy of cell `k` after the burn (erg g^-1).
    #[must_use]
    pub fn e_burned_of(&self, k: usize) -> f64 {
        self.e_burned[k]
    }

    /// The nuclear heating of cell `k` over the step (erg g^-1 s^-1), as
    /// MESA books it in `total_nuclear_heating` (`evolve.f90:1222-1231`)
    /// and `power_nuc_burn` (`report.f90:88-97`): `burn_avg_epsnuc` in a
    /// cell burned alone (`T_start >= op_split_burn_min_T`), the
    /// network's `eps_nuc` (`eps_nuc_k`) elsewhere.
    #[must_use]
    pub fn eps(&self, k: usize, eps_nuc_k: f64) -> f64 {
        if self.cells.get(k).copied().unwrap_or(false) {
            self.avg_eps[k]
        } else {
            eps_nuc_k
        }
    }
}

/// The step's nuclear heating per cell (erg g^-1 s^-1): the network's
/// `eps_nuc`, with `burn_avg_epsnuc` in the cells burned alone
/// ([`SplitHeat::eps`]).
#[must_use]
pub fn step_eps_nuc(eps_nuc: &[f64], split: Option<&SplitHeat>) -> Vec<f64> {
    match split {
        None => eps_nuc.to_vec(),
        Some(h) => eps_nuc
            .iter()
            .enumerate()
            .map(|(k, e)| h.eps(k, *e))
            .collect(),
    }
}

/// As [`step_eps_nuc`], preferring `burn_eps` (the `BurnRecord` heat the
/// structure row solved with under `STAR_BURN_ROW=compose`) when present.
#[must_use]
pub fn step_eps_nuc_with(
    eps_nuc: &[f64],
    split: Option<&SplitHeat>,
    burn_eps: Option<&[f64]>,
) -> Vec<f64> {
    step_eps_nuc(burn_eps.unwrap_or(eps_nuc), split)
}

/// Extracts the exact nuclear heat `e_s` that the structure row solved
/// with from `burn_record` at `state`'s accepted `(ln_rho, ln_t)` under
/// `STAR_BURN_ROW=compose`. Returns `None` when disabled or mismatched.
#[must_use]
pub fn accepted_burn_row_eps(
    burn_record: Option<&crate::response::SharedBurn>,
    state: &State,
) -> Option<Vec<f64>> {
    let rec = burn_record?.lock().ok()?;
    let nz = state.n_zones();
    let mut e_s = vec![0.0; nz];
    let (mut d_r, mut d_t) = (vec![0.0; nz], vec![0.0; nz]);
    crate::response::structure_eps(
        &rec,
        &state.ln_rho,
        &state.ln_t,
        &mut e_s,
        &mut d_r,
        &mut d_t,
    )
    .then_some(e_s)
}

/// Evaluates MESA's `(T_start, rho_start, x_burned)` burning categories
/// (`struct_burn_mix.f90:1075-1125`) on only the cells burned alone in `r`,
/// returning `(hot_zones, hot_eps_cats)` of length `hot.len() * N`, or
/// `Ok(None)` when no cell was split-burned or the record's shapes disagree.
///
/// Leaves `eos`'s side table untouched (`OracleEos::fill_eta` evaluates
/// only stale zones without writing back).
///
/// # Errors
/// On an EOS or network provider failure.
pub(crate) fn eval_split_burn_tstart_hot_cats(
    eos: &OracleEos,
    net: &StarNetwork,
    r: &crate::opsplit::SplitTry,
    model: u64,
) -> Result<Option<(Vec<usize>, Vec<f64>)>, spyres_next_engine::error::MicroError>
{
    use spyres_next_micro::chunked::{eval_chunked, DEFAULT_CHUNK};
    use spyres_next_net::provider::EpsOnly;
    let nz = r.cells.len();
    if r.ln_rho.len() != nz || r.ln_t.len() != nz || r.x_burned.n_zones() != nz
    {
        return Ok(None);
    }
    let hot: Vec<usize> = r
        .cells
        .iter()
        .enumerate()
        .filter_map(|(k, &c)| c.then_some(k))
        .collect();
    if hot.is_empty() {
        return Ok(None);
    }
    let mut b = r.burned_batch_zones(&net.species, &hot);
    if net.network().reads_eta() && b.eta.is_empty() {
        eos.fill_eta(&mut b)?;
    }
    let key = BatchKey::new(model, 11);
    let mut w = CostCounters::default();
    let mut net_out = NetOut::default();
    eval_chunked::<Exact, EpsOnly>(
        net.eps_network(),
        key,
        &b,
        &mut net_out,
        &mut Vec::new(),
        &mut w,
        DEFAULT_CHUNK,
    )?;
    Ok(Some((hot, net_out.eps_cats)))
}

/// MESA's history `log_Lnuc`: `safe_log10(power_nuc_burn - power_photo)`
/// with both powers in Lsun (`history.f90:2298-2300`), from the step's
/// nuclear heating per cell `eps` ([`step_eps_nuc`]) and the category
/// powers `eps_cats` of cells of mass `dm`; `NaN` when the lengths
/// disagree.
#[must_use]
pub fn mesa_log_lnuc(dm: &[f64], eps: &[f64], eps_cats: &[f64]) -> f64 {
    crate::mesa_limits::BurnPowers::of(dm, eps, eps_cats)
        .map_or(f64::NAN, |p| Exact::log10((p.nuc - p.photo).max(1e-99)))
}

/// MESA's history category luminosity (`pp`, `cno`, `tri_alpha`,
/// `history.f90:3055-3063`): `safe_log10(sum dm eps_cats[k, cat] / Lsun)`;
/// `NaN` when lengths disagree or `cat` is out of range.
#[must_use]
pub fn category_log_l(dm: &[f64], eps_cats: &[f64], cat: usize) -> f64 {
    let nz = dm.len();
    if cat >= NUM_EPS_CATEGORIES || eps_cats.len() != NUM_EPS_CATEGORIES * nz {
        return f64::NAN;
    }
    let l: f64 = (0..nz)
        .map(|k| eps_cats[k * NUM_EPS_CATEGORIES + cat] * dm[k])
        .sum();
    Exact::log10((l / L_SUN).max(1e-99))
}

/// Applies `op_split_burn` history-only category booking to `row` (`#2496`):
/// sets `row.log_lnuc_end_of_step` from end-of-step `end_eps_cats`, and when
/// `tstart_eps_cats` is `Some(cats)` (split-burned cells evaluated at
/// `(T_start, rho_start, x_burned)`, MESA `struct_burn_mix.f90:1075-1125`)
/// books `row.log_lnuc`, `row.pp`, `row.cno`, and `row.tri_alpha` from
/// `cats`; otherwise keeps `row.log_lnuc = row.log_lnuc_end_of_step`.
pub fn apply_split_burn_history_booking(
    row: &mut HistoryRow,
    dm: &[f64],
    eps_step: &[f64],
    end_eps_cats: &[f64],
    tstart_eps_cats: Option<&[f64]>,
) {
    let end_log_lnuc = mesa_log_lnuc(dm, eps_step, end_eps_cats);
    row.log_lnuc_end_of_step = end_log_lnuc;
    if let Some(cats) = tstart_eps_cats {
        row.log_lnuc = mesa_log_lnuc(dm, eps_step, cats);
        row.pp = category_log_l(dm, cats, 0);
        row.cno = category_log_l(dm, cats, 1);
        row.tri_alpha = category_log_l(dm, cats, 2);
    } else {
        row.log_lnuc = end_log_lnuc;
    }
}

/// Thermal neutrino loss taken by both the luminosity row and the energy
/// ledger: `0.5 * (start + end)` when `mean` is true (MESA's
/// `hydro_energy.f90:241-245`, `evolve.f90:1241-1242`), else `end`.
#[inline]
#[must_use]
pub fn mean_eps_neu(mean: bool, start: f64, end: f64) -> f64 {
    if mean {
        0.5 * (start + end)
    } else {
        end
    }
}

/// MESA's history `log_Lneu`: `safe_log10(power_neutrinos)` with
/// `power_neutrinos = sum dm (eps_nuc_neu_total + non_nuc_neu) / Lsun`
/// (`report.f90:98,108-111`, `history.f90:1668-1669`), from the thermal
/// losses `eps_neu` and the reactions' losses `eps_neu_nuc` (erg g^-1
/// s^-1) of cells of mass `dm` (g); `NaN` when the lengths disagree.
#[must_use]
pub fn mesa_log_lneu(dm: &[f64], eps_neu: &[f64], eps_neu_nuc: &[f64]) -> f64 {
    if eps_neu.len() != dm.len() || eps_neu_nuc.len() != dm.len() {
        return f64::NAN;
    }
    let nuc: f64 = dm.iter().zip(eps_neu_nuc).map(|(m, e)| m * e).sum();
    let nonnuc: f64 = dm.iter().zip(eps_neu).map(|(m, e)| m * e).sum();
    Exact::log10(((nuc + nonnuc) / L_SUN).max(1e-99))
}

/// History column names, in file order.
pub const COLUMNS: [&str; 26] = [
    "model_number",
    "star_age",
    "log_dt",
    "num_zones",
    "star_mass",
    "log_L",
    "log_Teff",
    "log_R",
    "log_Lnuc",
    "log_Lnuc_end_of_step",
    "log_Lneu",
    "center_h1",
    "center_he4",
    "log_center_T",
    "log_center_Rho",
    "mass_conv_core",
    "mass_conv_env",
    "num_iters",
    "num_retries",
    "pp",
    "cno",
    "tri_alpha",
    "fe_core_mass",
    "fe_core_infall",
    "center_ye",
    "he_core_mass",
];

/// MESA's `center_avg_value_dq` (`controls.defaults`, `1d-8`): the
/// fraction of the mass from the centre over which `center_ye` averages.
const CENTER_AVG_VALUE_DQ: f64 = 1e-8;

/// MESA's `center_ye` (`report.f90:188`, `center_value(s, s% ye)`,
/// `star_utils.f90:1210-1229`): the `dq`-weighted mean of the cells' `Ye`
/// ([`crate::glitches::ye`], `zbar / abar`) over the innermost
/// [`CENTER_AVG_VALUE_DQ`] of the mass `mass` (g), in MESA's order; for a
/// central cell holding more than that fraction, the central cell's `Ye`
/// up to rounding.
fn center_ye(species: &Species, state: &State, xmstar: f64) -> f64 {
    let az: Vec<(f64, f64)> = (0..species.n())
        .map(|j| (species.a()[j], species.z()[j]))
        .collect();
    let (mut sum_x, mut sum_dq) = (0.0, 0.0);
    for k in (0..state.n_zones()).rev() {
        let x: Vec<f64> = (0..species.n()).map(|j| state.x.get(j, k)).collect();
        let dq = state.dm[k] / xmstar;
        let dx = crate::glitches::ye(&x, &az) * dq;
        if sum_dq + dq >= CENTER_AVG_VALUE_DQ {
            sum_x += dx * (CENTER_AVG_VALUE_DQ - sum_dq) / dq;
            sum_dq = CENTER_AVG_VALUE_DQ;
            break;
        }
        sum_x += dx;
        sum_dq += dq;
    }
    sum_x / sum_dq
}

/// One history row (years, solar units, base-10 logarithms).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct HistoryRow {
    /// Model number (as the frozen engine counts).
    pub model_number: u64,
    /// Age (yr).
    pub star_age: f64,
    /// log10 of the step just taken (yr).
    pub log_dt: f64,
    /// The step just taken (s; MESA's `s% dt` in `check_model`).
    pub dt: f64,
    /// Number of cells.
    pub num_zones: usize,
    /// Total mass (Msun).
    pub star_mass: f64,
    /// log10 surface luminosity (Lsun).
    pub log_l: f64,
    /// log10 effective temperature (K).
    pub log_teff: f64,
    /// log10 radius of the outer face (Rsun).
    pub log_r: f64,
    /// MESA's `log_Lnuc` ([`mesa_log_lnuc`]): `safe_log10` of the nuclear
    /// heating less the photodisintegration category (Lsun); an accepted
    /// step's row takes the split burn's average heating and
    /// `(T_start, rho_start, x_burned)` categories in cells burned alone
    /// (`struct_burn_mix.f90:1075-1125`, `#2496`).
    pub log_lnuc: f64,
    /// End-of-step `log_Lnuc` (`#2496`, output only, added column):
    /// [`mesa_log_lnuc`] with `eps_nuc_categories` evaluated at
    /// `(T_end, rho_end, x_end)`. Equal to [`Self::log_lnuc`] when no cell
    /// was split-burned.
    pub log_lnuc_end_of_step: f64,
    /// MESA's `log_Lneu`: `safe_log10(power_neutrinos)` (Lsun,
    /// `history.f90:1668-1669`), the neutrino losses of the reactions and
    /// the thermal losses summed over the cells (`report.f90:98,108-111`).
    pub log_lneu: f64,
    /// Central H mass fraction.
    pub center_h1: f64,
    /// Central He-4 mass fraction.
    pub center_he4: f64,
    /// log10 central-cell temperature.
    pub log_center_t: f64,
    /// log10 central-cell density.
    pub log_center_rho: f64,
    /// Mass of the central convective region (Msun): without the mixing
    /// table, the outer face of the innermost run of convecting faces of a
    /// fresh evaluation of the accepted state; when the mixing table gives it
    /// ([`crate::recipe::StarConfig::core_definition`]), MESA's definition
    /// from the step's own mixing table
    /// ([`crate::mixinfo::MixTable::mass_conv_core`]).
    pub mass_conv_core: f64,
    /// Mass above the bottom of the outermost convective region (Msun), a
    /// column of this crate's own, not one of MESA's: without the mixing
    /// table, the cells above the bottom face of the outermost run of
    /// convecting faces of a fresh evaluation of the accepted state; when
    /// the mixing table gives it
    /// ([`crate::recipe::StarConfig::core_definition`]), the mass above the
    /// bottom of the outermost convective region of the step's own mixing
    /// table ([`crate::mixinfo::MixTable::mass_conv_env`]).
    pub mass_conv_env: f64,
    /// Newton iterations in the accepted try.
    pub num_iters: u64,
    /// Rejected or failed tries of the step.
    pub num_retries: u64,
    /// log10 of the pp-chain luminosity (Lsun), MESA's history column
    /// `pp`: `safe_log10(sum dm eps_nuc_categories(ipp) / Lsun)`
    /// (`history.f90:3055-3063`); NaN when the network output holds no
    /// categories.
    pub pp: f64,
    /// The same for the CNO cycles (`cno`).
    pub cno: f64,
    /// The same for triple alpha (`tri_alpha`).
    pub tri_alpha: f64,
    /// Iron core mass (Msun, [`crate::report::Report::fe_core_mass`];
    /// `history.f90:2226-2227`); `0.0` without an iron core.
    pub fe_core_mass: f64,
    /// Iron core infall speed (km s^-1,
    /// [`crate::report::Report::fe_core_infall`] `* 1e-5`, matching
    /// `history.f90:2130-2131`); `0.0` without velocities or infall.
    pub fe_core_infall: f64,
    /// MESA's `center_ye` ([`center_ye`]).
    pub center_ye: f64,
    /// Helium core mass (Msun, [`crate::report::Report::he_core_mass`];
    /// `history.f90`, `he_core_mass`).
    pub he_core_mass: f64,
    /// When the mixing table gives `mass_conv_core`
    /// ([`crate::recipe::StarConfig::core_definition`]), the face
    /// definition of `mass_conv_core` (Msun), written as the extra column
    /// `mass_conv_core_end`; `None` (no column) otherwise.
    pub mass_conv_core_end: Option<f64>,
    /// The same for `mass_conv_env`: its face definition (Msun), written
    /// as the extra column `mass_conv_env_end`
    /// ([`crate::recipe::StarConfig::env_end_column`]); `None` (no column)
    /// otherwise.
    pub mass_conv_env_end: Option<f64>,
    /// When the mixing table gives `mass_conv_core`, MESA's
    /// `conv_mx1_top`, `conv_mx1_bot`, `conv_mx2_top`, `conv_mx2_bot`
    /// (fractions of the star's mass) of the step's table
    /// ([`crate::mixinfo::MixTable::conv_mx`]), written as four extra
    /// columns; NaN on rows without a step; `None` (no columns) otherwise.
    pub conv_mx: Option<[f64; 4]>,
    /// When rotation is on with a `T_tau` boundary, MESA's
    /// `surf_avg_omega_div_omega_crit` (`hydro_rotation.f90:650-739`,
    /// `rotation_surface.rs`), written as an extra column; `None` (no
    /// column) otherwise.
    pub surf_avg_omega_div_omega_crit: Option<f64>,
    /// When cell-centred velocities (`u`) are present, mass enclosed inside
    /// the innermost cell whose outward speed exceeds local escape velocity
    /// `sqrt(2 * cgrav * m / r)` (Msun), written as `M_below_vesc`; equals
    /// total mass when no cell is unbound; `None` (no column) without `u`.
    pub m_below_vesc: Option<f64>,
    /// Elapsed simulated time (`s`, MESA `star_age_sec`).
    pub star_age_sec: Option<f64>,
    /// Carbon-oxygen core mass (`Msun`, MESA `co_core_mass`); `None` when
    /// `c12`/`o16` are absent from the network under default boundaries.
    pub co_core_mass: Option<f64>,
    /// Neutron-rich core mass (`Msun`, MESA `neutron_rich_core_mass`,
    /// `ye <= 0.48`); `None` when the state has no zones or species.
    pub neutron_rich_core_mass: Option<f64>,
    /// Central `c12` mass fraction (MESA `center_c12`); `None` if absent.
    pub center_c12: Option<f64>,
    /// Central `n14` mass fraction (MESA `center_n14`); `None` if absent.
    pub center_n14: Option<f64>,
    /// Central `o16` mass fraction (MESA `center_o16`); `None` if absent.
    pub center_o16: Option<f64>,
    /// Surface-averaged `c12` mass fraction (MESA `surface_c12`); `None` if
    /// absent.
    pub surface_c12: Option<f64>,
    /// Surface-averaged `o16` mass fraction (MESA `surface_o16`); `None` if
    /// absent.
    pub surface_o16: Option<f64>,
    /// Central specific entropy (`k_B` per baryon, MESA `center_entropy`);
    /// `None` when EOS entropy is unavailable or non-finite.
    pub center_entropy: Option<f64>,
    /// Surface-averaged equatorial rotational velocity (`km s^-1`, MESA
    /// `surf_avg_v_rot`); `None` without rotation and a `T_tau` boundary.
    pub surf_avg_v_rot: Option<f64>,
    /// Gravity-darkening outputs `[grav_dark_L_polar, grav_dark_Teff_polar,
    /// grav_dark_L_equatorial, grav_dark_Teff_equatorial]` (`Lsun, K, Lsun,
    /// K`); `None` without rotation and a `T_tau` boundary.
    pub grav_dark: Option<[f64; 4]>,
    /// Total stellar energy `IE + PE + KE` (`erg`, MESA `total_energy`);
    /// `None` when internal energy is unavailable or non-finite.
    pub total_energy: Option<f64>,
    /// Total radial kinetic energy (`erg`, MESA `total_radial_kinetic_energy`);
    /// `None` without `vel` or `u`.
    pub total_radial_kinetic_energy: Option<f64>,
    /// Cumulative relative energy error `cum_e_err / total_energy` (MESA
    /// `rel_run_E_err`); `None` when `energy_check` is off or `total_energy`
    /// is zero/non-finite.
    pub rel_run_e_err: Option<f64>,
    /// Kinetic energy of layers at and above the innermost unbound cell
    /// (`erg`, `ppisn` `T_ejecta`); `None` without `vel` or `u`.
    pub t_ejecta: Option<f64>,
    /// Total mass of cells with radial velocity `< -1e8 cm s^-1` (`Msun`,
    /// `ccsn_IIp_p1` infall helper); `None` without `vel` or `u`.
    pub m_infall_1e8: Option<f64>,
}

/// Under [`MltOption::Tdc`], the speeds of `state` (cm s^-1, one per face,
/// surface first; [`crate::conv_speed`]): those the structure solved the
/// state with, which the history walks read as its convection (a face
/// convects where its speed is positive, as the TDC `D = v_c alpha H_p /
/// 3` is), instead of the `'Cox'` that a face without a TDC context takes
/// (`#2225`). `None` otherwise, and for a state without speeds, which the
/// structure also evaluates with `'Cox'`.
fn tdc_speeds(state: &State, conv: Convection) -> Option<&[f64]> {
    match conv.option {
        MltOption::Tdc(_) => state
            .field(crate::conv_speed::MLT_VC)
            .map(|f| f.values.as_slice()),
        _ => None,
    }
}

/// `log10` of a quantity from its natural log, as the history's
/// `log_center_T` and `log_center_Rho` are formed (and the guards of
/// [`crate::not_reached`] on cells).
#[must_use]
pub fn log10_of_ln(ln: f64) -> f64 {
    ln / crate::consts::LN10
}

impl HistoryRow {
    /// The row of `state` after a step of `dt` (s), from a fresh
    /// evaluation of its microphysics.
    ///
    /// The row is not built from the engine's derived data: after an
    /// accepted step that data belongs to the structure solve before the
    /// composition step and holds cache-kept zones, so it differs from a
    /// fresh evaluation of the accepted state (in 207 to 805 of 805 zones
    /// in ln P, e, kap and `grad_ad` on the lab star); it holds no network
    /// output for the nuclear luminosity, and the step products' mixing
    /// belongs to the try, not to the accepted state (`#2225`).
    ///
    /// # Errors
    /// When the microphysics fails.
    pub fn of(
        state: &State,
        dt: f64,
        micro: &Micro,
        conv: Convection,
        iters: u64,
        retries: u64,
    ) -> Result<Self, StarError> {
        let eval = micro.evaluate(state)?;
        Ok(micro
            .history_row(
                state,
                dt,
                &eval,
                conv,
                (iters, retries),
                (true, true),
            )?
            .0)
    }

    /// [`HistoryRow::of`] from a fresh evaluation of `state` already made
    /// ([`Micro::evaluate`]); `species` are the state's.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn of_evaluated(
        species: &Species,
        state: &State,
        dt: f64,
        eval: &(Derived, NetOut),
        conv: Convection,
        glc: &[f64],
        iters: u64,
        retries: u64,
    ) -> Self {
        let speeds = tdc_speeds(state, conv);
        let prof = speeds
            .is_none()
            .then(|| face_profile_with::<Exact>(state, &eval.0, conv, glc));
        let walked = Self::of_walks(
            species,
            state,
            dt,
            eval,
            (iters, retries),
            (true, true),
            |k, _| {
                Ok::<_, core::convert::Infallible>(match (speeds, &prof) {
                    (Some(v), _) => v[k] > 0.0,
                    (None, Some(p)) => p[k].1.d_mix.val() > 0.0,
                    (None, None) => unreachable!("a profile without speeds"),
                })
            },
        );
        match walked {
            Ok(mut row) => {
                if state.j_rot.is_some() && crate::diag::enabled() {
                    let layers = crate::diag::conv_layers(
                        &state.dm,
                        state.inner.m,
                        |k| match (speeds, &prof) {
                            (Some(v), _) => v[k] > 0.0,
                            (None, Some(p)) => p[k].1.d_mix.val() > 0.0,
                            (None, None) => {
                                unreachable!("a profile without speeds")
                            }
                        },
                    );
                    crate::diag::record_conv_layers_end(
                        &layers,
                        row.mass_conv_core,
                    );
                }
                row.m_below_vesc =
                    state.u.is_some().then(|| m_below_vesc_msun(state, &[]));
                row.unrotated_walks_marked(state, speeds.is_none())
            }
            Err(never) => match never {},
        }
    }

    /// The walked masses [`HistoryRow::mass_conv_core`] and
    /// [`HistoryRow::mass_conv_env`] set to `NaN` when `state` carries
    /// `j_rot` and the walks formed their faces without the rotation's
    /// `grad_rad` factor (`plain`: the faces' convection formed here, not
    /// read from the solve's TDC speeds), so that no uncorrected number is
    /// written while rotation is on (`#2225`, S1b; the corrected walk is
    /// S2 step 7). A skipped walk is `NaN` already.
    fn unrotated_walks_marked(mut self, state: &State, plain: bool) -> Self {
        if plain && state.j_rot.is_some() {
            self.mass_conv_core = f64::NAN;
            self.mass_conv_env = f64::NAN;
        }
        self
    }

    /// [`HistoryRow::of_evaluated`] with the convection of each face the
    /// row reads formed on its own, and under the Ledoux criterion
    /// (`ledoux`: the term's EOS and smoothing) the composition term only
    /// where those faces read it ([`WindowedTerm`]); the same row bit for
    /// bit. Also returns the EOS calls of the term.
    ///
    /// # Errors
    /// On an EOS failure or a non-finite term.
    #[allow(clippy::too_many_arguments)]
    pub fn of_evaluated_windowed(
        species: &Species,
        state: &State,
        dt: f64,
        eval: &(Derived, NetOut),
        conv: Convection,
        ledoux: Option<(
            &Arc<spyres_next_eos::FastEos>,
            crate::ledoux::Smoothing,
        )>,
        iters: u64,
        retries: u64,
        walks: (bool, bool),
    ) -> Result<(Self, u64), StarError> {
        Self::of_evaluated_windowed_cgrav(
            species,
            state,
            dt,
            eval,
            conv,
            ledoux,
            iters,
            retries,
            walks,
            &[],
        )
    }

    /// [`Self::of_evaluated_windowed`] with the per-face gravitational
    /// constant `cgrav` (empty: [`crate::consts::G`]; [`crate::cgrav`]).
    ///
    /// # Errors
    /// On an EOS failure or a non-finite term.
    #[allow(clippy::too_many_arguments)]
    pub fn of_evaluated_windowed_cgrav(
        species: &Species,
        state: &State,
        dt: f64,
        eval: &(Derived, NetOut),
        conv: Convection,
        ledoux: Option<(
            &Arc<spyres_next_eos::FastEos>,
            crate::ledoux::Smoothing,
        )>,
        iters: u64,
        retries: u64,
        walks: (bool, bool),
        cgrav: &[f64],
    ) -> Result<(Self, u64), StarError> {
        let d = &eval.0;
        let cells = CellData {
            trial: state,
            derived: d,
            net: None,
            eps_neu_start: None,
        };
        // MESA's `m`, `M_center` included (`#2225` G18).
        let m = crate::rotation::enclosed_masses(state);
        let speeds = tdc_speeds(state, conv);
        let mut term = ledoux
            .filter(|_| speeds.is_none())
            .map(|(eos, sm)| WindowedTerm::<Exact>::new(state, d, eos, sm));
        // The face composition of the thermohaline options other than
        // `'Kippenhahn'`, as the mixing reads it.
        let thermo = match conv.criterion {
            crate::mlt::Criterion::Ledoux(l)
                if l.thermohaline
                    != crate::mlt::ThermohalineOption::Kippenhahn =>
            {
                let az: Vec<(f64, f64)> = species
                    .a()
                    .iter()
                    .copied()
                    .zip(species.z().iter().copied())
                    .collect();
                crate::mlt::thermo_faces(&state.x, &az)
                    .map_err(StarError::Model)?
            }
            _ => Vec::new(),
        };
        let row = Self::of_walks(
            species,
            state,
            dt,
            eval,
            (iters, retries),
            walks,
            |k, outward| {
                if let Some(v) = speeds {
                    return Ok(v[k] > 0.0);
                }
                let glc = match term.as_mut() {
                    Some(t) => {
                        t.at_walking(k, outward).map_err(StarError::Model)?
                    }
                    None => 0.0,
                };
                let (_, f, _) = face_mixing_thermo(
                    &cells.plain::<Exact>(k - 1),
                    &cells.plain::<Exact>(k),
                    state.dm[k - 1],
                    state.dm[k],
                    m[k],
                    conv,
                    glc,
                    None,
                    1.0,
                    thermo.get(k).copied(),
                    crate::cgrav::at(cgrav, k),
                )
                .map_err(|e| StarError::Model(format!("{e:?}")))?;
                Ok::<_, StarError>(f.d_mix.val() > 0.0)
            },
        )?;
        if let Some(v) = speeds {
            if state.j_rot.is_some() && crate::diag::enabled() {
                let layers =
                    crate::diag::conv_layers(&state.dm, state.inner.m, |k| {
                        v[k] > 0.0
                    });
                crate::diag::record_conv_layers_end(
                    &layers,
                    row.mass_conv_core,
                );
            }
        }
        let mut row = row.unrotated_walks_marked(state, speeds.is_none());
        row.m_below_vesc =
            state.u.is_some().then(|| m_below_vesc_msun(state, cgrav));
        Ok((row, term.map_or(0, |t| t.eos_calls)))
    }

    /// The row with `convects(k, outward)` saying whether face `k`
    /// (`1 <= k < nz`) convects, asked in the order of the two walks:
    /// the core walk from the centre outward (`outward` true), then the
    /// envelope walk from the surface inward. `(core_walk, env_walk)` say
    /// which walks to make; a skipped walk leaves its mass `NaN`.
    #[allow(clippy::too_many_arguments)]
    fn of_walks<E>(
        species: &Species,
        state: &State,
        dt: f64,
        eval: &(Derived, NetOut),
        (iters, retries): (u64, u64),
        (core_walk, env_walk): (bool, bool),
        mut convects: impl FnMut(usize, bool) -> Result<bool, E>,
    ) -> Result<Self, E> {
        let (_, net) = eval;
        let nz = state.n_zones();
        let c = nz - 1;
        let lum = state.lum[0];
        let r = Exact::exp(state.ln_r[0]);
        let teff4 = lum / (FOUR_PI * r * r * SIGMA_SB);
        // MESA's `mstar = xmstar + M_center` (`#2225` G18).
        let xmstar: f64 = state.dm.iter().sum();
        let mass = xmstar + state.inner.m;
        // Convective core: from the centre outwards while faces convect
        // (not walked without `core_walk`: NaN, for the mixing table's),
        // counted from the inner boundary's mass.
        let mut mcc = if core_walk { 0.0 } else { f64::NAN };
        let mut m = state.inner.m;
        for k in (1..nz).rev().take_while(|_| core_walk) {
            m += state.dm[k];
            if convects(k, true)? {
                mcc = m;
            } else {
                break;
            }
        }
        // Convective envelope: the mass above the bottom face of the
        // outermost run of convecting faces (radiative faces at the very
        // surface skipped; not walked without `env_walk`: NaN, for the
        // mixing table's).
        let mut menv = if env_walk { 0.0 } else { f64::NAN };
        let mut m = 0.0;
        let mut inside = false;
        for k in (1..nz).take_while(|_| env_walk) {
            m += state.dm[k - 1];
            if convects(k, false)? {
                inside = true;
                menv = m;
            } else if inside {
                break;
            }
        }
        let l10 = Exact::log10;
        let end_log_lnuc =
            mesa_log_lnuc(&state.dm, &net.eps_nuc.val, &net.eps_cats);
        Ok(Self {
            model_number: state.model_number,
            star_age: state.age / YEAR,
            log_dt: l10(dt / YEAR),
            dt,
            num_zones: nz,
            star_mass: mass / M_SUN,
            log_l: l10(lum / L_SUN),
            log_teff: 0.25 * l10(teff4),
            log_r: l10(r / R_SUN),
            log_lnuc: end_log_lnuc,
            log_lnuc_end_of_step: end_log_lnuc,
            log_lneu: mesa_log_lneu(
                &state.dm,
                &eval.0.neu.eps_neu.val,
                &net.eps_neu_nuc,
            ),
            center_h1: state.x.get(species.h1, c),
            center_he4: state.x.get(species.he4, c),
            log_center_t: log10_of_ln(state.ln_t[c]),
            log_center_rho: log10_of_ln(state.ln_rho[c]),
            mass_conv_core: mcc / M_SUN,
            mass_conv_env: menv / M_SUN,
            num_iters: iters,
            num_retries: retries,
            pp: category_log_l(&state.dm, &net.eps_cats, 0),
            cno: category_log_l(&state.dm, &net.eps_cats, 1),
            tri_alpha: category_log_l(&state.dm, &net.eps_cats, 2),
            fe_core_mass: 0.0,
            fe_core_infall: 0.0,
            // MESA's `dq = dm / xmstar` (`star_utils.f90:1210-1229`).
            center_ye: center_ye(species, state, xmstar),
            he_core_mass: 0.0,
            mass_conv_core_end: None,
            mass_conv_env_end: None,
            conv_mx: None,
            surf_avg_omega_div_omega_crit: None,
            m_below_vesc: None,
            star_age_sec: None,
            co_core_mass: None,
            neutron_rich_core_mass: None,
            center_c12: None,
            center_n14: None,
            center_o16: None,
            surface_c12: None,
            surface_o16: None,
            center_entropy: None,
            surf_avg_v_rot: None,
            grav_dark: None,
            total_energy: None,
            total_radial_kinetic_energy: None,
            rel_run_e_err: None,
            t_ejecta: None,
            m_infall_1e8: None,
        })
    }

    /// Moves the default `mass_conv_core` to `mass_conv_core_end` and puts
    /// `core` (g; `None`: keeps the default, as for the start row, which
    /// has no step and so no mixing table of its own) in its place.
    #[must_use]
    pub fn with_table_core(mut self, core: Option<f64>) -> Self {
        self.mass_conv_core_end = Some(self.mass_conv_core);
        if let Some(c) = core {
            self.mass_conv_core = c / M_SUN;
        }
        self
    }

    /// `mass_conv_core` set to `core` (g), from the mixing table, with no
    /// `mass_conv_core_end` column.
    #[must_use]
    pub fn with_core(mut self, core: f64) -> Self {
        self.mass_conv_core = core / M_SUN;
        self
    }

    /// [`HistoryRow::with_table_core`] for `mass_conv_env`: moves the face
    /// definition to `mass_conv_env_end` and puts `env` (g; `None` keeps
    /// the face definition) in its place.
    #[must_use]
    pub fn with_table_env(mut self, env: Option<f64>) -> Self {
        self.mass_conv_env_end = Some(self.mass_conv_env);
        if let Some(e) = env {
            self.mass_conv_env = e / M_SUN;
        }
        self
    }

    /// `mass_conv_env` set to `env` (g), from the mixing table, with no
    /// `mass_conv_env_end` column.
    #[must_use]
    pub fn with_env(mut self, env: f64) -> Self {
        self.mass_conv_env = env / M_SUN;
        self
    }

    fn values(&self) -> Vec<String> {
        let f = |v: f64| format!("{v:.16E}");
        vec![
            self.model_number.to_string(),
            f(self.star_age),
            f(self.log_dt),
            self.num_zones.to_string(),
            f(self.star_mass),
            f(self.log_l),
            f(self.log_teff),
            f(self.log_r),
            f(self.log_lnuc),
            f(self.log_lnuc_end_of_step),
            f(self.log_lneu),
            f(self.center_h1),
            f(self.center_he4),
            f(self.log_center_t),
            f(self.log_center_rho),
            f(self.mass_conv_core),
            f(self.mass_conv_env),
            self.num_iters.to_string(),
            self.num_retries.to_string(),
            f(self.pp),
            f(self.cno),
            f(self.tri_alpha),
            f(self.fe_core_mass),
            f(self.fe_core_infall),
            f(self.center_ye),
            f(self.he_core_mass),
        ]
        .into_iter()
        .chain(self.mass_conv_core_end.map(f))
        .chain(self.mass_conv_env_end.map(f))
        .chain(self.conv_mx.into_iter().flatten().map(f))
        .chain(self.surf_avg_omega_div_omega_crit.map(f))
        .chain(self.m_below_vesc.map(f))
        .chain(self.star_age_sec.map(f))
        .chain(self.co_core_mass.map(f))
        .chain(self.neutron_rich_core_mass.map(f))
        .chain(self.center_c12.map(f))
        .chain(self.center_n14.map(f))
        .chain(self.center_o16.map(f))
        .chain(self.surface_c12.map(f))
        .chain(self.surface_o16.map(f))
        .chain(self.center_entropy.map(f))
        .chain(self.surf_avg_v_rot.map(f))
        .chain(self.grav_dark.into_iter().flatten().map(f))
        .chain(self.total_energy.map(f))
        .chain(self.total_radial_kinetic_energy.map(f))
        .chain(self.rel_run_e_err.map(f))
        .chain(self.t_ejecta.map(f))
        .chain(self.m_infall_1e8.map(f))
        .collect()
    }
}

const HISTORY_COL_WIDTH: usize = 28;

fn write_history_line(s: &mut String, cells: &mut dyn Iterator<Item = String>) {
    // A cell as wide as the column (a long header value) gets a blank in
    // front, so that every line still splits on whitespace.
    for c in cells {
        if c.len() >= HISTORY_COL_WIDTH {
            s.push(' ');
        }
        let _ = write!(s, "{c:>HISTORY_COL_WIDTH$}");
    }
    s.push('\n');
}

/// Renders the six-line MESA history header for a history whose first row is
/// `first`.
#[must_use]
pub fn render_history_header(
    header: &[(&str, String)],
    first: Option<&HistoryRow>,
) -> String {
    let mut s = String::new();
    write_history_line(&mut s, &mut (1..=header.len()).map(|i| i.to_string()));
    write_history_line(
        &mut s,
        &mut header.iter().map(|(k, _)| (*k).to_owned()),
    );
    write_history_line(
        &mut s,
        &mut header.iter().map(|(_, v)| format!("\"{v}\"")),
    );
    s.push('\n');
    let columns = history_columns(first);
    write_history_line(&mut s, &mut (1..=columns.len()).map(|i| i.to_string()));
    write_history_line(&mut s, &mut columns.iter().map(|c| (*c).to_owned()));
    s
}

/// Renders a single MESA history row matching [`render_history`].
#[must_use]
pub fn render_history_row(row: &HistoryRow) -> String {
    let mut s = String::new();
    write_history_line(&mut s, &mut row.values().into_iter());
    s
}

/// Renders rows in the six-line MESA history layout.
#[must_use]
pub fn render_history(
    header: &[(&str, String)],
    rows: &[HistoryRow],
) -> String {
    let mut s = render_history_header(header, rows.first());
    for r in rows {
        s.push_str(&render_history_row(r));
    }
    s
}

/// The columns [`render_history`] writes for a history whose first row
/// is `first`: [`COLUMNS`], then the end-of-step convective boundaries
/// and the `conv_mx` columns when the rows carry them.
#[must_use]
pub fn history_columns(first: Option<&HistoryRow>) -> Vec<&'static str> {
    let extra = [
        first
            .and_then(|r| r.mass_conv_core_end)
            .map(|_| "mass_conv_core_end"),
        first
            .and_then(|r| r.mass_conv_env_end)
            .map(|_| "mass_conv_env_end"),
    ];
    let conv_mx = first.and_then(|r| r.conv_mx).map(|_| {
        [
            "conv_mx1_top",
            "conv_mx1_bot",
            "conv_mx2_top",
            "conv_mx2_bot",
        ]
    });
    let rot_col = first
        .and_then(|r| r.surf_avg_omega_div_omega_crit)
        .map(|_| "surf_avg_omega_div_omega_crit");
    let vesc_col = first.and_then(|r| r.m_below_vesc).map(|_| "M_below_vesc");
    let grav_dark_cols = first.and_then(|r| r.grav_dark).map(|_| {
        [
            "grav_dark_L_polar",
            "grav_dark_Teff_polar",
            "grav_dark_L_equatorial",
            "grav_dark_Teff_equatorial",
        ]
    });
    COLUMNS
        .iter()
        .copied()
        .chain(extra.into_iter().flatten())
        .chain(conv_mx.into_iter().flatten())
        .chain(rot_col)
        .chain(vesc_col)
        .chain(first.and_then(|r| r.star_age_sec).map(|_| "star_age_sec"))
        .chain(first.and_then(|r| r.co_core_mass).map(|_| "co_core_mass"))
        .chain(
            first
                .and_then(|r| r.neutron_rich_core_mass)
                .map(|_| "neutron_rich_core_mass"),
        )
        .chain(first.and_then(|r| r.center_c12).map(|_| "center_c12"))
        .chain(first.and_then(|r| r.center_n14).map(|_| "center_n14"))
        .chain(first.and_then(|r| r.center_o16).map(|_| "center_o16"))
        .chain(first.and_then(|r| r.surface_c12).map(|_| "surface_c12"))
        .chain(first.and_then(|r| r.surface_o16).map(|_| "surface_o16"))
        .chain(
            first
                .and_then(|r| r.center_entropy)
                .map(|_| "center_entropy"),
        )
        .chain(
            first
                .and_then(|r| r.surf_avg_v_rot)
                .map(|_| "surf_avg_v_rot"),
        )
        .chain(grav_dark_cols.into_iter().flatten())
        .chain(first.and_then(|r| r.total_energy).map(|_| "total_energy"))
        .chain(
            first
                .and_then(|r| r.total_radial_kinetic_energy)
                .map(|_| "total_radial_kinetic_energy"),
        )
        .chain(first.and_then(|r| r.rel_run_e_err).map(|_| "rel_run_E_err"))
        .chain(first.and_then(|r| r.t_ejecta).map(|_| "T_ejecta"))
        .chain(first.and_then(|r| r.m_infall_1e8).map(|_| "m_infall_1e8"))
        .collect()
}

/// Computes `IE + PE + KE` (`erg`) matching `measure`'s `total_energy`
/// formula without mutating solver state; returns `None` when `e` length
/// disagrees with `state.n_zones()` or the sum is non-finite.
fn row_total_energy(state: &State, e: &[f64], cgrav: &[f64]) -> Option<f64> {
    if e.len() != state.n_zones() || state.n_zones() == 0 {
        return None;
    }
    let mut tot = state.dm.iter().zip(e).map(|(dm, ek)| dm * ek).sum::<f64>()
        + crate::physics::grav_energy_cgrav(
            &state.dm,
            &state.ln_r,
            state.inner.m,
            cgrav,
        );
    if let Some(v) = state.vel.as_deref() {
        tot += crate::velocity::kinetic_energy(&state.dm, v);
    }
    if let Some(u) = state.u.as_deref() {
        tot += cell_kinetic_energy(&state.dm, u);
    }
    tot.is_finite().then_some(tot)
}

/// Computes `(total_radial_kinetic_energy, T_ejecta, m_infall_1e8)` when
/// cell (`u`) or face (`vel`) velocities are present; returns `(None, None,
/// None)` otherwise.
fn row_hydro_outputs(
    state: &State,
    cgrav: &[f64],
) -> (Option<f64>, Option<f64>, Option<f64>) {
    let nz = state.n_zones();
    if nz == 0 {
        return (None, None, None);
    }
    if let Some(u) = state.u.as_deref() {
        if u.len() != nz {
            return (None, None, None);
        }
        let ke = cell_kinetic_energy(&state.dm, u);
        let m_face = crate::physics::face_masses(&state.dm);
        let mut k_vesc = None;
        for k in (0..nz).rev() {
            let m_k = state.inner.m + m_face[k];
            let r_k = Exact::exp(state.ln_r[k]);
            let g_k = crate::cgrav::at(cgrav, k);
            if r_k > 0.0 && m_k >= 0.0 {
                let v_esc = (2.0 * g_k * m_k / r_k).sqrt();
                if u[k] > v_esc {
                    k_vesc = Some(k);
                    break;
                }
            }
        }
        let t_ej = k_vesc.map_or(0.0, |k_end| {
            (0..=k_end).map(|k| 0.5 * state.dm[k] * u[k] * u[k]).sum()
        });
        let m_infall: f64 = (0..nz)
            .filter(|&k| u[k] < -1.0e8)
            .map(|k| state.dm[k])
            .sum::<f64>()
            / M_SUN;
        return (Some(ke), Some(t_ej), Some(m_infall));
    }
    if let Some(v) = state.vel.as_deref() {
        if v.len() != nz {
            return (None, None, None);
        }
        let ke = crate::velocity::kinetic_energy(&state.dm, v);
        let m_face = crate::physics::face_masses(&state.dm);
        let mut k_vesc = None;
        for k in (0..nz).rev() {
            let m_k = state.inner.m + m_face[k];
            let r_k = Exact::exp(state.ln_r[k]);
            let g_k = crate::cgrav::at(cgrav, k);
            if r_k > 0.0 && m_k >= 0.0 {
                let v_esc = (2.0 * g_k * m_k / r_k).sqrt();
                if v[k] > v_esc {
                    k_vesc = Some(k);
                    break;
                }
            }
        }
        let t_ej = k_vesc.map_or(0.0, |k_end| {
            (0..=k_end)
                .map(|k| state.dm[k] * crate::velocity::cell_specific_ke(v, k))
                .sum()
        });
        let m_infall: f64 = (0..nz)
            .filter(|&k| v[k] < -1.0e8)
            .map(|k| state.dm[k])
            .sum::<f64>()
            / M_SUN;
        return (Some(ke), Some(t_ej), Some(m_infall));
    }
    (None, None, None)
}

/// Computes total drag dissipation rate (`erg s^-1`) matching
/// `make_pre_ccsn_13bvn/src/run_star_extras.f90:150-162`, returning `None`
/// when face velocities or drag are inactive.
fn step_drag_energy_total(
    state: &State,
    cfg: &StarConfig,
    dt: f64,
) -> Option<f64> {
    let vel = state.vel.as_deref()?;
    let nz = state.n_zones();
    if cfg.drag_coefficient <= 0.0
        || !cfg.use_drag_energy
        || !dt.is_finite()
        || dt <= 0.0
        || vel.len() != nz
        || nz == 0
    {
        return None;
    }
    let drag = crate::velocity::DragConfig {
        coefficient: cfg.drag_coefficient,
        min_q: cfg.min_q_for_drag,
        use_energy: cfg.use_drag_energy,
    };
    let m_face = crate::physics::face_masses(&state.dm);
    let xmstar = m_face[0];
    if !xmstar.is_finite() || xmstar <= 0.0 {
        return None;
    }
    let mut sum = 0.0_f64;
    for k in 0..nz {
        let q_out = m_face[k] / xmstar;
        if q_out >= drag.min_q {
            let has_inner = k + 1 < nz;
            let q_in = if has_inner {
                m_face[k + 1] / xmstar
            } else {
                0.0
            };
            let v_in = if has_inner { vel[k + 1] } else { 0.0 };
            let e = crate::velocity::drag_energy(
                (spyres_next_num::Plain::<Exact>::cst(vel[k]), q_out),
                (spyres_next_num::Plain::<Exact>::cst(v_in), q_in),
                has_inner,
                dt,
                drag,
            )
            .val();
            sum += e * state.dm[k];
        }
    }
    sum.is_finite().then_some(sum)
}

/// Computes `grav_dark_{L,Teff}_{polar,equatorial}` (`Lsun, K, Lsun, K`) from
/// the accepted rotation profile `info`, surface gravitational constant
/// `cgrav_surf` (`s% cgrav(1)`, `history.f90:2903`), and history row
/// luminosity/`Teff`.
fn row_grav_dark(
    state: &State,
    info: &crate::rotation::RotationInfo,
    cgrav_surf: f64,
    log_l: f64,
    log_teff: f64,
) -> Option<[f64; 4]> {
    let m0 = state.inner.m + state.dm.iter().sum::<f64>();
    let omega0 = *info.omega.first()?;
    let r_eq0 = *info.r_equatorial.first()?;
    if !(cgrav_surf.is_finite() && cgrav_surf > 0.0 && m0 > 0.0 && r_eq0 >= 0.0)
    {
        return None;
    }
    let w_div_w_kep = omega0
        * ((r_eq0 * r_eq0 * r_eq0) / (cgrav_surf * m0))
            .max(0.0)
            .sqrt();
    let out = crate::gravity_darkening::gravity_darkening_outputs(
        w_div_w_kep,
        Exact::exp10(log_l),
        Exact::exp10(log_teff),
    );
    out.iter().all(|v| v.is_finite()).then_some(out)
}

/// Populates output-only optional history fields derived from `state`,
/// `species`, `eval`, `report`, and `cgrav` (absent when unavailable, never
/// zero-filled).
fn fill_output_only_row_fields(
    row: &mut HistoryRow,
    state: &State,
    species: &Species,
    eval: &(Derived, NetOut),
    report: &crate::report::Report<'_>,
    cfg: &StarConfig,
    cgrav: &[f64],
) -> Result<(), StarError> {
    let nz = state.n_zones();
    row.star_age_sec = Some(state.age);
    row.co_core_mass = (cfg.report.co_core_boundary_he4_fraction < 0.0
        || (species.c12.is_some() && species.o16.is_some()))
    .then(|| report.co_core_mass())
    .transpose()?;
    row.neutron_rich_core_mass =
        (nz > 0 && species.n() > 0).then(|| report.neutron_rich_core_mass());
    row.center_c12 = species.c12.map(|j| report.center_avg_x(Some(j)));
    row.center_n14 = species.index("n14").map(|j| report.center_avg_x(Some(j)));
    row.center_o16 = species.o16.map(|j| report.center_avg_x(Some(j)));
    row.surface_c12 = species.c12.map(|j| report.surface_avg_x(Some(j)));
    row.surface_o16 = species.o16.map(|j| report.surface_avg_x(Some(j)));
    row.center_entropy = (nz > 0 && eval.0.eos.s.val.len() == nz)
        .then(|| report.center_value(&eval.0.eos.s.val) * AMU / BOLTZM)
        .filter(|v| v.is_finite());
    row.total_energy = row_total_energy(state, &eval.0.eos.e.val, cgrav);
    let (ke, t_ej, m_infall) = row_hydro_outputs(state, cgrav);
    row.total_radial_kinetic_energy = ke;
    row.t_ejecta = t_ej;
    row.m_infall_1e8 = m_infall;
    Ok(())
}

/// Mass enclosed inside the innermost cell whose outward speed exceeds the
/// local escape velocity `sqrt(2 * cgrav * m / r)` (Msun). Scans from the
/// centre (`nz - 1`) outward to the surface (`0`); returns the total mass
/// when `u` is absent or no cell exceeds escape speed.
#[must_use]
pub fn m_below_vesc_msun(state: &State, cgrav: &[f64]) -> f64 {
    let nz = state.n_zones();
    if nz == 0 {
        return 0.0;
    }
    let m_face = crate::physics::face_masses(&state.dm);
    let inner = state.inner.m;
    let m_at = |k: usize| inner + m_face[k];
    let Some(u) = state.u.as_deref() else {
        return m_at(0) / M_SUN;
    };
    for k in (0..nz).rev() {
        let m_k = m_at(k);
        let r_k = Exact::exp(state.ln_r[k]);
        let g_k = crate::cgrav::at(cgrav, k);
        if r_k > 0.0 && m_k >= 0.0 {
            let v_esc = (2.0 * g_k * m_k / r_k).sqrt();
            if u.get(k).copied().unwrap_or(0.0) > v_esc {
                return m_k / M_SUN;
            }
        }
    }
    m_at(0) / M_SUN
}

/// Per-step record of the run.
#[derive(Debug, Clone, PartialEq)]
pub struct StepRecord {
    /// Model number after the step.
    pub model: u64,
    /// The network changed before this step
    /// ([`crate::extend_net::ExtendNet::successor`] of the last one;
    /// [`RunOutput::net_changes`]).
    pub net_changed: bool,
    /// Name of the new network when `net_changed` is true (`adjust_net` or
    /// `auto_extend_net`).
    pub new_net_name: Option<String>,
    /// Directory containing the new network file (and any custom rates), when
    /// it differs from the default built-in networks.
    pub new_net_dir: Option<std::path::PathBuf>,
    /// Step (s).
    pub dt: f64,
    /// Wall time of the step (s).
    pub wall_s: f64,
    /// Work of the step.
    pub work: CostCounters,
    /// Limiting source among the budgeted ones and its ratio.
    pub limiting: (Option<spyres_next_engine::budget::ErrorSource>, f64),
    /// Wall time by component over the step (ns, [`timers::NAMES`] order).
    pub timers: [u64; timers::N_SLOTS],
    /// `FreeEOS` tiles read in the step's `engine.step`, with their time
    /// summed over threads and as wall time.
    pub tiles: spyres_next_eos::store::TileReads,
    /// Zones evaluated by counter over the step ([`timers::COUNT_NAMES`]
    /// order; history output excluded).
    pub counts: [u64; timers::N_COUNTS],
    /// Energy balance of the step, `(error, conservative, L_surf)` (erg
    /// s^-1, [`Micro::energy_balance`]).
    pub energy: Option<(f64, f64, f64)>,
    /// Total energy of the accepted state, `sum dm e + E_grav` (erg; NaN
    /// when the energy check is off): `total_energy_end` of MESA's
    /// `rel_E_err` (`timestep.f90:2032`), applied via
    /// [`crate::mesa_limits::check_rel_error_in_energy`].
    pub total_energy: f64,
    /// Nuclear heating of the accepted state (erg s^-1), `sum dm eps` with
    /// the step's heating per cell ([`step_eps_nuc`]): MESA's
    /// `power_nuc_burn` in erg s^-1 (`report.f90:88-97`).
    pub nuc_heating: f64,
    /// Row microphysics: wall time (s) and what the shift did (`None` for a
    /// fresh evaluation, [`crate::rowmicro`]).
    pub row: (f64, Option<ShiftStats>),
    /// Wall time (s) of the work after `engine.step` that builds the
    /// step's history row: the row microphysics and energy balance
    /// ([`measure`]), the composition term and convection the row reads,
    /// and the row itself; not in `wall_s`. The output callback's own
    /// writing comes after it and is timed by the caller.
    pub post_s: f64,
    /// EOS calls of the row's composition term (`0` under the
    /// Schwarzschild criterion).
    pub row_glc_calls: u64,
    /// Balance of the remap the step began with, if any
    /// ([`RemapBalance`]).
    pub remap: Option<RemapBalance>,
    /// In the total-energy form with the energy check, the step's change
    /// of the kept material's total energy ([`Ledger`]).
    pub ledger: Option<Ledger>,
    /// Whether the step added mass and so solved the total-energy form in
    /// place of the asked one ([`crate::physics::accretion_form`]).
    pub form_overridden: bool,
    /// Under [`crate::physics::TimeScheme::Bdf2`], the step's scheme:
    /// `bdf2`, or why backward Euler ([`crate::physics::Bdf2Record`]).
    pub scheme: Option<&'static str>,
    /// The burn's scheme of the accepted try, when the composer records
    /// one ([`crate::compose::Composer::scheme_record`]): `bdf2`, or why
    /// backward Euler.
    pub burn_scheme: Option<&'static str>,
    /// With the core edge ([`crate::edge`]), whether the accepted try had
    /// it: `edge` or `no hydrogen core`.
    pub core_edge: Option<&'static str>,
    /// Wall time spent in `eval_eps_mdot` for the accepted try (`ms`).
    pub eps_mdot_ms: f64,
    /// With rotation, the step's angular momentum `(J_start, J_lost,
    /// J_end)` (g cm^2 s^-1): MESA's total
    /// ([`crate::rotation::total_angular_momentum`]) of the state the step
    /// began from and of the accepted state, and what the accepted try's
    /// mass change took out ([`crate::rotation::JLedger`]).
    pub angular_momentum: Option<(f64, f64, f64)>,
    /// Recoverable Newton iterate evaluation back-offs during this step.
    pub eval_backoffs: u64,
    /// True on the first accepted step emitted after an in-loop start job
    /// (`do_relax_to_star_cut`), so callers re-anchor cumulative energy books
    /// to the post-job state rather than treating the mass cut as burning.
    pub after_start_job: bool,
    /// Extra history columns returned by [`crate::hooks::StarHooks::extra_history_columns`]
    /// on this accepted step (empty when no hook writes extra columns).
    pub extra_history: Vec<(&'static str, f64)>,
}

/// The step's [`Ledger`] in the total-energy form: the state `cur` with its
/// EOS `d`, the kept material's start energy `e_c` (erg g^-1) and start
/// radii `r0` (cm), the step `dt` (s) and the nuclear and neutrino
/// sources `lsrc` (erg s^-1; under `STAR_TWO_STEP`, includes the solver's
/// two-step weighted diffusion heat); with face or cell velocities, the start ones
/// `v0` or `u0` (cm s^-1), whose kinetic energy the kept material held, and
/// `cur`'s.
#[allow(clippy::too_many_arguments)]
fn step_ledger(
    cur: &State,
    d: &Derived,
    (e_c, r0): (&[f64], &[f64]),
    (dt, lsrc): (f64, f64),
    bdf: Option<&crate::physics::Bdf2Terms>,
    (v0, u0): (Option<&[f64]>, Option<&[f64]>),
    cgrav: &[f64],
    (work, p0_start): (crate::physics::TotalWork, f64),
) -> Ledger {
    let (a, b) = bdf.map_or((1.0, 0.0), |t| (t.a, t.b));
    let p0 = Exact::exp(d.eos.ln_p.val[0]);
    let r_0 = Exact::exp(cur.ln_r[0]);
    let w0 = match bdf {
        None => crate::physics::surface_work_with(
            work,
            (p0, p0_start),
            r_0,
            r0[0],
            dt,
        ),
        Some(t) => crate::physics::surface_work_bdf2(
            p0,
            r_0,
            r0[0],
            dt,
            (a, b, t.r_prev[0]),
        ),
    };
    let held = bdf.map_or(0.0, |t| t.held_change(&cur.dm, r0, cur.inner.m));
    // The inner boundary's luminosity enters at the base (MESA's
    // `total_radiation = dt (L_surf - L_center)`, `evolve.f90:1287`).
    let flux_dt = dt * (lsrc + cur.inner.l - cur.lum[0] + w0);
    let ln_r0: Vec<f64> = r0.iter().map(|r| Exact::ln(*r)).collect();
    let mut e_end: f64 = cur
        .dm
        .iter()
        .zip(&d.eos.e.val)
        .map(|(m, e)| m * e)
        .sum::<f64>()
        + crate::physics::grav_energy_cgrav(
            &cur.dm,
            &cur.ln_r,
            cur.inner.m,
            cgrav,
        );
    let mut e_kept: f64 =
        cur.dm.iter().zip(e_c).map(|(m, e)| m * e).sum::<f64>()
            + crate::physics::grav_energy_cgrav(
                &cur.dm,
                &ln_r0,
                cur.inner.m,
                cgrav,
            );
    if let (Some(v0), Some(v)) = (v0, cur.vel.as_deref()) {
        e_end += crate::velocity::kinetic_energy(&cur.dm, v);
        e_kept += crate::velocity::kinetic_energy(&cur.dm, v0);
    }
    if let (Some(u0), Some(u)) = (u0, cur.u.as_deref()) {
        e_end += cell_kinetic_energy(&cur.dm, u);
        e_kept += cell_kinetic_energy(&cur.dm, u0);
    }
    Ledger {
        pred: (flux_dt + b * held) / a,
        actual: e_end - e_kept,
        flux_dt,
        held,
        a,
        b,
    }
}

/// One step's energy ledger in the total-energy form (erg): the change of
/// the total energy of the material kept over the step from the fluxes,
/// `pred = (flux_dt + b held) / a`, and from the states, `actual`; the
/// fluxes `flux_dt = dt (sum dm eps - L_0 + W_0)`, the held change of the
/// previous step on this step's cells `held`
/// ([`crate::physics::Bdf2Terms::held_change`]) and the weights (`1`, `0`
/// under backward Euler). A run's ledger follows the recurrence
/// `L_n = (flux_dt + b L_{n-1}) / a` with the previous step's own value in
/// place of `held`, so a held change that a remesh did not carry
/// conservatively shows as a gap between `sum L_n` and `sum actual`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ledger {
    /// Change from the fluxes with the held change (erg).
    pub pred: f64,
    /// Change from the states (erg).
    pub actual: f64,
    /// `dt (sum dm eps - L_0 + W_0)` (erg).
    pub flux_dt: f64,
    /// Held change of the previous step on this step's cells (erg).
    pub held: f64,
    /// BDF2 weights (`1`, `0` under backward Euler).
    pub a: f64,
    /// See `a`.
    pub b: f64,
}

/// How a star evolution run stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopKind {
    /// A case stop control (`when_to_stop`, `max_age`, or `xc_stop`).
    CaseStop,
    /// A case hook's `StepAction::Terminate`.
    CaseHook,
    /// The run reached `max_steps`.
    StepLimit,
    /// Stopped cleanly from outside (for example `SIGTERM` or `SIGINT`).
    External,
    /// A missing feature's activation condition was reached (`not_reached`).
    NotReached,
    /// An engine error, failed stop measurement, or redo on an accepted state.
    EngineError,
    /// Any other `StepOutcome::Terminated` or non-`max_steps` stop.
    OtherTermination,
    /// A state without rotation reached [`StarConfig::near_zams_rotation`]
    /// on an accepted step that nothing else ended: the caller turns
    /// rotation on and runs on (`run_star_support.f90:752-757`).
    NearZamsRotation,
}

/// What a run produced.
#[derive(Debug, Clone)]
pub struct RunOutput {
    /// One history row per accepted step, starting with the start state.
    pub history: Vec<HistoryRow>,
    /// One record per accepted step.
    pub steps: Vec<StepRecord>,
    /// Work of the whole run.
    pub work: CostCounters,
    /// Work in rejected tries.
    pub wasted: CostCounters,
    /// Rejected tries by cause.
    pub retries: spyres_next_engine::engine::RetryCounts,
    /// Cells the split burn burned again at MESA's tolerance after
    /// reaching the cap, and the integrator steps of those burns, over
    /// every try ([`crate::opsplit::OpSplit::fallback_totals`]); zero
    /// without `op_split_burn`.
    pub split_fallback: (u64, u64),
    /// Maximum `|sum_out / sum_in - 1.0|` observed before scaling across all
    /// `op_split_burn` cells of the run.
    pub split_max_sum_drift: f64,
    /// How the run stopped.
    pub stop_kind: StopKind,
    /// Why the run stopped.
    pub stop: String,
    /// MESA termination code reported by a terminating case hook
    /// ([`crate::hooks::HookTerminationCode`]).
    pub hook_termination_code: crate::hooks::HookTerminationCode,
    /// The missing feature whose condition stopped the run
    /// ([`crate::not_reached`]); the run did not finish what the case asks.
    pub not_reached: Option<crate::not_reached::NotReached>,
    /// The network changes of the run ([`crate::extend_net`]), in order.
    pub net_changes: Vec<crate::extend_net::NetChange>,
    /// Final state.
    pub final_state: State,
    /// Wall time of the evolution (s).
    pub wall_s: f64,
    /// Cells whose microphysics remeshes moved instead of evaluating
    /// ([`spyres_next_engine::RemeshRefresh`]).
    pub moved_cells: u64,
    /// What was set up before the first step.
    pub startup: Startup,
    /// Tries rolled back by `compare_to_target`'s redo
    /// (`do_one_utils.f90:1427-1446`); counted among the hook rejections
    /// of [`Self::retries`] too, and not a failed solve.
    pub redos: u64,
    /// Tries the case hooks redid ([`crate::hooks::TryAction::Redo`]),
    /// which leave no trace and are counted nowhere else.
    pub hook_redos: u64,
    /// Committed steps where the `mdot_redo` / implicit-wind loop acted
    /// (`mdot_redo_cnt > 0 || iwind_redo_cnt > 0`).
    pub mdot_redo_steps: u64,
    /// Total recoverable Newton iterate evaluation back-offs over the run.
    pub eval_backoffs: u64,
    /// Newton second attempts with backtracking over the run, and how many
    /// converged (`#2382`).
    pub second_attempts: (u64, u64),
    /// What the case hooks' `extras_after_evolve` reported
    /// ([`crate::hooks::StarHooks::after_evolve`]); `None` without hooks
    /// or when they report nothing.
    pub ending: Option<crate::hooks::Ending>,
    /// Whether a non-default `EosConfig` bypassed smooth `Skye` freezing
    /// (causing the frozen cascade's unsmoothed `min(dF_liq, dF_sol)`).
    pub smooth_blur_bypassed: bool,
    /// Why the fast EOS tables were disabled, if a non-default `EosConfig`
    /// bypassed them.
    pub fast_eos_off_reason: Option<String>,
    /// `brunt_N2_composition_term` (s^-2) on the final state, computed
    /// once at end-of-run for the end profile (`None` on relax runs or
    /// when evaluation failed; see [`Self::brunt_n2_comp_err`]).
    pub brunt_n2_comp: Option<Vec<f64>>,
    /// Why end-of-run `brunt_N2_composition_term` was skipped, when an
    /// error occurred; the finished run itself is preserved.
    pub brunt_n2_comp_err: Option<String>,
    /// Nuclear energy generation rate `eps_nuc` (`erg g^-1 s^-1`) on the final
    /// state, captured once at end-of-run for the end profile (`None` on relax
    /// runs or when end-of-run microphysics evaluation failed).
    pub end_eps_nuc: Option<Vec<f64>>,
    /// Additional deterministic text files `(relative_path, contents)`
    /// reported by [`crate::hooks::StarHooks::extra_output_files`] at
    /// end-of-run.
    pub hook_output_files: Vec<(String, String)>,
    /// Number of steps where `limit_for_rel_error_in_energy_conservation`
    /// capped the next step (`timestep.f90:2023-2043`).
    pub energy_limit_caps: u64,
    /// Number of steps retried by
    /// `hard_limit_for_rel_error_in_energy_conservation`.
    pub energy_limit_retries: u64,
    /// Split and merge temperature solves accepted at their rounding floor
    /// ([`crate::remesh::AmrStalls`]).
    pub amr_stalls: crate::remesh::AmrStalls,
    /// Persistent summaries from nested cut relaxes (`settle_mesh` and any
    /// deferred-remesh counts) written into `run.txt`.
    pub relax_notes: Vec<String>,
    /// Number of tries that took the constant-surface-`omega` mass-gain
    /// fallback (`use_accreted_material_j == false`). Counts tries, including
    /// rejected ones.
    pub rotation_omega_fallback_tries: u64,
    /// Accepted steps where [`crate::mesa_limits::DynamicalCap`] selected the
    /// next timestep, with the earliest and latest accepted model numbers.
    pub dynamical_cap_steps: crate::mesa_limits::DynamicalCapStats,
    /// Remesh plans that ran without an attached `mixed_faces` or `mesa_faces`
    /// map (`Ok(None)`), e.g. immediately after a structure/composition edit.
    pub plans_without_face_maps: u64,
    /// Syntactically valid non-catalogue special rate handles
    /// (`filename_of_special_rate` or local `rate_list.txt`) kept aside
    /// because they are absent from the active network during evolution
    /// (`rates/private/rates_initialize.f90:632-662`). Built-in catalogue
    /// handles absent from the net pass to frozen `spyres-net` with no effect
    /// and are not listed here.
    pub unused_special_rates: Vec<String>,
    /// Solved-layer EOS health counter (`micro.f90:512-520` plus `logT` /
    /// `logRho` bounds): read-only, bit-identical.
    pub eos_health: EosHealthStats,
}

/// Counts solved layers whose accepted EOS state falls outside physical
/// bounds (`micro.f90:512-520`, `logT` in `1..=12`, `logRho` in `-30..=12`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct EosHealthStats {
    /// Total solved layers across accepted steps with any failing quantity.
    pub bad_layers: u64,
    /// First failing layer recorded: `(model_number, layer_0based, quantity, value)`.
    pub first: Option<(u64, usize, &'static str, f64)>,
}

impl EosHealthStats {
    /// Merges `other` into `self`, preserving the earliest recorded failure.
    pub fn merge(&mut self, other: Self) {
        self.bad_layers += other.bad_layers;
        if self.first.is_none() {
            self.first = other.first;
        }
    }

    /// Inspects every layer of an accepted step's EOS outputs (read-only).
    pub fn record_step(
        &mut self,
        model_number: u64,
        state: &State,
        eos: &spyres_next_engine::micro::EosOut,
    ) {
        let inv_ln10 = 1.0 / spyres_math::log(10.0);
        let nz = state.n_zones();
        for k in 0..nz {
            let ln_t = state.ln_t[k];
            let ln_rho = state.ln_rho[k];
            let t = spyres_math::exp(ln_t);
            let rho = spyres_math::exp(ln_rho);
            let peos = spyres_math::exp(eos.ln_p.val[k]);
            let gamma1 = eos.gamma1.val[k];
            let grada = eos.grad_ad.val[k];
            let csound = (gamma1 * peos / rho).sqrt();
            let chi_t = eos.chi_t.val[k];
            let chi_rho = eos.chi_rho.val[k];
            let cv = eos.e.d_ln_t[k] / t;
            let cp = eos.cp.val[k];
            let log_t = ln_t * inv_ln10;
            let log_rho = ln_rho * inv_ln10;

            let mut first_bad: Option<(&'static str, f64)> = None;
            for (name, val) in [
                ("gamma1", gamma1),
                ("grada", grada),
                ("csound", csound),
                ("chiT", chi_t),
                ("chiRho", chi_rho),
                ("Cv", cv),
                ("Cp", cp),
            ] {
                if first_bad.is_none() && (!val.is_finite() || val <= 0.0) {
                    first_bad = Some((name, val));
                }
            }
            if first_bad.is_none()
                && (!log_t.is_finite() || !(1.0..=12.0).contains(&log_t))
            {
                first_bad = Some(("logT", log_t));
            }
            if first_bad.is_none()
                && (!log_rho.is_finite() || !(-30.0..=12.0).contains(&log_rho))
            {
                first_bad = Some(("logRho", log_rho));
            }
            if let Some((qty, val)) = first_bad {
                self.bad_layers += 1;
                if self.first.is_none() {
                    self.first = Some((model_number, k, qty, val));
                }
            }
        }
    }

    /// Formats the single-line `eos_health:` summary for `run.txt`.
    #[must_use]
    pub fn summary_line(&self) -> String {
        match self.first {
            Some((model, layer, qty, val)) => format!(
                "eos_health: bad_layers={} first_model={model} layer={layer} quantity={qty} value={val:.6e}",
                self.bad_layers
            ),
            None => format!("eos_health: bad_layers={}", self.bad_layers),
        }
    }
}

/// What a run that goes on after a relax takes from the run before it
/// (lab, `#2225`), set in [`StarConfig::continued`] by the caller that
/// joins the two ([`RunOutput::append`]).
///
/// What crosses the join of a near-ZAMS rotation start
/// (`do_internal_evolve`, `relax.f90:3905-4286`, then
/// `run_star_support.f90:752-757`), item by item:
/// - model number and age: the relax puts them back (`restore_stuff`,
///   `relax.f90:4223-4226`); [`crate::relax::relax`] does.
/// - the first step: `dt_next` as before the relax (`relax.f90:4235`,
///   saved before `before_evolve`); `dt` and `dt_old` zeroed and
///   `timestep_hold = -100` (`:4155-4157`), so the step controller has no
///   memory: the next run's fresh engine has none either.
/// - `mstar_dot_old`: the last relax step's rate, `0` with the winds off
///   (`turn_off_winds`, `:3895-3903`); the next run starts from `0`.
/// - retries: `num_retries` as before the relax (`:4222`); carried here
///   as [`Continued::run_retries`] for `max_number_retries`.
/// - the cumulative energy error: set to `new_cumulative_energy_error`
///   when `set_cumulative_energy_error_each_relax` (default, `:4153-4154`;
///   the intake refuses `.false.`, which would add the relax's own steps,
///   `evolve.f90:1360-1363`); [`Continued::cumulative_energy_error`].
/// - the "old" values of the step limits: taken from the relaxed model at
///   the next step's start (`set_start_of_step_info`), as a fresh run
///   takes them from its start.
/// - the Spruit-Tayler time smoothing: `have_ST_start_info = .false.`
///   (`:4143`): no anchor from before the relax.
/// - the case hooks: `extras_startup` and `extras_after_evolve` once for
///   the joined run (`run_star_support.f90`); the hooks see no relax
///   model (`do_internal_evolve` calls only the relax's own
///   `check_model`).
/// - stops: none keeps a value from an earlier step; the next run builds
///   them anew.
/// - the lab's predicted starting guess of the solve ([`crate::recipe::Guess::Predict`],
///   the lab default) extrapolates the two last accepted states; the next
///   run starts without them, as MESA's solve, which starts from the step's
///   start state ([`crate::recipe::Guess::Start`]), never has them.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Continued {
    /// Retries over the run so far, for `max_number_retries`.
    pub run_retries: u64,
    /// MESA's `cumulative_energy_error` (erg) the next run starts from.
    pub cumulative_energy_error: f64,
}

impl RunOutput {
    /// The run that `self` ended with [`StopKind::NearZamsRotation`]
    /// continued by `next`, which starts from the relaxed state with no
    /// history row of its own start (`next.history[0]` is dropped: the
    /// relax restores the age and model number of `self`'s last row).
    /// Counters add; the stop, the final state, the ending and the end
    /// profile are `next`'s; the startup is `self`'s.
    #[must_use]
    pub fn append(mut self, next: Self) -> Self {
        let Self {
            history,
            steps,
            work,
            wasted,
            retries,
            split_fallback,
            split_max_sum_drift,
            stop_kind,
            stop,
            hook_termination_code,
            not_reached,
            final_state,
            wall_s,
            moved_cells,
            startup: _,
            redos,
            hook_redos,
            mdot_redo_steps,
            eval_backoffs,
            second_attempts,
            ending,
            smooth_blur_bypassed,
            fast_eos_off_reason,
            brunt_n2_comp,
            brunt_n2_comp_err,
            end_eps_nuc,
            hook_output_files,
            energy_limit_caps,
            energy_limit_retries,
            amr_stalls,
            relax_notes,
            rotation_omega_fallback_tries,
            dynamical_cap_steps,
            plans_without_face_maps,
            unused_special_rates,
            eos_health,
            net_changes,
        } = next;
        self.history.extend(history.into_iter().skip(1));
        self.steps.extend(steps);
        self.net_changes.extend(net_changes);
        self.work.accumulate(&work);
        self.wasted.accumulate(&wasted);
        let spyres_next_engine::engine::RetryCounts {
            budget,
            solve,
            evaluation,
            event,
            hook,
            limit,
        } = retries;
        let r = &mut self.retries;
        r.budget += budget;
        r.solve += solve;
        r.evaluation += evaluation;
        r.event += event;
        r.hook += hook;
        r.limit += limit;
        self.split_fallback.0 += split_fallback.0;
        self.split_fallback.1 += split_fallback.1;
        self.split_max_sum_drift =
            self.split_max_sum_drift.max(split_max_sum_drift);
        self.stop_kind = stop_kind;
        self.stop = stop;
        self.hook_termination_code = hook_termination_code;
        self.not_reached = not_reached;
        self.final_state = final_state;
        self.wall_s += wall_s;
        self.moved_cells += moved_cells;
        self.redos += redos;
        self.hook_redos += hook_redos;
        self.mdot_redo_steps += mdot_redo_steps;
        self.eval_backoffs += eval_backoffs;
        self.second_attempts.0 += second_attempts.0;
        self.second_attempts.1 += second_attempts.1;
        self.ending = ending;
        self.smooth_blur_bypassed |= smooth_blur_bypassed;
        if self.fast_eos_off_reason.is_none() {
            self.fast_eos_off_reason = fast_eos_off_reason;
        }
        self.brunt_n2_comp = brunt_n2_comp;
        self.brunt_n2_comp_err = brunt_n2_comp_err;
        self.end_eps_nuc = end_eps_nuc;
        if !hook_output_files.is_empty() {
            self.hook_output_files = hook_output_files;
        }
        self.energy_limit_caps += energy_limit_caps;
        self.energy_limit_retries += energy_limit_retries;
        self.amr_stalls.merge(amr_stalls);
        for note in relax_notes {
            if !self.relax_notes.contains(&note) {
                self.relax_notes.push(note);
            }
        }
        self.rotation_omega_fallback_tries += rotation_omega_fallback_tries;
        self.dynamical_cap_steps.merge(dynamical_cap_steps);
        self.plans_without_face_maps += plans_without_face_maps;
        self.unused_special_rates = unused_special_rates;
        self.eos_health.merge(eos_health);
        self
    }
}

/// The work before a run's first step (`#2225`): the microphysics built
/// (network, opacity tables) and every `FreeEOS` table the start model
/// reads opened and checked, in parallel on the run's zone pool.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Startup {
    /// Wall time of building the microphysics (s).
    pub micro_s: f64,
    /// `FreeEOS` tables opened and checked.
    pub tables: usize,
    /// Wall time of opening and checking them (s).
    pub tables_s: f64,
    /// Threads of the zone pool they were opened on.
    pub threads: usize,
}

/// Opens and checks, in parallel on the zone pool, every `FreeEOS` table
/// the zones of `state` read and every hydrogen table of their
/// metallicities ([`spyres_next_eos::FastEos::tables_for`]). A table that
/// is missing or whose store fails its check stops the run here, before
/// the first step, with the file named (`#2225`). Returns the number of
/// tables.
///
/// # Errors
///
/// The first table that could not be opened, in table order.
pub fn open_eos_tables(
    micro: &Micro,
    state: &State,
) -> Result<usize, StarError> {
    let Some(fast) = micro.eos.fast() else {
        return Ok(0);
    };
    let ns = state.x.n_species();
    let rows: Vec<Vec<f64>> = (0..state.n_zones())
        .map(|k| (0..ns).map(|i| state.x.get(i, k)).collect())
        .collect();
    let tables = fast.tables_for(rows.iter().map(Vec::as_slice));
    let n = tables.len();
    let (fast, list) = (Arc::clone(fast), Arc::new(tables));
    let pool = spyres_next_micro::pool::global();
    spyres_next_micro::pool::map_chunks(pool, n, move |c| {
        let (iz, ix) = list[c];
        fast.open_table(iz, ix)
    })
    .into_iter()
    .collect::<Result<Vec<()>, _>>()
    .map_err(|e| StarError::Model(e.to_string()))?;
    Ok(n)
}

/// The largest ratio among the budgeted sources, for the report: a source
/// with no share (the remap when no remap target is set) has an infinite
/// ratio by construction and is reported as unbudgeted, not as limiting
/// (`#2226`). A budgeted source with an infinite ratio is still reported.
/// The step decision does not use this.
fn budgeted_limiting(
    a: &spyres_next_engine::budget::Assessment,
    budgeted: &[spyres_next_engine::budget::ErrorSource],
) -> (Option<spyres_next_engine::budget::ErrorSource>, f64) {
    budgeted
        .iter()
        .map(|s| (*s, a.ratio_of(*s)))
        .filter(|(_, r)| *r > 0.0 || r.is_nan())
        .fold((None, 0.0), |best, (s, r)| {
            if best.0.is_none() || r > best.1 || r.is_nan() {
                (Some(s), r)
            } else {
                best
            }
        })
}

fn diff(a: &CostCounters, b: &CostCounters) -> CostCounters {
    let mut d = *a;
    d.steps -= b.steps;
    d.tries -= b.tries;
    d.iterations -= b.iterations;
    d.zone_iterations -= b.zone_iterations;
    d.residuals -= b.residuals;
    d.jacobians -= b.jacobians;
    d.factorizations -= b.factorizations;
    d.solves -= b.solves;
    d.provider_zones -= b.provider_zones;
    d.burn_substeps -= b.burn_substeps;
    d
}

/// Evolves `start` with `cfg` until a stop condition holds (the case's,
/// `log_l_upper_limit`, and the central H mass fraction below `xc_stop`,
/// MESA's `xa_central_lower_limit` of `center_avg_x`, off when `xc_stop
/// <= 0`; [`crate::stops`]), after `max_steps` accepted steps, or on an
/// engine error (reported in [`RunOutput::stop`], with what was done so
/// far).
///
/// Checks that every non-default wind control has its required inputs
/// supplied by [`wind_mass_rate`].
fn check_wind_controls_supported(
    w: &crate::winds::WindControls,
    dt: f64,
) -> Result<(), StarError> {
    #[allow(clippy::float_cmp)]
    fn changed(v: f64, default: f64) -> bool {
        !(v == default)
    }
    // The super-Eddington wind acts when its factor is above 0
    // (`winds.f90:646`), which a NaN never is: refuse it by name.
    for (v, name) in [
        (
            w.super_eddington_scaling_factor,
            "super_eddington_scaling_factor",
        ),
        (
            w.super_eddington_wind_ledd_factor,
            "super_eddington_wind_ledd_factor",
        ),
    ] {
        if v.is_nan() {
            return Err(StarError::Model(format!(
                "wind_mass_rate: control `{name}` is NaN"
            )));
        }
    }
    let d = crate::winds::WindControls::default();
    for (v, default, name, missing) in [
        (
            w.wind_boost_full_off_l_div_ledd,
            d.wind_boost_full_off_l_div_ledd,
            "wind_boost_full_off_l_div_ledd",
            "prev_ledd",
        ),
        (
            w.wind_boost_full_on_l_div_ledd,
            d.wind_boost_full_on_l_div_ledd,
            "wind_boost_full_on_l_div_ledd",
            "prev_ledd",
        ),
        (
            w.super_eddington_wind_max_boost,
            d.super_eddington_wind_max_boost,
            "super_eddington_wind_max_boost",
            "prev_ledd",
        ),
        (
            w.wind_h_envelope_limit,
            d.wind_h_envelope_limit,
            "wind_h_envelope_limit",
            "he_core_mass_msun",
        ),
        (
            w.wind_h_he_envelope_limit,
            d.wind_h_he_envelope_limit,
            "wind_h_he_envelope_limit",
            "co_core_mass_msun",
        ),
        (
            w.wind_he_layer_limit,
            d.wind_he_layer_limit,
            "wind_he_layer_limit",
            "he_core_mass_msun and co_core_mass_msun",
        ),
    ] {
        if changed(v, default) {
            return Err(StarError::Model(format!(
                "wind_mass_rate: control `{name}` requires {missing}, which is not yet supplied"
            )));
        }
    }
    for (v, default, name) in [
        (
            w.mass_change_full_on_dt,
            d.mass_change_full_on_dt,
            "mass_change_full_on_dt",
        ),
        (
            w.mass_change_full_off_dt,
            d.mass_change_full_off_dt,
            "mass_change_full_off_dt",
        ),
    ] {
        if changed(v, default) && !(dt > 0.0 && dt.is_finite()) {
            return Err(StarError::Model(format!(
                "wind_mass_rate: control `{name}` requires a positive finite dt, got {dt}"
            )));
        }
    }
    Ok(())
}

/// Evaluates the configured wind mass-loss rate at state `s` using
/// [`crate::winds::eval_mdot`] (Reimers RGB, Blöcker AGB,
/// `rgb_to_agb_wind_switch`, and linear `cool_wind_full_on_t..hot_wind_full_on_t`
/// blending). Returns `Ok(None)` when the net rate is zero.
///
/// Lost material takes the outer cell's normalized composition.
///
/// # Errors
/// Returns [`StarError::Model`] when a non-default control needs an unsupplied
/// input or valid timestep, or when `eval_mdot` rejects the wind controls or
/// stellar surface inputs.
pub fn wind_mass_rate_with<P: MathPolicy>(
    cfg: &StarConfig,
    s: &State,
    species: &Species,
    prev_ledd: Option<f64>,
    rot: Option<crate::winds::RotationalWindInputs>,
) -> Result<Option<MassRate>, StarError> {
    wind_mass_rate_with_hook::<P>(cfg, s, species, prev_ledd, rot, None)
}

/// [`wind_mass_rate_with`], evaluating [`crate::winds::WindScheme::Other`]
/// through `other_wind` when supplied.
///
/// # Errors
/// As [`wind_mass_rate_with`], plus any error from `other_wind`.
pub fn wind_mass_rate_with_hook<P: MathPolicy>(
    cfg: &StarConfig,
    s: &State,
    species: &Species,
    prev_ledd: Option<f64>,
    rot: Option<crate::winds::RotationalWindInputs>,
    other_wind: Option<&crate::hooks::OtherWindRule>,
) -> Result<Option<MassRate>, StarError> {
    let w = cfg.effective_winds();
    let nz = s.dm.len();
    if nz == 0 {
        return Ok(None);
    }
    // While rotation evolves MESA boosts the rate (`winds.f90:287-302`);
    // without its inputs the boost would be skipped silently.
    let rotating = cfg.rotation_run.is_some() && s.j_rot.is_some();
    if rotating && rot.is_none() {
        return Err(StarError::Model(
            "wind_mass_rate: rotation evolves, so the rotational boost \
             (winds.f90:412-476) needs v_div_v_crit_avg_surf and the \
             previous rate (wind_mass_rate_rotating)"
                .to_owned(),
        ));
    }
    check_wind_controls_supported(&w, s.dt)?;
    // The super-Eddington wind reads `prev_Ledd` (`winds.f90:649`); the
    // other inputs read it only through the boost controls, refused above.
    let prev_ledd = if w.super_eddington_scaling_factor > 0.0 {
        prev_ledd.ok_or_else(|| {
            StarError::Model(
                "wind_mass_rate: super_eddington_scaling_factor > 0 needs \
                 prev_Ledd (wind_mass_rate_ledd)"
                    .to_owned(),
            )
        })?
    } else {
        f64::INFINITY
    };
    let m: f64 = s.dm.iter().sum::<f64>() + s.inner.m;
    // MESA's photosphere is the outer face whenever tau_factor >= 1
    // (`get_phot_info`, `star/private/star_utils.f90:1149-1151`; a wind
    // below 1 is refused at the end): L is max(1, L(1)), Teff its black
    // body temperature at r(1) (`star_utils.f90:1103-1106`,
    // `atm/public/atm_lib.f90:90`). The wind gets `L_phot * Lsun`, with
    // `L_phot = L / Lsun` (`evolve.f90:427`, `star_utils.f90:1109-1110`),
    // and forms R1 from it and Teff (`winds.f90:81-84`).
    let r = P::exp(s.ln_r[0]);
    let l_face = s.lum[0].max(1.0);
    let teff = P::pow(l_face / (FOUR_PI * r * r * SIGMA_SB), 0.25);
    let l = (l_face / L_SUN) * L_SUN;
    let r1 = (l
        / (crate::consts::PI
            * crate::consts::A_RAD
            * crate::consts::C_LIGHT
            * teff
            * teff
            * teff
            * teff))
        .sqrt();
    let h1_idx = species.index("h1");
    let he4_idx = species.index("he4");
    let surface_h1 = h1_idx.map_or(0.0, |i| s.x.get(i, 0));
    let surface_he4 = he4_idx.map_or(0.0, |i| s.x.get(i, 0));
    let center_h1 = h1_idx.map_or(0.0, |i| s.x.get(i, nz - 1));
    let center_he4 = he4_idx.map_or(0.0, |i| s.x.get(i, nz - 1));
    let z_surf = if cfg.zbase >= 0.0 {
        cfg.zbase
    } else {
        (1.0 - (surface_h1 + surface_he4)).max(0.0)
    };
    let inputs = crate::winds::WindStarInputs {
        l_surf: l,
        m_surf: m,
        r_surf: r1,
        t_surf: teff,
        cgrav_surf: cfg.cgrav_surf(),
        surface_h1,
        surface_he4,
        z_surf,
        center_h1,
        center_he4,
        prev_ledd,
        starting_t_center: P::exp(s.ln_t[nz - 1]),
        dt: s.dt,
        star_mass_msun: m / M_SUN,
        he_core_mass_msun: 0.0,
        co_core_mass_msun: 0.0,
    };
    let res = crate::winds::eval_mdot_with_hook::<P>(&w, &inputs, other_wind)?;
    // The rotational boost (`winds.f90:287-302`), before the
    // super-Eddington override of `compute_delta_m`.
    let boosted = match rot.filter(|_| rotating) {
        Some(r) => {
            let (m, boost) = crate::winds::rotation_enhancement_with::<P>(
                &w, &inputs, &res, r,
            );
            if let Some(b) = boost {
                crate::diag::set("rot_mdot_boost", format!("{b:.6e}"));
            }
            m
        }
        None => res.mstar_dot,
    };
    // `compute_delta_m` (`adjust_mass.f90:41-48`).
    let mdot = crate::winds::super_eddington_override(
        boosted,
        res.super_eddington_mdot,
        w.max_wind,
    );
    if let Some(rc) = &cfg.receipts {
        if rc.claim_winds_record() {
            record_wind_receipts(cfg, mdot != 0.0);
        }
    }
    if mdot == 0.0 {
        return Ok(None);
    }
    if matches!(cfg.surface, crate::surface::Surface::TTau(t) if t.tau_factor < 1.0)
    {
        // MESA's wind reads the photosphere's `L` and `Teff`
        // (`get_phot_info`), inside the model below `tau_factor` 1; the
        // inputs above take the surface face's.
        return Err(StarError::Model(
            "a wind with tau_factor < 1 reads the photosphere inside the \
             model (star_utils.f90, get_phot_info), which the wind inputs \
             do not take yet"
                .to_owned(),
        ));
    }
    Ok(Some(MassRate {
        mdot,
        accreted_x: accreted_x(cfg, s, species, mdot)?,
        accreted_j: if cfg.use_accreted_material_j {
            cfg.accreted_material_j
        } else {
            0.0
        },
    }))
}

/// The composition of matter added at rate `mdot` (`g s^-1`), as MESA's
/// `adjust_mass` sets `xaccrete` (`adjust_mass.f90:378-394`): with
/// [`StarConfig::accretion`] and mass added, `get_xa_for_accretion`;
/// otherwise the surface composition of `s`, normalized (unused when mass
/// is removed).
///
/// # Errors
/// As [`crate::accretion::AccretionComposition::xa`].
fn accreted_x(
    cfg: &StarConfig,
    s: &State,
    species: &Species,
    mdot: f64,
) -> Result<Vec<f64>, StarError> {
    if let Some(acc) = cfg.accretion.as_ref().filter(|_| mdot > 0.0) {
        return acc.xa(species);
    }
    let n = s.x.n_species();
    let x: Vec<f64> = (0..n).map(|i| s.x.get(i, 0)).collect();
    let sum: f64 = x.iter().sum();
    Ok(x.iter().map(|v| v / sum).collect())
}

/// Builds a [`MassRate`] from a prescribed rate in `Msun yr^-1`, with the
/// accreted composition of [`accreted_x`]; `0.0` returns `None`.
///
/// # Errors
/// As [`accreted_x`].
pub(crate) fn mass_rate_from_msun_yr(
    cfg: &StarConfig,
    mass_change_msun_yr: f64,
    s: &State,
    species: &Species,
) -> Result<Option<MassRate>, StarError> {
    if mass_change_msun_yr == 0.0 {
        return Ok(None);
    }
    let mdot = mass_change_msun_yr * (M_SUN / YEAR);
    Ok(Some(MassRate {
        mdot,
        accreted_x: accreted_x(cfg, s, species, mdot)?,
        accreted_j: if cfg.use_accreted_material_j {
            cfg.accreted_material_j
        } else {
            0.0
        },
    }))
}

/// Records wind receipts once on step 1 for all active wind controls in
/// `cfg.effective_winds()` (`#2432` item 1).
fn record_wind_receipts(cfg: &StarConfig, emitted_rate: bool) {
    let Some(rc) = &cfg.receipts else {
        return;
    };
    use crate::receipts::ReceiptValue;
    use crate::winds::{DutchLowTScheme, WindScheme};
    let w = cfg.effective_winds();
    let at = "crates/spyres-next-star/src/run.rs:2256";
    let routine = "wind_mass_rate_with";
    let scheme_name = |s: WindScheme| match s {
        WindScheme::None => "",
        WindScheme::Reimers => "reimers",
        WindScheme::Blocker => "blocker",
        WindScheme::Vink => "vink",
        WindScheme::Nieuwenhuijzen => "nieuwenhuijzen",
        WindScheme::DeJager => "de jager",
        WindScheme::VanLoon => "van loon",
        WindScheme::Bjorklund => "bjorklund",
        WindScheme::Dutch => "dutch",
        WindScheme::Other => "other",
    };
    let lowt_name = |s: DutchLowTScheme| match s {
        DutchLowTScheme::DeJager => "de jager",
        DutchLowTScheme::VanLoon => "van loon",
        DutchLowTScheme::Nieuwenhuijzen => "nieuwenhuijzen",
        DutchLowTScheme::Unknown => "unknown",
    };
    // Off is a value too: an empty scheme or a zero rate that the case sets
    // was read here like any other.
    let record_scheme = |key: &str, s: WindScheme| {
        rc.take(
            key,
            ReceiptValue::Str(scheme_name(s).to_owned()),
            routine,
            at,
        );
    };
    record_scheme("cool_wind_rgb_scheme", w.cool_wind_rgb_scheme);
    record_scheme("cool_wind_agb_scheme", w.cool_wind_agb_scheme);
    record_scheme("hot_wind_scheme", w.hot_wind_scheme);
    let schemes = [
        w.cool_wind_rgb_scheme,
        w.cool_wind_agb_scheme,
        w.hot_wind_scheme,
    ];
    let scale_pairs = [
        (
            "reimers_scaling_factor",
            WindScheme::Reimers,
            w.reimers_scaling_factor,
        ),
        (
            "blocker_scaling_factor",
            WindScheme::Blocker,
            w.blocker_scaling_factor,
        ),
        (
            "vink_scaling_factor",
            WindScheme::Vink,
            w.vink_scaling_factor,
        ),
        (
            "de_jager_scaling_factor",
            WindScheme::DeJager,
            w.de_jager_scaling_factor,
        ),
        (
            "van_loon_scaling_factor",
            WindScheme::VanLoon,
            w.van_loon_scaling_factor,
        ),
        (
            "nieuwenhuijzen_scaling_factor",
            WindScheme::Nieuwenhuijzen,
            w.nieuwenhuijzen_scaling_factor,
        ),
        (
            "bjorklund_scaling_factor",
            WindScheme::Bjorklund,
            w.bjorklund_scaling_factor,
        ),
        (
            "dutch_scaling_factor",
            WindScheme::Dutch,
            w.dutch_scaling_factor,
        ),
    ];
    for (key, scheme, factor) in scale_pairs {
        if schemes.contains(&scheme) {
            rc.take(key, ReceiptValue::Float(factor), routine, at);
        }
    }
    if schemes.contains(&WindScheme::Dutch) {
        rc.take(
            "dutch_wind_lowt_scheme",
            ReceiptValue::Str(lowt_name(w.dutch_wind_lowt_scheme).to_owned()),
            routine,
            at,
        );
    }
    if w.cool_wind_rgb_scheme != w.cool_wind_agb_scheme {
        rc.take(
            "rgb_to_agb_wind_switch",
            ReceiptValue::Float(w.rgb_to_agb_wind_switch),
            routine,
            at,
        );
    }
    rc.take(
        "mass_change",
        ReceiptValue::Float(w.mass_change),
        routine,
        at,
    );
    rc.take(
        "super_eddington_scaling_factor",
        ReceiptValue::Float(w.super_eddington_scaling_factor),
        routine,
        at,
    );
    if w.super_eddington_scaling_factor > 0.0 {
        rc.take(
            "super_eddington_wind_ledd_factor",
            ReceiptValue::Float(w.super_eddington_wind_ledd_factor),
            routine,
            at,
        );
    }
    rc.take("min_wind", ReceiptValue::Float(w.min_wind), routine, at);
    rc.take("max_wind", ReceiptValue::Float(w.max_wind), routine, at);
    if !emitted_rate {
        rc.wait(
            "max_t_center_for_any_mass_loss",
            "Teff/central-T/Ledd wind gate",
            routine,
            at,
        );
        rc.wait(
            "max_t_center_for_full_mass_loss",
            "Teff/central-T/Ledd wind gate",
            routine,
            at,
        );
    } else {
        rc.take(
            "max_t_center_for_any_mass_loss",
            ReceiptValue::Float(w.max_t_center_for_any_mass_loss),
            routine,
            at,
        );
        rc.take(
            "max_t_center_for_full_mass_loss",
            ReceiptValue::Float(w.max_t_center_for_full_mass_loss),
            routine,
            at,
        );
    }
}

/// [`wind_mass_rate_with`] under [`Exact`], the engine's policy.
///
/// # Errors
/// As [`wind_mass_rate_with`].
pub fn wind_mass_rate(
    cfg: &StarConfig,
    s: &State,
    species: &Species,
) -> Result<Option<MassRate>, StarError> {
    wind_mass_rate_with::<Exact>(cfg, s, species, None, None)
}

/// [`wind_mass_rate`] with the start of the step's Eddington luminosity
/// `prev_ledd` (`erg s^-1`, [`prev_ledd`]), which the super-Eddington
/// wind reads (`winds.f90:637-658`).
///
/// # Errors
/// As [`wind_mass_rate_with`].
pub fn wind_mass_rate_ledd(
    cfg: &StarConfig,
    s: &State,
    species: &Species,
    prev_ledd: f64,
) -> Result<Option<MassRate>, StarError> {
    wind_mass_rate_with::<Exact>(cfg, s, species, Some(prev_ledd), None)
}

/// [`wind_mass_rate_with`] under [`Exact`] for a star whose rotation
/// evolves: `prev_ledd` as in [`wind_mass_rate_ledd`] when the
/// super-Eddington wind is on, and `rot` the inputs of the rotational
/// boost ([`crate::winds::rotation_enhancement_with`]).
///
/// # Errors
/// As [`wind_mass_rate_with`].
pub fn wind_mass_rate_rotating(
    cfg: &StarConfig,
    s: &State,
    species: &Species,
    prev_ledd: Option<f64>,
    rot: crate::winds::RotationalWindInputs,
) -> Result<Option<MassRate>, StarError> {
    wind_mass_rate_with::<Exact>(cfg, s, species, prev_ledd, Some(rot))
}

/// MESA's `v_div_v_crit_avg_surf` of state `s` with cell opacities `kap`
/// (cm^2 g^-1), as the start-of-step report stores it for the wind
/// (`set_surf_avg_rotation_info`, `hydro_rotation.f90:588-739`, from
/// `report.f90:211` in `set_start_of_step_info`, `evolve.f90:1774`): from
/// the surface face at the `T_tau` boundary's `tau_factor * tau_base`,
/// over `surf_avg_tau_min` to `surf_avg_tau` at their MESA defaults, with
/// MESA's `cgrav(1)`.
///
/// # Errors
/// A boundary other than `T_tau`, a run without rotation settings, and
/// the errors of [`crate::rotation_relax::relax_surface_averages`].
pub fn start_v_div_v_crit(
    cfg: &StarConfig,
    s: &State,
    kap: &[f64],
) -> Result<f64, StarError> {
    Ok(start_surf_avg_rotation(cfg, s, kap)?.v_div_v_crit)
}

fn start_surf_avg_rotation(
    cfg: &StarConfig,
    s: &State,
    kap: &[f64],
) -> Result<crate::rotation_surface::SurfAvgRotation, StarError> {
    start_surf_avg_rotation_with_info(cfg, s, kap).map(|(avg, _)| avg)
}

fn start_surf_avg_rotation_with_info(
    cfg: &StarConfig,
    s: &State,
    kap: &[f64],
) -> Result<
    (
        crate::rotation_surface::SurfAvgRotation,
        crate::rotation::RotationInfo,
    ),
    StarError,
> {
    let crate::surface::Surface::TTau(t) = &cfg.surface else {
        return Err(StarError::Model(format!(
            "v_div_v_crit_avg_surf (rotational wind boost) is formed for \
             the T_tau boundary only; this run has {}",
            cfg.surface.describe()
        )));
    };
    let Some((rot, _)) = cfg.rotation.as_ref() else {
        return Err(StarError::Model(
            "v_div_v_crit_avg_surf: the run has no rotation settings".into(),
        ));
    };
    let nz = s.n_zones();
    let win = cfg.surf_avg_window();
    if let Some(rc) = &cfg.receipts {
        rc.take(
            "surf_avg_tau_min",
            crate::receipts::ReceiptValue::Float(win.tau_min),
            "start_surf_avg_rotation",
            "crates/spyres-next-star/src/run.rs:2932",
        );
        rc.take(
            "surf_avg_tau",
            crate::receipts::ReceiptValue::Float(win.tau_max),
            "start_surf_avg_rotation",
            "crates/spyres-next-star/src/run.rs:2938",
        );
    }
    let (avg, info) = crate::rotation_relax::relax_surface_averages::<Exact>(
        s,
        kap.get(..nz).unwrap_or(kap),
        t.tau_surf(),
        spyres_next_micro::consts::STANDARD_CGRAV,
        &rot.controls,
        win,
    )
    .map_err(StarError::Model)?;
    Ok((avg, info))
}

/// MESA's `prev_Ledd` of state `s` with cell opacities `kap`
/// (`set_start_of_step_info`, `evolve.f90:1787`; `eval_Ledd`,
/// [`crate::winds::eval_ledd_with`]), from the surface face at the `T_tau`
/// boundary's `tau_factor * tau_base`, to `surf_avg_tau` at its MESA
/// default, with the constant `G` of the wind (MESA's `cgrav(1)`) and
/// `m_grav(1)` the star's mass. MESA forms it after the remesh of the
/// step; the engine forms it from the state the step starts from, before
/// its remesh.
///
/// # Errors
/// For another boundary than `T_tau` (whose `tau_base` the engine does not
/// take), or as [`crate::winds::eval_ledd_with`].
pub fn prev_ledd(
    cfg: &StarConfig,
    s: &State,
    kap: &[f64],
) -> Result<f64, StarError> {
    let crate::surface::Surface::TTau(t) = &cfg.surface else {
        return Err(StarError::Model(format!(
            "prev_Ledd (super-Eddington wind) is formed for the T_tau \
             boundary only; this run has {}",
            cfg.surface.describe()
        )));
    };
    let nz = s.n_zones();
    let r: Vec<f64> = s.ln_r.iter().take(nz).map(|&v| Exact::exp(v)).collect();
    let m = s.dm.iter().sum::<f64>() + s.inner.m;
    if let Some(rc) = &cfg.receipts {
        rc.take(
            "surf_avg_tau",
            crate::receipts::ReceiptValue::Float(cfg.surf_avg_tau),
            "prev_ledd",
            "crates/spyres-next-star/src/run.rs:2985",
        );
    }
    crate::winds::eval_ledd_with::<Exact>(
        &s.dm,
        kap.get(..nz).unwrap_or(kap),
        &r,
        s.inner.r,
        m,
        // MESA's `cgrav(1)` ([`crate::cgrav`]).
        cfg.cgrav_surf(),
        t.tau_surf(),
        cfg.surf_avg_tau,
    )
}

impl StarConfig {
    /// The surface gravitational constant `cgrav(1)` (cm^3 g^-1 s^-2), or
    /// [`crate::consts::G`] when no profile is held.
    pub(crate) fn cgrav_surf(&self) -> f64 {
        self.cgrav
            .as_ref()
            .and_then(|c| c.held().first().copied())
            .unwrap_or(crate::consts::G)
    }
}

/// The history row of the start state and, when the energy check is on,
/// the start state with its fresh evaluation for the check of the first
/// step ([`Micro::energy_balance_kept`]).
///
/// The fresh evaluation of the last accepted state is shared by its
/// history row and, when the energy check is on, kept with a copy of that
/// state for the check of the next step. The check reuses it only when the
/// next step starts from exactly that state (compared field by field, not
/// by zone count), so anything that changes the state between steps, such
/// as a remesh that keeps the number of zones, makes the check evaluate
/// its start afresh (`#2225`).
#[allow(clippy::type_complexity)]
fn start_rows(
    micro: &Micro,
    start: &State,
    cfg: &StarConfig,
) -> Result<(Vec<HistoryRow>, Option<(State, (Derived, NetOut))>), StarError> {
    let start_eval = micro.evaluate(start)?;
    // MESA sets `cgrav` when it sets the variables of the loaded model,
    // before the first step's remesh reads it (`hydro_vars.f90:525`).
    if let Some(c) = &cfg.cgrav {
        c.profile(start, &start_eval.0.eos.ln_p.val)
            .map_err(StarError::Model)?;
    }
    let mut row = micro
        .history_row(
            start,
            start.dt,
            &start_eval,
            cfg.conv,
            (0, 0),
            (true, true),
        )?
        .0;
    let report = crate::report::Report::new(
        start,
        &micro.net.species,
        &start_eval.1.eps_cats,
        cfg.report,
    )
    .with_cgrav_surf(cfg.cgrav_surf());
    row.fe_core_mass = report.fe_core_mass()?;
    row.he_core_mass = report.he_core_mass()?;
    row.fe_core_infall = report.fe_core_infall()? * 1e-5;
    fill_output_only_row_fields(
        &mut row,
        start,
        &micro.net.species,
        &start_eval,
        &report,
        cfg,
        &micro.cgrav_held(),
    )?;
    if cfg.energy_check {
        let carried_err =
            cfg.continued.unwrap_or_default().cumulative_energy_error;
        if let Some(e0) =
            row.total_energy.filter(|&v| v.is_finite() && v != 0.0)
        {
            row.rel_run_e_err = Some(carried_err / e0);
        }
    }
    let history = vec![row];
    Ok((
        history,
        cfg.energy_check.then(|| (start.clone(), start_eval)),
    ))
}

/// A step's start and end face velocities (cm s^-1).
type VelocityPair<'a> = (&'a [f64], &'a [f64]);

/// The start and end face velocities of a step, when the end state has
/// them; an error when only one side has them or their sizes differ.
fn kinetic_pair<'a>(
    prev: &'a State,
    cur: &'a State,
) -> Result<Option<VelocityPair<'a>>, StarError> {
    match (prev.vel.as_deref(), cur.vel.as_deref()) {
        (None, None) => Ok(None),
        (Some(v0), Some(v)) if v0.len() == v.len() => Ok(Some((v0, v))),
        _ => Err(StarError::Model(
            "the energy check needs face velocities on both sides of the \
             step, on one mesh"
                .into(),
        )),
    }
}

/// The start and end cell velocities (`u_flag`, cm s^-1) of a step, when
/// the end state has them; an error when only one side has them or their
/// sizes differ.
fn cell_velocity_pair<'a>(
    prev: &'a State,
    cur: &'a State,
) -> Result<Option<VelocityPair<'a>>, StarError> {
    match (prev.u.as_deref(), cur.u.as_deref()) {
        (None, None) => Ok(None),
        (Some(u0), Some(u)) if u0.len() == u.len() => Ok(Some((u0, u))),
        _ => Err(StarError::Model(
            "the energy check needs cell velocities on both sides of the \
             step, on one mesh"
                .into(),
        )),
    }
}

/// Kinetic energy (erg) of cells of mass `dm` (g) at the cell velocities
/// `u` (cm s^-1), `sum dm u^2 / 2` (`cell_specific_KE`,
/// `star_utils.f90:2184-2200`).
fn cell_kinetic_energy(dm: &[f64], u: &[f64]) -> f64 {
    dm.iter().zip(u).map(|(m, u)| 0.5 * m * u * u).sum()
}

/// The change of cell `k`'s specific kinetic energy over `dt` (erg g^-1
/// s^-1) from the start and end face velocities, as the energy row forms
/// it ([`crate::velocity::kinetic_rate`]; the inner face of the last
/// cell is the centre, at rest).
fn cell_kinetic_rate(v0: &[f64], v: &[f64], k: usize, dt: f64) -> f64 {
    let p = spyres_next_num::Plain::<Exact>::new;
    let inner = |w: &[f64]| w.get(k + 1).copied().unwrap_or(0.0);
    crate::velocity::kinetic_rate(
        (p(v[k]), v0[k]),
        (p(inner(v)), inner(v0)),
        dt,
    )
    .val()
}

/// The energy check of a step across a remesh: `prev` is on another mesh,
/// so neither balance is measured (`NaN`); the surface luminosity as
/// usual.
fn not_measured(cur: &State) -> (f64, f64, f64) {
    (f64::NAN, f64::NAN, cur.lum[0])
}

/// The accepted try's split burn as MESA's books take it
/// ([`Micro::split_heat`]): `None` without `op_split_burn` or when the try
/// burned no cell. `key` is the step's start age and step (s).
///
/// # Errors
/// When the record is not of the accepted step on `state`'s mesh, or on an
/// EOS failure.
fn accepted_split(
    op_split: Option<&crate::opsplit::SharedOpSplit>,
    micro: &Micro,
    state: &State,
    key: (f64, f64),
) -> Result<Option<SplitHeat>, StarError> {
    let Some(o) = op_split else {
        return Ok(None);
    };
    let r = o.record().map_err(|e| StarError::Model(e.to_string()))?;
    if r.cells.len() != state.n_zones() || r.key != Some(key) {
        return Err(StarError::Model(format!(
            "the split burn's record is not of the step accepted at model {}",
            state.model_number
        )));
    }
    micro.split_heat(&r, state.model_number)
}

/// The row microphysics of the engine's accepted state
/// ([`crate::rowmicro`]) and, with the energy check, the step's balance
/// from them, both into `rec`; `prev` is the step's start state when it is
/// on the same mesh, `kept` the last state with its row microphysics.
#[allow(clippy::too_many_arguments)]
fn measure(
    micro: &Micro,
    cfg: &StarConfig,
    engine: &StarEngine,
    kept: Option<&(State, (Derived, NetOut))>,
    start: Start<'_>,
    step: u64,
    rec: &mut StepRecord,
    scheme: Option<&crate::physics::Bdf2Record>,
    eps_mdot: Option<&crate::physics::EpsMdotStepData>,
    split: Option<&SplitHeat>,
    burn_eps: Option<&[f64]>,
) -> Result<Measured, StarError> {
    let t = Instant::now();
    let (eval, shift, exact) = row_micro(
        micro,
        cfg.row_micro,
        engine.state(),
        engine.derived(),
        engine.physics_scratch().network(),
        step,
    )?;
    rec.row = (t.elapsed().as_secs_f64(), shift);
    if !cfg.energy_check {
        return Ok((eval, exact));
    }
    let (map, trial) = (
        engine.products().mass_map.as_ref(),
        cfg.row_micro == RowMicro::Fresh,
    );
    let cur = engine.state();
    rec.total_energy = cur
        .dm
        .iter()
        .zip(&eval.0.eos.e.val)
        .map(|(dm, e)| dm * e)
        .sum::<f64>()
        + crate::physics::grav_energy_cgrav(
            &cur.dm,
            &cur.ln_r,
            cur.inner.m,
            &micro.cgrav_held(),
        );
    if let Some(v) = cur.vel.as_deref() {
        rec.total_energy += crate::velocity::kinetic_energy(&cur.dm, v);
    }
    if let Some(u) = cur.u.as_deref() {
        rec.total_energy += cell_kinetic_energy(&cur.dm, u);
    }
    let bdf = scheme.and_then(|r| r.terms.as_ref());
    let mut ledger = None;
    rec.energy = Some(match (start, engine.remeshed_start()) {
        (Start::Same(prev), _) => micro.energy_balance_kept_eps(
            kept,
            Some(prev),
            cur,
            &eval,
            map,
            rec.dt,
            trial,
            bdf,
            eps_mdot,
            split,
            burn_eps,
            &mut ledger,
        )?,
        // The step began from the remapped state: its balance starts
        // there, with the microphysics the engine held for it.
        // Under the fresh row the start is evaluated afresh too; otherwise
        // the engine's held data, as the solver took them.
        (Start::Remeshed { old, record }, Some((s1, d1))) => {
            let d1 = if trial {
                micro.evaluate(s1)?.0
            } else {
                at_state(s1, d1)
            };
            if let Some(r) = record {
                rec.remap = remap_balance(micro, old, &r, s1, &d1.eos.e.val)?;
            }
            micro.energy_balance_with_eps(
                s1,
                &d1,
                cur,
                &eval,
                map,
                rec.dt,
                trial,
                bdf,
                eps_mdot,
                split,
                burn_eps,
                &mut ledger,
            )?
        }
        (Start::Remeshed { .. }, None) => not_measured(cur),
    });
    rec.ledger = ledger;
    Ok((eval, exact))
}

/// The row microphysics [`measure`] formed and which zones hold exact
/// evaluations (`None`: all).
type Measured = ((Derived, NetOut), Option<Vec<bool>>);

/// Where the step that [`measure`] balances began.
enum Start<'a> {
    /// The previous accepted state, on the same mesh.
    Same(&'a State),
    /// A remesh of the previous accepted state `old`, with the remesher's
    /// record of it.
    Remeshed {
        old: &'a State,
        record: Option<RemapRecord>,
    },
}

/// `d` with its EOS energy carried to `state`'s `ln rho`, `ln T` to first
/// order in zones a cache kept (at [`Derived::kept_inputs`]), as the
/// structure equations take the start-of-step energy.
fn at_state(state: &State, d: &Derived) -> Derived {
    let mut out = Derived {
        eos: d.eos.clone(),
        ..Derived::default()
    };
    let e = &mut out.eos.e;
    for (k, kept) in d.kept_inputs.iter().enumerate().take(state.n_zones()) {
        if kept[0].is_finite() && kept[1].is_finite() {
            e.val[k] += e.d_ln_rho[k] * (state.ln_rho[k] - kept[0])
                + e.d_ln_t[k] * (state.ln_t[k] - kept[1]);
        }
    }
    out
}

/// What a remap changed, over the cells it changed (kept cells are the
/// same bits on both sides and are left out, so they cancel exactly).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RemapBalance {
    /// Internal energy after minus before (erg): `sum dm e` over the new
    /// split and merged cells (their `e` as the engine evaluated them)
    /// minus over the old cells they replace (`e` evaluated afresh for
    /// this balance, independently of the plan).
    pub d_e_int: f64,
    /// The plan's energy target minus the fresh `e` over the replaced old
    /// cells, `sum dm (e_plan - e_fresh)` (erg): what a wrong target
    /// contributes to [`RemapBalance::d_e_int`]; the rest is the energy
    /// solve's residual.
    pub d_e_target: f64,
    /// Gravitational energy after minus before (erg), in the form of the
    /// hydrostatic rows ([`crate::physics::grav_energy`]).
    pub d_e_grav: f64,
    /// Kinetic energy after minus before (erg), over the whole star, with
    /// face velocities (MESA's `do_v` keeps it to `1e-7`,
    /// [`crate::velocity::remap`]); `0` without.
    pub d_e_kin: f64,
    /// Mass after minus before, over the star's mass.
    pub d_mass: f64,
    /// Largest change of a species' mass over the star's mass.
    pub d_species: f64,
    /// The remap's potential-energy correction of the energy targets
    /// (erg, [`crate::remesh::RemapRecord::pe_shift`]).
    pub pe_shift: f64,
    /// New cells whose correction the cap limited.
    pub pe_clamped: usize,
    /// Internal energy of the split and merged new cells, `sum dm e`
    /// (erg): the scale of the remap's energy changes.
    pub e_changed: f64,
}

/// [`RemapBalance`] of a remap of `old` into `new` by `r`, with `e_new` the
/// specific energy of each new cell (erg g^-1). The old cells the remap
/// replaced are evaluated afresh, independently of the plan's inputs, so
/// a wrong energy target shows (`#2225`).
///
/// # Errors
/// On a provider failure.
fn remap_balance(
    micro: &Micro,
    old: &State,
    r: &RemapRecord,
    new: &State,
    e_new: &[f64],
) -> Result<Option<RemapBalance>, StarError> {
    let (no, nn, ns) = (old.n_zones(), new.n_zones(), old.x.n_species());
    if r.old_e.len() != no || r.moved.len() != nn || e_new.len() != nn {
        return Ok(None);
    }
    let mut kept = vec![false; no];
    for k in r.moved.iter().flatten() {
        kept[*k] = true;
    }
    let replaced: Vec<usize> = (0..no).filter(|&k| !kept[k]).collect();
    let old_e = if replaced.is_empty() {
        Vec::new()
    } else {
        micro
            .evaluate_batch(
                &crate::rowmicro::subset(&micro.net.species, old, &replaced),
                old.model_number,
            )?
            .0
            .eos
            .e
            .val
    };
    let (mut de, mut dm) = (0.0, 0.0);
    let mut dx = vec![0.0; ns];
    for i in (0..nn).filter(|&i| r.moved[i].is_none()) {
        de += new.dm[i] * e_new[i];
        dm += new.dm[i];
        for (s, v) in dx.iter_mut().enumerate() {
            *v += new.dm[i] * new.x.get(s, i);
        }
    }
    let mut target = 0.0;
    for (j, &k) in replaced.iter().enumerate() {
        de -= old.dm[k] * old_e[j];
        target += old.dm[k] * (r.old_e[k] - old_e[j]);
        dm -= old.dm[k];
        for (s, v) in dx.iter_mut().enumerate() {
            *v -= old.dm[k] * old.x.get(s, k);
        }
    }
    let mass: f64 = old.dm.iter().sum();
    let e_changed: f64 = (0..nn)
        .filter(|&i| r.moved[i].is_none())
        .map(|i| new.dm[i] * e_new[i])
        .sum();
    Ok(Some(RemapBalance {
        e_changed,
        d_e_int: de,
        d_e_target: target,
        d_e_grav: remap_grav_change(old, r, new),
        d_e_kin: match (old.vel.as_deref(), new.vel.as_deref()) {
            (Some(v0), Some(v)) => {
                crate::velocity::kinetic_energy(&new.dm, v)
                    - crate::velocity::kinetic_energy(&old.dm, v0)
            }
            _ => 0.0,
        },
        d_mass: dm / mass,
        d_species: dx.iter().fold(0.0_f64, |a, v| a.max(v.abs())) / mass,
        pe_shift: r.pe_shift,
        pe_clamped: r.pe_clamped,
    }))
}

/// Change of `sum dm pe` over a remap (erg, [`crate::physics::grav_energy`]),
/// summed cell by cell: each kept cell against the old cell it copies, the
/// split and merged cells against the old cells they replace. The same
/// number as the difference of the two stars' totals, without the
/// cancellation of two sums of `1e49` erg, whose round-off (`1e33` erg)
/// hides the change of a remap near the surface.
fn remap_grav_change(old: &State, r: &RemapRecord, new: &State) -> f64 {
    let (pe_o, pe_n) = (
        crate::physics::cell_specific_pe_cgrav(
            &old.dm,
            &old.ln_r,
            (old.inner.m, old.inner.r),
            &r.cgrav_old,
        ),
        crate::physics::cell_specific_pe_cgrav(
            &new.dm,
            &new.ln_r,
            (new.inner.m, new.inner.r),
            &r.cgrav_new,
        ),
    );
    let mut kept = vec![false; old.n_zones()];
    let mut d = 0.0;
    for (i, k) in r.moved.iter().enumerate() {
        match k {
            Some(k) => {
                kept[*k] = true;
                d += new.dm[i] * pe_n[i] - old.dm[*k] * pe_o[*k];
            }
            None => d += new.dm[i] * pe_n[i],
        }
    }
    for k in (0..old.n_zones()).filter(|&k| !kept[k]) {
        d -= old.dm[k] * pe_o[k];
    }
    d
}

/// Hands `eval`, the row microphysics of `state`, to the next remesh
/// plan ([`crate::remesh::StarMesh::plan_inputs`]).
/// `exact` marks the zones whose values are exact evaluations (`None`:
/// all); the plan evaluates the others itself, so its mesh and energy
/// targets do not depend on how the row was formed (`#2225`).
fn hand_to_plan(
    slot: &PlanSlot,
    state: &State,
    eval: &(Derived, NetOut),
    exact: Option<&[bool]>,
) {
    let (d, net) = eval;
    let inputs = PlanInputs {
        exact: exact
            .map_or_else(|| vec![true; state.n_zones()], <[bool]>::to_vec),
        ln_rho: state.ln_rho.clone(),
        ln_t: state.ln_t.clone(),
        x: state.x.clone(),
        ln_p: d.eos.ln_p.val.clone(),
        e: d.eos.e.val.clone(),
        eps_nuc: net.eps_nuc.val.clone(),
        eps_cats: net.eps_cats.clone(),
        kap: d.kap.kap.val.clone(),
    };
    if let Ok(mut g) = slot.lock() {
        *g = Some(inputs);
    }
}

/// Lab diagnostic: every source's ratio and the proposed growth
/// `growth = next_dt / dt` (only when the diagnostics are on).
fn record_ratios(
    assessment: &spyres_next_engine::budget::Assessment,
    growth: f64,
) {
    if crate::diag::enabled() {
        let r: Vec<String> = spyres_next_engine::budget::ErrorSource::ALL
            .iter()
            .zip(assessment.ratios.iter())
            .filter(|(_, v)| **v != 0.0)
            .map(|(s, v)| format!("{s:?}={v:.3e}"))
            .collect();
        crate::diag::set(
            "ratios",
            format!("{} next/dt={growth:.4}", r.join(" ")),
        );
    }
}

/// The stop conditions of a run: the case's ([`StarConfig::stops`]),
/// `log_l_upper_limit`, the central h1 limit `xc_stop`
/// (`xa_central_lower_limit(1)` for `h1`, off at zero), and
/// `fe_core_infall_limit` at MESA's default when the case leaves it, in
/// MESA's order, with the case's
/// `hard_limit_for_rel_error_in_energy_conservation` as its energy gate.
///
/// # Errors
/// When a condition is given twice, or the tolerances let a condition
/// ask for a redo that a try cannot measure.
fn run_stops(
    cfg: &StarConfig,
    species: &Species,
    xc_stop: f64,
) -> Result<crate::stops::Stops, StarError> {
    let mut stops = cfg.stops.clone();
    // A central limit of a species outside the network is skipped, as
    // MESA skips it (`do_one_utils.f90:1261`).
    let _skipped = stops.resolve(|n| species.index(n));
    let model = |e: crate::stops::StopError| StarError::Model(e.0);
    if cfg.log_l_upper_limit.is_finite() {
        stops
            .push("log_l_upper_limit", cfg.log_l_upper_limit)
            .map_err(model)?;
    }
    if stops
        .conditions()
        .iter()
        .any(|c| c.name.starts_with("xa_central_lower_limit(1)"))
        && xc_stop > 0.0
    {
        return Err(StarError::Model(
            "xa_central_lower_limit(1) given twice".to_owned(),
        ));
    }
    stops.push_central(true, 1, "h1", Some(species.h1), xc_stop);
    // `fe_core_infall_limit` is on at MESA's default `3d7` cm s^-1
    // (`controls.defaults:1803`) when the case leaves it; it can hold only
    // with velocities and an iron core.
    if !stops
        .conditions()
        .iter()
        .any(|c| c.quantity == crate::stops::Quantity::FeCoreInfall)
    {
        stops.push("fe_core_infall_limit", 3e7).map_err(model)?;
    }
    stops.hard_limit_rel_e_err = cfg
        .mesa_controls
        .hard_limit_for_rel_error_in_energy_conservation;
    if !cfg.energy_check
        && stops
            .conditions()
            .iter()
            .any(|c| c.quantity == crate::stops::Quantity::RelRunEErr)
    {
        return Err(StarError::Model(
            "max_abs_rel_run_e_err needs the energy check".to_owned(),
        ));
    }
    let lacking = stops.redo_without_state();
    if !lacking.is_empty() {
        return Err(StarError::Model(format!(
            "when_to_stop tolerances let {} ask for a redo, which a try \
             cannot measure",
            lacking.join(", ")
        )));
    }
    if let Some(rc) = &cfg.receipts {
        use crate::receipts::ReceiptValue;
        let at = "crates/spyres-next-star/src/run.rs:3125";
        for name in [
            "stop_at_phase_c_burn",
            "stop_at_phase_ne_burn",
            "stop_at_phase_o_burn",
            "stop_at_phase_tp_agb",
            "stop_near_zams",
        ] {
            let on = stops.conditions().iter().any(|c| c.name == name);
            rc.take(name, ReceiptValue::Bool(on), "stop_table", at);
        }
    }
    Ok(stops)
}

/// Resets `cum_e_err` to `new_val` at the start of a step while `age_s / YEAR`
/// is strictly below `age_limit_yr` (`run_star_support.f90:636-640`).
fn maybe_reset_cum_e_err(
    rule: Option<(f64, f64)>,
    age_s: f64,
    cum_e_err: &mut f64,
) {
    if let Some((age_limit_yr, new_val)) = rule {
        if age_s / YEAR < age_limit_yr {
            *cum_e_err = new_val;
        }
    }
}

/// The stop conditions on the accepted `state` (species `species`) with
/// the step's nuclear heating per cell and its row's category powers
/// `(eps, eps_cats)` ([`step_eps_nuc`]) and step record `rec`, whose energy
/// balance adds to `cum_e_err`, MESA's `cumulative_energy_error` of its
/// default `absolute_cumulative_energy_err` (erg, `evolve.f90:1356-1361`):
/// the step's error is the energy check's total-energy balance times the
/// step.
fn accepted_verdict(
    stops: &crate::stops::Stops,
    cfg: &StarConfig,
    (state, species, phot): (
        &State,
        &Species,
        Option<&crate::photosphere::PhotTeff>,
    ),
    (eps, eps_cats, ln_p_surf): (&[f64], &[f64], f64),
    (burn_he_conv, first_model): (Option<bool>, bool),
    rec: &StepRecord,
    cum_e_err: &mut f64,
) -> Result<crate::stops::Verdict, crate::stops::StopError> {
    let rel_run_e_err = if cfg.energy_check {
        if let Some((_, conservative, _)) = rec.energy {
            *cum_e_err += (conservative * rec.dt).abs();
        }
        let rel = (*cum_e_err / rec.total_energy).abs();
        if rel.is_finite() {
            Ok(rel)
        } else {
            Err(format!(
                "energy balance not measured at model {}",
                rec.model
            ))
        }
    } else {
        Err("needs the energy check".to_owned())
    };
    // `abs(error_in_energy_conservation/total_energy_end)` of the step
    // (`do_one_utils.f90:1102`), for the energy gate of
    // `fe_core_infall_limit`.
    let rel_step_e_err = match (cfg.energy_check, rec.energy) {
        (true, Some((_, conservative, _))) => {
            let rel = (conservative * rec.dt / rec.total_energy).abs();
            if rel.is_finite() {
                Ok(rel)
            } else {
                Err(format!(
                    "energy balance not measured at model {}",
                    rec.model
                ))
            }
        }
        (true, None) => Err(format!(
            "energy balance not measured at model {}",
            rec.model
        )),
        (false, _) => Err("needs the energy check".to_owned()),
    };
    let m = crate::stops::StateMeasure::accepted(
        state,
        species,
        cfg.report,
        (eps, eps_cats, ln_p_surf),
        (rel_run_e_err, rel_step_e_err),
    )
    .with_phot(phot)
    .with_burn_he_conv(burn_he_conv)
    .with_first_model(first_model)
    .with_cgrav_surf(cfg.cgrav_surf());
    stops.check(&m, crate::stops::Phase::Accepted)
}

fn apply_mass_rate_with(
    rot_mstar_dot: Option<&Arc<AtomicU64>>,
    rate: Option<MassRate>,
    set_engine: impl FnOnce(
        Option<MassRate>,
    ) -> Result<(), spyres_next_engine::EngineError>,
) -> Result<(), spyres_next_engine::EngineError> {
    let mdot = rate.as_ref().map_or(0.0, |r| r.mdot);
    if let Some(slot) = rot_mstar_dot {
        slot.store(mdot.to_bits(), Ordering::Release);
    }
    set_engine(rate)
}

fn apply_mass_rate(
    engine: &mut StarEngine,
    rot_mstar_dot: Option<&Arc<AtomicU64>>,
    rate: Option<MassRate>,
) -> Result<(), spyres_next_engine::EngineError> {
    apply_mass_rate_with(rot_mstar_dot, rate, |r| engine.set_mass_rate(r))
}

#[allow(clippy::too_many_arguments)]
fn eval_implicit_mdot_with_adjust(
    cfg: &StarConfig,
    trial: &State,
    species: &Species,
    ledd: Option<f64>,
    rot_in: Option<crate::winds::RotationalWindInputs>,
    other_wind: Option<&crate::hooks::OtherWindRule>,
    other_adjust_mdot: Option<&crate::hooks::OtherAdjustMdotRule>,
    acc_j_in: f64,
) -> Result<(f64, f64), StarError> {
    let r = wind_mass_rate_with_hook::<Exact>(
        cfg, trial, species, ledd, rot_in, other_wind,
    )?;
    let wind_mdot = r.map_or(0.0, |m| m.mdot);
    if let Some(adj_rule) = other_adjust_mdot {
        let mstar_g: f64 = trial.dm.iter().sum::<f64>() + trial.inner.m;
        let r_surf_cm = Exact::exp(trial.ln_r[0]);
        let view = crate::hooks::OtherAdjustMdotView {
            mstar_g,
            photosphere_r_rsun: r_surf_cm / R_SUN,
            cgrav: spyres_next_micro::consts::STANDARD_CGRAV,
            mstar_dot: wind_mdot,
            accreted_material_j: acc_j_in,
            state: trial,
        };
        let out = adj_rule(&view).map_err(StarError::Model)?;
        if !out.mstar_dot.is_finite() || !out.accreted_material_j.is_finite() {
            return Err(StarError::Model(format!(
                "other_adjust_mdot returned non-finite value \
                 (mstar_dot={}, accreted_material_j={})",
                out.mstar_dot, out.accreted_material_j
            )));
        }
        let acc_j = if cfg.use_accreted_material_j {
            out.accreted_material_j
        } else {
            0.0
        };
        return Ok((out.mstar_dot, acc_j));
    }
    let acc_j = if cfg.use_accreted_material_j {
        acc_j_in
    } else {
        0.0
    };
    Ok((wind_mdot, acc_j))
}

struct MdotRedoCtx<'a> {
    cfg: &'a StarConfig,
    micro: &'a Micro,
    other_wind: Option<&'a crate::hooks::OtherWindRule>,
    other_adjust_mdot: Option<&'a crate::hooks::OtherAdjustMdotRule>,
    rot_mstar_dot: Option<&'a Arc<AtomicU64>>,
    rotating: bool,
    mstar_dot_old: f64,
    initial_rate: Option<MassRate>,
    cur_mdot: f64,
    cur_accreted_j: f64,
    ledd: Option<f64>,
    loop_state: crate::winds::MdotRedoLoop,
    was_in_limit_prev: bool,
    generations: u32,
}

impl MdotRedoCtx<'_> {
    fn first_try_rate(
        &self,
        state: &State,
        species: &Species,
    ) -> Result<Option<MassRate>, spyres_next_engine::EngineError> {
        if !self.loop_state.ignored_first_step() {
            return Ok(self.initial_rate.clone());
        }
        let first_mdot = self.loop_state.first_try_mdot();
        if first_mdot == 0.0 {
            return Ok(None);
        }
        let acc_x =
            accreted_x(self.cfg, state, species, first_mdot).map_err(|e| {
                spyres_next_engine::EngineError::Component {
                    component: "mdot_redo",
                    message: e.to_string(),
                }
            })?;
        let acc_j = self.initial_rate.as_ref().map_or(0.0, |r| r.accreted_j);
        Ok(Some(MassRate {
            mdot: first_mdot,
            accreted_x: acc_x,
            accreted_j: acc_j,
        }))
    }

    fn reset_for_retry(
        &mut self,
        state: &State,
        species: &Species,
    ) -> Result<Option<MassRate>, spyres_next_engine::EngineError> {
        let initial_mdot = self.initial_rate.as_ref().map_or(0.0, |r| r.mdot);
        self.loop_state = crate::winds::MdotRedoLoop::new(
            self.cfg.implicit_mdot,
            initial_mdot,
            self.mstar_dot_old,
            self.was_in_limit_prev,
            self.generations,
        );
        self.cur_mdot = self.loop_state.first_try_mdot();
        self.cur_accreted_j =
            self.initial_rate.as_ref().map_or(0.0, |r| r.accreted_j);
        self.first_try_rate(state, species)
    }

    fn max_redos(&self) -> u32 {
        let n = u32::try_from(self.cfg.implicit_mdot.max_mdot_redo_cnt.max(0))
            .unwrap_or(0);
        let iw = u32::try_from(
            self.cfg.implicit_mdot.max_tries_for_implicit_wind.max(0),
        )
        .unwrap_or(0);
        REDO_LIMIT.max(n.saturating_add(iw).saturating_add(10))
    }
}

/// [`Engine::step`] with the stop conditions tested on the try the
/// controller would accept, as MESA's `do_check_limits` is
/// (`star/job/run_star_support.f90:210-213`): a redo of
/// `compare_to_target` (`do_one_utils.f90:1427-1446`) rolls the try back
/// with half its step, a rejection by a hook rather than a failed solve.
/// With `cap` (s), the step is at most `cap`
/// ([`crate::stops::Stops::age_cap`]). With `hooks` that redo
/// ([`crate::hooks::StarHooks::redoes`]), a try the stop conditions let
/// through goes to [`crate::hooks::StarHooks::check_try`], as upstream's
/// `extras_check_model` follows `star_check_model`
/// (`run_star_support.f90:210-212`), and a redo runs the same step again
/// with no trace of the abandoned try ([`Engine::repeat_try`]), up to
/// MESA's `redo_limit` ([`REDO_LIMIT`]). Upstream asks before the step
/// limits judge the try (`run_star_support.f90:213`) and here after; since
/// the redo leaves no trace, a case that redoes each step once sees the
/// same steps either way.
///
/// # Errors
/// As [`Engine::step`], when measuring a stop condition fails, and when a
/// hook fails or redoes a step more than [`REDO_LIMIT`] times.
/// Runs one step while calling `hooks.adjust_try` on the restored pre-step
/// state before **every** try (including retries with halved `dt`), matching
/// MESA's `adjust_model` inside `step_loop` (`relax.f90:4066-4086`), while
/// running `remesh` on the **first try only** (`evolve.f90:376, 2176-2260`).
fn step_with_adjust_try<'h>(
    engine: &mut StarEngine,
    hooks: &mut (dyn crate::hooks::StarHooks + 'h),
    hold_plan: &std::sync::atomic::AtomicBool,
    min_dt: f64,
    max_retries: Option<u64>,
) -> Result<StepOutcome, spyres_next_engine::EngineError> {
    use spyres_next_engine::engine::{Prepared, TryResult, TryVerdict};
    struct ResetHold<'a>(&'a std::sync::atomic::AtomicBool);
    impl Drop for ResetHold<'_> {
        fn drop(&mut self) {
            self.0.store(false, Ordering::Relaxed);
        }
    }
    let _reset = ResetHold(hold_plan);
    hold_plan.store(false, Ordering::Relaxed);
    // Remesh once on the unadjusted pre-step state (`evolve.f90:376`).
    match engine.prepare_step()? {
        Prepared::Ready(_) => {}
        Prepared::Terminated { reason } => {
            return Ok(StepOutcome::Terminated { reason });
        }
    }
    let base_snap = engine.snapshot();
    let next_model = base_snap.state.model_number + 1;
    let mut dt_try = base_snap.state.dt;
    let mut retries = 0_u64;
    // Retries reuse this mesh (`evolve.f90:2176-2260`).
    hold_plan.store(true, Ordering::Relaxed);
    loop {
        let mut snap = base_snap.clone();
        snap.state.dt = dt_try;
        let _ = hooks
            .adjust_try(&mut snap.state, dt_try, next_model)
            .map_err(|message| spyres_next_engine::EngineError::Component {
                component: "case hooks",
                message,
            })?;
        engine.restore(&snap)?;
        let mut plan = match engine.prepare_step()? {
            Prepared::Ready(plan) => plan,
            Prepared::Terminated { reason } => {
                return Ok(StepOutcome::Terminated { reason });
            }
        };
        let (dt, cause) = match engine.try_step(&mut plan)? {
            TryResult::Finished(terms) => {
                match engine.assess_try(&mut plan, &terms)? {
                    TryVerdict::Accept(acceptance) => {
                        return engine.commit(plan, acceptance);
                    }
                    TryVerdict::Retry { dt, cause } => (dt, cause),
                }
            }
            TryResult::Retry { dt, cause } => (dt, cause),
        };
        if dt_try <= min_dt {
            return Err(spyres_next_engine::EngineError::TimeStepTooSmall {
                dt: dt_try,
                min_dt,
                last_cause: Some(cause),
            });
        }
        retries += 1;
        if let Some(max) = max_retries {
            if retries > max {
                return Err(spyres_next_engine::EngineError::TooManyTries {
                    tries: u32::try_from(max).unwrap_or(u32::MAX),
                    dt,
                    last_cause: Some(cause),
                });
            }
        }
        dt_try = dt;
    }
}

#[allow(clippy::too_many_arguments)]
fn step_checked<'h>(
    engine: &mut StarEngine,
    stops: &crate::stops::Stops,
    (species, phot, cgrav_surf): (
        &Species,
        Option<&crate::photosphere::PhotTeff>,
        f64,
    ),
    ctl: crate::report::ReportControls,
    cap: Option<f64>,
    redos: &mut Redos,
    mut hooks: Option<&mut (dyn crate::hooks::StarHooks + 'h)>,
    mut mdot_redo: Option<&mut MdotRedoCtx<'_>>,
) -> Result<StepOutcome, spyres_next_engine::EngineError> {
    use spyres_next_engine::engine::{Prepared, TryResult, TryVerdict};
    use spyres_next_engine::error::RetryCause;
    let prepared = match cap {
        Some(c) => engine.prepare_step_at_most(c)?,
        None => engine.prepare_step()?,
    };
    let mut plan = match prepared {
        Prepared::Ready(plan) => plan,
        Prepared::Terminated { reason } => {
            return Ok(StepOutcome::Terminated { reason })
        }
    };
    let hooks_redo = hooks.as_deref().is_some_and(|h| h.redoes());
    let mdot_active = mdot_redo.as_ref().is_some_and(|m| m.loop_state.active());
    if hooks_redo || mdot_active {
        engine.enable_redo(&mut plan)?;
    }
    loop {
        let (dt, cause) = match engine.try_step(&mut plan)? {
            TryResult::Finished(terms) => {
                match engine.assess_try(&mut plan, &terms)? {
                    TryVerdict::Accept(acceptance) => {
                        let m = crate::stops::StateMeasure::of_try(
                            engine.trial_state(),
                            species,
                            ctl,
                        )
                        .with_phot(phot)
                        .with_cgrav_surf(cgrav_surf);
                        match stops.check(&m, crate::stops::Phase::Try) {
                            Ok(crate::stops::Verdict::Redo(_)) => {
                                redos.stop += 1;
                                (
                                    0.5 * plan.dt(),
                                    RetryCause::Hook {
                                        hook: "when_to_stop",
                                        dt_factor: 0.5,
                                    },
                                )
                            }
                            Ok(verdict) => {
                                if matches!(
                                    verdict,
                                    crate::stops::Verdict::Continue
                                ) && hooks_redo
                                {
                                    let action = match hooks.as_deref_mut() {
                                        Some(h) => h
                                            .check_try(&crate::hooks::TryView {
                                                state: engine.trial_state(),
                                                model_number: engine
                                                    .state()
                                                    .model_number
                                                    + 1,
                                            })
                                            .map_err(|message| {
                                                spyres_next_engine::EngineError::Component {
                                                    component: "case hooks",
                                                    message,
                                                }
                                            })?,
                                        None => crate::hooks::TryAction::Keep,
                                    };
                                    if matches!(
                                        action,
                                        crate::hooks::TryAction::Redo
                                    ) {
                                        redos.hook += 1;
                                        engine.repeat_try(
                                            &mut plan, REDO_LIMIT,
                                        )?;
                                        continue;
                                    }
                                }
                                if let Some(ref mut ctx) = mdot_redo {
                                    if ctx.loop_state.active()
                                        && ctx.cur_mdot != 0.0
                                    {
                                        let trial = engine.trial_state();
                                        let need_eval = ctx.rotating
                                            || ctx
                                                .loop_state
                                                .wants_implicit_wind();
                                        let mut w_div_w_crit = 0.0;
                                        let mut implicit_mdot = None;
                                        if need_eval {
                                            let d = ctx
                                                .micro
                                                .evaluate(trial)
                                                .map_err(|e| {
                                                    spyres_next_engine::EngineError::Component {
                                                        component: "mdot_redo",
                                                        message: e.to_string(),
                                                    }
                                                })?;
                                            let kap = &d.0.kap.kap.val;
                                            let mut rot_in = None;
                                            if ctx.rotating {
                                                let avg = start_surf_avg_rotation(
                                                    ctx.cfg, trial, kap,
                                                )
                                                .map_err(|e| {
                                                    spyres_next_engine::EngineError::Component {
                                                        component: "mdot_redo",
                                                        message: e.to_string(),
                                                    }
                                                })?;
                                                w_div_w_crit = avg.w_div_w_crit;
                                                rot_in = Some(
                                                    crate::winds::RotationalWindInputs {
                                                        v_div_v_crit: avg
                                                            .v_div_v_crit,
                                                        mstar_dot_old: ctx
                                                            .mstar_dot_old,
                                                    },
                                                );
                                            }
                                            if ctx
                                                .loop_state
                                                .wants_implicit_wind()
                                            {
                                                let (m_out, j_out) =
                                                    eval_implicit_mdot_with_adjust(
                                                        ctx.cfg,
                                                        trial,
                                                        species,
                                                        ctx.ledd,
                                                        rot_in,
                                                        ctx.other_wind,
                                                        ctx.other_adjust_mdot,
                                                        ctx.cur_accreted_j,
                                                    )
                                                    .map_err(|e| {
                                                        spyres_next_engine::EngineError::Component {
                                                            component: "mdot_redo",
                                                            message: e.to_string(),
                                                        }
                                                    })?;
                                                implicit_mdot = Some(m_out);
                                                ctx.cur_accreted_j = j_out;
                                            }
                                        }
                                        let m_surf: f64 =
                                            trial.dm.iter().sum::<f64>()
                                                + trial.inner.m;
                                        let r_surf = Exact::exp(trial.ln_r[0]);
                                        let l_surf = trial.lum[0].max(1.0);
                                        let teff = Exact::pow(
                                            l_surf
                                                / (FOUR_PI
                                                    * r_surf
                                                    * r_surf
                                                    * SIGMA_SB),
                                            0.25,
                                        );
                                        let w_eff = ctx.cfg.effective_winds();
                                        let inp = crate::winds::MdotRedoInputs {
                                            cur_mdot: ctx.cur_mdot,
                                            implicit_mdot,
                                            rotating: ctx.rotating,
                                            w_div_w_crit_avg_surf: w_div_w_crit,
                                            m_surf,
                                            l_surf,
                                            teff,
                                            cgrav_surf: spyres_next_micro::consts::STANDARD_CGRAV,
                                            dt: plan.dt(),
                                            rotational_mdot_kh_fac: w_eff
                                                .rotational_mdot_kh_fac,
                                            rotational_mdot_boost_fac: w_eff
                                                .rotational_mdot_boost_fac,
                                        };
                                        match ctx
                                            .loop_state
                                            .select_action(
                                                inp,
                                                ctx.mstar_dot_old,
                                            )
                                        {
                                            crate::winds::MdotRedoAction::Accept => {}
                                            crate::winds::MdotRedoAction::Redo {
                                                next_mdot,
                                            } => {
                                                let acc_x = accreted_x(
                                                    ctx.cfg,
                                                    engine.state(),
                                                    species,
                                                    next_mdot,
                                                )
                                                .map_err(|e| {
                                                    spyres_next_engine::EngineError::Component {
                                                        component: "mdot_redo",
                                                        message: e.to_string(),
                                                    }
                                                })?;
                                                let acc_j = ctx.cur_accreted_j;
                                                ctx.cur_mdot = next_mdot;
                                                apply_mass_rate(
                                                    engine,
                                                    ctx.rot_mstar_dot,
                                                    Some(MassRate {
                                                        mdot: next_mdot,
                                                        accreted_x: acc_x,
                                                        accreted_j: acc_j,
                                                    }),
                                                )?;
                                                redos.hook += 1;
                                                engine.repeat_try(
                                                    &mut plan,
                                                    ctx.max_redos(),
                                                )?;
                                                continue;
                                            }
                                            crate::winds::MdotRedoAction::Retry {
                                                cause,
                                            } => {
                                                crate::diag::set(
                                                    "mdot_redo_retry",
                                                    cause,
                                                );
                                                let retry_rate = ctx
                                                    .reset_for_retry(
                                                        engine.state(),
                                                        species,
                                                    )?;
                                                apply_mass_rate(
                                                    engine,
                                                    ctx.rot_mstar_dot,
                                                    retry_rate,
                                                )?;
                                                let half_dt = 0.5 * plan.dt();
                                                engine.roll_back(
                                                    &mut plan,
                                                    half_dt,
                                                    RetryCause::Hook {
                                                        hook: "mdot_redo",
                                                        dt_factor: 0.5,
                                                    },
                                                )?;
                                                continue;
                                            }
                                        }
                                    }
                                }
                                return engine.commit(plan, acceptance);
                            }
                            Err(e) => return Err(
                                spyres_next_engine::EngineError::Component {
                                    component: "stops",
                                    message: e.0,
                                },
                            ),
                        }
                    }
                    TryVerdict::Retry { dt, cause } => (dt, cause),
                }
            }
            TryResult::Retry { dt, cause } => (dt, cause),
        };
        if let Some(ref mut ctx) = mdot_redo {
            let retry_rate = ctx.reset_for_retry(engine.state(), species)?;
            apply_mass_rate(engine, ctx.rot_mstar_dot, retry_rate)?;
        }
        engine.roll_back(&mut plan, dt, cause)?;
    }
}

/// Redos of a run's steps, by who asked.
#[derive(Debug, Clone, Copy, Default)]
struct Redos {
    /// `compare_to_target`'s, which roll the try back with half its step
    /// ([`RunOutput::redos`]).
    stop: u64,
    /// The case hooks' ([`RunOutput::hook_redos`]).
    hook: u64,
}

/// MESA's `redo_limit` at its default (`star/defaults/controls.defaults:9089`):
/// at most this many redos of one step.
const REDO_LIMIT: u32 = 100;

/// Why the run stops on the accepted state's verdict, if it does: a
/// stop, a failed measurement, or a redo, which only a try can take.
fn verdict_stop(
    verdict: Result<crate::stops::Verdict, crate::stops::StopError>,
) -> Option<(StopKind, String)> {
    match verdict {
        Ok(crate::stops::Verdict::Continue) => None,
        Ok(crate::stops::Verdict::Stop(why)) => Some((StopKind::CaseStop, why)),
        Ok(crate::stops::Verdict::Redo(why)) => Some((
            StopKind::EngineError,
            format!(
                "stop error: the accepted state asks for a redo ({why}), which \
                 only a try can take"
            ),
        )),
        Err(e) => Some((StopKind::EngineError, format!("stop error: {e}"))),
    }
}

/// Why [`evolve`] stops after the `n`-th step besides its stop
/// conditions ([`run_stops`]), if it does.
fn stop_reason(
    cfg: &StarConfig,
    n: usize,
    max_steps: u64,
) -> Option<(StopKind, String)> {
    if matches!(cfg.corrector, crate::recipe::CorrectorPass::Response(_))
        && n >= cfg.schedule.len()
        && !cfg.response_unscheduled()
    {
        // Error control would take the skipped passes' estimates as the
        // splitting error (`#2226`).
        return Some((
            StopKind::OtherTermination,
            format!(
                "schedule ended after {n} steps (the response corrector is \
                 refused under error control)"
            ),
        ));
    }
    (n as u64 >= max_steps)
        .then(|| (StopKind::StepLimit, format!("max_steps {max_steps}")))
}

/// The engine of [`evolve`].
type StarEngine = Engine<Exact, StarRecipe, NoExtras>;

/// The handle through which [`evolve`] hands the row's microphysics to the
/// next remesh plan.
type PlanSlot = Arc<std::sync::Mutex<Option<PlanInputs>>>;

/// Chooses [`Start`] and drains `remap_slot` for an accepted step.
///
/// With `restore_mesh_on_retry`, try 1 can remesh (advancing `gen_after` and
/// writing `remap_slot`) and then retry onto the restored pre-remesh mesh,
/// leaving `engine.remeshed_start()` as `None`. Checking `remeshed_accepted`
/// ensures that accepted try still measures against `Start::Same(prev)`
/// instead of `Start::Remeshed` with `None` (which produces `NaN` energy).
fn accepted_step_start<'a>(
    prev: &'a State,
    gen_before: u64,
    gen_after: u64,
    remeshed_accepted: bool,
    remap_slot: Option<&Arc<std::sync::Mutex<Option<RemapRecord>>>>,
) -> (Start<'a>, Option<RemapRecord>) {
    let remap_step = if gen_after == gen_before {
        None
    } else {
        let rec = remap_slot.and_then(|r| r.lock().ok()?.take());
        if remeshed_accepted {
            rec
        } else {
            None
        }
    };
    let start = if remeshed_accepted {
        Start::Remeshed {
            old: prev,
            record: remap_step.clone(),
        }
    } else {
        Start::Same(prev)
    };
    (start, remap_step)
}

/// Validates and applies a [`crate::hooks::StartStepEdit`] to `engine`
/// through `snapshot`/`restore`.
fn apply_start_step_edit(
    engine: &mut StarEngine,
    edit: &crate::hooks::StartStepEdit,
) -> Result<(), StarError> {
    if let Some(m) = edit.inner_m {
        if !(m.is_finite() && m > 0.0) {
            return Err(StarError::Hook(format!(
                "start_step_edit: inner.m must be finite and > 0, got {m}"
            )));
        }
    }
    if let Some(l) = edit.inner_l {
        if !(l.is_finite() && l > 0.0) {
            return Err(StarError::Hook(format!(
                "start_step_edit: inner.l must be finite and > 0, got {l}"
            )));
        }
    }
    let mut snap = engine.snapshot();
    if let Some(m) = edit.inner_m {
        if edit.keep_mstar {
            let old_xmstar: f64 = snap.state.dm.iter().sum();
            let mstar = snap.state.inner.m + old_xmstar;
            let new_xmstar = mstar - m;
            if !(old_xmstar.is_finite()
                && old_xmstar > 0.0
                && new_xmstar.is_finite()
                && new_xmstar > 0.0)
            {
                return Err(StarError::Hook(format!(
                    "start_step_edit: keep_mstar failed (mstar={mstar:e}, \
                     inner_m={m:e}, xmstar={old_xmstar:e} -> {new_xmstar:e})"
                )));
            }
            let f = new_xmstar / old_xmstar;
            for dm in &mut snap.state.dm {
                *dm *= f;
            }
        }
        snap.state.inner.m = m;
    }
    if let Some(l) = edit.inner_l {
        snap.state.inner.l = l;
    }
    if edit.v_flag.is_some() {
        crate::velocity::apply_v_flag(edit.v_flag, &mut snap.state);
    }
    engine.restore(&snap)?;
    Ok(())
}

/// What [`evolve`] shares with the remesher.
struct MeshHandles {
    /// The count of remeshes: a step that changed it began on another
    /// mesh (`#2222`).
    generation: Arc<AtomicU64>,
    /// Shared flag holding remesh off during retries of `step_with_adjust_try`.
    hold_plan: Arc<std::sync::atomic::AtomicBool>,
    /// Shared flag forcing the single end-of-relax remesh pass.
    force_final_remesh: Arc<std::sync::atomic::AtomicBool>,
    /// Shared `mixed_faces` cache (cleared on star replacement even at same `nz`).
    mixed_faces: Option<Arc<std::sync::Mutex<Vec<bool>>>>,
    /// Shared `mesa_faces` cache (cleared on star replacement even at same `nz`).
    mesa_faces: Option<Arc<std::sync::Mutex<Vec<[bool; 2]>>>>,
    /// Count of remesh plans that ran without an attached face map.
    plans_without_face_maps: Arc<AtomicU64>,
    /// With remeshing, the plan's input slot.
    plan: Option<PlanSlot>,
    /// With remeshing, the record of the last remap.
    remap: Option<Arc<std::sync::Mutex<Option<RemapRecord>>>>,
    /// The split and merge solves accepted at their rounding floor.
    amr_stalls: Arc<std::sync::Mutex<crate::remesh::AmrStalls>>,
    /// Under BDF2, the structure's record of the accepted try's scheme.
    bdf: Option<Arc<std::sync::Mutex<Option<crate::physics::Bdf2Record>>>>,
    /// The composer's record of its latest try's scheme.
    burn: Option<crate::compose::SharedScheme>,
    /// The mixing's record of its latest try's core edge.
    edge: Option<crate::compose::SharedScheme>,
    /// When the mixing table gives `mass_conv_core`
    /// ([`crate::recipe::StarConfig::core_definition`]), the mixing's
    /// core mass of the step (g).
    core: Option<Arc<std::sync::Mutex<f64>>>,
    /// The same for `mass_conv_env`: the mixing's envelope mass (g).
    env: Option<Arc<std::sync::Mutex<f64>>>,
    /// The same for `conv_mx1_top` ... `conv_mx2_bot`.
    conv_mx: Option<Arc<std::sync::Mutex<[f64; 4]>>>,
    burn_he_conv: Option<Arc<std::sync::Mutex<bool>>>,
    /// When `eps_mdot_factor != 0.0`, the accepted try's `eval_eps_mdot` output.
    eps_mdot:
        Option<Arc<std::sync::Mutex<Option<crate::physics::EpsMdotStepData>>>>,
    /// With `op_split_burn`, the split burn's record of the latest try
    /// ([`crate::opsplit`]), for the step's nuclear heating.
    op_split: Option<crate::opsplit::SharedOpSplit>,
    /// With `STAR_BURN_ROW=compose`, the `BurnRecord` the structure row
    /// solved with, read by [`measure`] and `nuc_heating`.
    burn_record: Option<crate::response::SharedBurn>,
    /// With rotation, the mesh's angular-momentum ledger.
    j_ledger: Option<crate::rotation::JLedger>,
    /// Shared retry-hold state from [`crate::mesa_limits::MesaLimits`], so
    /// `other_timestep_limit` applies the same `skip_hard_limits` rule and
    /// sets the hold on retry (`timestep.f90:63, 107-113`).
    retry_hold: Arc<std::sync::Mutex<crate::mesa_limits::RetryHold>>,
    /// Accepted steps capped by [`crate::mesa_limits::DynamicalCap`].
    dynamical_stats:
        Arc<std::sync::Mutex<crate::mesa_limits::DynamicalCapStats>>,
    /// Shared runtime toggle for element diffusion (`StepEdit::diffusion_enabled`).
    diffusion_enabled: Option<Arc<AtomicBool>>,
    /// End-of-run `mixing_type` snapshot (`None` on non-hooked runs).
    end_classes: Option<Arc<std::sync::Mutex<Vec<crate::mlt::MixClass>>>>,
    /// End-of-run mixing/gradient snapshot (`None` unless
    /// `other_adjust_mlt_gradt_fraction` is installed).
    end_mix_diag:
        Option<Arc<std::sync::Mutex<Option<crate::hooks::EndMixDiag>>>>,
    /// Rotation mixing products (`D_ES`, `D_ST`, `nu_ST`) when rotating.
    rot_products: Option<
        Arc<std::sync::Mutex<Option<crate::rotation_hook::RotationProducts>>>,
    >,
    /// Live mass-change rate `mstar_dot` (`g s^-1`, `f64::to_bits`) shared
    /// with [`crate::rotation_hook::RotationHook`].
    rot_mstar_dot: Option<Arc<std::sync::atomic::AtomicU64>>,
    /// Last accepted step's `e E / (amu g)` at `m = 0.5 Msun` when diffusion
    /// is enabled.
    diffusion_core_field: Option<Arc<std::sync::Mutex<Option<f64>>>>,
    injected_extra_heat: Option<Arc<std::sync::Mutex<Vec<f64>>>>,
    eps_diffusion: Option<Arc<std::sync::Mutex<Vec<f64>>>>,
    rti_alpha: Option<Arc<std::sync::Mutex<Vec<f64>>>>,
    /// Shared upper bound (exclusive) of `model_number` for holding the mesh
    /// after a retry (`restore_mesh_on_retry` +
    /// `num_steps_to_hold_mesh_after_retry`, `evolve.f90:1971-1972`).
    hold_until_model: Option<Arc<std::sync::atomic::AtomicU64>>,
}

/// The star's engine from `start`, the handles it shares with [`evolve`],
/// and the error sources with a positive share of the budget.
#[derive(Clone, Default)]
struct HookRules {
    alpha: Option<crate::hooks::AlphaRule>,
    overshoot: Option<crate::hooks::OtherOvershootRule>,
    gradt_fraction: Option<crate::hooks::OtherGradTFractionRule>,
    mesh_delta_factor: Option<crate::hooks::OtherMeshDeltaFactorRule>,
    other_mesh_functions: Option<crate::hooks::OtherMeshRule>,
    other_torque: Option<crate::hooks::OtherTorqueRule>,
    tidal: Option<crate::rotation::TidalSlot>,
    other_kap: Option<crate::hooks::OtherKapRule>,
}

/// Populates `comps.mesh.mesa_faces` (and `accepted_mesa_faces`) from
/// `state`'s gas law and opacity before the first remesh whenever `mesa_faces`
/// is attached and empty or mismatched with `state.n_zones()`.
///
/// A no-op when `comps.mesh.mesa_faces` is `None` or already holds
/// `state.n_zones()` entries (e.g. carried across a relax or network rebuild).
///
/// # Errors
/// On an EOS/opacity failure, poisoned `mesa_faces` lock, or MLT/Ledoux face
/// evaluation error.
pub fn seed_start_mesa_faces(
    comps: &mut spyres_next_engine::Components<Exact, StarRecipe>,
    micro: &Micro,
    state: &State,
) -> Result<(), StarError> {
    let Some(slot) = &comps.mesh.mesa_faces else {
        return Ok(());
    };
    let nz = state.n_zones();
    let needs_seed = {
        let g = slot.lock().map_err(|_| {
            StarError::Model("mesa_faces lock poisoned".to_owned())
        })?;
        g.len() != nz
    };
    if !needs_seed {
        return Ok(());
    }
    let derived = micro.evaluate_eos_kap(state)?;
    let faces = comps
        .transport
        .mixing
        .compute_mesa_faces::<Exact>(state, &derived)?;
    {
        let mut g = slot.lock().map_err(|_| {
            StarError::Model("mesa_faces lock poisoned".to_owned())
        })?;
        *g = faces;
    }
    comps.mesh.init_accepted_mesa_faces();
    Ok(())
}

/// Computes start-state `[convective, gradr > grada]` faces directly from
/// `(cfg, micro, state)` when a hook edits cell masses or composition in place
/// (`Engine::restore`) without rebuilding the engine.
fn compute_mesa_faces_for_config(
    cfg: &StarConfig,
    micro: &Micro,
    state: &State,
) -> Result<Vec<[bool; 2]>, StarError> {
    let derived = micro.evaluate_eos_kap(state)?;
    let t_tau_gradr = match (cfg.t_tau_gradr_factor, &cfg.surface) {
        (true, crate::surface::Surface::TTau(s)) => {
            Some(crate::photosphere::TTauGradr {
                relation: s.relation,
                tau_factor: s.tau_factor,
                tau_base: s.tau_base,
                live: cfg.live.clone(),
            })
        }
        _ => None,
    };
    let inp = crate::mixing::StartFaceInputs {
        conv: cfg.conv,
        cgrav_rule: cfg.cgrav.as_ref(),
        ledoux: micro
            .ledoux
            .as_ref()
            .map(|(eos, smoothing)| (eos, *smoothing)),
        ledoux_unavailable: None,
        calculate_brunt_b: cfg.calculate_brunt_b,
        rotation: cfg.rotation.as_ref().map(|(rot, _)| rot),
        t_tau_gradr: t_tau_gradr.as_ref(),
        no_mixing_faces: &[],
    };
    Ok(crate::mixing::compute_mesa_faces_with::<Exact>(
        state, &derived, &inp,
    )?)
}

fn star_engine(
    cfg: &StarConfig,
    micro: &Micro,
    start: State,
    hook_rules: &HookRules,
    relax: bool,
    track_end_classes: bool,
) -> Result<
    (
        StarEngine,
        MeshHandles,
        Vec<spyres_next_engine::budget::ErrorSource>,
    ),
    StarError,
> {
    let species = micro.net.species.nuclides();
    cfg.validate_core_edge()?;
    let mut comps = cfg.components(
        micro.eos.clone(),
        micro.kap.clone(),
        Arc::clone(&micro.net),
    );
    // MESA sets `s% doing_relax = .true.` throughout `do_internal_evolve`
    // (`relax.f90:4059,4140`), skipping the `doing_relax`-guarded limits in
    // `timestep.f90`.
    comps.limits.doing_relax = relax;
    comps.physics.doing_relax = relax;
    comps.physics.neu_start_shared = Some(Arc::clone(&micro.neu_start_shared));
    comps.physics.v_center = cfg.set_v_center.unwrap_or(0.0);
    cfg.rti.validate()?;
    if let Some(rule) = hook_rules.other_kap.clone() {
        comps.physics.other_kap = Some(crate::hooks::OtherKapSlot(rule));
        comps.physics.h1_idx = micro.net.species.index("h1");
    }
    if let Some(d) = comps.transport.diffusion.as_mut() {
        if d.setup.radaccel.is_some() {
            let rt = micro.kap.op_mono_runtime().ok_or_else(|| {
                StarError::Model(
                    "radiative levitation (diffusion_max_T_for_radaccel > 0) \
                     requires active OP mono opacities (op_mono_method = 'hu')"
                        .to_owned(),
                )
            })?;
            if !rt.config().is_hu() {
                return Err(StarError::Model(format!(
                    "radiative levitation supports op_mono_method = 'hu' only, \
                     got '{}'",
                    rt.config().op_mono_method
                )));
            }
            let sp = &micro.net.species;
            let factors = rt.factors();
            let class_factors = if d.setup.full_net {
                factors.to_vec()
            } else {
                d.setup
                    .class_rep
                    .iter()
                    .map(|name| {
                        sp.index(name).map(|j| factors[j]).unwrap_or(1.0)
                    })
                    .collect()
            };
            d.op_mono = Some(rt);
            d.op_mono_class_factors = class_factors;
        }
    }
    // The case's `other_alpha_mlt`: formed by the structure when it
    // prepares the step and by the mesh after each try's mass change, read
    // by the stages of the mixing table ([`crate::alpha_mlt`], `#2225`).
    if let Some(rule) = hook_rules.alpha.clone() {
        crate::alpha_mlt::install(
            &mut comps,
            rule,
            Arc::clone(&micro.net.species),
            cfg.conv.alpha,
        );
    }
    if let Some(rule) = hook_rules.overshoot.clone() {
        comps.transport.other_overshoot =
            Some(crate::hooks::OtherOvershootSlot(rule));
    }
    if let Some(rule) = hook_rules.gradt_fraction.clone() {
        let slot = crate::hooks::OtherGradTFractionSlot::new(rule);
        comps.transport.gradt_fraction_slot = Some(slot.clone());
        comps.physics.gradt_fraction_slot = Some(slot);
    }
    if let Some(rule) = hook_rules.mesh_delta_factor.clone() {
        let slot = crate::hooks::OtherMeshDeltaFactorSlot::new(
            rule,
            Arc::clone(&micro.net.species),
        );
        comps.transport.mesh_mix_classes = Some(Arc::clone(&slot.mixing_type));
        comps.mesh.other_mesh_factor = Some(slot);
    }
    if let Some(rule) = hook_rules.other_mesh_functions.clone() {
        let grads = Arc::new(std::sync::Mutex::new(Vec::new()));
        comps.transport.mesh_grads = Some(Arc::clone(&grads));
        comps.mesh.mesh_grads = Some(grads);
        comps.mesh.other_mesh_functions = Some(rule);
    }
    if let Some(rc) = &cfg.receipts {
        rc.take(
            "use_other_mesh_functions",
            crate::receipts::ReceiptValue::Bool(
                comps.mesh.other_mesh_functions.is_some(),
            ),
            "star_engine",
            "crates/spyres-next-star/src/run.rs:4217",
        );
    }
    if let Some(slot) = hook_rules.tidal.clone() {
        comps.physics.tidal = Some(slot);
    }
    if let Some(rc) = &cfg.receipts {
        rc.take(
            "use_other_mesh_delta_coeff_factor",
            crate::receipts::ReceiptValue::Bool(
                comps.mesh.other_mesh_factor.is_some(),
            ),
            "star_engine",
            "crates/spyres-next-star/src/run.rs:3620",
        );
    }
    // The case's `other_cgrav` ([`crate::cgrav`]): formed by the
    // structure and the mixing on the states they take, read by the mesh.
    if let Some(c) = &cfg.cgrav {
        comps.physics.cgrav_rule = Some(c.clone());
        comps.transport.cgrav_rule = Some(c.clone());
        comps.mesh.cgrav = Some(c.clone());
    }
    if let Some(rc) = &cfg.receipts {
        rc.take(
            "use_other_cgrav",
            crate::receipts::ReceiptValue::Bool(cfg.cgrav.is_some()),
            "star_engine",
            "crates/spyres-next-star/src/run.rs:3626",
        );
    }
    // Rotation (`#2225`): installed when the settings ask for it; a state
    // with `j_rot` and no rotation is refused by the mesh.
    if let Some(rc) = &cfg.receipts {
        use crate::receipts::ReceiptValue;
        let at = "crates/spyres-next-star/src/run.rs:4121";
        if cfg.use_accreted_material_j {
            if cfg.rotation.is_some() {
                rc.take(
                    "use_accreted_material_j",
                    ReceiptValue::Bool(true),
                    "star_engine",
                    at,
                );
                rc.take(
                    "accreted_material_j",
                    ReceiptValue::Float(cfg.accreted_material_j),
                    "star_engine",
                    at,
                );
            } else {
                rc.wait(
                    "use_accreted_material_j",
                    "rotation enabled with accreted_material_j",
                    "star_engine",
                    at,
                );
                rc.wait(
                    "accreted_material_j",
                    "rotation enabled with accreted_material_j",
                    "star_engine",
                    at,
                );
            }
        } else {
            rc.take(
                "use_accreted_material_j",
                ReceiptValue::Bool(false),
                "star_engine",
                at,
            );
        }
    }
    let j_ledger = cfg.rotation.map(|(rot, mut j_lost)| {
        if cfg.use_accreted_material_j {
            j_lost.use_accreted_material_j = true;
            j_lost.accreted_material_j = Some(cfg.accreted_material_j);
        }
        crate::rotation::install(&mut comps, rot, j_lost)
    });
    if let (Some(m), Some(r)) =
        (comps.mesh.rotation.as_mut(), &cfg.rotation_run)
    {
        m.omega_function_weight = r.omega_function_weight;
    }
    // The rotational mixing and the transport of angular momentum
    // ([`crate::rotation_hook`], [`crate::omega_step`]).
    if cfg.rotation.is_some() {
        let run = cfg.rotation_run.as_ref().ok_or_else(|| {
            StarError::Model("rotation without its run settings".into())
        })?;
        let eos = micro.eos.fast().cloned().ok_or_else(|| {
            StarError::Model("rotation mixing needs the fast EOS".into())
        })?;
        let tau_surf = cfg
            .surface
            .t_tau()
            .map(crate::surface::TTau::tau_surf)
            .ok_or_else(|| {
                StarError::Model(
                    "rotation mixing needs MESA's tau at the surface, \
                     which the grey surface does not give"
                        .into(),
                )
            })?;
        let mut hook = crate::rotation_hook::RotationHook::new(
            run,
            eos,
            Arc::clone(&micro.net),
            cfg.kap.clone(),
            tau_surf,
        );
        hook.doing_relax = relax;
        hook.brunt_b_smoothing = cfg.brunt_b_smoothing;
        hook.phot_surface = match &cfg.surface {
            crate::surface::Surface::TTau(t) => Some((
                t.relation,
                cfg.live
                    .as_ref()
                    .map_or(t.tau_factor, |l| l.get().tau_factor),
                t.tau_base,
            )),
            _ => None,
        };
        hook.other_torque = hook_rules
            .other_torque
            .clone()
            .map(crate::hooks::OtherTorqueSlot);
        let d_omega_flag = hook.controls.d_omega_flag;
        comps.transport.rotation_hook = Some(hook);
        if let Some(rc) = &cfg.receipts {
            use crate::receipts::ReceiptValue;
            let at = "crates/spyres-next-star/src/run.rs:3278";
            rc.take(
                "new_d_omega_flag",
                ReceiptValue::Bool(d_omega_flag),
                "star_engine",
                "crates/spyres-next-star/src/run.rs:3510",
            );
            rc.take(
                "change_d_omega_flag",
                ReceiptValue::Present,
                "star_engine",
                "crates/spyres-next-star/src/run.rs:3510",
            );
            rc.take(
                "change_initial_d_omega_flag",
                ReceiptValue::Present,
                "star_engine",
                "crates/spyres-next-star/src/run.rs:3510",
            );
            rc.take(
                "new_rotation_flag",
                ReceiptValue::Bool(true),
                "star_engine",
                at,
            );
            rc.take(
                "change_rotation_flag",
                ReceiptValue::Bool(true),
                "star_engine",
                at,
            );
            rc.take(
                "change_initial_rotation_flag",
                ReceiptValue::Bool(true),
                "star_engine",
                at,
            );
            rc.take(
                "new_omega_div_omega_crit",
                ReceiptValue::Present,
                "star_engine",
                at,
            );
            rc.take(
                "set_near_zams_omega_div_omega_crit_steps",
                ReceiptValue::Present,
                "star_engine",
                at,
            );
            let nz_surf_v = run.near_zams.is_some_and(|nz| {
                matches!(
                    nz.target,
                    crate::relax_omega::OmegaTarget::SurfaceV(_)
                )
            });
            let nz_w_crit = run.near_zams.is_some_and(|nz| {
                matches!(
                    nz.target,
                    crate::relax_omega::OmegaTarget::OmegaDivOmegaCrit(_)
                )
            });
            rc.take(
                "near_zams_relax_initial_surface_rotation_v",
                ReceiptValue::Bool(nz_surf_v),
                "star_engine",
                at,
            );
            rc.take(
                "near_zams_relax_omega_div_omega_crit",
                ReceiptValue::Bool(nz_w_crit),
                "star_engine",
                at,
            );
        }
    } else if cfg.near_zams_rotation.is_some() {
        if let Some(rc) = &cfg.receipts {
            let at = "crates/spyres-next-star/src/run.rs:3278";
            let cond = "Lnuc_div_L_zams_limit for near_zams_rotation";
            for name in [
                "new_rotation_flag",
                "change_rotation_flag",
                "change_initial_rotation_flag",
                "new_d_omega_flag",
                "change_d_omega_flag",
                "change_initial_d_omega_flag",
                "new_omega_div_omega_crit",
                "set_near_zams_omega_div_omega_crit_steps",
                "near_zams_relax_initial_surface_rotation_v",
                "near_zams_relax_omega_div_omega_crit",
                "relax_omega_max_yrs_dt",
                "new_omega",
                "new_surface_rotation_v",
                "new_cumulative_energy_error",
            ] {
                rc.wait(name, cond, "star_engine", at);
            }
        }
    }
    let rot_products = comps
        .transport
        .rotation_hook
        .as_ref()
        .map(|h| Arc::clone(&h.products));
    let rot_mstar_dot = comps
        .transport
        .rotation_hook
        .as_ref()
        .map(|h| Arc::clone(&h.mstar_dot));
    let end_classes = track_end_classes.then(|| {
        let slot = Arc::new(std::sync::Mutex::new(Vec::new()));
        comps.transport.mixing.end_classes = Some(Arc::clone(&slot));
        slot
    });
    let end_mix_diag =
        (track_end_classes && hook_rules.gradt_fraction.is_some()).then(|| {
            let slot = Arc::new(std::sync::Mutex::new(None));
            comps.transport.mixing.end_mix_diag = Some(Arc::clone(&slot));
            slot
        });
    let diffusion_core_field = comps
        .transport
        .diffusion
        .as_ref()
        .map(|d| Arc::clone(&d.last_core_e_over_amu_g));
    let injected_extra_heat = comps.physics.last_injected_extra_heat.clone();
    let eps_diffusion = comps.physics.last_eps_diffusion.clone();
    let rti_alpha = comps.physics.rti_alpha_slot.clone();
    let hold_until_model = (cfg.restore_mesh_on_retry
        && cfg.num_steps_to_hold_mesh_after_retry > 0)
        .then(|| Arc::new(std::sync::atomic::AtomicU64::new(0)));
    comps.mesh.hold_until_model.clone_from(&hold_until_model);
    let handles = MeshHandles {
        generation: Arc::clone(&comps.mesh.generation),
        hold_plan: Arc::clone(&comps.mesh.hold_plan),
        force_final_remesh: Arc::clone(&comps.mesh.force_final_remesh),
        mixed_faces: comps.mesh.mixed_faces.as_ref().map(Arc::clone),
        mesa_faces: comps.mesh.mesa_faces.as_ref().map(Arc::clone),
        plans_without_face_maps: Arc::clone(
            &comps.mesh.plans_without_face_maps,
        ),
        plan: cfg.remesh.then(|| Arc::clone(&comps.mesh.plan_inputs)),
        remap: cfg.remesh.then(|| Arc::clone(&comps.mesh.remap_record)),
        amr_stalls: Arc::clone(&comps.mesh.amr_stalls),
        bdf: comps.physics.bdf_record.clone(),
        burn: comps.physics.burn_scheme.clone(),
        edge: comps.transport.edge_record.clone(),
        core: comps.transport.core_mass.clone(),
        env: comps.transport.env_mass.clone(),
        conv_mx: comps.transport.conv_mx.clone(),
        burn_he_conv: comps.transport.burn_he_conv.clone(),
        eps_mdot: comps.physics.eps_mdot_out.clone(),
        op_split: comps.physics.op_split.clone(),
        burn_record: cfg
            .burn_row_compose
            .then(|| comps.physics.burn_record.clone())
            .flatten(),
        j_ledger,
        retry_hold: Arc::clone(&comps.limits.retry_state),
        dynamical_stats: Arc::clone(&comps.limits.dynamical_stats),
        diffusion_enabled: comps
            .transport
            .diffusion
            .as_ref()
            .map(|d| Arc::clone(&d.enabled)),
        end_classes,
        end_mix_diag,
        rot_products,
        rot_mstar_dot,
        diffusion_core_field,
        injected_extra_heat,
        eps_diffusion,
        rti_alpha,
        hold_until_model,
    };
    let settings = cfg.engine_settings(species)?;
    let budgeted = settings
        .shares
        .iter()
        .filter(|(_, share)| *share > 0.0)
        .map(|(s, _)| *s)
        .collect();
    seed_start_mesa_faces(&mut comps, micro, &start)?;
    let mut engine = Engine::new(comps, NoExtras, start, settings)?;
    engine.set_composition_sensitivity(cfg.composition_sensitivity()?)?;
    engine.set_remesh_refresh(cfg.remesh_refresh);
    engine.set_restore_mesh_on_retry(cfg.restore_mesh_on_retry);
    engine.set_v_center(cfg.set_v_center.unwrap_or(0.0))?;
    Ok((engine, handles, budgeted))
}

/// The counters of engines a network change replaced
/// ([`crate::extend_net`]), added to the last engine's in
/// [`RunOutput`].
#[derive(Debug, Default)]
struct Retired {
    work: CostCounters,
    wasted: CostCounters,
    retries: spyres_next_engine::engine::RetryCounts,
    split_fallback: (u64, u64),
    split_max_sum_drift: f64,
    moved_cells: u64,
    eval_backoffs: u64,
    second_attempts: (u64, u64),
}

/// `a + b`, field by field.
fn add_work(a: &CostCounters, b: &CostCounters) -> CostCounters {
    CostCounters {
        steps: a.steps + b.steps,
        tries: a.tries + b.tries,
        iterations: a.iterations + b.iterations,
        zone_iterations: a.zone_iterations + b.zone_iterations,
        residuals: a.residuals + b.residuals,
        jacobians: a.jacobians + b.jacobians,
        factorizations: a.factorizations + b.factorizations,
        solves: a.solves + b.solves,
        provider_zones: a.provider_zones + b.provider_zones,
        burn_substeps: a.burn_substeps + b.burn_substeps,
    }
}

impl Retired {
    /// Adds the counters of `engine` (with the operator split of its
    /// mesh, `split`), which is being replaced.
    fn add(
        &mut self,
        engine: &StarEngine,
        split: Option<&crate::opsplit::SharedOpSplit>,
    ) {
        self.work = add_work(&self.work, engine.work());
        self.wasted = add_work(&self.wasted, engine.wasted_work());
        let (r, e) = (&mut self.retries, engine.retries());
        r.budget += e.budget;
        r.solve += e.solve;
        r.evaluation += e.evaluation;
        r.event += e.event;
        r.hook += e.hook;
        r.limit += e.limit;
        let f = split.map_or((0, 0), |o| o.fallback_totals());
        self.split_fallback.0 += f.0;
        self.split_fallback.1 += f.1;
        let d = split.map_or(0.0, |o| o.max_sum_drift());
        self.split_max_sum_drift = self.split_max_sum_drift.max(d);
        self.moved_cells += engine.moved_cells();
        self.eval_backoffs += engine.eval_backoffs();
        let a = engine.second_attempts();
        self.second_attempts.0 += a.0;
        self.second_attempts.1 += a.1;
    }
}

/// The components whose internal state does not depend on the network,
/// carried from the old engine to the new one when the network changes
/// ([`carry_components`]): the structure's BDF carry and excess gates,
/// MESA's timestep limits (`dt_old`, `timestep_hold`,
/// `model_number_for_last_retry`, the old burning powers) and the step
/// schedule. MESA's `change_net` keeps all of these
/// (`adjust_xyz.f90:73-200` reallocates only the arrays by species). The
/// others (the composition solve's history, the predictor, the remesh's
/// held plan inputs, which MESA also drops with
/// `prev_mesh_species_or_nvar_hydro_changed`) start empty.
pub const NET_FREE_COMPONENTS: [&str; 3] = [
    "star-structure",
    "mesa-limits (lab)",
    "star-controller (schedule, then error control)",
];

/// Puts the state of the [`NET_FREE_COMPONENTS`] of `old`, the old
/// engine's snapshot, into the new `engine`.
///
/// # Errors
///
/// A component that refuses its old state.
pub fn carry_components(
    engine: &mut StarEngine,
    old: &spyres_next_engine::engine::EngineSnapshot,
) -> Result<(), StarError> {
    let mut snap = engine.snapshot();
    for (name, data) in &mut snap.components {
        if NET_FREE_COMPONENTS.contains(name) {
            if let Some((_, d)) = old.components.iter().find(|c| c.0 == *name) {
                data.clone_from(d);
            }
        }
    }
    engine.restore(&snap)?;
    Ok(())
}

/// The atmosphere's microphysics for a hook's pulsation data
/// ([`crate::pulse_atm`]), on the species of `micro`: built again when the
/// network changes.
fn hook_atm_micro(
    cfg: &StarConfig,
    micro: &Micro,
) -> Option<crate::surface_solve::AtmMicro> {
    cfg.surface.t_tau()?;
    let fast = micro.eos.fast()?.clone();
    Some(crate::surface_solve::AtmMicro::new(fast, micro.kap.clone()))
}

/// Matches MESA's `read_model.f90:345` (`s% u_flag = BTEST(file_type, bit_for_u)`):
/// when a loaded model carries cell velocities `u` and the inlist did not
/// explicitly change `u_flag`, switch `u_flag` on so the rebuilt structure
/// and limits match the state instead of failing with a mismatch error.
fn config_for_start_u(cfg: &StarConfig, start: &State) -> Option<StarConfig> {
    if start.u.is_some() && cfg.u_flag.is_none() {
        let mut c = cfg.clone();
        c.u_flag = Some(true);
        Some(c)
    } else {
        None
    }
}

/// MESA's `change_net` on the accepted `state` (network of `cfg`,
/// microphysics `micro`, its evaluation `derived`) to the network of
/// `new_cfg` (`run_star_support.f90:1854-1883`,
/// `adjust_xyz.f90:73-243`): the new network's microphysics, the state
/// with its mass fractions on the new species
/// ([`crate::extend_net::change_net_abundances`]) and the next step cut
/// to a fifth (`s% dt_next = s% dt_next/5`, `:1879`), and the record of
/// the change.
///
/// # Errors
///
/// The new network cannot be built, or `set_new_abundances` or `clean1`
/// refuse a cell.
/// MESA's `change_net` for `check_adjust_net` (`adjust_net.f90:218-235`):
/// remaps abundances with `adjust_abundances_for_new_isos = .false.` (`:55`)
/// and leaves `dt_next` unchanged (unlike `extend_net`, which cuts by 5).
fn adjust_net_state(
    cfg: &StarConfig,
    micro: &Micro,
    new_cfg: &StarConfig,
    state: &State,
    derived: &spyres_next_engine::state::Derived,
) -> Result<(Micro, State, crate::extend_net::NetChange), StarError> {
    let new_micro = Micro::new(new_cfg)?;
    let mlt_d = crate::init_mod::net_change_mlt_d(state, derived, cfg.conv);
    let (source, target) = (&micro.net.species, &new_micro.net.species);
    let ax = crate::extend_net::AutoExtend {
        nets: crate::extend_net::ExtendNet {
            h_he_net: String::new(),
            co_net: String::new(),
            adv_net: String::new(),
        },
        initial_z: cfg.zbase,
        adjust_abundances_for_new_isos: Some(false),
        lgt_lo_hi: (None, None),
    };
    let x = crate::extend_net::change_net_abundances(
        state,
        source,
        &cfg.net_name,
        target,
        &mlt_d,
        &ax,
    )?;
    let max_group_change =
        crate::extend_net::max_group_change(&state.x, source, &x, target);
    let mut st = state.clone();
    st.x = x;
    let dt_next = state.dt;
    let change = crate::extend_net::NetChange {
        after_model: state.model_number,
        star_age_yr: state.age / YEAR,
        from: cfg.net_name.clone(),
        to: new_cfg.net_name.clone(),
        max_group_change,
        dt_next: (dt_next, dt_next),
        wall_s: 0.0,
    };
    Ok((new_micro, st, change))
}

/// Formats a [`crate::extend_net::NetChange`] line for `run.txt`.
#[must_use]
pub fn format_net_change(c: &crate::extend_net::NetChange) -> String {
    format!(
        "network: {} -> {} after model {} at star_age {:.6e} yr (auto_extend_net, run_star_support.f90:1804-1886); next step {:e} s -> {:e} s (dt_next / 5); largest change of an element group's mass fraction in a cell {:e}; change wall {:.3} s",
        c.from, c.to, c.after_model, c.star_age_yr, c.dt_next.0, c.dt_next.1, c.max_group_change, c.wall_s
    )
}

/// MESA's `change_net` on the accepted `state` (network of `cfg`,
/// microphysics `micro`, its evaluation `derived`) to the network of
/// `new_cfg` (`run_star_support.f90:1854-1883`,
/// `adjust_xyz.f90:73-243`): the new network's microphysics, the state
/// with its mass fractions on the new species
/// ([`crate::extend_net::change_net_abundances`]) and the next step cut
/// to a fifth (`s% dt_next = s% dt_next/5`, `:1879`), and the record of
/// the change.
///
/// # Errors
///
/// The new network cannot be built, or `set_new_abundances` or `clean1`
/// refuse a cell.
pub fn extend_net_state(
    cfg: &StarConfig,
    micro: &Micro,
    new_cfg: &StarConfig,
    state: &State,
    derived: &spyres_next_engine::state::Derived,
) -> Result<(Micro, State, crate::extend_net::NetChange), StarError> {
    let ax = cfg.extend_net.as_ref().ok_or_else(|| {
        StarError::Model("extend_net: the run has no networks to extend".into())
    })?;
    let new_micro = Micro::new(new_cfg)?;
    let mlt_d = crate::init_mod::net_change_mlt_d(state, derived, cfg.conv);
    let (source, target) = (&micro.net.species, &new_micro.net.species);
    let x = crate::extend_net::change_net_abundances(
        state,
        source,
        &cfg.net_name,
        target,
        &mlt_d,
        ax,
    )?;
    let max_group_change =
        crate::extend_net::max_group_change(&state.x, source, &x, target);
    let mut st = state.clone();
    st.x = x;
    let dt_next = state.dt;
    st.dt = dt_next / 5.0;
    let change = crate::extend_net::NetChange {
        after_model: state.model_number,
        star_age_yr: state.age / YEAR,
        from: cfg.net_name.clone(),
        to: new_cfg.net_name.clone(),
        max_group_change,
        dt_next: (dt_next, st.dt),
        wall_s: 0.0,
    };
    Ok((new_micro, st, change))
}

/// Evolves the star from `start` under `cfg` until a stop condition, with
/// `on_step` called on each accepted step.
///
/// # Errors
/// When the engine cannot be built or the outputs fail.
pub fn evolve<P: MathPolicy>(
    cfg: &StarConfig,
    start: State,
    xc_stop: f64,
    max_steps: u64,
    on_step: impl FnMut(&HistoryRow, &StepRecord, &State),
) -> Result<RunOutput, StarError> {
    evolve_hooked::<P>(cfg, start, xc_stop, max_steps, on_step, None)
}

/// Applies a [`crate::hooks::HydroModeEdit`] to `cfg`, returning whether any
/// field changed.
fn apply_hydro_mode_edit(
    cfg: &mut StarConfig,
    h: &crate::hooks::HydroModeEdit,
) -> bool {
    let mut changed = false;
    if let Some(u) = h.u_flag {
        if cfg.u_flag != Some(u) {
            cfg.u_flag = Some(u);
            changed = true;
        }
    }
    if let Some(v) = h.v_flag {
        if cfg.v_flag != Some(v) {
            cfg.v_flag = Some(v);
            changed = true;
        }
    }
    if let Some(m) = h.momentum_outer_bc {
        if cfg.momentum_outer_bc != m {
            cfg.momentum_outer_bc = m;
            changed = true;
        }
    }
    if let Some(fv) = h.fixed_vsurf {
        if cfg.riemann.fixed_vsurf != fv {
            cfg.riemann.fixed_vsurf = fv;
            changed = true;
        }
    }
    if let Some(dp) = h.dprad_form {
        if cfg.riemann.dprad_form != dp {
            cfg.riemann.dprad_form = dp;
            changed = true;
        }
    }
    if let Some(amr_on) = h.use_split_merge_amr {
        if cfg.amr.use_split_merge_amr != amr_on {
            cfg.amr.use_split_merge_amr = amr_on;
            changed = true;
        }
    }
    if let Some(dq_min) = h.split_merge_amr_dq_min {
        if cfg.amr.split_merge_amr_dq_min != dq_min {
            cfg.amr.split_merge_amr_dq_min = dq_min;
            changed = true;
        }
    }
    if let Some(opt) = h.mlt_option {
        if cfg.conv.option != opt {
            cfg.conv.option = opt;
            changed = true;
        }
    }
    let f_guard = if cfg.accuracy.is_identity() {
        1.0
    } else {
        cfg.accuracy.steps.factor().min(1.0)
    };
    if let Some(mut mt) = h.max_timestep {
        if f_guard < 1.0 && mt.is_finite() && mt > 0.0 && mt < 1.0e90 {
            mt *= f_guard;
        }
        if cfg.mesa_controls.max_timestep != mt {
            cfg.mesa_controls.max_timestep = mt;
            changed = true;
        }
    }
    if let Some(mut my) = h.max_years_for_timestep {
        if f_guard < 1.0 && my.is_finite() && my > 0.0 && my < 1.0e90 {
            my *= f_guard;
        }
        if cfg.mesa_controls.max_years_for_timestep != my {
            cfg.mesa_controls.max_years_for_timestep = my;
            changed = true;
        }
    }
    if let Some((lim, hard)) = h.lg_lnuc_limits {
        if cfg.mesa_controls.delta_lgl_nuc_limit != lim
            || cfg.mesa_controls.delta_lgl_nuc_hard_limit != hard
        {
            cfg.mesa_controls.delta_lgl_nuc_limit = lim;
            cfg.mesa_controls.delta_lgl_nuc_hard_limit = hard;
            changed = true;
        }
    }
    if let Some((lim, hard)) = h.lg_lphoto_limits {
        if cfg.mesa_controls.delta_lgl_power_photo_limit != lim
            || cfg.mesa_controls.delta_lgl_power_photo_hard_limit != hard
        {
            cfg.mesa_controls.delta_lgl_power_photo_limit = lim;
            cfg.mesa_controls.delta_lgl_power_photo_hard_limit = hard;
            changed = true;
        }
    }
    if let Some(rh) = h.lg_rho_cntr_hard_limit {
        if cfg.mesa_controls.delta_lgrho_cntr_hard_limit != rh {
            cfg.mesa_controls.delta_lgrho_cntr_hard_limit = rh;
            changed = true;
        }
    }
    changed
}

/// Returns whether `next` changed cell masses/count (`dm`) or composition
/// (`x`) relative to `prev`, requiring a face-cache clear and engine rebuild.
fn layers_or_comp_changed(prev: &State, next: &State) -> bool {
    prev.dm != next.dm || prev.x != next.x
}

/// Applies runtime velocity-flag and timestep caps from a hook edit to `state`.
fn apply_hydro_state_edit(
    state: &mut State,
    h: &crate::hooks::HydroModeEdit,
    max_dt: Option<f64>,
) {
    if h.u_flag == Some(true) {
        if state.u.is_none() {
            state.u = Some(vec![0.0; state.n_zones()]);
        }
        state.vel = None;
    } else if h.u_flag == Some(false) {
        state.u = None;
    }
    if h.v_flag == Some(true) {
        if state.vel.is_none() {
            state.vel = Some(vec![0.0; state.n_zones()]);
        }
        state.u = None;
    } else if h.v_flag == Some(false) {
        state.vel = None;
    }
    if let Some(cap) = max_dt {
        state.dt = state.dt.min(cap);
    }
    if let Some(mt) = h.max_timestep.filter(|&m| m > 0.0) {
        state.dt = state.dt.min(mt);
    }
}

/// [`evolve`] with a case's hook set ([`crate::hooks`]), in MESA's order
/// after each accepted step (`star/job/run_star_support.f90:211-212,
/// 733-737`): the built-in stop conditions; the hook's `check_model` if
/// none stopped; its `finish_step` always, the first stop found being
/// kept. Neither runs on a step where a not-reached guard ends the run,
/// which is no stop of MESA's.
///
/// # Errors
/// As [`evolve`], and [`StarError::Hook`] when a hook returns an error.
pub fn evolve_hooked<P: MathPolicy>(
    cfg: &StarConfig,
    start: State,
    xc_stop: f64,
    max_steps: u64,
    on_step: impl FnMut(&HistoryRow, &StepRecord, &State),
    hooks: Option<&mut dyn crate::hooks::StarHooks>,
) -> Result<RunOutput, StarError> {
    evolve_core(cfg, start, (xc_stop, max_steps), on_step, hooks, false)
}

/// As [`evolve_hooked`], additionally notifying `on_start` with the initial
/// model row before step 1 and stopping cleanly with [`StopKind::External`]
/// when `stop_flag` is set (`SIGTERM`/`SIGINT`).
///
/// # Errors
/// As [`evolve_hooked`].
#[allow(clippy::too_many_arguments)]
pub fn evolve_hooked_stoppable<P: MathPolicy>(
    cfg: &StarConfig,
    start: State,
    xc_stop: f64,
    max_steps: u64,
    on_start: impl FnMut(&HistoryRow),
    on_step: impl FnMut(&HistoryRow, &StepRecord, &State),
    hooks: Option<&mut dyn crate::hooks::StarHooks>,
    stop_flag: Option<&AtomicBool>,
) -> Result<RunOutput, StarError> {
    evolve_core_stoppable(
        cfg,
        start,
        (xc_stop, max_steps),
        on_start,
        on_step,
        hooks,
        false,
        stop_flag,
    )
}

/// Checks the inner boundary before entering the evolution or relaxation
/// loop (`#2225` G18). `M_center`, `R_center` and `L_center` are carried
/// as MESA carries them (`star_data`'s fields, constant over a step).
/// `M_center` and `R_center` must be finite and non-negative; `L_center`
/// (may be negative) and `v_center` (may be non-zero) must be finite.
///
/// # Errors
/// Returns [`StarError::Model`] when `inner.m` or `inner.r` is negative or
/// non-finite, or `inner.l` or `v_center` is non-finite.
pub fn guard_inner_boundary(
    inner: &spyres_next_engine::state::InnerBoundary,
    v_center: f64,
) -> Result<(), StarError> {
    let ok_nn = |v: f64| v.is_finite() && v >= 0.0;
    if !(ok_nn(inner.m) && ok_nn(inner.r) && inner.l.is_finite()) {
        return Err(StarError::Model(format!(
            "invalid inner boundary (M_center={} g, R_center={} cm, \
             L_center={} erg/s): M_center and R_center must be finite and \
             non-negative; L_center must be finite",
            inner.m, inner.r, inner.l
        )));
    }
    if !v_center.is_finite() {
        return Err(StarError::Model(format!(
            "invalid inner boundary velocity (v_center={v_center} cm/s): must \
             be finite"
        )));
    }
    Ok(())
}

/// The run's `T_tau` boundary as it stands, with the values a hook
/// changed ([`crate::irradiation::LiveValues`]); `None` for another
/// boundary.
fn live_t_tau(cfg: &StarConfig) -> Option<crate::surface::TTau> {
    let mut t = *cfg.surface.t_tau()?;
    if let Some(l) = cfg.live.as_ref() {
        let v = l.get();
        t.tau_factor = v.tau_factor;
        if let Some(r) = v.t_tau_relation {
            t.relation = r;
        }
        if let Some(o) = v.t_tau_opacity {
            t.opacity = o;
        }
    }
    Some(t)
}

/// [`evolve_hooked`]; with `relax`, as MESA's relax loop runs it
/// (`relax.f90:3905-4286`): none of the run's stop conditions, since the
/// relax `check_model` calls only `do_bare_bones_check_model`
/// (`do_one_utils.f90:539-551`) and never `do_check_limits`.
pub(crate) fn evolve_core(
    cfg: &StarConfig,
    start: State,
    (xc_stop, max_steps): (f64, u64),
    on_step: impl FnMut(&HistoryRow, &StepRecord, &State),
    hooks: Option<&mut dyn crate::hooks::StarHooks>,
    relax: bool,
) -> Result<RunOutput, StarError> {
    evolve_core_stoppable(
        cfg,
        start,
        (xc_stop, max_steps),
        |_| {},
        on_step,
        hooks,
        relax,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn evolve_core_stoppable(
    cfg: &StarConfig,
    start: State,
    (xc_stop, max_steps): (f64, u64),
    mut on_start: impl FnMut(&HistoryRow),
    mut on_step: impl FnMut(&HistoryRow, &StepRecord, &State),
    mut hooks: Option<&mut dyn crate::hooks::StarHooks>,
    relax: bool,
    stop_flag: Option<&AtomicBool>,
) -> Result<RunOutput, StarError> {
    #[allow(clippy::redundant_locals)]
    let mut start = start;
    if let Some(l) = cfg.set_l_center {
        start.inner.l = l;
    }
    guard_inner_boundary(&start.inner, cfg.set_v_center.unwrap_or(0.0))?;
    // A hook that changes live values needs the run to hold them, from
    // the run's own values.
    let with_live;
    let cfg = if cfg.live.is_none()
        && hooks.as_ref().is_some_and(|h| h.sets_live())
    {
        let mut c = cfg.clone();
        c.live = Some(crate::irradiation::LiveControls::new(
            crate::relax_surface::live_from(cfg),
        ));
        with_live = c;
        &with_live
    } else {
        cfg
    };
    // A run that may change its network keeps one face table across its
    // engines, as MESA keeps `mixing_type` (`adjust_xyz.f90:73-243` leaves
    // it).
    let with_faces;
    let cfg = if (cfg.extend_net.is_some() || cfg.adjust_net.is_some())
        && (cfg.mesa_faces.is_none() || cfg.mixed_faces.is_none())
    {
        let mut c = cfg.clone();
        if c.mesa_faces.is_none() {
            c.mesa_faces = Some(crate::remesh::MesaFaces::default());
        }
        if c.mixed_faces.is_none() {
            c.mixed_faces = Some(crate::remesh::MixedFaces::default());
        }
        with_faces = c;
        &with_faces
    } else {
        cfg
    };
    // The case's `other_cgrav` from its hooks ([`crate::cgrav`]).
    let with_cgrav;
    let cfg =
        match hooks.as_deref().and_then(crate::hooks::StarHooks::cgrav) {
            None => cfg,
            Some(_) if cfg.cgrav.is_some() => return Err(StarError::Model(
                "other_cgrav given by both the settings and the case's hooks"
                    .into(),
            )),
            Some(rule) => {
                let mut c = cfg.clone();
                c.cgrav = Some(crate::cgrav::Cgrav::new(rule));
                with_cgrav = c;
                &with_cgrav
            }
        };
    cfg.check_cgrav()?;
    // The run's settings after a network change ([`crate::extend_net`]).
    let mut extended: Option<StarConfig> = None;
    let mut net_changes: Vec<crate::extend_net::NetChange> = Vec::new();
    // The counters of the engines a network change replaced.
    let mut retired = Retired::default();
    // The next step is the first on a new network.
    let mut first_on_new_net = false;
    let mut pending_new_net: Option<(String, Option<std::path::PathBuf>)> =
        None;
    let mut pending_after_start_job = false;
    #[allow(clippy::redundant_locals)]
    let mut start = start;
    crate::riemann::apply_flags(cfg.v_flag, cfg.u_flag, &mut start);
    let with_u_flag = config_for_start_u(cfg, &start);
    let cfg = with_u_flag.as_ref().unwrap_or(cfg);
    if let (Some(_want), Some(rc)) = (cfg.v_flag, cfg.receipts.as_ref()) {
        use crate::receipts::ReceiptValue;
        let at = "crates/spyres-next-star/src/run.rs:3912";
        rc.take(
            "new_v_flag",
            ReceiptValue::Bool(start.vel.is_some()),
            "evolve_core",
            at,
        );
        rc.take("change_v_flag", ReceiptValue::Present, "evolve_core", at);
        rc.take(
            "change_initial_v_flag",
            ReceiptValue::Present,
            "evolve_core",
            at,
        );
    }
    let t_micro = Instant::now();
    cfg.validate_eps_mdot()?;
    cfg.validate_core_edge()?;
    cfg.validate_bdf2_mix_heat()?;
    let mut cfg = cfg.clone();
    if let Some((ln_p, ln_t)) = hooks
        .as_deref()
        .and_then(crate::hooks::StarHooks::other_surface_pt)
    {
        cfg.surface = crate::surface::Surface::ConstantPt { ln_p, ln_t };
    }
    let cfg = &cfg;
    let no_screening = hooks
        .as_deref()
        .is_some_and(crate::hooks::StarHooks::disable_screening);
    let mut micro = Micro::new_with_screening(cfg, no_screening)?;
    if let Some(h) = hooks.as_deref() {
        if let Some(factors) = h
            .op_mono_factors(&micro.net.species)
            .map_err(StarError::Model)?
        {
            let kap_cfg = spyres_next_micro::KapConfig {
                zbase: cfg.zbase,
                ..cfg.kap.clone()
            };
            micro.kap = spyres_next_micro::OracleKap::new(
                &micro.eos,
                &kap_cfg,
                cfg.opacity,
            )?
            .with_op_mono_and_factors(cfg.op_mono.as_ref(), Some(factors))?
            .with_simple_es(cfg.simple_es_kap);
        }
    }
    let mut atm_micro = hook_atm_micro(cfg, &micro);
    if cfg.op_mono.as_ref().is_some_and(|c| c.is_mombarg())
        && start.n_zones() > 0
    {
        let last = start.n_zones() - 1;
        let xa_c: Vec<f64> = (0..start.x.n_species())
            .map(|s| start.x.get(s, last))
            .collect();
        micro.kap.prepare_mombarg(&xa_c)?;
    }
    // MESA's `Teff` at the photosphere inside the model, for the stopping
    // conditions.
    let phot_teff = crate::photosphere::PhotTeff::of_run(
        &cfg.surface,
        cfg.live.as_ref(),
        &micro.kap,
        &micro.net.species,
    );
    let micro_s = t_micro.elapsed().as_secs_f64();
    let t_tables = Instant::now();
    let tables = open_eos_tables(&micro, &start)?;
    let startup = Startup {
        micro_s,
        tables,
        tables_s: t_tables.elapsed().as_secs_f64(),
        threads: spyres_next_micro::pool::global().threads(),
    };
    let hook_rules = HookRules {
        alpha: hooks
            .as_deref()
            .and_then(crate::hooks::StarHooks::alpha_mlt),
        overshoot: hooks
            .as_deref()
            .and_then(crate::hooks::StarHooks::other_overshooting_scheme),
        gradt_fraction: hooks
            .as_deref()
            .and_then(crate::hooks::StarHooks::other_adjust_mlt_gradt_fraction),
        mesh_delta_factor: hooks
            .as_deref()
            .and_then(crate::hooks::StarHooks::other_mesh_delta_coeff_factor),
        other_mesh_functions: hooks
            .as_deref()
            .and_then(crate::hooks::StarHooks::other_mesh_functions),
        other_torque: hooks
            .as_deref()
            .and_then(crate::hooks::StarHooks::other_torque),
        tidal: hooks
            .as_deref()
            .and_then(crate::hooks::StarHooks::tidal_deformation),
        other_kap: hooks
            .as_deref()
            .and_then(crate::hooks::StarHooks::other_kap),
    };
    let other_wind_rule = hooks
        .as_deref()
        .and_then(crate::hooks::StarHooks::other_wind);
    let other_adjust_mdot_rule = hooks
        .as_deref()
        .and_then(crate::hooks::StarHooks::other_adjust_mdot);
    let other_timestep_rule = hooks
        .as_deref()
        .and_then(crate::hooks::StarHooks::other_timestep_limit_full);
    if !relax
        && cfg.mesa_controls.use_other_timestep_limit
        && other_timestep_rule.is_none()
    {
        return Err(StarError::Model(
            "use_other_timestep_limit = .true. requires \
             StarHooks::other_timestep_limit"
                .to_owned(),
        ));
    }
    if let Some(rc) = &cfg.receipts {
        use crate::receipts::ReceiptValue;
        let at = "crates/spyres-next-star/src/run.rs:3924";
        rc.take(
            "use_other_timestep_limit",
            ReceiptValue::Bool(cfg.mesa_controls.use_other_timestep_limit),
            "evolve_core",
            at,
        );
        if relax {
            rc.wait(
                "use_other_wind",
                "post-relax evolution with other_wind",
                "evolve_core",
                at,
            );
        } else {
            rc.take(
                "use_other_wind",
                ReceiptValue::Bool(other_wind_rule.is_some()),
                "evolve_core",
                at,
            );
        }
        if relax {
            rc.wait(
                "use_other_adjust_mdot",
                "post-relax evolution with other_adjust_mdot",
                "evolve_core",
                at,
            );
        } else {
            rc.take(
                "use_other_adjust_mdot",
                ReceiptValue::Bool(other_adjust_mdot_rule.is_some()),
                "evolve_core",
                at,
            );
        }
        if relax {
            rc.wait(
                "use_other_torque",
                "post-relax evolution with rotation",
                "evolve_core",
                at,
            );
        } else if cfg.rotation.is_none() && cfg.near_zams_rotation.is_some() {
            rc.wait(
                "use_other_torque",
                "rotation start (near_zams_rotation)",
                "evolve_core",
                at,
            );
        } else {
            rc.take(
                "use_other_torque",
                ReceiptValue::Bool(hook_rules.other_torque.is_some()),
                "evolve_core",
                at,
            );
            if cfg.rotation.is_some() {
                if let Err(violations) = rc.verify_key_taken("use_other_torque")
                {
                    return Err(StarError::Model(format!(
                        "receipt check failed when rotation turned on:\n{}",
                        crate::receipts::format_violations(&violations)
                    )));
                }
            }
        }
        record_alpha_mlt_receipt(rc, relax, hook_rules.alpha.is_some());
        if relax {
            if cfg.rotation.is_some() {
                rc.wait(
                    "surf_avg_tau_min",
                    "post-relax evolution with rotation surface averages",
                    "evolve_core",
                    at,
                );
            }
            if cfg.has_surface_avg_consumer() {
                rc.wait(
                    "surf_avg_tau",
                    "post-relax evolution with surface averages",
                    "evolve_core",
                    at,
                );
            }
        }
    }
    let (mut history, mut kept) = start_rows(&micro, &start, cfg)?;
    // Last accepted step's `dt` before `max_years_for_timestep` clips the
    // upcoming step, matching MESA's `s% dt` in `extras_start_step`
    // (`run_star_support.f90:194`).
    let mut prev_dt = start.dt;
    // MESA clips the loaded model's next step to `max_years_for_timestep`
    // (`init.f90:1052-1053`); later steps take it in the controller. The
    // start's history row keeps the step that made it.
    if cfg.mesa_controls.max_years_for_timestep > 0.0 {
        start.dt = start
            .dt
            .min(YEAR * cfg.mesa_controls.max_years_for_timestep);
    }
    // A run that goes on after a relax has had its `extras_startup`.
    let mut startup_diff: Option<bool> = None;
    if let Some(h) = hooks.as_deref_mut().filter(|_| cfg.continued.is_none()) {
        let start_cats = if h.wants_startup_net() {
            micro.evaluate(&start)?.1.eps_cats
        } else {
            Vec::new()
        };
        let report = crate::report::Report::new(
            &start,
            &micro.net.species,
            &start_cats,
            cfg.report,
        )
        .with_cgrav_surf(cfg.cgrav_surf());
        let view = crate::hooks::StartView {
            state: &start,
            species: &micro.net.species,
            report: &report,
        };
        h.startup(&view).map_err(StarError::Hook)?;
        startup_diff = h
            .startup_diffusion_enabled(&view)
            .map_err(StarError::Hook)?;
    }
    let ext_mc = other_adjust_mdot_rule.is_some() || other_wind_rule.is_some();
    let cfg_ext;
    let cfg_eff = if ext_mc {
        cfg_ext = StarConfig {
            external_mass_change: true,
            ..cfg.clone()
        };
        &cfg_ext
    } else {
        cfg
    };
    let (mut engine, mut mesh, mut budgeted) = star_engine(
        cfg_eff,
        &micro,
        start,
        &hook_rules,
        relax,
        hooks.is_some(),
    )?;
    micro
        .injected_extra_heat
        .clone_from(&mesh.injected_extra_heat);
    micro.eps_diffusion.clone_from(&mesh.eps_diffusion);
    if let Some(enabled) = startup_diff {
        match &mesh.diffusion_enabled {
            Some(flag) => flag.store(enabled, Ordering::Relaxed),
            None if enabled => {
                return Err(StarError::Hook(
                    "a hook enabled element diffusion in a run without it"
                        .to_owned(),
                ));
            }
            None => {}
        }
    }
    for r in &mut history {
        if mesh.core.is_some() && cfg.core_end_column {
            *r = r.with_table_core(None);
        }
        if mesh.env.is_some() && cfg.env_end_column {
            *r = r.with_table_env(None);
        }
        if mesh.conv_mx.is_some() {
            r.conv_mx = Some([f64::NAN; 4]);
        }
        if cfg.rotation.is_some()
            && engine.state().j_rot.is_some()
            && matches!(cfg.surface, crate::surface::Surface::TTau(_))
        {
            if let Ok(d0) = micro.evaluate(engine.state()) {
                let nz = engine.state().n_zones();
                let kap = &d0.0.kap.kap.val;
                if let Ok((avg, info)) = start_surf_avg_rotation_with_info(
                    cfg,
                    engine.state(),
                    kap.get(..nz).unwrap_or(kap),
                ) {
                    r.surf_avg_omega_div_omega_crit = Some(avg.w_div_w_crit);
                    r.surf_avg_v_rot = Some(avg.v_rot * 1.0e-5);
                    r.grav_dark = row_grav_dark(
                        engine.state(),
                        &info,
                        cfg.cgrav_surf(),
                        r.log_l,
                        r.log_teff,
                    );
                } else {
                    r.surf_avg_omega_div_omega_crit = Some(f64::NAN);
                }
            } else {
                r.surf_avg_omega_div_omega_crit = Some(f64::NAN);
            }
        }
    }
    if let Some(first) = history.first() {
        on_start(first);
    }
    if let (Some(slot), Some((s, e))) = (&mesh.plan, &kept) {
        hand_to_plan(slot, s, e, None);
    }
    let mut stop_table = if relax {
        crate::stops::Stops::default()
    } else {
        run_stops(cfg, &micro.net.species, xc_stop)?
    };
    let carried = cfg.continued.unwrap_or_default();
    let mut cum_e_err = carried.cumulative_energy_error;
    let mut last_burn_solver_steps: Option<u64> = None;
    let mut redos = Redos::default();
    let mut mdot_redo_steps = 0_u64;
    let mut steps = Vec::new();
    let t_run = Instant::now();
    let stop_kind;
    let stop;
    let mut hook_termination_code =
        crate::hooks::HookTerminationCode::FromMessage;
    let mut not_reached = None;
    // Retries over the run, for `max_number_retries` (`evolve.f90:2259`).
    let mut run_retries = carried.run_retries;
    let mut hook_retries: u64 = 0;
    let mut hook_retries_model: u64 = u64::MAX;
    let mut energy_limit_caps: u64 = 0;
    let mut energy_limit_retries: u64 = 0;
    let mut eos_health = EosHealthStats::default();
    let mut amr_stalls = crate::remesh::AmrStalls::default();
    let mut dynamical_cap_steps =
        crate::mesa_limits::DynamicalCapStats::default();
    let mut relax_notes: Vec<String> = Vec::new();
    {
        let eos_cfg = cfg.eos_config();
        if eos_cfg.use_skye
            && eos_cfg.skye.skye_solid_mixing_rule
                == spyres_eos::SkyeSolidMixingRule::Ogata
        {
            relax_notes.push(
                "skye_solid_mixing_rule: ogata uses PC for Z_j / Z_i > 4 (#2465)"
                    .to_owned(),
            );
        }
    }
    let mut energy_receipt_recorded = false;
    // `prev_Ledd` of the last accepted state, for the next step's
    // super-Eddington wind.
    let mut ledd_next: Option<f64> = None;
    if cfg.extend_net.is_some() {
        if let Some(rc) = &cfg.receipts {
            rc.wait(
                "auto_extend_net",
                "extend_net abundance/temperature trigger",
                "evolve_core",
                "crates/spyres-next-star/src/run.rs:3745",
            );
        }
    }
    // MESA's `star_adjust_net`, called by `before_step_loop` before step 1 as
    // well (`run_star_support.f90:191, 567-577`), so step 1 runs on the
    // adjusted network (`00001_...`, not `00002_...`).
    if let Some(ctl) = cfg.adjust_net.as_ref() {
        if let Some(adj) = crate::adjust_net::plan_adjust_net(
            engine.state(),
            &micro.net.species,
            ctl,
        )? {
            let cur = micro.evaluate(engine.state())?;
            crate::adjust_net::write_adjusted_net(&ctl.case_dir, &adj)?;
            let t_change = Instant::now();
            let mut new_cfg = cfg.clone();
            new_cfg.set_network(&adj.net_name);
            new_cfg.special_rates.dir = Some(ctl.case_dir.clone());
            let (new_micro, new_state, mut change) = adjust_net_state(
                cfg,
                &micro,
                &new_cfg,
                engine.state(),
                &cur.0,
            )?;
            retired.add(&engine, mesh.op_split.as_ref());
            let snap = engine.snapshot();
            let (new_engine, new_mesh, new_budgeted) = star_engine(
                &new_cfg,
                &new_micro,
                new_state,
                &hook_rules,
                relax,
                mesh.end_classes.is_some(),
            )?;
            engine = new_engine;
            carry_components(&mut engine, &snap)?;
            mesh = new_mesh;
            budgeted = new_budgeted;
            stop_table = if relax {
                crate::stops::Stops::default()
            } else {
                run_stops(&new_cfg, &new_micro.net.species, xc_stop)?
            };
            micro = new_micro;
            micro
                .injected_extra_heat
                .clone_from(&mesh.injected_extra_heat);
            micro.eps_diffusion.clone_from(&mesh.eps_diffusion);
            atm_micro = hook_atm_micro(cfg, &micro);
            kept = None;
            change.wall_s = t_change.elapsed().as_secs_f64();
            net_changes.push(change);
            first_on_new_net = true;
            pending_new_net =
                Some((adj.net_name.clone(), Some(ctl.case_dir.clone())));
            extended = Some(new_cfg);
        }
    }
    // MESA's `mstar_dot_old` for the rotational wind boost: the rate of
    // the last accepted step (`set_start_of_step_info`,
    // `evolve.f90:1774-1800`), `0` before the first.
    let mut mstar_dot_old = 0.0_f64;
    let mut was_in_implicit_wind_limit = false;
    loop {
        if stop_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
            stop_kind = StopKind::External;
            stop = format!(
                "stopped from outside at model {}",
                engine.state().model_number
            );
            break;
        }
        let cfg = extended.as_ref().unwrap_or(cfg);
        let ledd_next_before = ledd_next;
        let first_on_new_net_before = first_on_new_net;
        let pending_new_net_before = pending_new_net.clone();
        let pending_after_start_job_before = pending_after_start_job;
        let redos_before = redos;
        let rotating =
            cfg.rotation_run.is_some() && engine.state().j_rot.is_some();
        let mut step_rate: Option<MassRate> = None;
        let mut step_ledd: Option<f64> = None;
        let mut mstar_dot_now;
        if (cfg.has_active_winds() || other_wind_rule.is_some()) && rotating {
            // The start state's opacities feed both the super-Eddington
            // wind's prev_Ledd and the boost's v_div_v_crit_avg_surf.
            let d = micro.evaluate(engine.state())?;
            let kap = &d.0.kap.kap.val;
            let ledd =
                if cfg.effective_winds().super_eddington_scaling_factor > 0.0 {
                    Some(match ledd_next.take() {
                        Some(l) => l,
                        None => prev_ledd(cfg, engine.state(), kap)?,
                    })
                } else {
                    None
                };
            step_ledd = ledd;
            let rot = crate::winds::RotationalWindInputs {
                v_div_v_crit: start_v_div_v_crit(cfg, engine.state(), kap)?,
                mstar_dot_old,
            };
            let rate = if let Some(rule) = other_wind_rule.as_ref() {
                wind_mass_rate_with_hook::<Exact>(
                    cfg,
                    engine.state(),
                    &micro.net.species,
                    ledd,
                    Some(rot),
                    Some(rule),
                )?
            } else {
                wind_mass_rate_rotating(
                    cfg,
                    engine.state(),
                    &micro.net.species,
                    ledd,
                    rot,
                )?
            };
            mstar_dot_now = rate.as_ref().map_or(0.0, |r| r.mdot);
            step_rate = rate.clone();
            apply_mass_rate(&mut engine, mesh.rot_mstar_dot.as_ref(), rate)?;
        } else if cfg.has_active_winds() || other_wind_rule.is_some() {
            let rate =
                if cfg.effective_winds().super_eddington_scaling_factor > 0.0 {
                    // From the last accepted state's row microphysics, or a
                    // fresh evaluation of the start (or of a state a hook
                    // changed); held over the step's retries, as MESA's.
                    let ledd = if let Some(l) = ledd_next.take() {
                        l
                    } else {
                        let d = micro.evaluate(engine.state())?;
                        prev_ledd(cfg, engine.state(), &d.0.kap.kap.val)?
                    };
                    step_ledd = Some(ledd);
                    if let Some(rule) = other_wind_rule.as_ref() {
                        wind_mass_rate_with_hook::<Exact>(
                            cfg,
                            engine.state(),
                            &micro.net.species,
                            Some(ledd),
                            None,
                            Some(rule),
                        )?
                    } else {
                        wind_mass_rate_ledd(
                            cfg,
                            engine.state(),
                            &micro.net.species,
                            ledd,
                        )?
                    }
                } else if let Some(rule) = other_wind_rule.as_ref() {
                    wind_mass_rate_with_hook::<Exact>(
                        cfg,
                        engine.state(),
                        &micro.net.species,
                        None,
                        None,
                        Some(rule),
                    )?
                } else {
                    wind_mass_rate(cfg, engine.state(), &micro.net.species)?
                };
            mstar_dot_now = rate.as_ref().map_or(0.0, |r| r.mdot);
            step_rate = rate.clone();
            apply_mass_rate(&mut engine, mesh.rot_mstar_dot.as_ref(), rate)?;
        } else {
            mstar_dot_now = 0.0;
            if let Some(slot) = &mesh.rot_mstar_dot {
                slot.store(0.0_f64.to_bits(), Ordering::Release);
            }
            if let Some(rc) = &cfg.receipts {
                // No wind and no prescribed rate: the values that say so.
                if rc.claim_winds_record() {
                    record_wind_receipts(cfg, false);
                }
            }
        }
        if let Some(adj_rule) = other_adjust_mdot_rule.as_ref() {
            let st = engine.state();
            let mstar_g: f64 = st.dm.iter().sum::<f64>() + st.inner.m;
            let r_surf_cm = Exact::exp(st.ln_r[0]);
            let acc_j_in = step_rate.as_ref().map_or_else(
                || {
                    if cfg.use_accreted_material_j {
                        cfg.accreted_material_j
                    } else {
                        0.0
                    }
                },
                |r| r.accreted_j,
            );
            let view = crate::hooks::OtherAdjustMdotView {
                mstar_g,
                photosphere_r_rsun: r_surf_cm / R_SUN,
                cgrav: spyres_next_micro::consts::STANDARD_CGRAV,
                mstar_dot: mstar_dot_now,
                accreted_material_j: acc_j_in,
                state: st,
            };
            let out = adj_rule(&view).map_err(StarError::Model)?;
            if !out.mstar_dot.is_finite()
                || !out.accreted_material_j.is_finite()
            {
                return Err(StarError::Model(format!(
                    "other_adjust_mdot returned non-finite value \
                     (mstar_dot={}, accreted_material_j={})",
                    out.mstar_dot, out.accreted_material_j
                )));
            }
            let rate = if out.mstar_dot == 0.0 {
                None
            } else {
                Some(MassRate {
                    mdot: out.mstar_dot,
                    accreted_x: accreted_x(
                        cfg,
                        st,
                        &micro.net.species,
                        out.mstar_dot,
                    )?,
                    accreted_j: if cfg.use_accreted_material_j {
                        out.accreted_material_j
                    } else {
                        0.0
                    },
                })
            };
            mstar_dot_now = out.mstar_dot;
            step_rate = rate.clone();
            apply_mass_rate(&mut engine, mesh.rot_mstar_dot.as_ref(), rate)?;
        }
        let before = *engine.work();
        let j_start = mesh
            .j_ledger
            .as_ref()
            .map(|_| crate::rotation::total_angular_momentum(engine.state()));
        let redone_before = *engine.redone_work();
        let backoffs0 = engine.eval_backoffs();
        if let Some(h) = hooks.as_deref_mut() {
            if h.edits_start_step() {
                let kap_base = if let Some((_, (d, _))) = kept.as_ref() {
                    d.kap.kap.val.last().copied().unwrap_or(f64::NAN)
                } else {
                    micro
                        .evaluate(engine.state())?
                        .0
                        .kap
                        .kap
                        .val
                        .last()
                        .copied()
                        .unwrap_or(f64::NAN)
                };
                let view = crate::hooks::StartStepView {
                    state: engine.state(),
                    species: &micro.net.species,
                    dt: engine.state().dt,
                    prev_dt,
                    kap_base,
                };
                let start_edit =
                    h.start_step_edit(&view).map_err(StarError::Hook)?;
                if !start_edit.is_empty() {
                    apply_start_step_edit(&mut engine, &start_edit)?;
                    kept = None;
                }
            }
        }
        let prev = engine.state().clone();
        maybe_reset_cum_e_err(
            cfg.reset_cum_e_err_below_age_yr,
            prev.age,
            &mut cum_e_err,
        );
        let generation = mesh.generation.load(Ordering::Acquire);
        let t0 = Instant::now();
        let tm0 = timers::snapshot();
        let ct0 = timers::counts();
        let tr0 = spyres_next_eos::store::tile_reads();
        let cap = stop_table.age_cap(engine.state().age, engine.state().dt);
        if cap.is_some_and(|c| c <= 0.0) {
            stop_kind = StopKind::CaseStop;
            stop = "max_age: the age is reached, no step left \
                    (evolve.f90:1830-1836)"
                .to_owned();
            break;
        }
        let hooks_redo = hooks.as_deref().is_some_and(|h| h.redoes());
        let mdot_redo_on = cfg.implicit_mdot.max_mdot_redo_cnt > 0;
        let mstar_dot_old_before = mstar_dot_old;
        let was_in_limit_before = was_in_implicit_wind_limit;
        // External `StarHooks` state is not snapshotted by `Engine::snapshot`.
        let need_dt_hook_snap = other_timestep_rule.is_some();
        let energy_snap = ((cfg.energy_check
            && cfg.mesa_limits
            && !relax
            && cfg
                .mesa_controls
                .hard_limit_for_rel_error_in_energy_conservation
                > 0.0)
            || need_dt_hook_snap)
            .then(|| engine.snapshot());
        let mut mdot_ctx = mdot_redo_on.then(|| {
            let generations = if engine.state().model_number == 0 {
                1
            } else {
                2
            };
            let loop_state = crate::winds::MdotRedoLoop::new(
                cfg.implicit_mdot,
                mstar_dot_now,
                mstar_dot_old,
                was_in_implicit_wind_limit,
                generations,
            );
            let cur_accreted_j =
                step_rate.as_ref().map_or(0.0, |r| r.accreted_j);
            MdotRedoCtx {
                cfg,
                micro: &micro,
                other_wind: other_wind_rule.as_ref(),
                other_adjust_mdot: other_adjust_mdot_rule.as_ref(),
                rot_mstar_dot: mesh.rot_mstar_dot.as_ref(),
                rotating,
                mstar_dot_old,
                initial_rate: step_rate.clone(),
                cur_mdot: loop_state.first_try_mdot(),
                cur_accreted_j,
                ledd: step_ledd,
                loop_state,
                was_in_limit_prev: was_in_implicit_wind_limit,
                generations,
            }
        });
        if let Some(ctx) = mdot_ctx.as_ref() {
            if ctx.loop_state.ignored_first_step() {
                let first_rate =
                    ctx.first_try_rate(engine.state(), &micro.net.species)?;
                mstar_dot_now = ctx.cur_mdot;
                apply_mass_rate(
                    &mut engine,
                    mesh.rot_mstar_dot.as_ref(),
                    first_rate,
                )?;
            }
        }
        let hooks_adjust = hooks.as_deref().is_some_and(|h| h.has_adjust_try());
        let outcome = if hooks_adjust {
            if let Some(h) = hooks.as_deref_mut() {
                let min_dt = cfg.min_dt_s.max(1.0e-20);
                step_with_adjust_try(
                    &mut engine,
                    h,
                    &mesh.hold_plan,
                    min_dt,
                    cfg.relax_max_number_retries,
                )
            } else {
                engine.step()
            }
        } else if stop_table.can_redo()
            || cap.is_some()
            || hooks_redo
            || mdot_redo_on
        {
            let r = step_checked(
                &mut engine,
                &stop_table,
                (&micro.net.species, phot_teff.as_ref(), cfg.cgrav_surf()),
                cfg.report,
                cap,
                &mut redos,
                hooks.as_deref_mut(),
                mdot_ctx.as_mut(),
            );
            if let Some(ctx) = mdot_ctx.as_ref() {
                mstar_dot_now = ctx.cur_mdot;
                was_in_implicit_wind_limit =
                    ctx.loop_state.was_in_implicit_wind_limit();
            }
            r
        } else {
            engine.step()
        };
        // Why each rolled-back try of this step was rejected, for the
        // diagnostics column (only when the diagnostics are on).
        if crate::diag::enabled() && !engine.step_rejections().is_empty() {
            let why: Vec<String> = engine
                .step_rejections()
                .iter()
                .map(|(dt, cause)| format!("dt {dt:.4e} s: {cause}"))
                .collect();
            crate::diag::set("rejected", why.join(" | "));
        }
        let tiles = spyres_next_eos::store::tile_reads().since(tr0);
        let tm1 = timers::snapshot();
        let ct1 = timers::counts();
        let wall = t0.elapsed().as_secs_f64();
        let t_post = Instant::now();
        let (dt, assessment) = match outcome {
            Ok(StepOutcome::Accepted {
                dt,
                next_dt,
                assessment,
            }) => {
                record_ratios(&assessment, next_dt / dt);
                if mdot_ctx.as_ref().is_some_and(|ctx| {
                    ctx.loop_state.mdot_redo_cnt() > 0
                        || ctx.loop_state.iwind_redo_cnt() > 0
                }) {
                    mdot_redo_steps += 1;
                }
                mstar_dot_old = mstar_dot_now;
                (dt, assessment)
            }
            Ok(StepOutcome::Terminated { reason }) => {
                stop_kind = StopKind::OtherTermination;
                stop = format!("terminated: {reason}");
                break;
            }
            Err(spyres_next_engine::EngineError::Component {
                component: "receipts",
                message,
            }) => {
                return Err(StarError::Model(message));
            }
            Err(e) => {
                stop_kind = StopKind::EngineError;
                stop = format!("engine error: {e}");
                break;
            }
        };
        if let Ok(mut held) = mesh.amr_stalls.lock() {
            amr_stalls.merge(std::mem::take(&mut *held));
        }
        if let Ok(mut held) = mesh.dynamical_stats.lock() {
            dynamical_cap_steps.merge(std::mem::take(&mut *held));
        }
        let w = diff(engine.work(), &before);
        let (new_net_name, new_net_dir) = pending_new_net
            .take()
            .map_or((None, None), |(n, d)| (Some(n), d));
        let mut rec = StepRecord {
            model: engine.state().model_number,
            net_changed: std::mem::take(&mut first_on_new_net),
            new_net_name,
            new_net_dir,
            dt,
            wall_s: wall,
            work: w,
            limiting: budgeted_limiting(&assessment, &budgeted),
            timers: std::array::from_fn(|i| tm1[i] - tm0[i]),
            tiles,
            counts: std::array::from_fn(|i| ct1[i] - ct0[i]),
            energy: None,
            total_energy: f64::NAN,
            nuc_heating: f64::NAN,
            row: (0.0, None),
            post_s: 0.0,
            row_glc_calls: 0,
            remap: None,
            ledger: None,
            form_overridden: crate::physics::accretion_form(
                cfg.energy_form,
                cfg.accrete_total_energy,
                engine.products().mass_map.as_ref(),
            ) != cfg.energy_form,
            scheme: None,
            burn_scheme: mesh
                .burn
                .as_ref()
                .and_then(|s| s.lock().ok().and_then(|mut g| g.take())),
            core_edge: mesh
                .edge
                .as_ref()
                .and_then(|s| s.lock().ok().and_then(|g| *g)),
            eps_mdot_ms: 0.0,
            eval_backoffs: engine.eval_backoffs() - backoffs0,
            after_start_job: std::mem::take(&mut pending_after_start_job),
            extra_history: Vec::new(),
            angular_momentum: mesh.j_ledger.as_ref().zip(j_start).map(
                |(l, j0)| {
                    (
                        j0,
                        l.take_step(),
                        crate::rotation::total_angular_momentum(engine.state()),
                    )
                },
            ),
        };
        let eps_mdot_step = mesh
            .eps_mdot
            .as_ref()
            .and_then(|s| s.lock().ok().and_then(|mut g| g.take()));
        rec.eps_mdot_ms = eps_mdot_step.as_ref().map_or(0.0, |em| em.eval_ms);
        let scheme = mesh
            .bdf
            .as_ref()
            .and_then(|s| s.lock().ok().and_then(|g| g.clone()));
        rec.scheme = scheme.as_ref().map(|s| {
            if s.terms.is_some() {
                "bdf2"
            } else {
                s.reason
            }
        });
        let remeshed_accepted = engine.remeshed_start().is_some();
        let (start, remap_step) = accepted_step_start(
            &prev,
            generation,
            mesh.generation.load(Ordering::Acquire),
            remeshed_accepted,
            mesh.remap.as_ref(),
        );
        if let Some(slot) = &mesh.rti_alpha {
            let nz_acc = engine.state().n_zones();
            let raw = slot
                .lock()
                .map_err(|_| {
                    StarError::Model("rti_alpha lock poisoned".into())
                })?
                .clone();
            check_rti_alpha_len(&raw, nz_acc)?;
            if raw.len() == nz_acc {
                engine.set_accepted_field(
                    crate::rti::ALPHA_FIELD,
                    "star-rti",
                    spyres_next_engine::state::RemapPolicy::Conserved,
                    raw,
                )?;
            }
        }
        let same_mesh = matches!(start, Start::Same(_));
        let split = accepted_split(
            mesh.op_split.as_ref(),
            &micro,
            engine.state(),
            (prev.age, dt),
        )?;
        if let Some(o) = mesh.op_split.as_ref() {
            if let Ok(r) = o.record() {
                if r.cells.len() == engine.state().n_zones()
                    && r.key == Some((prev.age, dt))
                {
                    let sum: u64 = r
                        .num_iters
                        .iter()
                        .map(|&n| u64::try_from(n).unwrap_or(u64::MAX))
                        .sum();
                    last_burn_solver_steps = Some(sum);
                }
            }
        }
        let burn_eps =
            accepted_burn_row_eps(mesh.burn_record.as_ref(), engine.state());
        let (cur_eval, exact) = measure(
            &micro,
            cfg,
            &engine,
            kept.as_ref(),
            start,
            steps.len() as u64,
            &mut rec,
            scheme.as_ref(),
            eps_mdot_step.as_ref(),
            split.as_ref(),
            burn_eps.as_deref(),
        )?;
        // MESA's `check_rel_error_in_energy` (`timestep.f90:2023-2043`)
        // using the step's conservative residual `rec.energy?.1 * dt / E_end`.
        let soft_e =
            cfg.mesa_controls.limit_for_rel_error_in_energy_conservation;
        let hard_e = cfg
            .mesa_controls
            .hard_limit_for_rel_error_in_energy_conservation;
        let rel_step_e =
            rec.energy.map(|e| (e.1 * rec.dt / rec.total_energy).abs());
        if !energy_receipt_recorded {
            if let Some(rc) = &cfg.receipts {
                use crate::receipts::ReceiptValue;
                let at = "crates/spyres-next-star/src/run.rs:4225";
                let routine = "check_rel_error_in_energy";
                if relax {
                    rc.wait(
                        "limit_for_rel_error_in_energy_conservation",
                        "doing_relax (timestep.f90:2031)",
                        routine,
                        at,
                    );
                    rc.wait(
                        "hard_limit_for_rel_error_in_energy_conservation",
                        "doing_relax (timestep.f90:2031)",
                        routine,
                        at,
                    );
                } else if !cfg.energy_check {
                    rc.wait(
                        "limit_for_rel_error_in_energy_conservation",
                        "energy_check off",
                        routine,
                        at,
                    );
                    rc.wait(
                        "hard_limit_for_rel_error_in_energy_conservation",
                        "energy_check off",
                        routine,
                        at,
                    );
                } else if let Some(v) = rel_step_e.filter(|x| x.is_finite()) {
                    let _ = v;
                    rc.take(
                        "limit_for_rel_error_in_energy_conservation",
                        ReceiptValue::Float(soft_e),
                        routine,
                        at,
                    );
                    rc.take(
                        "hard_limit_for_rel_error_in_energy_conservation",
                        ReceiptValue::Float(hard_e),
                        routine,
                        at,
                    );
                } else {
                    rc.wait(
                        "limit_for_rel_error_in_energy_conservation",
                        "energy error not measured on step",
                        routine,
                        at,
                    );
                    rc.wait(
                        "hard_limit_for_rel_error_in_energy_conservation",
                        "energy error not measured on step",
                        routine,
                        at,
                    );
                }
            }
            energy_receipt_recorded = true;
        }
        if cfg.energy_check && cfg.mesa_limits && !relax {
            if let Some(rel_e) = rel_step_e {
                match crate::mesa_limits::check_rel_error_in_energy(
                    rel_e, soft_e, hard_e, relax, false,
                ) {
                    crate::mesa_limits::RelEnergyVerdict::Skip
                    | crate::mesa_limits::RelEnergyVerdict::WithinLimit => {}
                    crate::mesa_limits::RelEnergyVerdict::LimitRatio(r) => {
                        let cap = (rec.dt / r).max(f64::MIN_POSITIVE);
                        let mut snap = engine.snapshot();
                        snap.state.dt = snap.state.dt.min(cap);
                        engine.restore(&snap)?;
                        kept = None;
                        energy_limit_caps += 1;
                    }
                    crate::mesa_limits::RelEnergyVerdict::Retry(why) => {
                        if let Some(mut snap) = energy_snap {
                            let factor =
                                cfg.mesa_controls.timestep_factor_for_retries;
                            let next = (rec.dt * factor).max(f64::MIN_POSITIVE);
                            snap.state.dt = snap.state.dt.min(next);
                            engine.restore(&snap)?;
                            kept = None;
                            mstar_dot_old = mstar_dot_old_before;
                            was_in_implicit_wind_limit = was_in_limit_before;
                            ledd_next = ledd_next_before;
                            first_on_new_net = first_on_new_net_before;
                            pending_new_net = pending_new_net_before;
                            restore_after_start_job(
                                &mut pending_after_start_job,
                                pending_after_start_job_before,
                            );
                            redos = redos_before;
                            if let (Some(slot), Some(b)) =
                                (&mesh.burn, rec.burn_scheme)
                            {
                                if let Ok(mut g) = slot.lock() {
                                    *g = Some(b);
                                }
                            }
                            if let (Some(slot), Some(em)) =
                                (&mesh.eps_mdot, eps_mdot_step)
                            {
                                if let Ok(mut g) = slot.lock() {
                                    *g = Some(em);
                                }
                            }
                            if let (Some(slot), Some(rm)) =
                                (&mesh.remap, remap_step)
                            {
                                if let Ok(mut g) = slot.lock() {
                                    *g = Some(rm);
                                }
                            }
                            if let (Some(l), Some((_, lost, _))) =
                                (&mesh.j_ledger, rec.angular_momentum)
                            {
                                l.restore_step(lost);
                            }
                            energy_limit_retries += 1;
                            run_retries += 1;
                            if let Some(max) = cfg
                                .max_number_retries
                                .filter(|max| run_retries > *max)
                            {
                                stop_kind = StopKind::CaseStop;
                                stop = format!(
                                    "max_number_retries: {run_retries} retries > {max} ({why}, evolve.f90:2259-2264)"
                                );
                                break;
                            }
                            continue;
                        }
                        stop_kind = StopKind::EngineError;
                        stop = format!(
                            "{why}: rel_E_err {rel_e:.3e} > {hard_e:.3e}"
                        );
                        break;
                    }
                    crate::mesa_limits::RelEnergyVerdict::Stop(msg) => {
                        stop_kind = StopKind::EngineError;
                        stop = msg;
                        break;
                    }
                }
            }
        }
        eos_health.record_step(
            engine.state().model_number,
            engine.state(),
            &cur_eval.0.eos,
        );
        if steps.is_empty() {
            if let Some(rc) = &cfg.receipts {
                if let Err(violations) = rc.verify_after_step1() {
                    return Err(StarError::Model(format!(
                        "receipt check failed after first accepted step:\n{}",
                        crate::receipts::format_violations(&violations)
                    )));
                }
            }
        }
        if cfg.remove_fallback_at_each_step {
            let st = engine.state();
            let d = engine.derived();
            let nz = st.n_zones();
            let csound: Vec<f64> = (0..nz)
                .map(|k| {
                    let rho = Exact::exp(st.ln_rho[k]);
                    let p = Exact::exp(d.eos.ln_p.val[k]);
                    (d.eos.gamma1.val[k] * p / rho).sqrt()
                })
                .collect();
            let cgrav = micro.cgrav_held();
            if let Some(k0) = crate::rti::fallback_cut_zone(
                st,
                &d.eos.e.val,
                &csound,
                &cgrav,
                cfg.fallback_check_total_energy,
                cfg.remove_fallback_speed_limit,
            ) {
                let mut lm = crate::init_mod::LoadedModel {
                    state: st.clone(),
                    header: crate::init_mod::ModHeader::default(),
                    has_mlt_vc: false,
                    cumulative_energy_error: 0.0,
                    num_retries: 0,
                    dt_next: None,
                    prev_dt: None,
                    prev_mass_g: None,
                    prev_n_shells: None,
                };
                crate::init_mod::remove_center_at(
                    &mut lm,
                    k0,
                    true,
                    cfg.remove_center_set_zero_v_center,
                )?;
                engine.set_v_center(lm.header.v_center)?;
                engine.replace_accepted_state(lm.state)?;
                kept = None;
            }
        }
        let eps_step = step_eps_nuc_with(
            &cur_eval.1.eps_nuc.val,
            split.as_ref(),
            burn_eps.as_deref(),
        );
        rec.nuc_heating = engine
            .state()
            .dm
            .iter()
            .zip(&eps_step)
            .map(|(dm, e)| dm * e)
            .sum();
        if let Some(slot) = &mesh.plan {
            hand_to_plan(slot, engine.state(), &cur_eval, exact.as_deref());
        }
        let (mut row, row_glc_calls) = micro.history_row(
            engine.state(),
            dt,
            &cur_eval,
            cfg.conv,
            // A redone try leaves no trace (`TryAction::Redo`): MESA counts
            // no retry for it and its solver counts restart
            // (`evolve.f90:2148-2173`).
            {
                let r = diff(engine.redone_work(), &redone_before);
                (
                    w.iterations - r.iterations,
                    (w.tries - r.tries).saturating_sub(1),
                )
            },
            (
                mesh.core.is_none() || cfg.core_end_column,
                mesh.env.is_none() || cfg.env_end_column,
            ),
        )?;
        rec.row_glc_calls = row_glc_calls;
        if let crate::surface::Surface::TTau(s) = &cfg.surface {
            let tau_factor = cfg
                .live
                .as_ref()
                .map_or(s.tau_factor, |l| l.get().tau_factor);
            if tau_factor < 1.0 {
                // MESA's `log_Teff`, `safe_log10(s% Teff)` with `Teff` at
                // the photosphere inside the model (`history.f90:1699-1700`).
                row.log_teff = Exact::log10(
                    crate::photosphere::teff::<Exact>(
                        engine.state(),
                        &cur_eval.0.kap.kap.val,
                        (tau_factor, s.tau_base),
                    )
                    .max(1e-99),
                );
            }
        }
        let tstart_eps_cats = if let Some(o) = &mesh.op_split {
            let r = o.record().map_err(|e| StarError::Model(e.to_string()))?;
            if r.key == Some((prev.age, dt))
                && r.cells.len() == engine.state().n_zones()
            {
                micro.split_burn_tstart_eps_cats(
                    &r,
                    &cur_eval.1.eps_cats,
                    engine.state().model_number,
                )?
            } else {
                None
            }
        } else {
            None
        };
        apply_split_burn_history_booking(
            &mut row,
            &engine.state().dm,
            &eps_step,
            &cur_eval.1.eps_cats,
            tstart_eps_cats.as_deref(),
        );
        if crate::diag::edge_probe() && rec.dt > 0.0 {
            let cur = engine.state();
            let k_edge = crate::diag::core_edge();
            if k_edge != usize::MAX
                && k_edge < cur.n_zones()
                && prev.n_zones() == cur.n_zones()
            {
                if let Some(fast) = micro.eos.fast() {
                    if let Ok(eps_x) =
                        crate::element_diffusion::transport::eps_diffusion(
                            fast,
                            cur,
                            &prev.x,
                            cur.x.n_species(),
                            rec.dt,
                        )
                    {
                        let dl_mix: f64 = (k_edge..cur.n_zones())
                            .map(|k| cur.dm[k] * eps_x[k])
                            .sum();
                        let l_core = cur.lum[k_edge];
                        let ratio = if l_core.abs() > 0.0 {
                            dl_mix / l_core
                        } else {
                            f64::NAN
                        };
                        crate::diag::set(
                            "dl_mix_probe",
                            format!(
                                "model={} k_edge={k_edge} dL_mix={dl_mix:+.4e} \
                                 L_core={l_core:.4e} ratio={ratio:+.4e}",
                                cur.model_number
                            ),
                        );
                    }
                }
            }
        }
        if let Some(c) = &mesh.core {
            let core = c.lock().map_or(f64::NAN, |mut g| {
                core::mem::replace(&mut *g, f64::NAN)
            });
            row = if cfg.core_end_column {
                row.with_table_core(Some(core))
            } else {
                row.with_core(core)
            };
        }
        if let Some(c) = &mesh.conv_mx {
            row.conv_mx = Some(c.lock().map_or([f64::NAN; 4], |mut g| {
                core::mem::replace(&mut *g, [f64::NAN; 4])
            }));
        }
        if let Some(e) = &mesh.env {
            let env = e.lock().map_or(f64::NAN, |mut g| {
                core::mem::replace(&mut *g, f64::NAN)
            });
            row = if cfg.env_end_column {
                row.with_table_env(Some(env))
            } else {
                row.with_env(env)
            };
        }
        if let (Some((rot, _)), Some(_), crate::surface::Surface::TTau(ts)) = (
            cfg.rotation.as_ref(),
            engine.state().j_rot.as_deref(),
            &cfg.surface,
        ) {
            let nz = engine.state().n_zones();
            let kap = &cur_eval.0.kap.kap.val;
            match crate::rotation_relax::relax_surface_averages::<Exact>(
                engine.state(),
                kap.get(..nz).unwrap_or(kap),
                ts.tau_surf(),
                spyres_next_micro::consts::STANDARD_CGRAV,
                &rot.controls,
                cfg.surf_avg_window(),
            ) {
                Ok((avg, info)) => {
                    row.surf_avg_omega_div_omega_crit = Some(avg.w_div_w_crit);
                    row.surf_avg_v_rot = Some(avg.v_rot * 1.0e-5);
                    row.grav_dark = row_grav_dark(
                        engine.state(),
                        &info,
                        cfg.cgrav_surf(),
                        row.log_l,
                        row.log_teff,
                    );
                    if rot.controls.w_div_wc_flag {
                        eprintln!(
                            "rot_step m={} surf_avg_omega_div_omega_crit={:.6} \
                             w_div_w_crit_roche1={:.6}",
                            engine.state().model_number,
                            avg.w_div_w_crit,
                            info.w[0],
                        );
                    }
                }
                Err(_) => {
                    row.surf_avg_omega_div_omega_crit = Some(f64::NAN);
                }
            }
        }
        let burn_he_conv = match &mesh.burn_he_conv {
            Some(b) => Some(*b.lock().map_err(|_| {
                StarError::Model("burn_he_conv lock poisoned".to_owned())
            })?),
            None => None,
        };
        let first_model = steps.is_empty() && cfg.continued.is_none();
        let verdict = accepted_verdict(
            &stop_table,
            cfg,
            (engine.state(), &micro.net.species, phot_teff.as_ref()),
            (
                &eps_step,
                &cur_eval.1.eps_cats,
                cur_eval.0.eos.ln_p.val.first().copied().unwrap_or(f64::NAN),
            ),
            (burn_he_conv, first_model),
            &rec,
            &mut cum_e_err,
        );
        let report = crate::report::Report::new(
            engine.state(),
            &micro.net.species,
            &cur_eval.1.eps_cats,
            cfg.report,
        )
        .with_cgrav_surf(cfg.cgrav_surf());
        row.fe_core_mass = report.fe_core_mass()?;
        row.he_core_mass = report.he_core_mass()?;
        row.fe_core_infall = report.fe_core_infall()? * 1e-5;
        fill_output_only_row_fields(
            &mut row,
            engine.state(),
            &micro.net.species,
            &cur_eval,
            &report,
            cfg,
            &micro.cgrav_held(),
        )?;
        if cfg.energy_check
            && rec.total_energy.is_finite()
            && rec.total_energy != 0.0
        {
            row.rel_run_e_err = Some(cum_e_err / rec.total_energy);
        }
        rec.post_s = t_post.elapsed().as_secs_f64();
        run_retries += row.num_retries;
        if row.num_retries > 0 {
            if let Some(slot) = &mesh.hold_until_model {
                let until = row
                    .model_number
                    .saturating_add(cfg.num_steps_to_hold_mesh_after_retry);
                slot.fetch_max(until, Ordering::Relaxed);
            }
        }
        if let Some(max) =
            cfg.max_number_retries.filter(|max| run_retries > *max)
        {
            // MESA ends the run at the retry that passes the limit, before
            // the step is accepted (`evolve.f90:2259-2264`), so the step
            // is not recorded.
            stop_kind = StopKind::CaseStop;
            stop = format!(
                "max_number_retries: {run_retries} retries > {max} \
                 (evolve.f90:2259-2264)"
            );
            break;
        }
        let mut other_dt_cap: Option<f64> = None;
        if let Some(rule) = &other_timestep_rule {
            let v_rot_avg_surf = match (
                cfg.rotation.as_ref(),
                engine.state().j_rot.as_ref(),
                &cfg.surface,
            ) {
                (Some((rot, _)), Some(_), crate::surface::Surface::TTau(t)) => {
                    let (avg, _) =
                        crate::rotation_relax::relax_surface_averages::<Exact>(
                            engine.state(),
                            &cur_eval.0.kap.kap.val,
                            t.tau_surf(),
                            spyres_next_micro::consts::STANDARD_CGRAV,
                            &rot.controls,
                            cfg.surf_avg_window(),
                        )
                        .map_err(StarError::Model)?;
                    Some(avg.v_rot)
                }
                _ => None,
            };
            let ln_t_start: &[f64] = engine.remeshed_start().map_or_else(
                || {
                    energy_snap
                        .as_ref()
                        .map_or(engine.state().ln_t.as_slice(), |s| {
                            s.state.ln_t.as_slice()
                        })
                },
                |(rs, _)| rs.ln_t.as_slice(),
            );
            let cur_hook_retries = if hook_retries_model == prev.model_number {
                hook_retries
            } else {
                0
            };
            let model =
                i64::try_from(engine.state().model_number).unwrap_or(i64::MAX);
            let skip_hard_limit = mesh
                .retry_hold
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .skip_hard_limits(&cfg.mesa_controls, model);
            let view_dt = crate::hooks::OtherTimestepView {
                state: engine.state(),
                species: &micro.net.species,
                ln_t_start,
                dt,
                dt_next: engine.state().dt,
                // MESA's `s% num_retries` is the cumulative run retry count
                // (not per-step): `other_physics_hooks` hits the forced retry
                // once at model 29 (`out.txt:47`), then `check_dlgT_change` at
                // model 42 (`out.txt:61`), matching 2 total retries.
                num_retries: run_retries + row.num_retries,
                mdot: mstar_dot_now,
                mdot_old: mstar_dot_old_before,
                num_rotation_solver_steps: 0,
                skip_hard_limit,
                v_rot_avg_surf,
            };
            match rule(&view_dt).map_err(StarError::Hook)? {
                crate::hooks::OtherTimestepDecision::KeepGoing => {}
                crate::hooks::OtherTimestepDecision::Cap(cap) => {
                    if !(cap.is_finite() && cap > 0.0) {
                        return Err(StarError::Hook(format!(
                            "other_timestep_limit gave invalid cap {cap:e} s"
                        )));
                    }
                    // Apply the engine's own `min_timestep_factor` floor
                    // (`timestep.f90:354-355`; engine default 0.5, MESA 0.8).
                    let cap = if cfg.mesa_controls.min_timestep_factor > 0.0 {
                        cap.max(cfg.mesa_controls.min_timestep_factor * rec.dt)
                    } else {
                        cap
                    };
                    other_dt_cap = Some(cap);
                }
                crate::hooks::OtherTimestepDecision::Retry(why) => {
                    if let Some(mut snap) = energy_snap {
                        eprintln!(
                            "other_timestep_limit retry model={model} dt={:.3e} s (run_retries={}): {why}",
                            rec.dt,
                            run_retries + 1
                        );
                        hook_retries_model = prev.model_number;
                        hook_retries = cur_hook_retries + 1;
                        let factor =
                            cfg.mesa_controls.timestep_factor_for_retries;
                        let next = (rec.dt * factor).max(f64::MIN_POSITIVE);
                        snap.state.dt = snap.state.dt.min(next);
                        engine.restore(&snap)?;
                        mesh.retry_hold
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .record_retry(model, cfg.mesa_controls.retry_hold);
                        kept = None;
                        mstar_dot_old = mstar_dot_old_before;
                        was_in_implicit_wind_limit = was_in_limit_before;
                        ledd_next = ledd_next_before;
                        first_on_new_net = first_on_new_net_before;
                        restore_after_start_job(
                            &mut pending_after_start_job,
                            pending_after_start_job_before,
                        );
                        redos = redos_before;
                        if let (Some(slot), Some(b)) =
                            (&mesh.burn, rec.burn_scheme)
                        {
                            if let Ok(mut g) = slot.lock() {
                                *g = Some(b);
                            }
                        }
                        if let (Some(slot), Some(em)) =
                            (&mesh.eps_mdot, eps_mdot_step)
                        {
                            if let Ok(mut g) = slot.lock() {
                                *g = Some(em);
                            }
                        }
                        if let (Some(slot), Some(rm)) =
                            (&mesh.remap, remap_step)
                        {
                            if let Ok(mut g) = slot.lock() {
                                *g = Some(rm);
                            }
                        }
                        if let (Some(l), Some((_, lost, _))) =
                            (&mesh.j_ledger, rec.angular_momentum)
                        {
                            l.restore_step(lost);
                        }
                        run_retries += 1;
                        if let Some(max) = cfg
                            .max_number_retries
                            .filter(|max| run_retries > *max)
                        {
                            stop_kind = StopKind::CaseStop;
                            stop = format!(
                                "max_number_retries: {run_retries} retries > {max} ({why}, other_timestep_limit)"
                            );
                            break;
                        }
                        continue;
                    }
                    return Err(StarError::Hook(format!(
                        "other_timestep_limit requested retry without snapshot: {why}"
                    )));
                }
            }
        }
        if hook_retries_model == prev.model_number {
            hook_retries = 0;
            hook_retries_model = u64::MAX;
        }
        prev_dt = rec.dt;
        if stop_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
            if let Some(h) = hooks.as_deref() {
                rec.extra_history = h.extra_history_columns();
            }
            on_step(&row, &rec, engine.state());
            history.push(row);
            steps.push(rec);
            stop_kind = StopKind::External;
            stop = format!(
                "stopped from outside at model {}",
                engine.state().model_number
            );
            break;
        }
        if let Some((g, at)) = cfg
            .not_reached
            .iter()
            .find_map(|g| g.met_on(&row, engine.state()).map(|at| (g, at)))
        {
            if let Some(h) = hooks.as_deref() {
                rec.extra_history = h.extra_history_columns();
            }
            on_step(&row, &rec, engine.state());
            history.push(row);
            steps.push(rec);
            stop_kind = StopKind::NotReached;
            stop = format!(
                "not reached: {} acts from here ({:?}{at}); {}",
                g.control, g.reach, g.lacks
            );
            not_reached = Some(g.clone());
            break;
        }
        // MESA's built-in stops (do_check_limits) first, then the
        // lab's step limits.
        let built_in = verdict_stop(verdict)
            .or_else(|| stop_reason(cfg, steps.len() + 1, max_steps));
        let mut edit = crate::hooks::StepEdit::default();
        if let Some(h) = hooks.as_deref_mut() {
            let gyre_inputs = if h.wants_gyre_step(engine.state().model_number)
            {
                let eos_arc =
                    ledoux_eos_arc(&micro).map_err(StarError::Model)?;
                let brunt_b = crate::ledoux_term::composition_term::<Exact>(
                    engine.state(),
                    &cur_eval.0,
                    &eos_arc,
                    cfg.brunt_b_smoothing,
                )
                .map_err(StarError::Model)?;
                let r_surf = Exact::exp(engine.state().ln_r[0]);
                let r_phot_cm = match &cfg.surface {
                    crate::surface::Surface::TTau(s) => {
                        let tau_factor = cfg
                            .live
                            .as_ref()
                            .map_or(s.tau_factor, |l| l.get().tau_factor);
                        if tau_factor < 1.0 {
                            crate::photosphere::phot_profile::<Exact>(
                                engine.state(),
                                &cur_eval.0.kap.kap.val,
                                s.relation,
                                (tau_factor, s.tau_base),
                                false,
                            )
                            .map_err(StarError::Model)?
                            .ratio
                                * r_surf
                        } else {
                            r_surf
                        }
                    }
                    _ => r_surf,
                };
                let eps_grav = if dt <= 0.0 {
                    None
                } else if same_mesh
                    && prev.n_zones() == engine.state().n_zones()
                {
                    Some(step_eps_grav(
                        &micro,
                        &prev,
                        None,
                        engine.state(),
                        &cur_eval.0,
                        kept.as_ref(),
                        dt,
                    )?)
                } else if let Some((s1, d1)) = engine.remeshed_start() {
                    if s1.n_zones() == engine.state().n_zones() {
                        let d1_at = at_state(s1, d1);
                        Some(step_eps_grav(
                            &micro,
                            s1,
                            Some(&d1_at),
                            engine.state(),
                            &cur_eval.0,
                            None,
                            dt,
                        )?)
                    } else {
                        None
                    }
                } else {
                    None
                };
                let omega_rot = cfg.rotation.as_ref().and_then(|(sr, _)| {
                    crate::rotation::state_omega::<Exact>(
                        engine.state(),
                        &sr.controls,
                    )
                });
                Some((brunt_b, r_phot_cm, eps_grav, omega_rot))
            } else {
                None
            };
            let pulse_fn = |b: &crate::pulse_atm::AtmBuild| {
                let (Some(t), Some(m)) = (live_t_tau(cfg), atm_micro.as_ref())
                else {
                    return Err("pulsation data with the atmosphere needs a                                 T_tau boundary and the fast EOS"
                        .to_owned());
                };
                crate::pulse_atm::pulse_atm(
                    m,
                    &t,
                    engine.state(),
                    (&cur_eval.0.eos.ln_p.val, &cur_eval.0.kap.kap.val),
                    b,
                )
            };
            let gyre_aux = gyre_inputs.as_ref().map(
                |(brunt_b, r_phot_cm, eps_grav, omega_rot)| {
                    crate::hooks::GyreAux {
                        brunt_b,
                        conv: cfg.conv,
                        r_phot_cm: *r_phot_cm,
                        eps_grav: eps_grav.as_deref(),
                        omega_rot: omega_rot.as_deref(),
                    }
                },
            );
            let drag_energy_total =
                step_drag_energy_total(engine.state(), cfg, dt);
            let view = crate::hooks::FinishView {
                state: engine.state(),
                species: &micro.net.species,
                derived: &cur_eval.0,
                net: &cur_eval.1,
                row: &row,
                report: &report,
                pulse: Some(crate::pulse_atm::PulseSource(&pulse_fn)),
                gyre_aux,
                drag_energy_total,
            };
            let checked = if built_in.is_none() {
                h.check_model(&view).map_err(StarError::Hook)?
            } else {
                crate::hooks::StepAction::Continue
            };
            let stopping = built_in.is_some()
                || matches!(checked, crate::hooks::StepAction::Terminate(_));
            let finished =
                h.finish_step(&view, stopping).map_err(StarError::Hook)?;
            rec.extra_history = h.extra_history_columns();
            on_step(&row, &rec, engine.state());
            history.push(row);
            steps.push(rec);
            if built_in.is_none() {
                if let crate::hooks::StepAction::Terminate(why) =
                    if stopping { checked } else { finished }
                {
                    stop_kind = StopKind::CaseHook;
                    stop = format!("case hook: {why}");
                    hook_termination_code = h.termination_code();
                    break;
                }
                edit = h.edit_step(&view).map_err(StarError::Hook)?;
                if let Some(cap) = other_dt_cap {
                    edit.max_dt =
                        Some(edit.max_dt.map_or(cap, |cur| cur.min(cap)));
                }
            }
        } else {
            on_step(&row, &rec, engine.state());
            history.push(row);
            steps.push(rec);
        }
        if let Some((kind, why)) = built_in {
            stop_kind = kind;
            stop = why;
            break;
        }
        // `after_step_loop` (`run_star_support.f90:752-757`): after the
        // step's stops and hooks, a run without rotation whose
        // `L_nuc_burn_total / L_phot` reaches `Lnuc_div_L_zams_limit`
        // turns rotation on.
        if let Some(limit) = cfg.near_zams_rotation {
            if engine.state().j_rot.is_none() {
                let m = crate::stops::StateMeasure::accepted(
                    engine.state(),
                    &micro.net.species,
                    cfg.report,
                    (
                        &eps_step,
                        &cur_eval.1.eps_cats,
                        cur_eval
                            .0
                            .eos
                            .ln_p
                            .val
                            .first()
                            .copied()
                            .unwrap_or(f64::NAN),
                    ),
                    (Err(String::new()), Err(String::new())),
                );
                let r = crate::stops::Measure::value(
                    &m,
                    crate::stops::Quantity::LnucDivL,
                )
                .map_err(|e| {
                    StarError::Model(format!(
                        "near-ZAMS rotation: L_nuc / L not measured: {e:?}"
                    ))
                })?;
                if r >= limit {
                    if !edit.is_empty() {
                        return Err(StarError::Hook(
                            "a hook changed the step on which the near-ZAMS \
                             rotation start acts; the engine does not carry \
                             that change into the relax"
                                .to_owned(),
                        ));
                    }
                    stop_kind = StopKind::NearZamsRotation;
                    stop = format!(
                        "near-ZAMS rotation start: L_nuc / L = {r} >= \
                         Lnuc_div_L_zams_limit {limit} \
                         (run_star_support.f90:752-757)"
                    );
                    break;
                }
            }
        }
        if let Some(v) = edit.live {
            // Read by the structure and the energy books at the next
            // step's start, as MESA's relax `check_model` sets `s%` for
            // the next step.
            match &cfg.live {
                Some(live) => live.update(|l| *l = v),
                None => {
                    return Err(StarError::Hook(
                        "a hook changed live controls in a run without them"
                            .to_owned(),
                    ))
                }
            }
        }
        if edit.t_tau_relation.is_some() || edit.t_tau_opacity.is_some() {
            match (&cfg.live, &cfg.surface) {
                (Some(live), crate::surface::Surface::TTau(_)) => {
                    live.update(|l| {
                        if let Some(r) = edit.t_tau_relation {
                            l.t_tau_relation = Some(r);
                        }
                        if let Some(o) = edit.t_tau_opacity {
                            l.t_tau_opacity = Some(o);
                        }
                    });
                }
                _ => {
                    return Err(StarError::Hook(
                        "a hook changed the T(tau) relation in a run without \
                         live controls or a T_tau boundary"
                            .to_owned(),
                    ))
                }
            }
        }
        if let Some(mc) = edit.mass_change_msun_yr {
            let rate = mass_rate_from_msun_yr(
                cfg,
                mc,
                engine.state(),
                &micro.net.species,
            )?;
            apply_mass_rate(&mut engine, mesh.rot_mstar_dot.as_ref(), rate)?;
        }
        if let Some(enabled) = edit.diffusion_enabled {
            match &mesh.diffusion_enabled {
                Some(flag) => flag.store(enabled, Ordering::Relaxed),
                None if enabled => {
                    return Err(StarError::Hook(
                        "a hook enabled element diffusion in a run without it"
                            .to_owned(),
                    ));
                }
                None => {}
            }
        }
        if let Some(k_remove) = edit.star_cut_k {
            let mut cut = cfg.star_cut.clone().ok_or_else(|| {
                StarError::Model(
                    "star_cut requested without remove_surface_by_relax_to_star_cut"
                        .to_owned(),
                )
            })?;
            if let Some((do_jrot, do_entropy, turn_off)) = edit.star_cut_flags {
                cut.do_jrot = do_jrot;
                cut.do_entropy = do_entropy;
                cut.turn_off_energy_sources_and_sinks = turn_off;
            }
            let st_pre = engine.state();
            let nz_pre = st_pre.n_zones();
            let m_old = st_pre.inner.m + st_pre.dm.iter().sum::<f64>();
            let m_cut = st_pre.inner.m
                + st_pre.dm[k_remove..nz_pre].iter().sum::<f64>();
            let j_pre_kept: f64 = st_pre
                .j_rot
                .as_deref()
                .map(|jr| {
                    st_pre.dm[k_remove..nz_pre]
                        .iter()
                        .zip(jr[k_remove..nz_pre].iter())
                        .map(|(dm, j)| dm * j)
                        .sum()
                })
                .unwrap_or(0.0);
            let last_pre = nz_pre.saturating_sub(1);
            eprintln!(
                "star_cut_start: model={} k_remove={} nz={} m_old={:.12} m_cut={:.12} log_Tc_pre={:.6} log_rhoc_pre={:.6} J_pre_kept={:.6e} do_jrot={} do_entropy={} turn_off={}",
                st_pre.model_number,
                k_remove,
                nz_pre,
                m_old / crate::consts::M_SUN,
                m_cut / crate::consts::M_SUN,
                st_pre.ln_t[last_pre] / std::f64::consts::LN_10,
                st_pre.ln_rho[last_pre] / std::f64::consts::LN_10,
                j_pre_kept,
                cut.do_jrot,
                cut.do_entropy,
                cut.turn_off_energy_sources_and_sinks,
            );
            let mut new_cfg = cfg.clone();
            new_cfg.clear_face_caches();
            if let Some(ref h) = edit.hydro_mode {
                // Match MESA's order: switch hydro/MLT controls off before
                // running `do_relax_to_star_cut`.
                let _ = apply_hydro_mode_edit(&mut new_cfg, h);
            }
            let (mut new_state, cut_notes) =
                crate::relax_profiles::run_relax_to_star_cut(
                    &new_cfg,
                    st_pre,
                    &micro.net.species,
                    k_remove,
                    cut.do_entropy.then_some(cur_eval.0.eos.s.val.as_slice()),
                    &cut,
                )?;
            relax_notes.extend(cut_notes);
            if let Some(ref h) = edit.hydro_mode {
                apply_hydro_state_edit(&mut new_state, h, edit.max_dt);
            } else if let Some(cap) = edit.max_dt {
                new_state.dt = new_state.dt.min(cap);
            }
            let m_post = new_state.inner.m + new_state.dm.iter().sum::<f64>();
            let last_post = new_state.n_zones().saturating_sub(1);
            let j_post: f64 = new_state
                .j_rot
                .as_deref()
                .map(|jr| {
                    new_state
                        .dm
                        .iter()
                        .zip(jr.iter())
                        .map(|(dm, j)| dm * j)
                        .sum()
                })
                .unwrap_or(0.0);
            eprintln!(
                "star_cut: model={} k_remove={} nz={} -> {} m_old={:.12} m_cut={:.12} m_post={:.12} log_Tc_post={:.6} log_rhoc_post={:.6} J_post={:.6e} do_jrot={} do_entropy={} turn_off={} u={} v={}",
                st_pre.model_number,
                k_remove,
                nz_pre,
                new_state.n_zones(),
                m_old / crate::consts::M_SUN,
                m_cut / crate::consts::M_SUN,
                m_post / crate::consts::M_SUN,
                new_state.ln_t[last_post] / std::f64::consts::LN_10,
                new_state.ln_rho[last_post] / std::f64::consts::LN_10,
                j_post,
                cut.do_jrot,
                cut.do_entropy,
                cut.turn_off_energy_sources_and_sinks,
                new_state.u.is_some(),
                new_state.vel.is_some(),
            );
            retired.add(&engine, mesh.op_split.as_ref());
            let (new_engine, new_mesh, new_budgeted) = star_engine(
                &new_cfg,
                &micro,
                new_state,
                &hook_rules,
                relax,
                mesh.end_classes.is_some(),
            )?;
            engine = new_engine;
            mesh = new_mesh;
            micro
                .injected_extra_heat
                .clone_from(&mesh.injected_extra_heat);
            micro.eps_diffusion.clone_from(&mesh.eps_diffusion);
            budgeted = new_budgeted;
            extended = Some(new_cfg);
            kept = None;
            pending_after_start_job = true;
            continue;
        }
        if let Some(h) = edit.hydro_mode {
            let mut new_cfg = cfg.clone();
            let changed = apply_hydro_mode_edit(&mut new_cfg, &h);
            let state_was_edited = edit.state.is_some();
            let mut next_state =
                edit.state.take().unwrap_or_else(|| engine.state().clone());
            apply_hydro_state_edit(&mut next_state, &h, edit.max_dt);
            let structure_edited = state_was_edited
                && layers_or_comp_changed(engine.state(), &next_state);
            if structure_edited {
                new_cfg.clear_face_caches();
            }
            if changed || structure_edited {
                // Rebuild only when config changed or the hook changed cell
                // boundaries or composition (`dm` or `x`, incl. `nz`).
                // Value-only edits (e.g. capping `u`) go through
                // `Engine::restore` below so `StarMesh` keeps its face
                // caches and `skip_first_plan` stays cleared instead of
                // skipping remesh on every step.
                retired.add(&engine, mesh.op_split.as_ref());
                let (new_engine, new_mesh, new_budgeted) = star_engine(
                    &new_cfg,
                    &micro,
                    next_state,
                    &hook_rules,
                    relax,
                    mesh.end_classes.is_some(),
                )?;
                engine = new_engine;
                mesh = new_mesh;
                micro
                    .injected_extra_heat
                    .clone_from(&mesh.injected_extra_heat);
                micro.eps_diffusion.clone_from(&mesh.eps_diffusion);
                budgeted = new_budgeted;
                extended = Some(new_cfg);
                kept = None;
                continue;
            }
            if state_was_edited
                || edit.max_dt.is_some()
                || h.u_flag.is_some()
                || h.v_flag.is_some()
            {
                let mut snap = engine.snapshot();
                snap.state = next_state;
                engine.restore(&snap)?;
                kept = None;
                continue;
            }
        }
        if edit.state.is_some() || edit.max_dt.is_some() {
            // The hook's change to the accepted state, put in through the
            // engine's own snapshot and restore so every input of the next
            // step is defined again (`Engine::restore`).
            let mut snap = engine.snapshot();
            let structure_edited = edit
                .state
                .as_ref()
                .is_some_and(|s| layers_or_comp_changed(engine.state(), s));
            if let Some(s) = edit.state {
                snap.state = s;
            }
            if let Some(cap) = edit.max_dt {
                snap.state.dt = snap.state.dt.min(cap);
            }
            if structure_edited {
                // Clear `mixed_faces` and `accepted_bdys` inside the snapshot
                // itself and re-seed `mesa_faces` from the edited state's
                // EOS + opacity so `StarMesh::restore` updates both the live
                // mutexes and `accepted_*` atomically without resetting
                // `skip_first_plan` on consecutive relax steps.
                let seeded_mesa = if mesh.mesa_faces.is_some() {
                    Some(compute_mesa_faces_for_config(
                        cfg,
                        &micro,
                        &snap.state,
                    )?)
                } else {
                    None
                };
                if let Some((_, data)) = snap
                    .components
                    .iter_mut()
                    .find(|(name, _)| *name == crate::remesh::NAME)
                {
                    crate::remesh::replace_face_caches_in_snapshot(
                        data,
                        mesh.mixed_faces.is_some(),
                        seeded_mesa.as_deref(),
                        cfg.mesh_conv_bdy.is_some(),
                    )
                    .map_err(|message| {
                        spyres_next_engine::error::EngineError::Component {
                            component: crate::remesh::NAME,
                            message,
                        }
                    })?;
                }
            }
            engine.restore(&snap)?;
            kept = None;
            continue;
        }
        if cfg.effective_winds().super_eddington_scaling_factor > 0.0 {
            ledd_next =
                Some(prev_ledd(cfg, engine.state(), &cur_eval.0.kap.kap.val)?);
        }
        // MESA's `star_adjust_net`, called by `before_step_loop` right before
        // `extend_net` (`run_star_support.f90:567-577`).
        if let Some(ctl) = cfg.adjust_net.as_ref() {
            if let Some(adj) = crate::adjust_net::plan_adjust_net(
                engine.state(),
                &micro.net.species,
                ctl,
            )? {
                crate::adjust_net::write_adjusted_net(&ctl.case_dir, &adj)?;
                let t_change = Instant::now();
                let mut new_cfg = cfg.clone();
                new_cfg.set_network(&adj.net_name);
                new_cfg.special_rates.dir = Some(ctl.case_dir.clone());
                let (new_micro, new_state, mut change) = adjust_net_state(
                    cfg,
                    &micro,
                    &new_cfg,
                    engine.state(),
                    &cur_eval.0,
                )?;
                retired.add(&engine, mesh.op_split.as_ref());
                let snap = engine.snapshot();
                let (new_engine, new_mesh, new_budgeted) = star_engine(
                    &new_cfg,
                    &new_micro,
                    new_state,
                    &hook_rules,
                    relax,
                    mesh.end_classes.is_some(),
                )?;
                engine = new_engine;
                carry_components(&mut engine, &snap)?;
                mesh = new_mesh;
                budgeted = new_budgeted;
                stop_table = if relax {
                    crate::stops::Stops::default()
                } else {
                    run_stops(&new_cfg, &new_micro.net.species, xc_stop)?
                };
                micro = new_micro;
                micro
                    .injected_extra_heat
                    .clone_from(&mesh.injected_extra_heat);
                micro.eps_diffusion.clone_from(&mesh.eps_diffusion);
                atm_micro = hook_atm_micro(cfg, &micro);
                kept = None;
                change.wall_s = t_change.elapsed().as_secs_f64();
                net_changes.push(change);
                first_on_new_net = true;
                pending_new_net =
                    Some((adj.net_name.clone(), Some(ctl.case_dir.clone())));
                extended = Some(new_cfg);
                continue;
            }
        }
        // MESA's `extend_net`, called by `before_step_loop` before the next
        // step (`run_star_support.f90:579-582`).
        let next_net = cfg.extend_net.as_ref().and_then(|ax| {
            ax.nets
                .next_net(
                    &cfg.net_name,
                    engine.state(),
                    &micro.net.species,
                    cfg.report,
                )
                .map(str::to_owned)
        });
        if let Some(to) = next_net {
            if let Some(rc) = &cfg.receipts {
                rc.take(
                    "auto_extend_net",
                    crate::receipts::ReceiptValue::Bool(true),
                    "evolve_core",
                    "crates/spyres-next-star/src/run.rs:4286",
                );
            }
            let t_change = Instant::now();
            let mut new_cfg = cfg.clone();
            new_cfg.set_network(&to);
            let (new_micro, new_state, mut change) = extend_net_state(
                cfg,
                &micro,
                &new_cfg,
                engine.state(),
                &cur_eval.0,
            )?;
            retired.add(&engine, mesh.op_split.as_ref());
            let snap = engine.snapshot();
            let (new_engine, new_mesh, new_budgeted) = star_engine(
                &new_cfg,
                &new_micro,
                new_state,
                &hook_rules,
                relax,
                mesh.end_classes.is_some(),
            )?;
            engine = new_engine;
            carry_components(&mut engine, &snap)?;
            mesh = new_mesh;
            budgeted = new_budgeted;
            stop_table = if relax {
                crate::stops::Stops::default()
            } else {
                run_stops(&new_cfg, &new_micro.net.species, xc_stop)?
            };
            micro = new_micro;
            micro
                .injected_extra_heat
                .clone_from(&mesh.injected_extra_heat);
            micro.eps_diffusion.clone_from(&mesh.eps_diffusion);
            atm_micro = hook_atm_micro(cfg, &micro);
            kept = None;
            change.wall_s = t_change.elapsed().as_secs_f64();
            net_changes.push(change);
            first_on_new_net = true;
            pending_new_net = Some((to.clone(), cfg.special_rates.dir.clone()));
            extended = Some(new_cfg);
            continue;
        }
        if cfg.energy_check {
            kept = Some((engine.state().clone(), cur_eval));
        }
    }
    let cfg = extended.as_ref().unwrap_or(cfg);
    let (end_eps_nuc, brunt_n2_comp, brunt_n2_comp_err) = if relax {
        (None, None, None)
    } else {
        match micro.evaluate(engine.state()) {
            Ok((end_derived, end_net)) => {
                let eps_nuc = end_net.eps_nuc.val;
                let (n2, n2_err) = capture_end_brunt_n2(|| {
                    let eos_arc = ledoux_eos_arc(&micro)?;
                    crate::ledoux_term::brunt_n2_composition_term::<Exact>(
                        engine.state(),
                        &end_derived,
                        &eos_arc,
                        cfg.brunt_b_smoothing,
                    )
                });
                (Some(eps_nuc), n2, n2_err)
            }
            Err(e) => (None, None, Some(e.to_string())),
        }
    };
    // The run that stops for the near-ZAMS rotation start goes on after
    // the relax: MESA's `extras_after_evolve` comes once, at the end.
    // An externally stopped run (`SIGTERM`/`SIGINT`) or an engine error is
    // never judged by `extras_after_evolve`.
    let ending = match hooks.as_deref_mut().filter(|_| {
        stop_kind != StopKind::NearZamsRotation
            && stop_kind != StopKind::External
            && stop_kind != StopKind::EngineError
    }) {
        Some(h) => {
            let report = crate::report::Report::new(
                engine.state(),
                &micro.net.species,
                &[],
                cfg.report,
            )
            .with_cgrav_surf(cfg.cgrav_surf());
            let mut diags = crate::hooks::EndDiags {
                total_burn_solver_steps: last_burn_solver_steps,
                ..crate::hooks::EndDiags::default()
            };
            if let Some(rp) = &mesh.rot_products {
                if let Ok(guard) = rp.lock() {
                    if let Some(p) = guard.as_ref() {
                        diags.d_es = Some(p.d_es.clone());
                        diags.d_st = Some(p.d_st.clone());
                        diags.nu_st = Some(p.nu_st.clone());
                    }
                }
            }
            if let Some(ec) = &mesh.end_classes {
                if let Ok(guard) = ec.lock() {
                    if !guard.is_empty() {
                        diags.mixing_type = Some(guard.clone());
                    }
                }
            }
            if let Some(em) = &mesh.end_mix_diag {
                if let Ok(guard) = em.lock() {
                    diags.mix_diag.clone_from(&*guard);
                }
            }
            if let Some(dc) = &mesh.diffusion_core_field {
                if let Ok(guard) = dc.lock() {
                    diags.core_e_over_amu_g = *guard;
                }
            }
            if let (Some((rot, _)), Some(_), crate::surface::Surface::TTau(t)) = (
                cfg.rotation.as_ref(),
                engine.state().j_rot.as_ref(),
                &cfg.surface,
            ) {
                let end_eval = micro
                    .evaluate(engine.state())
                    .map_err(|e| StarError::Model(e.to_string()))?;
                let kap = &end_eval.0.kap.kap.val;
                let (avg, _) =
                    crate::rotation_relax::relax_surface_averages::<Exact>(
                        engine.state(),
                        kap,
                        t.tau_surf(),
                        spyres_next_micro::consts::STANDARD_CGRAV,
                        &rot.controls,
                        cfg.surf_avg_window(),
                    )
                    .map_err(StarError::Model)?;
                let r_surf = Exact::exp(engine.state().ln_r[0]);
                let tau_factor = cfg
                    .live
                    .as_ref()
                    .map_or(t.tau_factor, |l| l.get().tau_factor);
                let r_phot_cm = if tau_factor < 1.0 {
                    crate::photosphere::phot_profile::<Exact>(
                        engine.state(),
                        kap,
                        t.relation,
                        (tau_factor, t.tau_base),
                        false,
                    )
                    .map_err(StarError::Model)?
                    .ratio
                        * r_surf
                } else {
                    r_surf
                };
                diags.omega_avg_surf = Some(avg.omega);
                diags.v_rot_avg_surf = Some(avg.v_rot);
                diags.r_phot_cm = Some(r_phot_cm);
            }
            if let Some(vel) =
                engine.state().u.as_ref().or(engine.state().vel.as_ref())
            {
                let end_eval = micro
                    .evaluate(engine.state())
                    .map_err(|e| StarError::Model(e.to_string()))?;
                let eos = &end_eval.0.eos;
                let mut max_mach = 0.0_f64;
                for (k, &v_k) in vel.iter().enumerate() {
                    let cs2 = eos.gamma1.val[k]
                        * Exact::exp(
                            eos.ln_p.val[k] - engine.state().ln_rho[k],
                        );
                    if cs2 > 0.0 && cs2.is_finite() {
                        max_mach = max_mach.max((v_k / cs2.sqrt()).abs());
                    }
                }
                diags.max_abs_v_div_cs = Some(max_mach);
            }
            if h.wants_csound() {
                let end_eval = micro
                    .evaluate(engine.state())
                    .map_err(|e| StarError::Model(e.to_string()))?;
                let eos = &end_eval.0.eos;
                let nz = engine.state().n_zones();
                let cs: Vec<f64> = (0..nz)
                    .map(|k| {
                        let cs2 = eos.gamma1.val[k]
                            * Exact::exp(
                                eos.ln_p.val[k] - engine.state().ln_rho[k],
                            );
                        if cs2 > 0.0 && cs2.is_finite() {
                            cs2.sqrt()
                        } else {
                            0.0
                        }
                    })
                    .collect();
                diags.csound = Some(cs);
            }
            h.after_evolve(&crate::hooks::EndView {
                state: engine.state(),
                species: &micro.net.species,
                report: &report,
                stop: &stop,
                brunt_n2_comp: brunt_n2_comp.as_deref(),
                end_diags: Some(&diags),
            })
            .map_err(StarError::Hook)?
        }
        None => None,
    };
    let hook_output_files = match hooks {
        Some(h) if stop_kind != StopKind::NearZamsRotation => {
            h.extra_output_files()
        }
        _ => Vec::new(),
    };
    if !relax && stop_kind != StopKind::NearZamsRotation {
        if let Some(rc) = &cfg.receipts {
            if let Err(violations) = rc.verify_key_taken("use_other_torque") {
                return Err(StarError::Model(format!(
                    "receipt check failed at end of run:\n{}",
                    crate::receipts::format_violations(&violations)
                )));
            }
        }
    }
    if relax
        && !cfg.mesh_mesa_planner
        && cfg
            .relax_deferred_remeshes
            .as_ref()
            .is_some_and(|c| c.0.load(Ordering::Relaxed) > 0)
    {
        // Under MESA's planner an un-followed end-of-relax `remesh_now`
        // would leave `mesa_faces` at the old `nz`, breaking the next
        // relax's first plan (`prems_relax.rs:92`).
        mesh.force_final_remesh.store(true, Ordering::Relaxed);
        engine.remesh_now()?;
        mesh.force_final_remesh.store(false, Ordering::Relaxed);
    }
    Ok(RunOutput {
        history,
        steps,
        work: add_work(&retired.work, engine.work()),
        wasted: add_work(&retired.wasted, engine.wasted_work()),
        retries: {
            let mut r = retired.retries;
            let e = engine.retries();
            r.budget += e.budget;
            r.solve += e.solve;
            r.evaluation += e.evaluation;
            r.event += e.event;
            r.hook += e.hook;
            r.limit += e.limit;
            r
        },
        split_fallback: {
            let f = mesh
                .op_split
                .as_ref()
                .map_or((0, 0), |o| o.fallback_totals());
            (
                retired.split_fallback.0 + f.0,
                retired.split_fallback.1 + f.1,
            )
        },
        split_max_sum_drift: {
            let d = mesh.op_split.as_ref().map_or(0.0, |o| o.max_sum_drift());
            retired.split_max_sum_drift.max(d)
        },
        stop_kind,
        stop,
        hook_termination_code,
        not_reached,
        final_state: engine.state().clone(),
        wall_s: t_run.elapsed().as_secs_f64(),
        moved_cells: retired.moved_cells + engine.moved_cells(),
        startup,
        redos: redos.stop,
        hook_redos: redos.hook,
        mdot_redo_steps,
        eval_backoffs: retired.eval_backoffs + engine.eval_backoffs(),
        second_attempts: (
            retired.second_attempts.0 + engine.second_attempts().0,
            retired.second_attempts.1 + engine.second_attempts().1,
        ),
        net_changes,
        ending,
        smooth_blur_bypassed: micro.eos.smooth_blur_bypassed(),
        fast_eos_off_reason: micro.eos.fast_eos_off_reason(),
        brunt_n2_comp,
        brunt_n2_comp_err,
        end_eps_nuc,
        hook_output_files,
        energy_limit_caps,
        energy_limit_retries,
        amr_stalls,
        relax_notes,
        rotation_omega_fallback_tries: mesh
            .j_ledger
            .as_ref()
            .map_or(0, crate::rotation::JLedger::omega_fallback_tries),
        dynamical_cap_steps,
        plans_without_face_maps: mesh
            .plans_without_face_maps
            .load(std::sync::atomic::Ordering::Relaxed),
        unused_special_rates: micro
            .net
            .network()
            .unused_special_rates()
            .to_vec(),
        eos_health,
    })
}

fn check_rti_alpha_len(raw: &[f64], nz: usize) -> Result<(), StarError> {
    if !raw.is_empty() && raw.len() != nz {
        return Err(StarError::Model(format!(
            "rti_alpha length {} != accepted n_zones {nz}",
            raw.len()
        )));
    }
    Ok(())
}

fn ledoux_eos_arc(
    micro: &Micro,
) -> Result<Arc<spyres_next_eos::FastEos>, String> {
    match &micro.ledoux {
        Some((e, _)) => Ok(Arc::clone(e)),
        None => spyres_next_eos::FastEos::with_config(
            micro.eos.chem_id().to_vec(),
            *micro.eos.eos_config(),
        )
        .map(Arc::new)
        .map_err(|e| e.to_string()),
    }
}

/// Computes cell gravothermal energy rate `eps_grav` (`erg g^-1 s^-1`,
/// surface first) for an accepted step with `dt > 0`, matching
/// `energy_balance_of`'s definition `(e_prev - e_cur) / dt - P (1/rho_cur -
/// 1/rho_prev) / dt`. On a remeshed step the caller passes the post-remesh
/// start state `(s1, d1)` from `engine.remeshed_start()` (matching MESA's
/// `pulse_gyre.f90:191-202` using `energy_start`/`lnd_start`).
fn step_eps_grav(
    micro: &Micro,
    prev: &State,
    d_prev: Option<&Derived>,
    cur: &State,
    d_cur: &Derived,
    kept: Option<&(State, (Derived, NetOut))>,
    dt: f64,
) -> Result<Vec<f64>, StarError> {
    let nz = cur.n_zones();
    let e_prev_owned;
    let e_prev: &[f64] = if let Some(dp) = d_prev {
        &dp.eos.e.val
    } else {
        match kept {
            Some((ks, (kd, _)))
                if ks.model_number == prev.model_number
                    && ks.n_zones() == nz =>
            {
                &kd.eos.e.val
            }
            _ => {
                let b = thermo_batch(&micro.net.species, prev);
                let mut out = EosOut::default();
                Provider::<Exact>::eval_batch(
                    &micro.eos,
                    BatchKey::new(cur.model_number, 10),
                    &b,
                    &mut out,
                    &mut (),
                    &mut CostCounters::default(),
                )?;
                e_prev_owned = out.e.val;
                &e_prev_owned
            }
        }
    };
    let mut eps_grav = Vec::with_capacity(nz);
    for k in 0..nz {
        let p = Exact::exp(d_cur.eos.ln_p.val[k]);
        let rho = Exact::exp(cur.ln_rho[k]);
        let rho0 = Exact::exp(prev.ln_rho[k]);
        let work = p * (1.0 / rho - 1.0 / rho0) / dt;
        eps_grav.push((e_prev[k] - d_cur.eos.e.val[k]) / dt - work);
    }
    Ok(eps_grav)
}

/// Captures an end-of-run `brunt_N2_composition_term` evaluation without
/// aborting a finished run: `Ok(v)` returns `(Some(v), None)` and `Err(e)`
/// returns `(None, Some(e))`.
pub fn capture_end_brunt_n2(
    eval: impl FnOnce() -> Result<Vec<f64>, String>,
) -> (Option<Vec<f64>>, Option<String>) {
    match eval() {
        Ok(vals) => (Some(vals), None),
        Err(err) => (None, Some(err)),
    }
}

#[cfg(test)]
mod brunt_n2_tests {
    use super::capture_end_brunt_n2;

    #[test]
    fn forced_brunt_n2_error_preserves_run_and_reports_reason() {
        let (vals, err) =
            capture_end_brunt_n2(|| Err("forced EOS failure".to_owned()));
        assert!(vals.is_none());
        assert_eq!(err.as_deref(), Some("forced EOS failure"));

        let (vals_ok, err_ok) = capture_end_brunt_n2(|| Ok(vec![0.0, 1.5]));
        assert_eq!(vals_ok, Some(vec![0.0, 1.5]));
        assert!(err_ok.is_none());
    }
}

#[cfg(test)]
mod inner_boundary_tests {
    use super::{guard_inner_boundary, StarError};
    use spyres_next_engine::state::InnerBoundary;

    #[test]
    fn hollow_negative_l_center_and_moving_v_center_are_allowed_if_finite() {
        assert!(guard_inner_boundary(&InnerBoundary::default(), 0.0).is_ok());
        // `removed.mod` of `gyre_in_mesa_envelope` (MESA 26.4.1).
        let hollow = InnerBoundary {
            m: 2.3789e34,
            r: 3.7977e11,
            l: 8.4125e37,
        };
        assert!(guard_inner_boundary(&hollow, 0.0).is_ok());
        assert!(guard_inner_boundary(&hollow, -0.0).is_ok());
        let neg_l = InnerBoundary {
            l: -4.5e39,
            ..hollow
        };
        assert!(guard_inner_boundary(&neg_l, -5.08e7).is_ok());
        for (label, inner, v_center, tok) in [
            ("v_nan", InnerBoundary::default(), f64::NAN, "v_center"),
            (
                "v_inf",
                InnerBoundary::default(),
                f64::NEG_INFINITY,
                "v_center",
            ),
            (
                "m_nan",
                InnerBoundary {
                    m: f64::NAN,
                    ..hollow
                },
                0.0,
                "M_center",
            ),
            (
                "r_neg",
                InnerBoundary { r: -1.0, ..hollow },
                0.0,
                "R_center",
            ),
            (
                "l_inf",
                InnerBoundary {
                    l: f64::INFINITY,
                    ..hollow
                },
                0.0,
                "L_center",
            ),
        ] {
            let err = guard_inner_boundary(&inner, v_center)
                .expect_err("must be rejected");
            assert!(matches!(err, StarError::Model(_)), "{label}: {err}");
            assert!(err.to_string().contains(tok), "{label}: {err}");
        }
    }
}

#[cfg(test)]
mod center_ye_tests {
    use super::*;
    use spyres_next_engine::state::InnerBoundary;

    /// Three cells, surface first: h1, he4 and fe56 (Ye 1, 1/2, 26/56).
    fn state(dm: [f64; 3], x: [[f64; 3]; 3]) -> (Species, State) {
        let sp = Species::new(
            vec!["h1".into(), "he4".into(), "fe56".into()],
            vec![1.0, 4.0, 56.0],
            vec![1.0, 2.0, 26.0],
        )
        .expect("species");
        let mut xs = SpeciesMajor::zeros(3, 3);
        for (k, xk) in x.iter().enumerate() {
            for (j, v) in xk.iter().enumerate() {
                xs.set(j, k, *v);
            }
        }
        let s = State {
            dm: dm.to_vec(),
            ln_rho: vec![0.0; 3],
            ln_t: vec![0.0; 3],
            ln_r: vec![0.0; 3],
            lum: vec![0.0; 3],
            vel: None,
            u: None,
            j_rot: None,
            x: xs,
            age: 0.0,
            dt: 1.0,
            model_number: 0,
            inner: InnerBoundary::default(),
            fields: Vec::new(),
        };
        (sp, s)
    }

    /// `#2225`: a central cell above `center_avg_value_dq` gives its own
    /// `Ye` (26/56 for pure fe56, to rounding); central cells below it
    /// are averaged by mass up to it, as MESA's `center_value` does.
    #[test]
    fn center_ye_is_the_central_cells_ye_averaged_over_1e_minus_8_of_the_mass()
    {
        let pure = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let (sp, s) = state([0.5, 0.25, 0.25], pure);
        let ye = center_ye(&sp, &s, 1.0);
        assert!((ye - 26.0 / 56.0).abs() <= 4.0 * f64::EPSILON, "{ye}");
        // Central cell 4e-9 of the mass (fe56), the next 0.5 (he4): the
        // mean over 1e-8 weighs fe56 by 0.4 and he4 by 0.6.
        let (sp, s) = state([0.5 - 4e-9, 0.5, 4e-9], pure);
        let ye = center_ye(&sp, &s, 1.0);
        let want = 0.4 * 26.0 / 56.0 + 0.6 * 0.5;
        assert!((ye - want).abs() <= 1e-12, "{ye} against {want}");
    }
}

#[cfg(test)]
mod accreted_x_tests {
    use super::*;

    /// One cell of iron-56 in an h1, he4, fe56 network.
    fn iron() -> (StarConfig, Species, State) {
        let sp = Species::new(
            vec!["h1".into(), "he4".into(), "fe56".into()],
            vec![1.0, 4.0, 56.0],
            vec![1.0, 2.0, 26.0],
        )
        .expect("species");
        let mut x = SpeciesMajor::zeros(3, 1);
        x.set(2, 0, 1.0);
        let s = State {
            dm: vec![1e30],
            ln_rho: vec![0.0],
            ln_t: vec![16.0],
            ln_r: vec![20.0],
            lum: vec![1e33],
            x,
            ..State::default()
        };
        (StarConfig::new("test.net", 0.02, 1.5), sp, s)
    }

    #[test]
    fn added_matter_takes_the_case_composition_and_removed_matter_the_surface()
    {
        let (mut cfg, sp, s) = iron();
        // Without the case composition: the surface's, either way.
        assert_eq!(
            accreted_x(&cfg, &s, &sp, 1e16).unwrap(),
            vec![0.0, 0.0, 1.0]
        );
        cfg.accretion = Some(crate::accretion::AccretionComposition {
            given: Some(vec![("he4".into(), 1.0)]),
            h1: 0.0,
            h2: 0.0,
            he3: 0.0,
            he4: 0.0,
            zfracs: -1,
            z_fractions: [0.0; spyres_chem::NUM_CHEM_ELEMENTS],
            dump_missing_into_heaviest: true,
        });
        assert_eq!(
            accreted_x(&cfg, &s, &sp, 1e16).unwrap(),
            vec![0.0, 1.0, 0.0]
        );
        // MESA does not build `xaccrete` when mass is removed
        // (`adjust_mass.f90:378-379`).
        assert_eq!(
            accreted_x(&cfg, &s, &sp, -1e16).unwrap(),
            vec![0.0, 0.0, 1.0]
        );
        let rate = mass_rate_from_msun_yr(&cfg, 1e-9, &s, &sp)
            .unwrap()
            .expect("a rate");
        assert_eq!(rate.accreted_x, vec![0.0, 1.0, 0.0]);
        assert_eq!(rate.mdot, 1e-9 * (M_SUN / YEAR));
    }

    #[test]
    fn the_ledger_of_a_u_flag_step_holds_the_cells_kinetic_energy() {
        // Two cells speed up inward and nothing else changes: the total
        // energy grows by `sum dm (u^2 - u0^2) / 2`.
        let state = |u: Vec<f64>| State {
            dm: vec![2.0e30, 5.0e30],
            ln_rho: vec![0.0; 2],
            ln_t: vec![16.0; 2],
            ln_r: vec![25.0, 24.0],
            lum: vec![0.0; 2],
            u: Some(u),
            ..State::default()
        };
        let (s0, s1) =
            (state(vec![-1.0e8, -3.0e7]), state(vec![-4.0e8, 2.0e7]));
        let mut d = Derived::default();
        d.eos.e.val = vec![0.0; 2];
        d.eos.ln_p.val = vec![0.0; 2];
        let r0: Vec<f64> = s1.ln_r.iter().map(|r| Exact::exp(*r)).collect();
        let (u0, _) = cell_velocity_pair(&s0, &s1).unwrap().expect("u");
        let got = step_ledger(
            &s1,
            &d,
            (&[0.0; 2], &r0),
            (1.0, 0.0),
            None,
            (None, Some(u0)),
            &[0.0; 2],
            (crate::physics::TotalWork::EndPressure, f64::NAN),
        );
        let want = 0.5 * (2.0e30 * (1.6e17 - 1.0e16) + 5.0e30 * (4e14 - 9e14));
        assert!((got.actual - want).abs() <= 1e-14 * want, "{}", got.actual);
    }

    #[test]
    fn the_energy_check_refuses_cell_velocities_on_one_side_only() {
        let still = State::default();
        let moving = State {
            u: Some(vec![1.0]),
            ..State::default()
        };
        assert!(cell_velocity_pair(&still, &still).unwrap().is_none());
        assert!(cell_velocity_pair(&still, &moving).is_err());
        assert!(cell_velocity_pair(&moving, &still).is_err());
    }

    #[test]
    fn energy_balance_includes_eps_diffusion_once_and_rejects_wrong_length() {
        let mut cfg = StarConfig::new("basic.net", 0.02, 2.0);
        cfg.energy_form = crate::physics::EnergyForm::TotalEnergy;
        cfg.neu_mean = false;
        let mut micro = Micro::new(&cfg).expect("micro");
        let dm = 1.0e30;
        let eps_diff = 1.0e4;
        let l_surf = dm * eps_diff;
        let mut x = spyres_next_engine::state::SpeciesMajor::zeros(
            micro.net.species.n(),
            1,
        );
        x.set(micro.net.species.h1, 0, 1.0);
        let prev = State {
            dm: vec![dm],
            ln_rho: vec![0.0],
            ln_t: vec![16.0],
            ln_r: vec![24.0],
            lum: vec![0.0],
            x,
            ..State::default()
        };
        let cur = State {
            lum: vec![l_surf],
            ..prev.clone()
        };
        let mut d = Derived::default();
        d.eos.e.val = vec![1.0e14];
        d.eos.ln_p.val = vec![20.0];
        d.eos.s.val = vec![1.0e8];
        d.neu.eps_neu.val = vec![0.0];
        let mut net = NetOut::default();
        net.eps_nuc.val = vec![0.0];
        let cur_eval = (d.clone(), net);
        let mut ledger = None;

        // Without the buffer wired, the balance misses the full heating.
        let (_, err_off, _) = micro
            .energy_balance_with_eps(
                &prev,
                &d,
                &cur,
                &cur_eval,
                None,
                1.0,
                false,
                None,
                None,
                None,
                None,
                &mut ledger,
            )
            .expect("unwired balance");
        assert!(
            err_off.abs() / l_surf > 0.99,
            "expected unwired balance to miss heat: err={err_off}"
        );

        // With both slots set, eps_diffusion is used alone (injected heat is
        // counted once, not twice), closing the balance to < 1e-8.
        micro.eps_diffusion =
            Some(Arc::new(std::sync::Mutex::new(vec![eps_diff])));
        micro.injected_extra_heat =
            Some(Arc::new(std::sync::Mutex::new(vec![eps_diff])));
        let (_, err_on, _) = micro
            .energy_balance_with_eps(
                &prev,
                &d,
                &cur,
                &cur_eval,
                None,
                1.0,
                false,
                None,
                None,
                None,
                None,
                &mut ledger,
            )
            .expect("wired balance");
        assert!(
            err_on.abs() / l_surf < 1e-8,
            "expected wired balance < 1e-8: err={err_on} l_surf={l_surf}"
        );

        // Empty buffer means zero heating (no error).
        micro.eps_diffusion = Some(Arc::new(std::sync::Mutex::new(Vec::new())));
        let (_, err_empty, _) = micro
            .energy_balance_with_eps(
                &prev,
                &d,
                &cur,
                &cur_eval,
                None,
                1.0,
                false,
                None,
                None,
                None,
                None,
                &mut ledger,
            )
            .expect("empty buffer");
        assert!(err_empty.abs() / l_surf > 0.99);

        // Non-empty wrong-length buffer returns an explicit Err naming both.
        micro.eps_diffusion =
            Some(Arc::new(std::sync::Mutex::new(vec![eps_diff, eps_diff])));
        let msg = micro
            .energy_balance_with_eps(
                &prev,
                &d,
                &cur,
                &cur_eval,
                None,
                1.0,
                false,
                None,
                None,
                None,
                None,
                &mut ledger,
            )
            .expect_err("wrong length must error")
            .to_string();
        assert!(msg.contains("length 2") && msg.contains("nz 1"), "{msg}");
    }

    #[test]
    fn energy_balance_takes_irradiation_heat_at_the_radius_the_rows_take() {
        // The rows heat the column under the radius at the step's end
        // (`StarStructure::irradiation_heat`), so the books must too.
        let irradiation = crate::irradiation::Irradiation {
            flux: 1.0e15,
            column_depth: 1.0e7,
        };
        let mut cfg = StarConfig::new("basic.net", 0.02, 2.0);
        cfg.energy_form = crate::physics::EnergyForm::TotalEnergy;
        cfg.neu_mean = false;
        let mut micro = Micro::new(&cfg).expect("micro");
        let dm = 1.0e30;
        let mut x = spyres_next_engine::state::SpeciesMajor::zeros(
            micro.net.species.n(),
            1,
        );
        x.set(micro.net.species.h1, 0, 1.0);
        let prev = State {
            dm: vec![dm],
            ln_rho: vec![0.0],
            ln_t: vec![16.0],
            ln_r: vec![24.0],
            lum: vec![0.0],
            x,
            ..State::default()
        };
        // A planet that shrinks over the step.
        let cur = State {
            ln_r: vec![23.0],
            ..prev.clone()
        };
        let mut d = Derived::default();
        d.eos.e.val = vec![1.0e14];
        d.eos.ln_p.val = vec![20.0];
        d.eos.s.val = vec![1.0e8];
        d.neu.eps_neu.val = vec![0.0];
        let mut net = NetOut::default();
        net.eps_nuc.val = vec![0.0];
        let cur_eval = (d.clone(), net);
        let mut error = |irradiation| {
            micro.irradiation = irradiation;
            let (_, err, _) = micro
                .energy_balance_with_eps(
                    &prev, &d, &cur, &cur_eval, None, 1.0, false, None, None,
                    None, None, &mut None,
                )
                .expect("balance");
            err
        };
        let booked = (error(irradiation) - error(Default::default())).abs();
        // A quarter of the flux on the whole sphere of the end radius.
        let r = spyres_math::exp(23.0);
        let want = 0.25 * irradiation.flux * FOUR_PI * r * r;
        assert!(
            (booked / want - 1.0).abs() < 1.0e-6,
            "booked {booked:e} erg/s, rows take {want:e}"
        );
    }

    #[test]
    fn restore_after_start_job_keeps_flag_across_retry() {
        let mut pending = false;
        restore_after_start_job(&mut pending, true);
        assert!(pending);
        restore_after_start_job(&mut pending, false);
        assert!(pending);
    }

    #[test]
    fn measure_uses_burn_record_eps_when_burn_row_compose_is_on() {
        let s = State {
            dm: vec![1.0],
            ln_rho: vec![0.0],
            ln_t: vec![1.0e-3],
            ..State::default()
        };
        let rec =
            Arc::new(std::sync::Mutex::new(crate::response::BurnRecord {
                eps: vec![[7.0e10, 0.0, 5.0e10, 0.0, 0.0]],
                region: vec![[0.0; 4]],
                near: Vec::new(),
                heat: None,
            }));
        let got = accepted_burn_row_eps(Some(&rec), &s).expect("burn eps");
        assert!((got[0] - 7.005e10).abs() <= 1e-3, "got {got:?}");
        // Fresh post-solve eps_nuc spike (e.g. m=3110 46x jump) is replaced
        // by BurnRecord's e_s when burn_row_compose supplies it.
        let step_e = step_eps_nuc_with(&[3.5e12], None, Some(&got));
        assert_eq!(step_e, got);
        assert_eq!(step_eps_nuc_with(&[3.5e12], None, None), vec![3.5e12]);
        assert_eq!(accepted_burn_row_eps(None, &s), None);
    }

    #[test]
    fn step_eps_nuc_with_overlays_op_split_on_burn_eps() {
        let split = SplitHeat::new(
            vec![false, true],
            vec![9.9e99, 4.2e13],
            vec![0.0, 0.0],
        );
        let got = step_eps_nuc_with(
            &[1.0e10, 2.0e10],
            Some(&split),
            Some(&[7.0e10, 0.0]),
        );
        assert_eq!(got, vec![7.0e10, 4.2e13]);
    }

    #[test]
    fn use_other_alpha_mlt_waits_during_relax_and_takes_outside() {
        use crate::receipts::{Expectation, ReceiptHandle, ReceiptValue};
        let mk = || {
            ReceiptHandle::new(vec![Expectation {
                group: "controls",
                name: "use_other_alpha_mlt".to_owned(),
                value: ReceiptValue::Bool(true),
                source: "inlist:1".to_owned(),
                waiting_on: None,
            }])
        };
        let rc_relax = mk();
        record_alpha_mlt_receipt(&rc_relax, true, false);
        assert!(rc_relax.verify_after_step1().is_ok());

        let rc_ok = mk();
        record_alpha_mlt_receipt(&rc_ok, false, true);
        assert!(rc_ok.verify_after_step1().is_ok());

        let rc_bad = mk();
        record_alpha_mlt_receipt(&rc_bad, false, false);
        assert!(rc_bad.verify_after_step1().is_err());
    }

    #[test]
    fn remap_grav_change_uses_aligned_old_and_new_cgrav() {
        let g = crate::consts::G;
        let mk_state = |dm: Vec<f64>, ln_r: Vec<f64>| {
            let n = dm.len();
            State {
                dm,
                ln_rho: vec![1.0; n],
                ln_t: vec![14.0; n],
                ln_r,
                lum: vec![1.0e33; n],
                x: spyres_next_engine::state::SpeciesMajor::zeros(1, n),
                inner: spyres_next_engine::state::InnerBoundary {
                    m: 1.0e29,
                    r: 1.0,
                    l: 0.0,
                },
                ..State::default()
            }
        };
        let old = mk_state(
            vec![2.0e29, 4.0e29, 6.0e29],
            vec![10.0_f64.ln(), 8.0_f64.ln(), 5.0_f64.ln()],
        );
        // Split 3 -> 4.
        let new_split = mk_state(
            vec![1.0e29, 1.0e29, 4.0e29, 6.0e29],
            vec![10.0_f64.ln(), 9.0_f64.ln(), 8.0_f64.ln(), 5.0_f64.ln()],
        );
        let rec_empty = RemapRecord {
            moved: vec![None, None, Some(1), Some(2)],
            ..RemapRecord::default()
        };
        let rec_g = RemapRecord {
            cgrav_old: vec![g; 3],
            cgrav_new: vec![g; 4],
            ..rec_empty.clone()
        };
        let rec_2g = RemapRecord {
            cgrav_old: vec![2.0 * g; 3],
            cgrav_new: vec![2.0 * g; 4],
            ..rec_empty.clone()
        };
        let d_empty = super::remap_grav_change(&old, &rec_empty, &new_split);
        let d_g = super::remap_grav_change(&old, &rec_g, &new_split);
        let d_2g = super::remap_grav_change(&old, &rec_2g, &new_split);
        assert_eq!(d_empty.to_bits(), d_g.to_bits());
        assert!(
            ((d_2g - 2.0 * d_empty) / (2.0 * d_empty)).abs()
                <= 8.0 * f64::EPSILON,
            "split: d_2g={d_2g:e} 2*d_empty={:e}",
            2.0 * d_empty
        );

        // Merge 3 -> 2.
        let new_merge =
            mk_state(vec![6.0e29, 6.0e29], vec![10.0_f64.ln(), 5.0_f64.ln()]);
        let m_empty = RemapRecord {
            moved: vec![None, Some(2)],
            ..RemapRecord::default()
        };
        let m_g = RemapRecord {
            cgrav_old: vec![g; 3],
            cgrav_new: vec![g; 2],
            ..m_empty.clone()
        };
        let m_2g = RemapRecord {
            cgrav_old: vec![2.0 * g; 3],
            cgrav_new: vec![2.0 * g; 2],
            ..m_empty.clone()
        };
        let dm_empty = super::remap_grav_change(&old, &m_empty, &new_merge);
        let dm_g = super::remap_grav_change(&old, &m_g, &new_merge);
        let dm_2g = super::remap_grav_change(&old, &m_2g, &new_merge);
        // `cell_specific_pe_cgrav` multiplies `g(k)` per face when `cgrav` is
        // non-empty vs factoring `G` outside the sum when empty
        // (`physics.rs:2518-2541`), allowing a few tens of ULPs after
        // subtracting `new - old`.
        assert!(
            ((dm_g - dm_empty) / dm_empty).abs() <= 1e-13,
            "merge: dm_g={dm_g:e} dm_empty={dm_empty:e} rel={:e}",
            (dm_g - dm_empty) / dm_empty
        );
        assert!(
            ((dm_2g - 2.0 * dm_empty) / (2.0 * dm_empty)).abs() <= 1e-13,
            "merge: dm_2g={dm_2g:e} 2*dm_empty={:e}",
            2.0 * dm_empty
        );
    }
}

fn record_alpha_mlt_receipt(
    rc: &crate::receipts::ReceiptHandle,
    relax: bool,
    has_alpha: bool,
) {
    let at = "crates/spyres-next-star/src/run.rs:3912";
    if relax {
        rc.wait(
            "use_other_alpha_mlt",
            "post-relax evolution with other_alpha_mlt",
            "evolve_core",
            at,
        );
    } else {
        rc.take(
            "use_other_alpha_mlt",
            crate::receipts::ReceiptValue::Bool(has_alpha),
            "evolve_core",
            at,
        );
    }
}

#[cfg(test)]
mod output_only_history_tests {
    use spyres_next_engine::state::State;

    use crate::recipe::StarConfig;
    use crate::species::Species;

    #[test]
    fn output_only_history_columns_are_absent_until_filled_and_match_formulas()
    {
        let plain = super::HistoryRow::default();
        let plain_cols = super::history_columns(Some(&plain));
        assert_eq!(plain_cols.len(), super::COLUMNS.len());
        for absent in [
            "star_age_sec",
            "co_core_mass",
            "neutron_rich_core_mass",
            "center_c12",
            "center_n14",
            "center_o16",
            "surface_c12",
            "surface_o16",
            "center_entropy",
            "surf_avg_v_rot",
            "grav_dark_L_polar",
            "grav_dark_Teff_polar",
            "grav_dark_L_equatorial",
            "grav_dark_Teff_equatorial",
            "total_energy",
            "total_radial_kinetic_energy",
            "rel_run_E_err",
            "T_ejecta",
            "m_infall_1e8",
        ] {
            assert!(!plain_cols.contains(&absent), "{absent} must be absent");
        }

        let sp = Species::of_net_name("basic.net").expect("basic.net");
        let nz = 3;
        let mut x = spyres_next_engine::state::SpeciesMajor::zeros(sp.n(), nz);
        let ic12 = sp.c12.expect("c12");
        let io16 = sp.o16.expect("o16");
        for k in 0..nz {
            let xc = [0.2, 0.3, 0.4][k];
            let xo = [0.5, 0.4, 0.3][k];
            x.set(ic12, k, xc);
            x.set(io16, k, xo);
            x.set(sp.he4, k, 1.0 - xc - xo);
        }
        let g = crate::consts::G;
        let m_sun = crate::consts::M_SUN;
        let v_esc_k1 = (2.0 * g * 5.0 * m_sun / 1.0e12).sqrt();
        let st = State {
            dm: vec![1.0 * m_sun, 2.0 * m_sun, 3.0 * m_sun],
            ln_r: vec![spyres_math::log(1.0e12); nz],
            ln_rho: vec![0.0; nz],
            ln_t: vec![spyres_math::log(1.0e7); nz],
            lum: vec![crate::consts::L_SUN; nz],
            vel: None,
            u: Some(vec![2.0 * v_esc_k1, 1.1 * v_esc_k1, -2.0e8]),
            j_rot: None,
            x,
            age: 1234.5,
            dt: 10.0,
            model_number: 7,
            inner: spyres_next_engine::state::InnerBoundary::default(),
            fields: Vec::new(),
        };
        let mut eval = (
            spyres_next_engine::state::Derived::default(),
            spyres_next_engine::micro::NetOut::default(),
        );
        eval.0.eos.s.val = vec![1.0e8, 2.0e8, 3.0e8];
        eval.0.eos.e.val = vec![1.0e14; nz];
        let cfg = StarConfig::new("basic.net", 0.02, 2.0);
        let rep = crate::report::Report::new(&st, &sp, &[], cfg.report);
        let mut row = super::HistoryRow::default();
        super::fill_output_only_row_fields(
            &mut row,
            &st,
            &sp,
            &eval,
            &rep,
            &cfg,
            &[],
        )
        .expect("fill");
        assert_eq!(row.star_age_sec, Some(1234.5));
        assert!((row.surface_c12.unwrap() - 0.2).abs() <= 1.0e-14);
        assert!((row.surface_o16.unwrap() - 0.5).abs() <= 1.0e-14);
        assert!((row.center_c12.unwrap() - 0.4).abs() <= 1.0e-14);
        assert!((row.center_o16.unwrap() - 0.3).abs() <= 1.0e-14);
        assert_eq!(row.center_n14, Some(0.0));
        let want_s = 3.0e8 * crate::consts::AMU / crate::consts::BOLTZM;
        assert!((row.center_entropy.unwrap() - want_s).abs() <= 1.0e-12);
        assert!((row.neutron_rich_core_mass.unwrap() - 0.0).abs() <= 1.0e-15);
        assert!(row.total_energy.is_some());
        let want_t_ej = 0.5 * m_sun * (2.0 * v_esc_k1) * (2.0 * v_esc_k1)
            + 0.5 * 2.0 * m_sun * (1.1 * v_esc_k1) * (1.1 * v_esc_k1);
        assert!(
            (row.t_ejecta.unwrap() - want_t_ej).abs() / want_t_ej <= 1.0e-14
        );
        assert!((row.m_infall_1e8.unwrap() - 3.0).abs() <= 1.0e-14);

        let cols = super::history_columns(Some(&row));
        assert_eq!(cols.len(), row.values().len());
        assert!(cols.contains(&"center_n14"));
        assert!(!cols.contains(&"surf_avg_v_rot"));
        assert!(!cols.contains(&"grav_dark_L_polar"));
        assert!(cols.contains(&"T_ejecta"));
        assert!(!cols.contains(&"rel_run_E_err"));

        // Without n14 in the network, center_n14 must be absent (never zero).
        let sp_no_n14 = Species::new(
            vec!["h1".into(), "he4".into(), "c12".into(), "o16".into()],
            vec![1.0, 4.0, 12.0, 16.0],
            vec![1.0, 2.0, 6.0, 8.0],
        )
        .expect("4-iso species");
        let mut x4 =
            spyres_next_engine::state::SpeciesMajor::zeros(sp_no_n14.n(), nz);
        for k in 0..nz {
            x4.set(sp_no_n14.he4, k, 1.0);
        }
        let mut st4 = st.clone();
        st4.x = x4;
        let rep4 =
            crate::report::Report::new(&st4, &sp_no_n14, &[], cfg.report);
        let mut row4 = super::HistoryRow::default();
        super::fill_output_only_row_fields(
            &mut row4,
            &st4,
            &sp_no_n14,
            &eval,
            &rep4,
            &cfg,
            &[],
        )
        .expect("fill no n14");
        assert!(row4.center_n14.is_none());
        assert!(!super::history_columns(Some(&row4)).contains(&"center_n14"));

        // Drag energy helper returns None when inactive and matches exact sum
        // when face velocities and drag are active.
        assert!(super::step_drag_energy_total(&st, &cfg, 10.0).is_none());
        let mut st_v = st;
        st_v.u = None;
        st_v.vel = Some(vec![1.0e6, 2.0e6, 0.0]);
        let drag_cfg = StarConfig {
            drag_coefficient: 0.5,
            min_q_for_drag: 0.2,
            use_drag_energy: true,
            ..cfg
        };
        let got_drag = super::step_drag_energy_total(&st_v, &drag_cfg, 10.0)
            .expect("active drag");
        // q faces: 1.0 (k=0), 5/6 (k=1), 3/6 (k=2); all >= 0.2.
        // Cell 0 (inner=true): 0.5*(0.5/10)*(1e12 + 4e12) * 1*Msun
        // Cell 1 (inner=true): 0.5*(0.5/10)*(4e12 + 0) * 2*Msun
        // Cell 2 (inner=false): 0.0
        let want_drag =
            (0.5 * 0.05 * 5.0e12 * 1.0 + 0.5 * 0.05 * 4.0e12 * 2.0) * m_sun;
        assert!((got_drag - want_drag).abs() / want_drag <= 1.0e-14);
    }
}

#[cfg(test)]
mod mdot_redo_fix_tests {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Arc;

    use spyres_next_engine::mesh::MassRate;
    use spyres_next_engine::state::{SpeciesMajor, State};

    use super::{apply_mass_rate_with, eval_implicit_mdot_with_adjust};
    use crate::consts::{M_SUN, R_SUN, YEAR};
    use crate::hooks::{
        OtherAdjustMdotOut, OtherAdjustMdotRule, OtherAdjustMdotView,
        OtherWindRule, OtherWindView,
    };
    use crate::recipe::StarConfig;
    use crate::species::Species;
    use crate::winds::WindScheme;

    #[test]
    fn implicit_wind_applies_other_adjust_mdot_and_refreshes_accreted_j() {
        let mut cfg = StarConfig::new("basic.net", 0.02, 1.0);
        cfg.use_accreted_material_j = true;
        cfg.accreted_material_j = 1.0e18;
        cfg.winds.hot_wind_scheme = WindScheme::Other;
        cfg.winds.cool_wind_rgb_scheme = WindScheme::Other;
        cfg.winds.cool_wind_agb_scheme = WindScheme::Other;
        let sp = Species::of_net_name("basic.net").expect("basic.net");
        let mut x = SpeciesMajor::zeros(sp.n(), 1);
        if let Some(h1) = sp.index("h1") {
            x.set(h1, 0, 0.7);
        }
        if let Some(he4) = sp.index("he4") {
            x.set(he4, 0, 0.3);
        }
        let state = State {
            dm: vec![20.0 * M_SUN],
            ln_rho: vec![0.0],
            ln_t: vec![17.0],
            ln_r: vec![(10.0 * R_SUN).ln()],
            lum: vec![1.0e38],
            x,
            dt: 1.0,
            ..State::default()
        };

        let wind_msun_yr = 1.0e-5;
        let wind_rate = -wind_msun_yr * M_SUN / YEAR;
        let other_wind: OtherWindRule =
            Arc::new(move |_v: &OtherWindView<'_>| Ok(Some(wind_msun_yr)));
        let acc_rate = 1.0e-3 * M_SUN / YEAR;
        let new_j = 4.2e18;
        let other_adj: OtherAdjustMdotRule =
            Arc::new(move |v: &OtherAdjustMdotView<'_>| {
                assert!(
                    (v.mstar_dot - wind_rate).abs()
                        <= 1.0e-15 * wind_rate.abs(),
                    "expected wind_rate input, got {}",
                    v.mstar_dot
                );
                Ok(OtherAdjustMdotOut {
                    mstar_dot: v.mstar_dot + acc_rate,
                    accreted_material_j: new_j,
                })
            });

        let (m_out, j_out) = eval_implicit_mdot_with_adjust(
            &cfg,
            &state,
            &sp,
            None,
            None,
            Some(&other_wind),
            Some(&other_adj),
            cfg.accreted_material_j,
        )
        .expect("eval_implicit_mdot_with_adjust");
        assert!(
            (m_out - (wind_rate + acc_rate)).abs() <= 1.0e-15 * acc_rate,
            "m_out={m_out:e}"
        );
        assert_eq!(j_out.to_bits(), new_j.to_bits());
    }

    #[test]
    fn apply_mass_rate_updates_rot_mstar_dot_in_lockstep() {
        let slot = Arc::new(AtomicU64::new(0.0_f64.to_bits()));
        let mut seen = Vec::new();
        let r1 = Some(MassRate {
            mdot: -1.5e20,
            accreted_x: vec![],
            accreted_j: 2.0e18,
        });
        apply_mass_rate_with(Some(&slot), r1, |r| {
            seen.push(r.as_ref().map_or(0.0, |v| v.mdot));
            Ok(())
        })
        .expect("set r1");
        assert_eq!(
            f64::from_bits(slot.load(Ordering::Acquire)).to_bits(),
            (-1.5e20_f64).to_bits()
        );
        apply_mass_rate_with(Some(&slot), None, |r| {
            seen.push(r.as_ref().map_or(0.0, |v| v.mdot));
            Ok(())
        })
        .expect("clear");
        assert_eq!(
            f64::from_bits(slot.load(Ordering::Acquire)).to_bits(),
            0.0_f64.to_bits()
        );
        assert_eq!(seen, vec![-1.5e20, 0.0]);
    }

    #[test]
    fn config_for_start_u_matches_read_model_bit_9() {
        let mut cfg = StarConfig::new("basic.net", 0.02, 1.0);
        assert_eq!(cfg.u_flag, None);

        let no_u = State::default();
        assert!(super::config_for_start_u(&cfg, &no_u).is_none());

        let with_u = State {
            u: Some(vec![0.0]),
            ..State::default()
        };
        let auto_on = super::config_for_start_u(&cfg, &with_u)
            .expect("model with u must enable u_flag when unset");
        assert_eq!(auto_on.u_flag, Some(true));

        cfg.u_flag = Some(false);
        assert!(super::config_for_start_u(&cfg, &with_u).is_none());
    }

    #[test]
    fn maybe_reset_cum_e_err_resets_only_below_age_limit() {
        let mut e = 1.25e42_f64;
        let rule = Some((4.0e7, 0.0));
        super::maybe_reset_cum_e_err(rule, 3.9e7 * YEAR, &mut e);
        assert_eq!(e, 0.0);
        e = 2.5e42;
        super::maybe_reset_cum_e_err(rule, 4.0e7 * YEAR, &mut e);
        assert_eq!(e, 2.5e42);
        super::maybe_reset_cum_e_err(None, 1.0e5 * YEAR, &mut e);
        assert_eq!(e, 2.5e42);
    }

    #[test]
    fn m_below_vesc_scans_center_outward_and_adds_history_column() {
        let m_sun = crate::consts::M_SUN;
        let g = crate::consts::G;
        let mut st = State {
            dm: vec![1.0 * m_sun, 2.0 * m_sun, 3.0 * m_sun],
            ln_r: vec![1.0e12_f64.ln(); 3],
            u: None,
            ..State::default()
        };
        // No u -> total mass (6 Msun).
        assert!((super::m_below_vesc_msun(&st, &[]) - 6.0).abs() < 1.0e-12);
        // Outer masses: k=0 -> 6, k=1 -> 5, k=2 -> 3 Msun.
        let v1 = (2.0 * g * 5.0 * m_sun / 1.0e12).sqrt();
        let v2 = (2.0 * g * 3.0 * m_sun / 1.0e12).sqrt();
        // All below escape speed -> total mass (6 Msun).
        st.u = Some(vec![0.5 * v1, 0.5 * v1, 0.5 * v2]);
        assert!((super::m_below_vesc_msun(&st, &[]) - 6.0).abs() < 1.0e-12);
        // Only outer two above escape speed; innermost match k=1 -> 5 Msun.
        st.u = Some(vec![2.0 * v1, 1.01 * v1, 0.99 * v2]);
        assert!((super::m_below_vesc_msun(&st, &[]) - 5.0).abs() < 1.0e-12);
        // Custom cgrav scaling k=1 up by 4x doubles v_esc, so k=1 is bound
        // and only k=0 (6 Msun) exceeds escape speed.
        let cg = vec![g, 4.0 * g, g];
        assert!((super::m_below_vesc_msun(&st, &cg) - 6.0).abs() < 1.0e-12);
        // Column emitted iff m_below_vesc is Some.
        let plain = super::HistoryRow::default();
        assert!(!super::history_columns(Some(&plain)).contains(&"M_below_vesc"));
        let mut with_v = plain;
        with_v.m_below_vesc = Some(5.0);
        let cols = super::history_columns(Some(&with_v));
        assert_eq!(cols.last().copied(), Some("M_below_vesc"));
    }

    #[test]
    fn layers_or_comp_changed_ignores_u_only_and_detects_nz_dm_x() {
        let base = State {
            dm: vec![1.0, 2.0],
            u: Some(vec![10.0, 20.0]),
            x: spyres_next_engine::state::SpeciesMajor::zeros(2, 2),
            ..State::default()
        };
        let mut u_only = base.clone();
        u_only.u = Some(vec![5.0, 15.0]);
        assert!(!super::layers_or_comp_changed(&base, &u_only));

        let mut nz_changed = base.clone();
        nz_changed.dm.push(3.0);
        assert!(super::layers_or_comp_changed(&base, &nz_changed));

        let mut dm_changed = base.clone();
        dm_changed.dm[0] = 1.5;
        assert!(super::layers_or_comp_changed(&base, &dm_changed));

        let mut x_changed = base.clone();
        x_changed.x.species_mut(0)[1] = 0.25;
        assert!(super::layers_or_comp_changed(&base, &x_changed));
    }

    #[test]
    fn accepted_step_start_uses_same_after_restore_mesh_on_retry() {
        use std::sync::{Arc, Mutex};
        let prev = State::default();
        let rec = crate::remesh::RemapRecord {
            old_e: vec![1.0],
            ..Default::default()
        };

        // Try 1 remeshed (advancing generation and filling remap slot), then
        // retried with restore_mesh_on_retry so accepted try 2 has
        // remeshed_start() == None. The stale remap record must be drained
        // and Start::Same(&prev) chosen so measure() never falls into
        // not_measured (NaN).
        let slot = Arc::new(Mutex::new(Some(rec.clone())));
        let (start, drained) =
            super::accepted_step_start(&prev, 3, 4, false, Some(&slot));
        assert!(matches!(start, super::Start::Same(_)));
        assert!(drained.is_none());
        assert!(slot.lock().expect("lock").is_none());

        // When try 2 actually started from the remeshed state, keep record.
        let slot2 = Arc::new(Mutex::new(Some(rec)));
        let (start2, kept) =
            super::accepted_step_start(&prev, 3, 4, true, Some(&slot2));
        assert!(matches!(
            start2,
            super::Start::Remeshed {
                record: Some(_),
                ..
            }
        ));
        assert!(kept.is_some());
        assert!(slot2.lock().expect("lock").is_none());
    }

    #[test]
    fn apply_hydro_mode_edit_scales_active_guards_with_accuracy() {
        use crate::accuracy::AccuracyFactors;
        use crate::hooks::HydroModeEdit;
        use spyres_next_engine::dial::Accuracy;

        let edit = HydroModeEdit {
            max_timestep: Some(1.0e6),
            max_years_for_timestep: Some(2.0e3),
            ..HydroModeEdit::default()
        };

        let mut tight = StarConfig::new("basic.net", 0.02, 1.89);
        tight.accuracy = AccuracyFactors::uniform(Accuracy::Half);
        assert!(super::apply_hydro_mode_edit(&mut tight, &edit));
        assert_eq!(tight.mesa_controls.max_timestep, 5.0e5);
        assert_eq!(tight.mesa_controls.max_years_for_timestep, 1.0e3);

        let mut loose = StarConfig::new("basic.net", 0.02, 1.89);
        loose.accuracy = AccuracyFactors::uniform(Accuracy::Four);
        assert!(super::apply_hydro_mode_edit(&mut loose, &edit));
        assert_eq!(loose.mesa_controls.max_timestep, 1.0e6);
        assert_eq!(loose.mesa_controls.max_years_for_timestep, 2.0e3);
    }

    #[test]
    fn energy_balance_neu_mean_errors_on_wrong_len_and_uses_end_under_bdf2() {
        use super::Micro;
        use crate::physics::{Bdf2Terms, EnergyForm};
        use spyres_next_engine::micro::NetOut;
        use spyres_next_engine::state::{Derived, SpeciesMajor};

        let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
        cfg.neu_mean = true;
        cfg.energy_form = EnergyForm::TotalEnergy;
        let micro = Micro::new(&cfg).expect("micro");
        let make_state = |ln_rho: f64, ln_t: f64| {
            let mut x = SpeciesMajor::zeros(micro.net.species.n(), 2);
            for k in 0..2 {
                x.set(micro.net.species.h1, k, 1.0);
            }
            State {
                dm: vec![1.0e30, 1.0e30],
                ln_rho: vec![ln_rho, ln_rho],
                ln_t: vec![ln_t, ln_t],
                ln_r: vec![20.0, 19.0],
                lum: vec![0.0, 0.0],
                x,
                ..State::default()
            }
        };
        let make_eval = |neu: f64| {
            let mut d = Derived::default();
            d.eos.ln_p.val = vec![30.0, 30.0];
            d.eos.e.val = vec![1.0e15, 1.0e15];
            d.eos.s.val = vec![1.0e8, 1.0e8];
            d.neu.eps_neu.val = vec![neu, neu];
            let mut n = NetOut::default();
            n.eps_nuc.val = vec![0.0, 0.0];
            (d, n)
        };
        let prev = make_state(1.0, 16.0);
        let cur = make_state(1.0, 16.0);
        let (d_prev, _) = make_eval(1.0e5);
        let cur_eval = make_eval(3.0e5);

        // 1. Wrong length (1 != 2) returns explicit Err naming both lengths.
        *micro.neu_start_shared.lock().expect("lock") = vec![1.0e5];
        let err = micro
            .energy_balance_with(
                &prev, &d_prev, &cur, &cur_eval, None, 10.0, true, None, None,
                None, &mut None,
            )
            .expect_err("wrong length must error");
        let msg = err.to_string();
        assert!(
            msg.contains("1") && msg.contains("2"),
            "error must name both lengths: {msg}"
        );

        // 2. Empty (0 != 2) also errors on BE / BDF2 first-order fallback.
        micro.neu_start_shared.lock().expect("lock").clear();
        let err0 = micro
            .energy_balance_with(
                &prev, &d_prev, &cur, &cur_eval, None, 10.0, true, None, None,
                None, &mut None,
            )
            .expect_err("empty neu_start_shared must error");
        assert!(
            err0.to_string().contains("0") && err0.to_string().contains("2")
        );

        // 3. Backward Euler / BDF2 fallback (bdf = None) uses mean = 0.5*(5+3).
        *micro.neu_start_shared.lock().expect("lock") = vec![5.0e5, 5.0e5];
        let mut ledger_be = None;
        let (_, cons_be, _) = micro
            .energy_balance_with(
                &prev,
                &d_prev,
                &cur,
                &cur_eval,
                None,
                10.0,
                false,
                None,
                None,
                None,
                &mut ledger_be,
            )
            .expect("BE balance");
        // lsrc = -sum dm * eps_neu_k = -2e30 * 4e5 = -8e35; flux_dt = dt * lsrc = -8e36
        let l_be = ledger_be.expect("ledger");
        assert!(
            (cons_be - 8.0e35).abs() <= 1.0e23,
            "BE expected cons 8e35, got {cons_be:e}"
        );
        assert!(
            (l_be.flux_dt - (-8.0e36)).abs() <= 1.0e24,
            "BE expected flux_dt -8e36, got {:e}",
            l_be.flux_dt
        );

        // 4. BDF2 step (bdf = Some) uses end value (3e5) even with neu_mean=true.
        let bdf_terms = Bdf2Terms {
            a: 1.0,
            b: 0.0,
            de: vec![0.0, 0.0],
            r_prev: vec![20.0_f64.exp(), 19.0_f64.exp()],
        };
        let mut ledger_bdf = None;
        let (_, cons_bdf, _) = micro
            .energy_balance_with(
                &prev,
                &d_prev,
                &cur,
                &cur_eval,
                None,
                10.0,
                false,
                Some(&bdf_terms),
                None,
                None,
                &mut ledger_bdf,
            )
            .expect("BDF2 balance");
        // Under BDF2, eps_neu_k = end = 3e5 -> -2e30 * 3e5 = -6e35 (flux_dt -6e36).
        let l_bdf = ledger_bdf.expect("ledger");
        assert!(
            (cons_bdf - 6.0e35).abs() <= 1.0e23,
            "BDF2 expected cons 6e35, got {cons_bdf:e}"
        );
        assert!(
            (l_bdf.flux_dt - (-6.0e36)).abs() <= 1.0e24,
            "BDF2 expected flux_dt -6e36, got {:e}",
            l_bdf.flux_dt
        );
    }

    #[test]
    fn split_burn_history_booking_uses_tstart_for_log_lnuc_and_keeps_end_of_step(
    ) {
        use super::{
            apply_split_burn_history_booking, category_log_l, mesa_log_lnuc,
            HistoryRow, Micro,
        };
        use spyres_next_engine::micro::NUM_EPS_CATEGORIES as N;
        use spyres_next_num::{Exact, MathPolicy as _};

        let cfg = StarConfig::new("approx21.net", 0.02, 1.89);
        let micro = Micro::new(&cfg).expect("micro");
        let ns = micro.net.species.n();
        let si28 = micro.net.species.index("si28").expect("si28");
        let he4 = micro.net.species.index("he4").expect("he4");
        let mut x = SpeciesMajor::zeros(ns, 2);
        for k in 0..2 {
            x.set(si28, k, 0.9);
            x.set(he4, k, 0.1);
        }
        let dm = [1.0e32, 1.0e32];
        let eps_step = [1.0e15, 1.0e15];

        // Cell 0 is non-split at 3.5e9 K; cell 1 is split-burned at
        // T_start = 3.5e9 K while end-of-step T_end = 3.7e9 K has a much
        // larger endothermic photodisintegration rate.
        let end_state = State {
            dm: dm.to_vec(),
            ln_rho: vec![Exact::ln(1.0e7), Exact::ln(1.0e7)],
            ln_t: vec![Exact::ln(3.5e9), Exact::ln(3.7e9)],
            ln_r: vec![18.0, 17.5],
            lum: vec![1.0e38, 1.0e38],
            x: x.clone(),
            model_number: 2,
            ..State::default()
        };
        let (_, end_net) = micro.evaluate(&end_state).expect("end eval");
        let start_state = State {
            ln_t: vec![Exact::ln(3.5e9), Exact::ln(3.5e9)],
            ..end_state.clone()
        };
        let (_, start_net) = micro.evaluate(&start_state).expect("start eval");

        // No split cells => None, and log_Lnuc == log_Lnuc_end_of_step.
        let none_rec = crate::opsplit::SplitTry {
            cells: vec![false, false],
            x_burned: x.clone(),
            ln_rho: start_state.ln_rho.clone(),
            ln_t: start_state.ln_t.clone(),
            ..crate::opsplit::SplitTry::default()
        };
        assert_eq!(
            micro
                .split_burn_tstart_eps_cats(&none_rec, &end_net.eps_cats, 2)
                .expect("none ok"),
            None
        );
        let mut row_none = HistoryRow::default();
        apply_split_burn_history_booking(
            &mut row_none,
            &dm,
            &eps_step,
            &end_net.eps_cats,
            None,
        );
        let log_end = mesa_log_lnuc(&dm, &eps_step, &end_net.eps_cats);
        assert_eq!(row_none.log_lnuc.to_bits(), log_end.to_bits());
        assert_eq!(row_none.log_lnuc_end_of_step.to_bits(), log_end.to_bits());

        // Split cell 1 => log_Lnuc and categories use T_start on cell 1 while
        // keeping T_end on cell 0 and recording T_end in log_Lnuc_end_of_step.
        let split_rec = crate::opsplit::SplitTry {
            cells: vec![false, true],
            x_burned: x,
            ln_rho: start_state.ln_rho,
            ln_t: start_state.ln_t,
            ..crate::opsplit::SplitTry::default()
        };
        let tstart_cats = micro
            .split_burn_tstart_eps_cats(&split_rec, &end_net.eps_cats, 2)
            .expect("split ok")
            .expect("some cats");
        let mut expected_cats = end_net.eps_cats.clone();
        expected_cats[N..2 * N].copy_from_slice(&start_net.eps_cats[N..2 * N]);
        assert_eq!(tstart_cats.len(), expected_cats.len());
        for (idx, (&got, &want)) in
            tstart_cats.iter().zip(&expected_cats).enumerate()
        {
            assert_eq!(got.to_bits(), want.to_bits(), "cat[{idx}] mismatch");
        }

        let mut row_split = HistoryRow::default();
        apply_split_burn_history_booking(
            &mut row_split,
            &dm,
            &eps_step,
            &end_net.eps_cats,
            Some(&tstart_cats),
        );
        let log_tstart = mesa_log_lnuc(&dm, &eps_step, &expected_cats);
        assert_eq!(row_split.log_lnuc.to_bits(), log_tstart.to_bits());
        assert_eq!(row_split.log_lnuc_end_of_step.to_bits(), log_end.to_bits());
        assert_eq!(
            row_split.pp.to_bits(),
            category_log_l(&dm, &expected_cats, 0).to_bits()
        );
        assert_eq!(
            row_split.cno.to_bits(),
            category_log_l(&dm, &expected_cats, 1).to_bits()
        );
        assert_eq!(
            row_split.tri_alpha.to_bits(),
            category_log_l(&dm, &expected_cats, 2).to_bits()
        );
        assert!(
            row_split.log_lnuc_end_of_step > row_split.log_lnuc + 1.0e-3,
            "expected higher T_end photodisintegration: tstart={} end={}",
            row_split.log_lnuc,
            row_split.log_lnuc_end_of_step
        );
    }

    #[test]
    fn eos_health_counts_all_nine_conditions_and_keeps_first() {
        use super::EosHealthStats;
        use spyres_next_engine::micro::{BatchOutput, EosOut};
        use spyres_next_engine::state::{InnerBoundary, SpeciesMajor, State};

        let mut eos = EosOut::default();
        eos.resize(1);
        let reset_good = |e: &mut EosOut, st: &mut State| {
            st.ln_t[0] = spyres_math::log(1.0e6);
            st.ln_rho[0] = spyres_math::log(1.0);
            e.ln_p.val[0] = spyres_math::log(1.0e14);
            e.gamma1.val[0] = 5.0 / 3.0;
            e.grad_ad.val[0] = 0.4;
            e.chi_t.val[0] = 1.0;
            e.chi_rho.val[0] = 1.0;
            e.e.d_ln_t[0] = 1.0e14;
            e.cp.val[0] = 2.0e8;
        };
        let mut st = State {
            dm: vec![1.0e30],
            ln_rho: vec![0.0],
            ln_t: vec![spyres_math::log(1.0e6)],
            ln_r: vec![spyres_math::log(1.0e10)],
            lum: vec![1.0e33],
            vel: None,
            u: None,
            j_rot: None,
            x: SpeciesMajor::zeros(1, 1),
            age: 0.0,
            dt: 1.0,
            model_number: 1,
            inner: InnerBoundary {
                m: 0.0,
                r: 0.0,
                l: 0.0,
            },
            fields: Vec::new(),
        };
        let mut h = EosHealthStats::default();
        reset_good(&mut eos, &mut st);
        h.record_step(1, &st, &eos);
        assert_eq!(h.bad_layers, 0);
        assert_eq!(h.summary_line(), "eos_health: bad_layers=0");

        let cases: &[(&str, fn(&mut EosOut, &mut State))] = &[
            ("gamma1", |e, _| e.gamma1.val[0] = 0.0),
            ("grada", |e, _| e.grad_ad.val[0] = -0.1),
            ("csound", |e, _| e.ln_p.val[0] = f64::NAN),
            ("chiT", |e, _| e.chi_t.val[0] = 0.0),
            ("chiRho", |e, _| e.chi_rho.val[0] = -1.0),
            ("Cv", |e, _| e.e.d_ln_t[0] = 0.0),
            ("Cp", |e, _| e.cp.val[0] = f64::INFINITY),
            ("logT", |_, s| {
                s.ln_t[0] = spyres_math::log(10.0_f64.powf(12.5))
            }),
            ("logRho", |_, s| {
                s.ln_rho[0] = spyres_math::log(10.0_f64.powf(-31.0))
            }),
        ];
        for (idx, (qty, mutate)) in cases.iter().enumerate() {
            reset_good(&mut eos, &mut st);
            mutate(&mut eos, &mut st);
            let mut single = EosHealthStats::default();
            single.record_step((idx + 2) as u64, &st, &eos);
            assert_eq!(single.bad_layers, 1, "{qty}");
            assert_eq!(single.first.unwrap().2, *qty);
            h.merge(single);
        }
        assert_eq!(h.bad_layers, 9);
        assert_eq!(h.first.unwrap().0, 2);
        assert_eq!(h.first.unwrap().2, "gamma1");
    }

    #[test]
    fn check_rti_alpha_len_rejects_mismatched_nonempty_slice() {
        assert!(super::check_rti_alpha_len(&[], 5).is_ok());
        assert!(super::check_rti_alpha_len(&[0.0; 5], 5).is_ok());
        let err = super::check_rti_alpha_len(&[0.0; 4], 5)
            .expect_err("wrong-length rti_alpha must error")
            .to_string();
        assert!(err.contains("rti_alpha"), "{err}");
    }

    #[test]
    fn row_grav_dark_respects_cgrav_surf() {
        use spyres_next_engine::state::{InnerBoundary, SpeciesMajor, State};
        use spyres_next_num::{Exact, MathPolicy as _};

        let g_std = crate::consts::G;
        let m0 = 10.0 * crate::consts::M_SUN;
        let r_eq0 = 5.0 * crate::consts::R_SUN;
        let w_std = 0.8_f64;
        let omega0 = w_std * (g_std * m0 / (r_eq0 * r_eq0 * r_eq0)).sqrt();
        let st = State {
            dm: vec![m0],
            ln_rho: vec![0.0],
            ln_t: vec![spyres_math::log(1.0e6)],
            ln_r: vec![spyres_math::log(r_eq0)],
            lum: vec![1.0e3 * crate::consts::L_SUN],
            vel: None,
            u: None,
            j_rot: None,
            x: SpeciesMajor::zeros(1, 1),
            age: 0.0,
            dt: 1.0,
            model_number: 1,
            inner: InnerBoundary {
                m: 0.0,
                r: 0.0,
                l: 0.0,
            },
            fields: Vec::new(),
        };
        let info = crate::rotation::RotationInfo {
            w: vec![w_std],
            i_rot: vec![1.0],
            omega: vec![omega0],
            fp: vec![1.0],
            ft: vec![1.0],
            r_polar: vec![r_eq0],
            r_equatorial: vec![r_eq0],
        };
        let log_l = 3.0_f64;
        let log_teff = 4.2_f64;
        let l_lsun = Exact::exp10(log_l);
        let teff_k = Exact::exp10(log_teff);

        let gd_std = super::row_grav_dark(&st, &info, g_std, log_l, log_teff)
            .expect("standard cgrav");
        let want_std = crate::gravity_darkening::gravity_darkening_outputs(
            w_std, l_lsun, teff_k,
        );
        for (got, want) in gd_std.iter().zip(want_std.iter()) {
            assert!((got - want).abs() <= 1.0e-12 * want.abs().max(1.0));
        }

        // Quadrupling cgrav(1) halves w_div_w_Kep (`history.f90:2903`).
        let g_4x = 4.0 * g_std;
        let gd_4x = super::row_grav_dark(&st, &info, g_4x, log_l, log_teff)
            .expect("4x cgrav");
        let want_4x = crate::gravity_darkening::gravity_darkening_outputs(
            0.5 * w_std,
            l_lsun,
            teff_k,
        );
        for (got, want) in gd_4x.iter().zip(want_4x.iter()) {
            assert!((got - want).abs() <= 1.0e-12 * want.abs().max(1.0));
        }
        assert!(
            (gd_std[0] - gd_4x[0]).abs() > 1.0e-2 * l_lsun,
            "non-unit cgrav(1) must change polar L: std={gd_std:?}, 4x={gd_4x:?}"
        );
        assert!(
            (gd_std[1] - gd_4x[1]).abs() > 1.0e-3 * teff_k,
            "non-unit cgrav(1) must change polar Teff: std={gd_std:?}, 4x={gd_4x:?}"
        );

        assert!(
            super::row_grav_dark(&st, &info, 0.0, log_l, log_teff).is_none()
        );
        assert!(
            super::row_grav_dark(&st, &info, -g_std, log_l, log_teff).is_none()
        );
        assert!(super::row_grav_dark(&st, &info, f64::NAN, log_l, log_teff)
            .is_none());
    }
}
