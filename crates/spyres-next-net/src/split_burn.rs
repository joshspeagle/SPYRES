// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA's operator-split one-zone burn (`#2205`, `#2222`): a cell burned
//! alone over the step at its start density and temperature, as
//! `burn1_zone` does for `op_split_burn` cells with
//! `T < op_split_burn_min_T_for_variable_T_solver`
//! (`star/private/struct_burn_mix.f90:1078-1107`: `num_times = 1`, constant
//! `log10 T` and `log10 rho`, `stptry = 0`).
//!
//! The integration is the frozen `spyres-net` port of MESA's `burn_1_zone`
//! (`net/private/net_burn.f90`, Bader-Deuflhard semi-implicit midpoint
//! extrapolation), called as a leaf kernel like the rate tables this crate
//! already borrows, so the burned composition and `burn_avg_epsnuc` are
//! MESA's.

use std::sync::Arc;

use spyres_chem::{
    get_composition_info_from_props, NuclideCatalog, SpeciesProps,
};
use spyres_const::{LN10, QCONV};
use spyres_eos::{
    eos_dt_get_from_weights_with_tables, CmsTableSet, EosConfig, EosDtTableSet,
    HelmTable, I_ETA,
};
use spyres_net::burn_stepper::{stifbs, StifbsState};

use crate::burn_quad::{stifbs_quad, QuadStifbsState};
use spyres_net::{burn_1_zone, Burn1ZoneInput, NetError};

pub use spyres_net::NetGeneralInfo;
use spyres_next_num::{Exact, MathPolicy as _};
use spyres_rates::ScreeningMode;

use crate::provider::{CompiledNetwork, NetWorkspace, ZoneNet};

/// MESA's controls of the split burn (`star/defaults/controls.defaults`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SplitBurnControls {
    /// `op_split_burn_eps`: the integrator's relative tolerance.
    pub eps: f64,
    /// `op_split_burn_odescal`: the integrator's error scale.
    pub odescal: f64,
    /// `burn_steps_hard_limit`: the integrator's step limit.
    pub max_steps: usize,
}

/// The network definition a star hands its one-zone burns: `net`'s, with
/// the star's strong-rate cut `[lo, lim]` (`log10 T`) and fake Fe56
/// electron-capture factor and its threshold temperature (K), which a
/// star sets on its network handle unconditionally
/// (`star/private/net.f90:741-748`, from `net_logTcut_lo`,
/// `net_logTcut_lim`, `fe56ec_fake_factor`,
/// `min_T_for_fe56ec_fake_factor`; defaults `-1`, `-1`, `1d-7`, `3d9`).
#[must_use]
pub fn star_net_info(
    net: &CompiledNetwork,
    [lo, lim]: [f64; 2],
    fe56ec_fake_factor: f64,
    min_t_for_fe56ec_fake_factor: f64,
) -> NetGeneralInfo {
    let mut g = net.general_info().clone();
    g.log_tcut_lo = lo;
    g.log_tcut_lim = lim;
    g.fe56ec_fake_factor = fe56ec_fake_factor;
    g.min_t_for_fe56ec_fake_factor = min_t_for_fe56ec_fake_factor;
    // MESA's `max_safe_logT_for_rates` is global to its rates module
    // (`rates_warning_init`, `rates/public/rates_lib.f90:99-107`), so the
    // one-zone burn uses the case's value too.
    g.max_safe_logt_for_rates = net.max_safe_logt();
    g
}

/// One cell's split burn.
#[derive(Debug, Clone, PartialEq)]
pub struct SplitBurnCell {
    /// Mass fractions at the end of the step, in network order (MESA
    /// copies them unclamped into `xa`, `struct_burn_mix.f90:1096`).
    pub x_end: Vec<f64>,
    /// `burn_avg_epsnuc` (erg g^-1 s^-1): the nuclear energy of the
    /// composition change over `dt`, less the reaction neutrinos
    /// (`net_burn.f90`, `avg_eps_nuc = burn_ergs / dt - eps_neu_total`).
    pub avg_eps_nuc: f64,
    /// Reaction neutrino losses of the last evaluation (erg g^-1 s^-1).
    pub eps_neu_total: f64,
    /// Accepted integrator steps (MESA's `burn_num_iters`).
    pub accepted: usize,
}

/// Burns one cell of mass fractions `x` (network order) for `dt` seconds
/// at fixed `ln T` and `ln rho`, which MESA divides by its `ln10`
/// (`2.3025850929940455d0`, one unit in the last place below the rounded
/// `ln 10`; `struct_burn_mix.f90:1082-1083`), with Chugunov screening and
/// per-reaction `rate_factors`, on the network `g` ([`star_net_info`]).
/// MESA also passes the cell's `eta` (`struct_burn_mix.f90:1084`), which
/// `net_1_zone_burn` ignores, taking `eta` from its own EOS call
/// (`net/private/net_burn.f90:77, 107, 449`, `#1230`); it is passed as 0.
///
/// Under the default `eosDT` controls; [`burn_cell_with_eos`] takes a
/// run's.
///
/// # Errors
/// The integrator's failure, as text.
pub fn burn_cell(
    g: &NetGeneralInfo,
    rate_factors: &[f64],
    x: &[f64],
    ln_t: f64,
    ln_rho: f64,
    dt: f64,
    ctl: &SplitBurnControls,
) -> Result<SplitBurnCell, String> {
    burn_cell_with_eos(
        &EosConfig::default(),
        g,
        rate_factors,
        x,
        ln_t,
        ln_rho,
        dt,
        ctl,
    )
}

/// [`burn_cell`] under the run's `eosDT` controls `cfg`, from which the
/// burn takes `eta` (`net_burn.f90:77`).
///
/// # Errors
/// The integrator's failure, as text.
#[allow(clippy::too_many_arguments)]
pub fn burn_cell_with_eos(
    cfg: &EosConfig,
    g: &NetGeneralInfo,
    rate_factors: &[f64],
    x: &[f64],
    ln_t: f64,
    ln_rho: f64,
    dt: f64,
    ctl: &SplitBurnControls,
) -> Result<SplitBurnCell, String> {
    let ht = HelmTable::builtin().map_err(|e| format!("HELM table: {e}"))?;
    let input = Burn1ZoneInput {
        t_start: 0.0,
        t_end: dt,
        starting_x: x,
        times: &[0.0],
        log10_ts: &[ln_t / LN10],
        log10_rhos: &[ln_rho / LN10],
        etas: &[0.0],
        dxdt_source_term: None,
        rate_factors,
        weak_rate_factor: 1.0,
        reaction_qs: &[],
        reaction_neu_qs: &[],
        screening_mode: ScreeningMode::Chugunov,
        stptry_in: 0.0,
        max_steps: ctl.max_steps.max(1),
        eps: ctl.eps,
        odescal: ctl.odescal,
    };
    let out = burn_1_zone(g, ht, cfg, &input)
        .map_err(|e| format!("split burn: {e}"))?;
    Ok(SplitBurnCell {
        x_end: out.ending_x,
        avg_eps_nuc: out.avg_eps_nuc,
        eps_neu_total: out.eps_neu_total,
        accepted: out.naccpt,
    })
}

/// The factor on `op_split_burn_eps` and `op_split_burn_odescal` with which
/// a star's split burn integrates when it starts each cell from
/// [`FIRST_SUBSTEP_FRACTION`] of the cell's rate time instead of MESA's
/// `1d-16` s (`#2348`). Measured against a burn `1e4` times tighter
/// (errors are the largest absolute mass-fraction error of a cell; costs
/// are right-hand-side evaluations):
/// - 15 `20M_pre_ms_to_core_collapse` core-collapse steps spread over 300
///   models (7424 cells): largest error `4.7e-7` (MESA's start `2.0e-6`),
///   99th percentile `2.3e-8` (`3.1e-7`), at 1.31 times MESA's cost; 7
///   cells end more than 10 times worse than from MESA's start and above
///   `1e-8` (the tighter burn's own error is about `1e-9`);
/// - 11 `cburn_inward` steps (3132 cells): largest error `5.1e-12`
///   (`3.8e-11`), 99th percentile `6.4e-13` (`3.6e-12`), at 0.78 times
///   MESA's cost; no cell more than 10 times worse above `1e-10`.
///
/// At equal accuracy MESA's start costs more: tightened by the same `0.03`
/// it reaches about the same 99th percentile on `cburn_inward` (`5.9e-13`)
/// at 1.38 times MESA's cost (this start is 43 % cheaper), and on the 20M
/// steps it stays less accurate (largest `1.1e-6`, 99th percentile
/// `3.4e-8`) at 1.64 times (factors `0.3` and `0.1` are less accurate).
///
/// At `0.1` one 20M cell ended `1.4e-5` off in Fe54: two successive columns
/// of the extrapolation agreed on the same wrong value, so the error
/// estimate, their difference, was small.
pub const TOLERANCE_FACTOR: f64 = 0.03;

/// The first substep of a star's split burn (`#2348`) as a fraction of the
/// cell's rate time `min_i max(Y_i, odescal) / |dY_i/dt|`, small enough that a
/// cell whose composition was just mixed out of equilibrium resolves its
/// fast species, as MESA's `1d-16` s does (a cell's substep at the end
/// of its previous burn, carried over, does not: on `cburn_inward` it
/// left `burn_avg_epsnuc` errors of up to `1e-2` of the largest).
pub const FIRST_SUBSTEP_FRACTION: f64 = 1e-6;

/// MESA's first substep of a burn (s), `stptry = max(start * 1d-10,
/// 1d-16)` with `start = 0` (`net/private/net_burn.f90:242`), from which
/// [`SplitBurner::burn`] starts a cell again after
/// [`RESTART_AFTER_STEPS`] (`#2368`).
pub const STPTRY: f64 = 1e-16;

/// Steps after which a burn from [`FIRST_SUBSTEP_FRACTION`] of the rate
/// time starts again from [`STPTRY`] (`#2368`). The start at a fraction of
/// the rate time is the engine's departure (`#2348`); the restart returns
/// to MESA's own start. From the rate time the step-size control of a few
/// cells cycles and takes hundreds of steps where the factors around take
/// 21 to 29: two cells of the 20M stage did so at fractions `1e-6`,
/// `1e-10` and `1e-12` of the rate time with `ln T` shifted by up to
/// `1e-3` (282 to 1399 steps), and no fraction was free of it. From
/// [`STPTRY`] the same two cells took at most 31 steps over 45 starts each
/// (`ln T` shifts up to `3e-3`, factors `1` to `0.003`); that is measured,
/// not shown to hold in general. No cell of 11 `cburn_inward` and 50 20M
/// burns took more than 37 steps from the rate time, so 60 restarts only
/// the cycling cells, at a cost of 60 wasted steps each.
pub const RESTART_AFTER_STEPS: usize = 60;

/// `|Delta ln Ye|` since the last equation-of-state call above which a
/// cell's degeneracy is taken from a new call ([`SplitBurner`], `#2349`).
pub const ETA_REFRESH_DLN_YE: f64 = 1e-2;

/// The smallest substep of the integration (s), MESA's
/// `stpmin = stptry * 1d-12` with `stptry = 1d-16`
/// (`net/private/net_burn.f90:242-244`).
const STPMIN: f64 = 1e-28;

/// How a split burn books the reaction neutrino energy of a cell
/// (`#2347`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum NeuLoss {
    /// MESA's: the loss of the integrator's last evaluation times the
    /// step (`net/private/net_burn.f90:273`, `avg_eps_nuc = burn_ergs /
    /// dt - eps_neu_total`), whatever state that evaluation was at.
    LastEval,
    /// The loss integrated over the step as a quadrature variable of the
    /// burn ([`crate::burn_quad`]). With `norm_fraction` `None` it stays
    /// out of the error norm, so the abundances are those of
    /// [`NeuLoss::LastEval`] bit for bit; with `Some(f)` it enters with
    /// the scale `max(|E|, f |Q dY|)`.
    Integrated {
        /// The fraction `f` of the nuclear energy in `E`'s error scale.
        norm_fraction: Option<f64>,
    },
}

/// The engine's default [`NeuLoss`]: integrated over the step.
/// Departure from MESA (#2347): MESA books the loss of the last evaluation.
pub const NEU_LOSS_DEFAULT: NeuLoss = NeuLoss::Integrated {
    norm_fraction: None,
};

/// One cell's split burn by [`SplitBurner::burn`].
#[derive(Debug, Clone, PartialEq)]
pub struct BurnedCell {
    /// The burned cell, as [`burn_cell`] reports it.
    pub cell: SplitBurnCell,
    /// Integrator steps (calls of `stifbs`, each with its own retries):
    /// what `burn_steps_hard_limit` bounds (`max_steps`,
    /// `net/private/net_burn_support.f90:84-121`).
    pub steps: usize,
    /// Right-hand-side and Jacobian evaluations.
    pub evals: (usize, usize),
    /// The largest `|Delta ln Ye|` of an accepted state from the
    /// equation-of-state call whose degeneracy the network read (0 when
    /// it reads none).
    pub max_dln_ye: f64,
    /// Equation-of-state calls of the burn.
    pub eos_calls: usize,
    /// The burn reached `max_steps` before the end of the step:
    /// [`BurnedCell::cell`] then holds the composition at the last
    /// accepted substep, a truncated burn, as MESA's `netint` returns it
    /// (`net/private/net_burn_support.f90:146-150`). It is never the
    /// result of an accepted step (`#2348`).
    pub capped: bool,
    /// The burn from the rate time reached [`RESTART_AFTER_STEPS`] and
    /// the cell was burned again from [`STPTRY`] (`#2368`).
    pub restarted: bool,
}

/// The state of a burn after an accepted step, from which
/// [`SplitBurner::burn_from`] resumes it: step number, time (s), the
/// variables, the next step size, the steps taken at their tried size,
/// the integrator's state and the degeneracy cache with its counts.
#[derive(Debug, Clone)]
pub struct BurnSnap {
    /// Steps taken so far.
    nstp: usize,
    /// Time reached (s).
    pub t: f64,
    /// The latest end any step so far was tried to (s): a burn of a
    /// shorter time takes the same steps up to here only if it is at
    /// least this.
    pub reach: f64,
    y: Vec<f64>,
    h: f64,
    nok: usize,
    qstate: QuadStifbsState,
    eta: Option<EtaOfYe>,
    max_dln_ye: f64,
    eos_calls: usize,
    evals: (usize, usize),
}

/// The degeneracy of a cell as its electron fraction changes: `eta` and
/// `d eta / d ln rho` (at fixed `T` and composition, which for the
/// electron gas is `d eta / d ln(rho Ye)`) from one equation-of-state call
/// at `Ye = ye0`, `eta(Ye) = eta0 + slope ln(Ye / ye0)`.
#[derive(Debug, Clone, Copy)]
struct EtaOfYe {
    eta0: f64,
    slope: f64,
    d_eta_d_ln_t: f64,
    ln_ye0: f64,
}

/// The work of one cell's burn ([`SplitBurner::burn`]).
struct Work {
    ws: NetWorkspace,
    zn: ZoneNet,
    /// Mass fractions of the evaluated state.
    x: Vec<f64>,
    eta: Option<EtaOfYe>,
    max_dln_ye: f64,
    eos_calls: usize,
    /// Whether the evaluated state is an accepted one.
    accepted: bool,
    evals: (usize, usize),
}

/// The operator-split burn of one cell on the run's compiled network:
/// MESA's integrator (`spyres-net`'s port of `netint` and
/// `stifbs`, `net/private/net_burn_support.f90`) with the compiled
/// network's right-hand side and Jacobian, where MESA's `burn_1_zone`
/// evaluates its own network and calls the equation of state at every
/// evaluation for a degeneracy that only weak rates read
/// (`net/private/net_burn.f90:406-470`). A network that reads no
/// degeneracy ([`CompiledNetwork::reads_eta`]) makes no equation-of-state
/// call; one that does takes `eta` from one call per cell, follows its
/// electron fraction (`EtaOfYe`), and calls again when `|Delta ln Ye|`
/// at an accepted state passes [`ETA_REFRESH_DLN_YE`]. The Jacobian omits
/// `d eta / dY`, as MESA's does.
///
/// Departures from MESA's split burn: the degeneracy as above (`#2349`),
/// and the network's arithmetic from `ln T` and `ln rho`; a star also
/// chooses the first substep and tolerances ([`FIRST_SUBSTEP_FRACTION`],
/// [`TOLERANCE_FACTOR`], `#2348`) and how the reaction neutrinos are
/// booked ([`NeuLoss`], `#2347`).
#[derive(Debug)]
pub struct SplitBurner {
    net: Arc<CompiledNetwork>,
    aion: Vec<f64>,
    qiso: Vec<f64>,
    props: SpeciesProps,
    eos: Option<(
        &'static HelmTable,
        &'static EosDtTableSet,
        &'static CmsTableSet,
    )>,
    /// The run's `eosDT` controls ([`Self::with_eos_config`]).
    eos_cfg: EosConfig,
}

impl SplitBurner {
    /// The burner of `net`, with every table it reads loaded (so the
    /// burns that follow, on any number of threads, find them loaded).
    ///
    /// # Errors
    /// An unknown isotope or a missing equation-of-state table.
    pub fn new(net: Arc<CompiledNetwork>) -> Result<Self, String> {
        let nuc = NuclideCatalog::builtin_ref();
        let chem_id = net.general_info().chem_id.clone();
        // The network's own species properties (`SpeciesProps::
        // from_catalog` of the same catalog and `chem_id`), which
        // [`CompiledNetwork::eval_zone_rates_pre`] relies on.
        let props = net.species_props().clone();
        // `aion`: MESA's `chem_isos% Z_plus_N`.
        let aion = props.a.clone();
        let qiso = chem_id
            .iter()
            .map(|&c| nuc.get_q(c).map_err(|e| format!("split burn: {e}")))
            .collect::<Result<Vec<_>, _>>()?;
        // `eta_at` runs the frozen `eosDT` blend, which indexes the full
        // `HELM` table (454 MB), so the tiled store of `spyres-next-eos`
        // cannot serve it. Moving it to `FastEos` would change burn bits
        // (within 1e-12, and the smooth phase near freezing, #2341) and add
        // an equation-of-state dependency here: kept for now, to revisit if
        // the burn moves to `FastEos` for speed (#2225).
        let eos = if net.reads_eta() {
            let ht =
                HelmTable::builtin().map_err(|e| format!("HELM table: {e}"))?;
            Some((ht, EosDtTableSet::builtin(), CmsTableSet::builtin()))
        } else {
            None
        };
        Ok(Self {
            net,
            aion,
            qiso,
            props,
            eos,
            eos_cfg: EosConfig::default(),
        })
    }

    /// The burner with the run's `eosDT` controls `cfg` (the defaults
    /// unless set), so its degeneracy comes from the gas law of the
    /// structure.
    #[must_use]
    pub fn with_eos_config(mut self, cfg: EosConfig) -> Self {
        self.eos_cfg = cfg;
        self
    }

    /// The degeneracy of mass fractions `x` at `(lg_rho, lg_t)`.
    fn eta_at(
        &self,
        x: &[f64],
        lg_rho: f64,
        lg_t: f64,
    ) -> Result<EtaOfYe, NetError> {
        let Some((ht, dt_tables, cms)) = self.eos else {
            return Err(NetError::IntegrationError("no EOS tables".into()));
        };
        // The burner's own species properties: the same values
        // `get_composition_info` builds from the catalog on every call.
        let comp = get_composition_info_from_props(&self.props, x, true);
        let eos = eos_dt_get_from_weights_with_tables(
            ht,
            dt_tables,
            cms,
            comp.xh,
            comp.xz,
            spyres_math::exp10(lg_rho),
            lg_rho,
            spyres_math::exp10(lg_t),
            lg_t,
            comp.abar,
            comp.zbar,
            x,
            &self.props.z_int,
            &self.props.z,
            &self.props.w,
            &self.props.a,
            &self.eos_cfg,
        )
        .map_err(|e| NetError::IntegrationError(e.to_string()))?;
        Ok(EtaOfYe {
            eta0: eos.res[I_ETA],
            slope: eos.d_dlnd[I_ETA],
            d_eta_d_ln_t: eos.d_dln_t[I_ETA],
            ln_ye0: Exact::ln(comp.ye),
        })
    }

    /// The network's rates at the abundances `y[..ns]`, which it clamps
    /// to `[1e-30, 1]` in place as `burn_1_zone` does
    /// (`net_burn.f90:427-430`), into `w.zn`; with `rates_only` only
    /// `dY/dt`, `eps_nuc` and the neutrino loss, the same bits
    /// ([`CompiledNetwork::eval_zone_rates`]).
    fn eval(
        &self,
        y: &mut [f64],
        w: &mut Work,
        (ln_t, ln_rho): (f64, f64),
        rates_only: bool,
    ) -> Result<(), NetError> {
        let ns = self.aion.len();
        for i in 0..ns {
            if !y[i].is_finite() {
                return Err(NetError::IntegrationError(format!(
                    "bad y[{i}]={}",
                    y[i]
                )));
            }
            y[i] = y[i].clamp(1e-30, 1.0);
            w.x[i] = y[i] * self.aion[i];
        }
        // As in `eta_at`: the burner's species properties, no partials.
        let comp = get_composition_info_from_props(&self.props, &w.x, true);
        let mut eta = [0.0; 3];
        if self.eos.is_some() {
            let ln_ye = Exact::ln(comp.ye);
            // The equation of state is called only at accepted states: the
            // trial states of a substep may be far from any composition the
            // cell reaches.
            let e = match w.eta {
                Some(e) if !w.accepted => e,
                Some(e) if (ln_ye - e.ln_ye0).abs() <= ETA_REFRESH_DLN_YE => {
                    w.max_dln_ye = w.max_dln_ye.max((ln_ye - e.ln_ye0).abs());
                    e
                }
                _ => {
                    if let Some(e) = w.eta {
                        w.max_dln_ye =
                            w.max_dln_ye.max((ln_ye - e.ln_ye0).abs());
                    }
                    w.eos_calls += 1;
                    let e = self.eta_at(&w.x, ln_rho / LN10, ln_t / LN10)?;
                    w.eta = Some(e);
                    e
                }
            };
            eta = [
                e.eta0 + e.slope * (ln_ye - e.ln_ye0),
                e.slope,
                e.d_eta_d_ln_t,
            ];
        }
        let r = if rates_only {
            // The burner's species are the network's (`SplitBurner::new`),
            // so its `z2bar` and `ye` are the network's own.
            // The `abar` limit is tested once, at the start of the burn
            // (`burn_from`): the burn's states pass it as `abar` grows.
            self.net.eval_zone_rates_pre_lim::<Exact>(
                &mut w.ws,
                &w.x,
                ln_rho,
                ln_t,
                comp.abar,
                comp.zbar,
                eta,
                Some((comp.z2bar, comp.ye)),
                &mut w.zn,
                false,
            )
        } else {
            self.net.eval_zone_lim::<Exact>(
                &mut w.ws, &w.x, ln_rho, ln_t, comp.abar, comp.zbar, eta,
                &mut w.zn, false,
            )
        };
        r.map_err(|e| NetError::IntegrationError(e.0))
    }

    /// The row-major abundance Jacobian of the last evaluation into
    /// `dfdy` (the network's is column-major).
    fn jac_row_major(&self, w: &Work, dfdy: &mut [f64]) {
        let ns = self.aion.len();
        for i in 0..ns {
            for j in 0..ns {
                dfdy[i * ns + j] = w.zn.jac[i + j * ns];
            }
        }
    }

    /// Burns one cell of mass fractions `x` (network order) for `dt`
    /// seconds at fixed `ln T` and `ln rho`, starting from the substep
    /// `h0` (s), or from [`FIRST_SUBSTEP_FRACTION`] of the cell's rate
    /// time when `None`, booking the reaction neutrinos as `neu` says.
    /// A burn from the rate time that reaches [`RESTART_AFTER_STEPS`]
    /// steps starts again from MESA's [`STPTRY`] with the full
    /// `ctl.max_steps` (`#2368`); [`BurnedCell::steps`] and
    /// [`BurnedCell::evals`] then count both burns.
    ///
    /// # Errors
    /// The integrator's or the network's failure, as text.
    #[allow(clippy::too_many_arguments)]
    pub fn burn(
        &self,
        x: &[f64],
        ln_t: f64,
        ln_rho: f64,
        dt: f64,
        ctl: &SplitBurnControls,
        h0: Option<f64>,
        neu: NeuLoss,
    ) -> Result<BurnedCell, String> {
        if h0.is_some() || ctl.max_steps <= RESTART_AFTER_STEPS {
            return self.burn_once(x, ln_t, ln_rho, dt, ctl, h0, neu);
        }
        let first = SplitBurnControls {
            max_steps: RESTART_AFTER_STEPS,
            ..*ctl
        };
        let a = self.burn_once(x, ln_t, ln_rho, dt, &first, None, neu)?;
        if !a.capped {
            return Ok(a);
        }
        let mut b =
            self.burn_once(x, ln_t, ln_rho, dt, ctl, Some(STPTRY), neu)?;
        b.steps += a.steps;
        b.evals = (b.evals.0 + a.evals.0, b.evals.1 + a.evals.1);
        b.eos_calls += a.eos_calls;
        b.restarted = true;
        Ok(b)
    }

    /// [`SplitBurner::burn`] (no `h0`) that keeps or reuses the states
    /// of its first burn, from the rate time (`#2205`): with `reuse`, the
    /// states of an earlier burn of the same cell from the same start over
    /// a longer time, it resumes from the last of them a burn of `dt`
    /// takes unchanged ([`BurnSnap::reach`]); otherwise it burns from the
    /// start and, with `keep`, returns the states of its first burn. The
    /// result has the bits of [`SplitBurner::burn`]'s. The burn from
    /// [`STPTRY`] after a first burn that reached [`RESTART_AFTER_STEPS`]
    /// is not kept: a cell that took it keeps no states.
    ///
    /// # Errors
    /// As [`SplitBurner::burn`].
    #[allow(clippy::too_many_arguments)]
    pub fn burn_reusing(
        &self,
        x: &[f64],
        ln_t: f64,
        ln_rho: f64,
        dt: f64,
        ctl: &SplitBurnControls,
        neu: NeuLoss,
        reuse: Option<&[BurnSnap]>,
        keep: bool,
    ) -> Result<(BurnedCell, Vec<BurnSnap>), String> {
        let quad = !matches!(neu, NeuLoss::LastEval);
        if !quad || ctl.max_steps <= RESTART_AFTER_STEPS {
            let b = self.burn(x, ln_t, ln_rho, dt, ctl, None, neu)?;
            return Ok((b, Vec::new()));
        }
        let first = SplitBurnControls {
            max_steps: RESTART_AFTER_STEPS,
            ..*ctl
        };
        let from = reuse.and_then(|v| {
            v.iter().rev().find(|sn| sn.reach <= dt && sn.t < dt)
        });
        let mut snaps = Vec::new();
        let mut rec = |sn: BurnSnap| snaps.push(sn);
        let on_step: Option<&mut dyn FnMut(BurnSnap)> =
            if keep && from.is_none() {
                Some(&mut rec)
            } else {
                None
            };
        let a = self
            .burn_from(x, ln_t, ln_rho, dt, &first, None, neu, from, on_step)?;
        if !a.capped {
            return Ok((a, snaps));
        }
        let mut b =
            self.burn_once(x, ln_t, ln_rho, dt, ctl, Some(STPTRY), neu)?;
        b.steps += a.steps;
        b.evals = (b.evals.0 + a.evals.0, b.evals.1 + a.evals.1);
        b.eos_calls += a.eos_calls;
        b.restarted = true;
        Ok((b, Vec::new()))
    }

    /// One burn of [`SplitBurner::burn`], from `h0` or the rate time.
    #[allow(clippy::too_many_arguments)]
    fn burn_once(
        &self,
        x: &[f64],
        ln_t: f64,
        ln_rho: f64,
        dt: f64,
        ctl: &SplitBurnControls,
        h0: Option<f64>,
        neu: NeuLoss,
    ) -> Result<BurnedCell, String> {
        self.burn_from(x, ln_t, ln_rho, dt, ctl, h0, neu, None, None)
    }

    /// [`SplitBurner::burn_once`], optionally resumed from `resume`, the
    /// state after an accepted step of an earlier burn of the same cell
    /// from the same start, and optionally handing the state after each
    /// accepted step to `on_step` (`#2205`). A burn of `dt2`
    /// resumed from a state of a burn of `dt1 > dt2` with
    /// [`BurnSnap::reach`] at most `dt2` (and so a time below it) has the
    /// bits of a burn of `dt2` from the start: no step before that state
    /// was tried past `dt2`, so none was shortened at `dt2`, and each took
    /// the same size and the same path. Resuming from the last state
    /// before `dt2` is not enough: a step before it may have been tried
    /// past `dt2` and rejected, and a fresh burn of `dt2` shortens that
    /// try at `dt2` and takes another path (29 to 77 of 12561 recorded
    /// cells of two massive stars differed under that rule; none under
    /// this one). States are handed out and taken only with the reaction
    /// neutrinos integrated ([`NeuLoss::LastEval`] uses the frozen
    /// integrator, whose state is not kept).
    ///
    /// # Errors
    /// As [`SplitBurner::burn`]; a `resume` with [`NeuLoss::LastEval`].
    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    pub fn burn_from(
        &self,
        x: &[f64],
        ln_t: f64,
        ln_rho: f64,
        dt: f64,
        ctl: &SplitBurnControls,
        h0: Option<f64>,
        neu: NeuLoss,
        resume: Option<&BurnSnap>,
        mut on_step: Option<&mut dyn FnMut(BurnSnap)>,
    ) -> Result<BurnedCell, String> {
        let ns = self.aion.len();
        if x.len() != ns {
            return Err(format!(
                "split burn: {} mass fractions for {ns} species",
                x.len()
            ));
        }
        // Departure from MESA (#2384): a cell whose `abar` is above
        // `max_abar_for_burning` is not burned, as the coupled solve's
        // network skips it (`star/private/net.f90:180-181`) and as the
        // control is documented ("if abar > this, suppress all burning",
        // `star/defaults/controls.defaults`). MESA's split burn
        // (`struct_burn_mix.f90:954-1208`) does not test it. The cell keeps
        // its composition, with no nuclear energy and no reaction
        // neutrino loss.
        let abar = get_composition_info_from_props(&self.props, x, true).abar;
        if abar > self.net.max_abar_for_burning() {
            return Ok(BurnedCell {
                cell: SplitBurnCell {
                    x_end: x.to_vec(),
                    avg_eps_nuc: 0.0,
                    eps_neu_total: 0.0,
                    accepted: 0,
                },
                steps: 0,
                evals: (0, 0),
                max_dln_ye: 0.0,
                eos_calls: 0,
                capped: false,
                restarted: false,
            });
        }
        let at = (ln_t, ln_rho);
        let mut w = Work {
            ws: self.net.workspace(),
            zn: ZoneNet::default(),
            x: vec![0.0; ns],
            eta: None,
            max_dln_ye: 0.0,
            eos_calls: 0,
            accepted: false,
            evals: (0, 0),
        };
        // With the neutrino energy integrated, `y[ns]` carries it (erg/g).
        let quad = !matches!(neu, NeuLoss::LastEval);
        let m = ns + usize::from(quad);
        let mut derivs =
            |_t: f64, y: &mut [f64], f: &mut [f64], w: &mut Work| {
                w.evals.0 += 1;
                // The right-hand side reads only `dY/dt` and the neutrino
                // loss (#2228).
                self.eval(y, w, at, true)?;
                f[..ns].copy_from_slice(&w.zn.dydt);
                if quad {
                    f[ns] = w.zn.eps_neu_total;
                }
                Ok(())
            };
        let mut jakob =
            |_t: f64, y: &mut [f64], dfdy: &mut [f64], w: &mut Work| {
                w.evals.1 += 1;
                self.eval(y, w, at, false)?;
                self.jac_row_major(w, dfdy);
                Ok(())
            };
        let mut jakob_quad = |_t: f64,
                              y: &mut [f64],
                              dfdy: &mut [f64],
                              g: &mut [f64],
                              w: &mut Work| {
            w.evals.1 += 1;
            self.eval(y, w, at, false)?;
            self.jac_row_major(w, dfdy);
            g.copy_from_slice(&w.zn.d_eps_neu_dy);
            Ok(())
        };
        let eps = ctl.eps;
        let odescal = ctl.odescal;
        let max_steps = ctl.max_steps.max(1);
        let mut y: Vec<f64> =
            x.iter().zip(&self.aion).map(|(x, a)| x / a).collect();
        y.resize(m, 0.0);
        let y0: Vec<f64> = y[..ns].to_vec();
        let mut state = StifbsState::default();
        let mut qstate = QuadStifbsState::default();
        let (mut dens, mut dmat) = (vec![0.0; ns * ns], vec![0.0; ns * ns]);
        let mut g = vec![0.0; ns];
        let mut dydx = vec![0.0; m];
        let mut yscal = vec![0.0; ns];
        let (mut t, mut hdid, mut hnext) = (0.0_f64, 0.0_f64, 0.0_f64);
        let mut nok = 0_usize;
        let mut h = 0.0_f64;
        let mut steps = 0_usize;
        let mut first = 1;
        let mut reach = 0.0_f64;
        if resume.is_some() && !quad {
            return Err(
                "split burn: a resumed burn needs the integrated neutrinos"
                    .into(),
            );
        }
        if let Some(r) = resume {
            reach = r.reach;
            first = r.nstp + 1;
            t = r.t;
            y.copy_from_slice(&r.y);
            h = r.h;
            // In the burn resumed, the step-size control's last
            // proposal is the step about to be tried.
            hnext = r.h;
            nok = r.nok;
            qstate.clone_from(&r.qstate);
            w.eta = r.eta;
            w.max_dln_ye = r.max_dln_ye;
            w.eos_calls = r.eos_calls;
            w.evals = r.evals;
        }
        let fail = |e: NetError| format!("split burn: {e}");
        for nstp in first..=max_steps {
            for v in &mut y[..ns] {
                *v = v.clamp(1e-30, 1.0);
            }
            w.accepted = true;
            derivs(t, &mut y, &mut dydx, &mut w).map_err(fail)?;
            w.accepted = false;
            for i in 0..ns {
                yscal[i] = y[i].abs().max(odescal);
            }
            if nstp == 1 {
                h = h0.unwrap_or_else(|| {
                    FIRST_SUBSTEP_FRACTION * rate_time(&yscal, &dydx[..ns])
                });
            }
            if t + h > dt {
                h = dt - t;
            }
            reach = reach.max(t + h);
            if quad {
                let yscal_e = match neu {
                    NeuLoss::Integrated {
                        norm_fraction: Some(f),
                    } => Some(self.neu_scale(&y, &y0, &dydx, h, f)),
                    _ => None,
                };
                stifbs_quad(
                    &mut y,
                    &dydx,
                    ns,
                    &mut t,
                    h,
                    eps,
                    (&yscal, yscal_e),
                    &mut hdid,
                    &mut hnext,
                    &mut qstate,
                    (&mut dens, &mut g),
                    &mut dmat,
                    &mut w,
                    &mut derivs,
                    &mut jakob_quad,
                )
            } else {
                stifbs(
                    &mut y,
                    &dydx,
                    ns,
                    &mut t,
                    h,
                    eps,
                    &yscal,
                    &mut hdid,
                    &mut hnext,
                    &mut state,
                    &mut dens,
                    &mut dmat,
                    &mut w,
                    &mut derivs,
                    &mut jakob,
                )
            }
            .map_err(fail)?;
            // MESA's `burn_num_iters` counts the steps taken at the
            // tried size (`net_burn_support.f90:96-100`).
            nok += usize::from(hdid == h);
            if t >= dt {
                steps = nstp;
                break;
            }
            h = hnext;
            if h.abs() < STPMIN {
                return Err(format!(
                    "split burn: |h|={} < stpmin={STPMIN}",
                    h.abs()
                ));
            }
            if let Some(f) = on_step.as_mut().filter(|_| quad) {
                f(BurnSnap {
                    nstp,
                    t,
                    reach,
                    y: y.clone(),
                    h,
                    nok,
                    qstate: qstate.persistent_clone(),
                    eta: w.eta,
                    max_dln_ye: w.max_dln_ye,
                    eos_calls: w.eos_calls,
                    evals: w.evals,
                });
            }
        }
        // `max_steps` reached before `dt`: the truncated burn, flagged.
        let capped = steps == 0;
        if capped {
            steps = max_steps;
        }
        let x_end: Vec<f64> =
            y[..ns].iter().zip(&self.aion).map(|(y, a)| y * a).collect();
        let q_dy = self.q_dy(x, &x_end);
        // MESA's loss of the last evaluation (`net_burn.f90:273`), or the
        // integrated loss over the step.
        let eps_neu_total = if quad { y[ns] / dt } else { w.zn.eps_neu_total };
        Ok(BurnedCell {
            cell: SplitBurnCell {
                x_end,
                avg_eps_nuc: q_dy / dt - eps_neu_total,
                eps_neu_total,
                accepted: nok,
            },
            steps,
            evals: w.evals,
            max_dln_ye: w.max_dln_ye,
            eos_calls: w.eos_calls,
            capped,
            restarted: false,
        })
    }

    /// The nuclear energy (erg/g) of the change from mass fractions `x` to
    /// `x_end`, MESA's `burn_ergs` (`net/private/net_burn.f90:260-270`).
    #[must_use]
    pub fn q_dy(&self, x: &[f64], x_end: &[f64]) -> f64 {
        let mut ergs = 0.0;
        for i in 0..self.aion.len() {
            ergs += self.qiso[i] * (x_end[i] - x[i]) / self.aion[i];
        }
        ergs * QCONV
    }

    /// The error scale of the integrated neutrino energy `y[ns]` (erg/g)
    /// for a substep `h` from the state `y` with rates `dydx`:
    /// `max(|E|, f (|Q . (Y - Y0)| + h |Q . dY/dt|))`, a fraction `f` of
    /// the nuclear energy released so far and in the substep.
    fn neu_scale(
        &self,
        y: &[f64],
        y0: &[f64],
        dydx: &[f64],
        h: f64,
        f: f64,
    ) -> f64 {
        let ns = self.aion.len();
        let (mut done, mut rate) = (0.0, 0.0);
        for i in 0..ns {
            done += self.qiso[i] * (y[i] - y0[i]);
            rate += self.qiso[i] * dydx[i];
        }
        let q = QCONV * (done.abs() + h * rate.abs());
        y[ns].abs().max(f * q)
    }
}

/// A cell's rate time (s): the shortest time in which a species changes
/// by its error scale, `min_i yscal_i / |dY_i/dt|` (MESA's `1d-16` s when
/// nothing changes).
fn rate_time(yscal: &[f64], dydt: &[f64]) -> f64 {
    let mut h = f64::INFINITY;
    for (s, f) in yscal.iter().zip(dydt) {
        if *f != 0.0 {
            h = h.min(s / f.abs());
        }
    }
    if h.is_finite() {
        h
    } else {
        1e-16
    }
}
