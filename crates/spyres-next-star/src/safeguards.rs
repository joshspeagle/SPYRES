//! Counts of the lab safeguards that let a run continue where a solver
//! would otherwise stop (`#2222`), written into every run's output so that
//! a run which leans on them says so.

use std::sync::{Arc, Mutex};

/// Running totals of the safeguards.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SafeguardTally {
    /// Remesh energy-solve groups accepted as stalled at the resolution
    /// limit of the equation of state ([`crate::remesh`]).
    pub energy_stalls: u64,
    /// Largest relative energy residual among them.
    pub energy_stall_max_rel: f64,
    /// Largest ratio of an accepted residual to its resolution limit.
    pub energy_stall_max_of_limit: f64,
    /// Remesh energy-solve groups whose residual kept changing sign and
    /// whose bracket was bisected to adjacent doubles of `ln T`, taking
    /// the closer end ([`crate::remesh`], `#2225`).
    pub energy_brackets: u64,
    /// Largest relative energy residual among them.
    pub energy_bracket_max_rel: f64,
    /// Largest change of the group energy across the final bracket (one
    /// double of `ln T`), relative to the group energy.
    pub energy_bracket_max_jump: f64,
    /// Remesh energy-solve Newton steps that were clamped to
    /// `MAX_DLNT_STEP` or replaced by the bracket midpoint to stay inside
    /// the bracket and keep `exp(ln T)` finite ([`crate::remesh`]).
    pub energy_clamps: u64,
    /// Largest raw Newton shift `|r / (de/dlnT)|` (in `ln T`) replaced by
    /// a clamp or bracket midpoint.
    pub energy_clamp_max_shift: f64,
    /// Composition solves whose result was cleaned as in MESA's
    /// `check1_chem` ([`crate::compose`], `#2228`); rejected tries and
    /// corrector passes included.
    pub xa_clean_solves: u64,
    /// Per species (state order; empty before the first solve), the mass
    /// the clean-up moved, summed over solves (g; positive where it added
    /// mass).
    pub xa_clean_moved: Vec<f64>,
    /// Per species, the absolute mass moved, summed over cells and solves
    /// (g).
    pub xa_clean_moved_abs: Vec<f64>,
    /// Per species, the largest absolute mass moved in one solve, over the
    /// star's mass.
    pub xa_clean_max_rel: Vec<f64>,
    /// Per species, the largest mass fraction the clean-up added in one
    /// cell in one solve.
    pub xa_clean_max_added: Vec<f64>,
    /// Zones the composition block solve treated as quiet (identity in
    /// place of the reaction block, [`crate::block_solve`]), summed over
    /// Newton iterations.
    pub quiet_zones: u64,
    /// Lab audit of the composition stop ([`crate::compose::Composer::audit`]):
    /// solves audited.
    pub audit_solves: u64,
    /// Audited solves that did not reach the audit's stop.
    pub audit_unconverged: u64,
    /// Largest real error of a stopped iterate (mass fraction).
    pub audit_max_real: f64,
    /// Largest stopping correction `c` (mass fraction).
    pub audit_max_correction: f64,
    /// Largest ratio of the real error to the stopping correction.
    pub audit_max_ratio: f64,
    /// Audited solves whose real error exceeds the stop itself.
    pub audit_over_stop: u64,
    /// Composition tries rejected, by cause: a mass fraction below
    /// `min_xa_hard_limit`, a sum off by more than `sum_xa_hard_limit`
    /// (`check1_chem`), a network failure at an iterate or a predicted
    /// state (MESA's `ierr`, `#2225`).
    pub compose_rejected: [u64; 3],
    /// Composition solves that hit a clamped fixed point (`y_start == 0`
    /// and `y_raw < 0` on every coordinate with `|A * step| > stop`) in a
    /// second-order BDF2 cell and fell back to first order (`be[k] = true`).
    pub clamped_fp_bdf2_fallbacks: u64,
    /// Composition solves that hit a clamped fixed point on first order
    /// (or after BDF2 fallback) and were refused raw by
    /// `min_xa_hard_limit`.
    pub clamped_fp_raw_refusals: u64,
    /// Second passes the response corrector ran
    /// ([`crate::compose::Composer::advance`]).
    pub response_passes: u64,
    /// Second passes the response corrector skipped.
    pub response_skipped: u64,
    /// Negative mass fractions the response corrector's back substitution
    /// set to zero ([`crate::compose::Composer::after_structure`]).
    pub response_clipped: u64,
    /// Tries the response corrector's step control rejected
    /// ([`crate::compose::Composer::after_structure`], `#2226`).
    pub response_rejected: u64,
    /// Tries rejected because a cell's mass fractions summed off 1 by
    /// more than `sum_xa_hard_limit` after the response corrector's move
    /// ([`crate::compose::Composer::after_structure`], `#2226`).
    pub response_sum_rejected: u64,
    /// Nuclear energy of the latest composition solve (erg): `dt sum dm
    /// eps_nuc` with the network at the solve's last iterate and its
    /// predicted `rho`, `T` ([`crate::compose::Composer::advance`]). Under
    /// backward Euler, with mixing that conserves each species, this is
    /// the energy of the composition change the burn made, to the
    /// solve's stop. Not a total: the driver reads it after each
    /// accepted step, against the energy the structure counted as
    /// nuclear. The response corrector's move of the composition after
    /// the structure solve is not in it.
    pub burn_energy_last: f64,
    /// The nuclear neutrino energy of the latest composition solve (erg):
    /// `dt sum dm eps_neu_total` with the network as for
    /// [`SafeguardTally::burn_energy_last`]; the heat ledger subtracts it
    /// from the binding energy of the composition change (`#2226`).
    pub burn_neu_last: f64,
    /// Energy of the fuel spent in the latest composition solve, without its
    /// neutrinos (erg). [`SafeguardTally::burn_energy_last`] under backward
    /// Euler. Under second-order burning, where the end rate times `dt` is
    /// not the fuel spent, the energy of the step's burn increment, with the
    /// response corrector's move.
    pub burn_fuel_last: f64,
    /// The neutrinos of [`SafeguardTally::burn_fuel_last`] (erg): the two
    /// add up to the binding energy of the composition change.
    pub burn_fuel_neu_last: f64,
    /// Under `bdf2_fuel_heat`, the heat the latest composition solve handed
    /// to the structure (erg, without neutrinos).
    pub burn_handed_last: f64,
    /// Under `bdf2_fuel_heat`, what the two-step weights make of the fuel of
    /// this step and of the one before (erg, without neutrinos).
    pub burn_due_last: f64,
    /// Under `bdf2_fuel_heat`, of the latest composition solve.
    pub burn_end_last: BurnEnd,
    /// Under `bdf2_fuel_heat`, the tries whose change of abundance the step
    /// control judged.
    pub burn_end_judged: u64,
    /// Of these, the tries judged by the plain change because
    /// [`Self::burn_end_last`] did not belong to them: no record at all,
    /// another try's (age or step), another mesh's.
    pub burn_end_missed: [u64; 3],
    /// The model numbers of the first [`BURN_END_MODELS`] of them.
    pub burn_end_missed_models: Vec<u64>,
    /// Accepted steps under `STAR_BURN_ROW=compose`.
    pub burn_row_steps: u64,
    /// Accepted steps under `STAR_BURN_ROW=compose` that passed on sweep 1
    /// without running sweep 2.
    pub burn_row_pass1_accepted: u64,
    /// Total compose-structure sweeps across accepted steps under
    /// `STAR_BURN_ROW=compose`.
    pub burn_row_sweeps: u64,
    /// Half-step retries triggered by the `STAR_BURN_ROW=compose`
    /// consistency guard.
    pub burn_row_retries: u64,
    /// Retries caused by the per-cell gap alone (`> cell_tol`).
    pub burn_row_retry_cell: u64,
    /// Retries caused by the summed gap alone (`> 0.01`).
    pub burn_row_retry_sum: u64,
    /// Retries caused by the L1 sum gap alone (`> l1_tol`).
    pub burn_row_retry_l1: u64,
    /// Retries caused by multiple burn-row guards together.
    pub burn_row_retry_both: u64,
    /// Accepted steps under `STAR_BURN_ROW=compose` where at least one
    /// cell switched to the binding-energy heat form.
    pub burn_row_bind_steps: u64,
    /// Total cell-steps switched to the binding-energy heat form under
    /// `STAR_BURN_ROW=compose`.
    pub burn_row_bind_cells: u64,
    /// Largest relative step gap `|e_s - e_c| / max(|e_c|, 1e-30)` seen
    /// under `STAR_BURN_ROW=compose`.
    pub burn_row_max_gap_rel: f64,
    /// Largest relative discrepancy `|e_inst - e_bind| / max(|e_bind|,
    /// |e_inst|, 1e-30)` in a hot cell under `STAR_BURN_ROW=compose`.
    pub burn_row_max_bind_diff: f64,
    /// Summed `E_s - E_c` (erg) across accepted steps under
    /// `STAR_BURN_ROW=compose`.
    pub burn_row_sum_gap: f64,
    /// Extra corrector passes (`3..=6`) taken by the adaptive-contraction
    /// splitting rule.
    pub adaptive_extra_passes: u64,
    /// Attempts retried at `0.5x dt` because adaptive splitting failed `10x`
    /// contraction or exhausted pass `6`.
    pub adaptive_gave_up: u64,
    /// Summed `E_c` (erg) across accepted steps under
    /// `STAR_BURN_ROW=compose`.
    pub burn_row_sum_c: f64,
}

/// How many models without a matching [`BurnEnd`] are kept by number.
pub const BURN_END_MODELS: usize = 20;

/// How far each cell's burning in a step differs from its end rate times the
/// step, for the limits that read a change as a rate (`#2226`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct BurnEnd {
    /// Age at the start of the step (s).
    pub age: f64,
    /// The step (s).
    pub dt: f64,
    /// Mass fraction burnt less `dt` times the end rate, as changes of the
    /// abundance, per cell (surface first) and species; 0 where the cell
    /// mixes or burns by backward Euler.
    pub excess: Arc<Vec<f64>>,
}

/// A shared tally; clones count into the same totals.
#[derive(Debug, Clone, Default)]
pub struct Safeguards(pub Arc<Mutex<SafeguardTally>>);

impl PartialEq for Safeguards {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Safeguards {
    /// The totals so far.
    #[must_use]
    pub fn tally(&self) -> SafeguardTally {
        self.0
            .lock()
            .map_or_else(|e| e.into_inner().clone(), |t| t.clone())
    }

    /// Applies `f` to the totals.
    pub fn record(&self, f: impl FnOnce(&mut SafeguardTally)) {
        match self.0.lock() {
            Ok(mut t) => f(&mut t),
            Err(e) => f(&mut e.into_inner()),
        }
    }
}
