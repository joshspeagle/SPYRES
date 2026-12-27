// SPDX-License-Identifier: GPL-3.0-or-later
//! The relax phase (`#2225`, rotation slice S2 step 6b): MESA's
//! `do_internal_evolve` driven by `relax_num_steps` and by test operations
//! on a toy ZAMS model: the step count and step cap, the age, model number
//! and next step put back, an edit of the accepted state carried into the
//! next step, the skips and failures, and the burn that heats without
//! changing the composition (`dxdt_nuc_factor = 0`, `relax.f90:3880`).
//! Steps stay near the toy start's own (`1e6` yr first, then about `1e3`
//! yr): from it, steps of `1e5` yr and below as a first step collapse to
//! the minimum in a plain run too.

use spyres_next_engine::state::State;
use spyres_next_num::Exact;
use spyres_next_star::consts::YEAR;
use spyres_next_star::relax::{
    relax, RelaxAction, RelaxControls, RelaxEdit, RelaxOp, RelaxView,
};
use spyres_next_star::relax_ops::{
    RadiativeCoreControls, RelaxNumSteps, RelaxToRadiativeCore,
};
use spyres_next_star::rowmicro::RowMicro;
use spyres_next_star::run::Micro;
use spyres_next_star::StarConfig;
use spyres_next_toy::model::zams_model;
use spyres_next_toy::recipe::ToyConfig;

fn setup() -> (StarConfig, State) {
    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    cfg.remesh = false;
    let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
    let mut s = zams_model::<Exact>(&toy).expect("toy model").state;
    s.age = 3.0e5 * YEAR;
    s.model_number = 41;
    s.dt = 3.0e6 * YEAR;
    (cfg, s)
}

/// An operation recording the model number and step of every model its
/// check sees, and with `burn`, the relax's burn setting replaced.
struct Seen<O> {
    op: O,
    seen: Vec<(u64, f64)>,
    burn: Option<bool>,
    /// With `Some`, the relax's mixing setting replaced.
    mix: Option<bool>,
    /// The first model's state and its structure's `eps_nuc`.
    first: Option<(State, Vec<f64>)>,
}

impl<O: RelaxOp> RelaxOp for Seen<O> {
    fn name(&self) -> &'static str {
        self.op.name()
    }

    fn skip(&self, start: &State) -> Option<String> {
        self.op.skip(start)
    }

    fn configure(
        &mut self,
        cfg: &mut StarConfig,
        ctl: &mut RelaxControls,
        start: &State,
    ) -> Result<(), String> {
        self.op.configure(cfg, ctl, start)?;
        if let Some(b) = self.burn {
            ctl.burn_composition = b;
        }
        if let Some(m) = self.mix {
            ctl.mixing = m;
        }
        Ok(())
    }

    fn check(
        &mut self,
        view: &RelaxView<'_>,
        edit: &mut RelaxEdit,
    ) -> Result<RelaxAction, String> {
        self.seen.push((
            view.state.model_number,
            10f64.powf(view.row.log_dt) * YEAR,
        ));
        if self.first.is_none() {
            self.first =
                Some((view.state.clone(), view.net.eps_nuc.val.clone()));
        }
        self.op.check(view, edit)
    }
}

fn seen<O>(op: O) -> Seen<O> {
    Seen {
        op,
        seen: Vec::new(),
        burn: None,
        mix: None,
        first: None,
    }
}

/// Each species' total mass (g), `sum_k X_ik dm_k`.
fn totals(s: &State) -> Vec<f64> {
    (0..s.x.n_species())
        .map(|i| (0..s.n_zones()).map(|k| s.x.get(i, k) * s.dm[k]).sum())
        .collect()
}

/// The relax's burn (`dxdt_nuc_factor = 0`): over one step the hydrogen
/// that the same step with burning on turns into helium stays, and the
/// structure heats by `eps_nuc` of the model's composition, the value
/// the network gives at that state with the run's own settings.
#[test]
fn a_relax_step_heats_by_eps_nuc_without_burning_the_composition() {
    let (mut cfg, s) = setup();
    // Rows from a fresh evaluation, so the model's `eps_nuc` is the
    // network's at the model, not the held values shifted.
    cfg.row_micro = RowMicro::Fresh;
    let step = |burn: Option<bool>| {
        let mut op = seen(RelaxNumSteps {
            n: 1,
            max_dt: 1e6 * YEAR,
        });
        op.burn = burn;
        let (out, _) = relax::<Exact>(&cfg, s.clone(), &mut op).expect("relax");
        (out.final_state, op.first.expect("one model"))
    };
    let (off, (off_state, off_eps)) = step(None);
    let (on, _) = step(Some(true));
    let (t0, t_off, t_on) = (totals(&s), totals(&off), totals(&on));
    let burned = t0[0] - t_on[0];
    assert!(burned > 0.0, "the step with burning on burns {burned:e} g");
    // Without the burn only mixing and the clean-up of the mass fractions
    // move species mass, both conserving to rounding (measured: `h1`
    // exactly, `he3` by 1.2e-12 of its total, spread through the
    // envelope). The bound is a separation from the burn, not a rounding
    // bound; the bitwise test without mixing is in `compose.rs`.
    for (i, (a, b)) in t0.iter().zip(&t_off).enumerate() {
        assert!(
            (b - a).abs() <= 1e-6 * burned,
            "species {i}: {a:e} -> {b:e}"
        );
    }
    let (_, net) = Micro::new(&cfg)
        .expect("micro")
        .evaluate(&off_state)
        .expect("network");
    assert_eq!(net.eps_nuc.val.len(), off_eps.len());
    for (k, (a, b)) in net.eps_nuc.val.iter().zip(&off_eps).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "cell {k}: {a:e} vs {b:e}");
    }
    assert!(off_eps.iter().any(|e| *e > 0.0));
}

/// A relax with mixing off as well as burning (`mix_factor = 0`,
/// `relax.f90:372`, `:605`, and `dxdt_nuc_factor = 0`): over one step no
/// mass fraction of any cell moves by a single bit, where with mixing on
/// the mixing and the clean-up move some (`#2225`).
#[test]
fn a_relax_step_without_mixing_or_burning_keeps_every_mass_fraction() {
    let (cfg, s) = setup();
    let step = |mix: bool| {
        let mut op = seen(RelaxNumSteps {
            n: 1,
            max_dt: 1e6 * YEAR,
        });
        op.mix = Some(mix);
        let (out, _) = relax::<Exact>(&cfg, s.clone(), &mut op).expect("relax");
        out.final_state
    };
    let moved = |t: &State| {
        (0..t.n_zones())
            .flat_map(|k| (0..t.x.n_species()).map(move |i| (i, k)))
            .filter(|&(i, k)| {
                t.x.get(i, k).to_bits() != s.x.get(i, k).to_bits()
            })
            .count()
    };
    let (on, off) = (step(true), step(false));
    assert!(moved(&on) > 0, "mixing on moves some mass fractions");
    assert_eq!(moved(&off), 0, "mixing and burning off move none");
}

/// `relax_num_steps` (`relax.f90:3323-3417`): exactly `n` models, every
/// step at most `max_dt` (the first one at it, `dt_next = max_timestep`),
/// the relax's models counted from 1, and the start's age, model number
/// and next step put back (`restore_stuff`) on a changed structure.
#[test]
fn relax_num_steps_takes_n_capped_steps_and_puts_the_clock_back() {
    let (cfg, s) = setup();
    let max_dt = 1e6 * YEAR;
    let mut op = seen(RelaxNumSteps { n: 5, max_dt });
    let (out, _) = relax::<Exact>(&cfg, s.clone(), &mut op).expect("relax");
    assert_eq!(out.steps, 5);
    let models: Vec<u64> = op.seen.iter().map(|m| m.0).collect();
    assert_eq!(models, [1, 2, 3, 4, 5]);
    for &(m, dt) in &op.seen {
        assert!(dt <= max_dt * (1.0 + 1e-12), "model {m}: {} yr", dt / YEAR);
    }
    let first = op.seen[0].1;
    assert!((first / max_dt - 1.0).abs() < 1e-12, "{}", first / YEAR);
    let f = &out.final_state;
    assert_eq!(f.age.to_bits(), s.age.to_bits());
    assert_eq!(f.model_number, s.model_number);
    assert_eq!(f.dt.to_bits(), s.dt.to_bits());
    assert!(f.ln_t.iter().zip(&s.ln_t).any(|(a, b)| a != b));
    assert!(out.missing.is_empty());
}

/// An operation that caps the next step at 0.8 of the last after each
/// model and stops after four: its edit reaches the next step.
struct Shrink {
    last: f64,
}

impl RelaxOp for Shrink {
    fn name(&self) -> &'static str {
        "shrink"
    }

    fn configure(
        &mut self,
        _: &mut StarConfig,
        ctl: &mut RelaxControls,
        _: &State,
    ) -> Result<(), String> {
        ctl.dt_next = Some(1e6 * YEAR);
        Ok(())
    }

    fn check(
        &mut self,
        view: &RelaxView<'_>,
        edit: &mut RelaxEdit,
    ) -> Result<RelaxAction, String> {
        self.last = 10f64.powf(view.row.log_dt) * YEAR;
        edit.max_dt = Some(0.8 * self.last);
        Ok(if view.state.model_number >= 4 {
            RelaxAction::Finished
        } else {
            RelaxAction::KeepGoing
        })
    }
}

#[test]
fn an_edit_of_the_accepted_model_reaches_the_next_step() {
    let (cfg, s) = setup();
    let mut op = seen(Shrink { last: 0.0 });
    relax::<Exact>(&cfg, s, &mut op).expect("relax");
    let dts: Vec<f64> = op.seen.iter().map(|m| m.1).collect();
    assert_eq!(dts.len(), 4);
    for w in dts.windows(2) {
        assert!(w[1] <= 0.8 * w[0] * (1.0 + 1e-12), "{dts:?}");
    }
}

/// An operation that never finishes.
struct Never;

impl RelaxOp for Never {
    fn name(&self) -> &'static str {
        "never"
    }

    fn configure(
        &mut self,
        _: &mut StarConfig,
        ctl: &mut RelaxControls,
        _: &State,
    ) -> Result<(), String> {
        ctl.max_steps = Some(3);
        ctl.dt_next = Some(1e6 * YEAR);
        Ok(())
    }

    fn check(
        &mut self,
        view: &RelaxView<'_>,
        _: &mut RelaxEdit,
    ) -> Result<RelaxAction, String> {
        Ok(
            if view.state.model_number == 2 && view.cfg.max_dt_yr < 0.0 {
                RelaxAction::Fail("unreachable".into())
            } else {
                RelaxAction::KeepGoing
            },
        )
    }
}

/// Reaching the caller's step guard before the operation is done fails
/// the relax (any end but `t_relax_finished_okay`, `relax.f90:202-203`),
/// named; an operation MESA returns from at once is skipped.
#[test]
fn a_relax_that_is_not_done_by_the_callers_step_guard_fails() {
    let (cfg, s) = setup();
    let mut op = seen(Never);
    let e = relax::<Exact>(&cfg, s.clone(), &mut op)
        .unwrap_err()
        .to_string();
    assert!(e.contains("never") && e.contains("max_steps 3"), "{e}");
    assert_eq!(op.seen.len(), 3);
    // `num_steps <= 0`: MESA returns without relaxing (`:3341`), and so
    // does the phase, with the start unchanged.
    let mut zero = seen(RelaxNumSteps { n: 0, max_dt: 0.0 });
    let (out, _) = relax::<Exact>(&cfg, s.clone(), &mut zero).expect("skip");
    assert_eq!(out.steps, 0);
    assert!(zero.seen.is_empty());
    assert!(out.stop.contains("num_steps <= 0"), "{}", out.stop);
    assert_eq!(format!("{:?}", out.final_state), format!("{s:?}"));
}

/// `relax_to_radiative_core` below `pre_ms_check_radiative_core_min_mass`
/// does nothing (`relax.f90:3440-3443`); on a ZAMS model, where nuclear
/// burning already gives more than a tenth of the luminosity, it is done
/// at its first model (`:3508-3511`).
#[test]
fn the_radiative_core_relax_skips_light_stars_and_ends_once_burning_takes_over()
{
    let (cfg, s) = setup();
    let heavy = RadiativeCoreControls {
        min_mass: 2.0,
        ..RadiativeCoreControls::default()
    };
    let mut op = seen(RelaxToRadiativeCore::new(heavy));
    let (out, _) = relax::<Exact>(&cfg, s.clone(), &mut op).expect("skip");
    assert_eq!(out.steps, 0);
    assert!(op.seen.is_empty());
    assert!(out.stop.contains("min_mass"), "{}", out.stop);

    let mut op =
        seen(RelaxToRadiativeCore::new(RadiativeCoreControls::default()));
    let (out, _) = relax::<Exact>(&cfg, s, &mut op).expect("relax");
    assert_eq!(out.steps, 1);
    assert_eq!(op.seen.len(), 1);
    let (state, eps) = op.first.expect("one model");
    let lnuc: f64 = eps.iter().zip(&state.dm).map(|(e, m)| e * m).sum();
    let ratio = lnuc / state.lum[0];
    assert!(ratio > 0.1, "L_nuc / L_phot = {ratio}");
}

/// A run that burns outside the coupled solve (here BDF2) still relaxes:
/// the relax's own copy takes backward Euler and says so, and the caller's
/// configuration keeps its setting. A run asking directly for no burn
/// with BDF2 is refused by name.
#[test]
fn a_relax_swaps_settings_that_burn_outside_the_solve_on_its_own_copy() {
    let (mut cfg, s) = setup();
    cfg.bdf2_burn = true;
    let mut op = RelaxNumSteps {
        n: 2,
        max_dt: 1e6 * YEAR,
    };
    let (out, after) = relax::<Exact>(&cfg, s.clone(), &mut op).expect("relax");
    assert_eq!(out.steps, 2);
    assert!(
        out.swapped.iter().any(|l| l.starts_with("bdf2_burn")),
        "{:?}",
        out.swapped
    );
    assert!(cfg.bdf2_burn && after.bdf2_burn);
    cfg.burn_composition = false;
    let e =
        spyres_next_star::run::evolve::<Exact>(&cfg, s, 0.0, 1, |_, _, _| {})
            .unwrap_err()
            .to_string();
    assert!(e.contains("burn_composition"), "{e}");
}
