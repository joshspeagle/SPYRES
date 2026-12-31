// SPDX-License-Identifier: GPL-3.0-or-later
//! While a step adds mass the energy equation takes the total-energy form
//! in place of an asked local form (`#2225`,
//! [`spyres_next_star::physics::accretion_form`]):
//! - with gas added on every step and no remesh, a run asking for the
//!   local form is the total-energy run bit for bit, and every step says
//!   it was overridden;
//! - with the override off it keeps the asked form on every step;
//! - when accretion starts and stops inside a run, the first step in each
//!   form balances its energy as the other steps in that form do;
//! - under BDF2 (which needs the total-energy form) the form never changes
//!   between steps: asked for the total-energy form, accretion starting and
//!   stopping keeps BDF2 and its history on every step; asked for a local
//!   form, the run refuses on its first step that does not add mass.

#![allow(clippy::float_cmp, clippy::cast_precision_loss)]

use spyres_next_engine::state::State;
use spyres_next_num::Exact;
use spyres_next_num::MathPolicy;
use spyres_next_star::consts::G;
use spyres_next_star::consts::YEAR;
use spyres_next_star::hooks::{Declaration, FinishView, StarHooks, StepEdit};
use spyres_next_star::physics::{face_masses, total_mass};
use spyres_next_star::physics::{EnergyForm, TimeScheme};
use spyres_next_star::rowmicro::RowMicro;
use spyres_next_star::run::{evolve, evolve_hooked, Micro, RunOutput};
use spyres_next_star::wind_mesh::WindMassRule;
use spyres_next_star::StarConfig;
use spyres_next_toy::model::zams_model;
use spyres_next_toy::recipe::ToyConfig;

const STEPS: u64 = 8;
/// Accretion rate (`Msun yr^-1`): `1e-3 Msun` per `1e6 yr` step.
const MDOT: f64 = 1e-9;

fn config(form: EnergyForm) -> StarConfig {
    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    cfg.energy_form = form;
    cfg.row_micro = RowMicro::Fresh;
    cfg.remesh = false;
    cfg.wind_mass_rule = WindMassRule::MesaThreeRegion;
    cfg.eps_mdot_factor = 1.0;
    cfg
}

fn start() -> State {
    let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
    let mut s = zams_model::<Exact>(&toy).expect("toy model").state;
    s.dt = 1e6 * YEAR;
    s
}

fn run(cfg: &StarConfig) -> (Vec<State>, RunOutput) {
    let mut states = vec![];
    let out = evolve::<Exact>(cfg, start(), 0.0, STEPS, |_, _, st| {
        states.push(st.clone());
    })
    .expect("run");
    assert_eq!(out.steps.len() as u64, STEPS, "stopped early: {}", out.stop);
    (states, out)
}

fn bits(s: &State) -> Vec<u64> {
    s.ln_rho
        .iter()
        .chain(&s.ln_t)
        .chain(&s.ln_r)
        .chain(&s.lum)
        .chain(&s.dm)
        .map(|v| v.to_bits())
        .collect()
}

#[test]
fn accreting_on_every_step_the_asked_local_form_runs_the_total_energy_form_bit_for_bit(
) {
    let mut local = config(EnergyForm::LocalWork);
    local.accrete_total_energy = true;
    local.winds.mass_change = MDOT;
    let mut total = config(EnergyForm::TotalEnergy);
    total.winds.mass_change = MDOT;
    let (a, out_a) = run(&local);
    let (b, out_b) = run(&total);
    assert!(out_a.steps.iter().all(|r| r.form_overridden));
    assert!(out_b.steps.iter().all(|r| !r.form_overridden));
    for (i, (x, y)) in a.iter().zip(&b).enumerate() {
        assert!(x.dm.iter().sum::<f64>() > start().dm.iter().sum::<f64>());
        assert_eq!(bits(x), bits(y), "step {i}");
    }
    for (i, (x, y)) in out_a.steps.iter().zip(&out_b.steps).enumerate() {
        assert_eq!(x.dt.to_bits(), y.dt.to_bits(), "step {i} dt");
        let (ex, ey) = (x.energy.expect("checked"), y.energy.expect("checked"));
        assert_eq!(ex.1.to_bits(), ey.1.to_bits(), "step {i} balance");
    }
}

#[test]
fn default_config_keeps_asked_local_form_when_accreting() {
    let mut asked = config(EnergyForm::LocalWork);
    assert!(!asked.accrete_total_energy);
    asked.winds.mass_change = MDOT;
    let mut total = config(EnergyForm::TotalEnergy);
    total.winds.mass_change = MDOT;
    let (a, out_a) = run(&asked);
    let (b, _) = run(&total);
    assert!(out_a.steps.iter().all(|r| !r.form_overridden));
    assert_ne!(bits(&a[0]), bits(&b[0]), "the forms gave the same step");
}

#[test]
fn with_the_override_off_an_accreting_step_keeps_the_asked_form() {
    let mut asked = config(EnergyForm::LocalWork);
    asked.winds.mass_change = MDOT;
    asked.accrete_total_energy = false;
    let mut total = config(EnergyForm::TotalEnergy);
    total.winds.mass_change = MDOT;
    let (a, out_a) = run(&asked);
    let (b, _) = run(&total);
    assert!(out_a.steps.iter().all(|r| !r.form_overridden));
    assert_ne!(bits(&a[0]), bits(&b[0]), "the forms gave the same step");
}

static DECLARATION: Declaration = Declaration {
    extras_sha256: "test",
    controls: &[],
    not_written: &[],
    redo_or_retry: &[],
    redo: &[],
    other_hooks: &[],
};

/// Accretes after accepted step `on` and stops after accepted step `off`.
struct OnOff {
    on: u64,
    off: u64,
    done: u64,
}

impl StarHooks for OnOff {
    fn declaration(&self) -> &Declaration {
        &DECLARATION
    }

    fn edit_step(
        &mut self,
        _view: &FinishView<'_>,
    ) -> Result<StepEdit, String> {
        self.done += 1;
        let mut e = StepEdit::default();
        if self.done == self.on {
            e.mass_change_msun_yr = Some(MDOT);
        } else if self.done == self.off {
            e.mass_change_msun_yr = Some(0.0);
        }
        Ok(e)
    }
}

#[test]
fn when_accretion_starts_and_stops_the_first_step_in_each_form_balances_as_the_others(
) {
    let mut cfg = config(EnergyForm::LocalWork);
    cfg.accrete_total_energy = true;
    cfg.external_mass_change = true;
    let mut hooks = OnOff {
        on: 3,
        off: 6,
        done: 0,
    };
    let mut st = vec![start()];
    let out = evolve_hooked::<Exact>(
        &cfg,
        start(),
        0.0,
        10,
        |_, _, s| st.push(s.clone()),
        Some(&mut hooks),
    )
    .expect("run");
    let micro = Micro::new(&cfg).expect("micro");
    assert_eq!(out.steps.len(), 10, "stopped early: {}", out.stop);
    let mut rows = Vec::new();
    for (i, r) in out.steps.iter().enumerate() {
        let (_, cons, l) = r.energy.expect("checked");
        let (a, b) = (&st[i], &st[i + 1]);
        let (d, net) = micro.evaluate(b).expect("evaluate");
        let sources: f64 = (0..b.n_zones())
            .map(|k| b.dm[k] * (net.eps_nuc.val[k] - d.neu.eps_neu.val[k]))
            .sum();
        let (da, _) = micro.evaluate(a).expect("evaluate");
        let (ma, mb) = (total_mass(a), total_mass(b));
        // Energy the added gas brings: the start surface cell's e and
        // -G M / R per gram.
        let added =
            (mb - ma) * (da.eos.e.val[0] - G * ma / Exact::exp(a.ln_r[0]));
        let oracle = (total(&micro, b)
            - total(&micro, a)
            - r.dt * (sources - b.lum[0])
            - added)
            / (r.dt * b.lum[0]);
        eprintln!(
            "step {i}: overridden {} balance/L {:+.3e} states' total energy change less dt(sources - L) less the added gas's, over dt L: {oracle:+.3e}",
            r.form_overridden,
            cons / l
        );
        assert!((cons / l).abs() < 1e-9, "step {i}: balance {:e}", cons / l);
        rows.push((r.form_overridden, oracle));
    }
    let flags: Vec<bool> = rows.iter().map(|r| r.0).collect();
    assert_eq!(
        flags,
        [false, false, false, true, true, true, false, false, false, false],
        "accretion on steps 4 to 6 only"
    );
    // The total-energy form conserves the states' energy: what is left
    // (the surface work and the added gas taken at the start surface's
    // energy) is the same on its first step as on the next two.
    let first = rows[3].1;
    for (i, row) in rows.iter().enumerate().take(6).skip(4) {
        assert!(
            (row.1 - first).abs() < 1e-2 * first.abs(),
            "step {i}: {:e} against the first total step's {first:e}",
            row.1
        );
    }
    // The local form's departure from conservation belongs to the step:
    // its first step after accretion stops is within the later ones'.
    let later = rows[7..].iter().fold(0.0_f64, |m, r| m.max(r.1.abs()));
    assert!(
        rows[6].1.abs() <= later,
        "first local step {:e} above the later {later:e}",
        rows[6].1
    );
}

fn on_off_run(cfg: &StarConfig) -> Result<RunOutput, String> {
    let mut hooks = OnOff {
        on: 3,
        off: 6,
        done: 0,
    };
    evolve_hooked::<Exact>(
        cfg,
        start(),
        0.0,
        10,
        |_, _, _| {},
        Some(&mut hooks),
    )
    .map_err(|e| format!("{e:?}"))
}

#[test]
fn under_bdf2_the_first_step_that_adds_gas_is_refused_by_name() {
    let mut cfg = config(EnergyForm::TotalEnergy);
    cfg.external_mass_change = true;
    cfg.time_scheme = TimeScheme::Bdf2;
    cfg.mix_carries_heat = false;
    let err = on_off_run(&cfg).map_or_else(|e| e, |o| o.stop);
    assert!(
        err.contains("the BDF2 time scheme is refused on a step that adds gas"),
        "not refused: {err}"
    );
}

#[test]
fn under_bdf2_an_asked_local_form_refuses_on_the_first_step_that_adds_no_mass()
{
    let mut cfg = config(EnergyForm::LocalWork);
    cfg.accrete_total_energy = true;
    cfg.external_mass_change = true;
    cfg.time_scheme = TimeScheme::Bdf2;
    cfg.mix_carries_heat = false;
    let err = on_off_run(&cfg).map_or_else(|e| e, |o| o.stop);
    assert!(
        err.contains("BDF2 needs the total-energy form"),
        "not refused: {err}"
    );
}

/// Internal plus potential energy of `s` (erg), MESA's cell potential.
fn total(micro: &Micro, s: &State) -> f64 {
    let (d, _) = micro.evaluate(s).expect("evaluate");
    let m = face_masses(&s.dm);
    let n = s.n_zones();
    (0..n)
        .map(|k| {
            let inner = if k + 1 < n {
                m[k + 1] / Exact::exp(s.ln_r[k + 1])
            } else {
                0.0
            };
            s.dm[k]
                * (d.eos.e.val[k]
                    - 0.5 * G * (m[k] / Exact::exp(s.ln_r[k]) + inner))
        })
        .sum()
}
